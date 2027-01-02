#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/window.hpp"
#include "sql/sql_test_file.hpp"
#include "tpch/tpch_workload.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif
#ifndef SQL_TEST_FILES
#error "SQL_TEST_FILES must list the .test files under test/sql; test/CMakeLists.txt sets it"
#endif
#ifndef SQL_TPCH_DIR
#error "SQL_TPCH_DIR must name bench/tpch_data/sf0.01; test/CMakeLists.txt sets it"
#endif

// Every .test file under test/sql against Postgres 17's recorded answers and error codes.
namespace shilmandb::test {
namespace {

const std::string kSqlDir = SQL_TEST_DIR;
const std::string kTpchDir = SQL_TPCH_DIR;
constexpr int kShownFailures = 25;

// How a file's cases run. The fixtures and SF=0.01's TPC-H tables are one row group
// each, so a scan runs on one worker at any thread count; spilling reaches the merges.
// Two spill everything with every hash join's loads capped at 2 build rows
// (so splits and chunked pieces), building the left child or the right one.
// The last cuts windows as finely as it can, a row a range, since no table here is big enough to be cut.
enum class Config { kOneThread, kEighteenThreads, kSpilled, kBuildLeftCapped, kBuildRightCapped, kOneRowRanges };

constexpr Config kConfigs[] = {Config::kOneThread, Config::kEighteenThreads, Config::kSpilled, Config::kBuildLeftCapped, Config::kBuildRightCapped, Config::kOneRowRanges};

// Forces the side every hash join builds while alive, then puts the old one back.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) : old_(parallel::HashJoinBuildSideForTest()) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(old_); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;

private:
    int old_;
};

// Caps every spilled hash join load at `most` build rows while alive; no cap afterwards.
class LoadCapScope {
public:
    explicit LoadCapScope(size_t most) { parallel::SetHashJoinLoadRowsForTest(most); }
    ~LoadCapScope() { parallel::SetHashJoinLoadRowsForTest(0); }
    LoadCapScope(const LoadCapScope&) = delete;
    LoadCapScope& operator=(const LoadCapScope&) = delete;
};

// Sets how finely windows are cut while alive; the defaults again afterwards.
class WindowSizesScope {
public:
    explicit WindowSizesScope(parallel::WindowSizes sizes) { parallel::SetWindowSizesForTest(sizes); }
    ~WindowSizesScope() { parallel::SetWindowSizesForTest(parallel::WindowSizes{}); }
    WindowSizesScope(const WindowSizesScope&) = delete;
    WindowSizesScope& operator=(const WindowSizesScope&) = delete;
};

// One file run one way.
struct SqlRun {
    std::string file;  // relative to test/sql
    Config config;
};

// The configuration's name, as test names spell it.
std::string ConfigName(Config config) {
    switch (config) {
        case Config::kOneThread: return "OneThread";
        case Config::kEighteenThreads: return "EighteenThreads";
        case Config::kSpilled: return "Spilled";
        case Config::kBuildLeftCapped: return "BuildLeftCapped";
        case Config::kBuildRightCapped: return "BuildRightCapped";
        case Config::kOneRowRanges: return "OneRowRanges";
    }
    return "Unknown";
}

// The run's name: the file's path without ".test", then the configuration.
std::string RunName(const SqlRun& run) {
    std::string name = run.file;
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".test") == 0) name.resize(name.size() - 5);
    for (char& ch : name) {
        if (std::isalnum(static_cast<unsigned char>(ch)) == 0) ch = '_';
    }
    return name + "_" + ConfigName(run.config);
}

// Prints the run as its name, so ctest shows /errors_OneThread.
void PrintTo(const SqlRun& run, std::ostream* os) { *os << RunName(run); }

bool CallsWindow(const std::string& sql) { return sql.find(" OVER ") != std::string::npos; }

// True when a line of the file, comments aside, calls a window function.
bool HoldsWindow(const std::string& file) {
    std::ifstream in(kSqlDir + "/" + file);
    for (std::string line; std::getline(in, line);) {
        if (line.compare(0, 1, "#") != 0 && CallsWindow(line)) return true;
    }
    return false;
}

// Every file CMake found (a comma-separated list), each in every configuration that means something for it.
std::vector<SqlRun> SqlRuns() {
    std::vector<SqlRun> runs;
    const std::string list = SQL_TEST_FILES;
    size_t start = 0;
    while (start < list.size()) {
        const size_t comma = list.find(',', start);
        const size_t end = comma == std::string::npos ? list.size() : comma;
        if (end > start) {
            const std::string file = list.substr(start, end - start);
            for (const Config config : kConfigs) {
                if (config != Config::kOneRowRanges || HoldsWindow(file)) runs.push_back(SqlRun{file, config});
            }
        }
        start = end + 1;
    }
    return runs;
}

// The fixture tables, loaded once for the suite; the others, once a file asks for them.
class ParallelSqlFileTest : public ::testing::TestWithParam<SqlRun> {
protected:
    static std::unique_ptr<Database> db_;
    static std::unique_ptr<Database> doubles_db_;
    static std::unique_ptr<Database> tpch_db_;
    static std::unique_ptr<Database> tpch_all_db_;  // the 7 and partsupp
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_sql_file_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 1024);
        db_->SetTempDirectory(file_ + "_spill");
        LoadSqlFixtures(*db_, kSqlDir + "/fixtures");
    }

    // Also runs when the setup threw part way, so any database may be empty.
    static void TearDownTestSuite() {
        db_.reset();
        doubles_db_.reset();
        tpch_db_.reset();
        tpch_all_db_.reset();
        for (const std::string& name : {file_, file_ + "_doubles", file_ + "_tpch", file_ + "_tpch_all"}) {
            std::filesystem::remove(name);
            std::filesystem::remove_all(name + "_spill");
        }
    }

    // The tables in test/sql/doubles, loaded on first use.
    static Database& DoublesDatabase() {
        if (!doubles_db_) {
            const std::string name = file_ + "_doubles";
            std::filesystem::remove(name);
            auto db = std::make_unique<Database>(name, 1024);
            db->SetTempDirectory(name + "_spill");
            LoadSqlFixtures(*db, kSqlDir + "/doubles");
            doubles_db_ = std::move(db);
        }
        return *doubles_db_;
    }

    // SF=0.01's TPC-H tables through the database's own loader, built on first use:
    // the benchmark's 7, or with partsupp too. Kept only once every table loaded,
    // so a failed load isn't reused.
    static Database& TpchDatabase(bool with_partsupp) {
        std::unique_ptr<Database>& kept = with_partsupp ? tpch_all_db_ : tpch_db_;
        if (!kept) {
            const std::string name = file_ + (with_partsupp ? "_tpch_all" : "_tpch");
            std::filesystem::remove(name);
            auto db = std::make_unique<Database>(name, 4096);
            db->SetTempDirectory(name + "_spill");
            std::vector<tpch::TableDesc> tables = tpch::TableDescs();
            if (with_partsupp) tables.push_back(tpch::PartsuppDesc());
            for (const auto& td : tables) db->LoadTable(td.name, td.schema, kTpchDir + "/" + td.tbl_file, LoadOptions{});
            kept = std::move(db);
        }
        return *kept;
    }
};

std::unique_ptr<Database> ParallelSqlFileTest::db_;
std::unique_ptr<Database> ParallelSqlFileTest::doubles_db_;
std::unique_ptr<Database> ParallelSqlFileTest::tpch_db_;
std::unique_ptr<Database> ParallelSqlFileTest::tpch_all_db_;
std::string ParallelSqlFileTest::file_;

// Whether some window was cut into ranges, or none could be, each query that calls one being refused.
// A range is a morsel, so a cut window takes more of them. A LIMIT may stop early, so I pass those by.
bool CutsWindows(Database& db, const std::vector<SqlCase>& cases, const QueryOptions& options) {
    const auto morsels = [&](const std::string& sql, size_t range_rows) {
        const WindowSizesScope sizes(parallel::WindowSizes{1, range_rows, range_rows});
        (void)db.ExecuteSQL(sql, options);
        return db.LastParallelStats().morsels;
    };
    bool answers = false;
    for (const SqlCase& c : cases) {
        if (c.error_state || c.differs || !CallsWindow(c.sql) || c.sql.find("LIMIT") != std::string::npos) continue;
        if (morsels(c.sql, 1) > morsels(c.sql, 0)) return true;
        answers = true;
    }
    return !answers;
}

TEST_P(ParallelSqlFileTest, MatchesPostgres) {
    const auto& [file, config] = GetParam();
    QueryOptions options;
    options.threads = config == Config::kOneThread ? 1 : 18;
    const bool capped = config == Config::kBuildLeftCapped || config == Config::kBuildRightCapped;
    options.spill_everything = config == Config::kSpilled || capped;
    std::optional<BuildSideScope> side;
    std::optional<LoadCapScope> cap;
    if (capped) {
        side.emplace(config == Config::kBuildLeftCapped ? 1 : 0);
        cap.emplace(2);
    }
    std::optional<WindowSizesScope> sizes;
    if (config == Config::kOneRowRanges) sizes.emplace(parallel::WindowSizes{1, 1, 1});

    std::string tables;
    const std::vector<SqlCase> cases = ReadSqlTestFile(kSqlDir + "/" + file, &tables);
    ASSERT_FALSE(cases.empty()) << file << " has no cases";
    Database* db = tables == kDoubleTables ? &DoublesDatabase() : db_.get();
    if (tables == kTpchTables || tables == kTpchAllTables) {
        const bool with_partsupp = tables == kTpchAllTables;
        if (!std::filesystem::exists(kTpchDir + (with_partsupp ? "/partsupp.tbl" : "/lineitem.tbl"))) {
            GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
        }
        db = &TpchDatabase(with_partsupp);
    }
    int failures = 0;
    for (const SqlCase& c : cases) {
        const std::string why = CheckSqlCase(*db, c, options);
        if (why.empty()) continue;
        if (++failures <= kShownFailures) ADD_FAILURE() << why;
    }
    EXPECT_EQ(failures, 0) << failures << " of " << cases.size() << " cases in " << file << " disagree";
    sizes.reset();
    if (config == Config::kOneRowRanges) EXPECT_TRUE(CutsWindows(*db, cases, options)) << "no window in " << file << " was cut into ranges";
}

INSTANTIATE_TEST_SUITE_P(Files, ParallelSqlFileTest, ::testing::ValuesIn(SqlRuns()),
                         [](const ::testing::TestParamInfo<SqlRun>& info) { return RunName(info.param); });

}  // namespace
}  // namespace shilmandb::test
