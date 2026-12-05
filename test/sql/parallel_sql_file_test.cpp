#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "sql/sql_test_file.hpp"

#include <cctype>
#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif
#ifndef SQL_TEST_FILES
#error "SQL_TEST_FILES must list the .test files under test/sql; test/CMakeLists.txt sets it"
#endif

// Every .test file under test/sql against Postgres 17's recorded answers and error codes.
namespace shilmandb::test {
namespace {

const std::string kSqlDir = SQL_TEST_DIR;
constexpr int kShownFailures = 25;

// How a file's cases run. The fixtures are one row group each, so a scan
// runs on one worker at any thread count; spilling reaches the merges.
enum class Config { kOneThread, kEighteenThreads, kSpilled };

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

// Every file CMake found (a comma-separated list), each in every configuration.
std::vector<SqlRun> SqlRuns() {
    std::vector<SqlRun> runs;
    const std::string list = SQL_TEST_FILES;
    size_t start = 0;
    while (start < list.size()) {
        const size_t comma = list.find(',', start);
        const size_t end = comma == std::string::npos ? list.size() : comma;
        if (end > start) {
            for (const Config config : {Config::kOneThread, Config::kEighteenThreads, Config::kSpilled}) {
                runs.push_back(SqlRun{list.substr(start, end - start), config});
            }
        }
        start = end + 1;
    }
    return runs;
}

// The fixture tables, loaded once for the suite.
class ParallelSqlFileTest : public ::testing::TestWithParam<SqlRun> {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_sql_file_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 1024);
        db_->SetTempDirectory(file_ + "_spill");
        LoadSqlFixtures(*db_, kSqlDir + "/fixtures");
    }

    // Also runs when the setup threw part way, so db_ may be empty.
    static void TearDownTestSuite() {
        const std::string temp_dir = db_ ? db_->GetTempDirectory() : file_ + "_spill";
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir);
    }
};

std::unique_ptr<Database> ParallelSqlFileTest::db_;
std::string ParallelSqlFileTest::file_;

TEST_P(ParallelSqlFileTest, MatchesPostgres) {
    const auto& [file, config] = GetParam();
    QueryOptions options;
    options.threads = config == Config::kOneThread ? 1 : 18;
    options.spill_everything = config == Config::kSpilled;

    const std::vector<SqlCase> cases = ReadSqlTestFile(kSqlDir + "/" + file);
    ASSERT_FALSE(cases.empty()) << file << " has no cases";
    int failures = 0;
    for (const SqlCase& c : cases) {
        const std::string why = CheckSqlCase(*db_, c, options);
        if (why.empty()) continue;
        if (++failures <= kShownFailures) ADD_FAILURE() << why;
    }
    EXPECT_EQ(failures, 0) << failures << " of " << cases.size() << " cases in " << file << " disagree";
}

INSTANTIATE_TEST_SUITE_P(Files, ParallelSqlFileTest, ::testing::ValuesIn(SqlRuns()),
                         [](const ::testing::TestParamInfo<SqlRun>& info) { return RunName(info.param); });

}  // namespace
}  // namespace shilmandb::test
