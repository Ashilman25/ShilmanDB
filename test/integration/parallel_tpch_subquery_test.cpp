#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "integration/tpch_sqlite_answers.hpp"
#include "sql/sql_test_file.hpp"
#include "tpch/tpch_workload.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif
#ifndef SQL_TPCH_DIR
#error "SQL_TPCH_DIR must name bench/tpch_data/sf0.01; test/CMakeLists.txt sets it"
#endif

// TPC-H's nine queries with subqueries against SQLite's committed answers at SF=0.01,
// over all 8 tables (partsupp too, which the benchmark itself never loads).
namespace shilmandb {
namespace {

const std::string kHarnessFile = std::string(SQL_TEST_DIR) + "/tpch_subqueries.test";
const std::string kDataDir = SQL_TPCH_DIR;

// Forces the side every hash join builds while alive; by estimate again afterwards.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// Keeps at most `bytes` on each worker's floor while alive; the default afterwards.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { parallel::SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// The nine tags, in TPC-H's order.
std::vector<std::string> SubqueryTags() {
    std::vector<std::string> tags;
    for (const auto& q : tpch::SubqueryQueries()) tags.push_back(q.tag);
    return tags;
}

// A test's query, by tag. Printed bare, so ctest names read .../Q2.
struct TpchTag {
    std::string tag;
};

void PrintTo(const TpchTag& t, std::ostream* os) { *os << t.tag; }

std::vector<TpchTag> SubqueryParams() {
    std::vector<TpchTag> params;
    for (const std::string& tag : SubqueryTags()) params.push_back(TpchTag{tag});
    return params;
}

// One query per test, so ctest runs them side by side. The tables load once.
class ParallelTpchSubqueryTest : public ::testing::TestWithParam<TpchTag> {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void TearDownTestSuite() {
        if (db_) {
            const std::string temp_dir = db_->GetTempDirectory();
            db_.reset();
            std::filesystem::remove_all(temp_dir);
        }
        if (!file_.empty()) std::filesystem::remove(file_);
    }

    // The 8 tables, columnar and without indexes, loaded on first use.
    static Database& Tables() {
        if (!db_) {
            file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_tpch_subquery_" + std::to_string(::getpid()) + ".db")).string();
            std::filesystem::remove(file_);
            auto db = std::make_unique<Database>(file_, 4096);
            db->SetTempDirectory(file_ + "_spill");
            std::vector<tpch::TableDesc> tables = tpch::TableDescs();
            tables.push_back(tpch::PartsuppDesc());
            for (const auto& td : tables) db->LoadTable(td.name, td.schema, kDataDir + "/" + td.tbl_file, LoadOptions{});
            db_ = std::move(db);
        }
        return *db_;
    }

    // The query with this test's tag.
    static tpch::Query QueryOf(const std::string& tag) {
        for (const auto& q : tpch::SubqueryQueries()) {
            if (q.tag == tag) return q;
        }
        ADD_FAILURE() << "no subquery query " << tag;
        return {};
    }
};

std::unique_ptr<Database> ParallelTpchSubqueryTest::db_;
std::string ParallelTpchSubqueryTest::file_;

TEST_P(ParallelTpchSubqueryTest, MatchesSqlite) {
    if (!std::filesystem::exists(kDataDir + "/partsupp.tbl")) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
    const std::string tag = GetParam().tag;
    const tpch::Query query = QueryOf(tag);
    const auto columns = test::FindTpchColumns(tag);
    ASSERT_TRUE(columns.has_value()) << tag;
    Database& db = Tables();

    // Runs the query; when it must spill, checks it wrote something.
    const auto check = [&](const QueryOptions& options, const std::string& where, bool must_spill) {
        QueryResult got;
        try {
            got = db.ExecuteSQL(query.sql, options);
        } catch (const std::exception& e) {
            ADD_FAILURE() << where << ": " << e.what();
            return;
        }
        EXPECT_EQ(test::SqliteAnswerDifference(tag, got), "") << where;
        if (must_spill) EXPECT_GT(db.LastParallelStats().spill_bytes_written, 0u) << where;
    };

    // -1 builds the side the estimate picks; a subquery's MARK or SINGLE join builds its own side always.
    for (const int side : {-1, 0, 1}) {
        const BuildSideScope scope(side);
        for (const unsigned threads : {1u, 18u}) {
            for (const bool spill : {false, true}) {
                QueryOptions options;
                options.threads = threads;
                options.spill_everything = spill;
                check(options, tag + ", side " + std::to_string(side) + ", " + std::to_string(threads) + " threads" + (spill ? ", spilled" : ""), spill);
            }
        }
        // Squeezed: only the workers' floors, nothing kept on them, so every breaker spills.
        const KeptCapScope kept(0);
        QueryOptions squeezed;
        squeezed.threads = 18;
        squeezed.memory_limit = 18 * parallel::kWorkerMinimumBytes;
        check(squeezed, tag + ", side " + std::to_string(side) + ", squeezed", true);
    }
}

TEST_P(ParallelTpchSubqueryTest, TextsMatchTheHarnessFile) {
    const std::string tag = GetParam().tag;
    std::string tables;
    const std::vector<test::SqlCase> cases = test::ReadSqlTestFile(kHarnessFile, &tables);
    EXPECT_EQ(tables, test::kTpchAllTables);

    // The file holds the nine and nothing else, each once, labelled by its tag.
    std::vector<std::string> labels;
    for (const auto& c : cases) labels.push_back(c.label);
    EXPECT_EQ(labels, SubqueryTags());

    const auto found = std::find_if(cases.begin(), cases.end(), [&](const test::SqlCase& c) { return c.label == tag; });
    ASSERT_NE(found, cases.end()) << tag << " isn't in " << kHarnessFile;
    const tpch::Query query = QueryOf(tag);
    EXPECT_EQ(found->sql, query.sql) << tag;
    EXPECT_EQ(found->ordered, query.sql.find("ORDER BY") != std::string::npos) << tag;
    EXPECT_FALSE(found->error_state.has_value()) << tag;
    EXPECT_FALSE(found->differs.has_value()) << tag;
}

TEST_P(ParallelTpchSubqueryTest, BenchmarkKeepsItsTablesAndQueries) {
    const std::string tag = GetParam().tag;
    EXPECT_EQ(tpch::TableDescs().size(), 7U);
    EXPECT_EQ(tpch::Queries().size(), 8U);
    for (const auto& td : tpch::TableDescs()) EXPECT_NE(td.name, "partsupp");
    EXPECT_EQ(tpch::PartsuppDesc().name, "partsupp");

    // The benchmark's tag lookup doesn't see the nine; the tests' does.
    EXPECT_FALSE(tpch::FindQuery(tag).has_value()) << tag;
    const auto any = test::FindTpchQuery(tag);
    ASSERT_TRUE(any.has_value()) << tag;
    EXPECT_EQ(any->sql, QueryOf(tag).sql);
}

INSTANTIATE_TEST_SUITE_P(Queries, ParallelTpchSubqueryTest, ::testing::ValuesIn(SubqueryParams()),
                         [](const ::testing::TestParamInfo<TpchTag>& info) { return info.param.tag; });

}  // namespace
}  // namespace shilmandb
