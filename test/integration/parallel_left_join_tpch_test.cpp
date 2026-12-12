#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/hash_join.hpp"
#include "integration/tpch_sqlite_answers.hpp"
#include "parser/parser.hpp"
#include "tpch/tpch_workload.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// TPC-H Q13 and its inner query, a LEFT join, against SQLite's committed answers at SF=0.01.
namespace shilmandb {
namespace {

const std::string kQ13Inner =
    "SELECT c_custkey, COUNT(o_orderkey) FROM customer LEFT JOIN orders ON c_custkey = o_custkey "
    "AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey";

// Q13 in its own text, with TPC-H's qualification parameters (DuckDB's copy).
// SQLite takes no column list on a derived table, so Q13.csv was recorded from
// the same query with the inner count named c_count in its select list.
const std::string kQ13 = R"(SELECT
    c_count,
    count(*) AS custdist
FROM (
    SELECT
        c_custkey,
        count(o_orderkey)
    FROM
        customer
    LEFT OUTER JOIN orders ON c_custkey = o_custkey
    AND o_comment NOT LIKE '%special%requests%'
GROUP BY
    c_custkey) AS c_orders (c_custkey,
        c_count)
GROUP BY
    c_count
ORDER BY
    custdist DESC,
    c_count DESC;)";

// Forces the side every hash join builds while alive; by estimate again afterwards.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// SF=0.01's tables, columnar and without indexes, loaded once for the suite.
class ParallelLeftJoinTpchTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;
    static std::string data_dir_;

    // The SF=0.01 data, or "" when it hasn't been generated.
    static std::string FindDataDir() {
        for (const std::string dir : {"bench/tpch_data/sf0.01/", "../bench/tpch_data/sf0.01/", "../../bench/tpch_data/sf0.01/"}) {
            if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
        }
        return "";
    }

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_left_join_tpch_" + std::to_string(::getpid()) + ".db")).string();
        data_dir_ = FindDataDir();
    }

    static void TearDownTestSuite() {
        if (db_) {
            const std::string temp_dir = db_->GetTempDirectory();
            db_.reset();
            std::filesystem::remove_all(temp_dir);
        }
        std::filesystem::remove(file_);
    }

    void SetUp() override {
        if (data_dir_.empty()) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
        if (db_) return;
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(file_ + "_spill");
        for (const auto& td : tpch::TableDescs()) db_->LoadTable(td.name, td.schema, data_dir_ + td.tbl_file, LoadOptions{});
    }

    // The query's hash join after a one-thread run: the side it built and its rows.
    static std::optional<parallel::HashJoinInfo> JoinInfo(const std::string& sql) {
        const QueryOptions options;
        const auto root = db_->MakePlanner(options).Plan(std::move(*Parser(sql).Parse()));
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
        parallel::PhysicalPlan physical = parallel::CompilePlan(*root, ctx);
        for (parallel::Pipeline& p : physical.pipelines) parallel::RunPipeline(p, ctx);
        std::optional<parallel::HashJoinInfo> found;
        for (const auto& op : physical.operators) {
            if (const auto info = parallel::InspectHashJoin(*op)) found = info;
        }
        return found;
    }
};

std::unique_ptr<Database> ParallelLeftJoinTpchTest::db_;
std::string ParallelLeftJoinTpchTest::file_;
std::string ParallelLeftJoinTpchTest::data_dir_;

TEST_F(ParallelLeftJoinTpchTest, Q13InnerMatchesSqlite) {
    test::CsvTable want;
    ASSERT_EQ(test::ReadSqliteAnswer("Q13_inner", &want), "");
    const auto columns = test::FindTpchColumns("Q13_inner");
    ASSERT_TRUE(columns.has_value());

    // The seam really moves the build: the customers, or the orders passing the ON.
    const size_t customers = want.rows.size();
    for (const int side : {0, 1}) {
        const BuildSideScope scope(side);
        const auto info = JoinInfo(kQ13Inner);
        ASSERT_TRUE(info.has_value()) << "side " << side;
        EXPECT_EQ(info->build_left, side == 1);
        if (side == 1) EXPECT_EQ(info->build_rows, customers);
        if (side == 0) EXPECT_GT(info->build_rows, customers);
    }

    size_t padded = 0;
    for (const auto& row : want.rows) padded += row[1] == "0" ? 1 : 0;
    ASSERT_GT(padded, 0u) << "some customers have no orders, so the LEFT join pads them";

    for (const int side : {0, 1}) {
        const BuildSideScope scope(side);
        for (const unsigned threads : {1u, 18u}) {
            for (const bool spill : {false, true}) {
                QueryOptions options;
                options.threads = threads;
                options.spill_everything = spill;
                const QueryResult got = db_->ExecuteSQL(kQ13Inner, options);
                const std::string where = "side " + std::to_string(side) + ", " + std::to_string(threads) + " threads" + (spill ? ", spilled" : "");
                EXPECT_EQ(test::ColumnTypeDifference(got, columns->types), "") << where;
                EXPECT_EQ(test::AnswerDifference(got, want, columns->doubles, false), "") << where;
                if (spill) EXPECT_GT(db_->LastParallelStats().spill_files, 0u) << where;
            }
        }
    }
}

TEST_F(ParallelLeftJoinTpchTest, Q13MatchesSqlite) {
    test::CsvTable want;
    ASSERT_EQ(test::ReadSqliteAnswer("Q13", &want), "");
    const auto columns = test::FindTpchColumns("Q13");
    ASSERT_TRUE(columns.has_value());

    // One row per order count, so the ORDER BY is total; each customer counts once.
    size_t customers = 0;
    bool padded = false;
    for (const auto& row : want.rows) {
        customers += std::stoull(row[1]);
        padded = padded || row[0] == "0";
    }
    ASSERT_TRUE(padded) << "customers with no order passing the ON form the c_count = 0 group";

    // The seam moves the inner join's build: the customers, or the orders passing the ON.
    for (const int side : {0, 1}) {
        const BuildSideScope scope(side);
        const auto info = JoinInfo(kQ13);
        ASSERT_TRUE(info.has_value()) << "side " << side;
        EXPECT_EQ(info->build_left, side == 1);
        if (side == 1) EXPECT_EQ(info->build_rows, customers);
        if (side == 0) EXPECT_GT(info->build_rows, customers);
    }

    // -1 builds the side the estimate picks.
    for (const int side : {-1, 0, 1}) {
        const BuildSideScope scope(side);
        for (const unsigned threads : {1u, 18u}) {
            for (const bool spill : {false, true}) {
                QueryOptions options;
                options.threads = threads;
                options.spill_everything = spill;
                const QueryResult got = db_->ExecuteSQL(kQ13, options);
                const std::string where = "side " + std::to_string(side) + ", " + std::to_string(threads) + " threads" + (spill ? ", spilled" : "");
                EXPECT_EQ(test::ColumnTypeDifference(got, columns->types), "") << where;
                EXPECT_EQ(test::AnswerDifference(got, want, columns->doubles, true), "") << where;
                if (spill) EXPECT_GT(db_->LastParallelStats().spill_files, 0u) << where;
            }
        }
    }
}

}  // namespace
}  // namespace shilmandb
