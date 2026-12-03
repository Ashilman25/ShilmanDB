#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "tpch/tpch_workload.hpp"
#include "integration/tpch_sqlite_answers.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace shilmandb {

// This suite's own 6 indexes, not the shared 8.
struct IndexDesc {
    std::string index_name;
    std::string table_name;
    std::string column_name;
};

static std::vector<IndexDesc> BuildIndexDescs() {
    return {
        {"idx_orders_custkey",    "orders",   "o_custkey"},
        {"idx_lineitem_orderkey", "lineitem", "l_orderkey"},
        {"idx_customer_custkey",  "customer", "c_custkey"},
        {"idx_supplier_nationkey","supplier", "s_nationkey"},
        {"idx_nation_nationkey",  "nation",   "n_nationkey"},
        {"idx_part_partkey",      "part",     "p_partkey"},
    };
}

// ── Fixture: load TPC-H SF=0.01 columnar once for the whole suite ─

// The parallel executor on this suite's indexed columnar file, against SQLite's committed answers.
class ParallelTpchSqliteTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;
    static std::string data_dir_;

    // CTest runs from build/, so ../bench/... is the typical relative path.
    static std::string FindDataDir() {
        std::vector<std::string> candidates = {
            "bench/tpch_data/sf0.01/",
            "../bench/tpch_data/sf0.01/",
            "../../bench/tpch_data/sf0.01/",
        };
        for (const auto& dir : candidates) {
            if (std::filesystem::exists(dir + "lineitem.tbl")) {
                return dir;
            }
        }
        return {};
    }

    // Loads the TPC-H tables as columnar, then adds the indexes and stats.
    static std::unique_ptr<Database> Load(const std::string& file, const std::string& data_dir) {
        std::filesystem::remove(file);

        // Large pool so eviction does not interfere with correctness.
        constexpr size_t kPoolSize = 4096;
        auto db = std::make_unique<Database>(file, kPoolSize);

        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        for (const auto& td : tpch::TableDescs()) {
            db->LoadTable(td.name, td.schema, data_dir + td.tbl_file, options);
        }
        auto* catalog = db->GetCatalog();
        for (const auto& idx : BuildIndexDescs()) {
            (void)catalog->CreateIndex(idx.index_name, idx.table_name, idx.column_name);
        }
        for (const auto& td : tpch::TableDescs()) {
            catalog->UpdateTableStats(td.name);
        }
        return db;
    }

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() /
                 ("shilmandb_parallel_tpch_sqlite_test_" + std::to_string(::getpid()) + ".db")).string();
        data_dir_ = FindDataDir();
    }

    static void TearDownTestSuite() {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // Loads the database the first time a test asks for it.
    void SetUp() override {
        if (data_dir_.empty()) {
            GTEST_SKIP() << "TPC-H SF=0.01 data not found. "
                            "Run bench/tpch/generate_tpch_data.sh first.";
        }
        if (!db_) db_ = Load(file_, data_dir_);
    }

    // The parallel executor, on one thread, against SQLite's committed answer to the same query.
    static void CheckAnswer(const std::string& tag, const std::string& sql) {
        QueryOptions options;
        options.mode = ExecutionMode::PARALLEL;
        options.threads = 1;
        const auto query = tpch::FindQuery(tag);
        ASSERT_TRUE(query.has_value());
        ASSERT_EQ(sql, query->sql) << "the committed answer is for the shared query text";
        const QueryResult got = db_->ExecuteSQL(sql, options);
        test::CsvTable want;
        ASSERT_EQ(test::ReadSqliteAnswer(tag, &want), "");
        ASSERT_EQ(got.tuples.size(), want.rows.size()) << "row-count mismatch";
        const auto columns = test::FindTpchColumns(tag);
        ASSERT_TRUE(columns.has_value());
        ASSERT_EQ(test::ColumnTypeDifference(got, columns->types), "") << "column types";
        EXPECT_EQ(test::SqliteAnswerDifference(tag, got), "");
    }
};

std::unique_ptr<Database> ParallelTpchSqliteTest::db_;
std::string ParallelTpchSqliteTest::file_;
std::string ParallelTpchSqliteTest::data_dir_;

// ── Q1: Pricing Summary ─────────────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q1MatchesSqlite) {
    CheckAnswer("Q1",
        "SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice), "
        "SUM(l_discount), COUNT(*) "
        "FROM lineitem "
        "WHERE l_shipdate <= '1998-09-02' "
        "GROUP BY l_returnflag, l_linestatus "
        "ORDER BY l_returnflag, l_linestatus");
}

// ── Q3: Shipping Priority ───────────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q3MatchesSqlite) {
    CheckAnswer("Q3",
        "SELECT l_orderkey, SUM(l_extendedprice * (1 - l_discount)), o_orderdate, o_shippriority "
        "FROM customer c "
        "JOIN orders o ON c.c_custkey = o.o_custkey "
        "JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
        "WHERE c.c_mktsegment = 'BUILDING' "
        "AND o.o_orderdate < '1995-03-15' "
        "AND l.l_shipdate > '1995-03-15' "
        "GROUP BY l_orderkey, o_orderdate, o_shippriority "
        "ORDER BY SUM(l_extendedprice * (1 - l_discount)) DESC "
        "LIMIT 10");
}

// ── Q5: Local Supplier Volume ───────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q5MatchesSqlite) {
    CheckAnswer("Q5",
        "SELECT n_name, SUM(l_extendedprice * (1 - l_discount)) "
        "FROM customer c "
        "JOIN orders o ON c.c_custkey = o.o_custkey "
        "JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
        "JOIN supplier s ON l.l_suppkey = s.s_suppkey "
        "JOIN nation n ON s.s_nationkey = n.n_nationkey "
        "WHERE o.o_orderdate >= '1994-01-01' AND o.o_orderdate < '1995-01-01' "
        "GROUP BY n_name "
        "ORDER BY SUM(l_extendedprice * (1 - l_discount)) DESC");
}

// ── Q6: Revenue Forecast ────────────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q6MatchesSqlite) {
    CheckAnswer("Q6",
        "SELECT SUM(l_extendedprice * l_discount) "
        "FROM lineitem "
        "WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01' "
        "AND l_discount >= 0.05 AND l_discount <= 0.07 AND l_quantity < 24");
}

// ── Q10: Returned Item Reporting ────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q10MatchesSqlite) {
    CheckAnswer("Q10",
        "SELECT c_custkey, c_name, SUM(l_extendedprice * (1 - l_discount)), "
        "c_acctbal, n_name, c_address, c_phone, c_comment "
        "FROM customer, orders, lineitem, nation "
        "WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey "
        "AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01' "
        "AND l_returnflag = 'R' AND c_nationkey = n_nationkey "
        "GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment "
        "ORDER BY SUM(l_extendedprice * (1 - l_discount)) DESC "
        "LIMIT 20");
}

// ── Q12: Shipping Modes and Order Priority ──────────────────────────

TEST_F(ParallelTpchSqliteTest, Q12MatchesSqlite) {
    CheckAnswer("Q12",
        "SELECT l_shipmode, "
        "SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) "
        "FROM orders, lineitem "
        "WHERE o_orderkey = l_orderkey "
        "AND l_shipmode IN ('MAIL', 'SHIP') "
        "AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate "
        "AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01' "
        "GROUP BY l_shipmode "
        "ORDER BY l_shipmode");
}

// ── Q14: Promotion Effect ───────────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q14MatchesSqlite) {
    CheckAnswer("Q14",
        "SELECT 100.00 * SUM(CASE WHEN p_type LIKE 'PROMO%' "
        "THEN l_extendedprice * (1 - l_discount) ELSE 0 END) "
        "/ SUM(l_extendedprice * (1 - l_discount)) "
        "FROM lineitem, part "
        "WHERE l_partkey = p_partkey "
        "AND l_shipdate >= '1995-09-01' AND l_shipdate < '1995-10-01'");
}

// ── Q19: Discounted Revenue ─────────────────────────────────────────

TEST_F(ParallelTpchSqliteTest, Q19MatchesSqlite) {
    CheckAnswer("Q19",
        "SELECT SUM(l_extendedprice * (1 - l_discount)) "
        "FROM lineitem, part "
        "WHERE p_partkey = l_partkey "
        "AND ((p_brand = 'Brand#12' "
        "AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG') "
        "AND l_quantity >= 1 AND l_quantity <= 11 "
        "AND p_size BETWEEN 1 AND 5 "
        "AND l_shipmode IN ('AIR', 'AIR REG') "
        "AND l_shipinstruct = 'DELIVER IN PERSON') "
        "OR (p_brand = 'Brand#23' "
        "AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK') "
        "AND l_quantity >= 10 AND l_quantity <= 20 "
        "AND p_size BETWEEN 1 AND 10 "
        "AND l_shipmode IN ('AIR', 'AIR REG') "
        "AND l_shipinstruct = 'DELIVER IN PERSON') "
        "OR (p_brand = 'Brand#34' "
        "AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG') "
        "AND l_quantity >= 20 AND l_quantity <= 30 "
        "AND p_size BETWEEN 1 AND 15 "
        "AND l_shipmode IN ('AIR', 'AIR REG') "
        "AND l_shipinstruct = 'DELIVER IN PERSON'))");
}

// ── The answer rule and NULL cells ──────────────────────────────────

// A NULL result cell agrees only with an expected \N, never with its placeholder.
// Hand-made results, so no TPC-H data is needed.
TEST(TpchSqliteAnswersTest, NullResultCellFails) {
    const Schema schema({Column("total", TypeId::DECIMAL), Column("name", TypeId::VARCHAR), Column("count", TypeId::BIGINT),
                         Column("day", TypeId::DATE)});
    // One row: the cells given, Value() for each NULL.
    const auto result = [&](std::vector<Value> cells) {
        QueryResult r{schema, {}, {}};
        r.tuples.emplace_back(std::move(cells), schema);
        return r;
    };
    const auto csv = [](std::vector<std::string> row) {
        test::CsvTable t;
        t.header = {"total", "name", "count", "day"};
        t.rows.push_back(std::move(row));
        return t;
    };
    const Value day = Value(std::string("1995-03-15")).CastTo(TypeId::DATE);
    const QueryResult filled = result({Value(0.0), Value(std::string("")), Value(int64_t{0}), day});
    EXPECT_EQ(test::AnswerDifference(filled, csv({"0.00", "", "0", "1995-03-15"}), {}, false), "");

    // Each NULL cell against its placeholder's text fails; against \N it agrees.
    const std::vector<std::string> placeholders = {"0.00", "", "0", "1995-03-15"};
    for (size_t c = 0; c < 4; ++c) {
        std::vector<Value> cells = {Value(0.0), Value(std::string("")), Value(int64_t{0}), day};
        cells[c] = Value();
        const QueryResult got = result(cells);
        ASSERT_TRUE(got.tuples[0].IsNull(static_cast<uint32_t>(c)));
        EXPECT_NE(test::AnswerDifference(got, csv(placeholders), {}, false), "") << "column " << c;
        std::vector<std::string> want = placeholders;
        want[c] = "\\N";
        EXPECT_EQ(test::AnswerDifference(got, csv(want), {}, false), "") << "column " << c;
        // A value never agrees with an expected \N.
        EXPECT_NE(test::AnswerDifference(filled, csv(want), {}, false), "") << "column " << c;
    }

    // Through the committed answer: a NULL in Q6's one cell fails.
    const Schema q6({Column("revenue", TypeId::DECIMAL)});
    QueryResult null_q6{q6, {}, {}};
    null_q6.tuples.emplace_back(std::vector<Value>{Value()}, q6);
    EXPECT_NE(test::SqliteAnswerDifference("Q6", null_q6), "");
}

}  // namespace shilmandb
