#include <gtest/gtest.h>
#include <string>
#include <unistd.h>

#include "engine/database.hpp"
#include "common/exception.hpp"
#include "integration/columnar_rows.hpp"

#include <algorithm>
#include <filesystem>
#include <set>

namespace shilmandb {

class EndToEndTest : public ::testing::Test {
protected:
    std::string test_file_;

    void SetUp() override {
        test_file_ = (std::filesystem::temp_directory_path() /
                      ("shilmandb_e2e_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(test_file_);
    }

    void TearDown() override {
        std::filesystem::remove(test_file_);
    }

    void LoadSimpleTable(Database& db, const std::string& name,
                         const Schema& schema,
                         const std::vector<std::vector<Value>>& rows) {
        test::LoadColumnarRows(db, name, schema, rows);
    }

    // Runs sql in the parallel executor.
    static QueryResult Run(Database& db, const std::string& sql) {
        return db.ExecuteSQL(sql, ExecutionMode::PARALLEL);
    }
};

// ---------------------------------------------------------------------------
// Basic SELECT
// ---------------------------------------------------------------------------

TEST_F(EndToEndTest, SimpleSelectStar) {
    Database db(test_file_);
    Schema schema({Column("id", TypeId::INTEGER),
                   Column("name", TypeId::VARCHAR),
                   Column("score", TypeId::INTEGER)});
    std::vector<std::vector<Value>> rows = {
        {Value(1), Value(std::string("alice")), Value(10)},
        {Value(2), Value(std::string("bob")),   Value(20)},
        {Value(3), Value(std::string("carol")), Value(30)}
    };
    LoadSimpleTable(db, "t", schema, rows);

    auto result = Run(db, "SELECT id, name, score FROM t");
    ASSERT_EQ(result.tuples.size(), 3u);
}

// ---------------------------------------------------------------------------
// WHERE filter
// ---------------------------------------------------------------------------

TEST_F(EndToEndTest, FilterQuery) {
    Database db(test_file_);
    Schema schema({Column("id", TypeId::INTEGER),
                   Column("score", TypeId::INTEGER)});
    std::vector<std::vector<Value>> rows = {
        {Value(1), Value(10)},
        {Value(2), Value(20)},
        {Value(3), Value(30)},
        {Value(4), Value(5)}
    };
    LoadSimpleTable(db, "t", schema, rows);

    auto result = Run(db, "SELECT id, score FROM t WHERE score > 15");
    ASSERT_EQ(result.tuples.size(), 2u);
    for (const auto& tuple : result.tuples) {
        auto score = tuple.GetValue(result.schema, 1).integer_;
        EXPECT_GT(score, 15);
    }
}

// ---------------------------------------------------------------------------
// JOIN
// ---------------------------------------------------------------------------

TEST_F(EndToEndTest, JoinQuery) {
    Database db(test_file_);
    Schema s1({Column("id", TypeId::INTEGER),
               Column("name", TypeId::VARCHAR)});
    Schema s2({Column("tid", TypeId::INTEGER),
               Column("val", TypeId::INTEGER)});

    std::vector<std::vector<Value>> rows1 = {
        {Value(1), Value(std::string("alice"))},
        {Value(2), Value(std::string("bob"))}
    };
    std::vector<std::vector<Value>> rows2 = {
        {Value(1), Value(100)},
        {Value(2), Value(200)},
        {Value(1), Value(150)}
    };
    LoadSimpleTable(db, "t1", s1, rows1);
    LoadSimpleTable(db, "t2", s2, rows2);

    auto result = Run(db,
        "SELECT t1.id, name, val FROM t1 JOIN t2 ON t1.id = t2.tid");
    ASSERT_EQ(result.tuples.size(), 3u);

    // Verify join pairings: collect all (id, val) pairs
    std::set<std::pair<int32_t, int32_t>> pairs;
    for (const auto& tuple : result.tuples) {
        auto id = tuple.GetValue(result.schema, 0).integer_;
        auto val = tuple.GetValue(result.schema, 2).integer_;
        pairs.insert({id, val});
    }
    // alice(1) matches val 100 and 150, bob(2) matches val 200
    EXPECT_EQ(pairs.count({1, 100}), 1u);
    EXPECT_EQ(pairs.count({1, 150}), 1u);
    EXPECT_EQ(pairs.count({2, 200}), 1u);
}

// ---------------------------------------------------------------------------
// GROUP BY with aggregates
// ---------------------------------------------------------------------------

TEST_F(EndToEndTest, AggregateQuery) {
    Database db(test_file_);
    Schema schema({Column("id", TypeId::INTEGER),
                   Column("val", TypeId::INTEGER)});
    std::vector<std::vector<Value>> rows = {
        {Value(1), Value(10)},
        {Value(1), Value(20)},
        {Value(2), Value(30)}
    };
    LoadSimpleTable(db, "t", schema, rows);

    auto result = Run(db,
        "SELECT id, COUNT(*), SUM(val) FROM t GROUP BY id");
    ASSERT_EQ(result.tuples.size(), 2u);

    // Groups come in hash order, so sort them by key; COUNT is a BIGINT
    std::sort(result.tuples.begin(), result.tuples.end(), [&](const Tuple& a, const Tuple& b) {
        return a.GetValue(result.schema, 0).integer_ < b.GetValue(result.schema, 0).integer_;
    });
    ASSERT_EQ(result.schema.GetColumn(1).type, TypeId::BIGINT);
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 0).integer_, 1);
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 1).bigint_, 2);
    EXPECT_DOUBLE_EQ(result.tuples[0].GetValue(result.schema, 2).decimal_, 30.0);

    EXPECT_EQ(result.tuples[1].GetValue(result.schema, 0).integer_, 2);
    EXPECT_EQ(result.tuples[1].GetValue(result.schema, 1).bigint_, 1);
    EXPECT_DOUBLE_EQ(result.tuples[1].GetValue(result.schema, 2).decimal_, 30.0);
}

// ---------------------------------------------------------------------------
// ORDER BY + LIMIT
// ---------------------------------------------------------------------------

TEST_F(EndToEndTest, OrderByAndLimit) {
    Database db(test_file_);
    Schema schema({Column("id", TypeId::INTEGER),
                   Column("score", TypeId::INTEGER)});
    std::vector<std::vector<Value>> rows;
    for (int i = 1; i <= 10; ++i) {
        rows.push_back({Value(i), Value(i * 10)});
    }
    LoadSimpleTable(db, "t", schema, rows);

    auto result = Run(db,
        "SELECT id, score FROM t ORDER BY score DESC LIMIT 3");
    ASSERT_EQ(result.tuples.size(), 3u);
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 1).integer_, 100);
    EXPECT_EQ(result.tuples[1].GetValue(result.schema, 1).integer_, 90);
    EXPECT_EQ(result.tuples[2].GetValue(result.schema, 1).integer_, 80);
}

// ---------------------------------------------------------------------------
// Error path
// ---------------------------------------------------------------------------

TEST_F(EndToEndTest, NonexistentTableThrows) {
    Database db(test_file_);
    EXPECT_THROW((void)Run(db, "SELECT id FROM nonexistent"), DatabaseException);
}

// ---------------------------------------------------------------------------
// Q10 shape: four-table implicit join with GROUP BY, ORDER BY DESC, LIMIT.
// Verifies implicit-join plumbing (18.4) end-to-end.
// ---------------------------------------------------------------------------
TEST_F(EndToEndTest, Q10ShapeOnSyntheticData) {
    Database db(test_file_);

    Schema customer_schema({
        Column("c_custkey", TypeId::INTEGER),
        Column("c_name", TypeId::VARCHAR),
        Column("c_nationkey", TypeId::INTEGER)
    });
    LoadSimpleTable(db, "customer", customer_schema, {
        {Value(1), Value(std::string("alice")), Value(10)},
        {Value(2), Value(std::string("bob")),   Value(20)}
    });

    Schema orders_schema({
        Column("o_orderkey", TypeId::INTEGER),
        Column("o_custkey", TypeId::INTEGER)
    });
    LoadSimpleTable(db, "orders", orders_schema, {
        {Value(100), Value(1)},
        {Value(101), Value(1)},
        {Value(102), Value(2)}
    });

    Schema lineitem_schema({
        Column("l_orderkey", TypeId::INTEGER),
        Column("l_price", TypeId::INTEGER)
    });
    LoadSimpleTable(db, "lineitem", lineitem_schema, {
        {Value(100), Value(5)},
        {Value(101), Value(7)},
        {Value(102), Value(3)}
    });

    Schema nation_schema({
        Column("n_nationkey", TypeId::INTEGER),
        Column("n_name", TypeId::VARCHAR)
    });
    LoadSimpleTable(db, "nation", nation_schema, {
        {Value(10), Value(std::string("US"))},
        {Value(20), Value(std::string("UK"))}
    });

    auto result = Run(db,
        "SELECT c_custkey, SUM(l_price) "
        "FROM customer, orders, lineitem, nation "
        "WHERE c_custkey = o_custkey "
        "AND l_orderkey = o_orderkey "
        "AND c_nationkey = n_nationkey "
        "GROUP BY c_custkey "
        "ORDER BY SUM(l_price) DESC "
        "LIMIT 1");

    ASSERT_EQ(result.tuples.size(), 1u);
    // alice should be top: 5 + 7 = 12; bob: 3
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 0).integer_, 1);
}

// ---------------------------------------------------------------------------
// CASE inside SUM, grouped by a second column. Q12 shape.
// ---------------------------------------------------------------------------
TEST_F(EndToEndTest, CaseInSumGroupedByKey) {
    Database db(test_file_);

    Schema schema({
        Column("mode", TypeId::VARCHAR),
        Column("priority", TypeId::VARCHAR)
    });
    LoadSimpleTable(db, "t", schema, {
        {Value(std::string("AIR")),  Value(std::string("URGENT"))},
        {Value(std::string("AIR")),  Value(std::string("URGENT"))},
        {Value(std::string("AIR")),  Value(std::string("LOW"))},
        {Value(std::string("RAIL")), Value(std::string("URGENT"))},
        {Value(std::string("RAIL")), Value(std::string("LOW"))},
        {Value(std::string("RAIL")), Value(std::string("LOW"))}
    });

    auto result = Run(db,
        "SELECT mode, "
        "SUM(CASE WHEN priority = 'URGENT' THEN 1 ELSE 0 END) "
        "FROM t GROUP BY mode ORDER BY mode");

    ASSERT_EQ(result.tuples.size(), 2u);
    // After ORDER BY mode: AIR (2 urgent), RAIL (1 urgent)
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 0).varchar_, "AIR");
    EXPECT_EQ(result.tuples[1].GetValue(result.schema, 0).varchar_, "RAIL");

    // SUM(CASE WHEN priority = 'URGENT' THEN 1 ELSE 0 END) is a SUM, so the
    // output column is DECIMAL per planner's aggregate-type rule.
    auto urgent_air = result.tuples[0].GetValue(result.schema, 1);
    auto urgent_rail = result.tuples[1].GetValue(result.schema, 1);
    ASSERT_EQ(urgent_air.type_, TypeId::DECIMAL);
    ASSERT_EQ(urgent_rail.type_, TypeId::DECIMAL);
    EXPECT_DOUBLE_EQ(urgent_air.decimal_, 2.0);
    EXPECT_DOUBLE_EQ(urgent_rail.decimal_, 1.0);
}

// ---------------------------------------------------------------------------
// Scan costs follow the storage
// ---------------------------------------------------------------------------
TEST(DatabaseScanCostsTest, FollowStorage) {
    const auto file = (std::filesystem::temp_directory_path() /
                       ("shilmandb_scan_costs_test_" + std::to_string(::getpid()) + ".db")).string();
    std::filesystem::remove(file);
    {
        Database db(file, 16);
        auto* dm = db.GetDiskManager();

        auto costs = db.GetScanCosts();
        EXPECT_DOUBLE_EQ(costs.seq_page_us, 0.6);
        EXPECT_DOUBLE_EQ(costs.random_page_us, 0.6);
        EXPECT_DOUBLE_EQ(costs.scan_row_us, 0.06);

        dm->SetReadPenalty(std::chrono::microseconds{100});
        EXPECT_DOUBLE_EQ(db.GetScanCosts().seq_page_us, 100.0);
        EXPECT_DOUBLE_EQ(db.GetScanCosts().random_page_us, 100.0);

        dm->SetReadPenalty(std::chrono::microseconds{0});
#ifdef __APPLE__
        dm->SetDirectIO(true);
        EXPECT_DOUBLE_EQ(db.GetScanCosts().seq_page_us, 50.0);
        dm->SetReadPenalty(std::chrono::microseconds{200});
        EXPECT_DOUBLE_EQ(db.GetScanCosts().seq_page_us, 200.0);
#else
        // No direct I/O off macOS, so just set the penalty the later checks expect.
        dm->SetReadPenalty(std::chrono::microseconds{200});
#endif

        db.SetScanCosts(ScanCosts::ForPageRead(7));
        EXPECT_DOUBLE_EQ(db.GetScanCosts().seq_page_us, 7.0);
        EXPECT_DOUBLE_EQ(db.GetScanCosts().random_page_us, 7.0);

        db.SetScanCosts(std::nullopt);
        EXPECT_DOUBLE_EQ(db.GetScanCosts().seq_page_us, 200.0);
    }
    std::filesystem::remove(file);
}

}  // namespace shilmandb
