#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/join_graph.hpp"
#include "planner/join_order_optimizer.hpp"
#include "planner/planner.hpp"
#include "tpch/tpch_workload.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

// One edge list per query level, read by column id: ON and WHERE joins alike,
// over TPC-H's SF=0.01 tables.
namespace shilmandb {
namespace {

// Cross-region revenue, with nation joined twice: bare ON names, qualified ON names, WHERE.
const std::string kBareOn =
    "SELECT SUM(l_extendedprice * (1 - l_discount)) AS revenue FROM lineitem JOIN supplier ON s_suppkey = l_suppkey "
    "JOIN nation sn ON sn.n_nationkey = s_nationkey JOIN orders ON o_orderkey = l_orderkey JOIN customer ON c_custkey = o_custkey "
    "JOIN nation cn ON cn.n_nationkey = c_nationkey WHERE sn.n_regionkey <> cn.n_regionkey";
const std::string kQualifiedOn =
    "SELECT SUM(l_extendedprice * (1 - l_discount)) AS revenue FROM lineitem JOIN supplier ON supplier.s_suppkey = lineitem.l_suppkey "
    "JOIN nation sn ON sn.n_nationkey = supplier.s_nationkey JOIN orders ON orders.o_orderkey = lineitem.l_orderkey "
    "JOIN customer ON customer.c_custkey = orders.o_custkey JOIN nation cn ON cn.n_nationkey = customer.c_nationkey "
    "WHERE sn.n_regionkey <> cn.n_regionkey";
const std::string kWhere =
    "SELECT SUM(l_extendedprice * (1 - l_discount)) AS revenue FROM lineitem, supplier, nation sn, orders, customer, nation cn "
    "WHERE s_suppkey = l_suppkey AND sn.n_nationkey = s_nationkey AND o_orderkey = l_orderkey AND c_custkey = o_custkey "
    "AND cn.n_nationkey = c_nationkey AND sn.n_regionkey <> cn.n_regionkey";

// Q5 with every join in a qualified ON.
const std::string kQ5QualifiedOn =
    "SELECT nation.n_name, SUM(lineitem.l_extendedprice * (1 - lineitem.l_discount)) AS revenue FROM customer "
    "JOIN orders ON customer.c_custkey = orders.o_custkey JOIN lineitem ON lineitem.l_orderkey = orders.o_orderkey "
    "JOIN supplier ON lineitem.l_suppkey = supplier.s_suppkey AND customer.c_nationkey = supplier.s_nationkey "
    "JOIN nation ON supplier.s_nationkey = nation.n_nationkey JOIN region ON nation.n_regionkey = region.r_regionkey "
    "WHERE region.r_name = 'ASIA' AND orders.o_orderdate >= DATE '1994-01-01' AND orders.o_orderdate < DATE '1995-01-01' "
    "GROUP BY nation.n_name ORDER BY revenue DESC";

// Q13's inner query: a LEFT join on bare names.
const std::string kQ13Inner =
    "SELECT c_custkey, COUNT(o_orderkey) FROM customer LEFT JOIN orders ON c_custkey = o_custkey "
    "AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey";

constexpr size_t kPoolPages = 4096;

class JoinEdgeListTest : public ::testing::Test {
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
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_join_edge_list_" + std::to_string(::getpid()) + ".db")).string();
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
        db_ = std::make_unique<Database>(file_, kPoolPages);
        for (const auto& td : tpch::TableDescs()) db_->LoadTable(td.name, td.schema, data_dir_ + td.tbl_file, LoadOptions{});
    }

    // A TPC-H query's text by tag.
    static std::string Query(const std::string& tag) {
        const auto query = tpch::FindQuery(tag);
        return query ? query->sql : "";
    }

    // The planner after planning sql, so its join report and edge list can be read.
    static Planner PlannedBy(Database& db, const std::string& sql, const QueryOptions& options = {}) {
        Planner planner = db.MakePlanner(options);
        (void)planner.Plan(std::move(*Parser(sql).Parse()));
        return planner;
    }

    // Each slot's catalog statistics, whole tables, as the learned model reads them.
    static std::vector<TableStats> WholeTableStats(Database& db, const JoinOrderInfo& info) {
        std::vector<TableStats> stats;
        for (const auto& name : info.tables) stats.push_back(db.GetCatalog()->GetTable(name)->stats);
        return stats;
    }

    // The query's one answer cell, as text.
    static std::string Answer(const std::string& sql) {
        const QueryResult result = db_->ExecuteSQL(sql);
        return result.tuples.empty() ? "no rows" : result.tuples[0].GetValue(result.schema, 0).ToString();
    }
};

std::unique_ptr<Database> JoinEdgeListTest::db_;
std::string JoinEdgeListTest::file_;
std::string JoinEdgeListTest::data_dir_;

}  // namespace

// A bare-name ON equality ties its tables as a qualified or WHERE one does.
TEST_F(JoinEdgeListTest, BareNameOnPlansAsQualifiedAndWhere) {
    const JoinOrderInfo where = db_->ExplainJoinOrder(kWhere);
    ASSERT_EQ(where.order.size(), 6U);
    EXPECT_EQ(where.edges, (std::vector<TableEdge>{{0, 1}, {0, 3}, {1, 2}, {2, 5}, {3, 4}, {4, 5}}));

    // A different order or edge list stops here, before running a blind six-table join.
    for (const std::string& sql : {kBareOn, kQualifiedOn}) {
        const JoinOrderInfo info = db_->ExplainJoinOrder(sql);
        ASSERT_EQ(info.order, where.order) << sql;
        ASSERT_EQ(info.edges, where.edges) << sql;
        EXPECT_EQ(info.est_step_rows, where.est_step_rows) << sql;
    }
    // Every step joins on a key, so no estimate is a product of whole tables.
    for (const double rows : where.est_step_rows) EXPECT_LT(rows, 1.0e6);

    EXPECT_EQ(Answer(kBareOn), Answer(kWhere));
    EXPECT_EQ(Answer(kQualifiedOn), Answer(kWhere));
}

// With every ON qualified, the planner's list by column id is the one the written
// qualifiers give: the same slots, column pairs in the same order, and connections.
TEST_F(JoinEdgeListTest, PlannerListMatchesClausesWhenQualified) {
    const JoinEdgeList by_id = PlannedBy(*db_, kQ5QualifiedOn).GetJoinEdges();
    const auto stmt = Parser(kQ5QualifiedOn).Parse();
    std::vector<TableRef> slots = stmt->from_clause;
    for (const auto& join : stmt->joins) slots.push_back(join.right_table);
    const JoinEdgeList by_name = JoinOrderOptimizer::EdgesFromClauses(slots, stmt->joins);

    ASSERT_EQ(by_id.equi.size(), 6U);
    ASSERT_EQ(by_id.equi.size(), by_name.equi.size());
    for (size_t i = 0; i < by_id.equi.size(); ++i) {
        EXPECT_EQ(by_id.equi[i].slot_a, by_name.equi[i].slot_a) << i;
        EXPECT_EQ(by_id.equi[i].slot_b, by_name.equi[i].slot_b) << i;
        EXPECT_EQ(by_id.equi[i].column_pairs, by_name.equi[i].column_pairs) << i;
    }
    EXPECT_EQ(by_id.connections, by_name.connections);
    EXPECT_EQ(by_id.connections, (std::vector<TableEdge>{{0, 1}, {0, 3}, {1, 2}, {2, 3}, {3, 4}, {4, 5}}));
}

// A conjunct reading three tables ties none of them; it waits for the last.
TEST_F(JoinEdgeListTest, ThreeSlotConjunctIsNoEdge) {
    const std::vector<TableEdge> two_slot = {{0, 1}, {0, 2}};
    const JoinOrderInfo on = db_->ExplainJoinOrder(
        "SELECT COUNT(*) FROM nation n JOIN region r ON n.n_regionkey = r.r_regionkey "
        "JOIN supplier s ON s.s_nationkey = n.n_nationkey AND s.s_suppkey = n.n_nationkey + r.r_regionkey");
    EXPECT_EQ(on.edges, two_slot);

    const JoinOrderInfo where = db_->ExplainJoinOrder(
        "SELECT COUNT(*) FROM nation n, region r, supplier s WHERE n.n_regionkey = r.r_regionkey "
        "AND s.s_nationkey = n.n_nationkey AND s.s_suppkey = n.n_nationkey + r.r_regionkey");
    EXPECT_EQ(where.edges, two_slot);
}

// Joins written in WHERE reach the learned model's pair features.
TEST_F(JoinEdgeListTest, FeaturesSeeWhereJoins) {
    {
        // orders 0, lineitem 1: o_orderkey = l_orderkey.
        const Planner planner = PlannedBy(*db_, Query("Q12"));
        const auto f = JoinOrderOptimizer::BuildFeatureVector(WholeTableStats(*db_, planner.GetJoinOrderInfo()), planner.GetJoinEdges());
        EXPECT_EQ(f[18], 1.0f);
        EXPECT_GT(f[19], 0.0f);
        EXPECT_LE(f[19], 1.0f);
    }
    {
        // customer, orders, lineitem, nation: pairs (0, 1), (0, 3) and (1, 2).
        const Planner planner = PlannedBy(*db_, Query("Q10"));
        const auto f = JoinOrderOptimizer::BuildFeatureVector(WholeTableStats(*db_, planner.GetJoinOrderInfo()), planner.GetJoinEdges());
        EXPECT_EQ(f[18], 1.0f);
        EXPECT_EQ(f[22], 1.0f);
        EXPECT_EQ(f[28], 1.0f);
        for (const int unjoined : {20, 24, 26, 30, 32}) EXPECT_EQ(f[unjoined], 0.0f) << unjoined;
    }
}

// The LEFT join's key equality counts in its step's estimate: no table product.
TEST_F(JoinEdgeListTest, Q13InnerLeftJoinEstimate) {
    const JoinOrderInfo info = db_->ExplainJoinOrder(kQ13Inner);
    ASSERT_EQ(info.est_step_rows.size(), 2U);
    EXPECT_LT(info.est_step_rows[1], 100000.0);
    // A LEFT join keeps every customer.
    EXPECT_GE(info.est_step_rows[1], info.est_step_rows[0]);
    EXPECT_EQ(info.edges, (std::vector<TableEdge>{{0, 1}}));
}

// An equality written twice, in ON or again in WHERE, estimates as one.
TEST_F(JoinEdgeListTest, RepeatedEqualityCountsOnce) {
    const std::string once = "SELECT COUNT(*) FROM nation JOIN region ON n_regionkey = r_regionkey";
    const JoinOrderInfo want = db_->ExplainJoinOrder(once);
    ASSERT_EQ(want.est_step_rows.size(), 2U);
    EXPECT_EQ(want.est_step_rows.back(), 25.0);

    for (const std::string sql : {"SELECT COUNT(*) FROM nation JOIN region ON nation.n_regionkey = region.r_regionkey AND nation.n_regionkey = region.r_regionkey",
                                  "SELECT COUNT(*) FROM nation JOIN region ON n_regionkey = r_regionkey AND r_regionkey = n_regionkey",
                                  "SELECT COUNT(*) FROM nation JOIN region ON n_regionkey = r_regionkey WHERE n_regionkey = r_regionkey",
                                  "SELECT COUNT(*) FROM nation, region WHERE n_regionkey = r_regionkey AND r_regionkey = n_regionkey"}) {
        const JoinOrderInfo info = db_->ExplainJoinOrder(sql);
        EXPECT_EQ(info.est_step_rows, want.est_step_rows) << sql;
        EXPECT_EQ(PlannedBy(*db_, sql).GetJoinEdges().equi.at(0).column_pairs.size(), 1U) << sql;
        EXPECT_EQ(Answer(sql), Answer(once)) << sql;
    }
}

#ifdef SHILMANDB_HAS_LIBTORCH
// Comma joins have edges, so the 1.5x cost rule alone judges the model's order.
TEST_F(JoinEdgeListTest, CommaJoinsJudgedByCostOnly) {
    db_.reset();
    {
        Database db(file_, kPoolPages, EvictionPolicyKind::LRU, "", JOIN_MODEL_PATH);
        QueryOptions classical_options;
        classical_options.use_learned_join = false;

        for (const std::string tag : {"Q10", "Q12", "Q14", "Q19"}) {
            const Planner planner = PlannedBy(db, Query(tag));
            const JoinOrderInfo& info = planner.GetJoinOrderInfo();
            const JoinEdgeList& edges = planner.GetJoinEdges();
            ASSERT_FALSE(info.model_order.empty()) << tag;
            EXPECT_EQ(info.edges, edges.connections) << tag;
            EXPECT_TRUE(IsConnectedOrder(info.model_order, edges.connections)) << tag;

            // The statistics the search priced: each table's, with its filtered rows.
            std::vector<TableStats> stats = WholeTableStats(db, info);
            for (size_t i = 0; i < stats.size(); ++i) stats[i].row_count = static_cast<uint64_t>(info.est_scan_rows[i]);

            const std::vector<int> classical = db.ExplainJoinOrder(Query(tag), classical_options).order;
            EXPECT_EQ(classical, JoinOrderOptimizer::FindBestOrder(stats, edges)) << tag;

            const bool cheap = JoinOrderOptimizer::EstimateCost(info.model_order, stats, edges) <= 1.5 * JoinOrderOptimizer::EstimateCost(classical, stats, edges);
            EXPECT_EQ(info.source == JoinOrderSource::LEARNED, cheap) << tag;
            EXPECT_EQ(info.order, cheap ? info.model_order : classical) << tag;
        }
    }
    db_ = std::make_unique<Database>(file_, kPoolPages);
}
#endif

}  // namespace shilmandb
