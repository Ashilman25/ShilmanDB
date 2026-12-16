#include <gtest/gtest.h>
#include <string>
#include <unistd.h>
#include "planner/planner.hpp"
#include "planner/join_graph.hpp"
#include "parser/parser.hpp"
#include "catalog/catalog.hpp"
#include "buffer/buffer_pool_manager.hpp"
#include "buffer/lru_eviction_policy.hpp"
#include "storage/disk_manager.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include "planner/plan_dump.hpp"
#include "reference/reference.hpp"
#include "tpch/tpch_workload.hpp"
#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace shilmandb {

class PlannerTest : public ::testing::Test {
protected:
    std::string test_file_;

    void SetUp() override {
        test_file_ = (std::filesystem::temp_directory_path() /
                      ("shilmandb_planner_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(test_file_);
    }

    void TearDown() override {
        std::filesystem::remove(test_file_);
    }

    struct BPMBundle {
        std::unique_ptr<DiskManager> disk_manager;
        std::unique_ptr<BufferPoolManager> bpm;
    };

    static BPMBundle MakeBPM(const std::string& path, size_t pool_size = 1000) {
        auto dm = std::make_unique<DiskManager>(path);
        auto eviction = std::make_unique<LRUEvictionPolicy>(pool_size);
        auto bpm = std::make_unique<BufferPoolManager>(
            pool_size, dm.get(), std::move(eviction));
        return {std::move(dm), std::move(bpm)};
    }
};

TEST_F(PlannerTest, SingleTableScan) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("id", TypeId::INTEGER),
        Column("name", TypeId::VARCHAR)
    }));

    Parser parser("SELECT * FROM t");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Root: Projection
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    EXPECT_EQ(plan->output_schema.GetColumnCount(), 2u);
    EXPECT_EQ(plan->output_schema.GetColumn(0).name, "id");
    EXPECT_EQ(plan->output_schema.GetColumn(1).name, "name");

    // Child: SeqScan
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::SEQ_SCAN);
    auto* scan = dynamic_cast<SeqScanPlanNode*>(plan->children[0].get());
    ASSERT_NE(scan, nullptr);
    EXPECT_EQ(scan->table_name, "t");
}

TEST_F(PlannerTest, UnknownTableThrows) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    Parser parser("SELECT * FROM nonexistent");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    EXPECT_THROW((void)planner.Plan(std::move(*stmt)), DatabaseException);
}

TEST_F(PlannerTest, FilterPushdown) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM t WHERE x > 5");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> Filter -> SeqScan
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::FILTER);

    auto* filter = dynamic_cast<FilterPlanNode*>(plan->children[0].get());
    ASSERT_NE(filter, nullptr);
    ASSERT_NE(filter->predicate, nullptr);

    ASSERT_EQ(filter->children.size(), 1u);
    ASSERT_EQ(filter->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, MultiPredicateAND) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM t WHERE x > 5 AND y < 10");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> Filter -> SeqScan
    // Both predicates should be pushed down to the same table
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::FILTER);

    auto* filter = dynamic_cast<FilterPlanNode*>(plan->children[0].get());
    ASSERT_NE(filter, nullptr);
    // Combined predicate should be an AND node
    auto* and_pred = dynamic_cast<BinaryOp*>(filter->predicate.get());
    ASSERT_NE(and_pred, nullptr);
    EXPECT_EQ(and_pred->op, BinaryOp::Op::AND);

    ASSERT_EQ(filter->children.size(), 1u);
    EXPECT_EQ(filter->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, TwoTableHashJoin) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("a", Schema({
        Column("id", TypeId::INTEGER),
        Column("val", TypeId::INTEGER)
    }));
    (void)catalog.CreateTable("b", Schema({
        Column("id", TypeId::INTEGER),
        Column("aid", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM a JOIN b ON a.id = b.aid");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> HashJoin(SeqScan, SeqScan)
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    EXPECT_EQ(plan->output_schema.GetColumnCount(), 4u);

    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::HASH_JOIN);

    auto* join = dynamic_cast<HashJoinPlanNode*>(plan->children[0].get());
    ASSERT_NE(join, nullptr);
    ASSERT_NE(join->join_predicate, nullptr);

    ASSERT_EQ(join->children.size(), 2u);
    EXPECT_EQ(join->children[0]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(join->children[1]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, ThreeTableJoinOrder) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    // Create 3 tables with deliberately skewed sizes
    auto* ta = catalog.CreateTable("a", Schema({
        Column("id", TypeId::INTEGER),
        Column("val", TypeId::INTEGER)
    }));
    auto* tb = catalog.CreateTable("b", Schema({
        Column("id", TypeId::INTEGER),
        Column("aid", TypeId::INTEGER)
    }));
    auto* tc = catalog.CreateTable("c", Schema({
        Column("id", TypeId::INTEGER),
        Column("bid", TypeId::INTEGER)
    }));

    // Manually set stats (UpdateTableStats requires actual rows)
    ta->stats.row_count = 1000;
    ta->stats.distinct_counts["id"] = 1000;
    ta->stats.distinct_counts["val"] = 500;

    tb->stats.row_count = 10;
    tb->stats.distinct_counts["id"] = 10;
    tb->stats.distinct_counts["aid"] = 10;

    tc->stats.row_count = 100;
    tc->stats.distinct_counts["id"] = 100;
    tc->stats.distinct_counts["bid"] = 10;

    Parser parser("SELECT * FROM a JOIN b ON a.id = b.aid JOIN c ON b.id = c.bid");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Should be Projection -> HashJoin -> HashJoin at root
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::HASH_JOIN);

    // The optimizer should start with the smallest table (b, 10 rows)
    // Verify we get a two-level join tree
    auto* outer_join = dynamic_cast<HashJoinPlanNode*>(plan->children[0].get());
    ASSERT_NE(outer_join, nullptr);
    ASSERT_EQ(outer_join->children.size(), 2u);

    // One child should be a HashJoin (the inner join of two tables)
    // The other should be a SeqScan
    bool has_inner_join = outer_join->children[0]->type == PlanNodeType::HASH_JOIN ||
                          outer_join->children[1]->type == PlanNodeType::HASH_JOIN;
    EXPECT_TRUE(has_inner_join);
}

TEST_F(PlannerTest, AggregateGroupBy) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    Parser parser("SELECT x, COUNT(*) FROM t GROUP BY x");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> Aggregate -> SeqScan
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::AGGREGATE);

    auto* agg = dynamic_cast<AggregatePlanNode*>(plan->children[0].get());
    ASSERT_NE(agg, nullptr);
    EXPECT_EQ(agg->group_by_exprs.size(), 1u);
    EXPECT_EQ(agg->aggregate_funcs.size(), 1u);
    EXPECT_EQ(agg->aggregate_funcs[0], Aggregate::Func::COUNT);

    // Output schema: group-by col (x, INTEGER) + aggregate (count_star, BIGINT)
    EXPECT_EQ(agg->output_schema.GetColumnCount(), 2u);
    EXPECT_EQ(agg->output_schema.GetColumn(0).name, "x");
    EXPECT_EQ(agg->output_schema.GetColumn(0).type, TypeId::INTEGER);
    EXPECT_EQ(agg->output_schema.GetColumn(1).name, "count_star");
    EXPECT_EQ(agg->output_schema.GetColumn(1).type, TypeId::BIGINT);

    ASSERT_EQ(agg->children.size(), 1u);
    EXPECT_EQ(agg->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, GroupByWithoutAggregates) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    Parser parser("SELECT x FROM t GROUP BY x");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> Aggregate -> SeqScan
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::AGGREGATE);

    auto* agg = dynamic_cast<AggregatePlanNode*>(plan->children[0].get());
    ASSERT_NE(agg, nullptr);
    EXPECT_EQ(agg->group_by_exprs.size(), 1u);
    EXPECT_EQ(agg->aggregate_funcs.size(), 0u);  // no aggregates
}

TEST_F(PlannerTest, HavingFilter) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    const std::string sql = "SELECT x, COUNT(*) FROM t GROUP BY x HAVING COUNT(*) > 1";
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*Parser(sql).Parse()));

    // Projection -> Filter (HAVING) -> Aggregate -> SeqScan
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::FILTER);

    auto* having = dynamic_cast<FilterPlanNode*>(plan->children[0].get());
    ASSERT_NE(having, nullptr);
    ASSERT_NE(having->predicate, nullptr);
    // HAVING's COUNT(*) is the select list's: one aggregate, read as a column.
    const auto* gt = dynamic_cast<const BinaryOp*>(having->predicate.get());
    ASSERT_NE(gt, nullptr);
    EXPECT_NE(dynamic_cast<const ColumnRef*>(gt->left.get()), nullptr);
    EXPECT_EQ(static_cast<const AggregatePlanNode&>(*having->children[0]).aggregate_funcs.size(), 1u);

    ASSERT_EQ(having->children.size(), 1u);
    ASSERT_EQ(having->children[0]->type, PlanNodeType::AGGREGATE);

    ASSERT_EQ(having->children[0]->children.size(), 1u);
    EXPECT_EQ(having->children[0]->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, NestedLoopJoinNonEqui) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("a", Schema({
        Column("id", TypeId::INTEGER),
        Column("val", TypeId::INTEGER)
    }));
    (void)catalog.CreateTable("b", Schema({
        Column("id", TypeId::INTEGER),
        Column("val", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM a JOIN b ON a.val > b.val");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> NestedLoopJoin(SeqScan, SeqScan)
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::NESTED_LOOP_JOIN);

    auto* nlj = dynamic_cast<NestedLoopJoinPlanNode*>(plan->children[0].get());
    ASSERT_NE(nlj, nullptr);
    ASSERT_NE(nlj->predicate, nullptr);

    ASSERT_EQ(nlj->children.size(), 2u);
    EXPECT_EQ(nlj->children[0]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(nlj->children[1]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, OrderByAndLimit) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM t ORDER BY x LIMIT 10");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Limit -> Sort -> Projection -> SeqScan
    ASSERT_EQ(plan->type, PlanNodeType::LIMIT);
    auto* limit = dynamic_cast<LimitPlanNode*>(plan.get());
    ASSERT_NE(limit, nullptr);
    EXPECT_EQ(limit->limit, 10);

    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::SORT);

    auto* sort = dynamic_cast<SortPlanNode*>(plan->children[0].get());
    ASSERT_NE(sort, nullptr);
    ASSERT_EQ(sort->order_by.size(), 1u);
    EXPECT_TRUE(sort->order_by[0].ascending);

    ASSERT_EQ(sort->children.size(), 1u);
    EXPECT_EQ(sort->children[0]->type, PlanNodeType::PROJECTION);

    ASSERT_EQ(sort->children[0]->children.size(), 1u);
    EXPECT_EQ(sort->children[0]->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, LimitOnly) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM t LIMIT 5");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Limit -> Projection -> SeqScan (no Sort)
    ASSERT_EQ(plan->type, PlanNodeType::LIMIT);
    auto* limit = dynamic_cast<LimitPlanNode*>(plan.get());
    ASSERT_NE(limit, nullptr);
    EXPECT_EQ(limit->limit, 5);

    ASSERT_EQ(plan->children.size(), 1u);
    EXPECT_EQ(plan->children[0]->type, PlanNodeType::PROJECTION);
}

TEST_F(PlannerTest, NoWhereNoJoins) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("a", TypeId::INTEGER),
        Column("b", TypeId::VARCHAR),
        Column("c", TypeId::DECIMAL)
    }));

    Parser parser("SELECT a, b FROM t");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> SeqScan, projected to 2 columns
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    EXPECT_EQ(plan->output_schema.GetColumnCount(), 2u);
    EXPECT_EQ(plan->output_schema.GetColumn(0).name, "a");
    EXPECT_EQ(plan->output_schema.GetColumn(1).name, "b");
    EXPECT_EQ(plan->output_schema.GetColumn(0).type, TypeId::INTEGER);
    EXPECT_EQ(plan->output_schema.GetColumn(1).type, TypeId::VARCHAR);

    ASSERT_EQ(plan->children.size(), 1u);
    EXPECT_EQ(plan->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, BareAggregateNoGroupBy) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("x", TypeId::INTEGER),
        Column("y", TypeId::INTEGER)
    }));

    Parser parser("SELECT COUNT(*) FROM t");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> Aggregate -> SeqScan
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::AGGREGATE);

    auto* agg = dynamic_cast<AggregatePlanNode*>(plan->children[0].get());
    ASSERT_NE(agg, nullptr);
    EXPECT_EQ(agg->group_by_exprs.size(), 0u);  // no GROUP BY
    EXPECT_EQ(agg->aggregate_funcs.size(), 1u);
    EXPECT_EQ(agg->aggregate_funcs[0], Aggregate::Func::COUNT);

    ASSERT_EQ(agg->children.size(), 1u);
    EXPECT_EQ(agg->children[0]->type, PlanNodeType::SEQ_SCAN);
}

TEST_F(PlannerTest, CompoundEquiJoinUsesHashJoin) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("a", Schema({
        Column("id", TypeId::INTEGER),
        Column("code", TypeId::INTEGER)
    }));
    (void)catalog.CreateTable("b", Schema({
        Column("id", TypeId::INTEGER),
        Column("code", TypeId::INTEGER)
    }));

    Parser parser("SELECT * FROM a JOIN b ON a.id = b.id AND a.code = b.code");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Projection -> HashJoin (not NestedLoopJoin)
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::HASH_JOIN);

    auto* join = dynamic_cast<HashJoinPlanNode*>(plan->children[0].get());
    ASSERT_NE(join, nullptr);
    ASSERT_NE(join->join_predicate, nullptr);

    // The predicate root should be AND
    auto* and_pred = dynamic_cast<BinaryOp*>(join->join_predicate.get());
    ASSERT_NE(and_pred, nullptr);
    EXPECT_EQ(and_pred->op, BinaryOp::Op::AND);
}

TEST_F(PlannerTest, EmptyFromClauseThrows) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    // Construct a SelectStatement with empty from_clause directly
    SelectStatement stmt;
    auto item = SelectItem();
    item.expr = std::make_unique<StarExpr>();
    stmt.select_list.push_back(std::move(item));

    Planner planner(&catalog);
    EXPECT_THROW((void)planner.Plan(std::move(stmt)), DatabaseException);
}

TEST_F(PlannerTest, IndexScanWhenSelective) {
    // An index needs a table with storage: an empty columnar one, stats set by hand.
    Database db(test_file_);
    Catalog& catalog = *db.GetCatalog();

    auto* ti = test::EmptyColumnarTable(db, "t", Schema({Column("id", TypeId::INTEGER)}));
    ASSERT_NE(ti, nullptr);
    ASSERT_NE(catalog.CreateIndex("idx_t_id", "t", "id"), nullptr);
    ti->stats.row_count = 1'000'000;
    ti->stats.distinct_counts["id"] = 10'000;

    Parser parser("SELECT * FROM t WHERE id = 42");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::INDEX_SCAN);

    auto* scan = dynamic_cast<IndexScanPlanNode*>(plan->children[0].get());
    ASSERT_NE(scan, nullptr);
    EXPECT_EQ(scan->table_name, "t");
    EXPECT_EQ(scan->index_name, "idx_t_id");
    ASSERT_TRUE(scan->low_key.has_value());
    ASSERT_TRUE(scan->high_key.has_value());
    EXPECT_EQ(scan->low_key.value(),  Value(static_cast<int32_t>(42)));
    EXPECT_EQ(scan->high_key.value(), Value(static_cast<int32_t>(42)));
}

TEST_F(PlannerTest, IndexScanWithResidualFilter) {
    Database db(test_file_);
    Catalog& catalog = *db.GetCatalog();

    auto* ti = test::EmptyColumnarTable(db, "t", Schema({
        Column("id",    TypeId::INTEGER),
        Column("other", TypeId::INTEGER)
    }));
    ASSERT_NE(ti, nullptr);
    ASSERT_NE(catalog.CreateIndex("idx_t_id", "t", "id"), nullptr);
    ti->stats.row_count = 1'000'000;
    ti->stats.distinct_counts["id"]    = 10'000;
    ti->stats.distinct_counts["other"] = 100;

    Parser parser("SELECT * FROM t WHERE id = 5 AND other > 7");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::FILTER);

    auto* filter = dynamic_cast<FilterPlanNode*>(plan->children[0].get());
    ASSERT_NE(filter, nullptr);
    ASSERT_EQ(filter->children.size(), 1u);
    ASSERT_EQ(filter->children[0]->type, PlanNodeType::INDEX_SCAN);

    auto* scan = dynamic_cast<IndexScanPlanNode*>(filter->children[0].get());
    ASSERT_NE(scan, nullptr);
    EXPECT_EQ(scan->index_name, "idx_t_id");
    ASSERT_TRUE(scan->low_key.has_value());
    ASSERT_TRUE(scan->high_key.has_value());
    EXPECT_EQ(scan->low_key.value(),  Value(static_cast<int32_t>(5)));
    EXPECT_EQ(scan->high_key.value(), Value(static_cast<int32_t>(5)));
}

// ---------------------------------------------------------------------------
// CASE output column type: CommonType fold across THEN/ELSE branches
// ---------------------------------------------------------------------------
TEST_F(PlannerTest, PlansCaseExpressionWithCommonType) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("t", Schema({
        Column("id", TypeId::INTEGER)
    }));

    // THEN = INTEGER literal 1, ELSE = DECIMAL literal 2.5.
    // Expected: CommonType(INTEGER, DECIMAL) = DECIMAL.
    Parser parser(
        "SELECT CASE WHEN id > 0 THEN 1 ELSE 2.5 END AS flag FROM t");
    auto stmt = parser.Parse();

    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->output_schema.GetColumnCount(), 1u);
    EXPECT_EQ(plan->output_schema.GetColumn(0).name, "flag");
    EXPECT_EQ(plan->output_schema.GetColumn(0).type, TypeId::DECIMAL);
}

// ---------------------------------------------------------------------------
// 18.4: Comma-separated FROM with a cross-table WHERE predicate lowers to a
// join plan with two scans under a single join node.
// ---------------------------------------------------------------------------
TEST_F(PlannerTest, CommaFromTwoTablesBuildsJoin) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("a", Schema({Column("x", TypeId::INTEGER)}));
    (void)catalog.CreateTable("b", Schema({Column("y", TypeId::INTEGER)}));

    Parser parser("SELECT * FROM a, b WHERE a.x = b.y");
    auto stmt = parser.Parse();
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    // Top is Projection -> Join -> { Scan(a), Scan(b) }.
    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);

    auto* join = plan->children[0].get();
    ASSERT_TRUE(join->type == PlanNodeType::HASH_JOIN ||
                join->type == PlanNodeType::NESTED_LOOP_JOIN);
    ASSERT_EQ(join->children.size(), 2u);
}

// ---------------------------------------------------------------------------
// 18.4: Self-join via aliases. Column references qualified by the alias
// resolve to the correct TableRef, producing a two-scan join plan.
// ---------------------------------------------------------------------------
TEST_F(PlannerTest, SelfJoinWithAliasesResolvesColumns) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("nation", Schema({
        Column("n_nationkey", TypeId::INTEGER),
        Column("n_name", TypeId::VARCHAR)
    }));

    Parser parser(
        "SELECT n1.n_name FROM nation n1, nation n2 "
        "WHERE n1.n_nationkey = n2.n_nationkey");
    auto stmt = parser.Parse();
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children.size(), 1u);

    auto* join = plan->children[0].get();
    ASSERT_TRUE(join->type == PlanNodeType::HASH_JOIN ||
                join->type == PlanNodeType::NESTED_LOOP_JOIN);
    ASSERT_EQ(join->children.size(), 2u);
}

// ---------------------------------------------------------------------------
// 18.4: Four-table implicit join (Q10 shape) produces a four-leaf join tree
// and consumes every cross-table WHERE conjunct as a join condition.
// ---------------------------------------------------------------------------
TEST_F(PlannerTest, FourTableImplicitJoinShape) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    (void)catalog.CreateTable("customer", Schema({
        Column("c_custkey", TypeId::INTEGER),
        Column("c_nationkey", TypeId::INTEGER)
    }));
    (void)catalog.CreateTable("orders", Schema({
        Column("o_orderkey", TypeId::INTEGER),
        Column("o_custkey", TypeId::INTEGER)
    }));
    (void)catalog.CreateTable("lineitem", Schema({
        Column("l_orderkey", TypeId::INTEGER)
    }));
    (void)catalog.CreateTable("nation", Schema({
        Column("n_nationkey", TypeId::INTEGER)
    }));

    Parser parser(
        "SELECT c_custkey FROM customer, orders, lineitem, nation "
        "WHERE c_custkey = o_custkey "
        "AND l_orderkey = o_orderkey "
        "AND c_nationkey = n_nationkey");
    auto stmt = parser.Parse();
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));

    ASSERT_NE(plan, nullptr);
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);

    // Walk the join tree and count SEQ_SCAN / INDEX_SCAN leaves.
    std::function<int(const PlanNode*)> count_leaves =
        [&](const PlanNode* node) -> int {
            if (!node) return 0;
            if (node->type == PlanNodeType::SEQ_SCAN ||
                node->type == PlanNodeType::INDEX_SCAN) {
                return 1;
            }
            int total = 0;
            for (const auto& child : node->children) {
                total += count_leaves(child.get());
            }
            return total;
        };

    EXPECT_EQ(count_leaves(plan.get()), 4);
}

// ---------------------------------------------------------------------------
// Filter-aware join row counts. Stats are set by hand on empty tables.
// ---------------------------------------------------------------------------
namespace {

// t1(a, x): 1,000 rows, x in 0..999.  t2(b): 500 rows.
void MakeFilterTables(Catalog& catalog) {
    auto* t1 = catalog.CreateTable("t1", Schema({Column("a", TypeId::INTEGER), Column("x", TypeId::INTEGER)}));
    auto* t2 = catalog.CreateTable("t2", Schema({Column("b", TypeId::INTEGER)}));
    ASSERT_NE(t1, nullptr);
    ASSERT_NE(t2, nullptr);
    t1->stats.row_count = 1000;
    t1->stats.distinct_counts["a"] = 500;
    t1->stats.min_max["x"] = {Value(int32_t{0}), Value(int32_t{999})};
    t2->stats.row_count = 500;
    t2->stats.distinct_counts["b"] = 500;
}

auto PlanAndInfo(Catalog& catalog, const std::string& sql) -> JoinOrderInfo {
    Parser parser(sql);
    auto stmt = parser.Parse();
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*stmt));
    EXPECT_NE(plan, nullptr);
    return planner.GetJoinOrderInfo();
}

}  // namespace

TEST_F(PlannerTest, RecordsFilteredScanRows) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    MakeFilterTables(catalog);

    const auto info = PlanAndInfo(catalog, "SELECT * FROM t1 JOIN t2 ON t1.a = t2.b WHERE t1.x < 100");

    ASSERT_EQ(info.est_scan_rows.size(), 2u);
    EXPECT_DOUBLE_EQ(info.est_scan_rows[0], 100.0);
    EXPECT_DOUBLE_EQ(info.est_scan_rows[1], 500.0);
    ASSERT_FALSE(info.est_step_rows.empty());
    EXPECT_DOUBLE_EQ(info.est_step_rows[0], info.est_scan_rows[info.order[0]]);
}

TEST_F(PlannerTest, FilterChangesJoinOrder) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    MakeFilterTables(catalog);

    const auto unfiltered = PlanAndInfo(catalog, "SELECT * FROM t1 JOIN t2 ON t1.a = t2.b");
    EXPECT_EQ(unfiltered.order, (std::vector<int>{1, 0}));

    const auto filtered = PlanAndInfo(catalog, "SELECT * FROM t1 JOIN t2 ON t1.a = t2.b WHERE t1.x < 100");
    EXPECT_EQ(filtered.order, (std::vector<int>{0, 1}));
}

TEST_F(PlannerTest, SingleTableRecordsFilteredRows) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    MakeFilterTables(catalog);

    const auto info = PlanAndInfo(catalog, "SELECT * FROM t1 WHERE x < 100");

    EXPECT_EQ(info.est_scan_rows, (std::vector<double>{100.0}));
    EXPECT_EQ(info.est_step_rows, (std::vector<double>{100.0}));
    EXPECT_DOUBLE_EQ(info.est_cost, 100.0);
}

TEST_F(PlannerTest, ImplicitJoinOrderHasNoCrossProduct) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());

    auto* n = catalog.CreateTable("n", Schema({Column("n_nk", TypeId::INTEGER)}));
    auto* c = catalog.CreateTable("c", Schema({Column("c_ck", TypeId::INTEGER), Column("c_nk", TypeId::INTEGER)}));
    auto* o = catalog.CreateTable("o", Schema({Column("o_ck", TypeId::INTEGER), Column("o_d", TypeId::INTEGER)}));
    ASSERT_NE(n, nullptr);
    ASSERT_NE(c, nullptr);
    ASSERT_NE(o, nullptr);
    n->stats.row_count = 25;
    c->stats.row_count = 1500;
    o->stats.row_count = 15000;
    o->stats.min_max["o_d"] = {Value(int32_t{0}), Value(int32_t{2405})};

    // o filters down to about 574 rows, so by row counts alone o would come before c.
    const auto info = PlanAndInfo(catalog,
        "SELECT * FROM n, c, o WHERE n_nk = c_nk AND c_ck = o_ck AND o_d < 92");

    EXPECT_TRUE(IsConnectedOrder(info.order, info.edges));
    EXPECT_EQ(info.order, (std::vector<int>{0, 1, 2}));
}

// Plans through the database's own planner, as ExecuteSQL does.
class DatabasePlanningTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() /
                 ("shilmandb_parallel_planning_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        ASSERT_NE(db_->GetCatalog()->CreateTable("lineitem", Schema({
            Column("l_returnflag", TypeId::VARCHAR),
            Column("l_quantity", TypeId::INTEGER)
        })), nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // The plan ExecuteSQL would run in this mode, running nothing.
    std::unique_ptr<PlanNode> PlanFor(const std::string& sql, ExecutionMode mode) const {
        QueryOptions options;
        options.mode = mode;
        return db_->MakePlanner(options).Plan(std::move(*Parser(sql).Parse()));
    }

    // The first node of this type, walking down first children.
    static const PlanNode* Find(const PlanNode* node, PlanNodeType type) {
        while (node != nullptr && node->type != type) node = node->children.empty() ? nullptr : node->children[0].get();
        return node;
    }
};

TEST_F(DatabasePlanningTest, CountIsBigintExceptInTheReference) {
    const std::string sql = "SELECT l_returnflag, COUNT(*) FROM lineitem GROUP BY l_returnflag";
    EXPECT_EQ(PlanFor(sql, ExecutionMode::PARALLEL)->output_schema.GetColumn(1).type, TypeId::BIGINT);
    EXPECT_EQ(reference::Plan(*db_, sql).plan->output_schema.GetColumn(1).type, TypeId::INTEGER);

    // The aggregate's own columns, an alias, an expression above one and a sort follow.
    const std::string more = "SELECT COUNT(l_quantity) AS n, COUNT(*) + 1, SUM(l_quantity), MIN(l_quantity) "
                             "FROM lineitem ORDER BY n";
    // The database's planner and the reference's.
    struct Planned {
        std::string what;
        TypeId count;
        std::unique_ptr<PlanNode> plan;
    };
    std::vector<Planned> plans;
    plans.push_back({"parallel", TypeId::BIGINT, PlanFor(more, ExecutionMode::PARALLEL)});
    plans.push_back({"reference", TypeId::INTEGER, reference::Plan(*db_, more).plan});
    for (const auto& [what, count, plan] : plans) {
        const std::vector<TypeId> want = {count, count, TypeId::DECIMAL, TypeId::INTEGER};
        ASSERT_EQ(plan->type, PlanNodeType::SORT) << what;
        ASSERT_EQ(plan->output_schema.GetColumnCount(), want.size()) << what;
        for (uint32_t c = 0; c < want.size(); ++c) EXPECT_EQ(plan->output_schema.GetColumn(c).type, want[c]) << what << " column " << c;

        const PlanNode* agg = Find(plan.get(), PlanNodeType::AGGREGATE);
        ASSERT_NE(agg, nullptr) << what;
        ASSERT_EQ(agg->output_schema.GetColumnCount(), want.size()) << what;
        for (uint32_t c = 0; c < want.size(); ++c) EXPECT_EQ(agg->output_schema.GetColumn(c).type, want[c]) << what << " column " << c;
    }
}

// ---------------------------------------------------------------------------
// NULL literals, nullable columns and the LEFT JOIN refusal.
// ---------------------------------------------------------------------------

TEST_F(PlannerTest, NullLiteralTakesTheOtherSidesType) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    (void)catalog.CreateTable("t", Schema({Column("x", TypeId::INTEGER), Column("d", TypeId::DECIMAL),
                                           Column("dt", TypeId::DATE)}));

    Parser parser("SELECT x + NULL, NULL + x, NULL * d, x = NULL, "
                  "CASE WHEN x > 1 THEN NULL ELSE d END, CASE WHEN x > 1 THEN dt ELSE NULL END, "
                  "CASE WHEN x > 1 THEN NULL WHEN x > 2 THEN x END, CASE WHEN x > 1 THEN NULL END FROM t");
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*parser.Parse()));

    const std::vector<TypeId> want = {TypeId::INTEGER, TypeId::INTEGER, TypeId::DECIMAL, TypeId::INTEGER,
                                      TypeId::DECIMAL, TypeId::DATE,    TypeId::INTEGER, TypeId::VARCHAR};
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->output_schema.GetColumnCount(), want.size());
    for (uint32_t c = 0; c < want.size(); ++c) {
        EXPECT_EQ(plan->output_schema.GetColumn(c).type, want[c]) << "column " << c;
        EXPECT_TRUE(plan->output_schema.GetColumn(c).nullable) << "column " << c;
    }
}

TEST_F(PlannerTest, SelectNullIsVarchar) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    (void)catalog.CreateTable("t", Schema({Column("x", TypeId::INTEGER)}));

    Parser parser("SELECT NULL, NULL AS n, x FROM t");
    Planner planner(&catalog);
    auto plan = planner.Plan(std::move(*parser.Parse()));

    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->output_schema.GetColumnCount(), 3u);
    for (uint32_t c = 0; c < 2; ++c) {
        EXPECT_EQ(plan->output_schema.GetColumn(c).type, TypeId::VARCHAR) << "column " << c;
        EXPECT_TRUE(plan->output_schema.GetColumn(c).nullable) << "column " << c;
    }
    EXPECT_EQ(plan->output_schema.GetColumn(1).name, "n");
    EXPECT_EQ(plan->output_schema.GetColumn(2).type, TypeId::INTEGER);
    EXPECT_FALSE(plan->output_schema.GetColumn(2).nullable);
}

namespace {

// The message a DatabaseException carries, or "no error".
std::string ErrorOf(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const DatabaseException& e) {
        return e.what();
    }
    return "no error";
}

}  // namespace

// The database's planner plans LEFT JOIN, searching the orders that keep it, and the executor runs it.
TEST_F(PlannerTest, DatabasePlannerPlansLeftJoin) {
    Database db(test_file_);
    test::LoadColumnarInts(db, "a", Schema({Column("k", TypeId::INTEGER)}), {{1}, {2}});
    test::LoadColumnarInts(db, "b", Schema({Column("j", TypeId::INTEGER)}), {{1}});
    test::LoadColumnarInts(db, "c", Schema({Column("m", TypeId::INTEGER)}), {{2}});

    const std::string refused = "LEFT JOIN isn't supported yet";
    struct Case {
        std::string sql;
        std::vector<int> written;
        std::vector<std::string> rows;  // sorted, cells joined by '|'
    };
    const std::vector<Case> cases = {
        {"SELECT * FROM a LEFT JOIN b ON a.k = b.j", {0, 1}, {"1|1", "2|NULL"}},
        {"SELECT k FROM a LEFT OUTER JOIN b ON k = j", {0, 1}, {"1", "2"}},
        {"SELECT k FROM a JOIN b ON k = j LEFT JOIN c ON k = m", {0, 1, 2}, {"1"}},
    };
    // A result's rows as text, NULL cells as NULL, sorted.
    const auto rows_of = [](const QueryResult& r) {
        std::vector<std::string> rows;
        for (const Tuple& t : r.tuples) {
            std::string row;
            for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + (t.IsNull(c) ? "NULL" : t.GetValue(r.schema, c).ToString());
            rows.push_back(row);
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    for (const auto& c : cases) {
        const std::string& sql = c.sql;
        const std::vector<int>& written = c.written;
        // The search picks among the orders that keep the LEFT join (it used to keep the
        // written one, WRITTEN); with b the smallest it may start the three-table one.
        const JoinOrderInfo info = db.ExplainJoinOrder(sql);
        EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL) << sql;
        EXPECT_EQ(info.order.size(), written.size()) << sql;
        // The chosen order keeps the LEFT join; with two tables only the written one does.
        Planner planner = db.MakePlanner(QueryOptions{});
        (void)planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        EXPECT_EQ(planner.GetJoinOrderInfo().order, info.order) << sql;
        EXPECT_TRUE(IsValidOrder(info.order, planner.GetOrderRules())) << sql;
        if (written.size() == 2) EXPECT_EQ(info.order, written) << sql;

        // The frozen reference never meets one; the executor runs it.
        EXPECT_EQ(ErrorOf([&] { (void)reference::Plan(db, sql); }), refused) << sql;
        EXPECT_EQ(rows_of(db.ExecuteSQL(sql)), c.rows) << sql;

        // The written order, forced, counts as forced now and answers the same.
        QueryOptions forced;
        forced.forced_join_order = written;
        EXPECT_EQ(db.ExplainJoinOrder(sql, forced).source, JoinOrderSource::FORCED) << sql;
        EXPECT_EQ(rows_of(db.ExecuteSQL(sql, forced)), c.rows) << sql;
    }
    EXPECT_STREQ(ToString(JoinOrderSource::WRITTEN), "written");

    // An inner join still plans and runs.
    EXPECT_EQ(db.ExplainJoinOrder("SELECT * FROM a JOIN b ON a.k = b.j").order.size(), 2u);
    EXPECT_EQ(db.ExecuteSQL("SELECT * FROM a JOIN b ON a.k = b.j").tuples.size(), 1u);
}

// A planner built directly plans as the database's does: COUNT is BIGINT.
TEST_F(PlannerTest, DirectPlannerTypesCountAsBigint) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    (void)catalog.CreateTable("t", Schema({Column("x", TypeId::INTEGER)}));

    Planner planner(&catalog);
    const auto plan = planner.Plan(std::move(*Parser("SELECT COUNT(*) FROM t").Parse()));
    EXPECT_EQ(plan->output_schema.GetColumn(0).type, TypeId::BIGINT);
}

// A planner built directly refuses none of the shapes only the frozen reference refuses.
TEST_F(PlannerTest, DirectPlannerHasNoBareRefusals) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    (void)catalog.CreateTable("t", Schema({Column("a", TypeId::INTEGER), Column("k", TypeId::INTEGER)}));
    (void)catalog.CreateTable("u", Schema({Column("k", TypeId::INTEGER)}));

    for (const std::string sql : {"SELECT DISTINCT a FROM t", "SELECT * FROM t LEFT JOIN u ON t.k = u.k"}) {
        Planner planner(&catalog);
        EXPECT_EQ(ErrorOf([&] { (void)planner.Plan(std::move(*Parser(sql).Parse())); }), "no error") << sql;
    }
}

// ORDER BY a bare integer names a select position, and the database's planner sorts by it.
TEST_F(PlannerTest, OrderByPositionSorts) {
    Database db(test_file_);
    test::LoadColumnarInts(db, "t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER)}), {{1, 20}, {2, 10}, {3, 30}});
    const auto state_of = [](const std::function<void()>& fn) -> std::string {
        try {
            fn();
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    };

    for (const std::string sql : {"SELECT id FROM t ORDER BY 1 DESC", "SELECT id, k FROM t ORDER BY 2 DESC, 1", "SELECT id FROM t ORDER BY id, (1)"}) {
        EXPECT_EQ(state_of([&] { (void)db.ExplainJoinOrder(sql); }), "no error") << sql;
    }
    const QueryResult by_position = db.ExecuteSQL("SELECT id, k FROM t ORDER BY 2 DESC, 1");
    ASSERT_EQ(by_position.tuples.size(), 3u);
    EXPECT_EQ(by_position.tuples[0].GetValue(by_position.schema, 0).integer_, 3);
    EXPECT_EQ(by_position.tuples[2].GetValue(by_position.schema, 0).integer_, 2);

    // TRUE and FALSE aren't positions: as in Postgres, a non-integer constant is refused.
    for (const std::string sql : {"SELECT id FROM t ORDER BY true", "SELECT id, k FROM t ORDER BY k, false DESC", "SELECT id FROM t ORDER BY (TRUE)"}) {
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(sql); }), "42601 non-integer constant in ORDER BY") << sql;
        EXPECT_EQ(state_of([&] { (void)db.ExplainJoinOrder(sql); }), "42601 non-integer constant in ORDER BY") << sql;
    }
    const QueryResult not_true = db.ExecuteSQL("SELECT id FROM t ORDER BY NOT true, id DESC");
    ASSERT_EQ(not_true.tuples.size(), 3u);
    EXPECT_EQ(not_true.tuples[0].GetValue(not_true.schema, 0).integer_, 3);

    // A bad name comes first, as in Postgres, and other constant keys still sort.
    EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL("SELECT zz FROM t ORDER BY 1"); }), "42703 column \"zz\" does not exist");
    const QueryResult constant = db.ExecuteSQL("SELECT id, k FROM t ORDER BY 1 + 0, k DESC");
    ASSERT_EQ(constant.tuples.size(), 3u);
    EXPECT_EQ(constant.tuples[0].GetValue(constant.schema, 0).integer_, 3);
    EXPECT_EQ(constant.tuples[2].GetValue(constant.schema, 0).integer_, 2);
}

// The one-query shapes the database's planner builds, and the errors it gives on the way.
TEST_F(PlannerTest, OneQueryShapesPlan) {
    Database db(test_file_);
    test::LoadColumnarInts(db, "t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER)}), {{1, 20}, {2, 10}, {3, 30}});
    const auto state_of = [](const std::function<void()>& fn) -> std::string {
        try {
            fn();
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    };

    EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL("SELECT id FROM t LIMIT (2)"); }), "no error");
    EXPECT_EQ(state_of([&] { (void)db.ExplainJoinOrder("SELECT id FROM t LIMIT (2)"); }), "no error");

    // Paging answers; a column or a boolean is refused as Postgres does, while names resolve.
    const std::pair<std::string, std::string> paging[] = {
        {"SELECT id FROM t ORDER BY id OFFSET 1", "no error"},
        {"SELECT id FROM t ORDER BY id LIMIT 2 OFFSET 0 ROWS", "no error"},
        {"SELECT id FROM t ORDER BY id FETCH FIRST 2 ROWS ONLY", "no error"},
        {"SELECT id FROM t FETCH NEXT ROW ONLY", "no error"},
        {"SELECT id FROM t LIMIT ALL", "no error"},
        {"SELECT id FROM t LIMIT NULL", "no error"},
        {"SELECT id FROM t ORDER BY id LIMIT 1 + 1", "no error"},
        {"SELECT id FROM t LIMIT 1.5", "no error"},
        {"SELECT id FROM t LIMIT 99999999999999999999", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT -1", "2201W LIMIT must not be negative"},
        {"SELECT id FROM t LIMIT k", "42P10 argument of LIMIT must not contain variables"},
        {"SELECT id FROM t LIMIT true", "42804 argument of LIMIT must be type bigint, not type boolean"},
        {"SELECT id FROM t ORDER BY id LIMIT FALSE", "42804 argument of LIMIT must be type bigint, not type boolean"},
    };
    for (const auto& c : paging) {
        const std::string& sql = c.first;
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(sql); }), c.second) << sql;
        EXPECT_EQ(state_of([&] { (void)db.ExplainJoinOrder(sql); }), c.second) << sql;
    }

    // DISTINCT, DISTINCT ON, NULLS FIRST / LAST and distinct aggregates answer.
    for (const std::string sql : {"SELECT COUNT(DISTINCT k) FROM t", "SELECT k, SUM(DISTINCT id) + 1 FROM t GROUP BY k",
                                  "SELECT k FROM t GROUP BY k HAVING COUNT(DISTINCT id) > 1", "SELECT k FROM t GROUP BY k ORDER BY MAX(DISTINCT id)",
                                  "SELECT DISTINCT id FROM t", "SELECT DISTINCT * FROM t ORDER BY id", "SELECT DISTINCT id + 1 FROM t ORDER BY id + 1",
                                  "SELECT DISTINCT id FROM t ORDER BY 1", "SELECT DISTINCT ON (k) id, k FROM t ORDER BY k", "SELECT DISTINCT ON (1) id, k FROM t",
                                  "SELECT id FROM t ORDER BY id NULLS FIRST", "SELECT id, k FROM t ORDER BY k, id DESC NULLS LAST"}) {
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(sql); }), "no error") << sql;
    }

    // A bad name comes first wherever names resolve.
    for (const std::string sql : {"SELECT DISTINCT zz FROM t", "SELECT COUNT(DISTINCT zz) FROM t", "SELECT id FROM t ORDER BY zz NULLS FIRST",
                                  "SELECT zz FROM t OFFSET 1", "SELECT zz FROM t LIMIT ALL", "SELECT DISTINCT ON (zz) id FROM t"}) {
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(sql); }), "42703 column \"zz\" does not exist") << sql;
    }

    // DISTINCT ON keys and DISTINCT's sort keys resolve with Postgres's errors.
    const std::pair<std::string, std::string> distinct_errors[] = {
        {"SELECT DISTINCT ON (zz) id FROM t", "42703 column \"zz\" does not exist"},
        {"SELECT DISTINCT ON (3) id, k FROM t", "42P10 DISTINCT ON position 3 is not in select list"},
        {"SELECT DISTINCT ON (true) id FROM t", "42601 non-integer constant in DISTINCT ON"},
        {"SELECT DISTINCT ON (x) id AS x, k AS x FROM t", "42702 DISTINCT ON \"x\" is ambiguous"},
        {"SELECT DISTINCT ON (k) id, k FROM t ORDER BY id", "42P10 SELECT DISTINCT ON expressions must match initial ORDER BY expressions"},
        {"SELECT DISTINCT k FROM t ORDER BY id", "42P10 for SELECT DISTINCT, ORDER BY expressions must appear in select list"},
    };
    for (const auto& c : distinct_errors) {
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(c.first); }), c.second) << c.first;
    }

    // agg(DISTINCT x) in a DISTINCT ON key answers in the database's planner.
    for (const std::string sql : {"SELECT DISTINCT ON (COUNT(DISTINCT id)) k FROM t GROUP BY k",
                                  "SELECT DISTINCT ON (k, SUM(DISTINCT id) + 1) k FROM t GROUP BY k ORDER BY k"}) {
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(sql); }), "no error") << sql;
        EXPECT_EQ(state_of([&] { (void)db.ExplainJoinOrder(sql); }), "no error") << sql;
    }

    // WITH TIES is a parse error. A query with no FROM answers.
    EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL("SELECT id FROM t ORDER BY id FETCH FIRST 1 ROWS WITH TIES"); }),
              "0A000 Parse error at line 1, column 49: WITH TIES isn't supported yet");
    for (const std::string sql : {"SELECT 1", "SELECT 1 + 2 AS x WHERE false", "SELECT COUNT(*)"}) {
        EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL(sql); }), "no error") << sql;
    }
    EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL("SELECT nope"); }), "42703 column \"nope\" does not exist");

    // What answers as before: LIMIT n, ALL, TRUE and FALSE.
    const auto count_of = [&](const std::string& sql) { return db.ExecuteSQL(sql).tuples.size(); };
    EXPECT_EQ(count_of("SELECT id FROM t ORDER BY id LIMIT 2"), 2u);
    EXPECT_EQ(count_of("SELECT id FROM t LIMIT 0"), 0u);
    EXPECT_EQ(count_of("SELECT id FROM t ORDER BY id LIMIT 3000000000"), 3u);
    EXPECT_EQ(count_of("SELECT ALL id FROM t"), 3u);
    EXPECT_EQ(count_of("SELECT id FROM t WHERE true"), 3u);
    EXPECT_EQ(count_of("SELECT id FROM t WHERE false"), 0u);
    EXPECT_EQ(count_of("SELECT id FROM t WHERE k > 15 AND TRUE"), 2u);

    // TRUE and FALSE answer through the reference too.
    for (const std::string sql : {"SELECT id FROM t WHERE true", "SELECT id FROM t WHERE false", "SELECT id FROM t WHERE k > 15 AND TRUE"}) {
        EXPECT_EQ(reference::RunQuery(db, sql).tuples.size(), db.ExecuteSQL(sql).tuples.size()) << sql;
    }
    EXPECT_EQ(reference::RunQuery(db, "SELECT id FROM t WHERE true").tuples.size(), 3u);
    EXPECT_EQ(reference::RunQuery(db, "SELECT id FROM t WHERE false").tuples.size(), 0u);

    // Any word is a column after a dot, as in Postgres.
    EXPECT_EQ(state_of([&] { (void)db.ExecuteSQL("SELECT t.distinct FROM t"); }), "42703 column t.distinct does not exist");
    const QueryResult counted = db.ExecuteSQL("SELECT COUNT(ALL k) FROM t");
    ASSERT_EQ(counted.tuples.size(), 1u);
    EXPECT_EQ(counted.tuples[0].GetValue(counted.schema, 0).bigint_, 3);

    // The reference keeps LIMIT n too.
    const auto plan = reference::Plan(db, "SELECT id FROM t LIMIT 3000000000").plan;
    ASSERT_EQ(plan->type, PlanNodeType::LIMIT);
    EXPECT_EQ(static_cast<const LimitPlanNode&>(*plan).limit, 3000000000);
}

// LIMIT and OFFSET fold to constants on one Limit node, as Postgres folds them:
// NULL and ALL are no limit, NULL no offset, decimals round half away from zero.
TEST_F(PlannerTest, PagingFoldsIntoTheLimitNode) {
    Database db(test_file_);
    test::LoadColumnarInts(db, "t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER)}), {{1, 20}, {2, 10}, {3, 30}});
    const auto plan_of = [&](const std::string& sql) {
        Planner planner = db.MakePlanner(QueryOptions{});
        return planner.Plan(std::move(*Parser(sql).Parse()));
    };
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

    // (sql, limit, offset, no limit)
    const std::tuple<std::string, int64_t, int64_t, bool> folded[] = {
        {"SELECT id FROM t ORDER BY id LIMIT 2 OFFSET 1", 2, 1, false},
        {"SELECT id FROM t ORDER BY id OFFSET 2", kMax, 2, true},
        {"SELECT id FROM t ORDER BY id LIMIT ALL OFFSET 2", kMax, 2, true},
        {"SELECT id FROM t ORDER BY id LIMIT NULL OFFSET 2 ROWS", kMax, 2, true},
        {"SELECT id FROM t LIMIT 1.5", 2, 0, false},
        {"SELECT id FROM t LIMIT 2.5 OFFSET 1.5", 3, 2, false},
        {"SELECT id FROM t LIMIT 2.4999", 2, 0, false},
        {"SELECT id FROM t LIMIT -0.4 OFFSET -0.4", 0, 0, false},
        {"SELECT id FROM t LIMIT 7 / 2", 3, 0, false},
        {"SELECT id FROM t LIMIT 7.0 / 2", 4, 0, false},
        {"SELECT id FROM t LIMIT 10 / 4.0", 3, 0, false},
        {"SELECT id FROM t LIMIT 5 / 2 * 1.0", 2, 0, false},
        {"SELECT id FROM t LIMIT 1.5 * 1.5", 2, 0, false},
        {"SELECT id FROM t LIMIT '3' OFFSET ' 4 '", 3, 4, false},
        {"SELECT id FROM t LIMIT '3' + 1", 4, 0, false},
        {"SELECT id FROM t LIMIT DATE '2024-03-01' - DATE '2024-02-28'", 2, 0, false},
        {"SELECT id FROM t LIMIT 3 OFFSET NULL", 3, 0, false},
        {"SELECT id FROM t LIMIT 3 OFFSET NULL + 1", 3, 0, false},
        {"SELECT id FROM t ORDER BY id FETCH FIRST 2 ROWS ONLY", 2, 0, false},
        {"SELECT id FROM t ORDER BY id OFFSET 1 ROW FETCH NEXT ROW ONLY", 1, 1, false},
        {"SELECT id FROM t ORDER BY id FETCH FIRST (1 + 1) ROWS ONLY", 2, 0, false},
        {"SELECT id FROM t OFFSET 3000000000", kMax, 3000000000, true},
        {"SELECT id FROM t LIMIT 9223372036854775807 OFFSET 9223372036854775807", kMax, kMax, false},
        {"SELECT id FROM t LIMIT 9223372036854775807.4", kMax, 0, false},
        {"SELECT id FROM t LIMIT 0.0000000000000000000000000000000000000000001", 0, 0, false},
        {"SELECT id FROM t LIMIT 2 + DATE '2024-01-03' - DATE '2024-01-01'", 4, 0, false},
        {"SELECT id FROM t LIMIT DATE '2024-01-01' + '3' * 1 - DATE '2024-01-01'", 3, 0, false},
        {"SELECT id FROM t LIMIT DATE '2024-01-01' + 1 * '3' - DATE '2024-01-01'", 3, 0, false},
        {"SELECT id FROM t LIMIT DATE '2024-01-01' + '3' - DATE '2024-01-01'", 3, 0, false},  // Postgres: 42725, a known gap
        {"SELECT id FROM t LIMIT -2147483648 + 2147483647 + 3", 2, 0, false},
    };
    for (const auto& [sql, limit, offset, no_limit] : folded) {
        const auto plan = plan_of(sql);
        ASSERT_EQ(plan->type, PlanNodeType::LIMIT) << sql;
        const auto& node = static_cast<const LimitPlanNode&>(*plan);
        EXPECT_EQ(node.limit, limit) << sql;
        EXPECT_EQ(node.offset, offset) << sql;
        EXPECT_EQ(node.no_limit, no_limit) << sql;
    }

    // Folding to no limit and no offset leaves no Limit node.
    for (const std::string sql : {"SELECT id FROM t ORDER BY id LIMIT ALL", "SELECT id FROM t ORDER BY id LIMIT NULL", "SELECT id FROM t ORDER BY id OFFSET 0",
                                  "SELECT id FROM t ORDER BY id OFFSET NULL", "SELECT id FROM t ORDER BY id LIMIT NULL OFFSET NULL",
                                  "SELECT id FROM t ORDER BY id FETCH FIRST NULL ROWS ONLY", "SELECT id FROM t ORDER BY id LIMIT NULL + 1 OFFSET 0.4"}) {
        EXPECT_EQ(plan_of(sql)->type, PlanNodeType::SORT) << sql;
    }
    EXPECT_EQ(plan_of("SELECT id FROM t LIMIT ALL")->type, PlanNodeType::PROJECTION);

    // The dump shows an offset and no limit only when there are;
    // LIMIT n reads as before.
    EXPECT_NE(test::DumpPlan(*plan_of("SELECT id FROM t ORDER BY id LIMIT 2 OFFSET 1")).find("| limit: 2\n| offset: 1\n  Sort\n"), std::string::npos);
    EXPECT_NE(test::DumpPlan(*plan_of("SELECT id FROM t ORDER BY id OFFSET 2")).find("| limit: ALL\n| offset: 2\n  Sort\n"), std::string::npos);
    const std::string plain = test::DumpPlan(*plan_of("SELECT id FROM t ORDER BY id LIMIT 2"));
    EXPECT_NE(plain.find("| limit: 2\n  Sort\n"), std::string::npos) << plain;
    EXPECT_EQ(plain.find("offset"), std::string::npos) << plain;

    // A hidden sort key: the offset rides the LIMIT between the projections, above the sort.
    const auto hidden = plan_of("SELECT id FROM t ORDER BY k LIMIT 1 OFFSET 1");
    ASSERT_EQ(hidden->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(hidden->children[0]->type, PlanNodeType::LIMIT);
    EXPECT_EQ(static_cast<const LimitPlanNode&>(*hidden->children[0]).offset, 1);
    EXPECT_EQ(hidden->children[0]->children[0]->type, PlanNodeType::SORT);
    const QueryResult page = db.ExecuteSQL("SELECT id FROM t ORDER BY k LIMIT 1 OFFSET 1");
    ASSERT_EQ(page.tuples.size(), 1u);
    EXPECT_EQ(page.tuples[0].GetValue(page.schema, 0).integer_, 1);
}

// LIMIT and OFFSET errors, with Postgres's codes and texts, in Postgres's order:
// names and types while names resolve, OFFSET first; values once the plan is built.
TEST_F(PlannerTest, PagingErrorsFollowPostgres) {
    Database db(test_file_);
    test::LoadColumnarInts(db, "t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER)}), {{1, 20}, {2, 10}, {3, 30}});
    const auto state_of = [&](const std::string& sql) -> std::string {
        try {
            (void)db.ExecuteSQL(sql);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    };

    const std::pair<std::string, std::string> cases[] = {
        {"SELECT id FROM t LIMIT -1", "2201W LIMIT must not be negative"},
        {"SELECT id FROM t LIMIT -0.5", "2201W LIMIT must not be negative"},
        {"SELECT id FROM t FETCH FIRST -1 ROWS ONLY", "2201W LIMIT must not be negative"},
        {"SELECT id FROM t LIMIT -2147483648", "2201W LIMIT must not be negative"},
        {"SELECT id FROM t OFFSET -1", "2201X OFFSET must not be negative"},
        {"SELECT id FROM t LIMIT -1 OFFSET -1", "2201X OFFSET must not be negative"},
        {"SELECT id FROM t LIMIT zz", "42703 column \"zz\" does not exist"},
        {"SELECT id FROM t LIMIT k", "42P10 argument of LIMIT must not contain variables"},
        {"SELECT id FROM t OFFSET k + 1", "42P10 argument of OFFSET must not contain variables"},
        {"SELECT id FROM t FETCH FIRST k ROWS ONLY", "42P10 argument of LIMIT must not contain variables"},
        {"SELECT id FROM t LIMIT CASE WHEN id = 1 THEN 2 ELSE 3 END", "42P10 argument of LIMIT must not contain variables"},
        {"SELECT id FROM t LIMIT true", "42804 argument of LIMIT must be type bigint, not type boolean"},
        {"SELECT id FROM t OFFSET 1 = 1", "42804 argument of OFFSET must be type bigint, not type boolean"},
        {"SELECT id FROM t LIMIT k IS NULL", "42804 argument of LIMIT must be type bigint, not type boolean"},
        {"SELECT id FROM t LIMIT DATE '2024-01-01'", "42804 argument of LIMIT must be type bigint, not type date"},
        {"SELECT id FROM t LIMIT CASE WHEN true THEN NULL END", "42804 argument of LIMIT must be type bigint, not type text"},
        {"SELECT id FROM t LIMIT COUNT(*)", "42803 aggregate functions are not allowed in LIMIT"},
        {"SELECT id FROM t OFFSET MAX(k)", "42803 aggregate functions are not allowed in OFFSET"},
        {"SELECT id FROM t LIMIT k OFFSET zz", "42703 column \"zz\" does not exist"},
        {"SELECT id FROM t OFFSET k LIMIT zz", "42P10 argument of OFFSET must not contain variables"},
        {"SELECT k FROM t GROUP BY id LIMIT k", "42P10 argument of LIMIT must not contain variables"},
        {"SELECT k FROM t GROUP BY id LIMIT -1", "42803 column \"t.k\" must appear in the GROUP BY clause or be used in an aggregate function"},
        {"SELECT id FROM t LIMIT 99999999999999999999", "22003 bigint out of range"},
        {"SELECT id FROM t OFFSET 99999999999999999999", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT 9223372036854775808", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT 9223372036854775807.5", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT 9223372036854775807 + 1", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT 2147483647 * 2", "22003 integer out of range"},
        {"SELECT id FROM t LIMIT '99999999999999999999'", "22003 value \"99999999999999999999\" is out of range for type bigint"},
        {"SELECT id FROM t LIMIT 1 / 0", "22012 division by zero"},
        {"SELECT id FROM t LIMIT 1.0 / 0", "22012 division by zero"},
        {"SELECT id FROM t LIMIT 1 / 0 OFFSET -1", "22012 division by zero"},
        {"SELECT id FROM t LIMIT 'x'", "22P02 invalid input syntax for type bigint: \"x\""},
        {"SELECT id FROM t OFFSET '2.5'", "22P02 invalid input syntax for type bigint: \"2.5\""},
        {"SELECT id FROM t LIMIT DATE '2024-01-01' * 2", "42883 operator does not exist: date * integer"},
        {"SELECT id FROM t LIMIT 1 + TRUE", "42883 operator does not exist: integer + boolean"},
        {"SELECT id FROM t LIMIT 3000000000 + TRUE", "42883 operator does not exist: bigint + boolean"},
        {"SELECT id FROM t LIMIT -9223372036854775808 + TRUE", "42883 operator does not exist: bigint + boolean"},
        {"SELECT id FROM t LIMIT -2147483648 + TRUE", "42883 operator does not exist: integer + boolean"},
        {"SELECT id FROM t OFFSET -2147483648 * 2", "22003 integer out of range"},
        {"SELECT id FROM t LIMIT k * 1.5 + DATE '2024-01-01'", "42883 operator does not exist: numeric + date"},
        {"SELECT id FROM t LIMIT -TRUE", "42883 operator does not exist: - boolean"},
        {"SELECT id FROM t LIMIT CASE WHEN true THEN '3' END + 1", "42883 operator does not exist: text + integer"},
        {"SELECT id FROM t LIMIT DATE '2024-01-01' + k", "42804 argument of LIMIT must be type bigint, not type date"},
        {"SELECT id FROM t LIMIT -2147483648 * 2", "22003 integer out of range"},
        {"SELECT id FROM t LIMIT -9223372036854775807 - 2", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT -9223372036854775808 * 1", "2201W LIMIT must not be negative"},
        {"SELECT id FROM t LIMIT 1000000000000000000000000000000000000000", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT 99999999999999999999 * 9999999999999999999.9", "22003 bigint out of range"},
        {"SELECT id FROM t LIMIT CASE WHEN 1 = 1 THEN 2 ELSE 3 END", "0A000 CASE in LIMIT isn't supported yet"},
        {"SELECT id FROM t OFFSET CASE WHEN 1 = 1 THEN 2 END", "0A000 CASE in OFFSET isn't supported yet"},
    };
    for (const auto& [sql, want] : cases) EXPECT_EQ(state_of(sql), want) << sql;
}

// With a LEFT join the search orders the joins around it, and its step never loses rows.
TEST_F(PlannerTest, LeftJoinOrderIsSearched) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    auto* big = catalog.CreateTable("big", Schema({Column("bk", TypeId::INTEGER), Column("bx", TypeId::INTEGER)}));
    auto* mid = catalog.CreateTable("mid", Schema({Column("mk", TypeId::INTEGER), Column("mx", TypeId::INTEGER)}));
    auto* tiny = catalog.CreateTable("tiny", Schema({Column("tk", TypeId::INTEGER)}));
    ASSERT_NE(big, nullptr);
    ASSERT_NE(mid, nullptr);
    ASSERT_NE(tiny, nullptr);
    big->stats.row_count = 10000;
    big->stats.distinct_counts["bk"] = 10000;
    mid->stats.row_count = 500;
    mid->stats.distinct_counts["mk"] = 500;
    mid->stats.distinct_counts["mx"] = 10;
    tiny->stats.row_count = 10;
    tiny->stats.distinct_counts["tk"] = 10;

    const auto plan_info = [&](const std::string& sql) {
        Planner planner(&catalog);
        auto plan = planner.Plan(std::move(*Parser(sql).Parse()));
        EXPECT_NE(plan, nullptr) << sql;
        return planner.GetJoinOrderInfo();
    };

    // Inner joins only: the search starts from the small tables.
    const auto inner = plan_info("SELECT * FROM big JOIN mid ON big.bk = mid.mk JOIN tiny ON mid.mx = tiny.tk");
    EXPECT_EQ(inner.source, JoinOrderSource::CLASSICAL);
    EXPECT_NE(inner.order, (std::vector<int>{0, 1, 2}));

    // A LEFT join after an inner join, and before one, with the slot it adds. These were
    // WRITTEN in {0, 1, 2}; now the search picks among the orders that keep the LEFT join.
    // tiny's ON reads big, not mid, so mid's LEFT join isn't made inner by it.
    const std::vector<std::pair<std::string, int>> cases = {
        {"SELECT * FROM big JOIN mid ON big.bk = mid.mk LEFT JOIN tiny ON mid.mx = tiny.tk", 2},
        {"SELECT * FROM big LEFT JOIN mid ON big.bk = mid.mk JOIN tiny ON big.bx = tiny.tk", 1},
    };
    for (const auto& [sql, left_slot] : cases) {
        const auto info = plan_info(sql);
        EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL) << sql;
        ASSERT_EQ(info.order.size(), 3u) << sql;
        ASSERT_NE(info.order[0], left_slot) << sql;
        EXPECT_TRUE(info.model_order.empty()) << sql;
        const auto left_step = static_cast<size_t>(std::find(info.order.begin(), info.order.end(), left_slot) - info.order.begin());
        ASSERT_EQ(info.est_step_rows.size(), 3u) << sql;
        EXPECT_EQ(info.est_cost, std::accumulate(info.est_step_rows.begin(), info.est_step_rows.end(), 0.0)) << sql;
        EXPECT_GE(info.est_step_rows[left_step], info.est_step_rows[left_step - 1]) << sql;
    }

    // A LEFT step keeps every row before it: the inner estimate would be 10 rows.
    const auto left = plan_info("SELECT * FROM big LEFT JOIN tiny ON big.bk = tiny.tk");
    EXPECT_EQ(left.est_step_rows, (std::vector<double>{10000.0, 10000.0}));
    EXPECT_EQ(left.est_scan_rows, (std::vector<double>{10000.0, 10.0}));
}

namespace {

// Every hash join in the plan, root first.
void CollectHashJoins(const PlanNode& node, std::vector<const HashJoinPlanNode*>& out) {
    if (node.type == PlanNodeType::HASH_JOIN) out.push_back(static_cast<const HashJoinPlanNode*>(&node));
    for (const auto& child : node.children) CollectHashJoins(*child, out);
}

}  // namespace

// On an estimate tie the left side is marked only when every table joined so far,
// summed, holds fewer base rows than the new one; a subtree on the left never is.
TEST_F(PlannerTest, TieMarkSumsEveryJoinedTable) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    auto* a = catalog.CreateTable("a", Schema({Column("k", TypeId::INTEGER)}));
    auto* b = catalog.CreateTable("b", Schema({Column("k", TypeId::INTEGER), Column("j", TypeId::INTEGER)}));
    auto* c = catalog.CreateTable("c", Schema({Column("j", TypeId::INTEGER)}));
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);

    // a joins b first; their estimate ties c's rows. Each count keeps the estimates exact.
    struct Case {
        uint64_t a_rows, b_rows, k_distinct, c_rows;
        bool marked;
    };
    const Case cases[] = {
        {8, 16, 2, 64, true},      // 8 + 16 base rows against 64
        {48, 48, 32, 72, false},  // 48 + 48 against 72, though each alone holds fewer
    };
    for (const Case& t : cases) {
        a->stats.row_count = t.a_rows;
        a->stats.distinct_counts["k"] = t.k_distinct;
        b->stats.row_count = t.b_rows;
        b->stats.distinct_counts["k"] = t.k_distinct;
        c->stats.row_count = t.c_rows;

        Planner planner(&catalog);
        planner.SetForcedJoinOrder({0, 1, 2});
        const auto plan = planner.Plan(std::move(*Parser("SELECT * FROM a JOIN b ON a.k = b.k JOIN c ON b.j = c.j").Parse()));
        std::vector<const HashJoinPlanNode*> joins;
        CollectHashJoins(*plan, joins);
        ASSERT_EQ(joins.size(), 2u);
        const HashJoinPlanNode& top = *joins[0];
        ASSERT_EQ(top.est_left_rows, static_cast<double>(t.c_rows)) << t.c_rows << ": the estimates should tie";
        ASSERT_EQ(top.est_right_rows, static_cast<double>(t.c_rows));
        EXPECT_EQ(top.tie_builds_left, t.marked) << t.c_rows;
        EXPECT_FALSE(joins[1]->tie_builds_left) << "the first join isn't marked: a and b don't tie in the first case, and tie at 48 in the second, which isn't under 48";
    }

    // A derived table on the left ties c's 64 rows, but its base rows sit under a subtree.
    a->stats.row_count = 64;
    c->stats.row_count = 64;
    Planner planner(&catalog);
    planner.SetForcedJoinOrder({0, 1});
    const auto plan = planner.Plan(std::move(*Parser("SELECT * FROM (SELECT k FROM a) d JOIN c ON d.k = c.j").Parse()));
    std::vector<const HashJoinPlanNode*> joins;
    CollectHashJoins(*plan, joins);
    ASSERT_EQ(joins.size(), 1u);
    ASSERT_EQ(joins[0]->est_left_rows, 64.0) << "the estimates should tie";
    ASSERT_EQ(joins[0]->est_right_rows, 64.0);
    EXPECT_FALSE(joins[0]->tie_builds_left);
}

// A LEFT join ties its own table to each other table its ON reads, never those
// tables to each other; only equalities on its own table count in the estimate.
TEST_F(PlannerTest, LeftJoinOnTiesItsTableToEachTableItReads) {
    auto bundle = MakeBPM(test_file_);
    Catalog catalog(bundle.bpm.get());
    for (const std::string name : {"a", "b", "c"}) {
        ASSERT_NE(catalog.CreateTable(name, Schema({Column("x", TypeId::INTEGER), Column("y", TypeId::INTEGER)})), nullptr) << name;
    }

    using Pairs = std::vector<std::pair<std::string, std::string>>;
    struct Case {
        std::string on;
        std::vector<std::pair<TableEdge, Pairs>> equi;  // each equi edge's slots and column pairs
    };
    const Case cases[] = {
        {"c.x = a.x AND c.y = b.y", {{{0, 2}, Pairs{{"x", "x"}}}, {{1, 2}, Pairs{{"y", "y"}}}}},
        {"c.x = a.x + b.y", {}},
        {"c.x = a.x AND a.y = b.y", {{{0, 2}, Pairs{{"x", "x"}}}}},
    };
    for (const Case& t : cases) {
        // ON true ties a and b to nothing, so only the LEFT join's ON adds connections.
        const std::string sql = "SELECT * FROM a JOIN b ON true LEFT JOIN c ON " + t.on;
        Planner planner(&catalog);
        (void)planner.Plan(std::move(*Parser(sql).Parse()));
        const JoinEdgeList& edges = planner.GetJoinEdges();
        EXPECT_EQ(edges.connections, (std::vector<TableEdge>{{0, 2}, {1, 2}})) << sql;
        EXPECT_EQ(planner.GetJoinOrderInfo().edges, edges.connections) << sql;
        ASSERT_EQ(edges.equi.size(), t.equi.size()) << sql;
        for (size_t i = 0; i < t.equi.size(); ++i) {
            EXPECT_EQ(TableEdge(edges.equi[i].slot_a, edges.equi[i].slot_b), t.equi[i].first) << sql;
            EXPECT_EQ(edges.equi[i].column_pairs, t.equi[i].second) << sql;
        }
    }
}

// The database's planner and the reference's, over the 8 TPC-H queries: only a global
// aggregate's outputs, and what's computed from them, may be NULL.
TEST_F(PlannerTest, TpchSchemasAreNotNullable) {
    Database db(test_file_);
    for (const auto& table : tpch::TableDescs()) {
        ASSERT_NE(db.GetCatalog()->CreateTable(table.name, table.schema), nullptr) << table.name;
    }

    // Every column of node and the nodes below it must have this nullable flag,
    // until the global aggregate: nothing under it may be NULL.
    std::function<void(const PlanNode&, bool, const std::string&, size_t&)> check =
        [&](const PlanNode& node, bool nullable, const std::string& what, size_t& nullable_nodes) {
            for (uint32_t c = 0; c < node.output_schema.GetColumnCount(); ++c) {
                EXPECT_EQ(node.output_schema.GetColumn(c).nullable, nullable)
                    << what << ": node type " << static_cast<int>(node.type) << ", column " << node.output_schema.GetColumn(c).name;
            }
            if (nullable) ++nullable_nodes;
            const bool below = nullable && node.type != PlanNodeType::AGGREGATE;
            for (const auto& child : node.children) check(*child, below, what, nullable_nodes);
        };

    size_t queries = 0;
    for (const auto& q : tpch::Queries()) {
        const bool global = q.sql.find("GROUP BY") == std::string::npos;
        std::vector<std::pair<std::string, std::unique_ptr<PlanNode>>> plans;
        plans.emplace_back(q.tag + " parallel", db.MakePlanner(QueryOptions{}).Plan(std::move(*Parser(q.sql).Parse())));
        plans.emplace_back(q.tag + " reference", reference::Plan(db, q.sql).plan);
        for (const auto& [what, plan] : plans) {
            ASSERT_NE(plan, nullptr) << what;
            size_t nullable_nodes = 0;
            check(*plan, global, what, nullable_nodes);
            // Q6, Q14 and Q19: the aggregate and the projection above it.
            EXPECT_EQ(nullable_nodes, global ? 2u : 0u) << what;
        }
        ++queries;
    }
    EXPECT_EQ(queries, 8u);
}

}  // namespace shilmandb
