#include <gtest/gtest.h>
#include <string>
#include <unistd.h>

#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/join_graph.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "reference/reference.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <vector>

namespace shilmandb {

namespace {

// Each row as one string, sorted, so results can be compared regardless of join order.
std::vector<std::string> SortedRows(const QueryResult& result) {
    std::vector<std::string> rows;
    rows.reserve(result.tuples.size());
    for (const auto& tuple : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            row += tuple.GetValue(result.schema, c).ToString();
            row += '|';
        }
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// "[2,1,0]", for failure messages.
std::string OrderString(const std::vector<int>& order) {
    std::string out = "[";
    for (size_t i = 0; i < order.size(); ++i) {
        if (i > 0) out += ',';
        out += std::to_string(order[i]);
    }
    return out + "]";
}

}  // namespace

// Join graphs where a new table can be tied in by more than one predicate, or where one
// ON condition spans three tables. Every connected order must give the same answer.
class JoinPredicatePlacementTest : public ::testing::Test {
protected:
    std::string test_file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        test_file_ = (std::filesystem::temp_directory_path() /
                      ("shilmandb_join_predicate_placement_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(test_file_);
        db_ = std::make_unique<Database>(test_file_);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(test_file_);
    }

    void LoadSimpleTable(const std::string& name, const Schema& schema,
                         const std::vector<std::vector<int32_t>>& rows) {
        test::LoadColumnarInts(*db_, name, schema, rows);
    }

    // The default plan must return `expected`, and so must every connected order.
    void ExpectAllOrdersMatch(const std::string& sql, const std::vector<std::string>& expected,
                              size_t expected_orders) {
        const QueryOptions parallel{ExecutionMode::PARALLEL};
        const auto ref = SortedRows(db_->ExecuteSQL(sql, parallel));
        ASSERT_EQ(ref, expected) << "default plan";

        const auto info = db_->ExplainJoinOrder(sql, parallel);
        const auto orders = ConnectedOrders(static_cast<int>(info.tables.size()), info.edges);
        ASSERT_EQ(orders.size(), expected_orders);

        for (const auto& order : orders) {
            QueryOptions options{ExecutionMode::PARALLEL};
            options.forced_join_order = order;
            try {
                EXPECT_EQ(SortedRows(db_->ExecuteSQL(sql, options)), ref) << "order " << OrderString(order);
            } catch (const std::exception& e) {
                ADD_FAILURE() << "order " << OrderString(order) << " threw: " << e.what();
            }
        }
    }
};

// A triangle: a-c and c-b through ON, a-b through WHERE. With b placed before c, c is
// tied in by both ON conditions, and both must be applied.
TEST_F(JoinPredicatePlacementTest, TriangleAllOrdersSameRows) {
    LoadSimpleTable("a", Schema({Column("a_id", TypeId::INTEGER), Column("a_k", TypeId::INTEGER)}),
                    {{1, 1}, {2, 1}});
    LoadSimpleTable("c", Schema({Column("c_id", TypeId::INTEGER), Column("c_a", TypeId::INTEGER)}),
                    {{10, 1}, {11, 2}});
    LoadSimpleTable("b", Schema({Column("b_id", TypeId::INTEGER), Column("b_c", TypeId::INTEGER),
                                 Column("b_k", TypeId::INTEGER)}),
                    {{100, 10, 1}, {101, 11, 1}});

    ExpectAllOrdersMatch(
        "SELECT a.a_id, b.b_id, c.c_id FROM a JOIN c ON c.c_a = a.a_id "
        "JOIN b ON b.b_c = c.c_id WHERE a.a_k = b.b_k",
        {"1|100|10|", "2|101|11|"}, 6);
}

// A 4-cycle: an ON chain c-o-l-s closed by a WHERE predicate between c and s, the shape
// TPC-H Q5 takes with its customer and supplier nation keys.
TEST_F(JoinPredicatePlacementTest, CycleAllOrdersSameRows) {
    LoadSimpleTable("c", Schema({Column("c_id", TypeId::INTEGER), Column("c_k", TypeId::INTEGER)}),
                    {{1, 7}, {2, 8}});
    LoadSimpleTable("o", Schema({Column("o_id", TypeId::INTEGER), Column("o_c", TypeId::INTEGER)}),
                    {{10, 1}, {11, 2}});
    LoadSimpleTable("l", Schema({Column("l_id", TypeId::INTEGER), Column("l_o", TypeId::INTEGER),
                                 Column("l_s", TypeId::INTEGER)}),
                    {{100, 10, 5}, {101, 11, 6}, {102, 10, 6}});
    LoadSimpleTable("s", Schema({Column("s_id", TypeId::INTEGER), Column("s_k", TypeId::INTEGER)}),
                    {{5, 7}, {6, 8}});

    ExpectAllOrdersMatch(
        "SELECT c.c_id, o.o_id, l.l_id, s.s_id FROM c JOIN o ON c.c_id = o.o_c "
        "JOIN l ON l.l_o = o.o_id JOIN s ON l.l_s = s.s_id WHERE c.c_k = s.s_k",
        {"1|10|100|5|", "2|11|101|6|"}, 16);
}

// One ON reads x, y and z, two tables per term.
// Each term ties its own pair, so all 6 triangle orders are connected.
TEST_F(JoinPredicatePlacementTest, ThreeTableOnAllOrdersSameRows) {
    LoadSimpleTable("x", Schema({Column("x_id", TypeId::INTEGER), Column("x_v", TypeId::INTEGER)}),
                    {{1, 10}, {2, 20}});
    LoadSimpleTable("y", Schema({Column("y_id", TypeId::INTEGER), Column("y_x", TypeId::INTEGER)}),
                    {{1, 1}, {2, 1}, {3, 2}});
    LoadSimpleTable("z", Schema({Column("z_id", TypeId::INTEGER), Column("z_x", TypeId::INTEGER),
                                 Column("z_y", TypeId::INTEGER)}),
                    {{7, 1, 1}, {8, 2, 3}, {9, 1, 2}});

    ExpectAllOrdersMatch(
        "SELECT x.x_id, y.y_id, z.z_id FROM x JOIN y ON y.y_x = x.x_id "
        "JOIN z ON z.z_x = x.x_id AND z.z_y = y.y_id",
        {"1|1|7|", "1|2|9|", "2|3|8|"}, 6);
}

// Each ON conjunct joins at its own step.
// Forced x, z, y joins z on its key, not as a cross product.
TEST_F(JoinPredicatePlacementTest, ForcedOrderJoinsEachOnConjunctAtItsStep) {
    LoadSimpleTable("x", Schema({Column("x_id", TypeId::INTEGER), Column("x_v", TypeId::INTEGER)}), {{1, 10}, {2, 20}});
    LoadSimpleTable("y", Schema({Column("y_id", TypeId::INTEGER), Column("y_x", TypeId::INTEGER)}), {{1, 1}, {2, 1}, {3, 2}});
    LoadSimpleTable("z", Schema({Column("z_id", TypeId::INTEGER), Column("z_x", TypeId::INTEGER), Column("z_y", TypeId::INTEGER)}),
                    {{7, 1, 1}, {8, 2, 3}, {9, 1, 2}});
    const std::string sql = "SELECT x.x_id, y.y_id, z.z_id FROM x JOIN y ON y.y_x = x.x_id JOIN z ON z.z_x = x.x_id AND z.z_y = y.y_id";

    QueryOptions options;
    options.forced_join_order = std::vector<int>{0, 2, 1};
    Planner planner = db_->MakePlanner(options);
    const auto plan = planner.Plan(std::move(*Parser(sql).Parse()));
    const auto& steps = planner.GetStepNodes();
    ASSERT_EQ(steps.size(), 3U);

    ASSERT_EQ(steps[1]->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(test::ExprText(static_cast<const HashJoinPlanNode*>(steps[1])->join_predicate.get()), "(z.z_x@3 = x.x_id@0)");
    // y joins on both of its keys: its own ON and z's other conjunct.
    ASSERT_EQ(steps[2]->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(test::ExprText(static_cast<const HashJoinPlanNode*>(steps[2])->join_predicate.get()), "((y.y_x@6 = x.x_id@0) AND (z.z_y@4 = y.y_id@5))");

    EXPECT_EQ(SortedRows(db_->ExecuteSQL(sql, options)), (std::vector<std::string>{"1|1|7|", "1|2|9|", "2|3|8|"}));
}

// A conjunct reading three tables is no edge.
// It joins at the step its last table comes in.
TEST_F(JoinPredicatePlacementTest, ThreeSlotConjunctWaitsForItsLastSlot) {
    LoadSimpleTable("x", Schema({Column("x_id", TypeId::INTEGER), Column("x_v", TypeId::INTEGER)}), {{1, 10}, {2, 20}});
    LoadSimpleTable("y", Schema({Column("y_id", TypeId::INTEGER), Column("y_x", TypeId::INTEGER), Column("y_v", TypeId::INTEGER)}),
                    {{1, 1, 1}, {2, 1, 2}, {3, 2, 3}});
    LoadSimpleTable("z", Schema({Column("z_id", TypeId::INTEGER), Column("z_x", TypeId::INTEGER), Column("z_v", TypeId::INTEGER)}),
                    {{7, 1, 11}, {8, 2, 23}, {9, 1, 12}, {10, 1, 99}});
    const std::string sql = "SELECT x.x_id, y.y_id, z.z_id FROM x JOIN y ON y.y_x = x.x_id JOIN z ON z.z_x = x.x_id AND z.z_v = x.x_v + y.y_v";

    // A star around x: y and z each tie only to x.
    EXPECT_EQ(db_->ExplainJoinOrder(sql).edges, (std::vector<TableEdge>{{0, 1}, {0, 2}}));
    ExpectAllOrdersMatch(sql, {"1|1|7|", "1|2|9|", "2|3|8|"}, 4);

    // Forced x, z, y: z joins on its key; the three-table term filters y's step.
    QueryOptions options;
    options.forced_join_order = std::vector<int>{0, 2, 1};
    Planner planner = db_->MakePlanner(options);
    const auto plan = planner.Plan(std::move(*Parser(sql).Parse()));
    const auto& steps = planner.GetStepNodes();
    ASSERT_EQ(steps.size(), 3U);
    ASSERT_EQ(steps[1]->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(test::ExprText(static_cast<const HashJoinPlanNode*>(steps[1])->join_predicate.get()), "(z.z_x@3 = x.x_id@0)");
    ASSERT_EQ(steps[2]->type, PlanNodeType::FILTER);
    EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode*>(steps[2])->predicate.get()), "(z.z_v@4 = (x.x_v@1 + y.y_v@7))");
    ASSERT_EQ(steps[2]->children[0]->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(test::ExprText(static_cast<const HashJoinPlanNode&>(*steps[2]->children[0]).join_predicate.get()), "(y.y_x@6 = x.x_id@0)");
}

// An inner ON term reading one table, or none, applies as it would in WHERE:
// it filters its table's scan, or folds as a constant.
// An ON's joining terms reach the join in written order.
TEST_F(JoinPredicatePlacementTest, OneTableOnTermsFilterLikeWhereTerms) {
    LoadSimpleTable("a", Schema({Column("a_id", TypeId::INTEGER), Column("a_k", TypeId::INTEGER)}), {{1, 1}, {2, 1}, {3, 2}});
    LoadSimpleTable("b", Schema({Column("b_id", TypeId::INTEGER), Column("b_a", TypeId::INTEGER), Column("b_k", TypeId::INTEGER)}),
                    {{10, 1, 1}, {11, 2, 2}, {12, 3, 1}, {13, 1, 2}});

    // The plan, in written order when the tables are joined, and its per-slot scans.
    struct Planned {
        std::unique_ptr<PlanNode> plan;
        std::vector<const PlanNode*> scans;
    };
    const auto plan_for = [&](const std::string& sql, bool written = true) {
        QueryOptions options;
        if (written) options.forced_join_order = std::vector<int>{0, 1};
        Planner planner = db_->MakePlanner(options);
        Planned out;
        out.plan = planner.Plan(std::move(*Parser(sql).Parse()));
        out.scans = planner.GetScanNodes();
        return out;
    };
    const auto filter_of = [](const PlanNode* node) {
        return node->type == PlanNodeType::FILTER ? test::ExprText(static_cast<const FilterPlanNode*>(node)->predicate.get()) : "none";
    };
    const auto rows_of = [&](const std::string& sql) { return SortedRows(db_->ExecuteSQL(sql)); };

    // A term on the new table alone: b's scan keeps two rows, each joining every a.
    const std::string on_new = "SELECT COUNT(*) FROM a JOIN b ON b.b_k = 1";
    EXPECT_EQ(rows_of(on_new), (std::vector<std::string>{"6|"}));
    EXPECT_EQ(filter_of(plan_for(on_new, false).scans[1]), "(b.b_k@2 = INTEGER:1)");

    // A term on the earlier table filters a's scan; the key alone joins.
    const std::string on_earlier = "SELECT a.a_id, b.b_id FROM a JOIN b ON a.a_id = b.b_a AND a.a_k = 1";
    EXPECT_EQ(rows_of(on_earlier), (std::vector<std::string>{"1|10|", "1|13|", "2|11|"}));
    const Planned earlier = plan_for(on_earlier);
    EXPECT_EQ(filter_of(earlier.scans[0]), "(a.a_k@1 = INTEGER:1)");
    ASSERT_EQ(earlier.plan->children[0]->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(test::ExprText(static_cast<const HashJoinPlanNode&>(*earlier.plan->children[0]).join_predicate.get()), "(a.a_id@0 = b.b_a@3)");

    // A self-join's qualified term filters its own alias.
    const std::string self = "SELECT x.a_id, y.a_id FROM a x JOIN a y ON x.a_k = y.a_k AND y.a_id = 3";
    EXPECT_EQ(rows_of(self), (std::vector<std::string>{"3|3|"}));
    EXPECT_EQ(filter_of(plan_for(self).scans[0]), "none");
    EXPECT_EQ(filter_of(plan_for(self).scans[1]), "(y.a_id@0 = INTEGER:3)");

    // A term reading no column folds, as its WHERE form does: false reads nothing,
    // true drops out. The reference keeps it as the filter on the whole result.
    const std::string none = "SELECT a.a_id, b.b_id FROM a JOIN b ON 1 = 0";
    EXPECT_TRUE(rows_of(none).empty());
    const Planned no_column = plan_for(none, false);
    ASSERT_EQ(no_column.plan->children[0]->type, PlanNodeType::VALUES);
    EXPECT_TRUE(no_column.scans.empty());
    const auto frozen = reference::Plan(*db_, none).plan;
    ASSERT_EQ(frozen->children[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(filter_of(frozen->children[0].get()), "(INTEGER:1 = INTEGER:0)");
    const std::string always = "SELECT a.a_id, b.b_id FROM a JOIN b ON a.a_id = b.b_a AND 1 = 1";
    EXPECT_EQ(rows_of(always), (std::vector<std::string>{"1|10|", "1|13|", "2|11|", "3|12|"}));
    EXPECT_EQ(test::DumpPlan(*plan_for(always, false).plan), test::DumpPlan(*plan_for("SELECT a.a_id, b.b_id FROM a JOIN b ON a.a_id = b.b_a", false).plan));

    // Joining terms only: both key the join, in written order.
    const std::string joining = "SELECT a.a_id, b.b_id FROM a JOIN b ON a.a_id = b.b_a AND a.a_k = b.b_k";
    EXPECT_EQ(rows_of(joining), (std::vector<std::string>{"1|10|"}));
    const Planned kept = plan_for(joining);
    EXPECT_EQ(filter_of(kept.scans[0]), "none");
    EXPECT_EQ(filter_of(kept.scans[1]), "none");
    ASSERT_EQ(kept.plan->children[0]->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(test::ExprText(static_cast<const HashJoinPlanNode&>(*kept.plan->children[0]).join_predicate.get()),
              "((a.a_id@0 = b.b_a@3) AND (a.a_k@1 = b.b_k@4))");
}

}  // namespace shilmandb
