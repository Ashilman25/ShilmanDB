#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/join_order_optimizer.hpp"
#include "planner/name_resolver.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace shilmandb {

// Names resolve to their FROM item with Postgres's rules and codes, and every
// plan column has an id, so self-joins and shared names read the right column.
class NameResolverTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_name_resolver_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        // t and u share id and k; t and w share k and b; e is u's alone, z is w's alone.
        test::LoadColumnarInts(*db_, "t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER), Column("b", TypeId::INTEGER)}),
                               {{1, 1, 10}, {2, 1, 20}, {3, 2, 30}, {4, 3, 40}});
        test::LoadColumnarInts(*db_, "u", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER), Column("e", TypeId::INTEGER)}),
                               {{1, 1, 10}, {2, 2, 30}, {3, 2, 40}});
        test::LoadColumnarInts(*db_, "w", Schema({Column("k", TypeId::INTEGER), Column("b", TypeId::INTEGER), Column("z", TypeId::INTEGER)}),
                               {{1, 10, 7}, {2, 30, 8}, {5, 50, 9}});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // What running sql throws: its SQLSTATE, a space, then its text; or "no error".
    std::string ErrorOf(const std::string& sql) const {
        try {
            (void)db_->ExecuteSQL(sql, QueryOptions{});
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    }

    // The query's rows, cells joined by '|', sorted.
    std::vector<std::string> RowsOf(const std::string& sql, const QueryOptions& options = QueryOptions{}) const {
        const QueryResult result = db_->ExecuteSQL(sql, options);
        std::vector<std::string> rows;
        for (const Tuple& tuple : result.tuples) {
            std::string row;
            for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
                row += (c > 0 ? "|" : "") + (tuple.IsNull(c) ? std::string("NULL") : tuple.GetValue(result.schema, c).ToString());
            }
            rows.push_back(std::move(row));
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    }

    // The query's rows in the order it returns them, cells joined by '|'.
    std::vector<std::string> OrderedRowsOf(const std::string& sql) const {
        const QueryResult result = db_->ExecuteSQL(sql, QueryOptions{});
        std::vector<std::string> rows;
        for (const Tuple& tuple : result.tuples) {
            std::string row;
            for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
                row += (c > 0 ? "|" : "") + (tuple.IsNull(c) ? std::string("NULL") : tuple.GetValue(result.schema, c).ToString());
            }
            rows.push_back(std::move(row));
        }
        return rows;
    }

    // The result's column names, in order.
    std::vector<std::string> NamesOf(const std::string& sql, const QueryOptions& options = QueryOptions{}) const {
        const QueryResult result = db_->ExecuteSQL(sql, options);
        std::vector<std::string> names;
        for (const auto& column : result.schema.GetColumns()) names.push_back(column.name);
        return names;
    }

    // A plan from the database's planner, with its per-slot scan nodes.
    struct Planned {
        std::unique_ptr<PlanNode> plan;
        std::vector<const PlanNode*> scans;
    };

    Planned PlanFor(const std::string& sql) const {
        Planner planner = db_->MakePlanner(QueryOptions{});
        Planned out;
        out.plan = planner.Plan(std::move(*Parser(sql).Parse()));
        out.scans = planner.GetScanNodes();
        return out;
    }

    // The first node of this type, depth first, or null.
    static const PlanNode* FindType(const PlanNode& root, PlanNodeType type) {
        if (root.type == type) return &root;
        for (const auto& c : root.children) {
            if (const PlanNode* found = FindType(*c, type)) return found;
        }
        return nullptr;
    }

    // Every column reference in expr.
    static void RefsIn(const Expression* expr, std::vector<const ColumnRef*>& out) {
        if (expr == nullptr) return;
        switch (expr->type) {
            case ExprType::COLUMN_REF:
                out.push_back(static_cast<const ColumnRef*>(expr));
                return;
            case ExprType::BINARY_OP: {
                const auto* bin = static_cast<const BinaryOp*>(expr);
                RefsIn(bin->left.get(), out);
                RefsIn(bin->right.get(), out);
                return;
            }
            case ExprType::UNARY_OP:
                RefsIn(static_cast<const UnaryOp*>(expr)->operand.get(), out);
                return;
            case ExprType::IS_NULL:
                RefsIn(static_cast<const NullTest*>(expr)->operand.get(), out);
                return;
            case ExprType::AGGREGATE:
                RefsIn(static_cast<const Aggregate*>(expr)->arg.get(), out);
                return;
            case ExprType::CASE: {
                const auto* ce = static_cast<const CaseExpression*>(expr);
                for (const auto& [cond, result] : ce->when_clauses) {
                    RefsIn(cond.get(), out);
                    RefsIn(result.get(), out);
                }
                RefsIn(ce->else_clause.get(), out);
                return;
            }
            default:
                return;
        }
    }

    // The ids of a schema's columns.
    static std::vector<uint32_t> IdsOf(const Schema& schema) {
        std::vector<uint32_t> ids;
        for (const auto& column : schema.GetColumns()) ids.push_back(column.id);
        return ids;
    }

    // A scope item for a table of plain integer columns, ids from next.
    static ScopeItem Item(const std::string& range, const std::string& table, const std::vector<std::string>& columns, uint32_t& next) {
        std::vector<Column> cols;
        for (const auto& name : columns) {
            cols.emplace_back(name, TypeId::INTEGER);
            cols.back().id = next++;
        }
        return ScopeItem{range, table, Schema(std::move(cols))};
    }
};

TEST_F(NameResolverTest, AmbiguousBareName) {
    EXPECT_EQ(ErrorOf("SELECT k FROM t, u"), "42702 column reference \"k\" is ambiguous");
    EXPECT_EQ(ErrorOf("SELECT t.b FROM t, u WHERE id = 1"), "42702 column reference \"id\" is ambiguous");
    EXPECT_EQ(ErrorOf("SELECT COUNT(*) FROM t, u GROUP BY k"), "42702 column reference \"k\" is ambiguous");
    EXPECT_EQ(ErrorOf("SELECT t.id FROM t, u ORDER BY k"), "42702 column reference \"k\" is ambiguous");
    // An ORDER BY name two outputs share, unless they're the same expression.
    EXPECT_EQ(ErrorOf("SELECT id AS x, k AS x FROM t ORDER BY x"), "42702 ORDER BY \"x\" is ambiguous");
    EXPECT_EQ(RowsOf("SELECT id, id FROM t WHERE id < 3 ORDER BY id"), (std::vector<std::string>{"1|1", "2|2"}));
    // Qualified, the same names answer.
    EXPECT_EQ(RowsOf("SELECT t.id, u.id FROM t, u WHERE t.id = u.id"), (std::vector<std::string>{"1|1", "2|2", "3|3"}));
}

TEST_F(NameResolverTest, UnknownColumn) {
    EXPECT_EQ(ErrorOf("SELECT zz FROM t"), "42703 column \"zz\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT t.zz FROM t"), "42703 column t.zz does not exist");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE e = 1"), "42703 column \"e\" does not exist");
    // A column that isn't selected sorts as a hidden key, as in Postgres.
    EXPECT_EQ(OrderedRowsOf("SELECT id FROM t ORDER BY k DESC, id"), (std::vector<std::string>{"4", "3", "1", "2"}));
    EXPECT_EQ(ErrorOf("SELECT id FROM t ORDER BY zz"), "42703 column \"zz\" does not exist");
}

TEST_F(NameResolverTest, QualifierNamingNoTable) {
    EXPECT_EQ(ErrorOf("SELECT t2.id FROM t"), "42P01 missing FROM-clause entry for table \"t2\"");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE t2.id = 5"), "42P01 missing FROM-clause entry for table \"t2\"");
    EXPECT_EQ(ErrorOf("SELECT u.id FROM t"), "42P01 missing FROM-clause entry for table \"u\"");
    EXPECT_EQ(ErrorOf("SELECT zz.* FROM t"), "42P01 missing FROM-clause entry for table \"zz\"");
}

TEST_F(NameResolverTest, TableNameUnderAlias) {
    EXPECT_EQ(ErrorOf("SELECT t.id FROM t x"), "42P01 invalid reference to FROM-clause entry for table \"t\"");
    EXPECT_EQ(ErrorOf("SELECT t.* FROM t x"), "42P01 invalid reference to FROM-clause entry for table \"t\"");
    EXPECT_EQ(RowsOf("SELECT x.id FROM t x WHERE x.k = 2"), (std::vector<std::string>{"3"}));
}

TEST_F(NameResolverTest, DuplicateRangeName) {
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t, t"), "42712 table name \"t\" specified more than once");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t x, u x"), "42712 table name \"x\" specified more than once");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t JOIN u ON t.id = u.id JOIN t ON t.id = u.id"), "42712 table name \"t\" specified more than once");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t, u JOIN t ON u.id = 1"), "42712 table name \"t\" specified more than once");
}

TEST_F(NameResolverTest, StarInFromOrder) {
    // Postgres's order: u's columns, then t's, whatever order the joins run in.
    const std::vector<std::string> want = {"id", "k", "e", "id", "k", "b"};
    EXPECT_EQ(NamesOf("SELECT * FROM u JOIN t ON u.id = t.id"), want);
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        QueryOptions options;
        options.forced_join_order = order;
        EXPECT_EQ(NamesOf("SELECT * FROM u JOIN t ON u.id = t.id", options), want);
        EXPECT_EQ(RowsOf("SELECT * FROM u JOIN t ON u.id = t.id", options), (std::vector<std::string>{"1|1|10|1|1|10", "2|2|30|2|1|20", "3|2|40|3|2|30"}));
    }
    // A comma join too.
    EXPECT_EQ(NamesOf("SELECT * FROM w, t WHERE w.k = t.id"), (std::vector<std::string>{"k", "b", "z", "id", "k", "b"}));
}

TEST_F(NameResolverTest, QualifiedStar) {
    EXPECT_EQ(NamesOf("SELECT u.*, t.b FROM u JOIN t ON u.id = t.id"), (std::vector<std::string>{"id", "k", "e", "b"}));
    EXPECT_EQ(RowsOf("SELECT u.*, t.b FROM u JOIN t ON u.id = t.id"), (std::vector<std::string>{"1|1|10|10", "2|2|30|20", "3|2|40|30"}));
    EXPECT_EQ(RowsOf("SELECT x.* FROM t x WHERE x.id = 2"), (std::vector<std::string>{"2|1|20"}));
    EXPECT_EQ(NamesOf("SELECT t.b, w.* FROM t, w WHERE t.b = w.b"), (std::vector<std::string>{"b", "k", "b", "z"}));
}

TEST_F(NameResolverTest, SelfJoinTermsLandOnTheirSlot) {
    // Each alias's own term filters its own scan.
    const std::string sql = "SELECT x.id, y.id FROM t x, t y WHERE x.k = y.k AND x.b = 10 AND y.b = 20";
    const Planned planned = PlanFor(sql);
    ASSERT_EQ(planned.scans.size(), 2U);
    for (size_t slot = 0; slot < 2; ++slot) {
        const PlanNode& scan = *planned.scans[slot];
        ASSERT_EQ(scan.type, PlanNodeType::FILTER) << slot;
        const std::string want = slot == 0 ? "(x.b@2 = INTEGER:10)" : "(y.b@2 = INTEGER:20)";
        EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode&>(scan).predicate.get()), want) << slot;
    }
    EXPECT_EQ(RowsOf(sql), (std::vector<std::string>{"1|2"}));

    // The join's key reads each side, whichever side the order puts first.
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        QueryOptions options;
        options.forced_join_order = order;
        EXPECT_EQ(RowsOf("SELECT x.id, y.id FROM t x JOIN t y ON x.k = y.id", options), (std::vector<std::string>{"1|1", "2|1", "3|2", "4|3"}));
    }
}

TEST_F(NameResolverTest, CaseTermOverTwoTablesIsPlaced) {
    // Before, this term reached no join step and failed binding.
    const std::string with_case = "SELECT t.id, u.id FROM t, u WHERE CASE WHEN t.b > u.e THEN 1 ELSE 0 END = 1";
    EXPECT_EQ(RowsOf(with_case), RowsOf("SELECT t.id, u.id FROM t, u WHERE t.b > u.e"));
    EXPECT_EQ(RowsOf(with_case).size(), 4U);

    // It's placed in the join step, not left above the whole plan.
    const Planned planned = PlanFor(with_case);
    const PlanNode* join = FindType(*planned.plan, PlanNodeType::NESTED_LOOP_JOIN);
    ASSERT_NE(join, nullptr);
    const Expression* predicate = static_cast<const NestedLoopJoinPlanNode*>(join)->predicate.get();
    ASSERT_NE(predicate, nullptr);
    EXPECT_EQ(predicate->type, ExprType::BINARY_OP);
    EXPECT_NE(test::ExprText(predicate).find("CASE"), std::string::npos);
    EXPECT_EQ(FindType(*planned.plan, PlanNodeType::FILTER), nullptr);
}

TEST_F(NameResolverTest, ClonesKeepTheirId) {
    ColumnRef ref;
    ref.table_name = "x";
    ref.column_name = "k";
    ref.column_id = 7;
    const auto clone = ref.Clone();
    EXPECT_EQ(static_cast<const ColumnRef&>(*clone).column_id, 7U);

    // Skip copies read the same column as the filter they copy.
    const Planned self = PlanFor("SELECT x.id FROM t x, t y WHERE x.id = y.id AND y.b > 15");
    const PlanNode& y_filter = *self.scans[1];
    ASSERT_EQ(y_filter.type, PlanNodeType::FILTER);
    const auto& y_scan = static_cast<const SeqScanPlanNode&>(*y_filter.children[0]);
    ASSERT_EQ(y_scan.skip_conjuncts.size(), 1U);
    std::vector<const ColumnRef*> filter_refs;
    std::vector<const ColumnRef*> skip_refs;
    RefsIn(static_cast<const FilterPlanNode&>(y_filter).predicate.get(), filter_refs);
    RefsIn(y_scan.skip_conjuncts[0].get(), skip_refs);
    ASSERT_EQ(filter_refs.size(), 1U);
    ASSERT_EQ(skip_refs.size(), 1U);
    EXPECT_NE(skip_refs[0]->column_id, 0U);
    EXPECT_EQ(skip_refs[0]->column_id, filter_refs[0]->column_id);
    EXPECT_EQ(skip_refs[0]->column_id, IdsOf(y_scan.output_schema)[2]);

    // An OR's implied filter lands on the alias it reads, with that alias's ids.
    const Planned ored = PlanFor("SELECT x.id FROM t x, t y WHERE x.id = y.id AND ((x.b = 10 AND y.b = 10) OR (x.b = 20 AND y.b = 30))");
    for (size_t slot = 0; slot < 2; ++slot) {
        const PlanNode& scan = *ored.scans[slot];
        ASSERT_EQ(scan.type, PlanNodeType::FILTER) << slot;
        std::vector<const ColumnRef*> refs;
        RefsIn(static_cast<const FilterPlanNode&>(scan).predicate.get(), refs);
        ASSERT_FALSE(refs.empty()) << slot;
        const auto ids = IdsOf(scan.children[0]->output_schema);
        for (const ColumnRef* r : refs) EXPECT_NE(std::find(ids.begin(), ids.end(), r->column_id), ids.end()) << slot << " " << r->column_name;
    }
    EXPECT_EQ(RowsOf("SELECT x.id FROM t x, t y WHERE x.id = y.id AND ((x.b = 10 AND y.b = 10) OR (x.b = 20 AND y.b = 30))"), (std::vector<std::string>{"1"}));

    // A LEFT join's right-only term filters the right alias's scan.
    const Planned left = PlanFor("SELECT x.id, y.b FROM t x LEFT JOIN t y ON x.k = y.id AND y.b > 15");
    const PlanNode& right_scan = *left.scans[1];
    ASSERT_EQ(right_scan.type, PlanNodeType::FILTER);
    EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode&>(right_scan).predicate.get()), "(y.b@2 > INTEGER:15)");
    EXPECT_EQ(RowsOf("SELECT x.id, y.b FROM t x LEFT JOIN t y ON x.k = y.id AND y.b > 15"),
              (std::vector<std::string>{"1|NULL", "2|NULL", "3|20", "4|30"}));
}

TEST_F(NameResolverTest, OnSeesOnlyItsJoin) {
    // b is in t and w, but the first ON sees only t and u, so it reads t.b.
    EXPECT_EQ(RowsOf("SELECT t.id FROM t JOIN u ON b = e JOIN w ON w.b = t.b"), (std::vector<std::string>{"1", "3"}));
    // A later table, qualified or by a name only it has.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t JOIN u ON t.id = w.k JOIN w ON w.b = t.b"), "42P01 missing FROM-clause entry for table \"w\"");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t JOIN u ON t.id = z JOIN w ON w.b = t.b"), "42703 column \"z\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t LEFT JOIN u ON t.id = w.k JOIN w ON w.k = u.k"), "42P01 missing FROM-clause entry for table \"w\"");
    // A comma item before the joins is out of the ON's reach.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t, u LEFT JOIN w ON t.b = w.b"), "42P01 invalid reference to FROM-clause entry for table \"t\"");
    // Ambiguity counts only what the ON sees: b is t's and w's, but only w is in reach.
    EXPECT_EQ(RowsOf("SELECT t.id, w.z FROM t, u LEFT JOIN w ON b = e WHERE t.id = 1"), (std::vector<std::string>{"1|7", "1|8", "1|NULL"}));
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t, u LEFT JOIN w ON k = 1"), "42702 column reference \"k\" is ambiguous");
    EXPECT_EQ(RowsOf("SELECT t.id, w.z FROM t, u LEFT JOIN w ON u.e = w.b WHERE t.id = 1"), (std::vector<std::string>{"1|7", "1|8", "1|NULL"}));
    // WHERE sees every item.
    EXPECT_EQ(RowsOf("SELECT t.id FROM t, u JOIN w ON u.e = w.b WHERE t.b = w.b"), (std::vector<std::string>{"1", "3"}));
}

TEST_F(NameResolverTest, SelfJoinAggregatesKeepTwoOutputs) {
    // Both aggregates are named sum_b; each reads its own alias.
    EXPECT_EQ(RowsOf("SELECT SUM(x.b), SUM(y.b) FROM t x JOIN t y ON x.k = y.id"), (std::vector<std::string>{"100.0|70.0"}));
    EXPECT_EQ(RowsOf("SELECT MAX(x.b), MAX(y.b) FROM t x JOIN t y ON x.k = y.id"), (std::vector<std::string>{"40|30"}));
    EXPECT_EQ(RowsOf("SELECT SUM(t.k), SUM(u.k) FROM t JOIN u ON t.id = u.id"), (std::vector<std::string>{"4.0|5.0"}));
    EXPECT_EQ(NamesOf("SELECT SUM(t.k), SUM(u.k) FROM t JOIN u ON t.id = u.id"), (std::vector<std::string>{"sum_k", "sum_k"}));

    // Two aggregate outputs, each its own column.
    const Planned planned = PlanFor("SELECT COUNT(x.id), COUNT(y.id) FROM t x, t y");
    const PlanNode* agg = FindType(*planned.plan, PlanNodeType::AGGREGATE);
    ASSERT_NE(agg, nullptr);
    const auto ids = IdsOf(agg->output_schema);
    ASSERT_EQ(ids.size(), 2U);
    EXPECT_NE(ids[0], 0U);
    EXPECT_NE(ids[0], ids[1]);
    EXPECT_EQ(RowsOf("SELECT COUNT(x.id), COUNT(y.id) FROM t x, t y"), (std::vector<std::string>{"16|16"}));

    // A group key read through another alias's same-named column stays apart.
    EXPECT_EQ(RowsOf("SELECT x.k, SUM(y.b) FROM t x JOIN t y ON x.id = y.k GROUP BY x.k"), (std::vector<std::string>{"1|60.0", "2|40.0"}));
}

TEST_F(NameResolverTest, SelfJoinsAreJoinedBySlot) {
    // The join record and its edges go by slot, one per alias.
    const JoinOrderInfo info = db_->ExplainJoinOrder("SELECT x.id FROM t x JOIN t y ON x.k = y.id");
    EXPECT_EQ(info.tables, (std::vector<std::string>{"t", "t"}));
    EXPECT_EQ(info.edges, (std::vector<TableEdge>{{0, 1}}));

    // The planner's edge list reads each column's slot by id, bare names too.
    const auto equi_of = [&](const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        (void)planner.Plan(std::move(*Parser(sql).Parse()));
        return planner.GetJoinEdges().equi;
    };
    for (const auto& [sql, pair] : std::vector<std::pair<std::string, std::pair<std::string, std::string>>>{
             {"SELECT x.id FROM t x JOIN t y ON x.k = y.id", {"k", "id"}}, {"SELECT t.id FROM t JOIN u ON b = e", {"b", "e"}}}) {
        const std::vector<EquiEdge> equi = equi_of(sql);
        ASSERT_EQ(equi.size(), 1U) << sql;
        EXPECT_EQ(equi[0].slot_a, 0) << sql;
        EXPECT_EQ(equi[0].slot_b, 1) << sql;
        EXPECT_EQ(equi[0].column_pairs, (std::vector<std::pair<std::string, std::string>>{pair})) << sql;
    }

    // Hand-built clauses (EdgesFromClauses) read a qualifier as a range name:
    // t is the second item here, under its alias, though the first is the table t.
    TableRef first;
    first.table_name = "t";
    first.alias = "u";
    TableRef second;
    second.table_name = "u";
    second.alias = "t";
    JoinClause join;
    join.right_table = second;
    auto eq = std::make_unique<BinaryOp>();
    eq->op = BinaryOp::Op::EQ;
    auto left = std::make_unique<ColumnRef>();
    left->table_name = "u";
    left->column_name = "id";
    auto right = std::make_unique<ColumnRef>();
    right->table_name = "t";
    right->column_name = "id";
    eq->left = std::move(left);
    eq->right = std::move(right);
    join.on_condition = std::move(eq);
    std::vector<JoinClause> joins;
    joins.push_back(std::move(join));
    std::vector<TableStats> stats(2);
    for (auto& s : stats) {
        s.row_count = 100;
        s.distinct_counts["id"] = 100;
    }
    const auto features = JoinOrderOptimizer::BuildFeatureVector({first, second}, joins, stats);
    EXPECT_EQ(features[6 * 3], 1.0f);  // the (0, 1) pair is joined
    EXPECT_EQ(JoinOrderOptimizer::EstimateStepRows({0, 1}, {first, second}, joins, stats).back(), 100.0);

    // Through SQL, the same names answer by slot.
    EXPECT_EQ(RowsOf("SELECT u.id, t.e FROM t u, u t WHERE u.id = t.id"), (std::vector<std::string>{"1|10", "2|30", "3|40"}));
}

TEST_F(NameResolverTest, QualifiedStarInsideAnExpressionIsRefused) {
    // A whole row isn't a value yet, so COUNT(u.*) can't count u's padded rows as NULL.
    EXPECT_EQ(ErrorOf("SELECT t.id, COUNT(u.*) FROM t LEFT JOIN u ON t.id = u.id GROUP BY t.id"),
              "0A000 u.* inside an expression isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE t.* IS NULL"), "0A000 t.* inside an expression isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT t.* + 1 FROM t"), "0A000 t.* inside an expression isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT id FROM t ORDER BY t.*"), "0A000 t.* inside an expression isn't supported yet");
    // Its qualifier must name an item first.
    EXPECT_EQ(ErrorOf("SELECT COUNT(zz.*) FROM t"), "42P01 missing FROM-clause entry for table \"zz\"");
    EXPECT_EQ(ErrorOf("SELECT COUNT(t.*) FROM t x"), "42P01 invalid reference to FROM-clause entry for table \"t\"");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t JOIN u ON w.* IS NULL JOIN w ON w.k = t.k"), "42P01 missing FROM-clause entry for table \"w\"");

    // A whole select item in parentheses still lists the item's columns, as in Postgres.
    EXPECT_EQ(NamesOf("SELECT (w.*) FROM w"), (std::vector<std::string>{"k", "b", "z"}));
    EXPECT_EQ(NamesOf("SELECT id, ((t.*)) FROM t"), (std::vector<std::string>{"id", "id", "k", "b"}));
    EXPECT_EQ(ErrorOf("SELECT (zz.*) FROM t"), "42P01 missing FROM-clause entry for table \"zz\"");
}

TEST_F(NameResolverTest, OrderByMatchesTheVisibleOutputNames) {
    // An aggregate over an expression is named by its place, as its output shows.
    EXPECT_EQ(OrderedRowsOf("SELECT SUM(id + b), k FROM t GROUP BY k ORDER BY sum_expr_0 DESC, k"),
              (std::vector<std::string>{"44.0|3", "33.0|1", "33.0|2"}));
    EXPECT_EQ(OrderedRowsOf("SELECT SUM(id + b) AS s, SUM(id * b) FROM t ORDER BY sum_expr_1"), (std::vector<std::string>{"110.0|300.0"}));
    // Two unnamed expressions share my name expr: the first one sorts, as binding by name did.
    EXPECT_EQ(OrderedRowsOf("SELECT id + 1, k + 1 FROM t ORDER BY expr"), (std::vector<std::string>{"2|2", "3|2", "4|3", "5|4"}));
    // An alias comes before my own derived name.
    EXPECT_EQ(OrderedRowsOf("SELECT k + 1, id AS expr FROM t ORDER BY expr DESC"), (std::vector<std::string>{"4|4", "3|3", "2|2", "2|1"}));
    // A plain column's name and an alias, as Postgres names them, can be ambiguous.
    EXPECT_EQ(ErrorOf("SELECT id, k AS id FROM t ORDER BY id"), "42702 ORDER BY \"id\" is ambiguous");
}

TEST_F(NameResolverTest, LiteralsOfAnotherTypeAreAnotherExpression) {
    const auto literal = [](Value value, std::optional<std::string> text = std::nullopt) {
        auto lit = std::make_unique<Literal>();
        lit->value = std::move(value);
        lit->text = std::move(text);
        return lit;
    };
    EXPECT_TRUE(ExpressionEquals(literal(Value(int32_t{2})).get(), literal(Value(int32_t{2})).get()));
    EXPECT_FALSE(ExpressionEquals(literal(Value(int32_t{2})).get(), literal(Value(2.0), "2.0").get()));
    EXPECT_FALSE(ExpressionEquals(literal(Value(2.0), "2.0").get(), literal(Value(2.0), "2.00").get()));
    EXPECT_TRUE(ExpressionEquals(literal(Value()).get(), literal(Value()).get()));
    EXPECT_FALSE(ExpressionEquals(literal(Value()).get(), literal(Value(int32_t{0})).get()));
    EXPECT_FALSE(ExpressionEquals(literal(Value(int32_t{1})).get(), literal(Value(std::string("x"))).get()));
    EXPECT_FALSE(ExpressionEquals(literal(Value(int32_t{1})).get(), nullptr));
    EXPECT_TRUE(ExpressionEquals(nullptr, nullptr));

    // Stars compare by the item they name.
    StarExpr all;
    StarExpr of_t;
    of_t.table = "t";
    StarExpr of_u;
    of_u.table = "u";
    EXPECT_TRUE(ExpressionEquals(&of_t, of_t.Clone().get()));
    EXPECT_FALSE(ExpressionEquals(&of_t, &of_u));
    EXPECT_FALSE(ExpressionEquals(&of_t, &all));

    // Two aggregates that differ only in a literal's type are two outputs.
    EXPECT_EQ(RowsOf("SELECT SUM(id / 2), SUM(id / 2.0) FROM t"), (std::vector<std::string>{"4.0|5.0"}));
    EXPECT_EQ(RowsOf("SELECT COUNT(CASE WHEN k = 1 THEN 1 END), COUNT(CASE WHEN k = 1 THEN 'x' END) FROM t"),
              (std::vector<std::string>{"2|2"}));
    // So are two outputs sharing a name.
    EXPECT_EQ(ErrorOf("SELECT 1 AS a, 'x' AS a FROM t ORDER BY a"), "42702 ORDER BY \"a\" is ambiguous");
    EXPECT_EQ(ErrorOf("SELECT id / 2 AS a, id / 2.0 AS a FROM t ORDER BY a"), "42702 ORDER BY \"a\" is ambiguous");
}

TEST_F(NameResolverTest, SortKeysKeepTheirWrittenNames) {
    // u.id is selected as n; the sort reads that output by id, still written u.id.
    const std::string sql = "SELECT u.id AS n, u.e FROM u ORDER BY u.id DESC";
    const Planned planned = PlanFor(sql);
    const PlanNode* sort = FindType(*planned.plan, PlanNodeType::SORT);
    ASSERT_NE(sort, nullptr);
    const auto& key = static_cast<const ColumnRef&>(*static_cast<const SortPlanNode*>(sort)->order_by[0].expr);
    EXPECT_EQ(test::ExprText(&key), "u.id@0");
    EXPECT_EQ(key.column_id, sort->children[0]->output_schema.GetColumn(0).id);
    EXPECT_EQ(OrderedRowsOf(sql), (std::vector<std::string>{"3|40", "2|30", "1|10"}));
}

TEST_F(NameResolverTest, ResolvesTheStatementInPlace) {
    // Direct: ids filled, stars expanded in scope order, ORDER BY outputs marked.
    uint32_t next = 1;
    const std::vector<ScopeItem> scope = {Item("x", "t", {"id", "k"}, next), Item("u", "u", {"id", "e"}, next)};
    auto stmt = Parser("SELECT *, x.k AS kk FROM t x JOIN u ON x.id = u.id WHERE e > 1 ORDER BY kk, u.e").Parse();
    ResolveNames(*stmt, scope);

    ASSERT_EQ(stmt->select_list.size(), 5U);
    const std::vector<uint32_t> want_ids = {1, 2, 3, 4, 2};
    for (size_t i = 0; i < want_ids.size(); ++i) {
        ASSERT_EQ(stmt->select_list[i].expr->type, ExprType::COLUMN_REF) << i;
        EXPECT_EQ(static_cast<const ColumnRef&>(*stmt->select_list[i].expr).column_id, want_ids[i]) << i;
    }
    std::vector<const ColumnRef*> on_refs;
    RefsIn(stmt->joins[0].on_condition.get(), on_refs);
    ASSERT_EQ(on_refs.size(), 2U);
    EXPECT_EQ(on_refs[0]->column_id, 1U);
    EXPECT_EQ(on_refs[1]->column_id, 3U);
    EXPECT_EQ(on_refs[0]->table_name, std::optional<std::string>("x"));  // as written

    ASSERT_EQ(stmt->order_by.size(), 2U);
    EXPECT_EQ(stmt->order_by[0].output, std::optional<size_t>(4));
    EXPECT_FALSE(stmt->order_by[1].output.has_value());
    EXPECT_EQ(static_cast<const ColumnRef&>(*stmt->order_by[1].expr).column_id, 4U);

    // A star with nothing named after it expands one item.
    auto qualified = Parser("SELECT u.* FROM t x JOIN u ON x.id = u.id").Parse();
    ResolveNames(*qualified, scope);
    ASSERT_EQ(qualified->select_list.size(), 2U);
    EXPECT_EQ(static_cast<const ColumnRef&>(*qualified->select_list[0].expr).column_id, 3U);
}

}  // namespace shilmandb
