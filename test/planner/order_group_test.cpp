#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace shilmandb {

namespace {

// Loads .tbl lines (fields split by '|', \N for NULL) into a new columnar table.
void LoadLines(Database& db, const std::string& name, const Schema& schema, const std::vector<std::string>& lines) {
    const std::string path = (std::filesystem::temp_directory_path() / ("shilmandb_order_group_" + name + "_" + std::to_string(::getpid()) + ".tbl")).string();
    {
        std::ofstream out(path, std::ios::trunc);
        for (const auto& line : lines) out << line << '\n';
    }
    LoadOptions options;
    options.threads = 1;
    options.null_text = "\\N";
    db.LoadTable(name, schema, path, options);
    std::filesystem::remove(path);
}

// A result's rows in order, cells joined by '|', NULL as NULL.
std::vector<std::string> RowsIn(const QueryResult& result) {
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

// What fn throws: its SQLSTATE, a space, then its text; or "no error".
std::string StateOf(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

// The node types from the root down the first children.
std::vector<PlanNodeType> Spine(const PlanNode* node) {
    std::vector<PlanNodeType> out;
    for (; node != nullptr; node = node->children.empty() ? nullptr : node->children[0].get()) out.push_back(node->type);
    return out;
}

// The first node of this type, depth first, or null.
const PlanNode* Find(const PlanNode& root, PlanNodeType type) {
    if (root.type == type) return &root;
    for (const auto& child : root.children) {
        if (const PlanNode* found = Find(*child, type)) return found;
    }
    return nullptr;
}

}  // namespace

// ORDER BY and GROUP BY by position, alias and expression, hidden sort keys,
// NULLS FIRST / LAST and HAVING over aggregates, as the database's planner builds them.
class ParallelOrderGroupPlanTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_order_group_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        LoadLines(*db_, "t", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER, true), Column("s", TypeId::VARCHAR, true)}),
                  {"1|20|x", "2|\\N|y", "3|10|\\N", "4|30|w", "5|10|z"});
        // Columns named like the planner's own output names.
        LoadLines(*db_, "x", Schema({Column("expr", TypeId::INTEGER), Column("id", TypeId::INTEGER), Column("count_star", TypeId::INTEGER)}),
                  {"3|1|9", "1|2|8", "2|3|7"});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    [[nodiscard]] std::vector<std::string> Rows(const std::string& sql) const { return RowsIn(db_->ExecuteSQL(sql)); }

    [[nodiscard]] std::string ErrorOf(const std::string& sql) const {
        return StateOf([&] { (void)db_->ExecuteSQL(sql); });
    }

    // The database's plan, as ExecuteSQL plans it.
    [[nodiscard]] std::unique_ptr<PlanNode> PlanOf(const std::string& sql) const {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.Plan(std::move(*Parser(sql).Parse()));
    }

    // What a bare planner, the frozen reference's, does with sql.
    [[nodiscard]] std::string BareErrorOf(const std::string& sql) const {
        return StateOf([&] {
            Planner bare(db_->GetCatalog());
            (void)bare.Plan(std::move(*Parser(sql).Parse()));
        });
    }
};

// A sort key that isn't selected is a hidden column: the LIMIT stays right above
// the sort, so the compiler still folds it into a top n, and a projection drops it.
TEST_F(ParallelOrderGroupPlanTest, HiddenKeyKeepsTopN) {
    const std::vector<PlanNodeType> top_n = {PlanNodeType::PROJECTION, PlanNodeType::LIMIT, PlanNodeType::SORT, PlanNodeType::PROJECTION,
                                             PlanNodeType::SEQ_SCAN};
    const auto plan = PlanOf("SELECT a FROM t ORDER BY b LIMIT 2");
    EXPECT_EQ(Spine(plan.get()), top_n);
    EXPECT_EQ(plan->output_schema.GetColumnCount(), 1u);
    EXPECT_EQ(plan->output_schema.GetColumn(0).name, "a");
    EXPECT_EQ(static_cast<const LimitPlanNode&>(*plan->children[0]).limit, 2);
    const PlanNode& inner = *plan->children[0]->children[0]->children[0];
    ASSERT_EQ(inner.output_schema.GetColumnCount(), 2u);
    EXPECT_TRUE(inner.output_schema.GetColumn(1).nullable);  // b may be NULL
    EXPECT_EQ(Rows("SELECT a FROM t ORDER BY b LIMIT 2"), (std::vector<std::string>{"3", "5"}));

    // A string hidden key, descending: NULL first.
    EXPECT_EQ(Spine(PlanOf("SELECT a FROM t ORDER BY s DESC LIMIT 2").get()), top_n);
    EXPECT_EQ(Rows("SELECT a FROM t ORDER BY s DESC LIMIT 2"), (std::vector<std::string>{"3", "5"}));
    EXPECT_EQ(Rows("SELECT a FROM t ORDER BY s, a"), (std::vector<std::string>{"4", "1", "2", "5", "3"}));

    // NULLS FIRST on a hidden key; with no LIMIT the projection sits right on the sort.
    const auto nulls_first = PlanOf("SELECT a FROM t ORDER BY b NULLS FIRST, a");
    EXPECT_EQ(Spine(nulls_first.get()), (std::vector<PlanNodeType>{PlanNodeType::PROJECTION, PlanNodeType::SORT, PlanNodeType::PROJECTION, PlanNodeType::SEQ_SCAN}));
    EXPECT_EQ(Rows("SELECT a FROM t ORDER BY b NULLS FIRST, a"), (std::vector<std::string>{"2", "3", "5", "1", "4"}));

    // An aggregate not selected: computed by the aggregate, sorted on, dropped.
    const std::string by_sum = "SELECT s FROM t GROUP BY s ORDER BY SUM(b) DESC NULLS LAST, s";
    EXPECT_EQ(Spine(PlanOf(by_sum).get()), (std::vector<PlanNodeType>{PlanNodeType::PROJECTION, PlanNodeType::SORT, PlanNodeType::PROJECTION,
                                                                       PlanNodeType::AGGREGATE, PlanNodeType::SEQ_SCAN}));
    EXPECT_EQ(Rows(by_sum), (std::vector<std::string>{"w", "x", "z", "NULL", "y"}));

    // A key that reads only selected columns sorts above the projection, as before.
    EXPECT_EQ(Spine(PlanOf("SELECT a, b FROM t ORDER BY b + a LIMIT 2").get()),
              (std::vector<PlanNodeType>{PlanNodeType::LIMIT, PlanNodeType::SORT, PlanNodeType::PROJECTION, PlanNodeType::SEQ_SCAN}));
}

// GROUP BY reads a bare name as an input column first, ORDER BY as an output first.
TEST_F(ParallelOrderGroupPlanTest, GroupByAliasReadsInputFirst) {
    EXPECT_EQ(ErrorOf("SELECT b AS a FROM t GROUP BY a"),
              "42803 column \"t.b\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(ErrorOf("SELECT s AS b, COUNT(*) FROM t GROUP BY b"),
              "42803 column \"t.s\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(Rows("SELECT b AS a, a AS b FROM t ORDER BY a, b"), (std::vector<std::string>{"10|3", "10|5", "20|1", "30|4", "NULL|2"}));

    // A name no input column has is an alias: the query groups by its expression.
    const std::string alias = "SELECT b + 1 AS c, COUNT(*) FROM t GROUP BY c ORDER BY c";
    EXPECT_EQ(Rows(alias), (std::vector<std::string>{"11|2", "21|1", "31|1", "NULL|1"}));
    const auto alias_plan = PlanOf(alias);
    const auto* agg = static_cast<const AggregatePlanNode*>(Find(*alias_plan, PlanNodeType::AGGREGATE));
    ASSERT_NE(agg, nullptr);
    ASSERT_EQ(agg->group_by_exprs.size(), 1u);
    EXPECT_EQ(agg->group_by_exprs[0]->type, ExprType::BINARY_OP);

    // An alias two different outputs share is ambiguous; one expression twice isn't.
    EXPECT_EQ(ErrorOf("SELECT b AS x, a AS x FROM t GROUP BY x"), "42702 GROUP BY \"x\" is ambiguous");
    EXPECT_EQ(Rows("SELECT b AS x, b AS x FROM t GROUP BY x ORDER BY 1"), (std::vector<std::string>{"10|10", "20|20", "30|30", "NULL|NULL"}));
}

// A select, HAVING or ORDER BY expression equal to a GROUP BY expression reads its column.
TEST_F(ParallelOrderGroupPlanTest, SelectExpressionMatchingAKeyReadsTheKey) {
    const auto plan = PlanOf("SELECT b + 1, COUNT(*) FROM t GROUP BY b + 1");
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    const auto& projection = static_cast<const ProjectionPlanNode&>(*plan);
    const auto* key = dynamic_cast<const ColumnRef*>(projection.expressions[0].get());
    ASSERT_NE(key, nullptr);
    EXPECT_EQ(key->bound_index, 0u);
    const PlanNode& agg = *plan->children[0];
    ASSERT_EQ(agg.type, PlanNodeType::AGGREGATE);
    EXPECT_EQ(agg.output_schema.GetColumn(0).type, TypeId::INTEGER);
    EXPECT_TRUE(agg.output_schema.GetColumn(0).nullable);

    // Inside a bigger expression too.
    const auto bigger = PlanOf("SELECT (b + 1) * 2 FROM t GROUP BY b + 1");
    const auto* mul = dynamic_cast<const BinaryOp*>(static_cast<const ProjectionPlanNode&>(*bigger).expressions[0].get());
    ASSERT_NE(mul, nullptr);
    const auto* inner = dynamic_cast<const ColumnRef*>(mul->left.get());
    ASSERT_NE(inner, nullptr);
    EXPECT_EQ(inner->bound_index, 0u);
    EXPECT_EQ(RowsIn(db_->ExecuteSQL("SELECT (b + 1) * 2 FROM t GROUP BY b + 1 ORDER BY 1")), (std::vector<std::string>{"22", "42", "62", "NULL"}));

    // A key over a NOT NULL column can't be NULL.
    EXPECT_FALSE(PlanOf("SELECT a + 1 FROM t GROUP BY a + 1")->children[0]->output_schema.GetColumn(0).nullable);

    // HAVING and ORDER BY read the key; a column outside it is refused.
    EXPECT_EQ(Rows("SELECT COUNT(*) FROM t GROUP BY b + 1 HAVING b + 1 > 15 ORDER BY b + 1 DESC"), (std::vector<std::string>{"1", "1"}));
    EXPECT_EQ(ErrorOf("SELECT b FROM t GROUP BY b + 1"), "42803 column \"t.b\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(ErrorOf("SELECT b + 1 FROM t GROUP BY b + 1 ORDER BY a"),
              "42803 column \"t.a\" must appear in the GROUP BY clause or be used in an aggregate function");
}

// A bare ORDER BY name equal to one of the planner's own output names reads an
// input column of that name; an alias or a plain column's name still wins.
TEST_F(ParallelOrderGroupPlanTest, DerivedOutputNameYieldsToAnInputColumn) {
    EXPECT_EQ(Rows("SELECT id + 0 FROM x ORDER BY expr"), (std::vector<std::string>{"2", "3", "1"}));
    EXPECT_EQ(Rows("SELECT id + 0 AS expr FROM x ORDER BY expr"), (std::vector<std::string>{"1", "2", "3"}));
    EXPECT_EQ(Rows("SELECT id + 0, expr FROM x ORDER BY expr DESC"), (std::vector<std::string>{"1|3", "3|2", "2|1"}));
    EXPECT_EQ(ErrorOf("SELECT COUNT(*) FROM x GROUP BY id ORDER BY count_star"),
              "42803 column \"x.count_star\" must appear in the GROUP BY clause or be used in an aggregate function");
    // With no such input column the derived name still names the output.
    EXPECT_EQ(Rows("SELECT a + 1 FROM t ORDER BY expr DESC"), (std::vector<std::string>{"6", "5", "4", "3", "2"}));
    EXPECT_EQ(Rows("SELECT b, COUNT(*) FROM t GROUP BY b ORDER BY count_star DESC, b"), (std::vector<std::string>{"10|2", "20|1", "30|1", "NULL|1"}));
}

// Integer constants are output positions; other constants are refused as Postgres refuses them.
TEST_F(ParallelOrderGroupPlanTest, PositionsAndConstants) {
    EXPECT_EQ(Rows("SELECT a, b FROM t ORDER BY 2 DESC, 1"), (std::vector<std::string>{"2|NULL", "4|30", "1|20", "3|10", "5|10"}));
    EXPECT_EQ(Rows("SELECT b, COUNT(*) FROM t GROUP BY 1 ORDER BY 2 DESC, 1"), (std::vector<std::string>{"10|2", "20|1", "30|1", "NULL|1"}));
    const auto plan = PlanOf("SELECT a, b FROM t ORDER BY 2");
    const auto& sort = static_cast<const SortPlanNode&>(*plan);
    ASSERT_EQ(sort.type, PlanNodeType::SORT);
    const auto* key = dynamic_cast<const ColumnRef*>(sort.order_by[0].expr.get());
    ASSERT_NE(key, nullptr);
    EXPECT_EQ(key->bound_index, 1u);

    EXPECT_EQ(ErrorOf("SELECT a, b FROM t ORDER BY 3"), "42P10 ORDER BY position 3 is not in select list");
    EXPECT_EQ(ErrorOf("SELECT a FROM t ORDER BY 0"), "42P10 ORDER BY position 0 is not in select list");
    EXPECT_EQ(ErrorOf("SELECT a FROM t ORDER BY -1"), "42P10 ORDER BY position -1 is not in select list");
    EXPECT_EQ(ErrorOf("SELECT a FROM t GROUP BY 2"), "42P10 GROUP BY position 2 is not in select list");
    EXPECT_EQ(ErrorOf("SELECT a, COUNT(*) FROM t GROUP BY 2"), "42803 aggregate functions are not allowed in GROUP BY");
    for (const std::string key_text : {"'x'", "1.5", "NULL", "-1.5", "true"}) {
        EXPECT_EQ(ErrorOf("SELECT a FROM t ORDER BY " + key_text), "42601 non-integer constant in ORDER BY") << key_text;
        EXPECT_EQ(ErrorOf("SELECT COUNT(*) FROM t GROUP BY " + key_text), "42601 non-integer constant in GROUP BY") << key_text;
    }
    // Every leading minus folds into the constant, as Postgres's grammar folds it.
    EXPECT_EQ(Rows("SELECT b, a FROM t ORDER BY - -1, 2"), (std::vector<std::string>{"10|3", "10|5", "20|1", "30|4", "NULL|2"}));
    EXPECT_EQ(Rows("SELECT s, a FROM t ORDER BY -(-2) DESC"), (std::vector<std::string>{"z|5", "w|4", "NULL|3", "y|2", "x|1"}));
    EXPECT_EQ(Rows("SELECT b, COUNT(*) FROM t GROUP BY - -1 ORDER BY 1"), (std::vector<std::string>{"10|2", "20|1", "30|1", "NULL|1"}));
    EXPECT_EQ(ErrorOf("SELECT a FROM t ORDER BY - -3"), "42P10 ORDER BY position 3 is not in select list");
    EXPECT_EQ(ErrorOf("SELECT a FROM t ORDER BY - - 1.5"), "42601 non-integer constant in ORDER BY");
    EXPECT_EQ(ErrorOf("SELECT b FROM t GROUP BY - - 1.5"), "42601 non-integer constant in GROUP BY");
    EXPECT_EQ(ErrorOf("SELECT b, COUNT(*) FROM t GROUP BY -(-2)"), "42803 aggregate functions are not allowed in GROUP BY");
    // A bad name in the select list comes first, as in Postgres.
    EXPECT_EQ(ErrorOf("SELECT zz FROM t ORDER BY 5"), "42703 column \"zz\" does not exist");
    // A DATE constant and an expression over constants sort by their value.
    EXPECT_EQ(Rows("SELECT a FROM t ORDER BY DATE '2024-01-01', a DESC"), (std::vector<std::string>{"5", "4", "3", "2", "1"}));
    EXPECT_EQ(Rows("SELECT COUNT(*) FROM t GROUP BY DATE '2024-01-01'"), (std::vector<std::string>{"5"}));
}

// Aggregates where Postgres allows none, and columns outside every key and aggregate.
TEST_F(ParallelOrderGroupPlanTest, AggregatesAndColumnsWhereNoneMayStand) {
    EXPECT_EQ(ErrorOf("SELECT a FROM t WHERE COUNT(*) > 1"), "42803 aggregate functions are not allowed in WHERE");
    EXPECT_EQ(ErrorOf("SELECT b FROM t GROUP BY b + COUNT(*)"), "42803 aggregate functions are not allowed in GROUP BY");
    EXPECT_EQ(ErrorOf("SELECT t.a FROM t JOIN x ON COUNT(*) > 1"), "42803 aggregate functions are not allowed in JOIN conditions");
    EXPECT_EQ(ErrorOf("SELECT SUM(COUNT(*)) FROM t"), "42803 aggregate function calls cannot be nested");
    // An aggregate's argument resolves first, as in Postgres: a bad name inside is 42703,
    // and an aggregate inside one in WHERE, GROUP BY or ON gets that clause's text.
    for (const std::string sql : {"SELECT a FROM t WHERE COUNT(zz) > 1", "SELECT SUM(COUNT(zz)) FROM t", "SELECT b FROM t GROUP BY COUNT(zz)",
                                  "SELECT t.a FROM t JOIN x ON COUNT(zz) > 1"}) {
        EXPECT_EQ(ErrorOf(sql), "42703 column \"zz\" does not exist") << sql;
    }
    EXPECT_EQ(ErrorOf("SELECT a FROM t WHERE COUNT(SUM(a)) > 1"), "42803 aggregate functions are not allowed in WHERE");
    EXPECT_EQ(ErrorOf("SELECT b FROM t GROUP BY SUM(COUNT(a))"), "42803 aggregate functions are not allowed in GROUP BY");
    EXPECT_EQ(ErrorOf("SELECT t.a FROM t JOIN x ON SUM(COUNT(t.a)) > 1"), "42803 aggregate functions are not allowed in JOIN conditions");
    EXPECT_EQ(ErrorOf("SELECT a, COUNT(*) FROM t"), "42803 column \"t.a\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(ErrorOf("SELECT y.a FROM t y GROUP BY y.b"), "42803 column \"y.a\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(ErrorOf("SELECT COUNT(*) FROM t HAVING a > 1"), "42803 column \"t.a\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(ErrorOf("SELECT a FROM t HAVING a > 1"), "42803 column \"t.a\" must appear in the GROUP BY clause or be used in an aggregate function");
    EXPECT_EQ(ErrorOf("SELECT b, COUNT(*) AS n FROM t GROUP BY b HAVING n > 1"), "42703 column \"n\" does not exist");
}

// HAVING's aggregates are computed by the aggregate, shared with the select list when equal.
TEST_F(ParallelOrderGroupPlanTest, HavingOverAggregates) {
    const std::string sql = "SELECT b, COUNT(*) FROM t GROUP BY b HAVING SUM(a) > 3 AND COUNT(*) >= 1 ORDER BY b";
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|2", "30|1"}));
    const auto plan = PlanOf(sql);
    const auto* having = static_cast<const FilterPlanNode*>(Find(*plan, PlanNodeType::FILTER));
    ASSERT_NE(having, nullptr);
    ASSERT_EQ(having->children[0]->type, PlanNodeType::AGGREGATE);
    EXPECT_EQ(static_cast<const AggregatePlanNode&>(*having->children[0]).aggregate_funcs.size(), 2u);  // COUNT(*) once, SUM(a)

    // With no GROUP BY the aggregate is global, then filtered.
    EXPECT_EQ(Rows("SELECT COUNT(*) FROM t HAVING COUNT(*) > 4"), (std::vector<std::string>{"5"}));
    EXPECT_TRUE(Rows("SELECT COUNT(*) FROM t HAVING COUNT(*) > 5").empty());
    EXPECT_EQ(Rows("SELECT 1 FROM t HAVING 1 = 1"), (std::vector<std::string>{"1"}));
    EXPECT_EQ(Rows("SELECT MAX(s) FROM t WHERE a > 9 HAVING COUNT(*) = 0"), (std::vector<std::string>{"NULL"}));
}

// NULLS FIRST and NULLS LAST reach the sort; without them NULL stays last ascending.
TEST_F(ParallelOrderGroupPlanTest, NullsFirstAndLast) {
    EXPECT_EQ(Rows("SELECT b FROM t ORDER BY b NULLS FIRST"), (std::vector<std::string>{"NULL", "10", "10", "20", "30"}));
    EXPECT_EQ(Rows("SELECT b FROM t ORDER BY b DESC NULLS LAST"), (std::vector<std::string>{"30", "20", "10", "10", "NULL"}));
    EXPECT_EQ(Rows("SELECT b FROM t ORDER BY b"), (std::vector<std::string>{"10", "10", "20", "30", "NULL"}));
    EXPECT_EQ(Rows("SELECT b FROM t ORDER BY b DESC"), (std::vector<std::string>{"NULL", "30", "20", "10", "10"}));
    // Ties on the key still break on the other columns with NULL last.
    EXPECT_EQ(Rows("SELECT b, s FROM t ORDER BY b NULLS FIRST"), (std::vector<std::string>{"NULL|y", "10|z", "10|NULL", "20|x", "30|w"}));

    const auto plan = PlanOf("SELECT b FROM t ORDER BY b NULLS FIRST, b DESC");
    const auto& sort = static_cast<const SortPlanNode&>(*plan);
    ASSERT_EQ(sort.type, PlanNodeType::SORT);
    EXPECT_EQ(sort.order_by[0].nulls_first, std::optional<bool>(true));
    EXPECT_EQ(sort.order_by[1].nulls_first, std::nullopt);
    EXPECT_NE(test::DumpPlan(*plan).find("b@0 ASC NULLS FIRST, b@0 DESC"), std::string::npos) << test::DumpPlan(*plan);
}

// A bare planner plans only what the frozen reference runs: each new shape is refused.
TEST_F(ParallelOrderGroupPlanTest, BarePlannerRefusesNewShapes) {
    const std::pair<std::string, std::string> cases[] = {
        {"SELECT a FROM t ORDER BY 1", "0A000 ORDER BY position isn't supported yet"},
        {"SELECT a FROM t ORDER BY a NULLS FIRST", "0A000 NULLS FIRST isn't supported yet"},
        {"SELECT a FROM t ORDER BY a DESC NULLS LAST", "0A000 NULLS LAST isn't supported yet"},
        {"SELECT a FROM t ORDER BY b", "0A000 ORDER BY a key that isn't selected isn't supported yet"},
        {"SELECT b FROM t GROUP BY b ORDER BY COUNT(*)", "0A000 ORDER BY a key that isn't selected isn't supported yet"},
        {"SELECT b, COUNT(*) FROM t GROUP BY 1", "0A000 GROUP BY position isn't supported yet"},
        {"SELECT b + 1 AS c, COUNT(*) FROM t GROUP BY c", "0A000 GROUP BY an alias isn't supported yet"},
        {"SELECT b + 1, COUNT(*) FROM t GROUP BY b + 1", "0A000 GROUP BY an expression isn't supported yet"},
        {"SELECT b FROM t GROUP BY b HAVING COUNT(*) > 1", "0A000 HAVING with an aggregate isn't supported yet"},
        // Errors are the database planner's.
        {"SELECT a FROM t ORDER BY 2", "42P10 ORDER BY position 2 is not in select list"},
        {"SELECT a FROM t ORDER BY 'x'", "42601 non-integer constant in ORDER BY"},
        {"SELECT a, b FROM t GROUP BY a", "42803 column \"t.b\" must appear in the GROUP BY clause or be used in an aggregate function"},
        // What the reference ran before still plans.
        {"SELECT b, COUNT(*) FROM t GROUP BY b HAVING b > 1 ORDER BY b, COUNT(*) DESC", "no error"},
        {"SELECT a, b FROM t ORDER BY b + a DESC, a", "no error"},
    };
    for (const auto& [sql, want] : cases) EXPECT_EQ(BareErrorOf(sql), want) << sql;
}

// Hidden keys, NULLS FIRST / LAST and expression keys over several row groups give the
// same rows at one thread, at 18 and with every breaker spilling.
class ParallelOrderGroupTest : public ParallelOrderGroupPlanTest {};

TEST_F(ParallelOrderGroupTest, SameRowsAtAnyThreadCountAndSpilled) {
    constexpr int kRows = 3 * 65536 + 1000;
    std::vector<std::string> lines;
    lines.reserve(kRows);
    for (int i = 0; i < kRows; ++i) {
        const std::string k = i % 7 == 3 ? "\\N" : std::to_string((i * 37) % 101);
        const std::string s = i % 5 == 1 ? "\\N" : "s" + std::to_string((i * 13) % 17);
        lines.push_back(std::to_string(i) + "|" + k + "|" + s);
    }
    LoadLines(*db_, "big", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER, true), Column("s", TypeId::VARCHAR, true)}), lines);

    const std::string queries[] = {
        "SELECT id FROM big ORDER BY k NULLS FIRST, s DESC NULLS LAST, id LIMIT 40",
        "SELECT id, s FROM big ORDER BY k DESC NULLS LAST, id DESC LIMIT 3000",
        "SELECT k / 10, COUNT(*), MAX(s) FROM big GROUP BY k / 10 HAVING COUNT(*) > 100 ORDER BY 1 NULLS FIRST",
        "SELECT s FROM big GROUP BY s ORDER BY SUM(k) DESC NULLS LAST, s NULLS FIRST",
    };
    for (const auto& sql : queries) {
        QueryOptions one;
        one.threads = 1;
        const std::vector<std::string> want = RowsIn(db_->ExecuteSQL(sql, one));
        ASSERT_FALSE(want.empty()) << sql;
        QueryOptions many;
        many.threads = 18;
        EXPECT_EQ(RowsIn(db_->ExecuteSQL(sql, many)), want) << sql;
        many.spill_everything = true;
        EXPECT_EQ(RowsIn(db_->ExecuteSQL(sql, many)), want) << sql << " (spilled)";
    }

    // The first query's order, checked against its keys directly.
    QueryOptions one;
    one.threads = 1;
    const QueryResult all = db_->ExecuteSQL("SELECT k, s, id FROM big ORDER BY k NULLS FIRST, s DESC NULLS LAST, id LIMIT 40000", one);
    const auto key = [&](size_t r) {
        const Tuple& t = all.tuples[r];
        const bool k_null = t.IsNull(0);
        const bool s_null = t.IsNull(1);
        // NULL k first; then k ascending; s descending with NULL last; then id.
        return std::make_tuple(!k_null, k_null ? 0 : t.GetValue(all.schema, 0).integer_, s_null, s_null ? std::string() : t.GetValue(all.schema, 1).ToString(),
                               t.GetValue(all.schema, 2).integer_);
    };
    for (size_t r = 1; r < all.tuples.size(); ++r) {
        const auto prev = key(r - 1);
        const auto cur = key(r);
        // s is descending: compare it the other way round.
        const bool ordered = std::get<0>(prev) != std::get<0>(cur) ? std::get<0>(prev) < std::get<0>(cur)
                             : std::get<1>(prev) != std::get<1>(cur) ? std::get<1>(prev) < std::get<1>(cur)
                             : std::get<2>(prev) != std::get<2>(cur) ? std::get<2>(prev) < std::get<2>(cur)
                             : std::get<3>(prev) != std::get<3>(cur) ? std::get<3>(prev) > std::get<3>(cur)
                                                                     : std::get<4>(prev) < std::get<4>(cur);
        ASSERT_TRUE(ordered) << "row " << r;
    }
}

}  // namespace shilmandb
