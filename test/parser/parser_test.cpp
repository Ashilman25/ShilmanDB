#include <gtest/gtest.h>
#include "parser/parser.hpp"
#include "parser/parse_exception.hpp"
#include "planner/plan_dump.hpp"
#include "types/value.hpp"

#include <optional>
#include <string>
#include <utility>

namespace shilmandb {

// Helper: downcast Expression* to a specific type
template <typename T>
const T* As(const Expression* expr) {
    return dynamic_cast<const T*>(expr);
}

// -----------------------------------------------------------------------
// Test 1: SimpleSelectStar
// -----------------------------------------------------------------------
TEST(ParserTest, SimpleSelectStar) {
    Parser parser("SELECT * FROM lineitem");
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->select_list.size(), 1u);
    ASSERT_NE(As<StarExpr>(stmt->select_list[0].expr.get()), nullptr);

    ASSERT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->from_clause[0].table_name, "lineitem");
    EXPECT_FALSE(stmt->from_clause[0].alias.has_value());

    EXPECT_TRUE(stmt->joins.empty());
    EXPECT_EQ(stmt->where_clause, nullptr);
    EXPECT_TRUE(stmt->group_by.empty());
    EXPECT_EQ(stmt->having, nullptr);
    EXPECT_TRUE(stmt->order_by.empty());
    EXPECT_EQ(stmt->limit, nullptr);
}

// -----------------------------------------------------------------------
// Test 2: WhereClause
// -----------------------------------------------------------------------
TEST(ParserTest, WhereClause) {
    Parser parser("SELECT * FROM lineitem WHERE l_quantity > 25");
    auto stmt = parser.Parse();

    ASSERT_NE(stmt->where_clause, nullptr);
    auto* bin = As<BinaryOp>(stmt->where_clause.get());
    ASSERT_NE(bin, nullptr);
    EXPECT_EQ(bin->op, BinaryOp::Op::GT);

    auto* left = As<ColumnRef>(bin->left.get());
    ASSERT_NE(left, nullptr);
    EXPECT_EQ(left->column_name, "l_quantity");
    EXPECT_FALSE(left->table_name.has_value());

    auto* right = As<Literal>(bin->right.get());
    ASSERT_NE(right, nullptr);
    EXPECT_EQ(right->value.type_, TypeId::INTEGER);
    EXPECT_EQ(right->value.integer_, 25);
}

// -----------------------------------------------------------------------
// Test 3: JoinQuery
// -----------------------------------------------------------------------
TEST(ParserTest, JoinQuery) {
    Parser parser("SELECT * FROM orders o JOIN customer c ON o.o_custkey = c.c_custkey");
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->from_clause[0].table_name, "orders");
    ASSERT_TRUE(stmt->from_clause[0].alias.has_value());
    EXPECT_EQ(stmt->from_clause[0].alias.value(), "o");

    ASSERT_EQ(stmt->joins.size(), 1u);
    EXPECT_EQ(stmt->joins[0].join_type, JoinType::INNER);
    EXPECT_EQ(stmt->joins[0].right_table.table_name, "customer");
    ASSERT_TRUE(stmt->joins[0].right_table.alias.has_value());
    EXPECT_EQ(stmt->joins[0].right_table.alias.value(), "c");

    auto* cond = As<BinaryOp>(stmt->joins[0].on_condition.get());
    ASSERT_NE(cond, nullptr);
    EXPECT_EQ(cond->op, BinaryOp::Op::EQ);

    auto* lhs = As<ColumnRef>(cond->left.get());
    ASSERT_NE(lhs, nullptr);
    ASSERT_TRUE(lhs->table_name.has_value());
    EXPECT_EQ(lhs->table_name.value(), "o");
    EXPECT_EQ(lhs->column_name, "o_custkey");

    auto* rhs = As<ColumnRef>(cond->right.get());
    ASSERT_NE(rhs, nullptr);
    ASSERT_TRUE(rhs->table_name.has_value());
    EXPECT_EQ(rhs->table_name.value(), "c");
    EXPECT_EQ(rhs->column_name, "c_custkey");
}

// -----------------------------------------------------------------------
// Test 4: AggregatesAndGroupBy
// -----------------------------------------------------------------------
TEST(ParserTest, AggregatesAndGroupBy) {
    Parser parser(
        "SELECT COUNT(*), SUM(l_extendedprice) FROM lineitem "
        "GROUP BY l_returnflag ORDER BY l_returnflag");
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->select_list.size(), 2u);

    auto* count_agg = As<Aggregate>(stmt->select_list[0].expr.get());
    ASSERT_NE(count_agg, nullptr);
    EXPECT_EQ(count_agg->func, Aggregate::Func::COUNT);
    EXPECT_EQ(count_agg->arg, nullptr);

    auto* sum_agg = As<Aggregate>(stmt->select_list[1].expr.get());
    ASSERT_NE(sum_agg, nullptr);
    EXPECT_EQ(sum_agg->func, Aggregate::Func::SUM);
    auto* sum_arg = As<ColumnRef>(sum_agg->arg.get());
    ASSERT_NE(sum_arg, nullptr);
    EXPECT_EQ(sum_arg->column_name, "l_extendedprice");

    ASSERT_EQ(stmt->group_by.size(), 1u);
    auto* gb = As<ColumnRef>(stmt->group_by[0].get());
    ASSERT_NE(gb, nullptr);
    EXPECT_EQ(gb->column_name, "l_returnflag");

    ASSERT_EQ(stmt->order_by.size(), 1u);
    auto* ob = As<ColumnRef>(stmt->order_by[0].expr.get());
    ASSERT_NE(ob, nullptr);
    EXPECT_EQ(ob->column_name, "l_returnflag");
    EXPECT_TRUE(stmt->order_by[0].ascending);
}

// -----------------------------------------------------------------------
// Test 5: TPCHQuery1
// -----------------------------------------------------------------------
TEST(ParserTest, TPCHQuery1) {
    const std::string q1 = R"(
        SELECT
            l_returnflag,
            l_linestatus,
            SUM(l_quantity) AS sum_qty,
            SUM(l_extendedprice) AS sum_base_price,
            SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            AVG(l_quantity) AS avg_qty,
            AVG(l_extendedprice) AS avg_price,
            AVG(l_discount) AS avg_disc,
            COUNT(*) AS count_order
        FROM
            lineitem
        WHERE
            l_shipdate <= DATE '1998-12-01'
        GROUP BY
            l_returnflag,
            l_linestatus
        ORDER BY
            l_returnflag,
            l_linestatus
    )";
    Parser parser(q1);
    auto stmt = parser.Parse();

    EXPECT_EQ(stmt->select_list.size(), 10u);

    ASSERT_NE(As<ColumnRef>(stmt->select_list[0].expr.get()), nullptr);
    ASSERT_NE(As<ColumnRef>(stmt->select_list[1].expr.get()), nullptr);

    auto* last = As<Aggregate>(stmt->select_list[9].expr.get());
    ASSERT_NE(last, nullptr);
    EXPECT_EQ(last->func, Aggregate::Func::COUNT);
    EXPECT_EQ(last->arg, nullptr);
    ASSERT_TRUE(stmt->select_list[9].alias.has_value());
    EXPECT_EQ(stmt->select_list[9].alias.value(), "count_order");

    ASSERT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->from_clause[0].table_name, "lineitem");

    ASSERT_NE(stmt->where_clause, nullptr);
    auto* where = As<BinaryOp>(stmt->where_clause.get());
    ASSERT_NE(where, nullptr);
    EXPECT_EQ(where->op, BinaryOp::Op::LTE);
    auto* date_lit = As<Literal>(where->right.get());
    ASSERT_NE(date_lit, nullptr);
    EXPECT_EQ(date_lit->value.type_, TypeId::DATE);

    EXPECT_EQ(stmt->group_by.size(), 2u);
    EXPECT_EQ(stmt->order_by.size(), 2u);
}

// -----------------------------------------------------------------------
// Test 6: TPCHQuery3
// -----------------------------------------------------------------------
TEST(ParserTest, TPCHQuery3) {
    const std::string q3 = R"(
        SELECT
            l_orderkey,
            SUM(l_extendedprice * (1 - l_discount)) AS revenue,
            o_orderdate,
            o_shippriority
        FROM
            customer c
            JOIN orders o ON c.c_custkey = o.o_custkey
            JOIN lineitem l ON l.l_orderkey = o.o_orderkey
        WHERE
            c.c_mktsegment = 'BUILDING'
            AND o.o_orderdate < DATE '1995-03-15'
            AND l.l_shipdate > DATE '1995-03-15'
        GROUP BY
            l_orderkey,
            o_orderdate,
            o_shippriority
        ORDER BY
            revenue DESC,
            o_orderdate
        LIMIT 10
    )";
    Parser parser(q3);
    auto stmt = parser.Parse();

    EXPECT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->joins.size(), 2u);

    EXPECT_EQ(stmt->group_by.size(), 3u);

    ASSERT_EQ(stmt->order_by.size(), 2u);
    EXPECT_FALSE(stmt->order_by[0].ascending);
    EXPECT_TRUE(stmt->order_by[1].ascending);

    const auto* limit = As<Literal>(stmt->limit.get());
    ASSERT_NE(limit, nullptr);
    EXPECT_EQ(test::ExprText(limit), "INTEGER:10");
}

// -----------------------------------------------------------------------
// Test 7: TPCHQuery5
// -----------------------------------------------------------------------
TEST(ParserTest, TPCHQuery5) {
    const std::string q5 = R"(
        SELECT
            n_name,
            SUM(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            customer c
            JOIN orders o ON c.c_custkey = o.o_custkey
            JOIN lineitem l ON l.l_orderkey = o.o_orderkey
            JOIN supplier s ON l.l_suppkey = s.s_suppkey
            JOIN nation n ON c.c_nationkey = n.n_nationkey
        WHERE
            n.n_name = 'FRANCE'
            AND o.o_orderdate >= DATE '1994-01-01'
            AND o.o_orderdate < DATE '1995-01-01'
        GROUP BY
            n_name
        ORDER BY
            revenue DESC
    )";
    Parser parser(q5);
    auto stmt = parser.Parse();

    EXPECT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->joins.size(), 4u);

    EXPECT_EQ(stmt->joins[0].right_table.table_name, "orders");
    EXPECT_EQ(stmt->joins[1].right_table.table_name, "lineitem");
    EXPECT_EQ(stmt->joins[2].right_table.table_name, "supplier");
    EXPECT_EQ(stmt->joins[3].right_table.table_name, "nation");
}

// -----------------------------------------------------------------------
// Test 8: TPCHQuery6
// -----------------------------------------------------------------------
TEST(ParserTest, TPCHQuery6) {
    const std::string q6 = R"(
        SELECT
            SUM(l_extendedprice * l_discount) AS revenue
        FROM
            lineitem
        WHERE
            l_shipdate >= DATE '1994-01-01'
            AND l_shipdate < DATE '1995-01-01'
            AND l_discount >= 0.05
            AND l_discount <= 0.07
            AND l_quantity < 24
    )";
    Parser parser(q6);
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->select_list.size(), 1u);
    auto* agg = As<Aggregate>(stmt->select_list[0].expr.get());
    ASSERT_NE(agg, nullptr);
    EXPECT_EQ(agg->func, Aggregate::Func::SUM);

    EXPECT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->from_clause[0].table_name, "lineitem");
    EXPECT_TRUE(stmt->joins.empty());

    ASSERT_NE(stmt->where_clause, nullptr);
    auto* top = As<BinaryOp>(stmt->where_clause.get());
    ASSERT_NE(top, nullptr);
    EXPECT_EQ(top->op, BinaryOp::Op::AND);

    // Descend to verify DECIMAL literal in the chain
    // top->left is the inner AND chain, its right is l_discount <= 0.07
    auto* inner = As<BinaryOp>(top->left.get());
    ASSERT_NE(inner, nullptr);
    EXPECT_EQ(inner->op, BinaryOp::Op::AND);
    auto* discount_check = As<BinaryOp>(inner->right.get());
    ASSERT_NE(discount_check, nullptr);
    EXPECT_EQ(discount_check->op, BinaryOp::Op::LTE);
    auto* dec_lit = As<Literal>(discount_check->right.get());
    ASSERT_NE(dec_lit, nullptr);
    EXPECT_EQ(dec_lit->value.type_, TypeId::DECIMAL);
    EXPECT_DOUBLE_EQ(dec_lit->value.decimal_, 0.07);
}

// -----------------------------------------------------------------------
// Test 9: Aliases
// -----------------------------------------------------------------------
TEST(ParserTest, Aliases) {
    Parser parser("SELECT a AS b FROM orders o");
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->select_list.size(), 1u);
    ASSERT_TRUE(stmt->select_list[0].alias.has_value());
    EXPECT_EQ(stmt->select_list[0].alias.value(), "b");

    auto* col = As<ColumnRef>(stmt->select_list[0].expr.get());
    ASSERT_NE(col, nullptr);
    EXPECT_EQ(col->column_name, "a");

    ASSERT_EQ(stmt->from_clause.size(), 1u);
    EXPECT_EQ(stmt->from_clause[0].table_name, "orders");
    ASSERT_TRUE(stmt->from_clause[0].alias.has_value());
    EXPECT_EQ(stmt->from_clause[0].alias.value(), "o");
}

// -----------------------------------------------------------------------
// Test 10: MalformedSQLThrows
// -----------------------------------------------------------------------
TEST(ParserTest, MalformedSQLThrows) {
    Parser parser("SELECT FROM");
    EXPECT_THROW((void)parser.Parse(), ParseException);
}

// -----------------------------------------------------------------------
// Test 11: LeftJoin
// -----------------------------------------------------------------------
TEST(ParserTest, LeftJoin) {
    Parser parser("SELECT * FROM orders o LEFT JOIN customer c ON o.o_custkey = c.c_custkey");
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->joins.size(), 1u);
    EXPECT_EQ(stmt->joins[0].join_type, JoinType::LEFT);
    EXPECT_EQ(stmt->joins[0].right_table.table_name, "customer");
}

// -----------------------------------------------------------------------
// Test 12: JoinWithoutOnThrows
// -----------------------------------------------------------------------
TEST(ParserTest, JoinWithoutOnThrows) {
    Parser parser("SELECT * FROM a JOIN b");
    EXPECT_THROW((void)parser.Parse(), ParseException);
}

// -----------------------------------------------------------------------
// Test 13: DateWithoutStringThrows
// -----------------------------------------------------------------------
TEST(ParserTest, DateWithoutStringThrows) {
    Parser parser("SELECT * FROM t WHERE d = DATE 42");
    EXPECT_THROW((void)parser.Parse(), ParseException);
}

// -----------------------------------------------------------------------
// NULL, IS [NOT] NULL, NOT's precedence and the outer-join words
// -----------------------------------------------------------------------

namespace {

// Parses "SELECT * FROM t WHERE <where>".
std::unique_ptr<SelectStatement> ParseWhere(const std::string& where) {
    Parser parser("SELECT * FROM t WHERE " + where);
    return parser.Parse();
}

// The parsed WHERE clause as the plan dump prints it.
std::string WhereText(const std::string& where) {
    return test::ExprText(ParseWhere(where)->where_clause.get());
}

// The full parse error text, or "no error".
std::string ParseErrorWhat(const std::string& sql) {
    try {
        Parser parser(sql);
        (void)parser.Parse();
    } catch (const ParseException& e) {
        return e.what();
    }
    return "no error";
}

// The parse error's message, after its "Parse error at line L, column C: " prefix.
std::string ParseErrorMessage(const std::string& sql) {
    try {
        Parser parser(sql);
        (void)parser.Parse();
    } catch (const ParseException& e) {
        const std::string prefix = "Parse error at line " + std::to_string(e.GetLine()) + ", column " + std::to_string(e.GetColumn()) + ": ";
        const std::string what = e.what();
        if (what.compare(0, prefix.size(), prefix) != 0) return "unexpected prefix: " + what;
        return what.substr(prefix.size());
    }
    return "no error";
}

}  // namespace

TEST(ParserTest, NullLiteral) {
    Parser parser("SELECT NULL, null AS n FROM t");
    auto stmt = parser.Parse();

    ASSERT_EQ(stmt->select_list.size(), 2u);
    for (const auto& item : stmt->select_list) {
        const auto* lit = As<Literal>(item.expr.get());
        ASSERT_NE(lit, nullptr);
        EXPECT_TRUE(lit->value.IsNull());
        EXPECT_FALSE(lit->text.has_value());
    }
    EXPECT_FALSE(stmt->select_list[0].alias.has_value());
    EXPECT_EQ(stmt->select_list[1].alias, std::optional<std::string>("n"));

    // NULL is a value anywhere one fits.
    EXPECT_EQ(WhereText("v = NULL"), "(v@? = NULL)");
    EXPECT_EQ(WhereText("v IN (1, NULL)"), "((v@? = INTEGER:1) OR (v@? = NULL))");
}

TEST(ParserTest, IsNullAndIsNotNull) {
    auto stmt = ParseWhere("v IS NULL AND w is not null");
    const auto* conj = As<BinaryOp>(stmt->where_clause.get());
    ASSERT_NE(conj, nullptr);
    EXPECT_EQ(conj->op, BinaryOp::Op::AND);

    const auto* is_null = As<NullTest>(conj->left.get());
    ASSERT_NE(is_null, nullptr);
    EXPECT_EQ(is_null->type, ExprType::IS_NULL);
    EXPECT_FALSE(is_null->negated);
    const auto* v = As<ColumnRef>(is_null->operand.get());
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(v->column_name, "v");

    const auto* is_not_null = As<NullTest>(conj->right.get());
    ASSERT_NE(is_not_null, nullptr);
    EXPECT_TRUE(is_not_null->negated);
    const auto* w = As<ColumnRef>(is_not_null->operand.get());
    ASSERT_NE(w, nullptr);
    EXPECT_EQ(w->column_name, "w");

    // A clone keeps the flag and copies the operand.
    const auto clone = is_not_null->Clone();
    const auto* copy = As<NullTest>(clone.get());
    ASSERT_NE(copy, nullptr);
    EXPECT_TRUE(copy->negated);
    ASSERT_NE(copy->operand, nullptr);
    EXPECT_NE(copy->operand.get(), is_not_null->operand.get());
    EXPECT_EQ(test::ExprText(copy), "(w@? IS NOT NULL)");

    EXPECT_EQ(test::ExprText(stmt->where_clause.get()), "((v@? IS NULL) AND (w@? IS NOT NULL))");
    EXPECT_EQ(WhereText("v IS NULL IS NOT NULL"), "((v@? IS NULL) IS NOT NULL)");

    // Only NULL may follow IS.
    EXPECT_THROW((void)ParseWhere("v IS 1"), ParseException);
    EXPECT_THROW((void)ParseWhere("v IS NOT"), ParseException);
}

TEST(ParserTest, NotBindsLooserThanComparison) {
    auto stmt = ParseWhere("NOT a = 1");
    const auto* n = As<UnaryOp>(stmt->where_clause.get());
    ASSERT_NE(n, nullptr);
    EXPECT_EQ(n->op, UnaryOp::Op::NOT);
    const auto* eq = As<BinaryOp>(n->operand.get());
    ASSERT_NE(eq, nullptr);
    EXPECT_EQ(eq->op, BinaryOp::Op::EQ);

    // NOT still binds tighter than AND and OR, and it can repeat.
    EXPECT_EQ(WhereText("NOT NOT a < 1 AND b = 2"), "(NOT(NOT((a@? < INTEGER:1))) AND (b@? = INTEGER:2))");
    EXPECT_EQ(WhereText("b = 2 OR NOT a + 1 > 3"), "((b@? = INTEGER:2) OR NOT(((a@? + INTEGER:1) > INTEGER:3)))");
    EXPECT_EQ(WhereText("NOT (a = 1)"), "NOT((a@? = INTEGER:1))");

    // Unary minus still binds tightest.
    EXPECT_EQ(WhereText("-a * 2 = 1"), "((NEGATE(a@?) * INTEGER:2) = INTEGER:1)");
}

TEST(ParserTest, NotIsNullIsNotOfTheTest) {
    auto stmt = ParseWhere("NOT x IS NULL");
    const auto* n = As<UnaryOp>(stmt->where_clause.get());
    ASSERT_NE(n, nullptr);
    EXPECT_EQ(n->op, UnaryOp::Op::NOT);
    const auto* null_test = As<NullTest>(n->operand.get());
    ASSERT_NE(null_test, nullptr);
    EXPECT_FALSE(null_test->negated);

    EXPECT_EQ(WhereText("NOT x IS NOT NULL"), "NOT((x@? IS NOT NULL))");
}

TEST(ParserTest, IsNullBindsLooserThanComparison) {
    auto stmt = ParseWhere("a = b IS NULL");
    const auto* null_test = As<NullTest>(stmt->where_clause.get());
    ASSERT_NE(null_test, nullptr);
    EXPECT_FALSE(null_test->negated);
    const auto* eq = As<BinaryOp>(null_test->operand.get());
    ASSERT_NE(eq, nullptr);
    EXPECT_EQ(eq->op, BinaryOp::Op::EQ);

    EXPECT_EQ(WhereText("a + 1 IS NOT NULL"), "((a@? + INTEGER:1) IS NOT NULL)");
    EXPECT_EQ(WhereText("a IS NULL AND b = 1"), "((a@? IS NULL) AND (b@? = INTEGER:1))");
}

TEST(ParserTest, NotAfterAnOperatorTakesTheRest) {
    EXPECT_EQ(WhereText("a = NOT b"), "(a@? = NOT(b@?))");
    EXPECT_EQ(WhereText("a = NOT b AND c"), "((a@? = NOT(b@?)) AND c@?)");
    EXPECT_EQ(WhereText("a = NOT (b = c)"), "(a@? = NOT((b@? = c@?)))");
    EXPECT_EQ(WhereText("a = NOT b = c"), "(a@? = NOT((b@? = c@?)))");

    // A BETWEEN bound and an IN item may start with NOT.
    EXPECT_EQ(WhereText("a BETWEEN NOT b AND c"), "((a@? >= NOT(b@?)) AND (a@? <= c@?))");
    EXPECT_EQ(WhereText("a BETWEEN b AND NOT c"), "((a@? >= b@?) AND (a@? <= NOT(c@?)))");
    EXPECT_EQ(WhereText("a IN (NOT b, c)"), "((a@? = NOT(b@?)) OR (a@? = c@?))");

    // A leading NOT still takes the whole comparison.
    EXPECT_EQ(WhereText("NOT a = 1"), "NOT((a@? = INTEGER:1))");
}

TEST(ParserTest, NullTestCanBeCompared) {
    auto stmt = ParseWhere("x IS NULL = y");
    const auto* eq = As<BinaryOp>(stmt->where_clause.get());
    ASSERT_NE(eq, nullptr);
    EXPECT_EQ(eq->op, BinaryOp::Op::EQ);
    ASSERT_NE(As<NullTest>(eq->left.get()), nullptr);
    ASSERT_NE(As<ColumnRef>(eq->right.get()), nullptr);

    EXPECT_EQ(WhereText("x IS NULL = y"), "((x@? IS NULL) = y@?)");
    EXPECT_EQ(WhereText("x IS NOT NULL <> y AND z = 1"), "(((x@? IS NOT NULL) <> y@?) AND (z@? = INTEGER:1))");
    EXPECT_EQ(WhereText("x = 1 IS NULL = y"), "(((x@? = INTEGER:1) IS NULL) = y@?)");
}

TEST(ParserTest, NotLikeAndNotInStillParse) {
    EXPECT_EQ(WhereText("a NOT LIKE 'x%'"), "NOT((a@? LIKE VARCHAR:'x%'))");
    EXPECT_EQ(WhereText("NOT a LIKE 'x%'"), "NOT((a@? LIKE VARCHAR:'x%'))");
    EXPECT_EQ(WhereText("a NOT IN (1, 2)"), "((a@? <> INTEGER:1) AND (a@? <> INTEGER:2))");
    EXPECT_EQ(WhereText("a NOT BETWEEN 1 AND 2 AND b = 3"),
              "(NOT(((a@? >= INTEGER:1) AND (a@? <= INTEGER:2))) AND (b@? = INTEGER:3))");
}

TEST(ParserTest, LeftOuterJoinIsLeft) {
    for (const std::string join : {"LEFT JOIN", "LEFT OUTER JOIN", "left outer join"}) {
        Parser parser("SELECT * FROM orders o " + join + " customer c ON o.o_custkey = c.c_custkey");
        auto stmt = parser.Parse();

        EXPECT_EQ(stmt->from_clause[0].alias, std::optional<std::string>("o")) << join;
        ASSERT_EQ(stmt->joins.size(), 1u) << join;
        EXPECT_EQ(stmt->joins[0].join_type, JoinType::LEFT) << join;
        EXPECT_EQ(stmt->joins[0].right_table.table_name, "customer") << join;
        EXPECT_EQ(stmt->joins[0].right_table.alias, std::optional<std::string>("c")) << join;
    }

    // OUTER alone isn't a join.
    EXPECT_THROW((void)Parser("SELECT * FROM a OUTER JOIN b ON a.k = b.k").Parse(), ParseException);
}

TEST(ParserTest, RightAndFullJoinAreRefused) {
    const std::pair<std::string, std::string> cases[] = {
        {"RIGHT JOIN", "RIGHT JOIN isn't supported yet"},
        {"RIGHT OUTER JOIN", "RIGHT JOIN isn't supported yet"},
        {"FULL JOIN", "FULL JOIN isn't supported yet"},
        {"FULL OUTER JOIN", "FULL JOIN isn't supported yet"},
        {"right outer join", "RIGHT JOIN isn't supported yet"},
        {"Full Join", "FULL JOIN isn't supported yet"},
    };
    for (const auto& [join, message] : cases) {
        // RIGHT and FULL are never read as a table alias.
        EXPECT_EQ(ParseErrorMessage("SELECT * FROM a " + join + " b ON a.k = b.k"), message) << join;
        EXPECT_EQ(ParseErrorMessage("SELECT * FROM a x " + join + " b y ON x.k = y.k"), message) << join;
        EXPECT_EQ(ParseErrorMessage("SELECT * FROM a JOIN c ON a.k = c.k " + join + " b ON a.k = b.k"), message) << join;
    }

    // The error points at the RIGHT keyword.
    EXPECT_EQ(ParseErrorWhat("SELECT * FROM a RIGHT JOIN b ON a.k = b.k"),
              "Parse error at line 1, column 17: RIGHT JOIN isn't supported yet");
}

// New keywords sit at the end of TokenType, so existing errors keep their token numbers.
TEST(ParserTest, TokenNumbersUnchanged) {
    EXPECT_EQ(ParseErrorWhat("SELECT * FROM t WHERE (a = 1"),
              "Parse error at line 1, column 29: Expected token type 49 but got 51 ('')");
    EXPECT_EQ(ParseErrorWhat("SELECT * FROM a JOIN b"),
              "Parse error at line 1, column 23: Expected token type 6 but got 51 ('')");
}

// -----------------------------------------------------------------------
// One-query shapes: DISTINCT, paging, NULLS FIRST / LAST, TRUE / FALSE
// -----------------------------------------------------------------------

namespace {

// The parse error's SQLSTATE and message, or "no error".
std::string ParseErrorState(const std::string& sql) {
    try {
        Parser parser(sql);
        (void)parser.Parse();
    } catch (const ParseException& e) {
        return std::string(e.State().Code()) + " " + ParseErrorMessage(sql);
    }
    return "no error";
}

// The parsed statement of sql.
std::unique_ptr<SelectStatement> Parsed(const std::string& sql) {
    return Parser(sql).Parse();
}

// An expression as the plan dump prints it, or "none".
std::string TextOf(const std::unique_ptr<Expression>& expr) {
    return expr ? test::ExprText(expr.get()) : "none";
}

}  // namespace

TEST(ShapeParserTest, Distinct) {
    auto plain = Parsed("SELECT a, b FROM t");
    EXPECT_FALSE(plain->distinct);
    EXPECT_TRUE(plain->distinct_on.empty());

    auto distinct = Parsed("select distinct a, b FROM t");
    EXPECT_TRUE(distinct->distinct);
    EXPECT_TRUE(distinct->distinct_on.empty());
    EXPECT_EQ(distinct->select_list.size(), 2u);

    auto star = Parsed("SELECT DISTINCT * FROM t");
    EXPECT_TRUE(star->distinct);
    ASSERT_EQ(star->select_list.size(), 1u);
    EXPECT_NE(As<StarExpr>(star->select_list[0].expr.get()), nullptr);

    // ALL is the default.
    auto all = Parsed("SELECT ALL a FROM t");
    EXPECT_FALSE(all->distinct);
    ASSERT_EQ(all->select_list.size(), 1u);
    EXPECT_EQ(TextOf(all->select_list[0].expr), "a@?");

    // DISTINCT ON keeps its expressions; plain DISTINCT stays off.
    auto on = Parsed("SELECT DISTINCT ON (a, b + 1) a, b FROM t ORDER BY a");
    EXPECT_FALSE(on->distinct);
    ASSERT_EQ(on->distinct_on.size(), 2u);
    EXPECT_EQ(TextOf(on->distinct_on[0]), "a@?");
    EXPECT_EQ(TextOf(on->distinct_on[1]), "(b@? + INTEGER:1)");
    EXPECT_EQ(on->select_list.size(), 2u);

    for (const std::string sql : {"SELECT DISTINCT FROM t", "SELECT DISTINCT ON a FROM t", "SELECT DISTINCT ON (a) FROM t",
                                  "SELECT DISTINCT ON () a FROM t", "SELECT DISTINCT ALL a FROM t", "SELECT ALL DISTINCT a FROM t"}) {
        EXPECT_EQ(ParseErrorState(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(ShapeParserTest, LimitIsAnExpression) {
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT 0")->limit), "INTEGER:0");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT 3000000000")->limit), "BIGINT:3000000000");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT 1 + 1")->limit), "(INTEGER:1 + INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT 3000000000 + 1")->limit), "(BIGINT:3000000000 + INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT -1")->limit), "NEGATE(INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT 1.5")->limit), "DECIMAL:1.5");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT a")->limit), "a@?");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT NULL")->limit), "NULL");

    // LIMIT ALL is no limit, held as a NULL literal.
    auto all = Parsed("SELECT a FROM t LIMIT ALL");
    const auto* lit = As<Literal>(all->limit.get());
    ASSERT_NE(lit, nullptr);
    EXPECT_TRUE(lit->value.IsNull());
    EXPECT_FALSE(all->fetch);
    EXPECT_EQ(all->offset, nullptr);

    // A count past 64 bits is a decimal of its digits;
    // the planner finds it out of range.
    for (const std::string sql : {"SELECT a FROM t LIMIT 99999999999999999999", "SELECT a FROM t OFFSET 99999999999999999999",
                                  "SELECT a FROM t FETCH FIRST 99999999999999999999 ROWS ONLY"}) {
        auto stmt = Parsed(sql);
        const auto* wide = As<Literal>(stmt->offset ? stmt->offset.get() : stmt->limit.get());
        ASSERT_NE(wide, nullptr) << sql;
        EXPECT_EQ(wide->value.type_, TypeId::DECIMAL) << sql;
        EXPECT_EQ(wide->text, std::optional<std::string>("99999999999999999999")) << sql;
    }

    // A signed count is read as 64 bits too, in LIMIT, OFFSET and FETCH.
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT -2147483648")->limit), "NEGATE(BIGINT:2147483648)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t LIMIT -3000000000 * 2")->limit), "(NEGATE(BIGINT:3000000000) * INTEGER:2)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET 3000000000")->offset), "BIGINT:3000000000");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET -2147483648 ROWS")->offset), "NEGATE(BIGINT:2147483648)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET 3000000000 + 1")->offset), "(BIGINT:3000000000 + INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t FETCH FIRST 3000000000 ROWS ONLY")->limit), "BIGINT:3000000000");
    EXPECT_EQ(ParseErrorState("SELECT a FROM t LIMIT").substr(0, 5), "42601");
    EXPECT_EQ(ParseErrorState("SELECT a FROM t LIMIT 1, 2").substr(0, 5), "42601");
}

TEST(ShapeParserTest, Offset) {
    for (const std::string sql : {"SELECT a FROM t OFFSET 5", "SELECT a FROM t OFFSET 5 ROWS", "SELECT a FROM t OFFSET 5 row"}) {
        auto stmt = Parsed(sql);
        EXPECT_EQ(TextOf(stmt->offset), "INTEGER:5") << sql;
        EXPECT_EQ(stmt->limit, nullptr) << sql;
    }
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET 1 + 1")->offset), "(INTEGER:1 + INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET -1 * 2")->offset), "(NEGATE(INTEGER:1) * INTEGER:2)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET -1 ROWS")->offset), "NEGATE(INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET (1 + 1) ROWS")->offset), "(INTEGER:1 + INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET -a")->offset), "NEGATE(a@?)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET NOT a")->offset), "NOT(a@?)");

    // LIMIT and OFFSET in either order.
    for (const std::string sql : {"SELECT a FROM t LIMIT 2 OFFSET 1", "SELECT a FROM t OFFSET 1 LIMIT 2", "SELECT a FROM t OFFSET 1 ROWS LIMIT 2"}) {
        auto stmt = Parsed(sql);
        EXPECT_EQ(TextOf(stmt->limit), "INTEGER:2") << sql;
        EXPECT_EQ(TextOf(stmt->offset), "INTEGER:1") << sql;
    }

    // Before ROW or ROWS only a lone value fits, as in Postgres.
    for (const std::string sql : {"SELECT a FROM t OFFSET 1 + 0 ROWS", "SELECT a FROM t OFFSET -a ROWS", "SELECT a FROM t OFFSET 1 OFFSET 2",
                                  "SELECT a FROM t OFFSET", "SELECT a FROM t LIMIT 1 OFFSET 2 LIMIT 3"}) {
        EXPECT_EQ(ParseErrorState(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(ShapeParserTest, Fetch) {
    auto first = Parsed("SELECT a FROM t ORDER BY a FETCH FIRST 2 ROWS ONLY");
    EXPECT_EQ(TextOf(first->limit), "INTEGER:2");
    EXPECT_TRUE(first->fetch);
    EXPECT_EQ(first->offset, nullptr);

    // With no count, one row.
    for (const std::string sql : {"SELECT a FROM t FETCH NEXT ROW ONLY", "SELECT a FROM t fetch first rows only"}) {
        auto stmt = Parsed(sql);
        EXPECT_EQ(TextOf(stmt->limit), "INTEGER:1") << sql;
        EXPECT_TRUE(stmt->fetch) << sql;
    }
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t FETCH FIRST (1 + 1) ROWS ONLY")->limit), "(INTEGER:1 + INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t FETCH FIRST -1 ROWS ONLY")->limit), "NEGATE(INTEGER:1)");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t FETCH FIRST rows ROWS ONLY")->limit), "rows@?");

    // OFFSET on either side.
    for (const std::string sql : {"SELECT a FROM t OFFSET 1 ROW FETCH NEXT 2 ROWS ONLY", "SELECT a FROM t FETCH FIRST 2 ROWS ONLY OFFSET 1"}) {
        auto stmt = Parsed(sql);
        EXPECT_EQ(TextOf(stmt->limit), "INTEGER:2") << sql;
        EXPECT_EQ(TextOf(stmt->offset), "INTEGER:1") << sql;
        EXPECT_TRUE(stmt->fetch) << sql;
    }

    // LIMIT and FETCH together is a syntax error,
    // as is a FETCH count that isn't a lone value.
    for (const std::string sql : {"SELECT a FROM t LIMIT 1 FETCH FIRST 1 ROWS ONLY", "SELECT a FROM t FETCH FIRST 1 ROW ONLY LIMIT 1",
                                  "SELECT a FROM t LIMIT 1 LIMIT 2", "SELECT a FROM t FETCH FIRST 1 + 1 ROWS ONLY",
                                  "SELECT a FROM t FETCH FIRST 1 ROWS", "SELECT a FROM t FETCH 1 ROWS ONLY", "SELECT a FROM t FETCH FIRST ALL ROWS ONLY",
                                  "SELECT a FROM t FETCH FIRST -a ROWS ONLY", "SELECT a FROM t FETCH FIRST 1 ROWS WITH ONLY"}) {
        EXPECT_EQ(ParseErrorState(sql).substr(0, 5), "42601") << sql;
    }

    // WITH TIES is refused.
    EXPECT_EQ(ParseErrorState("SELECT a FROM t ORDER BY a FETCH FIRST 1 ROWS WITH TIES"), "0A000 WITH TIES isn't supported yet");
    EXPECT_EQ(ParseErrorWhat("SELECT a FROM t ORDER BY a FETCH FIRST 1 ROW with ties"),
              "Parse error at line 1, column 46: WITH TIES isn't supported yet");
}

TEST(ShapeParserTest, NullsFirstAndLast) {
    auto stmt = Parsed("SELECT a FROM t ORDER BY a NULLS FIRST, b DESC NULLS LAST, c ASC nulls first, d DESC");
    ASSERT_EQ(stmt->order_by.size(), 4u);
    EXPECT_EQ(stmt->order_by[0].nulls_first, std::optional<bool>(true));
    EXPECT_TRUE(stmt->order_by[0].ascending);
    EXPECT_EQ(stmt->order_by[1].nulls_first, std::optional<bool>(false));
    EXPECT_FALSE(stmt->order_by[1].ascending);
    EXPECT_EQ(stmt->order_by[2].nulls_first, std::optional<bool>(true));
    EXPECT_EQ(stmt->order_by[3].nulls_first, std::nullopt);

    for (const std::string sql : {"SELECT a FROM t ORDER BY a NULLS", "SELECT a FROM t ORDER BY a NULLS FIRST DESC", "SELECT a FROM t ORDER BY a NULLS NEXT"}) {
        EXPECT_EQ(ParseErrorState(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(ShapeParserTest, DistinctAggregates) {
    const std::pair<std::string, std::string> cases[] = {
        {"COUNT(DISTINCT a)", "COUNT(DISTINCT a@?)"},
        {"SUM(DISTINCT a + 1)", "SUM(DISTINCT (a@? + INTEGER:1))"},
        {"AVG(distinct a)", "AVG(DISTINCT a@?)"},
        {"MIN(DISTINCT a)", "MIN(DISTINCT a@?)"},
        {"MAX(DISTINCT a)", "MAX(DISTINCT a@?)"},
        {"COUNT(ALL a)", "COUNT(a@?)"},
        {"COUNT(a)", "COUNT(a@?)"},
        {"COUNT(*)", "COUNT(*)"},
    };
    for (const auto& [sql, text] : cases) {
        auto stmt = Parsed("SELECT " + sql + " FROM t");
        ASSERT_EQ(stmt->select_list.size(), 1u) << sql;
        EXPECT_EQ(TextOf(stmt->select_list[0].expr), text) << sql;
    }

    auto stmt = Parsed("SELECT COUNT(DISTINCT a) FROM t");
    const auto* agg = As<Aggregate>(stmt->select_list[0].expr.get());
    ASSERT_NE(agg, nullptr);
    EXPECT_TRUE(agg->distinct);
    const auto copy = agg->Clone();
    EXPECT_TRUE(As<Aggregate>(copy.get())->distinct);
    const auto plain = Parsed("SELECT COUNT(a) FROM t");
    EXPECT_FALSE(As<Aggregate>(plain->select_list[0].expr.get())->distinct);

    for (const std::string sql : {"SELECT COUNT(DISTINCT *) FROM t", "SELECT COUNT(ALL *) FROM t", "SELECT COUNT(DISTINCT) FROM t"}) {
        EXPECT_EQ(ParseErrorState(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(ShapeParserTest, TrueAndFalseAreIntegerLiterals) {
    EXPECT_EQ(WhereText("true"), "INTEGER:1");
    EXPECT_EQ(WhereText("FALSE"), "INTEGER:0");
    EXPECT_EQ(WhereText("TRUE AND false OR a = True"), "((INTEGER:1 AND INTEGER:0) OR (a@? = INTEGER:1))");

    // Their text marks them, so they are never read as a number, such as
    // a position.
    const auto truth = ParseWhere("true");
    const auto* lit = As<Literal>(truth->where_clause.get());
    ASSERT_NE(lit, nullptr);
    EXPECT_EQ(lit->value.type_, TypeId::INTEGER);
    EXPECT_EQ(lit->text, std::optional<std::string>("true"));
    EXPECT_TRUE(lit->IsTrueOrFalse());
    EXPECT_FALSE(lit->IsWrittenInteger());
    const auto copy = lit->Clone();
    EXPECT_EQ(As<Literal>(copy.get())->text, std::optional<std::string>("true"));

    const auto falsity = ParseWhere("False");
    EXPECT_EQ(As<Literal>(falsity->where_clause.get())->text, std::optional<std::string>("false"));
    const auto one = ParseWhere("1");
    EXPECT_TRUE(As<Literal>(one->where_clause.get())->IsWrittenInteger());
    EXPECT_FALSE(As<Literal>(one->where_clause.get())->IsTrueOrFalse());
    const auto big = Parsed("SELECT a FROM t LIMIT 3000000000");
    EXPECT_TRUE(As<Literal>(big->limit.get())->IsWrittenInteger());
    const auto limit_true = Parsed("SELECT a FROM t LIMIT true");
    const auto* limit_lit = As<Literal>(limit_true->limit.get());
    ASSERT_NE(limit_lit, nullptr);
    EXPECT_TRUE(limit_lit->IsTrueOrFalse());
    EXPECT_FALSE(limit_lit->IsWrittenInteger());
    const auto order_true = Parsed("SELECT a FROM t ORDER BY true");
    EXPECT_TRUE(As<Literal>(order_true->order_by[0].expr.get())->IsTrueOrFalse());

    // They are reserved, so never a column.
    EXPECT_EQ(TextOf(Parsed("SELECT true, false FROM t")->select_list[1].expr), "INTEGER:0");
    EXPECT_EQ(ParseErrorState("SELECT a FROM true").substr(0, 5), "42601");
}

TEST(ShapeParserTest, SelectWithoutFrom) {
    auto one = Parsed("SELECT 1");
    EXPECT_TRUE(one->from_clause.empty());
    EXPECT_TRUE(one->joins.empty());
    ASSERT_EQ(one->select_list.size(), 1u);
    EXPECT_EQ(TextOf(one->select_list[0].expr), "INTEGER:1");

    auto full = Parsed("SELECT 1 + 2 AS x WHERE 1 = 0 ORDER BY x LIMIT 1;");
    EXPECT_TRUE(full->from_clause.empty());
    EXPECT_EQ(full->select_list[0].alias, std::optional<std::string>("x"));
    EXPECT_EQ(TextOf(full->where_clause), "(INTEGER:1 = INTEGER:0)");
    EXPECT_EQ(full->order_by.size(), 1u);
    EXPECT_EQ(TextOf(full->limit), "INTEGER:1");

    EXPECT_EQ(TextOf(Parsed("SELECT COUNT(*)")->select_list[0].expr), "COUNT(*)");

    // A select list is still needed, and a join needs a FROM.
    EXPECT_EQ(ParseErrorState("SELECT").substr(0, 5), "42601");
    EXPECT_EQ(ParseErrorState("SELECT 1 JOIN u ON 1 = 1").substr(0, 5), "42601");
}

TEST(ShapeParserTest, NonReservedWordsAreStillNames) {
    // Columns, as written.
    auto cols = Parsed("SELECT first, last, next, row, Rows, only, ties, nulls FROM t");
    const std::vector<std::string> names = {"first", "last", "next", "row", "Rows", "only", "ties", "nulls"};
    ASSERT_EQ(cols->select_list.size(), names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        const auto* ref = As<ColumnRef>(cols->select_list[i].expr.get());
        ASSERT_NE(ref, nullptr) << names[i];
        EXPECT_EQ(ref->column_name, names[i]);
    }

    // Aliases, tables and qualified columns.
    auto aliases = Parsed("SELECT a first, b AS rows, first.c FROM row, t first JOIN nulls rows ON first.a = rows.ties");
    EXPECT_EQ(aliases->select_list[0].alias, std::optional<std::string>("first"));
    EXPECT_EQ(aliases->select_list[1].alias, std::optional<std::string>("rows"));
    EXPECT_EQ(TextOf(aliases->select_list[2].expr), "first.c@?");
    ASSERT_EQ(aliases->from_clause.size(), 2u);
    EXPECT_EQ(aliases->from_clause[0].table_name, "row");
    EXPECT_EQ(aliases->from_clause[1].alias, std::optional<std::string>("first"));
    EXPECT_EQ(aliases->joins[0].right_table.table_name, "nulls");
    EXPECT_EQ(aliases->joins[0].right_table.alias, std::optional<std::string>("rows"));
    EXPECT_EQ(TextOf(aliases->joins[0].on_condition), "(first.a@? = rows.ties@?)");

    // A column named like a keyword it sits beside.
    auto order = Parsed("SELECT a FROM t ORDER BY nulls NULLS FIRST, last DESC NULLS LAST");
    ASSERT_EQ(order->order_by.size(), 2u);
    EXPECT_EQ(TextOf(order->order_by[0].expr), "nulls@?");
    EXPECT_EQ(TextOf(order->order_by[1].expr), "last@?");
    EXPECT_EQ(TextOf(Parsed("SELECT a FROM t OFFSET rows ROWS")->offset), "rows@?");

    // The reserved words are never names, except as a column after a dot.
    for (const std::string sql : {"SELECT offset FROM t", "SELECT a FROM fetch", "SELECT a FROM t all", "SELECT distinct.a FROM t"}) {
        EXPECT_EQ(ParseErrorState(sql).substr(0, 5), "42601") << sql;
    }
    auto dotted = Parsed("SELECT t.Distinct, t.select, t.rows FROM t");
    EXPECT_EQ(TextOf(dotted->select_list[0].expr), "t.Distinct@?");
    EXPECT_EQ(TextOf(dotted->select_list[1].expr), "t.select@?");
    EXPECT_EQ(TextOf(dotted->select_list[2].expr), "t.rows@?");
    EXPECT_EQ(ParseErrorState("SELECT t.1 FROM t").substr(0, 5), "42601");

    // After AS, a name keeps its spelling; a reserved word reads as before.
    auto as = Parsed("SELECT a AS Rows, b AS last, c AS from FROM t");
    EXPECT_EQ(as->select_list[0].alias, std::optional<std::string>("Rows"));
    EXPECT_EQ(as->select_list[1].alias, std::optional<std::string>("last"));
    EXPECT_EQ(as->select_list[2].alias, std::optional<std::string>("FROM"));
}

TEST(ShapeParserTest, ComparisonsDoNotChain) {
    for (const std::string where : {"a = b = c", "a < b < c", "a = b <> c", "a >= b <= c", "a IS NULL = (b = 1) = c", "a BETWEEN 1 AND 2 = b = c"}) {
        EXPECT_EQ(ParseErrorState("SELECT * FROM t WHERE " + where).substr(0, 5), "42601") << where;
    }
    EXPECT_EQ(ParseErrorState("SELECT * FROM t WHERE a = b = c"), "42601 Unexpected token '='");

    // Parentheses and IS NULL still allow a second comparison.
    EXPECT_EQ(WhereText("(a = b) = c"), "((a@? = b@?) = c@?)");
    EXPECT_EQ(WhereText("a = (b = c)"), "(a@? = (b@? = c@?))");
    EXPECT_EQ(WhereText("a = b IS NULL = c"), "(((a@? = b@?) IS NULL) = c@?)");
}

TEST(ShapeParserTest, BareStarOnlyWhereItsLegal) {
    for (const std::string sql : {"SELECT COUNT((*)) FROM t", "SELECT COUNT(id + *) FROM t", "SELECT (*) FROM t", "SELECT a FROM t WHERE * = 1",
                                  "SELECT SUM(DISTINCT *) FROM t", "SELECT MAX(ALL *) FROM t", "SELECT a FROM t ORDER BY *"}) {
        EXPECT_EQ(ParseErrorState(sql), "42601 Unexpected token '*'") << sql;
    }

    // Another aggregate over a star asks for one with no argument, as in Postgres.
    EXPECT_EQ(ParseErrorState("SELECT SUM(*) FROM t"), "42883 function sum() does not exist");
    EXPECT_EQ(ParseErrorState("SELECT k, avg(*) FROM t GROUP BY k"), "42883 function avg() does not exist");
    EXPECT_EQ(ParseErrorState("SELECT Min(*) FROM t"), "42883 function min() does not exist");
    EXPECT_EQ(ParseErrorWhat("SELECT MAX(*) FROM t"), "Parse error at line 1, column 8: function max() does not exist");

    // SELECT *, COUNT(*) and t.* still parse.
    EXPECT_NE(As<StarExpr>(Parsed("SELECT * FROM t")->select_list[0].expr.get()), nullptr);
    EXPECT_EQ(TextOf(Parsed("SELECT a, COUNT(*) FROM t GROUP BY a")->select_list[1].expr), "COUNT(*)");
    const auto qualified = Parsed("SELECT t.* FROM t");
    const auto* star = As<StarExpr>(qualified->select_list[0].expr.get());
    ASSERT_NE(star, nullptr);
    EXPECT_EQ(star->table, std::optional<std::string>("t"));
    EXPECT_EQ(TextOf(Parsed("SELECT a * b FROM t")->select_list[0].expr), "(a@? * b@?)");
}

}  // namespace shilmandb
