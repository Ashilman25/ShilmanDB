#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/expression.hpp"
#include "parser/parse_exception.hpp"
#include "parser/parser.hpp"
#include "planner/column_usage.hpp"
#include "planner/constant_folder.hpp"
#include "planner/expression_binder.hpp"
#include "planner/name_resolver.hpp"
#include "planner/nullability.hpp"
#include "planner/or_factoring.hpp"
#include "planner/outer_joins.hpp"
#include "planner/plan_dump.hpp"
#include "planner/scan_columns.hpp"
#include "planner/subqueries.hpp"

#include <unistd.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace shilmandb {

namespace {

// What a call throws, as "<SQLSTATE> <what>", or "no error".
std::string ErrorOf(const std::function<void()>& run) {
    try {
        run();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

// ParseQuery()'s error, the product's parse.
std::string QueryError(const std::string& sql) {
    return ErrorOf([&] { (void)Parser(sql).ParseQuery(); });
}

// Parse()'s error, the frozen reference's parse.
std::string ParseError(const std::string& sql) {
    return ErrorOf([&] { (void)Parser(sql).Parse(); });
}

// A parse error's text on the first line.
std::string At(int column, const std::string& message) {
    return "Parse error at line 1, column " + std::to_string(column) + ": " + message;
}

// The one SELECT a query parses to.
std::unique_ptr<SelectStatement> SelectOf(const std::string& sql) {
    auto query = Parser(sql).ParseQuery();
    EXPECT_EQ(query->body->kind, QueryBody::Kind::SELECT) << sql;
    return std::move(query->body->select);
}

// The one output of SELECT <expr> FROM t.
std::unique_ptr<Expression> Expr(const std::string& expr) {
    return std::move(SelectOf("SELECT " + expr + " FROM t")->select_list.at(0).expr);
}

// The expression as a window call; fails the test when it isn't one.
const WindowCall& AsWindow(const Expression* expr) {
    static const WindowCall none;
    if (expr == nullptr || expr->type != ExprType::WINDOW) {
        ADD_FAILURE() << "not a window call: " << test::ExprText(expr);
        return none;
    }
    return static_cast<const WindowCall&>(*expr);
}

std::string TextOf(const std::unique_ptr<Expression>& expr) { return test::ExprText(expr.get()); }

const std::string kNotPlanned = "window functions aren't supported yet";

}  // namespace

// -----------------------------------------------------------------------
// The grammar
// -----------------------------------------------------------------------

TEST(WindowSyntaxTest, NewWordsGoLast) {
    // Appended to TokenType, so every older token keeps the number parse errors print.
    const int last = static_cast<int>(TokenType::SOME);
    Lexer lexer("over Window PARTITION range groups unbounded preceding following current exclude");
    int next = last + 1;
    for (const TokenType type : {TokenType::OVER, TokenType::WINDOW, TokenType::PARTITION, TokenType::RANGE, TokenType::GROUPS, TokenType::UNBOUNDED,
                                 TokenType::PRECEDING, TokenType::FOLLOWING, TokenType::CURRENT, TokenType::EXCLUDE}) {
        EXPECT_EQ(static_cast<int>(type), next++);
        EXPECT_EQ(lexer.NextToken().type, type);
        EXPECT_EQ(IsNonReservedKeyword(type), type != TokenType::WINDOW);
    }
}

TEST(WindowSyntaxTest, ReadsACall) {
    const auto expr = Expr("lag(v, 2, 0) OVER (PARTITION BY a, b ORDER BY c DESC NULLS LAST, d)");
    const WindowCall& call = AsWindow(expr.get());
    EXPECT_EQ(call.func, WindowFunc::LAG);
    EXPECT_TRUE(call.has_over);
    EXPECT_FALSE(call.star);
    EXPECT_FALSE(call.distinct);
    EXPECT_FALSE(call.window);
    EXPECT_FALSE(call.def.base);
    EXPECT_EQ(call.line, 1);
    EXPECT_EQ(call.column, 8);

    ASSERT_EQ(call.args.size(), 3u);
    EXPECT_EQ(TextOf(call.args[0]), "v@?");
    EXPECT_EQ(TextOf(call.args[1]), "INTEGER:2");
    EXPECT_EQ(TextOf(call.args[2]), "INTEGER:0");
    ASSERT_EQ(call.def.partition_by.size(), 2u);
    EXPECT_EQ(TextOf(call.def.partition_by[0]), "a@?");
    EXPECT_EQ(TextOf(call.def.partition_by[1]), "b@?");
    ASSERT_EQ(call.def.order_by.size(), 2u);
    EXPECT_EQ(TextOf(call.def.order_by[0].expr), "c@?");
    EXPECT_FALSE(call.def.order_by[0].ascending);
    EXPECT_EQ(call.def.order_by[0].nulls_first, std::optional<bool>(false));
    EXPECT_EQ(TextOf(call.def.order_by[1].expr), "d@?");
    EXPECT_TRUE(call.def.order_by[1].ascending);
    EXPECT_FALSE(call.def.order_by[1].nulls_first);
    EXPECT_EQ(TextOf(expr), "lag(v@?, INTEGER:2, INTEGER:0) OVER (PARTITION BY a@?, b@? ORDER BY c@? DESC NULLS LAST, d@?)");

    // With no frame written: from the partition's start to the current row, by RANGE.
    const WindowFrame& frame = call.def.frame;
    EXPECT_FALSE(frame.written);
    EXPECT_EQ(frame.mode, FrameMode::RANGE);
    EXPECT_EQ(frame.start.kind, FrameEdgeKind::UNBOUNDED_PRECEDING);
    EXPECT_EQ(frame.start.offset, nullptr);
    EXPECT_EQ(frame.end.kind, FrameEdgeKind::CURRENT_ROW);
    EXPECT_EQ(frame.end.offset, nullptr);
}

TEST(WindowSyntaxTest, ReadsEveryFunction) {
    const std::pair<std::string, WindowFunc> functions[] = {
        {"row_number", WindowFunc::ROW_NUMBER},   {"rank", WindowFunc::RANK},           {"dense_rank", WindowFunc::DENSE_RANK}, {"percent_rank", WindowFunc::PERCENT_RANK},
        {"cume_dist", WindowFunc::CUME_DIST},     {"ntile", WindowFunc::NTILE},         {"lag", WindowFunc::LAG},               {"lead", WindowFunc::LEAD},
        {"first_value", WindowFunc::FIRST_VALUE}, {"last_value", WindowFunc::LAST_VALUE}, {"nth_value", WindowFunc::NTH_VALUE},
    };
    // How many arguments each takes is checked once names resolve.
    for (const auto& [name, func] : functions) {
        const auto none = Expr(name + "() OVER ()");
        EXPECT_EQ(AsWindow(none.get()).func, func) << name;
        EXPECT_TRUE(AsWindow(none.get()).args.empty()) << name;
        const auto two = Expr(name + "(v + 1, 2) OVER ()");
        EXPECT_EQ(AsWindow(two.get()).args.size(), 2u) << name;
    }

    // A star, DISTINCT and ALL are read for every one; a call with no OVER is kept as such.
    const auto star = Expr("rank(*) OVER ()");
    EXPECT_TRUE(AsWindow(star.get()).star);
    EXPECT_TRUE(AsWindow(star.get()).args.empty());
    const auto distinct = Expr("lag(DISTINCT v) OVER ()");
    EXPECT_TRUE(AsWindow(distinct.get()).distinct);
    EXPECT_EQ(AsWindow(distinct.get()).args.size(), 1u);
    const auto all = Expr("lag(ALL v) OVER ()");
    EXPECT_FALSE(AsWindow(all.get()).distinct);
    const auto bare = Expr("rank()");
    EXPECT_FALSE(AsWindow(bare.get()).has_over);
    EXPECT_EQ(TextOf(bare), "rank()");
    EXPECT_EQ(QueryError("SELECT rank(DISTINCT) OVER ()").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT rank(1,) OVER ()").substr(0, 5), "42601");
}

TEST(WindowSyntaxTest, ReadsAnAggregate) {
    const auto count = Expr("count(*) OVER ()");
    EXPECT_EQ(AsWindow(count.get()).func, WindowFunc::AGGREGATE);
    EXPECT_EQ(AsWindow(count.get()).aggregate, Aggregate::Func::COUNT);
    EXPECT_TRUE(AsWindow(count.get()).star);
    EXPECT_TRUE(AsWindow(count.get()).args.empty());
    EXPECT_TRUE(AsWindow(count.get()).has_over);
    EXPECT_EQ(AsWindow(count.get()).column, 8);

    const auto nested = Expr("sum(sum(x)) OVER ()");
    const WindowCall& sum = AsWindow(nested.get());
    EXPECT_EQ(sum.aggregate, Aggregate::Func::SUM);
    EXPECT_FALSE(sum.star);
    ASSERT_EQ(sum.args.size(), 1u);
    EXPECT_EQ(sum.args[0]->type, ExprType::AGGREGATE);

    const auto distinct = Expr("count(DISTINCT x) OVER (ORDER BY y)");
    EXPECT_EQ(TextOf(distinct), "COUNT(DISTINCT x@?) OVER (ORDER BY y@?)");
    EXPECT_TRUE(AsWindow(distinct.get()).distinct);
    EXPECT_EQ(AsWindow(distinct.get()).args.size(), 1u);

    // A window call is an operand like any other, and only OVER makes one of an aggregate.
    EXPECT_EQ(Expr("sum(v) OVER (ORDER BY id) / 2")->type, ExprType::BINARY_OP);
    EXPECT_EQ(Expr("sum(v)")->type, ExprType::AGGREGATE);
    EXPECT_EQ(QueryError("SELECT (sum(v)) OVER () FROM t").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT v OVER () FROM t").substr(0, 5), "42601");
}

TEST(WindowSyntaxTest, AnAggregatesArgumentsWait) {
    // With OVER, whatever its brackets list is read, for its names to be checked first.
    EXPECT_TRUE(AsWindow(Expr("sum() OVER ()").get()).args.empty());
    EXPECT_FALSE(AsWindow(Expr("count() OVER ()").get()).star);
    EXPECT_TRUE(AsWindow(Expr("sum(*) OVER ()").get()).star);
    EXPECT_EQ(AsWindow(Expr("max(a, (b + 1), c) OVER (PARTITION BY d)").get()).args.size(), 3u);
    EXPECT_FALSE(AsWindow(Expr("sum(ALL a) OVER w").get()).distinct);
    EXPECT_EQ(QueryError("SELECT sum(a b) OVER () FROM t"), "42601 " + At(14, "Expected token type 49 but got 35 ('b')"));

    // With none, the errors are the ones they were.
    EXPECT_EQ(QueryError("SELECT sum() FROM t"), "42601 " + At(12, "Unexpected token ')'"));
    EXPECT_EQ(QueryError("SELECT sum(a, b) FROM t"), "42601 " + At(13, "Expected token type 49 but got 46 (',')"));
    EXPECT_EQ(QueryError("SELECT sum(*) FROM t"), "42883 " + At(8, "function sum() does not exist"));
    EXPECT_EQ(QueryError("SELECT sum(a"), "42601 " + At(13, "Expected token type 49 but got 51 ('')"));
    // Only the OVER right after its own closing bracket counts.
    EXPECT_EQ(QueryError("SELECT sum(*) + sum(a) OVER () FROM t"), "42883 " + At(8, "function sum() does not exist"));
    EXPECT_EQ(Expr("sum(sum(a) + 1) OVER ()")->type, ExprType::WINDOW);
    EXPECT_EQ(Expr("sum((SELECT sum(a) OVER () FROM t))")->type, ExprType::AGGREGATE);
}

TEST(WindowSyntaxTest, ReadsNamedWindows) {
    const auto stmt = SelectOf("SELECT rank() OVER w, sum(v) OVER (w ORDER BY o) FROM t WINDOW w AS (PARTITION BY p) ORDER BY 1");
    ASSERT_EQ(stmt->select_list.size(), 2u);
    const WindowCall& rank = AsWindow(stmt->select_list[0].expr.get());
    EXPECT_EQ(rank.window, std::optional<std::string>("w"));
    EXPECT_FALSE(rank.def.base);
    const WindowCall& sum = AsWindow(stmt->select_list[1].expr.get());
    EXPECT_FALSE(sum.window);
    EXPECT_EQ(sum.def.base, std::optional<std::string>("w"));
    EXPECT_EQ(sum.def.order_by.size(), 1u);
    ASSERT_EQ(stmt->windows.size(), 1u);
    EXPECT_EQ(stmt->windows[0].name, "w");
    EXPECT_EQ(stmt->windows[0].def.partition_by.size(), 1u);
    EXPECT_FALSE(stmt->window_groups);
    EXPECT_EQ(stmt->order_by.size(), 1u);

    const auto two = SelectOf("SELECT 1 FROM t GROUP BY a HAVING true WINDOW w AS (), x AS (w ORDER BY a) LIMIT 1");
    ASSERT_EQ(two->windows.size(), 2u);
    EXPECT_EQ(two->windows[1].def.base, std::optional<std::string>("w"));
    EXPECT_NE(two->limit, nullptr);
    EXPECT_EQ(SelectOf("SELECT row_number() OVER w WINDOW w AS ()")->windows.size(), 1u);
    EXPECT_EQ(QueryError("SELECT 1 WINDOW w AS () UNION SELECT 2 WINDOW w AS ()"), "no error");

    // It stands once, after HAVING and before ORDER BY, each definition in brackets.
    for (const std::string sql : {"SELECT row_number() OVER w FROM g WINDOW w AS () WINDOW x AS ()", "SELECT id, rank() OVER w FROM g ORDER BY id WINDOW w AS (ORDER BY id)",
                                  "SELECT p FROM g GROUP BY p WINDOW w AS (ORDER BY p) HAVING count(*) > 1", "SELECT id FROM g WINDOW w AS (ORDER BY id) WHERE id = 1",
                                  "SELECT p FROM g WINDOW w AS (ORDER BY p) GROUP BY p", "SELECT row_number() OVER w FROM g WINDOW w AS id",
                                  "SELECT row_number() OVER w FROM g WINDOW a AS (), w AS a", "SELECT sum(v) OVER window FROM g WINDOW window AS ()",
                                  "SELECT 1 FROM g WINDOW w (ORDER BY id)", "SELECT 1 FROM g WINDOW w AS (),"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(WindowSyntaxTest, NamesAreAnyCase) {
    EXPECT_EQ(AsWindow(Expr("Row_Number() OVER ()").get()).func, WindowFunc::ROW_NUMBER);
    EXPECT_EQ(AsWindow(Expr("FIRST_VALUE(v) over ()").get()).func, WindowFunc::FIRST_VALUE);
    EXPECT_EQ(AsWindow(Expr("rank () OVER ()").get()).func, WindowFunc::RANK);
    // A window's own name is kept in lower case, as Postgres folds it.
    EXPECT_EQ(AsWindow(Expr("rank() OVER Win").get()).window, std::optional<std::string>("win"));
    EXPECT_EQ(AsWindow(Expr("rank() OVER (Win)").get()).def.base, std::optional<std::string>("win"));
    EXPECT_EQ(SelectOf("SELECT 1 WINDOW Win AS (Base)")->windows.at(0).name, "win");
}

TEST(WindowSyntaxTest, OtherNamesStay42601) {
    EXPECT_EQ(QueryError("SELECT abs(x) FROM t"), "42601 " + At(11, "Expected token type 50 but got 48 ('(')"));
    EXPECT_EQ(QueryError("SELECT nosuch() OVER () FROM t"), "42601 " + At(14, "Expected token type 50 but got 48 ('(')"));
    // A qualified name isn't a function's, and a quoted one still doesn't read.
    EXPECT_EQ(QueryError("SELECT t.rank(x) FROM t"), "42601 " + At(14, "Expected token type 50 but got 48 ('(')"));
    EXPECT_EQ(QueryError("SELECT \"rank\"() OVER () FROM t"), "42601 " + At(8, "Unexpected token '\"'"));
}

TEST(WindowSyntaxTest, WordsStayNames) {
    // OVER needs AS as an output's alias; the other words don't, and WINDOW is reserved.
    EXPECT_EQ(SelectOf("SELECT 1 range")->select_list[0].alias, std::optional<std::string>("range"));
    EXPECT_EQ(SelectOf("SELECT a partition, b Groups, c exclude FROM t")->select_list[1].alias, std::optional<std::string>("Groups"));
    EXPECT_EQ(SelectOf("SELECT 1 AS over")->select_list[0].alias, std::optional<std::string>("over"));
    EXPECT_EQ(SelectOf("SELECT 1 AS window")->select_list[0].alias, std::optional<std::string>("window"));
    EXPECT_EQ(QueryError("SELECT 1 over"), "42601 " + At(10, "syntax error at or near \"over\""));
    EXPECT_EQ(QueryError("SELECT sum(x) OVER FROM t"), "42601 " + At(20, "syntax error at or near \"FROM\""));
    for (const std::string sql : {"SELECT 1 window", "SELECT window FROM t", "SELECT 1 FROM window", "SELECT 1 FROM t window", "SELECT a FROM t ORDER BY window"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }

    // A table's alias, a qualifier and a function's name with no bracket after it are names.
    const auto stmt = SelectOf("SELECT over.x, over.window, rank, over FROM t over WHERE lag = lead");
    EXPECT_EQ(stmt->from_clause[0].alias, std::optional<std::string>("over"));
    EXPECT_EQ(TextOf(stmt->select_list[1].expr), "over.window@?");
    EXPECT_EQ(TextOf(stmt->select_list[2].expr), "rank@?");
    EXPECT_EQ(TextOf(stmt->select_list[3].expr), "over@?");
    EXPECT_EQ(TextOf(stmt->where_clause), "(lag@? = lead@?)");
    EXPECT_EQ(TextOf(AsWindow(Expr("sum(rows) OVER (PARTITION BY partition ORDER BY range, groups)").get()).def.partition_by[0]), "partition@?");
}

TEST(WindowSyntaxTest, SyntaxErrorsInTheBrackets) {
    const auto near = [](int column, const std::string& word) { return "42601 " + At(column, "syntax error at or near \"" + word + "\""); };
    EXPECT_EQ(QueryError("SELECT row_number() OVER"), "42601 " + At(25, "syntax error at end of input"));
    EXPECT_EQ(QueryError("SELECT row_number() OVER FROM g"), near(26, "FROM"));
    EXPECT_EQ(QueryError("SELECT row_number() OVER ("), "42601 " + At(27, "syntax error at end of input"));
    EXPECT_EQ(QueryError("SELECT row_number() OVER (ORDER BY id PARTITION BY p) FROM g"), near(39, "PARTITION"));
    EXPECT_EQ(QueryError("SELECT row_number() OVER (PARTITION p) FROM g"), near(37, "p"));
    EXPECT_EQ(QueryError("SELECT row_number() OVER (PARTITION BY) FROM g").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT row_number() OVER (PARTITION BY p DESC) FROM g"), near(42, "DESC"));
    EXPECT_EQ(QueryError("SELECT row_number() OVER (ORDER BY id LIMIT 1) FROM g"), near(39, "LIMIT"));

    // Right after OVER these words name a window; in the brackets they start a clause.
    EXPECT_EQ(AsWindow(Expr("sum(v) OVER rows").get()).window, std::optional<std::string>("rows"));
    EXPECT_EQ(AsWindow(Expr("sum(v) OVER partition").get()).window, std::optional<std::string>("partition"));
    EXPECT_EQ(AsWindow(Expr("sum(v) OVER (over)").get()).def.base, std::optional<std::string>("over"));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (rows) FROM g"), near(25, ")"));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (range) FROM g"), near(26, ")"));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (groups) FROM g"), near(27, ")"));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (partition) FROM g"), near(30, ")"));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (rows ORDER BY id) FROM g"), near(26, "ORDER"));
}

TEST(WindowSyntaxTest, AWrittenFrameWaits) {
    const std::string refused = "a window frame isn't supported yet";
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (ORDER BY id ROWS 1 PRECEDING) FROM g"), "0A000 " + At(33, refused));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (w RANGE UNBOUNDED PRECEDING) FROM g"), "0A000 " + At(23, refused));
    EXPECT_EQ(QueryError("SELECT sum(v) OVER (GROUPS BETWEEN CURRENT ROW AND 1 FOLLOWING) FROM g"), "0A000 " + At(21, refused));
    EXPECT_EQ(QueryError("SELECT 1 FROM g WINDOW w AS (ORDER BY range ROWS 1 PRECEDING)"), "0A000 " + At(45, refused));
}

TEST(WindowSyntaxTest, ParseRefusesTheFirstShapeWritten) {
    const std::string subquery = "a subquery in an expression isn't supported yet";
    const struct {
        std::string sql;
        int column;
        std::string text;
    } cases[] = {
        {"SELECT rank() OVER () FROM t", 8, kNotPlanned},
        {"SELECT a, rank() FROM t", 11, kNotPlanned},
        {"SELECT 1 + sum(a) OVER w FROM t WINDOW w AS ()", 12, kNotPlanned},
        {"SELECT a FROM t WINDOW w AS ()", 17, kNotPlanned},
        {"SELECT * FROM (SELECT count(*) OVER () FROM t) x", 23, kNotPlanned},
        {"SELECT sum(rank() OVER ()) OVER () FROM t", 8, kNotPlanned},
        {"SELECT rank() OVER (ORDER BY (SELECT 1)) FROM t", 8, kNotPlanned},
        {"SELECT sum((SELECT 1)) OVER () FROM t", 8, kNotPlanned},
        {"SELECT (SELECT 1), rank() OVER () FROM t", 8, subquery},
        {"SELECT (SELECT rank() OVER ()) FROM t", 8, subquery},
        {"WITH c AS (SELECT rank() OVER ()) SELECT * FROM c", 19, kNotPlanned},
    };
    for (const auto& c : cases) {
        EXPECT_EQ(QueryError(c.sql), "no error") << c.sql;
        EXPECT_EQ(ParseError(c.sql), "0A000 " + At(c.column, c.text)) << c.sql;
    }

    // Across lines too, and a syntax error later in the statement comes first.
    EXPECT_EQ(ParseError("SELECT sum(\n(SELECT 1)) OVER () FROM t"), "0A000 " + At(8, kNotPlanned));
    EXPECT_EQ(ParseError("SELECT rank() OVER () FROM").substr(0, 5), "42601");
}

// -----------------------------------------------------------------------
// Copies, equality and the walkers over expressions
// -----------------------------------------------------------------------

TEST(WindowSyntaxTest, CloneIsDeep) {
    const auto original = Expr("lag(v, 2, 0) OVER (w PARTITION BY a ORDER BY c DESC NULLS LAST, d)");
    auto copy = original->Clone();
    EXPECT_TRUE(ExpressionEquals(original.get(), copy.get()));
    EXPECT_EQ(AsWindow(copy.get()).line, 1);
    EXPECT_EQ(AsWindow(copy.get()).column, 8);

    // Changing the copy leaves the original alone.
    auto& call = static_cast<WindowCall&>(*copy);
    static_cast<ColumnRef&>(*call.def.order_by[0].expr).column_name = "z";
    EXPECT_FALSE(ExpressionEquals(original.get(), copy.get()));
    EXPECT_EQ(TextOf(AsWindow(original.get()).def.order_by[0].expr), "c@?");

    // A frame's offsets are copied too, though none can be written yet.
    call.def.frame.mode = FrameMode::ROWS;
    call.def.frame.start = FrameEdge{FrameEdgeKind::PRECEDING, Expr("1")};
    const auto framed = copy->Clone();
    EXPECT_TRUE(ExpressionEquals(copy.get(), framed.get()));
    ASSERT_NE(AsWindow(framed.get()).def.frame.start.offset, nullptr);
    EXPECT_NE(AsWindow(framed.get()).def.frame.start.offset.get(), call.def.frame.start.offset.get());

    auto stmt = SelectOf("SELECT rank() OVER w FROM t WINDOW w AS (PARTITION BY p), x AS (w ORDER BY o)");
    stmt->window_groups = true;
    const auto clone = stmt->Clone();
    EXPECT_TRUE(clone->window_groups);
    ASSERT_EQ(clone->windows.size(), 2u);
    EXPECT_EQ(clone->windows[1].name, "x");
    EXPECT_EQ(clone->windows[1].def.base, std::optional<std::string>("w"));
    stmt->windows[0].def.partition_by.clear();
    EXPECT_EQ(clone->windows[0].def.partition_by.size(), 1u);
}

TEST(WindowSyntaxTest, EqualityReadsEveryPart) {
    const std::string base = "lag(v, 1) OVER (PARTITION BY a ORDER BY c)";
    EXPECT_TRUE(ExpressionEquals(Expr(base).get(), Expr(base).get()));
    // Where a call is written doesn't matter.
    EXPECT_TRUE(ExpressionEquals(Expr(base).get(), Expr("    " + base).get()));

    for (const std::string other : {"lag(v) OVER (PARTITION BY a ORDER BY c)", "lead(v, 1) OVER (PARTITION BY a ORDER BY c)", "lag(v, 2) OVER (PARTITION BY a ORDER BY c)",
                                    "lag(DISTINCT v, 1) OVER (PARTITION BY a ORDER BY c)", "lag(v, 1) OVER (PARTITION BY b ORDER BY c)", "lag(v, 1) OVER (ORDER BY c)",
                                    "lag(v, 1) OVER (PARTITION BY a)", "lag(v, 1) OVER (PARTITION BY a ORDER BY c DESC)", "lag(v, 1) OVER (PARTITION BY a ORDER BY c NULLS FIRST)",
                                    "lag(v, 1) OVER (PARTITION BY a ORDER BY c, d)", "lag(v, 1) OVER (w PARTITION BY a ORDER BY c)", "lag(v, 1) OVER w", "lag(v, 1)", "v"}) {
        EXPECT_FALSE(ExpressionEquals(Expr(base).get(), Expr(other).get())) << other;
    }
    EXPECT_FALSE(ExpressionEquals(Expr("sum(v) OVER ()").get(), Expr("avg(v) OVER ()").get()));
    EXPECT_FALSE(ExpressionEquals(Expr("sum(v) OVER ()").get(), Expr("sum(v)").get()));
    EXPECT_FALSE(ExpressionEquals(Expr("rank(*) OVER ()").get(), Expr("rank() OVER ()").get()));

    // The frame counts: its mode, both edges, their offsets, and whether it was written.
    const std::vector<std::function<void(WindowFrame&)>> changes = {
        [](WindowFrame& f) { f.written = true; },
        [](WindowFrame& f) { f.mode = FrameMode::GROUPS; },
        [](WindowFrame& f) { f.start.kind = FrameEdgeKind::CURRENT_ROW; },
        [](WindowFrame& f) { f.end.kind = FrameEdgeKind::UNBOUNDED_FOLLOWING; },
        [](WindowFrame& f) { f.start.offset = Expr("1"); },
        [](WindowFrame& f) { f.end.offset = Expr("1"); },
    };
    for (size_t i = 0; i < changes.size(); ++i) {
        auto changed = Expr(base);
        changes[i](static_cast<WindowCall&>(*changed).def.frame);
        EXPECT_FALSE(ExpressionEquals(Expr(base).get(), changed.get())) << i;
    }
}

TEST(WindowSyntaxTest, HoldsWindowLooksEverywhereAtItsLevel) {
    for (const std::string expr : {"rank() OVER ()", "1 + rank() OVER ()", "-rank()", "rank() OVER () IS NULL", "CASE WHEN a THEN 1 ELSE sum(b) OVER () END",
                                   "CASE WHEN rank() OVER () = 1 THEN 1 END", "sum(rank() OVER ())", "rank() OVER () IN (SELECT 1)"}) {
        EXPECT_TRUE(HoldsWindow(Expr(expr).get())) << expr;
    }
    // One inside a subquery's query is that query's.
    for (const std::string expr : {"a", "1", "sum(a)", "a IN (SELECT rank() OVER ())", "(SELECT rank() OVER ())"}) EXPECT_FALSE(HoldsWindow(Expr(expr).get())) << expr;
    EXPECT_FALSE(HoldsWindow(nullptr));
}

TEST(WindowSyntaxTest, WalkersLookInside) {
    // Columns: the arguments, then the sort keys, then the partition keys, as Postgres reads them.
    const auto names = [](const Expression& expr) {
        std::string out;
        ForEachColumnRef(expr, [&](const ColumnRef& col, uint32_t depth) { out += col.column_name + std::to_string(depth) + " "; });
        return out;
    };
    EXPECT_EQ(names(*Expr("lag(v, w) OVER (PARTITION BY a, b ORDER BY c, d)")), "v0 w0 c0 d0 a0 b0 ");
    // A subquery's WINDOW clause counts as its other clauses do.
    EXPECT_EQ(names(*Expr("(SELECT rank() OVER w FROM u WINDOW w AS (PARTITION BY p ORDER BY o))")), "o1 p1 ");

    // An offset is looked at too.
    auto framed = Expr("sum(v) OVER ()");
    static_cast<WindowCall&>(*framed).def.frame.end.offset = Expr("(SELECT x)");
    EXPECT_EQ(names(*framed), "v0 x1 ");
    EXPECT_TRUE(HoldsSubquery(framed.get()));

    for (const std::string expr : {"sum((SELECT 1)) OVER ()", "rank() OVER (PARTITION BY (SELECT 1))", "1 + rank() OVER (ORDER BY a, (SELECT 1))"}) {
        const auto parsed = Expr(expr);
        EXPECT_TRUE(HoldsSubquery(parsed.get())) << expr;
        int found = 0;
        ForEachSubquery(parsed.get(), [&](const SubqueryExpr&) { ++found; });
        EXPECT_EQ(found, 1) << expr;
    }
    EXPECT_FALSE(HoldsSubquery(Expr("rank() OVER (ORDER BY a)").get()));

    // A window call isn't an aggregate, but it may hold one.
    for (const std::string expr : {"sum(x) OVER ()", "count(*) OVER (PARTITION BY a ORDER BY b)", "count(DISTINCT x) OVER ()"}) EXPECT_FALSE(HasAggregate(Expr(expr).get())) << expr;
    for (const std::string expr : {"sum(sum(x)) OVER ()", "rank() OVER (PARTITION BY max(a))", "rank() OVER (ORDER BY count(*) DESC)"}) {
        EXPECT_TRUE(HasAggregate(Expr(expr).get())) << expr;
        EXPECT_FALSE(HasAggregate(Expr(expr).get(), true)) << expr;
    }
    EXPECT_TRUE(HasAggregate(Expr("sum(count(DISTINCT x)) OVER ()").get(), true));

    // Aggregates inside a call take their numbers in the order the planner extracts them.
    const auto stmt = SelectOf("SELECT rank() OVER (PARTITION BY sum(a + 1) ORDER BY sum(b + 1)), sum(a + 1), sum(b + 1) FROM t");
    const std::vector<std::string> outputs = OutputNames(stmt->select_list);
    EXPECT_EQ(outputs[1], "sum_expr_1");
    EXPECT_EQ(outputs[2], "sum_expr_0");
}

TEST(WindowSyntaxTest, PlannerWalkersLookInside) {
    // Column i of table t gets id i + 1.
    const auto schema = [] {
        std::vector<Column> columns;
        for (const char* name : {"v", "a", "c", "z"}) {
            columns.emplace_back(name, TypeId::INTEGER);
            columns.back().id = static_cast<uint32_t>(columns.size());
        }
        return Schema(std::move(columns));
    }();
    const auto resolved = [&](const std::string& expr) {
        auto stmt = SelectOf("SELECT " + expr + " FROM t");
        ScopeItem item;
        item.range_name = "t";
        item.columns = schema;
        ResolveNames(*stmt, {item});
        return std::move(stmt->select_list[0].expr);
    };
    auto call = resolved("lag(v, 1) OVER (PARTITION BY a ORDER BY c)");
    EXPECT_EQ(static_cast<const ColumnRef&>(*AsWindow(call.get()).args[0]).column_id, 1u);
    EXPECT_EQ(static_cast<const ColumnRef&>(*AsWindow(call.get()).def.partition_by[0]).column_id, 2u);
    EXPECT_EQ(static_cast<const ColumnRef&>(*AsWindow(call.get()).def.order_by[0].expr).column_id, 3u);
    EXPECT_EQ(ErrorOf([&] { (void)resolved("rank() OVER (PARTITION BY nope)"); }), "42703 column \"nope\" does not exist");
    EXPECT_EQ(ErrorOf([&] { (void)resolved("rank() OVER (ORDER BY nope)"); }), "42703 column \"nope\" does not exist");

    BindExpression(call.get(), schema);
    EXPECT_EQ(TextOf(AsWindow(call.get()).args[0]), "v@0");
    EXPECT_EQ(TextOf(AsWindow(call.get()).def.partition_by[0]), "a@1");
    EXPECT_EQ(TextOf(AsWindow(call.get()).def.order_by[0].expr), "c@2");
    std::vector<uint32_t> read;
    CollectColumns(call.get(), schema, read);
    EXPECT_EQ(read, (std::vector<uint32_t>{0, 1, 2}));

    // Its value comes from no table of the level, so it's never placed on one.
    ScanColumns ids;
    for (uint32_t c = 0; c < 4; ++c) ids.Add(c + 1, static_cast<int>(c), 0);
    std::unordered_set<int> slots;
    CollectTableIndices(call.get(), ids, slots);
    EXPECT_EQ(slots, (std::unordered_set<int>{kOutsideLevel, 0, 1, 2}));

    // Never strict, never a constant, and it may be NULL.
    const InSide every = [](const ColumnRef&) { return true; };
    for (const std::string expr : {"lag(v) OVER ()", "sum(v) OVER (ORDER BY v)", "lag(v) OVER () = 1", "NOT (lag(v) OVER () = 1)", "lag(v) OVER () IS NOT NULL"}) {
        EXPECT_FALSE(NullWhenNull(*Expr(expr), every)) << expr;
        EXPECT_FALSE(IsStrictFor(*Expr(expr), every)) << expr;
    }
    for (const std::string expr : {"sum(1) OVER ()", "1 + lag(1, 0) OVER ()", "CASE WHEN 1 = 1 THEN count(*) OVER () END"}) {
        EXPECT_FALSE(FoldConstant(*Expr(expr))) << expr;
    }
    EXPECT_TRUE(MayBeNull(*call, schema));

    // An OR of windows implies nothing a table could be filtered by.
    std::vector<std::unique_ptr<Expression>> conjuncts;
    conjuncts.push_back(resolved("(lag(a) OVER () = 1 AND c = 1) OR (lag(a) OVER () = 1 AND c = 2)"));
    const auto one_table = [](const Expression&) { return std::unordered_set<int>{0}; };
    EXPECT_EQ(FactorOrConjuncts(std::move(conjuncts), one_table, {}).size(), 1u);
}

TEST(WindowSyntaxTest, ExistsDropsTheWindowClause) {
    const auto simplified = [](const std::string& sql) {
        auto query = Parser(sql).ParseQuery();
        SimplifyExistsQuery(*query);
        return std::move(query->body->select);
    };
    const auto plain = simplified("SELECT rank() OVER w FROM t GROUP BY a WINDOW w AS (ORDER BY a)");
    EXPECT_EQ(TextOf(plain->select_list[0].expr), "INTEGER:1");
    EXPECT_TRUE(plain->windows.empty());
    EXPECT_TRUE(plain->group_by.empty());

    // An aggregate in it makes groups, so dropping GROUP BY would give a row over an empty table.
    const auto groups = simplified("SELECT 1 FROM t GROUP BY a WINDOW w AS (ORDER BY count(*))");
    EXPECT_EQ(groups->windows.size(), 1u);
    EXPECT_EQ(groups->group_by.size(), 1u);
}

TEST(WindowSyntaxTest, ACallThatReachesTheExecutorThrows) {
    const auto call = Expr("rank() OVER ()");
    const std::string reached = "XX000 a window call reached the executor";
    EXPECT_EQ(ErrorOf([&] { (void)parallel::CompiledExpr::Compile(*call, parallel::InputLayout{}); }), reached);
    std::vector<uint32_t> columns;
    EXPECT_EQ(ErrorOf([&] { parallel::CollectColumns(*call, columns); }), reached);
    EXPECT_EQ(ErrorOf([&] { BringOut(*Expr("rank() OVER ()")); }), "XX000 a pulled correlated term holds a window call");
}

// -----------------------------------------------------------------------
// The database
// -----------------------------------------------------------------------

class WindowSyntaxDatabaseTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_window_syntax_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        std::vector<Column> columns;
        for (const char* name : {"over", "partition", "range", "groups", "preceding", "current", "window"}) columns.emplace_back(name, TypeId::INTEGER);
        ASSERT_NE(db_->GetCatalog()->CreateTable("words", Schema(std::move(columns))), nullptr);
        ASSERT_NE(db_->GetCatalog()->CreateTable("t", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER)})), nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    [[nodiscard]] QueryResult Run(const std::string& sql) const {
        QueryOptions options;
        options.threads = 1;
        return db_->ExecuteSQL(sql, options);
    }

    [[nodiscard]] std::string RunError(const std::string& sql) const {
        return ErrorOf([&] { (void)Run(sql); });
    }
};

TEST_F(WindowSyntaxDatabaseTest, WordsStayNames) {
    // A real table's columns: the query plans, and stops because the table holds nothing.
    EXPECT_EQ(RunError("SELECT over, partition, range, groups, preceding, current, words.window FROM words ORDER BY range, over"), "55000 table 'words' was created but never loaded");
    EXPECT_EQ(RunError("SELECT window FROM words").substr(0, 5), "42601");

    const QueryResult r = Run("SELECT over, partition, range, groups, preceding, current, rank FROM (SELECT 1 AS over, 2 AS partition, 3 range, 4 groups, 5 preceding, 6 current, 7 rank) s");
    ASSERT_EQ(r.tuples.size(), 1u);
    ASSERT_EQ(r.schema.GetColumnCount(), 7u);
    for (uint32_t c = 0; c < 7; ++c) EXPECT_EQ(r.tuples[0].GetValue(r.schema, c).integer_, static_cast<int32_t>(c + 1));

    const QueryResult one = Run("SELECT 1 AS over");
    EXPECT_EQ(one.schema.GetColumn(0).name, "over");
    EXPECT_EQ(Run("SELECT 1 AS window").schema.GetColumn(0).name, "window");
    EXPECT_EQ(RunError("SELECT sum(a) OVER FROM t").substr(0, 5), "42601");
}

// Goes when windows plan: until then no query may answer as if its window weren't there.
TEST_F(WindowSyntaxDatabaseTest, NoWindowPlansYet) {
    const auto stops = [&](const std::string& sql, const std::string& error) {
        EXPECT_EQ(RunError(sql), error) << sql;
        EXPECT_EQ(ErrorOf([&] { (void)db_->ExplainJoinOrder(sql); }), error) << sql;
    };
    for (const std::string sql : {"SELECT rank() OVER () FROM t", "SELECT a FROM t WINDOW w AS (ORDER BY a)", "SELECT a FROM t ORDER BY sum(a) OVER (PARTITION BY b)",
                                  "SELECT DISTINCT ON (rank() OVER ()) a FROM t", "SELECT * FROM (SELECT rank() OVER () FROM t) x", "SELECT 1 UNION SELECT rank() OVER ()",
                                  "WITH c AS (SELECT rank() OVER ()) SELECT 1", "WITH c AS (SELECT rank() OVER ()) SELECT * FROM c", "SELECT EXISTS (SELECT rank() OVER ())",
                                  "SELECT 1 WHERE EXISTS (SELECT 1 WINDOW w AS ())", "SELECT 1 WHERE 1 = 0 AND 1 IN (SELECT rank() OVER ())"}) {
        stops(sql, "0A000 " + kNotPlanned);
    }

    // Where no window may stand, or with no OVER, it's Postgres's error instead.
    const std::pair<std::string, std::string> misplaced[] = {
        {"SELECT a FROM t WHERE rank() OVER () = 1", "WHERE"},
        {"SELECT count(*) FROM t GROUP BY a HAVING rank() OVER () = 1", "HAVING"},
        {"SELECT a FROM t GROUP BY rank() OVER ()", "GROUP BY"},
        {"SELECT x.a FROM t x JOIN t y ON rank() OVER () = 1", "JOIN conditions"},
        {"SELECT a FROM t LIMIT rank() OVER ()", "LIMIT"},
        {"SELECT a FROM t OFFSET count(*) OVER ()", "OFFSET"},
        {"VALUES (rank() OVER ())", "VALUES"},
        {"SELECT * FROM (VALUES (rank() OVER ())) v", "VALUES"},
        {"SELECT 1 WHERE 1 IN (VALUES (rank() OVER ()))", "VALUES"},
    };
    for (const auto& [sql, place] : misplaced) stops(sql, "42P20 window functions are not allowed in " + place);
    stops("SELECT rank()", "42809 window function rank requires an OVER clause");

    // Names resolve first.
    EXPECT_EQ(RunError("SELECT rank() OVER (ORDER BY nope) FROM t"), "42703 column \"nope\" does not exist");
    EXPECT_EQ(RunError("SELECT rank() OVER (), nope FROM t"), "42703 column \"nope\" does not exist");
    EXPECT_EQ(RunError("SELECT rank() OVER () FROM nope"), "42P01 Table not found: nope");
    EXPECT_EQ(RunError("SELECT a FROM t WINDOW w AS (PARTITION BY nope)"), "42703 column \"nope\" does not exist");
}

TEST_F(WindowSyntaxDatabaseTest, AWindowIsTypedAsASubquerysOperand) {
    const std::pair<std::string, std::string> cases[] = {
        {"rank()", "bigint"}, {"ntile(1)", "integer"}, {"percent_rank()", "double precision"}, {"lag(a)", "integer"},
        {"sum(a)", "bigint"}, {"avg(a)", "numeric"},   {"count(*)", "bigint"},                 {"max(b)", "integer"},
    };
    for (const auto& [call, type] : cases) {
        EXPECT_EQ(RunError("SELECT " + call + " OVER () IN (SELECT DATE '2020-01-01') FROM t"), "42883 operator does not exist: " + type + " = date") << call;
    }
}

}  // namespace shilmandb
