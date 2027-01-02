#include <gtest/gtest.h>
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/lexer.hpp"
#include "parser/parse_exception.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {
namespace {

std::string QueryText(const QueryStatement& query);

// The parts joined with a separator.
std::string Joined(const std::vector<std::string>& parts, const std::string& separator) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) out += (i ? separator : "") + parts[i];
    return out;
}

// Expressions as the plan dump prints them, joined with ", ".
std::string ExprsText(const std::vector<std::unique_ptr<Expression>>& exprs) {
    std::vector<std::string> parts;
    for (const auto& expr : exprs) parts.push_back(test::ExprText(expr.get()));
    return Joined(parts, ", ");
}

// ORDER BY and paging on a SELECT or a whole query; empty for none.
template <typename Holder>
std::string TailText(const Holder& holder) {
    std::string out;
    if (!holder.order_by.empty()) {
        std::vector<std::string> items;
        for (const auto& item : holder.order_by) {
            std::string text = test::ExprText(item.expr.get()) + (item.ascending ? "" : " DESC");
            if (item.nulls_first) text += *item.nulls_first ? " NULLS FIRST" : " NULLS LAST";
            items.push_back(text);
        }
        out += " ORDER BY " + Joined(items, ", ");
    }
    if (holder.limit) out += (holder.fetch ? " FETCH " : " LIMIT ") + test::ExprText(holder.limit.get());
    if (holder.offset) out += " OFFSET " + test::ExprText(holder.offset.get());
    return out;
}

// A FROM item: a table's name, (query) or values(query), then its alias and column names.
std::string TableText(const TableRef& ref) {
    std::string out;
    switch (ref.kind) {
        case TableRefKind::BASE:
            out = ref.table_name;
            break;
        case TableRefKind::DERIVED:
            out = "(" + QueryText(*ref.query) + ")";
            break;
        case TableRefKind::VALUES:
            out = "values(" + QueryText(*ref.query) + ")";
            break;
    }
    if (ref.alias) out += " " + *ref.alias;
    if (!ref.column_aliases.empty()) out += "(" + Joined(ref.column_aliases, ", ") + ")";
    return out;
}

// One SELECT, every clause it holds.
std::string SelectText(const SelectStatement& select) {
    std::string out = "SELECT ";
    if (select.distinct) out += "DISTINCT ";
    if (!select.distinct_on.empty()) out += "DISTINCT ON (" + ExprsText(select.distinct_on) + ") ";

    std::vector<std::string> items;
    for (const auto& item : select.select_list) items.push_back(test::ExprText(item.expr.get()) + (item.alias ? " AS " + *item.alias : ""));
    out += Joined(items, ", ");

    std::vector<std::string> tables;
    for (const auto& ref : select.from_clause) tables.push_back(TableText(ref));
    if (!tables.empty()) out += " FROM " + Joined(tables, ", ");
    for (const auto& join : select.joins) {
        out += (join.join_type == JoinType::LEFT ? " LEFT JOIN " : " JOIN ") + TableText(join.right_table) + " ON " + test::ExprText(join.on_condition.get());
    }

    if (select.where_clause) out += " WHERE " + test::ExprText(select.where_clause.get());
    if (!select.group_by.empty()) out += " GROUP BY " + ExprsText(select.group_by);
    if (select.having) out += " HAVING " + test::ExprText(select.having.get());
    return out + TailText(select);
}

// A set operation prints as UNION[left; right], its branches in brackets.
std::string BodyText(const QueryBody& body) {
    switch (body.kind) {
        case QueryBody::Kind::SELECT:
            return SelectText(*body.select);
        case QueryBody::Kind::VALUES: {
            std::vector<std::string> rows;
            for (const auto& row : body.values) rows.push_back("(" + ExprsText(row) + ")");
            return "VALUES " + Joined(rows, ", ");
        }
        case QueryBody::Kind::SET_OP: {
            const SetOp& op = body.set_op;
            const char* name = op.kind == SetOpKind::UNION ? "UNION" : op.kind == SetOpKind::INTERSECT ? "INTERSECT" : "EXCEPT";
            return std::string(name) + (op.all ? " ALL" : "") + "[" + QueryText(*op.left) + "; " + QueryText(*op.right) + "]";
        }
    }
    return "?";
}

// A query on one line: WITH, the body, then its own ORDER BY and paging.
std::string QueryText(const QueryStatement& query) {
    std::string out;
    if (!query.with.empty()) {
        std::vector<std::string> ctes;
        for (const auto& cte : query.with) {
            std::string text = cte.name;
            if (!cte.columns.empty()) text += "(" + Joined(cte.columns, ", ") + ")";
            text += " AS ";
            if (cte.materialized) text += *cte.materialized ? "MATERIALIZED " : "NOT MATERIALIZED ";
            ctes.push_back(text + "(" + QueryText(*cte.query) + ")");
        }
        out += "WITH " + Joined(ctes, ", ") + " ";
    }
    return out + BodyText(*query.body) + TailText(query);
}

std::unique_ptr<QueryStatement> Query(const std::string& sql) {
    return Parser(sql).ParseQuery();
}

// The query sql parses to, as QueryText prints it.
std::string Text(const std::string& sql) {
    return QueryText(*Query(sql));
}

// What a call throws, as "<SQLSTATE> <what>", or "no error".
std::string ErrorOf(const std::function<void()>& run) {
    try {
        run();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

std::string QueryError(const std::string& sql) {
    return ErrorOf([&] { (void)Parser(sql).ParseQuery(); });
}

std::string ParseError(const std::string& sql) {
    return ErrorOf([&] { (void)Parser(sql).Parse(); });
}

std::string SubqueryError(int column) {
    return "0A000 Parse error at line 1, column " + std::to_string(column) + ": a subquery in an expression isn't supported yet";
}

}  // namespace

// -----------------------------------------------------------------------
// One SELECT, bracketed or not
// -----------------------------------------------------------------------

TEST(QueryParserTest, OneSelectHoldsItsOwnOrderByAndPaging) {
    auto query = Query("SELECT a FROM t ORDER BY a DESC LIMIT 2 OFFSET 1");
    ASSERT_EQ(query->body->kind, QueryBody::Kind::SELECT);
    EXPECT_TRUE(query->with.empty());
    EXPECT_TRUE(query->order_by.empty());
    EXPECT_EQ(query->limit, nullptr);
    EXPECT_EQ(query->offset, nullptr);
    EXPECT_EQ(QueryText(*query), "SELECT a@? FROM t ORDER BY a@? DESC LIMIT INTEGER:2 OFFSET INTEGER:1");

    // Brackets around one SELECT change nothing: clauses after them go on it, as in Postgres.
    for (const std::string sql : {"(SELECT a FROM t) ORDER BY a DESC LIMIT 2 OFFSET 1", "((SELECT a FROM t ORDER BY a DESC)) LIMIT 2 OFFSET 1",
                                  "(SELECT a FROM t ORDER BY a DESC OFFSET 1) LIMIT 2", "((SELECT a FROM t ORDER BY a DESC LIMIT 2 OFFSET 1));"}) {
        auto bracketed = Query(sql);
        EXPECT_EQ(QueryText(*bracketed), "SELECT a@? FROM t ORDER BY a@? DESC LIMIT INTEGER:2 OFFSET INTEGER:1") << sql;
        EXPECT_TRUE(bracketed->order_by.empty()) << sql;
        EXPECT_EQ(bracketed->limit, nullptr) << sql;

        // Parse() gives the same SELECT.
        auto stmt = Parser(sql).Parse();
        ASSERT_EQ(stmt->order_by.size(), 1u) << sql;
        EXPECT_FALSE(stmt->order_by[0].ascending) << sql;
        EXPECT_EQ(test::ExprText(stmt->limit.get()), "INTEGER:2") << sql;
        EXPECT_EQ(test::ExprText(stmt->offset.get()), "INTEGER:1") << sql;
    }

    auto fetched = Parser("(SELECT a FROM t) FETCH FIRST 3 ROWS ONLY").Parse();
    EXPECT_TRUE(fetched->fetch);
    EXPECT_EQ(test::ExprText(fetched->limit.get()), "INTEGER:3");
    EXPECT_EQ(Text("(SELECT 1)"), "SELECT INTEGER:1");
}

TEST(QueryParserTest, ASecondClauseOfOneKindIsASyntaxError) {
    // Postgres's texts; the error points at the second clause's keyword. ORDER BY is
    // checked first, then OFFSET, then LIMIT (FETCH is a LIMIT), then WITH, as in Postgres.
    const std::pair<std::string, std::string> cases[] = {
        {"(SELECT 1 ORDER BY 1) ORDER BY 1", "column 23: multiple ORDER BY clauses not allowed"},
        {"(SELECT 1 LIMIT 1) LIMIT 1", "column 20: multiple LIMIT clauses not allowed"},
        {"(SELECT 1 LIMIT ALL) LIMIT 1", "column 22: multiple LIMIT clauses not allowed"},
        {"(SELECT 1 OFFSET 1) OFFSET 1", "column 21: multiple OFFSET clauses not allowed"},
        {"(SELECT 1 LIMIT 1) FETCH FIRST 1 ROW ONLY", "column 20: multiple LIMIT clauses not allowed"},
        {"(SELECT 1 FETCH FIRST 1 ROW ONLY) LIMIT 1", "column 35: multiple LIMIT clauses not allowed"},
        {"WITH a AS (SELECT 1) (WITH b AS (SELECT 2) SELECT 1)", "column 1: multiple WITH clauses not allowed"},
        {"(SELECT 1 ORDER BY 1 LIMIT 1 OFFSET 1) ORDER BY 1 LIMIT 1 OFFSET 1", "column 40: multiple ORDER BY clauses not allowed"},
        {"(SELECT 1 LIMIT 1 OFFSET 1) LIMIT 1 OFFSET 1", "column 37: multiple OFFSET clauses not allowed"},
        {"WITH a AS (SELECT 1) (WITH b AS (SELECT 2) SELECT 1 ORDER BY 1) ORDER BY 1", "column 65: multiple ORDER BY clauses not allowed"},
        {"(SELECT 1 UNION SELECT 2 ORDER BY 1) ORDER BY 1", "column 38: multiple ORDER BY clauses not allowed"},
        {"(VALUES (1) LIMIT 1) LIMIT 1", "column 22: multiple LIMIT clauses not allowed"},
        {"SELECT * FROM ((SELECT 1 LIMIT 1) LIMIT 2) x", "column 35: multiple LIMIT clauses not allowed"},
        {"WITH c AS ((SELECT 1 OFFSET 1) OFFSET 2) SELECT 1", "column 32: multiple OFFSET clauses not allowed"},
    };
    for (const auto& [sql, error] : cases) {
        EXPECT_EQ(QueryError(sql), "42601 Parse error at line 1, " + error) << sql;
        EXPECT_EQ(ParseError(sql), "42601 Parse error at line 1, " + error) << sql;
    }

    // One clause of each kind, inside the brackets or after them, is fine.
    EXPECT_EQ(Text("(SELECT 1 ORDER BY 1) LIMIT 1"), "SELECT INTEGER:1 ORDER BY INTEGER:1 LIMIT INTEGER:1");
    EXPECT_EQ(Text("(SELECT 1 LIMIT 1) OFFSET 2"), "SELECT INTEGER:1 LIMIT INTEGER:1 OFFSET INTEGER:2");
    EXPECT_EQ(Text("(VALUES (1) ORDER BY 1) LIMIT 1"), "VALUES (INTEGER:1) ORDER BY INTEGER:1 LIMIT INTEGER:1");
    EXPECT_EQ(Text("(SELECT 1 UNION SELECT 2 LIMIT 1) OFFSET 1"), "UNION[SELECT INTEGER:1; SELECT INTEGER:2] LIMIT INTEGER:1 OFFSET INTEGER:1");
    EXPECT_EQ(Text("WITH c AS (SELECT 1) (SELECT * FROM c) ORDER BY 1"), "WITH c AS (SELECT INTEGER:1) SELECT * FROM c ORDER BY INTEGER:1");
}

// -----------------------------------------------------------------------
// Set operations
// -----------------------------------------------------------------------

TEST(QueryParserTest, SetOperations) {
    const std::pair<std::string, std::string> cases[] = {
        {"SELECT k FROM v UNION SELECT k FROM w", "UNION[SELECT k@? FROM v; SELECT k@? FROM w]"},
        {"SELECT k FROM v UNION ALL SELECT k FROM w", "UNION ALL[SELECT k@? FROM v; SELECT k@? FROM w]"},
        {"SELECT k FROM v union distinct SELECT k FROM w", "UNION[SELECT k@? FROM v; SELECT k@? FROM w]"},
        {"SELECT k, s FROM v INTERSECT SELECT k, s FROM w", "INTERSECT[SELECT k@?, s@? FROM v; SELECT k@?, s@? FROM w]"},
        {"SELECT k, s FROM v INTERSECT ALL SELECT k, s FROM w", "INTERSECT ALL[SELECT k@?, s@? FROM v; SELECT k@?, s@? FROM w]"},
        {"SELECT k, s FROM v EXCEPT SELECT k, s FROM w", "EXCEPT[SELECT k@?, s@? FROM v; SELECT k@?, s@? FROM w]"},
        {"SELECT k, s FROM v except all SELECT k, s FROM w", "EXCEPT ALL[SELECT k@?, s@? FROM v; SELECT k@?, s@? FROM w]"},
        {"SELECT DISTINCT k FROM v UNION ALL SELECT k FROM w", "UNION ALL[SELECT DISTINCT k@? FROM v; SELECT k@? FROM w]"},
        {"SELECT count(*) FROM v WHERE k > 1 GROUP BY s HAVING count(*) > 1 EXCEPT SELECT 1",
         "EXCEPT[SELECT COUNT(*) FROM v WHERE (k@? > INTEGER:1) GROUP BY s@? HAVING (COUNT(*) > INTEGER:1); SELECT INTEGER:1]"},
        {"VALUES (1) UNION VALUES (2), (3)", "UNION[VALUES (INTEGER:1); VALUES (INTEGER:2), (INTEGER:3)]"},
        {"SELECT 1 UNION VALUES (2)", "UNION[SELECT INTEGER:1; VALUES (INTEGER:2)]"},
    };
    for (const auto& [sql, text] : cases) {
        auto query = Query(sql);
        ASSERT_EQ(query->body->kind, QueryBody::Kind::SET_OP) << sql;
        EXPECT_EQ(QueryText(*query), text) << sql;
        EXPECT_TRUE(query->with.empty()) << sql;
        EXPECT_TRUE(query->order_by.empty()) << sql;
        EXPECT_EQ(query->limit, nullptr) << sql;
    }

    // ORDER BY and paging after the last branch are the whole operation's.
    auto paged = Query("SELECT k FROM v UNION ALL SELECT k FROM w ORDER BY 1 LIMIT 3 OFFSET 2");
    EXPECT_EQ(QueryText(*paged), "UNION ALL[SELECT k@? FROM v; SELECT k@? FROM w] ORDER BY INTEGER:1 LIMIT INTEGER:3 OFFSET INTEGER:2");
    EXPECT_EQ(paged->order_by.size(), 1u);
    EXPECT_TRUE(paged->body->set_op.right->body->select->order_by.empty());
    EXPECT_TRUE(Query("SELECT 1 EXCEPT SELECT 2 FETCH FIRST 2 ROWS ONLY")->fetch);

    for (const std::string sql : {"SELECT 1 UNION", "SELECT 1 UNION ALL ALL SELECT 1", "SELECT 1 UNION ALL DISTINCT SELECT 1", "UNION SELECT 1",
                                  "SELECT 1 INTERSECT INTERSECT SELECT 2", "SELECT 1 UNION SELECT 2 UNION", "SELECT 1 EXCEPT FROM t"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(QueryParserTest, IntersectBindsTighterThanUnionAndExcept) {
    // INTERSECT first, then UNION and EXCEPT left to right.
    EXPECT_EQ(Text("SELECT k FROM v UNION SELECT k FROM w INTERSECT SELECT a FROM u ORDER BY 1"),
              "UNION[SELECT k@? FROM v; INTERSECT[SELECT k@? FROM w; SELECT a@? FROM u]] ORDER BY INTEGER:1");
    EXPECT_EQ(Text("SELECT k FROM v EXCEPT SELECT k FROM w UNION SELECT a FROM u ORDER BY 1"),
              "UNION[EXCEPT[SELECT k@? FROM v; SELECT k@? FROM w]; SELECT a@? FROM u] ORDER BY INTEGER:1");

    EXPECT_EQ(Text("SELECT 1 UNION SELECT 2 EXCEPT ALL SELECT 3 UNION ALL SELECT 4"),
              "UNION ALL[EXCEPT ALL[UNION[SELECT INTEGER:1; SELECT INTEGER:2]; SELECT INTEGER:3]; SELECT INTEGER:4]");
    EXPECT_EQ(Text("SELECT 1 INTERSECT SELECT 2 INTERSECT ALL SELECT 3"),
              "INTERSECT ALL[INTERSECT[SELECT INTEGER:1; SELECT INTEGER:2]; SELECT INTEGER:3]");
    EXPECT_EQ(Text("SELECT 1 INTERSECT SELECT 2 UNION SELECT 3 INTERSECT SELECT 4"),
              "UNION[INTERSECT[SELECT INTEGER:1; SELECT INTEGER:2]; INTERSECT[SELECT INTEGER:3; SELECT INTEGER:4]]");
    EXPECT_EQ(Text("SELECT 1 EXCEPT SELECT 2 INTERSECT SELECT 3 EXCEPT SELECT 4"),
              "EXCEPT[EXCEPT[SELECT INTEGER:1; INTERSECT[SELECT INTEGER:2; SELECT INTEGER:3]]; SELECT INTEGER:4]");

    // Brackets come first.
    EXPECT_EQ(Text("(SELECT 1 UNION SELECT 2) INTERSECT SELECT 3"), "INTERSECT[UNION[SELECT INTEGER:1; SELECT INTEGER:2]; SELECT INTEGER:3]");
    EXPECT_EQ(Text("SELECT 1 EXCEPT (SELECT 2 UNION SELECT 3)"), "EXCEPT[SELECT INTEGER:1; UNION[SELECT INTEGER:2; SELECT INTEGER:3]]");
    EXPECT_EQ(Text("((SELECT 1)) UNION ((SELECT 2)) ORDER BY 1"), "UNION[SELECT INTEGER:1; SELECT INTEGER:2] ORDER BY INTEGER:1");
}

TEST(QueryParserTest, BracketedBranchesKeepTheirOwnClauses) {
    auto query = Query("(SELECT k FROM v ORDER BY k LIMIT 2) UNION ALL (SELECT k FROM w ORDER BY k DESC LIMIT 1)");
    EXPECT_EQ(QueryText(*query), "UNION ALL[SELECT k@? FROM v ORDER BY k@? LIMIT INTEGER:2; SELECT k@? FROM w ORDER BY k@? DESC LIMIT INTEGER:1]");
    EXPECT_TRUE(query->order_by.empty());
    EXPECT_EQ(query->limit, nullptr);

    // A bracketed set operation keeps its own ORDER BY and paging on its statement.
    EXPECT_EQ(Text("(SELECT 1 UNION SELECT 2 ORDER BY 1 LIMIT 1) UNION SELECT 3 ORDER BY 1"),
              "UNION[UNION[SELECT INTEGER:1; SELECT INTEGER:2] ORDER BY INTEGER:1 LIMIT INTEGER:1; SELECT INTEGER:3] ORDER BY INTEGER:1");
    EXPECT_EQ(Text("(VALUES (2), (1) ORDER BY 1 LIMIT 1) EXCEPT VALUES (1)"),
              "EXCEPT[VALUES (INTEGER:2), (INTEGER:1) ORDER BY INTEGER:1 LIMIT INTEGER:1; VALUES (INTEGER:1)]");

    // A bracketed branch can have its own WITH.
    EXPECT_EQ(Text("SELECT 1 UNION (WITH c AS (SELECT 2) SELECT * FROM c)"), "UNION[SELECT INTEGER:1; WITH c AS (SELECT INTEGER:2) SELECT * FROM c]");
    EXPECT_EQ(Text("(WITH c AS (SELECT 1 AS x) SELECT x FROM c) UNION SELECT 2"),
              "UNION[WITH c AS (SELECT INTEGER:1 AS x) SELECT x@? FROM c; SELECT INTEGER:2]");
}

TEST(QueryParserTest, ABareBranchCantHaveOrderByOrPaging) {
    // A syntax error at the set operation's keyword, as in Postgres.
    const std::pair<std::string, int> cases[] = {
        {"SELECT k FROM v ORDER BY k UNION SELECT k FROM w", 28},
        {"SELECT 1 LIMIT 1 UNION SELECT 2", 18},
        {"SELECT 1 FETCH FIRST 1 ROW ONLY INTERSECT SELECT 2", 33},
        {"SELECT 1 OFFSET 1 EXCEPT SELECT 2", 19},
        {"(SELECT 1 ORDER BY 1 UNION SELECT 2)", 22},
        {"SELECT * FROM (SELECT 1) x ORDER BY 1 LIMIT 1 UNION SELECT 2", 47},
        {"WITH c AS (SELECT 1 ORDER BY 1 UNION SELECT 2) SELECT 1", 32},
        {"SELECT 1 UNION SELECT 2 ORDER BY 1 UNION SELECT 3", 36},
    };
    for (const auto& [sql, column] : cases) {
        const std::string at = "column " + std::to_string(column) + ": Unexpected token '";
        EXPECT_NE(QueryError(sql).find(at), std::string::npos) << sql << ": " << QueryError(sql);
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }
}

// -----------------------------------------------------------------------
// WITH
// -----------------------------------------------------------------------

TEST(QueryParserTest, With) {
    auto query = Query("WITH c AS (SELECT a, b FROM t WHERE b > 10) SELECT a FROM c ORDER BY a");
    ASSERT_EQ(query->with.size(), 1u);
    EXPECT_EQ(query->with[0].name, "c");
    EXPECT_TRUE(query->with[0].columns.empty());
    EXPECT_EQ(query->with[0].materialized, std::nullopt);
    EXPECT_EQ(QueryText(*query), "WITH c AS (SELECT a@?, b@? FROM t WHERE (b@? > INTEGER:10)) SELECT a@? FROM c ORDER BY a@?");
    // The SELECT holds the ORDER BY; the WITH stays on the statement.
    EXPECT_EQ(query->body->select->order_by.size(), 1u);
    EXPECT_TRUE(query->order_by.empty());

    const std::pair<std::string, std::string> cases[] = {
        {"WITH c (p, q) AS (SELECT a, b FROM t) SELECT p FROM c WHERE q = 10", "WITH c(p, q) AS (SELECT a@?, b@? FROM t) SELECT p@? FROM c WHERE (q@? = INTEGER:10)"},
        {"WITH c AS (SELECT a FROM t), d AS (SELECT a FROM c WHERE a > 1) SELECT count(*) FROM d",
         "WITH c AS (SELECT a@? FROM t), d AS (SELECT a@? FROM c WHERE (a@? > INTEGER:1)) SELECT COUNT(*) FROM d"},
        {"WITH c AS MATERIALIZED (SELECT a FROM t) SELECT a FROM c", "WITH c AS MATERIALIZED (SELECT a@? FROM t) SELECT a@? FROM c"},
        {"with c as not materialized (SELECT a FROM t) SELECT x.a FROM c x, c y", "WITH c AS NOT MATERIALIZED (SELECT a@? FROM t) SELECT x.a@? FROM c x, c y"},
        {"WITH c AS ((SELECT a FROM t)) SELECT a FROM c", "WITH c AS (SELECT a@? FROM t) SELECT a@? FROM c"},
        {"WITH c AS (SELECT k FROM v) SELECT k FROM c UNION SELECT k FROM c ORDER BY 1",
         "WITH c AS (SELECT k@? FROM v) UNION[SELECT k@? FROM c; SELECT k@? FROM c] ORDER BY INTEGER:1"},
        {"WITH c AS (VALUES (1), (2)) SELECT * FROM c", "WITH c AS (VALUES (INTEGER:1), (INTEGER:2)) SELECT * FROM c"},
        {"WITH c AS (SELECT 1) VALUES (2) LIMIT 1", "WITH c AS (SELECT INTEGER:1) VALUES (INTEGER:2) LIMIT INTEGER:1"},
        {"WITH c AS (SELECT 1 UNION SELECT 2 ORDER BY 1 LIMIT 1) SELECT * FROM c",
         "WITH c AS (UNION[SELECT INTEGER:1; SELECT INTEGER:2] ORDER BY INTEGER:1 LIMIT INTEGER:1) SELECT * FROM c"},
        {"WITH c AS (WITH d AS (SELECT 1) SELECT * FROM d) SELECT * FROM c", "WITH c AS (WITH d AS (SELECT INTEGER:1) SELECT * FROM d) SELECT * FROM c"},
        {"WITH c AS (SELECT 1) SELECT 1;", "WITH c AS (SELECT INTEGER:1) SELECT INTEGER:1"},
    };
    for (const auto& [sql, text] : cases) EXPECT_EQ(Text(sql), text) << sql;

    auto flags = Query("WITH a AS MATERIALIZED (SELECT 1), b AS NOT MATERIALIZED (SELECT 2), c AS (SELECT 3) SELECT 1");
    ASSERT_EQ(flags->with.size(), 3u);
    EXPECT_EQ(flags->with[0].materialized, std::optional<bool>(true));
    EXPECT_EQ(flags->with[1].materialized, std::optional<bool>(false));
    EXPECT_EQ(flags->with[2].materialized, std::nullopt);

    for (const std::string sql : {"WITH c AS SELECT 1 SELECT 1", "WITH (SELECT 1) SELECT 1", "WITH c AS (SELECT 1) WITH d AS (SELECT 2) SELECT 1",
                                  "SELECT 1 UNION WITH c AS (SELECT 1) SELECT 2", "WITH c AS (SELECT 1)", "WITH c AS (SELECT 1), SELECT 1",
                                  "WITH c AS NOT (SELECT 1) SELECT 1", "WITH c () AS (SELECT 1) SELECT 1", "WITH union AS (SELECT 1) SELECT 1",
                                  "WITH c AS (SELECT 1) ORDER BY 1", "WITH c AS (SELECT 1 SELECT 1"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }
    EXPECT_EQ(QueryError("WITH c AS (SELECT 1) WITH d AS (SELECT 2) SELECT 1").substr(0, 38), "42601 Parse error at line 1, column 22");
}

TEST(QueryParserTest, WithRecursiveIsRefused) {
    const std::pair<std::string, int> cases[] = {
        {"WITH RECURSIVE r (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT n FROM r", 1},
        {"with recursive r AS (SELECT 1) SELECT * FROM r", 1},
        {"SELECT 1 UNION (with Recursive r AS (SELECT 1) SELECT 2)", 17},
        {"SELECT * FROM (WITH RECURSIVE r AS (SELECT 1) SELECT * FROM r) x", 16},
    };
    for (const auto& [sql, column] : cases) {
        const std::string error = "0A000 Parse error at line 1, column " + std::to_string(column) + ": WITH RECURSIVE isn't supported yet";
        EXPECT_EQ(QueryError(sql), error) << sql;
        EXPECT_EQ(ParseError(sql), error) << sql;
    }

    // RECURSIVE and MATERIALIZED can name a query, as in Postgres.
    EXPECT_EQ(Text("WITH recursive AS (SELECT 1 AS x) SELECT * FROM recursive"), "WITH recursive AS (SELECT INTEGER:1 AS x) SELECT * FROM recursive");
    EXPECT_EQ(Text("WITH Recursive (x) AS (SELECT 1) SELECT x FROM Recursive"), "WITH Recursive(x) AS (SELECT INTEGER:1) SELECT x@? FROM Recursive");
    EXPECT_EQ(Text("WITH materialized AS MATERIALIZED (SELECT 1) SELECT * FROM materialized"),
              "WITH materialized AS MATERIALIZED (SELECT INTEGER:1) SELECT * FROM materialized");
}

// -----------------------------------------------------------------------
// VALUES and FROM items
// -----------------------------------------------------------------------

TEST(QueryParserTest, Values) {
    auto query = Query("VALUES (1, 'a'), (2, 'b')");
    ASSERT_EQ(query->body->kind, QueryBody::Kind::VALUES);
    ASSERT_EQ(query->body->values.size(), 2u);
    EXPECT_EQ(query->body->values[1].size(), 2u);
    EXPECT_EQ(QueryText(*query), "VALUES (INTEGER:1, VARCHAR:'a'), (INTEGER:2, VARCHAR:'b')");

    // ORDER BY and paging go on the statement.
    auto paged = Query("VALUES (3), (1), (2) ORDER BY 1 LIMIT 2");
    EXPECT_EQ(QueryText(*paged), "VALUES (INTEGER:3), (INTEGER:1), (INTEGER:2) ORDER BY INTEGER:1 LIMIT INTEGER:2");
    EXPECT_EQ(paged->order_by.size(), 1u);
    EXPECT_NE(paged->limit, nullptr);

    // Rows hold any expressions. Rows of different lengths parse: Postgres checks
    // the lengths after reading each row's expressions, so planning checks them.
    EXPECT_EQ(Text("values (1 + 2, NULL, DATE '2024-01-01'), (a)"), "VALUES ((INTEGER:1 + INTEGER:2), NULL, DATE:2024-01-01), (a@?)");
    EXPECT_EQ(Text("((VALUES (1)))"), "VALUES (INTEGER:1)");

    for (const std::string sql : {"VALUES 1", "VALUES ()", "VALUES (1),", "VALUES (1) (2)", "VALUES", "VALUES (1, )"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }
}

TEST(QueryParserTest, DerivedTables) {
    auto stmt = Parser("SELECT x.a, x.n FROM (SELECT a, count(*) AS n FROM t GROUP BY a) AS x ORDER BY 1").Parse();
    ASSERT_EQ(stmt->from_clause.size(), 1u);
    const TableRef& ref = stmt->from_clause[0];
    EXPECT_EQ(ref.kind, TableRefKind::DERIVED);
    EXPECT_TRUE(ref.table_name.empty());
    EXPECT_EQ(ref.alias, std::optional<std::string>("x"));
    EXPECT_TRUE(ref.column_aliases.empty());
    ASSERT_TRUE(ref.query);
    EXPECT_EQ(QueryText(*ref.query), "SELECT a@?, COUNT(*) AS n FROM t GROUP BY a@?");

    const std::pair<std::string, std::string> cases[] = {
        {"SELECT n FROM (SELECT count(*) AS n FROM t)", "SELECT n@? FROM (SELECT COUNT(*) AS n FROM t)"},
        {"SELECT q, r FROM (SELECT a, b FROM t) AS x (q, r)", "SELECT q@?, r@? FROM (SELECT a@?, b@? FROM t) x(q, r)"},
        {"SELECT q FROM (SELECT a, b FROM t) x(q)", "SELECT q@? FROM (SELECT a@?, b@? FROM t) x(q)"},
        {"SELECT * FROM (SELECT a FROM t ORDER BY b DESC NULLS LAST LIMIT 2) x ORDER BY a",
         "SELECT * FROM (SELECT a@? FROM t ORDER BY b@? DESC NULLS LAST LIMIT INTEGER:2) x ORDER BY a@?"},
        {"SELECT u.e, x.n FROM u JOIN (SELECT a, count(*) AS n FROM t GROUP BY a) x ON u.a = x.a",
         "SELECT u.e@?, x.n@? FROM u JOIN (SELECT a@?, COUNT(*) AS n FROM t GROUP BY a@?) x ON (u.a@? = x.a@?)"},
        {"SELECT * FROM u LEFT JOIN (SELECT 1 AS a) AS x (k) ON u.a = x.k", "SELECT * FROM u LEFT JOIN (SELECT INTEGER:1 AS a) x(k) ON (u.a@? = x.k@?)"},
        {"SELECT n FROM (SELECT count(*) AS n FROM (SELECT DISTINCT a FROM t) y) z",
         "SELECT n@? FROM (SELECT COUNT(*) AS n FROM (SELECT DISTINCT a@? FROM t) y) z"},
        {"SELECT * FROM ((SELECT 1)) x", "SELECT * FROM (SELECT INTEGER:1) x"},
        {"SELECT * FROM (SELECT 1 UNION SELECT 2) x, t", "SELECT * FROM (UNION[SELECT INTEGER:1; SELECT INTEGER:2]) x, t"},
        {"SELECT * FROM t, (WITH c AS (SELECT 1) SELECT * FROM c) x", "SELECT * FROM t, (WITH c AS (SELECT INTEGER:1) SELECT * FROM c) x"},
        {"SELECT * FROM (SELECT 1) first, (SELECT 2) values", "SELECT * FROM (SELECT INTEGER:1) first, (SELECT INTEGER:2) values"},
        {"SELECT * FROM (SELECT 1) AS Rows (Recursive)", "SELECT * FROM (SELECT INTEGER:1) Rows(Recursive)"},
    };
    for (const auto& [sql, text] : cases) EXPECT_EQ(Text(sql), text) << sql;

    // A FROM item's brackets hold a query, and column names need an alias before them.
    for (const std::string sql : {"SELECT * FROM (SELECT 1) (q)", "SELECT * FROM (t) x", "SELECT * FROM (SELECT 1) x ()",
                                  "SELECT * FROM (SELECT 1) x (q,)", "SELECT * FROM (SELECT 1", "SELECT * FROM t (q)", "SELECT * FROM ()",
                                  "SELECT * FROM (SELECT 1) x (union)"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }
    // A join in brackets is Postgres's, not built yet.
    EXPECT_EQ(QueryError("SELECT * FROM (t JOIN u ON t.a = u.a)"), "0A000 Parse error at line 1, column 15: joins in brackets aren't supported yet");

    // A table takes column names after its alias too, as in Postgres.
    EXPECT_EQ(Text("SELECT x.q FROM t x (q, r) JOIN u AS y (s) ON x.q = y.s"), "SELECT x.q@? FROM t x(q, r) JOIN u y(s) ON (x.q@? = y.s@?)");
}

TEST(QueryParserTest, ValuesInFrom) {
    auto stmt = Parser("SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v (id, name) ORDER BY id DESC").Parse();
    const TableRef& ref = stmt->from_clause[0];
    EXPECT_EQ(ref.kind, TableRefKind::VALUES);
    EXPECT_TRUE(ref.table_name.empty());
    EXPECT_EQ(ref.alias, std::optional<std::string>("v"));
    EXPECT_EQ(ref.column_aliases, (std::vector<std::string>{"id", "name"}));
    EXPECT_EQ(QueryText(*ref.query), "VALUES (INTEGER:1, VARCHAR:'a'), (INTEGER:2, VARCHAR:'b')");

    EXPECT_EQ(Text("SELECT t.a, v.name FROM t JOIN (VALUES (1, 'one'), (3, 'three')) AS v (id, name) ON t.a = v.id"),
              "SELECT t.a@?, v.name@? FROM t JOIN values(VALUES (INTEGER:1, VARCHAR:'one'), (INTEGER:3, VARCHAR:'three')) v(id, name) ON (t.a@? = v.id@?)");
    EXPECT_EQ(Text("SELECT 1 FROM (VALUES (1))"), "SELECT INTEGER:1 FROM values(VALUES (INTEGER:1))");
    EXPECT_EQ(Text("SELECT * FROM ((VALUES (1))) v"), "SELECT * FROM values(VALUES (INTEGER:1)) v");

    // A VALUES list with its own ORDER BY, paging or WITH is a subquery,
    // and so is one in a set operation.
    for (const std::string sql : {"SELECT * FROM (VALUES (2), (1) ORDER BY 1) v", "SELECT * FROM (VALUES (1) LIMIT 1) v", "SELECT * FROM ((VALUES (1)) OFFSET 0) v",
                                  "SELECT * FROM (WITH c AS (SELECT 1) VALUES (1)) v", "SELECT * FROM (VALUES (1) UNION VALUES (2)) v"}) {
        EXPECT_EQ(Parser(sql).Parse()->from_clause[0].kind, TableRefKind::DERIVED) << sql;
    }
}

TEST(QueryParserTest, ATableRefCopiesItsQuery) {
    auto stmt = Parser("SELECT * FROM (SELECT a FROM t) AS x (q)").Parse();
    const TableRef original = stmt->from_clause[0];
    TableRef copy = original;
    ASSERT_TRUE(copy.query);
    EXPECT_NE(copy.query.get(), original.query.get());

    copy.query->body->select->select_list[0].alias = "z";
    copy.column_aliases.push_back("r");
    EXPECT_EQ(TableText(original), "(SELECT a@? FROM t) x(q)");
    EXPECT_EQ(TableText(copy), "(SELECT a@? AS z FROM t) x(q, r)");

    // Assignment copies as deeply; a move hands the query over.
    TableRef assigned;
    assigned = copy;
    EXPECT_NE(assigned.query.get(), copy.query.get());
    EXPECT_EQ(TableText(assigned), TableText(copy));
    const QueryStatement* held = assigned.query.get();
    TableRef moved = std::move(assigned);
    EXPECT_EQ(moved.query.get(), held);

    // A table still brace-initializes from its name and alias, with no query.
    const std::vector<TableRef> tables = {{"t", std::nullopt}, {"u", std::string("x")}};
    EXPECT_EQ(tables[1].kind, TableRefKind::BASE);
    EXPECT_FALSE(tables[1].query);
    EXPECT_EQ(TableText(tables[1]), "u x");
}

TEST(QueryParserTest, CloneIsDeep) {
    const std::string sql =
        "WITH c (p, q) AS MATERIALIZED (SELECT DISTINCT ON (a) a, b FROM t WHERE a > 1 ORDER BY a NULLS FIRST), "
        "d AS NOT MATERIALIZED (VALUES (1, 'x'), (2, NULL)) "
        "(SELECT DISTINCT p AS one, count(*) FROM d, c x JOIN (SELECT a FROM t LIMIT 3) AS y (k) ON x.p = y.k "
        "LEFT JOIN (VALUES (1)) z (w) ON z.w = y.k WHERE p IS NOT NULL GROUP BY p HAVING count(*) > 1 "
        "ORDER BY 1 DESC FETCH FIRST 2 ROWS ONLY OFFSET 1) "
        "UNION ALL (SELECT 1, 2 INTERSECT SELECT 3, 4) ORDER BY 2 LIMIT 5 OFFSET 2";
    auto original = Query(sql);
    const std::string before = QueryText(*original);
    EXPECT_EQ(before,
              "WITH c(p, q) AS MATERIALIZED (SELECT DISTINCT ON (a@?) a@?, b@? FROM t WHERE (a@? > INTEGER:1) ORDER BY a@? NULLS FIRST), "
              "d AS NOT MATERIALIZED (VALUES (INTEGER:1, VARCHAR:'x'), (INTEGER:2, NULL)) "
              "UNION ALL[SELECT DISTINCT p@? AS one, COUNT(*) FROM d, c x JOIN (SELECT a@? FROM t LIMIT INTEGER:3) y(k) ON (x.p@? = y.k@?) "
              "LEFT JOIN values(VALUES (INTEGER:1)) z(w) ON (z.w@? = y.k@?) WHERE (p@? IS NOT NULL) GROUP BY p@? HAVING (COUNT(*) > INTEGER:1) "
              "ORDER BY INTEGER:1 DESC FETCH INTEGER:2 OFFSET INTEGER:1; "
              "INTERSECT[SELECT INTEGER:1, INTEGER:2; SELECT INTEGER:3, INTEGER:4]] ORDER BY INTEGER:2 LIMIT INTEGER:5 OFFSET INTEGER:2");

    auto copy = original->Clone();
    ASSERT_NE(copy, nullptr);
    EXPECT_EQ(QueryText(*copy), before);
    EXPECT_NE(copy->body.get(), original->body.get());
    EXPECT_NE(copy->with[0].query.get(), original->with[0].query.get());
    EXPECT_NE(copy->body->set_op.left.get(), original->body->set_op.left.get());

    // Changing the copy anywhere leaves the original alone.
    copy->with[0].name = "changed";
    copy->with[0].columns.clear();
    copy->with[0].materialized.reset();
    copy->with[0].query->body->select->where_clause.reset();
    copy->with[1].query->body->values[0].pop_back();
    SelectStatement& branch = *copy->body->set_op.left->body->select;
    branch.select_list[0].alias = "two";
    branch.from_clause[1].alias = "xx";
    branch.joins[0].right_table.query->body->select->limit.reset();
    branch.joins[0].right_table.column_aliases.clear();
    branch.joins[1].right_table.query->body->values.clear();
    branch.joins[1].on_condition.reset();
    branch.having.reset();
    branch.order_by.clear();
    branch.offset.reset();
    copy->body->set_op.right->body->set_op.all = true;
    copy->body->set_op.right->body->set_op.left->body->select->select_list.clear();
    copy->order_by.clear();
    copy->limit.reset();
    EXPECT_EQ(QueryText(*original), before);
    EXPECT_NE(QueryText(*copy), before);
}

TEST(QueryParserTest, SelectCloneCopiesEveryField) {
    auto stmt = Parser("SELECT DISTINCT ON (a) a, b AS bb FROM t, u x LEFT JOIN w ON w.k = x.k WHERE a > 1 GROUP BY a, b HAVING count(*) > 0 "
                       "ORDER BY a DESC NULLS LAST FETCH FIRST 1 ROW ONLY OFFSET 2")
                    .Parse();
    // Name resolution's marks copy too.
    stmt->distinct_on_output = {0};
    stmt->group_by_output = {std::nullopt, 1};
    stmt->order_by[0].output = 0;
    static_cast<ColumnRef&>(*stmt->select_list[1].expr).column_id = 7;
    stmt->order_by_outputs_only = true;

    auto clone = stmt->Clone();
    EXPECT_EQ(SelectText(*clone), SelectText(*stmt));
    EXPECT_EQ(SelectText(*clone),
              "SELECT DISTINCT ON (a@?) a@?, b@? AS bb FROM t, u x LEFT JOIN w ON (w.k@? = x.k@?) WHERE (a@? > INTEGER:1) GROUP BY a@?, b@? "
              "HAVING (COUNT(*) > INTEGER:0) ORDER BY a@? DESC NULLS LAST FETCH INTEGER:1 OFFSET INTEGER:2");
    EXPECT_TRUE(clone->fetch);
    EXPECT_EQ(clone->distinct_on_output, stmt->distinct_on_output);
    EXPECT_EQ(clone->group_by_output, stmt->group_by_output);
    EXPECT_EQ(clone->order_by[0].output, std::optional<size_t>(0));
    EXPECT_EQ(static_cast<const ColumnRef&>(*clone->select_list[1].expr).column_id, 7u);
    EXPECT_TRUE(clone->order_by_outputs_only);
    EXPECT_NE(clone->where_clause.get(), stmt->where_clause.get());
    EXPECT_EQ(clone->joins[0].join_type, JoinType::LEFT);

    auto plain = Parser("SELECT DISTINCT a FROM t").Parse()->Clone();
    EXPECT_TRUE(plain->distinct);
    EXPECT_FALSE(plain->fetch);
    EXPECT_FALSE(plain->order_by_outputs_only);
}

// -----------------------------------------------------------------------
// Words, subqueries in expressions, and what Parse() refuses
// -----------------------------------------------------------------------

TEST(QueryParserTest, NewKeywords) {
    // Appended to TokenType, so every older token keeps its number.
    const int last = static_cast<int>(TokenType::FALSE_LITERAL);
    EXPECT_EQ(static_cast<int>(TokenType::WITH), last + 1);
    EXPECT_EQ(static_cast<int>(TokenType::VALUES), last + 7);
    Lexer lexer("with Recursive MATERIALIZED union intersect except values");
    for (const TokenType type : {TokenType::WITH, TokenType::RECURSIVE, TokenType::MATERIALIZED, TokenType::UNION, TokenType::INTERSECT,
                                 TokenType::EXCEPT, TokenType::VALUES, TokenType::END_OF_INPUT}) {
        EXPECT_EQ(lexer.NextToken().type, type);
    }
    for (const TokenType type : {TokenType::RECURSIVE, TokenType::MATERIALIZED, TokenType::VALUES}) EXPECT_TRUE(IsNonReservedKeyword(type));
    for (const TokenType type : {TokenType::WITH, TokenType::UNION, TokenType::INTERSECT, TokenType::EXCEPT}) EXPECT_FALSE(IsNonReservedKeyword(type));

    // WITH, UNION, INTERSECT and EXCEPT are reserved: never a column, table or bare alias.
    for (const std::string sql : {"SELECT with FROM t", "SELECT union FROM t", "SELECT intersect FROM t", "SELECT except FROM t", "SELECT a FROM with",
                                  "SELECT a FROM union", "SELECT a FROM t intersect", "SELECT a FROM t except", "SELECT a union FROM t",
                                  "SELECT a FROM t JOIN u with ON t.a = u.a"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }

    // RECURSIVE, MATERIALIZED and VALUES still work as names, as in Postgres.
    EXPECT_EQ(Text("SELECT recursive, Materialized, values FROM values"), "SELECT recursive@?, Materialized@?, values@? FROM values");
    EXPECT_EQ(Text("SELECT a recursive, b AS materialized, c values FROM t recursive"),
              "SELECT a@? AS recursive, b@? AS materialized, c@? AS values FROM t recursive");
    EXPECT_EQ(Text("SELECT (values) FROM t WHERE values IN (values, 1)"),
              "SELECT values@? FROM t WHERE ((values@? = values@?) OR (values@? = INTEGER:1))");

    // After a dot any word is a column.
    // After AS a reserved word comes out upper case, as AS from always did.
    EXPECT_EQ(Text("SELECT t.union, t.With, a AS except FROM t"), "SELECT t.union@?, t.With@?, a@? AS EXCEPT FROM t");
}

TEST(QueryParserTest, ParseRefusesASubqueryInAnExpression) {
    // ParseQuery() reads them; Parse() refuses them at the subquery's opening bracket.
    const std::pair<std::string, int> cases[] = {
        {"SELECT (SELECT 1)", 8},
        {"SELECT a FROM t WHERE a IN (SELECT a FROM u)", 28},
        {"SELECT a FROM t WHERE a IN ((SELECT a FROM u))", 29},
        {"SELECT a FROM t WHERE a NOT IN (VALUES (1))", 32},
        {"SELECT (VALUES (1))", 8},
        {"SELECT (WITH c AS (SELECT 1) SELECT * FROM c)", 8},
        {"SELECT a FROM t WHERE a = (SELECT max(a) FROM t)", 27},
        {"SELECT a FROM t WHERE ((SELECT 1)) = 1", 24},
        {"SELECT a + (SELECT 1 UNION SELECT 2) FROM t", 12},
        {"SELECT CASE WHEN (SELECT 1) = 1 THEN 1 END", 18},
        {"VALUES ((SELECT 1))", 9},
        {"SELECT * FROM (SELECT (SELECT 1)) x", 23},
    };
    for (const auto& [sql, column] : cases) {
        EXPECT_EQ(QueryError(sql), "no error") << sql;
        EXPECT_EQ(ParseError(sql), SubqueryError(column)) << sql;
    }

    // Paging is refused while it parses, so both refuse it with its own text.
    const std::pair<std::string, std::string> paging[] = {
        {"SELECT a FROM t LIMIT (SELECT 1)", "column 23: a subquery in LIMIT isn't supported yet"},
        {"SELECT a FROM t OFFSET (SELECT 1)", "column 24: a subquery in OFFSET isn't supported yet"},
        {"SELECT a FROM t FETCH FIRST (SELECT 1) ROWS ONLY", "column 29: a subquery in FETCH isn't supported yet"},
    };
    for (const auto& [sql, error] : paging) {
        EXPECT_EQ(QueryError(sql), "0A000 Parse error at line 1, " + error) << sql;
        EXPECT_EQ(ParseError(sql), "0A000 Parse error at line 1, " + error) << sql;
    }

    // Brackets around an expression, an IN list and a bracketed whole query still parse.
    EXPECT_EQ(Text("SELECT (a), (1 + 2) FROM t WHERE a IN (1, (2))"),
              "SELECT a@?, (INTEGER:1 + INTEGER:2) FROM t WHERE ((a@? = INTEGER:1) OR (a@? = INTEGER:2))");
}

TEST(QueryParserTest, ParseRefusesWhatOneSelectCantHold) {
    // Parse() returns one SELECT; a query it can't hold is refused once it parses.
    const std::pair<std::string, std::string> cases[] = {
        {"WITH c AS (SELECT 1) SELECT * FROM c", "0A000 WITH isn't supported yet"},
        {"SELECT 1 UNION SELECT 2", "0A000 UNION isn't supported yet"},
        {"SELECT 1 INTERSECT ALL SELECT 2", "0A000 INTERSECT isn't supported yet"},
        {"SELECT 1 EXCEPT SELECT 2 ORDER BY 1", "0A000 EXCEPT isn't supported yet"},
        {"SELECT 1 EXCEPT SELECT 2 UNION SELECT 3", "0A000 UNION isn't supported yet"},
        {"SELECT 1 UNION SELECT 2 INTERSECT SELECT 3", "0A000 UNION isn't supported yet"},
        {"VALUES (1)", "0A000 VALUES isn't supported yet"},
        {"(VALUES (1)) ORDER BY 1", "0A000 VALUES isn't supported yet"},
        {"WITH c AS (SELECT 1) SELECT 1 UNION SELECT 2", "0A000 WITH isn't supported yet"},
        {"WITH c AS (SELECT 1) VALUES (1)", "0A000 WITH isn't supported yet"},
    };
    for (const auto& [sql, error] : cases) {
        EXPECT_EQ(QueryError(sql), "no error") << sql;
        EXPECT_EQ(ParseError(sql), error) << sql;
    }

    // A syntax error anywhere comes first.
    for (const std::string sql : {"WITH c AS (SELECT 1) SELECT 1 WHERE", "SELECT 1 UNION SELECT 2 LIMIT", "VALUES (1) ORDER BY"}) {
        EXPECT_EQ(ParseError(sql).substr(0, 5), "42601") << sql;
    }

    // Subqueries and VALUES lists in FROM stay in the one SELECT; the reference's planner refuses them.
    auto stmt = Parser("SELECT * FROM (SELECT 1) x, (VALUES (1)) v JOIN (SELECT 2) y ON true").Parse();
    ASSERT_EQ(stmt->from_clause.size(), 2u);
    EXPECT_EQ(stmt->from_clause[0].kind, TableRefKind::DERIVED);
    EXPECT_EQ(stmt->from_clause[1].kind, TableRefKind::VALUES);
    EXPECT_EQ(stmt->joins[0].right_table.kind, TableRefKind::DERIVED);
}

// Parse() refuses what the frozen reference planner can't plan, each with 0A000 and
// its exact text; that planner refuses the rest.
TEST(QueryParserTest, ParseRefusesShapesTheReferenceCannotPlan) {
    const std::pair<std::string, std::string> cases[] = {
        {"WITH c AS (SELECT a FROM t) SELECT a FROM c", "0A000 WITH isn't supported yet"},
        {"SELECT a FROM t UNION SELECT a FROM u", "0A000 UNION isn't supported yet"},
        {"SELECT a FROM t INTERSECT SELECT a FROM u", "0A000 INTERSECT isn't supported yet"},
        {"SELECT a FROM t EXCEPT SELECT a FROM u", "0A000 EXCEPT isn't supported yet"},
        {"VALUES (1), (2)", "0A000 VALUES isn't supported yet"},
        {"SELECT a FROM t WHERE a IN (SELECT a FROM u)", SubqueryError(28)},
        {"SELECT (SELECT 1) FROM t", SubqueryError(8)},
        {"SELECT a FROM t WHERE EXISTS (SELECT 1 FROM u)", SubqueryError(30)},
        {"SELECT a FROM t WHERE NOT EXISTS (SELECT 1 FROM u)", SubqueryError(34)},
        {"SELECT a FROM t WHERE a = ANY (SELECT a FROM u)", SubqueryError(31)},
        {"SELECT a FROM t WHERE a <> ALL (SELECT a FROM u)", SubqueryError(32)},
        {"SELECT a FROM t WHERE a > SOME (SELECT a FROM u)", SubqueryError(32)},
        {"SELECT * FROM t RIGHT JOIN u ON t.a = u.a", "0A000 Parse error at line 1, column 17: RIGHT JOIN isn't supported yet"},
        {"SELECT * FROM t RIGHT OUTER JOIN u ON t.a = u.a", "0A000 Parse error at line 1, column 17: RIGHT JOIN isn't supported yet"},
        {"SELECT * FROM t FULL JOIN u ON t.a = u.a", "0A000 Parse error at line 1, column 17: FULL JOIN isn't supported yet"},
        {"SELECT * FROM t FULL OUTER JOIN u ON t.a = u.a", "0A000 Parse error at line 1, column 17: FULL JOIN isn't supported yet"},
        {"SELECT * FROM t CROSS JOIN u", "0A000 Parse error at line 1, column 17: CROSS JOIN isn't supported yet"},
        {"SELECT * FROM t JOIN u USING (a)", "0A000 Parse error at line 1, column 17: USING isn't supported yet"},
        {"SELECT * FROM t NATURAL JOIN u", "0A000 Parse error at line 1, column 17: NATURAL JOIN isn't supported yet"},
        {"SELECT a, rank() OVER (ORDER BY a) FROM t", "0A000 Parse error at line 1, column 11: window functions aren't supported yet"},
        {"SELECT count(*) OVER () FROM t", "0A000 Parse error at line 1, column 8: window functions aren't supported yet"},
        {"SELECT a FROM t WINDOW w AS (ORDER BY a)", "0A000 Parse error at line 1, column 17: window functions aren't supported yet"},
    };
    for (const auto& [sql, error] : cases) EXPECT_EQ(ParseError(sql), error) << sql;
}

// -----------------------------------------------------------------------
// The database's planner
// -----------------------------------------------------------------------

class QueryShapesDatabaseTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_query_parser_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        ASSERT_NE(db_->GetCatalog()->CreateTable("t", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER)})), nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // ExecuteSQL on one thread.
    std::string Run(const std::string& sql) const {
        QueryOptions options;
        options.threads = 1;
        return ErrorOf([&] { (void)db_->ExecuteSQL(sql, options); });
    }

    std::string Explain(const std::string& sql) const {
        return ErrorOf([&] { (void)db_->ExplainJoinOrder(sql); });
    }

    // The plan the database's planner makes from Parse().
    std::string PlanText(const std::string& sql) const {
        return test::DumpPlan(*db_->MakePlanner(QueryOptions{}).Plan(std::move(*Parser(sql).Parse())));
    }
};

TEST_F(QueryShapesDatabaseTest, TheDatabaseRefusesShapesItCantPlanYet) {
    // The parser's own errors.
    const std::pair<std::string, std::string> cases[] = {
        {"WITH RECURSIVE r AS (SELECT 1) SELECT * FROM r", "0A000 Parse error at line 1, column 1: WITH RECURSIVE isn't supported yet"},
        {"(SELECT a FROM t ORDER BY a) ORDER BY a", "42601 Parse error at line 1, column 30: multiple ORDER BY clauses not allowed"},
    };
    for (const auto& [sql, error] : cases) {
        EXPECT_EQ(Run(sql), error) << sql;
        EXPECT_EQ(Explain(sql), error) << sql;
    }

    // A subquery parses; the planner refuses a correlated VALUES list once names resolve.
    const std::string subquery = "SELECT a FROM t x WHERE a IN (VALUES (x.a))";
    EXPECT_EQ(Run(subquery), "0A000 a subquery in an expression isn't supported yet");
    EXPECT_EQ(Explain(subquery), "0A000 a subquery in an expression isn't supported yet");
}

TEST_F(QueryShapesDatabaseTest, TheDatabasePlansSetOperations) {
    const std::string unloaded = "55000 table 't' was created but never loaded";
    struct Case {
        std::string sql;
        std::string run;      // ExecuteSQL's outcome
        std::string explain;  // ExplainJoinOrder's
    };
    const Case cases[] = {
        {"SELECT a FROM t UNION SELECT b FROM t", unloaded, "no error"},
        {"SELECT a FROM t INTERSECT SELECT b FROM t", unloaded, "no error"},
        {"SELECT a FROM t EXCEPT ALL SELECT b FROM t", unloaded, "no error"},
        {"SELECT 1 UNION ALL SELECT 2 ORDER BY 1", "no error", "no error"},
        {"SELECT * FROM t, (SELECT a FROM t UNION SELECT b FROM t) x", unloaded, "no error"},
        {"SELECT * FROM (SELECT 1 EXCEPT SELECT 2) x JOIN t ON true", unloaded, "no error"},
    };
    for (const Case& c : cases) {
        EXPECT_EQ(Run(c.sql), c.run) << c.sql;
        EXPECT_EQ(Explain(c.sql), c.explain) << c.sql;
    }
}

TEST_F(QueryShapesDatabaseTest, TheDatabasePlansSubqueriesAndValuesInFrom) {
    const std::string unloaded = "55000 table 't' was created but never loaded";
    struct Case {
        std::string sql;
        std::string run;      // ExecuteSQL's outcome
        std::string explain;  // ExplainJoinOrder's
    };
    const Case cases[] = {
        {"VALUES (1, 2)", "no error", "no error"},
        {"SELECT * FROM (SELECT 1)", "no error", "no error"},
        {"SELECT * FROM (VALUES (1)) v (k)", "no error", "no error"},
        {"SELECT * FROM (SELECT a FROM t) x", unloaded, "no error"},
        {"SELECT * FROM t JOIN (SELECT a FROM t) x ON t.a = x.a", unloaded, "no error"},
        {"SELECT * FROM t LEFT JOIN (VALUES (1)) v (k) ON t.a = v.k", unloaded, "no error"},
        {"SELECT * FROM (VALUES (1)) v, (SELECT 1) x", "no error", "no error"},
        {"SELECT * FROM t JOIN (SELECT 1) x ON true JOIN (VALUES (1)) v ON true", unloaded, "no error"},
        // The database reaches FROM items in order, as Postgres does.
        {"SELECT * FROM nope, (SELECT 1) x", "42P01 Table not found: nope", "42P01 Table not found: nope"},
        {"SELECT * FROM (SELECT 1) x JOIN nope ON true", "42P01 Table not found: nope", "42P01 Table not found: nope"},
        {"SELECT zz FROM t, (VALUES (1)) v", "42703 column \"zz\" does not exist", "42703 column \"zz\" does not exist"},
    };
    for (const Case& c : cases) {
        EXPECT_EQ(Run(c.sql), c.run) << c.sql;
        EXPECT_EQ(Explain(c.sql), c.explain) << c.sql;
    }
}

TEST_F(QueryShapesDatabaseTest, TheDatabasePlansWith) {
    const std::string unloaded = "55000 table 't' was created but never loaded";
    struct Case {
        std::string sql;
        std::string run;      // ExecuteSQL's outcome
        std::string explain;  // ExplainJoinOrder's
    };
    const Case cases[] = {
        {"WITH c AS (SELECT a FROM t) SELECT a FROM c", unloaded, "no error"},
        {"WITH c AS (SELECT 1 AS a) SELECT a FROM c", "no error", "no error"},
        // Unused, it never reads t.
        {"WITH c AS (SELECT a FROM t) SELECT 1", "no error", "no error"},
        {"SELECT * FROM (WITH c AS (SELECT a FROM t) SELECT a FROM c) x", unloaded, "no error"},
        // A set operation inside a WITH query plans too.
        {"WITH c AS (SELECT a FROM t UNION SELECT b FROM t) SELECT * FROM c", unloaded, "no error"},
    };
    for (const Case& c : cases) {
        EXPECT_EQ(Run(c.sql), c.run) << c.sql;
        EXPECT_EQ(Explain(c.sql), c.explain) << c.sql;
    }
}

TEST_F(QueryShapesDatabaseTest, OneBracketedSelectPlansAsItDidUnbracketed) {
    const std::pair<std::string, std::string> pairs[] = {
        {"SELECT a FROM t WHERE a > 1 ORDER BY b DESC LIMIT 2 OFFSET 1", "((SELECT a FROM t WHERE a > 1) ORDER BY b DESC) LIMIT 2 OFFSET 1"},
        {"SELECT a, count(*) FROM t GROUP BY a ORDER BY 2", "(SELECT a, count(*) FROM t GROUP BY a) ORDER BY 2"},
        {"SELECT 1 AS x", "(SELECT 1 AS x)"},
    };
    for (const auto& [plain, bracketed] : pairs) {
        EXPECT_EQ(PlanText(bracketed), PlanText(plain)) << bracketed;
        EXPECT_EQ(Explain(bracketed), "no error") << bracketed;
    }

    QueryOptions options;
    options.threads = 1;
    const auto result = db_->ExecuteSQL("((SELECT 2 AS x) ORDER BY x) LIMIT 1", options);
    ASSERT_EQ(result.tuples.size(), 1u);
    EXPECT_EQ(result.schema.GetColumn(0).name, "x");
    EXPECT_EQ(result.tuples[0].GetValue(result.schema, 0).integer_, 2);
}

}  // namespace shilmandb
