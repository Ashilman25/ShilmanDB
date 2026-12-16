#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parse_exception.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"

#include <unistd.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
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

std::string At(int column, const std::string& message) {
    return "Parse error at line 1, column " + std::to_string(column) + ": " + message;
}

// The one SELECT a query parses to.
std::unique_ptr<SelectStatement> SelectOf(const std::string& sql) {
    auto query = Parser(sql).ParseQuery();
    EXPECT_EQ(query->body->kind, QueryBody::Kind::SELECT) << sql;
    return std::move(query->body->select);
}

// The WHERE clause of a one-SELECT query, as the plan dump prints it.
std::string WhereText(const std::string& sql) {
    return test::ExprText(SelectOf(sql)->where_clause.get());
}

// The expression as a subquery; fails the test when it isn't one.
const SubqueryExpr& AsSubquery(const Expression* expr) {
    static const SubqueryExpr none;
    EXPECT_NE(expr, nullptr);
    if (expr == nullptr || expr->type != ExprType::SUBQUERY) {
        ADD_FAILURE() << "not a subquery: " << test::ExprText(expr);
        return none;
    }
    return static_cast<const SubqueryExpr&>(*expr);
}

// The SELECT a subquery holds.
const SelectStatement& InnerSelect(const SubqueryExpr& sub) {
    static const SelectStatement none;
    if (!sub.query || !sub.query->body || sub.query->body->kind != QueryBody::Kind::SELECT) {
        ADD_FAILURE() << "the subquery holds no SELECT";
        return none;
    }
    return *sub.query->body->select;
}

const std::string kOldText = "a subquery in an expression isn't supported yet";

}  // namespace

// -----------------------------------------------------------------------
// The grammar
// -----------------------------------------------------------------------

TEST(SubqueryParserTest, ScalarInSelectList) {
    auto stmt = SelectOf("SELECT (SELECT max(b) FROM u) AS m, a FROM t");
    ASSERT_EQ(stmt->select_list.size(), 2u);
    const SubqueryExpr& sub = AsSubquery(stmt->select_list[0].expr.get());
    EXPECT_EQ(sub.kind, SubqueryExpr::Kind::SCALAR);
    EXPECT_EQ(sub.lhs, nullptr);
    EXPECT_EQ(sub.line, 1);
    EXPECT_EQ(sub.column, 8);
    EXPECT_EQ(stmt->select_list[0].alias, "m");
    const SelectStatement& inner = InnerSelect(sub);
    ASSERT_EQ(inner.select_list.size(), 1u);
    EXPECT_EQ(test::ExprText(inner.select_list[0].expr.get()), "MAX(b@?)");
    ASSERT_EQ(inner.from_clause.size(), 1u);
    EXPECT_EQ(inner.from_clause[0].table_name, "u");

    // A scalar subquery is an operand like any other.
    EXPECT_EQ(test::ExprText(SelectOf("SELECT a + (SELECT 1) * 2 FROM t")->select_list[0].expr.get()), "(a@? + (SUBQUERY * INTEGER:2))");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a = (SELECT max(b) FROM u)"), "(a@? = SUBQUERY)");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE (SELECT 1) < a"), "(SUBQUERY < a@?)");

    // Extra brackets around it, or a whole set operation, ORDER BY and paging inside.
    EXPECT_EQ(AsSubquery(SelectOf("SELECT ((SELECT 1))")->select_list[0].expr.get()).column, 9);
    auto set_stmt = SelectOf("SELECT ((SELECT 1) UNION (SELECT 2) LIMIT 1)");
    const SubqueryExpr& set = AsSubquery(set_stmt->select_list[0].expr.get());
    EXPECT_EQ(set.column, 8);
    ASSERT_TRUE(set.query);
    EXPECT_EQ(set.query->body->kind, QueryBody::Kind::SET_OP);
    EXPECT_NE(set.query->limit, nullptr);
    EXPECT_EQ(AsSubquery(SelectOf("SELECT (SELECT 1 UNION SELECT 2)")->select_list[0].expr.get()).query->body->kind, QueryBody::Kind::SET_OP);
    EXPECT_EQ(AsSubquery(SelectOf("SELECT (VALUES (1))")->select_list[0].expr.get()).query->body->kind, QueryBody::Kind::VALUES);
    EXPECT_EQ(AsSubquery(SelectOf("SELECT (WITH c AS (SELECT 1) SELECT * FROM c)")->select_list[0].expr.get()).query->with.size(), 1u);

    // A bracketed group that only starts with a subquery is an expression.
    EXPECT_EQ(test::ExprText(SelectOf("SELECT ((SELECT 1) + 1)")->select_list[0].expr.get()), "(SUBQUERY + INTEGER:1)");
    EXPECT_EQ(test::ExprText(SelectOf("SELECT (((SELECT 1)) + 1)")->select_list[0].expr.get()), "(SUBQUERY + INTEGER:1)");
}

TEST(SubqueryParserTest, ExistsAndNotExists) {
    auto stmt = SelectOf("SELECT a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.b = t.a)");
    const SubqueryExpr& sub = AsSubquery(stmt->where_clause.get());
    EXPECT_EQ(sub.kind, SubqueryExpr::Kind::EXISTS);
    EXPECT_EQ(sub.lhs, nullptr);
    EXPECT_EQ(sub.column, 30);  // the bracket, not the keyword
    EXPECT_EQ(test::ExprText(InnerSelect(sub).where_clause.get()), "(u.b@? = t.a@?)");

    EXPECT_EQ(WhereText("SELECT a FROM t WHERE NOT EXISTS (SELECT 1 FROM u)"), "NOT(EXISTS SUBQUERY)");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a = 1 AND NOT EXISTS (SELECT 1 FROM u) OR EXISTS (SELECT 2)"),
              "(((a@? = INTEGER:1) AND NOT(EXISTS SUBQUERY)) OR EXISTS SUBQUERY)");
    EXPECT_EQ(test::ExprText(SelectOf("SELECT exists (SELECT 1) AS e")->select_list[0].expr.get()), "EXISTS SUBQUERY");
    EXPECT_EQ(test::ExprText(SelectOf("SELECT EXISTS ((SELECT 1))")->select_list[0].expr.get()), "EXISTS SUBQUERY");
    EXPECT_EQ(test::ExprText(SelectOf("SELECT EXISTS (SELECT 1) = (1 = 1)")->select_list[0].expr.get()), "(EXISTS SUBQUERY = (INTEGER:1 = INTEGER:1))");

    // EXISTS takes only a query, as in Postgres.
    EXPECT_EQ(QueryError("SELECT EXISTS (1)"), "42601 " + At(16, "syntax error at or near \"1\""));
}

TEST(SubqueryParserTest, InAndNotInSubquery) {
    auto stmt = SelectOf("SELECT a FROM t WHERE a + 1 IN (SELECT b FROM u)");
    const SubqueryExpr& sub = AsSubquery(stmt->where_clause.get());
    EXPECT_EQ(sub.kind, SubqueryExpr::Kind::IN);
    EXPECT_EQ(sub.op, BinaryOp::Op::EQ);
    EXPECT_EQ(test::ExprText(sub.lhs.get()), "(a@? + INTEGER:1)");
    EXPECT_EQ(sub.column, 32);
    EXPECT_EQ(InnerSelect(sub).from_clause[0].table_name, "u");

    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a NOT IN (SELECT b FROM u)"), "NOT((a@? IN SUBQUERY))");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a IN (VALUES (1), (2))"), "(a@? IN SUBQUERY)");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a IN (SELECT 1 UNION SELECT 2)"), "(a@? IN SUBQUERY)");

    // A bracketed query is still the IN's query, as in Postgres.
    auto doubled_stmt = SelectOf("SELECT a FROM t WHERE a IN ((SELECT b FROM u))");
    const SubqueryExpr& doubled = AsSubquery(doubled_stmt->where_clause.get());
    EXPECT_EQ(doubled.kind, SubqueryExpr::Kind::IN);
    EXPECT_EQ(doubled.column, 29);
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a IN ((SELECT 1) UNION (SELECT 2))"), "(a@? IN SUBQUERY)");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a NOT IN (((SELECT 1)))"), "NOT((a@? IN SUBQUERY))");

    // Scalar subqueries inside an IN list stay values of the list.
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a IN ((SELECT 1), 2)"), "((a@? = SUBQUERY) OR (a@? = INTEGER:2))");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a IN ((SELECT 1) + 1)"), "(a@? = (SUBQUERY + INTEGER:1))");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a IN (1, 2)"), "((a@? = INTEGER:1) OR (a@? = INTEGER:2))");
}

TEST(SubqueryParserTest, AnySomeAllAfterEachComparison) {
    const std::pair<std::string, BinaryOp::Op> ops[] = {
        {"=", BinaryOp::Op::EQ}, {"<>", BinaryOp::Op::NEQ}, {"!=", BinaryOp::Op::NEQ}, {"<", BinaryOp::Op::LT},
        {">", BinaryOp::Op::GT}, {"<=", BinaryOp::Op::LTE}, {">=", BinaryOp::Op::GTE},
    };
    const std::pair<std::string, SubqueryExpr::Kind> quantifiers[] = {
        {"ANY", SubqueryExpr::Kind::ANY}, {"some", SubqueryExpr::Kind::ANY}, {"ALL", SubqueryExpr::Kind::ALL},
    };
    for (const auto& [op_text, op] : ops) {
        for (const auto& [word, kind] : quantifiers) {
            const std::string sql = "SELECT a FROM t WHERE a " + op_text + " " + word + " (SELECT b FROM u)";
            auto stmt = SelectOf(sql);
            const SubqueryExpr& sub = AsSubquery(stmt->where_clause.get());
            EXPECT_EQ(sub.kind, kind) << sql;
            EXPECT_EQ(sub.op, op) << sql;
            EXPECT_EQ(test::ExprText(sub.lhs.get()), "a@?") << sql;
            EXPECT_EQ(sub.column, static_cast<int>(27 + op_text.size() + word.size())) << sql;
        }
    }

    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a + 1 > ALL (SELECT b FROM u) AND b <= SOME (SELECT 1)"),
              "(((a@? + INTEGER:1) > ALL SUBQUERY) AND (b@? <= ANY SUBQUERY))");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE NOT a = ANY (SELECT b FROM u)"), "NOT((a@? = ANY SUBQUERY))");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE (SELECT 1) = ANY (SELECT b FROM u)"), "(SUBQUERY = ANY SUBQUERY)");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a = ANY ((SELECT 1 UNION ALL SELECT 2))"), "(a@? = ANY SUBQUERY)");
    EXPECT_EQ(WhereText("SELECT a FROM t WHERE a < ALL ((SELECT 1) UNION (SELECT 2))"), "(a@? < ALL SUBQUERY)");

    // Comparisons don't chain, with a quantifier or without.
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a = ANY (SELECT 1) = 1").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a = ANY").substr(0, 5), "42601");

    // ANY and ALL over an array, which I don't have.
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a = ANY (1)"), "0A000 " + At(27, "ANY over an array isn't supported yet"));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a = SOME ('{1}')"), "0A000 " + At(27, "ANY over an array isn't supported yet"));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a <> ALL ((SELECT 1) + 1)"), "0A000 " + At(28, "ALL over an array isn't supported yet"));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a = ANY (EXISTS (SELECT 1))"), "0A000 " + At(27, "ANY over an array isn't supported yet"));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE a = ANY ((b IN (SELECT 1)))"), "0A000 " + At(27, "ANY over an array isn't supported yet"));
}

TEST(SubqueryParserTest, NestedToAnyDepth) {
    auto stmt = SelectOf(
        "SELECT a FROM t WHERE a IN (SELECT b FROM u WHERE EXISTS (SELECT 1 FROM w WHERE w.c > ALL (SELECT (SELECT 1) FROM x)))");
    const SubqueryExpr& in = AsSubquery(stmt->where_clause.get());
    EXPECT_EQ(in.kind, SubqueryExpr::Kind::IN);
    const SubqueryExpr& exists = AsSubquery(InnerSelect(in).where_clause.get());
    EXPECT_EQ(exists.kind, SubqueryExpr::Kind::EXISTS);
    const SubqueryExpr& all = AsSubquery(InnerSelect(exists).where_clause.get());
    EXPECT_EQ(all.kind, SubqueryExpr::Kind::ALL);
    EXPECT_EQ(all.op, BinaryOp::Op::GT);
    const SubqueryExpr& scalar = AsSubquery(InnerSelect(all).select_list[0].expr.get());
    EXPECT_EQ(scalar.kind, SubqueryExpr::Kind::SCALAR);
    EXPECT_EQ(scalar.column, 99);

    // Every place a subquery may stand.
    auto places = SelectOf(
        "SELECT CASE WHEN EXISTS (SELECT 1) THEN (SELECT 2) ELSE 0 END, count(*) FROM t JOIN u ON u.b IN (SELECT 1) "
        "WHERE a > (SELECT 1) GROUP BY a HAVING count(*) > (SELECT 1) ORDER BY (SELECT 1), a");
    EXPECT_EQ(test::ExprText(places->select_list[0].expr.get()), "CASE WHEN EXISTS SUBQUERY THEN SUBQUERY ELSE INTEGER:0 END");
    EXPECT_EQ(test::ExprText(places->joins[0].on_condition.get()), "(u.b@? IN SUBQUERY)");
    EXPECT_EQ(test::ExprText(places->where_clause.get()), "(a@? > SUBQUERY)");
    EXPECT_EQ(test::ExprText(places->having.get()), "(COUNT(*) > SUBQUERY)");
    EXPECT_EQ(test::ExprText(places->order_by[0].expr.get()), "SUBQUERY");

    // Inside derived tables, WITH queries, VALUES lists and set operations' branches.
    for (const std::string sql : {"SELECT * FROM (SELECT a FROM t WHERE a IN (SELECT 1)) x", "WITH c AS (SELECT (SELECT 1)) SELECT * FROM c",
                                  "VALUES ((SELECT 1))", "SELECT 1 UNION SELECT a FROM t WHERE EXISTS (SELECT 1)",
                                  "SELECT * FROM t JOIN (SELECT b FROM u WHERE b > ALL (SELECT 1)) x ON true",
                                  "SELECT DISTINCT ON ((SELECT 1)) a FROM t"}) {
        EXPECT_EQ(QueryError(sql), "no error") << sql;
    }
}

TEST(SubqueryParserTest, ExistsStaysAColumnName) {
    auto stmt = SelectOf("SELECT exists FROM e");
    ASSERT_EQ(stmt->select_list.size(), 1u);
    ASSERT_EQ(stmt->select_list[0].expr->type, ExprType::COLUMN_REF);
    EXPECT_EQ(static_cast<const ColumnRef&>(*stmt->select_list[0].expr).column_name, "exists");

    // As a column, a qualified column, an alias, a table and a table's alias, as in Postgres.
    auto names = SelectOf("SELECT e.exists, exists + 1 AS exists, 1 exists FROM exists e, t exists WHERE exists > 0 ORDER BY exists");
    EXPECT_EQ(test::ExprText(names->select_list[0].expr.get()), "e.exists@?");
    EXPECT_EQ(test::ExprText(names->select_list[1].expr.get()), "(exists@? + INTEGER:1)");
    EXPECT_EQ(names->select_list[1].alias, "exists");
    EXPECT_EQ(names->select_list[2].alias, "exists");
    EXPECT_EQ(names->from_clause[0].table_name, "exists");
    EXPECT_EQ(names->from_clause[1].alias, "exists");
    EXPECT_EQ(test::ExprText(names->where_clause.get()), "(exists@? > INTEGER:0)");
    EXPECT_EQ(test::ExprText(names->order_by[0].expr.get()), "exists@?");

    // ANY and SOME are reserved, as in Postgres: no column or table takes them, an AS alias does.
    EXPECT_EQ(QueryError("SELECT any FROM e").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT a FROM some").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT 1 AS any, 2 AS some"), "no error");
}

TEST(SubqueryParserTest, CloneIsDeep) {
    auto stmt = SelectOf("SELECT a FROM t WHERE a < ALL (SELECT b FROM u WHERE b > 0 ORDER BY b LIMIT 2)");
    auto& original = static_cast<SubqueryExpr&>(*stmt->where_clause);
    static_cast<ColumnRef&>(*original.lhs).column_id = 7;

    auto copy = original.Clone();
    ASSERT_EQ(copy->type, ExprType::SUBQUERY);
    const auto& clone = static_cast<const SubqueryExpr&>(*copy);
    EXPECT_EQ(clone.kind, SubqueryExpr::Kind::ALL);
    EXPECT_EQ(clone.op, BinaryOp::Op::LT);
    EXPECT_EQ(clone.line, original.line);
    EXPECT_EQ(clone.column, original.column);
    ASSERT_NE(clone.lhs, nullptr);
    EXPECT_NE(clone.lhs.get(), original.lhs.get());
    EXPECT_EQ(static_cast<const ColumnRef&>(*clone.lhs).column_id, 7u);
    ASSERT_TRUE(clone.query);
    EXPECT_NE(clone.query.get(), original.query.get());

    // Changing the original leaves the copy as it was.
    SelectStatement& inner = *original.query->body->select;
    inner.where_clause.reset();
    inner.limit.reset();
    static_cast<ColumnRef&>(*original.lhs).column_name = "changed";
    const SelectStatement& copied = InnerSelect(clone);
    EXPECT_EQ(test::ExprText(copied.where_clause.get()), "(b@? > INTEGER:0)");
    EXPECT_EQ(test::ExprText(copied.limit.get()), "INTEGER:2");
    EXPECT_EQ(test::ExprText(clone.lhs.get()), "a@?");

    // A subquery inside a whole statement's copy is copied too.
    auto outer = SelectOf("SELECT (SELECT 1) FROM t WHERE EXISTS (SELECT 2)");
    auto outer_copy = outer->Clone();
    EXPECT_NE(outer_copy->where_clause.get(), outer->where_clause.get());
    EXPECT_NE(static_cast<const SubqueryExpr&>(*outer_copy->where_clause).query.get(),
              static_cast<const SubqueryExpr&>(*outer->where_clause).query.get());
    EXPECT_EQ(test::ExprText(outer_copy->select_list[0].expr.get()), "SUBQUERY");
}

// -----------------------------------------------------------------------
// What the parser refuses
// -----------------------------------------------------------------------

TEST(SubqueryParserTest, ARowConstructorIsRefused) {
    const std::string refused = "a row constructor isn't supported yet";
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE (a, b) IN (SELECT 1, 2)"), "0A000 " + At(23, refused));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE (a, b) NOT IN (SELECT 1, 2)"), "0A000 " + At(23, refused));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE (a, b) = ANY (SELECT 1, 2)"), "0A000 " + At(23, refused));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE (a, (b)) <> ALL (SELECT 1, 2)"), "0A000 " + At(23, refused));
    EXPECT_EQ(QueryError("SELECT (1, 2) = (1, 2)"), "0A000 " + At(8, refused));
    EXPECT_EQ(ParseError("SELECT a FROM t WHERE (a, b) IN (SELECT 1, 2)"), "0A000 " + At(23, refused));
}

TEST(SubqueryParserTest, ASubqueryInPagingIsRefused) {
    const std::pair<std::string, std::string> cases[] = {
        {"SELECT a FROM t LIMIT (SELECT 1)", At(23, "a subquery in LIMIT isn't supported yet")},
        {"SELECT a FROM t LIMIT 1 + (SELECT 1)", At(27, "a subquery in LIMIT isn't supported yet")},
        {"SELECT a FROM t OFFSET (SELECT 1)", At(24, "a subquery in OFFSET isn't supported yet")},
        {"SELECT a FROM t OFFSET CASE WHEN EXISTS (SELECT 1) THEN 1 END", At(41, "a subquery in OFFSET isn't supported yet")},
        {"SELECT a FROM t FETCH FIRST (SELECT 1) ROWS ONLY", At(29, "a subquery in FETCH isn't supported yet")},
        {"(SELECT a FROM t) LIMIT (SELECT 1)", At(25, "a subquery in LIMIT isn't supported yet")},
        {"SELECT a FROM t WHERE a IN (SELECT b FROM u LIMIT (SELECT 1))", At(51, "a subquery in LIMIT isn't supported yet")},
    };
    for (const auto& [sql, error] : cases) {
        EXPECT_EQ(QueryError(sql), "0A000 " + error) << sql;
        EXPECT_EQ(ParseError(sql), "0A000 " + error) << sql;
    }
    // A subquery in WHERE after paging inside a subquery is fine.
    EXPECT_EQ(QueryError("SELECT (SELECT b FROM u LIMIT 1) FROM t WHERE a IN (SELECT 1) LIMIT 2"), "no error");
}

TEST(SubqueryParserTest, ASubqueryInGroupByIsRefused) {
    const std::string refused = "a subquery in GROUP BY isn't supported yet";
    EXPECT_EQ(QueryError("SELECT count(*) FROM t GROUP BY (SELECT 1)"), "0A000 " + At(33, refused));
    EXPECT_EQ(QueryError("SELECT count(*) FROM t GROUP BY a, a + (SELECT 1)"), "0A000 " + At(40, refused));
    EXPECT_EQ(QueryError("SELECT count(*) FROM t GROUP BY a IN (SELECT 1)"), "0A000 " + At(38, refused));
    EXPECT_EQ(ParseError("SELECT count(*) FROM t GROUP BY (SELECT 1)"), "0A000 " + At(33, refused));
    // HAVING and ORDER BY after GROUP BY take them.
    EXPECT_EQ(QueryError("SELECT a FROM t GROUP BY a HAVING a > (SELECT 1) ORDER BY (SELECT 1)"), "no error");
}

TEST(SubqueryParserTest, ASubqueryInAnOuterJoinsOnIsRefused) {
    const std::string refused = "a subquery in an outer join's ON isn't supported yet";
    const std::pair<std::string, int> cases[] = {
        {"SELECT * FROM t LEFT JOIN u ON t.a = u.b AND EXISTS (SELECT 1)", 53},
        {"SELECT * FROM t LEFT OUTER JOIN u ON t.a IN (SELECT 1)", 45},
        {"SELECT * FROM t RIGHT JOIN u ON t.a = (SELECT 1)", 39},
        {"SELECT * FROM t FULL JOIN u ON t.a = u.b AND CASE WHEN u.b > ALL (SELECT 1) THEN true END", 66},
        {"SELECT * FROM t JOIN u ON t.a = u.b LEFT JOIN w ON w.c IN (SELECT 1)", 59},
    };
    for (const auto& [sql, column] : cases) {
        EXPECT_EQ(QueryError(sql), "0A000 " + At(column, refused)) << sql;
        EXPECT_EQ(ParseError(sql), "0A000 " + At(column, refused)) << sql;
    }

    // An inner join's ON takes them, and so does a subquery on an outer join's right side.
    for (const std::string sql : {"SELECT * FROM t JOIN u ON t.a IN (SELECT 1)", "SELECT * FROM t INNER JOIN u ON EXISTS (SELECT 1)",
                                  "SELECT * FROM t LEFT JOIN (SELECT b FROM u WHERE b IN (SELECT 1)) x ON t.a = x.b",
                                  "SELECT * FROM t LEFT JOIN u ON t.a = u.b WHERE EXISTS (SELECT 1)"}) {
        EXPECT_EQ(QueryError(sql), "no error") << sql;
    }
}

TEST(SubqueryParserTest, LikeAnyIsRefused) {
    const std::string refused = "LIKE ANY isn't supported yet";
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE s LIKE ANY (SELECT 'x')"), "0A000 " + At(30, refused));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE s LIKE SOME (SELECT 'x')"), "0A000 " + At(30, refused));
    EXPECT_EQ(QueryError("SELECT a FROM t WHERE s NOT LIKE ALL (SELECT 'x')"), "0A000 " + At(34, refused));
    EXPECT_EQ(ParseError("SELECT a FROM t WHERE s LIKE ANY (SELECT 'x')"), "0A000 " + At(30, refused));
}

TEST(SubqueryParserTest, ParseRefusesEverySubqueryAtTheFirstBracket) {
    // ParseQuery() reads them; Parse(), the frozen reference's entry, refuses the first written.
    const std::pair<std::string, int> cases[] = {
        {"SELECT (SELECT 1)", 8},
        {"SELECT (SELECT (SELECT 1))", 8},
        {"SELECT a FROM t WHERE b = 1 AND a IN (SELECT a FROM u) AND EXISTS (SELECT 1)", 38},
        {"SELECT a FROM t WHERE EXISTS (SELECT 1)", 30},
        {"SELECT a FROM t WHERE a = ANY (SELECT 1)", 31},
        {"SELECT a FROM t WHERE a IN ((SELECT a FROM u))", 29},
        {"SELECT a FROM t WHERE a IN ((SELECT 1) UNION (SELECT 2))", 28},
        {"SELECT * FROM (SELECT (SELECT 1)) x", 23},
        {"WITH c AS (SELECT (SELECT 1)) SELECT * FROM c", 19},
        {"SELECT (SELECT 1) UNION SELECT 2", 8},
        {"SELECT * FROM t RIGHT JOIN u ON t.a = u.a WHERE EXISTS (SELECT 1)", 56},
    };
    for (const auto& [sql, column] : cases) {
        EXPECT_EQ(QueryError(sql), "no error") << sql;
        EXPECT_EQ(ParseError(sql), "0A000 " + At(column, kOldText)) << sql;
    }

    // A syntax error later in the statement comes first.
    EXPECT_EQ(ParseError("SELECT (SELECT 1) FROM").substr(0, 5), "42601");
}

// -----------------------------------------------------------------------
// The database
// -----------------------------------------------------------------------

class SubqueryDatabaseTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_subquery_parser_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        ASSERT_NE(db_->GetCatalog()->CreateTable("t", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER)})), nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    std::string Run(const std::string& sql) const {
        QueryOptions options;
        options.threads = 1;
        return ErrorOf([&] { (void)db_->ExecuteSQL(sql, options); });
    }

    std::string Explain(const std::string& sql) const {
        return ErrorOf([&] { (void)db_->ExplainJoinOrder(sql); });
    }
};

TEST_F(SubqueryDatabaseTest, SubqueriesPlanAVALUESListWaits) {
    // An uncorrelated subquery plans: the query then fails only on reading t, which holds nothing.
    const std::string unloaded = "55000 table 't' was created but never loaded";
    struct Case {
        std::string sql;
        std::string run;
    };
    const Case planned[] = {
        {"SELECT (SELECT 1)", "no error"},
        {"SELECT a FROM t WHERE a IN (SELECT b FROM t)", unloaded},
        {"SELECT a FROM t WHERE NOT EXISTS (SELECT 1)", unloaded},
        {"SELECT a FROM t WHERE a > ALL (SELECT b FROM t)", unloaded},
        {"SELECT CASE WHEN a = (SELECT 1) THEN 1 END FROM t", unloaded},
        {"SELECT a FROM t GROUP BY a HAVING count(*) > (SELECT 1)", unloaded},
        {"SELECT a FROM t ORDER BY (SELECT 1)", unloaded},
        {"SELECT * FROM t x JOIN t y ON x.a IN (SELECT 1)", unloaded},
        {"SELECT * FROM (SELECT a FROM t WHERE EXISTS (SELECT 1)) x", unloaded},
        {"SELECT 1 UNION SELECT (SELECT 2)", "no error"},
        {"WITH c AS (SELECT (SELECT 1)) SELECT * FROM c", "no error"},
        {"SELECT DISTINCT ON ((SELECT 1)) a FROM t", unloaded},
    };
    for (const Case& c : planned) {
        EXPECT_EQ(Run(c.sql), c.run) << c.sql;
        EXPECT_EQ(Explain(c.sql), "no error") << c.sql;
    }

    // So does one correlated by an equality, and one correlated any other way.
    for (const std::string sql : {"SELECT a FROM t x WHERE EXISTS (SELECT 1 FROM t WHERE t.b = x.a)", "SELECT a FROM t x WHERE EXISTS (SELECT 1 FROM t WHERE t.b > x.a)",
                                  "SELECT (SELECT x.a) FROM t x"}) {
        EXPECT_EQ(Run(sql), unloaded) << sql;
        EXPECT_EQ(Explain(sql), "no error") << sql;
    }

    // A VALUES row's subquery, a correlated VALUES list and a GROUP BY output's wait.
    const std::string refused = "0A000 " + kOldText;
    for (const std::string sql : {"VALUES ((SELECT 1))", "SELECT a FROM t x WHERE a IN (VALUES (x.a))"}) {
        EXPECT_EQ(Run(sql), refused) << sql;
        EXPECT_EQ(Explain(sql), refused) << sql;
    }
    EXPECT_EQ(Run("SELECT (SELECT 1) AS s, count(*) FROM t GROUP BY s"), "0A000 a subquery in GROUP BY isn't supported yet");

    // Names resolve first: a bad name outside the subquery is reported before it.
    EXPECT_EQ(Run("SELECT a FROM t WHERE nope IN (SELECT 1)"), "42703 column \"nope\" does not exist");
    EXPECT_EQ(Run("SELECT nope, (SELECT 1) FROM t"), "42703 column \"nope\" does not exist");
    EXPECT_EQ(Run("SELECT (SELECT 1) FROM nope"), "42P01 Table not found: nope");
}

}  // namespace shilmandb
