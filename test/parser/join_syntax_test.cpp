#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parse_exception.hpp"
#include "parser/parser.hpp"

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

// The one SELECT a query parses to.
std::unique_ptr<SelectStatement> SelectOf(const std::string& sql) {
    auto query = Parser(sql).ParseQuery();
    return std::move(query->body->select);
}

std::string At(int column, const std::string& message) {
    return "Parse error at line 1, column " + std::to_string(column) + ": " + message;
}

}  // namespace

// -----------------------------------------------------------------------
// The grammar
// -----------------------------------------------------------------------

TEST(JoinSyntaxTest, RightAndFullParse) {
    const std::pair<std::string, JoinType> cases[] = {
        {"RIGHT JOIN", JoinType::RIGHT},
        {"RIGHT OUTER JOIN", JoinType::RIGHT},
        {"right outer join", JoinType::RIGHT},
        {"FULL JOIN", JoinType::FULL},
        {"FULL OUTER JOIN", JoinType::FULL},
        {"Full Join", JoinType::FULL},
    };
    for (const auto& [join, type] : cases) {
        const std::string sql = "SELECT * FROM a x " + join + " b y ON x.k = y.k";
        auto stmt = SelectOf(sql);
        ASSERT_EQ(stmt->joins.size(), 1u) << join;
        EXPECT_EQ(stmt->joins[0].join_type, type) << join;
        EXPECT_EQ(stmt->joins[0].right_table.table_name, "b") << join;
        EXPECT_EQ(stmt->joins[0].right_table.alias, std::optional<std::string>("y")) << join;
        EXPECT_NE(stmt->joins[0].on_condition, nullptr) << join;
        EXPECT_FALSE(stmt->joins[0].natural) << join;
        EXPECT_TRUE(stmt->joins[0].using_columns.empty()) << join;
        // The join's first keyword, for refusals raised later.
        EXPECT_EQ(stmt->joins[0].line, 1) << join;
        EXPECT_EQ(stmt->joins[0].column, 19) << join;
    }
}

TEST(JoinSyntaxTest, UsingAndNaturalParse) {
    auto using_join = SelectOf("SELECT * FROM a LEFT JOIN b USING (k, two, x) WHERE k > 1");
    ASSERT_EQ(using_join->joins.size(), 1u);
    EXPECT_EQ(using_join->joins[0].join_type, JoinType::LEFT);
    EXPECT_EQ(using_join->joins[0].using_columns, (std::vector<std::string>{"k", "two", "x"}));
    EXPECT_EQ(using_join->joins[0].on_condition, nullptr);
    EXPECT_FALSE(using_join->joins[0].natural);
    EXPECT_NE(using_join->where_clause, nullptr);

    const std::pair<std::string, JoinType> cases[] = {
        {"NATURAL JOIN", JoinType::INNER},
        {"NATURAL INNER JOIN", JoinType::INNER},
        {"NATURAL LEFT OUTER JOIN", JoinType::LEFT},
        {"NATURAL RIGHT JOIN", JoinType::RIGHT},
        {"natural full join", JoinType::FULL},
    };
    for (const auto& [join, type] : cases) {
        auto stmt = SelectOf("SELECT * FROM a " + join + " b JOIN c ON c.k = b.k");
        ASSERT_EQ(stmt->joins.size(), 2u) << join;
        EXPECT_TRUE(stmt->joins[0].natural) << join;
        EXPECT_EQ(stmt->joins[0].join_type, type) << join;
        EXPECT_EQ(stmt->joins[0].on_condition, nullptr) << join;
        EXPECT_TRUE(stmt->joins[0].using_columns.empty()) << join;
        EXPECT_EQ(stmt->joins[0].column, 17) << join;
        EXPECT_FALSE(stmt->joins[1].natural) << join;
    }

    // A deep copy keeps every join field.
    auto copy = using_join->Clone();
    EXPECT_EQ(copy->joins[0].using_columns, using_join->joins[0].using_columns);
    EXPECT_EQ(copy->joins[0].column, using_join->joins[0].column);
    EXPECT_TRUE(SelectOf("SELECT * FROM a NATURAL JOIN b")->Clone()->joins[0].natural);
}

TEST(JoinSyntaxTest, CrossJoinParsesWithNoOn) {
    auto stmt = SelectOf("SELECT * FROM a cross join b x LEFT JOIN c ON c.k = x.k");
    ASSERT_EQ(stmt->joins.size(), 2u);
    EXPECT_EQ(stmt->joins[0].join_type, JoinType::CROSS);
    EXPECT_EQ(stmt->joins[0].on_condition, nullptr);
    EXPECT_EQ(stmt->joins[0].right_table.alias, std::optional<std::string>("x"));
    EXPECT_EQ(stmt->joins[0].column, 17);
    EXPECT_EQ(stmt->joins[1].join_type, JoinType::LEFT);
}

TEST(JoinSyntaxTest, CrossJoinWithOnIsASyntaxError) {
    const std::string sql = "SELECT * FROM a CROSS JOIN b ON a.k = b.k";
    EXPECT_EQ(QueryError(sql), "42601 " + At(30, "syntax error at or near \"ON\""));
    EXPECT_EQ(ParseError(sql), "42601 " + At(30, "syntax error at or near \"ON\""));
    // Postgres names the word as written.
    EXPECT_EQ(QueryError("SELECT * FROM a CROSS JOIN b on true"), "42601 " + At(30, "syntax error at or near \"on\""));
    EXPECT_EQ(QueryError("SELECT * FROM a CROSS JOIN b USING (k)"), "42601 " + At(30, "syntax error at or near \"USING\""));
}

TEST(JoinSyntaxTest, NaturalCrossIsASyntaxError) {
    EXPECT_EQ(QueryError("SELECT * FROM a NATURAL CROSS JOIN b"), "42601 " + At(25, "syntax error at or near \"CROSS\""));
}

TEST(JoinSyntaxTest, NaturalWithOnIsASyntaxError) {
    EXPECT_EQ(QueryError("SELECT * FROM a NATURAL JOIN b ON a.k = b.k"), "42601 " + At(32, "syntax error at or near \"ON\""));
    EXPECT_EQ(QueryError("SELECT * FROM a NATURAL LEFT JOIN b USING (k)"), "42601 " + At(37, "syntax error at or near \"USING\""));
}

TEST(JoinSyntaxTest, JoinWithNeitherOnNorUsing) {
    // The generic text stays; its code is Postgres's 42601.
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b"), "42601 " + At(23, "Expected token type 6 but got 51 ('')"));
    EXPECT_EQ(QueryError("SELECT * FROM a LEFT JOIN b"), "42601 " + At(28, "Expected token type 6 but got 51 ('')"));
    EXPECT_EQ(ParseError("SELECT * FROM a JOIN b"), "42601 " + At(23, "Expected token type 6 but got 51 ('')"));
    EXPECT_EQ(ParseError("SELECT * FROM a LEFT JOIN b"), "42601 " + At(28, "Expected token type 6 but got 51 ('')"));
}

TEST(JoinSyntaxTest, UsingAQualifiedName) {
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b USING (a.k)"), "42601 " + At(32, "syntax error at or near \".\""));
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b USING (k, b.x)"), "42601 " + At(35, "syntax error at or near \".\""));
    // An empty list or a missing bracket keeps the generic text.
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b USING ()").substr(0, 5), "42601");
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b USING k").substr(0, 5), "42601");
}

TEST(JoinSyntaxTest, JoinAliasRefused) {
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b USING (k) AS j"), "0A000 " + At(34, "a join alias isn't supported yet"));
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN b USING (k) AS j WHERE j.k = 1"), "0A000 " + At(34, "a join alias isn't supported yet"));
}

TEST(JoinSyntaxTest, BracketedJoinRefused) {
    const std::string refused = "joins in brackets aren't supported yet";
    EXPECT_EQ(QueryError("SELECT * FROM (a JOIN b ON a.k = b.k)"), "0A000 " + At(15, refused));
    EXPECT_EQ(QueryError("SELECT * FROM (a JOIN b ON a.k = b.k) AS j"), "0A000 " + At(15, refused));
    EXPECT_EQ(QueryError("SELECT * FROM ((a CROSS JOIN b))"), "0A000 " + At(15, refused));
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN (b JOIN c ON b.k = c.k) ON a.k = b.k"), "0A000 " + At(22, refused));
    EXPECT_EQ(QueryError("SELECT * FROM t, (values JOIN u ON true)"), "0A000 " + At(18, refused));

    // A bracket holding no join keeps its syntax error, as in Postgres.
    for (const std::string sql : {"SELECT * FROM (a)", "SELECT * FROM (a) x", "SELECT * FROM ()", "SELECT * FROM (a JOIN"}) {
        EXPECT_EQ(QueryError(sql).substr(0, 5), "42601") << sql;
    }

    // Bracketed queries still parse, at any depth.
    for (const std::string sql : {"SELECT * FROM (SELECT 1) x", "SELECT * FROM ((SELECT 1)) x", "SELECT * FROM (((SELECT 1) UNION (SELECT 2))) x",
                                  "SELECT * FROM (VALUES (1)) v", "SELECT * FROM ((VALUES (1))) v", "SELECT * FROM ((WITH c AS (SELECT 1) SELECT * FROM c)) x"}) {
        EXPECT_EQ(QueryError(sql), "no error") << sql;
    }
}

TEST(JoinSyntaxTest, LateralRefused) {
    const std::string refused = "LATERAL isn't supported yet";
    EXPECT_EQ(QueryError("SELECT * FROM a, LATERAL (SELECT 1) x"), "0A000 " + At(18, refused));
    EXPECT_EQ(QueryError("SELECT * FROM a JOIN LATERAL (SELECT 1) x ON true"), "0A000 " + At(22, refused));
    EXPECT_EQ(QueryError("SELECT * FROM a LEFT JOIN lateral (SELECT a.k) x ON true"), "0A000 " + At(27, refused));
    EXPECT_EQ(QueryError("SELECT * FROM LATERAL (SELECT 1) x"), "0A000 " + At(15, refused));
}

TEST(JoinSyntaxTest, ReservedWordsAreNoLongerAliases) {
    for (const std::string word : {"cross", "natural", "using", "lateral", "CROSS"}) {
        EXPECT_EQ(QueryError("SELECT 1 FROM t " + word).substr(0, 5), "42601") << word;
        EXPECT_EQ(QueryError("SELECT " + word + " FROM t").substr(0, 5), "42601") << word;
    }
    // After a qualifier's dot any word is still a column.
    EXPECT_EQ(QueryError("SELECT t.cross, t.using FROM t"), "no error");
}

// Parse() keeps refusing what the reference's planner can't plan, at the join's first keyword.
TEST(JoinSyntaxTest, ParseRefusesTheNewJoins) {
    const std::pair<std::string, std::string> cases[] = {
        {"SELECT * FROM t CROSS JOIN u", "0A000 " + At(17, "CROSS JOIN isn't supported yet")},
        {"SELECT * FROM t JOIN u USING (a)", "0A000 " + At(17, "USING isn't supported yet")},
        {"SELECT * FROM t LEFT JOIN u USING (a)", "0A000 " + At(17, "USING isn't supported yet")},
        {"SELECT * FROM t NATURAL JOIN u", "0A000 " + At(17, "NATURAL JOIN isn't supported yet")},
        {"SELECT * FROM t NATURAL RIGHT JOIN u", "0A000 " + At(17, "NATURAL JOIN isn't supported yet")},
        {"SELECT * FROM t RIGHT JOIN u USING (a)", "0A000 " + At(17, "RIGHT JOIN isn't supported yet")},
        {"SELECT * FROM t JOIN v ON true FULL JOIN u ON true", "0A000 " + At(32, "FULL JOIN isn't supported yet")},
        {"SELECT * FROM t JOIN v ON true CROSS JOIN u", "0A000 " + At(32, "CROSS JOIN isn't supported yet")},
        {"SELECT * FROM t NATURAL LEFT JOIN u", "0A000 " + At(17, "NATURAL JOIN isn't supported yet")},
        // Inside a FROM subquery too, in written order.
        {"SELECT * FROM (SELECT * FROM t CROSS JOIN u) x", "0A000 " + At(32, "CROSS JOIN isn't supported yet")},
        {"SELECT * FROM t JOIN (SELECT * FROM u RIGHT JOIN v ON true) x USING (a)", "0A000 " + At(17, "USING isn't supported yet")},
        {"SELECT * FROM t JOIN (SELECT * FROM u RIGHT JOIN v ON true) x ON true", "0A000 " + At(39, "RIGHT JOIN isn't supported yet")},
    };
    for (const auto& [sql, error] : cases) {
        EXPECT_EQ(ParseError(sql), error) << sql;
        EXPECT_EQ(QueryError(sql), "no error") << sql;
    }

    // A syntax error anywhere comes first.
    EXPECT_EQ(ParseError("SELECT * FROM t RIGHT JOIN u ON true WHERE").substr(0, 5), "42601");

    // A plain JOIN and a LEFT JOIN still reach the reference.
    EXPECT_EQ(ParseError("SELECT * FROM t JOIN u ON true LEFT OUTER JOIN v ON true"), "no error");
}

// -----------------------------------------------------------------------
// The database
// -----------------------------------------------------------------------

class JoinSyntaxDatabaseTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_join_syntax_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        const Schema kx({Column("k", TypeId::INTEGER), Column("x", TypeId::INTEGER)});
        test::LoadColumnarInts(*db_, "a", kx, {{1, 10}, {2, 20}, {3, 30}, {4, 40}});
        test::LoadColumnarInts(*db_, "b", Schema({Column("k", TypeId::INTEGER)}), {{1}, {2}, {3}, {4}, {5}});
        test::LoadColumnarInts(*db_, "c", Schema({Column("k", TypeId::INTEGER)}), {{1}, {2}});
        test::LoadColumnarInts(*db_, "one", Schema({Column("x", TypeId::INTEGER)}), {{1}});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    QueryResult Run(const std::string& sql, unsigned threads) const {
        QueryOptions options;
        options.threads = threads;
        return db_->ExecuteSQL(sql, options);
    }

    std::string RunError(const std::string& sql) const {
        return ErrorOf([&] { (void)Run(sql, 1); });
    }

    std::string ExplainError(const std::string& sql) const {
        return ErrorOf([&] { (void)db_->ExplainJoinOrder(sql); });
    }

    int64_t Count(const std::string& sql, unsigned threads) const {
        const QueryResult result = Run(sql, threads);
        EXPECT_EQ(result.tuples.size(), 1u) << sql;
        if (result.tuples.size() != 1) return -1;
        return result.tuples[0].GetValue(result.schema, 0).bigint_;
    }
};

TEST_F(JoinSyntaxDatabaseTest, CrossJoinIsAnInnerJoinWithNoOn) {
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(Count("SELECT count(*) FROM a CROSS JOIN b", threads), 20) << threads;
        EXPECT_EQ(Count("SELECT count(*) FROM a CROSS JOIN b CROSS JOIN c", threads), 40) << threads;
        EXPECT_EQ(Count("SELECT count(*) FROM a CROSS JOIN b WHERE a.k = b.k", threads), 4) << threads;
        EXPECT_EQ(Count("SELECT count(*) FROM a CROSS JOIN b LEFT JOIN c ON c.k = b.k AND a.k = 1", threads), 20) << threads;

        // SELECT * lists the left's columns, then the right's.
        const QueryResult rows = Run("SELECT * FROM one CROSS JOIN c ORDER BY c.k", threads);
        ASSERT_EQ(rows.schema.GetColumnCount(), 2u);
        EXPECT_EQ(rows.schema.GetColumn(0).name, "x");
        EXPECT_EQ(rows.schema.GetColumn(1).name, "k");
        ASSERT_EQ(rows.tuples.size(), 2u);
        EXPECT_EQ(rows.tuples[0].GetValue(rows.schema, 0).integer_, 1);
        EXPECT_EQ(rows.tuples[0].GetValue(rows.schema, 1).integer_, 1);
        EXPECT_EQ(rows.tuples[1].GetValue(rows.schema, 1).integer_, 2);
    }
}

TEST_F(JoinSyntaxDatabaseTest, CrossBindsTighterThanComma) {
    // The ON sees b, c and one, not a: b CROSS JOIN c joins before the comma.
    EXPECT_EQ(Count("SELECT count(*) FROM a, b CROSS JOIN c JOIN one ON one.x = b.k", 1), 8);
    EXPECT_EQ(RunError("SELECT count(*) FROM a, b CROSS JOIN c JOIN one ON one.x = a.k"),
              "42P01 invalid reference to FROM-clause entry for table \"a\"");
}

// RIGHT and FULL joins run; a FULL join needs a key across its sides, checked once names resolve.
TEST_F(JoinSyntaxDatabaseTest, TheDatabaseRunsRightAndFullJoins) {
    const std::pair<std::string, int64_t> counts[] = {
        {"SELECT count(*) FROM a RIGHT JOIN b ON a.k = b.k", 5},
        {"SELECT count(*) FROM a RIGHT OUTER JOIN b ON a.k = b.k", 5},
        {"SELECT count(*) FROM a FULL JOIN b ON a.k = b.k", 5},
        {"SELECT count(*) FROM a RIGHT JOIN b USING (k)", 5},
        {"SELECT count(*) FROM a NATURAL RIGHT JOIN b", 5},
        {"SELECT count(*) FROM a NATURAL FULL JOIN b", 5},
        {"SELECT count(*) FROM (SELECT a.k FROM a RIGHT JOIN b ON true) x", 20},
    };
    for (const auto& [sql, count] : counts) {
        for (const unsigned threads : {1u, 18u}) EXPECT_EQ(Count(sql, threads), count) << sql << ", " << threads << " threads";
    }
    const std::pair<std::string, std::string> cases[] = {
        {"SELECT a.k FROM a CROSS JOIN c FULL JOIN b ON true", "0A000 FULL JOIN is only supported with merge-joinable or hash-joinable join conditions"},
        // Names resolve first.
        {"SELECT nope FROM a RIGHT JOIN b ON a.k = b.k", "42703 column \"nope\" does not exist"},
        {"SELECT a.k FROM a RIGHT JOIN b ON a.k = zz.k", "42P01 missing FROM-clause entry for table \"zz\""},
    };
    for (const auto& [sql, error] : cases) {
        EXPECT_EQ(RunError(sql), error) << sql;
        EXPECT_EQ(ExplainError(sql), error) << sql;
    }
}

}  // namespace shilmandb
