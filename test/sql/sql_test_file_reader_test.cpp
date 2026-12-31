#include <gtest/gtest.h>
#include <unistd.h>

#include "common/exception.hpp"
#include "common/sql_state.hpp"
#include "engine/database.hpp"
#include "parser/parse_exception.hpp"
#include "sql/sql_test_file.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif

// The .test reader and the comparisons behind the SQL harness.
namespace shilmandb::test {
namespace {

using Cells = std::vector<std::vector<std::optional<std::string>>>;

// A temp .test file named with the process id, removed when done.
class TempTestFile {
public:
    explicit TempTestFile(const std::string& text)
        : path_((std::filesystem::temp_directory_path() / ("shilmandb_sql_reader_" + std::to_string(::getpid()) + ".test")).string()) {
        std::ofstream(path_, std::ios::binary) << text;
    }
    ~TempTestFile() { std::filesystem::remove(path_); }
    TempTestFile(const TempTestFile&) = delete;
    TempTestFile& operator=(const TempTestFile&) = delete;
    [[nodiscard]] const std::string& Path() const { return path_; }

private:
    std::string path_;
};

// A recorded query case; its column count is the first row's unless given.
SqlCase QueryCase(bool ordered, Cells rows, std::optional<uint32_t> columns = std::nullopt) {
    SqlCase c;
    c.file = "x.test";
    c.sql = "SELECT 1";
    c.ordered = ordered;
    c.columns = columns ? *columns : static_cast<uint32_t>(rows.empty() ? 0 : rows[0].size());
    c.rows = std::move(rows);
    c.line = 1;
    return c;
}

// An error case Postgres refused with this code.
SqlCase ErrorCase(const std::string& state) {
    SqlCase c;
    c.file = "x.test";
    c.sql = "SELECT 1";
    c.error_state = state;
    c.line = 1;
    return c;
}

// An answer of these rows; its column count is the first row's unless given.
SqlOutcome Answer(std::vector<std::vector<Value>> rows, std::optional<uint32_t> columns = std::nullopt) {
    SqlOutcome out;
    out.columns = columns ? *columns : static_cast<uint32_t>(rows.empty() ? 0 : rows[0].size());
    out.rows = std::move(rows);
    return out;
}

const Value kNull{};

TEST(SqlTestFileReaderTest, ReadsEveryBlockKind) {
    const TempTestFile file(
        "# Every block kind.\n"
        "\n"
        "query o first\n"
        "SELECT id, name FROM t ORDER BY id\n"
        "---- 2\n"
        "1|apple\n"
        "2|\\N\n"
        "3|\n"
        "\n"
        "query u\n"
        "differs x1 0A000: the engine refuses this literal\n"
        "SELECT name\n"
        "  FROM t\n"
        "---- 1\n"
        "\\E\n"
        "\\N\n"
        "\n"
        "# between blocks\n"
        "error 42702 ambiguous\n"
        "SELECT id FROM t, u\n"
        "\n"
        "error 22003\n"
        "differs x1 answers: the engine reads it as a bigint\n"
        "SELECT 3000000000 FROM u\n"
        "\n"
        "query o no rows\n"
        "SELECT id FROM t WHERE id < 0 ORDER BY id\n"
        "---- 1\n");
    const std::vector<SqlCase> cases = ReadSqlTestFile(file.Path());
    ASSERT_EQ(cases.size(), 5U);

    EXPECT_EQ(cases[0].file, file.Path());
    EXPECT_EQ(cases[0].label, "first");
    EXPECT_EQ(cases[0].line, 3);
    EXPECT_TRUE(cases[0].ordered);
    EXPECT_FALSE(cases[0].error_state.has_value());
    EXPECT_FALSE(cases[0].differs.has_value());
    EXPECT_FALSE(cases[0].differs_outcome.has_value());
    EXPECT_EQ(cases[0].sql, "SELECT id, name FROM t ORDER BY id");
    EXPECT_EQ(cases[0].rows, (Cells{{"1", "apple"}, {"2", std::nullopt}, {"3", ""}}));
    EXPECT_EQ(cases[0].columns, std::optional<uint32_t>(2));

    EXPECT_EQ(cases[1].label, "");
    EXPECT_EQ(cases[1].line, 10);
    EXPECT_FALSE(cases[1].ordered);
    EXPECT_EQ(cases[1].differs, std::optional<std::string>("x1 0A000: the engine refuses this literal"));
    EXPECT_EQ(cases[1].differs_outcome, std::optional<std::string>("0A000"));
    EXPECT_EQ(cases[1].sql, "SELECT name\n  FROM t");
    EXPECT_EQ(cases[1].rows, (Cells{{""}, {std::nullopt}}));
    EXPECT_EQ(cases[1].columns, std::optional<uint32_t>(1));

    EXPECT_EQ(cases[2].label, "ambiguous");
    EXPECT_EQ(cases[2].line, 19);
    EXPECT_EQ(cases[2].error_state, std::optional<std::string>("42702"));
    EXPECT_TRUE(cases[2].rows.empty());
    EXPECT_FALSE(cases[2].columns.has_value());

    EXPECT_EQ(cases[3].error_state, std::optional<std::string>("22003"));
    EXPECT_EQ(cases[3].differs, std::optional<std::string>("x1 answers: the engine reads it as a bigint"));
    EXPECT_EQ(cases[3].differs_outcome, std::optional<std::string>("answers"));
    EXPECT_EQ(cases[3].sql, "SELECT 3000000000 FROM u");

    EXPECT_EQ(cases[4].label, "no rows");
    EXPECT_TRUE(cases[4].rows.empty());
    EXPECT_EQ(cases[4].columns, std::optional<uint32_t>(1));
    EXPECT_FALSE(cases[4].error_state.has_value());
}

TEST(SqlTestFileReaderTest, RefusesWhatTheRecorderNeverWrites) {
    const std::vector<std::string> bad = {
        "query u\nSELECT 1 FROM t\n---- 1\n1\n\n",          // ends with a blank line
        "query u\nSELECT 1 FROM t",                         // no final newline
        "query x\nSELECT 1 FROM t\n---- 1\n",               // no such flag
        "error 4270\nSELECT 1 FROM t\n",                    // a code of four characters
        "error 42702\nSELECT 1 FROM t\n---- 0\n",           // an error block with rows
        "query u\n---- 1\n1\n",                             // no SQL
        "query u\nSELECT 1 FROM t\n",                       // not recorded yet
        "query u\ndiffers x1\nSELECT 1 FROM t\n---- 1\n",   // a differs line with no reason
        "query u\ndiffers x1: a reason\nSELECT 1 FROM t\n---- 1\n",          // no outcome
        "query u\ndiffers x1 0a000: a reason\nSELECT 1 FROM t\n---- 1\n",    // a lowercase code
        "query u\ndiffers x1 0A00: a reason\nSELECT 1 FROM t\n---- 1\n",     // a code of four characters
        "query u\ndiffers x1 answer: a reason\nSELECT 1 FROM t\n---- 1\n",   // not the word answers
        "query u\ndiffers x1  0A000: a reason\nSELECT 1 FROM t\n---- 1\n",   // two spaces
        "query u\ndiffers x1 0A000 a reason\nSELECT 1 FROM t\n---- 1\n",     // no colon after the outcome
        "error 22012\ndiffers x1 22012: a reason\nSELECT 1 FROM t\n",          // pins the block's own code
        "query u\nSELECT a, b FROM t\n---- 2\n1|2\n3\n",    // a row narrower than the count
        "query u\nSELECT a FROM t\n---- 2\n1\n",            // rows narrower than the count
        "query u\nSELECT a FROM t\n---- 0\n\\E\n",          // a row under a count of 0
        "query u\nSELECT a FROM t\n----\n1\n",              // no column count
        "query u\nSELECT a FROM t\n---- 01\n1\n",           // a count with a leading zero
        "query u\nSELECT a FROM t\n----x\n1\n",             // a separator that isn't one
        "query u\nSELECT a FROM t\n---- 1\n\\x\n",          // a backslash that isn't \N or \E
        "query u\nSELECT a FROM t\r\n---- 1\n1\n",          // a carriage return inside a block
        "query u\nSELECT a FROM t\n---- 1\n1\r\n",          // one on a row line
        "SELECT 1 FROM t\n",                                // no header
    };
    for (const std::string& text : bad) {
        const TempTestFile file(text);
        EXPECT_THROW((void)ReadSqlTestFile(file.Path()), std::runtime_error) << text;
    }
    EXPECT_THROW((void)ReadSqlTestFile("/nonexistent/shilmandb_sql_reader.test"), std::runtime_error);
}

TEST(SqlTestFileReaderTest, ReadsTheTablesLine) {
    const std::string block = "query u\nSELECT 1 FROM t\n---- 1\n1\n";

    // No tables line: the fixtures.
    std::string tables = "unset";
    {
        const TempTestFile file("# comment\n\n" + block);
        EXPECT_EQ(ReadSqlTestFile(file.Path(), &tables).size(), 1U);
        EXPECT_EQ(tables, kFixtureTables);
    }

    // Named before the first block, after comments and blank lines.
    for (const std::string& name : {kFixtureTables, kDoubleTables, kTpchTables, kTpchAllTables}) {
        const TempTestFile file("# TPC-H\ntables " + name + "\n\n" + block);
        const std::vector<SqlCase> cases = ReadSqlTestFile(file.Path(), &tables);
        ASSERT_EQ(cases.size(), 1U);
        EXPECT_EQ(cases[0].line, 4);
        EXPECT_EQ(tables, name);
    }
    EXPECT_EQ(kDoubleTables, "doubles");
    EXPECT_EQ(kTpchTables, "tpch_sf0.01");
    EXPECT_EQ(kTpchAllTables, "tpch_sf0.01_all");

    // Callers that don't ask still read the cases.
    const TempTestFile named("tables tpch_sf0.01\n\n" + block);
    EXPECT_EQ(ReadSqlTestFile(named.Path()).size(), 1U);

    const std::vector<std::string> bad = {
        "tables nope\n\n" + block,                                 // no such tables
        "tables tpch_sf0.01_al\n\n" + block,                      // no such tables either
        "tables\n\n" + block,                                      // no name
        "tables  tpch_sf0.01\n\n" + block,                         // two spaces
        "tables tpch_sf0.01 \n\n" + block,                         // a space after the name
        "tables tpch_sf0.01\ntables fixtures\n\n" + block,         // named twice
        "tables tpch_sf0.01\n\ntables tpch_sf0.01\n\n" + block,    // twice, apart
        block + "\ntables tpch_sf0.01\n",                          // after a block
    };
    for (const std::string& text : bad) {
        const TempTestFile file(text);
        EXPECT_THROW((void)ReadSqlTestFile(file.Path(), &tables), std::runtime_error) << text;
    }
}

TEST(SqlTestFileReaderTest, ComparesNullOnlyToNull) {
    const SqlCase text_case = QueryCase(true, {{std::nullopt}, {""}});
    EXPECT_EQ(CompareSqlOutcome(text_case, Answer({{kNull}, {Value(std::string())}})), "");
    EXPECT_NE(CompareSqlOutcome(text_case, Answer({{Value(std::string())}, {Value(std::string())}})), "");
    EXPECT_NE(CompareSqlOutcome(text_case, Answer({{kNull}, {kNull}})), "");
    EXPECT_NE(CompareSqlOutcome(text_case, Answer({{kNull}})), "");  // a row short

    // A NULL never equals a zero, and an unordered NULL row sorts last on both sides.
    const SqlCase numbers = QueryCase(false, {{"0", std::nullopt}, {std::nullopt, "1.50"}});
    EXPECT_EQ(CompareSqlOutcome(numbers, Answer({{kNull, Value(1.5)}, {Value(int32_t{0}), kNull}})), "");
    EXPECT_NE(CompareSqlOutcome(numbers, Answer({{Value(int32_t{0}), Value(0.0)}, {kNull, Value(1.5)}})), "");
    EXPECT_NE(CompareSqlOutcome(numbers, Answer({{Value(int32_t{0}), kNull}, {Value(int32_t{0}), Value(1.5)}})), "");

    // The number rule: half a unit of the answer's last decimal place, or 1e-12 relative.
    EXPECT_EQ(CompareSqlOutcome(QueryCase(true, {{"1.50"}}), Answer({{Value(1.504)}})), "");
    EXPECT_NE(CompareSqlOutcome(QueryCase(true, {{"1.50"}}), Answer({{Value(1.506)}})), "");
    EXPECT_EQ(CompareSqlOutcome(QueryCase(true, {{"0.10000000000000001"}}), Answer({{Value(0.1)}})), "");
    EXPECT_NE(CompareSqlOutcome(QueryCase(true, {{"7"}}), Answer({{Value(int64_t{8})}})), "");

    // In order only when the case says so.
    const Cells two = {{"1"}, {"2"}};
    EXPECT_NE(CompareSqlOutcome(QueryCase(true, two), Answer({{Value(int32_t{2})}, {Value(int32_t{1})}})), "");
    EXPECT_EQ(CompareSqlOutcome(QueryCase(false, two), Answer({{Value(int32_t{2})}, {Value(int32_t{1})}})), "");
}

TEST(SqlTestFileReaderTest, ComparesTheColumnCountEvenWithNoRows) {
    // No rows on either side still needs the same number of columns.
    EXPECT_EQ(CompareSqlOutcome(QueryCase(false, {}, 2), Answer({}, 2)), "");
    const std::string wrong = CompareSqlOutcome(QueryCase(false, {}, 2), Answer({}, 1));
    EXPECT_NE(wrong.find("1 columns; Postgres's answer has 2"), std::string::npos) << wrong;
    EXPECT_NE(CompareSqlOutcome(QueryCase(false, {}, 0), Answer({}, 3)), "");

    // With rows too, before any cell is compared.
    EXPECT_NE(CompareSqlOutcome(QueryCase(true, {{"1"}}), Answer({{Value(int32_t{1})}}, 2)), "");

    // A query case with no count can't pass.
    SqlCase uncounted = QueryCase(false, {});
    uncounted.columns.reset();
    EXPECT_NE(CompareSqlOutcome(uncounted, Answer({}, 0)), "");
}

TEST(SqlTestFileReaderTest, ErrorCasesCompareCodes) {
    const SqlCase division = ErrorCase("22012");
    EXPECT_EQ(CompareSqlOutcome(division, SqlFailure(DatabaseException(sqlstate::kDivisionByZero, "Division by zero"))), "");

    const std::string wrong = CompareSqlOutcome(division, SqlFailure(DatabaseException(sqlstate::kUndefinedColumn, "column 'zz' is not bound")));
    EXPECT_NE(wrong.find("42703"), std::string::npos) << wrong;
    EXPECT_NE(wrong.find("22012"), std::string::npos) << wrong;
    EXPECT_NE(wrong.find("x.test:1"), std::string::npos) << wrong;

    // A parse error is a DatabaseException with 42601.
    EXPECT_EQ(CompareSqlOutcome(ErrorCase("42601"), SqlFailure(ParseException("Unexpected token 'x'", 1, 8))), "");

    // An exception with no code never matches, and an answer never matches an error.
    EXPECT_NE(CompareSqlOutcome(division, SqlFailure(std::runtime_error("stoi"))), "");
    EXPECT_NE(CompareSqlOutcome(division, Answer({})), "");

    // A failure never matches a query case, even one with no rows.
    EXPECT_NE(CompareSqlOutcome(QueryCase(false, {}), SqlFailure(DatabaseException(sqlstate::kDivisionByZero, "x"))), "");
}

TEST(SqlTestFileReaderTest, DiffersPinsTheOutcome) {
    const SqlOutcome same = Answer({{Value(int32_t{1})}});
    const SqlOutcome other = Answer({{Value(int32_t{2})}});
    const SqlOutcome refused = SqlFailure(DatabaseException(sqlstate::kFeatureNotSupported, "x isn't supported yet"));
    const SqlOutcome undefined = SqlFailure(DatabaseException(sqlstate::kUndefinedColumn, "column 'x' is not bound"));
    const SqlOutcome no_code = SqlFailure(std::runtime_error("stoi"));
    // A copy of c marked to pin this outcome.
    const auto marked = [](SqlCase c, const std::string& outcome) {
        c.differs = "x1 " + outcome + ": a reason";
        c.differs_outcome = outcome;
        return c;
    };

    // A query case pinned to a refusal passes only with that code.
    const SqlCase query_refused = marked(QueryCase(true, {{"1"}}), "0A000");
    EXPECT_NE(CompareSqlOutcome(query_refused, refused), "");  // the plain comparison ignores the mark
    EXPECT_EQ(JudgeSqlOutcome(query_refused, refused), "");
    const std::string now_answers = JudgeSqlOutcome(query_refused, same);
    EXPECT_NE(now_answers.find("now answers; the mark pins 0A000"), std::string::npos) << now_answers;
    EXPECT_NE(JudgeSqlOutcome(query_refused, other).find("now answers; the mark pins 0A000"), std::string::npos);
    const std::string now_other = JudgeSqlOutcome(query_refused, undefined);
    EXPECT_NE(now_other.find("now refuses with 42703; the mark pins 0A000"), std::string::npos) << now_other;
    EXPECT_NE(JudgeSqlOutcome(query_refused, no_code).find("the mark pins 0A000"), std::string::npos);

    // A query case pinned to answering passes only with an answer that doesn't match.
    const SqlCase query_answers = marked(QueryCase(true, {{"1"}}), "answers");
    EXPECT_EQ(JudgeSqlOutcome(query_answers, other), "");
    const std::string now_matches = JudgeSqlOutcome(query_answers, same);
    EXPECT_NE(now_matches.find("now matches Postgres; remove the mark"), std::string::npos) << now_matches;
    const std::string now_refuses = JudgeSqlOutcome(query_answers, undefined);
    EXPECT_NE(now_refuses.find("now refuses with 42703; the mark pins answers"), std::string::npos) << now_refuses;

    // An error case pinned to another code passes only with that code.
    const SqlCase error_other = marked(ErrorCase("22P02"), "42883");
    EXPECT_EQ(JudgeSqlOutcome(error_other, SqlFailure(DatabaseException(sqlstate::kUndefinedFunction, "x"))), "");
    EXPECT_NE(JudgeSqlOutcome(error_other, SqlFailure(DatabaseException(sqlstate::kInvalidTextRepresentation, "x"))).find("now refuses with 22P02; the mark pins 42883"),
              std::string::npos);
    EXPECT_NE(JudgeSqlOutcome(error_other, same).find("now answers; the mark pins 42883"), std::string::npos);

    // An error case pinned to answering passes with any answer, never a refusal.
    const SqlCase error_answers = marked(ErrorCase("22012"), "answers");
    EXPECT_EQ(JudgeSqlOutcome(error_answers, same), "");
    EXPECT_EQ(JudgeSqlOutcome(error_answers, Answer({}, 1)), "");
    EXPECT_NE(JudgeSqlOutcome(error_answers, SqlFailure(DatabaseException(sqlstate::kDivisionByZero, "x"))).find("now refuses with 22012; the mark pins answers"),
              std::string::npos);

    // Without a mark, the judgment is the comparison.
    EXPECT_EQ(JudgeSqlOutcome(QueryCase(true, {{"1"}}), same), "");
    EXPECT_NE(JudgeSqlOutcome(QueryCase(true, {{"1"}}), refused), "");
}

TEST(SqlTestFileReaderTest, ChecksCasesThroughTheDatabase) {
    const std::string db_file =
        (std::filesystem::temp_directory_path() / ("shilmandb_sql_reader_" + std::to_string(::getpid()) + ".db")).string();
    std::filesystem::remove(db_file);
    {
        Database db(db_file, 256);
        LoadSqlFixtures(db, std::string(SQL_TEST_DIR) + "/fixtures");
        QueryOptions options;
        options.threads = 1;

        SqlCase count = QueryCase(false, {{"12"}});
        count.sql = "SELECT COUNT(*) FROM t";
        EXPECT_EQ(CheckSqlCase(db, count, options), "");
        count.rows = {{"13"}};
        EXPECT_NE(CheckSqlCase(db, count, options), "");

        SqlCase missing = ErrorCase("42P01");
        missing.sql = "SELECT id FROM nope";
        EXPECT_EQ(CheckSqlCase(db, missing, options), "");

        SqlCase empty = QueryCase(false, {}, 1);
        empty.sql = "SELECT k FROM e";
        EXPECT_EQ(CheckSqlCase(db, empty, options), "");

        // No rows, but two columns where the result has one.
        empty.columns = 2;
        const std::string wrong = CheckSqlCase(db, empty, options);
        EXPECT_NE(wrong.find("1 columns; Postgres's answer has 2"), std::string::npos) << wrong;
    }
    std::filesystem::remove(db_file);
}

}  // namespace
}  // namespace shilmandb::test
