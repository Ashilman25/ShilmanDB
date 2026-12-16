#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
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

// A result's rows as text, cells split by |, N for NULL.
std::vector<std::string> RowsOf(const QueryResult& result) {
    std::vector<std::string> rows;
    for (const Tuple& tuple : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            if (c > 0) row += "|";
            row += tuple.IsNull(c) ? "N" : tuple.GetValue(result.schema, c).ToString();
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

std::vector<std::string> NamesOf(const QueryResult& result) {
    std::vector<std::string> names;
    for (const Column& column : result.schema.GetColumns()) names.push_back(column.name);
    return names;
}

}  // namespace

// Postgres's probe tables: a, b and c share k, with NULL keys; v and w share k and s.
class UsingNaturalTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_using_natural_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        const auto ints = [](std::initializer_list<const char*> names) {
            std::vector<Column> columns;
            for (const char* name : names) columns.emplace_back(name, TypeId::INTEGER, true);
            return Schema(std::move(columns));
        };
        const auto keyed_text = [](const char* text) {
            return Schema({Column("k", TypeId::INTEGER, true), Column(text, ColumnType::Varchar(4), true)});
        };
        Load("a", ints({"k", "x"}), {"1|10", "2|20", "\\N|30", "3|\\N"});
        Load("b", ints({"k", "y"}), {"1|100", "1|101", "2|200", "\\N|300", "4|400"});
        Load("c", keyed_text("z"), {"1|c1", "4|c4", "5|c5", "\\N|cn"});
        Load("one", ints({"x"}), {"1"});
        Load("v", keyed_text("s"), {"1|a", "1|a", "2|b", "2|b", "2|b", "3|c", "\\N|\\N", "\\N|\\N", "4|\\N", "\\N|d"});
        Load("w", keyed_text("s"), {"1|a", "2|b", "2|x", "\\N|\\N", "5|e", "4|\\N"});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // Loads rows written as .tbl lines, \N for NULL.
    void Load(const std::string& name, const Schema& schema, const std::vector<std::string>& lines) {
        const std::string path = (std::filesystem::temp_directory_path() / ("shilmandb_using_natural_" + name + "_" + std::to_string(::getpid()) + ".tbl")).string();
        {
            std::ofstream out(path, std::ios::trunc);
            for (const auto& line : lines) out << line << '\n';
            if (!out) throw std::runtime_error("could not write " + path);
        }
        LoadOptions options;
        options.threads = 1;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    QueryResult Run(const std::string& sql, unsigned threads = 1) const {
        QueryOptions options;
        options.threads = threads;
        return db_->ExecuteSQL(sql, options);
    }

    std::string RunError(const std::string& sql) const {
        return ErrorOf([&] { (void)Run(sql); });
    }

    // The rows at 1 and 18 threads, which must agree.
    std::vector<std::string> Rows(const std::string& sql) const {
        const std::vector<std::string> one = RowsOf(Run(sql, 1));
        EXPECT_EQ(RowsOf(Run(sql, 18)), one) << sql;
        return one;
    }
};

using Strings = std::vector<std::string>;

TEST_F(UsingNaturalTest, StarListsMergedColumnsFirst) {
    const std::string sql = "SELECT * FROM a JOIN b USING (k) ORDER BY b.y";
    EXPECT_EQ(NamesOf(Run(sql)), (Strings{"k", "x", "y"}));
    EXPECT_EQ(Rows(sql), (Strings{"1|10|100", "1|10|101", "2|20|200"}));

    // NATURAL merges the common names the same way.
    EXPECT_EQ(NamesOf(Run("SELECT * FROM a NATURAL JOIN b ORDER BY b.y")), (Strings{"k", "x", "y"}));
    EXPECT_EQ(Rows("SELECT * FROM a NATURAL JOIN b ORDER BY b.y"), (Strings{"1|10|100", "1|10|101", "2|20|200"}));

    // A comma item before the join keeps its place.
    EXPECT_EQ(NamesOf(Run("SELECT * FROM one, a JOIN b USING (k) ORDER BY b.y")), (Strings{"x", "k", "x", "y"}));
}

TEST_F(UsingNaturalTest, QualifiedStarKeepsItsOwnColumn) {
    const std::string sql = "SELECT a.*, b.* FROM a JOIN b USING (k) ORDER BY b.y";
    EXPECT_EQ(NamesOf(Run(sql)), (Strings{"k", "x", "k", "y"}));
    EXPECT_EQ(Rows(sql), (Strings{"1|10|1|100", "1|10|1|101", "2|20|2|200"}));
}

TEST_F(UsingNaturalTest, LeftUsingMergedIsTheLeftColumn) {
    const std::string sql = "SELECT a.k AS ak, b.k AS bk, k FROM a LEFT JOIN b USING (k) ORDER BY a.x NULLS LAST, b.y";
    EXPECT_EQ(Rows(sql), (Strings{"1|1|1", "1|1|1", "2|2|2", "N|N|N", "3|N|3"}));

    // The merged column filters as the left's does, above the join.
    EXPECT_EQ(Rows("SELECT x, y FROM a LEFT JOIN b USING (k) WHERE k IS NULL ORDER BY x"), (Strings{"30|N"}));
    EXPECT_EQ(Rows("SELECT * FROM a NATURAL LEFT JOIN b ORDER BY a.x NULLS LAST, b.y"),
              (Strings{"1|10|100", "1|10|101", "2|20|200", "N|30|N", "3|N|N"}));
}

TEST_F(UsingNaturalTest, ChainOfThree) {
    EXPECT_EQ(Rows("SELECT k FROM a JOIN b USING (k) JOIN c USING (k) ORDER BY 1"), (Strings{"1", "1"}));
    const std::string star = "SELECT * FROM a JOIN b USING (k) JOIN c USING (k) ORDER BY b.y";
    EXPECT_EQ(NamesOf(Run(star)), (Strings{"k", "x", "y", "z"}));
    EXPECT_EQ(Rows(star), (Strings{"1|10|100|c1", "1|10|101|c1"}));

    // A later ON sees the merged k once, beside the new table's own.
    EXPECT_EQ(RunError("SELECT 1 FROM a JOIN b USING (k) JOIN c ON k = 1"), "42702 column reference \"k\" is ambiguous");
    EXPECT_EQ(Rows("SELECT count(*) FROM a JOIN b USING (k) JOIN c ON c.k = b.k"), (Strings{"2"}));
}

TEST_F(UsingNaturalTest, CommaThenUsingIsAmbiguous) {
    // USING sees only its own join, so b's k and c's merge; a's stays apart.
    EXPECT_EQ(Rows("SELECT count(*) FROM a, b JOIN c USING (k)"), (Strings{"12"}));
    EXPECT_EQ(RunError("SELECT k FROM a, b JOIN c USING (k)"), "42702 column reference \"k\" is ambiguous");
}

TEST_F(UsingNaturalTest, EachUsingError) {
    const std::pair<std::string, std::string> cases[] = {
        {"SELECT * FROM a JOIN one USING (k)", "42703 column \"k\" specified in USING clause does not exist in right table"},
        {"SELECT * FROM a JOIN b USING (y)", "42703 column \"y\" specified in USING clause does not exist in left table"},
        {"SELECT * FROM (SELECT k, x, k FROM a) l JOIN b USING (k)", "42702 common column name \"k\" appears more than once in left table"},
        {"SELECT * FROM a CROSS JOIN c JOIN b USING (k)", "42702 common column name \"k\" appears more than once in left table"},
        {"SELECT * FROM b JOIN (SELECT k, x, k FROM a) r USING (k)", "42702 common column name \"k\" appears more than once in right table"},
        {"SELECT * FROM (SELECT k, x, k FROM a) l NATURAL JOIN b", "42702 common column name \"k\" appears more than once in left table"},
        {"SELECT * FROM a JOIN b USING (k, k)", "42701 column name \"k\" appears more than once in USING clause"},
        {"SELECT * FROM a JOIN c USING (k) JOIN (SELECT z AS k FROM c) s USING (k)", "42883 operator does not exist: integer = character varying"},
        {"SELECT * FROM a JOIN (SELECT 'x' AS k) s USING (k)", "42883 operator does not exist: integer = text"},
        {"SELECT * FROM (SELECT 'x' AS k) s NATURAL JOIN a", "42883 operator does not exist: text = integer"},
        // Every name is checked before any type, and the FROM before the select list.
        {"SELECT * FROM a JOIN (SELECT 'x' AS k) s USING (k, nope)", "42703 column \"nope\" specified in USING clause does not exist in left table"},
        {"SELECT nope FROM a JOIN (SELECT 'x' AS k) s USING (k)", "42883 operator does not exist: integer = text"},
    };
    for (const auto& [sql, error] : cases) EXPECT_EQ(RunError(sql), error) << sql;
}

TEST_F(UsingNaturalTest, NaturalWithNoCommonColumnIsCross) {
    EXPECT_EQ(Rows("SELECT count(*) FROM b NATURAL JOIN one"), (Strings{"5"}));
    EXPECT_EQ(NamesOf(Run("SELECT * FROM b NATURAL JOIN one")), (Strings{"k", "y", "x"}));
    // A LEFT one with an empty right side keeps every left row.
    EXPECT_EQ(Rows("SELECT count(*) FROM b NATURAL LEFT JOIN (SELECT x FROM one WHERE x = 0) e"), (Strings{"5"}));
}

TEST_F(UsingNaturalTest, NaturalOnTwoColumnsWithNulls) {
    const std::string sql = "SELECT * FROM v NATURAL JOIN w ORDER BY k, s";
    EXPECT_EQ(NamesOf(Run(sql)), (Strings{"k", "s"}));
    EXPECT_EQ(Rows(sql), (Strings{"1|a", "1|a", "2|b", "2|b", "2|b"}));
}

// The join is an equi join on the merged pairs, so the order search sees its edges.
TEST_F(UsingNaturalTest, UsingIsAnEquiJoin) {
    const JoinOrderInfo info = db_->ExplainJoinOrder("SELECT * FROM a JOIN b USING (k) JOIN c USING (k)");
    ASSERT_EQ(info.tables.size(), 3u);
    EXPECT_EQ(info.edges.size(), 2u);
    for (const unsigned threads : {1u, 18u}) {
        QueryOptions options;
        options.threads = threads;
        options.spill_everything = true;
        EXPECT_EQ(RowsOf(db_->ExecuteSQL("SELECT k, y, z FROM a JOIN b USING (k) JOIN c USING (k) ORDER BY y", options)),
                  (Strings{"1|100|c1", "1|101|c1"}));
    }
}

}  // namespace shilmandb
