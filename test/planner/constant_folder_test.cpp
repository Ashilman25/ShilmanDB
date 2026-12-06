#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "parser/parser.hpp"
#include "planner/constant_folder.hpp"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// The planner's constant folder, as Postgres simplifies constants: exact numbers,
// three-valued logic, AND and OR stopping at the first false or true, CASE skipping
// arms it never takes, and Postgres's codes for a value error.
namespace shilmandb {
namespace {

// The first select item of "SELECT <text>", as the parser builds it.
std::unique_ptr<Expression> Parse(const std::string& text) {
    auto stmt = Parser("SELECT " + text).Parse();
    return std::move(stmt->select_list.at(0).expr);
}

// What the folder makes of text: "none", "NULL", or "<TYPE> <value>".
std::string Folded(const std::string& text) {
    const std::optional<Value> v = FoldConstant(*Parse(text));
    if (!v) return "none";
    switch (v->type_) {
        case TypeId::INVALID: return "NULL";
        case TypeId::INTEGER: return "INTEGER " + std::to_string(v->integer_);
        case TypeId::BIGINT: return "BIGINT " + std::to_string(v->bigint_);
        case TypeId::DECIMAL: return "DECIMAL " + v->ToString();
        case TypeId::VARCHAR: return "VARCHAR " + v->varchar_;
        case TypeId::DATE: return "DATE " + v->ToString();
    }
    return "?";
}

// The code and text folding text throws, or "no error".
std::string ErrorOf(const std::string& text) {
    try {
        (void)FoldConstant(*Parse(text));
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

TEST(ConstantFolderTest, LiteralsFoldToThemselves) {
    EXPECT_EQ(Folded("1"), "INTEGER 1");
    EXPECT_EQ(Folded("NULL"), "NULL");
    EXPECT_EQ(Folded("'abc'"), "VARCHAR abc");
    EXPECT_EQ(Folded("DATE '2024-02-29'"), "DATE 2024-02-29");
    EXPECT_EQ(Folded("2.50"), "DECIMAL 2.5");
    EXPECT_EQ(Folded("true"), "INTEGER 1");
    EXPECT_EQ(Folded("false"), "INTEGER 0");
}

TEST(ConstantFolderTest, ComparisonsAreExact) {
    EXPECT_EQ(Folded("1 = 1"), "INTEGER 1");
    EXPECT_EQ(Folded("1 = 0"), "INTEGER 0");
    EXPECT_EQ(Folded("1 <> 0"), "INTEGER 1");
    EXPECT_EQ(Folded("2 >= 2"), "INTEGER 1");
    EXPECT_EQ(Folded("0.1 + 0.2 = 0.3"), "INTEGER 1");  // exact, as NUMERIC is
    EXPECT_EQ(Folded("1 = 1.00"), "INTEGER 1");
    EXPECT_EQ(Folded("0.1 * 3 < 0.3"), "INTEGER 0");
    EXPECT_EQ(Folded("'abc' < 'abd'"), "INTEGER 1");
    EXPECT_EQ(Folded("'b' < 'B'"), "INTEGER 0");  // bytewise, as the C collation
    EXPECT_EQ(Folded("'ab' < 'abc'"), "INTEGER 1");
    EXPECT_EQ(Folded("DATE '2024-01-01' < DATE '2024-01-02'"), "INTEGER 1");
    EXPECT_EQ(Folded("1 = NULL"), "NULL");
    EXPECT_EQ(Folded("NULL = NULL"), "NULL");
    EXPECT_EQ(Folded("true = 1"), "INTEGER 1");
}

TEST(ConstantFolderTest, LogicIsThreeValued) {
    EXPECT_EQ(Folded("NULL AND false"), "INTEGER 0");
    EXPECT_EQ(Folded("false AND NULL"), "INTEGER 0");
    EXPECT_EQ(Folded("NULL AND true"), "NULL");
    EXPECT_EQ(Folded("NULL OR true"), "INTEGER 1");
    EXPECT_EQ(Folded("NULL OR false"), "NULL");
    EXPECT_EQ(Folded("NOT NULL"), "NULL");
    EXPECT_EQ(Folded("NOT false"), "INTEGER 1");
    EXPECT_EQ(Folded("NOT (1 = 1)"), "INTEGER 0");
    EXPECT_EQ(Folded("1 IN (2, NULL)"), "NULL");
    EXPECT_EQ(Folded("1 IN (1, NULL)"), "INTEGER 1");
    EXPECT_EQ(Folded("1 NOT IN (2, NULL)"), "NULL");
    EXPECT_EQ(Folded("1 NOT IN (2, 3)"), "INTEGER 1");
    EXPECT_EQ(Folded("2 BETWEEN 1 AND 3"), "INTEGER 1");
    EXPECT_EQ(Folded("NULL IS NULL"), "INTEGER 1");
    EXPECT_EQ(Folded("1 IS NULL"), "INTEGER 0");
    EXPECT_EQ(Folded("NULL IS NOT NULL"), "INTEGER 0");
    EXPECT_EQ(Folded("(1 = NULL) IS NULL"), "INTEGER 1");
}

TEST(ConstantFolderTest, ArithmeticKeepsItsType) {
    EXPECT_EQ(Folded("1 + 2 * 3"), "INTEGER 7");
    EXPECT_EQ(Folded("7 / 2"), "INTEGER 3");
    EXPECT_EQ(Folded("-7 / 2"), "INTEGER -3");
    EXPECT_EQ(Folded("-(3)"), "INTEGER -3");
    EXPECT_EQ(Folded("1.5 * 2"), "DECIMAL 3.0");
    EXPECT_EQ(Folded("1 + 2.5"), "DECIMAL 3.5");
    EXPECT_EQ(Folded("NULL + 1"), "NULL");
    EXPECT_EQ(Folded("1 - NULL"), "NULL");
    EXPECT_EQ(Folded("NULL / 0"), "NULL");  // a NULL side never divides
}

TEST(ConstantFolderTest, ValueErrorsGetPostgresCodes) {
    EXPECT_EQ(ErrorOf("1 / 0"), "22012 division by zero");
    EXPECT_EQ(ErrorOf("1 / 0 = 1"), "22012 division by zero");
    EXPECT_EQ(ErrorOf("1.0 / 0"), "22012 division by zero");
    EXPECT_EQ(ErrorOf("2147483647 + 1 > 0"), "22003 integer out of range");
    EXPECT_EQ(ErrorOf("(-2147483647 - 1) / -1"), "22003 integer out of range");
    EXPECT_EQ(ErrorOf("-(-2147483647 - 1)"), "22003 integer out of range");
    // Both sides are folded before a NULL decides.
    EXPECT_EQ(ErrorOf("NULL + 1 / 0"), "22012 division by zero");
    EXPECT_EQ(ErrorOf("NULL = 1 / 0"), "22012 division by zero");
}

TEST(ConstantFolderTest, AndOrStopWherePostgresStops) {
    EXPECT_EQ(Folded("false AND 1 / 0 = 1"), "INTEGER 0");
    EXPECT_EQ(ErrorOf("1 / 0 = 1 AND false"), "22012 division by zero");
    EXPECT_EQ(ErrorOf("NULL AND 1 / 0 = 1"), "22012 division by zero");
    EXPECT_EQ(Folded("true OR 1 / 0 = 1"), "INTEGER 1");
    EXPECT_EQ(ErrorOf("1 / 0 = 1 OR true"), "22012 division by zero");
    EXPECT_EQ(Folded("(1 = 1 AND false) AND 1 / 0 = 1"), "INTEGER 0");
}

TEST(ConstantFolderTest, CaseTakesTheFirstTrueArm) {
    EXPECT_EQ(Folded("CASE WHEN false THEN 1 / 0 ELSE 2 END"), "INTEGER 2");
    EXPECT_EQ(Folded("CASE WHEN true THEN 1 ELSE 1 / 0 END"), "INTEGER 1");
    EXPECT_EQ(Folded("CASE WHEN NULL THEN 1 WHEN 1 = 1 THEN 2 END"), "INTEGER 2");
    EXPECT_EQ(Folded("CASE WHEN NULL THEN 1 END"), "NULL");
    EXPECT_EQ(Folded("CASE WHEN 1 = 1 THEN 1 ELSE 2.5 END"), "DECIMAL 1.0");  // typed as every arm
    EXPECT_EQ(Folded("CASE WHEN false THEN 'a' ELSE 'b' END"), "VARCHAR b");
    EXPECT_EQ(ErrorOf("CASE WHEN 1 / 0 = 1 THEN 1 END"), "22012 division by zero");
}

TEST(ConstantFolderTest, WhatItCannotFoldIsLeftAlone) {
    EXPECT_EQ(Folded("a"), "none");
    EXPECT_EQ(Folded("a + 1 = 2"), "none");
    EXPECT_EQ(Folded("COUNT(*)"), "none");
    EXPECT_EQ(Folded("'a' LIKE 'a'"), "none");
    EXPECT_EQ(Folded("1 = 'a'"), "none");
    EXPECT_EQ(Folded("DATE '2024-01-01' = '2024-01-01'"), "none");
    EXPECT_EQ(Folded("DATE '2024-01-01' + 1"), "none");
    EXPECT_EQ(Folded("1.0 / 3"), "none");
    EXPECT_EQ(Folded("NULL + NULL"), "none");
    EXPECT_EQ(Folded("'a' AND true"), "none");
    EXPECT_EQ(Folded("CASE WHEN true THEN 1 ELSE 'a' END"), "none");
    EXPECT_EQ(Folded("CASE WHEN 'a' THEN 1 END"), "none");
    // A later argument must still type, even past a false.
    EXPECT_EQ(Folded("false AND 1 = 'a'"), "none");
    EXPECT_EQ(Folded("true OR 'a' LIKE 'b'"), "none");
}

}  // namespace
}  // namespace shilmandb
