// Expressions over tuples through the reference's evaluator: a bound column reads
// what a lookup by name reads, and each expression gives the value written here.

#include <gtest/gtest.h>
#include "catalog/schema.hpp"
#include "common/exception.hpp"
#include "planner/expression_binder.hpp"
#include "reference/expression_evaluator.hpp"
#include "types/tuple.hpp"
#include "types/value.hpp"

#include <memory>
#include <string>
#include <vector>

namespace shilmandb::reference {

namespace {

using ExprPtr = std::unique_ptr<Expression>;

Schema MakeSchema() {
    return Schema({
        Column("i", TypeId::INTEGER),
        Column("b", TypeId::BIGINT),
        Column("x", TypeId::DECIMAL),
        Column("s", TypeId::VARCHAR),
        Column("d", TypeId::DATE),
    });
}

ExprPtr Col(const std::string& name) {
    auto c = std::make_unique<ColumnRef>();
    c->column_name = name;
    return c;
}

ExprPtr Lit(Value v) {
    auto l = std::make_unique<Literal>();
    l->value = std::move(v);
    return l;
}

ExprPtr Bin(BinaryOp::Op op, ExprPtr l, ExprPtr r) {
    auto b = std::make_unique<BinaryOp>();
    b->op = op;
    b->left = std::move(l);
    b->right = std::move(r);
    return b;
}

ExprPtr Un(UnaryOp::Op op, ExprPtr e) {
    auto u = std::make_unique<UnaryOp>();
    u->op = op;
    u->operand = std::move(e);
    return u;
}

ExprPtr Str(const std::string& s) { return Lit(Value(s)); }
ExprPtr Int(int32_t v) { return Lit(Value(v)); }

// What an expression gives on each of the three rows, as type and text.
struct Want {
    TypeId type;
    std::vector<std::string> text;
};

class ReferenceExpressionRowTest : public ::testing::Test {
protected:
    ReferenceExpressionRowTest() : schema_(MakeSchema()) {
        const char* strs[] = {"PROMO x", "", "abc"};
        const char* dates[] = {"1995-03-15", "1994-01-01", "1996-12-31"};
        for (int r = 0; r < 3; ++r) {
            std::vector<Value> vals;
            vals.emplace_back(static_cast<int32_t>(r + 1));
            vals.emplace_back(static_cast<int64_t>(r * 10 + 5));
            vals.emplace_back(0.25 * (r + 1));
            vals.emplace_back(std::string(strs[r]));
            vals.push_back(Value::FromString(TypeId::DATE, dates[r]));
            tuples_.emplace_back(std::move(vals), schema_);
        }
    }

    // e on every row, unbound (by name) as given, then bound: both give want.
    void Check(ExprPtr e, const Want& want) {
        ExprPtr bound = e->Clone();
        BindExpression(bound.get(), schema_);
        for (size_t r = 0; r < tuples_.size(); ++r) {
            const Value by_name = EvaluateExpression(e.get(), tuples_[r], schema_);
            const Value by_index = EvaluateExpression(bound.get(), tuples_[r], schema_);
            EXPECT_EQ(by_name.type_, want.type) << "row " << r;
            EXPECT_EQ(by_index.type_, want.type) << "row " << r;
            EXPECT_EQ(by_name.ToString(), want.text[r]) << "row " << r;
            EXPECT_EQ(by_index.ToString(), want.text[r]) << "row " << r;
        }
    }

    Schema schema_;
    std::vector<Tuple> tuples_;
};

}  // namespace

TEST_F(ReferenceExpressionRowTest, ColumnAndLiteral) {
    Check(Col("i"), {TypeId::INTEGER, {"1", "2", "3"}});
    Check(Col("b"), {TypeId::BIGINT, {"5", "15", "25"}});
    Check(Col("x"), {TypeId::DECIMAL, {"0.25", "0.5", "0.75"}});
    Check(Col("s"), {TypeId::VARCHAR, {"PROMO x", "", "abc"}});
    Check(Col("d"), {TypeId::DATE, {"1995-03-15", "1994-01-01", "1996-12-31"}});
    Check(Int(42), {TypeId::INTEGER, {"42", "42", "42"}});
}

TEST_F(ReferenceExpressionRowTest, ComparisonsWithPromotion) {
    Check(Bin(BinaryOp::Op::LT, Col("i"), Col("b")), {TypeId::INTEGER, {"1", "1", "1"}});
    Check(Bin(BinaryOp::Op::GTE, Col("x"), Col("i")), {TypeId::INTEGER, {"0", "0", "0"}});
    Check(Bin(BinaryOp::Op::EQ, Col("d"), Str("1995-03-15")), {TypeId::INTEGER, {"1", "0", "0"}});
    Check(Bin(BinaryOp::Op::NEQ, Col("s"), Str("abc")), {TypeId::INTEGER, {"1", "1", "0"}});
    // the date column against a date string
    Check(Bin(BinaryOp::Op::GT, Col("d"), Str("1995-01-01")), {TypeId::INTEGER, {"1", "0", "1"}});
}

TEST_F(ReferenceExpressionRowTest, Arithmetic) {
    Check(Bin(BinaryOp::Op::MUL, Col("x"), Bin(BinaryOp::Op::SUB, Int(1), Col("x"))), {TypeId::DECIMAL, {"0.19", "0.25", "0.19"}});
    Check(Bin(BinaryOp::Op::ADD, Col("i"), Col("b")), {TypeId::BIGINT, {"6", "17", "28"}});
    Check(Bin(BinaryOp::Op::DIV, Col("x"), Col("i")), {TypeId::DECIMAL, {"0.25", "0.25", "0.25"}});
    Check(Bin(BinaryOp::Op::SUB, Col("i"), Int(3)), {TypeId::INTEGER, {"-2", "-1", "0"}});
}

TEST_F(ReferenceExpressionRowTest, LikeAndLogic) {
    Check(Bin(BinaryOp::Op::LIKE, Col("s"), Str("PRO%")), {TypeId::INTEGER, {"1", "0", "0"}});
    Check(Bin(BinaryOp::Op::OR,
              Bin(BinaryOp::Op::AND,
                  Bin(BinaryOp::Op::GT, Col("i"), Int(0)),
                  Bin(BinaryOp::Op::LIKE, Col("s"), Str("%x"))),
              Bin(BinaryOp::Op::LT, Col("x"), Lit(Value(1.0)))),
          {TypeId::INTEGER, {"1", "1", "1"}});
    Check(Un(UnaryOp::Op::NOT, Bin(BinaryOp::Op::EQ, Col("i"), Int(2))), {TypeId::INTEGER, {"1", "0", "1"}});
}

TEST_F(ReferenceExpressionRowTest, NegateAndCase) {
    Check(Un(UnaryOp::Op::NEGATE, Col("i")), {TypeId::INTEGER, {"-1", "-2", "-3"}});
    Check(Un(UnaryOp::Op::NEGATE, Col("x")), {TypeId::DECIMAL, {"-0.25", "-0.5", "-0.75"}});

    auto with_else = std::make_unique<CaseExpression>();
    with_else->when_clauses.emplace_back(Bin(BinaryOp::Op::EQ, Col("i"), Int(1)), Col("x"));
    with_else->else_clause = Lit(Value(0.0));
    Check(std::move(with_else), {TypeId::DECIMAL, {"0.25", "0.0", "0.0"}});

    auto no_else = std::make_unique<CaseExpression>();
    no_else->when_clauses.emplace_back(Bin(BinaryOp::Op::EQ, Col("i"), Int(99)), Int(1));
    Check(std::move(no_else), {TypeId::INTEGER, {"0", "0", "0"}});
}

TEST_F(ReferenceExpressionRowTest, MissingNameThrows) {
    auto e = Col("zzz");
    EXPECT_THROW((void)EvaluateExpression(e.get(), tuples_[0], schema_), DatabaseException);
}

TEST_F(ReferenceExpressionRowTest, AggregateAndStarThrow) {
    auto sum = std::make_unique<Aggregate>();
    sum->func = Aggregate::Func::SUM;
    sum->arg = Col("i");
    EXPECT_THROW((void)EvaluateExpression(sum.get(), tuples_[0], schema_), DatabaseException);
    EXPECT_THROW((void)EvaluateExpression(std::make_unique<StarExpr>().get(), tuples_[0], schema_), DatabaseException);
}

}  // namespace shilmandb::reference
