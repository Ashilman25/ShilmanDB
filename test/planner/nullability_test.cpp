#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include "planner/nullability.hpp"
#include "types/value.hpp"

namespace shilmandb {
namespace {

using Op = BinaryOp::Op;
using ExprPtr = std::unique_ptr<Expression>;

// a can't be NULL, b can.
Schema Input() { return Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER, true)}); }

// A column ref, bound to a position when one is given.
ExprPtr Col(const std::string& name, std::optional<uint32_t> bound = std::nullopt) {
    auto c = std::make_unique<ColumnRef>();
    c->column_name = name;
    c->bound_index = bound;
    return c;
}

ExprPtr Int(int32_t v) {
    auto l = std::make_unique<Literal>();
    l->value = Value(v);
    return l;
}

ExprPtr Null() { return std::make_unique<Literal>(); }

ExprPtr Bin(Op op, ExprPtr l, ExprPtr r) {
    auto b = std::make_unique<BinaryOp>();
    b->op = op;
    b->left = std::move(l);
    b->right = std::move(r);
    return b;
}

ExprPtr Unary(UnaryOp::Op op, ExprPtr operand) {
    auto u = std::make_unique<UnaryOp>();
    u->op = op;
    u->operand = std::move(operand);
    return u;
}

ExprPtr IsNull(ExprPtr operand, bool negated = false) {
    auto n = std::make_unique<NullTest>();
    n->operand = std::move(operand);
    n->negated = negated;
    return n;
}

// CASE WHEN a > 1 THEN then_expr [ELSE else_expr] END
ExprPtr Case(ExprPtr then_expr, ExprPtr else_expr) {
    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::GT, Col("a"), Int(1)), std::move(then_expr));
    c->else_clause = std::move(else_expr);
    return c;
}

ExprPtr Agg(Aggregate::Func func, ExprPtr arg) {
    auto a = std::make_unique<Aggregate>();
    a->func = func;
    a->arg = std::move(arg);
    return a;
}

bool May(const ExprPtr& e, bool global = false) { return MayBeNull(*e, Input(), global); }

}  // namespace

TEST(NullabilityTest, ColumnsFollowTheSchema) {
    // Bound columns read their position; unbound ones the first column with their name.
    EXPECT_FALSE(May(Col("a", 0)));
    EXPECT_TRUE(May(Col("b", 1)));
    EXPECT_FALSE(May(Col("a")));
    EXPECT_TRUE(May(Col("b")));
    EXPECT_FALSE(May(Int(3)));
    EXPECT_TRUE(May(Null()));

    // Any operand that may be NULL makes the whole expression so.
    EXPECT_FALSE(May(Bin(Op::ADD, Col("a"), Int(1))));
    EXPECT_TRUE(May(Bin(Op::ADD, Col("a"), Col("b"))));
    EXPECT_TRUE(May(Bin(Op::MUL, Null(), Col("a"))));
    EXPECT_FALSE(May(Bin(Op::EQ, Col("a"), Int(1))));
    EXPECT_TRUE(May(Bin(Op::LT, Col("b"), Int(1))));
    EXPECT_TRUE(May(Bin(Op::EQ, Col("a"), Null())));
    EXPECT_TRUE(May(Bin(Op::LIKE, Col("b"), Int(1))));
    EXPECT_FALSE(May(Bin(Op::AND, Bin(Op::EQ, Col("a"), Int(1)), Bin(Op::GT, Col("a"), Int(0)))));
    EXPECT_TRUE(May(Bin(Op::OR, Bin(Op::EQ, Col("a"), Int(1)), Bin(Op::GT, Col("b"), Int(0)))));
    EXPECT_FALSE(May(Unary(UnaryOp::Op::NOT, Bin(Op::EQ, Col("a"), Int(1)))));
    EXPECT_TRUE(May(Unary(UnaryOp::Op::NOT, Bin(Op::EQ, Col("b"), Int(1)))));
    EXPECT_FALSE(May(Unary(UnaryOp::Op::NEGATE, Col("a"))));
    EXPECT_TRUE(May(Unary(UnaryOp::Op::NEGATE, Col("b"))));
}

TEST(NullabilityTest, CaseWithoutElseMayBeNull) {
    EXPECT_TRUE(May(Case(Col("a"), nullptr)));
    EXPECT_FALSE(May(Case(Col("a"), Int(0))));
    EXPECT_TRUE(May(Case(Col("a"), Col("b"))));
    EXPECT_TRUE(May(Case(Col("b"), Int(0))));
    EXPECT_TRUE(May(Case(Null(), Col("a"))));

    // A condition that may be NULL only falls through to the next branch.
    auto nullable_condition = std::make_unique<CaseExpression>();
    nullable_condition->when_clauses.emplace_back(Bin(Op::GT, Col("b"), Int(1)), Int(1));
    nullable_condition->else_clause = Int(0);
    EXPECT_FALSE(MayBeNull(*nullable_condition, Input()));
}

TEST(NullabilityTest, IsNullNeverNull) {
    EXPECT_FALSE(May(IsNull(Col("b"))));
    EXPECT_FALSE(May(IsNull(Col("b"), true)));
    EXPECT_FALSE(May(IsNull(Null())));
    EXPECT_FALSE(May(IsNull(Null(), true)));
    EXPECT_FALSE(May(Unary(UnaryOp::Op::NOT, IsNull(Col("b")))));
    EXPECT_TRUE(May(Bin(Op::AND, IsNull(Col("b")), Bin(Op::EQ, Col("b"), Int(1)))));
}

TEST(NullabilityTest, GlobalSumMayBeNullGroupedCountNot) {
    using Func = Aggregate::Func;
    // COUNT never is, grouped or global, of any argument.
    for (const bool global : {false, true}) {
        EXPECT_FALSE(May(Agg(Func::COUNT, nullptr), global));
        EXPECT_FALSE(May(Agg(Func::COUNT, Col("a")), global));
        EXPECT_FALSE(May(Agg(Func::COUNT, Col("b")), global));
    }

    // The others may be when global (empty input) or when their argument may be.
    for (const Func func : {Func::SUM, Func::AVG, Func::MIN, Func::MAX}) {
        EXPECT_TRUE(May(Agg(func, Col("a")), true));
        EXPECT_FALSE(May(Agg(func, Col("a")), false));
        EXPECT_TRUE(May(Agg(func, Col("b")), false));
        EXPECT_TRUE(May(Agg(func, Bin(Op::ADD, Col("a"), Col("b"))), false));
        EXPECT_FALSE(May(Agg(func, Case(Col("a"), Int(0))), false));
        EXPECT_TRUE(May(Agg(func, Case(Col("a"), nullptr)), false));
    }

    // Above an aggregate, the flag carries into what's computed from it.
    EXPECT_TRUE(May(Bin(Op::DIV, Agg(Func::SUM, Col("a")), Agg(Func::COUNT, nullptr)), true));
    EXPECT_FALSE(May(Bin(Op::DIV, Agg(Func::SUM, Col("a")), Agg(Func::COUNT, nullptr)), false));
    EXPECT_FALSE(May(IsNull(Agg(Func::SUM, Col("a"))), true));
}

}  // namespace shilmandb
