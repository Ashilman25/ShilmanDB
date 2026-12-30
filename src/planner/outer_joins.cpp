#include "planner/outer_joins.hpp"

namespace shilmandb {

// Every answer leans toward "no": a wrong yes would turn an outer join inner.

bool NullWhenNull(const Expression& e, const InSide& in_side) {
    switch (e.type) {
        case ExprType::COLUMN_REF:
            return in_side(static_cast<const ColumnRef&>(e));
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(e);
            // AND and OR can be decided by their other side.
            if (bin.op == BinaryOp::Op::AND || bin.op == BinaryOp::Op::OR) return false;
            return (bin.left && NullWhenNull(*bin.left, in_side)) || (bin.right && NullWhenNull(*bin.right, in_side));
        }
        case ExprType::UNARY_OP: {
            const auto& un = static_cast<const UnaryOp&>(e);
            return un.op == UnaryOp::Op::NEGATE && un.operand && NullWhenNull(*un.operand, in_side);
        }
        case ExprType::LITERAL:
        case ExprType::AGGREGATE:
        case ExprType::STAR:
        case ExprType::CASE:
        case ExprType::IS_NULL:
        case ExprType::SUBQUERY:  // over no rows it can be false whatever its operand is
        case ExprType::WINDOW:    // it reads other rows, which may hold values
            return false;
    }
    return false;
}

bool IsStrictFor(const Expression& term, const InSide& in_side) {
    switch (term.type) {
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(term);
            if (bin.op == BinaryOp::Op::AND) {
                return (bin.left && IsStrictFor(*bin.left, in_side)) || (bin.right && IsStrictFor(*bin.right, in_side));
            }
            if (bin.op == BinaryOp::Op::OR) {
                return bin.left && bin.right && IsStrictFor(*bin.left, in_side) && IsStrictFor(*bin.right, in_side);
            }
            return NullWhenNull(term, in_side);
        }
        case ExprType::UNARY_OP: {
            const auto& un = static_cast<const UnaryOp&>(term);
            if (un.op == UnaryOp::Op::NOT) return un.operand && NullWhenNull(*un.operand, in_side);
            return NullWhenNull(term, in_side);
        }
        case ExprType::COLUMN_REF:
            return NullWhenNull(term, in_side);
        case ExprType::IS_NULL: {
            // x IS NOT NULL is false when x is NULL; x IS NULL is true then.
            const auto& t = static_cast<const NullTest&>(term);
            return t.negated && t.operand && NullWhenNull(*t.operand, in_side);
        }
        case ExprType::LITERAL:
        case ExprType::AGGREGATE:
        case ExprType::STAR:
        case ExprType::CASE:
        case ExprType::SUBQUERY:
        case ExprType::WINDOW:
            return false;
    }
    return false;
}

}  // namespace shilmandb
