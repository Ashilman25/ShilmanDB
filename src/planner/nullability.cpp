#include "planner/nullability.hpp"

namespace shilmandb {

namespace {

// Bound columns read their position; unbound ones their id's column,
// else the first column with their name.
bool ColumnMayBeNull(const ColumnRef& col, const Schema& input) {
    const auto& columns = input.GetColumns();
    if (col.bound_index) return *col.bound_index < columns.size() && columns[*col.bound_index].nullable;
    for (const auto& column : columns) {
        const bool match = col.column_id != 0 ? column.id == col.column_id : column.name == col.column_name;
        if (match) return column.nullable;
    }
    // An enclosing query's column this input doesn't hold may be NULL; an unknown name never runs.
    return col.outer_level > 0;
}

}  // namespace

bool AggregateMayBeNull(Aggregate::Func func, const Expression* arg, const Schema& input, bool global_aggregate) {
    if (func == Aggregate::Func::COUNT || func == Aggregate::Func::SUM_COUNTS) return false;
    return global_aggregate || (arg != nullptr && MayBeNull(*arg, input, global_aggregate));
}

bool WindowMayBeNull(const WindowCall& call, const Schema& input) {
    const auto value_may = [&] { return call.args.empty() || MayBeNull(*call.args.front(), input); };
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST:
            return false;
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
        case WindowFunc::NTH_VALUE:
            return true;
        case WindowFunc::NTILE:
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
            return value_may();
        case WindowFunc::AGGREGATE:
            return call.aggregate != Aggregate::Func::COUNT && value_may();
    }
    return true;
}

bool MayBeNull(const Expression& expr, const Schema& input, bool global_aggregate) {
    const auto may = [&](const Expression* e) { return e != nullptr && MayBeNull(*e, input, global_aggregate); };

    switch (expr.type) {
        case ExprType::COLUMN_REF:
            return ColumnMayBeNull(static_cast<const ColumnRef&>(expr), input);
        case ExprType::LITERAL:
            return static_cast<const Literal&>(expr).value.IsNull();
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(expr);
            return may(bin.left.get()) || may(bin.right.get());
        }
        case ExprType::UNARY_OP:
            return may(static_cast<const UnaryOp&>(expr).operand.get());
        case ExprType::IS_NULL:
            return false;
        case ExprType::AGGREGATE: {
            const auto& agg = static_cast<const Aggregate&>(expr);
            return AggregateMayBeNull(agg.func, agg.arg.get(), input, global_aggregate);
        }
        case ExprType::CASE: {
            // A row no branch takes gives NULL when there's no ELSE.
            const auto& c = static_cast<const CaseExpression&>(expr);
            if (c.else_clause == nullptr || may(c.else_clause.get())) return true;
            for (const auto& branch : c.when_clauses) {
                if (may(branch.second.get())) return true;
            }
            return false;
        }
        case ExprType::STAR:
            return false;
        case ExprType::SUBQUERY:
            // EXISTS is TRUE or FALSE; a scalar over no rows, or IN / ANY / ALL meeting a NULL, is NULL.
            return static_cast<const SubqueryExpr&>(expr).kind != SubqueryExpr::Kind::EXISTS;
        case ExprType::WINDOW:
            return WindowMayBeNull(static_cast<const WindowCall&>(expr), input);
    }
    return false;
}

}  // namespace shilmandb
