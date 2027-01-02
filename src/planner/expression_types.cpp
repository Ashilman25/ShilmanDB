#include "planner/expression_types.hpp"

#include "planner/name_resolver.hpp"

#include <vector>

namespace shilmandb {

auto ResolveTypeOrUnknown(const Expression* expr, const Schema& schema) -> TypeId {
    if (const auto* col = dynamic_cast<const ColumnRef*>(expr)) {
        for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
            const Column& column = schema.GetColumn(i);
            if (col->column_id != 0 ? column.id == col->column_id : column.name == col->column_name) return column.type;
        }
        return TypeId::INTEGER;
    }
    
    if (const auto* lit = dynamic_cast<const Literal*>(expr)) {
        return lit->value.type_;  // INVALID for NULL
    }
    if (const auto* agg = dynamic_cast<const Aggregate*>(expr)) {
        switch (agg->func) {
            case Aggregate::Func::COUNT:
            case Aggregate::Func::SUM_COUNTS:
                return TypeId::BIGINT;
            case Aggregate::Func::SUM:
                return TypeId::DECIMAL;
            case Aggregate::Func::AVG:
                return TypeId::DECIMAL;
            case Aggregate::Func::MIN:
            case Aggregate::Func::MAX:
                return agg->arg ? ResolveTypeOrUnknown(agg->arg.get(), schema) : TypeId::INTEGER;
        }
    }
    if (const auto* ce = dynamic_cast<const CaseExpression*>(expr)) {
        if (ce->when_clauses.empty()) return TypeId::INTEGER;  // guarded by parser

        // A NULL branch takes the other branches' type.
        TypeId resolved = TypeId::INVALID;
        TypeId first = TypeId::INVALID;
        for (const auto& branch : ce->when_clauses) {
            const TypeId t = ResolveTypeOrUnknown(branch.second.get(), schema);
            if (t == TypeId::INVALID) continue;
            if (resolved == TypeId::INVALID) {
                resolved = first = t;
                continue;
            }
            const TypeId merged = CommonType(resolved, t);
            if (merged == TypeId::INVALID) return first;
            resolved = merged;
        }

        if (ce->else_clause) {
            const TypeId t = ResolveTypeOrUnknown(ce->else_clause.get(), schema);
            if (resolved == TypeId::INVALID) {
                resolved = t;
            } else if (t != TypeId::INVALID) {
                const TypeId merged = CommonType(resolved, t);
                if (merged != TypeId::INVALID) resolved = merged;
            }
        }
        return resolved;
    }
    if (const auto* bin = dynamic_cast<const BinaryOp*>(expr)) {
        using Op = BinaryOp::Op;
        switch (bin->op) {
            case Op::EQ: case Op::NEQ: case Op::LT: case Op::GT:
            case Op::LTE: case Op::GTE: case Op::AND: case Op::OR:
            case Op::LIKE:
                return TypeId::INTEGER;  // boolean result
            case Op::ADD: case Op::SUB: case Op::MUL: case Op::DIV: {
                auto lt = ResolveTypeOrUnknown(bin->left.get(), schema);
                auto rt = ResolveTypeOrUnknown(bin->right.get(), schema);
                if (lt == TypeId::INVALID) return rt;
                if (rt == TypeId::INVALID) return lt;
                auto merged = CommonType(lt, rt);
                return merged == TypeId::INVALID ? lt : merged;
            }
        }
    }
    if (const auto* un = dynamic_cast<const UnaryOp*>(expr)) {
        if (un->op == UnaryOp::Op::NOT) return TypeId::INTEGER;
        return ResolveTypeOrUnknown(un->operand.get(), schema);
    }
    if (dynamic_cast<const NullTest*>(expr) != nullptr) {
        return TypeId::INTEGER;  // boolean result
    }
    if (const auto* call = dynamic_cast<const WindowCall*>(expr)) return WindowCallType(*call, schema);
    return TypeId::INTEGER;
}

auto ResolveExprType(const Expression* expr, const Schema& schema) -> TypeId {
    const TypeId type = ResolveTypeOrUnknown(expr, schema);
    return type == TypeId::INVALID ? TypeId::VARCHAR : type;
}

TypeId AggregateType(Aggregate::Func func, const Expression* arg, const Schema& input) {
    switch (func) {
        case Aggregate::Func::COUNT:
        case Aggregate::Func::SUM_COUNTS:
            return TypeId::BIGINT;
        case Aggregate::Func::SUM:
        case Aggregate::Func::AVG:
            return TypeId::DECIMAL;
        case Aggregate::Func::MIN:
        case Aggregate::Func::MAX:
            return arg ? ResolveExprType(arg, input) : TypeId::INTEGER;
    }
    return TypeId::INTEGER;
}

TypeId WindowCallType(const WindowCall& call, const Schema& input) {
    const Expression* arg = call.args.empty() ? nullptr : call.args.front().get();
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
            return TypeId::BIGINT;
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST:
            return TypeId::DECIMAL;
        case WindowFunc::NTILE:
            return TypeId::INTEGER;
        case WindowFunc::AGGREGATE:
            return AggregateType(call.aggregate, arg, input);
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE:
            break;
    }
    std::vector<TypeId> types;
    for (const auto& a : call.args) types.push_back(ResolveTypeOrUnknown(a.get(), input));
    return WindowValueType(types, TypeId::INVALID, [](TypeId value, TypeId otherwise) {
        const TypeId common = CommonType(value, otherwise);
        return common == TypeId::INVALID ? value : common;
    });
}

}  // namespace shilmandb
