#pragma once
// Shared by the planner tests and the parallel tests that check COUNT types:
// a sanctioned exception to per-file test helpers.

#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include "planner/plan_node.hpp"
#include "types/value.hpp"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shilmandb::test {

// The TypeId's name, as the dump prints it.
inline std::string TypeName(TypeId type) {
    switch (type) {
        case TypeId::INVALID: return "INVALID";
        case TypeId::INTEGER: return "INTEGER";
        case TypeId::BIGINT: return "BIGINT";
        case TypeId::DECIMAL: return "DECIMAL";
        case TypeId::VARCHAR: return "VARCHAR";
        case TypeId::DATE: return "DATE";
    }
    return "TYPE" + std::to_string(static_cast<int>(type));
}

// A value with its type, exact: doubles get all 17 digits.
inline std::string ValueText(const Value& v) {
    switch (v.type_) {
        case TypeId::INVALID: return "NULL";
        case TypeId::INTEGER: return "INTEGER:" + std::to_string(v.integer_);
        case TypeId::BIGINT: return "BIGINT:" + std::to_string(v.bigint_);
        case TypeId::DECIMAL: {
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.17g", v.decimal_);
            return std::string("DECIMAL:") + buf;
        }
        case TypeId::VARCHAR: return "VARCHAR:'" + v.varchar_ + "'";
        case TypeId::DATE: return "DATE:" + v.ToString();
    }
    return "?";
}

// The operator as SQL writes it.
inline std::string OpText(BinaryOp::Op op) {
    switch (op) {
        case BinaryOp::Op::EQ: return "=";
        case BinaryOp::Op::NEQ: return "<>";
        case BinaryOp::Op::LT: return "<";
        case BinaryOp::Op::GT: return ">";
        case BinaryOp::Op::LTE: return "<=";
        case BinaryOp::Op::GTE: return ">=";
        case BinaryOp::Op::AND: return "AND";
        case BinaryOp::Op::OR: return "OR";
        case BinaryOp::Op::ADD: return "+";
        case BinaryOp::Op::SUB: return "-";
        case BinaryOp::Op::MUL: return "*";
        case BinaryOp::Op::DIV: return "/";
        case BinaryOp::Op::LIKE: return "LIKE";
    }
    return "?";
}

// The aggregate function's SQL name.
inline std::string FuncText(Aggregate::Func func) {
    switch (func) {
        case Aggregate::Func::COUNT: return "COUNT";
        case Aggregate::Func::SUM: return "SUM";
        case Aggregate::Func::AVG: return "AVG";
        case Aggregate::Func::MIN: return "MIN";
        case Aggregate::Func::MAX: return "MAX";
        case Aggregate::Func::SUM_COUNTS: return "SUM_COUNTS";
    }
    return "?";
}

// An expression as text; a column shows its bound index after '@' ('@?' when unbound).
inline std::string ExprText(const Expression* expr) {
    if (expr == nullptr) return "none";
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            const auto* col = static_cast<const ColumnRef*>(expr);
            std::string out = col->table_name ? *col->table_name + "." : "";
            out += col->column_name + "@";
            out += col->bound_index ? std::to_string(*col->bound_index) : "?";
            return out;
        }
        case ExprType::LITERAL:
            return ValueText(static_cast<const Literal*>(expr)->value);
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return "(" + ExprText(bin->left.get()) + " " + OpText(bin->op) + " " + ExprText(bin->right.get()) + ")";
        }
        case ExprType::UNARY_OP: {
            const auto* un = static_cast<const UnaryOp*>(expr);
            const char* name = un->op == UnaryOp::Op::NOT ? "NOT" : "NEGATE";
            return std::string(name) + "(" + ExprText(un->operand.get()) + ")";
        }
        case ExprType::AGGREGATE: {
            const auto* agg = static_cast<const Aggregate*>(expr);
            return FuncText(agg->func) + "(" + (agg->distinct ? "DISTINCT " : "") + (agg->arg ? ExprText(agg->arg.get()) : "*") + ")";
        }
        case ExprType::STAR:
            return "*";
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            std::string out = "CASE";
            for (const auto& [cond, result] : ce->when_clauses) {
                out += " WHEN " + ExprText(cond.get()) + " THEN " + ExprText(result.get());
            }
            if (ce->else_clause) out += " ELSE " + ExprText(ce->else_clause.get());
            return out + " END";
        }
        case ExprType::IS_NULL: {
            const auto* null_test = static_cast<const NullTest*>(expr);
            return "(" + ExprText(null_test->operand.get()) + (null_test->negated ? " IS NOT NULL)" : " IS NULL)");
        }
        case ExprType::SUBQUERY: {
            // The query itself isn't printed.
            const auto* sub = static_cast<const SubqueryExpr*>(expr);
            switch (sub->kind) {
                case SubqueryExpr::Kind::SCALAR: return "SUBQUERY";
                case SubqueryExpr::Kind::EXISTS: return "EXISTS SUBQUERY";
                case SubqueryExpr::Kind::IN: return "(" + ExprText(sub->lhs.get()) + " IN SUBQUERY)";
                case SubqueryExpr::Kind::ANY: return "(" + ExprText(sub->lhs.get()) + " " + OpText(sub->op) + " ANY SUBQUERY)";
                case SubqueryExpr::Kind::ALL: return "(" + ExprText(sub->lhs.get()) + " " + OpText(sub->op) + " ALL SUBQUERY)";
            }
            return "SUBQUERY";
        }
        case ExprType::WINDOW: {
            // A frame isn't printed.
            const auto* call = static_cast<const WindowCall*>(expr);
            std::string out = call->func == WindowFunc::AGGREGATE ? FuncText(call->aggregate) : WindowFuncName(call->func);
            out += call->distinct ? "(DISTINCT " : "(";
            for (size_t i = 0; i < call->args.size(); ++i) out += (i ? ", " : "") + ExprText(call->args[i].get());
            out += call->star ? "*)" : ")";
            if (!call->has_over) return out;
            if (call->window) return out + " OVER " + *call->window;

            std::vector<std::string> parts;
            if (call->def.base) parts.push_back(*call->def.base);
            if (!call->def.partition_by.empty()) {
                std::string keys;
                for (const auto& key : call->def.partition_by) keys += (keys.empty() ? "" : ", ") + ExprText(key.get());
                parts.push_back("PARTITION BY " + keys);
            }
            if (!call->def.order_by.empty()) {
                std::string keys;
                for (const OrderByItem& item : call->def.order_by) {
                    keys += (keys.empty() ? "" : ", ") + ExprText(item.expr.get()) + (item.ascending ? "" : " DESC");
                    if (item.nulls_first) keys += *item.nulls_first ? " NULLS FIRST" : " NULLS LAST";
                }
                parts.push_back("ORDER BY " + keys);
            }
            std::string def;
            for (const std::string& part : parts) def += (def.empty() ? "" : " ") + part;
            return out + " OVER (" + def + ")";
        }
    }
    return "?";
}

// Expressions joined with ", ", or "none" for an empty list.
inline std::string ExprListText(const std::vector<std::unique_ptr<Expression>>& exprs) {
    if (exprs.empty()) return "none";
    std::string out;
    for (size_t i = 0; i < exprs.size(); ++i) out += (i ? ", " : "") + ExprText(exprs[i].get());
    return out;
}

// Sort keys joined with ", ", each with its direction, and where NULLs go when written.
inline std::string SortKeysText(const std::vector<OrderByItem>& items) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        out += (i ? ", " : "") + ExprText(items[i].expr.get()) + (items[i].ascending ? " ASC" : " DESC");
        if (items[i].nulls_first) out += *items[i].nulls_first ? " NULLS FIRST" : " NULLS LAST";
    }
    return out;
}

// Each column as "name TYPE", joined with ", ".
inline std::string SchemaText(const Schema& schema) {
    std::string out;
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        const Column& c = schema.GetColumn(i);
        out += (i ? ", " : "") + c.name + " " + TypeName(c.type);
    }
    return out;
}

// "all" when unset, else the listed column indexes.
inline std::string ReadColumnsText(const std::optional<std::vector<uint32_t>>& cols) {
    if (!cols) return "all";
    std::string out = "[";
    for (size_t i = 0; i < cols->size(); ++i) out += (i ? ", " : "") + std::to_string((*cols)[i]);
    return out + "]";
}

// An index scan bound, or "none" when open.
inline std::string KeyText(const std::optional<Value>& key) { return key ? ValueText(*key) : "none"; }

// A join's header: an inner join's name alone, any other's with its type,
// and " null_aware" and " null_safe" when set.
inline std::string JoinLine(const std::string& name, JoinType type, bool null_aware, bool null_safe) {
    std::string out = type == JoinType::INNER ? name : name + " " + JoinTypeName(type);
    if (null_aware) out += " null_aware";
    return null_safe ? out + " null_safe" : out;
}

// One node and its subtree: header, "| " detail lines, children two spaces deeper.
// An outer join's header names its type; an inner join's says nothing more.
inline void DumpNode(const PlanNode& node, int depth, std::string& out) {
    const std::string pad(static_cast<size_t>(depth) * 2, ' ');
    const auto line = [&](const std::string& text) { out += pad + text + "\n"; };
    const auto detail = [&](const std::string& key, const std::string& value) { line("| " + key + ": " + value); };

    switch (node.type) {
        case PlanNodeType::SEQ_SCAN: {
            const auto& n = static_cast<const SeqScanPlanNode&>(node);
            line("SeqScan " + n.table_name);
            detail("schema", SchemaText(n.output_schema));
            detail("read_columns", ReadColumnsText(n.read_columns));
            detail("skip_conjuncts", ExprListText(n.skip_conjuncts));
            break;
        }
        case PlanNodeType::INDEX_SCAN: {
            const auto& n = static_cast<const IndexScanPlanNode&>(node);
            line("IndexScan " + n.table_name + " " + n.index_name);
            detail("schema", SchemaText(n.output_schema));
            detail("low", KeyText(n.low_key));
            detail("high", KeyText(n.high_key));
            detail("read_columns", ReadColumnsText(n.read_columns));
            break;
        }
        case PlanNodeType::FILTER: {
            const auto& n = static_cast<const FilterPlanNode&>(node);
            line("Filter");
            detail("schema", SchemaText(n.output_schema));
            detail("predicate", ExprText(n.predicate.get()));
            break;
        }
        case PlanNodeType::HASH_JOIN: {
            const auto& n = static_cast<const HashJoinPlanNode&>(node);
            line(JoinLine("HashJoin", n.join_type, n.null_aware, n.null_safe_key));
            detail("schema", SchemaText(n.output_schema));
            detail("predicate", ExprText(n.join_predicate.get()));
            if (n.mark_null_predicate) detail("mark_null", ExprText(n.mark_null_predicate.get()));
            break;
        }
        case PlanNodeType::NESTED_LOOP_JOIN: {
            const auto& n = static_cast<const NestedLoopJoinPlanNode&>(node);
            line(JoinLine("NestedLoopJoin", n.join_type, n.null_aware, n.null_safe_key));
            detail("schema", SchemaText(n.output_schema));
            detail("predicate", ExprText(n.predicate.get()));
            if (n.mark_null_predicate) detail("mark_null", ExprText(n.mark_null_predicate.get()));
            break;
        }
        case PlanNodeType::SORT: {
            const auto& n = static_cast<const SortPlanNode&>(node);
            line("Sort");
            detail("schema", SchemaText(n.output_schema));
            const std::string keys = SortKeysText(n.order_by);
            detail("keys", keys.empty() ? "none" : keys);
            break;
        }
        case PlanNodeType::AGGREGATE: {
            const auto& n = static_cast<const AggregatePlanNode&>(node);
            line("Aggregate");
            detail("schema", SchemaText(n.output_schema));
            detail("group_by", ExprListText(n.group_by_exprs));
            std::string aggs;
            for (size_t i = 0; i < n.aggregate_funcs.size(); ++i) {
                const Expression* arg = i < n.aggregate_exprs.size() ? n.aggregate_exprs[i].get() : nullptr;
                aggs += (i ? ", " : "") + FuncText(n.aggregate_funcs[i]) + "(" + (arg ? ExprText(arg) : "*") + ")";
            }
            detail("aggregates", aggs.empty() ? "none" : aggs);
            break;
        }
        case PlanNodeType::PROJECTION: {
            const auto& n = static_cast<const ProjectionPlanNode&>(node);
            line("Projection");
            detail("schema", SchemaText(n.output_schema));
            detail("exprs", ExprListText(n.expressions));
            break;
        }
        case PlanNodeType::LIMIT: {
            const auto& n = static_cast<const LimitPlanNode&>(node);
            line("Limit");
            detail("schema", SchemaText(n.output_schema));
            detail("limit", n.no_limit ? "ALL" : std::to_string(n.limit));
            if (n.offset != 0) detail("offset", std::to_string(n.offset));
            break;
        }
        case PlanNodeType::DISTINCT_ON: {
            const auto& n = static_cast<const DistinctOnPlanNode&>(node);
            line("DistinctOn");
            detail("schema", SchemaText(n.output_schema));
            detail("keys", ExprListText(n.on_exprs));
            break;
        }
        case PlanNodeType::VALUES: {
            const auto& n = static_cast<const ValuesPlanNode&>(node);
            line("Values");
            detail("schema", SchemaText(n.output_schema));
            detail("rows", std::to_string(n.rows.size()));
            for (const auto& row : n.rows) {
                if (!row.empty()) detail("row", ExprListText(row));
            }
            break;
        }
        case PlanNodeType::MATERIALIZE: {
            const auto& n = static_cast<const MaterializePlanNode&>(node);
            line("Materialize " + n.name);
            detail("schema", SchemaText(n.output_schema));
            break;
        }
        case PlanNodeType::CTE_SCAN: {
            const auto& n = static_cast<const CteScanPlanNode&>(node);
            line("CteScan " + n.name);
            detail("schema", SchemaText(n.output_schema));
            break;
        }
        case PlanNodeType::WINDOW: {
            // A call shows how many of the sort keys are its own when it isn't all of them.
            const auto& n = static_cast<const WindowPlanNode&>(node);
            std::string calls;
            for (const WindowPlanNode::Call& call : n.calls) {
                calls += calls.empty() ? "" : ", ";
                calls += call.func == WindowFunc::AGGREGATE ? FuncText(call.aggregate) : WindowFuncName(call.func);
                calls += "(" + (call.args.empty() ? "" : ExprListText(call.args)) + ")";
                if (call.order_keys != n.order_by.size()) calls += " by " + std::to_string(call.order_keys);
                if (call.flags_default) calls += " flagged";
            }
            line("Window partition=[" + (n.partition_by.empty() ? "" : ExprListText(n.partition_by)) + "] order=[" + SortKeysText(n.order_by) + "] calls=[" + calls + "]");
            detail("schema", SchemaText(n.output_schema));
            break;
        }
        case PlanNodeType::SET_OP: {
            const auto& n = static_cast<const SetOpPlanNode&>(node);
            const char* kind = n.kind == SetOpKind::UNION ? "UNION" : n.kind == SetOpKind::INTERSECT ? "INTERSECT" : "EXCEPT";
            line(std::string("SetOp ") + kind + (n.all ? " ALL" : ""));
            detail("schema", SchemaText(n.output_schema));
            break;
        }
        default:
            line("Unknown node type " + std::to_string(static_cast<int>(node.type)));
            break;
    }
    for (const auto& child : node.children) DumpNode(*child, depth + 1, out);
}

// The whole plan as text: shape, tables, indexes, keys, columns and expressions; never estimates.
[[nodiscard]] inline std::string DumpPlan(const PlanNode& root) {
    std::string out;
    DumpNode(root, 0, out);
    return out;
}

// The type a parallel plan gives expr over schema, whose counts columns are BIGINT there.
// Mirrors the planner's ResolveExprType, early returns included, but leaves an all-NULL type INVALID.
[[nodiscard]] inline TypeId ParallelExprType(const Expression* expr, const Schema& schema, const std::vector<bool>& counts) {
    if (const auto* col = dynamic_cast<const ColumnRef*>(expr)) {
        for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) {
            if (schema.GetColumn(c).name != col->column_name) continue;
            return c < counts.size() && counts[c] ? TypeId::BIGINT : schema.GetColumn(c).type;
        }
        return TypeId::INTEGER;
    }
    if (const auto* lit = dynamic_cast<const Literal*>(expr)) return lit->value.type_;
    if (const auto* agg = dynamic_cast<const Aggregate*>(expr)) {
        switch (agg->func) {
            case Aggregate::Func::COUNT:
            case Aggregate::Func::SUM_COUNTS: return TypeId::BIGINT;
            case Aggregate::Func::SUM:
            case Aggregate::Func::AVG: return TypeId::DECIMAL;
            case Aggregate::Func::MIN:
            case Aggregate::Func::MAX: return agg->arg ? ParallelExprType(agg->arg.get(), schema, counts) : TypeId::INTEGER;
        }
    }
    if (const auto* ce = dynamic_cast<const CaseExpression*>(expr)) {
        if (ce->when_clauses.empty()) return TypeId::INTEGER;
        // NULL branches take the others' type. A branch that can't merge
        // gives the first typed branch's type, ELSE unread.
        TypeId first = TypeId::INVALID;
        TypeId resolved = TypeId::INVALID;
        for (const auto& branch : ce->when_clauses) {
            const TypeId t = ParallelExprType(branch.second.get(), schema, counts);
            if (t == TypeId::INVALID) continue;
            if (resolved == TypeId::INVALID) {
                first = resolved = t;
                continue;
            }
            const TypeId merged = CommonType(resolved, t);
            if (merged == TypeId::INVALID) return first;
            resolved = merged;
        }
        if (ce->else_clause) {
            const TypeId t = ParallelExprType(ce->else_clause.get(), schema, counts);
            const TypeId merged = resolved == TypeId::INVALID ? t : CommonType(resolved, t);
            if (merged != TypeId::INVALID) resolved = merged;
        }
        return resolved;
    }
    if (const auto* bin = dynamic_cast<const BinaryOp*>(expr)) {
        using Op = BinaryOp::Op;
        switch (bin->op) {
            case Op::EQ: case Op::NEQ: case Op::LT: case Op::GT:
            case Op::LTE: case Op::GTE: case Op::AND: case Op::OR:
            case Op::LIKE:
                return TypeId::INTEGER;
            case Op::ADD: case Op::SUB: case Op::MUL: case Op::DIV: {
                const TypeId lt = ParallelExprType(bin->left.get(), schema, counts);
                const TypeId rt = ParallelExprType(bin->right.get(), schema, counts);
                if (lt == TypeId::INVALID || rt == TypeId::INVALID) return lt == TypeId::INVALID ? rt : lt;
                const TypeId merged = CommonType(lt, rt);
                return merged == TypeId::INVALID ? lt : merged;
            }
        }
    }
    if (const auto* un = dynamic_cast<const UnaryOp*>(expr)) {
        if (un->op == UnaryOp::Op::NOT) return TypeId::INTEGER;
        return ParallelExprType(un->operand.get(), schema, counts);
    }
    return TypeId::INTEGER;
}

// True when expr comes from a COUNT column: INTEGER today, BIGINT in a parallel plan.
[[nodiscard]] inline bool ComputesFromCount(const Expression* expr, TypeId today, const Schema& schema, const std::vector<bool>& counts) {
    return today == TypeId::INTEGER && ParallelExprType(expr, schema, counts) == TypeId::BIGINT;
}

// One node's COUNT columns, given each child's: an aggregate's COUNTs and the INTEGER
// columns above that come from one. Parallel plans type these BIGINT.
[[nodiscard]] inline std::vector<bool> NodeCountColumns(const PlanNode& node, const std::vector<std::vector<bool>>& below) {
    const uint32_t width = node.output_schema.GetColumnCount();
    std::vector<bool> counts(width, false);
    switch (node.type) {
        case PlanNodeType::AGGREGATE: {
            // The aggregates are the last columns; a GROUP BY expression gets none.
            const auto& agg = static_cast<const AggregatePlanNode&>(node);
            const size_t funcs = agg.aggregate_funcs.size();
            const size_t first = width >= funcs ? width - funcs : 0;
            for (size_t i = 0; i < funcs && first + i < width; ++i) {
                counts[first + i] = agg.aggregate_funcs[i] == Aggregate::Func::COUNT;
            }
            break;
        }
        case PlanNodeType::PROJECTION: {
            const auto& proj = static_cast<const ProjectionPlanNode&>(node);
            const Schema& in = node.children[0]->output_schema;
            for (uint32_t c = 0; c < width && c < proj.expressions.size(); ++c) {
                counts[c] = ComputesFromCount(proj.expressions[c].get(), node.output_schema.GetColumn(c).type, in, below[0]);
            }
            break;
        }
        case PlanNodeType::FILTER:
        case PlanNodeType::SORT:
        case PlanNodeType::LIMIT:
        case PlanNodeType::DISTINCT_ON:
            counts = below[0];
            break;
        case PlanNodeType::HASH_JOIN:
        case PlanNodeType::NESTED_LOOP_JOIN:
            counts = below[0];
            counts.insert(counts.end(), below[1].begin(), below[1].end());
            break;
        case PlanNodeType::MATERIALIZE:
            counts = below[1];
            break;
        default:
            break;
    }
    counts.resize(width, false);
    for (uint32_t c = 0; c < width; ++c) counts[c] = counts[c] && node.output_schema.GetColumn(c).type == TypeId::INTEGER;
    return counts;
}

// Output columns a parallel plan types BIGINT, in the reference's plan (COUNT as INTEGER).
[[nodiscard]] inline std::vector<bool> CountColumns(const PlanNode& node) {
    std::vector<std::vector<bool>> below;
    for (const auto& child : node.children) below.push_back(CountColumns(*child));
    return NodeCountColumns(node, below);
}

// Retypes node and its subtree's COUNT columns BIGINT; adds how many to retyped.
inline std::vector<bool> RetypeCountColumns(PlanNode& node, size_t& retyped) {
    std::vector<std::vector<bool>> below;
    for (auto& child : node.children) below.push_back(RetypeCountColumns(*child, retyped));
    const std::vector<bool> counts = NodeCountColumns(node, below);
    std::vector<Column> columns = node.output_schema.GetColumns();
    for (size_t c = 0; c < columns.size(); ++c) {
        if (!counts[c]) continue;
        columns[c] = Column(columns[c].name, TypeId::BIGINT);
        ++retyped;
    }
    node.output_schema = Schema(std::move(columns));
    return counts;
}

// Gives the reference's plan the types a parallel plan has.
// Returns how many columns it retyped, across every node.
inline size_t RetypeCountColumns(PlanNode& root) {
    size_t retyped = 0;
    (void)RetypeCountColumns(root, retyped);
    return retyped;
}

}  // namespace shilmandb::test
