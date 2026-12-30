#include "planner/windows.hpp"

#include "common/exception.hpp"
#include "planner/expression_types.hpp"
#include "planner/name_resolver.hpp"
#include "planner/nullability.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace shilmandb {

namespace {

bool IsNullLiteral(const Expression& expr) {
    return expr.type == ExprType::LITERAL && static_cast<const Literal&>(expr).value.IsNull();
}

// CASE WHEN flag = 1 THEN otherwise ELSE value END
std::unique_ptr<Expression> ValueOrDefault(const Column& flag, std::unique_ptr<Expression> otherwise, std::unique_ptr<Expression> value) {
    auto one = std::make_unique<Literal>();
    one->value = Value(1);
    auto used = std::make_unique<BinaryOp>();
    used->op = BinaryOp::Op::EQ;
    used->left = ReferTo(flag.name, flag.id);
    used->right = std::move(one);

    auto out = std::make_unique<CaseExpression>();
    out->when_clauses.emplace_back(std::move(used), std::move(otherwise));
    out->else_clause = std::move(value);
    return out;
}

// The argument that counts rows or buckets, for the functions that take one.
std::unique_ptr<Expression>* CountOf(WindowCall& call) {
    const bool second = call.func == WindowFunc::LAG || call.func == WindowFunc::LEAD || call.func == WindowFunc::NTH_VALUE;
    const size_t at = second ? 1 : 0;
    if ((!second && call.func != WindowFunc::NTILE) || call.args.size() <= at) return nullptr;
    return &call.args[at];
}

// 0 + NULL: a NULL literal takes its type from what it meets, and a count must be an INTEGER.
std::unique_ptr<Expression> IntegerNull() {
    auto zero = std::make_unique<Literal>();
    zero->value = Value(0);
    auto sum = std::make_unique<BinaryOp>();
    sum->op = BinaryOp::Op::ADD;
    sum->left = std::move(zero);
    sum->right = std::make_unique<Literal>();
    return sum;
}

// The call's place in windows, added with a fresh column when no equal call is there.
size_t PlaceOf(std::unique_ptr<WindowCall> call, LevelWindows& windows, const Schema& input, uint32_t& next_id) {
    for (size_t i = 0; i < windows.calls.size(); ++i) {
        if (ExpressionEquals(windows.calls[i].get(), call.get())) return i;
    }
    windows.columns.emplace_back(DeriveColumnName(call.get()), ResolveExprType(call.get(), input), MayBeNull(*call, input));
    windows.columns.back().id = next_id++;
    windows.flags.emplace_back("use_default", TypeId::INTEGER);
    windows.calls.push_back(std::move(call));
    return windows.calls.size() - 1;
}

// The same rows together: every key of one is a key of the other.
bool SamePartitions(const WindowDef& a, const WindowDef& b) {
    const auto holds = [](const WindowDef& def, const std::unique_ptr<Expression>& key) {
        return std::any_of(def.partition_by.begin(), def.partition_by.end(), [&](const auto& other) { return ExpressionEquals(other.get(), key.get()); });
    };
    return std::all_of(a.partition_by.begin(), a.partition_by.end(), [&](const auto& key) { return holds(b, key); }) && std::all_of(b.partition_by.begin(), b.partition_by.end(), [&](const auto& key) { return holds(a, key); });
}

// True when one sort serves both: the shorter ORDER BY starts the longer.
bool SameSort(const WindowDef& a, const WindowDef& b) {
    const auto nulls_first = [](const OrderByItem& item) { return item.nulls_first.value_or(!item.ascending); };
    const size_t shared = std::min(a.order_by.size(), b.order_by.size());
    return std::equal(a.order_by.begin(), a.order_by.begin() + static_cast<std::ptrdiff_t>(shared), b.order_by.begin(), [&](const OrderByItem& x, const OrderByItem& y) {
        return x.ascending == y.ascending && nulls_first(x) == nulls_first(y) && ExpressionEquals(x.expr.get(), y.expr.get());
    });
}

// Adds columns to the partition keys of each window call in expr at its own level.
void AddPartitions(Expression* expr, const std::vector<const ColumnRef*>& columns) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::WINDOW: {
            // No window sits inside another's parts.
            auto& keys = static_cast<WindowCall&>(*expr).def.partition_by;
            for (const ColumnRef* column : columns) {
                const bool there = std::any_of(keys.begin(), keys.end(), [&](const auto& key) { return ExpressionEquals(key.get(), column); });
                if (!there) keys.push_back(ReferTo(column->column_name, column->column_id));
            }
            return;
        }
        case ExprType::BINARY_OP:
            AddPartitions(static_cast<BinaryOp&>(*expr).left.get(), columns);
            AddPartitions(static_cast<BinaryOp&>(*expr).right.get(), columns);
            return;
        case ExprType::UNARY_OP:
            AddPartitions(static_cast<UnaryOp&>(*expr).operand.get(), columns);
            return;
        case ExprType::IS_NULL:
            AddPartitions(static_cast<NullTest&>(*expr).operand.get(), columns);
            return;
        case ExprType::CASE: {
            auto& ce = static_cast<CaseExpression&>(*expr);
            for (auto& [cond, result] : ce.when_clauses) {
                AddPartitions(cond.get(), columns);
                AddPartitions(result.get(), columns);
            }
            AddPartitions(ce.else_clause.get(), columns);
            return;
        }
        case ExprType::SUBQUERY:
            // Its query's windows are that query's own.
            AddPartitions(static_cast<SubqueryExpr&>(*expr).lhs.get(), columns);
            return;
        case ExprType::AGGREGATE:
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

// Calls one node computes, and the one of them with the longest ORDER BY.
struct SharedSort {
    std::vector<size_t> calls;
    size_t longest;
};

}  // namespace

void ExtractWindows(std::unique_ptr<Expression>& expr, LevelWindows& windows, const Schema& input, uint32_t& next_id) {
    if (!expr) return;
    const auto extract = [&](std::unique_ptr<Expression>& part) { ExtractWindows(part, windows, input, next_id); };
    switch (expr->type) {
        case ExprType::WINDOW: {
            std::unique_ptr<WindowCall> call(static_cast<WindowCall*>(expr.release()));
            std::unique_ptr<Expression> otherwise;
            if ((call->func == WindowFunc::LAG || call->func == WindowFunc::LEAD) && call->args.size() == 3) {
                otherwise = std::move(call->args.back());
                call->args.pop_back();
            }
            if (auto* count = CountOf(*call); count != nullptr && IsNullLiteral(**count)) *count = IntegerNull();
            const bool untyped = otherwise && IsNullLiteral(*call->args.front());
            const size_t i = PlaceOf(std::move(call), windows, input, next_id);
            expr = ReferTo(windows.columns[i].name, windows.columns[i].id);
            if (!otherwise) return;
            // An untyped NULL's column is text, and calls with other defaults may share it. So
            // I write the NULL itself, which takes this default's type.
            if (untyped) expr = std::make_unique<Literal>();
            if (windows.flags[i].id == 0) windows.flags[i].id = next_id++;
            expr = ValueOrDefault(windows.flags[i], std::move(otherwise), std::move(expr));
            return;
        }
        case ExprType::BINARY_OP: {
            auto& bin = static_cast<BinaryOp&>(*expr);
            extract(bin.left);
            extract(bin.right);
            return;
        }
        case ExprType::UNARY_OP:
            extract(static_cast<UnaryOp&>(*expr).operand);
            return;
        case ExprType::IS_NULL:
            extract(static_cast<NullTest&>(*expr).operand);
            return;
        case ExprType::CASE: {
            auto& ce = static_cast<CaseExpression&>(*expr);
            for (auto& [cond, result] : ce.when_clauses) {
                extract(cond);
                extract(result);
            }
            extract(ce.else_clause);
            return;
        }
        case ExprType::AGGREGATE:
        case ExprType::SUBQUERY:
            // The groups' aggregates and the subqueries are columns by now.
            if (HoldsWindow(expr.get())) throw DatabaseException(sqlstate::kInternalError, "a window call sits where none can be computed");
            return;
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

void PartitionAlsoBy(SelectStatement& stmt, const std::vector<const ColumnRef*>& columns) {
    for (SelectItem& item : stmt.select_list) AddPartitions(item.expr.get(), columns);
    for (OrderByItem& item : stmt.order_by) AddPartitions(item.expr.get(), columns);
    for (auto& expr : stmt.distinct_on) AddPartitions(expr.get(), columns);
}

std::unique_ptr<PlanNode> AttachWindows(std::unique_ptr<PlanNode> input, LevelWindows windows) {
    std::vector<SharedSort> sorts;
    for (size_t i = 0; i < windows.calls.size(); ++i) {
        const WindowDef& def = windows.calls[i]->def;
        const auto shared = std::find_if(sorts.begin(), sorts.end(), [&](const SharedSort& sort) {
            const WindowDef& longest = windows.calls[sort.longest]->def;
            return SamePartitions(def, longest) && SameSort(def, longest);
        });
        if (shared == sorts.end()) {
            sorts.push_back(SharedSort{{i}, i});
            continue;
        }
        shared->calls.push_back(i);
        if (def.order_by.size() > windows.calls[shared->longest]->def.order_by.size()) shared->longest = i;
    }

    for (const SharedSort& sort : sorts) {
        std::vector<Column> columns = input->output_schema.GetColumns();
        std::vector<WindowPlanNode::Call> calls;
        for (const size_t i : sort.calls) {
            WindowCall& call = *windows.calls[i];
            const bool flagged = windows.flags[i].id != 0;
            columns.push_back(windows.columns[i]);
            if (flagged) columns.push_back(windows.flags[i]);
            calls.push_back(WindowPlanNode::Call{call.func, call.aggregate, std::move(call.args), call.def.order_by.size(), flagged});
        }
        auto node = std::make_unique<WindowPlanNode>(Schema(std::move(columns)));
        node->calls = std::move(calls);
        node->partition_by = std::move(windows.calls[sort.longest]->def.partition_by);
        node->order_by = std::move(windows.calls[sort.longest]->def.order_by);
        node->children.push_back(std::move(input));
        input = std::move(node);
    }
    return input;
}

}  // namespace shilmandb
