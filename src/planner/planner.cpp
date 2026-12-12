#include "planner/planner.hpp"
#include "planner/join_order_optimizer.hpp"
#include "planner/index_selector.hpp"
#include "planner/cost_model.hpp"
#include "planner/expression_binder.hpp"
#include "planner/column_usage.hpp"
#include "planner/or_factoring.hpp"
#include "planner/nullability.hpp"
#include "planner/name_resolver.hpp"
#include "planner/row_counts.hpp"
#include "planner/constant_folder.hpp"
#include "common/exception.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <exception>
#include <functional>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef SHILMANDB_HAS_LIBTORCH
#include "planner/learned_join_optimizer.hpp"
#endif

namespace shilmandb {

namespace {


auto SplitConjuncts(std::unique_ptr<Expression> expr) -> std::vector<std::unique_ptr<Expression>> {
    std::vector<std::unique_ptr<Expression>> result;
    if (!expr) return result;

    auto* bin = dynamic_cast<BinaryOp*>(expr.get());
    if (bin && bin->op == BinaryOp::Op::AND) {
        auto left_parts = SplitConjuncts(std::move(bin->left));
        auto right_parts = SplitConjuncts(std::move(bin->right));

        for (auto& p : left_parts) result.push_back(std::move(p));
        for (auto& p : right_parts) result.push_back(std::move(p));
    } else {
        result.push_back(std::move(expr));
    }
    return result;
}


// Where each FROM item's column ids point: their slot and their column in its table.
struct ScanColumns {
    std::vector<int> slot{-1};       // by id; -1 for id 0 and for columns the planner made
    std::vector<uint32_t> column{0};  // by id: the column's index in its table

    // The slot a resolved column reads from, or -1.
    [[nodiscard]] int SlotOf(const ColumnRef& col) const {
        return col.column_id < slot.size() ? slot[col.column_id] : -1;
    }
};

// Adds the slot of every column in expr, CASE branches included.
void CollectTableIndices(const Expression* expr, const ScanColumns& ids, std::unordered_set<int>& indices) {
    if (!expr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            const int idx = ids.SlotOf(*static_cast<const ColumnRef*>(expr));
            if (idx >= 0) indices.insert(idx);
            return;
        }
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            CollectTableIndices(bin->left.get(), ids, indices);
            CollectTableIndices(bin->right.get(), ids, indices);
            return;
        }
        case ExprType::UNARY_OP:
            CollectTableIndices(static_cast<const UnaryOp*>(expr)->operand.get(), ids, indices);
            return;
        case ExprType::IS_NULL:
            CollectTableIndices(static_cast<const NullTest*>(expr)->operand.get(), ids, indices);
            return;
        case ExprType::AGGREGATE:
            CollectTableIndices(static_cast<const Aggregate*>(expr)->arg.get(), ids, indices);
            return;
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                CollectTableIndices(cond.get(), ids, indices);
                CollectTableIndices(result.get(), ids, indices);
            }
            CollectTableIndices(ce->else_clause.get(), ids, indices);
            return;
        }
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

// Per table slot, the columns the statement reads, by id; a star reads every column.
class StatementReads {
public:
    StatementReads(const ScanColumns& ids, const std::vector<TableInfo*>& table_infos) : ids_(ids), read_(table_infos.size()) {
        for (size_t i = 0; i < table_infos.size(); ++i) read_[i].assign(table_infos[i]->schema.GetColumnCount(), false);
    }

    void Add(const Expression* expr) {
        if (!expr) return;
        switch (expr->type) {
            case ExprType::COLUMN_REF:
                AddColumn(*static_cast<const ColumnRef*>(expr));
                return;
            case ExprType::LITERAL:
                return;
            case ExprType::BINARY_OP: {
                const auto* bin = static_cast<const BinaryOp*>(expr);
                Add(bin->left.get());
                Add(bin->right.get());
                return;
            }
            case ExprType::UNARY_OP:
                Add(static_cast<const UnaryOp*>(expr)->operand.get());
                return;
            case ExprType::IS_NULL:
                Add(static_cast<const NullTest*>(expr)->operand.get());
                return;
            case ExprType::AGGREGATE: {
                // COUNT(*) reads no column.
                const auto* arg = static_cast<const Aggregate*>(expr)->arg.get();
                if (arg != nullptr && arg->type != ExprType::STAR) Add(arg);
                return;
            }
            case ExprType::STAR:
                for (auto& slot : read_) slot.assign(slot.size(), true);
                return;
            case ExprType::CASE: {
                const auto* ce = static_cast<const CaseExpression*>(expr);
                for (const auto& [cond, result] : ce->when_clauses) {
                    Add(cond.get());
                    Add(result.get());
                }
                Add(ce->else_clause.get());
                return;
            }
        }
    }

    // The column numbers slot i reads, in table order.
    [[nodiscard]] std::vector<uint32_t> For(size_t slot) const {
        std::vector<uint32_t> out;
        for (uint32_t c = 0; c < read_[slot].size(); ++c) {
            if (read_[slot][c]) out.push_back(c);
        }
        return out;
    }

private:
    void AddColumn(const ColumnRef& col) {
        const int slot = ids_.SlotOf(col);
        if (slot >= 0) read_[static_cast<size_t>(slot)][ids_.column[col.column_id]] = true;
    }

    const ScanColumns& ids_;
    std::vector<std::vector<bool>> read_;
};

// The name the cost formula maps back to this slot: its range name.
auto QualifierFor(int slot, const std::vector<TableRef>& tables) -> std::string {
    const auto& table = tables[static_cast<size_t>(slot)];
    return table.alias.value_or(table.table_name);
}

// A copy of `column = column` across two tables with both sides qualified, else nullptr.
auto QualifiedJoinEquality(const Expression* expr, const std::vector<TableRef>& tables, const ScanColumns& ids) -> std::unique_ptr<Expression> {
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (!bin || bin->op != BinaryOp::Op::EQ) return nullptr;
    const auto* left = dynamic_cast<const ColumnRef*>(bin->left.get());
    const auto* right = dynamic_cast<const ColumnRef*>(bin->right.get());
    if (!left || !right) return nullptr;

    const int left_slot = ids.SlotOf(*left);
    const int right_slot = ids.SlotOf(*right);
    if (left_slot < 0 || right_slot < 0 || left_slot == right_slot) return nullptr;

    auto copy = bin->Clone();
    auto* eq = static_cast<BinaryOp*>(copy.get());
    static_cast<ColumnRef*>(eq->left.get())->table_name = QualifierFor(left_slot, tables);
    static_cast<ColumnRef*>(eq->right.get())->table_name = QualifierFor(right_slot, tables);
    return copy;
}

auto CombinePredicates(std::vector<std::unique_ptr<Expression>>& preds) -> std::unique_ptr<Expression> {
    if (preds.empty()) return nullptr;
    if (preds.size() == 1) return std::move(preds[0]);

    auto combined = std::move(preds.back());
    for (int i = static_cast<int>(preds.size()) - 2; i >= 0; --i) {
        auto and_node = std::make_unique<BinaryOp>();

        and_node->op = BinaryOp::Op::AND;
        and_node->left = std::move(preds[i]);
        and_node->right = std::move(combined);

        combined = std::move(and_node);
    }
    return combined;
}


// Left columns, then right ones; a LEFT join's right columns may be NULL.
auto BuildJoinSchema(const Schema& left, const Schema& right, bool right_nullable = false) -> Schema {
    std::vector<Column> columns;
    columns.reserve(left.GetColumnCount() + right.GetColumnCount());

    for (uint32_t i = 0; i < left.GetColumnCount(); ++i) {
        columns.push_back(left.GetColumn(i));
    }

    for (uint32_t i = 0; i < right.GetColumnCount(); ++i) {
        columns.push_back(right.GetColumn(i));
        if (right_nullable) columns.back().nullable = true;
    }
    return Schema(std::move(columns));
}

// The first column in expr, left to right and CASE branches included, that `pick` takes.
auto FirstColumn(const Expression* expr, const std::function<bool(const ColumnRef&)>& pick) -> const ColumnRef* {
    if (!expr) return nullptr;
    const auto first_of = [&](std::initializer_list<const Expression*> parts) -> const ColumnRef* {
        for (const Expression* part : parts) {
            if (const ColumnRef* col = FirstColumn(part, pick)) return col;
        }
        return nullptr;
    };
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            const auto* col = static_cast<const ColumnRef*>(expr);
            return pick(*col) ? col : nullptr;
        }
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return first_of({bin->left.get(), bin->right.get()});
        }
        case ExprType::UNARY_OP:
            return first_of({static_cast<const UnaryOp*>(expr)->operand.get()});
        case ExprType::IS_NULL:
            return first_of({static_cast<const NullTest*>(expr)->operand.get()});
        case ExprType::AGGREGATE:
            return first_of({static_cast<const Aggregate*>(expr)->arg.get()});
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (const ColumnRef* col = first_of({cond.get(), result.get()})) return col;
            }
            return first_of({ce->else_clause.get()});
        }
        case ExprType::LITERAL:
        case ExprType::STAR:
            return nullptr;
    }
    return nullptr;
}

// The first column in expr naming a slot after `last`, CASE branches included; else nullptr.
auto ColumnAfter(const Expression* expr, int last, const ScanColumns& ids) -> const ColumnRef* {
    return FirstColumn(expr, [&](const ColumnRef& col) { return ids.SlotOf(col) > last; });
}

// True when expr reads columns and every one, CASE branches included, reads `slot`.
bool ReadsOnlySlot(const Expression* expr, int slot, const ScanColumns& ids) {
    const bool reads_any = FirstColumn(expr, [](const ColumnRef&) { return true; }) != nullptr;
    return reads_any && FirstColumn(expr, [&](const ColumnRef& col) { return ids.SlotOf(col) != slot; }) == nullptr;
}

// True when some term of expr's AND chain passes `pick`.
bool AnyConjunct(const Expression* expr, const std::function<bool(const Expression*)>& pick) {
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (bin != nullptr && bin->op == BinaryOp::Op::AND) return AnyConjunct(bin->left.get(), pick) || AnyConjunct(bin->right.get(), pick);
    return expr != nullptr && pick(expr);
}

// Adds an edge for every pair of tables in `refs`, each as (low, high).
void AddTableEdges(const std::unordered_set<int>& refs, std::vector<TableEdge>& edges) {
    std::vector<int> slots(refs.begin(), refs.end());
    std::sort(slots.begin(), slots.end());

    for (size_t i = 0; i < slots.size(); ++i) {
        for (size_t j = i + 1; j < slots.size(); ++j) {
            edges.emplace_back(slots[i], slots[j]);
        }
    }
}


// A forced order must name every table exactly once, and each table after the first
// must share a predicate with one already placed.
void ValidateForcedOrder(const std::vector<int>& order, size_t num_tables, const std::vector<TableEdge>& edges) {
    const auto n = std::to_string(num_tables);
    if (order.size() != num_tables) {
        throw DatabaseException(sqlstate::kInvalidParameterValue, "forced join order has " + std::to_string(order.size()) + " tables but the query has " + n);
    }

    std::vector<int> sorted = order;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (sorted[i] != static_cast<int>(i)) {
            throw DatabaseException(sqlstate::kInvalidParameterValue, "forced join order must list each of the " + n + " tables exactly once");
        }
    }

    if (!IsConnectedOrder(order, edges)) {
        throw DatabaseException(sqlstate::kInvalidParameterValue, "forced join order has a cross-product step");
    }
}


auto IsEquiJoin(const Expression* expr) -> bool {
    if (!expr) return false;
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (!bin) return false;

    if (bin->op == BinaryOp::Op::AND) {
        return IsEquiJoin(bin->left.get()) && IsEquiJoin(bin->right.get());
    }
    if (bin->op == BinaryOp::Op::EQ) {
        return dynamic_cast<const ColumnRef*>(bin->left.get()) != nullptr && dynamic_cast<const ColumnRef*>(bin->right.get()) != nullptr;
    }
    return false;
}


// The row count of LIMIT n, a non-negative integer written as a number;
// empty for any other LIMIT.
std::optional<int64_t> LimitCount(const Expression* limit) {
    const auto* lit = dynamic_cast<const Literal*>(limit);
    if (lit == nullptr || !lit->IsWrittenInteger()) return std::nullopt;
    const int64_t count = lit->value.type_ == TypeId::INTEGER ? lit->value.integer_ : lit->value.bigint_;
    return count >= 0 ? std::optional<int64_t>(count) : std::nullopt;
}

// Refuses a subquery or VALUES list in FROM, which aren't planned yet.
// It runs before any table lookup, so their empty names never reach the catalog
void RefuseFromItemsNotBuilt(const SelectStatement& stmt) {
    const auto refuse = [](const TableRef& ref) {
        if (ref.kind == TableRefKind::DERIVED) throw DatabaseException(sqlstate::kFeatureNotSupported, "a subquery in FROM isn't supported yet");
        if (ref.kind == TableRefKind::VALUES) throw DatabaseException(sqlstate::kFeatureNotSupported, "VALUES isn't supported yet");
    };
    for (const auto& ref : stmt.from_clause) refuse(ref);
    for (const auto& join : stmt.joins) refuse(join.right_table);
}

// Refuses the query shapes that parse but aren't built. Without parallel planning
// the planner builds only what the frozen test reference runs.
void RefuseShapesNotBuilt(const SelectStatement& stmt, bool parallel) {
    const auto refuse = [](const std::string& shape) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, shape + " isn't supported yet");
    };
    if (!parallel) {
        if (stmt.from_clause.empty()) refuse("SELECT without FROM");
        if (stmt.distinct) refuse("DISTINCT");
        if (!stmt.distinct_on.empty()) refuse("DISTINCT ON");
        for (const auto& item : stmt.order_by) {
            if (item.output && item.expr->type != ExprType::COLUMN_REF) refuse("ORDER BY position");
        }
    }

    const auto distinct_in = [](const auto& items) {
        return std::any_of(items.begin(), items.end(), [](const auto& item) { return HasAggregate(item.expr.get(), true); });
    };
    const bool distinct_on_key = std::any_of(stmt.distinct_on.begin(), stmt.distinct_on.end(), [](const auto& key) { return HasAggregate(key.get(), true); });
    if (!parallel && (distinct_in(stmt.select_list) || distinct_in(stmt.order_by) || HasAggregate(stmt.having.get(), true) || distinct_on_key)) {
        refuse("DISTINCT inside an aggregate");
    }

    for (const auto& item : stmt.order_by) {
        if (item.nulls_first && !parallel) refuse(*item.nulls_first ? "NULLS FIRST" : "NULLS LAST");
    }

    if (parallel) return;

    if (stmt.fetch) refuse("FETCH");
    if (stmt.limit && !LimitCount(stmt.limit.get())) {
        const auto* lit = dynamic_cast<const Literal*>(stmt.limit.get());
        refuse(lit != nullptr && lit->value.IsNull() ? "LIMIT ALL" : "a LIMIT other than a non-negative integer");
    }
    if (stmt.offset) refuse("OFFSET");

    for (size_t i = 0; i < stmt.group_by.size(); ++i) {
        const bool plain = stmt.group_by[i]->type == ExprType::COLUMN_REF;
        if (i < stmt.group_by_output.size() && stmt.group_by_output[i]) refuse(plain ? "GROUP BY an alias" : "GROUP BY position");
        if (!plain) refuse("GROUP BY an expression");
    }
    if (HasAggregate(stmt.having.get())) refuse("HAVING with an aggregate");
}

// Fills ORDER BY with what DISTINCT ON sorts by: its own items, then missing keys.
// With no ORDER BY: the keys, then every other output, fixing the kept row.
// Returns how many leading items are keys (name resolution put every key first).
size_t SortForDistinctOn(SelectStatement& stmt) {
    if (stmt.distinct_on.empty()) return 0;
    const bool ordered = !stmt.order_by.empty();
    const auto append = [&](const Expression& expr, const std::optional<size_t>& output) {
        OrderByItem item;
        item.expr = expr.Clone();
        item.output = output;
        stmt.order_by.push_back(std::move(item));
    };

    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (!InOrderBy(stmt, stmt.distinct_on[i].get(), stmt.distinct_on_output[i])) append(*stmt.distinct_on[i], stmt.distinct_on_output[i]);
    }
    size_t keys = 0;
    while (keys < stmt.order_by.size() && IsDistinctOnKey(stmt, stmt.order_by[keys].expr.get(), stmt.order_by[keys].output)) ++keys;

    if (!ordered) {
        for (size_t o = 0; o < stmt.select_list.size(); ++o) {
            if (!InOrderBy(stmt, stmt.select_list[o].expr.get(), o)) append(*stmt.select_list[o].expr, o);
        }
    }
    return keys;
}

// The aggregates a query computes, each with its output column's name and id.
struct AggregateOutputs {
    std::vector<std::unique_ptr<Expression>> exprs;
    std::vector<Aggregate::Func> funcs;
    std::vector<uint8_t> distinct;  // 1 for agg(DISTINCT x)
    std::vector<std::string> names;
    std::vector<uint32_t> ids;
};

// A reference to a column the planner made, by its name and id.
auto ReferTo(const std::string& name, uint32_t id) -> std::unique_ptr<Expression> {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = name;
    ref->column_id = id;
    return ref;
}

// Replaces every aggregate in expr with a reference to its output column, so
// select sum, count, etc. read the aggregate node. New outputs take ids from next_id.
void ExtractAggregates(std::unique_ptr<Expression>& expr, AggregateOutputs& aggs, uint32_t& next_id) {
    if (!expr) return;

    if (auto* agg = dynamic_cast<Aggregate*>(expr.get())) {
        for (size_t i = 0; i < aggs.funcs.size(); ++i) {
            if (aggs.funcs[i] == agg->func && (aggs.distinct[i] != 0) == agg->distinct && ExpressionEquals(aggs.exprs[i].get(), agg->arg.get())) {
                expr = ReferTo(aggs.names[i], aggs.ids[i]);
                return;
            }
        }

        // A plain argument names the output; any other gets its position.
        std::string out_name = DeriveColumnName(agg);
        if (agg->arg && agg->arg->type != ExprType::COLUMN_REF) out_name += "_" + std::to_string(aggs.exprs.size());

        aggs.funcs.push_back(agg->func);
        aggs.distinct.push_back(agg->distinct ? 1 : 0);
        aggs.exprs.push_back(agg->arg ? agg->arg->Clone() : nullptr);
        aggs.names.push_back(out_name);
        aggs.ids.push_back(next_id++);

        expr = ReferTo(out_name, aggs.ids.back());
        return;
    }

    if (auto* bin = dynamic_cast<BinaryOp*>(expr.get())) {
        ExtractAggregates(bin->left, aggs, next_id);
        ExtractAggregates(bin->right, aggs, next_id);
        return;
    }
    if (auto* un = dynamic_cast<UnaryOp*>(expr.get())) {
        ExtractAggregates(un->operand, aggs, next_id);
        return;
    }
    if (auto* test = dynamic_cast<NullTest*>(expr.get())) {
        ExtractAggregates(test->operand, aggs, next_id);
        return;
    }
    if (auto* ce = dynamic_cast<CaseExpression*>(expr.get())) {
        for (auto& [cond, result] : ce->when_clauses) {
            ExtractAggregates(cond, aggs, next_id);
            ExtractAggregates(result, aggs, next_id);
        }
        ExtractAggregates(ce->else_clause, aggs, next_id);
        return;
    }
}

// Points each reference whose id is a key of `to` at the mapped id.
// Names stay as written. Aggregates are skipped: they read the node below.
void RemapColumns(Expression* expr, const std::unordered_map<uint32_t, uint32_t>& to) {
    if (!expr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            auto* col = static_cast<ColumnRef*>(expr);
            const auto it = to.find(col->column_id);
            if (it != to.end()) col->column_id = it->second;
            return;
        }
        case ExprType::BINARY_OP: {
            auto* bin = static_cast<BinaryOp*>(expr);
            RemapColumns(bin->left.get(), to);
            RemapColumns(bin->right.get(), to);
            return;
        }
        case ExprType::UNARY_OP:
            RemapColumns(static_cast<UnaryOp*>(expr)->operand.get(), to);
            return;
        case ExprType::IS_NULL:
            RemapColumns(static_cast<NullTest*>(expr)->operand.get(), to);
            return;
        case ExprType::CASE: {
            auto* ce = static_cast<CaseExpression*>(expr);
            for (auto& [cond, result] : ce->when_clauses) {
                RemapColumns(cond.get(), to);
                RemapColumns(result.get(), to);
            }
            RemapColumns(ce->else_clause.get(), to);
            return;
        }
        case ExprType::AGGREGATE:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

// A GROUP BY expression and the aggregate output column holding its value.
struct ExpressionKey {
    const Expression* expr;
    std::string name;
    uint32_t id;
};

// Replaces each part of expr equal to an expression key with its column.
void ReadExpressionKeys(std::unique_ptr<Expression>& expr, const std::vector<ExpressionKey>& keys) {
    if (!expr || keys.empty()) return;
    for (const auto& key : keys) {
        if (ExpressionEquals(expr.get(), key.expr)) {
            expr = ReferTo(key.name, key.id);
            return;
        }
    }
    switch (expr->type) {
        case ExprType::BINARY_OP: {
            auto* bin = static_cast<BinaryOp*>(expr.get());
            ReadExpressionKeys(bin->left, keys);
            ReadExpressionKeys(bin->right, keys);
            return;
        }
        case ExprType::UNARY_OP:
            ReadExpressionKeys(static_cast<UnaryOp*>(expr.get())->operand, keys);
            return;
        case ExprType::IS_NULL:
            ReadExpressionKeys(static_cast<NullTest*>(expr.get())->operand, keys);
            return;
        case ExprType::CASE: {
            auto* ce = static_cast<CaseExpression*>(expr.get());
            for (auto& [cond, result] : ce->when_clauses) {
                ReadExpressionKeys(cond, keys);
                ReadExpressionKeys(result, keys);
            }
            ReadExpressionKeys(ce->else_clause, keys);
            return;
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::AGGREGATE:
        case ExprType::STAR:
            return;
    }
}

// Throws Postgres's 42803 for the first column in expr still read from a FROM item:
// it is in no GROUP BY key and no aggregate.
void CheckGrouped(const Expression* expr, const ScanColumns& ids, const std::vector<ScopeItem>& scope) {
    const ColumnRef* col = FirstColumn(expr, [&](const ColumnRef& c) { return ids.SlotOf(c) >= 0; });
    if (col == nullptr) return;
    const std::string& range = scope[static_cast<size_t>(ids.SlotOf(*col))].range_name;
    throw DatabaseException(sqlstate::kGroupingError, "column \"" + range + "." + col->column_name + "\" must appear in the GROUP BY clause or be used in an aggregate function");
}

// True when every resolved column expr reads is a selected output's column.
bool ReadsOnlyOutputs(const Expression* expr, const std::unordered_map<uint32_t, uint32_t>& output_of) {
    return FirstColumn(expr, [&](const ColumnRef& c) { return c.column_id != 0 && output_of.find(c.column_id) == output_of.end(); }) == nullptr;
}

// An expression's result type, or INVALID when only NULL literals decide it.
// COUNT gives count_type: BIGINT in parallel plans, else INTEGER.
auto ResolveTypeOrUnknown(const Expression* expr, const Schema& schema, TypeId count_type) -> TypeId {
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
                return count_type;
            case Aggregate::Func::SUM:
                return TypeId::DECIMAL;
            case Aggregate::Func::AVG:
                return TypeId::DECIMAL;
            case Aggregate::Func::MIN:
            case Aggregate::Func::MAX:
                return agg->arg ? ResolveTypeOrUnknown(agg->arg.get(), schema, count_type) : TypeId::INTEGER;
        }
    }
    if (const auto* ce = dynamic_cast<const CaseExpression*>(expr)) {
        if (ce->when_clauses.empty()) return TypeId::INTEGER;  // guarded by parser

        // A NULL branch takes the other branches' type.
        TypeId resolved = TypeId::INVALID;
        TypeId first = TypeId::INVALID;
        for (const auto& branch : ce->when_clauses) {
            const TypeId t = ResolveTypeOrUnknown(branch.second.get(), schema, count_type);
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
            const TypeId t = ResolveTypeOrUnknown(ce->else_clause.get(), schema, count_type);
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
                auto lt = ResolveTypeOrUnknown(bin->left.get(), schema, count_type);
                auto rt = ResolveTypeOrUnknown(bin->right.get(), schema, count_type);
                if (lt == TypeId::INVALID) return rt;
                if (rt == TypeId::INVALID) return lt;
                auto merged = CommonType(lt, rt);
                return merged == TypeId::INVALID ? lt : merged;
            }
        }
    }
    if (const auto* un = dynamic_cast<const UnaryOp*>(expr)) {
        if (un->op == UnaryOp::Op::NOT) return TypeId::INTEGER;
        return ResolveTypeOrUnknown(un->operand.get(), schema, count_type);
    }
    if (dynamic_cast<const NullTest*>(expr) != nullptr) {
        return TypeId::INTEGER;  // boolean result
    }
    return TypeId::INTEGER;
}

// An expression's result type. When only NULL literals set it, it's VARCHAR,
// as Postgres reads an unknown type as text.
auto ResolveExprType(const Expression* expr, const Schema& schema, TypeId count_type = TypeId::INTEGER) -> TypeId {
    const TypeId type = ResolveTypeOrUnknown(expr, schema, count_type);
    return type == TypeId::INVALID ? TypeId::VARCHAR : type;
}

// An aggregate's type: COUNT is count_type, SUM and AVG DECIMAL, MIN / MAX the argument's.
TypeId AggregateType(Aggregate::Func func, const Expression* arg, const Schema& input, TypeId count_type) {
    switch (func) {
        case Aggregate::Func::COUNT:
        case Aggregate::Func::SUM_COUNTS:
            return count_type;
        case Aggregate::Func::SUM:
        case Aggregate::Func::AVG:
            return TypeId::DECIMAL;
        case Aggregate::Func::MIN:
        case Aggregate::Func::MAX:
            return arg ? ResolveExprType(arg, input, count_type) : TypeId::INTEGER;
    }
    return TypeId::INTEGER;
}

// The column a GROUP BY key makes: a plain column copies its input column,
// an expression gets its derived name, type and nullability. The id is fresh.
Column KeyColumn(const Expression& key, const Schema& input, TypeId count_type, uint32_t& next_id) {
    const auto* col = dynamic_cast<const ColumnRef*>(&key);
    const auto& columns = input.GetColumns();
    const auto found = col == nullptr || col->column_id == 0 ? columns.end() : std::find_if(columns.begin(), columns.end(), [col](const Column& c) { return c.id == col->column_id; });
    Column column = found != columns.end() ? *found : Column(DeriveColumnName(&key), ResolveExprType(&key, input, count_type), MayBeNull(key, input));
    column.id = next_id++;
    return column;
}

// The first distinct aggregate's index, or the count when there's none.
size_t FirstDistinct(const AggregateOutputs& aggs) {
    return static_cast<size_t>(std::find(aggs.distinct.begin(), aggs.distinct.end(), uint8_t{1}) - aggs.distinct.begin());
}

// Distinct aggregates over more than one expression, or beside a plain AVG, need
// another plan; until then they're refused.
void RefuseDistinctAggregatesNotBuilt(const AggregateOutputs& aggs) {
    const size_t first = FirstDistinct(aggs);
    if (first == aggs.funcs.size()) return;
    const Expression* x = aggs.exprs[first].get();
    for (size_t i = 0; i < aggs.funcs.size(); ++i) {
        if (aggs.distinct[i] != 0 && !ExpressionEquals(aggs.exprs[i].get(), x)) {
            throw DatabaseException(sqlstate::kFeatureNotSupported, "a second DISTINCT aggregate argument isn't supported yet");
        }
    }
    for (size_t i = 0; i < aggs.funcs.size(); ++i) {
        if (aggs.distinct[i] == 0 && aggs.funcs[i] == Aggregate::Func::AVG) {
            throw DatabaseException(sqlstate::kFeatureNotSupported, "AVG without DISTINCT beside a DISTINCT aggregate isn't supported yet");
        }
    }
}

// Fills `outer` to read distinct x from an inner aggregate grouped by keys and x.
// Returns that inner aggregate, which also computes the plain aggregates in part.
std::unique_ptr<PlanNode> SplitDistinctAggregates(std::vector<std::unique_ptr<Expression>> keys, AggregateOutputs& aggs, std::unique_ptr<PlanNode> input, AggregatePlanNode& outer, TypeId count_type, uint32_t& next_id) {
    const Schema& in = input->output_schema;
    if (outer.output_schema.GetColumnCount() != keys.size() + aggs.funcs.size()) {
        throw DatabaseException(sqlstate::kInternalError, "a distinct aggregate's keys don't match its columns");
    }

    // The inner keys copy the outer ones with fresh ids; x comes last.
    std::vector<Column> columns;
    for (size_t k = 0; k < keys.size(); ++k) {
        columns.push_back(outer.output_schema.GetColumn(static_cast<uint32_t>(k)));
        columns.back().id = next_id++;
        outer.group_by_exprs.push_back(ReferTo(columns.back().name, columns.back().id));
    }
    std::unique_ptr<Expression> x = aggs.exprs[FirstDistinct(aggs)]->Clone();
    columns.push_back(KeyColumn(*x, in, count_type, next_id));
    const Column x_column = columns.back();
    keys.push_back(std::move(x));

    std::vector<std::unique_ptr<Expression>> partial_args;
    std::vector<Aggregate::Func> partial_funcs;
    for (size_t i = 0; i < aggs.funcs.size(); ++i) {
        const Aggregate::Func func = aggs.funcs[i];
        if (aggs.distinct[i] != 0) {
            outer.aggregate_funcs.push_back(func);
            outer.aggregate_exprs.push_back(ReferTo(x_column.name, x_column.id));
            continue;
        }
        // A part of each group: its counts add up, sums sum, and extremes take theirs.
        columns.emplace_back(aggs.names[i], AggregateType(func, aggs.exprs[i].get(), in, count_type), AggregateMayBeNull(func, aggs.exprs[i].get(), in, false));
        columns.back().id = next_id++;
        partial_funcs.push_back(func);
        partial_args.push_back(std::move(aggs.exprs[i]));
        outer.aggregate_funcs.push_back(func == Aggregate::Func::COUNT ? Aggregate::Func::SUM_COUNTS : func);
        outer.aggregate_exprs.push_back(ReferTo(columns.back().name, columns.back().id));
    }

    auto inner = std::make_unique<AggregatePlanNode>(Schema(std::move(columns)));
    inner->group_by_exprs = std::move(keys);
    inner->aggregate_exprs = std::move(partial_args);
    inner->aggregate_funcs = std::move(partial_funcs);
    inner->children.push_back(std::move(input));
    return inner;
}

// Folds the constant terms of each AND list (an ON, then WHERE) in order, as
// Postgres simplifies one: true drops a term, false or NULL empties the FROM,
// and after a false the list's later constants are never evaluated.
// A value error waits until the checks Postgres makes first have run.
class ConstantTerms {
public:
    explicit ConstantTerms(std::function<bool(const Expression*)> reads_columns) : reads_columns_(std::move(reads_columns)) {}

    // The terms left to plan: those reading columns, and constants that don't fold.
    // A LEFT join's ON can't empty the FROM, so with may_empty off every term stays.
    std::vector<std::unique_ptr<Expression>> Fold(std::vector<std::unique_ptr<Expression>> terms, bool may_empty = true) {
        enum class Outcome { kTrue, kFalse, kNull, kUnknown, kError };
        std::vector<std::unique_ptr<Expression>> kept;
        bool stopped = false;
        for (auto& term : terms) {
            if (reads_columns_(term.get())) {
                kept.push_back(std::move(term));
                continue;
            }
            Outcome outcome = Outcome::kUnknown;
            try {
                const std::optional<Value> v = FoldConstant(*term);
                if (v && v->IsNull()) outcome = Outcome::kNull;
                if (v && v->type_ == TypeId::INTEGER) outcome = v->integer_ != 0 ? Outcome::kTrue : Outcome::kFalse;
            } catch (const DatabaseException&) {
                if (!stopped && !error_) error_ = std::current_exception();
                outcome = Outcome::kError;
            }
            if (may_empty && (outcome == Outcome::kFalse || outcome == Outcome::kNull)) reads_nothing_ = true;
            if (outcome == Outcome::kFalse) stopped = true;
            if (outcome == Outcome::kUnknown || !may_empty) kept.push_back(std::move(term));
        }
        return kept;
    }

    // True once a term folded to false or NULL.
    [[nodiscard]] bool ReadsNothing() const { return reads_nothing_; }

    // Throws the first value error a fold met, if any.
    void RaiseError() const {
        if (error_) std::rethrow_exception(error_);
    }

private:
    std::function<bool(const Expression*)> reads_columns_;
    bool reads_nothing_{false};
    std::exception_ptr error_;
};

// What a plan's expressions read: resolved column ids, names of unresolved columns, or everything.
struct ReadSet {
    std::unordered_set<uint32_t> ids;
    std::unordered_set<std::string> names;
    bool all{false};
};

// Adds every column the expression reads; an unknown kind reads every column.
void CollectReads(const Expression* expr, ReadSet& reads) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            const auto* col = static_cast<const ColumnRef*>(expr);
            if (col->column_id != 0) {
                reads.ids.insert(col->column_id);
            } else {
                reads.names.insert(col->column_name);
            }
            return;
        }
        case ExprType::LITERAL:
            return;
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            CollectReads(bin->left.get(), reads);
            CollectReads(bin->right.get(), reads);
            return;
        }
        case ExprType::UNARY_OP:
            CollectReads(static_cast<const UnaryOp*>(expr)->operand.get(), reads);
            return;
        case ExprType::IS_NULL:
            CollectReads(static_cast<const NullTest*>(expr)->operand.get(), reads);
            return;
        case ExprType::AGGREGATE: {
            // COUNT(*) reads no column.
            const auto* arg = static_cast<const Aggregate*>(expr)->arg.get();
            if (arg != nullptr && arg->type != ExprType::STAR) CollectReads(arg, reads);
            return;
        }
        case ExprType::STAR:
            reads.all = true;
            return;
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                CollectReads(cond.get(), reads);
                CollectReads(result.get(), reads);
            }
            CollectReads(ce->else_clause.get(), reads);
            return;
        }
    }
    reads.all = true;
}

// Walks the plan: every column its expressions read, and every scan node.
void CollectPlanReads(PlanNode* node, ReadSet& reads, std::vector<PlanNode*>& scans) {
    switch (node->type) {
        case PlanNodeType::SEQ_SCAN:
        case PlanNodeType::INDEX_SCAN:
            scans.push_back(node);
            break;
        case PlanNodeType::FILTER:
            CollectReads(static_cast<const FilterPlanNode*>(node)->predicate.get(), reads);
            break;
        case PlanNodeType::HASH_JOIN:
            CollectReads(static_cast<const HashJoinPlanNode*>(node)->join_predicate.get(), reads);
            break;
        case PlanNodeType::NESTED_LOOP_JOIN:
            CollectReads(static_cast<const NestedLoopJoinPlanNode*>(node)->predicate.get(), reads);
            break;
        case PlanNodeType::SORT:
            for (const auto& item : static_cast<const SortPlanNode*>(node)->order_by) CollectReads(item.expr.get(), reads);
            break;
        case PlanNodeType::AGGREGATE: {
            const auto* agg = static_cast<const AggregatePlanNode*>(node);
            for (const auto& e : agg->group_by_exprs) CollectReads(e.get(), reads);
            for (const auto& e : agg->aggregate_exprs) CollectReads(e.get(), reads);
            break;
        }
        case PlanNodeType::PROJECTION:
            for (const auto& e : static_cast<const ProjectionPlanNode*>(node)->expressions) CollectReads(e.get(), reads);
            break;
        case PlanNodeType::DISTINCT_ON:
            for (const auto& e : static_cast<const DistinctOnPlanNode*>(node)->on_exprs) CollectReads(e.get(), reads);
            break;
        case PlanNodeType::VALUES:
            for (const auto& row : static_cast<const ValuesPlanNode*>(node)->rows) {
                for (const auto& e : row) CollectReads(e.get(), reads);
            }
            break;
        case PlanNodeType::LIMIT:
            break;
        default:
            reads.all = true;
            break;
    }
    for (auto& child : node->children) CollectPlanReads(child.get(), reads, scans);
}

}  // anonymous namespace

Planner::Planner(Catalog* catalog) : catalog_(catalog) {}

#ifdef SHILMANDB_HAS_LIBTORCH
Planner::Planner(Catalog* catalog, LearnedJoinOptimizer* learned_optimizer) : catalog_(catalog), learned_optimizer_(learned_optimizer) {}
#endif

auto Planner::Plan(SelectStatement stmt) -> std::unique_ptr<PlanNode> {
    join_info_ = JoinOrderInfo{};
    step_nodes_.clear();
    scan_nodes_.clear();
    RefuseFromItemsNotBuilt(stmt);

    // Only parallel planning places outer joins; without it I refuse them before any planning.
    const bool has_left_join = std::any_of(stmt.joins.begin(), stmt.joins.end(), [](const JoinClause& join) { return join.join_type == JoinType::LEFT; });
    if (has_left_join && !parallel_planning_) throw DatabaseException(sqlstate::kFeatureNotSupported, "LEFT JOIN isn't supported yet");

    std::vector<TableRef> tables;
    std::vector<TableInfo*> table_infos;

    for (const auto& tref : stmt.from_clause) {
        tables.push_back({tref.table_name, tref.alias});
    }
    for (const auto& join : stmt.joins) {
        tables.push_back({join.right_table.table_name, join.right_table.alias});
    }

    for (const auto& tref : tables) {
        auto* info = catalog_->GetTable(tref.table_name);
        if (!info) {
            throw DatabaseException(sqlstate::kUndefinedTable, "Table not found: " + tref.table_name);
        }
        table_infos.push_back(info);
    }

    if (stmt.select_list.empty()) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, "Empty select list");
    }

    // Every FROM item's columns get ids, and every name resolves to one of them.
    // The ids stay on the scans' schemas, so binding finds the right table's column.
    uint32_t next_id = 1;
    ScanColumns ids;
    std::vector<ScopeItem> scope;
    scope.reserve(tables.size());
    for (size_t i = 0; i < tables.size(); ++i) {
        std::vector<Column> columns = table_infos[i]->schema.GetColumns();
        for (uint32_t c = 0; c < columns.size(); ++c) {
            columns[c].id = next_id++;
            ids.slot.push_back(static_cast<int>(i));
            ids.column.push_back(c);
        }
        scope.push_back(ScopeItem{tables[i].alias.value_or(tables[i].table_name), tables[i].table_name, Schema(std::move(columns))});
    }
    ResolveNames(stmt, scope);
    RefuseShapesNotBuilt(stmt, parallel_planning_);
    // A GROUP BY position or alias groups by a copy of the output it names.
    for (size_t i = 0; i < stmt.group_by_output.size(); ++i) {
        if (stmt.group_by_output[i]) stmt.group_by[i] = stmt.select_list[*stmt.group_by_output[i]].expr->Clone();
    }
    const size_t distinct_on_keys = SortForDistinctOn(stmt);
#ifndef NDEBUG
    // ORDER BY matched these names; the projection below must give exactly them.
    const std::vector<std::string> visible_names = OutputNames(stmt.select_list);
#endif

    auto& info = join_info_;
    for (const auto& tref : tables) {
        info.tables.push_back(tref.table_name);
    }

    // Nothing filters a LEFT join's right table below that join: it may come out NULL.
    std::vector<bool> nullable_slot(tables.size(), false);
    std::unordered_set<int> nullable_tables;
    for (size_t j = 0; j < stmt.joins.size(); ++j) {
        if (stmt.joins[j].join_type != JoinType::LEFT) continue;
        const size_t slot = stmt.from_clause.size() + j;
        nullable_slot[slot] = true;
        nullable_tables.insert(static_cast<int>(slot));
    }
    const auto reads_nullable = [&](const std::unordered_set<int>& refs) {
        return std::any_of(refs.begin(), refs.end(), [&](int r) { return nullable_slot[static_cast<size_t>(r)]; });
    };

    // An inner join's ON terms reading fewer than two tables filter as WHERE terms do.
    // An ON with no such term stays exactly as written.
    const auto under_two_tables = [&](const Expression* term) {
        std::unordered_set<int> refs;
        CollectTableIndices(term, ids, refs);
        return refs.size() < 2;
    };

    // With parallel planning, terms reading no column fold at plan time: each inner ON's,
    // each LEFT join's (for its errors only), then WHERE's.
    ConstantTerms constants([&](const Expression* term) {
        std::unordered_set<int> refs;
        CollectTableIndices(term, ids, refs);
        return !refs.empty();
    });

    std::vector<std::unique_ptr<Expression>> on_filters;
    for (auto& join : stmt.joins) {
        if (join.join_type == JoinType::LEFT || !AnyConjunct(join.on_condition.get(), under_two_tables)) continue;
        std::vector<std::unique_ptr<Expression>> kept;
        std::vector<std::unique_ptr<Expression>> moved;
        for (auto& term : SplitConjuncts(std::move(join.on_condition))) {
            (under_two_tables(term.get()) ? moved : kept).push_back(std::move(term));
        }
        if (parallel_planning_) moved = constants.Fold(std::move(moved));
        for (auto& term : moved) on_filters.push_back(std::move(term));
        join.on_condition = CombinePredicates(kept);
    }

    // Explicit edges come from JOIN ... ON only. The full edges in info.edges also count
    // WHERE predicates on exactly two tables. One on three or more tables only gets
    // placed once all of them are joined, so it can't tie a new table in.
    std::vector<TableEdge> explicit_edges;
    for (const auto& join : stmt.joins) {
        std::unordered_set<int> refs;
        CollectTableIndices(join.on_condition.get(), ids, refs);
        AddTableEdges(refs, explicit_edges);
    }
    info.edges = explicit_edges;

    // Parallel planning prices orders with copies of the ON conditions plus every WHERE join,
    // qualified so the cost formula can place them. Off, it reads stmt.joins as before.
    std::vector<JoinClause> cost_joins;
    if (parallel_planning_) {
        for (const auto& join : stmt.joins) {
            JoinClause copy;
            copy.join_type = join.join_type;
            copy.right_table = join.right_table;
            copy.on_condition = join.on_condition ? join.on_condition->Clone() : nullptr;
            cost_joins.push_back(std::move(copy));
        }
    }

    // Columnar scan prices need each table's read columns, taken before WHERE is split up.
    const ColumnarScanCosts* columnar_costs = columnar_scan_costs_ ? &*columnar_scan_costs_ : nullptr;
    std::vector<std::vector<uint32_t>> read_columns;
    if (columnar_costs != nullptr) {
        StatementReads reads(ids, table_infos);
        for (const auto& item : stmt.select_list) reads.Add(item.expr.get());
        reads.Add(stmt.where_clause.get());
        for (const auto& join : stmt.joins) reads.Add(join.on_condition.get());
        for (const auto& term : on_filters) reads.Add(term.get());
        for (const auto& expr : stmt.group_by) reads.Add(expr.get());
        reads.Add(stmt.having.get());
        // An ORDER BY item naming an output reads what that select item reads.
        for (const auto& item : stmt.order_by) {
            if (!item.output) reads.Add(item.expr.get());
        }
        for (size_t i = 0; i < tables.size(); ++i) read_columns.push_back(reads.For(i));
    }

    std::vector<std::vector<std::unique_ptr<Expression>>> table_predicates(tables.size());
    std::vector<std::unique_ptr<Expression>> residual_predicates;

    // Each LEFT join's ON stays its own: terms on its right table alone filter that
    // table's scan, the rest decide a match inside the join (left_join_terms, by right slot).
    std::vector<std::vector<std::unique_ptr<Expression>>> left_join_terms(tables.size());
    for (size_t j = 0; j < stmt.joins.size(); ++j) {
        if (stmt.joins[j].join_type != JoinType::LEFT) continue;
        const int right = static_cast<int>(stmt.from_clause.size() + j);
        auto terms = SplitConjuncts(std::move(stmt.joins[j].on_condition));
        if (parallel_planning_) terms = constants.Fold(std::move(terms), false);
        for (auto& term : terms) {
            // A table joined later isn't there yet; name resolution refuses that first.
            if (const ColumnRef* later = ColumnAfter(term.get(), right, ids)) {
                throw DatabaseException(sqlstate::kUndefinedColumn, "column '" + later->column_name + "' is not bound");
            }
            // Only a term reading the right table alone, CASE branches included, filters its scan.
            auto& home = ReadsOnlySlot(term.get(), right, ids) ? table_predicates[right] : left_join_terms[right];
            home.push_back(std::move(term));
        }
    }

    if (stmt.where_clause || !on_filters.empty()) {
        auto conjuncts = SplitConjuncts(std::move(stmt.where_clause));
        if (parallel_planning_) conjuncts = constants.Fold(std::move(conjuncts));
        // Parallel planning also pushes filters implied by an OR below the joins.
        if (parallel_planning_) {
            const auto tables_of = [&](const Expression& expr) {
                std::unordered_set<int> refs;
                CollectTableIndices(&expr, ids, refs);
                return refs;
            };
            conjuncts = FactorOrConjuncts(std::move(conjuncts), tables_of, nullable_tables);
        }
        // The inner ONs' terms on fewer than two tables go where these would.
        for (auto& term : on_filters) conjuncts.push_back(std::move(term));

        for (auto& conj : conjuncts) {
            std::unordered_set<int> refs;
            CollectTableIndices(conj.get(), ids, refs);

            // A term reading a nullable table waits above its LEFT join, with the multi-table ones.
            if (refs.size() == 1 && !reads_nullable(refs)) {
                table_predicates[*refs.begin()].push_back(std::move(conj));
            } else {
                if (refs.size() == 2) {
                    AddTableEdges(refs, info.edges);
                    if (parallel_planning_) {
                        if (auto equality = QualifiedJoinEquality(conj.get(), tables, ids)) {
                            JoinClause clause;
                            clause.on_condition = std::move(equality);
                            cost_joins.push_back(std::move(clause));
                        }
                    }
                }
                residual_predicates.push_back(std::move(conj));
            }
        }
    }
    const std::vector<JoinClause>& order_joins = parallel_planning_ ? cost_joins : stmt.joins;

    std::sort(info.edges.begin(), info.edges.end());
    info.edges.erase(std::unique(info.edges.begin(), info.edges.end()), info.edges.end());

    // FROM tables, then each JOIN: the order a query with a LEFT join keeps.
    std::vector<int> written(tables.size());
    std::iota(written.begin(), written.end(), 0);

    if (forced_order_) {
        if (has_left_join) {
            if (*forced_order_ != written) throw DatabaseException(sqlstate::kInvalidParameterValue, "a query with LEFT JOIN keeps its written join order");
        } else {
            ValidateForcedOrder(*forced_order_, tables.size(), info.edges);
        }
    }

    // Rows each table keeps after its own filters. Worked out now, before the scans use up the predicates.
    for (size_t i = 0; i < tables.size(); ++i) {
        std::vector<const Expression*> filters;
        filters.reserve(table_predicates[i].size());
        for (const auto& pred : table_predicates[i]) {
            filters.push_back(pred.get());
        }
        info.est_scan_rows.push_back(std::round(CostModel::EstimateFilteredRows(filters, table_infos[i]->stats)));
    }

    // No FROM, or a term folded to false or NULL: rows of constants, no scan.
    const bool from_values = tables.empty() || constants.ReadsNothing();

    std::vector<std::unique_ptr<PlanNode>> scans;
    scans.reserve(tables.size());
    for (size_t i = 0; i < tables.size() && !from_values; ++i) {
        // Copies of the table's predicates, taken before the scan choice uses them up.
        std::vector<std::unique_ptr<Expression>> skip_hints;
        skip_hints.reserve(table_predicates[i].size());
        for (const auto& pred : table_predicates[i]) skip_hints.push_back(pred->Clone());

        std::vector<std::unique_ptr<Expression>> residual;
        auto scan = IndexSelector::SelectScanStrategy(tables[i].table_name, scope[i].columns, table_predicates[i], residual, catalog_, scan_costs_, columnar_costs, columnar_costs != nullptr ? &read_columns[i] : nullptr);
        // Only a table scan skips row groups; the filter built below still checks every row.
        if (scan->type == PlanNodeType::SEQ_SCAN) static_cast<SeqScanPlanNode*>(scan.get())->skip_conjuncts = std::move(skip_hints);

        if (!residual.empty()) {
            auto pred = CombinePredicates(residual);
            auto filter = std::make_unique<FilterPlanNode>(scan->output_schema, std::move(pred));
            filter->children.push_back(std::move(scan));
            scan = std::move(filter);
        }
        scans.push_back(std::move(scan));
    }

    for (const auto& scan : scans) {
        scan_nodes_.push_back(scan.get());
    }

    //join tree
    std::unique_ptr<PlanNode> current;

    if (from_values) {
        // No FROM is one row with no columns. A FROM folded away is no rows,
        // with its columns; every term still reading them filters above.
        std::vector<Column> columns;
        for (size_t i = 0; i < tables.size(); ++i) {
            for (Column column : scope[i].columns.GetColumns()) {
                column.nullable = column.nullable || nullable_slot[i];
                columns.push_back(std::move(column));
            }
        }
        auto values = std::make_unique<ValuesPlanNode>(Schema(std::move(columns)));
        if (!constants.ReadsNothing()) values->rows.emplace_back();
        current = std::move(values);

        if (constants.ReadsNothing()) {
            std::vector<std::unique_ptr<Expression>> kept;
            const auto take = [&](std::vector<std::unique_ptr<Expression>>& from) {
                for (auto& term : from) kept.push_back(std::move(term));
                from.clear();
            };
            for (auto& preds : table_predicates) take(preds);
            for (auto& terms : left_join_terms) take(terms);
            for (auto& join : stmt.joins) {
                if (join.on_condition) kept.push_back(std::move(join.on_condition));
            }
            take(residual_predicates);
            if (!kept.empty()) {
                auto filter = std::make_unique<FilterPlanNode>(current->output_schema, CombinePredicates(kept));
                filter->children.push_back(std::move(current));
                current = std::move(filter);
            }
        }

        // The report: the tables as written, none expected to keep a row, and no order.
        info.est_scan_rows.assign(tables.size(), 0.0);
        info.order.clear();
        info.source = JoinOrderSource::SINGLE_TABLE;
        info.est_step_rows.clear();
        info.est_cost = 0.0;
    } else if (tables.size() <= 1) {
        info.order = {0};
        info.source = forced_order_ ? JoinOrderSource::FORCED : JoinOrderSource::SINGLE_TABLE;
        info.est_step_rows = {info.est_scan_rows[0]};
        info.est_cost = info.est_step_rows[0];

        current = std::move(scans[0]);
        step_nodes_.push_back(current.get());
    } else {
        std::vector<TableStats> whole_table_stats;
        whole_table_stats.reserve(table_infos.size());
        for (const auto* table_info : table_infos) {
            whole_table_stats.push_back(table_info->stats);
        }

        // The join formula sees each table's filtered row count; distinct counts stay as they are.
        auto stats = whole_table_stats;
        for (size_t i = 0; i < stats.size(); ++i) {
            stats[i].row_count = static_cast<uint64_t>(info.est_scan_rows[i]);
        }

        std::vector<int> order;

        if (has_left_join) {
            // A LEFT join's answer depends on what comes before it: no search, no model.
            order = written;
            info.source = JoinOrderSource::WRITTEN;
        } else if (forced_order_) {
            order = *forced_order_;
            info.source = JoinOrderSource::FORCED;
#ifdef SHILMANDB_HAS_LIBTORCH
        } else if (learned_optimizer_ != nullptr) {
            // Every fallback below counts as rejected; only using the model's order changes that.
            info.source = JoinOrderSource::LEARNED_REJECTED;
            try {
                // The model was trained on whole-table stats, so it gets those, not the filtered ones.
                auto features = JoinOrderOptimizer::BuildFeatureVector(tables, stmt.joins, whole_table_stats);
                auto learned_order = learned_optimizer_->PredictJoinOrder(features, static_cast<int>(tables.size()));
                info.model_order = learned_order;

                if (!IsConnectedOrder(learned_order, explicit_edges)) {
                    order = JoinOrderOptimizer::FindBestOrder(tables, order_joins, stats, info.edges);
                } else {
                    double learned_cost = JoinOrderOptimizer::EstimateCost(learned_order, tables, order_joins, stats);
                    auto exhaustive_order = JoinOrderOptimizer::FindBestOrder(tables, order_joins, stats, info.edges);
                    double exhaustive_cost = JoinOrderOptimizer::EstimateCost(exhaustive_order, tables, order_joins, stats);

                    if (learned_cost <= 1.5 * exhaustive_cost) {
                        order = std::move(learned_order);
                        info.source = JoinOrderSource::LEARNED;
                    } else {
                        order = std::move(exhaustive_order);
                    }
                }
            } catch (const std::exception&) {
                order = JoinOrderOptimizer::FindBestOrder(tables, order_joins, stats, info.edges);
            }
#endif
        } else {
            info.source = JoinOrderSource::CLASSICAL;
            order = JoinOrderOptimizer::FindBestOrder(tables, order_joins, stats, info.edges);
        }

        // Record the estimates now: the loop below moves the ON conditions out of stmt.joins.
        info.order = order;
        info.est_step_rows = JoinOrderOptimizer::EstimateStepRows(order, tables, order_joins, stats, nullable_slot);
        info.est_cost = std::accumulate(info.est_step_rows.begin(), info.est_step_rows.end(), 0.0);
        assert(info.est_step_rows.size() == order.size() && "one row estimate per join step");

        current = std::move(scans[order[0]]);
        step_nodes_.push_back(current.get());

        std::unordered_set<int> joined_set;
        joined_set.insert(order[0]);

        // A predicate belongs to the step that adds new_idx when it uses the new table, at
        // least one placed table, and no table that isn't placed yet.
        const auto belongs_to_step = [&](const Expression* pred, int new_idx) {
            std::unordered_set<int> refs;
            CollectTableIndices(pred, ids, refs);

            const bool refs_new = refs.find(new_idx) != refs.end();
            const bool refs_joined = std::any_of(refs.begin(), refs.end(), [&](int r) {
                return joined_set.find(r) != joined_set.end();
            });
            const bool refs_only_joined_or_new = std::all_of(refs.begin(), refs.end(), [&](int r) {
                return r == new_idx || joined_set.find(r) != joined_set.end();
            });
            return refs_new && refs_joined && refs_only_joined_or_new;
        };

        // True for `column = column` with one side on new_idx and the other already joined.
        const auto is_key = [&](const Expression* term, int new_idx) {
            const auto* bin = dynamic_cast<const BinaryOp*>(term);
            if (!bin || bin->op != BinaryOp::Op::EQ) return false;
            const auto* left = dynamic_cast<const ColumnRef*>(bin->left.get());
            const auto* right = dynamic_cast<const ColumnRef*>(bin->right.get());
            if (!left || !right) return false;
            const int left_slot = ids.SlotOf(*left);
            const int right_slot = ids.SlotOf(*right);
            const auto joined = [&](int slot) { return joined_set.find(slot) != joined_set.end(); };
            return (right_slot == new_idx && joined(left_slot)) || (left_slot == new_idx && joined(right_slot));
        };

        // True when pred reads a nullable table and every table it reads is joined.
        const auto ready_above = [&](const Expression* pred) {
            std::unordered_set<int> refs;
            CollectTableIndices(pred, ids, refs);
            return reads_nullable(refs) && std::all_of(refs.begin(), refs.end(), [&](int r) { return joined_set.find(r) != joined_set.end(); });
        };

        for (size_t k = 1; k < order.size(); ++k) {
            const int new_idx = order[k];

            if (nullable_slot[static_cast<size_t>(new_idx)]) {
                // A LEFT join matches on its own ON alone. Key equalities go first,
                // so the executor takes one as the hash key and the rest as the residual.
                auto& terms = left_join_terms[static_cast<size_t>(new_idx)];
                const auto keys_end = std::stable_partition(terms.begin(), terms.end(), [&](const auto& term) { return is_key(term.get(), new_idx); });
                const bool has_key = keys_end != terms.begin();
                auto match = CombinePredicates(terms);
                auto join_schema = BuildJoinSchema(current->output_schema, scans[new_idx]->output_schema, true);

                std::unique_ptr<PlanNode> join_node;
                if (has_key) {
                    auto hash_join = std::make_unique<HashJoinPlanNode>(std::move(join_schema), std::move(match));
                    hash_join->join_type = JoinType::LEFT;
                    hash_join->est_left_rows = info.est_step_rows[k - 1];
                    hash_join->est_right_rows = info.est_scan_rows[static_cast<size_t>(new_idx)];
                    join_node = std::move(hash_join);
                } else {
                    auto loop_join = std::make_unique<NestedLoopJoinPlanNode>(std::move(join_schema), std::move(match));
                    loop_join->join_type = JoinType::LEFT;
                    loop_join->est_left_rows = info.est_step_rows[k - 1];
                    loop_join->est_right_rows = info.est_scan_rows[static_cast<size_t>(new_idx)];
                    join_node = std::move(loop_join);
                }
                join_node->children.push_back(std::move(current));
                join_node->children.push_back(std::move(scans[new_idx]));
                current = std::move(join_node);
                joined_set.insert(new_idx);

                // WHERE terms and inner ONs reading a nullable table filter above the join,
                // once every table they read is in.
                std::vector<std::unique_ptr<Expression>> above;
                for (auto& join : stmt.joins) {
                    if (join.on_condition && ready_above(join.on_condition.get())) above.push_back(std::move(join.on_condition));
                }
                for (auto it = residual_predicates.begin(); it != residual_predicates.end();) {
                    if (ready_above(it->get())) {
                        above.push_back(std::move(*it));
                        it = residual_predicates.erase(it);
                    } else {
                        ++it;
                    }
                }
                if (!above.empty()) {
                    auto filter = std::make_unique<FilterPlanNode>(current->output_schema, CombinePredicates(above));
                    filter->children.push_back(std::move(current));
                    current = std::move(filter);
                }
                step_nodes_.push_back(current.get());
                continue;
            }

            // Take every ON that belongs here: a table can be tied in by more than one.
            std::vector<std::unique_ptr<Expression>> join_preds;
            for (auto& join : stmt.joins) {
                if (join.on_condition && belongs_to_step(join.on_condition.get(), new_idx)) {
                    join_preds.push_back(std::move(join.on_condition));
                }
            }

            for (auto it = residual_predicates.begin(); it != residual_predicates.end();) {
                if (belongs_to_step(it->get(), new_idx)) {
                    join_preds.push_back(std::move(*it));
                    it = residual_predicates.erase(it);
                } else {
                    ++it;
                }
            }

            joined_set.insert(new_idx);

            auto join_schema = BuildJoinSchema(current->output_schema, scans[new_idx]->output_schema);

            std::vector<std::unique_ptr<Expression>> equi_preds;
            std::vector<std::unique_ptr<Expression>> post_filter_preds;
            for (auto& p : join_preds) {
                if (IsEquiJoin(p.get())) {
                    equi_preds.push_back(std::move(p));
                } else {
                    post_filter_preds.push_back(std::move(p));
                }
            }

            std::unique_ptr<Expression> equi_pred = CombinePredicates(equi_preds);
            std::unique_ptr<PlanNode> join_node;
            auto post_filter = CombinePredicates(post_filter_preds);

            // The estimates for both sides, so an executor can pick its build side.
            const double est_left = info.est_step_rows[k - 1];
            const double est_right = info.est_scan_rows[static_cast<size_t>(new_idx)];

            if (equi_pred) {
                auto schema_for_join = join_schema;
                auto hash_join = std::make_unique<HashJoinPlanNode>(std::move(join_schema), std::move(equi_pred));
                hash_join->est_left_rows = est_left;
                hash_join->est_right_rows = est_right;
                join_node = std::move(hash_join);
                join_node->children.push_back(std::move(current));
                join_node->children.push_back(std::move(scans[new_idx]));
                if (post_filter) {
                    auto filter = std::make_unique<FilterPlanNode>(std::move(schema_for_join), std::move(post_filter));
                    filter->children.push_back(std::move(join_node));
                    current = std::move(filter);
                } else {
                    current = std::move(join_node);
                }
            } else {
                auto loop_join = std::make_unique<NestedLoopJoinPlanNode>(std::move(join_schema), std::move(post_filter));
                loop_join->est_left_rows = est_left;
                loop_join->est_right_rows = est_right;
                join_node = std::move(loop_join);
                join_node->children.push_back(std::move(current));
                join_node->children.push_back(std::move(scans[new_idx]));
                current = std::move(join_node);
            }
            step_nodes_.push_back(current.get());
        }
    }

    // The terms no scan or join step took filter the whole result here: terms reading
    // no column that didn't fold, or every one without parallel planning (WHERE 1 = 0).
    if (!residual_predicates.empty()) {
        auto residual = CombinePredicates(residual_predicates);
        auto filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(residual));
        filter->children.push_back(std::move(current));
        current = std::move(filter);
    }

    // Parallel planning types COUNT as BIGINT; planning without it keeps INTEGER.
    const TypeId count_type = parallel_planning_ ? TypeId::BIGINT : TypeId::INTEGER;

    auto has_aggregate_in_select = [&]() {
        return std::any_of(stmt.select_list.begin(), stmt.select_list.end(),
            [](const SelectItem& item) {
                return HasAggregate(item.expr.get());
            });
    };
    auto has_aggregate_in_order_by = [&]() {
        return std::any_of(stmt.order_by.begin(), stmt.order_by.end(),
            [](const OrderByItem& item) {
                return HasAggregate(item.expr.get());
            });
    };

    // With parallel planning, HAVING groups the query as Postgres does, even with no aggregate.
    if (!stmt.group_by.empty() || has_aggregate_in_select() || has_aggregate_in_order_by() || (parallel_planning_ && stmt.having)) {
        // With no GROUP BY, empty input gives one row of NULL SUM, AVG, MIN, MAX.
        const bool global = stmt.group_by.empty();
        AggregateOutputs aggs;

        // In-place rewrite: aggregates inside SELECT, ORDER BY and HAVING are
        // replaced with ColumnRefs pointing at the AggregatePlanNode's output
        // columns. ORDER BY is walked here (not after projection) so the Sort
        // node above it can resolve the columns against the agg schema.
        for (auto& item : stmt.select_list) {
            ExtractAggregates(item.expr, aggs, next_id);
        }
        for (auto& ob_item : stmt.order_by) {
            ExtractAggregates(ob_item.expr, aggs, next_id);
        }
        ExtractAggregates(stmt.having, aggs, next_id);

        // Each key is a new column: a plain key copies its input column, an expression
        // key holds its value. What reads a key above reads that column.
        std::vector<Column> agg_columns;
        std::unordered_map<uint32_t, uint32_t> key_of;
        std::vector<ExpressionKey> expression_keys;
        for (const auto& gb_expr : stmt.group_by) {
            if (const auto* col = dynamic_cast<const ColumnRef*>(gb_expr.get())) {
                for (uint32_t c = 0; c < current->output_schema.GetColumnCount(); ++c) {
                    const Column& input = current->output_schema.GetColumn(c);
                    if (col->column_id != 0 ? input.id == col->column_id : input.name == col->column_name) {
                        agg_columns.push_back(input);
                        agg_columns.back().id = next_id++;
                        if (col->column_id != 0) key_of.emplace(col->column_id, agg_columns.back().id);
                        break;
                    }
                }
                continue;
            }
            const Schema& input = current->output_schema;
            agg_columns.emplace_back(DeriveColumnName(gb_expr.get()), ResolveExprType(gb_expr.get(), input, count_type), MayBeNull(*gb_expr, input));
            agg_columns.back().id = next_id++;
            expression_keys.push_back(ExpressionKey{gb_expr.get(), agg_columns.back().name, agg_columns.back().id});
        }

        // A distinct aggregate's output is typed as the plain one over the distinct values.
        for (size_t i = 0; i < aggs.funcs.size(); ++i) {
            const TypeId col_type = AggregateType(aggs.funcs[i], aggs.exprs[i].get(), current->output_schema, count_type);
            const bool nullable = AggregateMayBeNull(aggs.funcs[i], aggs.exprs[i].get(), current->output_schema, global);
            agg_columns.emplace_back(aggs.names[i], col_type, nullable);
            agg_columns.back().id = aggs.ids[i];
        }

        // Expressions equal to an expression key read it first, then plain keys are remapped.
        const auto read_keys = [&](std::unique_ptr<Expression>& expr) {
            ReadExpressionKeys(expr, expression_keys);
            RemapColumns(expr.get(), key_of);
        };
        // A sort key naming an output reads that output, so it's left alone here.
        for (auto& item : stmt.select_list) read_keys(item.expr);
        for (auto& item : stmt.order_by) {
            if (!item.output) read_keys(item.expr);
        }
        read_keys(stmt.having);

        // What still reads a FROM item is outside every key and aggregate, checked in
        // Postgres's order: the select list, sort keys, then HAVING.
        for (const auto& item : stmt.select_list) CheckGrouped(item.expr.get(), ids, scope);
        for (const auto& item : stmt.order_by) {
            if (!item.output) CheckGrouped(item.expr.get(), ids, scope);
        }
        CheckGrouped(stmt.having.get(), ids, scope);

        Schema agg_schema(std::move(agg_columns));
        auto agg_node = std::make_unique<AggregatePlanNode>(std::move(agg_schema));

        // agg(DISTINCT x) reads the distinct values from an aggregate below.
        if (FirstDistinct(aggs) < aggs.funcs.size()) {
            if (!parallel_planning_) throw DatabaseException(sqlstate::kFeatureNotSupported, "DISTINCT inside an aggregate isn't supported yet");
            RefuseDistinctAggregatesNotBuilt(aggs);
            current = SplitDistinctAggregates(std::move(stmt.group_by), aggs, std::move(current), *agg_node, count_type, next_id);
        } else {
            agg_node->group_by_exprs = std::move(stmt.group_by);
            agg_node->aggregate_exprs = std::move(aggs.exprs);
            agg_node->aggregate_funcs = std::move(aggs.funcs);
        }
        agg_node->children.push_back(std::move(current));

        current = std::move(agg_node);
    }

    // A constant term's value error comes after Postgres's grouping errors.
    constants.RaiseError();

    if (stmt.having) {
        auto having_filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(stmt.having));
        having_filter->children.push_back(std::move(current));
        current = std::move(having_filter);
    }

    // Each output is a new column. A plain column selected is what an ORDER BY
    // reading that column sorts by (output_of: the column's id to its output's id).
    std::unordered_map<uint32_t, uint32_t> output_of;
    size_t outputs = 0;
    {
        std::vector<Column> proj_columns;
        std::vector<std::unique_ptr<Expression>> proj_exprs;

        for (auto& item : stmt.select_list) {
            std::string col_name = item.alias.has_value() ? item.alias.value() : DeriveColumnName(item.expr.get());
            auto col_type = ResolveExprType(item.expr.get(), current->output_schema, count_type);

            proj_columns.emplace_back(col_name, col_type, MayBeNull(*item.expr, current->output_schema));
            proj_columns.back().id = next_id++;
            assert(col_name == visible_names[proj_columns.size() - 1] && "an output's name differs from the one ORDER BY matched");
            if (const auto* col = dynamic_cast<const ColumnRef*>(item.expr.get()); col != nullptr && col->column_id != 0) {
                output_of.emplace(col->column_id, proj_columns.back().id);
            }
            proj_exprs.push_back(std::move(item.expr));
        }
        outputs = proj_columns.size();

        // A sort key naming an output sorts by it; one reading only selected columns
        // reads their outputs. Any other is a hidden key: computed here, dropped above.
        for (auto& item : stmt.order_by) {
            if (item.output) {
                const Column& out = proj_columns[*item.output];
                if (auto* col = dynamic_cast<ColumnRef*>(item.expr.get())) {
                    col->column_id = out.id;
                } else {
                    item.expr = ReferTo(out.name, out.id);  // a position
                }
            } else if (ReadsOnlyOutputs(item.expr.get(), output_of)) {
                RemapColumns(item.expr.get(), output_of);
            } else {
                if (!parallel_planning_) throw DatabaseException(sqlstate::kFeatureNotSupported, "ORDER BY a key that isn't selected isn't supported yet");
                const Schema& input = current->output_schema;
                proj_columns.emplace_back(DeriveColumnName(item.expr.get()), ResolveExprType(item.expr.get(), input, count_type), MayBeNull(*item.expr, input));
                proj_columns.back().id = next_id++;
                proj_exprs.push_back(std::exchange(item.expr, ReferTo(proj_columns.back().name, proj_columns.back().id)));
            }
        }

        Schema proj_schema(std::move(proj_columns));
        auto proj = std::make_unique<ProjectionPlanNode>(std::move(proj_schema), std::move(proj_exprs));

        proj->children.push_back(std::move(current));
        current = std::move(proj);
    }
    const bool hidden_keys = current->output_schema.GetColumnCount() > outputs;

    // DISTINCT groups by every output, by position, with no aggregate. Its sort keys
    // name outputs only, so none is hidden, and they read the group columns.
    if (stmt.distinct) {
        if (hidden_keys) throw DatabaseException(sqlstate::kInternalError, "a DISTINCT query sorts by a key that isn't selected");
        std::vector<Column> columns;
        std::vector<std::unique_ptr<Expression>> keys;
        std::unordered_map<uint32_t, uint32_t> group_of;
        for (const Column& out : current->output_schema.GetColumns()) {
            keys.push_back(ReferTo(out.name, out.id));
            columns.push_back(out);
            columns.back().id = next_id++;
            group_of.emplace(out.id, columns.back().id);
        }
        for (auto& item : stmt.order_by) RemapColumns(item.expr.get(), group_of);

        auto distinct = std::make_unique<AggregatePlanNode>(Schema(std::move(columns)));
        distinct->group_by_exprs = std::move(keys);
        distinct->children.push_back(std::move(current));
        current = std::move(distinct);
    }

    if (!stmt.order_by.empty()) {
        auto sort = std::make_unique<SortPlanNode>(current->output_schema, std::move(stmt.order_by));
        sort->children.push_back(std::move(current));
        current = std::move(sort);
    }

    // DISTINCT ON keeps the first row of each run of the sort's leading keys.
    // A LIMIT above it stays a plain limit, never the sort's top n.
    if (distinct_on_keys > 0) {
        const auto& sorted_by = static_cast<const SortPlanNode&>(*current).order_by;
        std::vector<std::unique_ptr<Expression>> keys;
        for (size_t i = 0; i < distinct_on_keys; ++i) keys.push_back(sorted_by[i].expr->Clone());
        auto distinct_on = std::make_unique<DistinctOnPlanNode>(current->output_schema, std::move(keys));
        distinct_on->children.push_back(std::move(current));
        current = std::move(distinct_on);
    }


    // LIMIT and OFFSET fold here, after every check Postgres makes first.
    // No limit and no offset need no node.
    if (stmt.limit || stmt.offset) {
        RowCounts counts;
        if (parallel_planning_) {
            counts = FoldRowCounts(stmt.limit.get(), stmt.offset.get());
        } else {
            counts.limit = LimitCount(stmt.limit.get());
            if (!counts.limit) throw DatabaseException(sqlstate::kInternalError, "the planner can't build a LIMIT other than a non-negative integer");
        }
        if (counts.limit || counts.offset > 0) {
            auto limit_node = std::make_unique<LimitPlanNode>(current->output_schema, counts.limit.value_or(std::numeric_limits<int64_t>::max()));
            limit_node->offset = counts.offset;
            limit_node->no_limit = !counts.limit;
            limit_node->children.push_back(std::move(current));
            current = std::move(limit_node);
        }
    }

    // A projection on top drops hidden keys, keeping the LIMIT a top n.
    if (hidden_keys) {
        std::vector<Column> columns;
        std::vector<std::unique_ptr<Expression>> exprs;
        for (uint32_t c = 0; c < outputs; ++c) {
            const Column& inner = current->output_schema.GetColumn(c);
            exprs.push_back(ReferTo(inner.name, inner.id));
            columns.push_back(inner);
            columns.back().id = next_id++;
        }
        auto drop = std::make_unique<ProjectionPlanNode>(Schema(std::move(columns)), std::move(exprs));
        drop->children.push_back(std::move(current));
        current = std::move(drop);
    }

    BindPlan(current.get());
    AssignReadColumns(current.get());
#ifndef NDEBUG
    // A columnar scan hands up placeholders for unlisted columns, so none may be read.
    assert(FindUnlistedReads(*current).empty() && "an operator reads a column its scan doesn't list");
#endif
    return current;
}

// A scan lists each column the plan reads, by id; a reference with no id
// counts for every table with that name.
void Planner::AssignReadColumns(PlanNode* root) const {
    ReadSet reads;
    std::vector<PlanNode*> scans;
    CollectPlanReads(root, reads, scans);

    for (auto* scan : scans) {
        // The scan's schema is its table's schema, so these are table column indexes.
        const auto& columns = scan->output_schema.GetColumns();
        std::vector<uint32_t> read;
        for (uint32_t c = 0; c < columns.size(); ++c) {
            const bool by_id = columns[c].id != 0 && reads.ids.find(columns[c].id) != reads.ids.end();
            if (reads.all || by_id || reads.names.find(columns[c].name) != reads.names.end()) read.push_back(c);
        }
        if (scan->type == PlanNodeType::SEQ_SCAN) {
            static_cast<SeqScanPlanNode*>(scan)->read_columns = std::move(read);
        } else {
            static_cast<IndexScanPlanNode*>(scan)->read_columns = std::move(read);
        }
    }
}

}  // namespace shilmandb
