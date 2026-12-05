#include "planner/planner.hpp"
#include "planner/join_order_optimizer.hpp"
#include "planner/index_selector.hpp"
#include "planner/cost_model.hpp"
#include "planner/expression_binder.hpp"
#include "planner/column_usage.hpp"
#include "planner/or_factoring.hpp"
#include "planner/nullability.hpp"
#include "common/exception.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_set>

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


auto ResolveUnqualifiedColumn(const std::string& col_name, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) -> int {
    int found = -1;
    for (size_t i = 0; i < tables.size(); ++i) {
        const auto& schema = table_infos[i]->schema;
        for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) {
            if (schema.GetColumn(c).name == col_name) {
                if (found >= 0) return -1;  // ambiguous
                found = static_cast<int>(i);
                break;
            }
        }
    }
    return found;
}

// The first slot whose alias or table name is `name`, or -1.
// The join cost formula reads qualifiers the same way.
auto SlotNamed(const std::string& name, const std::vector<TableRef>& tables) -> int {
    for (size_t i = 0; i < tables.size(); ++i) {
        if ((tables[i].alias.has_value() && tables[i].alias.value() == name) || tables[i].table_name == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// The slot a column reads from, or -1 when unknown or ambiguous.
auto SlotOf(const ColumnRef& col, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) -> int {
    if (col.table_name.has_value()) return SlotNamed(col.table_name.value(), tables);
    return ResolveUnqualifiedColumn(col.column_name, tables, table_infos);
}

void CollectTableIndices(const Expression* expr, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos, std::unordered_set<int>& indices) {
    if (!expr) return;

    if (const auto* col = dynamic_cast<const ColumnRef*>(expr)) {
        const int idx = SlotOf(*col, tables, table_infos);
        if (idx >= 0) indices.insert(idx);
    } else if (const auto* bin = dynamic_cast<const BinaryOp*>(expr)) {
        CollectTableIndices(bin->left.get(), tables, table_infos, indices);
        CollectTableIndices(bin->right.get(), tables, table_infos, indices);

    } else if (const auto* un = dynamic_cast<const UnaryOp*>(expr)) {
        CollectTableIndices(un->operand.get(), tables, table_infos, indices);

    } else if (const auto* test = dynamic_cast<const NullTest*>(expr)) {
        CollectTableIndices(test->operand.get(), tables, table_infos, indices);

    } else if (const auto* agg = dynamic_cast<const Aggregate*>(expr)) {
        CollectTableIndices(agg->arg.get(), tables, table_infos, indices);
    }
}

// True when col may not read its slot's table: it has no slot, or it's
// qualified and its name isn't in that table alone (binding ignores qualifiers).
bool IsUnplacedColumn(const ColumnRef& col, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) {
    const int slot = SlotOf(col, tables, table_infos);
    if (slot < 0) return true;
    return col.table_name.has_value() && ResolveUnqualifiedColumn(col.column_name, tables, table_infos) != slot;
}

// True when some column in expr is unplaced (IsUnplacedColumn).
bool HasUnplacedColumn(const Expression* expr, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) {
    if (!expr) return false;
    switch (expr->type) {
        case ExprType::COLUMN_REF:
            return IsUnplacedColumn(*static_cast<const ColumnRef*>(expr), tables, table_infos);
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return HasUnplacedColumn(bin->left.get(), tables, table_infos) || HasUnplacedColumn(bin->right.get(), tables, table_infos);
        }
        case ExprType::UNARY_OP:
            return HasUnplacedColumn(static_cast<const UnaryOp*>(expr)->operand.get(), tables, table_infos);
        case ExprType::IS_NULL:
            return HasUnplacedColumn(static_cast<const NullTest*>(expr)->operand.get(), tables, table_infos);
        case ExprType::AGGREGATE:
            return HasUnplacedColumn(static_cast<const Aggregate*>(expr)->arg.get(), tables, table_infos);
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (HasUnplacedColumn(cond.get(), tables, table_infos) || HasUnplacedColumn(result.get(), tables, table_infos)) return true;
            }
            return HasUnplacedColumn(ce->else_clause.get(), tables, table_infos);
        }
        case ExprType::LITERAL:
        case ExprType::STAR:
            return false;
    }
    return false;
}

// Per table slot, the columns the statement reads. A name that's unknown or ambiguous
// counts every column of each slot that has it; a star counts every column.
class StatementReads {
public:
    StatementReads(const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) : tables_(tables), infos_(table_infos), read_(tables.size()) {
        for (size_t i = 0; i < tables.size(); ++i) read_[i].assign(table_infos[i]->schema.GetColumnCount(), false);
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
        const int slot = SlotOf(col, tables_, infos_);
        if (slot >= 0) {
            const auto& schema = infos_[static_cast<size_t>(slot)]->schema;
            for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) {
                if (schema.GetColumn(c).name == col.column_name) {
                    read_[static_cast<size_t>(slot)][c] = true;
                    return;
                }
            }
        }
        for (size_t i = 0; i < infos_.size(); ++i) {
            const auto& schema = infos_[i]->schema;
            for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) {
                if (schema.GetColumn(c).name == col.column_name) {
                    read_[i].assign(read_[i].size(), true);
                    break;
                }
            }
        }
    }

    const std::vector<TableRef>& tables_;
    const std::vector<TableInfo*>& infos_;
    std::vector<std::vector<bool>> read_;
};

// A name the cost formula maps back to this slot: alias first, then table name.
auto QualifierFor(int slot, const std::vector<TableRef>& tables) -> std::optional<std::string> {
    const auto& table = tables[static_cast<size_t>(slot)];
    if (table.alias.has_value() && SlotNamed(table.alias.value(), tables) == slot) return table.alias;
    if (SlotNamed(table.table_name, tables) == slot) return table.table_name;
    return std::nullopt;
}

// A copy of `column = column` across two tables with both sides qualified, else nullptr.
auto QualifiedJoinEquality(const Expression* expr, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) -> std::unique_ptr<Expression> {
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (!bin || bin->op != BinaryOp::Op::EQ) return nullptr;
    const auto* left = dynamic_cast<const ColumnRef*>(bin->left.get());
    const auto* right = dynamic_cast<const ColumnRef*>(bin->right.get());
    if (!left || !right) return nullptr;

    const int left_slot = SlotOf(*left, tables, table_infos);
    const int right_slot = SlotOf(*right, tables, table_infos);
    if (left_slot < 0 || right_slot < 0 || left_slot == right_slot) return nullptr;

    auto left_name = QualifierFor(left_slot, tables);
    auto right_name = QualifierFor(right_slot, tables);
    if (!left_name || !right_name) return nullptr;

    auto copy = bin->Clone();
    auto* eq = static_cast<BinaryOp*>(copy.get());
    static_cast<ColumnRef*>(eq->left.get())->table_name = std::move(left_name);
    static_cast<ColumnRef*>(eq->right.get())->table_name = std::move(right_name);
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
auto ColumnAfter(const Expression* expr, int last, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) -> const ColumnRef* {
    return FirstColumn(expr, [&](const ColumnRef& col) { return SlotOf(col, tables, table_infos) > last; });
}

// True when expr reads columns and every one, CASE branches included, reads `slot`.
bool ReadsOnlySlot(const Expression* expr, int slot, const std::vector<TableRef>& tables, const std::vector<TableInfo*>& table_infos) {
    const bool reads_any = FirstColumn(expr, [](const ColumnRef&) { return true; }) != nullptr;
    return reads_any && FirstColumn(expr, [&](const ColumnRef& col) { return SlotOf(col, tables, table_infos) != slot; }) == nullptr;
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


auto DeriveColumnName(const Expression* expr) -> std::string {
    if (const auto* col = dynamic_cast<const ColumnRef*>(expr)) {
        return col->column_name;
    }
    if (const auto* agg = dynamic_cast<const Aggregate*>(expr)) {
        std::string prefix;
        switch (agg->func) {
            case Aggregate::Func::COUNT: 
                prefix = "count"; 
                break;
            case Aggregate::Func::SUM:   
                prefix = "sum"; 
                break;
            case Aggregate::Func::AVG:   
                prefix = "avg"; 
                break;
            case Aggregate::Func::MIN:   
                prefix = "min"; 
                break;
            case Aggregate::Func::MAX:   
                prefix = "max"; 
                break;
        }

        if (!agg->arg) return prefix + "_star";
        if (const auto* arg_col = dynamic_cast<const ColumnRef*>(agg->arg.get())) {
            return prefix + "_" + arg_col->column_name;
        }
        return prefix + "_expr";
    }
    return "expr";
}

// The first column name the query reads that more than one of its tables has.
// A table listed twice counts twice; qualifiers are dropped, as binding drops them.
auto FirstSharedName(const SelectStatement& stmt, const std::vector<TableInfo*>& table_infos) -> std::optional<std::string> {
    const auto shared = [&](const std::string& name) {
        const auto has = [&](const TableInfo* info) {
            const auto& columns = info->schema.GetColumns();
            return std::any_of(columns.begin(), columns.end(), [&](const Column& column) { return column.name == name; });
        };
        return std::count_if(table_infos.begin(), table_infos.end(), has) > 1;
    };

    const auto first_in = [&](const Expression* expr) -> std::optional<std::string> {
        if (const ColumnRef* col = FirstColumn(expr, [&](const ColumnRef& c) { return shared(c.column_name); })) return col->column_name;
        return std::nullopt;
    };

    // Fixed order: select list, each ON, WHERE, GROUP BY, HAVING, ORDER BY; left to right.
    // A star reads every column of every table, table by table.
    // A bare ORDER BY name matching an output column reads that, not a table.
    for (const auto& item : stmt.select_list) {
        if (item.expr && item.expr->type == ExprType::STAR) {
            for (const TableInfo* info : table_infos) {
                for (const Column& column : info->schema.GetColumns()) {
                    if (shared(column.name)) return column.name;
                }
            }
        } else if (auto name = first_in(item.expr.get())) {
            return name;
        }
    }

    for (const auto& join : stmt.joins) {
        if (auto name = first_in(join.on_condition.get())) return name;
    }

    if (auto name = first_in(stmt.where_clause.get())) return name;
    for (const auto& expr : stmt.group_by) {
        if (auto name = first_in(expr.get())) return name;
    }
    if (auto name = first_in(stmt.having.get())) return name;
    std::unordered_set<std::string> outputs;
    for (const auto& item : stmt.select_list) {
        if (!item.expr || item.expr->type == ExprType::STAR) continue;
        outputs.insert(item.alias.has_value() ? *item.alias : DeriveColumnName(item.expr.get()));
    }
    
    for (const auto& item : stmt.order_by) {
        const auto* col = dynamic_cast<const ColumnRef*>(item.expr.get());
        if (col != nullptr && !col->table_name.has_value() && outputs.find(col->column_name) != outputs.end()) continue;
        if (auto name = first_in(item.expr.get())) return name;
    }
    return std::nullopt;
}


bool ExpressionEquals(const Expression* a, const Expression* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->type != b->type) return false;

    switch (a->type) {
        case ExprType::COLUMN_REF: {
            const auto* ac = static_cast<const ColumnRef*>(a);
            const auto* bc = static_cast<const ColumnRef*>(b);
            return ac->table_name == bc->table_name && ac->column_name == bc->column_name;
        }
        case ExprType::LITERAL: {
            const auto* al = static_cast<const Literal*>(a);
            const auto* bl = static_cast<const Literal*>(b);
            // NULL equals only NULL here; Value's == throws on a NULL beside a typed value.
            if (al->value.IsNull() || bl->value.IsNull()) return al->value.IsNull() && bl->value.IsNull();
            return al->value == bl->value;
        }
        case ExprType::BINARY_OP: {
            const auto* ab = static_cast<const BinaryOp*>(a);
            const auto* bb = static_cast<const BinaryOp*>(b);
            return ab->op == bb->op && ExpressionEquals(ab->left.get(), bb->left.get()) && ExpressionEquals(ab->right.get(), bb->right.get());
        }
        case ExprType::UNARY_OP: {
            const auto* au = static_cast<const UnaryOp*>(a);
            const auto* bu = static_cast<const UnaryOp*>(b);
            return au->op == bu->op && ExpressionEquals(au->operand.get(), bu->operand.get()); 
        }
        case ExprType::IS_NULL: {
            const auto* an = static_cast<const NullTest*>(a);
            const auto* bn = static_cast<const NullTest*>(b);
            return an->negated == bn->negated && ExpressionEquals(an->operand.get(), bn->operand.get());
        }
        case ExprType::AGGREGATE: {
            const auto* aa = static_cast<const Aggregate*>(a);
            const auto* ba = static_cast<const Aggregate*>(b);
            return aa->func == ba->func && ExpressionEquals(aa->arg.get(), ba->arg.get());
        }
        case ExprType::STAR:
            return true;
        case ExprType::CASE: {
            const auto* ac = static_cast<const CaseExpression*>(a);
            const auto* bc = static_cast<const CaseExpression*>(b);
            if (ac->when_clauses.size() != bc->when_clauses.size()) return false;
            for (size_t i = 0; i < ac->when_clauses.size(); ++i) {
                if (!ExpressionEquals(ac->when_clauses[i].first.get(), bc->when_clauses[i].first.get())) return false;
                if (!ExpressionEquals(ac->when_clauses[i].second.get(), bc->when_clauses[i].second.get())) return false;
            }
            return ExpressionEquals(ac->else_clause.get(), bc->else_clause.get());
        }
    }
    return false;
}

// Tree-walking aggregate detector. Returns true if `expr` contains an
// Aggregate node anywhere in its tree.
bool HasAggregate(const Expression* expr) {
    if (!expr) return false;
    if (dynamic_cast<const Aggregate*>(expr)) return true;

    if (const auto* bin = dynamic_cast<const BinaryOp*>(expr)) {
        return HasAggregate(bin->left.get()) || HasAggregate(bin->right.get());
    }
    if (const auto* un = dynamic_cast<const UnaryOp*>(expr)) {
        return HasAggregate(un->operand.get());
    }
    if (const auto* test = dynamic_cast<const NullTest*>(expr)) {
        return HasAggregate(test->operand.get());
    }
    if (const auto* ce = dynamic_cast<const CaseExpression*>(expr)) {
        for (const auto& [cond, result] : ce->when_clauses) {
            if (HasAggregate(cond.get()) || HasAggregate(result.get())) return true;
        }
        return HasAggregate(ce->else_clause.get());
    }
    return false;
}

// In-place tree rewrite. For every Aggregate node reachable from `expr`
// so like select sum, count, etc
void ExtractAggregates(std::unique_ptr<Expression>& expr, std::vector<std::unique_ptr<Expression>>& agg_exprs, std::vector<Aggregate::Func>& agg_funcs, std::vector<std::string>& agg_out_names) {
    if (!expr) return;

    if (auto* agg = dynamic_cast<Aggregate*>(expr.get())) {
        for (size_t i = 0; i < agg_funcs.size(); ++i) {
            if (agg_funcs[i] == agg->func && ExpressionEquals(agg_exprs[i].get(), agg->arg.get())) {
                auto cr = std::make_unique<ColumnRef>();
                cr->column_name = agg_out_names[i];
                expr = std::move(cr);
                return;
            }
        }

        std::string prefix;
        switch (agg->func) {
            case Aggregate::Func::COUNT: 
                prefix = "count"; 
                break;
            case Aggregate::Func::SUM:   
                prefix = "sum";   
                break;
            case Aggregate::Func::AVG:   
                prefix = "avg";   
                break;
            case Aggregate::Func::MIN:   
                prefix = "min";   
                break;
            case Aggregate::Func::MAX:   
                prefix = "max";   
                break;
        }

        std::string out_name;
        if (!agg->arg) {
            out_name = prefix + "_star";
        } else if (const auto* col = dynamic_cast<const ColumnRef*>(agg->arg.get())) {
            out_name = prefix + "_" + col->column_name;
        } else {
            out_name = prefix + "_expr_" + std::to_string(agg_exprs.size());
        }

        agg_funcs.push_back(agg->func);
        agg_exprs.push_back(agg->arg ? agg->arg->Clone() : nullptr);
        agg_out_names.push_back(out_name);

        auto cr = std::make_unique<ColumnRef>();
        cr->column_name = out_name;
        expr = std::move(cr);
        return;
    }

    if (auto* bin = dynamic_cast<BinaryOp*>(expr.get())) {
        ExtractAggregates(bin->left, agg_exprs, agg_funcs, agg_out_names);
        ExtractAggregates(bin->right, agg_exprs, agg_funcs, agg_out_names);
        return;
    }
    if (auto* un = dynamic_cast<UnaryOp*>(expr.get())) {
        ExtractAggregates(un->operand, agg_exprs, agg_funcs, agg_out_names);
        return;
    }
    if (auto* test = dynamic_cast<NullTest*>(expr.get())) {
        ExtractAggregates(test->operand, agg_exprs, agg_funcs, agg_out_names);
        return;
    }
    if (auto* ce = dynamic_cast<CaseExpression*>(expr.get())) {
        for (auto& [cond, result] : ce->when_clauses) {
            ExtractAggregates(cond, agg_exprs, agg_funcs, agg_out_names);
            ExtractAggregates(result, agg_exprs, agg_funcs, agg_out_names);
        }
        ExtractAggregates(ce->else_clause, agg_exprs, agg_funcs, agg_out_names);
        return;
    }
}

// An expression's result type, or INVALID when only NULL literals decide it.
// COUNT gives count_type: BIGINT in parallel plans, else INTEGER.
auto ResolveTypeOrUnknown(const Expression* expr, const Schema& schema, TypeId count_type) -> TypeId {
    if (const auto* col = dynamic_cast<const ColumnRef*>(expr)) {
        for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
            if (schema.GetColumn(i).name == col->column_name) {
                return schema.GetColumn(i).type;
            }
        }
        return TypeId::INTEGER;
    }
    
    if (const auto* lit = dynamic_cast<const Literal*>(expr)) {
        return lit->value.type_;  // INVALID for NULL
    }
    if (const auto* agg = dynamic_cast<const Aggregate*>(expr)) {
        switch (agg->func) {
            case Aggregate::Func::COUNT:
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

// Adds every column name the expression reads; an unknown kind reads every column.
void CollectReadNames(const Expression* expr, std::unordered_set<std::string>& names, bool& reads_all) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF:
            names.insert(static_cast<const ColumnRef*>(expr)->column_name);
            return;
        case ExprType::LITERAL:
            return;
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            CollectReadNames(bin->left.get(), names, reads_all);
            CollectReadNames(bin->right.get(), names, reads_all);
            return;
        }
        case ExprType::UNARY_OP:
            CollectReadNames(static_cast<const UnaryOp*>(expr)->operand.get(), names, reads_all);
            return;
        case ExprType::IS_NULL:
            CollectReadNames(static_cast<const NullTest*>(expr)->operand.get(), names, reads_all);
            return;
        case ExprType::AGGREGATE: {
            // COUNT(*) reads no column.
            const auto* arg = static_cast<const Aggregate*>(expr)->arg.get();
            if (arg != nullptr && arg->type != ExprType::STAR) CollectReadNames(arg, names, reads_all);
            return;
        }
        case ExprType::STAR:
            reads_all = true;
            return;
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                CollectReadNames(cond.get(), names, reads_all);
                CollectReadNames(result.get(), names, reads_all);
            }
            CollectReadNames(ce->else_clause.get(), names, reads_all);
            return;
        }
    }
    reads_all = true;
}

// Walks the plan: every name its expressions read, and every scan node.
void CollectPlanReads(PlanNode* node, std::unordered_set<std::string>& names, bool& reads_all, std::vector<PlanNode*>& scans) {
    switch (node->type) {
        case PlanNodeType::SEQ_SCAN:
        case PlanNodeType::INDEX_SCAN:
            scans.push_back(node);
            break;
        case PlanNodeType::FILTER:
            CollectReadNames(static_cast<const FilterPlanNode*>(node)->predicate.get(), names, reads_all);
            break;
        case PlanNodeType::HASH_JOIN:
            CollectReadNames(static_cast<const HashJoinPlanNode*>(node)->join_predicate.get(), names, reads_all);
            break;
        case PlanNodeType::NESTED_LOOP_JOIN:
            CollectReadNames(static_cast<const NestedLoopJoinPlanNode*>(node)->predicate.get(), names, reads_all);
            break;
        case PlanNodeType::SORT:
            for (const auto& item : static_cast<const SortPlanNode*>(node)->order_by) CollectReadNames(item.expr.get(), names, reads_all);
            break;
        case PlanNodeType::AGGREGATE: {
            const auto* agg = static_cast<const AggregatePlanNode*>(node);
            for (const auto& e : agg->group_by_exprs) CollectReadNames(e.get(), names, reads_all);
            for (const auto& e : agg->aggregate_exprs) CollectReadNames(e.get(), names, reads_all);
            break;
        }
        case PlanNodeType::PROJECTION:
            for (const auto& e : static_cast<const ProjectionPlanNode*>(node)->expressions) CollectReadNames(e.get(), names, reads_all);
            break;
        case PlanNodeType::LIMIT:
            break;
        default:
            reads_all = true;
            break;
    }
    for (auto& child : node->children) CollectPlanReads(child.get(), names, reads_all, scans);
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

    if (tables.empty()) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, "No tables in FROM clause");
    }

    if (stmt.select_list.empty()) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, "Empty select list");
    }

    // Binding drops qualifiers, so a name in two tables may read the wrong one.
    if (has_left_join) {
        if (auto name = FirstSharedName(stmt, table_infos)) {
            throw DatabaseException(sqlstate::kAmbiguousColumn, "column '" + *name + "' is in more than one table; a query with LEFT JOIN needs unique column names");
        }
    }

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

    // Explicit edges come from JOIN ... ON only. The full edges in info.edges also count
    // WHERE predicates on exactly two tables. One on three or more tables only gets
    // placed once all of them are joined, so it can't tie a new table in.
    std::vector<TableEdge> explicit_edges;
    for (const auto& join : stmt.joins) {
        std::unordered_set<int> refs;
        CollectTableIndices(join.on_condition.get(), tables, table_infos, refs);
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
        StatementReads reads(tables, table_infos);
        for (const auto& item : stmt.select_list) reads.Add(item.expr.get());
        reads.Add(stmt.where_clause.get());
        for (const auto& join : stmt.joins) reads.Add(join.on_condition.get());
        for (const auto& expr : stmt.group_by) reads.Add(expr.get());
        reads.Add(stmt.having.get());
        for (const auto& item : stmt.order_by) reads.Add(item.expr.get());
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
        for (auto& term : SplitConjuncts(std::move(stmt.joins[j].on_condition))) {
            // A table joined later isn't there yet.
            if (const ColumnRef* later = ColumnAfter(term.get(), right, tables, table_infos)) {
                throw DatabaseException(sqlstate::kUndefinedColumn, "column '" + later->column_name + "' is not bound");
            }
            // Only a term reading the right table alone, CASE branches included, filters its scan.
            auto& home = ReadsOnlySlot(term.get(), right, tables, table_infos) ? table_predicates[right] : left_join_terms[right];
            home.push_back(std::move(term));
        }
    }

    if (stmt.where_clause) {
        auto conjuncts = SplitConjuncts(std::move(stmt.where_clause));
        // Parallel planning also pushes filters implied by an OR below the joins.
        if (parallel_planning_) {
            const auto tables_of = [&](const Expression& expr) {
                std::unordered_set<int> refs;
                CollectTableIndices(&expr, tables, table_infos, refs);
                if (HasUnplacedColumn(&expr, tables, table_infos)) refs.insert(-1);  // never factored
                return refs;
            };
            conjuncts = FactorOrConjuncts(std::move(conjuncts), tables_of, nullable_tables);
        }

        for (auto& conj : conjuncts) {
            std::unordered_set<int> refs;
            CollectTableIndices(conj.get(), tables, table_infos, refs);

            // A term reading a nullable table waits above its LEFT join, with the multi-table ones.
            if (refs.size() == 1 && !reads_nullable(refs)) {
                table_predicates[*refs.begin()].push_back(std::move(conj));
            } else {
                if (refs.size() == 2) {
                    AddTableEdges(refs, info.edges);
                    if (parallel_planning_) {
                        if (auto equality = QualifiedJoinEquality(conj.get(), tables, table_infos)) {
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

    std::vector<std::unique_ptr<PlanNode>> scans;
    scans.reserve(tables.size());
    for (size_t i = 0; i < tables.size(); ++i) {
        // Copies of the table's predicates, taken before the scan choice uses them up.
        std::vector<std::unique_ptr<Expression>> skip_hints;
        skip_hints.reserve(table_predicates[i].size());
        for (const auto& pred : table_predicates[i]) skip_hints.push_back(pred->Clone());

        std::vector<std::unique_ptr<Expression>> residual;
        auto scan = IndexSelector::SelectScanStrategy(tables[i].table_name, table_infos[i]->schema, table_predicates[i], residual, catalog_, scan_costs_,
                                                      columnar_costs, columnar_costs != nullptr ? &read_columns[i] : nullptr);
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

    if (tables.size() <= 1) {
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
            CollectTableIndices(pred, tables, table_infos, refs);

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
            const int left_slot = SlotOf(*left, tables, table_infos);
            const int right_slot = SlotOf(*right, tables, table_infos);
            const auto joined = [&](int slot) { return joined_set.find(slot) != joined_set.end(); };
            return (right_slot == new_idx && joined(left_slot)) || (left_slot == new_idx && joined(right_slot));
        };

        // True when pred reads a nullable table and every table it reads is joined.
        const auto ready_above = [&](const Expression* pred) {
            std::unordered_set<int> refs;
            CollectTableIndices(pred, tables, table_infos, refs);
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

    // The terms no scan or join step took filter the whole result here.
    // On one table those are terms I can't place: no column, CASE-only columns,
    // a name no table has (binding then fails it), or a qualifier naming no table
    // (WHERE t2.a = 5 over FROM t), which binds by its bare name.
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

    if (!stmt.group_by.empty() || has_aggregate_in_select() || has_aggregate_in_order_by()) {
        // With no GROUP BY, empty input gives one row of NULL SUM, AVG, MIN, MAX.
        const bool global = stmt.group_by.empty();
        std::vector<std::unique_ptr<Expression>> agg_exprs;
        std::vector<Aggregate::Func> agg_funcs;
        std::vector<std::string> agg_out_names;

        // In-place rewrite: aggregates inside SELECT/ORDER BY expressions are
        // replaced with ColumnRefs pointing at the AggregatePlanNode's output
        // columns. ORDER BY is walked here (not after projection) so the Sort
        // node above it can resolve the column names against the agg schema.
        for (auto& item : stmt.select_list) {
            ExtractAggregates(item.expr, agg_exprs, agg_funcs, agg_out_names);
        }
        for (auto& ob_item : stmt.order_by) {
            ExtractAggregates(ob_item.expr, agg_exprs, agg_funcs, agg_out_names);
        }

        std::vector<Column> agg_columns;

        for (const auto& gb_expr : stmt.group_by) {
            if (const auto* col = dynamic_cast<const ColumnRef*>(gb_expr.get())) {
                for (uint32_t c = 0; c < current->output_schema.GetColumnCount(); ++c) {
                    if (current->output_schema.GetColumn(c).name == col->column_name) {
                        agg_columns.push_back(current->output_schema.GetColumn(c));
                        break;
                    }
                }
            }
        }

        for (size_t i = 0; i < agg_funcs.size(); ++i) {
            TypeId col_type = TypeId::INTEGER;
            switch (agg_funcs[i]) {
                case Aggregate::Func::COUNT:
                    col_type = count_type;
                    break;
                case Aggregate::Func::SUM:
                case Aggregate::Func::AVG:
                    col_type = TypeId::DECIMAL;
                    break;
                case Aggregate::Func::MIN:
                case Aggregate::Func::MAX:
                    col_type = agg_exprs[i]
                        ? ResolveExprType(agg_exprs[i].get(), current->output_schema, count_type)
                        : TypeId::INTEGER;
                    break;
            }
            const bool nullable = AggregateMayBeNull(agg_funcs[i], agg_exprs[i].get(), current->output_schema, global);
            agg_columns.emplace_back(agg_out_names[i], col_type, nullable);
        }

        Schema agg_schema(std::move(agg_columns));
        auto agg_node = std::make_unique<AggregatePlanNode>(std::move(agg_schema));

        agg_node->group_by_exprs = std::move(stmt.group_by);
        agg_node->aggregate_exprs = std::move(agg_exprs);
        agg_node->aggregate_funcs = std::move(agg_funcs);
        agg_node->children.push_back(std::move(current));

        current = std::move(agg_node);
    }

    if (stmt.having) {
        auto having_filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(stmt.having));
        having_filter->children.push_back(std::move(current));
        current = std::move(having_filter);
    }

    {
        std::vector<Column> proj_columns;
        std::vector<std::unique_ptr<Expression>> proj_exprs;

        for (auto& item : stmt.select_list) {
            if (dynamic_cast<StarExpr*>(item.expr.get())) {
                for (uint32_t c = 0; c < current->output_schema.GetColumnCount(); ++c) {
                    const auto& col = current->output_schema.GetColumn(c);
                    proj_columns.push_back(col);

                    auto cr = std::make_unique<ColumnRef>();
                    cr->column_name = col.name;
                    proj_exprs.push_back(std::move(cr));
                }

            } else {
                std::string col_name = item.alias.has_value()
                    ? item.alias.value()
                    : DeriveColumnName(item.expr.get());
                auto col_type = ResolveExprType(item.expr.get(), current->output_schema, count_type);

                proj_columns.emplace_back(col_name, col_type, MayBeNull(*item.expr, current->output_schema));
                proj_exprs.push_back(std::move(item.expr));
            }
        }

        Schema proj_schema(std::move(proj_columns));
        auto proj = std::make_unique<ProjectionPlanNode>(std::move(proj_schema), std::move(proj_exprs));

        proj->children.push_back(std::move(current));
        current = std::move(proj);
    }

    if (!stmt.order_by.empty()) {
        // ORDER BY aggregates were already extracted into ColumnRefs during
        // the aggregate-extraction pass above. Those ColumnRefs must resolve
        // to columns present in the projection output — when an ORDER BY
        // aggregate matches one in SELECT, the shared name ensures both
        // resolve to the same column.
        auto sort = std::make_unique<SortPlanNode>(current->output_schema, std::move(stmt.order_by));
        sort->children.push_back(std::move(current));
        current = std::move(sort);
    }


    if (stmt.limit.has_value()) {
        auto limit_node = std::make_unique<LimitPlanNode>(current->output_schema, stmt.limit.value());
        limit_node->children.push_back(std::move(current));
        current = std::move(limit_node);
    }

    BindPlan(current.get());
    AssignReadColumns(current.get());
#ifndef NDEBUG
    // A columnar scan hands up placeholders for unlisted columns, so none may be read.
    assert(FindUnlistedReads(*current).empty() && "an operator reads a column its scan doesn't list");
#endif
    return current;
}

// A name read anywhere counts for every table that has it, as binding ignores qualifiers.
void Planner::AssignReadColumns(PlanNode* root) const {
    std::unordered_set<std::string> names;
    bool reads_all = false;
    std::vector<PlanNode*> scans;
    CollectPlanReads(root, names, reads_all, scans);

    for (auto* scan : scans) {
        // The scan's schema is its table's schema, so these are table column indexes.
        const auto& columns = scan->output_schema.GetColumns();
        std::vector<uint32_t> read;
        for (uint32_t c = 0; c < columns.size(); ++c) {
            if (reads_all || names.find(columns[c].name) != names.end()) read.push_back(c);
        }
        if (scan->type == PlanNodeType::SEQ_SCAN) {
            static_cast<SeqScanPlanNode*>(scan)->read_columns = std::move(read);
        } else {
            static_cast<IndexScanPlanNode*>(scan)->read_columns = std::move(read);
        }
    }
}

}  // namespace shilmandb
