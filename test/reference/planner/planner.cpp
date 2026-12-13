#include "reference/planner/planner.hpp"
#include "reference/planner/column_usage.hpp"
#include "reference/planner/cost_model.hpp"
#include "reference/planner/expression_binder.hpp"
#include "reference/planner/index_selector.hpp"
#include "reference/planner/join_graph.hpp"
#include "reference/planner/join_order_optimizer.hpp"
#include "reference/planner/name_resolver.hpp"
#include "reference/planner/nullability.hpp"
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
#include <unordered_map>
#include <unordered_set>
#include <utility>

// HasAggregate, DeriveColumnName and a few others also exist in namespace shilmandb,
// and a call with shilmandb arguments finds those too, so this file calls its own as reference::.
namespace shilmandb::reference {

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

// Where each FROM table's column ids point: their slot and their column in its table.
struct ScanColumns {
    std::vector<int> slot{-1};       // by id; -1 for id 0 and ones the planner made
    std::vector<uint32_t> column{0};  // by id: the column's index in its slot

    // Notes that column id is column c of slot s.
    void Add(uint32_t id, int s, uint32_t c) {
        if (id >= slot.size()) {
            slot.resize(id + 1, -1);
            column.resize(id + 1, 0);
        }
        slot[id] = s;
        column[id] = c;
    }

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

// Left columns, then right ones.
auto BuildJoinSchema(const Schema& left, const Schema& right) -> Schema {
    std::vector<Column> columns;
    columns.reserve(left.GetColumnCount() + right.GetColumnCount());

    for (uint32_t i = 0; i < left.GetColumnCount(); ++i) {
        columns.push_back(left.GetColumn(i));
    }
    for (uint32_t i = 0; i < right.GetColumnCount(); ++i) {
        columns.push_back(right.GetColumn(i));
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

// A subquery, a VALUES list or a table's column aliases are refused before any
// table lookup, so empty names never reach the catalog.
void RefuseFromItemsNotBuilt(const SelectStatement& stmt) {
    const auto refuse = [](const TableRef& ref) {
        if (ref.kind == TableRefKind::DERIVED) throw DatabaseException(sqlstate::kFeatureNotSupported, "a subquery in FROM isn't supported yet");
        if (ref.kind == TableRefKind::VALUES) throw DatabaseException(sqlstate::kFeatureNotSupported, "VALUES isn't supported yet");
        if (!ref.column_aliases.empty()) throw DatabaseException(sqlstate::kFeatureNotSupported, "column aliases on a table isn't supported yet");
    };
    for (const auto& ref : stmt.from_clause) refuse(ref);
    for (const auto& join : stmt.joins) refuse(join.right_table);
}

// Refuses the query shapes that parse but that the frozen executor doesn't run.
void RefuseShapesNotBuilt(const SelectStatement& stmt) {
    const auto refuse = [](const std::string& shape) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, shape + " isn't supported yet");
    };
    if (stmt.from_clause.empty()) refuse("SELECT without FROM");
    if (stmt.distinct) refuse("DISTINCT");
    if (!stmt.distinct_on.empty()) refuse("DISTINCT ON");
    for (const auto& item : stmt.order_by) {
        if (item.output && item.expr->type != ExprType::COLUMN_REF) refuse("ORDER BY position");
    }

    const auto distinct_in = [](const auto& items) {
        return std::any_of(items.begin(), items.end(), [](const auto& item) { return reference::HasAggregate(item.expr.get(), true); });
    };
    if (distinct_in(stmt.select_list) || distinct_in(stmt.order_by) || reference::HasAggregate(stmt.having.get(), true)) {
        refuse("DISTINCT inside an aggregate");
    }

    for (const auto& item : stmt.order_by) {
        if (item.nulls_first) refuse(*item.nulls_first ? "NULLS FIRST" : "NULLS LAST");
    }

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
    if (reference::HasAggregate(stmt.having.get())) refuse("HAVING with an aggregate");
}

// The aggregates a query computes, each with its output column's name and id.
struct AggregateOutputs {
    std::vector<std::unique_ptr<Expression>> exprs;
    std::vector<Aggregate::Func> funcs;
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
            if (aggs.funcs[i] == agg->func && reference::ExpressionEquals(aggs.exprs[i].get(), agg->arg.get())) {
                expr = ReferTo(aggs.names[i], aggs.ids[i]);
                return;
            }
        }

        // A plain argument names the output; any other gets its position.
        std::string out_name = reference::DeriveColumnName(agg);
        if (agg->arg && agg->arg->type != ExprType::COLUMN_REF) out_name += "_" + std::to_string(aggs.exprs.size());

        aggs.funcs.push_back(agg->func);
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

// Throws Postgres's 42803 for the first column in expr still read from a FROM table:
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
// COUNT is INTEGER, as tuple mode typed it.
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
                return TypeId::INTEGER;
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
    return TypeId::INTEGER;
}

// An expression's result type. When only NULL literals set it, it's VARCHAR,
// as Postgres reads an unknown type as text.
auto ResolveExprType(const Expression* expr, const Schema& schema) -> TypeId {
    const TypeId type = ResolveTypeOrUnknown(expr, schema);
    return type == TypeId::INVALID ? TypeId::VARCHAR : type;
}

// An aggregate's type: COUNT is INTEGER, SUM and AVG DECIMAL, MIN / MAX the argument's.
TypeId AggregateType(Aggregate::Func func, const Expression* arg, const Schema& input) {
    switch (func) {
        case Aggregate::Func::COUNT:
        case Aggregate::Func::SUM_COUNTS:
            return TypeId::INTEGER;
        case Aggregate::Func::SUM:
        case Aggregate::Func::AVG:
            return TypeId::DECIMAL;
        case Aggregate::Func::MIN:
        case Aggregate::Func::MAX:
            return arg ? ResolveExprType(arg, input) : TypeId::INTEGER;
    }
    return TypeId::INTEGER;
}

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

auto Planner::Plan(SelectStatement stmt) -> std::unique_ptr<PlanNode> {
    join_info_ = JoinOrderInfo{};
    step_nodes_.clear();
    scan_nodes_.clear();

    std::unique_ptr<PlanNode> root = PlanSelect(std::move(stmt));
    BindPlan(root.get());
    AssignReadColumns(root.get());
#ifndef NDEBUG
    // A columnar scan hands up placeholders for unlisted columns, so none may be read.
    assert(FindUnlistedReads(*root).empty() && "an operator reads a column its scan doesn't list");
#endif
    return root;
}

auto Planner::PlanSelect(SelectStatement stmt) -> std::unique_ptr<PlanNode> {
    RefuseFromItemsNotBuilt(stmt);

    // Outer joins are refused before any planning.
    const bool has_left_join = std::any_of(stmt.joins.begin(), stmt.joins.end(), [](const JoinClause& join) { return join.join_type == JoinType::LEFT; });
    if (has_left_join) throw DatabaseException(sqlstate::kFeatureNotSupported, "LEFT JOIN isn't supported yet");

    if (stmt.select_list.empty()) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, "Empty select list");
    }

    // FROM slots: the comma tables, then each JOIN's table, made as Postgres reaches them.
    const size_t commas = stmt.from_clause.size();
    const size_t slot_count = commas + stmt.joins.size();
    std::vector<TableRef> tables(slot_count);                // per slot, the name and alias the join search reads
    std::vector<TableInfo*> table_infos(slot_count, nullptr);  // each table's catalog entry

    // Every FROM table's columns get ids, and every name resolves to one of them.
    // The ids stay on the scans' schemas, so binding finds the right column.
    uint32_t next_id = 1;
    const MakeScopeItem make = [&](size_t slot) {
        const TableRef& ref = slot < commas ? stmt.from_clause[slot] : stmt.joins[slot - commas].right_table;
        TableInfo* info = catalog_->GetTable(ref.table_name);
        if (!info) throw DatabaseException(sqlstate::kUndefinedTable, "Table not found: " + ref.table_name);
        table_infos[slot] = info;

        std::vector<Column> columns = info->schema.GetColumns();
        for (Column& column : columns) column.id = next_id++;
        tables[slot] = TableRef{ref.table_name, ref.alias};

        ScopeItem item;
        item.range_name = ref.alias.value_or(ref.table_name);
        item.table_name = ref.table_name;
        item.columns = Schema(std::move(columns));
        return item;
    };
    const std::vector<ScopeItem> scope = reference::ResolveNames(stmt, make);

    ScanColumns ids;
    for (size_t i = 0; i < scope.size(); ++i) {
        const auto& columns = scope[i].columns.GetColumns();
        for (uint32_t c = 0; c < columns.size(); ++c) ids.Add(columns[c].id, static_cast<int>(i), c);
    }
    RefuseShapesNotBuilt(stmt);
#ifndef NDEBUG
    // ORDER BY matched these names; the projection below must give exactly them.
    const std::vector<std::string> visible_names = reference::OutputNames(stmt.select_list);
#endif

    JoinOrderInfo& info = join_info_;
    const std::vector<int>* forced = forced_order_ ? &*forced_order_ : nullptr;
    for (const TableRef& table : tables) info.tables.push_back(table.table_name);

    // An inner join's ON terms reading fewer than two tables filter as WHERE terms do.
    // An ON with no such term stays exactly as written.
    const auto under_two_tables = [&](const Expression* term) {
        std::unordered_set<int> refs;
        CollectTableIndices(term, ids, refs);
        return refs.size() < 2;
    };

    std::vector<std::unique_ptr<Expression>> on_filters;
    for (auto& join : stmt.joins) {
        if (!AnyConjunct(join.on_condition.get(), under_two_tables)) continue;
        std::vector<std::unique_ptr<Expression>> kept;
        for (auto& term : SplitConjuncts(std::move(join.on_condition))) {
            (under_two_tables(term.get()) ? on_filters : kept).push_back(std::move(term));
        }
        join.on_condition = CombinePredicates(kept);
    }

    // Edges come from JOIN ... ON and from WHERE predicates on exactly two tables.
    // One on three or more tables only gets placed once all of them are joined,
    // so it can't tie a new table in.
    for (const auto& join : stmt.joins) {
        std::unordered_set<int> refs;
        CollectTableIndices(join.on_condition.get(), ids, refs);
        AddTableEdges(refs, info.edges);
    }

    std::vector<std::vector<std::unique_ptr<Expression>>> table_predicates(tables.size());
    std::vector<std::unique_ptr<Expression>> residual_predicates;

    if (stmt.where_clause || !on_filters.empty()) {
        auto conjuncts = SplitConjuncts(std::move(stmt.where_clause));
        // The inner ONs' terms on fewer than two tables go where these would.
        for (auto& term : on_filters) conjuncts.push_back(std::move(term));

        for (auto& conj : conjuncts) {
            std::unordered_set<int> refs;
            CollectTableIndices(conj.get(), ids, refs);

            if (refs.size() == 1) {
                table_predicates[*refs.begin()].push_back(std::move(conj));
            } else {
                if (refs.size() == 2) AddTableEdges(refs, info.edges);
                residual_predicates.push_back(std::move(conj));
            }
        }
    }

    std::sort(info.edges.begin(), info.edges.end());
    info.edges.erase(std::unique(info.edges.begin(), info.edges.end()), info.edges.end());

    if (forced != nullptr) ValidateForcedOrder(*forced, tables.size(), info.edges);

    // Rows each table keeps after its own filters, before the scans use up the predicates.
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
        auto scan = IndexSelector::SelectScanStrategy(tables[i].table_name, scope[i].columns, table_predicates[i], residual, catalog_, scan_costs_);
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

    // The join tree.
    std::unique_ptr<PlanNode> current;

    if (tables.size() <= 1) {
        info.order = {0};
        info.source = forced != nullptr ? JoinOrderSource::FORCED : JoinOrderSource::SINGLE_TABLE;
        info.est_step_rows = {info.est_scan_rows[0]};
        info.est_cost = info.est_step_rows[0];

        current = std::move(scans[0]);
        step_nodes_.push_back(current.get());
    } else {
        // The join formula sees each table's filtered row count; distinct counts stay as they are.
        std::vector<TableStats> stats;
        stats.reserve(tables.size());
        for (size_t i = 0; i < tables.size(); ++i) {
            stats.push_back(table_infos[i]->stats);
            stats.back().row_count = static_cast<uint64_t>(info.est_scan_rows[i]);
        }

        std::vector<int> order;
        if (forced != nullptr) {
            order = *forced;
            info.source = JoinOrderSource::FORCED;
        } else {
            info.source = JoinOrderSource::CLASSICAL;
            order = JoinOrderOptimizer::FindBestOrder(tables, stmt.joins, stats, info.edges);
        }

        // Record the estimates now: the loop below moves the ON conditions out of stmt.joins.
        info.order = order;
        info.est_step_rows = JoinOrderOptimizer::EstimateStepRows(order, tables, stmt.joins, stats);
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

        for (size_t k = 1; k < order.size(); ++k) {
            const int new_idx = order[k];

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

            // Equalities key the hash join; everything else filters above it.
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

    // The terms no scan or join step took filter the whole result here (WHERE 1 = 0).
    if (!residual_predicates.empty()) {
        auto residual = CombinePredicates(residual_predicates);
        auto filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(residual));
        filter->children.push_back(std::move(current));
        current = std::move(filter);
    }

    const auto has_aggregate_in = [](const auto& items) {
        return std::any_of(items.begin(), items.end(), [](const auto& item) { return reference::HasAggregate(item.expr.get()); });
    };

    if (!stmt.group_by.empty() || has_aggregate_in(stmt.select_list) || has_aggregate_in(stmt.order_by)) {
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

        // Each key is a plain column, copied as a new column; what reads it above reads that copy.
        std::vector<Column> agg_columns;
        std::unordered_map<uint32_t, uint32_t> key_of;
        for (const auto& gb_expr : stmt.group_by) {
            const auto* col = static_cast<const ColumnRef*>(gb_expr.get());
            for (uint32_t c = 0; c < current->output_schema.GetColumnCount(); ++c) {
                const Column& input = current->output_schema.GetColumn(c);
                if (col->column_id != 0 ? input.id == col->column_id : input.name == col->column_name) {
                    agg_columns.push_back(input);
                    agg_columns.back().id = next_id++;
                    if (col->column_id != 0) key_of.emplace(col->column_id, agg_columns.back().id);
                    break;
                }
            }
        }

        for (size_t i = 0; i < aggs.funcs.size(); ++i) {
            const TypeId col_type = AggregateType(aggs.funcs[i], aggs.exprs[i].get(), current->output_schema);
            const bool nullable = AggregateMayBeNull(aggs.funcs[i], aggs.exprs[i].get(), current->output_schema, global);
            agg_columns.emplace_back(aggs.names[i], col_type, nullable);
            agg_columns.back().id = aggs.ids[i];
        }

        // A sort key naming an output reads that output, so it's left alone here.
        for (auto& item : stmt.select_list) RemapColumns(item.expr.get(), key_of);
        for (auto& item : stmt.order_by) {
            if (!item.output) RemapColumns(item.expr.get(), key_of);
        }
        RemapColumns(stmt.having.get(), key_of);

        // What still reads a FROM table is outside every key and aggregate, checked in
        // Postgres's order: the select list, sort keys, then HAVING.
        for (const auto& item : stmt.select_list) CheckGrouped(item.expr.get(), ids, scope);
        for (const auto& item : stmt.order_by) {
            if (!item.output) CheckGrouped(item.expr.get(), ids, scope);
        }
        CheckGrouped(stmt.having.get(), ids, scope);

        auto agg_node = std::make_unique<AggregatePlanNode>(Schema(std::move(agg_columns)));
        agg_node->group_by_exprs = std::move(stmt.group_by);
        agg_node->aggregate_exprs = std::move(aggs.exprs);
        agg_node->aggregate_funcs = std::move(aggs.funcs);
        agg_node->children.push_back(std::move(current));
        current = std::move(agg_node);
    }

    if (stmt.having) {
        auto having_filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(stmt.having));
        having_filter->children.push_back(std::move(current));
        current = std::move(having_filter);
    }

    // Each output is a new column. A plain column selected is what an ORDER BY
    // reading that column sorts by (output_of: the column's id to its output's id).
    {
        std::unordered_map<uint32_t, uint32_t> output_of;
        std::vector<Column> proj_columns;
        std::vector<std::unique_ptr<Expression>> proj_exprs;

        for (auto& item : stmt.select_list) {
            std::string col_name = item.alias.has_value() ? item.alias.value() : reference::DeriveColumnName(item.expr.get());
            auto col_type = ResolveExprType(item.expr.get(), current->output_schema);

            proj_columns.emplace_back(col_name, col_type, MayBeNull(*item.expr, current->output_schema));
            proj_columns.back().id = next_id++;
            assert(col_name == visible_names[proj_columns.size() - 1] && "an output's name differs from the one ORDER BY matched");
            if (const auto* col = dynamic_cast<const ColumnRef*>(item.expr.get()); col != nullptr && col->column_id != 0) {
                output_of.emplace(col->column_id, proj_columns.back().id);
            }
            proj_exprs.push_back(std::move(item.expr));
        }

        // A sort key naming an output sorts by it; one reading only selected columns
        // reads their outputs. Any other is refused.
        for (auto& item : stmt.order_by) {
            if (item.output) {
                const Column& out = proj_columns[*item.output];
                if (auto* col = dynamic_cast<ColumnRef*>(item.expr.get())) {
                    col->column_id = out.id;
                } else {
                    item.expr = ReferTo(out.name, out.id);
                }
            } else if (ReadsOnlyOutputs(item.expr.get(), output_of)) {
                RemapColumns(item.expr.get(), output_of);
            } else {
                throw DatabaseException(sqlstate::kFeatureNotSupported, "ORDER BY a key that isn't selected isn't supported yet");
            }
        }

        auto proj = std::make_unique<ProjectionPlanNode>(Schema(std::move(proj_columns)), std::move(proj_exprs));
        proj->children.push_back(std::move(current));
        current = std::move(proj);
    }

    if (!stmt.order_by.empty()) {
        auto sort = std::make_unique<SortPlanNode>(current->output_schema, std::move(stmt.order_by));
        sort->children.push_back(std::move(current));
        current = std::move(sort);
    }

    // LIMIT n, a non-negative integer as written; any other was refused above.
    if (stmt.limit) {
        const std::optional<int64_t> limit = LimitCount(stmt.limit.get());
        if (!limit) throw DatabaseException(sqlstate::kInternalError, "the planner can't build a LIMIT other than a non-negative integer");
        auto limit_node = std::make_unique<LimitPlanNode>(current->output_schema, *limit);
        limit_node->children.push_back(std::move(current));
        current = std::move(limit_node);
    }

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

}  // namespace shilmandb::reference
