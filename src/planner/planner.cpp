#include "planner/planner.hpp"
#include "planner/join_order_optimizer.hpp"
#include "planner/index_selector.hpp"
#include "planner/cost_model.hpp"
#include "planner/expression_binder.hpp"
#include "planner/expression_types.hpp"
#include "planner/column_usage.hpp"
#include "planner/or_factoring.hpp"
#include "planner/outer_joins.hpp"
#include "planner/nullability.hpp"
#include "planner/name_resolver.hpp"
#include "planner/row_counts.hpp"
#include "planner/constant_folder.hpp"
#include "planner/scan_columns.hpp"
#include "planner/subqueries.hpp"
#include "planner/type_unify.hpp"
#include "planner/windows.hpp"
#include "common/exception.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <exception>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef SHILMANDB_HAS_LIBTORCH
#include "planner/learned_join_optimizer.hpp"
#endif

namespace shilmandb {

// One WITH query while the queries in its scope are planned.
struct CteDef {
    const CommonTableExpr* cte{nullptr};  // its name, column list and query, never planned itself
    const CteScope* scope{nullptr};       // what its own query sees
    std::vector<ScopeItem> outer;         // enclosing levels' items, known but out of reach
    EnclosingLevels enclosing;            // the query levels around its own, its WITH's level first
    size_t uses{0};                       // FROM items naming it, counted as Postgres counts them
    bool materialized{false};             // computed once into a buffer
    Schema columns;                       // its columns, renamed by its column list
    double rows{0.0};                     // its row estimate
    uint32_t buffer_id{0};                // ties its readers to its Materialize
    std::unique_ptr<PlanNode> plan;       // its definition, planned at its first reference
    std::vector<std::string> type_names;  // its columns' names in a set operation's messages, when buffered
};

CteDef* CteScope::Find(const std::string& name) const {
    for (const CteScope* level = this; level != nullptr; level = level->parent) {
        if (level->defs == nullptr) continue;
        for (size_t i = 0; i < level->visible; ++i) {
            if ((*level->defs)[i].cte->name == name) return &(*level->defs)[i];
        }
    }
    return nullptr;
}

bool CteScope::IsFuture(const std::string& name) const {
    for (const CteScope* level = this; level != nullptr; level = level->parent) {
        if (level->defs == nullptr) continue;
        const auto& defs = *level->defs;
        if (std::any_of(defs.begin() + static_cast<std::ptrdiff_t>(level->visible), defs.end(), [&](const CteDef& d) { return d.cte->name == name; })) return true;
    }
    return false;
}

size_t SlotIndex(int slot) {
    if (slot < 0) throw DatabaseException(sqlstate::kInternalError, "a term among the joins reads outside its level");
    return static_cast<size_t>(slot);
}

// Each column adds its slot, or kOutsideLevel when it's an enclosing query's. A subquery or
// a window call adds kOutsideLevel for its result, plus the slot of each column of this level it reads.
void CollectTableIndices(const Expression* expr, const ScanColumns& ids, std::unordered_set<int>& indices) {
    if (!expr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            const auto* col = static_cast<const ColumnRef*>(expr);
            if (col->outer_level > 0) {
                indices.insert(kOutsideLevel);
            } else {
                ids.AddSlots(col->column_id, indices);
            }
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
        case ExprType::SUBQUERY:
            // Inside, a column reaching out exactly as many levels as it sits in is this level's.
            indices.insert(kOutsideLevel);
            ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t depth) {
                if (col.outer_level == depth) ids.AddSlots(col.column_id, indices);
                if (col.outer_level > depth) indices.insert(kOutsideLevel);
            });
            return;
        case ExprType::WINDOW:
            // Its value exists only above every join, so no table or join step can give it.
            indices.insert(kOutsideLevel);
            ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { CollectTableIndices(part.get(), ids, indices); });
            return;
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

namespace {

// Puts a value in a slot for a scope, and the old one back however the scope ends.
template <typename T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), old_(std::exchange(slot, std::move(value))) {}
    ~ScopedValue() { slot_ = std::move(old_); }
    ScopedValue(const ScopedValue&) = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

private:
    T& slot_;
    T old_;
};

// What a FROM item's query or a WITH query sees in place of the level it sits in:
// none of that level's items, though the levels around it count on.
const std::vector<ScopeItem> kNoItems;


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


// Per table slot, the columns the statement reads, by id; a star reads every column.
class StatementReads {
public:
    StatementReads(const ScanColumns& ids, const std::vector<ScopeItem>& scope) : ids_(ids), read_(scope.size()) {
        for (size_t i = 0; i < scope.size(); ++i) read_[i].assign(scope[i].columns.GetColumnCount(), false);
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
            case ExprType::SUBQUERY:
                // Its own columns' ids belong to no slot here; this level's ones it reads do.
                ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t) { AddColumn(col); });
                return;
            case ExprType::WINDOW:
                ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { Add(part.get()); });
                return;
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
    void AddColumn(const ColumnRef& col) { AddId(col.column_id); }

    // A merged column reads both columns it merges; a subquery's column what its join reads.
    void AddId(uint32_t id) {
        if (id < ids_.slot.size() && ids_.slot[id] >= 0) {
            read_[static_cast<size_t>(ids_.slot[id])][ids_.column[id]] = true;
            return;
        }
        const auto found = ids_.merged.find(id);
        if (found != ids_.merged.end()) {
            AddId(found->second.first);
            AddId(found->second.second);
            return;
        }
        const auto through = ids_.via.find(id);
        if (through == ids_.via.end()) return;
        for (const uint32_t read : through->second) AddId(read);
    }

    const ScanColumns& ids_;
    std::vector<std::vector<bool>> read_;
};

// The two columns of `column = column` across two tables, read by id; else nothing.
auto CrossSlotEquality(const Expression* expr, const ScanColumns& ids) -> std::optional<std::pair<const ColumnRef*, const ColumnRef*>> {
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (!bin || bin->op != BinaryOp::Op::EQ) return std::nullopt;
    const auto* left = dynamic_cast<const ColumnRef*>(bin->left.get());
    const auto* right = dynamic_cast<const ColumnRef*>(bin->right.get());
    if (!left || !right) return std::nullopt;

    const int left_slot = ids.SlotOf(*left);
    const int right_slot = ids.SlotOf(*right);
    if (left_slot < 0 || right_slot < 0 || left_slot == right_slot) return std::nullopt;
    return std::make_pair(left, right);
}

// Moves each term passing `ready` from `from` to the end of `to`, in order.
template <typename Ready>
void TakeReady(std::vector<std::unique_ptr<Expression>>& from, const Ready& ready, std::vector<std::unique_ptr<Expression>>& to) {
    for (auto it = from.begin(); it != from.end();) {
        if (ready(it->get())) {
            to.push_back(std::move(*it));
            it = from.erase(it);
        } else {
            ++it;
        }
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


// Left columns, then right ones; an outer join's padded side may be NULL.
auto BuildJoinSchema(const Schema& left, const Schema& right, bool right_nullable = false, bool left_nullable = false) -> Schema {
    std::vector<Column> columns;
    columns.reserve(left.GetColumnCount() + right.GetColumnCount());

    for (uint32_t i = 0; i < left.GetColumnCount(); ++i) {
        columns.push_back(left.GetColumn(i));
        if (left_nullable) columns.back().nullable = true;
    }

    for (uint32_t i = 0; i < right.GetColumnCount(); ++i) {
        columns.push_back(right.GetColumn(i));
        if (right_nullable) columns.back().nullable = true;
    }
    return Schema(std::move(columns));
}

// One join of a query level, in written order. The planner owns the list, so joins
// it makes itself can be added beside the written ones.
struct LevelJoin {
    JoinType type{JoinType::INNER};  // as simplified; CROSS reads as INNER
    const Expression* on{nullptr};   // its ON, read only; null for none, and once the ON is split up
    bool keeps_merge{false};         // a FULL join with merged USING columns, never simplified
};

bool IsInner(JoinType type) { return type == JoinType::INNER || type == JoinType::CROSS; }

// The AND-separated terms of expr, in order, left in place.
void CollectConjuncts(const Expression* expr, std::vector<const Expression*>& out) {
    if (expr == nullptr) return;
    if (expr->type == ExprType::BINARY_OP) {
        const auto* bin = static_cast<const BinaryOp*>(expr);
        if (bin->op == BinaryOp::Op::AND) {
            CollectConjuncts(bin->left.get(), out);
            CollectConjuncts(bin->right.get(), out);
            return;
        }
    }
    out.push_back(expr);
}

// Turns outer joins inner, or a FULL join one-sided, when a term above them drops
// every row they pad. Terms above a join: WHERE's and later inner joins' ON terms.
// A domain's slot (domain) is on no side: a RIGHT or FULL join hands its values up
// for the rows it pads too, so a term on them drops none of those rows.
void SimplifyOuterJoins(std::vector<LevelJoin>& joins, size_t commas, const Expression* where, const ScanColumns& ids, int domain = -1) {
    std::vector<const Expression*> where_terms;
    CollectConjuncts(where, where_terms);
    // Slots first .. end - 1 as one side; a column of any other slot isn't on it.
    const auto side = [&ids, domain](size_t first, size_t end) -> InSide {
        return [&ids, first, end, domain](const ColumnRef& col) {
            const int s = ids.SlotOf(col);
            return s >= 0 && s != domain && static_cast<size_t>(s) >= first && static_cast<size_t>(s) < end;
        };
    };

    for (bool changed = true; changed;) {
        changed = false;
        for (size_t j = 0; j < joins.size(); ++j) {
            LevelJoin& join = joins[j];
            if (IsInner(join.type) || join.keeps_merge) continue;
            std::vector<const Expression*> above = where_terms;
            for (size_t k = j + 1; k < joins.size(); ++k) {
                if (IsInner(joins[k].type)) CollectConjuncts(joins[k].on, above);
            }

            const size_t right = commas + j;
            const auto strict_for = [&](const InSide& in_side) {
                return std::any_of(above.begin(), above.end(), [&](const Expression* term) { return IsStrictFor(*term, in_side); });
            };

            // The left side is the chain so far: the last FROM item and the joins before this one.
            const bool left_strict = join.type != JoinType::LEFT && strict_for(side(commas - 1, right));
            const bool right_strict = join.type != JoinType::RIGHT && strict_for(side(right, right + 1));
            JoinType now = join.type;
            if (join.type == JoinType::LEFT && right_strict) now = JoinType::INNER;
            if (join.type == JoinType::RIGHT && left_strict) now = JoinType::INNER;
            if (join.type == JoinType::FULL) {
                if (left_strict && right_strict) {
                    now = JoinType::INNER;
                } else if (left_strict) {
                    now = JoinType::LEFT;
                } else if (right_strict) {
                    now = JoinType::RIGHT;
                }
            }
            if (now != join.type) {
                join.type = now;
                changed = true;
            }
        }
    }
}

// A level's joins in written order. A RIGHT join of one FROM item is that item
// LEFT-joined after its right side. A FULL join, or a RIGHT join of more, pads every
// slot joined before it, so the comma items before the joins join after them.
struct WrittenJoins {
    std::vector<int> order;                 // slots in the order they join
    std::vector<size_t> position;           // per slot: its place in order
    std::vector<JoinType> step;             // per slot: the join adding it; INNER for a FROM item or inner join
    std::vector<int> on_join;               // per slot added by an outer join: the JOIN whose ON it takes, else -1
    std::vector<std::vector<size_t>> pads;  // per slot: the positions of the steps that pad it
    std::vector<bool> inside_barrier;       // per JOIN: a FULL join, or a RIGHT join of more, comes after it
    bool any_outer{false};
};

WrittenJoins WriteJoins(const std::vector<LevelJoin>& joins, size_t commas) {
    WrittenJoins w;
    const size_t slots = commas + joins.size();
    w.step.assign(slots, JoinType::INNER);
    w.on_join.assign(slots, -1);
    w.pads.resize(slots);
    w.inside_barrier.assign(joins.size(), false);
    bool barrier = false;
    for (size_t j = joins.size(); j-- > 0;) {
        w.inside_barrier[j] = barrier;
        const JoinType type = joins[j].type;
        const size_t slot = j == 0 && type == JoinType::RIGHT ? commas - 1 : commas + j;
        if (IsInner(type)) continue;
        w.step[slot] = type == JoinType::RIGHT && j == 0 ? JoinType::LEFT : type;
        w.on_join[slot] = static_cast<int>(j);
        w.any_outer = true;
        if (w.step[slot] != JoinType::LEFT) barrier = true;
    }

    std::vector<int> chain;
    if (!joins.empty()) chain.push_back(static_cast<int>(commas - 1));
    for (size_t j = 0; j < joins.size(); ++j) chain.push_back(static_cast<int>(commas + j));
    if (!joins.empty() && joins[0].type == JoinType::RIGHT) std::swap(chain[0], chain[1]);

    std::vector<int> earlier;
    const size_t before_chain = joins.empty() ? commas : commas - 1;
    for (size_t i = 0; i < before_chain; ++i) earlier.push_back(static_cast<int>(i));
    // With a barrier, the comma items before the chain join after it.
    w.order = barrier ? chain : earlier;
    w.order.insert(w.order.end(), barrier ? earlier.begin() : chain.begin(), barrier ? earlier.end() : chain.end());

    w.position.assign(slots, 0);
    for (size_t k = 0; k < w.order.size(); ++k) {
        const auto s = static_cast<size_t>(w.order[k]);
        w.position[s] = k;
        switch (w.step[s]) {
            case JoinType::LEFT: w.pads[s].push_back(k); break;
            case JoinType::RIGHT:
                for (size_t i = 0; i < k; ++i) w.pads[static_cast<size_t>(w.order[i])].push_back(k);
                break;
            case JoinType::FULL:
                for (size_t i = 0; i <= k; ++i) w.pads[static_cast<size_t>(w.order[i])].push_back(k);
                break;
            case JoinType::INNER:
            case JoinType::CROSS:
            case JoinType::SEMI:
            case JoinType::ANTI:
            case JoinType::MARK:
            case JoinType::SINGLE: break;  // the last four never come from written joins
        }
    }
    return w;
}

// The orders that keep the level's outer joins: each LEFT step after the slots its ON
// reads, an inner slot whose terms read a padded slot after it, barriers in place.
OrderRules BuildOrderRules(const WrittenJoins& w, const std::vector<LevelJoin>& joins, size_t commas, const Expression* where, const ScanColumns& ids) {
    OrderRules rules;
    if (joins.empty()) return rules;
    rules.chain_start = static_cast<int>(commas) - 1;
    const size_t slots = w.step.size();

    for (size_t slot = 0; slot < slots; ++slot) {
        const JoinType step = w.step[slot];
        if (step == JoinType::RIGHT || step == JoinType::FULL) rules.barriers.push_back(static_cast<int>(slot));
        if (step != JoinType::LEFT) continue;
        std::unordered_set<int> refs;
        CollectTableIndices(joins[static_cast<size_t>(w.on_join[slot])].on, ids, refs);
        refs.erase(static_cast<int>(slot));
        std::vector<int> needs(refs.begin(), refs.end());
        // An ON reading nothing on the left needs the whole left side, as in Postgres.
        if (needs.empty()) {
            for (size_t s = static_cast<size_t>(rules.chain_start); s < slots; ++s) {
                if (s != slot && w.position[s] < w.position[slot]) needs.push_back(static_cast<int>(s));
            }
        }

        std::sort(needs.begin(), needs.end());
        rules.special.push_back(SpecialJoin{static_cast<int>(slot), std::move(needs)});
    }

    std::vector<const Expression*> terms;
    CollectConjuncts(where, terms);
    for (const LevelJoin& join : joins) {
        if (IsInner(join.type)) CollectConjuncts(join.on, terms);
    }

    for (const Expression* term : terms) {
        std::unordered_set<int> refs;
        CollectTableIndices(term, ids, refs);
        for (const SpecialJoin& special : rules.special) {
            if (refs.find(special.slot) == refs.end()) continue;
            for (const int s : refs) {
                const size_t at = SlotIndex(s);
                const bool needed = std::find(special.needs.begin(), special.needs.end(), s) != special.needs.end();
                // Only an inner slot written after the padded one; the written order always passes.
                if (s == special.slot || needed || w.step[at] != JoinType::INNER) continue;
                if (w.position[at] < w.position[static_cast<size_t>(special.slot)]) continue;
                rules.after.emplace_back(special.slot, s);
            }
        }
    }

    std::sort(rules.after.begin(), rules.after.end());
    rules.after.erase(std::unique(rules.after.begin(), rules.after.end()), rules.after.end());
    return rules;
}

// True for a FULL join's merged column: a new one, neither side's own.
bool IsFullMerge(const MergedColumn& m) { return m.id != m.left_id && m.id != m.right_id; }

// A FULL join's merged USING columns after every column the join hands up:
// each the left's value when it isn't NULL, else the right's.
std::unique_ptr<PlanNode> AddMergedColumns(std::unique_ptr<PlanNode> join, const std::vector<MergedColumn>& merged) {
    const Schema& in = join->output_schema;
    const auto ref = [&in](uint32_t id) {
        auto col = std::make_unique<ColumnRef>();
        col->column_id = id;
        for (const Column& c : in.GetColumns()) {
            if (c.id == id) col->column_name = c.name;
        }
        return col;
    };
    std::vector<Column> columns = in.GetColumns();
    std::vector<std::unique_ptr<Expression>> exprs;
    for (const Column& c : in.GetColumns()) exprs.push_back(ref(c.id));
    for (const MergedColumn& m : merged) {
        if (!IsFullMerge(m)) continue;
        auto known = std::make_unique<NullTest>();
        known->operand = ref(m.left_id);
        known->negated = true;
        auto pick = std::make_unique<CaseExpression>();
        pick->when_clauses.emplace_back(std::move(known), ref(m.left_id));
        pick->else_clause = ref(m.right_id);
        Column column(m.name, m.type != TypeId::INVALID ? m.type : ResolveExprType(pick.get(), in), true);
        column.id = m.id;
        columns.push_back(std::move(column));
        exprs.push_back(std::move(pick));
    }

    auto projection = std::make_unique<ProjectionPlanNode>(Schema(std::move(columns)), std::move(exprs));
    projection->children.push_back(std::move(join));
    return projection;
}

// Each domain value (left, right) of a RIGHT or FULL join over the domain, as one column
// with the left's id: the right's value, or under FULL the left's unless it's NULL.
// Every other column of the join passes through.
std::unique_ptr<PlanNode> KeepDomainValues(std::unique_ptr<PlanNode> join, const std::vector<std::pair<Column, Column>>& sides, bool full) {
    const auto is_side = [&](uint32_t id) { return std::any_of(sides.begin(), sides.end(), [id](const auto& s) { return s.first.id == id || s.second.id == id; }); };
    const auto ref = [](const Column& c) {
        auto col = std::make_unique<ColumnRef>();
        col->column_name = c.name;
        col->column_id = c.id;
        return col;
    };
    std::vector<Column> columns;
    std::vector<std::unique_ptr<Expression>> exprs;
    for (const Column& c : join->output_schema.GetColumns()) {
        if (is_side(c.id)) continue;
        columns.push_back(c);
        exprs.push_back(ref(c));
    }
    for (const auto& [left, right] : sides) {
        columns.push_back(left);
        columns.back().nullable = true;
        if (!full) {
            exprs.push_back(ref(right));
            continue;
        }
        auto known = std::make_unique<NullTest>();
        known->operand = ref(left);
        known->negated = true;
        auto pick = std::make_unique<CaseExpression>();
        pick->when_clauses.emplace_back(std::move(known), ref(left));
        pick->else_clause = ref(right);
        exprs.push_back(std::move(pick));
    }
    auto projection = std::make_unique<ProjectionPlanNode>(Schema(std::move(columns)), std::move(exprs));
    projection->children.push_back(std::move(join));
    return projection;
}

// Which parts of an expression FirstColumn looks in, beside the plain ones.
struct LookIn {
    bool window_keys{true};  // what a window call's OVER holds
    bool subqueries{true};   // a subquery's own query; its left operand always counts
    bool aggregates{true};   // an aggregate's argument
};

// The first column in expr, left to right and CASE branches included, that `pick` takes.
auto FirstColumn(const Expression* expr, const std::function<bool(const ColumnRef&)>& pick, LookIn in = {}) -> const ColumnRef* {
    if (!expr) return nullptr;
    const auto first_of = [&](std::initializer_list<const Expression*> parts) -> const ColumnRef* {
        for (const Expression* part : parts) {
            if (const ColumnRef* col = FirstColumn(part, pick, in)) return col;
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
            return in.aggregates ? first_of({static_cast<const Aggregate*>(expr)->arg.get()}) : nullptr;
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (const ColumnRef* col = first_of({cond.get(), result.get()})) return col;
            }
            return first_of({ce->else_clause.get()});
        }
        case ExprType::SUBQUERY: {
            if (!in.subqueries) return first_of({static_cast<const SubqueryExpr*>(expr)->lhs.get()});
            // Every column inside counts: its own query's, this level's it reads, and any outer one.
            const ColumnRef* found = nullptr;
            ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t) {
                if (found == nullptr && pick(col)) found = &col;
            });
            return found;
        }
        case ExprType::WINDOW: {
            const auto& call = static_cast<const WindowCall&>(*expr);
            const ColumnRef* found = nullptr;
            const auto look = [&](const std::unique_ptr<Expression>& part) {
                if (found == nullptr) found = FirstColumn(part.get(), pick, in);
            };
            for (const auto& arg : call.args) look(arg);
            if (in.window_keys) ForEachWindowKey(call.def, look);
            return found;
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


// A forced order must name every table exactly once, and with check_connected each
// table after the first must share a predicate with one already placed.
void ValidateForcedOrder(const std::vector<int>& order, size_t num_tables, const std::vector<TableEdge>& edges, bool check_connected) {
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

    if (check_connected && !IsConnectedOrder(order, edges)) {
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


// Column aliases rename a FROM item's columns from the left; too many is 42P10.
void RenameColumns(std::vector<Column>& columns, const std::vector<std::string>& aliases, const std::string& range_name) {
    if (aliases.size() > columns.size()) {
        throw DatabaseException(sqlstate::kInvalidColumnReference, "table \"" + range_name + "\" has " + std::to_string(columns.size()) + " columns available but " + std::to_string(aliases.size()) + " columns specified");
    }
    for (size_t i = 0; i < aliases.size(); ++i) columns[i].name = aliases[i];
}

// Names slot's columns in expr as its table does, for code matching columns by name:
// indexes, statistics and row-group skips. Binding stays by id.
void UseTableNames(Expression* expr, const ScanColumns& ids, int slot, const Schema& table) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            auto* col = static_cast<ColumnRef*>(expr);
            if (ids.SlotOf(*col) == slot) col->column_name = table.GetColumn(ids.column[col->column_id]).name;
            return;
        }
        case ExprType::BINARY_OP: {
            auto* bin = static_cast<BinaryOp*>(expr);
            UseTableNames(bin->left.get(), ids, slot, table);
            UseTableNames(bin->right.get(), ids, slot, table);
            return;
        }
        case ExprType::UNARY_OP:
            UseTableNames(static_cast<UnaryOp*>(expr)->operand.get(), ids, slot, table);
            return;
        case ExprType::IS_NULL:
            UseTableNames(static_cast<NullTest*>(expr)->operand.get(), ids, slot, table);
            return;
        case ExprType::AGGREGATE:
            UseTableNames(static_cast<Aggregate*>(expr)->arg.get(), ids, slot, table);
            return;
        case ExprType::CASE: {
            auto* ce = static_cast<CaseExpression*>(expr);
            for (auto& [cond, result] : ce->when_clauses) {
                UseTableNames(cond.get(), ids, slot, table);
                UseTableNames(result.get(), ids, slot, table);
            }
            UseTableNames(ce->else_clause.get(), ids, slot, table);
            return;
        }
        case ExprType::SUBQUERY:
            UseTableNames(static_cast<SubqueryExpr*>(expr)->lhs.get(), ids, slot, table);
            return;
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { UseTableNames(part.get(), ids, slot, table); });
            return;
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

// A subtree slot's statistics: its row estimate, no ranges, no distinct counts, no pages.
TableStats SubtreeStats(double rows) {
    TableStats stats;
    stats.row_count = static_cast<uint64_t>(std::llround(std::max(0.0, rows)));
    return stats;
}

// True when expr is a reference to the plan column with this id.
bool ReadsColumnId(const Expression* expr, uint32_t id) {
    const auto* ref = dynamic_cast<const ColumnRef*>(expr);
    return ref != nullptr && id != 0 && ref->column_id == id;
}

// The position of the column with this id in schema; none for id 0.
std::optional<uint32_t> PositionOfId(const Schema& schema, uint32_t id) {
    const auto& columns = schema.GetColumns();
    const auto found = std::find_if(columns.begin(), columns.end(), [id](const Column& c) { return id != 0 && c.id == id; });
    if (found == columns.end()) return std::nullopt;
    return static_cast<uint32_t>(found - columns.begin());
}

// Names, by column id, for columns whose source isn't below them in the plan.
using SourceTypeNames = std::unordered_map<uint32_t, std::string>;

// Postgres's name for a table's own column: its varchar or double, else its type's.
std::string TableTypeName(const Column& column) {
    if (column.storage_type.id == ColumnTypeId::DOUBLE) return "double precision";
    if (column.storage_type.id == ColumnTypeId::VARCHAR) return "character varying";
    return PostgresTypeName(column.type);
}

std::string SetOpColumnName(PlanNode& node, uint32_t c, const SourceTypeNames& sources);

// Postgres's name for node's column c in a set operation's messages: a table's own
// column, followed down through copies, keeps its name; any other goes by type.
std::string SetOpTypeName(PlanNode& node, uint32_t c, const SourceTypeNames& sources) {
    const Column& column = node.output_schema.GetColumn(c);
    const auto reference = [](const Expression& expr) {
        const auto* ref = dynamic_cast<const ColumnRef*>(&expr);
        return ref != nullptr ? ref->column_id : 0u;
    };
    // A window call's: a fraction is a double, a value keeps its argument's name, an
    // aggregate goes by the rule below, and the rest by type.
    const auto window_name = [&](WindowFunc func, Aggregate::Func aggregate, const std::vector<std::unique_ptr<Expression>>& args) {
        if (func == WindowFunc::PERCENT_RANK || func == WindowFunc::CUME_DIST) return std::string("double precision");
        const bool value = func == WindowFunc::LAG || func == WindowFunc::LEAD || func == WindowFunc::FIRST_VALUE || func == WindowFunc::LAST_VALUE || func == WindowFunc::NTH_VALUE;
        const bool extreme_or_sum = func == WindowFunc::AGGREGATE && aggregate != Aggregate::Func::COUNT;
        const uint32_t arg = (value || extreme_or_sum) && !args.empty() ? reference(*args.front()) : 0;
        for (auto& child : node.children) {
            const auto position = PositionOfId(child->output_schema, arg);
            if (!position) continue;
            const std::string name = SetOpTypeName(*child, *position, sources);
            if (value || name == "double precision") return name;
        }
        return PostgresTypeName(column.type);
    };
    // The input column this one copies, by id; 0 when it's computed.
    uint32_t copied = column.id;
    switch (node.type) {
        case PlanNodeType::SEQ_SCAN:
        case PlanNodeType::INDEX_SCAN:
            return TableTypeName(column);
        case PlanNodeType::VALUES:
        case PlanNodeType::CTE_SCAN: {
            // A buffer's reader or a FROM folded away was named from its source.
            const auto found = sources.find(column.id);
            return found != sources.end() ? found->second : PostgresTypeName(column.type);
        }
        case PlanNodeType::SET_OP:
            return SetOpColumnName(node, c, sources);
        case PlanNodeType::WINDOW: {
            const auto& window = static_cast<const WindowPlanNode&>(node);
            uint32_t at = node.children[0]->output_schema.GetColumnCount();
            for (const WindowPlanNode::Call& call : window.calls) {
                if (at == c) return window_name(call.func, call.aggregate, call.args);
                at += call.flags_default ? 2 : 1;
            }
            break;
        }
        case PlanNodeType::PROJECTION: {
            const Expression& expr = *static_cast<const ProjectionPlanNode&>(node).expressions[c];
            // A plan made only for names still holds its window calls.
            if (expr.type == ExprType::WINDOW) {
                const auto& call = static_cast<const WindowCall&>(expr);
                return window_name(call.func, call.aggregate, call.args);
            }
            copied = reference(expr);
            // A computed column the planner named, such as a FULL join's merged one.
            const auto named = sources.find(column.id);
            if (copied == 0 && named != sources.end()) return named->second;
            break;
        }
        case PlanNodeType::AGGREGATE: {
            const auto& aggregate = static_cast<const AggregatePlanNode&>(node);
            const size_t keys = aggregate.group_by_exprs.size();
            if (c < keys) {
                copied = reference(*aggregate.group_by_exprs[c]);
                break;
            }
            // SUM, AVG, MIN and MAX of a double give a double; others go by type.
            const size_t a = c - keys;
            const Aggregate::Func func = aggregate.aggregate_funcs[a];
            const bool counts = func == Aggregate::Func::COUNT || func == Aggregate::Func::SUM_COUNTS;
            const uint32_t arg = counts || aggregate.aggregate_exprs[a] == nullptr ? 0 : reference(*aggregate.aggregate_exprs[a]);
            for (auto& child : node.children) {
                const auto position = PositionOfId(child->output_schema, arg);
                if (position && SetOpTypeName(*child, *position, sources) == "double precision") return "double precision";
            }
            return PostgresTypeName(column.type);
        }
        default:
            break;  // filters, limits, sorts, joins and buffers hand up their input's columns
    }
    for (auto& child : node.children) {
        if (const auto position = PositionOfId(child->output_schema, copied)) return SetOpTypeName(*child, *position, sources);
    }
    return PostgresTypeName(column.type);
}

// One branch output column as type unification sees it: a string or NULL literal
// its query left untyped, or a type with Postgres's name for it.
struct BranchColumn {
    Expression* literal{nullptr};  // the untyped literal; null when the column has a type
    TypeId type{TypeId::INVALID};
    std::string type_name;
    bool nullable{false};
    std::vector<PlanNode*> path;  // from the branch's root down to the literal's projection

    // What UnifyColumn reads; a typed column stands in as a reference.
    [[nodiscard]] ColumnInput Input() {
        return ColumnInput{literal != nullptr ? literal : &typed_, type, type_name};
    }

    // A string read as a type gives its column that type up the path.
    void Retype(uint32_t c, TypeId type_now) {
        const auto* lit = static_cast<const Literal*>(literal);
        if (lit == nullptr || lit->value.IsNull() || type_now == TypeId::VARCHAR) return;
        for (PlanNode* node : path) {
            std::vector<Column> columns = node->output_schema.GetColumns();
            Column retyped(columns[c].name, type_now, columns[c].nullable);
            retyped.id = columns[c].id;
            columns[c] = retyped;
            node->output_schema = Schema(std::move(columns));
        }
    }

private:
    ColumnRef typed_;
};

BranchColumn BranchColumnOf(PlanNode& root, uint32_t c, const SourceTypeNames& sources);

// A set operation's column c, named as Postgres would: a double when a branch is;
// text when a branch is text or every branch an untyped literal.
std::string SetOpColumnName(PlanNode& node, uint32_t c, const SourceTypeNames& sources) {
    const TypeId type = node.output_schema.GetColumn(c).type;
    bool text = false;
    bool literals = true;
    bool real = false;
    for (auto& child : node.children) {
        const BranchColumn branch = BranchColumnOf(*child, c, sources);
        text = text || branch.type_name == "text";
        literals = literals && branch.literal != nullptr;
        real = real || branch.type_name == "double precision";
    }
    if (type == TypeId::VARCHAR) return text || literals ? "text" : "character varying";
    if (type == TypeId::DECIMAL && real) return "double precision";
    return PostgresTypeName(type);
}

// Finds branch column c's literal through paging and sorts above its projection.
// Postgres types a sorted literal as text, and one under any other node.
BranchColumn BranchColumnOf(PlanNode& root, uint32_t c, const SourceTypeNames& sources) {
    BranchColumn out;
    const Column& column = root.output_schema.GetColumn(c);
    out.type = column.type;
    out.type_name = SetOpTypeName(root, c, sources);
    out.nullable = column.nullable;

    for (PlanNode* node = &root;;) {
        out.path.push_back(node);
        const uint32_t id = node->output_schema.GetColumn(c).id;
        switch (node->type) {
            case PlanNodeType::LIMIT:
                node = node->children[0].get();
                continue;
            case PlanNodeType::SORT: {
                const auto& keys = static_cast<const SortPlanNode*>(node)->order_by;
                if (std::any_of(keys.begin(), keys.end(), [&](const OrderByItem& item) { return ReadsColumnId(item.expr.get(), id); })) return out;
                node = node->children[0].get();
                continue;
            }
            case PlanNodeType::PROJECTION: {
                Expression* expr = static_cast<ProjectionPlanNode&>(*node).expressions[c].get();
                if (IsUnknownLiteral(*expr)) {
                    out.literal = expr;
                    out.type = TypeId::INVALID;
                    out.type_name.clear();
                }
                return out;
            }
            default:
                return out;
        }
    }
}

std::vector<const Expression*> LevelExpressions(const SelectStatement& stmt);

// Counts FROM items naming one of the first `visible` defs, at any depth,
// as Postgres counts them. hidden: names an inner WITH has taken over there.
void CountUses(const QueryStatement& query, std::vector<CteDef>& defs, size_t visible, std::vector<std::string> hidden) {
    for (const CommonTableExpr& cte : query.with) {
        CountUses(*cte.query, defs, visible, hidden);
        hidden.push_back(cte.name);
    }
    const QueryBody& body = *query.body;
    if (body.kind == QueryBody::Kind::SET_OP) {
        CountUses(*body.set_op.left, defs, visible, hidden);
        CountUses(*body.set_op.right, defs, visible, hidden);
        return;
    }
    if (body.kind != QueryBody::Kind::SELECT) return;

    const auto count = [&](const TableRef& ref) {
        if (ref.kind != TableRefKind::BASE) {
            CountUses(*ref.query, defs, visible, hidden);
            return;
        }
        if (std::find(hidden.begin(), hidden.end(), ref.table_name) != hidden.end()) return;
        const auto end = defs.begin() + static_cast<std::ptrdiff_t>(visible);
        const auto def = std::find_if(defs.begin(), end, [&](const CteDef& d) { return d.cte->name == ref.table_name; });
        if (def != end) ++def->uses;
    };
    for (const TableRef& ref : body.select->from_clause) count(ref);
    for (const JoinClause& join : body.select->joins) count(join.right_table);
    // A subquery's FROM items count too, as Postgres counts them.
    for (const Expression* expr : LevelExpressions(*body.select)) {
        ForEachSubquery(expr, [&](const SubqueryExpr& sub) { CountUses(*sub.query, defs, visible, hidden); });
    }
}

// True when a CteScan of buffer `id` sits anywhere under node.
bool ReadsBuffer(const PlanNode& node, uint32_t id) {
    if (node.type == PlanNodeType::CTE_SCAN && static_cast<const CteScanPlanNode&>(node).buffer_id == id) return true;
    return std::any_of(node.children.begin(), node.children.end(), [&](const auto& child) { return ReadsBuffer(*child, id); });
}

// A value error Postgres meets only once it computes the value (class 22),
// not a string that doesn't read as its type, met as it parses.
bool IsComputedValueError(const DatabaseException& e) {
    const std::string_view code = e.State().Code();
    return code.substr(0, 2) == "22" && code != "22P02";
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
    // A window call isn't an aggregate, but it works on the groups: it reads the ones inside it.
    if (auto* call = dynamic_cast<WindowCall*>(expr.get())) {
        ForEachWindowPart(*call, [&](auto& part) { ExtractAggregates(part, aggs, next_id); });
        return;
    }
    // A subquery's own aggregates belong to its query.
    if (auto* sub = dynamic_cast<SubqueryExpr*>(expr.get())) ExtractAggregates(sub->lhs, aggs, next_id);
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
        case ExprType::SUBQUERY:
            RemapColumns(static_cast<SubqueryExpr*>(expr)->lhs.get(), to);
            return;
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { RemapColumns(part.get(), to); });
            return;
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
        case ExprType::SUBQUERY:
            ReadExpressionKeys(static_cast<SubqueryExpr*>(expr.get())->lhs, keys);
            return;
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { ReadExpressionKeys(part, keys); });
            return;
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::AGGREGATE:
        case ExprType::STAR:
            return;
    }
}

// Throws Postgres's 42803 for the first column in expr still read from a FROM item:
// it is in no GROUP BY key and no aggregate. What a subquery's query reads isn't looked
// at: CheckSubqueriesGrouped has done that, and there a key still goes by its input column.
void CheckGrouped(const Expression* expr, const ScanColumns& ids, const std::vector<ScopeItem>& scope, bool window_keys = true) {
    const ColumnRef* col = FirstColumn(expr, [&](const ColumnRef& c) { return ids.SlotOf(c) >= 0; }, LookIn{window_keys, false});
    if (col == nullptr) return;
    const std::string& range = scope[static_cast<size_t>(ids.SlotOf(*col))].range_name;
    throw DatabaseException(sqlstate::kGroupingError, "column \"" + range + "." + col->column_name + "\" must appear in the GROUP BY clause or be used in an aggregate function");
}

// The WINDOW clause's definitions no call uses: each must read only what the groups have
// (read_keys points it at their keys) or an outer query's columns, then it goes, since
// nothing computes it.
void DropUnusedWindows(SelectStatement& stmt, const std::function<void(std::unique_ptr<Expression>&)>& read_keys, const ScanColumns& ids, const std::vector<ScopeItem>& scope, uint32_t& next_id) {
    AggregateOutputs unread;
    for (NamedWindow& window : stmt.windows) {
        ForEachWindowKey(window.def, [&](std::unique_ptr<Expression>& key) {
            ExtractAggregates(key, unread, next_id);
            read_keys(key);
            CheckGrouped(key.get(), ids, scope);
        });
    }
    stmt.windows.clear();
}

// True when every resolved column expr reads is a selected output's column.
bool ReadsOnlyOutputs(const Expression* expr, const std::unordered_map<uint32_t, uint32_t>& output_of) {
    return FirstColumn(expr, [&](const ColumnRef& c) { return c.column_id != 0 && output_of.find(c.column_id) == output_of.end(); }) == nullptr;
}

// The column a GROUP BY key makes: a plain column copies its input column,
// an expression gets its derived name, type and nullability. The id is fresh.
Column KeyColumn(const Expression& key, const Schema& input, uint32_t& next_id) {
    const auto* col = dynamic_cast<const ColumnRef*>(&key);
    const auto& columns = input.GetColumns();
    const auto found = col == nullptr || col->column_id == 0 ? columns.end() : std::find_if(columns.begin(), columns.end(), [col](const Column& c) { return c.id == col->column_id; });
    Column column = found != columns.end() ? *found : Column(DeriveColumnName(&key), ResolveExprType(&key, input), MayBeNull(key, input));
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
std::unique_ptr<PlanNode> SplitDistinctAggregates(std::vector<std::unique_ptr<Expression>> keys, AggregateOutputs& aggs, std::unique_ptr<PlanNode> input, AggregatePlanNode& outer, uint32_t& next_id) {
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
    columns.push_back(KeyColumn(*x, in, next_id));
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
        columns.emplace_back(aggs.names[i], AggregateType(func, aggs.exprs[i].get(), in), AggregateMayBeNull(func, aggs.exprs[i].get(), in, false));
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
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { CollectReads(part.get(), reads); });
            return;
        case ExprType::SUBQUERY:
            break;  // its query may read any column around it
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
            CollectReads(static_cast<const HashJoinPlanNode*>(node)->mark_null_predicate.get(), reads);
            break;
        case PlanNodeType::NESTED_LOOP_JOIN:
            CollectReads(static_cast<const NestedLoopJoinPlanNode*>(node)->predicate.get(), reads);
            CollectReads(static_cast<const NestedLoopJoinPlanNode*>(node)->mark_null_predicate.get(), reads);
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
        case PlanNodeType::WINDOW: {
            const auto* window = static_cast<const WindowPlanNode*>(node);
            for (const auto& key : window->partition_by) CollectReads(key.get(), reads);
            for (const auto& item : window->order_by) CollectReads(item.expr.get(), reads);
            for (const auto& call : window->calls) {
                for (const auto& arg : call.args) CollectReads(arg.get(), reads);
            }
            break;
        }
        case PlanNodeType::VALUES:
            for (const auto& row : static_cast<const ValuesPlanNode*>(node)->rows) {
                for (const auto& e : row) CollectReads(e.get(), reads);
            }
            break;
        case PlanNodeType::MATERIALIZE:
            // The buffer keeps every column of its definition.
            for (const Column& c : node->children[0]->output_schema.GetColumns()) {
                if (c.id != 0) {
                    reads.ids.insert(c.id);
                } else {
                    reads.names.insert(c.name);
                }
            }
            break;
        case PlanNodeType::LIMIT:
        case PlanNodeType::CTE_SCAN:
        case PlanNodeType::SET_OP:
            break;
        default:
            reads.all = true;
            break;
    }
    for (auto& child : node->children) CollectPlanReads(child.get(), reads, scans);
}

// A correlated subquery's own level: its WHERE and inner ON terms reading out move into
// pulled, and the inner columns they read become outputs at the end (an aggregate's
// level becomes its keys' columns and its aggregates, grouped by the keys).
void PullCorrelatedTerms(SelectStatement& stmt, PulledTerms& pulled, uint32_t& next_id) {
    std::vector<std::pair<uint32_t, std::string>> inner;
    const auto pull = [&](std::unique_ptr<Expression>& expr) {
        std::vector<std::unique_ptr<Expression>> kept;
        for (auto& term : SplitConjuncts(std::move(expr))) {
            if (!ReadsOuter(*term)) {
                kept.push_back(std::move(term));
                continue;
            }

            ForEachColumnRef(*term, [&](const ColumnRef& col, uint32_t depth) {
                const bool seen = std::any_of(inner.begin(), inner.end(), [&](const auto& c) { return c.first == col.column_id; });
                if (depth == 0 && col.outer_level == 0 && col.column_id != 0 && !seen) inner.emplace_back(col.column_id, col.column_name);
            });

            const bool key = IsCorrelationKey(*term);
            // A key reads outer column = inner column.
            if (key && static_cast<const ColumnRef&>(*static_cast<BinaryOp&>(*term).left).outer_level == 0) {
                auto& eq = static_cast<BinaryOp&>(*term);
                std::swap(eq.left, eq.right);
            }

            BringOut(*term);
            (key ? pulled.keys : pulled.residual).push_back(std::move(term));
        }
        expr = CombinePredicates(kept);
    };
    pull(stmt.where_clause);
    for (size_t j = 0; j < stmt.joins.size(); ++j) {
        if (PullsFromOn(stmt, j)) pull(stmt.joins[j].on_condition);
    }
    for (const auto& [id, name] : inner) pulled.inner_ids.push_back(id);
    stmt.order_by.clear();
    // Each outer row's rows are a partition of their own.
    std::vector<const ColumnRef*> keyed;
    for (const auto& key : pulled.keys) keyed.push_back(static_cast<const ColumnRef*>(static_cast<const BinaryOp&>(*key).right.get()));
    PartitionAlsoBy(stmt, keyed);

    const auto column = [](const std::pair<uint32_t, std::string>& c) {
        auto ref = std::make_unique<ColumnRef>();
        ref->column_name = c.second;
        ref->column_id = c.first;
        return ref;
    };
    if (pulled.shape != CorrelatedShape::AGGREGATED) {
        pulled.first_output = stmt.select_list.size();
        for (const auto& c : inner) {
            stmt.select_list.emplace_back();
            stmt.select_list.back().expr = column(c);
            if (pulled.shape == CorrelatedShape::GROUPED) {
                if (stmt.group_by_output.size() == stmt.group_by.size()) stmt.group_by_output.emplace_back();
                stmt.group_by.push_back(column(c));
            }
        }
        return;
    }

    // Each aggregate of the value and HAVING becomes a placeholder. A FROM column read outside
    // one is UngroupedColumn's, and the level is refused for it.
    AggregateOutputs aggs;
    std::unique_ptr<Expression> value = std::move(stmt.select_list[0].expr);
    ExtractAggregates(value, aggs, next_id);
    ExtractAggregates(stmt.having, aggs, next_id);

    pulled.value = std::move(value);
    pulled.having = std::move(stmt.having);
    pulled.placeholders = aggs.ids;

    stmt.select_list.clear();
    stmt.group_by.clear();
    stmt.group_by_output.clear();
    stmt.distinct = false;

    for (const auto& c : inner) {
        stmt.select_list.emplace_back();
        stmt.select_list.back().expr = column(c);
        stmt.group_by.push_back(column(c));
        stmt.group_by_output.emplace_back();
    }

    for (size_t i = 0; i < aggs.funcs.size(); ++i) {
        auto agg = std::make_unique<Aggregate>();
        agg->func = aggs.funcs[i];
        agg->arg = std::move(aggs.exprs[i]);
        agg->distinct = aggs.distinct.size() > i && aggs.distinct[i];
        pulled.counts.push_back(agg->func == Aggregate::Func::COUNT);
        stmt.select_list.emplace_back();
        stmt.select_list.back().expr = std::move(agg);
        stmt.select_list.back().alias = aggs.names[i];
    }
}

// A column the level around a subquery has, with Postgres's name for its type.
struct OuterColumn {
    Column column;
    std::string type_name;
};

// The column of a level's items with this id, its type as that level has it.
OuterColumn ColumnOf(const std::vector<ScopeItem>& level, uint32_t id) {
    for (const ScopeItem& item : level) {
        const auto& columns = item.columns.GetColumns();
        for (size_t c = 0; c < columns.size(); ++c) {
            if (columns[c].id == id) return OuterColumn{columns[c], c < item.type_names.size() ? item.type_names[c] : PostgresTypeName(columns[c].type)};
        }

        for (const MergedColumn& m : item.merged) {
            if (m.id != id) continue;
            Column column(m.name, m.type != TypeId::INVALID ? m.type : TypeId::VARCHAR, true);
            column.id = m.id;
            return OuterColumn{std::move(column), m.type_name};
        }
    }
    throw DatabaseException(sqlstate::kInternalError, "a correlated column isn't in the level around its subquery");
}

// The columns of the level around a subquery its own level reads, each once, in the
// order they're read; their types as that level has them.
std::vector<OuterColumn> DomainColumns(const SelectStatement& stmt, const std::vector<ScopeItem>& around) {
    std::vector<OuterColumn> out;
    for (const Expression* part : LevelExpressions(stmt)) {
        if (part == nullptr) continue;
        ForEachColumnRef(*part, [&](const ColumnRef& col, uint32_t depth) {
            if (depth != 0 || col.outer_level != 1) return;
            if (std::none_of(out.begin(), out.end(), [&](const OuterColumn& c) { return c.column.id == col.column_id; })) out.push_back(ColumnOf(around, col.column_id));
        });
    }
    return out;
}

// The distinct outer values: a keys-only aggregate, NULLs one group, over a reader of
// the domain buffer. The reader gets every column of the rows in the buffer once
// they're known; for now it has only the outer columns, which may be NULL anywhere.
std::unique_ptr<PlanNode> DomainValues(const std::vector<OuterColumn>& outer, uint32_t buffer, uint32_t& next_id) {
    std::vector<Column> read;
    for (const OuterColumn& c : outer) {
        read.push_back(c.column);
        read.back().id = next_id++;
        read.back().nullable = true;
    }

    std::vector<Column> values = read;
    std::vector<std::unique_ptr<Expression>> keys;
    for (Column& c : values) {
        keys.push_back(ReferTo(c.name, c.id));
        c.id = next_id++;
    }

    auto scan = std::make_unique<CteScanPlanNode>(Schema(std::move(read)), kDomainName);
    scan->buffer_id = buffer;
    auto aggregate = std::make_unique<AggregatePlanNode>(Schema(std::move(values)));
    aggregate->group_by_exprs = std::move(keys);
    aggregate->children.push_back(std::move(scan));
    return aggregate;
}

// Calls visit on every column of expr at its own level, left operands included.
void ForEachLevelColumn(Expression* expr, const std::function<void(ColumnRef&)>& visit) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF:
            visit(static_cast<ColumnRef&>(*expr));
            return;
        case ExprType::BINARY_OP: {
            auto* bin = static_cast<BinaryOp*>(expr);
            ForEachLevelColumn(bin->left.get(), visit);
            ForEachLevelColumn(bin->right.get(), visit);
            return;
        }
        case ExprType::UNARY_OP:
            ForEachLevelColumn(static_cast<UnaryOp*>(expr)->operand.get(), visit);
            return;
        case ExprType::IS_NULL:
            ForEachLevelColumn(static_cast<NullTest*>(expr)->operand.get(), visit);
            return;
        case ExprType::AGGREGATE:
            ForEachLevelColumn(static_cast<Aggregate*>(expr)->arg.get(), visit);
            return;
        case ExprType::CASE: {
            auto* ce = static_cast<CaseExpression*>(expr);
            for (auto& [cond, result] : ce->when_clauses) {
                ForEachLevelColumn(cond.get(), visit);
                ForEachLevelColumn(result.get(), visit);
            }
            ForEachLevelColumn(ce->else_clause.get(), visit);
            return;
        }
        case ExprType::SUBQUERY:
            ForEachLevelColumn(static_cast<SubqueryExpr*>(expr)->lhs.get(), visit);
            return;
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { ForEachLevelColumn(part.get(), visit); });
            return;
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

// A correlated subquery's level joined to its domain: each outer column it reads reads
// the domain's instead, and the domain's columns become outputs at the end, each keyed
// outer column = domain column. An aggregate's level is grouped by them; its value and
// HAVING go to the asking level over the aggregates, still reading the outer columns.
void JoinDomain(SelectStatement& stmt, PulledTerms& pulled, const std::vector<OuterColumn>& outer, const Schema& domain, uint32_t& next_id) {
    if (outer.empty()) throw DatabaseException(sqlstate::kInternalError, "a domain join reads no outer column");
    std::unordered_map<uint32_t, uint32_t> to;
    for (size_t k = 0; k < outer.size(); ++k) {
        const Column& value = domain.GetColumn(static_cast<uint32_t>(k));
        to.emplace(outer[k].column.id, value.id);
        auto eq = std::make_unique<BinaryOp>();
        eq->op = BinaryOp::Op::EQ;
        eq->left = ReferTo(outer[k].column.name, outer[k].column.id);
        eq->right = ReferTo(value.name, value.id);
        pulled.keys.push_back(std::move(eq));
        pulled.inner_ids.push_back(value.id);
    }

    // Without LIMIT, the order of a subquery's rows changes nothing.
    stmt.order_by.clear();
    const auto domain_refs = [&](std::vector<std::unique_ptr<Expression>>& into) {
        for (const Column& c : domain.GetColumns()) into.push_back(ReferTo(c.name, c.id));
    };

    const auto add_outputs = [&] {
        std::vector<std::unique_ptr<Expression>> refs;
        domain_refs(refs);
        for (auto& ref : refs) {
            stmt.select_list.emplace_back();
            stmt.select_list.back().expr = std::move(ref);
        }
    };

    if (pulled.shape != CorrelatedShape::AGGREGATED) {
        pulled.first_output = stmt.select_list.size();
        add_outputs();
        if (pulled.shape == CorrelatedShape::GROUPED) {
            stmt.group_by_output.resize(stmt.group_by.size());
            domain_refs(stmt.group_by);
            stmt.group_by_output.resize(stmt.group_by.size());
        }
    } else {
        // Each aggregate of the value and HAVING becomes a placeholder. A FROM column read outside
        // one is UngroupedColumn's, and the level is refused for it.
        AggregateOutputs aggs;
        std::unique_ptr<Expression> value = std::move(stmt.select_list[0].expr);
        ExtractAggregates(value, aggs, next_id);
        for (size_t i = 1; i < stmt.select_list.size(); ++i) ExtractAggregates(stmt.select_list[i].expr, aggs, next_id);
        ExtractAggregates(stmt.having, aggs, next_id);
        // The asking level reads them, so their outer columns are its own.
        const auto own = [](ColumnRef& col) {
            if (col.outer_level == 1) col.outer_level = 0;
        };

        ForEachLevelColumn(value.get(), own);
        ForEachLevelColumn(stmt.having.get(), own);
        pulled.value = std::move(value);
        pulled.having = std::move(stmt.having);
        pulled.placeholders = aggs.ids;
        pulled.first_output = 0;

        stmt.select_list.clear();
        stmt.group_by.clear();
        stmt.group_by_output.clear();
        stmt.distinct = false;
        add_outputs();
        domain_refs(stmt.group_by);
        stmt.group_by_output.resize(stmt.group_by.size());

        for (size_t i = 0; i < aggs.funcs.size(); ++i) {
            auto agg = std::make_unique<Aggregate>();
            agg->func = aggs.funcs[i];
            agg->arg = std::move(aggs.exprs[i]);
            agg->distinct = aggs.distinct.size() > i && aggs.distinct[i];
            pulled.counts.push_back(agg->func == Aggregate::Func::COUNT);
            stmt.select_list.emplace_back();
            stmt.select_list.back().expr = std::move(agg);
            stmt.select_list.back().alias = aggs.names[i];
        }
    }

    // Everything left at this level reads the domain's columns.
    const auto read_domain = [&](ColumnRef& col) {
        if (col.outer_level != 1) return;
        const auto found = to.find(col.column_id);
        if (found == to.end()) throw DatabaseException(sqlstate::kInternalError, "a correlated column has no domain column");
        col.column_id = found->second;
        col.outer_level = 0;
    };

    ForEachLevelColumn(stmt.where_clause.get(), read_domain);
    ForEachLevelColumn(stmt.having.get(), read_domain);
    for (SelectItem& item : stmt.select_list) ForEachLevelColumn(item.expr.get(), read_domain);
    for (JoinClause& join : stmt.joins) ForEachLevelColumn(join.on_condition.get(), read_domain);
    for (auto& key : stmt.group_by) ForEachLevelColumn(key.get(), read_domain);
    for (auto& key : stmt.distinct_on) ForEachLevelColumn(key.get(), read_domain);

    // Each outer value's rows are a partition of their own.
    std::vector<ColumnRef> values(domain.GetColumnCount());
    std::vector<const ColumnRef*> partitions;
    for (uint32_t c = 0; c < domain.GetColumnCount(); ++c) {
        values[c].column_name = domain.GetColumn(c).name;
        values[c].column_id = domain.GetColumn(c).id;
        partitions.push_back(&values[c]);
    }
    PartitionAlsoBy(stmt, partitions);
}

// The AND-separated terms of expr, in order, left in place.
std::vector<const Expression*> AndTerms(const Expression* expr) {
    if (expr == nullptr) return {};
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (bin == nullptr || bin->op != BinaryOp::Op::AND) return {expr};
    std::vector<const Expression*> out = AndTerms(bin->left.get());
    for (const Expression* term : AndTerms(bin->right.get())) out.push_back(term);
    return out;
}

// True when a column may be a double in the executor. DECIMAL is the planner's type for
// doubles and numerics alike, and only a table's own NUMERIC keeps its storage type.
bool MayBeDouble(const Column& c) {
    return c.type == TypeId::DECIMAL && c.storage_type.id != ColumnTypeId::NUMERIC;
}

// True when a double may blur a column's numbers. A table's own double is grouped as it's
// compared, but any other DECIMAL is marked DOUBLE too, whatever worked it out.
bool MayPassDouble(const Column& c, bool of_table) {
    if (c.type == TypeId::BIGINT) return true;
    if (c.type != TypeId::DECIMAL) return false;
    if (c.storage_type.id == ColumnTypeId::NUMERIC) return c.storage_type.precision > kExactDoubleDigits;
    return !of_table;
}

// True when a level that splits its rows by its keys has one where an outer value can equal
// several inner ones: 2^53 and 2^53 + 1 are one double, and it would split that row's rows.
bool KeysNeedDomain(const SelectStatement& stmt, const PulledTerms& pulled, const std::vector<ScopeItem>& scope, const std::vector<TableInfo*>& tables, const std::vector<ScopeItem>& around) {
    if (!pulled.splits_by_key) return false;
    std::vector<const Expression*> terms = AndTerms(stmt.where_clause.get());
    for (size_t j = 0; j < stmt.joins.size(); ++j) {
        if (!PullsFromOn(stmt, j)) continue;
        for (const Expression* term : AndTerms(stmt.joins[j].on_condition.get())) terms.push_back(term);
    }
    const auto of_table = [&](uint32_t id) {
        for (size_t slot = 0; slot < scope.size(); ++slot) {
            if (PositionOfId(scope[slot].columns, id)) return tables[slot] != nullptr;
        }
        return false;
    };
    return std::any_of(terms.begin(), terms.end(), [&](const Expression* term) {
        if (!IsCorrelationKey(*term)) return false;
        const auto& eq = static_cast<const BinaryOp&>(*term);
        const auto* inner = static_cast<const ColumnRef*>(eq.left.get());
        const auto* outer = static_cast<const ColumnRef*>(eq.right.get());
        if (inner->outer_level != 0) std::swap(inner, outer);
        return MayBeDouble(ColumnOf(around, outer->column_id).column) && MayPassDouble(ColumnOf(scope, inner->column_id).column, of_table(inner->column_id));
    });
}

// Every expression a SELECT's own level holds; FROM items are levels of their own.
std::vector<const Expression*> LevelExpressions(const SelectStatement& stmt) {
    std::vector<const Expression*> parts = {stmt.where_clause.get(), stmt.having.get()};
    for (const SelectItem& item : stmt.select_list) parts.push_back(item.expr.get());
    for (const JoinClause& join : stmt.joins) parts.push_back(join.on_condition.get());
    for (const auto& expr : stmt.group_by) parts.push_back(expr.get());
    for (const auto& expr : stmt.distinct_on) parts.push_back(expr.get());
    for (const OrderByItem& item : stmt.order_by) parts.push_back(item.expr.get());
    for (const NamedWindow& window : stmt.windows) {
        ForEachWindowKey(window.def, [&](const auto& key) { parts.push_back(key.get()); });
    }
    return parts;
}

// Correlated subqueries plan when they read out only by equalities and terms beside
// them; the others are refused once a level's names resolve, the shapes that wait
// longest first. FROM items are levels of their own, checked when they're planned.
void RefuseCorrelatedSubqueries(const SelectStatement& stmt) {
    std::string refusal;
    int order = 0;
    for (const Expression* part : LevelExpressions(stmt)) {
        ForEachSubquery(part, [&](const SubqueryExpr& sub) {
            const Correlation correlation = CorrelationOf(sub);
            if (correlation.refusal.empty() || (!refusal.empty() && order <= correlation.refusal_order)) return;
            refusal = correlation.refusal;
            order = correlation.refusal_order;
        });
    }

    if (!refusal.empty()) throw DatabaseException(sqlstate::kFeatureNotSupported, refusal);
    // A GROUP BY position or alias would group by the subquery's value below the aggregate.
    for (size_t i = 0; i < stmt.group_by_output.size(); ++i) {
        const auto& output = stmt.group_by_output[i];
        if (output && HoldsSubquery(stmt.select_list[*output].expr.get())) throw DatabaseException(sqlstate::kFeatureNotSupported, "a subquery in GROUP BY isn't supported yet");
    }
}

// True when a query's first output may be a subquery's value, as far as its own levels show.
bool FirstOutputHoldsSubquery(const QueryStatement& query) {
    const QueryBody& body = *query.body;
    switch (body.kind) {
        case QueryBody::Kind::SELECT:
            return !body.select->select_list.empty() && HoldsSubquery(body.select->select_list.front().expr.get());
        case QueryBody::Kind::VALUES:
            return std::any_of(body.values.begin(), body.values.end(), [](const auto& row) { return !row.empty() && HoldsSubquery(row.front().get()); });
        case QueryBody::Kind::SET_OP:
            return FirstOutputHoldsSubquery(*body.set_op.left) || FirstOutputHoldsSubquery(*body.set_op.right);
    }
    return false;
}

// Each GROUP BY key: the expression, or the output its position or alias names.
std::vector<const Expression*> GroupKeys(const SelectStatement& stmt) {
    std::vector<const Expression*> keys;
    for (size_t i = 0; i < stmt.group_by.size(); ++i) {
        const auto& output = i < stmt.group_by_output.size() ? stmt.group_by_output[i] : std::nullopt;
        keys.push_back(output ? stmt.select_list[*output].expr.get() : stmt.group_by[i].get());
    }
    return keys;
}

// The ids of the keys that are plain columns.
std::unordered_set<uint32_t> PlainKeys(const SelectStatement& stmt) {
    std::unordered_set<uint32_t> ids;
    for (const Expression* key : GroupKeys(stmt)) {
        if (key != nullptr && key->type == ExprType::COLUMN_REF) ids.insert(static_cast<const ColumnRef*>(key)->column_id);
    }
    return ids;
}

// The first FROM column that reading column `id` reads outside the plain keys, or 0. A FULL
// join's merged column reads both its sides, as in Postgres, so a key of its name covers neither.
uint32_t FirstOutsideKeys(uint32_t id, const std::unordered_set<uint32_t>& keys, const std::vector<ScopeItem>& scope) {
    for (const ScopeItem& item : scope) {
        for (const MergedColumn& m : item.merged) {
            if (m.id != id || !IsFullMerge(m)) continue;
            const uint32_t left = FirstOutsideKeys(m.left_id, keys, scope);
            return left != 0 ? left : FirstOutsideKeys(m.right_id, keys, scope);
        }
    }
    return keys.count(id) != 0 ? 0 : id;
}

// A FROM item's column as Postgres's errors name it, "t.k"; empty for any other.
std::string QualifiedName(uint32_t id, const std::vector<ScopeItem>& scope) {
    for (const ScopeItem& item : scope) {
        for (const Column& column : item.columns.GetColumns()) {
            if (column.id == id) return item.range_name + "." + column.name;
        }
    }
    return "";
}

// Postgres's 42803 for a grouped level as written: its first column outside every key and
// aggregate, or null.
std::exception_ptr UngroupedColumn(const SelectStatement& stmt, const std::vector<ScopeItem>& scope) {
    if (!IsGrouped(stmt)) return nullptr;
    const std::unordered_set<uint32_t> plain = PlainKeys(stmt);
    std::vector<ExpressionKey> keys;
    for (const Expression* key : GroupKeys(stmt)) keys.push_back(ExpressionKey{key, "key", 0});

    // In Postgres's order: the outputs and sort keys but for their windows' keys, the unused
    // windows, those keys, then HAVING. PlanSelect checks any other level in the same order.
    std::vector<std::pair<const Expression*, LookIn>> parts;
    const auto add_outputs = [&](bool window_keys) {
        for (const SelectItem& item : stmt.select_list) parts.push_back({item.expr.get(), LookIn{window_keys, false, false}});
        for (const OrderByItem& item : stmt.order_by) {
            if (!item.output) parts.push_back({item.expr.get(), LookIn{window_keys, false, false}});
        }
    };
    add_outputs(false);
    for (const NamedWindow& window : stmt.windows) ForEachWindowKey(window.def, [&](const auto& key) { parts.push_back({key.get(), LookIn{true, false, false}}); });
    add_outputs(true);
    parts.push_back({stmt.having.get(), LookIn{true, false, false}});

    for (const auto& [part, look_in] : parts) {
        if (part == nullptr) continue;
        std::unique_ptr<Expression> rest = part->Clone();
        ReadExpressionKeys(rest, keys);
        std::string outside;
        const auto is_outside = [&](const ColumnRef& col) {
            // An outer query's column, and a key read just above, have no name here.
            outside = QualifiedName(FirstOutsideKeys(col.column_id, plain, scope), scope);
            return !outside.empty();
        };
        if (FirstColumn(rest.get(), is_outside, look_in) == nullptr) continue;
        return std::make_exception_ptr(DatabaseException(sqlstate::kGroupingError, "column \"" + outside + "\" must appear in the GROUP BY clause or be used in an aggregate function"));
    }
    return nullptr;
}

// Postgres's 42803 for a subquery of a grouped level that reads a column of this level
// that isn't a group key. Such a subquery works on the group rows: in the select list,
// ORDER BY or DISTINCT ON outside an aggregate's argument, or in HAVING.
void CheckSubqueriesGrouped(const SelectStatement& stmt, const std::vector<ScopeItem>& scope) {
    if (!IsGrouped(stmt)) return;
    const std::unordered_set<uint32_t> keys = PlainKeys(stmt);

    // Refuses col unless it's a key, and every FROM column it reads is one.
    const auto check_column = [&](const ColumnRef& col) {
        const uint32_t outside = FirstOutsideKeys(col.column_id, keys, scope);
        if (outside == 0 && keys.count(col.column_id) != 0) return;
        std::string name = QualifiedName(outside, scope);
        if (name.empty()) name = col.table_name ? *col.table_name + "." + col.column_name : col.column_name;
        throw DatabaseException(sqlstate::kGroupingError, "subquery uses ungrouped column \"" + name + "\" from outer query");
    };

    // Columns of this level its subqueries read; an aggregate's argument is row level.
    std::function<void(const Expression*)> check = [&](const Expression* expr) {
        if (expr == nullptr) return;
        switch (expr->type) {
            case ExprType::SUBQUERY: {
                // Its left operand is this level's, where an aggregate's argument is row level too.
                const Expression* lhs = static_cast<const SubqueryExpr*>(expr)->lhs.get();
                check(lhs);
                std::unordered_set<const ColumnRef*> operand;
                if (lhs != nullptr) ForEachColumnRef(*lhs, [&](const ColumnRef& col, uint32_t) { operand.insert(&col); });
                ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t depth) {
                    if (depth > 0 && col.outer_level == depth && operand.count(&col) == 0) check_column(col);
                });
                return;
            }
            case ExprType::BINARY_OP: {
                const auto* bin = static_cast<const BinaryOp*>(expr);
                check(bin->left.get());
                check(bin->right.get());
                return;
            }
            case ExprType::UNARY_OP:
                check(static_cast<const UnaryOp*>(expr)->operand.get());
                return;
            case ExprType::IS_NULL:
                check(static_cast<const NullTest*>(expr)->operand.get());
                return;
            case ExprType::CASE: {
                const auto* ce = static_cast<const CaseExpression*>(expr);
                for (const auto& [cond, result] : ce->when_clauses) {
                    check(cond.get());
                    check(result.get());
                }
                check(ce->else_clause.get());
                return;
            }
            case ExprType::WINDOW:
                // It works on the group rows, so its arguments and keys do.
                ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { check(part.get()); });
                return;
            case ExprType::AGGREGATE:
            case ExprType::COLUMN_REF:
            case ExprType::LITERAL:
            case ExprType::STAR:
                return;
        }
    };
    // In Postgres's order: the select list, then ORDER BY and DISTINCT ON, then the WINDOW
    // clause, then HAVING.
    for (const SelectItem& item : stmt.select_list) check(item.expr.get());
    for (const OrderByItem& item : stmt.order_by) {
        if (!item.output) check(item.expr.get());
    }
    for (const auto& expr : stmt.distinct_on) check(expr.get());
    for (const NamedWindow& window : stmt.windows) ForEachWindowKey(window.def, [&](const auto& key) { check(key.get()); });
    check(stmt.having.get());
}

}  // anonymous namespace

Planner::Planner(Catalog* catalog) : catalog_(catalog) {}

#ifdef SHILMANDB_HAS_LIBTORCH
Planner::Planner(Catalog* catalog, LearnedJoinOptimizer* learned_optimizer) : catalog_(catalog), learned_optimizer_(learned_optimizer) {}
#endif

auto Planner::Plan(SelectStatement stmt) -> std::unique_ptr<PlanNode> {
    QueryStatement query;
    query.body = std::make_unique<QueryBody>();
    query.body->select = std::make_unique<SelectStatement>(std::move(stmt));
    return PlanQuery(std::move(query), CteScope{});
}

auto Planner::PlanQuery(QueryStatement query, const CteScope& ctes) -> std::unique_ptr<PlanNode> {
    join_info_ = JoinOrderInfo{};
    join_edges_ = JoinEdgeList{};
    order_rules_ = OrderRules{};
    step_nodes_.clear();
    scan_nodes_.clear();
    next_id_ = 1;
    source_type_names_.clear();
    written_subqueries_.clear();
    subquery_outputs_.clear();
    subquery_levels_.clear();

    std::unique_ptr<PlanNode> root = PlanBody(std::move(query), ctes, {}, true).root;
    BindPlan(root.get());
    AssignReadColumns(root.get());
#ifndef NDEBUG
    // A columnar scan hands up placeholders for unlisted columns, so none may be read.
    assert(FindUnlistedReads(*root).empty() && "an operator reads a column its scan doesn't list");
#endif
    return root;
}

auto Planner::PlanBody(QueryStatement query, const CteScope& ctes, const std::vector<ScopeItem>& outer, bool report) -> Planned {
    if (!query.with.empty()) return PlanWith(std::move(query), ctes, outer, report);

    QueryBody& body = *query.body;
    Planned planned;
    const bool set_op = body.kind == QueryBody::Kind::SET_OP;
    if (body.kind == QueryBody::Kind::SELECT) {
        planned = PlanSelect(std::move(*body.select), ctes, outer, report);
    } else if (query.order_by.empty() && !query.limit && !query.offset) {
        planned = set_op ? PlanSetOp(std::move(body.set_op), ctes, outer) : PlanValues(std::move(body.values), ctes, outer);
    } else {
        planned = PlanRows(query, ctes, outer);
    }
    if (!planned.resolved) return planned;

    // Only names were wanted: the query goes back as resolved.
    query.body = std::move(planned.resolved->body);
    planned.resolved = std::make_unique<QueryStatement>(std::move(query));
    return planned;
}

auto Planner::PlanRows(QueryStatement& query, const CteScope& ctes, const std::vector<ScopeItem>& outer) -> Planned {
    // ORDER BY and paging read the rows as SELECT * over them would.
    // Over a set operation ORDER BY names outputs only. No join to report.
    const bool set_op = query.body->kind == QueryBody::Kind::SET_OP;
    auto rows = std::make_unique<QueryStatement>();
    rows->body = std::move(query.body);
    TableRef item;
    item.kind = set_op ? TableRefKind::DERIVED : TableRefKind::VALUES;
    if (!set_op) item.alias = "*VALUES*";
    item.query = std::move(rows);

    SelectStatement stmt;
    stmt.select_list.emplace_back();
    stmt.select_list.back().expr = std::make_unique<StarExpr>();
    stmt.from_clause.push_back(std::move(item));
    stmt.order_by = std::move(query.order_by);
    stmt.limit = std::move(query.limit);
    stmt.fetch = query.fetch;
    stmt.offset = std::move(query.offset);
    stmt.order_by_outputs_only = set_op;
    // The rows are this query's own level, not one inside it.
    rows_wrapper_ = true;
    Planned planned = PlanSelect(std::move(stmt), ctes, outer, false);
    if (planned.resolved) {
        // Names only: ORDER BY and paging go back to the query, the rows' body to the resolved one.
        SelectStatement& wrapper = *planned.resolved->body->select;
        query.order_by = std::move(wrapper.order_by);
        query.limit = std::move(wrapper.limit);
        query.offset = std::move(wrapper.offset);
        planned.resolved->body = std::move(wrapper.from_clause.front().query->body);
    }
    return planned;
}

auto Planner::PlanSetOp(SetOp set_op, const CteScope& ctes, const std::vector<ScopeItem>& outer) -> Planned {
    // Each branch is a query level of its own, the left one first.
    Planned left = PlanBody(std::move(*set_op.left), ctes, outer, false);
    Planned right = PlanBody(std::move(*set_op.right), ctes, outer, false);
    const std::string op = SetOpName(set_op.kind);
    const uint32_t width = left.root->output_schema.GetColumnCount();
    if (right.root->output_schema.GetColumnCount() != width) {
        throw DatabaseException(sqlstate::kSyntaxError, "each " + op + " query must have the same number of columns");
    }

    // Column by column, as Postgres types them: a type, then each untyped string
    // read as it. Names come from the left branch.
    std::vector<Column> columns;
    for (uint32_t c = 0; c < width; ++c) {
        BranchColumn l = BranchColumnOf(*left.root, c, source_type_names_);
        BranchColumn r = BranchColumnOf(*right.root, c, source_type_names_);
        std::vector<ColumnInput> inputs{l.Input(), r.Input()};
        const TypeId type = UnifyColumn(inputs, op);
        l.Retype(c, type);
        r.Retype(c, type);
        bool nullable = l.nullable || r.nullable;
        if (set_op.kind == SetOpKind::INTERSECT) nullable = l.nullable && r.nullable;
        if (set_op.kind == SetOpKind::EXCEPT) nullable = l.nullable;
        columns.emplace_back(left.root->output_schema.GetColumn(c).name, type, nullable);
        columns.back().id = next_id_++;
    }

    // UNION's rows are the sum, INTERSECT's the smaller side, EXCEPT's the left.
    double rows = left.rows + right.rows;
    if (set_op.kind == SetOpKind::INTERSECT) rows = std::min(left.rows, right.rows);
    if (set_op.kind == SetOpKind::EXCEPT) rows = left.rows;

    auto node = std::make_unique<SetOpPlanNode>(Schema(std::move(columns)), set_op.kind, set_op.all);
    node->children.push_back(std::move(left.root));
    node->children.push_back(std::move(right.root));
    Planned planned{std::move(node), rows, nullptr};
    if (left.resolved) {
        // Names only: the branches go back as resolved.
        set_op.left = std::move(left.resolved);
        set_op.right = std::move(right.resolved);
        planned.resolved = std::make_unique<QueryStatement>();
        planned.resolved->body = std::make_unique<QueryBody>();
        planned.resolved->body->kind = QueryBody::Kind::SET_OP;
        planned.resolved->body->set_op = std::move(set_op);
    }
    return planned;
}

auto Planner::PlanValues(std::vector<std::vector<std::unique_ptr<Expression>>> rows, const CteScope& ctes, const std::vector<ScopeItem>& outer) -> Planned {
    // A subquery in a row sees an enclosing level with nothing in it, the VALUES list's own.
    const EnclosingLevels enclosing = enclosing_;
    const PlanSubquery plan_subquery = [&](SubqueryExpr& sub, const std::vector<ScopeItem>& level) { return ResolveSubquery(sub, level, ctes, enclosing); };
    ResolveValues(rows, outer, enclosing, plan_subquery);
    for (const auto& row : rows) {
        if (names_only_ == 0 && std::any_of(row.begin(), row.end(), [](const auto& cell) { return HoldsSubquery(cell.get()); })) {
            throw DatabaseException(sqlstate::kFeatureNotSupported, "a subquery in an expression isn't supported yet");
        }
    }

    // Column by column, as Postgres types them: a type, then strings read as it.
    // An enclosing query's column is typed as it is there.
    std::vector<Column> reachable;
    for (const auto* level : enclosing) {
        for (const ScopeItem& item : *level) {
            for (const Column& column : item.columns.GetColumns()) reachable.push_back(column);
        }
    }
    const Schema none(std::move(reachable));
    const size_t width = rows.empty() ? 0 : rows.front().size();
    std::vector<Column> columns;
    for (size_t c = 0; c < width; ++c) {
        std::vector<ColumnInput> cells;
        bool nullable = false;
        for (auto& row : rows) {
            const TypeId type = ResolveTypeOrUnknown(row[c].get(), none);
            const auto* lit = dynamic_cast<const Literal*>(row[c].get());
            cells.push_back(ColumnInput{row[c].get(), type, lit != nullptr && lit->IsTrueOrFalse() ? "boolean" : PostgresTypeName(type)});
            nullable = nullable || MayBeNull(*row[c], none);
        }
        columns.emplace_back("column" + std::to_string(c + 1), UnifyColumn(cells, "VALUES"), nullable);
        columns.back().id = next_id_++;
    }

    auto values = std::make_unique<ValuesPlanNode>(Schema(std::move(columns)));
    const auto count = static_cast<double>(rows.size());
    Planned planned{nullptr, count, nullptr};
    if (names_only_ > 0) {
        // Names only: the rows go back as resolved.
        planned.resolved = std::make_unique<QueryStatement>();
        planned.resolved->body = std::make_unique<QueryBody>();
        planned.resolved->body->kind = QueryBody::Kind::VALUES;
        planned.resolved->body->values = std::move(rows);
    } else {
        values->rows = std::move(rows);
    }
    planned.root = std::move(values);
    return planned;
}

auto Planner::PlanWith(QueryStatement query, const CteScope& ctes, const std::vector<ScopeItem>& outer, bool report) -> Planned {
    std::vector<CommonTableExpr> with = std::move(query.with);
    query.with.clear();
    // Postgres checks the names before it reads any query.
    for (size_t i = 0; i < with.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (with[j].name == with[i].name) throw DatabaseException(sqlstate::kDuplicateAlias, "WITH query name \"" + with[i].name + "\" specified more than once");
        }
    }

    // Query i sees the i before it; the body sees them all.
    const size_t n = with.size();
    std::vector<CteDef> defs(n);
    std::vector<CteScope> scopes(n + 1);
    for (size_t i = 0; i <= n; ++i) scopes[i] = CteScope{&ctes, &defs, i};
    for (size_t i = 0; i < n; ++i) {
        defs[i].cte = &with[i];
        defs[i].scope = &scopes[i];
        defs[i].outer = outer;
        // A WITH query is a level of its own: its WITH's level shows it nothing.
        defs[i].enclosing = {&kNoItems};
        defs[i].enclosing.insert(defs[i].enclosing.end(), enclosing_.begin(), enclosing_.end());
    }
    for (size_t i = 0; i < n; ++i) CountUses(*with[i].query, defs, i, {});
    CountUses(query, defs, n, {});
    // A correlated subquery's request is for the body, not a WITH query read first.
    PulledTerms* const pull = std::exchange(pull_, nullptr);

    // Each query's names resolve in order, as Postgres reads them, before the body's.
    // Used once (or NOT MATERIALIZED) it is planned in place at each reference;
    // used twice or MATERIALIZED, once into a buffer; unused, never.
    for (CteDef& def : defs) {
        const CommonTableExpr& cte = *def.cte;
        def.materialized = def.uses > 0 && cte.materialized.value_or(def.uses > 1);
        const Planned checked = PlanCteQuery(def, true);
        std::vector<Column> columns = checked.root->output_schema.GetColumns();
        if (cte.columns.size() > columns.size()) {
            throw DatabaseException(sqlstate::kInvalidColumnReference, "WITH query \"" + cte.name + "\" has " + std::to_string(columns.size()) + " columns available but " + std::to_string(cte.columns.size()) + " columns specified");
        }
        for (size_t c = 0; c < cte.columns.size(); ++c) columns[c].name = cte.columns[c];
        def.columns = Schema(std::move(columns));
        def.rows = checked.rows;
        if (def.materialized) {
            def.buffer_id = next_id_++;
            for (uint32_t c = 0; c < def.columns.GetColumnCount(); ++c) def.type_names.push_back(SetOpTypeName(*checked.root, c, source_type_names_));
        }
    }

    pull_ = pull;
    Planned body = PlanBody(std::move(query), scopes[n], outer, report);

    // Each buffer a reference planned wraps the body, the first outermost,
    // so a later query's definition can read an earlier one's buffer.
    // One with no reader left (all folded away, or read only by a dropped
    // definition) is dropped, never run; walking from the last catches chains.
    for (size_t i = n; i-- > 0;) {
        if (!defs[i].plan || !ReadsBuffer(*body.root, defs[i].buffer_id)) continue;
        auto node = std::make_unique<MaterializePlanNode>(body.root->output_schema, with[i].name);
        node->buffer_id = defs[i].buffer_id;
        node->children.push_back(std::move(defs[i].plan));
        node->children.push_back(std::move(body.root));
        body.root = std::move(node);
    }
    // Names only: the WITH list goes back with the resolved body, its queries as written.
    if (body.resolved) body.resolved->with = std::move(with);
    return body;
}

auto Planner::PlanCteQuery(const CteDef& def, bool resolve_only) -> Planned {
    // Lets go of resolving_ however planning ends.
    struct Resolving {
        int& depth;
        bool on;
        ~Resolving() {
            if (on) --depth;
        }
    } resolving{resolving_, resolve_only};
    if (resolve_only) ++resolving_;
    const ScopedValue<EnclosingLevels> levels(enclosing_, def.enclosing);
    return PlanBody(std::move(*def.cte->query->Clone()), *def.scope, def.outer, false);
}

auto Planner::PlanCteReference(CteDef& def) -> Planned {
    if (!def.materialized) return PlanCteQuery(def, false);

    // The first reference planned for real plans the definition, once.
    if (!def.plan && resolving_ == 0) def.plan = PlanCteQuery(def, false).root;
    std::vector<Column> columns = def.columns.GetColumns();
    for (size_t c = 0; c < columns.size(); ++c) {
        columns[c].id = next_id_++;
        source_type_names_[columns[c].id] = def.type_names[c];
    }
    auto scan = std::make_unique<CteScanPlanNode>(Schema(std::move(columns)), def.cte->name);
    scan->buffer_id = def.buffer_id;
    return Planned{std::move(scan), def.rows};
}

auto Planner::ResolveSubquery(SubqueryExpr& subquery, const std::vector<ScopeItem>& level, const CteScope& ctes, const EnclosingLevels& enclosing) -> SubqueryOutput {
    // A level being planned plans its subqueries from their queries as written, once
    // its own names resolve; resolving changes a query past resolving it again.
    if (names_only_ == 0) {
        written_subqueries_[&subquery] = subquery.query->Clone();
        subquery_levels_[&subquery] = level;
    }

    EnclosingLevels levels{&level};
    levels.insert(levels.end(), enclosing.begin(), enclosing.end());
    const ScopedValue<EnclosingLevels> around(enclosing_, std::move(levels));
    // Nothing is planned: each level stops once its names resolve, and computes nothing.
    const ScopedValue<int> names(names_only_, names_only_ + 1);
    const ScopedValue<int> resolving(resolving_, resolving_ + 1);
    Planned planned = PlanBody(std::move(*subquery.query), ctes, {}, false);
    if (!planned.resolved) throw DatabaseException(sqlstate::kInternalError, "a subquery's names weren't handed back");
    subquery.query = std::move(planned.resolved);

    SubqueryOutput out;
    const Schema& outputs = planned.root->output_schema;
    out.columns = outputs.GetColumnCount();
    if (out.columns > 0) {
        out.type = outputs.GetColumn(0).type;
        out.type_name = SetOpTypeName(*planned.root, 0, source_type_names_);
        out.typed = !FirstOutputHoldsSubquery(*subquery.query);
    }

    subquery_outputs_[&subquery] = out;
    return out;
}

auto Planner::TypedCopy(const Expression* expr, std::vector<Column>& columns) -> std::unique_ptr<Expression> {
    if (expr == nullptr) return nullptr;
    switch (expr->type) {
        case ExprType::SUBQUERY: {
            const auto& sub = static_cast<const SubqueryExpr&>(*expr);
            const auto found = subquery_outputs_.find(&sub);
            if (sub.kind != SubqueryExpr::Kind::SCALAR || found == subquery_outputs_.end() || found->second.columns == 0) return expr->Clone();
            Column value("expr", found->second.type, true);
            value.id = next_id_++;
            source_type_names_[value.id] = found->second.type_name;
            columns.push_back(value);
            auto ref = std::make_unique<ColumnRef>();
            ref->column_name = value.name;
            ref->column_id = value.id;
            return ref;
        }
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(*expr);
            auto copy = std::make_unique<BinaryOp>();
            copy->op = bin.op;
            copy->left = TypedCopy(bin.left.get(), columns);
            copy->right = TypedCopy(bin.right.get(), columns);
            return copy;
        }
        case ExprType::UNARY_OP: {
            const auto& un = static_cast<const UnaryOp&>(*expr);
            auto copy = std::make_unique<UnaryOp>();
            copy->op = un.op;
            copy->operand = TypedCopy(un.operand.get(), columns);
            return copy;
        }
        case ExprType::IS_NULL: {
            const auto& test = static_cast<const NullTest&>(*expr);
            auto copy = std::make_unique<NullTest>();
            copy->negated = test.negated;
            copy->operand = TypedCopy(test.operand.get(), columns);
            return copy;
        }
        case ExprType::AGGREGATE: {
            const auto& agg = static_cast<const Aggregate&>(*expr);
            auto copy = std::make_unique<Aggregate>();
            copy->func = agg.func;
            copy->distinct = agg.distinct;
            copy->arg = TypedCopy(agg.arg.get(), columns);
            return copy;
        }
        case ExprType::CASE: {
            const auto& ce = static_cast<const CaseExpression&>(*expr);
            auto copy = std::make_unique<CaseExpression>();
            for (const auto& [cond, result] : ce.when_clauses) copy->when_clauses.emplace_back(TypedCopy(cond.get(), columns), TypedCopy(result.get(), columns));
            copy->else_clause = TypedCopy(ce.else_clause.get(), columns);
            return copy;
        }
        case ExprType::WINDOW: {
            // Each part of a plain copy gives way to the typed copy of the original's.
            const auto& call = static_cast<const WindowCall&>(*expr);
            std::vector<std::unique_ptr<Expression>> parts;
            ForEachWindowPart(call, [&](const auto& part) { parts.push_back(TypedCopy(part.get(), columns)); });
            auto copy = call.Clone();
            size_t next = 0;
            ForEachWindowPart(static_cast<WindowCall&>(*copy), [&](auto& part) { part = std::move(parts[next++]); });
            return copy;
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return expr->Clone();
    }
    return expr->Clone();
}

auto Planner::NamesOnly(SelectStatement stmt, const std::vector<ScopeItem>& scope, const EnclosingLevels& enclosing) -> Planned {
    // Every column a name here could reach, with Postgres's name for its type.
    std::vector<Column> reachable;
    std::unordered_set<uint32_t> seen;
    const auto add = [&](const std::vector<ScopeItem>& items) {
        for (const ScopeItem& item : items) {
            const auto& columns = item.columns.GetColumns();
            for (size_t c = 0; c < columns.size(); ++c) {
                if (!seen.insert(columns[c].id).second) continue;
                reachable.push_back(columns[c]);
                if (c < item.type_names.size()) source_type_names_[columns[c].id] = item.type_names[c];
            }
            // A FULL join's merged columns are new ones.
            for (const MergedColumn& m : item.merged) {
                if (!seen.insert(m.id).second) continue;
                reachable.emplace_back(m.name, m.type, true);
                reachable.back().id = m.id;
                source_type_names_[m.id] = m.type_name;
            }
        }
    };
    add(scope);
    for (const auto* level : enclosing) add(*level);

    // A scalar subquery reads as a column of its output's type, as the plan will read it.
    std::vector<std::unique_ptr<Expression>> typed;
    for (const SelectItem& item : stmt.select_list) typed.push_back(TypedCopy(item.expr.get(), reachable));
    auto input = std::make_unique<ValuesPlanNode>(Schema(std::move(reachable)));

    // Each output typed as the plan would type it; the statement itself goes back.
    const std::vector<std::string> names = OutputNames(stmt.select_list);
    std::vector<Column> columns;
    std::vector<std::unique_ptr<Expression>> exprs;
    for (size_t i = 0; i < typed.size(); ++i) {
        const Expression& expr = *typed[i];
        columns.emplace_back(names[i], ResolveExprType(&expr, input->output_schema), MayBeNull(expr, input->output_schema));
        columns.back().id = next_id_++;
        exprs.push_back(std::move(typed[i]));
    }

    auto outputs = std::make_unique<ProjectionPlanNode>(Schema(std::move(columns)), std::move(exprs));
    outputs->children.push_back(std::move(input));

    Planned planned{std::move(outputs), 1.0, std::make_unique<QueryStatement>()};
    planned.resolved->body = std::make_unique<QueryBody>();
    planned.resolved->body->select = std::make_unique<SelectStatement>(std::move(stmt));
    return planned;
}

auto Planner::PlanSelect(SelectStatement stmt, const CteScope& ctes, const std::vector<ScopeItem>& outer, bool report) -> Planned {
    // A SELECT only ordering or paging other rows reads them as its own level.
    const bool rows_wrapper = std::exchange(rows_wrapper_, false);
    if (stmt.select_list.empty()) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, "Empty select list");
    }
    // The levels around this one, as they stand while it's planned.
    const EnclosingLevels enclosing = enclosing_;
    // A correlated subquery's level hands its terms reading out to its join; no level inside it does.
    PulledTerms* const pull = std::exchange(pull_, nullptr);

    // FROM slots: the comma items, then each JOIN's table. Each is a table's
    // scan or a planned subtree (a subquery or VALUES list), made as Postgres reaches it.
    size_t commas = stmt.from_clause.size();
    size_t slot_count = commas + stmt.joins.size();
    std::vector<TableRef> tables(slot_count);                // per slot, a table's name for its scan; empty for a subtree
    std::vector<TableInfo*> table_infos(slot_count, nullptr);  // a table's catalog entry; null for a subtree
    std::vector<Planned> subtrees(slot_count);
    std::vector<std::string> slot_names(slot_count);        // per slot, the name the join report gives it
    std::vector<bool> renamed(slot_count, false);           // a table whose columns have aliases

    // Every FROM item's columns get ids, and every name resolves to one of them.
    // The ids stay on scans' and subtrees' schemas, so binding finds the right column.
    uint32_t& next_id = next_id_;
    // A USING or NATURAL join's type error names each column's type as Postgres does,
    // and so do a subquery's and a window call's when they read a column of this level.
    const bool merges = std::any_of(stmt.joins.begin(), stmt.joins.end(), [](const JoinClause& join) { return join.natural || !join.using_columns.empty(); });
    const std::vector<const Expression*> level_exprs = LevelExpressions(stmt);
    const auto compares_types = [](const Expression* expr) { return HoldsSubquery(expr) || HoldsWindow(expr); };
    const bool type_names = merges || names_only_ > 0 || std::any_of(level_exprs.begin(), level_exprs.end(), compares_types);
    const MakeScopeItem make = [&](size_t slot, const std::vector<ScopeItem>& made) {
        TableRef& ref = slot < commas ? stmt.from_clause[slot] : stmt.joins[slot - commas].right_table;
        ScopeItem item;
        std::vector<Column> columns;
        CteDef* const cte = ref.kind == TableRefKind::BASE ? ctes.Find(ref.table_name) : nullptr;

        if (cte != nullptr) {
            subtrees[slot] = PlanCteReference(*cte);
            columns = subtrees[slot].root->output_schema.GetColumns();
            for (size_t c = 0; c < cte->cte->columns.size(); ++c) columns[c].name = cte->cte->columns[c];
            item.range_name = ref.alias.value_or(ref.table_name);
            item.table_name = ref.table_name;
            slot_names[slot] = item.range_name;

        } else if (ref.kind == TableRefKind::BASE) {
            TableInfo* info = catalog_->GetTable(ref.table_name);
            if (!info && ctes.IsFuture(ref.table_name)) throw DatabaseException(sqlstate::kUndefinedTable, "relation \"" + ref.table_name + "\" does not exist");
            if (!info) throw DatabaseException(sqlstate::kUndefinedTable, "Table not found: " + ref.table_name);
            table_infos[slot] = info;
            columns = info->schema.GetColumns();
            for (Column& column : columns) column.id = next_id++;
            item.range_name = ref.alias.value_or(ref.table_name);
            item.table_name = ref.table_name;
            tables[slot] = TableRef{ref.table_name, ref.alias};
            slot_names[slot] = ref.table_name;
            renamed[slot] = !ref.column_aliases.empty();

        } else {
            // The subquery sees none of this level's items, only knows those before it.
            // It is a level of its own, unless it's the rows this SELECT orders or pages.
            std::vector<ScopeItem> known = outer;
            known.insert(known.end(), made.begin(), made.end());
            EnclosingLevels levels = enclosing;
            if (!rows_wrapper) levels.insert(levels.begin(), &kNoItems);
            const ScopedValue<EnclosingLevels> around(enclosing_, std::move(levels));
            subtrees[slot] = PlanBody(std::move(*ref.query), ctes, known, false);
            if (subtrees[slot].resolved) ref.query = std::move(subtrees[slot].resolved);
            columns = subtrees[slot].root->output_schema.GetColumns();
            item.unnamed = !ref.alias;
            item.range_name = ref.alias.value_or("unnamed_subquery");
            slot_names[slot] = ref.alias.value_or("subquery");
        }
        if (type_names) {
            for (uint32_t c = 0; c < columns.size(); ++c) {
                item.type_names.push_back(table_infos[slot] != nullptr ? TableTypeName(columns[c]) : SetOpTypeName(*subtrees[slot].root, c, source_type_names_));
            }
        }

        RenameColumns(columns, ref.column_aliases, item.range_name);
        item.columns = Schema(std::move(columns));
        return item;
    };
    // A subquery's query resolves where Postgres reads it, this level its innermost enclosing one.
    const PlanSubquery plan_subquery = [&](SubqueryExpr& sub, const std::vector<ScopeItem>& level) { return ResolveSubquery(sub, level, ctes, enclosing); };
    std::vector<ScopeItem> scope = ResolveNames(stmt, make, next_id, outer, enclosing, plan_subquery);
    CheckSubqueriesGrouped(stmt, scope);
    if (names_only_ > 0) return NamesOnly(std::move(stmt), scope, enclosing);
    RefuseCorrelatedSubqueries(stmt);

    // A correlated level is checked as it was written, before its keys join its groups and its ORDER BY goes.
    const std::exception_ptr ungrouped = pull != nullptr ? UngroupedColumn(stmt, scope) : nullptr;

    // A subquery correlated any other way joins the distinct outer values it reads (its
    // domain) as a FROM item no name reaches: first in the chain of joins, so a join's
    // ON can read it, else the last comma item. Its outer columns then read the domain's.
    int domain_slot = -1;
    std::vector<OuterColumn> domain_outer;
    Schema domain_columns;
    if (pull != nullptr && !pull->domain && !enclosing.empty()) pull->domain = KeysNeedDomain(stmt, *pull, scope, table_infos, *enclosing.front());
    if (pull != nullptr && pull->domain) {
        pull->buffer_id = next_id++;
        domain_outer = DomainColumns(stmt, enclosing.empty() ? std::vector<ScopeItem>{} : *enclosing.front());
        Planned values{DomainValues(domain_outer, pull->buffer_id, next_id), std::max(1.0, pull->domain_rows), nullptr};
        domain_columns = values.root->output_schema;

        ScopeItem item;
        item.range_name = kDomainName;
        item.unnamed = true;
        item.columns = domain_columns;

        for (uint32_t c = 0; c < domain_columns.GetColumnCount(); ++c) {
            source_type_names_[domain_columns.GetColumn(c).id] = domain_outer[c].type_name;
            if (type_names) item.type_names.push_back(domain_outer[c].type_name);
        }

        domain_slot = static_cast<int>(commas);
        const auto at = static_cast<std::ptrdiff_t>(commas);
        tables.insert(tables.begin() + at, TableRef{});
        table_infos.insert(table_infos.begin() + at, nullptr);

        subtrees.insert(subtrees.begin() + at, std::move(values));
        slot_names.insert(slot_names.begin() + at, "domain");
        renamed.insert(renamed.begin() + at, false);
        scope.insert(scope.begin() + at, std::move(item));

        if (stmt.joins.empty()) {
            stmt.from_clause.emplace_back();
            ++commas;
        } else {
            JoinClause cross;
            cross.join_type = JoinType::CROSS;
            stmt.joins.insert(stmt.joins.begin(), std::move(cross));
        }
        ++slot_count;
    }

    ScanColumns ids;
    for (size_t i = 0; i < scope.size(); ++i) {
        const auto& columns = scope[i].columns.GetColumns();
        for (uint32_t c = 0; c < columns.size(); ++c) ids.Add(columns[c].id, static_cast<int>(i), c);
    }
    // A FULL join's merged columns read both its sides.
    for (const ScopeItem& item : scope) {
        for (const MergedColumn& m : item.merged) {
            if (IsFullMerge(m)) ids.merged[m.id] = {m.left_id, m.right_id};
        }
    }
    if (pull != nullptr && pull->domain) {
        JoinDomain(stmt, *pull, domain_outer, domain_columns, next_id);
    } else if (pull != nullptr) {
        PullCorrelatedTerms(stmt, *pull, next_id);
    }
    // Its unused windows are checked by now, and their keys may no longer match the pulled groups.
    if (pull != nullptr) stmt.windows.clear();

    // HAVING groups the query as Postgres does, even with no aggregate; so does an aggregate
    // in the select list, ORDER BY, a DISTINCT ON key (which sorts too) or a window.
    const bool grouped = IsGrouped(stmt);

    // Each subquery becomes a join: a keyed SEMI or ANTI of WHERE a slot of the join
    // search, the others placed where what they read is. Outputs keep the names
    // name resolution matched.
    LevelSubqueries subs;
    const std::vector<const Expression*> resolved_exprs = LevelExpressions(stmt);
    if (std::any_of(resolved_exprs.begin(), resolved_exprs.end(), HoldsSubquery)) {
        const std::vector<std::string> names = OutputNames(stmt.select_list);
        for (size_t i = 0; i < stmt.select_list.size(); ++i) {
            SelectItem& item = stmt.select_list[i];
            if (!item.alias && HoldsSubquery(item.expr.get())) item.alias = names[i];
        }

        const PlanSubqueryQuery plan_query = [&](const SubqueryExpr& sub, bool exists, PulledTerms* pulled) {
            const auto found = written_subqueries_.find(&sub);
            const auto seen = subquery_levels_.find(&sub);
            if (found == written_subqueries_.end() || seen == subquery_levels_.end()) throw DatabaseException(sqlstate::kInternalError, "a subquery's query went missing");
            std::unique_ptr<QueryStatement> query = std::move(found->second);
            written_subqueries_.erase(found);
            if (exists) SimplifyExistsQuery(*query);
            // If it goes through the domain join: as many outer values as the columns it reads have.
            if (pulled != nullptr) {
                double values = 1.0;
                std::unordered_set<uint32_t> seen_ids;
                ForEachColumnRef(sub, [&](const ColumnRef& col, uint32_t depth) {
                    if (depth == 0 || col.outer_level != depth || !seen_ids.insert(col.column_id).second) return;
                    const int slot = ids.SlotOf(col);
                    const TableInfo* table = slot >= 0 ? table_infos[static_cast<size_t>(slot)] : nullptr;
                    if (table == nullptr) {
                        values *= slot >= 0 ? std::max(1.0, subtrees[static_cast<size_t>(slot)].rows) : 10.0;
                        return;
                    }
                    const auto found = table->stats.distinct_counts.find(table->schema.GetColumn(ids.column[col.column_id]).name);
                    values *= static_cast<double>(found != table->stats.distinct_counts.end() ? found->second : table->stats.row_count);
                });
                pulled->domain_rows = std::max(1.0, values);
            }

            // A level of its own, as a FROM item's query is; correlated, it sees this
            // level as it did when its names resolved, and hands back what reads it.
            EnclosingLevels levels{pulled != nullptr ? &seen->second : &kNoItems};
            levels.insert(levels.end(), enclosing.begin(), enclosing.end());
            const ScopedValue<EnclosingLevels> around(enclosing_, std::move(levels));
            const ScopedValue<PulledTerms*> asking(pull_, pulled);
            Planned planned = PlanBody(std::move(*query), ctes, {}, false);
            return SubqueryPlan{std::move(planned.root), planned.rows};
        };

        subs = RewriteSubqueries(stmt, ids, grouped, static_cast<int>(slot_count), next_id, plan_query);
        for (SubqueryJoin& join : subs.joins) {
            if (join.slot < 0) continue;
            tables.emplace_back();
            table_infos.push_back(nullptr);
            subtrees.push_back(Planned{std::move(join.plan), join.rows, nullptr});
            slot_names.emplace_back("subquery");
            renamed.push_back(false);
        }
    }
    // After the subqueries inside it, whose errors Postgres gives first.
    if (ungrouped) std::rethrow_exception(ungrouped);
    // The subquery joins that are slots, by slot.
    std::unordered_map<int, size_t> slot_join;
    for (size_t j = 0; j < subs.joins.size(); ++j) {
        if (subs.joins[j].slot >= 0) slot_join[subs.joins[j].slot] = j;
    }

    // A CROSS join is an inner join with no ON; USING and NATURAL joins have their equalities as ON.
    // Outer joins whose padded rows a term above drops are simplified first.
    std::vector<LevelJoin> level_joins;
    for (size_t j = 0; j < stmt.joins.size(); ++j) {
        const JoinClause& join = stmt.joins[j];
        const auto& merged = scope[commas + j].merged;
        LevelJoin level_join;
        level_join.type = join.join_type == JoinType::CROSS ? JoinType::INNER : join.join_type;
        level_join.on = join.on_condition.get();
        level_join.keeps_merge = join.join_type == JoinType::FULL && std::any_of(merged.begin(), merged.end(), IsFullMerge);
        level_joins.push_back(level_join);
    }
    // A correlated subquery's pulled terms still filter its rows, as WHERE terms would.
    std::unique_ptr<Expression> pulled_where;
    if (pull != nullptr && !pull->domain && (!pull->keys.empty() || !pull->residual.empty())) {
        std::vector<std::unique_ptr<Expression>> terms;
        if (stmt.where_clause) terms.push_back(stmt.where_clause->Clone());
        for (const auto& term : pull->keys) terms.push_back(term->Clone());
        for (const auto& term : pull->residual) terms.push_back(term->Clone());
        pulled_where = CombinePredicates(terms);
    }

    SimplifyOuterJoins(level_joins, commas, pulled_where ? pulled_where.get() : stmt.where_clause.get(), ids, domain_slot);
    WrittenJoins written = WriteJoins(level_joins, commas);
    // A subquery's slot is written last, joined by its SEMI or ANTI join.
    for (size_t s = slot_count; s < tables.size(); ++s) {
        written.step.push_back(subs.joins[slot_join.at(static_cast<int>(s))].type);
        written.on_join.push_back(-1);
        written.pads.emplace_back();
        written.position.push_back(written.order.size());
        written.order.push_back(static_cast<int>(s));
    }

    OrderRules level_rules = BuildOrderRules(written, level_joins, commas, stmt.where_clause.get(), ids);
    // It joins after the slots its x and its correlated terms read.
    for (size_t s = slot_count; s < tables.size(); ++s) {
        std::unordered_set<int> refs;
        CollectTableIndices(subs.joins[slot_join.at(static_cast<int>(s))].on.get(), ids, refs);
        std::vector<int> needs(refs.begin(), refs.end());
        std::sort(needs.begin(), needs.end());
        level_rules.special.push_back(SpecialJoin{static_cast<int>(s), std::move(needs)});
    }
    // Outer joins and subquery slots keep their rules in the search and in a forced order.
    const bool keeps_rules = written.any_outer || tables.size() > slot_count;
    // A GROUP BY position or alias groups by a copy of the output it names.
    for (size_t i = 0; i < stmt.group_by_output.size(); ++i) {
        if (stmt.group_by_output[i]) stmt.group_by[i] = stmt.select_list[*stmt.group_by_output[i]].expr->Clone();
    }
    const size_t distinct_on_keys = SortForDistinctOn(stmt);
#ifndef NDEBUG
    // ORDER BY matched these names; the projection below must give exactly them.
    const std::vector<std::string> visible_names = OutputNames(stmt.select_list);
#endif

    // Only the reported level fills the join report and edge list, takes the forced
    // order and keeps its step and scan nodes; a subquery's level keeps its own.
    JoinOrderInfo level_info;
    JoinEdgeList level_edges;
    std::vector<const PlanNode*> level_steps;
    std::vector<const PlanNode*> level_scans;
    auto& info = report ? join_info_ : level_info;
    auto& edges = report ? join_edges_ : level_edges;
    auto& steps = report ? step_nodes_ : level_steps;
    auto& slot_nodes = report ? scan_nodes_ : level_scans;
    const std::vector<int>* forced = report && forced_order_ ? &*forced_order_ : nullptr;
    info.tables = slot_names;
    const OrderRules& rules = level_rules;
    if (report) order_rules_ = level_rules;

    // Nothing filters a slot an outer join pads below that join: it may come out NULL.
    std::vector<bool> nullable_slot(tables.size(), false);
    std::unordered_set<int> nullable_tables;
    for (size_t i = 0; i < tables.size(); ++i) {
        if (written.pads[i].empty()) continue;
        nullable_slot[i] = true;
        nullable_tables.insert(static_cast<int>(i));
    }

    // An inner ON term must be placed by its join's step; a WHERE term has no deadline.
    // A column-free inner ON term inside a FULL or RIGHT join's left side waits for its join's step (home_of).
    // Keys are terms that stay alive until the join loop ends, so no freed address is looked up.
    std::unordered_map<const Expression*, size_t> deadline_of;
    std::unordered_map<const Expression*, int> home_of;
    // Where each written step lands in the join order: the written order until one is chosen.
    std::vector<long> step_of_written(tables.size());
    std::iota(step_of_written.begin(), step_of_written.end(), 0L);
    // The last step, up to the term's deadline, that pads a slot it reads; -1 when none does.
    // Deadlines and pads count written steps; the answer is a step of the join order.
    const auto last_pad = [&](const Expression* term, const std::unordered_set<int>& refs) {
        const auto found = deadline_of.find(term);
        const size_t deadline = found != deadline_of.end() ? found->second : std::numeric_limits<size_t>::max();
        long last = -1;
        for (const int r : refs) {
            for (const size_t p : written.pads[SlotIndex(r)]) {
                if (p <= deadline) last = std::max(last, step_of_written[p]);
            }
        }
        return last;
    };

    // True for `column = column` with one side reading new_idx alone and the other only slots `before` takes.
    const auto key_between = [&](const Expression* term, int new_idx, const std::function<bool(int)>& before) {
        const auto* bin = dynamic_cast<const BinaryOp*>(term);
        if (!bin || bin->op != BinaryOp::Op::EQ) return false;
        const auto* left = dynamic_cast<const ColumnRef*>(bin->left.get());
        const auto* right = dynamic_cast<const ColumnRef*>(bin->right.get());
        if (!left || !right) return false;
        std::unordered_set<int> a;
        std::unordered_set<int> b;
        ids.AddSlots(left->column_id, a);
        ids.AddSlots(right->column_id, b);
        const auto only_new = [&](const std::unordered_set<int>& side) { return side.size() == 1 && *side.begin() == new_idx; };
        const auto all_before = [&](const std::unordered_set<int>& side) { return !side.empty() && std::all_of(side.begin(), side.end(), before); };
        return (only_new(b) && all_before(a)) || (only_new(a) && all_before(b));
    };

    // An inner join's ON terms reading fewer than two tables filter as WHERE terms do.
    const auto under_two_tables = [&](const Expression* term) {
        std::unordered_set<int> refs;
        CollectTableIndices(term, ids, refs);
        return refs.size() < 2;
    };

    // Terms reading no column fold at plan time: each inner ON's,
    // each LEFT join's (for its errors only), then WHERE's.
    // A term reading a subquery's column reads a value only its join gives.
    ConstantTerms constants([&](const Expression* term) {
        std::unordered_set<int> refs;
        CollectTableIndices(term, ids, refs);
        return !refs.empty() || subs.Reads(term);
    });

    // An equality's selectivity counts in the estimates. Statistics know each column
    // by its table's own name, even under column aliases.
    const auto add_equality = [&](const ColumnRef& a, const ColumnRef& b) {
        const auto name = [&](const ColumnRef& col) {
            const auto slot = static_cast<size_t>(ids.SlotOf(col));
            const uint32_t c = ids.column[col.column_id];
            return table_infos[slot] != nullptr ? table_infos[slot]->schema.GetColumn(c).name : scope[slot].columns.GetColumn(c).name;
        };
        AddEquiPair(edges, ids.SlotOf(a), name(a), ids.SlotOf(b), name(b));
    };

    // Two slots a term reads are tied in the search; both have to be this level's.
    const auto tie = [&](int a, int b) { AddConnection(edges, static_cast<int>(SlotIndex(a)), static_cast<int>(SlotIndex(b))); };

    // A term reading exactly two tables ties them; an equality also counts.
    // One reading three or more is no edge: it waits until all are joined.
    const auto add_join_term = [&](const Expression* term, const std::unordered_set<int>& refs) {
        if (refs.size() != 2) return;
        tie(*refs.begin(), *std::next(refs.begin()));
        if (const auto cols = CrossSlotEquality(term, ids)) add_equality(*cols->first, *cols->second);
    };

    // The slots a term reads, for OR factoring; a subquery's column can't be placed.
    const auto tables_of = [&](const Expression& expr) {
        std::unordered_set<int> refs;
        CollectTableIndices(&expr, ids, refs);
        if (subs.Reads(&expr)) refs.insert(kOutsideLevel);
        return refs;
    };

    // Each inner ON splits into terms, with what an OR implies added as for WHERE; those
    // reading two or more tables each join at their own step (on_terms, in written order).
    std::vector<std::unique_ptr<Expression>> on_filters;
    std::vector<std::unique_ptr<Expression>> on_terms;
    // Inside a FULL or RIGHT join's left side, a false ON empties only that side.
    for (size_t j = 0; j < stmt.joins.size(); ++j) {
        auto& join = stmt.joins[j];
        if (!IsInner(level_joins[j].type)) continue;
        const size_t home = commas + j;
        const bool inside = written.inside_barrier[j];
        std::vector<std::unique_ptr<Expression>> moved;
        level_joins[j].on = nullptr;
        for (auto& term : FactorOrConjuncts(SplitConjuncts(std::move(join.on_condition)), tables_of, nullable_tables)) {
            if (under_two_tables(term.get())) {
                moved.push_back(std::move(term));
                continue;
            }
            deadline_of[term.get()] = written.position[home];
            on_terms.push_back(std::move(term));
        }

        // Only terms that stay get a deadline, so a freed term's address is never in the maps.
        for (auto& term : constants.Fold(std::move(moved), !inside)) {
            std::unordered_set<int> refs;
            CollectTableIndices(term.get(), ids, refs);
            deadline_of[term.get()] = written.position[home];
            if (inside && refs.empty()) home_of[term.get()] = static_cast<int>(home);
            on_filters.push_back(std::move(term));
        }
    }

    for (const auto& term : on_terms) {
        std::unordered_set<int> refs;
        CollectTableIndices(term.get(), ids, refs);
        add_join_term(term.get(), refs);
    }

    // Columnar scan prices need each table's read columns, taken before WHERE is split up.
    const ColumnarScanCosts* columnar_costs = columnar_scan_costs_ ? &*columnar_scan_costs_ : nullptr;
    std::vector<std::vector<uint32_t>> read_columns;
    if (columnar_costs != nullptr) {
        StatementReads reads(ids, scope);
        for (const auto& item : stmt.select_list) reads.Add(item.expr.get());
        reads.Add(stmt.where_clause.get());
        for (const auto& join : stmt.joins) reads.Add(join.on_condition.get());
        for (const auto& term : on_terms) reads.Add(term.get());
        for (const auto& term : on_filters) reads.Add(term.get());
        for (const SubqueryJoin& join : subs.joins) reads.Add(join.slot >= 0 ? join.on.get() : nullptr);
        for (const auto& expr : stmt.group_by) reads.Add(expr.get());
        reads.Add(stmt.having.get());
        // An ORDER BY item naming an output reads what that select item reads.
        for (const auto& item : stmt.order_by) {
            if (!item.output) reads.Add(item.expr.get());
        }
        // A subquery's slot is no table: nothing to price.
        for (size_t i = 0; i < scope.size(); ++i) read_columns.push_back(reads.For(i));
        read_columns.resize(tables.size());
    }

    std::vector<std::vector<std::unique_ptr<Expression>>> table_predicates(tables.size());
    std::vector<std::unique_ptr<Expression>> residual_predicates;
    // A slot's terms reading a subquery's column: they filter above its scan and the joins they read.
    std::vector<std::vector<std::unique_ptr<Expression>>> slot_terms(tables.size());

    // Each outer join's ON stays its own (outer_terms, by the slot the join adds). A LEFT
    // join's terms on that slot alone filter its scan, the rest decide a match inside
    // the join; a RIGHT or FULL join keeps every term inside. A RIGHT join of one FROM
    // item is that item LEFT-joined after its right side.
    std::vector<std::vector<std::unique_ptr<Expression>>> outer_terms(tables.size());
    std::string missing_key;  // the first FULL or RIGHT join with no key across its sides
    for (size_t slot = 0; slot < tables.size(); ++slot) {
        if (written.on_join[slot] < 0) continue;
        const auto j = static_cast<size_t>(written.on_join[slot]);
        const int right = static_cast<int>(slot);
        const JoinType step = written.step[slot];
        level_joins[j].on = nullptr;
        for (auto& term : constants.Fold(SplitConjuncts(std::move(stmt.joins[j].on_condition)), false)) {
            // A table joined later isn't there yet; name resolution refuses that first.
            if (const ColumnRef* later = ColumnAfter(term.get(), static_cast<int>(commas + j), ids)) {
                throw DatabaseException(sqlstate::kUndefinedColumn, "column '" + later->column_name + "' is not bound");
            }
            // Only a term reading the right table alone, CASE branches included, filters its scan.
            auto& home = step == JoinType::LEFT && ReadsOnlySlot(term.get(), right, ids) ? table_predicates[right] : outer_terms[right];
            home.push_back(std::move(term));
        }

        // The hash join runs RIGHT and FULL joins, so one needs a key across its sides.
        // The text names the join as written, though a FULL join may have become a RIGHT one.
        if (step != JoinType::LEFT && missing_key.empty()) {
            const auto before = [&](int r) { return written.position[static_cast<size_t>(r)] < written.position[slot]; };
            const auto& terms = outer_terms[slot];
            if (std::none_of(terms.begin(), terms.end(), [&](const auto& term) { return key_between(term.get(), right, before); })) {
                missing_key = stmt.joins[j].join_type == JoinType::FULL ? "FULL JOIN is only supported with merge-joinable or hash-joinable join conditions" : "RIGHT JOIN over more than one table needs an equality between its sides";
            }
        }

        // The join ties its table to each other table its ON reads, and its key
        // equalities count in its step's estimate.
        for (const auto& term : outer_terms[slot]) {
            std::unordered_set<int> refs;
            CollectTableIndices(term.get(), ids, refs);
            for (const int r : refs) {
                if (r != right) tie(right, r);
            }
            const auto cols = CrossSlotEquality(term.get(), ids);
            if (cols && (ids.SlotOf(*cols->first) == right || ids.SlotOf(*cols->second) == right)) add_equality(*cols->first, *cols->second);
        }
    }

    if (stmt.where_clause || !on_filters.empty()) {
        auto conjuncts = constants.Fold(SplitConjuncts(std::move(stmt.where_clause)));
        // Filters implied by an OR go below the joins too.
        conjuncts = FactorOrConjuncts(std::move(conjuncts), tables_of, nullable_tables);
        // The inner ONs' terms on fewer than two tables go where these would.
        for (auto& term : on_filters) conjuncts.push_back(std::move(term));

        for (auto& conj : conjuncts) {
            std::unordered_set<int> refs;
            CollectTableIndices(conj.get(), ids, refs);

            // A term reading a padded table waits above its outer join, with the multi-table ones.
            if (refs.size() == 1 && last_pad(conj.get(), refs) < 0) {
                auto& home = subs.Reads(conj.get()) ? slot_terms[*refs.begin()] : table_predicates[*refs.begin()];
                home.push_back(std::move(conj));
            } else {
                add_join_term(conj.get(), refs);
                residual_predicates.push_back(std::move(conj));
            }
        }
    }

    // A join with no key is refused unless nothing is read; a constant's error comes first,
    // except in a WITH query only resolved, which is never computed.
    if (!missing_key.empty() && !constants.ReadsNothing()) {
        if (resolving_ == 0) constants.RaiseError();
        throw DatabaseException(sqlstate::kFeatureNotSupported, missing_key);
    }

    // A subquery's slot is tied to each slot its condition reads, and each key
    // (a slot's column = one of the subquery's) counts.
    for (size_t s = slot_count; s < tables.size(); ++s) {
        const Expression* on = subs.joins[slot_join.at(static_cast<int>(s))].on.get();
        std::unordered_set<int> refs;
        CollectTableIndices(on, ids, refs);
        std::vector<int> tied(refs.begin(), refs.end());
        std::sort(tied.begin(), tied.end());

        for (const int r : tied) tie(r, static_cast<int>(s));
        for (const Expression* term : AndTerms(on)) {
            const auto* eq = dynamic_cast<const BinaryOp*>(term);
            const auto* x = eq != nullptr && eq->op == BinaryOp::Op::EQ ? dynamic_cast<const ColumnRef*>(eq->left.get()) : nullptr;
            const auto* inner = x != nullptr ? dynamic_cast<const ColumnRef*>(eq->right.get()) : nullptr;
            if (inner == nullptr || ids.SlotOf(*x) < 0 || ids.SlotOf(*inner) >= 0) continue;
            const auto slot_at = static_cast<size_t>(ids.SlotOf(*x));
            const uint32_t c = ids.column[x->column_id];
            const std::string& x_name = table_infos[slot_at] != nullptr ? table_infos[slot_at]->schema.GetColumn(c).name : scope[slot_at].columns.GetColumn(c).name;
            AddEquiPair(edges, static_cast<int>(slot_at), x_name, static_cast<int>(s), inner->column_name);
        }
    }

    SortConnections(edges);
    info.edges = edges.connections;

    // With an outer join a forced order must keep its rules; a cross product is allowed.
    if (forced != nullptr) {
        ValidateForcedOrder(*forced, tables.size(), edges.connections, !written.any_outer);
        if (keeps_rules && !IsValidOrder(*forced, rules)) {
            throw DatabaseException(sqlstate::kInvalidParameterValue, "forced join order breaks the query's outer joins");
        }
    }

    // A table's own statistics; a subtree's from its estimate.
    std::vector<TableStats> slot_stats;
    slot_stats.reserve(tables.size());
    for (size_t i = 0; i < tables.size(); ++i) {
        slot_stats.push_back(table_infos[i] != nullptr ? table_infos[i]->stats : SubtreeStats(subtrees[i].rows));
    }

    // A table read under column aliases: its scan's terms name its columns
    // as the table does, since indexes and statistics go by name.
    for (size_t i = 0; i < tables.size(); ++i) {
        if (!renamed[i]) continue;
        for (auto& pred : table_predicates[i]) UseTableNames(pred.get(), ids, static_cast<int>(i), table_infos[i]->schema);
    }

    // Rows each slot keeps after its own filters, before the scans use up the predicates.
    for (size_t i = 0; i < tables.size(); ++i) {
        std::vector<const Expression*> filters;
        filters.reserve(table_predicates[i].size());
        for (const auto& pred : table_predicates[i]) {
            filters.push_back(pred.get());
        }
        info.est_scan_rows.push_back(std::round(CostModel::EstimateFilteredRows(filters, slot_stats[i])));
    }

    // No FROM, or a term folded to false or NULL: rows of constants, no scan.
    const bool from_values = tables.empty() || constants.ReadsNothing();

    std::vector<std::unique_ptr<PlanNode>> scans;
    scans.reserve(tables.size());
    for (size_t i = 0; i < tables.size() && !from_values; ++i) {
        if (table_infos[i] == nullptr) {
            std::unique_ptr<PlanNode> subtree = std::move(subtrees[i].root);
            if (!table_predicates[i].empty()) {
                auto filter = std::make_unique<FilterPlanNode>(subtree->output_schema, CombinePredicates(table_predicates[i]));
                filter->children.push_back(std::move(subtree));
                subtree = std::move(filter);
            }
            if (!slot_terms[i].empty()) subtree = FilterWithSubqueries(std::move(subtree), subs, std::move(slot_terms[i]), info.est_scan_rows[i]);
            scans.push_back(std::move(subtree));
            continue;
        }

        // Copies of the table's predicates, taken before the scan choice uses them up.
        std::vector<std::unique_ptr<Expression>> skip_hints;
        skip_hints.reserve(table_predicates[i].size());
        for (const auto& pred : table_predicates[i]) skip_hints.push_back(pred->Clone());

        std::vector<std::unique_ptr<Expression>> residual;
        std::vector<Column> columns = scope[i].columns.GetColumns();
        for (size_t c = 0; c < columns.size(); ++c) columns[c].name = table_infos[i]->schema.GetColumn(static_cast<uint32_t>(c)).name;
        auto scan = IndexSelector::SelectScanStrategy(tables[i].table_name, Schema(std::move(columns)), table_predicates[i], residual, catalog_, scan_costs_, columnar_costs, columnar_costs != nullptr ? &read_columns[i] : nullptr);
        if (scan->type == PlanNodeType::SEQ_SCAN) static_cast<SeqScanPlanNode*>(scan.get())->skip_conjuncts = std::move(skip_hints);

        if (!residual.empty()) {
            auto pred = CombinePredicates(residual);
            auto filter = std::make_unique<FilterPlanNode>(scan->output_schema, std::move(pred));
            filter->children.push_back(std::move(scan));
            scan = std::move(filter);
        }
        if (!slot_terms[i].empty()) scan = FilterWithSubqueries(std::move(scan), subs, std::move(slot_terms[i]), info.est_scan_rows[i]);
        scans.push_back(std::move(scan));
    }

    for (const auto& scan : scans) {
        slot_nodes.push_back(scan.get());
    }

    //join tree
    std::unique_ptr<PlanNode> current;

    if (from_values) {
        // No FROM is one row with no columns. A FROM folded away is no rows,
        // with its columns; every term still reading them filters above.
        // Each column keeps its table's or subquery's type name for 42804 texts.
        std::vector<Column> columns;
        for (size_t i = 0; i < scope.size(); ++i) {
            const auto& slot_columns = scope[i].columns.GetColumns();
            for (uint32_t c = 0; c < slot_columns.size(); ++c) {
                Column column = slot_columns[c];
                column.nullable = column.nullable || nullable_slot[i];
                std::string name = table_infos[i] != nullptr ? TableTypeName(column) : SetOpTypeName(*subtrees[i].root, c, source_type_names_);
                source_type_names_[column.id] = std::move(name);
                columns.push_back(std::move(column));
            }
        }
        // A FULL join's merged columns, which the joins would have made.
        for (const ScopeItem& item : scope) {
            for (const MergedColumn& m : item.merged) {
                if (!IsFullMerge(m)) continue;
                Column column(m.name, m.type != TypeId::INVALID ? m.type : TypeId::VARCHAR, true);
                column.id = m.id;
                source_type_names_[m.id] = m.type_name;
                columns.push_back(std::move(column));
            }
        }
        // A FROM folded away has no row for its subqueries to meet, so none runs.
        if (constants.ReadsNothing()) {
            for (Column& column : SkipRowLevelJoins(subs)) columns.push_back(std::move(column));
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
            for (auto& terms : slot_terms) take(terms);
            for (auto& terms : outer_terms) take(terms);
            take(on_terms);
            take(residual_predicates);
            if (std::any_of(kept.begin(), kept.end(), [&](const auto& term) { return subs.Reads(term.get()); })) {
                current = FilterWithSubqueries(std::move(current), subs, std::move(kept));
            } else if (!kept.empty()) {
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
        info.source = forced != nullptr ? JoinOrderSource::FORCED : JoinOrderSource::SINGLE_TABLE;
        info.est_step_rows = {info.est_scan_rows[0]};
        info.est_cost = info.est_step_rows[0];

        current = std::move(scans[0]);
        steps.push_back(current.get());
    } else {
        const std::vector<TableStats>& whole_table_stats = slot_stats;

        // The join formula sees each table's filtered row count; distinct counts stay as they are.
        auto stats = whole_table_stats;
        for (size_t i = 0; i < stats.size(); ++i) {
            stats[i].row_count = static_cast<uint64_t>(info.est_scan_rows[i]);
        }

        std::vector<int> order;

        if (forced != nullptr) {
            order = *forced;
            info.source = JoinOrderSource::FORCED;
        } else if (keeps_rules) {
            // The search keeps the outer joins' and subqueries' rules; the model never saw either.
            // Past six slots the search stops, so the written order stays.
            if (tables.size() <= 6) {
                order = JoinOrderOptimizer::FindBestOrder(stats, edges, rules, written.step);
                info.source = JoinOrderSource::CLASSICAL;
            }
            if (order.empty() || !IsValidOrder(order, rules)) {
                order = written.order;
                info.source = JoinOrderSource::WRITTEN;
            }
#ifdef SHILMANDB_HAS_LIBTORCH
        } else if (learned_optimizer_ != nullptr && resolving_ == 0 && std::none_of(table_infos.begin(), table_infos.end(), [](const TableInfo* t) { return t == nullptr; })) {
            // The model only ever saw tables, so a subtree slot means it isn't asked;
            // nor is it for a plan made only to resolve names.
            // Every fallback below counts as rejected; only using the model's order changes that.
            info.source = JoinOrderSource::LEARNED_REJECTED;
            try {
                // The model was trained on whole-table stats, so it gets those, not the filtered ones.
                auto features = JoinOrderOptimizer::BuildFeatureVector(whole_table_stats, edges);
                auto learned_order = learned_optimizer_->PredictJoinOrder(features, static_cast<int>(tables.size()));
                info.model_order = learned_order;

                if (!IsConnectedOrder(learned_order, edges.connections)) {
                    order = JoinOrderOptimizer::FindBestOrder(stats, edges);
                } else {
                    double learned_cost = JoinOrderOptimizer::EstimateCost(learned_order, stats, edges);
                    auto exhaustive_order = JoinOrderOptimizer::FindBestOrder(stats, edges);
                    double exhaustive_cost = JoinOrderOptimizer::EstimateCost(exhaustive_order, stats, edges);

                    if (learned_cost <= 1.5 * exhaustive_cost) {
                        order = std::move(learned_order);
                        info.source = JoinOrderSource::LEARNED;
                    } else {
                        order = std::move(exhaustive_order);
                    }
                }
            } catch (const std::exception&) {
                order = JoinOrderOptimizer::FindBestOrder(stats, edges);
            }
#endif
        } else {
            info.source = JoinOrderSource::CLASSICAL;
            order = JoinOrderOptimizer::FindBestOrder(stats, edges);
        }

        info.order = order;
        info.est_step_rows = JoinOrderOptimizer::EstimateStepRows(order, stats, edges, written.step);
        info.est_cost = std::accumulate(info.est_step_rows.begin(), info.est_step_rows.end(), 0.0);
        assert(info.est_step_rows.size() == order.size() && "one row estimate per join step");

        // Pads and deadlines count written steps; map each to its step in this order.
        for (size_t k = 0; k < order.size(); ++k) step_of_written[written.position[static_cast<size_t>(order[k])]] = static_cast<long>(k);
        // A column-free ON term whose join's slot comes first goes to the next step,
        // still inside its FULL or RIGHT join's left side.
        for (auto& entry : home_of) {
            if (entry.second == order[0]) entry.second = order[1];
        }

        current = std::move(scans[order[0]]);
        steps.push_back(current.get());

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

        const auto joined = [&](int slot) { return joined_set.find(slot) != joined_set.end(); };

        // True for `column = column` with one side on new_idx and the other already joined.
        const auto is_key = [&](const Expression* term, int new_idx) { return key_between(term, new_idx, joined); };

        // The step being planned, by its position in the order, and the slot it adds.
        long step_at = 0;
        int step_slot = order[0];

        // True when every table pred reads is joined and the last step it must
        // follow pads a slot it reads, this step or an earlier one. A column-free
        // ON term waits for its own step.
        const auto ready_above = [&](const Expression* pred) {
            const auto home = home_of.find(pred);
            if (home != home_of.end()) return home->second == step_slot;
            std::unordered_set<int> refs;
            CollectTableIndices(pred, ids, refs);
            const long pad = last_pad(pred, refs);
            return pad >= 0 && pad <= step_at && std::all_of(refs.begin(), refs.end(), joined);
        };

        // On an estimate tie at step k, true when the joined tables hold fewer base rows
        // than the new table; false when either side holds a subtree.
        const auto tie_builds_left = [&](size_t k, double est_left, double est_right) {
            if (est_left != est_right) return false;
            uint64_t left_rows = 0;
            for (size_t j = 0; j < k; ++j) {
                const TableInfo* table = table_infos[static_cast<size_t>(order[j])];
                if (table == nullptr) return false;
                left_rows += table->stats.row_count;
            }
            const TableInfo* right = table_infos[static_cast<size_t>(order[k])];
            return right != nullptr && left_rows < right->stats.row_count;
        };

        for (size_t k = 1; k < order.size(); ++k) {
            const int new_idx = order[k];
            step_at = static_cast<long>(k);
            step_slot = new_idx;
            const JoinType step = written.step[static_cast<size_t>(new_idx)];

            // A subquery's slot: each row the SEMI or ANTI join keeps, its columns not handed up.
            if (step == JoinType::SEMI || step == JoinType::ANTI) {
                SubqueryJoin& join = subs.joins[slot_join.at(new_idx)];
                current = MakeSubqueryJoinNode(std::move(current), std::move(scans[new_idx]), join, info.est_step_rows[k - 1], info.est_scan_rows[static_cast<size_t>(new_idx)]);
                join.attached = true;
                joined_set.insert(new_idx);
                steps.push_back(current.get());
                continue;
            }

            if (step != JoinType::INNER) {
                // An outer join matches on its own ON alone. Key equalities go first,
                // so the executor takes one as the hash key and the rest as the residual.
                auto& terms = outer_terms[static_cast<size_t>(new_idx)];
                const auto keys_end = std::stable_partition(terms.begin(), terms.end(), [&](const auto& term) { return is_key(term.get(), new_idx); });
                const bool has_key = keys_end != terms.begin();
                const bool pads_left = step == JoinType::RIGHT || step == JoinType::FULL;
                const bool pads_right = step == JoinType::LEFT || step == JoinType::FULL;
                
                // A RIGHT or FULL join would pad the domain's values on the left. So its
                // right side meets every outer value too, rows match only within one,
                // and the value comes from whichever side has it.
                const bool pads_domain = pads_left && domain_slot >= 0 && joined(domain_slot);
                double est_new = info.est_scan_rows[static_cast<size_t>(new_idx)];
                std::vector<std::pair<Column, Column>> domain_sides;
                if (pads_domain) {
                    auto values = DomainValues(domain_outer, pull->buffer_id, next_id);
                    for (uint32_t c = 0; c < domain_columns.GetColumnCount(); ++c) {
                        const Column& left_value = domain_columns.GetColumn(c);
                        const Column& right_value = values->output_schema.GetColumn(c);
                        domain_sides.emplace_back(left_value, right_value);
                        terms.push_back(NullSafeEqual(ReferTo(left_value.name, left_value.id), ReferTo(right_value.name, right_value.id)));
                    }
                    auto crossed = std::make_unique<NestedLoopJoinPlanNode>(BuildJoinSchema(scans[new_idx]->output_schema, values->output_schema), nullptr);
                    crossed->est_left_rows = est_new;
                    crossed->est_right_rows = std::max(1.0, pull->domain_rows);
                    crossed->children.push_back(std::move(scans[new_idx]));
                    crossed->children.push_back(std::move(values));
                    scans[new_idx] = std::move(crossed);
                    est_new *= std::max(1.0, pull->domain_rows);
                }
                auto match = CombinePredicates(terms);
                auto join_schema = BuildJoinSchema(current->output_schema, scans[new_idx]->output_schema, pads_right, pads_left);

                std::unique_ptr<PlanNode> join_node;
                if (has_key) {
                    auto hash_join = std::make_unique<HashJoinPlanNode>(std::move(join_schema), std::move(match));
                    hash_join->join_type = step;
                    hash_join->est_left_rows = info.est_step_rows[k - 1];
                    hash_join->est_right_rows = est_new;
                    hash_join->tie_builds_left = tie_builds_left(k, hash_join->est_left_rows, hash_join->est_right_rows);
                    join_node = std::move(hash_join);
                } else {
                    if (step != JoinType::LEFT) throw DatabaseException(sqlstate::kInternalError, std::string("a ") + JoinTypeName(step) + " join has no key across its sides");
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
                // A FULL join's merged USING columns come right above it.
                if (step == JoinType::FULL) {
                    const auto& merged = scope[static_cast<size_t>(new_idx)].merged;
                    for (const MergedColumn& m : merged) source_type_names_[m.id] = m.type_name;
                    current = AddMergedColumns(std::move(current), merged);
                }
                // Above it, the domain's values keep their ids: the right side's under a
                // RIGHT join, under a FULL one the left's unless it was padded.
                if (pads_domain) current = KeepDomainValues(std::move(current), domain_sides, step == JoinType::FULL);

                // WHERE terms and inner ONs reading a padded table filter above the join,
                // once every table they read is in.
                std::vector<std::unique_ptr<Expression>> above;
                TakeReady(on_terms, ready_above, above);
                TakeReady(residual_predicates, ready_above, above);
                if (std::any_of(above.begin(), above.end(), [&](const auto& term) { return subs.Reads(term.get()); })) {
                    current = FilterWithSubqueries(std::move(current), subs, std::move(above), info.est_step_rows[k]);
                } else if (!above.empty()) {
                    auto filter = std::make_unique<FilterPlanNode>(current->output_schema, CombinePredicates(above));
                    filter->children.push_back(std::move(current));
                    current = std::move(filter);
                }
                steps.push_back(current.get());
                continue;
            }

            // ON terms that belong here, then WHERE ones; several may tie a table in. A term
            // waits past a step that pads a slot it reads, and a column-free ON term
            // inside a FULL or RIGHT join's left side goes to its own join.
            std::vector<std::unique_ptr<Expression>> join_preds;
            const auto at_step = [&](const Expression* pred) {
                const auto home = home_of.find(pred);
                if (home != home_of.end()) return home->second == new_idx;
                if (!belongs_to_step(pred, new_idx)) return false;
                std::unordered_set<int> refs;
                CollectTableIndices(pred, ids, refs);
                return last_pad(pred, refs) <= step_at;
            };
            TakeReady(on_terms, at_step, join_preds);
            TakeReady(residual_predicates, at_step, join_preds);

            joined_set.insert(new_idx);

            auto join_schema = BuildJoinSchema(current->output_schema, scans[new_idx]->output_schema);

            // A term reading a subquery's column filters above the join and the joins it reads.
            std::vector<std::unique_ptr<Expression>> equi_preds;
            std::vector<std::unique_ptr<Expression>> post_filter_preds;
            std::vector<std::unique_ptr<Expression>> subquery_preds;
            for (auto& p : join_preds) {
                if (subs.Reads(p.get())) {
                    subquery_preds.push_back(std::move(p));
                } else if (IsEquiJoin(p.get())) {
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
                hash_join->tie_builds_left = tie_builds_left(k, est_left, est_right);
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
            if (!subquery_preds.empty()) current = FilterWithSubqueries(std::move(current), subs, std::move(subquery_preds), info.est_step_rows[k]);
            steps.push_back(current.get());
        }
    }
    if (!on_terms.empty()) throw DatabaseException(sqlstate::kInternalError, "an ON term was never placed in a join");

    // The rows this level hands up: the joins' estimate, then 1 for a global
    // aggregate, at most n under LIMIT n; GROUP BY and DISTINCT keep it.
    double est_rows = 0.0;
    if (!from_values) {
        est_rows = info.est_step_rows.back();
    } else if (!constants.ReadsNothing()) {
        est_rows = 1.0;
    }

    // The terms no scan or join step took filter the whole result here:
    // terms reading no column that didn't fold.
    if (std::any_of(residual_predicates.begin(), residual_predicates.end(), [&](const auto& term) { return subs.Reads(term.get()); })) {
        current = FilterWithSubqueries(std::move(current), subs, std::move(residual_predicates), est_rows);
    } else if (!residual_predicates.empty()) {
        auto residual = CombinePredicates(residual_predicates);
        auto filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(residual));
        filter->children.push_back(std::move(current));
        current = std::move(filter);
    }

    // The rest of the FROM's rows' subqueries, read by the select list, ORDER BY or an aggregate.
    for (size_t j = 0; j < subs.joins.size(); ++j) {
        const SubqueryJoin& join = subs.joins[j];
        if (!join.group_level && !join.reads_window && join.slot < 0) current = AttachSubqueryJoin(std::move(current), subs, j, est_rows);
    }

    if (grouped) {
        // With no GROUP BY, empty input gives one row of NULL SUM, AVG, MIN, MAX.
        const bool global = stmt.group_by.empty();
        if (global) est_rows = 1.0;
        // A correlated aggregate's level is a row per distinct key at most.
        if (pull != nullptr && pull->shape == CorrelatedShape::AGGREGATED) {
            double keys = 1.0;
            for (const uint32_t id : pull->inner_ids) {
                const int slot = id < ids.slot.size() ? ids.slot[id] : -1;
                const TableInfo* table = slot >= 0 ? table_infos[static_cast<size_t>(slot)] : nullptr;
                if (table == nullptr) {
                    keys = est_rows;
                    break;
                }
                const auto found = table->stats.distinct_counts.find(table->schema.GetColumn(ids.column[id]).name);
                keys *= static_cast<double>(found != table->stats.distinct_counts.end() ? found->second : table->stats.row_count);
            }
            est_rows = std::min(est_rows, keys);
        }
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
        // A group rows' subquery compares an x computed over the groups.
        for (SubqueryJoin& join : subs.joins) {
            if (!join.group_level) continue;
            ExtractAggregates(join.on, aggs, next_id);
            ExtractAggregates(join.mark_null_on, aggs, next_id);
        }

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
            agg_columns.emplace_back(DeriveColumnName(gb_expr.get()), ResolveExprType(gb_expr.get(), input), MayBeNull(*gb_expr, input));
            agg_columns.back().id = next_id++;
            expression_keys.push_back(ExpressionKey{gb_expr.get(), agg_columns.back().name, agg_columns.back().id});
        }

        // A distinct aggregate's output is typed as the plain one over the distinct values.
        for (size_t i = 0; i < aggs.funcs.size(); ++i) {
            const TypeId col_type = AggregateType(aggs.funcs[i], aggs.exprs[i].get(), current->output_schema);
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
        for (SubqueryJoin& join : subs.joins) {
            if (!join.group_level) continue;
            read_keys(join.on);
            read_keys(join.mark_null_on);
        }

        // What still reads a FROM item is outside every key and aggregate, checked in
        // Postgres's order: the select list and sort keys but for their windows' keys, the
        // unused windows, those keys, then HAVING. UngroupedColumn holds the same order.
        const auto check_outputs = [&](bool window_keys) {
            for (const auto& item : stmt.select_list) CheckGrouped(item.expr.get(), ids, scope, window_keys);
            for (const auto& item : stmt.order_by) {
                if (!item.output) CheckGrouped(item.expr.get(), ids, scope, window_keys);
            }
        };
        check_outputs(false);
        DropUnusedWindows(stmt, read_keys, ids, scope, next_id);
        check_outputs(true);
        CheckGrouped(stmt.having.get(), ids, scope);
        for (const SubqueryJoin& join : subs.joins) {
            if (!join.group_level) continue;
            CheckGrouped(join.on.get(), ids, scope);
            CheckGrouped(join.mark_null_on.get(), ids, scope);
        }

        Schema agg_schema(std::move(agg_columns));
        auto agg_node = std::make_unique<AggregatePlanNode>(std::move(agg_schema));

        // agg(DISTINCT x) reads the distinct values from an aggregate below.
        if (FirstDistinct(aggs) < aggs.funcs.size()) {
            RefuseDistinctAggregatesNotBuilt(aggs);
            current = SplitDistinctAggregates(std::move(stmt.group_by), aggs, std::move(current), *agg_node, next_id);
        } else {
            agg_node->group_by_exprs = std::move(stmt.group_by);
            agg_node->aggregate_exprs = std::move(aggs.exprs);
            agg_node->aggregate_funcs = std::move(aggs.funcs);
        }
        agg_node->children.push_back(std::move(current));

        current = std::move(agg_node);
    }

    // A constant term's value error comes after Postgres's grouping errors.
    // A WITH query only resolved is never computed, so it raises none.
    if (resolving_ == 0) constants.RaiseError();

    if (stmt.having && subs.Reads(stmt.having.get())) {
        current = FilterWithSubqueries(std::move(current), subs, SplitConjuncts(std::move(stmt.having)), est_rows);
    } else if (stmt.having) {
        auto having_filter = std::make_unique<FilterPlanNode>(current->output_schema, std::move(stmt.having));
        having_filter->children.push_back(std::move(current));
        current = std::move(having_filter);
    }
    // The group rows' subqueries the select list or ORDER BY read.
    for (size_t j = 0; j < subs.joins.size(); ++j) {
        if (subs.joins[j].group_level && !subs.joins[j].reads_window) current = AttachSubqueryJoin(std::move(current), subs, j, est_rows);
    }

    // The window calls work on these rows, every column and subquery they read among them.
    // A subquery compared with a window's value joins above them. A definition no call
    // uses is never computed.
    stmt.windows.clear();
    {
        LevelWindows windows;
        const Schema& input = current->output_schema;
        for (auto& item : stmt.select_list) ExtractWindows(item.expr, windows, input, next_id);
        for (auto& item : stmt.order_by) {
            if (!item.output) ExtractWindows(item.expr, windows, input, next_id);
        }
        for (SubqueryJoin& join : subs.joins) {
            if (!join.reads_window || join.attached) continue;
            ExtractWindows(join.on, windows, input, next_id);
            ExtractWindows(join.mark_null_on, windows, input, next_id);
        }
        if (!windows.calls.empty()) current = AttachWindows(std::move(current), std::move(windows));
    }
    for (size_t j = 0; j < subs.joins.size(); ++j) {
        if (subs.joins[j].reads_window) current = AttachSubqueryJoin(std::move(current), subs, j, est_rows);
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
            auto col_type = ResolveExprType(item.expr.get(), current->output_schema);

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
                const Schema& input = current->output_schema;
                proj_columns.emplace_back(DeriveColumnName(item.expr.get()), ResolveExprType(item.expr.get(), input), MayBeNull(*item.expr, input));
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
        try {
            counts = FoldRowCounts(stmt.limit.get(), stmt.offset.get());
        } catch (const DatabaseException& e) {
            // Only resolved, LIMIT and OFFSET are never computed.
            if (resolving_ == 0 || !IsComputedValueError(e)) throw;
        }
        if (counts.limit) est_rows = std::min(est_rows, static_cast<double>(*counts.limit));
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

    return Planned{std::move(current), est_rows};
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
