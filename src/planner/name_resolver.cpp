#include "planner/name_resolver.hpp"
#include "common/exception.hpp"
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace shilmandb {

namespace {

// What one clause sees: the visible items, and how far the FROM list has reached.
struct Reach {
    std::vector<size_t> visible;  // scope indexes, in scope order
    size_t known{0};              // items before this one are in the FROM list so far
};

class Resolver {
public:
    explicit Resolver(const std::vector<ScopeItem>& scope) : scope_(scope) {}

    // Resolves every column in expr. A bare star inside it is left for the planner.
    void Expr(Expression* expr, const Reach& reach) const {
        if (expr == nullptr) return;
        switch (expr->type) {
            case ExprType::COLUMN_REF:
                ResolveColumn(*static_cast<ColumnRef*>(expr), reach);
                return;
            case ExprType::BINARY_OP: {
                auto* bin = static_cast<BinaryOp*>(expr);
                Expr(bin->left.get(), reach);
                Expr(bin->right.get(), reach);
                return;
            }
            case ExprType::UNARY_OP:
                Expr(static_cast<UnaryOp*>(expr)->operand.get(), reach);
                return;
            case ExprType::IS_NULL:
                Expr(static_cast<NullTest*>(expr)->operand.get(), reach);
                return;
            case ExprType::AGGREGATE:
                Expr(static_cast<Aggregate*>(expr)->arg.get(), reach);
                return;
            case ExprType::CASE: {
                auto* c = static_cast<CaseExpression*>(expr);
                for (auto& [cond, result] : c->when_clauses) {
                    Expr(cond.get(), reach);
                    Expr(result.get(), reach);
                }
                Expr(c->else_clause.get(), reach);
                return;
            }
            case ExprType::STAR: {
                // A whole row isn't a value yet; its qualifier must still name an item.
                const auto& star = static_cast<const StarExpr&>(*expr);
                if (!star.table) return;
                (void)VisibleNamed(*star.table, reach);
                throw DatabaseException(sqlstate::kFeatureNotSupported, *star.table + ".* inside an expression isn't supported yet");
            }
            case ExprType::LITERAL:
                return;
        }
    }

    // A star's columns as resolved references: every visible item, or the one t.* names.
    [[nodiscard]] std::vector<std::unique_ptr<Expression>> Star(const StarExpr& star, const Reach& reach) const {
        std::vector<size_t> items = reach.visible;
        if (star.table) items = {VisibleNamed(*star.table, reach)};

        std::vector<std::unique_ptr<Expression>> out;
        for (size_t i : items) {
            for (const Column& column : scope_[i].columns.GetColumns()) {
                auto ref = std::make_unique<ColumnRef>();
                ref->column_name = column.name;
                ref->column_id = column.id;
                out.push_back(std::move(ref));
            }
        }
        return out;
    }

private:
    // Points col at the one column it names, or throws Postgres's error.
    void ResolveColumn(ColumnRef& col, const Reach& reach) const {
        const std::string& name = col.column_name;
        if (col.table_name) {
            const ScopeItem& item = scope_[VisibleNamed(*col.table_name, reach)];
            int matches = 0;
            for (const auto& column : item.columns.GetColumns()) {
                if (column.name != name) continue;
                ++matches;
                col.column_id = column.id;
            }
            if (matches == 0) throw DatabaseException(sqlstate::kUndefinedColumn, "column " + *col.table_name + "." + name + " does not exist");
            if (matches > 1) throw DatabaseException(sqlstate::kAmbiguousColumn, "column reference \"" + name + "\" is ambiguous");
            return;
        }

        int matches = 0;
        for (size_t i : reach.visible) {
            for (const auto& column : scope_[i].columns.GetColumns()) {
                if (column.name != name) continue;
                ++matches;
                col.column_id = column.id;
            }
        }
        if (matches == 0) throw DatabaseException(sqlstate::kUndefinedColumn, "column \"" + name + "\" does not exist");
        if (matches > 1) throw DatabaseException(sqlstate::kAmbiguousColumn, "column reference \"" + name + "\" is ambiguous");
    }

    // The visible item named q. One the FROM list reached under that name or table,
    // but out of reach, is an invalid reference; otherwise q is missing.
    [[nodiscard]] size_t VisibleNamed(const std::string& q, const Reach& reach) const {
        for (size_t i : reach.visible) {
            if (scope_[i].range_name == q) return i;
        }
        for (size_t i = 0; i < reach.known; ++i) {
            if (scope_[i].range_name == q || scope_[i].table_name == q) {
                throw DatabaseException(sqlstate::kUndefinedTable, "invalid reference to FROM-clause entry for table \"" + q + "\"");
            }
        }
        throw DatabaseException(sqlstate::kUndefinedTable, "missing FROM-clause entry for table \"" + q + "\"");
    }

    const std::vector<ScopeItem>& scope_;
};

// Throws when item `added` has the range name of one in `existing`.
void CheckNewName(const std::vector<ScopeItem>& scope, const std::vector<size_t>& existing, size_t added) {
    for (size_t i : existing) {
        if (scope[i].range_name == scope[added].range_name) {
            throw DatabaseException(sqlstate::kDuplicateAlias, "table name \"" + scope[added].range_name + "\" specified more than once");
        }
    }
}

// The aggregate function's output prefix.
std::string AggregatePrefix(Aggregate::Func func) {
    switch (func) {
        case Aggregate::Func::COUNT: return "count";
        case Aggregate::Func::SUM: return "sum";
        case Aggregate::Func::AVG: return "avg";
        case Aggregate::Func::MIN: return "min";
        case Aggregate::Func::MAX: return "max";
    }
    return "agg";
}

// Points a bare ORDER BY name at the output with that visible name. Aliases and
// column names come first, two that differ being ambiguous; else the first derived name.
bool NamesAnOutput(OrderByItem& item, const std::vector<SelectItem>& select_list, const std::vector<std::string>& names) {
    if (item.expr == nullptr || item.expr->type != ExprType::COLUMN_REF) return false;
    const auto& col = static_cast<const ColumnRef&>(*item.expr);
    if (col.table_name) return false;

    std::optional<size_t> named;
    std::optional<size_t> derived;
    for (size_t i = 0; i < select_list.size(); ++i) {
        if (names[i] != col.column_name) continue;
        const SelectItem& out = select_list[i];
        const bool postgres_name = out.alias.has_value() || (out.expr != nullptr && out.expr->type == ExprType::COLUMN_REF);
        if (!postgres_name) {
            if (!derived) derived = i;
        } else if (!named) {
            named = i;
        } else if (!ExpressionEquals(select_list[*named].expr.get(), out.expr.get())) {
            throw DatabaseException(sqlstate::kAmbiguousColumn, "ORDER BY \"" + col.column_name + "\" is ambiguous");
        }
    }
    item.output = named ? named : derived;
    return item.output.has_value();
}

// Names expr's aggregates in the planner's extraction order; one equal to an earlier one
// takes its name. Returns the name when expr is itself an aggregate.
std::string NameAggregates(const Expression* expr, std::vector<const Aggregate*>& seen, std::vector<std::string>& names) {
    if (expr == nullptr) return "";
    switch (expr->type) {
        case ExprType::AGGREGATE: {
            const auto* agg = static_cast<const Aggregate*>(expr);
            for (size_t i = 0; i < seen.size(); ++i) {
                if (seen[i]->func == agg->func && ExpressionEquals(seen[i]->arg.get(), agg->arg.get())) return names[i];
            }
            std::string name = DeriveColumnName(agg);
            if (agg->arg && agg->arg->type != ExprType::COLUMN_REF) name += "_" + std::to_string(seen.size());
            seen.push_back(agg);
            names.push_back(name);
            return name;
        }
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            (void)NameAggregates(bin->left.get(), seen, names);
            (void)NameAggregates(bin->right.get(), seen, names);
            return "";
        }
        case ExprType::UNARY_OP:
            (void)NameAggregates(static_cast<const UnaryOp*>(expr)->operand.get(), seen, names);
            return "";
        case ExprType::IS_NULL:
            (void)NameAggregates(static_cast<const NullTest*>(expr)->operand.get(), seen, names);
            return "";
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                (void)NameAggregates(cond.get(), seen, names);
                (void)NameAggregates(result.get(), seen, names);
            }
            (void)NameAggregates(ce->else_clause.get(), seen, names);
            return "";
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return "";
    }
    return "";
}

}  // namespace

bool ExpressionEquals(const Expression* a, const Expression* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->type != b->type) return false;

    switch (a->type) {
        case ExprType::COLUMN_REF: {
            const auto* ac = static_cast<const ColumnRef*>(a);
            const auto* bc = static_cast<const ColumnRef*>(b);
            if (ac->column_id != 0 && bc->column_id != 0) return ac->column_id == bc->column_id;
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
            return static_cast<const StarExpr*>(a)->table == static_cast<const StarExpr*>(b)->table;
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


std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list) {
    std::vector<const Aggregate*> seen;
    std::vector<std::string> aggregate_names;
    std::vector<std::string> out;
    out.reserve(select_list.size());
    for (const SelectItem& item : select_list) {
        const std::string own = NameAggregates(item.expr.get(), seen, aggregate_names);
        if (item.alias) {
            out.push_back(*item.alias);
        } else {
            out.push_back(own.empty() ? DeriveColumnName(item.expr.get()) : own);
        }
    }
    return out;
}

std::string DeriveColumnName(const Expression* expr) {
    if (expr == nullptr) return "expr";
    if (expr->type == ExprType::COLUMN_REF) return static_cast<const ColumnRef*>(expr)->column_name;
    if (expr->type == ExprType::AGGREGATE) {
        const auto* agg = static_cast<const Aggregate*>(expr);
        const std::string prefix = AggregatePrefix(agg->func);
        if (!agg->arg) return prefix + "_star";
        if (agg->arg->type == ExprType::COLUMN_REF) return prefix + "_" + static_cast<const ColumnRef*>(agg->arg.get())->column_name;
        return prefix + "_expr";
    }
    return "expr";
}

void ResolveNames(SelectStatement& stmt, const std::vector<ScopeItem>& scope) {
    const size_t commas = stmt.from_clause.size();
    if (scope.size() != commas + stmt.joins.size()) {
        throw DatabaseException(sqlstate::kInternalError, "name resolution needs one scope item per FROM item");
    }
    const Resolver resolver(scope);

    // Comma items, each against the ones before it. The joins hang off the last one.
    std::vector<size_t> before;
    for (size_t i = 0; i + 1 < commas; ++i) {
        CheckNewName(scope, before, i);
        before.push_back(i);
    }

    // An ON sees its own join so far: the last comma item and tables joined.
    if (commas > 0) {
        std::vector<size_t> joined = {commas - 1};
        for (size_t j = 0; j < stmt.joins.size(); ++j) {
            const size_t right = commas + j;
            CheckNewName(scope, joined, right);
            joined.push_back(right);
            resolver.Expr(stmt.joins[j].on_condition.get(), Reach{joined, right + 1});
        }
        for (size_t i : joined) CheckNewName(scope, before, i);
    }

    Reach all;
    all.visible.resize(scope.size());
    std::iota(all.visible.begin(), all.visible.end(), size_t{0});
    all.known = scope.size();

    // The select list first, with stars expanded in scope order.
    std::vector<SelectItem> items;
    items.reserve(stmt.select_list.size());
    for (auto& item : stmt.select_list) {
        if (item.expr && item.expr->type == ExprType::STAR) {
            for (auto& ref : resolver.Star(static_cast<const StarExpr&>(*item.expr), all)) {
                SelectItem expanded;
                expanded.expr = std::move(ref);
                items.push_back(std::move(expanded));
            }
            continue;
        }
        resolver.Expr(item.expr.get(), all);
        items.push_back(std::move(item));
    }
    stmt.select_list = std::move(items);

    // Then the clauses in Postgres's order, so I report the bad name it would report.
    resolver.Expr(stmt.where_clause.get(), all);
    resolver.Expr(stmt.having.get(), all);
    const std::vector<std::string> names = OutputNames(stmt.select_list);
    for (auto& item : stmt.order_by) {
        if (!NamesAnOutput(item, stmt.select_list, names)) resolver.Expr(item.expr.get(), all);
    }
    for (auto& expr : stmt.group_by) resolver.Expr(expr.get(), all);
}

}  // namespace shilmandb
