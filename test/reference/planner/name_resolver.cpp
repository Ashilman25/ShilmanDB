#include "reference/planner/name_resolver.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace shilmandb::reference {

namespace {

struct Reach {
    std::vector<size_t> visible;  // scope indexes, in scope order
    size_t known{0};              // items before this one are in the FROM list so far
};

// Postgres's texts for an aggregate where none may stand.
constexpr const char* kNestedAggregate = "aggregate function calls cannot be nested";
constexpr const char* kAggregateInWhere = "aggregate functions are not allowed in WHERE";
constexpr const char* kAggregateInGroupBy = "aggregate functions are not allowed in GROUP BY";
constexpr const char* kAggregateInJoin = "aggregate functions are not allowed in JOIN conditions";
constexpr const char* kAggregateInLimit = "aggregate functions are not allowed in LIMIT";
constexpr const char* kAggregateInOffset = "aggregate functions are not allowed in OFFSET";

// A LIMIT or OFFSET argument's type as Postgres sees it: UNKNOWN for a NULL
// or string literal, which becomes a bigint; TEXT for a CASE of only those.
// The numbers come first, narrowest first.
enum class ArgType { UNKNOWN, INTEGER, BIGINT, NUMERIC, DOUBLE, BOOLEAN, VARCHAR, TEXT, DATE, TIMESTAMP };

// Postgres's name for a type, in its messages.
const char* TypeName(ArgType type) {
    switch (type) {
        case ArgType::UNKNOWN: return "unknown";
        case ArgType::INTEGER: return "integer";
        case ArgType::BIGINT: return "bigint";
        case ArgType::NUMERIC: return "numeric";
        case ArgType::DOUBLE: return "double precision";
        case ArgType::BOOLEAN: return "boolean";
        case ArgType::VARCHAR: return "character varying";
        case ArgType::TEXT: return "text";
        case ArgType::DATE: return "date";
        case ArgType::TIMESTAMP: return "timestamp without time zone";
    }
    return "unknown";
}

// True for a number, or a NULL or string literal: what a count can be.
bool IsNumberLike(ArgType type) {
    return type <= ArgType::DOUBLE;
}

// l op r for the four operators, as Postgres picks the operator: numbers widen,
// a date takes days, two dates give days apart; anything else is 42883.
ArgType ArithmeticType(BinaryOp::Op op, ArgType l, ArgType r) {
    const bool add = op == BinaryOp::Op::ADD;
    const bool sub = op == BinaryOp::Op::SUB;
    if (l == ArgType::DATE || r == ArgType::DATE) {
        const bool unknown = l == ArgType::UNKNOWN || r == ArgType::UNKNOWN;
        if (sub && (l == r || unknown)) return ArgType::INTEGER;
        if ((add || sub) && l == ArgType::DATE && (r == ArgType::INTEGER || r == ArgType::UNKNOWN)) return ArgType::DATE;
        if (add && (l == ArgType::INTEGER || l == ArgType::UNKNOWN) && r == ArgType::DATE) return ArgType::DATE;
    } else if (IsNumberLike(l) && IsNumberLike(r)) {
        return std::max(l, r);
    }
    const char* sign = add ? "+" : sub ? "-" : op == BinaryOp::Op::MUL ? "*" : "/";
    throw DatabaseException(sqlstate::kUndefinedFunction, std::string("operator does not exist: ") + TypeName(l) + " " + sign + " " + TypeName(r));
}

// A bare constant as ORDER BY and GROUP BY read it, as Postgres does.
struct ListConstant {
    enum class Kind { NONE, POSITION, NON_INTEGER };
    Kind kind{Kind::NONE};
    int64_t position{0};  // 1-based, as written; for a POSITION only
};

// A written integer under any number of minus signs is an output position; NULL,
// text, decimals, TRUE and FALSE are non-integer constants. A DATE constant is a value.
ListConstant ReadListConstant(const Expression* expr) {
    bool negated = false;
    int minuses = 0;
    while (expr != nullptr && expr->type == ExprType::UNARY_OP && static_cast<const UnaryOp*>(expr)->op == UnaryOp::Op::NEGATE) {
        expr = static_cast<const UnaryOp*>(expr)->operand.get();
        negated = !negated;
        ++minuses;
    }
    if (expr == nullptr || expr->type != ExprType::LITERAL) return {};

    const auto& lit = static_cast<const Literal&>(*expr);
    if (lit.IsWrittenInteger()) {
        const int64_t value = lit.value.type_ == TypeId::INTEGER ? lit.value.integer_ : lit.value.bigint_;
        return {ListConstant::Kind::POSITION, negated ? -value : value};
    }
    // Minus signs fold only into a number.
    if (lit.value.type_ == TypeId::DATE || (minuses > 0 && lit.value.type_ != TypeId::DECIMAL)) return {};
    return {ListConstant::Kind::NON_INTEGER, 0};
}

// Both missing, or both there and the same.
bool SameChild(const Expression* a, const Expression* b);

// True when two trees match in shape, columns, operators, literal types, values and text.
// Resolved columns match by id, others by qualifier and name; stars by their item.
bool SameExpression(const Expression& a, const Expression& b) {
    if (&a == &b) return true;
    if (a.type != b.type) return false;

    switch (a.type) {
        case ExprType::COLUMN_REF: {
            const auto& ac = static_cast<const ColumnRef&>(a);
            const auto& bc = static_cast<const ColumnRef&>(b);
            // Resolved columns are the same when they read the same column, however written.
            if (ac.column_id != 0 && bc.column_id != 0) return ac.column_id == bc.column_id;
            return ac.table_name == bc.table_name && ac.column_name == bc.column_name;
        }
        case ExprType::LITERAL: {
            // Types first: Value's == throws across types it can't compare.
            const auto& al = static_cast<const Literal&>(a);
            const auto& bl = static_cast<const Literal&>(b);
            return al.value.type_ == bl.value.type_ && al.value == bl.value && al.text == bl.text;
        }
        case ExprType::BINARY_OP: {
            const auto& ab = static_cast<const BinaryOp&>(a);
            const auto& bb = static_cast<const BinaryOp&>(b);
            return ab.op == bb.op && SameChild(ab.left.get(), bb.left.get()) && SameChild(ab.right.get(), bb.right.get());
        }
        case ExprType::UNARY_OP: {
            const auto& au = static_cast<const UnaryOp&>(a);
            const auto& bu = static_cast<const UnaryOp&>(b);
            return au.op == bu.op && SameChild(au.operand.get(), bu.operand.get());
        }
        case ExprType::IS_NULL: {
            const auto& an = static_cast<const NullTest&>(a);
            const auto& bn = static_cast<const NullTest&>(b);
            return an.negated == bn.negated && SameChild(an.operand.get(), bn.operand.get());
        }
        case ExprType::AGGREGATE: {
            const auto& aa = static_cast<const Aggregate&>(a);
            const auto& ba = static_cast<const Aggregate&>(b);
            return aa.func == ba.func && aa.distinct == ba.distinct && SameChild(aa.arg.get(), ba.arg.get());
        }
        case ExprType::STAR:
            return static_cast<const StarExpr&>(a).table == static_cast<const StarExpr&>(b).table;
        case ExprType::CASE: {
            const auto& ac = static_cast<const CaseExpression&>(a);
            const auto& bc = static_cast<const CaseExpression&>(b);
            if (ac.when_clauses.size() != bc.when_clauses.size()) return false;
            for (size_t i = 0; i < ac.when_clauses.size(); ++i) {
                if (!SameChild(ac.when_clauses[i].first.get(), bc.when_clauses[i].first.get())) return false;
                if (!SameChild(ac.when_clauses[i].second.get(), bc.when_clauses[i].second.get())) return false;
            }
            return SameChild(ac.else_clause.get(), bc.else_clause.get());
        }
    }
    return false;
}

bool SameChild(const Expression* a, const Expression* b) {
    if (a == nullptr || b == nullptr) return a == b;
    return SameExpression(*a, *b);
}

class Resolver {
public:
    explicit Resolver(const std::vector<ScopeItem>& scope) : scope_(scope) {}

    // Resolves every name in expr. An aggregate where no_aggregate is set is refused with it.
    void Expr(Expression* expr, const Reach& reach, const char* no_aggregate = nullptr) const {
        if (expr == nullptr) return;
        switch (expr->type) {
            case ExprType::COLUMN_REF:
                ResolveColumn(*static_cast<ColumnRef*>(expr), reach);
                return;
            case ExprType::BINARY_OP: {
                auto* bin = static_cast<BinaryOp*>(expr);
                Expr(bin->left.get(), reach, no_aggregate);
                Expr(bin->right.get(), reach, no_aggregate);
                return;
            }
            case ExprType::UNARY_OP:
                Expr(static_cast<UnaryOp*>(expr)->operand.get(), reach, no_aggregate);
                return;
            case ExprType::IS_NULL:
                Expr(static_cast<NullTest*>(expr)->operand.get(), reach, no_aggregate);
                return;
            case ExprType::AGGREGATE:
                // The argument first, as Postgres does: a bad name in it is reported first.
                Expr(static_cast<Aggregate*>(expr)->arg.get(), reach, no_aggregate != nullptr ? no_aggregate : kNestedAggregate);
                if (no_aggregate != nullptr) throw DatabaseException(sqlstate::kGroupingError, no_aggregate);
                return;
            case ExprType::CASE: {
                auto* c = static_cast<CaseExpression*>(expr);
                for (auto& [cond, result] : c->when_clauses) {
                    Expr(cond.get(), reach, no_aggregate);
                    Expr(result.get(), reach, no_aggregate);
                }
                Expr(c->else_clause.get(), reach, no_aggregate);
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

    // Resolves a LIMIT or OFFSET argument, then checks it as Postgres does:
    // first that it can be a bigint (42804), then that it reads no column (42P10).
    void RowCount(Expression* expr, const Reach& reach, const std::string& clause, const char* no_aggregate) const {
        if (expr == nullptr) return;
        Expr(expr, reach, no_aggregate);
        bool reads_column = false;
        const ArgType type = TypeOf(*expr, reads_column);
        if (!IsNumberLike(type)) throw DatabaseException(sqlstate::kDatatypeMismatch, "argument of " + clause + " must be type bigint, not type " + TypeName(type));
        if (reads_column) throw DatabaseException(sqlstate::kInvalidColumnReference, "argument of " + clause + " must not contain variables");
    }

    // True when a visible item has a column with this name.
    [[nodiscard]] bool HasColumn(const std::string& name, const Reach& reach) const {
        return std::any_of(reach.visible.begin(), reach.visible.end(), [&](size_t i) {
            const auto& columns = scope_[i].columns.GetColumns();
            return std::any_of(columns.begin(), columns.end(), [&](const Column& c) { return c.name == name; });
        });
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
    // A resolved expression's type, as a row count's check reads it; notes any column.
    // An operator no type pair has is Postgres's 42883.
    [[nodiscard]] ArgType TypeOf(const Expression& expr, bool& reads_column) const {
        switch (expr.type) {
            case ExprType::COLUMN_REF:
                reads_column = true;
                return ColumnArgType(static_cast<const ColumnRef&>(expr).column_id);
            case ExprType::LITERAL: {
                const auto& lit = static_cast<const Literal&>(expr);
                if (lit.IsTrueOrFalse()) return ArgType::BOOLEAN;
                switch (lit.value.type_) {
                    case TypeId::INTEGER: return ArgType::INTEGER;
                    case TypeId::BIGINT: return ArgType::BIGINT;
                    case TypeId::DECIMAL: return ArgType::NUMERIC;
                    case TypeId::DATE: return ArgType::DATE;
                    default: return ArgType::UNKNOWN;  // NULL, or a string
                }
            }
            case ExprType::BINARY_OP: {
                const auto& bin = static_cast<const BinaryOp&>(expr);
                const ArgType l = TypeOf(*bin.left, reads_column);
                const ArgType r = TypeOf(*bin.right, reads_column);
                const bool arithmetic = bin.op == BinaryOp::Op::ADD || bin.op == BinaryOp::Op::SUB || bin.op == BinaryOp::Op::MUL || bin.op == BinaryOp::Op::DIV;
                return arithmetic ? ArithmeticType(bin.op, l, r) : ArgType::BOOLEAN;
            }
            case ExprType::UNARY_OP: {
                const auto& un = static_cast<const UnaryOp&>(expr);
                const ArgType operand = TypeOf(*un.operand, reads_column);
                if (un.op == UnaryOp::Op::NOT) return ArgType::BOOLEAN;
                if (!IsNumberLike(operand)) throw DatabaseException(sqlstate::kUndefinedFunction, std::string("operator does not exist: - ") + TypeName(operand));
                // A minus over a written integer folds into it, as Postgres's grammar does,
                // so -2147483648 is an integer and -9223372036854775808 a bigint.
                const auto* lit = dynamic_cast<const Literal*>(un.operand.get());
                const bool int32 = lit != nullptr && lit->value.type_ == TypeId::BIGINT && -lit->value.bigint_ >= std::numeric_limits<int32_t>::min();
                if (int32) return ArgType::INTEGER;
                return lit != nullptr && lit->text == "9223372036854775808" ? ArgType::BIGINT : operand;
            }
            case ExprType::IS_NULL:
                (void)TypeOf(*static_cast<const NullTest&>(expr).operand, reads_column);
                return ArgType::BOOLEAN;
            case ExprType::CASE: {
                // The first result with a type types the CASE; with none it's text.
                const auto& c = static_cast<const CaseExpression&>(expr);
                ArgType type = ArgType::UNKNOWN;
                const auto take = [&](const Expression& result) {
                    const ArgType t = TypeOf(result, reads_column);
                    if (type == ArgType::UNKNOWN) type = t;
                };
                for (const auto& [cond, result] : c.when_clauses) {
                    (void)TypeOf(*cond, reads_column);
                    take(*result);
                }
                if (c.else_clause) take(*c.else_clause);
                return type == ArgType::UNKNOWN ? ArgType::TEXT : type;
            }
            case ExprType::AGGREGATE:
            case ExprType::STAR:
                break;  // refused while resolving
        }
        return ArgType::INTEGER;
    }

    // The type Postgres would give the scope column with this plan id.
    [[nodiscard]] ArgType ColumnArgType(uint32_t id) const {
        for (const ScopeItem& item : scope_) {
            for (const Column& column : item.columns.GetColumns()) {
                if (column.id != id) continue;
                switch (column.storage_type.id) {
                    case ColumnTypeId::BOOLEAN: return ArgType::BOOLEAN;
                    case ColumnTypeId::SMALLINT:
                    case ColumnTypeId::INTEGER: return ArgType::INTEGER;
                    case ColumnTypeId::BIGINT: return ArgType::BIGINT;
                    case ColumnTypeId::NUMERIC: return ArgType::NUMERIC;
                    case ColumnTypeId::DOUBLE: return ArgType::DOUBLE;
                    case ColumnTypeId::DATE: return ArgType::DATE;
                    case ColumnTypeId::TIMESTAMP: return ArgType::TIMESTAMP;
                    case ColumnTypeId::VARCHAR: return ArgType::VARCHAR;
                    case ColumnTypeId::TEXT: return ArgType::TEXT;
                }
            }
        }
        throw DatabaseException(sqlstate::kInternalError, "name resolution lost column " + std::to_string(id));
    }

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

    // The visible item named q. One reached under that name or table but out
    // of reach is an invalid reference; else q is missing.
    [[nodiscard]] size_t VisibleNamed(const std::string& q, const Reach& reach) const {
        for (size_t i : reach.visible) {
            if (scope_[i].range_name == q) return i;
        }
        const auto known = [&](const ScopeItem& item) { return item.range_name == q || item.table_name == q; };
        const auto reached = scope_.begin() + static_cast<std::ptrdiff_t>(reach.known);
        if (std::any_of(scope_.begin(), reached, known)) {
            throw DatabaseException(sqlstate::kUndefinedTable, "invalid reference to FROM-clause entry for table \"" + q + "\"");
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
        case Aggregate::Func::SUM_COUNTS: break;  // the planner's own, never written
    }
    return "agg";
}

// The output whose visible name a bare ORDER BY or DISTINCT ON name is.
// Aliases and column names come first, two that differ being ambiguous; else the
// first derived name, unless an input column has it (Postgres never names an output so).
std::optional<size_t> OutputNamed(const Expression* expr, const std::vector<SelectItem>& select_list, const std::vector<std::string>& names, const std::function<bool(const std::string&)>& is_input, const std::string& clause) {
    if (expr == nullptr || expr->type != ExprType::COLUMN_REF) return std::nullopt;
    const auto& col = static_cast<const ColumnRef&>(*expr);
    if (col.table_name) return std::nullopt;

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
            throw DatabaseException(sqlstate::kAmbiguousColumn, clause + " \"" + col.column_name + "\" is ambiguous");
        }
    }
    if (!named && derived && is_input(col.column_name)) derived.reset();
    return named ? named : derived;
}

// True when two resolved sort keys are one value: the same output,
// or equal expressions when neither names an output.
bool SameSortKey(const Expression* a, const std::optional<size_t>& a_output, const Expression* b, const std::optional<size_t>& b_output) {
    if (a_output || b_output) return a_output == b_output;
    return ExpressionEquals(a, b);
}

// True when a resolved sort key is one of stmt's DISTINCT ON keys.
bool IsDistinctOnKey(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output) {
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (SameSortKey(expr, output, stmt.distinct_on[i].get(), stmt.distinct_on_output[i])) return true;
    }
    return false;
}

// True when a resolved sort key is already one of stmt's ORDER BY items.
bool InOrderBy(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output) {
    return std::any_of(stmt.order_by.begin(), stmt.order_by.end(), [&](const OrderByItem& item) { return SameSortKey(item.expr.get(), item.output, expr, output); });
}

// The first output whose expression equals expr, as Postgres matches a sort key to one.
std::optional<size_t> OutputEqualTo(const Expression& expr, const std::vector<SelectItem>& select_list) {
    for (size_t i = 0; i < select_list.size(); ++i) {
        if (ExpressionEquals(select_list[i].expr.get(), &expr)) return i;
    }
    return std::nullopt;
}

// With DISTINCT, ORDER BY may name outputs only. With DISTINCT ON, ORDER BY's keys
// come before its other items, and a key ORDER BY leaves out only follows keys.
// Sort keys equal to an output read it first.
void CheckDistinctOrder(SelectStatement& stmt) {
    for (auto& item : stmt.order_by) {
        if (!item.output) item.output = OutputEqualTo(*item.expr, stmt.select_list);
    }
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (!stmt.distinct_on_output[i]) stmt.distinct_on_output[i] = OutputEqualTo(*stmt.distinct_on[i], stmt.select_list);
    }

    if (stmt.distinct) {
        for (const auto& item : stmt.order_by) {
            if (!item.output) throw DatabaseException(sqlstate::kInvalidColumnReference, "for SELECT DISTINCT, ORDER BY expressions must appear in select list");
        }
        return;
    }

    const auto mismatch = [] {
        throw DatabaseException(sqlstate::kInvalidColumnReference, "SELECT DISTINCT ON expressions must match initial ORDER BY expressions");
    };
    bool skipped = false;
    for (const auto& item : stmt.order_by) {
        if (!IsDistinctOnKey(stmt, item.expr.get(), item.output)) {
            skipped = true;
        } else if (skipped) {
            mismatch();
        }
    }
    if (!skipped) return;
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (!InOrderBy(stmt, stmt.distinct_on[i].get(), stmt.distinct_on_output[i])) mismatch();
    }
}

// A bare GROUP BY name no input column has names the output with that alias.
// Two outputs with the alias that differ are ambiguous.
std::optional<size_t> GroupByAlias(const Expression& expr, const std::vector<SelectItem>& select_list, const std::function<bool(const std::string&)>& is_input) {
    if (expr.type != ExprType::COLUMN_REF) return std::nullopt;
    const auto& col = static_cast<const ColumnRef&>(expr);
    if (col.table_name || is_input(col.column_name)) return std::nullopt;

    std::optional<size_t> found;
    for (size_t i = 0; i < select_list.size(); ++i) {
        if (select_list[i].alias != col.column_name) continue;
        if (!found) {
            found = i;
        } else if (!ExpressionEquals(select_list[*found].expr.get(), select_list[i].expr.get())) {
            throw DatabaseException(sqlstate::kAmbiguousColumn, "GROUP BY \"" + col.column_name + "\" is ambiguous");
        }
    }
    return found;
}

// Checks a position against the output count; returns its 0-based index.
size_t OutputAt(const ListConstant& constant, size_t outputs, const std::string& clause) {
    if (constant.position < 1 || static_cast<uint64_t>(constant.position) > outputs) {
        throw DatabaseException(sqlstate::kInvalidColumnReference, clause + " position " + std::to_string(constant.position) + " is not in select list");
    }
    return static_cast<size_t>(constant.position - 1);
}

// Names expr's aggregates in the planner's extraction order; one equal to an earlier one
// takes its name. Returns the name when expr is itself an aggregate.
std::string NameAggregates(const Expression* expr, std::vector<const Aggregate*>& seen, std::vector<std::string>& names) {
    if (expr == nullptr) return "";
    switch (expr->type) {
        case ExprType::AGGREGATE: {
            const auto* agg = static_cast<const Aggregate*>(expr);
            for (size_t i = 0; i < seen.size(); ++i) {
                if (ExpressionEquals(seen[i], agg)) return names[i];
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

bool HasAggregate(const Expression* expr, bool distinct_only) {
    if (expr == nullptr) return false;
    switch (expr->type) {
        case ExprType::AGGREGATE:
            return !distinct_only || static_cast<const Aggregate*>(expr)->distinct;
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return HasAggregate(bin->left.get(), distinct_only) || HasAggregate(bin->right.get(), distinct_only);
        }
        case ExprType::UNARY_OP:
            return HasAggregate(static_cast<const UnaryOp*>(expr)->operand.get(), distinct_only);
        case ExprType::IS_NULL:
            return HasAggregate(static_cast<const NullTest*>(expr)->operand.get(), distinct_only);
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (HasAggregate(cond.get(), distinct_only) || HasAggregate(result.get(), distinct_only)) return true;
            }
            return HasAggregate(ce->else_clause.get(), distinct_only);
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return false;
    }
    return false;
}

bool ExpressionEquals(const Expression* a, const Expression* b) {
    if (a == nullptr || b == nullptr) return a == b;
    return SameExpression(*a, *b);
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

std::vector<ScopeItem> ResolveNames(SelectStatement& stmt, const MakeScopeItem& make) {
    const size_t commas = stmt.from_clause.size();
    std::vector<ScopeItem> scope;
    scope.reserve(commas + stmt.joins.size());
    const Resolver resolver(scope);
    const auto add = [&](size_t slot) { scope.push_back(make(slot)); };

    // Comma items, each made then checked against those before it.
    // The joins hang off the last one.
    std::vector<size_t> before;
    for (size_t i = 0; i + 1 < commas; ++i) {
        add(i);
        CheckNewName(scope, before, i);
        before.push_back(i);
    }

    // An ON sees its own join so far: the last comma item and tables joined.
    if (commas > 0) {
        add(commas - 1);
        std::vector<size_t> joined = {commas - 1};
        for (size_t j = 0; j < stmt.joins.size(); ++j) {
            const size_t right = commas + j;
            add(right);
            CheckNewName(scope, joined, right);
            joined.push_back(right);
            resolver.Expr(stmt.joins[j].on_condition.get(), Reach{joined, right + 1}, kAggregateInJoin);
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
            const auto& star = static_cast<const StarExpr&>(*item.expr);
            if (scope.empty() && !star.table) throw DatabaseException(sqlstate::kSyntaxError, "SELECT * with no tables specified is not valid");
            for (auto& ref : resolver.Star(star, all)) {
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
    resolver.Expr(stmt.where_clause.get(), all, kAggregateInWhere);
    resolver.Expr(stmt.having.get(), all);

    // ORDER BY: a position, an output's name, else an expression over the input.
    const auto is_input = [&](const std::string& name) { return resolver.HasColumn(name, all); };
    const std::vector<std::string> names = OutputNames(stmt.select_list);
    for (auto& item : stmt.order_by) {
        const ListConstant constant = ReadListConstant(item.expr.get());
        if (constant.kind == ListConstant::Kind::POSITION) {
            item.output = OutputAt(constant, stmt.select_list.size(), "ORDER BY");
        } else if (constant.kind == ListConstant::Kind::NON_INTEGER) {
            throw DatabaseException(sqlstate::kSyntaxError, "non-integer constant in ORDER BY");
        } else {
            item.output = OutputNamed(item.expr.get(), stmt.select_list, names, is_input, "ORDER BY");
            if (!item.output) resolver.Expr(item.expr.get(), all);
        }
    }

    // GROUP BY: a position, else an input column, else an alias, else an expression.
    stmt.group_by_output.assign(stmt.group_by.size(), std::nullopt);
    for (size_t i = 0; i < stmt.group_by.size(); ++i) {
        Expression& expr = *stmt.group_by[i];
        const ListConstant constant = ReadListConstant(&expr);
        std::optional<size_t> output;
        if (constant.kind == ListConstant::Kind::POSITION) {
            output = OutputAt(constant, stmt.select_list.size(), "GROUP BY");
        } else if (constant.kind == ListConstant::Kind::NON_INTEGER) {
            throw DatabaseException(sqlstate::kSyntaxError, "non-integer constant in GROUP BY");
        } else {
            output = GroupByAlias(expr, stmt.select_list, is_input);
        }

        if (!output) {
            resolver.Expr(&expr, all, kAggregateInGroupBy);
            continue;
        }
        if (HasAggregate(stmt.select_list[*output].expr.get())) throw DatabaseException(sqlstate::kGroupingError, kAggregateInGroupBy);
        stmt.group_by_output[i] = output;
    }

    // Each DISTINCT ON key: a position, an output's name, else an expression.
    stmt.distinct_on_output.assign(stmt.distinct_on.size(), std::nullopt);
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        Expression* expr = stmt.distinct_on[i].get();
        const ListConstant constant = ReadListConstant(expr);
        if (constant.kind == ListConstant::Kind::POSITION) {
            stmt.distinct_on_output[i] = OutputAt(constant, stmt.select_list.size(), "DISTINCT ON");
        } else if (constant.kind == ListConstant::Kind::NON_INTEGER) {
            throw DatabaseException(sqlstate::kSyntaxError, "non-integer constant in DISTINCT ON");
        } else {
            stmt.distinct_on_output[i] = OutputNamed(expr, stmt.select_list, names, is_input, "DISTINCT ON");
            if (!stmt.distinct_on_output[i]) resolver.Expr(expr, all);
        }
    }
    if (stmt.distinct || !stmt.distinct_on.empty()) CheckDistinctOrder(stmt);

    // OFFSET, then LIMIT, each wholly, as Postgres checks them.
    resolver.RowCount(stmt.offset.get(), all, "OFFSET", kAggregateInOffset);
    resolver.RowCount(stmt.limit.get(), all, "LIMIT", kAggregateInLimit);
    return scope;
}

}  // namespace shilmandb::reference
