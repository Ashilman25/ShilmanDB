#include "planner/name_resolver.hpp"
#include "common/exception.hpp"
#include "planner/or_factoring.hpp"
#include "planner/type_unify.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

namespace shilmandb {

namespace {

// A column a bare name or a star reaches: a FROM item's own, or a join's merged one.
struct NameColumn {
    std::string name;
    uint32_t id{0};
    TypeId type{TypeId::INVALID};
    std::string type_name;  // Postgres's name for its type when the item gave one
};

struct Reach {
    std::vector<size_t> visible;      // scope indexes, in scope order: what a qualifier reaches
    size_t known{0};                  // items before this one are in the FROM list so far
    std::vector<NameColumn> columns;  // what a bare name or a star reaches, in order
};

// An item's own columns as bare names reach them.
std::vector<NameColumn> ItemColumns(const ScopeItem& item) {
    std::vector<NameColumn> out;
    const auto& columns = item.columns.GetColumns();
    out.reserve(columns.size());
    for (size_t c = 0; c < columns.size(); ++c) {
        out.push_back(NameColumn{columns[c].name, columns[c].id, columns[c].type, c < item.type_names.size() ? item.type_names[c] : ""});
    }
    return out;
}

// Postgres's name for a column's type, for a USING join's type error.
std::string TypeNameOf(const NameColumn& column) {
    return column.type_name.empty() ? PostgresTypeName(column.type) : column.type_name;
}

// Postgres's texts for an aggregate where none may stand.
constexpr const char* kNestedAggregate = "aggregate function calls cannot be nested";
constexpr const char* kAggregateInWhere = "aggregate functions are not allowed in WHERE";
constexpr const char* kAggregateInGroupBy = "aggregate functions are not allowed in GROUP BY";
constexpr const char* kAggregateInJoin = "aggregate functions are not allowed in JOIN conditions";
constexpr const char* kAggregateInLimit = "aggregate functions are not allowed in LIMIT";
constexpr const char* kAggregateInOffset = "aggregate functions are not allowed in OFFSET";
constexpr const char* kAggregateInValues = "aggregate functions are not allowed in VALUES";

// Refusals for what a subquery's names may not do yet.
constexpr const char* kTwoLevelsOut = "a reference two or more query levels out isn't supported yet";
constexpr const char* kOuterAggregate = "an aggregate of outer columns inside a subquery isn't supported yet";

// A LIMIT or OFFSET argument's type, or a subquery's left operand's, as Postgres
// sees it: UNKNOWN for a NULL or string literal, which becomes a bigint in a count;
// TEXT for a CASE of only those.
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

// An aggregate's type over an argument of this one, as Postgres types them:
// count a bigint, sum a step wider, avg numeric.
ArgType AggregateArgType(Aggregate::Func func, ArgType arg) {
    switch (func) {
        case Aggregate::Func::COUNT:
        case Aggregate::Func::SUM_COUNTS: return ArgType::BIGINT;
        case Aggregate::Func::SUM: return arg == ArgType::INTEGER ? ArgType::BIGINT : arg == ArgType::BIGINT ? ArgType::NUMERIC : arg;
        case Aggregate::Func::AVG: return arg == ArgType::DOUBLE ? ArgType::DOUBLE : ArgType::NUMERIC;
        case Aggregate::Func::MIN:
        case Aggregate::Func::MAX: break;
    }
    return arg;
}

// A window call's type over a first argument of this one, which is a value function's own.
ArgType WindowArgType(const WindowCall& call, ArgType arg) {
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK: return ArgType::BIGINT;
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: return ArgType::DOUBLE;
        case WindowFunc::NTILE: return ArgType::INTEGER;
        case WindowFunc::AGGREGATE: return AggregateArgType(call.aggregate, arg);
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE: break;
    }
    return arg;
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

// The kinds of value Postgres has = between: a USING pair, or a subquery's operand
// and output, must be one kind.
enum class ValueKind { kNumber, kDate, kText };

// A NULL column is text, as Postgres types an untyped one.
ValueKind KindOf(TypeId type) {
    switch (type) {
        case TypeId::INTEGER:
        case TypeId::BIGINT:
        case TypeId::DECIMAL: return ValueKind::kNumber;
        case TypeId::DATE: return ValueKind::kDate;
        case TypeId::VARCHAR:
        case TypeId::INVALID: break;
    }
    return ValueKind::kText;
}

// A boolean is a number to queries; a timestamp is text.
ValueKind KindOf(ArgType type) {
    if (type == ArgType::DATE) return ValueKind::kDate;
    if (IsNumberLike(type) || type == ArgType::BOOLEAN) return ValueKind::kNumber;
    return ValueKind::kText;
}

// How Postgres writes a comparison in its messages.
const char* OperatorSign(BinaryOp::Op op) {
    switch (op) {
        case BinaryOp::Op::NEQ: return "<>";
        case BinaryOp::Op::LT: return "<";
        case BinaryOp::Op::GT: return ">";
        case BinaryOp::Op::LTE: return "<=";
        case BinaryOp::Op::GTE: return ">=";
        default: return "=";
    }
}

// What bare names reach in an enclosing level: the columns of its items in reach,
// each column a USING or NATURAL join merged seen once, as the merged one.
std::vector<NameColumn> LevelColumns(const std::vector<ScopeItem>& level) {
    std::vector<const MergedColumn*> merges;
    for (const ScopeItem& item : level) {
        if (item.out_of_reach) continue;
        for (const MergedColumn& m : item.merged) merges.push_back(&m);
    }

    const auto merged_side = [&](uint32_t id) {
        return std::any_of(merges.begin(), merges.end(), [&](const MergedColumn* m) { return m->left_id == id || m->right_id == id; });
    };

    std::vector<NameColumn> out;
    for (const ScopeItem& item : level) {
        if (item.out_of_reach) continue;
        for (const NameColumn& column : ItemColumns(item)) {
            if (!merged_side(column.id)) out.push_back(column);
        }
    }

    // A merge a later join merged again is seen only as that later one.
    for (size_t i = 0; i < merges.size(); ++i) {
        const auto later = merges.begin() + static_cast<std::ptrdiff_t>(i) + 1;
        if (std::any_of(later, merges.end(), [&](const MergedColumn* m) { return m->left_id == merges[i]->id; })) continue;
        out.push_back(NameColumn{merges[i]->name, merges[i]->id, merges[i]->type, merges[i]->type_name});
    }
    return out;
}

// True when expr reads columns and every one it reads itself is an enclosing query's.
bool ReadsOnlyOuterColumns(const Expression* expr) {
    if (expr == nullptr) return false;
    bool any = false;
    bool own = false;
    ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t depth) {
        if (depth > 0) return;
        any = true;
        own = own || col.outer_level == 0;
    });

    return any && !own;
}

class Resolver {
public:
    // outer: items a FROM item can name but never reach. enclosing: the levels around
    // a subquery, innermost first. plan_subquery resolves a subquery's own query.
    Resolver(const std::vector<ScopeItem>& scope, const std::vector<ScopeItem>& outer, const EnclosingLevels& enclosing, const PlanSubquery& plan_subquery)
        : scope_(scope), outer_(outer), enclosing_(enclosing), plan_subquery_(plan_subquery) {}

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
            case ExprType::AGGREGATE: {
                // The argument first, as Postgres does: a bad name in it is reported first.
                auto* agg = static_cast<Aggregate*>(expr);
                Expr(agg->arg.get(), reach, no_aggregate != nullptr ? no_aggregate : kNestedAggregate);
                // Reading only enclosing columns, it belongs to an enclosing query.
                if (ReadsOnlyOuterColumns(agg->arg.get())) throw DatabaseException(sqlstate::kFeatureNotSupported, kOuterAggregate);
                if (no_aggregate != nullptr) throw DatabaseException(sqlstate::kGroupingError, no_aggregate);
                return;
            }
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
                (void)Locate(*star.table, reach);
                throw DatabaseException(sqlstate::kFeatureNotSupported, *star.table + ".* inside an expression isn't supported yet");
            }
            case ExprType::SUBQUERY: {
                // As Postgres reads one: its query, then the left operand, then the two together.
                auto* sub = static_cast<SubqueryExpr*>(expr);
                std::optional<SubqueryOutput> out;
                if (plan_subquery_) out = plan_subquery_(*sub, LevelView(reach));
                Expr(sub->lhs.get(), reach, no_aggregate);
                if (!out) return;
                CheckSubquery(*sub, *out);
                outputs_[sub] = *out;
                return;
            }
            case ExprType::WINDOW:
                // An aggregate may stand in any part of it, as in sum(sum(x)) OVER ().
                ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { Expr(part.get(), reach, no_aggregate); });
                return;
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

    // True when a bare name finds a column with this name.
    [[nodiscard]] bool HasColumn(const std::string& name, const Reach& reach) const {
        return std::any_of(reach.columns.begin(), reach.columns.end(), [&](const NameColumn& c) { return c.name == name; });
    }

    // A star's columns as resolved references: what bare names reach, or the one item t.* names.
    // An enclosing query's item gives its columns as that level's.
    [[nodiscard]] std::vector<std::unique_ptr<Expression>> Star(const StarExpr& star, const Reach& reach) const {
        std::vector<NameColumn> columns = reach.columns;
        uint32_t level = 0;
        if (star.table) {
            const Located at = Locate(*star.table, reach);
            columns = ItemColumns(*at.item);
            level = at.level;
        }
        
        std::vector<std::unique_ptr<Expression>> out;
        for (const NameColumn& column : columns) {
            auto ref = std::make_unique<ColumnRef>();
            ref->column_name = column.name;
            ref->column_id = column.id;
            SetLevel(*ref, level);
            out.push_back(std::move(ref));
        }
        return out;
    }

private:
    // A resolved expression's type, as a row count's check reads it; notes any column.
    // An operator no type pair has is Postgres's 42883.
    [[nodiscard]] ArgType TypeOf(const Expression& expr, bool& reads_column) const {
        switch (expr.type) {
            case ExprType::COLUMN_REF: {
                // An enclosing query's column is a value here, never a variable.
                const auto& col = static_cast<const ColumnRef&>(expr);
                reads_column = reads_column || col.outer_level == 0;
                return ColumnArgType(col.column_id);
            }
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
            case ExprType::AGGREGATE: {
                const auto& agg = static_cast<const Aggregate&>(expr);
                if (agg.func == Aggregate::Func::COUNT || agg.func == Aggregate::Func::SUM_COUNTS || agg.arg == nullptr) return ArgType::BIGINT;
                return AggregateArgType(agg.func, TypeOf(*agg.arg, reads_column));
            }
            case ExprType::WINDOW: {
                const auto& call = static_cast<const WindowCall&>(expr);
                ForEachWindowPart(call, [&](const auto& part) { (void)TypeOf(*part, reads_column); });
                return WindowArgType(call, call.args.empty() ? ArgType::UNKNOWN : TypeOf(*call.args.front(), reads_column));
            }
            case ExprType::STAR:
            case ExprType::SUBQUERY:
                break;  // refused in a count, never typed as an operand here
        }
        return ArgType::INTEGER;
    }

    // The type Postgres would give the scope column with this plan id.
    [[nodiscard]] ArgType ColumnArgType(uint32_t id) const {
        std::vector<const ScopeItem*> items;
        for (const ScopeItem& item : scope_) items.push_back(&item);
        for (const auto* level : enclosing_) {
            for (const ScopeItem& item : *level) items.push_back(&item);
        }
        for (const ScopeItem* item : items) {
            for (const Column& column : item->columns.GetColumns()) {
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
        // A FULL join's merged column is the left's kind of value.
        for (const ScopeItem* item : items) {
            for (const MergedColumn& merged : item->merged) {
                if (merged.id == id && merged.left_id != id) return ColumnArgType(merged.left_id);
            }
        }
        throw DatabaseException(sqlstate::kInternalError, "name resolution lost column " + std::to_string(id));
    }

    // Points col at the one column it names, or throws Postgres's error. A name this
    // level lacks is looked for in each enclosing level, innermost first.
    void ResolveColumn(ColumnRef& col, const Reach& reach) const {
        const std::string& name = col.column_name;
        if (col.table_name) {
            const Located at = Locate(*col.table_name, reach);
            int matches = 0;
            for (const auto& column : at.item->columns.GetColumns()) {
                if (column.name != name) continue;
                ++matches;
                col.column_id = column.id;
            }
            if (matches == 0) throw DatabaseException(sqlstate::kUndefinedColumn, "column " + *col.table_name + "." + name + " does not exist");
            if (matches > 1) throw DatabaseException(sqlstate::kAmbiguousColumn, "column reference \"" + name + "\" is ambiguous");
            SetLevel(col, at.level);
            return;
        }

        if (BindBare(col, reach.columns, 0)) return;
        for (size_t l = 0; l < enclosing_.size(); ++l) {
            if (BindBare(col, LevelColumns(*enclosing_[l]), static_cast<uint32_t>(l + 1))) return;
        }
        throw DatabaseException(sqlstate::kUndefinedColumn, "column \"" + name + "\" does not exist");
    }

    // Binds a bare name to the one column of that name among columns; false when none has it.
    bool BindBare(ColumnRef& col, const std::vector<NameColumn>& columns, uint32_t level) const {
        int matches = 0;
        uint32_t id = 0;
        for (const NameColumn& column : columns) {
            if (column.name != col.column_name) continue;
            ++matches;
            id = column.id;
        }
        if (matches == 0) return false;
        if (matches > 1) throw DatabaseException(sqlstate::kAmbiguousColumn, "column reference \"" + col.column_name + "\" is ambiguous");
        col.column_id = id;
        SetLevel(col, level);
        return true;
    }

    // Marks how many levels out col's column lives; two or more is refused for now.
    static void SetLevel(ColumnRef& col, uint32_t level) {
        if (level >= 2) throw DatabaseException(sqlstate::kFeatureNotSupported, kTwoLevelsOut);
        col.outer_level = level;
    }

    // A FROM item a qualifier reaches, and how many levels out it is.
    struct Located {
        const ScopeItem* item;
        uint32_t level;
    };

    // The item q names: a visible one of this level, else of the nearest enclosing
    // level. One known by that name or table but out of reach, at any level, is an
    // invalid reference; else q is missing.
    [[nodiscard]] Located Locate(const std::string& q, const Reach& reach) const {
        for (size_t i : reach.visible) {
            if (!scope_[i].unnamed && scope_[i].range_name == q) return {&scope_[i], 0};
        }
        for (size_t l = 0; l < enclosing_.size(); ++l) {
            for (const ScopeItem& item : *enclosing_[l]) {
                if (!item.unnamed && !item.out_of_reach && item.range_name == q) return {&item, static_cast<uint32_t>(l + 1)};
            }
        }
        const auto known = [&](const ScopeItem& item) { return item.range_name == q || item.table_name == q; };
        const auto reached = scope_.begin() + static_cast<std::ptrdiff_t>(reach.known);
        bool is_known = std::any_of(scope_.begin(), reached, known) || std::any_of(outer_.begin(), outer_.end(), known);
        for (const auto* level : enclosing_) is_known = is_known || std::any_of(level->begin(), level->end(), known);
        if (is_known) throw DatabaseException(sqlstate::kUndefinedTable, "invalid reference to FROM-clause entry for table \"" + q + "\"");
        throw DatabaseException(sqlstate::kUndefinedTable, "missing FROM-clause entry for table \"" + q + "\"");
    }

    // What a subquery here sees of this level: the items reached so far, those it
    // can't reach marked so, then the ones a FROM item only knows.
    [[nodiscard]] std::vector<ScopeItem> LevelView(const Reach& reach) const {
        std::vector<ScopeItem> level;
        for (size_t i = 0; i < reach.known; ++i) {
            level.push_back(scope_[i]);
            level.back().out_of_reach = std::find(reach.visible.begin(), reach.visible.end(), i) == reach.visible.end();
        }
        for (const ScopeItem& item : outer_) {
            level.push_back(item);
            level.back().out_of_reach = true;
        }
        return level;
    }

    // Postgres's checks once a subquery and its left operand resolve: its width,
    // then whether = (or its operator) exists between the two.
    void CheckSubquery(const SubqueryExpr& sub, const SubqueryOutput& out) const {
        if (sub.kind == SubqueryExpr::Kind::EXISTS) return;
        if (sub.kind == SubqueryExpr::Kind::SCALAR) {
            if (out.columns != 1) throw DatabaseException(sqlstate::kSyntaxError, "subquery must return only one column");
            return;
        }
        if (out.columns > 1) throw DatabaseException(sqlstate::kSyntaxError, "subquery has too many columns");
        if (!out.typed || sub.lhs == nullptr) return;

        // The left operand: a scalar subquery's output, else typed as Postgres types it.
        // One holding a subquery elsewhere is checked when it's planned.
        std::string left_name;
        ValueKind left_kind = ValueKind::kText;
        const auto found = outputs_.find(sub.lhs.get());
        if (found != outputs_.end() && found->second.typed) {
            left_name = found->second.type_name;
            left_kind = KindOf(found->second.type);
        } else if (HoldsSubquery(sub.lhs.get())) {
            return;
        } else {
            bool reads_column = false;
            const ArgType left = TypeOf(*sub.lhs, reads_column);
            if (left == ArgType::UNKNOWN) return;
            left_name = TypeName(left);
            left_kind = KindOf(left);
        }
        if (left_kind == KindOf(out.type)) return;
        throw DatabaseException(sqlstate::kUndefinedFunction, "operator does not exist: " + left_name + " " + OperatorSign(sub.op) + " " + out.type_name);
    }

    const std::vector<ScopeItem>& scope_;
    const std::vector<ScopeItem>& outer_;
    const EnclosingLevels& enclosing_;
    const PlanSubquery& plan_subquery_;
    mutable std::unordered_map<const Expression*, SubqueryOutput> outputs_;  // each subquery's outputs, once it resolves
};

// Throws when item `added` has the range name of one in `existing`.
// A subquery with no alias has no name to clash.
void CheckNewName(const std::vector<ScopeItem>& scope, const std::vector<size_t>& existing, size_t added) {
    if (scope[added].unnamed) return;
    for (size_t i : existing) {
        if (!scope[i].unnamed && scope[i].range_name == scope[added].range_name) {
            throw DatabaseException(sqlstate::kDuplicateAlias, "table name \"" + scope[added].range_name + "\" specified more than once");
        }
    }
}

// The one column on a side with this name, or Postgres's error for that side.
size_t UsingColumn(const std::vector<NameColumn>& side, const std::string& name, const char* which) {
    std::optional<size_t> found;
    for (size_t i = 0; i < side.size(); ++i) {
        if (side[i].name != name) continue;
        if (found) throw DatabaseException(sqlstate::kAmbiguousColumn, "common column name \"" + name + "\" appears more than once in " + which + " table");
        found = i;
    }
    if (!found) throw DatabaseException(sqlstate::kUndefinedColumn, "column \"" + name + "\" specified in USING clause does not exist in " + which + " table");
    return *found;
}

// A resolved reference to one column.
std::unique_ptr<Expression> RefTo(const NameColumn& column) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = column.name;
    ref->column_id = column.id;
    return ref;
}

// Merges a USING or NATURAL join's columns as Postgres does: every name on both
// sides first, then each pair's types. The join's ON becomes the pairs' equalities.
// Returns what bare names reach after the join: merged, then the left's, then the right's.
std::vector<NameColumn> MergeUsing(JoinClause& join, const std::vector<NameColumn>& left, const std::vector<NameColumn>& right, std::vector<MergedColumn>& merged, uint32_t& next_id) {
    // NATURAL is USING over every left name the right has too, in the left's order.
    std::vector<std::string> names = join.using_columns;
    if (join.natural) {
        names.clear();
        for (const NameColumn& l : left) {
            if (std::any_of(right.begin(), right.end(), [&](const NameColumn& r) { return r.name == l.name; })) names.push_back(l.name);
        }
    }

    std::vector<std::pair<size_t, size_t>> pairs;
    for (size_t n = 0; n < names.size(); ++n) {
        const auto before = names.begin() + static_cast<std::ptrdiff_t>(n);
        if (std::find(names.begin(), before, names[n]) != before) {
            throw DatabaseException(sqlstate::kDuplicateColumn, "column name \"" + names[n] + "\" appears more than once in USING clause");
        }
        const size_t l = UsingColumn(left, names[n], "left");
        pairs.emplace_back(l, UsingColumn(right, names[n], "right"));
    }
    for (const auto& [l, r] : pairs) {
        if (KindOf(left[l].type) != KindOf(right[r].type)) {
            throw DatabaseException(sqlstate::kUndefinedFunction, "operator does not exist: " + TypeNameOf(left[l]) + " = " + TypeNameOf(right[r]));
        }
    }

    std::vector<NameColumn> out;
    std::unique_ptr<Expression> on;
    for (const auto& [l, r] : pairs) {
        // Inner and LEFT joins read the left's column, RIGHT the right's, FULL a new one.
        NameColumn column = join.join_type == JoinType::RIGHT ? right[r] : left[l];
        if (join.join_type == JoinType::FULL) {
            column.id = next_id++;
            const TypeId a = left[l].type;
            const TypeId b = right[r].type;
            column.type = a == TypeId::INVALID ? b : b == TypeId::INVALID ? a : CommonType(a, b);
            // Postgres's common type of a double and any other number is a double.
            const std::string left_name = TypeNameOf(left[l]);
            const std::string right_name = TypeNameOf(right[r]);
            const bool doubles = left_name == "double precision" || right_name == "double precision";
            if (left_name != right_name) column.type_name = doubles ? "double precision" : PostgresTypeName(column.type);
        }
        merged.push_back(MergedColumn{column.name, column.id, left[l].id, right[r].id, column.type, TypeNameOf(column)});

        auto equal = std::make_unique<BinaryOp>();
        equal->op = BinaryOp::Op::EQ;
        equal->left = RefTo(left[l]);
        equal->right = RefTo(right[r]);
        if (on) {
            auto both = std::make_unique<BinaryOp>();
            both->op = BinaryOp::Op::AND;
            both->left = std::move(on);
            both->right = std::move(equal);
            on = std::move(both);
        } else {
            on = std::move(equal);
        }
        out.push_back(std::move(column));
    }

    // Then each side's columns that weren't merged.
    const auto rest = [&](const std::vector<NameColumn>& side, bool is_left) {
        for (size_t i = 0; i < side.size(); ++i) {
            const bool used = std::any_of(pairs.begin(), pairs.end(), [&](const auto& p) { return (is_left ? p.first : p.second) == i; });
            if (!used) out.push_back(side[i]);
        }
    };
    rest(left, true);
    rest(right, false);
    join.on_condition = std::move(on);
    return out;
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
        case ExprType::SUBQUERY:
            // Aggregates inside its query belong to that query.
            (void)NameAggregates(static_cast<const SubqueryExpr*>(expr)->lhs.get(), seen, names);
            return "";
        case ExprType::WINDOW:
            // The call is no aggregate itself; the ones in its parts are.
            ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { (void)NameAggregates(part.get(), seen, names); });
            return "";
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
        case ExprType::SUBQUERY:
            // Aggregates inside its query belong to that query.
            return HasAggregate(static_cast<const SubqueryExpr*>(expr)->lhs.get(), distinct_only);
        case ExprType::WINDOW:
            // sum(x) OVER () groups nothing; sum(sum(x)) OVER () does, through its argument.
            return AnyWindowPart(static_cast<const WindowCall&>(*expr), [&](const Expression* part) { return HasAggregate(part, distinct_only); });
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

void ResolveNames(SelectStatement& stmt, const std::vector<ScopeItem>& scope) {
    if (scope.size() != stmt.from_clause.size() + stmt.joins.size()) {
        throw DatabaseException(sqlstate::kInternalError, "name resolution needs one scope item per FROM item");
    }
    // New ids go past every id the scope has.
    uint32_t next_id = 1;
    for (const ScopeItem& item : scope) {
        for (const Column& column : item.columns.GetColumns()) next_id = std::max(next_id, column.id + 1);
    }
    (void)ResolveNames(stmt, [&](size_t slot, const std::vector<ScopeItem>&) { return scope[slot]; }, next_id);
}

std::vector<ScopeItem> ResolveNames(SelectStatement& stmt, const MakeScopeItem& make, uint32_t& next_id, const std::vector<ScopeItem>& outer, const EnclosingLevels& enclosing, const PlanSubquery& plan_subquery) {
    const size_t commas = stmt.from_clause.size();
    std::vector<ScopeItem> scope;
    scope.reserve(commas + stmt.joins.size());
    const Resolver resolver(scope, outer, enclosing, plan_subquery);
    const auto add = [&](size_t slot) { scope.push_back(make(slot, scope)); };

    // Comma items, each made then checked against those before it.
    // The joins hang off the last one.
    std::vector<size_t> before;
    for (size_t i = 0; i + 1 < commas; ++i) {
        add(i);
        CheckNewName(scope, before, i);
        before.push_back(i);
    }

    // An ON sees its own join so far: the last comma item and tables joined.
    // Bare names see the join's columns, each merged one once (joined_columns).
    std::vector<NameColumn> joined_columns;
    if (commas > 0) {
        add(commas - 1);
        std::vector<size_t> joined = {commas - 1};
        joined_columns = ItemColumns(scope[commas - 1]);
        for (size_t j = 0; j < stmt.joins.size(); ++j) {
            const size_t right = commas + j;
            add(right);
            CheckNewName(scope, joined, right);
            joined.push_back(right);
            JoinClause& join = stmt.joins[j];
            std::vector<NameColumn> right_columns = ItemColumns(scope[right]);
            if (join.natural || !join.using_columns.empty()) {
                joined_columns = MergeUsing(join, joined_columns, right_columns, scope[right].merged, next_id);
                continue;
            }
            Reach on{joined, right + 1, std::move(joined_columns)};
            on.columns.insert(on.columns.end(), right_columns.begin(), right_columns.end());
            resolver.Expr(join.on_condition.get(), on, kAggregateInJoin);
            joined_columns = std::move(on.columns);
        }
        for (size_t i : joined) CheckNewName(scope, before, i);
    }

    Reach all;
    all.visible.resize(scope.size());
    std::iota(all.visible.begin(), all.visible.end(), size_t{0});
    all.known = scope.size();
    for (size_t i : before) {
        const std::vector<NameColumn> columns = ItemColumns(scope[i]);
        all.columns.insert(all.columns.end(), columns.begin(), columns.end());
    }
    all.columns.insert(all.columns.end(), joined_columns.begin(), joined_columns.end());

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
    // Over a set operation, once every item resolves, one naming no output is refused.
    if (stmt.order_by_outputs_only) {
        for (const auto& item : stmt.order_by) {
            if (!item.output) throw DatabaseException(sqlstate::kFeatureNotSupported, "invalid UNION/INTERSECT/EXCEPT ORDER BY clause");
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

    // The WINDOW clause's definitions come last.
    for (NamedWindow& window : stmt.windows) {
        ForEachWindowKey(window.def, [&](auto& key) { resolver.Expr(key.get(), all); });
    }
    return scope;
}

void ResolveValues(std::vector<std::vector<std::unique_ptr<Expression>>>& rows, const std::vector<ScopeItem>& outer, const EnclosingLevels& enclosing,
                   const PlanSubquery& plan_subquery) {
    const std::vector<ScopeItem> none;
    const Resolver resolver(none, outer, enclosing, plan_subquery);
    for (auto& row : rows) {
        for (auto& cell : row) resolver.Expr(cell.get(), Reach{}, kAggregateInValues);
        if (row.size() != rows.front().size()) throw DatabaseException(sqlstate::kSyntaxError, "VALUES lists must all be the same length");
    }
}

bool IsDistinctOnKey(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output) {
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (SameSortKey(expr, output, stmt.distinct_on[i].get(), stmt.distinct_on_output[i])) return true;
    }
    return false;
}

bool InOrderBy(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output) {
    return std::any_of(stmt.order_by.begin(), stmt.order_by.end(), [&](const OrderByItem& item) { return SameSortKey(item.expr.get(), item.output, expr, output); });
}

}  // namespace shilmandb
