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
#include <unordered_set>
#include <utility>
#include <vector>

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

// Where an expression stands: Postgres's text for an aggregate there and for a window
// call, null where one may stand.
struct Place {
    const char* no_aggregate{nullptr};
    const char* no_window{nullptr};
};

constexpr Place kInWhere{"aggregate functions are not allowed in WHERE", "window functions are not allowed in WHERE"};
constexpr Place kInGroupBy{"aggregate functions are not allowed in GROUP BY", "window functions are not allowed in GROUP BY"};
constexpr Place kInHaving{nullptr, "window functions are not allowed in HAVING"};
constexpr Place kInJoin{"aggregate functions are not allowed in JOIN conditions", "window functions are not allowed in JOIN conditions"};
constexpr Place kInLimit{"aggregate functions are not allowed in LIMIT", "window functions are not allowed in LIMIT"};
constexpr Place kInOffset{"aggregate functions are not allowed in OFFSET", "window functions are not allowed in OFFSET"};
constexpr Place kInValues{"aggregate functions are not allowed in VALUES", "window functions are not allowed in VALUES"};
constexpr Place kInWindow{nullptr, "window functions are not allowed in window definitions"};

// Refusals for what a subquery's names may not do yet.
constexpr const char* kTwoLevelsOut = "a reference two or more query levels out isn't supported yet";
constexpr const char* kOuterAggregate = "an aggregate of outer columns inside a subquery isn't supported yet";

// A LIMIT or OFFSET argument's type, a window call's, or a subquery's left operand's,
// as Postgres sees it: UNKNOWN for a NULL or string literal, which takes the type its
// place needs; TEXT for a CASE of only those.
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

// The type with this name, text for one that isn't here.
ArgType ArgTypeNamed(const std::string& name) {
    for (const ArgType type : {ArgType::INTEGER, ArgType::BIGINT, ArgType::NUMERIC, ArgType::DOUBLE, ArgType::BOOLEAN, ArgType::VARCHAR, ArgType::DATE, ArgType::TIMESTAMP}) {
        if (name == TypeName(type)) return type;
    }
    return ArgType::TEXT;
}

// The type the executor holds such a value in.
TypeId HeldType(ArgType type) {
    switch (type) {
        case ArgType::INTEGER:
        case ArgType::BOOLEAN: return TypeId::INTEGER;
        case ArgType::BIGINT: return TypeId::BIGINT;
        case ArgType::NUMERIC:
        case ArgType::DOUBLE: return TypeId::DECIMAL;
        case ArgType::DATE: return TypeId::DATE;
        default: return TypeId::VARCHAR;
    }
}

// True for a number, or a NULL or string literal: what a count can be.
bool IsNumberLike(ArgType type) {
    return type <= ArgType::DOUBLE;
}

// The type two values share as Postgres picks it: the wider number, or their one kind;
// none when they have none. An untyped one takes the other's.
std::optional<ArgType> CommonArgType(ArgType a, ArgType b) {
    const auto text = [](ArgType t) { return t == ArgType::VARCHAR || t == ArgType::TEXT; };
    if (IsNumberLike(a) && IsNumberLike(b)) return std::max(a, b);
    if (a == ArgType::UNKNOWN) return b;
    if (b == ArgType::UNKNOWN || a == b || (text(a) && text(b))) return a;
    return std::nullopt;
}

// How + - * and / are written.
const char* ArithmeticSign(BinaryOp::Op op) {
    return op == BinaryOp::Op::ADD ? "+" : op == BinaryOp::Op::SUB ? "-" : op == BinaryOp::Op::MUL ? "*" : "/";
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
    throw DatabaseException(sqlstate::kUndefinedFunction, std::string("operator does not exist: ") + TypeName(l) + " " + ArithmeticSign(op) + " " + TypeName(r));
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

// A window call's type over arguments of these.
ArgType WindowArgType(const WindowCall& call, const std::vector<ArgType>& args) {
    ArgType type = ArgType::UNKNOWN;
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK: return ArgType::BIGINT;
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: return ArgType::DOUBLE;
        case WindowFunc::NTILE: return ArgType::INTEGER;
        case WindowFunc::AGGREGATE:
            type = AggregateArgType(call.aggregate, args.empty() ? ArgType::UNKNOWN : args.front());
            if (type == ArgType::VARCHAR) type = ArgType::TEXT;  // only min and max of text, which have no varchar form
            break;
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE:
            type = WindowValueType(args, ArgType::UNKNOWN, [](ArgType value, ArgType otherwise) { return CommonArgType(value, otherwise).value_or(value); });
            break;
    }
    return type == ArgType::UNKNOWN ? ArgType::TEXT : type;
}

// The aggregate function's name, in lower case, which starts its output's.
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

// The name a window call's function is written with, in lower case.
std::string FunctionName(const WindowCall& call) {
    return call.func == WindowFunc::AGGREGATE ? AggregatePrefix(call.aggregate) : WindowFuncName(call.func);
}

// True when there's such a function over arguments of these types. A count is left for later.
bool TakesArguments(const WindowCall& call, const std::vector<ArgType>& args) {
    const size_t n = args.size();
    const auto integer = [&](size_t i) { return args[i] == ArgType::INTEGER || args[i] == ArgType::UNKNOWN; };
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: return n == 0;
        case WindowFunc::NTILE: return n == 1 && integer(0);
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE: return n == 1;
        case WindowFunc::NTH_VALUE: return n == 2 && integer(1);
        case WindowFunc::LAG:
        case WindowFunc::LEAD: return n == 1 || (n == 2 && integer(1)) || (n == 3 && integer(1) && CommonArgType(args[0], args[2]));
        case WindowFunc::AGGREGATE: break;
    }
    switch (call.aggregate) {
        case Aggregate::Func::COUNT: return n <= 1;
        case Aggregate::Func::SUM:
        case Aggregate::Func::AVG: return n == 1 && IsNumberLike(args[0]) && args[0] != ArgType::UNKNOWN;
        case Aggregate::Func::MIN:
        case Aggregate::Func::MAX: return n == 1 && args[0] != ArgType::BOOLEAN;
        case Aggregate::Func::SUM_COUNTS: break;
    }
    return false;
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

// The window with this name, or null.
const NamedWindow* FindWindow(const std::vector<NamedWindow>& windows, const std::string& name) {
    const auto found = std::find_if(windows.begin(), windows.end(), [&](const NamedWindow& w) { return w.name == name; });
    return found == windows.end() ? nullptr : &*found;
}

class Resolver {
public:
    // outer: items a FROM item can name but never reach. enclosing: the levels around
    // a subquery, innermost first. plan_subquery resolves a subquery's own query.
    // windows: the level's WINDOW clause.
    Resolver(const std::vector<ScopeItem>& scope, const std::vector<ScopeItem>& outer, const EnclosingLevels& enclosing, const PlanSubquery& plan_subquery, const std::vector<NamedWindow>& windows) : scope_(scope), outer_(outer), enclosing_(enclosing), plan_subquery_(plan_subquery), windows_(windows) {}

    // Resolves every name in expr, refusing what may not stand in its place. A window
    // call's keys wait for FinishWindows().
    void Expr(Expression* expr, const Reach& reach, const Place& place = {}) const {
        if (expr == nullptr) return;
        switch (expr->type) {
            case ExprType::COLUMN_REF:
                ResolveColumn(*static_cast<ColumnRef*>(expr), reach);
                return;
            case ExprType::BINARY_OP: {
                auto* bin = static_cast<BinaryOp*>(expr);
                Expr(bin->left.get(), reach, place);
                Expr(bin->right.get(), reach, place);
                return;
            }
            case ExprType::UNARY_OP:
                Expr(static_cast<UnaryOp*>(expr)->operand.get(), reach, place);
                return;
            case ExprType::IS_NULL:
                Expr(static_cast<NullTest*>(expr)->operand.get(), reach, place);
                return;
            case ExprType::AGGREGATE: {
                // The whole argument first, as Postgres does: a bad name in it is reported first.
                auto* agg = static_cast<Aggregate*>(expr);
                Expr(agg->arg.get(), reach, place);
                if (HoldsWindow(agg->arg.get())) throw DatabaseException(sqlstate::kGroupingError, "aggregate function calls cannot contain window function calls");
                if (HasAggregate(agg->arg.get())) throw DatabaseException(sqlstate::kGroupingError, "aggregate function calls cannot be nested");
                // Reading only enclosing columns, it belongs to an enclosing query.
                if (ReadsOnlyOuterColumns(agg->arg.get())) throw DatabaseException(sqlstate::kFeatureNotSupported, kOuterAggregate);
                if (place.no_aggregate != nullptr) throw DatabaseException(sqlstate::kGroupingError, place.no_aggregate);
                return;
            }
            case ExprType::CASE: {
                auto* c = static_cast<CaseExpression*>(expr);
                for (auto& [cond, result] : c->when_clauses) {
                    Expr(cond.get(), reach, place);
                    Expr(result.get(), reach, place);
                }
                Expr(c->else_clause.get(), reach, place);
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
                Expr(sub->lhs.get(), reach, place);
                if (!out) return;
                CheckSubquery(*sub, *out);
                outputs_[sub] = *out;
                return;
            }
            case ExprType::WINDOW:
                Window(static_cast<WindowCall&>(*expr), reach, place);
                return;
            case ExprType::LITERAL:
                return;
        }
    }

    // Completes each window and resolves its keys, the WINDOW clause's first, once the other
    // clauses resolve, as Postgres does. Returns the clause's definitions no call uses.
    [[nodiscard]] std::vector<NamedWindow> FinishWindows(const Reach& reach) const {
        // The windows some call names or copies, straight or through another.
        const auto base_of = [&](const WindowDef& def) { return def.base ? FindWindow(windows_, *def.base) : nullptr; };
        std::unordered_set<std::string> used;
        for (const PendingCall& p : calls_) {
            const NamedWindow* window = p.named != nullptr ? p.named : base_of(p.call->def);
            while (window != nullptr && used.insert(window->name).second) window = base_of(window->def);
        }

        // The definitions so far, completed but with no name resolved: each use resolves
        // its own copy, since the planner knows a subquery by its address.
        std::vector<NamedWindow> written;
        std::vector<NamedWindow> unused;
        for (const NamedWindow& window : windows_) {
            if (FindWindow(written, window.name) != nullptr) throw DatabaseException(sqlstate::kWindowingError, "window \"" + window.name + "\" is already defined");
            bool called = false;
            for (const PendingCall& p : calls_) {
                if (p.named != &window) continue;
                Define(p.call->def, written, reach);
                called = true;
            }
            if (!called) {
                NamedWindow own{window.name, window.def.Clone()};
                Define(own.def, written, reach);
                (used.count(window.name) == 0 ? unused : checked_).push_back(std::move(own));
            }

            written.push_back(NamedWindow{window.name, window.def.Clone()});
            WindowDef& def = written.back().def;
            if (def.base) Inherit(def, FindWindow(written, *def.base)->def.Clone());
        }
        for (const PendingCall& p : calls_) {
            if (p.named == nullptr) Define(p.call->def, written, reach);
        }
        return unused;
    }

    // Resolves a LIMIT or OFFSET argument, then checks it as Postgres does:
    // first that it can be a bigint (42804), then that it reads no column (42P10).
    void RowCount(Expression* expr, const Reach& reach, const std::string& clause, const Place& place) const {
        if (expr == nullptr) return;
        Expr(expr, reach, place);
        Typing typing;
        const ArgType type = TypeOf(*expr, typing);
        if (!IsNumberLike(type)) throw DatabaseException(sqlstate::kDatatypeMismatch, "argument of " + clause + " must be type bigint, not type " + TypeName(type));
        if (typing.reads_column) throw DatabaseException(sqlstate::kInvalidColumnReference, "argument of " + clause + " must not contain variables");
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
    // A window call whose keys aren't resolved yet, and the WINDOW clause's entry OVER w named.
    struct PendingCall {
        WindowCall* call;
        const NamedWindow* named;
    };

    // Resolves a window call but for its keys. The checks come in Postgres's order, which
    // decides the error a call with two mistakes gets.
    void Window(WindowCall& call, const Reach& reach, const Place& place) const {
        for (auto& arg : call.args) Expr(arg.get(), reach, place);
        CheckArguments(call);
        if (call.distinct) throw DatabaseException(sqlstate::kFeatureNotSupported, "DISTINCT is not implemented for window functions");
        if (call.func == WindowFunc::AGGREGATE && call.args.empty() && !call.star) {
            throw DatabaseException(sqlstate::kWrongObjectType, FunctionName(call) + "(*) must be used to call a parameterless aggregate function");
        }
        if (std::any_of(call.args.begin(), call.args.end(), [](const auto& arg) { return HoldsWindow(arg.get()); })) {
            throw DatabaseException(sqlstate::kWindowingError, "window function calls cannot be nested");
        }
        if (place.no_window != nullptr) throw DatabaseException(sqlstate::kWindowingError, place.no_window);

        const NamedWindow* named = nullptr;
        if (call.window) {
            named = FindWindow(windows_, *call.window);
            if (named == nullptr) throw DatabaseException(sqlstate::kUndefinedObject, "window \"" + *call.window + "\" does not exist");
            // OVER w is w's definition as written, so it equals a call that writes the same out.
            call.def = named->def.Clone();
            call.window.reset();
        }
        calls_.push_back(PendingCall{&call, named});
    }

    // Refuses arguments no such function takes, then a call with no OVER. Then reads each
    // untyped string as the type the function takes there.
    void CheckArguments(WindowCall& call) const {
        Typing typing;
        typing.widest = true;
        std::vector<ArgType> types;
        for (const auto& arg : call.args) types.push_back(TypeOf(*arg, typing));
        const std::string name = FunctionName(call);
        if (!TakesArguments(call, types)) {
            switch (call.func) {
                case WindowFunc::RANK:
                case WindowFunc::DENSE_RANK:
                case WindowFunc::PERCENT_RANK:
                case WindowFunc::CUME_DIST:
                    // With arguments these are Postgres's other functions of the same name.
                    throw DatabaseException(sqlstate::kWrongObjectType, "WITHIN GROUP is required for ordered-set aggregate " + name);
                default:
                    break;
            }
            // An untyped argument fits several sums and averages, and Postgres picks none.
            if (call.func == WindowFunc::AGGREGATE && types.size() == 1 && types[0] == ArgType::UNKNOWN) {
                throw DatabaseException(sqlstate::kAmbiguousFunction, "function " + name + "(unknown) is not unique");
            }
            std::string list;
            for (size_t i = 0; i < types.size(); ++i) list += (i > 0 ? ", " : "") + NameOfType(*call.args[i], types[i]);
            throw DatabaseException(sqlstate::kUndefinedFunction, "function " + name + "(" + list + ") does not exist");
        }
        if (!call.has_over) throw DatabaseException(sqlstate::kWrongObjectType, "window function " + name + " requires an OVER clause");

        // An aggregate reads an untyped string as text. ntile takes a count; a value
        // function a value, then a count, then a default of the value's type.
        if (call.func == WindowFunc::AGGREGATE || types.empty()) return;
        const bool ntile = call.func == WindowFunc::NTILE;
        if (!ntile && types.size() < 3 && types[0] == ArgType::UNKNOWN) {
            throw DatabaseException(sqlstate::kDatatypeMismatch, "could not determine polymorphic type because input has type unknown");
        }
        for (size_t i = 0; i < types.size(); ++i) {
            if (types[i] != ArgType::UNKNOWN) continue;
            const ArgType wanted = ntile || i == 1 ? ArgType::INTEGER : WindowArgType(call, types);
            ReadUnknownLiteral(*call.args[i], HeldType(wanted), TypeName(wanted));
        }
    }

    // Resolves def's keys and completes it from the window it copies, one of earlier,
    // checking in Postgres's order.
    void Define(WindowDef& def, const std::vector<NamedWindow>& earlier, const Reach& reach) const {
        const NamedWindow* base = def.base ? FindWindow(earlier, *def.base) : nullptr;
        if (def.base && base == nullptr) throw DatabaseException(sqlstate::kUndefinedObject, "window \"" + *def.base + "\" does not exist");
        const auto resolve_keys = [&](WindowDef& d) {
            for (OrderByItem& item : d.order_by) Expr(item.expr.get(), reach, kInWindow);
            for (auto& key : d.partition_by) Expr(key.get(), reach, kInWindow);
        };
        resolve_keys(def);

        if (base != nullptr) {
            const std::string window = "window \"" + base->name + "\"";
            if (!def.partition_by.empty()) throw DatabaseException(sqlstate::kWindowingError, "cannot override PARTITION BY clause of " + window);
            if (!def.order_by.empty() && !base->def.order_by.empty()) throw DatabaseException(sqlstate::kWindowingError, "cannot override ORDER BY clause of " + window);
            if (base->def.frame.written) throw DatabaseException(sqlstate::kWindowingError, "cannot copy " + window + " because it has a frame clause");
            WindowDef copy = base->def.Clone();
            resolve_keys(copy);
            Inherit(def, std::move(copy));
        }
        Expr(def.frame.start.offset.get(), reach, kInWindow);
        Expr(def.frame.end.offset.get(), reach, kInWindow);
    }

    // Gives def the keys of the window it copies, which it may only add an ORDER BY to.
    static void Inherit(WindowDef& def, WindowDef base) {
        def.partition_by = std::move(base.partition_by);
        if (def.order_by.empty()) def.order_by = std::move(base.order_by);
        def.base.reset();
    }

    // How TypeOf reads an expression, and what it met there.
    struct Typing {
        // On, numbers of two kinds in a CASE or a merged column are the wider, and an operator
        // or an aggregate no type picks is refused, as in Postgres. Off, the older rule stays:
        // the first's type, and an untyped value passes.
        bool widest{false};
        bool reads_column{false};  // set once it meets a column of this level
    };

    // A resolved expression's type, as a row count's check reads it; notes any column.
    // An operator no type pair has is Postgres's 42883.
    [[nodiscard]] ArgType TypeOf(const Expression& expr, Typing& typing) const {
        switch (expr.type) {
            case ExprType::COLUMN_REF: {
                // An enclosing query's column is a value here, never a variable.
                const auto& col = static_cast<const ColumnRef&>(expr);
                typing.reads_column = typing.reads_column || col.outer_level == 0;
                return ColumnArgType(col.column_id, typing.widest);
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
                const ArgType l = TypeOf(*bin.left, typing);
                const ArgType r = TypeOf(*bin.right, typing);
                const bool arithmetic = bin.op == BinaryOp::Op::ADD || bin.op == BinaryOp::Op::SUB || bin.op == BinaryOp::Op::MUL || bin.op == BinaryOp::Op::DIV;
                if (!arithmetic) return ArgType::BOOLEAN;
                if (typing.widest && l == ArgType::UNKNOWN && r == ArgType::UNKNOWN) {
                    throw DatabaseException(sqlstate::kAmbiguousFunction, std::string("operator is not unique: unknown ") + ArithmeticSign(bin.op) + " unknown");
                }
                return ArithmeticType(bin.op, l, r);
            }
            case ExprType::UNARY_OP: {
                const auto& un = static_cast<const UnaryOp&>(expr);
                const ArgType operand = TypeOf(*un.operand, typing);
                if (un.op == UnaryOp::Op::NOT) return ArgType::BOOLEAN;
                if (typing.widest && operand == ArgType::UNKNOWN) throw DatabaseException(sqlstate::kAmbiguousFunction, "operator is not unique: - unknown");
                if (!IsNumberLike(operand)) throw DatabaseException(sqlstate::kUndefinedFunction, std::string("operator does not exist: - ") + TypeName(operand));
                // A minus over a written integer folds into it, as Postgres's grammar does,
                // so -2147483648 is an integer and -9223372036854775808 a bigint.
                const auto* lit = dynamic_cast<const Literal*>(un.operand.get());
                const bool int32 = lit != nullptr && lit->value.type_ == TypeId::BIGINT && -lit->value.bigint_ >= std::numeric_limits<int32_t>::min();
                if (int32) return ArgType::INTEGER;
                return lit != nullptr && lit->text == "9223372036854775808" ? ArgType::BIGINT : operand;
            }
            case ExprType::IS_NULL:
                (void)TypeOf(*static_cast<const NullTest&>(expr).operand, typing);
                return ArgType::BOOLEAN;
            case ExprType::CASE: {
                // The first result with a type types the CASE, or the widest number; with none it's text.
                const auto& c = static_cast<const CaseExpression&>(expr);
                ArgType type = ArgType::UNKNOWN;
                const auto take = [&](const Expression& result) {
                    const ArgType t = TypeOf(result, typing);
                    if (type == ArgType::UNKNOWN) type = t;
                    if (typing.widest) type = CommonArgType(type, t).value_or(type);
                };
                for (const auto& [cond, result] : c.when_clauses) {
                    (void)TypeOf(*cond, typing);
                    take(*result);
                }
                if (c.else_clause) take(*c.else_clause);
                return type == ArgType::UNKNOWN ? ArgType::TEXT : type;
            }
            case ExprType::AGGREGATE: {
                const auto& agg = static_cast<const Aggregate&>(expr);
                if (agg.func == Aggregate::Func::COUNT || agg.func == Aggregate::Func::SUM_COUNTS || agg.arg == nullptr) return ArgType::BIGINT;
                const ArgType arg = TypeOf(*agg.arg, typing);
                if (typing.widest && arg == ArgType::UNKNOWN) {
                    // min and max read it as text; several sums and averages fit.
                    if (agg.func == Aggregate::Func::MIN || agg.func == Aggregate::Func::MAX) return ArgType::TEXT;
                    throw DatabaseException(sqlstate::kAmbiguousFunction, "function " + AggregatePrefix(agg.func) + "(unknown) is not unique");
                }
                return AggregateArgType(agg.func, arg);
            }
            case ExprType::WINDOW: {
                // Its keys don't type it, and may not be resolved yet.
                const auto& call = static_cast<const WindowCall&>(expr);
                std::vector<ArgType> args;
                for (const auto& arg : call.args) args.push_back(TypeOf(*arg, typing));
                return WindowArgType(call, args);
            }
            case ExprType::SUBQUERY: {
                // A scalar one is its query's output; the others are tests.
                if (static_cast<const SubqueryExpr&>(expr).kind != SubqueryExpr::Kind::SCALAR) return ArgType::BOOLEAN;
                const auto found = outputs_.find(&expr);
                if (found != outputs_.end()) return ArgTypeNamed(found->second.type_name);
                break;
            }
            case ExprType::STAR:
                break;  // refused before it's typed
        }
        return ArgType::INTEGER;
    }

    // Postgres's name for an argument's type. A FROM query's column goes by its source's:
    // its own type here doesn't tell numeric from double, or varchar from text.
    [[nodiscard]] std::string NameOfType(const Expression& arg, ArgType type) const {
        if (arg.type != ExprType::COLUMN_REF || (type != ArgType::DOUBLE && type != ArgType::TEXT)) return TypeName(type);
        for (const ScopeItem* item : ReachableItems()) {
            const auto& columns = item->columns.GetColumns();
            for (size_t c = 0; c < columns.size() && c < item->type_names.size(); ++c) {
                if (columns[c].id == static_cast<const ColumnRef&>(arg).column_id) return item->type_names[c];
            }
        }
        return TypeName(type);
    }

    // Every item of this level and the ones around it.
    [[nodiscard]] std::vector<const ScopeItem*> ReachableItems() const {
        std::vector<const ScopeItem*> items;
        for (const ScopeItem& item : scope_) items.push_back(&item);
        for (const auto* level : enclosing_) {
            for (const ScopeItem& item : *level) items.push_back(&item);
        }
        return items;
    }

    // The type Postgres would give the scope column with this plan id. A FULL join's merged
    // column has the left's, or when widest the wider of the two.
    [[nodiscard]] ArgType ColumnArgType(uint32_t id, bool widest) const {
        const std::vector<const ScopeItem*> items = ReachableItems();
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
        for (const ScopeItem* item : items) {
            for (const MergedColumn& merged : item->merged) {
                if (merged.id != id || merged.left_id == id) continue;
                const ArgType left = ColumnArgType(merged.left_id, widest);
                return widest ? CommonArgType(left, ColumnArgType(merged.right_id, widest)).value_or(left) : left;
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
        // One holding a subquery elsewhere is checked when it's planned, unless a window does.
        std::string left_name;
        ValueKind left_kind = ValueKind::kText;
        const bool window = HoldsWindow(sub.lhs.get());
        const auto found = sub.lhs->type == ExprType::SUBQUERY ? outputs_.find(sub.lhs.get()) : outputs_.end();
        if (found != outputs_.end() && found->second.typed) {
            left_name = found->second.type_name;
            left_kind = KindOf(found->second.type);
        } else if (HoldsSubquery(sub.lhs.get()) && !window) {
            return;
        } else {
            Typing typing;
            typing.widest = window;
            const ArgType left = TypeOf(*sub.lhs, typing);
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
    const std::vector<NamedWindow>& windows_;
    // Each subquery's outputs, once it resolves, by its address: none may be freed before this is.
    mutable std::unordered_map<const Expression*, SubqueryOutput> outputs_;
    mutable std::vector<NamedWindow> checked_;  // definitions only other ones use, kept for their subqueries' sake
    mutable std::vector<PendingCall> calls_;    // in the order they're read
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

// True for a window function's call, whose output Postgres names as I do: by the function.
bool IsWindowFunction(const Expression* expr) {
    return expr != nullptr && expr->type == ExprType::WINDOW && static_cast<const WindowCall*>(expr)->func != WindowFunc::AGGREGATE;
}

// The output whose visible name a bare ORDER BY or DISTINCT ON name is.
// Aliases, column names and window functions' come first, two that differ being ambiguous;
// else the first derived name, unless an input column has it (Postgres never names an output so).
std::optional<size_t> OutputNamed(const Expression* expr, const std::vector<SelectItem>& select_list, const std::vector<std::string>& names, const std::function<bool(const std::string&)>& is_input, const std::string& clause) {
    if (expr == nullptr || expr->type != ExprType::COLUMN_REF) return std::nullopt;
    const auto& col = static_cast<const ColumnRef&>(*expr);
    if (col.table_name) return std::nullopt;

    std::optional<size_t> named;
    std::optional<size_t> derived;
    for (size_t i = 0; i < select_list.size(); ++i) {
        if (names[i] != col.column_name) continue;
        const SelectItem& out = select_list[i];
        const bool postgres_name = out.alias.has_value() || (out.expr != nullptr && out.expr->type == ExprType::COLUMN_REF) || IsWindowFunction(out.expr.get());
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
    for (auto it = stmt.order_by.begin(); it != stmt.order_by.end(); ++it) {
        // An item that comes again says nothing new, whatever its direction.
        const auto same = [&](const OrderByItem& earlier) { return SameSortKey(earlier.expr.get(), earlier.output, it->expr.get(), it->output); };
        if (!IsDistinctOnKey(stmt, it->expr.get(), it->output)) {
            skipped = true;
        } else if (skipped && std::none_of(stmt.order_by.begin(), it, same)) {
            mismatch();
        }
    }
    if (!skipped) return;
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (!InOrderBy(stmt, stmt.distinct_on[i].get(), stmt.distinct_on_output[i])) mismatch();
    }
}

// A bare GROUP BY name no input column has names the output with that alias, or of that
// window function, which is then refused. Two such outputs that differ are ambiguous.
std::optional<size_t> GroupByAlias(const Expression& expr, const std::vector<SelectItem>& select_list, const std::function<bool(const std::string&)>& is_input) {
    if (expr.type != ExprType::COLUMN_REF) return std::nullopt;
    const auto& col = static_cast<const ColumnRef&>(expr);
    if (col.table_name || is_input(col.column_name)) return std::nullopt;

    std::optional<size_t> found;
    for (size_t i = 0; i < select_list.size(); ++i) {
        const Expression* out = select_list[i].expr.get();
        const std::string name = select_list[i].alias ? *select_list[i].alias : IsWindowFunction(out) ? DeriveColumnName(out) : "";
        if (name != col.column_name) continue;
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

// Aggregates and the names given them, in the order they're met.
struct AggregateNames {
    std::vector<const Expression*> calls;
    std::vector<std::string> names;

    // The name of call, an aggregate of arg: an equal earlier one takes the same, and
    // one over more than a column is numbered.
    std::string NameOf(const Expression& call, const Expression* arg) {
        for (size_t i = 0; i < calls.size(); ++i) {
            if (ExpressionEquals(calls[i], &call)) return names[i];
        }
        std::string name = DeriveColumnName(&call);
        if (arg != nullptr && arg->type != ExprType::COLUMN_REF) name += "_" + std::to_string(calls.size());
        calls.push_back(&call);
        names.push_back(name);
        return name;
    }
};

// Names expr's aggregates in the planner's extraction order, and those over a window apart,
// so no plain one's number moves. Returns the name when expr is itself an aggregate.
std::string NameAggregates(const Expression* expr, AggregateNames& plain, AggregateNames& windowed) {
    if (expr == nullptr) return "";
    switch (expr->type) {
        case ExprType::AGGREGATE:
            return plain.NameOf(*expr, static_cast<const Aggregate*>(expr)->arg.get());
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            (void)NameAggregates(bin->left.get(), plain, windowed);
            (void)NameAggregates(bin->right.get(), plain, windowed);
            return "";
        }
        case ExprType::UNARY_OP:
            (void)NameAggregates(static_cast<const UnaryOp*>(expr)->operand.get(), plain, windowed);
            return "";
        case ExprType::IS_NULL:
            (void)NameAggregates(static_cast<const NullTest*>(expr)->operand.get(), plain, windowed);
            return "";
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                (void)NameAggregates(cond.get(), plain, windowed);
                (void)NameAggregates(result.get(), plain, windowed);
            }
            (void)NameAggregates(ce->else_clause.get(), plain, windowed);
            return "";
        }
        case ExprType::SUBQUERY:
            // Aggregates inside its query belong to that query.
            (void)NameAggregates(static_cast<const SubqueryExpr*>(expr)->lhs.get(), plain, windowed);
            return "";
        case ExprType::WINDOW: {
            // The ones in its parts are plain aggregates, on the groups below it.
            const auto& call = static_cast<const WindowCall&>(*expr);
            ForEachWindowPart(call, [&](const auto& part) { (void)NameAggregates(part.get(), plain, windowed); });
            return call.func == WindowFunc::AGGREGATE ? windowed.NameOf(call, call.args.empty() ? nullptr : call.args.front().get()) : "";
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return "";
    }
    return "";
}

}  // namespace

bool HasAggregate(const Expression* expr, bool distinct_only, bool window_keys) {
    if (expr == nullptr) return false;
    switch (expr->type) {
        case ExprType::AGGREGATE:
            return !distinct_only || static_cast<const Aggregate*>(expr)->distinct;
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return HasAggregate(bin->left.get(), distinct_only, window_keys) || HasAggregate(bin->right.get(), distinct_only, window_keys);
        }
        case ExprType::UNARY_OP:
            return HasAggregate(static_cast<const UnaryOp*>(expr)->operand.get(), distinct_only, window_keys);
        case ExprType::IS_NULL:
            return HasAggregate(static_cast<const NullTest*>(expr)->operand.get(), distinct_only, window_keys);
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (HasAggregate(cond.get(), distinct_only, window_keys) || HasAggregate(result.get(), distinct_only, window_keys)) return true;
            }
            return HasAggregate(ce->else_clause.get(), distinct_only, window_keys);
        }
        case ExprType::SUBQUERY:
            // Aggregates inside its query belong to that query.
            return HasAggregate(static_cast<const SubqueryExpr*>(expr)->lhs.get(), distinct_only, window_keys);
        case ExprType::WINDOW: {
            // sum(x) OVER () groups nothing; sum(sum(x)) OVER () does, through its argument.
            const auto& call = static_cast<const WindowCall&>(*expr);
            const auto holds = [&](const Expression* part) { return HasAggregate(part, distinct_only, window_keys); };
            return window_keys ? AnyWindowPart(call, holds) : std::any_of(call.args.begin(), call.args.end(), [&](const auto& arg) { return holds(arg.get()); });
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return false;
    }
    return false;
}

bool IsGrouped(const SelectStatement& stmt) {
    return !stmt.group_by.empty() || stmt.having != nullptr || stmt.window_groups ||
           std::any_of(stmt.select_list.begin(), stmt.select_list.end(), [](const SelectItem& item) { return HasAggregate(item.expr.get()); }) ||
           std::any_of(stmt.order_by.begin(), stmt.order_by.end(), [](const OrderByItem& item) { return HasAggregate(item.expr.get()); }) ||
           std::any_of(stmt.distinct_on.begin(), stmt.distinct_on.end(), [](const auto& key) { return HasAggregate(key.get()); });
}

bool ExpressionEquals(const Expression* a, const Expression* b) {
    if (a == nullptr || b == nullptr) return a == b;
    return SameExpression(*a, *b);
}


std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list) {
    AggregateNames plain;
    AggregateNames windowed;
    std::vector<std::string> out;
    out.reserve(select_list.size());
    
    for (const SelectItem& item : select_list) {
        const std::string own = NameAggregates(item.expr.get(), plain, windowed);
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
    const auto aggregate = [](Aggregate::Func func, const Expression* arg) {
        const std::string prefix = AggregatePrefix(func);
        if (arg == nullptr) return prefix + "_star";
        if (arg->type == ExprType::COLUMN_REF) return prefix + "_" + static_cast<const ColumnRef*>(arg)->column_name;
        return prefix + "_expr";
    };
    if (expr->type == ExprType::AGGREGATE) {
        const auto* agg = static_cast<const Aggregate*>(expr);
        return aggregate(agg->func, agg->arg.get());
    }
    if (expr->type == ExprType::WINDOW) {
        const auto* call = static_cast<const WindowCall*>(expr);
        if (call->func != WindowFunc::AGGREGATE) return WindowFuncName(call->func);
        return aggregate(call->aggregate, call->args.empty() ? nullptr : call->args.front().get());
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
    const Resolver resolver(scope, outer, enclosing, plan_subquery, stmt.windows);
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
            resolver.Expr(join.on_condition.get(), on, kInJoin);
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
    resolver.Expr(stmt.where_clause.get(), all, kInWhere);
    resolver.Expr(stmt.having.get(), all, kInHaving);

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
            resolver.Expr(&expr, all, kInGroupBy);
            continue;
        }
        // An aggregate in a window's keys is the window's, not the output's, to Postgres.
        const Expression* named = stmt.select_list[*output].expr.get();
        if (HasAggregate(named, false, false)) throw DatabaseException(sqlstate::kGroupingError, kInGroupBy.no_aggregate);
        if (HoldsWindow(named)) throw DatabaseException(sqlstate::kWindowingError, kInGroupBy.no_window);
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
    resolver.RowCount(stmt.offset.get(), all, "OFFSET", kInOffset);
    resolver.RowCount(stmt.limit.get(), all, "LIMIT", kInLimit);

    // Every window's keys come last. One no call uses still groups the query by an aggregate in it.
    // Completed, two calls may be one and names count differently, so outputs keep the names
    // ORDER BY matched.
    stmt.windows = resolver.FinishWindows(all);
    if (std::any_of(stmt.select_list.begin(), stmt.select_list.end(), [](const SelectItem& item) { return HoldsWindow(item.expr.get()); })) {
        for (size_t i = 0; i < names.size(); ++i) {
            if (!stmt.select_list[i].alias) stmt.select_list[i].alias = names[i];
        }
    }
    for (const NamedWindow& window : stmt.windows) {
        ForEachWindowKey(window.def, [&](const auto& key) { stmt.window_groups = stmt.window_groups || HasAggregate(key.get()); });
    }
    return scope;
}

void ResolveValues(std::vector<std::vector<std::unique_ptr<Expression>>>& rows, const std::vector<ScopeItem>& outer, const EnclosingLevels& enclosing,
                   const PlanSubquery& plan_subquery) {
    const std::vector<ScopeItem> none;
    const std::vector<NamedWindow> no_windows;
    const Resolver resolver(none, outer, enclosing, plan_subquery, no_windows);
    for (auto& row : rows) {
        for (auto& cell : row) resolver.Expr(cell.get(), Reach{}, kInValues);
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
