#include "planner/constant_folder.hpp"
#include "common/exception.hpp"
#include "common/int128.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace shilmandb {

namespace {

using I128 = __int128;
constexpr int kMaxDigits = 38;  // the executor's exact decimals hold this many digits

struct Folded {
    TypeId type{TypeId::INVALID};  // INVALID is NULL
    I128 num{0};                   // the integer, the decimal's digits or the date's day
    int scale{0};                  // DECIMAL only
    std::string text;              // VARCHAR only
};

using Maybe = std::optional<Folded>;  // empty when it can't fold

enum class Truth { kTrue, kFalse, kNull, kNotBool };

// True for NULL.
bool IsNull(const Folded& v) { return v.type == TypeId::INVALID; }

// True for INTEGER, BIGINT and DECIMAL.
bool IsNumber(TypeId t) { return t == TypeId::INTEGER || t == TypeId::BIGINT || t == TypeId::DECIMAL; }

// True for + - * /.
bool IsArithmetic(BinaryOp::Op op) {
    switch (op) {
        case BinaryOp::Op::ADD:
        case BinaryOp::Op::SUB:
        case BinaryOp::Op::MUL:
        case BinaryOp::Op::DIV: return true;
        default: return false;
    }
}

// True for the six comparisons.
bool IsComparison(BinaryOp::Op op) {
    switch (op) {
        case BinaryOp::Op::EQ:
        case BinaryOp::Op::NEQ:
        case BinaryOp::Op::LT:
        case BinaryOp::Op::GT:
        case BinaryOp::Op::LTE:
        case BinaryOp::Op::GTE: return true;
        default: return false;
    }
}

// A predicate's value: INTEGER 1 or 0.
Folded Bool(bool b) { return {TypeId::INTEGER, b ? 1 : 0, 0, {}}; }

// Only an INTEGER can be true, as in the executor; nonzero is true.
Truth TruthOf(const Folded& v) {
    if (IsNull(v)) return Truth::kNull;
    if (v.type != TypeId::INTEGER) return Truth::kNotBool;
    return v.num != 0 ? Truth::kTrue : Truth::kFalse;
}

// 10^n, for n up to 38.
I128 Pow10(int n) {
    I128 p = 1;
    while (n-- > 0) p *= 10;
    return p;
}

// True when v has at most 38 digits.
bool FitsDigits(I128 v) {
    const I128 limit = Pow10(kMaxDigits);
    return v < limit && v > -limit;
}

[[noreturn]] void DivisionByZero() { throw DatabaseException(sqlstate::kDivisionByZero, "division by zero"); }

// An integer result in its type, or Postgres's 22003 once it leaves it.
Folded Whole(TypeId type, I128 v) {
    const bool fits = type == TypeId::INTEGER ? v >= std::numeric_limits<int32_t>::min() && v <= std::numeric_limits<int32_t>::max() : v >= std::numeric_limits<int64_t>::min() && v <= std::numeric_limits<int64_t>::max();
    if (!fits) throw DatabaseException(sqlstate::kNumericValueOutOfRange, type == TypeId::INTEGER ? "integer out of range" : "bigint out of range");
    return {type, v, 0, {}};
}

// A decimal literal's exact digits from its written text, when it has at most 38.
Maybe FromDecimalText(const std::string& text) {
    Folded out{TypeId::DECIMAL, 0, 0, {}};
    int digits = 0;
    bool point = false;
    for (const char c : text) {
        if (c == '.' && !point) {
            point = true;
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(c)) || ++digits > kMaxDigits) return std::nullopt;
        out.num = out.num * 10 + (c - '0');
        if (point) ++out.scale;
    }
    return digits > 0 ? Maybe(out) : std::nullopt;
}

// A literal's value; a decimal with no written text (an exponent) isn't folded.
Maybe FromLiteral(const Literal& lit) {
    const Value& v = lit.value;
    switch (v.type_) {
        case TypeId::INVALID: return Folded{};
        case TypeId::INTEGER: return Folded{TypeId::INTEGER, v.integer_, 0, {}};
        case TypeId::BIGINT: return Folded{TypeId::BIGINT, v.bigint_, 0, {}};
        case TypeId::DECIMAL: return lit.text ? FromDecimalText(*lit.text) : std::nullopt;
        case TypeId::VARCHAR: return Folded{TypeId::VARCHAR, 0, 0, v.varchar_};
        case TypeId::DATE: return Folded{TypeId::DATE, v.date_, 0, {}};
    }
    return std::nullopt;
}

// A number's digits at a scale at least its own, when they fit 128 bits.
std::optional<I128> AtScale(const Folded& v, int scale) {
    const int from = v.type == TypeId::DECIMAL ? v.scale : 0;
    I128 out = 0;
    if (MulOverflow128(v.num, Pow10(scale - from), &out)) return std::nullopt;
    return out;
}

// The scale two numbers meet at.
int CommonScale(const Folded& a, const Folded& b) {
    return std::max(a.type == TypeId::DECIMAL ? a.scale : 0, b.type == TypeId::DECIMAL ? b.scale : 0);
}

// a op b for + - * /: integers in their type, decimals exactly.
// A NULL beside a number is NULL. Division by a nonzero decimal
// follows Postgres's own scale, so it isn't folded.
Maybe Arith(BinaryOp::Op op, const Folded& a, const Folded& b) {
    if (IsNull(a) || IsNull(b)) {
        const Folded& other = IsNull(a) ? b : a;
        return IsNumber(other.type) ? Maybe(Folded{}) : std::nullopt;
    }
    if (!IsNumber(a.type) || !IsNumber(b.type)) return std::nullopt;

    if (a.type != TypeId::DECIMAL && b.type != TypeId::DECIMAL) {
        const TypeId type = a.type == TypeId::BIGINT || b.type == TypeId::BIGINT ? TypeId::BIGINT : TypeId::INTEGER;
        switch (op) {
            case BinaryOp::Op::ADD: return Whole(type, a.num + b.num);
            case BinaryOp::Op::SUB: return Whole(type, a.num - b.num);
            case BinaryOp::Op::MUL: return Whole(type, a.num * b.num);
            case BinaryOp::Op::DIV:
                if (b.num == 0) DivisionByZero();
                return Whole(type, a.num / b.num);
            default: return std::nullopt;
        }
    }

    I128 out = 0;
    if (op == BinaryOp::Op::DIV) {
        if (b.num == 0) DivisionByZero();
        return std::nullopt;
    }
    if (op == BinaryOp::Op::MUL) {
        const int scale = (a.type == TypeId::DECIMAL ? a.scale : 0) + (b.type == TypeId::DECIMAL ? b.scale : 0);
        if (scale > kMaxDigits || MulOverflow128(a.num, b.num, &out) || !FitsDigits(out)) return std::nullopt;
        return Folded{TypeId::DECIMAL, out, scale, {}};
    }
    if (op != BinaryOp::Op::ADD && op != BinaryOp::Op::SUB) return std::nullopt;
    const int scale = CommonScale(a, b);
    const std::optional<I128> x = AtScale(a, scale);
    const std::optional<I128> y = AtScale(b, scale);
    if (!x || !y) return std::nullopt;
    const bool overflow = op == BinaryOp::Op::ADD ? __builtin_add_overflow(*x, *y, &out) : __builtin_sub_overflow(*x, *y, &out);
    if (overflow || !FitsDigits(out)) return std::nullopt;
    return Folded{TypeId::DECIMAL, out, scale, {}};
}

// a op b for the six comparisons: numbers exactly, strings bytewise, dates by day.
// NULL on either side is NULL; other pairs aren't folded.
Maybe Compare(BinaryOp::Op op, const Folded& a, const Folded& b) {
    if (IsNull(a) || IsNull(b)) return Folded{};
    int cmp = 0;
    if (IsNumber(a.type) && IsNumber(b.type)) {
        const int scale = CommonScale(a, b);
        const std::optional<I128> x = AtScale(a, scale);
        const std::optional<I128> y = AtScale(b, scale);
        if (!x || !y) return std::nullopt;
        cmp = (*x > *y) - (*x < *y);
    } else if (a.type == TypeId::VARCHAR && b.type == TypeId::VARCHAR) {
        const int c = a.text.compare(b.text);
        cmp = (c > 0) - (c < 0);
    } else if (a.type == TypeId::DATE && b.type == TypeId::DATE) {
        cmp = (a.num > b.num) - (a.num < b.num);
    } else {
        return std::nullopt;
    }
    switch (op) {
        case BinaryOp::Op::EQ: return Bool(cmp == 0);
        case BinaryOp::Op::NEQ: return Bool(cmp != 0);
        case BinaryOp::Op::LT: return Bool(cmp < 0);
        case BinaryOp::Op::GT: return Bool(cmp > 0);
        case BinaryOp::Op::LTE: return Bool(cmp <= 0);
        case BinaryOp::Op::GTE: return Bool(cmp >= 0);
        default: return std::nullopt;
    }
}

// The type both may share: NULL takes the other's, numbers widen.
std::optional<TypeId> Merge(TypeId a, TypeId b) {
    if (a == TypeId::INVALID) return b;
    if (b == TypeId::INVALID || a == b) return a;
    if (IsNumber(a) && IsNumber(b)) return CommonType(a, b);
    return std::nullopt;
}

// The type an expression gives, without evaluating it; INVALID when only NULLs
// decide it, empty when it isn't one this folder types.
std::optional<TypeId> StaticType(const Expression& e) {
    switch (e.type) {
        case ExprType::LITERAL:
            return static_cast<const Literal&>(e).value.type_;
        case ExprType::IS_NULL:
            return TypeId::INTEGER;
        case ExprType::UNARY_OP: {
            const auto& un = static_cast<const UnaryOp&>(e);
            if (un.op == UnaryOp::Op::NOT) return TypeId::INTEGER;
            const std::optional<TypeId> t = StaticType(*un.operand);
            return t && (*t == TypeId::INVALID || IsNumber(*t)) ? t : std::nullopt;
        }
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(e);
            if (IsComparison(bin.op) || bin.op == BinaryOp::Op::AND || bin.op == BinaryOp::Op::OR || bin.op == BinaryOp::Op::LIKE) return TypeId::INTEGER;
            if (!IsArithmetic(bin.op)) return std::nullopt;
            const std::optional<TypeId> l = StaticType(*bin.left);
            const std::optional<TypeId> r = StaticType(*bin.right);
            if (!l || !r || (*l == TypeId::INVALID && *r == TypeId::INVALID)) return std::nullopt;
            const std::optional<TypeId> t = Merge(*l, *r);
            return t && IsNumber(*t) ? t : std::nullopt;
        }
        case ExprType::CASE: {
            const auto& ce = static_cast<const CaseExpression&>(e);
            std::optional<TypeId> t = TypeId::INVALID;
            for (const auto& arm : ce.when_clauses) {
                const std::optional<TypeId> r = StaticType(*arm.second);
                t = t && r ? Merge(*t, *r) : std::nullopt;
            }
            if (ce.else_clause) {
                const std::optional<TypeId> r = StaticType(*ce.else_clause);
                t = t && r ? Merge(*t, *r) : std::nullopt;
            }
            return t;
        }
        default:
            return std::nullopt;
    }
}

// v as the wider number type a CASE gives every arm.
Maybe Widen(const Folded& v, TypeId type) {
    if (IsNull(v) || type == TypeId::INVALID || v.type == type) return v;
    if (!IsNumber(v.type) || !IsNumber(type) || CommonType(v.type, type) != type) return std::nullopt;
    return Folded{type, v.num, 0, {}};
}

Maybe Fold(const Expression& e);

// The terms of an AND (or OR) chain, nested ones flattened, left to right.
void Flatten(const Expression& e, BinaryOp::Op op, std::vector<const Expression*>& out) {
    const auto* bin = dynamic_cast<const BinaryOp*>(&e);
    if (bin != nullptr && bin->op == op) {
        Flatten(*bin->left, op, out);
        Flatten(*bin->right, op, out);
        return;
    }
    out.push_back(&e);
}

// AND or OR as Postgres simplifies it: left to right, decided at the first false
// (true for OR). Later terms must still fold, but their value errors never raise.
Maybe Logic(const BinaryOp& bin) {
    const bool is_and = bin.op == BinaryOp::Op::AND;
    std::vector<const Expression*> terms;
    Flatten(bin, bin.op, terms);
    bool decided = false;
    bool null = false;
    
    for (const Expression* term : terms) {
        Maybe v;
        try {
            v = Fold(*term);
        } catch (const DatabaseException&) {
            if (decided) continue;
            throw;
        }
        if (!v) return std::nullopt;
        const Truth t = TruthOf(*v);
        if (t == Truth::kNotBool) return std::nullopt;
        if (decided) continue;
        if (t == Truth::kNull) {
            null = true;
        } else if ((t == Truth::kFalse) == is_and) {
            decided = true;
        }
    }
    if (decided) return Bool(!is_and);
    return null ? Folded{} : Bool(is_and);
}

// CASE as Postgres simplifies it: conditions in order, the first true arm's result,
// else ELSE or NULL. Arms after it, and results of arms not taken, aren't evaluated.
Maybe FoldCase(const CaseExpression& ce) {
    const std::optional<TypeId> type = StaticType(ce);
    if (!type) return std::nullopt;
    const Expression* chosen = ce.else_clause.get();
    for (const auto& arm : ce.when_clauses) {
        const Maybe c = Fold(*arm.first);
        if (!c) return std::nullopt;
        const Truth t = TruthOf(*c);
        if (t == Truth::kNotBool) return std::nullopt;
        if (t == Truth::kTrue) {
            chosen = arm.second.get();
            break;
        }
    }
    if (chosen == nullptr) return Folded{};
    const Maybe v = Fold(*chosen);
    return v ? Widen(*v, *type) : std::nullopt;
}

// Folds one expression; empty at the first part it can't fold.
Maybe Fold(const Expression& e) {
    switch (e.type) {
        case ExprType::LITERAL:
            return FromLiteral(static_cast<const Literal&>(e));
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(e);
            if (bin.op == BinaryOp::Op::AND || bin.op == BinaryOp::Op::OR) return Logic(bin);
            if (!IsArithmetic(bin.op) && !IsComparison(bin.op)) return std::nullopt;  // LIKE, or an operator I don't fold
            const Maybe l = Fold(*bin.left);
            if (!l) return std::nullopt;
            const Maybe r = Fold(*bin.right);
            if (!r) return std::nullopt;
            return IsArithmetic(bin.op) ? Arith(bin.op, *l, *r) : Compare(bin.op, *l, *r);
        }
        case ExprType::UNARY_OP: {
            const auto& un = static_cast<const UnaryOp&>(e);
            const Maybe v = Fold(*un.operand);
            if (!v || IsNull(*v)) return v;
            if (un.op == UnaryOp::Op::NOT) {
                const Truth t = TruthOf(*v);
                return t == Truth::kNotBool ? std::nullopt : Maybe(Bool(t == Truth::kFalse));
            }
            if (v->type == TypeId::DECIMAL) return Folded{TypeId::DECIMAL, -v->num, v->scale, {}};
            if (v->type == TypeId::INTEGER || v->type == TypeId::BIGINT) return Whole(v->type, -v->num);
            return std::nullopt;
        }
        case ExprType::IS_NULL: {
            const auto& test = static_cast<const NullTest&>(e);
            const Maybe v = Fold(*test.operand);
            return v ? Maybe(Bool(IsNull(*v) != test.negated)) : std::nullopt;
        }
        case ExprType::CASE:
            return FoldCase(static_cast<const CaseExpression&>(e));
        case ExprType::COLUMN_REF:
        case ExprType::AGGREGATE:
        case ExprType::STAR:
        case ExprType::SUBQUERY:  // its value comes from running its query
        case ExprType::WINDOW:    // and this one's from the rows around it, even over constants
            return std::nullopt;
    }
    return std::nullopt;
}

// An exact decimal's digits with its point.
std::string DecimalText(I128 v, int scale) {
    using U128 = unsigned __int128;
    U128 m = v < 0 ? U128{0} - static_cast<U128>(v) : static_cast<U128>(v);
    std::string digits;
    do {
        digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(m % 10)));
        m /= 10;
    } while (m != 0);
    if (scale > 0) {
        if (static_cast<int>(digits.size()) <= scale) digits.insert(0, static_cast<size_t>(scale) - digits.size() + 1, '0');
        digits.insert(digits.size() - static_cast<size_t>(scale), ".");
    }
    return (v < 0 ? "-" : "") + digits;
}

// The folded value as a Value; a decimal becomes the nearest double.
Value ToValue(const Folded& f) {
    switch (f.type) {
        case TypeId::INTEGER: return Value(static_cast<int32_t>(f.num));
        case TypeId::BIGINT: return Value(static_cast<int64_t>(f.num));
        case TypeId::DECIMAL: return Value(std::strtod(DecimalText(f.num, f.scale).c_str(), nullptr));
        case TypeId::VARCHAR: return Value(f.text);
        case TypeId::DATE: return Value::MakeDate(static_cast<int32_t>(f.num));
        case TypeId::INVALID: break;
    }
    return Value();
}

}  // namespace

std::optional<Value> FoldConstant(const Expression& expr) {
    // An enclosing query's column, or a subquery, has a value only a running query knows.
    bool outer = false;
    ForEachColumnRef(expr, [&](const ColumnRef& col, uint32_t) { outer = outer || col.outer_level > 0; });
    if (outer || HoldsSubquery(&expr)) return std::nullopt;
    const Maybe folded = Fold(expr);
    if (!folded) return std::nullopt;
    return ToValue(*folded);
}

}  // namespace shilmandb
