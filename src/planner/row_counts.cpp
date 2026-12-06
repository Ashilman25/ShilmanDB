#include "planner/row_counts.hpp"
#include "common/exception.hpp"
#include "common/int128.hpp"
#include <cctype>
#include <cstddef>
#include <limits>
#include <string>

namespace shilmandb {

namespace {

using I128 = __int128;
using U128 = unsigned __int128;

// A folded constant: NULL, an INTEGER or BIGINT, a NUMERIC as the exact fraction
// num / den (den positive, the two coprime), or a DATE's day.
struct Constant {
    enum class Kind { NULL_VALUE, INTEGER, BIGINT, NUMERIC, DATE };
    Kind kind{Kind::NULL_VALUE};
    I128 num{0};
    I128 den{1};
};
using Kind = Constant::Kind;

// Postgres's 22003, with its text.
[[noreturn]] void OutOfRange(const std::string& text) {
    throw DatabaseException(sqlstate::kNumericValueOutOfRange, text);
}

// Postgres's 22012.
[[noreturn]] void DivisionByZero() {
    throw DatabaseException(sqlstate::kDivisionByZero, "division by zero");
}

// Postgres's 22P02 for a string that isn't a bigint.
[[noreturn]] void NotABigint(const std::string& text) {
    throw DatabaseException(sqlstate::kInvalidTextRepresentation, "invalid input syntax for type bigint: \"" + text + "\"");
}

// a * b. Past 128 bits a count is past a bigint too,
// so it gets Postgres's text for that.
I128 Mul(I128 a, I128 b) {
    I128 out = 0;
    if (MulOverflow128(a, b, &out)) OutOfRange("bigint out of range");
    return out;
}

// a + b, the same way.
I128 Add(I128 a, I128 b) {
    I128 out = 0;
    if (__builtin_add_overflow(a, b, &out)) OutOfRange("bigint out of range");
    return out;
}

// |v| without overflow, for the greatest common divisor.
U128 Magnitude(I128 v) { return v < 0 ? U128{0} - static_cast<U128>(v) : static_cast<U128>(v); }

// num / den in lowest terms, den positive.
Constant Fraction(I128 num, I128 den) {
    if (den < 0) {
        num = Mul(num, -1);
        den = Mul(den, -1);
    }
    U128 a = Magnitude(num);
    U128 b = Magnitude(den);
    while (b != 0) {
        const U128 rest = a % b;
        a = b;
        b = rest;
    }
    const auto gcd = static_cast<I128>(a);
    if (gcd > 1) {
        num /= gcd;
        den /= gcd;
    }
    return {Kind::NUMERIC, num, den};
}

// An INTEGER or BIGINT result, or Postgres's 22003 once it leaves its type.
Constant Whole(Kind kind, I128 v) {
    if (kind == Kind::INTEGER && (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max())) OutOfRange("integer out of range");
    if (v < std::numeric_limits<int64_t>::min() || v > std::numeric_limits<int64_t>::max()) OutOfRange("bigint out of range");
    return {kind, v, 1};
}

// Postgres's name for a constant's type, in its operator errors.
const char* TypeName(Kind kind) {
    switch (kind) {
        case Kind::INTEGER: return "integer";
        case Kind::BIGINT: return "bigint";
        case Kind::NUMERIC: return "numeric";
        case Kind::DATE: return "date";
        case Kind::NULL_VALUE: break;
    }
    return "unknown";
}

// The operator's sign, for the same errors.
const char* OpText(BinaryOp::Op op) {
    switch (op) {
        case BinaryOp::Op::ADD: return "+";
        case BinaryOp::Op::SUB: return "-";
        case BinaryOp::Op::MUL: return "*";
        default: return "/";
    }
}

// A decimal literal's exact value, from digits with one optional point.
// Fraction digits past 128 bits are dropped; they can't move the rounding.
Constant FromDecimalText(const std::string& text) {
    I128 num = 0;
    I128 den = 1;
    bool after_point = false;
    for (const char c : text) {
        if (c == '.') {
            after_point = true;
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(c))) throw DatabaseException(sqlstate::kInternalError, "the planner can't read the decimal '" + text + "'");
        const int digit = c - '0';
        if (!after_point) {
            num = Add(Mul(num, 10), digit);
            continue;
        }
        I128 next_num = 0;
        I128 next_den = 0;
        const bool fits = !MulOverflow128(num, 10, &next_num) && !__builtin_add_overflow(next_num, digit, &next_num) &&
                          !MulOverflow128(den, 10, &next_den);
        if (!fits) break;
        num = next_num;
        den = next_den;
    }
    return Fraction(num, den);
}

// A string read as Postgres reads a bigint: spaces around an optional sign and digits.
Constant FromBigintText(const std::string& text) {
    size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    const bool negative = i < text.size() && text[i] == '-';
    if (i < text.size() && (text[i] == '-' || text[i] == '+')) ++i;

    const size_t digits = i;
    I128 v = 0;
    for (; i < text.size() && std::isdigit(static_cast<unsigned char>(text[i])); ++i) {
        v = v * 10 + (text[i] - '0');
        if (v > I128{std::numeric_limits<int64_t>::max()} + 1) OutOfRange("value \"" + text + "\" is out of range for type bigint");
    }
    if (i == digits) NotABigint(text);
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i != text.size()) NotABigint(text);

    if (negative) v = -v;
    if (v > std::numeric_limits<int64_t>::max()) OutOfRange("value \"" + text + "\" is out of range for type bigint");
    return {Kind::BIGINT, v, 1};
}

// A literal's value. TRUE, FALSE and other types never get here.
Constant FromLiteral(const Literal& lit) {
    const Value& v = lit.value;
    switch (v.type_) {
        case TypeId::INVALID: return {};
        case TypeId::INTEGER: return {Kind::INTEGER, v.integer_, 1};
        case TypeId::BIGINT: return {Kind::BIGINT, v.bigint_, 1};
        case TypeId::DECIMAL:
            if (!lit.text) throw DatabaseException(sqlstate::kInternalError, "a decimal literal lost its written text");
            return FromDecimalText(*lit.text);
        case TypeId::VARCHAR: return FromBigintText(v.varchar_);
        case TypeId::DATE: return {Kind::DATE, v.date_, 1};
        default: break;
    }
    throw DatabaseException(sqlstate::kInternalError, "the planner can't fold a literal of this type");
}

// A date with a number of days, or the days between two dates. Names resolving
// refuse BIGINT days, so a BIGINT here came from a string literal, as '3' does.
Constant DateArith(BinaryOp::Op op, const Constant& a, const Constant& b) {
    const bool a_days = a.kind == Kind::INTEGER || a.kind == Kind::BIGINT;
    const bool b_days = b.kind == Kind::INTEGER || b.kind == Kind::BIGINT;
    if (op == BinaryOp::Op::SUB && a.kind == Kind::DATE && b.kind == Kind::DATE) return Whole(Kind::INTEGER, a.num - b.num);
    if (op == BinaryOp::Op::ADD && a.kind == Kind::DATE && b_days) return {Kind::DATE, a.num + b.num, 1};
    if (op == BinaryOp::Op::ADD && a_days && b.kind == Kind::DATE) return {Kind::DATE, a.num + b.num, 1};
    if (op == BinaryOp::Op::SUB && a.kind == Kind::DATE && b_days) return {Kind::DATE, a.num - b.num, 1};
    throw DatabaseException(sqlstate::kUndefinedFunction,
                            std::string("operator does not exist: ") + TypeName(a.kind) + " " + OpText(op) + " " + TypeName(b.kind));
}

// a op b for the four operators, as Postgres computes it: integers in their type,
// NUMERIC exactly once either side is one. NULL on either side gives NULL.
Constant Arith(BinaryOp::Op op, const Constant& a, const Constant& b) {
    if (a.kind == Kind::NULL_VALUE || b.kind == Kind::NULL_VALUE) return {};
    if (a.kind == Kind::DATE || b.kind == Kind::DATE) return DateArith(op, a, b);

    if (a.kind == Kind::NUMERIC || b.kind == Kind::NUMERIC) {
        switch (op) {
            case BinaryOp::Op::ADD: return Fraction(Add(Mul(a.num, b.den), Mul(b.num, a.den)), Mul(a.den, b.den));
            case BinaryOp::Op::SUB: return Fraction(Add(Mul(a.num, b.den), Mul(Mul(b.num, a.den), -1)), Mul(a.den, b.den));
            case BinaryOp::Op::MUL: return Fraction(Mul(a.num, b.num), Mul(a.den, b.den));
            default:
                if (b.num == 0) DivisionByZero();
                return Fraction(Mul(a.num, b.den), Mul(a.den, b.num));
        }
    }

    // Both fit 64 bits, so 128 bits hold any result before its range check.
    const Kind kind = a.kind == Kind::BIGINT || b.kind == Kind::BIGINT ? Kind::BIGINT : Kind::INTEGER;
    switch (op) {
        case BinaryOp::Op::ADD: return Whole(kind, a.num + b.num);
        case BinaryOp::Op::SUB: return Whole(kind, a.num - b.num);
        case BinaryOp::Op::MUL: return Whole(kind, a.num * b.num);
        default:
            if (b.num == 0) DivisionByZero();
            return Whole(kind, a.num / b.num);
    }
}

// True for an integer written as a number: an INTEGER or BIGINT literal,
// or one past 64 bits, held as a decimal with no point.
bool IsWrittenWhole(const Expression& expr) {
    const auto* lit = dynamic_cast<const Literal*>(&expr);
    if (lit == nullptr) return false;
    if (lit->IsWrittenInteger()) return true;
    return lit->value.type_ == TypeId::DECIMAL && lit->text && lit->text->find('.') == std::string::npos;
}

// A minus over a written integer folds into it, as Postgres's grammar does:
// the negated value is an INTEGER, BIGINT or NUMERIC by its size.
Constant NegatedWhole(const Constant& c) {
    const I128 v = Mul(c.num, -1);
    if (v >= std::numeric_limits<int32_t>::min()) return {Kind::INTEGER, v, 1};
    if (v >= std::numeric_limits<int64_t>::min()) return {Kind::BIGINT, v, 1};
    return {Kind::NUMERIC, v, 1};
}

// Folds a resolved constant expression; clause names it in a refusal.
Constant Fold(const Expression& expr, const std::string& clause) {
    switch (expr.type) {
        case ExprType::LITERAL:
            return FromLiteral(static_cast<const Literal&>(expr));
        case ExprType::UNARY_OP: {
            const auto& un = static_cast<const UnaryOp&>(expr);
            if (un.op != UnaryOp::Op::NEGATE) break;
            const Constant c = Fold(*un.operand, clause);
            if (c.kind == Kind::NULL_VALUE) return c;
            if (c.kind == Kind::DATE) throw DatabaseException(sqlstate::kUndefinedFunction, "operator does not exist: - date");
            if (IsWrittenWhole(*un.operand)) return NegatedWhole(c);
            return c.kind == Kind::NUMERIC ? Constant{Kind::NUMERIC, Mul(c.num, -1), c.den} : Whole(c.kind, -c.num);
        }
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(expr);
            const bool arithmetic = bin.op == BinaryOp::Op::ADD || bin.op == BinaryOp::Op::SUB || bin.op == BinaryOp::Op::MUL || bin.op == BinaryOp::Op::DIV;
            if (!arithmetic) break;
            const Constant left = Fold(*bin.left, clause);
            return Arith(bin.op, left, Fold(*bin.right, clause));
        }
        case ExprType::CASE:
            throw DatabaseException(sqlstate::kFeatureNotSupported, "CASE in " + clause + " isn't supported yet");
        default:
            break;
    }
    throw DatabaseException(sqlstate::kInternalError, "the planner can't fold this " + clause);
}

// A row count: NULL is none, and NUMERIC rounds half away from zero,
// as Postgres's cast does.
std::optional<int64_t> ToBigint(const Constant& c) {
    switch (c.kind) {
        case Kind::NULL_VALUE: return std::nullopt;
        case Kind::INTEGER:
        case Kind::BIGINT: return static_cast<int64_t>(c.num);
        case Kind::NUMERIC: {
            I128 whole = c.num / c.den;
            const U128 rest = Magnitude(c.num % c.den);
            if (rest >= static_cast<U128>(c.den) - rest) whole += c.num < 0 ? -1 : 1;
            return static_cast<int64_t>(Whole(Kind::BIGINT, whole).num);
        }
        case Kind::DATE: break;
    }
    throw DatabaseException(sqlstate::kInternalError, "the planner can't count rows with a date");
}

}  // namespace

RowCounts FoldRowCounts(const Expression* limit, const Expression* offset) {
    const std::optional<int64_t> skip = offset != nullptr ? ToBigint(Fold(*offset, "OFFSET")) : std::nullopt;
    const std::optional<int64_t> count = limit != nullptr ? ToBigint(Fold(*limit, "LIMIT")) : std::nullopt;
    if (skip && *skip < 0) throw DatabaseException(sqlstate::kInvalidRowCountInResultOffset, "OFFSET must not be negative");
    if (count && *count < 0) throw DatabaseException(sqlstate::kInvalidRowCountInLimit, "LIMIT must not be negative");
    RowCounts counts;
    counts.limit = count;
    counts.offset = skip.value_or(0);
    return counts;
}

}  // namespace shilmandb
