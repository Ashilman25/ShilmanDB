#include "planner/type_unify.hpp"
#include "common/exception.hpp"
#include "types/value.hpp"
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>

namespace shilmandb {

namespace {

// Types that can meet in one column: numbers, text and dates.
enum class Category { NUMBER, TEXT, DATE };

Category CategoryOf(TypeId type) {
    switch (type) {
        case TypeId::VARCHAR: return Category::TEXT;
        case TypeId::DATE: return Category::DATE;
        default: return Category::NUMBER;
    }
}

// Numbers widen from INTEGER to BIGINT to DECIMAL.
int Rank(TypeId type) {
    return type == TypeId::INTEGER ? 0 : type == TypeId::BIGINT ? 1 : 2;
}

// The text without the spaces around it.
std::string Trimmed(const std::string& text) {
    size_t begin = 0;
    size_t end = text.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

// True when s is one or more digits.
bool AllDigits(const std::string& s) {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

// Postgres's error for a text that isn't a value of the type.
[[noreturn]] void RefuseText(const std::string& text, const std::string& type_name) {
    throw DatabaseException(sqlstate::kInvalidTextRepresentation, "invalid input syntax for type " + type_name + ": \"" + text + "\"");
}

// A whole number with an optional sign, as Postgres reads an integer or a bigint.
int64_t ReadWhole(const std::string& text, const char* type_name, int64_t low, int64_t high) {
    const std::string t = Trimmed(text);
    const size_t start = !t.empty() && (t[0] == '+' || t[0] == '-') ? 1 : 0;
    if (!AllDigits(t.substr(start))) RefuseText(text, type_name);

    errno = 0;
    const long long value = std::strtoll(t.c_str(), nullptr, 10);
    if (errno == ERANGE || value < low || value > high) {
        throw DatabaseException(sqlstate::kNumericValueOutOfRange, "value \"" + text + "\" is out of range for type " + type_name);
    }
    return value;
}

// A decimal number's text without spaces or a plus sign; nothing when it isn't one.
// Digits with at most one point, then maybe an exponent.
std::optional<std::string> NumericText(const std::string& text) {
    std::string t = Trimmed(text);
    if (!t.empty() && t[0] == '+') t.erase(0, 1);

    const size_t start = !t.empty() && t[0] == '-' ? 1 : 0;
    const size_t e = t.find_first_of("eE", start);
    const std::string mantissa = t.substr(start, e == std::string::npos ? std::string::npos : e - start);
    const size_t point = mantissa.find('.');
    const std::string whole = mantissa.substr(0, point);
    const std::string fraction = point == std::string::npos ? "" : mantissa.substr(point + 1);

    if (whole.empty() && fraction.empty()) return std::nullopt;
    if ((!whole.empty() && !AllDigits(whole)) || (!fraction.empty() && !AllDigits(fraction))) return std::nullopt;
    if (e != std::string::npos) {
        const std::string exponent = t.substr(e + 1);
        const size_t sign = !exponent.empty() && (exponent[0] == '+' || exponent[0] == '-') ? 1 : 0;
        if (!AllDigits(exponent.substr(sign))) return std::nullopt;
    }
    return t;
}

// The days in a month, leap years included.
int DaysIn(int year, int month) {
    static constexpr int kDays[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    return month == 2 && leap ? 29 : kDays[month - 1];
}

// A YYYY-MM-DD date, as Postgres reads one: 22007 when it isn't one,
// 22008 when a field is out of range.
Value ReadDate(const std::string& text) {
    const std::string t = Trimmed(text);
    const size_t first = t.find('-');
    const size_t second = first == std::string::npos ? first : t.find('-', first + 1);
    const std::string year = t.substr(0, first);
    const std::string month = first == std::string::npos ? "" : t.substr(first + 1, second - first - 1);
    const std::string day = second == std::string::npos ? "" : t.substr(second + 1);
    if (year.size() != 4 || !AllDigits(year) || month.size() > 2 || !AllDigits(month) || day.size() > 2 || !AllDigits(day)) {
        throw DatabaseException(sqlstate::kInvalidDatetimeFormat, "invalid input syntax for type date: \"" + text + "\"");
    }
    const int y = std::stoi(year);
    const int m = std::stoi(month);
    const int d = std::stoi(day);
    if (m < 1 || m > 12 || d < 1 || d > DaysIn(y, m)) {
        throw DatabaseException(sqlstate::kDatetimeFieldOverflow, "date/time field value out of range: \"" + text + "\"");
    }
    const std::string canonical = year + "-" + (m < 10 ? "0" : "") + std::to_string(m) + "-" + (d < 10 ? "0" : "") + std::to_string(d);
    return Value::FromString(TypeId::DATE, canonical);
}

// Reads a string literal as `type`, as Postgres reads an unknown literal.
// decimal_name: the name its error gives a DECIMAL.
void ReadAs(Literal& lit, TypeId type, const std::string& decimal_name = "numeric") {
    const std::string text = lit.value.varchar_;
    switch (type) {
        case TypeId::INTEGER:
            lit.value = Value(static_cast<int32_t>(ReadWhole(text, "integer", std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max())));
            return;
        case TypeId::BIGINT:
            lit.value = Value(ReadWhole(text, "bigint", std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()));
            return;
        case TypeId::DECIMAL: {
            const std::optional<std::string> number = NumericText(text);
            if (!number) RefuseText(text, decimal_name);
            lit.value = Value(std::strtod(number->c_str(), nullptr));
            lit.text = *number;
            return;
        }
        case TypeId::DATE:
            lit.value = ReadDate(text);
            return;
        case TypeId::VARCHAR:
        case TypeId::INVALID:
            return;
    }
}

// Reads a string literal as TRUE or FALSE, from any spelling Postgres takes.
void ReadBoolean(Literal& lit) {
    std::string word = Trimmed(lit.value.varchar_);
    for (char& c : word) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    // Any start of a word that no other word shares: "o" could be on or off.
    const auto starts = [&](const std::string& full, size_t least) { return word.size() >= least && full.compare(0, word.size(), word) == 0; };
    const bool yes = starts("true", 1) || starts("yes", 1) || starts("on", 2) || word == "1";
    const bool no = starts("false", 1) || starts("no", 1) || starts("off", 2) || word == "0";
    if (!yes && !no) RefuseText(lit.value.varchar_, "boolean");
    lit.value = Value(yes ? 1 : 0);
    lit.text = yes ? "true" : "false";
}

}  // namespace

bool IsUnknownLiteral(const Expression& expr) {
    if (expr.type != ExprType::LITERAL) return false;
    const auto& lit = static_cast<const Literal&>(expr);
    return lit.value.type_ == TypeId::VARCHAR || (lit.value.IsNull() && !lit.text);
}

std::string PostgresTypeName(TypeId type) {
    switch (type) {
        case TypeId::INTEGER: return "integer";
        case TypeId::BIGINT: return "bigint";
        case TypeId::DECIMAL: return "numeric";
        case TypeId::DATE: return "date";
        case TypeId::VARCHAR:
        case TypeId::INVALID: break;
    }
    return "text";
}

TypeId UnifyColumn(std::vector<ColumnInput>& inputs, const std::string& context) {
    TypeId type = TypeId::INVALID;
    std::string name;
    for (const ColumnInput& in : inputs) {
        if (IsUnknownLiteral(*in.expr) || in.type == TypeId::INVALID || in.type == type) continue;
        if (type == TypeId::INVALID || (CategoryOf(in.type) == CategoryOf(type) && Rank(in.type) > Rank(type))) {
            type = in.type;
            name = in.type_name;
        } else if (CategoryOf(in.type) != CategoryOf(type)) {
            throw DatabaseException(sqlstate::kDatatypeMismatch, context + " types " + name + " and " + in.type_name + " cannot be matched");
        }
    }

    if (type == TypeId::INVALID) type = TypeId::VARCHAR;

    // A NULL stays NULL; only strings are read.
    for (ColumnInput& in : inputs) {
        auto* lit = dynamic_cast<Literal*>(in.expr);
        if (lit != nullptr && lit->value.type_ == TypeId::VARCHAR) ReadAs(*lit, type);
    }
    return type;
}

void ReadUnknownLiteral(Expression& expr, TypeId type, const std::string& type_name) {
    auto* lit = dynamic_cast<Literal*>(&expr);
    if (lit == nullptr || lit->value.type_ != TypeId::VARCHAR) return;
    if (type_name == "boolean") {
        ReadBoolean(*lit);
    } else {
        ReadAs(*lit, type, type_name);
    }
}

}  // namespace shilmandb
