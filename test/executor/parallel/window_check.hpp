#pragma once
// Window functions worked out the slow, plain way, for tests to compare the engine with.
// Nothing here comes from the engine but the Value class and the functions' names.
#include "parser/ast.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace shilmandb::test {

// A sort key: a column, its direction and where its NULLs go.
struct HandKey {
    size_t column{0};
    bool ascending{true};
    bool nulls_first{false};
};

// One window call over the default frame, everything it reads a column of the rows.
// A NUMERIC cell is its text ("-12.50"), at one scale per column; a double is a DECIMAL
// value; NULL is Value().
struct HandCall {
    WindowFunc func{WindowFunc::ROW_NUMBER};
    Aggregate::Func aggregate{Aggregate::Func::COUNT};
    std::vector<size_t> args;
    std::vector<size_t> partition;
    std::vector<HandKey> order;
    size_t order_keys{0};       // the leading keys of `order` that make this call's ties
    std::vector<size_t> rest;   // orders rows alike in every key: these columns in turn, ascending
    std::vector<bool> numeric;  // per column: its text is a NUMERIC's; empty means none is
    bool wants_flag{false};     // answer lag's or lead's "use the default" instead of its value
};

namespace hand {

// A NUMERIC's text as one whole number and how many of its digits are decimals.
struct Numeric {
    __int128 digits{0};
    int scale{0};
};

inline Numeric ReadNumeric(const std::string& text) {
    Numeric n;
    bool past_point = false;
    for (const char c : text) {
        if (c == '-') continue;
        if (c == '.') {
            past_point = true;
            continue;
        }
        n.digits = n.digits * 10 + (c - '0');
        n.scale += past_point ? 1 : 0;
    }
    if (!text.empty() && text[0] == '-') n.digits = -n.digits;
    return n;
}

inline std::string WriteNumeric(__int128 digits, int scale) {
    const bool minus = digits < 0;
    std::string text;
    for (__int128 left = minus ? -digits : digits; left > 0; left /= 10) text += static_cast<char>('0' + static_cast<int>(left % 10));
    while (static_cast<int>(text.size()) <= scale) text += '0';
    std::reverse(text.begin(), text.end());
    if (scale > 0) text.insert(text.size() - static_cast<size_t>(scale), ".");
    return minus ? "-" + text : text;
}

inline int64_t Whole(const Value& v) {
    switch (v.type_) {
        case TypeId::INTEGER: return v.integer_;
        case TypeId::BIGINT: return v.bigint_;
        case TypeId::DATE: return v.date_;
        default: throw std::logic_error("not a whole number");
    }
}

inline uint64_t Bits(double d) {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

template <typename T>
int Sign(const T& a, const T& b) {
    if (a < b) return -1;
    return b < a ? 1 : 0;
}

// Two cells, neither NULL. As keys, every NaN is the same and comes last, and -0 is 0.
// Told apart, -0 comes before 0 and NaNs go by their bits.
inline int Compare(const Value& a, const Value& b, bool numeric, bool apart) {
    if (a.type_ == TypeId::DECIMAL) {
        const double x = a.decimal_;
        const double y = b.decimal_;
        if (std::isnan(x) && std::isnan(y)) return apart ? Sign(Bits(x), Bits(y)) : 0;
        if (std::isnan(x)) return 1;
        if (std::isnan(y)) return -1;
        if (x == 0 && y == 0) return apart ? Sign(1 / x, 1 / y) : 0;
        return Sign(x, y);
    }
    if (a.type_ == TypeId::VARCHAR) {
        if (numeric) return Sign(ReadNumeric(a.varchar_).digits, ReadNumeric(b.varchar_).digits);
        return Sign(a.varchar_.compare(b.varchar_), 0);  // by unsigned bytes, then the shorter first
    }
    return Sign(Whole(a), Whole(b));
}

// Two cells of one sort key, or of a column that only tells rows apart.
inline int ComparePlaced(const Value& a, const Value& b, const HandKey& key, bool numeric, bool apart) {
    if (a.IsNull() && b.IsNull()) return 0;
    if (a.IsNull()) return key.nulls_first ? -1 : 1;
    if (b.IsNull()) return key.nulls_first ? 1 : -1;
    const int c = Compare(a, b, numeric, apart);
    return key.ascending ? c : -c;
}

// A cell an aggregate reads, a NUMERIC's text worked out once.
struct Cell {
    const Value* value;
    Numeric number;
};

// An aggregate of the first n cells, NULLs skipped, added from the first to the last.
inline Value Aggregated(Aggregate::Func func, const std::vector<Cell>& cells, size_t n, bool numeric) {
    int64_t count = 0;
    double real = 0.0;
    Numeric exact;
    const Cell* best = nullptr;
    bool is_double = false;
    const auto compare = [numeric](const Cell& a, const Cell& b) { return numeric ? Sign(a.number.digits, b.number.digits) : Compare(*a.value, *b.value, false, true); };
    for (size_t i = 0; i < n; ++i) {
        const Cell& cell = cells[i];
        if (cell.value->IsNull()) continue;
        ++count;
        switch (func) {
            case Aggregate::Func::SUM:
            case Aggregate::Func::AVG:
                if (cell.value->type_ == TypeId::DECIMAL) {
                    is_double = true;
                    real += cell.value->decimal_;
                } else if (numeric) {
                    exact.digits += cell.number.digits;
                    exact.scale = cell.number.scale;
                } else {
                    exact.digits += Whole(*cell.value);
                }
                break;
            case Aggregate::Func::MIN:
                if (best == nullptr || compare(cell, *best) < 0) best = &cell;
                break;
            case Aggregate::Func::MAX:
                if (best == nullptr || compare(cell, *best) > 0) best = &cell;
                break;
            default: break;
        }
    }
    if (func == Aggregate::Func::COUNT) return Value(count);
    if (count == 0) return Value();
    if (func == Aggregate::Func::MIN || func == Aggregate::Func::MAX) return *best->value;
    const std::string total = WriteNumeric(exact.digits, exact.scale);
    if (func == Aggregate::Func::SUM) return is_double ? Value(real) : Value(total);
    return Value((is_double ? real : std::strtod(total.c_str(), nullptr)) / static_cast<double>(count));
}

// Answers the call for one partition, whose rows are given in window order.
inline void AnswerPartition(const std::vector<std::vector<Value>>& rows, const HandCall& call, const std::vector<size_t>& at, std::vector<Value>& out) {
    const size_t n = at.size();
    const auto numeric = [&](size_t column) { return column < call.numeric.size() && call.numeric[column]; };
    const auto arg = [&](size_t a, size_t i) -> const Value& { return rows[at[i]][call.args[a]]; };
    const auto tied = [&](size_t i, size_t j) {
        for (size_t k = 0; k < call.order_keys; ++k) {
            const HandKey& key = call.order[k];
            if (ComparePlaced(rows[at[i]][key.column], rows[at[j]][key.column], key, numeric(key.column), false) != 0) return false;
        }
        return true;
    };

    // Each row's first and last tie, and which group of ties it is in, from 1.
    std::vector<size_t> first(n), last(n), group(n);
    for (size_t i = 0; i < n; ++i) {
        const bool joins = i > 0 && tied(i - 1, i);
        first[i] = joins ? first[i - 1] : i;
        group[i] = i == 0 ? 1 : group[i - 1] + (joins ? 0 : 1);
    }
    for (size_t i = n; i-- > 0;) last[i] = i + 1 < n && first[i + 1] == first[i] ? last[i + 1] : i;

    if (call.func == WindowFunc::NTILE) {
        size_t from = 0;
        while (from < n && arg(0, from).IsNull()) ++from;  // these rows stay NULL
        if (from == n) return;
        const auto buckets = static_cast<size_t>(Whole(arg(0, from)));
        int32_t bucket = 1;
        size_t dealt = 0;
        for (size_t i = from; i < n; ++i) {
            const size_t room = n / buckets + (static_cast<size_t>(bucket) <= n % buckets ? 1 : 0);
            if (dealt == std::max<size_t>(room, 1)) {
                ++bucket;
                dealt = 0;
            }
            out[at[i]] = Value(bucket);
            ++dealt;
        }
        return;
    }

    std::vector<Cell> cells;
    if (call.func == WindowFunc::AGGREGATE) {
        static const Value kRow(int32_t{1});  // count(*) counts rows, not cells
        for (size_t i = 0; i < n; ++i) {
            const Value* value = call.args.empty() ? &kRow : &arg(0, i);
            const bool text = !call.args.empty() && numeric(call.args[0]) && !value->IsNull();
            cells.push_back(Cell{value, text ? ReadNumeric(value->varchar_) : Numeric{}});
        }
    }
    for (size_t i = 0; i < n; ++i) {
        Value& answer = out[at[i]];
        switch (call.func) {
            case WindowFunc::ROW_NUMBER: answer = Value(static_cast<int64_t>(i + 1)); break;
            case WindowFunc::RANK: answer = Value(static_cast<int64_t>(first[i] + 1)); break;
            case WindowFunc::DENSE_RANK: answer = Value(static_cast<int64_t>(group[i])); break;
            case WindowFunc::PERCENT_RANK: answer = Value(n == 1 ? 0.0 : static_cast<double>(first[i]) / static_cast<double>(n - 1)); break;
            case WindowFunc::CUME_DIST: answer = Value(static_cast<double>(last[i] + 1) / static_cast<double>(n)); break;
            case WindowFunc::NTILE: break;
            case WindowFunc::LAG:
            case WindowFunc::LEAD: {
                const bool no_offset = call.args.size() > 1 && arg(1, i).IsNull();
                const int64_t offset = no_offset ? 0 : (call.args.size() > 1 ? Whole(arg(1, i)) : 1);
                const int64_t to = static_cast<int64_t>(i) + (call.func == WindowFunc::LEAD ? offset : -offset);
                const bool there = to >= 0 && to < static_cast<int64_t>(n);
                if (call.wants_flag) {
                    answer = Value(int32_t{!no_offset && !there ? 1 : 0});
                } else if (!no_offset && there) {
                    answer = arg(0, static_cast<size_t>(to));
                }
                break;
            }
            case WindowFunc::FIRST_VALUE: answer = arg(0, 0); break;
            case WindowFunc::LAST_VALUE: answer = arg(0, last[i]); break;
            case WindowFunc::NTH_VALUE:
                if (!arg(1, i).IsNull() && Whole(arg(1, i)) <= static_cast<int64_t>(last[i] + 1)) answer = arg(0, static_cast<size_t>(Whole(arg(1, i)) - 1));
                break;
            case WindowFunc::AGGREGATE: {
                if (first[i] != i) {  // the same frame as the row before
                    answer = out[at[i - 1]];
                    break;
                }
                answer = Aggregated(call.aggregate, cells, last[i] + 1, !call.args.empty() && numeric(call.args[0]));
                break;
            }
        }
    }
}

}  // namespace hand

// One call's answer for every row, in the rows' own order.
inline std::vector<Value> WindowByHand(const std::vector<std::vector<Value>>& rows, const HandCall& call) {
    const auto numeric = [&](size_t column) { return column < call.numeric.size() && call.numeric[column]; };
    const auto partitions = [&](size_t a, size_t b) {
        for (const size_t column : call.partition) {
            const int c = hand::ComparePlaced(rows[a][column], rows[b][column], HandKey{column}, numeric(column), false);
            if (c != 0) return c;
        }
        return 0;
    };
    const auto before = [&](size_t a, size_t b) {
        if (const int c = partitions(a, b)) return c < 0;
        for (const HandKey& key : call.order) {
            const int c = hand::ComparePlaced(rows[a][key.column], rows[b][key.column], key, numeric(key.column), false);
            if (c != 0) return c < 0;
        }
        for (const size_t column : call.rest) {
            const int c = hand::ComparePlaced(rows[a][column], rows[b][column], HandKey{column}, numeric(column), true);
            if (c != 0) return c < 0;
        }
        return false;
    };

    std::vector<size_t> order(rows.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), before);

    std::vector<Value> out(rows.size());
    for (size_t begin = 0; begin < order.size();) {
        size_t end = begin + 1;
        while (end < order.size() && partitions(order[begin], order[end]) == 0) ++end;
        hand::AnswerPartition(rows, call, std::vector<size_t>(order.begin() + static_cast<std::ptrdiff_t>(begin), order.begin() + static_cast<std::ptrdiff_t>(end)), out);
        begin = end;
    }
    return out;
}

}  // namespace shilmandb::test
