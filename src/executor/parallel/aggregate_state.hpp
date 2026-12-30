#pragma once
#include "common/exception.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/decimal.hpp"
#include "executor/parallel/vector.hpp"
#include "parser/ast.hpp"
#include <cstdint>

// How the aggregates keep and read their states, for GROUP BY and for windows alike.
// Exact sums add with CheckedAdd (decimal.hpp).
namespace shilmandb::parallel {

// How an aggregate keeps its state.
enum class StateKind : uint8_t { COUNT, SUM_EXACT, SUM_DOUBLE, AVG_EXACT, AVG_DOUBLE, MIN, MAX, NOT_NUMERIC };

// The state kind for func over an argument of type arg.
[[nodiscard]] inline StateKind StateKindOf(Aggregate::Func func, const VType& arg) {
    const bool exact = arg.kind == Kind::DECIMAL || arg.kind == Kind::INTEGER;
    switch (func) {
        case Aggregate::Func::COUNT:
        case Aggregate::Func::SUM_COUNTS: return StateKind::COUNT;
        case Aggregate::Func::SUM: return exact ? StateKind::SUM_EXACT : (arg.kind == Kind::DOUBLE ? StateKind::SUM_DOUBLE : StateKind::NOT_NUMERIC);
        case Aggregate::Func::AVG: return exact ? StateKind::AVG_EXACT : (arg.kind == Kind::DOUBLE ? StateKind::AVG_DOUBLE : StateKind::NOT_NUMERIC);
        case Aggregate::Func::MIN: return StateKind::MIN;
        case Aggregate::Func::MAX: return StateKind::MAX;
    }
    throw DatabaseException(sqlstate::kInternalError, "Unknown aggregate function");
}

// SUM and AVG of text or dates, once there is a row to add.
[[noreturn]] inline void ThrowNotNumeric() {
    throw DatabaseException(sqlstate::kUndefinedFunction, "Cannot aggregate non-numeric type");
}

// MIN / MAX order: Value's < for integers and decimals, a total order for doubles,
// so -0.0 against +0.0 and NaNs end the same in any merge order.
[[nodiscard]] inline bool ExtremeLess(int64_t a, int64_t b) { return a < b; }
[[nodiscard]] inline bool ExtremeLess(__int128 a, __int128 b) { return a < b; }
[[nodiscard]] inline bool ExtremeLess(double a, double b) { return TotalOrder(a, b) < 0; }

// The scale an exact sum of arg keeps: a decimal's own, none for integers.
[[nodiscard]] inline uint8_t SumScale(const VType& arg) {
    return arg.kind == Kind::DECIMAL ? arg.scale : uint8_t{0};
}

// An average from its sum and how many values went in; 0 for none.
[[nodiscard]] inline double AverageOf(__int128 sum, uint8_t scale, int64_t count) {
    return count > 0 ? DecimalToDouble(sum, scale) / static_cast<double>(count) : 0.0;
}
[[nodiscard]] inline double AverageOf(double sum, int64_t count) {
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

}  // namespace shilmandb::parallel
