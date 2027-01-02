#pragma once
#include <cmath>

namespace shilmandb {

// One order for every double, as Postgres has it: by value, -0 with 0, every NaN equal
// to every other and above infinity. A plain == or < on a double loses its NaNs.

[[nodiscard]] inline bool SameDouble(double a, double b) {
    return a == b || (std::isnan(a) && std::isnan(b));
}

// True when a comes before b; when b alone is a NaN, a >= b is false.
[[nodiscard]] inline bool DoubleBefore(double a, double b) {
    return !std::isnan(a) && !(a >= b);
}

}  // namespace shilmandb
