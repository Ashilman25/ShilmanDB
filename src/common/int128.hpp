#pragma once
#include <cstdint>
#include <limits>

namespace shilmandb {

// True when a * b passes __int128; out gets the product mod 2^128, as the
// builtin gives it. The 128-bit builtin needs compiler-rt, which libgcc builds can't link.
constexpr bool MulOverflow128(__int128 a, __int128 b, __int128* out) {
    using U128 = unsigned __int128;
    *out = static_cast<__int128>(static_cast<U128>(a) * static_cast<U128>(b));

    constexpr __int128 lo = std::numeric_limits<int64_t>::min();
    constexpr __int128 hi = std::numeric_limits<int64_t>::max();
    if (a >= lo && a <= hi && b >= lo && b <= hi) return false;  // |a * b| <= 2^126
    const U128 ua = a < 0 ? U128{0} - static_cast<U128>(a) : static_cast<U128>(a);
    const U128 ub = b < 0 ? U128{0} - static_cast<U128>(b) : static_cast<U128>(b);

    // A negative product may reach 2^127, a positive one 2^127 - 1.
    const U128 limit = (U128{1} << 127) - ((a < 0) == (b < 0) ? 1 : 0);
    return ub != 0 && ua > limit / ub;
}

}  // namespace shilmandb
