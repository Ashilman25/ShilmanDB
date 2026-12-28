#pragma once
#include <cstdint>

namespace shilmandb::parallel {

// What a join hands up. PAIRS: every pair that passes, as inner and outer joins do.
// SEMI: each left row some pair passes, once. ANTI: each left row no pair passes.
// MARK: every left row once, with a mark after its slots: 1, 0 or NULL.
// Those three hand up the left side's slots, not pairs. SINGLE: a LEFT join
// where a left row's second passing pair raises 21000, as a scalar subquery does.
enum class JoinMode : uint8_t { PAIRS, SEMI, ANTI, MARK, SINGLE };

// True for the modes that hand up left rows instead of pairs.
[[nodiscard]] constexpr bool KeepsLeftRows(JoinMode mode) {
    return mode == JoinMode::SEMI || mode == JoinMode::ANTI || mode == JoinMode::MARK;
}

// What a SINGLE join raises (21000) when a left row finds a second match.
inline constexpr char kSecondRowText[] = "more than one row returned by a subquery used as an expression";

}  // namespace shilmandb::parallel
