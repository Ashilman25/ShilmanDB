#pragma once
#include <cstdint>

namespace shilmandb::parallel {

// What a join hands up. PAIRS: every pair that passes, as inner and outer joins do.
// SEMI: each left row some pair passes, once. ANTI: each left row no pair passes.
// Those two hand up the left side's slots only. MARK and SINGLE aren't built yet.
enum class JoinMode : uint8_t { PAIRS, SEMI, ANTI, MARK, SINGLE };

// True for the modes that hand up left rows instead of pairs.
[[nodiscard]] constexpr bool KeepsLeftRows(JoinMode mode) {
    return mode == JoinMode::SEMI || mode == JoinMode::ANTI;
}

}  // namespace shilmandb::parallel
