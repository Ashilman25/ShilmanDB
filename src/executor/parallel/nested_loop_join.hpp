#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/join_mode.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/vector.hpp"
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

// A join that tests every left row against every right row.
// Candidate batches hold the left slots first, then the right ones,
// in the join's output column order.
struct NestedLoopSpec {
    std::unique_ptr<CompiledExpr> predicate;  // over a candidate batch; nullptr keeps every pair
    bool right_materialized{true};            // the right side always goes into the sink first
    std::vector<uint32_t> left_slots;         // left batch slots, copied to candidate slots 0..
    std::vector<uint32_t> right_slots;        // right batch slots the sink keeps, placed after the left ones
    std::vector<VType> types;                 // one per candidate slot
    bool left_outer{false};                   // LEFT: left rows no pair passes go out with NULL right slots
    JoinMode mode{JoinMode::PAIRS};           // SEMI and ANTI hand up the left slots alone
    bool null_aware{false};                   // ANTI for NOT IN: a left row stays only when every pair is FALSE
};

// The sink keeps the whole right side, strings and NULL flags in its own buffers.
// Once it's finalized, the operator pairs each left batch with it, one block per
// call, keeping the pairs whose predicate is TRUE (never NULL). A LEFT join then
// hands out each left row no pair kept, once, beside NULL right slots.
// SEMI hands out each left row some pair kept, ANTI each one none kept, once per
// left batch; with no right row, SEMI hands out nothing and ANTI every row.
[[nodiscard]] std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> MakeNestedLoopJoin(NestedLoopSpec spec);

}  // namespace shilmandb::parallel
