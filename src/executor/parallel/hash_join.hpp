#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/join_mode.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/vector.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

// About this many build rows per hash partition; a smaller build is one partition.
inline constexpr size_t kJoinRowsPerPartition = 65536;

// An equi-join on one key pair. The build side goes into the sink first;
// probe batches then stream through the operator, which writes the left side's
// slots, then the right side's, in the join's output column order.
// SEMI, ANTI and MARK write the pairs only to test them, and hand up the left side's
// slots, the first of `types` (MARK adds its mark after them). The right child is the
// subquery's side; MARK and SINGLE always build it.
struct JoinSpec {
    std::unique_ptr<CompiledExpr> build_key;  // over a build batch
    std::unique_ptr<CompiledExpr> probe_key;  // over a probe batch
    std::vector<uint32_t> build_payload;      // build batch slots kept for the output
    std::vector<uint32_t> probe_slots;        // probe batch slots copied to the output
    std::vector<VType> types;                 // one per pair slot: the left side's, then the right side's
    std::unique_ptr<CompiledExpr> residual;   // the rest of the join predicate, over a pair; may be null
    bool build_left{false};                   // the build side is the join's left child
    bool left_outer{false};                   // LEFT or FULL: left rows no pair passes go out with NULL right slots
    bool right_outer{false};                  // RIGHT or FULL: right rows no pair passes go out with NULL left slots
    JoinMode mode{JoinMode::PAIRS};
    bool null_aware{false};                   // ANTI or MARK for IN / NOT IN, keyed alone, with no residual: see MakeHashJoin
    std::unique_ptr<CompiledExpr> mark_null;  // MARK: a pair passing this makes the mark NULL, unless another pair passes; may be null
    bool null_safe{false};                    // the keys meet NULL with NULL and NaN with NaN
};

// The sink keeps each worker's keys and payload, strings copied; Finalize builds one
// table by hash partition. The operator pairs probe rows with matching build rows.
// Keys compare by value: integers and decimals exactly, doubles as doubles. Other mixes
// throw "the parallel executor can't join keys of types <left> and <right>".
// A NULL key matches nothing, so its build rows join no table;
// NULL payloads come along.
// An outer join keeping its probe side sends each probe row no pair kept
// out once, beside NULL build slots: after its batch's pairs, or its spilled piece's.
// Keeping its build side, it keeps build rows whose key matches nothing aside,
// flags each build row a pair kept, and sends the rest out once, beside
// NULL probe slots: in the unmatched phase, or once a spilled piece (or chunk)
// has seen every probe row. A FULL join does both.
// SEMI and ANTI keep the left side the same way: building the right, a left row
// goes out after its batch's pairs (or its spilled piece's); building the left,
// each row is flagged and goes out once every probe row is seen. A left key that
// matches nothing never passes. A null-aware ANTI first counts the right side's rows
// and NULL keys: with no row it keeps every left row; with a NULL key, none;
// otherwise it drops the rows whose own key is NULL. It takes no residual (XX000).
// MARK hands up every left row once with its mark: 1 when a pair passes, else NULL
// when a pair passes mark_null or, null-aware, when the right side has rows and the
// row's key or one of its keys is NULL, else 0. SINGLE runs as LEFT, and a left row's
// second passing pair raises 21000, across a spilled piece's chunks too.
// NULL-safe keys meet NULL with NULL and NaN with NaN, so no such row matches nothing.
[[nodiscard]] std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> MakeHashJoin(JoinSpec spec);

// Partitions for this many build rows: 1 up to kJoinRowsPerPartition, else a power of two.
[[nodiscard]] size_t JoinPartitionCount(size_t rows, unsigned threads);

// What a hash join's probe operator knows about its build side.
// Still answers once the probe pipeline is done and the table is freed.
struct HashJoinInfo {
    bool build_left{false};
    bool has_residual{false};
    size_t build_rows{0};          // in memory and on disk; 0 until the build side is finalized
    size_t partitions{0};          // in-memory hash partitions
    size_t spilled_partitions{0};  // level-0 spill partitions whose build rows went to disk
    uint64_t spilled_mask{0};      // bit q set when partition q went to disk
    size_t partitions_started{0};  // spilled partitions the spill phase started
    size_t splits{0};              // pieces the spill phase split at the next level
    size_t chunked_pieces{0};      // pieces whose build rows loaded in chunks
    size_t loads{0};               // build tables the spill phase loaded: one per piece or chunk
    int deepest_level{0};          // the deepest split level a piece of the spill phase reached
    uint64_t probe_rows_diverted{0};  // probe rows sent to disk for the spill phase
    uint64_t probe_rows_invalid{0};   // probe rows whose key matches nothing: NULL, NaN, too wide once rescaled
    uint64_t probe_rows_padded{0};    // probe rows that went out with NULL build slots
    uint64_t build_rows_padded{0};    // build rows that went out with NULL probe slots
    size_t unmatchable_rows{0};       // a kept build side's rows whose key matches nothing, kept aside
    uint64_t subquery_rows{0};        // a null-aware ANTI: the right side's rows, once counted
    uint64_t subquery_null_keys{0};   // and those whose key is NULL
};

// For tests: a hash join probe operator's info; nullopt for any other operator.
[[nodiscard]] std::optional<HashJoinInfo> InspectHashJoin(const Operator& op);

// Tests only: a spilled load past `most` build rows splits, or ends
// its chunk; 0 turns it off. Read when the build side finalizes.
void SetHashJoinLoadRowsForTest(size_t most);

// Tests only: the child a hash join builds, read when it compiles:
// -1 by estimate, 0 the right child, 1 the left child.
void SetHashJoinBuildSideForTest(int side);

// The side tests asked for; -1 unless they set one.
[[nodiscard]] int HashJoinBuildSideForTest();

}  // namespace shilmandb::parallel
