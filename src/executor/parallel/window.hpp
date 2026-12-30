#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/vector.hpp"
#include "parser/ast.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

// About how many rows a piece holds: one worker sorts it and walks it, in its cache.
inline constexpr size_t kWindowPieceRows = 32768;

// The most pieces a window's rows are cut into.
inline constexpr size_t kMaxWindowPieces = 1024;

// With two workers or more, a piece of more rows than this is cut into ranges,
// so that one big partition keeps every core busy.
inline constexpr size_t kWindowSplitRows = 131072;

// About how many rows a range holds, and the most ranges a piece is cut into.
inline constexpr size_t kWindowRangeRows = 32768;
inline constexpr size_t kMaxWindowRanges = 1024;

// One window call over the default frame.
struct WindowCallSpec {
    WindowFunc func{WindowFunc::ROW_NUMBER};
    Aggregate::Func aggregate{Aggregate::Func::COUNT};  // AGGREGATE only
    std::vector<std::unique_ptr<CompiledExpr>> args;    // compiled over the input batch; empty for count(*)
    size_t order_keys{0};                               // the leading order keys that are this call's: its ties
    bool flags_default{false};                          // lag, lead: a 0 / 1 INTEGER after the value, 1 = use the default
};

// Calls that share their partitions and their order.
// NULL keys are one partition and tie with each other, and so do NaNs, and -0 with 0;
// a kept column still hands up its own bits. Rows tied on every order key go by the kept
// columns, then by the calls' other arguments, all ascending, so no answer depends on threads.
struct WindowSpec {
    std::vector<std::unique_ptr<CompiledExpr>> partition_keys;  // compiled over the input batch
    std::vector<std::unique_ptr<CompiledExpr>> order_keys;
    std::vector<bool> ascending;    // one per order key
    std::vector<bool> nulls_first;  // one per order key
    std::vector<WindowCallSpec> calls;
    std::vector<uint32_t> columns;  // input slots handed up as slots 0..n-1
    std::vector<VType> types;       // one per kept column
};

// The source hands up the kept columns, then each call's value and flag, in several
// morsels and no set order. Rows past the memory limit go to disk, a partition bigger than it too.
[[nodiscard]] std::pair<std::unique_ptr<Sink>, std::unique_ptr<Source>> MakeWindow(WindowSpec spec);

// The type of a call's values; an aggregate's are typed as in a GROUP BY.
[[nodiscard]] VType WindowOutputType(const WindowCallSpec& call);

// True when a value may be NULL; a call that says no never writes a NULL flag.
[[nodiscard]] bool WindowMayBeNull(const WindowCallSpec& call);

// Tests only: sizes for windows finalized after this; 0 keeps a size's default.
struct WindowSizes {
    size_t piece_rows{0};
    size_t split_rows{0};
    size_t range_rows{0};
};
void SetWindowSizesForTest(WindowSizes sizes);

// Tests only: how a window's rows were cut up, once its source is prepared.
// Throws when the source isn't a window's.
struct WindowInfo {
    size_t pieces{0};  // pieces holding any row
    size_t ranges{0};  // what the big ones were cut into, together
    size_t spilled_partitions{0};  // spill partitions with rows on disk
    size_t splits{0};              // pieces parted again, since they didn't fit
    size_t disk_pieces{0};         // pieces sorted and walked on disk
    size_t block_writes{0};        // blocks those were written in,
    size_t block_reads{0};         // and blocks read back while walking them
};
[[nodiscard]] WindowInfo InspectWindow(const Source& window_source);

// Tests only: the most rows in a block of a piece on disk, for windows read after this; 0 turns it off.
void SetWindowBlockRowsForTest(size_t rows);

}  // namespace shilmandb::parallel
