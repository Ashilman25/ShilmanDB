#pragma once
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/vector.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

struct SortSpec;
struct SpillCounters;

// A run block's rows by the row estimate, one oversized row excepted.
// An 8 MiB floor holds 32, so a tight merge still reads many runs.
inline constexpr size_t kRunBlockBytes = size_t{256} << 10;

// No byte cap on a merge's picks.
inline constexpr size_t kNoByteLimit = std::numeric_limits<size_t>::max();

// A worker's key and kept columns, or a run block's (keys, then kept).
struct SortColumns {
    const ColumnBuffer* keys;
    const ColumnBuffer* kept;
    size_t key_count;

    // Column c, counting the keys first.
    [[nodiscard]] const ColumnBuffer& operator[](size_t c) const { return c < key_count ? keys[c] : kept[c - key_count]; }
};

// What the sink and source agree on: types, directions, the limit and the row order.
struct SortLayout {
    std::vector<VType> key_types;
    std::vector<bool> ascending;        
    std::vector<bool> nulls_first;      
    std::vector<VType> kept_types;
    std::optional<size_t> limit;        
    size_t offset{0};                   
    std::vector<ValueArray> arrays;     
    std::vector<size_t> string_columns; 
    size_t key_bytes{0};                
    size_t row_bytes{0};                 // 8 per 64-bit value, 16 per wide decimal or string ref, plus 4

    // One direction per key, no limit, no offset. An empty nulls_first
    // puts NULLs last ascending, first descending.
    SortLayout(std::vector<VType> keys, std::vector<bool> ascending, std::vector<bool> nulls_first, std::vector<VType> kept);

    // The same from an ORDER BY, with its limit and offset.
    explicit SortLayout(const SortSpec& spec);

    // True when row a of x sorts first: keys as Value orders them, NaN last,
    // then kept columns ascending. With kNulls, a NULL key goes where nulls_first
    // says, a NULL kept column after every value. The sort and merge both use it.
    template <bool kNulls>
    [[nodiscard]] bool Before(const SortColumns& x, uint32_t a, const SortColumns& y, uint32_t b) const;

    // How many columns keep NULL flags; each adds a byte a row to the estimates.
    // Comparisons need the NULL-aware order only when it's above 0.
    [[nodiscard]] size_t NullColumns(const SortColumns& cols) const {
        size_t n = 0;
        for (size_t c = 0; c < arrays.size(); ++c) n += BufferHasNulls(cols[c]) ? 1 : 0;
        return n;
    }

    // One row's estimated bytes, with a byte for each of null_columns.
    [[nodiscard]] size_t RowBytes(const SortColumns& cols, uint32_t row, size_t null_columns) const {
        size_t bytes = row_bytes + null_columns;
        for (const size_t c : string_columns) bytes += cols[c].str[row].size;
        return bytes;
    }

    // A run block's estimated bytes, as a merge holds it once loaded.
    [[nodiscard]] size_t BlockBytes(const std::vector<ColumnBuffer>& block, size_t rows) const {
        size_t bytes = rows * row_bytes + NullFlagBytes(block);
        for (const size_t c : string_columns) {
            for (const StringRef& s : block[c].str) bytes += s.size;
        }
        return bytes;
    }

    // A worker's two stores as one set of columns.
    [[nodiscard]] SortColumns Columns(const ColumnStore& keys, const ColumnStore& kept) const {
        return {keys.columns.data(), kept.columns.data(), key_types.size()};
    }

    // A run block's columns: keys, then kept.
    [[nodiscard]] SortColumns Columns(const std::vector<ColumnBuffer>& block) const {
        return {block.data(), block.data() + key_types.size(), key_types.size()};
    }
};

// Throws past the most rows one sort takes: row numbers are 32 bits.
void CheckSortRows(size_t rows);

// Row numbers in output order, cut at the limit. NULL flags are read
// only when some column keeps them, decided once per call.
[[nodiscard]] std::vector<uint32_t> SortedOrder(const SortLayout& layout, const SortColumns& cols, size_t rows);

// The same for just these rows.
[[nodiscard]] std::vector<uint32_t> SortedOrder(const SortLayout& layout, const SortColumns& cols, std::vector<uint32_t> rows);

// Where a row is kept: a worker's store and its row there.
struct RowPlace {
    uint32_t store;
    uint32_t row;
};

// The rows that cut a sorted whole into ranges, in order: each starts a range.
// Rows alike in every column go by where they're kept, so they can be cut apart too.
struct RangeCuts {
    std::vector<ColumnBuffer> rows;    // keys, then kept
    std::vector<RowPlace> places;      // per cut
    std::vector<uint32_t> alike_from;  // per cut: the first cut alike in every column
};

// Cuts for `ranges` ranges of about as many rows, from a sample of the rows. The sample comes
// in the order its rows are kept, holds each once, and is at least as long as `ranges`.
[[nodiscard]] RangeCuts CutsFrom(const SortLayout& layout, const std::vector<ColumnBuffer>& sample, const std::vector<RowPlace>& places, size_t ranges);

// out[i] = the range that row rows[i] of a store falls in. The NULL-aware order
// is used only when the store or a cut keeps NULL flags.
void FindRanges(const SortLayout& layout, const RangeCuts& cuts, const SortColumns& from, uint32_t store, const uint32_t* rows, size_t n, uint32_t* out);

// One block of a run: where it starts and its rows.
struct RunBlock {
    uint64_t offset;
    uint32_t rows;
};

// A sorted run in a temp file: its blocks, each keys then kept columns.
struct Run {
    const TempFile* file{nullptr};
    std::vector<RunBlock> blocks;
    size_t largest{0};  // its biggest block's bytes by the row estimate, as a merge holds it

    // Adds a written block of this many estimated bytes.
    void Add(RunBlock block, size_t bytes) {
        blocks.push_back(block);
        largest = std::max(largest, bytes);
    }
};

// A merge's room for one block of a run: its biggest block, at least kRunBlockBytes.
[[nodiscard]] inline size_t SlotBytes(const Run& run) {
    return std::max(kRunBlockBytes, run.largest);
}

// How many runs, starting at first, one merge reads whose slots fit room bytes.
// Up to most runs; at least two, as a merge needs two, unless fewer remain.
[[nodiscard]] size_t RunsThatFit(const std::vector<const Run*>& runs, size_t first, size_t room, size_t most);

// Writes rows in this order as one run, in blocks of about kRunBlockBytes at most.
[[nodiscard]] Run WriteRunBlocks(const SortLayout& layout, const SortColumns& cols, const std::vector<uint32_t>& order, TempFile& file);

// Where a worker's spill files go, and the counters they add to.
struct SpillPlace {
    const std::string* dir{nullptr};
    SpillCounters* counters{nullptr};

    // A new temp file; spilling without a directory is a bug.
    [[nodiscard]] std::unique_ptr<TempFile> Open() const { return std::make_unique<TempFile>(SpillDirectory(dir), counters); }
};

// One row picked by a merge: a cursor and a row of its loaded block.
struct Pick {
    uint32_t cursor;
    uint32_t row;
};

// Picks rows in order from sorted runs with a heap, holding one block per run.
// A pick points into a loaded block, valid until the next call to Next.
class RunMerge {
public:
    // Reads each run's first block. counted is what the caller's budget holds for the blocks:
    // each run's slot, or less only when the merge reads just two runs.
    RunMerge(const SortLayout& layout, const std::vector<const Run*>& runs, size_t counted);

    RunMerge(const RunMerge&) = delete;
    RunMerge& operator=(const RunMerge&) = delete;

    // The next rows in order: at most max_rows, and past max_bytes only for the first.
    // Stops after a block's last row; that block goes on the next call.
    void Next(size_t max_rows, size_t max_bytes, std::vector<Pick>& picks);

    // Column c (keys, then kept) of a cursor's loaded block.
    [[nodiscard]] const ColumnBuffer& Column(uint32_t cursor, size_t c) const { return cursors_[cursor].block[c]; }

    // True when column c of any loaded block keeps NULL flags; dropped cursors have none.
    [[nodiscard]] bool HasNulls(size_t c) const {
        return std::any_of(cursors_.begin(), cursors_.end(), [c](const Cursor& k) { return c < k.block.size() && BufferHasNulls(k.block[c]); });
    }

    // True when the picked row of column c is NULL.
    [[nodiscard]] bool IsNull(const Pick& p, size_t c) const {
        const ColumnBuffer& b = Column(p.cursor, c);
        return BufferHasNulls(b) && b.nulls[p.row] != 0;
    }

private:
    // One run being read: its loaded block and the next row in it.
    struct Cursor {
        const Run* run{nullptr};
        size_t next_block{0};
        std::vector<ColumnBuffer> block;  // keys, then kept
        StringArena arena;                // the block's strings
        uint32_t row{0};
        uint32_t rows{0};
        size_t bytes{0};         // the loaded block's bytes by the row estimate
        size_t null_columns{0};  // the loaded block's columns holding NULL flags
    };

    // Reads the cursor's next block over its last one.
    void Load(Cursor& c);

    // Frees a cursor's block.
    void Drop(Cursor& c);

    // Records the cursor's NULL columns and how many cursors hold any.
    void SetNullColumns(Cursor& c, size_t n) {
        null_cursors_ -= c.null_columns > 0 ? 1 : 0;
        c.null_columns = n;
        null_cursors_ += n > 0 ? 1 : 0;
    }

    // Next's loop under one heap order: picks until a limit or a block's end.
    template <typename After>
    void NextWith(size_t max_rows, size_t max_bytes, std::vector<Pick>& picks, After after) {
        size_t bytes = 0;
        while (picks.size() < max_rows && !heap_.empty()) {
            Cursor& c = cursors_[heap_.front()];
            if (max_bytes != kNoByteLimit) {
                const size_t row = layout_.RowBytes(layout_.Columns(c.block), c.row, c.null_columns);
                if (!picks.empty() && bytes + row > max_bytes) break;
                bytes += row;
            }

            std::pop_heap(heap_.begin(), heap_.end(), after);
            const uint32_t id = heap_.back();
            picks.push_back(Pick{id, c.row});
            if (++c.row < c.rows) {
                std::push_heap(heap_.begin(), heap_.end(), after);
                continue;
            }
            heap_.pop_back();
            exhausted_.push_back(id);
            break;
        }
    }

    // Loads the next block of each cursor emptied on the last call, or drops it.
    void Refill();

    // Past two runs the loaded blocks fit what was counted; a test may watch.
    void Report() const;

    // The heap's order: true when cursor a's row comes after cursor b's.
    template <bool kNulls>
    [[nodiscard]] bool After(uint32_t a, uint32_t b) const {
        const Cursor& x = cursors_[a];
        const Cursor& y = cursors_[b];
        return layout_.Before<kNulls>(layout_.Columns(y.block), y.row, layout_.Columns(x.block), x.row);
    }

    // Calls fn with the heap's order: NULL-aware while a loaded block keeps flags.
    // Both agree on rows without flags, so the heap stays valid as blocks change.
    template <typename Fn>
    void WithOrder(Fn fn) {
        if (null_cursors_ > 0) {
            fn([this](uint32_t a, uint32_t b) { return After<true>(a, b); });
        } else {
            fn([this](uint32_t a, uint32_t b) { return After<false>(a, b); });
        }
    }

    const SortLayout& layout_;
    std::vector<Cursor> cursors_;
    std::vector<uint32_t> heap_;       // cursors with rows left, earliest row on top
    std::vector<uint32_t> exhausted_;  // cursors whose block ran out on the last call
    size_t counted_;                   // what the budget holds for the blocks
    size_t loaded_{0};                 // every loaded block's bytes by the row estimate
    size_t null_cursors_{0};           // cursors whose loaded block keeps NULL flags
};

// out's rows 0..n-1 = column c of each pick; strings stay in the merge's blocks.
// NULL flags come along when any loaded block keeps them for that column.
void GatherPicks(const RunMerge& merge, size_t c, const std::vector<Pick>& picks, Vector& out);

// to = column c of each pick; strings stay in the merge's blocks.
// NULL flags come along when any loaded block keeps them for that column.
void GatherPicks(const RunMerge& merge, size_t c, ValueArray a, const std::vector<Pick>& picks, ColumnBuffer& to);

// Runs a merge pass wrote, in a file of their own.
struct MergedRuns {
    std::unique_ptr<TempFile> file;
    std::vector<Run> runs;
};

// One pass: merges groups of runs that fit the room into new runs, in a new file.
[[nodiscard]] std::unique_ptr<MergedRuns> MergeOnce(const SortLayout& layout, const std::vector<const Run*>& runs, size_t room, size_t fan_in, const SpillPlace& place);

}  // namespace shilmandb::parallel
