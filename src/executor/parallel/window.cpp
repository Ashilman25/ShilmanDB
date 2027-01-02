#include "executor/parallel/window.hpp"
#include "common/exception.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/buckets.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/disk_piece.hpp"
#include "executor/parallel/hash_aggregate.hpp"
#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/sorted_runs.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/window_walk.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace shilmandb::parallel {

namespace {

// Set only by tests, on the calling thread.
WindowSizes test_sizes;
size_t test_block_rows = 0;

// The most runs one merge reads at once: 16 MiB of 256 KiB slots.
constexpr size_t kMergedRuns = 64;

// How many rows are grouped by spill partition at a time: about a block for each.
constexpr size_t kPartedRows = 65536;

// A power of two giving pieces of about the usual size.
size_t PieceCount(size_t rows) {
    const size_t each = test_sizes.piece_rows != 0 ? test_sizes.piece_rows : kWindowPieceRows;
    size_t pieces = 1;
    while (pieces < kMaxWindowPieces && rows > pieces * each) pieces *= 2;
    return pieces;
}

// What the sink and source agree on: how rows are kept and sorted, and what each call reads.
struct WindowShape {
    SortLayout layout;            // partition then order keys; the kept columns, then other arguments
    size_t partition_keys{0};
    size_t handed_up{0};          // how many of the kept columns go up
    std::vector<WalkCall> calls;
    std::vector<uint8_t> may_be_null;  // per call
    std::vector<VType> out_types;
    size_t places{0};             // from how many places a batch reads rows,
    size_t string_reads{0};       // and how many of its reads bring strings
};

// One worker's rows. Those of piece p are order[offsets[p]] up to order[offsets[p + 1]].
struct WindowPart {
    ColumnStore keys;
    ColumnStore kept;
    std::vector<uint32_t> order;
    std::vector<size_t> offsets;
};

// Some of the workers' rows, copied together and sorted. Their strings stay where they were.
struct SortedCopy {
    std::vector<ColumnBuffer> kept;
    std::vector<uint32_t> order;
    std::vector<uint32_t> marks;  // per row in order: the first key that differs from the row before's
};

// A big piece, sorted in ranges that follow one another. Once made it's only read,
// since a worker's range may look at rows of any other.
struct CutPiece {
    std::vector<SortedCopy> ranges;
    std::vector<uint64_t> firsts;   // each range's first row in the piece, then the piece's end
    std::vector<WalkPoint> points;  // what a walk knows at each of those rows
};

// Every worker's rows, cut into pieces: written by the sink's Finalize, read by the source.
// After a spill a piece is a spill partition, or without partition keys all the runs.
struct WindowRows {
    std::vector<WindowPart> parts;
    std::vector<size_t> piece_rows;               // per piece, those on disk too
    std::vector<std::unique_ptr<CutPiece>> cut;   // per piece, null for one left whole
    std::vector<SpillFile> files;                 // the spilled rows, by spill partition
    std::vector<uint8_t> one_hash;                // with files: per piece, 1 when no split parts its rows
    std::vector<std::unique_ptr<TempFile>> run_files;
    std::vector<Run> runs;                        // without partition keys, the spilled rows: all of them
    std::vector<MemoryReservation> reservations;  // what the parts count, then what the cut pieces do
};

// How many columns keep NULL flags in some part: a byte a row each, once copied together.
struct FlagColumns {
    size_t keys{0};
    size_t kept{0};

    FlagColumns(const SortLayout& layout, const std::vector<WindowPart>& parts) {
        for (size_t c = 0; c < layout.arrays.size(); ++c) {
            const bool any = std::any_of(parts.begin(), parts.end(), [&](const WindowPart& part) { return BufferHasNulls(layout.Columns(part.keys, part.kept)[c]); });
            (c < layout.key_types.size() ? keys : kept) += any ? 1 : 0;
        }
    }

    // What a row copied together takes, its order and mark too, and how much of it the keys are.
    [[nodiscard]] size_t RowBytes(const SortLayout& layout) const { return layout.row_bytes + sizeof(uint32_t) + keys + kept; }
    [[nodiscard]] size_t KeyBytes(const SortLayout& layout) const { return layout.key_bytes + keys; }
};

// Copies rows together, keys then kept columns, with room for `rows`; each(take) calls
// take(part, row numbers, how many) for all of them, and runs once a column.
template <typename Each>
std::vector<ColumnBuffer> CopyTogether(const SortLayout& layout, const std::vector<WindowPart>& parts, size_t rows, Each each) {
    std::vector<ColumnBuffer> all(layout.arrays.size());
    for (size_t c = 0; c < all.size(); ++c) {
        Reserve(all[c], layout.arrays[c], rows);
        each([&](size_t part, const uint32_t* at, size_t n) { AppendRows(layout.Columns(parts[part].keys, parts[part].kept)[c], layout.arrays[c], at, n, all[c]); });
    }
    return all;
}

// Sorts and marks rows copied together, and keeps all but their keys, which it returns.
std::vector<ColumnBuffer> SortCopy(const SortLayout& layout, std::vector<ColumnBuffer> all, size_t rows, SortedCopy& out) {
    const auto kept = all.begin() + static_cast<std::ptrdiff_t>(layout.key_types.size());
    out.order = SortedOrder(layout, layout.Columns(all), rows);
    out.kept.assign(std::make_move_iterator(kept), std::make_move_iterator(all.end()));
    all.erase(kept, all.end());
    out.marks = MarksOf(layout, all, out.order);
    return all;
}

//  Spill partitions

// The least and greatest hash among some rows.
struct HashSpan {
    uint64_t low{std::numeric_limits<uint64_t>::max()};
    uint64_t high{0};

    void Add(const HashSpan& o) {
        low = std::min(low, o.low);
        high = std::max(high, o.high);
    }

    // True when they all hash alike, so no split can part them.
    [[nodiscard]] bool One() const { return low >= high; }
};
using HashSpans = std::array<HashSpan, kSpillPartitions>;

// Finds the spill partitions of kept rows at one level, by hashing their stored partition keys again.
// Those were folded, so a partition's rows stay together whether they come from memory or from disk.
class PartitionFinder {
public:
    PartitionFinder(const WindowShape& shape, int level) : level_(level) {
        for (size_t k = 0; k < shape.partition_keys; ++k) keys_.emplace_back(shape.layout.key_types[k]);
    }

    // out[i] = the partition of row rows[first + i], or of row first + i when rows is null.
    void Find(const SortColumns& cols, const uint32_t* rows, size_t first, size_t n, uint8_t* out) {
        for (size_t at = 0; at < n; at += kBatchSize) {
            const auto m = static_cast<uint32_t>(std::min<size_t>(kBatchSize, n - at));
            if (rows == nullptr) std::iota(numbers_.begin(), numbers_.begin() + m, static_cast<uint32_t>(first + at));
            const uint32_t* picked = rows == nullptr ? numbers_.data() : rows + first + at;
            all_.SetAll(m);
            std::fill_n(hashes_.begin(), m, uint64_t{0});
            for (size_t k = 0; k < keys_.size(); ++k) {
                Gather(cols.keys[k], picked, m, keys_[k]);
                detail::HashKey(keys_[k], all_, m, hashes_.data(), entry_hashes_);
            }
            for (uint32_t i = 0; i < m; ++i) {
                const size_t p = SpillPartitionOf(hashes_[i], level_);
                spans_[p].Add(HashSpan{hashes_[i], hashes_[i]});
                out[at + i] = static_cast<uint8_t>(p);
            }
        }
    }

    // Per partition, the hashes found so far.
    [[nodiscard]] const HashSpans& Spans() const { return spans_; }

private:
    int level_;
    std::vector<Vector> keys_;
    std::vector<uint32_t> numbers_ = std::vector<uint32_t>(kBatchSize);
    std::vector<uint64_t> hashes_ = std::vector<uint64_t>(kBatchSize);
    std::vector<uint64_t> entry_hashes_;
    Selection all_;
    HashSpans spans_;
};

// Writes kept rows, keys and all, to one file by their spill partition at a level.
class PartedFile {
public:
    // reservation counts the buffers and must outlive this.
    PartedFile(const WindowShape& shape, int level, const SpillPlace& place, MemoryReservation& reservation) : finder_(shape, level), writer_(shape.layout.arrays, SpillDirectory(place.dir), place.counters, &reservation), columns_(shape.layout.arrays.size()) {}

    // Writes rows[0..n), or rows 0..n-1 when rows is null.
    void Add(const SortColumns& cols, const uint32_t* rows, size_t n) {
        for (size_t c = 0; c < columns_.size(); ++c) columns_[c] = &cols[c];
        std::vector<uint8_t> partition(std::min(kPartedRows, n));
        std::vector<uint32_t> offsets, order;
        for (size_t at = 0; at < n; at += kPartedRows) {
            const size_t m = std::min(kPartedRows, n - at);
            finder_.Find(cols, rows, at, m, partition.data());
            SortIntoBuckets(m, kSpillPartitions, [&](size_t i) { return partition[i]; }, [&](size_t i) { return rows == nullptr ? static_cast<uint32_t>(at + i) : rows[at + i]; }, offsets, order);
            for (size_t p = 0; p < kSpillPartitions; ++p) {
                if (offsets[p + 1] > offsets[p]) writer_.Add(p, columns_, order.data() + offsets[p], offsets[p + 1] - offsets[p]);
            }
        }
    }

    // Writes out what's buffered and gives its room back; more rows may follow.
    void Flush() { writer_.Flush(); }

    // The file, once every row is in it; nullopt without any.
    [[nodiscard]] std::optional<SpillFile> Take() { return writer_.TakeFile(); }

    // Per partition, the hashes that went into it.
    [[nodiscard]] const HashSpans& Spans() const { return finder_.Spans(); }

private:
    PartitionFinder finder_;
    PartitionedWriter writer_;
    std::vector<const ColumnBuffer*> columns_;
};

//  Big pieces

// One worker's look at a cut piece: the rows are shared, the range it's reading in is its own.
class CutPieceView final : public SortedPiece {
public:
    void Look(const CutPiece& piece, size_t partition_keys) {
        piece_ = &piece;
        partition_keys_ = partition_keys;
        rows_in_range_ = 0;
    }

    [[nodiscard]] size_t Rows() const override { return piece_->firsts.back(); }
    [[nodiscard]] bool StartsTies(size_t row, size_t order_keys) override {
        if (row == 0) return true;
        const size_t at = PlaceOf(row);
        return range_->marks[at] < partition_keys_ + order_keys;
    }

    // Rows next to each other are mostly in one range, so they're read a stretch at a time.
    void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena&) override {
        for (uint32_t from = 0; from < n;) {
            (void)PlaceOf(rows[from]);
            uint32_t to = from;
            for (; to < n && rows[to] - first_ < rows_in_range_; ++to) at_[to] = range_->order[rows[to] - first_];
            GatherMore(range_->kept[column], at_.data() + from, to - from, out, from);
            from = to;
        }
    }

private:
    // Where the row is in its range, which becomes the one being read.
    [[nodiscard]] size_t PlaceOf(uint64_t row) {
        if (row - first_ >= rows_in_range_) {  // a row before first_ wraps far past it
            const std::vector<uint64_t>& firsts = piece_->firsts;
            const auto after = static_cast<size_t>(std::upper_bound(firsts.begin(), firsts.end(), row) - firsts.begin());
            range_ = &piece_->ranges[after - 1];
            first_ = firsts[after - 1];
            rows_in_range_ = firsts[after] - first_;
        }
        return row - first_;
    }

    const CutPiece* piece_{nullptr};
    size_t partition_keys_{0};
    const SortedCopy* range_{nullptr};
    uint64_t first_{0};          // the range's first row,
    uint64_t rows_in_range_{0};  // and its rows, 0 before any is read
    std::vector<uint32_t> at_ = std::vector<uint32_t>(kBatchSize);
};

// How many rows a worker finds the ranges of at a time.
constexpr size_t kStretchRows = 32768;

// Rows sampled for each range.
constexpr size_t kSampledRows = 32;

// Sorts big pieces in ranges and works out what a walk knows at every cut. Each pass goes over
// all the pieces at once, so neither one piece nor many leave workers idle.
class PieceCutter {
public:
    PieceCutter(QueryContext& ctx, const WindowShape& shape, WindowRows& rows) : ctx_(ctx), shape_(shape), layout_(shape.layout), rows_(rows), flags_(shape.layout, rows.parts), walkers_(ctx.threads) {}

    // Cuts the pieces past the split size, but leaves one whole when its ranges are refused their memory.
    // True when it cut every piece there is, so nothing reads the workers' rows any more.
    [[nodiscard]] bool Run() {
        MemoryReservation room(ctx_.budget, 0);
        (void)room.Pool({});  // the ranges outlive this pipeline, so they count off the floors
        // The biggest of the small pieces keeps its room if a floor is too small for it: it would go to disk otherwise.
        size_t biggest = 0;
        for (const size_t rows : rows_.piece_rows) biggest = rows > SplitRows() ? biggest : std::max(biggest, rows * flags_.RowBytes(layout_));
        MemoryReservation aside(ctx_.budget, 0);
        (void)aside.Pool({});
        if (biggest > kWorkerMinimumBytes && !aside.Grow(biggest)) return false;
        size_t scratch = 0;
        size_t holding_rows = 0;
        for (size_t p = 0; p < rows_.piece_rows.size(); ++p) {
            holding_rows += rows_.piece_rows[p] > 0 ? 1 : 0;
            scratch += Take(p, room);
        }
        aside = MemoryReservation();
        const size_t cut = pieces_.size();
        if (cut == 0) return false;

        ForEachTask(ctx_, pieces_.size(), [this](size_t i) { FindCuts(pieces_[i]); });
        ForEachTask(ctx_, stretches_.size(), [this](size_t i) { SortByRange(stretches_[i]); });
        ForEachTask(ctx_, ranges_.size(), [this](size_t i) { SortRange(*ranges_[i].first, ranges_[i].second); });
        ForEachTask(ctx_, pieces_.size(), [this](size_t i) { MarkCuts(pieces_[i]); });
        ForEachTask(ctx_, ranges_.size(), [this](size_t i, unsigned worker) {
            const auto& [c, r] = ranges_[i];
            Walker& w = WalkerAt(*c, worker);
            c->sums[r] = w.walk.AddUp(w.view, c->out->firsts[r], c->out->firsts[r + 1]);
        });
        ForEachTask(ctx_, pieces_.size(), [this](size_t i, unsigned worker) {
            Cutting& c = pieces_[i];
            Walker& w = WalkerAt(c, worker);
            c.out->points = w.walk.Chain(w.view, c.sums);
        });

        pieces_.clear();
        stretches_.clear();
        room.Shrink(scratch);
        (void)room.LeaveFloor();  // drops the spare grant
        rows_.reservations.push_back(std::move(room));
        return cut == holding_rows;
    }

private:
    // One piece being cut.
    struct Cutting {
        size_t piece;
        size_t rows;
        CutPiece* out;
        RangeCuts cuts;
        size_t first_stretch{0};                       // its stretches, in stretches_
        size_t stretches{0};
        std::vector<std::vector<ColumnBuffer>> edges;  // per range: the keys of its first and last row
        std::vector<RangeSum> sums;                    // per range
    };

    // What a worker reads the finished ranges with.
    struct Walker {
        CutPieceView view;
        WindowWalk walk;

        explicit Walker(const std::vector<WalkCall>& calls) : walk(calls) {}
    };

    // Some of a piece's rows in one part, sorted by the range they fall in.
    struct Stretch {
        const Cutting* piece;
        uint32_t part;
        const uint32_t* rows;
        size_t count;
        std::vector<uint32_t> by_range;
        std::vector<uint32_t> offsets;
    };

    // The most rows a piece keeps whole.
    [[nodiscard]] static size_t SplitRows() { return test_sizes.split_rows != 0 ? test_sizes.split_rows : kWindowSplitRows; }

    // Lines piece p up to be cut, its memory counted. Returns the bytes needed only until it's done.
    [[nodiscard]] size_t Take(size_t p, MemoryReservation& room) {
        const size_t rows = rows_.piece_rows[p];
        const size_t each = test_sizes.range_rows != 0 ? test_sizes.range_rows : kWindowRangeRows;
        const size_t ranges = std::min((rows + each - 1) / each, kMaxWindowRanges);
        if (rows <= SplitRows() || ranges < 2) return 0;

        const size_t stretch_rows = std::max(kStretchRows, rows / kMaxWindowRanges);
        const size_t first_stretch = stretches_.size();
        for (size_t i = 0; i < rows_.parts.size(); ++i) {
            const WindowPart& part = rows_.parts[i];
            for (size_t at = part.offsets[p]; at < part.offsets[p + 1]; at += stretch_rows) {
                stretches_.push_back(Stretch{nullptr, static_cast<uint32_t>(i), part.order.data() + at, std::min(stretch_rows, part.offsets[p + 1] - at), {}, {}});
            }
        }
        const size_t stretches = stretches_.size() - first_stretch;

        // The sample, the cuts and the edges are copied rows too.
        const size_t few = std::min(kSampledRows * ranges, rows) + 3 * ranges;
        const size_t scratch = rows * (flags_.KeyBytes(layout_) + sizeof(uint32_t)) + few * flags_.RowBytes(layout_) + stretches * (ranges + 1) * sizeof(uint32_t) + WindowWalk::SumBytes(shape_.calls.size(), ranges);
        const size_t kept = rows * (flags_.RowBytes(layout_) - flags_.KeyBytes(layout_)) + WindowWalk::PointBytes(shape_.calls.size(), ranges);
        if (!room.Grow(kept + scratch)) {
            stretches_.resize(first_stretch);
            return 0;
        }

        rows_.cut[p] = std::make_unique<CutPiece>();
        rows_.cut[p]->ranges.resize(ranges);
        Cutting cutting{p, rows, rows_.cut[p].get(), {}, first_stretch, stretches, {}, {}};
        cutting.edges.resize(ranges);
        cutting.sums.resize(ranges);
        pieces_.push_back(std::move(cutting));
        Cutting& taken = pieces_.back();
        for (size_t s = 0; s < stretches; ++s) stretches_[first_stretch + s].piece = &taken;
        for (size_t r = 0; r < ranges; ++r) ranges_.emplace_back(&taken, r);
        return scratch;
    }

    // Samples the piece evenly, so each part by its rows, and picks the cuts.
    void FindCuts(Cutting& c) const {
        const size_t ranges = c.out->ranges.size();
        const size_t count = std::min(kSampledRows * ranges, c.rows);
        std::vector<RowPlace> places;
        std::vector<std::vector<uint32_t>> picked(rows_.parts.size());
        size_t part = 0;
        size_t before = 0;  // the piece's rows in earlier parts
        for (size_t s = 0; s < count; ++s) {
            // One row from each stretch of the piece, not evenly spaced, which rows in a pattern would fool.
            const size_t from = c.rows * s / count;
            const size_t width = c.rows * (s + 1) / count - from;
            const size_t at = from + static_cast<size_t>((s * 0x9E3779B97F4A7C15ULL) >> 32) % width;
            const auto in_part = [&] { return rows_.parts[part].offsets[c.piece + 1] - rows_.parts[part].offsets[c.piece]; };
            while (at - before >= in_part()) {
                before += in_part();
                ++part;
            }
            const WindowPart& p = rows_.parts[part];
            picked[part].push_back(p.order[p.offsets[c.piece] + at - before]);
            places.push_back(RowPlace{static_cast<uint32_t>(part), picked[part].back()});
        }

        std::vector<ColumnBuffer> sample(layout_.arrays.size());
        for (size_t k = 0; k < sample.size(); ++k) {
            for (size_t i = 0; i < picked.size(); ++i) AppendRows(layout_.Columns(rows_.parts[i].keys, rows_.parts[i].kept)[k], layout_.arrays[k], picked[i].data(), picked[i].size(), sample[k]);
        }
        c.cuts = CutsFrom(layout_, sample, places, ranges);
    }

    // Finds the range of each of a stretch's rows and groups them by it.
    void SortByRange(Stretch& s) const {
        const WindowPart& part = rows_.parts[s.part];
        std::vector<uint32_t> range(s.count);
        FindRanges(layout_, s.piece->cuts, layout_.Columns(part.keys, part.kept), s.part, s.rows, s.count, range.data());
        SortIntoBuckets(s.count, s.piece->out->ranges.size(), [&](size_t i) { return range[i]; }, [&](size_t i) { return s.rows[i]; }, s.offsets, s.by_range);
    }

    // Copies a range's rows together and sorts them. Its first row waits for MarkCuts.
    void SortRange(Cutting& c, size_t r) const {
        const auto begin = stretches_.begin() + static_cast<std::ptrdiff_t>(c.first_stretch);
        const auto end = begin + static_cast<std::ptrdiff_t>(c.stretches);
        size_t rows = 0;
        for (auto s = begin; s != end; ++s) rows += s->offsets[r + 1] - s->offsets[r];
        const auto each = [&](auto take) {
            for (auto s = begin; s != end; ++s) {
                if (s->offsets[r + 1] > s->offsets[r]) take(s->part, s->by_range.data() + s->offsets[r], s->offsets[r + 1] - s->offsets[r]);
            }
        };
        SortedCopy& out = c.out->ranges[r];
        const std::vector<ColumnBuffer> keys = SortCopy(layout_, CopyTogether(layout_, rows_.parts, rows, each), rows, out);
        assert(rows > 0 && "a cut is a row, so every range has one");
        const uint32_t ends[] = {out.order.front(), out.order.back()};
        c.edges[r].resize(keys.size());
        for (size_t k = 0; k < keys.size(); ++k) AppendRows(keys[k], layout_.arrays[k], ends, 2, c.edges[r][k]);
    }

    // Numbers the ranges' rows, and marks each one's first by the last of the range before.
    void MarkCuts(Cutting& c) const {
        c.out->firsts.push_back(0);
        for (const SortedCopy& range : c.out->ranges) c.out->firsts.push_back(c.out->firsts.back() + range.order.size());
        const uint32_t first = 0;
        const uint32_t last = 1;
        for (size_t r = 1; r < c.edges.size(); ++r) {
            std::vector<ColumnBuffer> pair(layout_.key_types.size());
            for (size_t k = 0; k < pair.size(); ++k) {
                AppendRows(c.edges[r - 1][k], layout_.arrays[k], &last, 1, pair[k]);
                AppendRows(c.edges[r][k], layout_.arrays[k], &first, 1, pair[k]);
            }
            c.out->ranges[r].marks[0] = MarksOf(layout_, pair, {0, 1})[1];
        }
    }

    // A worker's walk, looking at this piece.
    [[nodiscard]] Walker& WalkerAt(const Cutting& c, unsigned worker) {
        std::unique_ptr<Walker>& w = walkers_[worker];
        if (!w) w = std::make_unique<Walker>(shape_.calls);
        w->view.Look(*c.out, shape_.partition_keys);
        return *w;
    }

    QueryContext& ctx_;
    const WindowShape& shape_;
    const SortLayout& layout_;
    WindowRows& rows_;
    const FlagColumns flags_;
    std::deque<Cutting> pieces_;  // never moved: the lists below point into it
    std::vector<Stretch> stretches_;
    std::vector<std::pair<Cutting*, size_t>> ranges_;
    std::vector<std::unique_ptr<Walker>> walkers_;  // per worker
};

//  Sink

// One worker's rows and its scratch for a batch.
struct WindowLocal : LocalState {
    WindowPart part;
    std::vector<uint64_t> hashes;    // per row, of its partition keys; empty when there are none
    std::vector<Vector> key_values;  // one batch's, for keys that aren't bare columns
    std::vector<Vector> arg_values;
    std::vector<uint64_t> entry_hashes;
    EvalScratch scratch;
    MemoryReservation reservation;   // what the rows take, after every Consume, and a spill's buffers
    size_t counted{0};               // the rows' part of that
    bool pooled{false};              // Finalize moved that part into one pooled reservation
    SpillPlace place;
    bool spill_everything{false};
    std::unique_ptr<PartedFile> parted;  // made on the first spill; after the reservation its buffers count in
    std::unique_ptr<TempFile> file;      // without partition keys, sorted runs
    std::vector<Run> runs;

    [[nodiscard]] bool Spilled() const { return parted != nullptr || !runs.empty(); }
};

// Makes every NaN the same NaN and -0 a 0 from row `from` on, so keys that tie compare alike.
void FoldDoubles(ColumnBuffer& keys, size_t from) {
    for (size_t i = from; i < keys.f64.size(); ++i) {
        const uint64_t bits = detail::DoubleBits(keys.f64[i]);
        std::memcpy(&keys.f64[i], &bits, sizeof(bits));
    }
}

// Keeps every row, its keys and arguments worked out once, and cuts them into pieces by a hash
// of the partition keys. Rows past the budget go to disk, by spill partition or as sorted runs.
class WindowSink final : public Sink {
public:
    WindowSink(WindowSpec spec, std::vector<std::unique_ptr<CompiledExpr>> args, std::shared_ptr<const WindowShape> shape, SharedOutput<WindowRows> out) : columns_(std::move(spec.columns)), args_(std::move(args)), shape_(std::move(shape)), out_(std::move(out)) {
        for (auto* keys : {&spec.partition_keys, &spec.order_keys}) {
            for (std::unique_ptr<CompiledExpr>& key : *keys) keys_.push_back(std::move(key));
        }
    }

    // A local without a budget, so it never spills.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return NewLocal(); }

    // A local counted against this worker's budget, spilling to the query's temp directory.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = NewLocal();
        local->reservation = MemoryReservation(ctx.budget, worker);
        local->place = SpillPlace{ctx.temp_dir, ctx.spill};
        local->spill_everything = ctx.spill_everything;
        return local;
    }

    // Copies the active rows' keys, kept columns and arguments, and hashes the partition keys.
    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<WindowLocal&>(local);
        WindowPart& part = l.part;
        const uint32_t n = in.Active();
        if (n == 0) return;
        const size_t before = part.kept.rows;
        if (shape_->partition_keys > 0) l.hashes.resize(before + n, 0);

        for (size_t k = 0; k < keys_.size(); ++k) {
            const Vector& v = ValuesFor(*keys_[k], in, l.key_values[k], l.scratch);
            if (k < shape_->partition_keys) detail::HashKey(v, in.sel, n, l.hashes.data() + before, l.entry_hashes);
            Append(v, in.sel, part.keys.columns[k], part.keys.arena);
            FoldDoubles(part.keys.columns[k], before);
        }
        for (size_t k = 0; k < columns_.size(); ++k) {
            const Vector& v = in.slots[columns_[k]];
            assert(v.Type() == shape_->layout.kept_types[k] && "kept column holds another type");
            Append(v, in.sel, part.kept.columns[k], part.kept.arena);
        }
        for (size_t a = 0; a < args_.size(); ++a) {
            Append(ValuesFor(*args_[a], in, l.arg_values[a], l.scratch), in.sel, part.kept.columns[columns_.size() + a], part.kept.arena);
        }
        part.keys.rows += n;
        part.kept.rows += n;

        if (l.spill_everything || !CountTo(l, HeldBytes(l))) Spill(l);
    }

    // Keeps the worker's rows, arenas and all, until Finalize.
    void Combine(std::unique_ptr<LocalState> local) override { parts_.push_back(std::move(local)); }

    // Buckets each worker's rows by piece and hands them over; those that can't stay counted go to disk.
    // With two workers or more, big pieces in memory are sorted here, in ranges.
    void Finalize(QueryContext& ctx) override {
        size_t rows = 0;
        for (size_t i = 0; i < parts_.size(); ++i) {
            CheckSortRows(Part(i).part.kept.rows);
            rows += Part(i).part.kept.rows;
        }
        const bool spilled = AnySpilled();
        const size_t pieces = shape_->partition_keys == 0 ? 1 : PieceCount(rows);
        ForEachTask(ctx, parts_.size(), [&](size_t i) {
            WindowLocal& l = Part(i);
            if (l.parted) l.parted->Flush();
            if (l.part.kept.rows == 0) return;
            // Rows beside spilled ones are bucketed by spill partition, once it's known which stay.
            if (!(spilled ? KeepOnlyRows(l, kSpillPartitions) : CutIntoPieces(l, pieces))) SpillLast(l);
        });
        std::optional<MemoryReservation> pooled = LeaveFloors(ctx);
        const bool in_pool = pooled.has_value();

        WindowRows& out = out_.Mutable();
        if (pooled) out.reservations.push_back(std::move(*pooled));
        const bool on_disk = AnySpilled();
        if (on_disk) {
            FinishSpilled(ctx, out);
        } else {
            out.piece_rows.assign(pieces, 0);
        }
        for (size_t i = 0; i < parts_.size(); ++i) {
            if (Part(i).part.kept.rows == 0) continue;
            const std::vector<size_t>& offsets = Part(i).part.offsets;
            for (size_t p = 0; p < out.piece_rows.size(); ++p) out.piece_rows[p] += offsets[p + 1] - offsets[p];
            out.parts.push_back(std::move(Part(i).part));
            out.reservations.push_back(std::move(Part(i).reservation));
        }
        parts_.clear();
        out.cut.resize(out.piece_rows.size());
        if (!on_disk && ctx.threads > 1 && PieceCutter(ctx, *shape_, out).Run()) KeepStringsAlone(ctx, out, in_pool);
        SharedOutput<WindowRows> done = std::move(out_);  // the source's reference is the last
    }

private:
    // Empty stores, and one vector per key and argument for a batch's values.
    [[nodiscard]] std::unique_ptr<WindowLocal> NewLocal() const {
        auto local = std::make_unique<WindowLocal>();
        local->part = NewPart();
        for (const auto& key : keys_) local->key_values.emplace_back(key->Type());
        for (const auto& arg : args_) local->arg_values.emplace_back(arg->Type());
        return local;
    }

    [[nodiscard]] WindowPart NewPart() const {
        WindowPart part;
        part.keys = ColumnStore(shape_->layout.key_types.size());
        part.kept = ColumnStore(shape_->layout.kept_types.size());
        return part;
    }

    // Combined part i.
    [[nodiscard]] WindowLocal& Part(size_t i) { return static_cast<WindowLocal&>(*parts_[i]); }

    // The rows by the sort's row estimate, whose 4 bytes for an order index are the piece order's.
    [[nodiscard]] size_t RowsHeldBytes(const WindowPart& p) const {
        return p.kept.rows * shape_->layout.row_bytes + p.keys.arena.BytesUsed() + p.kept.arena.BytesUsed() + NullFlagBytes(p.keys.columns) + NullFlagBytes(p.kept.columns);
    }

    // The worker's rows and their hashes.
    [[nodiscard]] size_t HeldBytes(const WindowLocal& l) const { return RowsHeldBytes(l.part) + l.hashes.size() * sizeof(uint64_t); }

    // What a list of so many pieces takes; it may have to become one of spill partitions.
    [[nodiscard]] size_t OffsetBytes(size_t pieces) const { return (std::max(pieces, shape_->partition_keys > 0 ? kSpillPartitions : 1) + 1) * sizeof(size_t); }

    // Brings the count to the rows' bytes. Refused, a spill's buffers are written out to make room;
    // false when that isn't enough.
    [[nodiscard]] static bool CountTo(WindowLocal& l, size_t bytes) {
        if (bytes < l.counted) {
            l.reservation.Shrink(l.counted - bytes);
        } else if (!l.reservation.Grow(bytes - l.counted)) {
            if (!l.parted) return false;
            l.parted->Flush();
            if (!l.reservation.Grow(bytes - l.counted)) return false;
        }
        l.counted = bytes;
        return true;
    }

    // Writes out every row the worker holds, and frees them. They stay counted until then.
    void Spill(WindowLocal& l) const {
        const SortLayout& layout = shape_->layout;
        const size_t rows = l.part.kept.rows;
        CheckSortRows(rows);
        if (rows > 0) {
            const SortColumns cols = layout.Columns(l.part.keys, l.part.kept);
            if (shape_->partition_keys > 0) {
                if (!l.parted) l.parted = std::make_unique<PartedFile>(*shape_, 0, l.place, l.reservation);
                l.parted->Add(cols, nullptr, rows);
            } else {
                if (!l.file) l.file = l.place.Open();
                l.runs.push_back(WriteRunBlocks(layout, cols, SortedOrder(layout, cols, rows), *l.file));
                l.file->FinishWriting();  // so no buffer waits uncounted for the next run
            }
        }
        l.part = NewPart();
        l.hashes = std::vector<uint64_t>();
        l.reservation.Shrink(std::exchange(l.counted, 0));
    }

    // Spills at Finalize, when no more rows come: the buffers' room goes back too.
    void SpillLast(WindowLocal& l) const {
        Spill(l);
        if (l.parted) l.parted->Flush();
    }

    // Frees the hashes, and counts the rows and their list of pieces alone; false when that's refused.
    [[nodiscard]] bool KeepOnlyRows(WindowLocal& l, size_t pieces) const {
        l.hashes = std::vector<uint64_t>();
        return CountTo(l, RowsHeldBytes(l.part) + OffsetBytes(pieces));
    }

    // Counting-sorts the worker's rows by their hash's top bits. The hashes go after.
    // False, with nothing done, when there's no room for the list of pieces.
    [[nodiscard]] bool CutIntoPieces(WindowLocal& l, size_t pieces) const {
        WindowPart& part = l.part;
        const size_t rows = part.kept.rows;
        if (!CountTo(l, HeldBytes(l) + OffsetBytes(pieces))) return false;

        if (pieces == 1) {
            part.offsets = {0, rows};
            part.order.resize(rows);
            std::iota(part.order.begin(), part.order.end(), uint32_t{0});
        } else {
            const int shift = 64 - __builtin_ctzll(pieces);
            SortIntoBuckets(rows, pieces, [&l, shift](size_t r) { return l.hashes[r] >> shift; }, [](size_t r) { return static_cast<uint32_t>(r); }, part.offsets, part.order);
        }
        return KeepOnlyRows(l, pieces);
    }

    // The rows outlive this pipeline, so their counts pool, or each part stays on its floor or leaves it,
    // the biggest stuck one spilling until the rest can. Without partition keys one spill takes them all.
    [[nodiscard]] std::optional<MemoryReservation> LeaveFloors(QueryContext& ctx) {
        while (shape_->partition_keys > 0 || !AnySpilled()) {
            std::optional<MemoryReservation> pooled =
                PoolParts(ctx.budget, parts_.size(), [this](size_t i) -> WindowLocal& { return Part(i); }, [](const WindowLocal& l) { return l.counted; });
            if (pooled) return pooled;
            WindowLocal* stuck = nullptr;
            for (size_t i = 0; i < parts_.size(); ++i) {
                WindowLocal& l = Part(i);
                if (l.reservation.Kept() || (ctx.MayKeepOnFloors() && MemoryReservation::KeepOnFloors({&l.reservation}))) continue;
                if (l.reservation.LeaveFloor() > 0 && (stuck == nullptr || l.counted > stuck->counted)) stuck = &l;
            }
            if (stuck == nullptr) return std::nullopt;
            SpillLast(*stuck);
        }
        return std::nullopt;
    }

    [[nodiscard]] bool AnySpilled() const {
        return std::any_of(parts_.begin(), parts_.end(), [](const std::unique_ptr<LocalState>& part) { return static_cast<const WindowLocal&>(*part).Spilled(); });
    }

    // Hands over the files, and buckets the rows still in memory by the same spill partitions.
    // Without partition keys every row goes into a run, so that one merge takes them all.
    void FinishSpilled(QueryContext& ctx, WindowRows& out) {
        const bool parted = shape_->partition_keys > 0;
        out.piece_rows.assign(parted ? kSpillPartitions : 1, 0);
        std::vector<HashSpans> spans(parts_.size());
        ForEachTask(ctx, parts_.size(), [&](size_t i) {
            WindowLocal& l = Part(i);
            if (!parted) {
                Spill(l);
                return;
            }
            if (l.parted) spans[i] = l.parted->Spans();
            PartitionFinder finder(*shape_, 0);
            const size_t rows = l.part.kept.rows;
            std::vector<uint8_t> partition(rows);
            finder.Find(shape_->layout.Columns(l.part.keys, l.part.kept), nullptr, 0, rows, partition.data());
            SortIntoBuckets(rows, kSpillPartitions, [&](size_t r) { return partition[r]; }, [](size_t r) { return static_cast<uint32_t>(r); }, l.part.offsets, l.part.order);
            for (size_t p = 0; p < kSpillPartitions; ++p) spans[i][p].Add(finder.Spans()[p]);
        });
        for (size_t i = 0; i < parts_.size(); ++i) {
            WindowLocal& l = Part(i);
            for (const Run& run : l.runs) {
                for (const RunBlock& block : run.blocks) out.piece_rows[0] += block.rows;
            }
            out.runs.insert(out.runs.end(), std::make_move_iterator(l.runs.begin()), std::make_move_iterator(l.runs.end()));
            if (l.file) out.run_files.push_back(std::move(l.file));
            if (!l.parted) continue;
            std::optional<SpillFile> file = l.parted->Take();
            l.parted.reset();  // before its reservation moves
            if (file) out.files.push_back(std::move(*file));
        }
        if (!parted) return;

        uint64_t on_disk = 0;
        for (size_t p = 0; p < kSpillPartitions; ++p) {
            HashSpan span;
            for (const HashSpans& s : spans) span.Add(s[p]);
            out.one_hash.push_back(span.One() ? 1 : 0);
            size_t rows = 0;
            for (const SpillFile& file : out.files) rows += file.rows[p];
            on_disk += rows > 0 ? 1 : 0;
            out.piece_rows[p] += rows;
        }
        if (ctx.spill != nullptr) ctx.spill->partitions += on_disk;
    }

    // Frees the workers' rows once every piece has its own copy; the copies' strings are still in the arenas.
    void KeepStringsAlone(QueryContext& ctx, WindowRows& out, bool pooled) const {
        for (size_t i = 0; i < out.parts.size(); ++i) {
            const WindowPart& part = out.parts[i];
            MemoryReservation& r = out.reservations[pooled ? 0 : i];
            r.Shrink(RowsHeldBytes(part) + OffsetBytes(out.piece_rows.size()) - part.kept.arena.BytesUsed());
            (void)r.LeaveFloor();  // drops the spare grant
        }
        ForEachTask(ctx, out.parts.size(), [&out](size_t i) {
            WindowPart& part = out.parts[i];
            part.keys = ColumnStore();
            part.kept.columns = std::vector<ColumnBuffer>();
            part.order = std::vector<uint32_t>();
            part.offsets = std::vector<size_t>();
        });
    }

    std::vector<uint32_t> columns_;                    // input slots handed up
    std::vector<std::unique_ptr<CompiledExpr>> keys_;  // partition keys, then order keys
    std::vector<std::unique_ptr<CompiledExpr>> args_;  // arguments that aren't kept columns
    std::shared_ptr<const WindowShape> shape_;
    SharedOutput<WindowRows> out_;
    std::vector<std::unique_ptr<LocalState>> parts_;  // one per worker, after Combine
};

//  Source

// Rows a worker has still to take: a piece the sink left, or a part of one that a split wrote.
struct PieceRows {
    const SpillFile* split{nullptr};  // null: the sink's
    size_t at{0};                     // which piece, or which part
    int level{-1};                    // the level that parted them last; -1 for a piece never spilled
    bool lone{false};                 // no split parts them
};

// Calls fn for each spill file holding some of the rows, in its partition in.at.
template <typename Fn>
void EachFile(const WindowRows& from, const PieceRows& in, Fn fn) {
    if (in.split != nullptr) {
        fn(*in.split);
        return;
    }
    for (const SpillFile& file : from.files) fn(file);
}

// Calls fn(part, row numbers, how many) for each worker's rows still in memory.
template <typename Fn>
void EachPart(const WindowRows& from, const PieceRows& in, Fn fn) {
    if (in.split != nullptr) return;
    for (size_t i = 0; i < from.parts.size(); ++i) {
        const std::vector<size_t>& offsets = from.parts[i].offsets;
        if (offsets[in.at + 1] > offsets[in.at]) fn(i, from.parts[i].order.data() + offsets[in.at], offsets[in.at + 1] - offsets[in.at]);
    }
}

// Brings what the reservation counts to bytes. False when that's refused and they're too many to go uncounted.
[[nodiscard]] bool CountUnlessSmall(MemoryReservation& reservation, size_t bytes) {
    if (bytes <= reservation.Bytes()) {
        reservation.Shrink(reservation.Bytes() - bytes);
        return true;
    }
    return reservation.Grow(bytes - reservation.Bytes()) || bytes <= kUncountedBytes;
}

// A piece sorted in memory by the worker that walks it.
class MemoryPiece final : public SortedPiece {
public:
    // Copies the rows together, from memory and from disk, sorts them and marks where their keys change.
    // The reservation counts what's kept. False, with nothing held, when the budget refuses it.
    [[nodiscard]] bool Take(const WindowShape& shape, const WindowRows& from, const PieceRows& in, MemoryReservation& reservation) {
        Clear(reservation);
        const SortLayout& layout = shape.layout;
        const FlagColumns flags(layout, from.parts);
        size_t rows = 0;
        size_t strings = 0;  // of those on disk, at most
        EachPart(from, in, [&](size_t, const uint32_t*, size_t n) { rows += n; });
        const size_t fixed = layout.row_bytes - sizeof(uint32_t) - layout.string_columns.size() * (sizeof(StringRef) - sizeof(uint32_t));
        EachFile(from, in, [&](const SpillFile& file) {
            rows += file.rows[in.at];
            strings += file.bytes[in.at] - file.rows[in.at] * fixed;
        });
        // Its row numbers are 32 bits; one on disk has no such limit.
        if (rows > std::numeric_limits<uint32_t>::max() || !CountUnlessSmall(reservation, rows * flags.RowBytes(layout) + strings)) return false;

        std::vector<ColumnBuffer> all = CopyTogether(layout, from.parts, rows, [&](auto take) { EachPart(from, in, take); });
        EachFile(from, in, [&](const SpillFile& file) { file.ReadPartition(in.at, all, strings_); });
        if (!CountUnlessSmall(reservation, rows * (layout.row_bytes + sizeof(uint32_t)) + NullFlagBytes(all) + strings_.BytesUsed())) {
            all.clear();
            Clear(reservation);
            return false;
        }

        partition_keys_ = shape.partition_keys;
        const std::vector<ColumnBuffer> keys = SortCopy(layout, std::move(all), rows, rows_);
        reservation.Shrink(std::min(reservation.Bytes(), rows * layout.key_bytes + NullFlagBytes(keys)));
        return true;
    }

    // Frees the rows and gives back everything the reservation counts for them.
    void Clear(MemoryReservation& reservation) {
        rows_ = SortedCopy{};
        strings_ = StringArena();
        reservation.Shrink(reservation.Bytes());
    }

    [[nodiscard]] size_t Rows() const override { return rows_.order.size(); }
    [[nodiscard]] bool StartsTies(size_t row, size_t order_keys) override { return row == 0 || rows_.marks[row] < partition_keys_ + order_keys; }

    void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena&) override {
        for (uint32_t i = 0; i < n; ++i) at_[i] = rows_.order[rows[i]];
        parallel::Gather(rows_.kept[column], at_.data(), n, out);
    }

private:
    SortedCopy rows_;
    StringArena strings_;  // of rows that came from disk
    size_t partition_keys_{0};
    std::vector<uint32_t> at_ = std::vector<uint32_t>(kBatchSize);
};

// A split's file, kept while pieces at `depth` or past it still read it.
struct SplitFile {
    std::unique_ptr<SpillFile> file;
    size_t depth{0};
};

// The piece a worker is walking, or the range of one, and the row its next batch starts at.
struct WindowSourceLocal : LocalState {
    MemoryReservation reservation;  // the piece, when it's this worker's alone, or what makes one
    SpillPlace place;
    std::vector<PieceRows> pending;  // the morsel's rows not taken yet, the next ones last
    std::vector<SplitFile> splits;   // the splits those read, the newest last
    MemoryPiece piece;
    std::unique_ptr<DiskPiece> disk;
    CutPieceView view;
    SortedPiece* walked{nullptr};   // whichever of the three it is
    WindowWalk walk;
    size_t next{0};
    size_t end{0};
    std::vector<uint64_t> rows = std::vector<uint64_t>(kBatchSize);
    StringArena strings;  // the batch's

    explicit WindowSourceLocal(const std::vector<WalkCall>& calls) : walk(calls) {}
};

// Hands out the pieces, one a morsel, which its worker sorts and walks, and a cut one's ranges.
// One that doesn't fit is parted at the next spill level; one that can't be is sorted on disk.
class WindowSource final : public Source {
public:
    WindowSource(std::shared_ptr<const WindowShape> shape, std::shared_ptr<const WindowRows> rows) : shape_(std::move(shape)), rows_(std::move(rows)) {}

    // Pieces no partition hashed to are left out. The blocks' test cap is read here.
    void Prepare(QueryContext&) override {
        morsels_.clear();
        info_ = WindowInfo{};
        block_rows_ = test_block_rows;
        for (size_t p = 0; p < rows_->piece_rows.size(); ++p) {
            if (rows_->piece_rows[p] == 0) continue;
            ++info_.pieces;
            if (std::any_of(rows_->files.begin(), rows_->files.end(), [p](const SpillFile& file) { return file.rows[p] > 0; })) ++info_.spilled_partitions;
            const size_t ranges = rows_->cut[p] ? rows_->cut[p]->ranges.size() : 0;
            info_.ranges += ranges;
            for (size_t r = 0; r < std::max<size_t>(ranges, 1); ++r) morsels_.push_back(Morsel{p, r});
        }
    }

    [[nodiscard]] size_t MorselCount() const override { return morsels_.size(); }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<WindowSourceLocal>(shape_->calls); }

    // A local whose pieces count against this worker's budget and go to the query's temp directory.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<WindowSourceLocal>(shape_->calls);
        local->reservation = MemoryReservation(ctx.budget, worker);
        local->place = SpillPlace{ctx.temp_dir, ctx.spill};
        return local;
    }

    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<WindowSourceLocal&>(local);
        const Morsel& m = morsels_[morsel];
        const CutPiece* cut = rows_->cut[m.piece].get();
        if (cut == nullptr) {
            const bool spilled = !rows_->files.empty();
            l.pending.assign(1, PieceRows{nullptr, m.piece, spilled ? 0 : -1, shape_->partition_keys == 0 || (spilled && rows_->one_hash[m.piece] != 0)});
            l.next = l.end = 0;
            return;
        }
        LetGo(l);
        l.view.Look(*cut, shape_->partition_keys);
        l.walked = &l.view;
        l.walk.Start(l.view, cut->points[m.range], cut->points[m.range + 1]);
        l.next = cut->firsts[m.range];
        l.end = cut->firsts[m.range + 1];
    }

    // The kept columns of the morsel's next rows, then every call's answers.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<WindowSourceLocal&>(local);
        if (l.next == l.end && !NextPiece(l)) return false;
        const auto most = static_cast<uint32_t>(std::min<size_t>(kBatchSize, l.end - l.next));
        std::iota(l.rows.begin(), l.rows.begin() + most, l.next);
        const uint32_t asked = l.walked->Stretch(l.rows.data(), most, shape_->string_reads > 0);

        ShapeBatch(out, shape_->out_types);
        out.Reset(asked);
        l.strings.Clear();
        const uint32_t n = l.walk.Fill(l.next, asked, out, shape_->handed_up);
        if (n < asked) {
            out.rows = n;
            out.sel.SetAll(n);
        }
        for (size_t k = 0; k < shape_->handed_up; ++k) l.walked->Gather(k, l.rows.data(), n, out.slots[k], l.strings);
        assert(NullsOnlyWhereAllowed(out) && "a NULL in a window's answer that can't be NULL");
        l.next += n;
        return true;
    }

    // The pipeline is done: the rows, their counts, arenas and files go.
    void PipelineDone() override { rows_.reset(); }

    // Tests only: how the rows were cut up, and what became of the pieces that didn't fit.
    [[nodiscard]] WindowInfo Info() const {
        WindowInfo info = info_;
        info.splits = splits_.load(std::memory_order_relaxed);
        info.disk_pieces = disk_pieces_.load(std::memory_order_relaxed);
        info.block_writes = block_writes_.load(std::memory_order_relaxed);
        info.block_reads = block_reads_.load(std::memory_order_relaxed);
        return info;
    }

private:
    // A piece, or one range of it.
    struct Morsel {
        size_t piece;
        size_t range;
    };

    // Frees the piece this worker had to itself.
    static void LetGo(WindowSourceLocal& l) {
        l.disk.reset();
        l.piece.Clear(l.reservation);
    }

    // Starts on the morsel's next rows: in memory when they fit, else parted again, else on disk.
    // False once there are none. Splits end, as each is a level deeper than the last.
    bool NextPiece(WindowSourceLocal& l) const {
        LetGo(l);
        for (;;) {
            // Parts are taken newest first, so a split with none left is the newest.
            while (!l.splits.empty() && l.splits.back().depth >= l.pending.size()) l.splits.pop_back();
            if (l.pending.empty()) return false;
            const PieceRows in = l.pending.back();
            l.pending.pop_back();
            if (rows_->runs.empty() && l.piece.Take(*shape_, *rows_, in, l.reservation)) {
                l.walked = &l.piece;
            } else if (!in.lone && in.level < kMaxSpillLevel && !OneHash(in)) {
                Split(in, l);
                continue;
            } else {
                SortOnDisk(in, l);
                l.walked = l.disk.get();
            }
            l.walk.Start(*l.walked);
            l.next = 0;
            l.end = l.walked->Rows();
            return true;
        }
    }

    // True when a piece that never spilled holds one hash alone. Of rows on disk that's known already.
    [[nodiscard]] bool OneHash(const PieceRows& in) const {
        if (in.level >= 0) return false;
        PartitionFinder finder(*shape_, 0);
        std::vector<uint8_t> partition(kBatchSize);
        HashSpan all;
        EachPart(*rows_, in, [&](size_t i, const uint32_t* rows, size_t n) {
            const SortColumns cols = shape_->layout.Columns(rows_->parts[i].keys, rows_->parts[i].kept);
            for (size_t at = 0; at < n && all.One(); at += kBatchSize) {
                finder.Find(cols, rows, at, std::min<size_t>(kBatchSize, n - at), partition.data());
                for (const HashSpan& span : finder.Spans()) all.Add(span);
            }
        });
        return all.One();
    }

    // Writes the rows to a new file by the next level's partitions, and queues each part. When one part
    // took them all, another level could do the same, so it isn't tried.
    void Split(const PieceRows& in, WindowSourceLocal& l) const {
        const SortLayout& layout = shape_->layout;
        PartedFile parted(*shape_, in.level + 1, l.place, l.reservation);
        EachPart(*rows_, in, [&](size_t i, const uint32_t* rows, size_t n) { parted.Add(layout.Columns(rows_->parts[i].keys, rows_->parts[i].kept), rows, n); });
        EachBlock(in, [&](const std::vector<ColumnBuffer>& block, size_t rows) { parted.Add(layout.Columns(block), nullptr, rows); });
        std::optional<SpillFile> written = parted.Take();
        if (!written) return;
        splits_.fetch_add(1, std::memory_order_relaxed);
        l.splits.push_back(SplitFile{std::make_unique<SpillFile>(std::move(*written)), l.pending.size()});
        const SpillFile& file = *l.splits.back().file;
        const auto parts = std::count_if(file.rows.begin(), file.rows.end(), [](uint64_t rows) { return rows > 0; });
        for (size_t p = 0; p < kSpillPartitions; ++p) {
            if (file.rows[p] > 0) l.pending.push_back(PieceRows{&file, p, in.level + 1, parts == 1 || parted.Spans()[p].One()});
        }
    }

    // Calls fn(columns, rows) for each block of the rows on disk, one at a time.
    template <typename Fn>
    void EachBlock(const PieceRows& in, Fn fn) const {
        std::vector<ColumnBuffer> block;
        StringArena strings;
        EachFile(*rows_, in, [&](const SpillFile& file) {
            for (const uint64_t at : file.blocks[in.at]) {
                for (ColumnBuffer& b : block) ClearBuffer(b);
                strings.Clear();
                file.ReadBlockAt(at, block, strings);
                fn(block, RowsIn(block[0]));
            }
        });
    }

    // How many values a buffer holds; it uses one array.
    [[nodiscard]] static size_t RowsIn(const ColumnBuffer& b) { return b.i64.size() + b.i128.size() + b.f64.size() + b.str.size(); }

    // Sorts the rows on disk into one run, and leaves l.disk to read it. It never fails for memory: with none
    // it sorts a little at a time, merges two runs at a time, and reads one block at a time.
    void SortOnDisk(const PieceRows& in, WindowSourceLocal& l) const {
        disk_pieces_.fetch_add(1, std::memory_order_relaxed);
        std::unique_ptr<TempFile> file;
        std::vector<Run> written;
        if (rows_->runs.empty()) {
            file = l.place.Open();
            written = WriteRuns(in, l, *file);
            file->FinishWriting();
        }
        const std::vector<Run>& all = rows_->runs.empty() ? written : rows_->runs;
        std::vector<const Run*> runs;
        for (const Run& run : all) runs.push_back(&run);

        size_t want = kRunBlockBytes;  // the block being written, then one of each run read
        for (size_t i = 0; i < std::min(runs.size(), kMergedRuns); ++i) want += SlotBytes(*runs[i]);
        const size_t counted = GrowUpTo(l.reservation, want);
        const size_t room = counted - std::min(counted, kRunBlockBytes);
        std::unique_ptr<MergedRuns> merged;
        while (RunsThatFit(runs, 0, room, kMergedRuns) < runs.size()) {
            // The last pass's file goes only now, all its runs read.
            merged = MergeOnce(shape_->layout, runs, counted, kMergedRuns, l.place);
            runs.clear();
            for (const Run& run : merged->runs) runs.push_back(&run);
        }
        l.disk = std::make_unique<DiskPiece>(shape_->layout, shape_->partition_keys, runs, room, l.place, block_rows_, block_reads_);
        l.reservation.Shrink(l.reservation.Bytes());
        l.disk->TakeRoom(l.reservation, shape_->places, shape_->string_reads);
        block_writes_.fetch_add(l.disk->Blocks(), std::memory_order_relaxed);
    }

    // Writes the rows as sorted runs. Those in the workers' parts are sorted where they lie, by number, so they're
    // never held twice; those on disk come in as many at a time as the budget holds.
    [[nodiscard]] std::vector<Run> WriteRuns(const PieceRows& in, WindowSourceLocal& l, TempFile& file) const {
        const SortLayout& layout = shape_->layout;
        std::vector<Run> runs;
        EachPart(*rows_, in, [&](size_t i, const uint32_t* rows, size_t n) {
            const SortColumns cols = layout.Columns(rows_->parts[i].keys, rows_->parts[i].kept);
            for (size_t taken = 0; taken < n;) {
                size_t m = n - taken;
                while (!l.reservation.Grow(m * sizeof(uint32_t)) && m * sizeof(uint32_t) > kRunBlockBytes) m = (m + 1) / 2;
                runs.push_back(WriteRunBlocks(layout, cols, SortedOrder(layout, cols, std::vector<uint32_t>(rows + taken, rows + taken + m)), file));
                l.reservation.Shrink(l.reservation.Bytes());
                taken += m;
            }
        });

        std::vector<ColumnBuffer> held(layout.arrays.size());
        StringArena strings;
        size_t held_rows = 0;
        const auto write = [&] {
            if (held_rows == 0) return;
            const SortColumns cols = layout.Columns(held);
            runs.push_back(WriteRunBlocks(layout, cols, SortedOrder(layout, cols, held_rows), file));
            held = std::vector<ColumnBuffer>(layout.arrays.size());
            strings = StringArena();
            held_rows = 0;
            l.reservation.Shrink(l.reservation.Bytes());
        };
        EachFile(*rows_, in, [&](const SpillFile& from) {
            for (const uint64_t at : from.blocks[in.at]) {
                from.ReadBlockAt(at, held, strings);
                held_rows = RowsIn(held[0]);
                if (!CountUnlessSmall(l.reservation, held_rows * layout.row_bytes + NullFlagBytes(held) + strings.BytesUsed())) write();
            }
        });
        write();
        return runs;
    }

    // For an assert: calls that can't be NULL, and flags, have no NULL array in use.
    [[nodiscard]] bool NullsOnlyWhereAllowed(const Batch& out) const {
        size_t slot = shape_->handed_up;
        for (size_t c = 0; c < shape_->calls.size(); ++c) {
            if (shape_->may_be_null[c] == 0 && out.slots[slot].HasNulls()) return false;
            ++slot;
            if (shape_->calls[c].flags_default && out.slots[slot++].HasNulls()) return false;
        }
        return true;
    }

    std::shared_ptr<const WindowShape> shape_;
    std::shared_ptr<const WindowRows> rows_;
    std::vector<Morsel> morsels_;
    WindowInfo info_;
    size_t block_rows_{0};  // set by Prepare
    mutable std::atomic<size_t> splits_{0};
    mutable std::atomic<size_t> disk_pieces_{0};
    mutable std::atomic<size_t> block_writes_{0};
    mutable std::atomic<size_t> block_reads_{0};
};

//  The spec

// Throws unless a call has the arguments its function takes, and its keys and flag make sense.
void CheckCall(const WindowCallSpec& call, size_t order_keys) {
    const size_t n = call.args.size();
    const auto whole = [&call](size_t a) { return call.args[a]->Type().kind == Kind::INTEGER; };
    bool fits = false;
    bool neighbor = false;
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: fits = n == 0; break;
        case WindowFunc::NTILE: fits = n == 1 && whole(0); break;
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
            neighbor = true;
            fits = n == 1 || (n == 2 && whole(1));
            break;
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE: fits = n == 1; break;
        case WindowFunc::NTH_VALUE: fits = n == 2 && whole(1); break;
        case WindowFunc::AGGREGATE:
            fits = call.aggregate != Aggregate::Func::SUM_COUNTS && (n == 1 || (n == 0 && call.aggregate == Aggregate::Func::COUNT));
            break;
    }
    if (!fits || call.order_keys > order_keys || (call.flags_default && !neighbor)) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't run this window call");
    }
}

// The value a call reads, which every function that isn't a position or a count has.
const CompiledExpr& ValueOf(const WindowCallSpec& call) {
    if (call.args.empty()) throw DatabaseException(sqlstate::kInternalError, "a window call without its argument");
    return *call.args[0];
}

}  // namespace

// Sink and source share the shape and the rows, so neither outlives what it reads.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Source>> MakeWindow(WindowSpec spec) {
    const size_t order_keys = spec.order_keys.size();
    if (spec.ascending.size() != order_keys || spec.nulls_first.size() != order_keys || spec.columns.size() != spec.types.size()) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor's window spec has mismatched lists");
    }
    for (const WindowCallSpec& call : spec.calls) CheckCall(call, order_keys);

    // Partitions come in ascending order, NULLs last; any order would do.
    std::vector<VType> key_types;
    std::vector<bool> ascending(spec.partition_keys.size(), true);
    std::vector<bool> nulls_first(spec.partition_keys.size(), false);
    for (const auto* keys : {&spec.partition_keys, &spec.order_keys}) {
        for (const auto& key : *keys) key_types.push_back(key->Type());
    }
    ascending.insert(ascending.end(), spec.ascending.begin(), spec.ascending.end());
    nulls_first.insert(nulls_first.end(), spec.nulls_first.begin(), spec.nulls_first.end());

    std::vector<VType> out_types = spec.types;
    std::vector<WalkCall> calls;
    std::vector<uint8_t> may_be_null;
    std::vector<VType> kept_types = spec.types;
    std::vector<std::optional<uint32_t>> slots(spec.columns.begin(), spec.columns.end());  // per kept column: the slot it came from
    std::vector<std::unique_ptr<CompiledExpr>> args;                                       // those that need a column of their own

    // An argument's kept column: one that reads the same slot, else a new one.
    const auto column_of = [&](std::unique_ptr<CompiledExpr> arg) {
        const std::optional<uint32_t> slot = arg->Slot();
        for (size_t c = 0; slot && c < slots.size(); ++c) {
            if (slots[c] == slot && kept_types[c] == arg->Type()) return c;
        }
        slots.push_back(slot);
        kept_types.push_back(arg->Type());
        args.push_back(std::move(arg));
        return slots.size() - 1;
    };

    for (WindowCallSpec& call : spec.calls) {
        out_types.push_back(WindowOutputType(call));
        if (call.flags_default) out_types.push_back(VType{});
        may_be_null.push_back(WindowMayBeNull(call) ? 1 : 0);

        WalkCall walk;
        walk.func = call.func;
        walk.aggregate = call.aggregate;
        walk.order_keys = call.order_keys;
        walk.flags_default = call.flags_default;
        // Counting values that can't be NULL counts rows, so nothing is kept for it.
        const bool counts_rows = call.func == WindowFunc::AGGREGATE && call.aggregate == Aggregate::Func::COUNT && (call.args.empty() || !call.args[0]->MayBeNull());
        if (!counts_rows) {
            if (!call.args.empty()) walk.value = call.args[0]->Type();
            for (std::unique_ptr<CompiledExpr>& arg : call.args) walk.args.push_back(column_of(std::move(arg)));
        }
        calls.push_back(std::move(walk));
    }

    // The batch's own rows, then for each call its answers' and those a reader of its own is at.
    const size_t places = 1 + 2 * calls.size();
    size_t string_reads = std::any_of(spec.types.begin(), spec.types.end(), [](const VType& t) { return t.kind == Kind::STRING; }) ? 1 : 0;
    for (const WalkCall& call : calls) string_reads += call.value.kind != Kind::STRING ? 0 : (call.func == WindowFunc::AGGREGATE ? 2 : 1);
    auto shape = std::make_shared<const WindowShape>(WindowShape{SortLayout(std::move(key_types), std::move(ascending), std::move(nulls_first), std::move(kept_types)), spec.partition_keys.size(), spec.columns.size(), std::move(calls), std::move(may_be_null), std::move(out_types), places, string_reads});
    SharedOutput<WindowRows> rows;
    auto source = std::make_unique<WindowSource>(shape, rows.Reader());
    auto sink = std::make_unique<WindowSink>(std::move(spec), std::move(args), std::move(shape), std::move(rows));
    return {std::move(sink), std::move(source)};
}

VType WindowOutputType(const WindowCallSpec& call) {
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK: return VType{Kind::INTEGER, 0, false, TypeId::BIGINT};
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: return VType{Kind::DOUBLE, 0, false, TypeId::DECIMAL};
        case WindowFunc::NTILE: return VType{Kind::INTEGER, 0, false, TypeId::INTEGER};
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE: return ValueOf(call).Type();
        case WindowFunc::AGGREGATE: return AggregateOutputType(call.aggregate, call.args.empty() ? nullptr : call.args[0].get());
    }
    throw DatabaseException(sqlstate::kInternalError, "Unknown window function");
}

// The default frame always holds the row itself, so only a NULL among the values makes one.
bool WindowMayBeNull(const WindowCallSpec& call) {
    switch (call.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: return false;
        case WindowFunc::LAG:
        case WindowFunc::LEAD:
        case WindowFunc::NTH_VALUE: return true;
        case WindowFunc::NTILE:
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE: return ValueOf(call).MayBeNull();
        case WindowFunc::AGGREGATE: return call.aggregate != Aggregate::Func::COUNT && !call.args.empty() && call.args[0]->MayBeNull();
    }
    return true;
}

// Read by a window's Finalize.
void SetWindowSizesForTest(WindowSizes sizes) {
    test_sizes = sizes;
}

// Read by a window's source as it's prepared.
void SetWindowBlockRowsForTest(size_t rows) {
    test_block_rows = rows;
}

WindowInfo InspectWindow(const Source& window_source) {
    const auto* source = dynamic_cast<const WindowSource*>(&window_source);
    if (source == nullptr) throw DatabaseException(sqlstate::kInternalError, "InspectWindow needs a window's source");
    return source->Info();
}

}  // namespace shilmandb::parallel
