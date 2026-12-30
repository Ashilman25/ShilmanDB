#include "executor/parallel/window.hpp"
#include "common/exception.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/hash_aggregate.hpp"
#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/sorted_runs.hpp"
#include "executor/parallel/window_walk.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <deque>
#include <numeric>
#include <optional>
#include <utility>

namespace shilmandb::parallel {

namespace {

// Set only by tests, on the calling thread.
WindowSizes test_sizes;

[[noreturn]] void ThrowNoRoom() {
    throw DatabaseException(sqlstate::kInternalError, "the window doesn't fit in the memory limit");
}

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
};

// One worker's rows. Those of piece p are order[offsets[p]] up to order[offsets[p + 1]].
struct WindowPart {
    ColumnStore keys;
    ColumnStore kept;
    std::vector<uint32_t> order;
    std::vector<size_t> offsets;
};

// Some of the workers' rows, copied together and sorted. Their strings stay in the workers' arenas.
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
struct WindowRows {
    std::vector<WindowPart> parts;
    std::vector<size_t> piece_rows;               // per piece
    std::vector<std::unique_ptr<CutPiece>> cut;   // per piece, null for one left whole
    std::vector<MemoryReservation> reservations;  // what the parts count, then what the cut pieces do
};

// Marks each sorted row whose key differs from the row before's; NULL equals only NULL.
// Doubles were folded, so equal keys are equal numbers or both NaN.
void MarkChanges(const ColumnBuffer& key, const VType& type, const std::vector<uint32_t>& order, uint32_t mark, std::vector<uint32_t>& marks) {
    // Marks where same(a, b) is false for two neighbours that aren't NULL.
    const auto compare = [&](auto same) {
        for (size_t i = 1; i < order.size(); ++i) {
            const uint32_t a = order[i - 1];
            const uint32_t b = order[i];
            if (BufferHasNulls(key) && (key.nulls[a] != 0 || key.nulls[b] != 0)) {
                if (key.nulls[a] != key.nulls[b]) marks[i] = mark;
            } else if (!same(a, b)) {
                marks[i] = mark;
            }
        }
    };
    switch (ArrayOf(type)) {
        case ValueArray::I64: compare([&](uint32_t a, uint32_t b) { return key.i64[a] == key.i64[b]; }); break;
        case ValueArray::I128: compare([&](uint32_t a, uint32_t b) { return key.i128[a] == key.i128[b]; }); break;
        case ValueArray::F64: compare([&](uint32_t a, uint32_t b) { return key.f64[a] == key.f64[b] || (std::isnan(key.f64[a]) && std::isnan(key.f64[b])); }); break;
        case ValueArray::STR: compare([&](uint32_t a, uint32_t b) { return View(key.str[a]) == View(key.str[b]); }); break;
    }
}

// The marks of rows in this order, from the last key to the first, so a row ends up with the first one that changed.
std::vector<uint32_t> MarksOf(const SortLayout& layout, const std::vector<ColumnBuffer>& keys, const std::vector<uint32_t>& order) {
    std::vector<uint32_t> marks(order.size(), static_cast<uint32_t>(keys.size()));
    for (size_t k = keys.size(); k-- > 0;) MarkChanges(keys[k], layout.key_types[k], order, static_cast<uint32_t>(k), marks);
    if (!marks.empty()) marks[0] = 0;
    return marks;
}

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

    // What SortTogether's copy, order and marks take a row, and how much of it the keys are.
    [[nodiscard]] size_t RowBytes(const SortLayout& layout) const { return layout.row_bytes + sizeof(uint32_t) + keys + kept; }
    [[nodiscard]] size_t KeyBytes(const SortLayout& layout) const { return layout.key_bytes + keys; }
};

// Copies `rows` rows together and sorts them; each(take) calls take(part, row numbers, how many)
// for all of them, and runs once a column. Returns the copied keys.
template <typename Each>
std::vector<ColumnBuffer> SortTogether(const SortLayout& layout, const std::vector<WindowPart>& parts, size_t rows, Each each, SortedCopy& out) {
    const size_t key_count = layout.key_types.size();
    std::vector<ColumnBuffer> keys(key_count);
    out.kept.resize(layout.kept_types.size());
    for (size_t c = 0; c < layout.arrays.size(); ++c) {
        ColumnBuffer& to = c < key_count ? keys[c] : out.kept[c - key_count];
        Reserve(to, layout.arrays[c], rows);
        each([&](size_t part, const uint32_t* at, size_t n) { AppendRows(layout.Columns(parts[part].keys, parts[part].kept)[c], layout.arrays[c], at, n, to); });
    }
    out.order = SortedOrder(layout, SortColumns{keys.data(), out.kept.data(), key_count}, rows);
    out.marks = MarksOf(layout, keys, out.order);
    return keys;
}

// Counting-sorts items 0..n-1 by bucket_of, below `buckets`: order gets row_of each,
// bucket b's from offsets[b] up to offsets[b + 1].
template <typename Offset, typename BucketOf, typename RowOf>
void SortIntoBuckets(size_t n, size_t buckets, BucketOf bucket_of, RowOf row_of, std::vector<Offset>& offsets, std::vector<uint32_t>& order) {
    offsets.assign(buckets + 1, 0);
    for (size_t i = 0; i < n; ++i) ++offsets[bucket_of(i) + 1];
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    std::vector<Offset> next(offsets.begin(), offsets.end() - 1);
    order.resize(n);
    for (size_t i = 0; i < n; ++i) order[next[bucket_of(i)]++] = row_of(i);
}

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
        size_t scratch = 0;
        size_t holding_rows = 0;
        for (size_t p = 0; p < rows_.piece_rows.size(); ++p) {
            holding_rows += rows_.piece_rows[p] > 0 ? 1 : 0;
            scratch += Take(p, room);
        }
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

    // Lines piece p up to be cut, its memory counted. Returns the bytes needed only until it's done.
    [[nodiscard]] size_t Take(size_t p, MemoryReservation& room) {
        const size_t rows = rows_.piece_rows[p];
        const size_t each = test_sizes.range_rows != 0 ? test_sizes.range_rows : kWindowRangeRows;
        const size_t ranges = std::min((rows + each - 1) / each, kMaxWindowRanges);
        if (rows <= (test_sizes.split_rows != 0 ? test_sizes.split_rows : kWindowSplitRows) || ranges < 2) return 0;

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
        const std::vector<ColumnBuffer> keys = SortTogether(layout_, rows_.parts, rows, each, out);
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
    MemoryReservation reservation;   // what the rows take, after every Consume
    bool pooled{false};              // Finalize moved that count into one pooled reservation
};

// Makes every NaN the same NaN and -0 a 0 from row `from` on, so keys that tie compare alike.
void FoldDoubles(ColumnBuffer& keys, size_t from) {
    for (size_t i = from; i < keys.f64.size(); ++i) {
        const uint64_t bits = detail::DoubleBits(keys.f64[i]);
        std::memcpy(&keys.f64[i], &bits, sizeof(bits));
    }
}

// Keeps every row, its keys and arguments worked out once, and cuts them into pieces
// by a hash of the partition keys.
class WindowSink final : public Sink {
public:
    WindowSink(WindowSpec spec, std::vector<std::unique_ptr<CompiledExpr>> args, std::shared_ptr<const WindowShape> shape, SharedOutput<WindowRows> out) : columns_(std::move(spec.columns)), args_(std::move(args)), shape_(std::move(shape)), out_(std::move(out)) {
        for (auto* keys : {&spec.partition_keys, &spec.order_keys}) {
            for (std::unique_ptr<CompiledExpr>& key : *keys) keys_.push_back(std::move(key));
        }
    }

    // A local without a budget.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return NewLocal(); }

    // A local counted against this worker's budget.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = NewLocal();
        local->reservation = MemoryReservation(ctx.budget, worker);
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

        const size_t held = HeldBytes(l);
        if (!l.reservation.Grow(held - l.reservation.Bytes())) ThrowNoRoom();
    }

    // Keeps the worker's rows, arenas and all, until Finalize.
    void Combine(std::unique_ptr<LocalState> local) override { parts_.push_back(std::move(local)); }

    // Buckets each worker's rows by piece, then hands them over, their counts off the floors
    // or kept on them. With two workers or more, big pieces are sorted here, in ranges.
    void Finalize(QueryContext& ctx) override {
        size_t rows = 0;
        for (size_t i = 0; i < parts_.size(); ++i) {
            CheckSortRows(Part(i).part.kept.rows);
            rows += Part(i).part.kept.rows;
        }
        const size_t pieces = shape_->partition_keys == 0 ? 1 : PieceCount(rows);
        ForEachTask(ctx, parts_.size(), [this, pieces](size_t i) { CutIntoPieces(Part(i), pieces); });

        WindowRows& out = out_.Mutable();
        out.piece_rows.assign(pieces, 0);
        for (size_t i = 0; i < parts_.size(); ++i) {
            const std::vector<size_t>& offsets = Part(i).part.offsets;
            for (size_t p = 0; p < pieces; ++p) out.piece_rows[p] += offsets[p + 1] - offsets[p];
        }
        for (const size_t n : out.piece_rows) CheckSortRows(n);

        const bool pooled = LeaveFloors(ctx, out);
        for (size_t i = 0; i < parts_.size(); ++i) {
            out.parts.push_back(std::move(Part(i).part));
            out.reservations.push_back(std::move(Part(i).reservation));
        }
        parts_.clear();

        out.cut.resize(pieces);
        if (ctx.threads > 1 && PieceCutter(ctx, *shape_, out).Run()) KeepStringsAlone(ctx, out, pooled);
        SharedOutput<WindowRows> done = std::move(out_);  // the source's reference is the last
    }

private:
    // Empty stores, and one vector per key and argument for a batch's values.
    [[nodiscard]] std::unique_ptr<WindowLocal> NewLocal() const {
        auto local = std::make_unique<WindowLocal>();
        local->part.keys = ColumnStore(shape_->layout.key_types.size());
        local->part.kept = ColumnStore(shape_->layout.kept_types.size());
        for (const auto& key : keys_) local->key_values.emplace_back(key->Type());
        for (const auto& arg : args_) local->arg_values.emplace_back(arg->Type());
        return local;
    }

    // Combined part i.
    [[nodiscard]] WindowLocal& Part(size_t i) { return static_cast<WindowLocal&>(*parts_[i]); }

    // The rows by the sort's row estimate, whose 4 bytes for an order index are the piece order's.
    [[nodiscard]] size_t RowsHeldBytes(const WindowPart& p) const {
        return p.kept.rows * shape_->layout.row_bytes + p.keys.arena.BytesUsed() + p.kept.arena.BytesUsed() + NullFlagBytes(p.keys.columns) + NullFlagBytes(p.kept.columns);
    }

    // The worker's rows and their hashes.
    [[nodiscard]] size_t HeldBytes(const WindowLocal& l) const { return RowsHeldBytes(l.part) + l.hashes.size() * sizeof(uint64_t); }

    // Counting-sorts the worker's rows by their hash's top bits. The hashes go after.
    static void CutIntoPieces(WindowLocal& l, size_t pieces) {
        WindowPart& part = l.part;
        const size_t rows = part.kept.rows;
        if (!l.reservation.Grow((pieces + 1) * sizeof(size_t))) ThrowNoRoom();

        if (pieces == 1) {
            part.offsets = {0, rows};
            part.order.resize(rows);
            std::iota(part.order.begin(), part.order.end(), uint32_t{0});
        } else {
            const int shift = 64 - __builtin_ctzll(pieces);
            SortIntoBuckets(rows, pieces, [&l, shift](size_t r) { return l.hashes[r] >> shift; }, [](size_t r) { return static_cast<uint32_t>(r); }, part.offsets, part.order);
        }
        const size_t hash_bytes = l.hashes.size() * sizeof(uint64_t);
        l.hashes = std::vector<uint64_t>();
        l.reservation.Shrink(hash_bytes);
    }

    // The rows outlive this pipeline: their counts pool, or each stays on its worker's floor
    // or leaves it. True when they pooled, into the first reservation.
    [[nodiscard]] bool LeaveFloors(QueryContext& ctx, WindowRows& out) {
        std::optional<MemoryReservation> pooled =
            PoolParts(ctx.budget, parts_.size(), [this](size_t i) -> WindowLocal& { return Part(i); }, [](const WindowLocal& p) { return p.reservation.Bytes(); });
        if (pooled) {
            out.reservations.push_back(std::move(*pooled));
            return true;
        }
        for (size_t i = 0; i < parts_.size(); ++i) {
            MemoryReservation& r = Part(i).reservation;
            if (ctx.MayKeepOnFloors() && MemoryReservation::KeepOnFloors({&r})) continue;
            if (r.LeaveFloor() > 0) ThrowNoRoom();
        }
        return false;
    }

    // Frees the workers' rows once every piece has its own copy; the copies' strings are still in the arenas.
    void KeepStringsAlone(QueryContext& ctx, WindowRows& out, bool pooled) const {
        for (size_t i = 0; i < out.parts.size(); ++i) {
            const WindowPart& part = out.parts[i];
            MemoryReservation& r = out.reservations[pooled ? 0 : i];
            r.Shrink(RowsHeldBytes(part) + part.offsets.size() * sizeof(size_t) - part.kept.arena.BytesUsed());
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

// A piece sorted in memory by the worker that walks it.
class MemoryPiece final : public SortedPiece {
public:
    // Copies piece p's rows together, sorts them and marks where their keys change.
    // The caller's reservation counts what's kept, less the keys once they're compared.
    void Take(const WindowShape& shape, const WindowRows& from, size_t p, MemoryReservation& reservation) {
        Clear(reservation);
        const size_t rows = from.piece_rows[p];
        const FlagColumns flags(shape.layout, from.parts);
        if (!reservation.Grow(rows * flags.RowBytes(shape.layout))) ThrowNoRoom();

        partition_keys_ = shape.partition_keys;
        const auto each = [&](auto take) {
            for (size_t i = 0; i < from.parts.size(); ++i) {
                const WindowPart& part = from.parts[i];
                take(i, part.order.data() + part.offsets[p], part.offsets[p + 1] - part.offsets[p]);
            }
        };
        (void)SortTogether(shape.layout, from.parts, rows, each, rows_);
        reservation.Shrink(rows * flags.KeyBytes(shape.layout));
    }

    // Frees the rows and gives back everything the reservation counts for them.
    void Clear(MemoryReservation& reservation) {
        rows_ = SortedCopy{};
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
    size_t partition_keys_{0};
    std::vector<uint32_t> at_ = std::vector<uint32_t>(kBatchSize);
};

// The piece a worker is walking, or the range of one, and the row its next batch starts at.
struct WindowSourceLocal : LocalState {
    MemoryReservation reservation;  // the piece, when it's this worker's alone
    MemoryPiece piece;
    CutPieceView view;
    SortedPiece* walked{nullptr};   // whichever of the two it is
    WindowWalk walk;
    size_t next{0};
    size_t end{0};
    std::vector<uint64_t> rows = std::vector<uint64_t>(kBatchSize);
    StringArena strings;  // the batch's

    explicit WindowSourceLocal(const std::vector<WalkCall>& calls) : walk(calls) {}
};

// Hands out the pieces, one a morsel: its worker sorts it, then walks it.
// A cut piece is sorted already, and each of its ranges is a morsel.
class WindowSource final : public Source {
public:
    WindowSource(std::shared_ptr<const WindowShape> shape, std::shared_ptr<const WindowRows> rows) : shape_(std::move(shape)), rows_(std::move(rows)) {}

    // Pieces no partition hashed to are left out.
    void Prepare(QueryContext&) override {
        morsels_.clear();
        info_ = WindowInfo{};
        for (size_t p = 0; p < rows_->piece_rows.size(); ++p) {
            if (rows_->piece_rows[p] == 0) continue;
            ++info_.pieces;
            const size_t ranges = rows_->cut[p] ? rows_->cut[p]->ranges.size() : 0;
            info_.ranges += ranges;
            for (size_t r = 0; r < std::max<size_t>(ranges, 1); ++r) morsels_.push_back(Morsel{p, r});
        }
    }

    [[nodiscard]] size_t MorselCount() const override { return morsels_.size(); }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<WindowSourceLocal>(shape_->calls); }

    // A local whose pieces count against this worker's budget.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<WindowSourceLocal>(shape_->calls);
        local->reservation = MemoryReservation(ctx.budget, worker);
        return local;
    }

    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<WindowSourceLocal&>(local);
        const Morsel& m = morsels_[morsel];
        const CutPiece* cut = rows_->cut[m.piece].get();
        if (cut == nullptr) {
            l.piece.Take(*shape_, *rows_, m.piece, l.reservation);
            l.walked = &l.piece;
            l.walk.Start(l.piece);
            l.next = 0;
            l.end = l.piece.Rows();
            return;
        }
        l.piece.Clear(l.reservation);
        l.view.Look(*cut, shape_->partition_keys);
        l.walked = &l.view;
        l.walk.Start(l.view, cut->points[m.range], cut->points[m.range + 1]);
        l.next = cut->firsts[m.range];
        l.end = cut->firsts[m.range + 1];
    }

    // The kept columns of the morsel's next rows, then every call's answers.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<WindowSourceLocal&>(local);
        const auto n = static_cast<uint32_t>(std::min<size_t>(kBatchSize, l.end - l.next));
        if (n == 0) return false;

        ShapeBatch(out, shape_->out_types);
        out.Reset(n);
        l.strings.Clear();
        std::iota(l.rows.begin(), l.rows.begin() + n, l.next);

        for (size_t k = 0; k < shape_->handed_up; ++k) l.walked->Gather(k, l.rows.data(), n, out.slots[k], l.strings);
        l.walk.Fill(l.next, n, out, shape_->handed_up);
        assert(NullsOnlyWhereAllowed(out) && "a NULL in a window's answer that can't be NULL");
        l.next += n;
        return true;
    }

    // The pipeline is done: the rows, their counts and their arenas go.
    void PipelineDone() override { rows_.reset(); }

    // Tests only: how the rows were cut up.
    [[nodiscard]] const WindowInfo& Info() const { return info_; }

private:
    // A piece, or one range of it.
    struct Morsel {
        size_t piece;
        size_t range;
    };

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

    auto shape = std::make_shared<const WindowShape>(WindowShape{SortLayout(std::move(key_types), std::move(ascending), std::move(nulls_first), std::move(kept_types)), spec.partition_keys.size(), spec.columns.size(), std::move(calls), std::move(may_be_null), std::move(out_types)});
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

WindowInfo InspectWindow(const Source& window_source) {
    const auto* source = dynamic_cast<const WindowSource*>(&window_source);
    if (source == nullptr) throw DatabaseException(sqlstate::kInternalError, "InspectWindow needs a window's source");
    return source->Info();
}

}  // namespace shilmandb::parallel
