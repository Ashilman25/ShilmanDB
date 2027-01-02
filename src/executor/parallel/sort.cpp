#include "executor/parallel/sort.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/sorted_runs.hpp"
#include "executor/parallel/temp_file.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

namespace shilmandb::parallel {

namespace {

// The most runs one merge reads at once: 16 MiB of 256 KiB slots.
constexpr size_t kMaxFanIn = 64;

// Set only by tests, on the calling thread.
// The most runs one merge reads; 0 means no cap.
size_t test_fan_in = 0;

// Room for n more values in the array a, so appending them leaves no slack.
void ReserveRows(ColumnBuffer& b, ValueArray a, size_t n) {
    switch (a) {
        case ValueArray::I64: b.i64.reserve(b.i64.size() + n); break;
        case ValueArray::I128: b.i128.reserve(b.i128.size() + n); break;
        case ValueArray::F64: b.f64.reserve(b.f64.size() + n); break;
        case ValueArray::STR: b.str.reserve(b.str.size() + n); break;
    }
}

// n empty columns, each with room for rows values; arrays has one entry per column.
ColumnStore SizedStore(const ValueArray* arrays, size_t n, size_t rows) {
    ColumnStore store(n);
    for (size_t c = 0; c < n; ++c) ReserveRows(store.columns[c], arrays[c], rows);
    return store;
}

// A new store of from's listed rows, in order, their strings in its own arena.
ColumnStore CopyStore(const ColumnStore& from, const ValueArray* arrays, const std::vector<uint32_t>& rows) {
    ColumnStore to = SizedStore(arrays, from.columns.size(), rows.size());
    for (size_t c = 0; c < to.columns.size(); ++c) CopyRows(from.columns[c], arrays[c], rows.data(), rows.size(), to.columns[c], to.arena);
    to.rows = rows.size();
    return to;
}

// Appends from's values to to's, then frees from's memory, not just its values.
template <typename T>
void MoveAndFree(std::vector<T>& to, std::vector<T>& from) {
    to.insert(to.end(), from.begin(), from.end());
    std::vector<T>().swap(from);
}

// Moves from's rows after to's, freeing each of from's columns once it's copied.
// from's arenas move too, so its strings stay where they are. A column keeps
// NULL flags when either side has them; the side without adds zeros.
void MoveRows(ColumnStore& to, ColumnStore& from) {
    assert(to.columns.size() == from.columns.size() && "moving rows between stores of other columns");
    for (size_t c = 0; c < to.columns.size(); ++c) {
        std::vector<uint8_t>& to_nulls = to.columns[c].nulls;
        std::vector<uint8_t>& from_nulls = from.columns[c].nulls;
        if (!to_nulls.empty() || !from_nulls.empty()) {
            assert((to_nulls.empty() || to_nulls.size() == to.rows) && (from_nulls.empty() || from_nulls.size() == from.rows) && "NULL flags out of line with the rows");
            to_nulls.resize(to.rows, 0);
            from_nulls.resize(from.rows, 0);
            MoveAndFree(to_nulls, from_nulls);
        }
        MoveAndFree(to.columns[c].i64, from.columns[c].i64);
        MoveAndFree(to.columns[c].i128, from.columns[c].i128);
        MoveAndFree(to.columns[c].f64, from.columns[c].f64);
        MoveAndFree(to.columns[c].str, from.columns[c].str);
    }
    to.absorbed.push_back(std::move(from.arena));
    for (StringArena& a : from.absorbed) to.absorbed.push_back(std::move(a));
    from.absorbed.clear();
    to.rows += std::exchange(from.rows, 0);
}

// The sorted rows: written by the sink's Finalize, read by the source.
// In memory when nothing spilled; otherwise every row is in a run on disk.
struct SortedRows {
    ColumnStore kept;                             // the kept columns, with every worker's strings
    std::vector<uint32_t> order;                  // rows in output order, already cut at the limit
    std::vector<MemoryReservation> reservations;  // the workers' counts for these rows
    std::vector<std::unique_ptr<TempFile>> files;
    std::vector<Run> runs;
};

// One worker's rows: each key's values and each kept column.
struct SortLocal : LocalState {
    ColumnStore keys;
    ColumnStore kept;
    std::vector<Vector> key_values;  // one batch's keys, before they're appended
    EvalScratch scratch;
    MemoryReservation reservation;   // the rows' estimated bytes, after every Consume
    bool pooled{false};              // Finalize moved that count into one pooled reservation
    SpillPlace place;
    bool spill_everything{false};
    std::unique_ptr<TempFile> file;  // made on the first spill
    std::vector<Run> runs;           // written so far, all in file
};

// Keeps every row it's given; with a limit, each worker keeps only its top n.
// Rows past the worker's budget go to disk as sorted runs.
class SortSink final : public Sink {
public:
    SortSink(SortSpec spec, std::shared_ptr<const SortLayout> layout, SharedOutput<SortedRows> out) : spec_(std::move(spec)), layout_(std::move(layout)), out_(std::move(out)) {}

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

    // Evaluates the keys, copies keys and kept columns for the active rows, and counts them.
    // Over budget: a top n trims if its copy fits, else rows become a run.
    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<SortLocal&>(local);
        for (size_t i = 0; i < spec_.keys.size(); ++i) spec_.keys[i]->Evaluate(in, in.sel, l.key_values[i], l.scratch);
        if (layout_->limit == size_t{0}) return;  // LIMIT 0 keeps nothing
        for (size_t i = 0; i < spec_.keys.size(); ++i) Append(l.key_values[i], in.sel, l.keys.columns[i], l.keys.arena);
        for (size_t k = 0; k < spec_.columns.size(); ++k) {
            const Vector& v = in.slots[spec_.columns[k]];
            assert(v.Type() == spec_.types[k] && "kept column holds another type");
            Append(v, in.sel, l.kept.columns[k], l.kept.arena);
        }
        l.keys.rows += in.Active();
        l.kept.rows += in.Active();

        const std::optional<size_t>& limit = layout_->limit;
        if (l.spill_everything) {
            WriteRun(l);
            return;
        }
        if (Recount(l)) {
            // Trimming past n + max(n, a batch) rows keeps the cost per row low.
            if (limit && l.kept.rows >= *limit + std::max<size_t>(*limit, kBatchSize) && Trim(l)) (void)Recount(l);  // only shrinks
            return;
        }
        if (limit && l.kept.rows > *limit && Trim(l) && Recount(l)) return;
        WriteRun(l);
    }

    // Keeps the worker's buffers, arena and all, until Finalize.
    void Combine(std::unique_ptr<LocalState> local) override { parts_.push_back(std::move(local)); }

    // With no run, parts pool into one reservation, or stay on their floors if all
    // fit the kept cap; else they leave their floors, writing runs. A run anywhere means
    // leaving the floors too. With no runs, the in-memory sort runs.
    void Finalize(QueryContext& ctx) override {
        assert(std::all_of(parts_.begin(), parts_.end(), [this](const std::unique_ptr<LocalState>& part) {
                   const auto& p = static_cast<const SortLocal&>(*part);
                   return p.reservation.Bytes() == HeldBytes(p);
               }) && "a part's count drifted from its rows");
        std::optional<MemoryReservation> pooled;
        bool kept = false;
        if (!AnyRuns()) {
            pooled = PoolRows(ctx);
            kept = !pooled && KeepRows(ctx);
        }
        if (!pooled && !kept) {
            ForEachTask(ctx, parts_.size(), [this](size_t i) {
                SortLocal& p = Part(i);
                for (size_t left = p.reservation.LeaveFloor(); left > 0; left = p.reservation.LeaveFloor()) WriteRun(p);
            });
        }
        if (AnyRuns()) {
            FinishRuns(ctx);
        } else {
            SortInMemory(std::move(pooled));
        }
        parts_.clear();
        SharedOutput<SortedRows> done = std::move(out_);  // the source's reference is the last
    }

private:
    // Empty buffers, and one vector per key for a batch's values.
    [[nodiscard]] std::unique_ptr<SortLocal> NewLocal() const {
        auto local = std::make_unique<SortLocal>();
        local->keys = ColumnStore(layout_->key_types.size());
        local->kept = ColumnStore(layout_->kept_types.size());
        for (const VType& t : layout_->key_types) local->key_values.emplace_back(t);
        return local;
    }

    // Combined part i.
    [[nodiscard]] SortLocal& Part(size_t i) { return static_cast<SortLocal&>(*parts_[i]); }

    // True once any part has written a run.
    [[nodiscard]] bool AnyRuns() const {
        return std::any_of(parts_.begin(), parts_.end(), [](const std::unique_ptr<LocalState>& part) {
            return !static_cast<const SortLocal&>(*part).runs.empty();
        });
    }

    // Pools every part's row count; nullopt, with nothing changed, when refused.
    [[nodiscard]] std::optional<MemoryReservation> PoolRows(QueryContext& ctx) {
        return PoolParts(ctx.budget, parts_.size(), [this](size_t i) -> SortLocal& { return Part(i); }, [](const SortLocal& p) { return p.reservation.Bytes(); });
    }

    // Keeps every part's rows on its floor when all fit their workers' kept cap
    [[nodiscard]] bool KeepRows(const QueryContext& ctx) {
        if (!ctx.MayKeepOnFloors()) return false;
        std::vector<MemoryReservation*> parts;
        for (size_t i = 0; i < parts_.size(); ++i) parts.push_back(&Part(i).reservation);
        return MemoryReservation::KeepOnFloors(parts);
    }

    // The worker's rows by the row estimate: fixed bytes a row, strings and NULL flags.
    [[nodiscard]] size_t HeldBytes(const SortLocal& l) const {
        return l.kept.rows * layout_->row_bytes + l.keys.arena.BytesUsed() + l.kept.arena.BytesUsed() + NullFlagBytes(l.keys.columns) + NullFlagBytes(l.kept.columns);
    }

    // Brings the reservation to what the worker holds; false when the budget refuses.
    [[nodiscard]] bool Recount(SortLocal& l) const {
        const size_t held = HeldBytes(l);
        const size_t counted = l.reservation.Bytes();
        if (held < counted) l.reservation.Shrink(counted - held);
        return held <= counted || l.reservation.Grow(held - counted);
    }

    // Sorts what the worker holds and writes it as one run, cut at the limit.
    // The rows stay counted until they're freed.
    void WriteRun(SortLocal& l) const {
        assert(!l.pooled && "a pooled part's rows are counted in the pool");
        {
            const SortColumns cols = layout_->Columns(l.keys, l.kept);
            const std::vector<uint32_t> order = SortedOrder(*layout_, cols, l.kept.rows);
            if (!order.empty()) {
                if (!l.file) l.file = l.place.Open();
                l.runs.push_back(WriteRunBlocks(*layout_, cols, order, *l.file));
            }
        }
        l.keys = ColumnStore(layout_->key_types.size());
        l.kept = ColumnStore(layout_->kept_types.size());
        l.reservation.Shrink(l.reservation.Bytes());
    }

    // Cuts a worker's rows to its top n, copying their strings into fresh arenas.
    // The copy is counted first; false, with nothing changed, when the budget refuses it.
    [[nodiscard]] bool Trim(SortLocal& l) const {
        const SortColumns cols = layout_->Columns(l.keys, l.kept);
        const std::vector<uint32_t> keep = SortedOrder(*layout_, cols, l.kept.rows);
        const size_t null_columns = layout_->NullColumns(cols);
        size_t bytes = 0;
        for (const uint32_t row : keep) bytes += layout_->RowBytes(cols, row, null_columns);
        if (!l.reservation.Grow(bytes)) return false;

        // The old rows' count goes back in the caller's Recount.
        const ValueArray* arrays = layout_->arrays.data();
        l.keys = CopyStore(l.keys, arrays, keep);
        l.kept = CopyStore(l.kept, arrays + layout_->key_types.size(), keep);
        return true;
    }

    // Every part's remainder becomes a run too, so the source merges runs alone.
    void FinishRuns(QueryContext& ctx) {
        ForEachTask(ctx, parts_.size(), [this](size_t i) {
            SortLocal& p = Part(i);
            WriteRun(p);
            if (p.file) p.file->FinishWriting();
        });
        SortedRows& out = out_.Mutable();
        for (size_t i = 0; i < parts_.size(); ++i) {
            SortLocal& p = Part(i);
            out.runs.insert(out.runs.end(), std::make_move_iterator(p.runs.begin()), std::make_move_iterator(p.runs.end()));
            if (p.file) out.files.push_back(std::move(p.file));
        }
    }

    // Joins every worker's rows and sorts them; the reservations, pooled included, move with the rows.
    // Each part's columns go once copied in; the keys go once the order is known.
    void SortInMemory(std::optional<MemoryReservation> pooled) {
        SortedRows& out = out_.Mutable();
        size_t rows = 0;
        for (size_t i = 0; i < parts_.size(); ++i) rows += Part(i).kept.rows;
        const size_t key_count = layout_->key_types.size();
        out.kept = SizedStore(layout_->arrays.data() + key_count, layout_->kept_types.size(), rows);
        std::vector<size_t> key_bytes;  // per part, what its own reservation drops for the keys
        size_t pooled_keys = 0;         // the same for the pooled parts, all from pooled
        {
            ColumnStore keys = SizedStore(layout_->arrays.data(), key_count, rows);
            for (size_t i = 0; i < parts_.size(); ++i) {
                SortLocal& p = Part(i);
                const size_t bytes = p.keys.rows * layout_->key_bytes + p.keys.arena.BytesUsed() + NullFlagBytes(p.keys.columns);
                key_bytes.push_back(p.pooled ? 0 : bytes);
                if (p.pooled) pooled_keys += bytes;
                MoveRows(keys, p.keys);
                MoveRows(out.kept, p.kept);
                out.reservations.push_back(std::move(p.reservation));
            }
            out.order = SortedOrder(*layout_, layout_->Columns(keys, out.kept), out.kept.rows);
        }
        for (size_t i = 0; i < key_bytes.size(); ++i) out.reservations[i].Shrink(key_bytes[i]);
        if (pooled) {
            // The rows outlive this pipeline, so the pool drops its spare grant.
            pooled->Shrink(pooled_keys);
            (void)pooled->LeaveFloor();
            out.reservations.push_back(std::move(*pooled));
        }
    }

    SortSpec spec_;
    std::shared_ptr<const SortLayout> layout_;
    SharedOutput<SortedRows> out_;
    std::vector<std::unique_ptr<LocalState>> parts_;  // one per worker, after Combine
};

// Where the source is: a place in the in-memory order, or a merge of runs.
struct SortSourceLocal : LocalState {
    size_t next{0};                      // in memory: the next place in the order
    MemoryReservation reservation;       // room for the merges' blocks, one slot per run read
    SpillPlace place;
    std::unique_ptr<MergedRuns> merged;  // the newest merge pass, if runs were merged down
    std::unique_ptr<RunMerge> merge;     // the final merge; declared after what it reads
    std::vector<Pick> picks;
    size_t emitted{0};                   // merged: rows taken so far, the offset's included
};

// Hands out the sorted rows in order, kBatchSize at a time, merging any runs.
class SortSource final : public Source {
public:
    SortSource(std::shared_ptr<const SortLayout> layout, std::shared_ptr<const SortedRows> rows) : layout_(std::move(layout)), rows_(std::move(rows)) {}

    // The sink's Finalize did the sorting; the fan-in's test cap is read here.
    void Prepare(QueryContext&) override { fan_in_ = test_fan_in != 0 ? std::clamp<size_t>(test_fan_in, 2, kMaxFanIn) : kMaxFanIn; }

    // One morsel, so one worker emits every row in order.
    [[nodiscard]] size_t MorselCount() const override { return 1; }

    // A local without a budget: a merge's blocks go uncounted.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<SortSourceLocal>(); }

    // A local whose merge blocks count against this worker's budget.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<SortSourceLocal>();
        local->reservation = MemoryReservation(ctx.budget, worker);
        local->place = SpillPlace{ctx.temp_dir, ctx.spill};
        return local;
    }

    // Starts past the offset's rows; with runs, sets up their merge.
    void StartMorsel(size_t, LocalState& local) const override {
        auto& l = static_cast<SortSourceLocal&>(local);
        l.next = layout_->offset;
        l.emitted = 0;
        if (!rows_->runs.empty()) StartMerge(l);
    }

    // The next rows in order, as plain vectors.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<SortSourceLocal&>(local);
        return rows_->runs.empty() ? NextInMemory(l, out) : NextMerged(l, out);
    }

    // The pipeline is done: the sorted rows, their counts and run files go.
    void PipelineDone() override { rows_.reset(); }

private:
    // How many rows to hand out in all.
    [[nodiscard]] size_t RowsWanted() const { return layout_->limit.value_or(std::numeric_limits<size_t>::max()); }

    // Strings point into the sink's arenas.
    bool NextInMemory(SortSourceLocal& l, Batch& out) const {
        const std::vector<uint32_t>& order = rows_->order;
        if (l.next >= order.size()) return false;
        const auto n = static_cast<uint32_t>(std::min<size_t>(kBatchSize, order.size() - l.next));
        ShapeBatch(out, layout_->kept_types);
        out.Reset(n);
        for (size_t k = 0; k < layout_->kept_types.size(); ++k) Gather(rows_->kept.columns[k], order.data() + l.next, n, out.slots[k]);
        l.next += n;
        return true;
    }

    // Strings point into the merge's blocks, which last until the next call.
    // The offset's rows are merged and dropped first. When done, the blocks,
    // merged files and slots go back.
    bool NextMerged(SortSourceLocal& l, Batch& out) const {
        if (!l.merge) return false;
        for (;;) {
            const size_t left = RowsWanted() - l.emitted;
            const size_t skip = l.emitted < layout_->offset ? layout_->offset - l.emitted : 0;
            if (left > 0) l.merge->Next(std::min<size_t>({kBatchSize, left, skip > 0 ? skip : left}), kNoByteLimit, l.picks);
            if (left == 0 || l.picks.empty()) {
                l.merge.reset();
                l.merged.reset();
                l.reservation = MemoryReservation();
                return false;
            }
            l.emitted += l.picks.size();
            if (skip == 0) break;
        }

        const auto n = static_cast<uint32_t>(l.picks.size());
        ShapeBatch(out, layout_->kept_types);
        out.Reset(n);
        for (size_t k = 0; k < layout_->kept_types.size(); ++k) GatherPicks(*l.merge, layout_->key_types.size() + k, l.picks, out.slots[k]);
        return true;
    }

    // Counts room for the runs' slots, then merges runs down until one merge fits it.
    // A merge still reads two runs when two slots don't fit, uncounted past the room.
    void StartMerge(SortSourceLocal& l) const {
        std::vector<const Run*> runs;
        for (const Run& run : rows_->runs) runs.push_back(&run);
        GrowRoom(l, runs);
        while (RunsThatFit(runs, 0, l.reservation.Bytes(), fan_in_) < runs.size()) {
            // The last pass's file goes only now, all its runs read.
            l.merged = MergeOnce(*layout_, runs, l.reservation.Bytes(), fan_in_, l.place);
            runs.clear();
            for (const Run& run : l.merged->runs) runs.push_back(&run);
        }
        l.merge = std::make_unique<RunMerge>(*layout_, runs, l.reservation.Bytes());
    }

    // Room for the fan-in's biggest slots, a block at a time until the budget refuses.
    // Taken in full, it fits any fan-in of runs; merging never makes a slot bigger.
    void GrowRoom(SortSourceLocal& l, const std::vector<const Run*>& runs) const {
        std::vector<size_t> slots;
        for (const Run* run : runs) slots.push_back(SlotBytes(*run));
        const auto want = static_cast<std::ptrdiff_t>(std::min(fan_in_, slots.size()));
        std::partial_sort(slots.begin(), slots.begin() + want, slots.end(), std::greater<>());
        const size_t target = std::accumulate(slots.begin(), slots.begin() + want, size_t{0});
        for (size_t room = 0; room < target;) {
            const size_t step = std::min(kRunBlockBytes, target - room);
            if (!l.reservation.Grow(step)) break;
            room += step;
        }
    }

    std::shared_ptr<const SortLayout> layout_;
    std::shared_ptr<const SortedRows> rows_;
    size_t fan_in_{kMaxFanIn};  // set by Prepare
};

}  // namespace

// The sink and source share the sorted rows, so neither outlives what it reads.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Source>> MakeSort(SortSpec spec) {
    auto layout = std::make_shared<const SortLayout>(spec);
    SharedOutput<SortedRows> rows;
    auto source = std::make_unique<SortSource>(layout, rows.Reader());
    auto sink = std::make_unique<SortSink>(std::move(spec), std::move(layout), std::move(rows));
    return {std::move(sink), std::move(source)};
}

// Read once per sort, by its source's Prepare.
void SetSortFanInForTest(size_t most) {
    test_fan_in = most;
}

}  // namespace shilmandb::parallel
