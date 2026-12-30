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

// Every worker's rows, cut into pieces: written by the sink's Finalize, read by the source.
struct WindowRows {
    std::vector<WindowPart> parts;
    std::vector<size_t> piece_rows;               // per piece
    std::vector<MemoryReservation> reservations;  // what the parts count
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
    // or kept on them.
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

        LeaveFloors(ctx, out);
        for (size_t i = 0; i < parts_.size(); ++i) {
            out.parts.push_back(std::move(Part(i).part));
            out.reservations.push_back(std::move(Part(i).reservation));
        }
        parts_.clear();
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

    // The worker's rows by the sort's row estimate, whose 4 bytes for an order index
    // are the piece order's, plus the hashes.
    [[nodiscard]] size_t HeldBytes(const WindowLocal& l) const {
        const WindowPart& p = l.part;
        return p.kept.rows * shape_->layout.row_bytes + l.hashes.size() * sizeof(uint64_t) + p.keys.arena.BytesUsed() + p.kept.arena.BytesUsed() + NullFlagBytes(p.keys.columns) + NullFlagBytes(p.kept.columns);
    }

    // Counting-sorts the worker's rows by their hash's top bits. The hashes go after.
    static void CutIntoPieces(WindowLocal& l, size_t pieces) {
        WindowPart& part = l.part;
        const size_t rows = part.kept.rows;
        if (!l.reservation.Grow((pieces + 1) * sizeof(size_t))) ThrowNoRoom();
        part.offsets.assign(pieces + 1, 0);
        part.order.resize(rows);

        if (pieces == 1) {
            std::iota(part.order.begin(), part.order.end(), uint32_t{0});
            part.offsets[1] = rows;
        } else {
            const int shift = 64 - __builtin_ctzll(pieces);
            for (const uint64_t h : l.hashes) ++part.offsets[(h >> shift) + 1];
            std::partial_sum(part.offsets.begin(), part.offsets.end(), part.offsets.begin());
            std::vector<size_t> next(part.offsets.begin(), part.offsets.end() - 1);
            for (size_t r = 0; r < rows; ++r) part.order[next[l.hashes[r] >> shift]++] = static_cast<uint32_t>(r);
        }
        const size_t hash_bytes = l.hashes.size() * sizeof(uint64_t);
        l.hashes = std::vector<uint64_t>();
        l.reservation.Shrink(hash_bytes);
    }

    // The rows outlive this pipeline: their counts pool, or each stays on its worker's floor
    // or leaves it.
    void LeaveFloors(QueryContext& ctx, WindowRows& out) {
        std::optional<MemoryReservation> pooled =
            PoolParts(ctx.budget, parts_.size(), [this](size_t i) -> WindowLocal& { return Part(i); }, [](const WindowLocal& p) { return p.reservation.Bytes(); });
        if (pooled) {
            out.reservations.push_back(std::move(*pooled));
            return;
        }
        for (size_t i = 0; i < parts_.size(); ++i) {
            MemoryReservation& r = Part(i).reservation;
            if (ctx.MayKeepOnFloors() && MemoryReservation::KeepOnFloors({&r})) continue;
            if (r.LeaveFloor() > 0) ThrowNoRoom();
        }
    }

    std::vector<uint32_t> columns_;                    // input slots handed up
    std::vector<std::unique_ptr<CompiledExpr>> keys_;  // partition keys, then order keys
    std::vector<std::unique_ptr<CompiledExpr>> args_;  // arguments that aren't kept columns
    std::shared_ptr<const WindowShape> shape_;
    SharedOutput<WindowRows> out_;
    std::vector<std::unique_ptr<LocalState>> parts_;  // one per worker, after Combine
};

//  Source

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

// A piece sorted in memory. Its strings stay in the workers' arenas.
class MemoryPiece final : public SortedPiece {
public:
    // Copies piece p's rows together, sorts them and marks where their keys change.
    // The caller's reservation counts what's kept, less the keys once they're compared.
    void Take(const WindowShape& shape, const WindowRows& from, size_t p, MemoryReservation& reservation) {
        Clear(reservation);
        const SortLayout& layout = shape.layout;
        const size_t key_count = layout.key_types.size();
        const size_t rows = from.piece_rows[p];
        const auto has_nulls = [&](size_t c) {
            return std::any_of(from.parts.begin(), from.parts.end(), [&](const WindowPart& part) { return BufferHasNulls(layout.Columns(part.keys, part.kept)[c]); });
        };

        size_t null_keys = 0;
        size_t null_kept = 0;
        for (size_t c = 0; c < layout.arrays.size(); ++c) (c < key_count ? null_keys : null_kept) += has_nulls(c) ? 1 : 0;
        const size_t bytes = rows * (layout.row_bytes + sizeof(uint32_t) + null_keys + null_kept);
        if (!reservation.Grow(bytes)) ThrowNoRoom();

        std::vector<ColumnBuffer> keys(key_count);
        kept_.resize(layout.kept_types.size());
        for (size_t c = 0; c < layout.arrays.size(); ++c) {
            ColumnBuffer& to = c < key_count ? keys[c] : kept_[c - key_count];
            Reserve(to, layout.arrays[c], rows);
            for (const WindowPart& part : from.parts) {
                const size_t first = part.offsets[p];
                AppendRows(layout.Columns(part.keys, part.kept)[c], layout.arrays[c], part.order.data() + first, part.offsets[p + 1] - first, to);
            }
        }
        order_ = SortedOrder(layout, SortColumns{keys.data(), kept_.data(), key_count}, rows);

        // From the last key to the first, so a row ends up with the first one that changed.
        partition_keys_ = shape.partition_keys;
        marks_.assign(rows, static_cast<uint32_t>(key_count));
        for (size_t k = key_count; k-- > 0;) MarkChanges(keys[k], layout.key_types[k], order_, static_cast<uint32_t>(k), marks_);
        if (rows > 0) marks_[0] = 0;

        reservation.Shrink(rows * (layout.key_bytes + null_keys));
    }

    // Frees the rows and gives back everything the reservation counts for them.
    void Clear(MemoryReservation& reservation) {
        kept_ = std::vector<ColumnBuffer>();
        order_ = std::vector<uint32_t>();
        marks_ = std::vector<uint32_t>();
        reservation.Shrink(reservation.Bytes());
    }

    [[nodiscard]] size_t Rows() const override { return order_.size(); }
    [[nodiscard]] bool StartsTies(size_t row, size_t order_keys) override { return row == 0 || marks_[row] < partition_keys_ + order_keys; }

    void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena&) override {
        for (uint32_t i = 0; i < n; ++i) at_[i] = order_[rows[i]];
        parallel::Gather(kept_[column], at_.data(), n, out);
    }

private:
    std::vector<ColumnBuffer> kept_;
    std::vector<uint32_t> order_;
    std::vector<uint32_t> marks_;  // per row in order: the first key that differs from the row before's
    size_t partition_keys_{0};
    std::vector<uint32_t> at_ = std::vector<uint32_t>(kBatchSize);
};

// The piece a worker is walking and the row its next batch starts at.
struct WindowSourceLocal : LocalState {
    MemoryReservation reservation;  // the piece
    MemoryPiece piece;
    WindowWalk walk;
    size_t next{0};
    std::vector<uint64_t> rows = std::vector<uint64_t>(kBatchSize);
    StringArena strings;  // the batch's

    explicit WindowSourceLocal(const std::vector<WalkCall>& calls) : walk(calls) {}
};

// Hands out the pieces, one a morsel: its worker sorts it, then walks it.
class WindowSource final : public Source {
public:
    WindowSource(std::shared_ptr<const WindowShape> shape, std::shared_ptr<const WindowRows> rows) : shape_(std::move(shape)), rows_(std::move(rows)) {}

    // Pieces no partition hashed to are left out.
    void Prepare(QueryContext&) override {
        pieces_.clear();
        for (size_t p = 0; p < rows_->piece_rows.size(); ++p) {
            if (rows_->piece_rows[p] > 0) pieces_.push_back(p);
        }
        info_ = WindowInfo{};
        info_.pieces = pieces_.size();
    }

    [[nodiscard]] size_t MorselCount() const override { return pieces_.size(); }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<WindowSourceLocal>(shape_->calls); }

    // A local whose pieces count against this worker's budget.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<WindowSourceLocal>(shape_->calls);
        local->reservation = MemoryReservation(ctx.budget, worker);
        return local;
    }

    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<WindowSourceLocal&>(local);
        l.piece.Take(*shape_, *rows_, pieces_[morsel], l.reservation);
        l.walk.Start(l.piece);
        l.next = 0;
    }

    // The kept columns of the piece's next rows, then every call's answers.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<WindowSourceLocal&>(local);
        const auto n = static_cast<uint32_t>(std::min<size_t>(kBatchSize, l.piece.Rows() - l.next));
        if (n == 0) return false;

        ShapeBatch(out, shape_->out_types);
        out.Reset(n);
        l.strings.Clear();
        std::iota(l.rows.begin(), l.rows.begin() + n, l.next);

        for (size_t k = 0; k < shape_->handed_up; ++k) l.piece.Gather(k, l.rows.data(), n, out.slots[k], l.strings);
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
    std::vector<size_t> pieces_;  // the ones holding any row, a morsel each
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
