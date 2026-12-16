#include "executor/parallel/nested_loop_join.hpp"
#include "common/exception.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <cassert>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

namespace {

// The right side: written by the sink's Finalize, read by the operator.
// Its reservations count the rows, and go back when it's destroyed.
struct RightRows {
    ColumnStore store;  // one column per kept right slot, with every worker's strings
    bool ready{false};
    std::vector<MemoryReservation> reservations;
};

// One worker's copy of the right rows it saw, and their count.
struct RightLocal : LocalState {
    ColumnStore store;
    MemoryReservation reservation;
    bool pooled{false};  // Finalize moved its count into one pooled reservation
    size_t limit{0};     // the budget's limit, for the error
};

// Keeps the right side's kept slots, copying strings, since its morsels won't last.
// The rows count against the budget; past it the query fails, since they don't spill.
class RightSink final : public Sink {
public:
    RightSink(std::vector<uint32_t> slots, std::vector<VType> types, SharedOutput<RightRows> out) : slots_(std::move(slots)), out_(std::move(out)) {
        for (const VType& t : types) row_bytes_ += ArrayWidth(ArrayOf(t));
    }

    // One empty buffer per kept slot.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override {
        auto local = std::make_unique<RightLocal>();
        local->store = ColumnStore(slots_.size());
        return local;
    }

    // The same, counted against this worker's budget.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<RightLocal>();
        local->store = ColumnStore(slots_.size());
        local->reservation = MemoryReservation(ctx.budget, worker);
        local->limit = ctx.budget != nullptr ? ctx.budget->Limit() : 0;
        return local;
    }

    // Rows count even with no slots kept, so a cross product still has its size.
    // NULL flags travel with the rows and count too.
    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<RightLocal&>(local);
        for (size_t k = 0; k < slots_.size(); ++k) Append(in.slots[slots_[k]], in.sel, l.store.columns[k], l.store.arena);
        l.store.rows += in.Active();
        const size_t held = l.store.rows * row_bytes_ + l.store.arena.BytesUsed() + NullFlagBytes(l.store.columns);
        if (held > l.reservation.Bytes() && !l.reservation.Grow(held - l.reservation.Bytes())) {
            throw DatabaseException(sqlstate::kOutOfMemory, "the nested-loop join's right side needs more than the memory limit (" + std::to_string(l.limit) + " bytes)");
        }
    }

    // Keeps the worker's buffers, arena and all, until Finalize.
    void Combine(std::unique_ptr<LocalState> local) override { parts_.push_back(std::move(local)); }

    // Joins every worker's rows into one set only the operator holds, pooled off the floors.
    // Refused, each part leaves its floor as far as the shared pool allows.
    void Finalize(QueryContext& ctx) override {
        RightRows& out = out_.Mutable();
        out.store = ColumnStore(slots_.size());
        const auto part_at = [this](size_t i) -> RightLocal& { return static_cast<RightLocal&>(*parts_[i]); };
        std::optional<MemoryReservation> pooled = PoolParts(ctx.budget, parts_.size(), part_at, [](const RightLocal& p) { return p.reservation.Bytes(); });
        if (pooled) {
            out.reservations.push_back(std::move(*pooled));
        } else {
            for (size_t i = 0; i < parts_.size(); ++i) (void)part_at(i).reservation.LeaveFloor();
        }
        for (auto& part : parts_) {
            auto& p = static_cast<RightLocal&>(*part);
            // Zero flags padded for parts without NULL arrays aren't counted (a byte a row).
            out.store.Absorb(std::move(p.store));
            out.reservations.push_back(std::move(p.reservation));
        }
        parts_.clear();
        if (out.store.rows > std::numeric_limits<uint32_t>::max()) {
            throw DatabaseException(sqlstate::kProgramLimitExceeded, "the parallel executor can't join against more than 4294967295 rows");
        }
        out.ready = true;
        SharedOutput<RightRows> done = std::move(out_);  // the operator's reference is the last
    }

private:
    std::vector<uint32_t> slots_;
    size_t row_bytes_{0};  // a row's bytes beside its strings
    SharedOutput<RightRows> out_;
    std::vector<std::unique_ptr<LocalState>> parts_;  // one per worker, after Combine
};

// A worker's place in its current left batch, and its scratch.
struct JoinLocal : LocalState {
    size_t next_right{0};              // the first right row not yet paired with this batch
    std::vector<uint32_t> left_rows;   // per candidate: its left batch row
    std::vector<uint32_t> right_rows;  // per candidate: its right row
    std::vector<uint8_t> matched;      // LEFT, SEMI, ANTI, MARK, SINGLE: per left batch row, 1 once a pair passed (MARK: 2 for a NULL one)
    uint32_t pad_waiting{0};           // LEFT: the batch's unmatched rows in left_rows, going out next
    Batch pairs;                       // SEMI, ANTI and MARK: the candidates, tested and never handed up
    std::vector<uint8_t> is_false;     // a null-aware ANTI or MARK: per candidate, 1 when its predicate is FALSE
    Selection mark_sel;                // MARK: the candidates its NULL predicate passes
    EvalScratch scratch;

    JoinLocal() : left_rows(kBatchSize), right_rows(kBatchSize) {}
};

// A left row's flag: a pair passed; for MARK, a pair was NULL or passed its NULL predicate.
constexpr uint8_t kPassedFlag = 1;
constexpr uint8_t kMaybeFlag = 2;

// Pairs left batches with right rows, a block at a time, keeping passing pairs.
class NestedLoopOperator final : public Operator {
public:
    NestedLoopOperator(NestedLoopSpec spec, std::shared_ptr<const RightRows> right)
        : spec_(std::move(spec)), right_(std::move(right)), keeps_left_(KeepsLeftRows(spec_.mode)),
          null_aware_(spec_.null_aware && (spec_.mode == JoinMode::ANTI || spec_.mode == JoinMode::MARK)), single_(spec_.mode == JoinMode::SINGLE),
          out_types_(OutTypes(spec_)) {
        assert(spec_.right_materialized && "the right side is always kept whole first");
        assert(spec_.types.size() == spec_.left_slots.size() + spec_.right_slots.size() && "one type per candidate slot");
    }

    // Each worker keeps its own place, so workers never share one.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<JoinLocal>(); }

    // Candidate b * active + k: active left row k, right row next + b.
    // HAVE_MORE_OUTPUT while right rows, or a LEFT join's padded rows, remain
    // for this batch; in is left untouched. SINGLE raises on a left row's second
    // passing pair; with no predicate, as soon as a left row meets 2+ right rows.
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override {
        assert(right_->ready && "the right side must be finalized before the join runs");
        auto& l = static_cast<JoinLocal&>(*local);
        if (keeps_left_) return KeepLeftRows(in, out, l);
        ShapeBatch(out, spec_.types);
        if (l.pad_waiting > 0) {
            EmitPadded(in, out, l, std::exchange(l.pad_waiting, 0));
            return OpResult::NEED_INPUT;
        }
        const uint32_t active = in.Active();
        const size_t right = right_->store.rows;
        if (active == 0 || right == 0) {
            l.next_right = 0;
            // With no right row, a LEFT join pads every left row.
            if (!spec_.left_outer) {
                out.Reset(0);
                return OpResult::NEED_INPUT;
            }
            for (uint32_t k = 0; k < active; ++k) l.left_rows[k] = in.sel[k];
            EmitPadded(in, out, l, active);
            return OpResult::NEED_INPUT;
        }
        if (single_ && spec_.predicate == nullptr && right > 1) throw DatabaseException(sqlstate::kCardinalityViolation, kSecondRowText);
        // A LEFT join with a predicate tracks which left rows paired; without one, all do.
        const bool tracks = spec_.left_outer && spec_.predicate != nullptr;
        if (tracks && l.next_right == 0) l.matched.assign(kBatchSize, 0);

        const auto block = static_cast<uint32_t>(std::min<size_t>(std::max(1u, kBatchSize / active), right - l.next_right));
        const uint32_t n = block * active;
        for (uint32_t b = 0; b < block; ++b) {
            const auto r = static_cast<uint32_t>(l.next_right + b);
            for (uint32_t k = 0; k < active; ++k) {
                l.left_rows[b * active + k] = in.sel[k];
                l.right_rows[b * active + k] = r;
            }
        }

        out.Reset(n);
        const size_t lefts = spec_.left_slots.size();
        for (size_t s = 0; s < lefts; ++s) Gather(in.slots[spec_.left_slots[s]], l.left_rows.data(), n, out.slots[s]);
        for (size_t s = 0; s < spec_.right_slots.size(); ++s) Gather(right_->store.columns[s], l.right_rows.data(), n, out.slots[lefts + s]);
        if (spec_.predicate) spec_.predicate->Select(out, out.sel, l.scratch);
        if (tracks && single_) {
            for (uint32_t i = 0; i < out.Active(); ++i) {
                uint8_t& flag = l.matched[l.left_rows[out.sel[i]]];
                if (flag != 0) throw DatabaseException(sqlstate::kCardinalityViolation, kSecondRowText);
                flag = kPassedFlag;
            }
        } else if (tracks) {
            for (uint32_t i = 0; i < out.Active(); ++i) l.matched[l.left_rows[out.sel[i]]] = 1;
        }

        l.next_right += block;
        if (l.next_right < right) return OpResult::HAVE_MORE_OUTPUT;
        l.next_right = 0;
        if (!tracks) return OpResult::NEED_INPUT;

        // The rows no pair passed go out next, now if no pair is waiting.
        uint32_t unmatched = 0;
        for (uint32_t k = 0; k < active; ++k) {
            if (l.matched[in.sel[k]] == 0) l.left_rows[unmatched++] = in.sel[k];
        }
        if (unmatched > 0 && out.Active() > 0) {
            l.pad_waiting = unmatched;
            return OpResult::HAVE_MORE_OUTPUT;
        }
        if (unmatched > 0) EmitPadded(in, out, l, unmatched);
        return OpResult::NEED_INPUT;
    }

    // The left side's pipeline is done: the right rows and their count go.
    void PipelineDone() override { right_.reset(); }

private:
    // What goes out: a candidate's types; or the left side's, with MARK's mark after them.
    static std::vector<VType> OutTypes(const NestedLoopSpec& spec) {
        if (!KeepsLeftRows(spec.mode)) return spec.types;
        std::vector<VType> out(spec.types.begin(), spec.types.begin() + static_cast<std::ptrdiff_t>(spec.left_slots.size()));
        if (spec.mode == JoinMode::MARK) out.push_back(VType{});
        return out;
    }

    // SEMI, ANTI and MARK: pairs the whole batch with every right row, a block at a time
    // into a scratch batch, flagging each left row some pair passes (for a null-aware
    // ANTI, some pair not FALSE). Then hands up the rows SEMI or ANTI keeps, left slots
    // only, or MARK every row with its mark: 1 when a pair passed, else NULL when a
    // pair passed the NULL predicate or, null-aware, was NULL, else 0.
    OpResult KeepLeftRows(const Batch& in, Batch& out, JoinLocal& l) const {
        ShapeBatch(out, out_types_);
        const uint32_t active = in.Active();
        const size_t right = right_->store.rows;
        const bool mark = spec_.mode == JoinMode::MARK;
        l.matched.assign(kBatchSize, 0);
        if (right > 0 && spec_.predicate == nullptr) {
            // Every pair passes.
            for (uint32_t k = 0; k < active; ++k) l.matched[in.sel[k]] = kPassedFlag;
        }

        const size_t lefts = spec_.left_slots.size();
        for (size_t next = 0; active > 0 && spec_.predicate != nullptr && next < right;) {
            const auto block = static_cast<uint32_t>(std::min<size_t>(std::max(1u, kBatchSize / active), right - next));
            const uint32_t n = block * active;
            for (uint32_t b = 0; b < block; ++b) {
                for (uint32_t k = 0; k < active; ++k) {
                    l.left_rows[b * active + k] = in.sel[k];
                    l.right_rows[b * active + k] = static_cast<uint32_t>(next + b);
                }
            }

            ShapeBatch(l.pairs, spec_.types);
            l.pairs.Reset(n);
            for (size_t s = 0; s < lefts; ++s) Gather(in.slots[spec_.left_slots[s]], l.left_rows.data(), n, l.pairs.slots[s]);
            for (size_t s = 0; s < spec_.right_slots.size(); ++s) Gather(right_->store.columns[s], l.right_rows.data(), n, l.pairs.slots[lefts + s]);
            if (mark) {
                FlagMarks(l, n);
            } else if (null_aware_) {
                spec_.predicate->SelectFalse(l.pairs, l.pairs.sel, l.scratch);
                l.is_false.assign(n, 0);
                for (uint32_t i = 0; i < l.pairs.Active(); ++i) l.is_false[l.pairs.sel[i]] = 1;
                for (uint32_t i = 0; i < n; ++i) {
                    if (l.is_false[i] == 0) l.matched[l.left_rows[i]] = 1;
                }
            } else {
                spec_.predicate->Select(l.pairs, l.pairs.sel, l.scratch);
                for (uint32_t i = 0; i < l.pairs.Active(); ++i) l.matched[l.left_rows[l.pairs.sel[i]]] = 1;
            }
            next += block;
        }

        const bool want = spec_.mode == JoinMode::SEMI;
        uint32_t m = 0;
        for (uint32_t k = 0; k < active; ++k) {
            if (mark || (l.matched[in.sel[k]] != 0) == want) l.left_rows[m++] = in.sel[k];
        }

        out.Reset(m);
        for (size_t s = 0; s < lefts && m > 0; ++s) Gather(in.slots[spec_.left_slots[s]], l.left_rows.data(), m, out.slots[s]);
        if (mark) WriteMarks(out, l, m, lefts);
        return OpResult::NEED_INPUT;
    }

    // MARK: flags the left rows of the scratch batch's n candidates. A NULL predicate
    // passing, or a null-aware candidate that's NULL (neither TRUE nor FALSE), flags
    // a maybe; a TRUE one, a pass.
    void FlagMarks(JoinLocal& l, uint32_t n) const {
        if (spec_.mark_null) {
            l.mark_sel = l.pairs.sel;
            spec_.mark_null->Select(l.pairs, l.mark_sel, l.scratch);
            for (uint32_t i = 0; i < l.mark_sel.Size(); ++i) l.matched[l.left_rows[l.mark_sel[i]]] |= kMaybeFlag;
        }
        
        if (null_aware_) {
            l.mark_sel = l.pairs.sel;
            spec_.predicate->SelectFalse(l.pairs, l.mark_sel, l.scratch);
            l.is_false.assign(n, 0);
            for (uint32_t i = 0; i < l.mark_sel.Size(); ++i) l.is_false[l.mark_sel[i]] = 1;
            for (uint32_t i = 0; i < n; ++i) {
                if (l.is_false[i] == 0) l.matched[l.left_rows[i]] |= kMaybeFlag;
            }
        }
        
        spec_.predicate->Select(l.pairs, l.pairs.sel, l.scratch);
        for (uint32_t i = 0; i < l.pairs.Active(); ++i) l.matched[l.left_rows[l.pairs.sel[i]]] |= kPassedFlag;
    }

    // MARK: writes the marks of out's m rows, left rows left_rows[0..m), into slot `at`.
    static void WriteMarks(Batch& out, const JoinLocal& l, uint32_t m, size_t at) {
        Vector& mark = out.slots[at];
        int64_t* values = mark.I64();
        for (uint32_t i = 0; i < m; ++i) {
            const uint8_t flag = l.matched[l.left_rows[i]];
            values[i] = (flag & kPassedFlag) != 0 ? 1 : 0;
            if ((flag & kPassedFlag) == 0 && (flag & kMaybeFlag) != 0) mark.MutableNulls()[i] = 1;
        }
    }

    // LEFT: writes m padded rows, left rows left_rows[0..m) beside NULL right slots.
    void EmitPadded(const Batch& in, Batch& out, JoinLocal& l, uint32_t m) const {
        out.Reset(m);
        if (m == 0) return;
        const size_t lefts = spec_.left_slots.size();
        for (size_t s = 0; s < lefts; ++s) Gather(in.slots[spec_.left_slots[s]], l.left_rows.data(), m, out.slots[s]);
        for (size_t s = 0; s < spec_.right_slots.size(); ++s) FillNulls(out.slots[lefts + s], m);
    }

    NestedLoopSpec spec_;
    std::shared_ptr<const RightRows> right_;
    bool keeps_left_;               // SEMI, ANTI or MARK: left rows go out, never pairs
    bool null_aware_;               // a null-aware ANTI or MARK
    bool single_;                   // SINGLE: a left row's second passing pair raises
    std::vector<VType> out_types_;  // what goes out: a candidate's types, or the left side's (and MARK's mark)
};

}  // namespace

// The sink and operator share the right rows, so neither outlives what it reads.
// The sizes are checked before the right side's types are cut from the list.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> MakeNestedLoopJoin(NestedLoopSpec spec) {
    const bool sizes_match = spec.types.size() == spec.left_slots.size() + spec.right_slots.size();
    assert(sizes_match && "one type per candidate slot");
    if (!sizes_match) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's nested-loop join spec has mismatched lists");
    if (spec.mode == JoinMode::SINGLE && !spec.left_outer) throw DatabaseException(sqlstate::kInternalError, "the parallel executor runs a SINGLE join as a LEFT join");
    if (spec.mode == JoinMode::MARK && spec.left_outer) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's nested-loop join can't be LEFT and MARK at once");
    if (spec.mark_null != nullptr && spec.mode != JoinMode::MARK) throw DatabaseException(sqlstate::kInternalError, "the parallel executor takes a NULL predicate only on a MARK join");
    if (KeepsLeftRows(spec.mode) && spec.left_outer) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's nested-loop join can't be LEFT and SEMI or ANTI at once");
    SharedOutput<RightRows> right;
    std::shared_ptr<const RightRows> reader = right.Reader();
    const std::vector<VType> right_types(spec.types.begin() + static_cast<std::ptrdiff_t>(spec.left_slots.size()), spec.types.end());
    auto sink = std::make_unique<RightSink>(spec.right_slots, right_types, std::move(right));
    auto op = std::make_unique<NestedLoopOperator>(std::move(spec), std::move(reader));
    return {std::move(sink), std::move(op)};
}

}  // namespace shilmandb::parallel
