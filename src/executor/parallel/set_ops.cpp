#include "executor/parallel/set_ops.hpp"
#include "common/exception.hpp"
#include "executor/parallel/column_buffer.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <utility>

namespace shilmandb::parallel {

namespace {

// A worker's place in its input: the counts, read once per input, then the
// next active row to copy and how many copies of it are left.
struct RepeatLocal : LocalState {
    EvalScratch scratch;
    Vector counts;
    bool started{false};    // counts hold this input's values
    uint32_t next{0};       // index into the input's selection
    int64_t left{-1};       // copies of that row still to make; -1 before it's read
    std::vector<uint32_t> rows;  // output row r copies input row rows[r]

    explicit RepeatLocal(const VType& count_type) : counts(count_type), rows(kBatchSize) {}
};

}  // namespace

RepeatOperator::RepeatOperator(std::unique_ptr<CompiledExpr> count, std::vector<VType> types) : count_(std::move(count)), types_(std::move(types)) {
    if (count_->Type().kind != Kind::INTEGER) throw DatabaseException(sqlstate::kInternalError, "the parallel executor repeats rows only by an integer count");
}

// Each worker keeps its own counts and place.
std::unique_ptr<LocalState> RepeatOperator::MakeLocal() const {
    return std::make_unique<RepeatLocal>(count_->Type());
}

// Fills up to a batch of copies, in input order; strings point into the
// input, which stays until every copy has gone out.
OpResult RepeatOperator::Execute(Batch& in, Batch& out, LocalState* local) const {
    auto& l = static_cast<RepeatLocal&>(*local);
    if (!l.started) {
        count_->Evaluate(in, in.sel, l.counts, l.scratch);
        l.started = true;
        l.next = 0;
        l.left = -1;
    }

    const int64_t* counts = l.counts.I64();
    const uint8_t* nulls = l.counts.Nulls();
    uint32_t n = 0;
    while (n < kBatchSize && l.next < in.Active()) {
        const uint32_t row = in.sel[l.next];
        if (l.left < 0) l.left = nulls != nullptr && nulls[row] != 0 ? 0 : std::max<int64_t>(counts[row], 0);
        const auto copies = static_cast<uint32_t>(std::min<int64_t>(l.left, kBatchSize - n));
        std::fill_n(l.rows.begin() + n, copies, row);
        n += copies;
        l.left -= copies;
        if (l.left == 0) {
            ++l.next;
            l.left = -1;
        }
    }

    ShapeBatch(out, types_);
    out.Reset(n);
    for (size_t k = 0; k < types_.size(); ++k) Gather(in.slots[k], l.rows.data(), n, out.slots[k]);
    if (l.next < in.Active()) return OpResult::HAVE_MORE_OUTPUT;
    l.started = false;
    return OpResult::NEED_INPUT;
}

OpResult NoNullsLeftOperator::Execute(Batch& in, Batch& out, LocalState*) const {
    for (const uint32_t slot : slots_) {
#ifndef NDEBUG
        for (uint32_t i = 0; i < in.Active(); ++i) assert(!in.slots[slot].IsNullAt(in.sel[i]) && "a NULL got through a set operation the plan says keeps none");
#endif
        in.slots[slot].ClearNulls();
    }
    std::swap(in, out);
    return OpResult::NEED_INPUT;
}

}  // namespace shilmandb::parallel
