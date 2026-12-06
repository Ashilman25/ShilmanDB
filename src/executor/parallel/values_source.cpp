#include "executor/parallel/values_source.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <cassert>
#include <utility>

namespace shilmandb::parallel {

namespace {

// One worker's place in the rows.
struct ValuesLocal : LocalState {
    size_t next{0};
};

// Hands out its rows in one morsel, kBatchSize at a time; nothing is read.
class ValuesSource final : public Source {
public:
    ValuesSource(size_t rows, std::vector<VType> types) : rows_(rows), types_(std::move(types)) {}

    // The rows are known when the plan is built.
    void Prepare(QueryContext&) override {}

    // One morsel, so one worker hands out every row.
    [[nodiscard]] size_t MorselCount() const override { return 1; }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<ValuesLocal>(); }

    void StartMorsel(size_t, LocalState& local) const override { static_cast<ValuesLocal&>(local).next = 0; }

    // The next rows. Slots hold no values yet: only rows with no columns.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<ValuesLocal&>(local);
        if (l.next >= rows_) return false;
        assert(types_.empty() && "rows of constants with columns aren't built yet");
        const auto n = static_cast<uint32_t>(std::min<size_t>(kBatchSize, rows_ - l.next));
        ShapeBatch(out, types_);
        out.Reset(n);
        l.next += n;
        return true;
    }

private:
    size_t rows_;
    std::vector<VType> types_;
};

}  // namespace

std::unique_ptr<Source> MakeValuesSource(size_t rows, std::vector<VType> types) {
    if (rows > 0 && !types.empty()) throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't run VALUES rows with columns yet");
    return std::make_unique<ValuesSource>(rows, std::move(types));
}

}  // namespace shilmandb::parallel
