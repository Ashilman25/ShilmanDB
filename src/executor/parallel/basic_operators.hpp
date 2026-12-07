#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/pipeline.hpp"
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace shilmandb::parallel {

// Keeps the rows where a predicate is true; the batch passes on without a copy.
class FilterOperator : public Operator {
public:
    explicit FilterOperator(std::unique_ptr<CompiledExpr> predicate);

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override;
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override;

private:
    std::unique_ptr<CompiledExpr> predicate_;
};

// Computes one output slot per expression, for the input's active rows.
class ProjectionOperator : public Operator {
public:
    explicit ProjectionOperator(std::vector<std::unique_ptr<CompiledExpr>> expressions);

    // The type of each output slot, in order.
    [[nodiscard]] const std::vector<VType>& OutputTypes() const { return types_; }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override;
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override;

private:
    std::vector<std::unique_ptr<CompiledExpr>> expressions_;
    std::vector<VType> types_;
};

// a + b, or the largest uint64_t when that passes it.
[[nodiscard]] constexpr uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

// Rows a worker took from a LIMIT: it drops the first `skipped`,
// then keeps the next `kept`.
struct LimitTake {
    uint64_t skipped{0};
    uint64_t kept{0};
};

// Row numbers a LIMIT hands out, shared by every worker. Rows numbered
// offset up to offset + limit are kept; then the counter is used up.
class LimitCounter {
public:
    explicit LimitCounter(uint64_t limit, uint64_t offset = 0) : offset_(offset), end_(SaturatingAdd(offset, limit)) {}

    // Takes the next run of up to `wanted` row numbers and says which are kept.
    // Const, so a shared operator can call it; the count is atomic.
    [[nodiscard]] LimitTake Take(uint64_t wanted) const;

    // True once every row the limit keeps is taken.
    [[nodiscard]] bool Reached() const { return taken_.load(std::memory_order_relaxed) >= end_; }

private:
    const uint64_t offset_;
    const uint64_t end_;  // one past the last row kept; the largest uint64_t for no limit
    mutable std::atomic<uint64_t> taken_{0};
};

// Passes on the rows its counter keeps; the pipeline's sink watches the counter.
class LimitOperator : public Operator {
public:
    explicit LimitOperator(uint64_t limit, uint64_t offset = 0) : counter_(limit, offset) {}

    [[nodiscard]] const LimitCounter& Counter() const { return counter_; }

    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override;

private:
    LimitCounter counter_;
};

}  // namespace shilmandb::parallel
