#pragma once
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/vector.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace shilmandb::parallel {

class LimitCounter;
struct BufferedRows;

// The columns a buffer keeps: buffer column k is input slot columns[k].
struct MaterializeSpec {
    std::vector<uint32_t> columns;
    std::vector<VType> types;  // one per kept column
};

// Keeps every row the pipelines feeding it hand over, for readers that run later.
// Each worker copies rows into its own blocks of up to kBatchSize rows,
// counted in its budget; refused room, it writes them to a temp file.
// Finalize, after the last feeding pipeline, keeps the blocks in memory
// when the budget allows, else writes them out too.
// The rows go once the last reader's pipeline is done.
class MaterializeSink final : public Sink {
public:
    explicit MaterializeSink(MaterializeSpec spec);
    ~MaterializeSink() override;

    MaterializeSink(const MaterializeSink&) = delete;
    MaterializeSink& operator=(const MaterializeSink&) = delete;

    // Done once this counter is used up, so the feeding pipeline stops early.
    void WatchLimit(const LimitCounter* counter) { limits_.push_back(counter); }

    // A reader handing out buffer columns `columns` as slots 0..n-1, a block a morsel.
    // Every reader is made before Finalize; each holds the rows until its pipeline is done.
    [[nodiscard]] std::unique_ptr<Source> MakeReader(std::vector<uint32_t> columns) const;

    // A local without a budget, so it never spills.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override;

    // A local counted against this worker's budget, spilling to the query's temp directory.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override;

    void Consume(Batch& in, LocalState& local) const override;
    void Combine(std::unique_ptr<LocalState> local) override;
    void Finalize(QueryContext& ctx) override;
    [[nodiscard]] bool Done() const override;

private:
    MaterializeSpec spec_;
    std::vector<ValueArray> arrays_;  // one per kept column
    size_t row_bytes_{0};             // a row's fixed bytes: each value's array width
    std::vector<const LimitCounter*> limits_;
    SharedOutput<BufferedRows> out_;
    std::vector<std::unique_ptr<LocalState>> parts_;  // one per worker of each feeding pipeline
};

// Tests only: blocks every buffer has written to temp files, in this process.
[[nodiscard]] uint64_t MaterializeBlocksSpilledForTest();

// Tests only: blocks every reader has read back from temp files, in this process.
[[nodiscard]] uint64_t MaterializeBlocksReadForTest();

// Tests only: buffers freed so far, in this process.
[[nodiscard]] uint64_t MaterializeBuffersFreedForTest();

}  // namespace shilmandb::parallel
