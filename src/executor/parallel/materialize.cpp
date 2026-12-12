#include "executor/parallel/materialize.hpp"
#include "common/exception.hpp"
#include "executor/parallel/basic_operators.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/temp_file.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace shilmandb::parallel {

namespace {

// A block closes once its estimated bytes reach this, so reading one back stays small.
constexpr size_t kBlockBytes = size_t{256} << 10;

// Counts for tests, added to by every worker.
std::atomic<uint64_t> blocks_spilled{0};
std::atomic<uint64_t> blocks_read{0};
std::atomic<uint64_t> buffers_freed{0};

// Up to kBatchSize rows of every kept column; strings live in its part's arena.
struct Block {
    std::vector<ColumnBuffer> columns;
    uint32_t rows{0};
};

// A block written to a temp file: where it starts and its rows.
struct SpilledBlock {
    uint64_t offset{0};
    uint32_t rows{0};
};

// One worker's rows: blocks in memory, and the blocks it wrote to its temp file.
struct BufferPart : LocalState {
    std::vector<Block> blocks;      // closed, in memory
    Block open;                     // the block being filled
    StringArena arena;              // the strings of every block in memory
    size_t open_strings_from{0};    // arena bytes before the open block's strings
    size_t rows{0};                 // rows in memory, the open block's included
    size_t closed_null_bytes{0};    // NULL flag bytes of the closed blocks
    MemoryReservation reservation;  // the rows in memory, after every Consume
    bool pooled{false};             // Finalize moved that count into one pooled reservation
    const std::string* temp_dir{nullptr};
    SpillCounters* counters{nullptr};
    bool spill_everything{false};
    std::unique_ptr<TempFile> file;      // made on the first spill
    std::vector<SpilledBlock> spilled;   // in file, in write order
};

// Where one morsel's rows are: a block in memory, or one in a temp file.
struct BlockRef {
    const Block* memory{nullptr};
    const TempFile* file{nullptr};
    uint64_t offset{0};
    uint32_t rows{0};
};

// A combined part.
BufferPart& PartOf(const std::unique_ptr<LocalState>& part) {
    return static_cast<BufferPart&>(*part);
}

// The open block's bytes by the estimate: fixed bytes, NULL flags and strings.
size_t OpenBytes(const BufferPart& p, size_t row_bytes) {
    return p.open.rows * row_bytes + NullFlagBytes(p.open.columns) + (p.arena.BytesUsed() - p.open_strings_from);
}

// Every row in memory by the estimate.
size_t HeldBytes(const BufferPart& p, size_t row_bytes) {
    return p.rows * row_bytes + p.closed_null_bytes + NullFlagBytes(p.open.columns) + p.arena.BytesUsed();
}

// Brings the count to what the part holds; false when the budget refuses.
bool Recount(BufferPart& p, size_t row_bytes) {
    const size_t held = HeldBytes(p, row_bytes);
    const size_t counted = p.reservation.Bytes();
    if (held < counted) p.reservation.Shrink(counted - held);
    return held <= counted || p.reservation.Grow(held - counted);
}

// Puts the open block, if it has rows, after the closed ones.
void CloseBlock(BufferPart& p, size_t columns) {
    if (p.open.rows == 0) return;
    p.closed_null_bytes += NullFlagBytes(p.open.columns);
    p.blocks.push_back(std::move(p.open));
    p.open = Block{std::vector<ColumnBuffer>(columns), 0};
    p.open_strings_from = p.arena.BytesUsed();
}

// Writes every block in memory to the part's temp file, then frees them.
// The count keeps its spare for the rows to come.
void SpillAll(BufferPart& p, const std::vector<ValueArray>& arrays) {
    CloseBlock(p, arrays.size());
    if (!p.blocks.empty()) {
        if (!p.file) p.file = std::make_unique<TempFile>(SpillDirectory(p.temp_dir), p.counters);
        std::vector<const ColumnBuffer*> columns(arrays.size());
        for (const Block& b : p.blocks) {
            for (size_t c = 0; c < columns.size(); ++c) columns[c] = &b.columns[c];
            p.spilled.push_back(SpilledBlock{p.file->WriteBlock(columns, arrays, 0, b.rows), b.rows});
        }
        blocks_spilled.fetch_add(p.blocks.size(), std::memory_order_relaxed);
    }
    p.blocks.clear();
    p.arena.Clear();
    p.open_strings_from = 0;
    p.rows = 0;
    p.closed_null_bytes = 0;
    p.reservation.Shrink(p.reservation.Bytes());
}

// Rows 0..kBatchSize-1, for gathering a whole block.
const uint32_t* EveryRow() {
    static const std::vector<uint32_t> rows = [] {
        std::vector<uint32_t> all(kBatchSize);
        std::iota(all.begin(), all.end(), 0u);
        return all;
    }();
    return rows.data();
}

}  // namespace

// What the readers share: every part, with its blocks, file and count, and a morsel
// per block. It goes when the sink and every reader have let go.
struct BufferedRows {
    std::vector<std::unique_ptr<LocalState>> parts;
    std::vector<BlockRef> morsels;
    std::optional<MemoryReservation> pooled;  // the parts' counts, when they pooled

    BufferedRows() = default;
    BufferedRows(const BufferedRows&) = delete;
    BufferedRows& operator=(const BufferedRows&) = delete;
    ~BufferedRows() { buffers_freed.fetch_add(1, std::memory_order_relaxed); }
};

namespace {

// A reader's place: its morsel's block and, for a spilled one, the block read back.
struct ReaderLocal : LocalState {
    const BlockRef* block{nullptr};
    bool handed{true};               // the morsel's one batch went out
    std::vector<ColumnBuffer> read;  // a spilled block's columns
    StringArena arena;               // their strings
};

// Hands out a buffer's blocks, one batch a morsel; several readers may share a buffer.
class BufferReader final : public Source {
public:
    BufferReader(std::shared_ptr<const BufferedRows> rows, std::vector<uint32_t> columns, std::vector<VType> types, std::vector<ValueArray> arrays)
        : rows_(std::move(rows)), columns_(std::move(columns)), types_(std::move(types)), arrays_(std::move(arrays)) {}

    // The sink's Finalize, in an earlier pipeline, made every block.
    void Prepare(QueryContext&) override {}

    [[nodiscard]] size_t MorselCount() const override { return rows_->morsels.size(); }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override {
        auto local = std::make_unique<ReaderLocal>();
        local->read.resize(arrays_.size());
        return local;
    }

    // A spilled block is read back here, over the last one.
    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<ReaderLocal&>(local);
        l.block = &rows_->morsels[morsel];
        l.handed = false;
        if (l.block->memory != nullptr) return;
        for (ColumnBuffer& b : l.read) ClearBuffer(b);
        l.arena.Clear();
        uint64_t offset = l.block->offset;
        if (!l.block->file->ReadBlock(&offset, l.read, arrays_, l.arena)) {
            assert(false && "a buffered block offset past the file's end");
            throw DatabaseException(sqlstate::kDataCorrupted, "damaged temp file: a buffered block past the file's end");
        }
        blocks_read.fetch_add(1, std::memory_order_relaxed);
    }

    // The whole block as one batch. Strings point into the buffer, or into
    // this worker's arena until its next morsel.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<ReaderLocal&>(local);
        if (l.handed) return false;
        l.handed = true;
        const uint32_t rows = l.block->rows;
        assert(rows <= kBatchSize && "a buffered block holds more than a batch");
        const std::vector<ColumnBuffer>& from = l.block->memory != nullptr ? l.block->memory->columns : l.read;
        ShapeBatch(out, types_);
        out.Reset(rows);
        for (size_t k = 0; k < columns_.size(); ++k) Gather(from[columns_[k]], EveryRow(), rows, out.slots[k]);
        return true;
    }

    // This reader is done; the last one to let go frees the rows.
    void PipelineDone() override { rows_.reset(); }

private:
    std::shared_ptr<const BufferedRows> rows_;
    std::vector<uint32_t> columns_;   // the buffer column each slot holds
    std::vector<VType> types_;        // one per slot
    std::vector<ValueArray> arrays_;  // every buffer column's, for reading blocks back
};

// Keeps every part's blocks on its worker's floor, when every worker's fit the kept cap.
bool KeepParts(const QueryContext& ctx, const std::vector<std::unique_ptr<LocalState>>& parts) {
    if (!ctx.MayKeepOnFloors()) return false;
    std::vector<MemoryReservation*> list;
    list.reserve(parts.size());
    for (const auto& part : parts) list.push_back(&PartOf(part).reservation);
    return MemoryReservation::KeepOnFloors(list);
}

// An empty part with one buffer per kept column.
std::unique_ptr<BufferPart> NewPart(size_t columns) {
    auto part = std::make_unique<BufferPart>();
    part->open.columns.resize(columns);
    return part;
}

}  // namespace

// Arrays and a row's fixed bytes from the kept columns' types.
MaterializeSink::MaterializeSink(MaterializeSpec spec) : spec_(std::move(spec)) {
    assert(spec_.columns.size() == spec_.types.size() && "one type per kept column");
    for (const VType& t : spec_.types) {
        arrays_.push_back(ArrayOf(t));
        row_bytes_ += ArrayWidth(arrays_.back());
    }
}

// Readers may still hold the rows; they free them when they're done.
MaterializeSink::~MaterializeSink() = default;

// Readers share the rows, so a reader keeps them as long as it needs them.
std::unique_ptr<Source> MaterializeSink::MakeReader(std::vector<uint32_t> columns) const {
    std::shared_ptr<const BufferedRows> rows = out_.Reader();
    if (rows == nullptr) throw DatabaseException(sqlstate::kInternalError, "the parallel executor made a buffer's reader after its rows were finished");
    std::vector<VType> types;
    for (uint32_t c : columns) {
        if (c >= spec_.types.size()) throw DatabaseException(sqlstate::kInternalError, "the parallel executor read column " + std::to_string(c) + " of a buffer of " + std::to_string(spec_.types.size()));
        types.push_back(spec_.types[c]);
    }
    return std::make_unique<BufferReader>(std::move(rows), std::move(columns), std::move(types), arrays_);
}

// A local without a budget: every Grow succeeds.
std::unique_ptr<LocalState> MaterializeSink::MakeLocal() const {
    return NewPart(arrays_.size());
}

// Counted on this worker's floor first; spills go to the query's temp directory.
std::unique_ptr<LocalState> MaterializeSink::MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const {
    auto part = NewPart(arrays_.size());
    part->reservation = MemoryReservation(ctx.budget, worker);
    part->temp_dir = ctx.temp_dir;
    part->counters = ctx.spill;
    part->spill_everything = ctx.spill_everything;
    return part;
}

// Copies the active rows into the open block, closing it first when they wouldn't fit.
// Refused room, or spilling everything, every block in memory goes to disk.
void MaterializeSink::Consume(Batch& in, LocalState& local) const {
    auto& p = static_cast<BufferPart&>(local);
    const uint32_t n = in.Active();
    if (n == 0) return;
    if (p.open.rows > 0 && (p.open.rows + n > kBatchSize || OpenBytes(p, row_bytes_) >= kBlockBytes)) CloseBlock(p, arrays_.size());
    for (size_t k = 0; k < spec_.columns.size(); ++k) {
        const Vector& v = in.slots[spec_.columns[k]];
        assert(v.Type() == spec_.types[k] && "a kept column holds another type");
        Append(v, in.sel, p.open.columns[k], p.arena);
    }
    p.open.rows += n;
    p.rows += n;
    if (p.spill_everything || !Recount(p, row_bytes_)) SpillAll(p, arrays_);
}

// Keeps the worker's blocks, arena and all; a later pipeline may add more parts.
void MaterializeSink::Combine(std::unique_ptr<LocalState> local) {
    parts_.push_back(std::move(local));
}

// The rows outlive every feeding pipeline, so their count pools into one reservation,
// stays on the floors when every worker's fits the kept cap, or leaves the floors,
// writing the blocks out. Then the readers get a morsel per block.
void MaterializeSink::Finalize(QueryContext& ctx) {
    for (const auto& part : parts_) CloseBlock(PartOf(part), arrays_.size());
    std::optional<MemoryReservation> pooled = PoolParts(ctx.budget, parts_.size(), [this](size_t i) -> BufferPart& { return PartOf(parts_[i]); },
                                                        [](const BufferPart& p) { return p.reservation.Bytes(); });
    if (!pooled && !KeepParts(ctx, parts_)) {
        ForEachTask(ctx, parts_.size(), [this](size_t i) {
            BufferPart& p = PartOf(parts_[i]);
            for (size_t left = p.reservation.LeaveFloor(); left > 0; left = p.reservation.LeaveFloor()) SpillAll(p, arrays_);
        });
    }
    ForEachTask(ctx, parts_.size(), [this](size_t i) {
        BufferPart& p = PartOf(parts_[i]);
        if (p.file) p.file->FinishWriting();
    });

    BufferedRows& out = out_.Mutable();
    for (auto& part : parts_) {
        const BufferPart& p = PartOf(part);
        for (const Block& b : p.blocks) out.morsels.push_back(BlockRef{&b, nullptr, 0, b.rows});
        for (const SpilledBlock& s : p.spilled) out.morsels.push_back(BlockRef{nullptr, p.file.get(), s.offset, s.rows});
        out.parts.push_back(std::move(part));
    }
    out.pooled = std::move(pooled);
    parts_.clear();
    SharedOutput<BufferedRows> done = std::move(out_);  // the readers' references are the last
}

// Done when any watched limit is used up.
bool MaterializeSink::Done() const {
    return std::any_of(limits_.begin(), limits_.end(), [](const LimitCounter* l) { return l->Reached(); });
}

// Read with relaxed loads; tests take differences between quiet points.
uint64_t MaterializeBlocksSpilledForTest() {
    return blocks_spilled.load(std::memory_order_relaxed);
}

// Read with relaxed loads; tests take differences between quiet points.
uint64_t MaterializeBlocksReadForTest() {
    return blocks_read.load(std::memory_order_relaxed);
}

// Read with relaxed loads; tests take differences between quiet points.
uint64_t MaterializeBuffersFreedForTest() {
    return buffers_freed.load(std::memory_order_relaxed);
}

}  // namespace shilmandb::parallel
