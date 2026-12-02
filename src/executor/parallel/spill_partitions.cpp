#include "executor/parallel/spill_partitions.hpp"
#include "common/exception.hpp"
#include "executor/parallel/memory_budget.hpp"
#include <algorithm>
#include <cassert>
#include <utility>

namespace shilmandb::parallel {

namespace {

// The smallest room a stream grows to, so tiny rows don't reallocate often.
constexpr size_t kMinStreamBytes = 64;

// Appends n raw bytes to a stream.
void AppendBytes(std::vector<char>& stream, const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    stream.insert(stream.end(), p, p + n);
}

// How many values a column holds, in the array its kind uses.
[[maybe_unused]] size_t RowsIn(const ColumnBuffer& col, ValueArray a) {
    switch (a) {
        case ValueArray::I64: return col.i64.size();
        case ValueArray::I128: return col.i128.size();
        case ValueArray::F64: return col.f64.size();
        case ValueArray::STR: return col.str.size();
    }
    return 0;
}

}  // namespace

// Reads the partition's blocks in the order they were written.
void SpillFile::ReadPartition(size_t partition, std::vector<ColumnBuffer>& out, StringArena& arena) const {
    out.resize(arrays.size());
    for (const uint64_t at : blocks.at(partition)) ReadBlockAt(at, out, arena);
}

// A recorded offset at the file's end means the
// record is wrong, so it never reads on.
void SpillFile::ReadBlockAt(uint64_t at, std::vector<ColumnBuffer>& out, StringArena& arena) const {
    uint64_t offset = at;
    if (!file.ReadBlock(&offset, out, arrays, arena)) {
        assert(false && "a recorded block offset is past the file's end");
        throw DatabaseException("damaged temp file: a spilled block past the file's end");
    }
}

// A fixed column has one stream; a string column has two, lengths then bytes.
// Each column also has a NULL stream, after all the value streams.
PartitionedWriter::PartitionedWriter(std::vector<ValueArray> arrays, std::string dir, SpillCounters* counters, MemoryReservation* reservation)
    : arrays_(std::move(arrays)), dir_(std::move(dir)), counters_(counters), reservation_(reservation) {
    for (const ValueArray a : arrays_) {
        first_stream_.push_back(stream_count_);
        stream_count_ += a == ValueArray::STR ? 2 : 1;
    }
    for (Buffer& b : buffers_) b.streams.resize(stream_count_ + arrays_.size());
    adds_.resize(stream_count_ + arrays_.size());
    row_nulls_.resize(arrays_.size());
    block_nulls_.resize(arrays_.size());
}

// Gives back every byte the buffers still count; buffered rows are dropped.
PartitionedWriter::~PartitionedWriter() {
    if (reservation_ != nullptr && charged_ > 0) reservation_->Shrink(charged_);
}

// Columns without NULL flags, into a buffer whose NULL streams hold no room,
// take the plain loops: no row of the call can touch a NULL stream.
void PartitionedWriter::Add(size_t partition, const std::vector<const ColumnBuffer*>& columns, const uint32_t* rows, size_t n) {
    if (partition >= kSpillPartitions) throw DatabaseException("spill partition " + std::to_string(partition) + " is out of range");
    if (columns.size() != arrays_.size()) throw DatabaseException("a spilled row needs one column per array kind");
    if (AnyNullFlags(columns) || buffers_[partition].null_room) {
        AddRows<true>(partition, columns, rows, n);
        return;
    }

    std::fill(row_nulls_.begin(), row_nulls_.end(), 0);
    row_null_cells_ = 0;
    AddRows<false>(partition, columns, rows, n);
}

// Buffers each row where its partition has room. From the first row refused room,
// the rest of the call goes out in blocks of at most a buffer.
// An oversized row is a block alone.
template <bool kNulls>
void PartitionedWriter::AddRows(size_t partition, const std::vector<const ColumnBuffer*>& columns, const uint32_t* rows, size_t n) {
    Buffer& b = buffers_[partition];
    bool appended = false;  // a row of this call went into the buffer
    for (size_t i = 0; i < n; ++i) {
        const size_t row_bytes = SizeRow<kNulls>(columns, rows[i]);
        if (row_bytes > kPartitionBufferBytes) {
            FlushPartition(partition, false);
            WriteRowAlone(partition, columns, rows[i]);
            continue;
        }
        if (b.used + (kNulls ? BytesInto(b) : row_bytes) > kPartitionBufferBytes) FlushPartition(partition, false);
        Room room = MakeRoom<kNulls>(b);
        // Full by fragmentation, or refused while holding only earlier calls' rows:
        // write it out, free its room, try once more.
        if (room == Room::FULL || (room == Room::REFUSED && b.rows > 0 && !appended)) {
            FlushPartition(partition, true);
            room = MakeRoom<kNulls>(b);
        }
        if (room != Room::OK) {
            WriteRest<kNulls>(partition, columns, rows + i, n - i);
            return;
        }
        AppendRow<kNulls>(b, columns, rows[i], kNulls ? BytesInto(b) : row_bytes);
        appended = true;
    }
}

// A counting sort by partition, then one Add per partition.
void PartitionedWriter::AddByPartition(const std::vector<const ColumnBuffer*>& columns, const uint8_t* partition_of, size_t n) {
    std::array<size_t, kSpillPartitions + 1> offsets{};
    for (size_t i = 0; i < n; ++i) ++offsets[partition_of[i] + 1];
    for (size_t p = 0; p < kSpillPartitions; ++p) offsets[p + 1] += offsets[p];

    std::array<size_t, kSpillPartitions> next{};
    std::copy(offsets.begin(), offsets.end() - 1, next.begin());
    order_.resize(n);
    
    for (size_t i = 0; i < n; ++i) order_[next[partition_of[i]]++] = static_cast<uint32_t>(i);
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        if (offsets[p + 1] > offsets[p]) Add(p, columns, order_.data() + offsets[p], offsets[p + 1] - offsets[p]);
    }
}

// A row's payload alone in a block; notes what it adds to each value stream.
// With kNulls, also its NULLs and value bytes, and the bytes count its NULL section.
template <bool kNulls>
size_t PartitionedWriter::SizeRow(const std::vector<const ColumnBuffer*>& columns, uint32_t row) {
    size_t row_bytes = 0;
    if constexpr (kNulls) row_null_cells_ = 0;
    for (size_t c = 0; c < arrays_.size(); ++c) {
        const size_t s = first_stream_[c];
        assert(row < RowsIn(*columns[c], arrays_[c]) && "spilled row past the column");
        if constexpr (kNulls) {
            const ColumnBuffer& col = *columns[c];
            assert((!BufferHasNulls(col) || row < col.nulls.size()) && "spilled row past the column's NULL flags");
            row_nulls_[c] = BufferHasNulls(col) && col.nulls[row] != 0 ? 1 : 0;
            row_null_cells_ += row_nulls_[c];
        }
        switch (arrays_[c]) {
            case ValueArray::I64: adds_[s] = sizeof(int64_t); break;
            case ValueArray::I128: adds_[s] = sizeof(__int128); break;
            case ValueArray::F64: adds_[s] = sizeof(double); break;
            case ValueArray::STR:
                adds_[s] = sizeof(uint32_t);
                adds_[s + 1] = columns[c]->str[row].size;
                row_bytes += adds_[s + 1];
                break;
        }
        row_bytes += adds_[s];
    }
    if constexpr (kNulls) {
        row_values_ = row_bytes;
        return row_bytes + NullSectionBytes(arrays_.size(), row_null_cells_, 1);
    } else {
        return row_bytes;
    }
}

// Bytes the current row adds to b's payload. Notes its adds to each NULL stream:
// a flag to a started stream; zeros, then a flag, to one it starts.
size_t PartitionedWriter::BytesInto(const Buffer& b) {
    if (!UsesNullStreams(b)) return row_values_;
    assert((b.null_columns == 0 || b.null_room) && "a started NULL stream holds room");
    size_t bytes = row_values_;
    if (b.null_columns == 0 && row_null_cells_ > 0) bytes += arrays_.size();  // the per-column bytes
    for (size_t c = 0; c < arrays_.size(); ++c) {
        const size_t s = stream_count_ + c;
        adds_[s] = !b.streams[s].empty() ? 1 : (row_nulls_[c] != 0 ? b.rows + 1 : 0);
        bytes += adds_[s];
    }
    return bytes;
}

// Appends the row's values, and with kNulls its NULL flags, to a buffer with room.
// added is what the row adds to the buffer's payload.
template <bool kNulls>
void PartitionedWriter::AppendRow(Buffer& b, const std::vector<const ColumnBuffer*>& columns, uint32_t row, size_t added) {
    for (size_t c = 0; c < arrays_.size(); ++c) {
        const ColumnBuffer& col = *columns[c];
        std::vector<char>& stream = b.streams[first_stream_[c]];
        switch (arrays_[c]) {
            case ValueArray::I64: AppendBytes(stream, &col.i64[row], sizeof(int64_t)); break;
            case ValueArray::I128: AppendBytes(stream, &col.i128[row], sizeof(__int128)); break;
            case ValueArray::F64: AppendBytes(stream, &col.f64[row], sizeof(double)); break;
            case ValueArray::STR: {
                const StringRef s = col.str[row];
                AppendBytes(stream, &s.size, sizeof(uint32_t));
                AppendBytes(b.streams[first_stream_[c] + 1], s.data, s.size);
                break;
            }
        }
    }

    if (kNulls && (row_null_cells_ > 0 || b.null_columns > 0)) {
        for (size_t c = 0; c < arrays_.size(); ++c) {
            std::vector<char>& flags = b.streams[stream_count_ + c];
            if (!flags.empty()) {
                flags.push_back(static_cast<char>(row_nulls_[c]));
            } else if (row_nulls_[c] != 0) {
                flags.assign(b.rows, 0);
                flags.push_back(1);
                ++b.null_columns;
            }
        }
    }
    ++b.rows;
    b.used += added;
}

// Grows streams to fit the current row, doubling where the buffer's 64 KiB allows.
// FULL: the exact room needed won't fit beside the other streams' room.
// With kNulls, the NULL streams join in once the row or the buffer uses them.
template <bool kNulls>
PartitionedWriter::Room PartitionedWriter::MakeRoom(Buffer& b) {
    if constexpr (kNulls) (void)BytesInto(b);
    const bool with_nulls = kNulls && UsesNullStreams(b);
    const size_t live = with_nulls ? b.streams.size() : stream_count_;
    size_t exact = 0;
    bool grows = false;
    for (size_t s = 0; s < live; ++s) {
        const size_t need = b.streams[s].size() + adds_[s];
        exact += std::max(b.streams[s].capacity(), need);
        grows = grows || need > b.streams[s].capacity();
    }
    if (!grows) return Room::OK;
    if (exact > kPartitionBufferBytes) return Room::FULL;

    // Room for doubling comes from what's left under the cap, stream by stream.
    plan_.resize(live);
    size_t spare = kPartitionBufferBytes - exact;
    for (size_t s = 0; s < live; ++s) {
        const size_t cap = b.streams[s].capacity();
        const size_t need = b.streams[s].size() + adds_[s];
        plan_[s] = std::max(cap, need);
        if (need <= cap) continue;
        const size_t want = std::max({need, 2 * cap, kMinStreamBytes});
        const size_t extra = std::min(want - need, spare);
        plan_[s] += extra;
        spare -= extra;
    }
    const size_t total = kPartitionBufferBytes - spare;
    if (total > b.capacity && !Charge(total - b.capacity)) return Room::REFUSED;
    for (size_t s = 0; s < live; ++s) b.streams[s].reserve(plan_[s]);
    b.capacity = std::max(total, b.capacity);
    if constexpr (kNulls) b.null_room = b.null_room || with_nulls;
    return Room::OK;
}

// A row too big for any buffer is a block of its own.
void PartitionedWriter::WriteRowAlone(size_t partition, const std::vector<const ColumnBuffer*>& columns, uint32_t row) {
    TempFile& file = File();
    const uint64_t at = file.WriteBlock(columns, arrays_, row, 1);
    Record(partition, at, 1);
}

// The rest of a call, refused room: oversized rows alone, the others gathered straight from
// the columns into blocks of at most a buffer's payload. Rows already buffered stay buffered.
// With kNulls, a block's payload counts its NULL section, from the NULL columns it holds.
template <bool kNulls>
void PartitionedWriter::WriteRest(size_t partition, const std::vector<const ColumnBuffer*>& columns, const uint32_t* rows, size_t n) {
    size_t first = 0;         // where the block being gathered starts
    size_t kept = 0;          // its rows, oversized ones left out
    size_t bytes = 0;         // their payload; with kNulls, their value bytes
    size_t null_columns = 0;  // with kNulls, its columns holding a NULL, marked in block_nulls_
    if constexpr (kNulls) std::fill(block_nulls_.begin(), block_nulls_.end(), 0);
    const auto write_block = [&](size_t end) {
        const TempFile::RowsBlock block = File().WriteRowsUpTo(columns, arrays_, rows + first, end - first, kPartitionBufferBytes);
        assert(block.rows == kept && "the block left out other rows than the writer did");
        Record(partition, block.offset, block.rows);
    };


    const auto start_block = [&](size_t i) {
        write_block(i);
        first = i;
        kept = 0;
        bytes = 0;
        if (kNulls && null_columns > 0) std::fill(block_nulls_.begin(), block_nulls_.end(), 0);
        null_columns = 0;
    };
    // The block's NULL columns with the current row's added.
    [[maybe_unused]] const auto null_columns_with_row = [&] {
        size_t count = null_columns;
        if (row_null_cells_ == 0) return count;
        for (size_t c = 0; c < arrays_.size(); ++c) count += row_nulls_[c] != 0 && block_nulls_[c] == 0 ? 1 : 0;
        return count;
    };

    for (size_t i = 0; i < n; ++i) {
        const size_t row_bytes = SizeRow<kNulls>(columns, rows[i]);
        if (row_bytes > kPartitionBufferBytes) {
            WriteRowAlone(partition, columns, rows[i]);
            continue;
        }
        if constexpr (kNulls) {
            if (bytes + row_values_ + NullSectionBytes(arrays_.size(), null_columns_with_row(), kept + 1) > kPartitionBufferBytes) start_block(i);
            null_columns = null_columns_with_row();
            if (row_null_cells_ > 0) {
                for (size_t c = 0; c < arrays_.size(); ++c) block_nulls_[c] |= row_nulls_[c];
            }
            bytes += row_values_;
        } else {
            if (bytes + row_bytes > kPartitionBufferBytes) start_block(i);
            bytes += row_bytes;
        }
        ++kept;
    }
    if (kept > 0) write_block(n);
}

// Writes the partition's rows as one block; release also frees and uncounts its room.
void PartitionedWriter::FlushPartition(size_t partition, bool release) {
    Buffer& b = buffers_[partition];
    if (b.rows > 0) {
        TempFile& file = File();
        const uint64_t at = file.WriteEncodedBlock(static_cast<uint32_t>(arrays_.size()), b.rows, b.streams, stream_count_);
        Record(partition, at, b.rows);
        for (auto& stream : b.streams) stream.clear();
        b.rows = 0;
        b.used = 0;
        b.null_columns = 0;
    }
    if (release && b.capacity > 0) {
        for (auto& stream : b.streams) std::vector<char>().swap(stream);
        Uncharge(b.capacity);
        b.capacity = 0;
        b.null_room = false;
    }
}

// Notes a block just written for a partition.
void PartitionedWriter::Record(size_t partition, uint64_t at, uint64_t rows) {
    spilled_->blocks[partition].push_back(at);
    spilled_->rows[partition] += rows;
    spilled_->bytes[partition] += spilled_->file.Bytes() - at;
}

// Opens the file on first use. Its write buffer is counted when the budget allows,
// else kept anyway, uncounted, so blocks still go out a whole buffer at a time.
TempFile& PartitionedWriter::File() {
    if (!spilled_) spilled_.emplace(TempFile(dir_, counters_), arrays_);
    if (!file_buffer_charged_) file_buffer_charged_ = Charge(TempFile::kWriteBufferBytes);
    return spilled_->file;
}

// Writes every partition's rows, frees every buffer and the file's write buffer.
void PartitionedWriter::Flush() {
    for (size_t p = 0; p < kSpillPartitions; ++p) FlushPartition(p, true);
    if (!spilled_) return;
    spilled_->file.FinishWriting();
    if (file_buffer_charged_) {
        Uncharge(TempFile::kWriteBufferBytes);
        file_buffer_charged_ = false;
    }
}

// Leaves the writer empty, ready to spill into a new file.
std::optional<SpillFile> PartitionedWriter::TakeFile() {
    Flush();
    std::optional<SpillFile> out = std::move(spilled_);
    spilled_.reset();
    return out;
}

// What Flush leaves: empty buffers, nothing charged.
bool PartitionedWriter::Flushed() const {
    return charged_ == 0 && std::all_of(buffers_.begin(), buffers_.end(), [](const Buffer& b) { return b.rows == 0; });
}

// True if the reservation took the bytes, or there's no reservation.
bool PartitionedWriter::Charge(size_t bytes) {
    if (reservation_ == nullptr) return true;
    if (!reservation_->Grow(bytes)) return false;
    charged_ += bytes;
    return true;
}

// Hands bytes back to the reservation.
void PartitionedWriter::Uncharge(size_t bytes) {
    if (reservation_ == nullptr) return;
    reservation_->Shrink(bytes);
    charged_ -= bytes;
}

}  // namespace shilmandb::parallel
