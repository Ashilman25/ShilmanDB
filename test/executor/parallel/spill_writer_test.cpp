#include <gtest/gtest.h>
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/temp_file.hpp"
#include "storage/columnar/string_arena.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

namespace {

// Runs fn and returns what it threw, or "" if it didn't throw.
template <typename Fn>
std::string ErrorOf(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// Keeps a second descriptor on the next temp file opened, before it's unlinked.
struct SecondDescriptorScope {
    int fd{-1};
    SecondDescriptorScope() {
        TempFile::SetOpenHookForTest([this](const std::string& path) { fd = ::open(path.c_str(), O_RDWR); });
    }
    ~SecondDescriptorScope() {
        TempFile::SetOpenHookForTest(nullptr);
        if (fd >= 0) ::close(fd);
    }
    SecondDescriptorScope(const SecondDescriptorScope&) = delete;
    SecondDescriptorScope& operator=(const SecondDescriptorScope&) = delete;

    // Flips every bit of the byte at offset; false if it couldn't.
    [[nodiscard]] bool FlipByte(uint64_t offset) const {
        unsigned char b = 0;
        if (::pread(fd, &b, 1, static_cast<off_t>(offset)) != 1) return false;
        b = static_cast<unsigned char>(~b);
        return ::pwrite(fd, &b, 1, static_cast<off_t>(offset)) == 1;
    }
};

// A budget with nothing left for the writer: another reservation holds the one worker's floor.
struct NoRoom {
    MemoryBudget budget{kWorkerMinimumBytes, 1};
    MemoryReservation hog{&budget, 0};
    MemoryReservation room{&budget, 0};
    NoRoom() { EXPECT_TRUE(hog.Grow(kWorkerMinimumBytes)); }
};

using Row = std::pair<int64_t, std::string>;
using PartitionRows = std::array<std::vector<Row>, kSpillPartitions>;

const std::vector<ValueArray> kArrays = {ValueArray::I64, ValueArray::STR};

// Rows of an integer and a string column, each with the partition it goes to.
struct RowSet {
    ColumnBuffer ids, texts;
    StringArena arena;
    std::vector<uint8_t> parts;
    std::vector<Row> rows;

    void Add(int64_t id, const std::string& text, size_t part) {
        ids.i64.push_back(id);
        texts.str.push_back(arena.Copy(text));
        parts.push_back(static_cast<uint8_t>(part));
        rows.emplace_back(id, text);
    }
    [[nodiscard]] std::vector<const ColumnBuffer*> Columns() const { return {&ids, &texts}; }
    [[nodiscard]] size_t Size() const { return rows.size(); }

    // Every row's index, in order, for Add calls.
    [[nodiscard]] std::vector<uint32_t> Indexes() const {
        std::vector<uint32_t> out(rows.size());
        for (uint32_t i = 0; i < out.size(); ++i) out[i] = i;
        return out;
    }
};

// A text of len bytes that differs by id, so rows can't be mixed up.
std::string TextOf(int64_t id, size_t len) {
    std::string s = std::to_string(id) + ":";
    while (s.size() < len) s += static_cast<char>('a' + (s.size() + static_cast<size_t>(id)) % 26);
    s.resize(len);
    return s;
}

// The rows of the block recorded at `at`, in block order.
std::vector<Row> RowsOfBlock(const SpillFile& file, uint64_t at) {
    StringArena arena;
    std::vector<ColumnBuffer> out;
    file.ReadBlockAt(at, out, arena);
    std::vector<Row> rows;
    for (size_t r = 0; r < out[0].i64.size(); ++r) rows.emplace_back(out[0].i64[r], std::string(View(out[1].str[r])));
    return rows;
}

// Each partition's rows as the file gives them back, sorted.
PartitionRows ReadBack(const SpillFile& file) {
    PartitionRows got;
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        StringArena arena;
        std::vector<ColumnBuffer> out;
        file.ReadPartition(p, out, arena);
        for (size_t r = 0; r < out[0].i64.size(); ++r) got[p].emplace_back(out[0].i64[r], std::string(View(out[1].str[r])));
        EXPECT_EQ(file.rows[p], got[p].size()) << p;
        std::sort(got[p].begin(), got[p].end());
    }
    return got;
}

// Each partition's rows from the batches written, sorted.
PartitionRows Expected(const std::vector<const RowSet*>& batches) {
    PartitionRows want;
    for (const RowSet* b : batches) {
        for (size_t i = 0; i < b->Size(); ++i) want[b->parts[i]].push_back(b->rows[i]);
    }
    for (auto& rows : want) std::sort(rows.begin(), rows.end());
    return want;
}

// How many blocks the file recorded across every partition.
size_t TotalBlocks(const SpillFile& file) {
    size_t n = 0;
    for (const auto& blocks : file.blocks) n += blocks.size();
    return n;
}

// A row's payload in a block: its integer, then its string's length and bytes.
size_t PayloadOf(const Row& row) {
    return sizeof(int64_t) + sizeof(uint32_t) + row.second.size();
}

// The payloads of one partition's rows in a set, in the order they were added.
std::vector<size_t> PayloadsIn(const RowSet& set, size_t part) {
    std::vector<size_t> out;
    for (size_t i = 0; i < set.Size(); ++i) {
        if (set.parts[i] == part) out.push_back(PayloadOf(set.rows[i]));
    }
    return out;
}

// The blocks a refused writer cuts these rows into, taken in order, each holding
// what fits in a partition buffer's payload. None of the rows may be oversized.
size_t CappedBlocks(const std::vector<size_t>& payloads) {
    size_t blocks = 0;
    size_t used = 0;
    for (const size_t bytes : payloads) {
        EXPECT_LE(bytes, PartitionedWriter::kPartitionBufferBytes);
        if (blocks == 0 || used + bytes > PartitionedWriter::kPartitionBufferBytes) {
            ++blocks;
            used = 0;
        }
        used += bytes;
    }
    return blocks;
}

// Checks every block holds at most a partition buffer's payload, or one oversized row alone.
void ExpectBlocksCapped(const SpillFile& file) {
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        for (const uint64_t at : file.blocks[p]) {
            const std::vector<Row> rows = RowsOfBlock(file, at);
            size_t payload = 0;
            for (const Row& row : rows) payload += PayloadOf(row);
            if (rows.size() > 1) EXPECT_LE(payload, PartitionedWriter::kPartitionBufferBytes) << "partition " << p;
        }
    }
}

}  // namespace

class ParallelSpillWriterTest : public ::testing::Test {
protected:
    std::string dir_;
    SpillCounters counters_;

    void SetUp() override {
        dir_ = (std::filesystem::temp_directory_path() / ("shilmandb_spill_writer_test_" + std::to_string(::getpid()))).string();
        std::filesystem::remove_all(dir_);
    }

    void TearDown() override { std::filesystem::remove_all(dir_); }
};

TEST_F(ParallelSpillWriterTest, RefusedWriterWritesOneBlockPerPartitionPerCall) {
    NoRoom no_room;
    RowSet batch;
    const size_t parts[] = {3, 17, 40};
    for (int64_t i = 0; i < 1000; ++i) batch.Add(i * 7 - 300, TextOf(i, static_cast<size_t>(i % 40)), parts[i % 3]);

    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size());
        EXPECT_EQ(no_room.room.Bytes(), 0u);
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    for (const size_t p : parts) {
        ASSERT_EQ(CappedBlocks(PayloadsIn(batch, p)), 1u) << "each partition's rows fit one buffer";
        EXPECT_EQ(file->blocks[p].size(), 1u) << p;
    }
    EXPECT_EQ(TotalBlocks(*file), 3u);
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
    EXPECT_EQ(counters_.bytes_written.load(), file->file.Bytes());
    EXPECT_EQ(no_room.room.Bytes(), 0u);
}

TEST_F(ParallelSpillWriterTest, RefusedWriterStillBuffersItsFile) {
    NoRoom no_room;
    SecondDescriptorScope second;
    std::vector<RowSet> batches(300);
    std::optional<SpillFile> file;
    const uint64_t before = TempFile::WriteCallsForTest();
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        for (size_t call = 0; call < batches.size(); ++call) {
            for (size_t j = 0; j < 5; ++j) {
                const auto id = static_cast<int64_t>(call * 5 + j);
                batches[call].Add(id, TextOf(id, 1 + static_cast<size_t>(id) % 60), static_cast<size_t>(id) % kSpillPartitions);
            }
            writer.AddByPartition(batches[call].Columns(), batches[call].parts.data(), 5);
        }
        EXPECT_EQ(no_room.room.Bytes(), 0u) << "the kept file buffer is not counted";
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    const uint64_t writes = TempFile::WriteCallsForTest() - before;
    RecordProperty("writes", std::to_string(writes));
    RecordProperty("file_bytes", std::to_string(file->file.Bytes()));
    // About one write per 64 KiB of blocks, not several per row.
    EXPECT_LE(writes, file->file.Bytes() / TempFile::kWriteBufferBytes + 2) << file->file.Bytes() << " bytes";
    EXPECT_EQ(no_room.room.Bytes(), 0u);

    // One block per partition per call: every row here is alone in its partition.
    EXPECT_EQ(TotalBlocks(*file), 1500u);
    std::vector<const RowSet*> all;
    for (const RowSet& b : batches) all.push_back(&b);
    EXPECT_EQ(ReadBack(*file), Expected(all));

    // A flipped payload byte is refused.
    ASSERT_GE(second.fd, 0);
    const uint64_t at = file->blocks[7].front();
    ASSERT_TRUE(second.FlipByte(at + sizeof(TempBlockHeader) + 2));
    EXPECT_EQ(ErrorOf([&] { (void)RowsOfBlock(*file, at); }), "damaged temp file: checksum mismatch");
}

TEST_F(ParallelSpillWriterTest, BufferedBlocksFillWholeWrites) {
    // A writer with room. Rows of 20 bytes make blocks of about 40 KB,
    // as the real writers' are: two never fit one write buffer.
    SecondDescriptorScope second;
    std::vector<RowSet> batches(256);
    std::optional<SpillFile> file;
    const uint64_t before = TempFile::WriteCallsForTest();
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, nullptr);
        for (size_t call = 0; call < batches.size(); ++call) {
            for (size_t j = 0; j < 2048; ++j) {
                const auto id = static_cast<int64_t>(call * 2048 + j);
                batches[call].Add(id, TextOf(id, 8), static_cast<size_t>(id) % kSpillPartitions);
            }
            writer.AddByPartition(batches[call].Columns(), batches[call].parts.data(), batches[call].Size());
        }
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    const uint64_t writes = TempFile::WriteCallsForTest() - before;
    const uint64_t bytes = file->file.Bytes();
    RecordProperty("writes", std::to_string(writes));
    RecordProperty("file_bytes", std::to_string(bytes));
    RecordProperty("blocks", std::to_string(TotalBlocks(*file)));
    // Many blocks, on average over half a write buffer and under three quarters.
    ASSERT_GT(TotalBlocks(*file), 3 * kSpillPartitions);
    ASSERT_GT(bytes / TotalBlocks(*file), TempFile::kWriteBufferBytes / 2);
    ASSERT_LT(bytes / TotalBlocks(*file), TempFile::kWriteBufferBytes * 3 / 4);
    // Blocks share writes, so about one write per 64 KiB, not one per block.
    EXPECT_LE(writes, bytes / TempFile::kWriteBufferBytes + 2) << bytes << " bytes in " << TotalBlocks(*file) << " blocks";
    EXPECT_EQ(counters_.bytes_written.load(), bytes);

    std::vector<const RowSet*> all;
    for (const RowSet& b : batches) all.push_back(&b);
    EXPECT_EQ(ReadBack(*file), Expected(all));

    // Find a block whose header and payload sit across a 64 KiB boundary.
    // With whole writes, each such boundary is where one write ends.
    std::vector<uint64_t> starts;
    for (const auto& blocks : file->blocks) starts.insert(starts.end(), blocks.begin(), blocks.end());
    std::sort(starts.begin(), starts.end());
    uint64_t at = 0;
    uint64_t boundary = 0;
    for (size_t i = 0; i < starts.size() && boundary == 0; ++i) {
        const uint64_t end = i + 1 < starts.size() ? starts[i + 1] : bytes;
        const uint64_t next = (starts[i] / TempFile::kWriteBufferBytes + 1) * TempFile::kWriteBufferBytes;
        if (next >= starts[i] + sizeof(TempBlockHeader) && next < end) {
            at = starts[i];
            boundary = next;
        }
    }
    ASSERT_GT(boundary, 0u) << "no block spans a write boundary";

    // A flipped payload byte past the boundary is refused.
    ASSERT_GE(second.fd, 0);
    ASSERT_TRUE(second.FlipByte(boundary));
    EXPECT_EQ(ErrorOf([&] { (void)RowsOfBlock(*file, at); }), "damaged temp file: checksum mismatch");
}

TEST_F(ParallelSpillWriterTest, OversizedRowAmongSmallOnesIsAlone) {
    NoRoom no_room;
    RowSet batch;
    const std::string big = TextOf(20, PartitionedWriter::kPartitionBufferBytes + 1000);
    for (int64_t i = 0; i < 41; ++i) batch.Add(i, i == 20 ? big : TextOf(i, 30), 9);

    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        const std::vector<uint32_t> rows = batch.Indexes();
        writer.Add(9, batch.Columns(), rows.data(), rows.size());
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    ASSERT_EQ(file->blocks[9].size(), 2u);
    EXPECT_EQ(TotalBlocks(*file), 2u);
    // The big row is a block alone; the other 40 are one block.
    std::vector<size_t> sizes;
    for (const uint64_t at : file->blocks[9]) {
        const std::vector<Row> rows = RowsOfBlock(*file, at);
        sizes.push_back(rows.size());
        if (rows.size() == 1) EXPECT_EQ(rows[0], Row(20, big));
    }
    std::sort(sizes.begin(), sizes.end());
    EXPECT_EQ(sizes, (std::vector<size_t>{1, 40}));
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
}

TEST_F(ParallelSpillWriterTest, EmptyCallWritesNothing) {
    NoRoom no_room;
    RowSet empty;
    RowSet batch;
    for (int64_t i = 0; i < 10; ++i) batch.Add(i, TextOf(i, 12), 5);
    const uint64_t before = TempFile::WriteCallsForTest();
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.Add(5, empty.Columns(), nullptr, 0);
        writer.AddByPartition(empty.Columns(), nullptr, 0);
        EXPECT_FALSE(writer.TakeFile().has_value());
    }
    EXPECT_EQ(TempFile::WriteCallsForTest(), before);
    EXPECT_EQ(counters_.files.load(), 0u);

    // Empty calls between real ones add no blocks.
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size());
        writer.Add(5, empty.Columns(), nullptr, 0);
        writer.AddByPartition(empty.Columns(), nullptr, 0);
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    EXPECT_EQ(file->blocks[5].size(), 1u);
    EXPECT_EQ(TotalBlocks(*file), 1u);
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
    EXPECT_EQ(no_room.room.Bytes(), 0u);
}

TEST_F(ParallelSpillWriterTest, EveryRowInOnePartition) {
    NoRoom no_room;
    RowSet batch;
    for (int64_t i = 0; i < 2048; ++i) batch.Add(-i, TextOf(i, static_cast<size_t>(i % 70)), 0);
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size());
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    // The rest is more than one buffer's payload, so it's cut into capped blocks.
    const size_t blocks = CappedBlocks(PayloadsIn(batch, 0));
    EXPECT_GT(blocks, 1u);
    EXPECT_EQ(file->blocks[0].size(), blocks);
    EXPECT_EQ(TotalBlocks(*file), blocks);
    EXPECT_EQ(file->rows[0], 2048u);
    ExpectBlocksCapped(*file);
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
}

TEST_F(ParallelSpillWriterTest, RowsInAll64Partitions) {
    NoRoom no_room;
    RowSet batch;
    for (int64_t i = 0; i < 64 * 10; ++i) batch.Add(i * 1'000'003, TextOf(i, 8), static_cast<size_t>(i) % kSpillPartitions);
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size());
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        EXPECT_EQ(file->blocks[p].size(), 1u) << p;
        EXPECT_EQ(file->rows[p], 10u) << p;
    }
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
}

TEST_F(ParallelSpillWriterTest, StringsOfEverySize) {
    NoRoom no_room;
    const std::vector<std::string> texts = {"", "caf\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\x98\x80", std::string(8000, 'x'), "", std::string(8000, 'y')};
    RowSet first, second;
    for (int64_t i = 0; i < 60; ++i) {
        std::string s = texts[static_cast<size_t>(i) % texts.size()];
        if (s.size() == 8000) s[static_cast<size_t>(i)] = 'q';  // each long text differs
        first.Add(i, s, i % 2 == 0 ? 21 : 50);
        second.Add(100 + i, s, i % 3 == 0 ? 21 : 50);
    }
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.AddByPartition(first.Columns(), first.parts.data(), first.Size());
        writer.AddByPartition(second.Columns(), second.parts.data(), second.Size());
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    // Each call cuts each partition's rows into blocks of at most a buffer's payload.
    size_t total = 0;
    for (const size_t p : {size_t{21}, size_t{50}}) {
        const size_t blocks = CappedBlocks(PayloadsIn(first, p)) + CappedBlocks(PayloadsIn(second, p));
        EXPECT_EQ(file->blocks[p].size(), blocks) << p;
        total += blocks;
    }
    EXPECT_GT(total, 4u) << "the long texts pass a buffer, so some call needs more than one block";
    EXPECT_EQ(TotalBlocks(*file), total);
    ExpectBlocksCapped(*file);
    EXPECT_EQ(ReadBack(*file), Expected({&first, &second}));
}

TEST_F(ParallelSpillWriterTest, RestOverManyBuffersIsSeveralBlocks) {
    NoRoom no_room;
    RowSet batch;
    for (int64_t i = 0; i < 2000; ++i) batch.Add(i, TextOf(i, 100), 4);
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        const std::vector<uint32_t> rows = batch.Indexes();
        writer.Add(4, batch.Columns(), rows.data(), rows.size());
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    // Every row has the same payload, so each block but the last holds what fits.
    const size_t per_block = PartitionedWriter::kPartitionBufferBytes / PayloadOf(batch.rows[0]);
    const size_t blocks = (batch.Size() + per_block - 1) / per_block;
    ASSERT_GT(blocks, 1u);
    ASSERT_EQ(file->blocks[4].size(), blocks);
    EXPECT_EQ(TotalBlocks(*file), blocks);
    for (size_t b = 0; b < blocks; ++b) {
        const size_t want = b + 1 < blocks ? per_block : batch.Size() - per_block * (blocks - 1);
        EXPECT_EQ(RowsOfBlock(*file, file->blocks[4][b]).size(), want) << "block " << b;
    }
    ExpectBlocksCapped(*file);
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
}

TEST_F(ParallelSpillWriterTest, RoomRunsOutPartWayThroughACall) {
    // One reservation holds all but 2 KiB of the floor.
    // The writer counts its buffers there.
    MemoryBudget budget(kWorkerMinimumBytes, 1);
    MemoryReservation reservation(&budget, 0);
    const size_t held = kWorkerMinimumBytes - 2048;
    ASSERT_TRUE(reservation.Grow(held));
    RowSet batch;
    for (int64_t i = 0; i < 200; ++i) batch.Add(i, TextOf(i, 20), 12);

    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &reservation);
        const std::vector<uint32_t> rows = batch.Indexes();
        writer.Add(12, batch.Columns(), rows.data(), rows.size());
        EXPECT_GT(reservation.Bytes(), held) << "the rows that fit stay buffered, counted";
        EXPECT_LE(reservation.Bytes(), kWorkerMinimumBytes);
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    EXPECT_EQ(reservation.Bytes(), held);
    // The refused rest went out first as one block;
    // the buffered rows followed at the flush.
    ASSERT_EQ(file->blocks[12].size(), 2u);
    std::vector<Row> rest = RowsOfBlock(*file, file->blocks[12][0]);
    std::vector<Row> buffered = RowsOfBlock(*file, file->blocks[12][1]);
    const size_t fit = buffered.size();
    ASSERT_GT(fit, 0u);
    ASSERT_LT(fit, batch.Size());
    EXPECT_EQ(rest.size(), batch.Size() - fit);
    std::vector<Row> want_buffered(batch.rows.begin(), batch.rows.begin() + static_cast<std::ptrdiff_t>(fit));
    std::vector<Row> want_rest(batch.rows.begin() + static_cast<std::ptrdiff_t>(fit), batch.rows.end());
    std::sort(buffered.begin(), buffered.end());
    std::sort(rest.begin(), rest.end());
    EXPECT_EQ(buffered, want_buffered);
    EXPECT_EQ(rest, want_rest);
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
}

TEST_F(ParallelSpillWriterTest, BufferLeftFullByEarlierCallsIsReused) {
    // With a little room, single-row calls still fill buffers instead of writing a block each.
    MemoryBudget budget(kWorkerMinimumBytes, 1);
    MemoryReservation reservation(&budget, 0);
    const size_t held = kWorkerMinimumBytes - 2048;
    ASSERT_TRUE(reservation.Grow(held));
    std::vector<RowSet> batches(1000);
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &reservation);
        for (size_t i = 0; i < batches.size(); ++i) {
            const auto id = static_cast<int64_t>(i);
            batches[i].Add(id, TextOf(id, 20), 33);
            const uint32_t row = 0;
            writer.Add(33, batches[i].Columns(), &row, 1);
        }
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    EXPECT_EQ(reservation.Bytes(), held);
    EXPECT_LT(file->blocks[33].size(), batches.size() / 10);
    std::vector<const RowSet*> all;
    for (const RowSet& b : batches) all.push_back(&b);
    EXPECT_EQ(ReadBack(*file), Expected(all));
}

TEST_F(ParallelSpillWriterTest, OversizedRowsInsideALongRest) {
    // With no room, 3,000 rows go out in capped blocks; three oversized rows sit alone.
    NoRoom no_room;
    RowSet batch;
    for (int64_t i = 0; i < 3000; ++i) {
        const bool big = i == 700 || i == 701 || i == 2500;
        batch.Add(i, big ? TextOf(i, PartitionedWriter::kPartitionBufferBytes + 10) : TextOf(i, i % 90), 6);
    }
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        const std::vector<uint32_t> rows = batch.Indexes();
        writer.Add(6, batch.Columns(), rows.data(), rows.size());
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    ExpectBlocksCapped(*file);
    EXPECT_EQ(file->rows[6], 3000u);
    EXPECT_EQ(ReadBack(*file), Expected({&batch}));
    size_t alone = 0;
    for (const uint64_t at : file->blocks[6]) alone += RowsOfBlock(*file, at).size() == 1 ? 1 : 0;
    EXPECT_EQ(alone, 3u);
}

TEST_F(ParallelSpillWriterTest, RoomRunsOutPartWayWithARestOverABuffer) {
    // Like RoomRunsOutPartWayThroughACall, with 2,000 rows: the rest needs several blocks.
    MemoryBudget budget(kWorkerMinimumBytes, 1);
    MemoryReservation reservation(&budget, 0);
    const size_t held = kWorkerMinimumBytes - 2048;
    ASSERT_TRUE(reservation.Grow(held));
    RowSet batch;
    for (int64_t i = 0; i < 2000; ++i) batch.Add(i, TextOf(i, 60 + i % 50), 12);
    std::optional<SpillFile> file;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &reservation);
        const std::vector<uint32_t> rows = batch.Indexes();
        writer.Add(12, batch.Columns(), rows.data(), rows.size());
        writer.Add(12, batch.Columns(), rows.data(), 5);
        file = writer.TakeFile();
    }
    ASSERT_TRUE(file);
    EXPECT_EQ(reservation.Bytes(), held);
    ExpectBlocksCapped(*file);
    std::vector<const RowSet*> all{&batch};
    RowSet first5;
    for (int64_t i = 0; i < 5; ++i) first5.Add(i, batch.rows[i].second, 12);
    all.push_back(&first5);
    EXPECT_EQ(ReadBack(*file), Expected(all));
    EXPECT_GT(file->blocks[12].size(), 2u);
}

TEST_F(ParallelSpillWriterTest, FailedWriteMidRestLeavesNothing) {
    // The second call's rest flushes the file buffer, and that write fails.
    NoRoom no_room;
    RowSet batch;
    for (int64_t i = 0; i < 2048; ++i) batch.Add(i, TextOf(i, 200), static_cast<size_t>(i % 3));
    const std::string error = "out of temp space in " + dir_ + " while spilling: " + std::strerror(ENOSPC);
    std::string got;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &no_room.room);
        writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size());
        TempFile::FailWritesForTest(ENOSPC);
        got = ErrorOf([&] { writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size()); });
        TempFile::FailWritesForTest(0);
    }
    EXPECT_EQ(got, error);
    EXPECT_EQ(no_room.room.Bytes(), 0u);
    EXPECT_EQ(no_room.budget.HeldBytes(), kWorkerMinimumBytes);
    EXPECT_TRUE(!std::filesystem::exists(dir_) || std::filesystem::is_empty(dir_));
}

TEST_F(ParallelSpillWriterTest, FailedFlushWithSomeRoomGivesTheRoomBack) {
    // Buffers counted in the reservation, then the flush in TakeFile fails.
    MemoryBudget budget(kWorkerMinimumBytes, 1);
    MemoryReservation reservation(&budget, 0);
    const size_t held = kWorkerMinimumBytes - 300 * 1024;
    ASSERT_TRUE(reservation.Grow(held));
    RowSet batch;
    for (int64_t i = 0; i < 2048; ++i) batch.Add(i, TextOf(i, 100), static_cast<size_t>(i % 7));
    std::string got;
    {
        PartitionedWriter writer(kArrays, dir_, &counters_, &reservation);
        writer.AddByPartition(batch.Columns(), batch.parts.data(), batch.Size());
        EXPECT_GT(reservation.Bytes(), held);
        TempFile::FailWritesForTest(ENOSPC);
        got = ErrorOf([&] { (void)writer.TakeFile(); });
        TempFile::FailWritesForTest(0);
    }
    EXPECT_NE(got, "");
    EXPECT_EQ(reservation.Bytes(), held);
}

}  // namespace shilmandb::parallel
