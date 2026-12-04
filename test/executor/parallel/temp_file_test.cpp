#include <gtest/gtest.h>
#include "common/exception.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/temp_file.hpp"
#include "storage/columnar/crc32c.hpp"
#include "storage/columnar/string_arena.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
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

// A double's bits, so NaN payloads and -0.0 compare exactly.
uint64_t BitsOf(double d) {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

// A double with exactly these bits.
double FromBits(uint64_t bits) {
    double d = 0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

// Turns write failures on for one scope, so a failed assertion can't leak them.
struct FailWritesScope {
    explicit FailWritesScope(int error_number) { TempFile::FailWritesForTest(error_number); }
    ~FailWritesScope() { TempFile::FailWritesForTest(0); }
};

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
    // Flips every bit of the byte at offset; false if it couldn't.
    [[nodiscard]] bool FlipByte(uint64_t offset) const {
        unsigned char b = 0;
        if (::pread(fd, &b, 1, static_cast<off_t>(offset)) != 1) return false;
        b = static_cast<unsigned char>(~b);
        return ::pwrite(fd, &b, 1, static_cast<off_t>(offset)) == 1;
    }
    // The file's first n bytes, as they are on disk.
    [[nodiscard]] std::vector<char> Contents(uint64_t n) const {
        std::vector<char> bytes(n);
        EXPECT_EQ(::pread(fd, bytes.data(), n, 0), static_cast<ssize_t>(n));
        return bytes;
    }
};

// One row of the mixed test table, owned.
using Row = std::tuple<int64_t, std::string, uint64_t>;  // id, text, double bits

const std::vector<ValueArray> kRowArrays = {ValueArray::I64, ValueArray::STR, ValueArray::F64};

}  // namespace

class ParallelTempFileTest : public ::testing::Test {
protected:
    std::string dir_;

    void SetUp() override {
        dir_ = (std::filesystem::temp_directory_path() / ("shilmandb_temp_file_test_" + std::to_string(::getpid()))).string();
        std::filesystem::remove_all(dir_);
    }

    void TearDown() override { std::filesystem::remove_all(dir_); }

    // How many entries the directory holds right now.
    size_t EntriesIn(const std::string& dir) const {
        size_t n = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            (void)entry;
            ++n;
        }
        return n;
    }

    // Writes one small block of one I64 column.
    static uint64_t WriteSome(TempFile& f) {
        ColumnBuffer col;
        col.i64 = {1, 2, 3, 4};
        const uint64_t at = f.WriteBlock({&col}, {ValueArray::I64}, 0, col.i64.size());
        f.FinishWriting();
        return at;
    }

    // Reads every block from offset 0 into one set of buffers; returns the block count.
    static size_t ReadAll(const TempFile& f, std::vector<ColumnBuffer>& out, const std::vector<ValueArray>& arrays, StringArena& arena) {
        uint64_t offset = 0;
        size_t blocks = 0;
        while (f.ReadBlock(&offset, out, arrays, arena)) ++blocks;
        EXPECT_EQ(offset, f.Bytes());
        return blocks;
    }
};

TEST_F(ParallelTempFileTest, RoundTripsEveryKind) {
    const std::vector<ValueArray> arrays = {ValueArray::I64, ValueArray::I128, ValueArray::F64, ValueArray::STR};
    const __int128 big = static_cast<__int128>(std::numeric_limits<int64_t>::max()) * 1000 + 7;
    const uint64_t nan_bits = 0x7ff8000000001234ULL;

    std::vector<int64_t> want_i64;
    std::vector<__int128> want_i128;
    std::vector<uint64_t> want_f64;
    std::vector<std::string> want_str;
    std::vector<uint64_t> offsets;

    SpillCounters counters;
    TempFile f(dir_, &counters);
    {
        // The source buffers and their arena die before the read.
        StringArena arena;
        ColumnBuffer c0, c1, c2, c3;
        const std::vector<std::string> texts = {
            "", "caf\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\x98\x80", std::string(8000, 'x'), std::string(3 << 20, 'y'), "plain", "z"};
        const std::vector<double> doubles = {FromBits(nan_bits), -0.0, 0.0, 1.5, -2.25e300, std::numeric_limits<double>::infinity()};
        for (int i = 0; i < 12; ++i) {
            const int64_t v64 = i % 2 == 0 ? std::numeric_limits<int64_t>::min() + i : int64_t{i} * 1'000'000'007;
            const __int128 v128 = i % 3 == 0 ? -big - i : big + i;
            const double d = doubles[static_cast<size_t>(i) % doubles.size()];
            std::string s = texts[static_cast<size_t>(i) % texts.size()];
            if (!s.empty()) s[0] = static_cast<char>('a' + i);
            c0.i64.push_back(v64);
            c1.i128.push_back(v128);
            c2.f64.push_back(d);
            c3.str.push_back(arena.Copy(s));
            want_i64.push_back(v64);
            want_i128.push_back(v128);
            want_f64.push_back(BitsOf(d));
            want_str.push_back(s);
        }
        const std::vector<const ColumnBuffer*> cols = {&c0, &c1, &c2, &c3};
        offsets.push_back(f.WriteBlock(cols, arrays, 0, 4));
        offsets.push_back(f.WriteBlock(cols, arrays, 4, 5));
        offsets.push_back(f.WriteBlock(cols, arrays, 9, 3));
        f.FinishWriting();
    }
    EXPECT_EQ(offsets[0], 0u);
    EXPECT_LT(offsets[0], offsets[1]);
    EXPECT_LT(offsets[1], offsets[2]);
    EXPECT_LT(offsets[2], f.Bytes());
    EXPECT_EQ(counters.files.load(), 1u);
    EXPECT_EQ(counters.bytes_written.load(), f.Bytes());
    EXPECT_GT(f.Bytes(), uint64_t{3} << 20);

    StringArena arena;
    std::vector<ColumnBuffer> out;
    ASSERT_EQ(ReadAll(f, out, arrays, arena), 3u);
    ASSERT_EQ(out.size(), 4u);
    EXPECT_EQ(out[0].i64, want_i64);
    EXPECT_TRUE(out[1].i128 == want_i128);
    ASSERT_EQ(out[2].f64.size(), want_f64.size());
    for (size_t i = 0; i < want_f64.size(); ++i) EXPECT_EQ(BitsOf(out[2].f64[i]), want_f64[i]) << i;
    ASSERT_EQ(out[3].str.size(), want_str.size());
    for (size_t i = 0; i < want_str.size(); ++i) EXPECT_TRUE(View(out[3].str[i]) == want_str[i]) << i;
    EXPECT_EQ(counters.bytes_read.load(), f.Bytes());
    EXPECT_GT(counters.nanos.load(), 0);

    // A block read from its own offset gives just its rows.
    std::vector<ColumnBuffer> second;
    uint64_t at = offsets[1];
    ASSERT_TRUE(f.ReadBlock(&at, second, arrays, arena));
    EXPECT_EQ(at, offsets[2]);
    ASSERT_EQ(second[0].i64.size(), 5u);
    EXPECT_EQ(second[0].i64[0], want_i64[4]);
}

TEST_F(ParallelTempFileTest, WriteRowsMatchesWriteBlock) {
    const std::vector<ValueArray> arrays = {ValueArray::I64, ValueArray::I128, ValueArray::F64, ValueArray::STR};
    std::mt19937_64 rng(5);
    StringArena arena;
    ColumnBuffer c0, c1, c2, c3;
    for (int i = 0; i < 1500; ++i) {
        c0.i64.push_back(static_cast<int64_t>(rng()));
        c1.i128.push_back(static_cast<__int128>(static_cast<int64_t>(rng())) * 1'000'000'007);
        c2.f64.push_back(i % 50 == 0 ? FromBits(0x7ff8000000004321ULL) : static_cast<double>(static_cast<int64_t>(rng())) / 7);
        const size_t len = i % 300 == 0 ? 8000 : rng() % 40;
        std::string s(len, static_cast<char>('a' + i % 26));
        if (i % 7 == 0) s += "caf\xc3\xa9";
        c3.str.push_back(arena.Copy(s));
    }
    // Rows out of order, some twice, more than one gather chunk's worth.
    std::vector<uint32_t> rows;
    for (int i = 0; i < 3000; ++i) rows.push_back(static_cast<uint32_t>(rng() % 1500));
    // The same rows copied in order, for WriteBlock.
    ColumnBuffer g0, g1, g2, g3;
    for (const uint32_t r : rows) {
        g0.i64.push_back(c0.i64[r]);
        g1.i128.push_back(c1.i128[r]);
        g2.f64.push_back(c2.f64[r]);
        g3.str.push_back(c3.str[r]);
    }

    std::vector<char> by_rows, by_block;
    {
        SecondDescriptorScope second;
        TempFile f(dir_, nullptr);
        ASSERT_GE(second.fd, 0);
        EXPECT_EQ(f.WriteRows({&c0, &c1, &c2, &c3}, arrays, rows.data(), rows.size()), 0u);
        (void)f.WriteRows({&c0, &c1, &c2, &c3}, arrays, rows.data(), 0);
        (void)f.WriteRows({&c0, &c1, &c2, &c3}, arrays, rows.data() + 10, 3);
        f.FinishWriting();
        by_rows = second.Contents(f.Bytes());
    }
    {
        SecondDescriptorScope second;
        TempFile f(dir_, nullptr);
        ASSERT_GE(second.fd, 0);
        (void)f.WriteBlock({&g0, &g1, &g2, &g3}, arrays, 0, rows.size());
        (void)f.WriteBlock({&g0, &g1, &g2, &g3}, arrays, 0, 0);
        (void)f.WriteBlock({&g0, &g1, &g2, &g3}, arrays, 10, 3);
        f.FinishWriting();
        by_block = second.Contents(f.Bytes());
    }
    EXPECT_GT(by_rows.size(), sizeof(TempBlockHeader) * 3);
    EXPECT_TRUE(by_rows == by_block) << by_rows.size() << " bytes against " << by_block.size();
}

TEST_F(ParallelTempFileTest, SmallBlocksGoOutInWholeBuffers) {
    ColumnBuffer col;
    for (int i = 0; i < 64; ++i) col.i64.push_back(i * 3);
    std::mt19937_64 rng(3);
    const uint64_t before = TempFile::WriteCallsForTest();
    TempFile f(dir_, nullptr);
    size_t rows = 0;
    for (int b = 0; b < 5000; ++b) {
        const size_t n = 1 + rng() % 64;
        (void)f.WriteBlock({&col}, {ValueArray::I64}, 0, n);
        rows += n;
    }
    f.FinishWriting();
    // A block that fits the buffer never goes out in pieces,
    // so no checksum is written alone.
    const uint64_t writes = TempFile::WriteCallsForTest() - before;
    RecordProperty("writes", std::to_string(writes));
    RecordProperty("file_bytes", std::to_string(f.Bytes()));
    EXPECT_LE(writes, f.Bytes() / TempFile::kWriteBufferBytes + 2) << f.Bytes() << " bytes";

    StringArena arena;
    std::vector<ColumnBuffer> out;
    EXPECT_EQ(ReadAll(f, out, {ValueArray::I64}, arena), 5000u);
    EXPECT_EQ(out[0].i64.size(), rows);
}

TEST_F(ParallelTempFileTest, DamagedBlockIsRefused) {
    const std::vector<ValueArray> arrays = {ValueArray::I64, ValueArray::STR};
    StringArena src;
    ColumnBuffer ids, texts;
    for (int i = 0; i < 100; ++i) {
        ids.i64.push_back(i);
        texts.str.push_back(src.Copy("row " + std::to_string(i)));
    }
    // Bytes to flip: the row count, the payload length's top byte, a payload byte.
    struct Case {
        const char* what;
        uint64_t byte;
        const char* error;
    };
    const std::vector<Case> cases = {{"row count", 8, "damaged temp file: checksum mismatch"},
                                     {"payload length", 23, "damaged temp file: block past the end"},
                                     {"payload", 24 + 50, "damaged temp file: checksum mismatch"}};
    for (const auto& [what, byte, want] : cases) {
        SCOPED_TRACE(what);
        SecondDescriptorScope second;
        TempFile f(dir_, nullptr);
        ASSERT_GE(second.fd, 0);
        ASSERT_EQ(f.WriteBlock({&ids, &texts}, arrays, 0, 100), 0u);
        f.FinishWriting();
        ASSERT_TRUE(second.FlipByte(byte));
        StringArena arena;
        std::vector<ColumnBuffer> out;
        uint64_t offset = 0;
        EXPECT_EQ(ErrorOf([&] { (void)f.ReadBlock(&offset, out, arrays, arena); }), want);
        EXPECT_TRUE(out.empty());
    }

    // The wrong column count is refused too.
    TempFile f(dir_, nullptr);
    (void)f.WriteBlock({&ids, &texts}, arrays, 0, 100);
    f.FinishWriting();
    StringArena arena;
    std::vector<ColumnBuffer> out;
    uint64_t offset = 0;
    EXPECT_EQ(ErrorOf([&] { (void)f.ReadBlock(&offset, out, {ValueArray::I64}, arena); }),
              "damaged temp file: block has 2 columns, expected 1");
}

TEST_F(ParallelTempFileTest, FullDiskFailsCleanly) {
    {
        FailWritesScope fail(ENOSPC);
        TempFile f(dir_, nullptr);
        EXPECT_THROW(WriteSome(f), DatabaseException);
        TempFile g(dir_, nullptr);
        EXPECT_EQ(ErrorOf([&] { (void)WriteSome(g); }), "out of temp space in " + dir_ + " while spilling: No space left on device");

        // A big piece skips the write buffer and fails the same way.
        StringArena arena;
        ColumnBuffer big;
        big.str.push_back(arena.Copy(std::string(1 << 20, 'b')));
        TempFile h(dir_, nullptr);
        EXPECT_EQ(ErrorOf([&] { (void)h.WriteBlock({&big}, {ValueArray::STR}, 0, 1); }),
                  "out of temp space in " + dir_ + " while spilling: No space left on device");

        // Through a partitioned writer.
        PartitionedWriter writer({ValueArray::I64}, dir_, nullptr, nullptr);
        ColumnBuffer col;
        col.i64 = {7, 8, 9};
        const std::vector<uint32_t> rows = {0, 1, 2};
        writer.Add(3, {&col}, rows.data(), rows.size());
        EXPECT_EQ(ErrorOf([&] { writer.Flush(); }), "out of temp space in " + dir_ + " while spilling: No space left on device");
        EXPECT_EQ(EntriesIn(dir_), 0u);
    }
    EXPECT_EQ(EntriesIn(dir_), 0u);

    // Writes work again once the scope ends.
    TempFile f(dir_, nullptr);
    EXPECT_NO_THROW(WriteSome(f));

    // A directory that can't be made: its parent is a plain file.
    const std::string file = dir_ + "/plain";
    ASSERT_GE(::close(::open(file.c_str(), O_CREAT | O_WRONLY, 0600)), 0);
    const std::string bad = file + "/spill";
    EXPECT_EQ(ErrorOf([&] { TempFile t(bad, nullptr); }), "out of temp space in " + bad + " while spilling: Not a directory");
}

TEST_F(ParallelTempFileTest, NothingLeftOnDisk) {
    ASSERT_FALSE(std::filesystem::exists(dir_));
    {
        TempFile f(dir_, nullptr);
        ASSERT_TRUE(std::filesystem::is_directory(dir_));
        EXPECT_EQ(EntriesIn(dir_), 0u);
        ColumnBuffer col;
        for (int i = 0; i < 100'000; ++i) col.i64.push_back(i);
        (void)f.WriteBlock({&col}, {ValueArray::I64}, 0, col.i64.size());
        EXPECT_EQ(EntriesIn(dir_), 0u);
        f.FinishWriting();
        EXPECT_EQ(EntriesIn(dir_), 0u);

        PartitionedWriter writer({ValueArray::I64}, dir_, nullptr, nullptr);
        std::vector<uint32_t> rows(col.i64.size());
        for (uint32_t i = 0; i < rows.size(); ++i) rows[i] = i;
        writer.Add(0, {&col}, rows.data(), rows.size());
        writer.Flush();
        EXPECT_EQ(EntriesIn(dir_), 0u);
        std::optional<SpillFile> spilled = writer.TakeFile();
        ASSERT_TRUE(spilled.has_value());
        EXPECT_EQ(EntriesIn(dir_), 0u);
    }
    EXPECT_EQ(EntriesIn(dir_), 0u);
}

TEST_F(ParallelTempFileTest, FailedOpenLeavesNoFile) {
    // Throws from the open hook, after the file is made and before it's unlinked.
    struct ThrowOnOpen {
        ThrowOnOpen() { TempFile::SetOpenHookForTest([](const std::string&) { throw DatabaseException("the open hook failed"); }); }
        ~ThrowOnOpen() { TempFile::SetOpenHookForTest(nullptr); }
        ThrowOnOpen(const ThrowOnOpen&) = delete;
        ThrowOnOpen& operator=(const ThrowOnOpen&) = delete;
    };
    SpillCounters counters;
    {
        const ThrowOnOpen hook;
        EXPECT_EQ(ErrorOf([&] { TempFile f(dir_, &counters); }), "the open hook failed");
        EXPECT_EQ(ErrorOf([&] { TempFile f(dir_, &counters); }), "the open hook failed");
    }
    EXPECT_EQ(EntriesIn(dir_), 0u) << "a failed open leaves its named file behind";
    EXPECT_EQ(counters.files.load(), 0u);

    // Opens work again once the hook is gone.
    TempFile f(dir_, &counters);
    EXPECT_NO_THROW(WriteSome(f));
    EXPECT_EQ(EntriesIn(dir_), 0u);
}

TEST_F(ParallelTempFileTest, WorkersMakeTheDirectoryTogether) {
    std::vector<std::thread> threads;
    std::vector<std::string> errors(8);
    for (size_t t = 0; t < errors.size(); ++t) {
        threads.emplace_back([&, t] { errors[t] = ErrorOf([&] { TempFile f(dir_ + "/shared", nullptr); }); });
    }
    for (auto& th : threads) th.join();
    for (const auto& e : errors) EXPECT_EQ(e, "");
    EXPECT_EQ(EntriesIn(dir_ + "/shared"), 0u);
}

TEST_F(ParallelTempFileTest, PartitionsAreStable) {
    std::mt19937_64 rng(42);
    std::vector<uint64_t> level0(kSpillPartitions), level1(kSpillPartitions), level2(kSpillPartitions);
    std::set<size_t> spread_of_one;  // level-1 partitions of hashes in level-0 partition 5
    size_t same = 0;
    constexpr int kHashes = 200'000;
    for (int i = 0; i < kHashes; ++i) {
        const uint64_t h = rng();
        const size_t p0 = SpillPartitionOf(h, 0);
        const size_t p1 = SpillPartitionOf(h, 1);
        ASSERT_LT(p0, kSpillPartitions);
        ASSERT_LT(p1, kSpillPartitions);
        EXPECT_EQ(SpillPartitionOf(h, 0), p0);
        ++level0[p0];
        ++level1[p1];
        ++level2[SpillPartitionOf(h, 2)];
        if (p0 == 5) spread_of_one.insert(p1);
        if (p0 == p1) ++same;
    }
    EXPECT_EQ(spread_of_one.size(), kSpillPartitions);
    // Levels agree about 1 time in 64, as independent picks would.
    EXPECT_LT(same, static_cast<size_t>(kHashes / 64 * 1.3));
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        EXPECT_GT(level0[p], 0u) << p;
        EXPECT_GT(level1[p], 0u) << p;
        EXPECT_GT(level2[p], 0u) << p;
    }

    // Hashes that share the in-memory tables' top and low bits still spread.
    std::set<size_t> spread_of_shared;
    for (uint64_t mid = 0; mid < 4096; ++mid) {
        const uint64_t h = (uint64_t{0x2a} << 58) | (mid << 20) | 0x5;
        spread_of_shared.insert(SpillPartitionOf(h, 0));
    }
    EXPECT_EQ(spread_of_shared.size(), kSpillPartitions);
}

namespace {

// Random rows: ids, texts of 0-100 bytes with a few past a partition's buffer, doubles.
struct RandomTable {
    ColumnBuffer ids, texts, doubles;
    StringArena arena;
    std::vector<Row> rows;

    RandomTable(size_t n, uint64_t seed, size_t big_every) {
        std::mt19937_64 rng(seed);
        for (size_t i = 0; i < n; ++i) {
            const auto id = static_cast<int64_t>(rng());
            const size_t len = big_every != 0 && i % big_every == 0 ? 100'000 : rng() % 101;
            std::string s(len, static_cast<char>('a' + i % 26));
            if (len > 3) s[1] = static_cast<char>(rng());
            const double d = i % 97 == 0 ? FromBits(0x7ff800000000beefULL) : (i % 89 == 0 ? -0.0 : static_cast<double>(id) / 3);
            ids.i64.push_back(id);
            texts.str.push_back(arena.Copy(s));
            doubles.f64.push_back(d);
            rows.emplace_back(id, s, BitsOf(d));
        }
    }

    [[nodiscard]] std::vector<const ColumnBuffer*> Columns() const { return {&ids, &texts, &doubles}; }

    [[nodiscard]] size_t PartitionOfRow(size_t i) const {
        return SpillPartitionOf(static_cast<uint64_t>(ids.i64[i]) * 0x9e3779b97f4a7c15ULL, 0);
    }
};

// Adds every row to its partition: some one at a time, some grouped by partition.
void AddRows(PartitionedWriter& writer, const RandomTable& table) {
    const auto cols = table.Columns();
    const size_t n = table.rows.size();
    std::vector<std::vector<uint32_t>> grouped(kSpillPartitions);
    for (uint32_t i = 0; i < n; ++i) {
        if (i % 2 == 0) {
            writer.Add(table.PartitionOfRow(i), cols, &i, 1);
        } else {
            grouped[table.PartitionOfRow(i)].push_back(i);
        }
    }
    for (size_t p = 0; p < kSpillPartitions; ++p) writer.Add(p, cols, grouped[p].data(), grouped[p].size());
}

// Checks each partition reads back exactly its rows, as multisets.
void ExpectPartitionsMatch(const SpillFile& spilled, const RandomTable& table) {
    std::vector<std::multiset<Row>> want(kSpillPartitions);
    for (size_t i = 0; i < table.rows.size(); ++i) want[table.PartitionOfRow(i)].insert(table.rows[i]);
    size_t used = 0;
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        StringArena arena;
        std::vector<ColumnBuffer> out;
        spilled.ReadPartition(p, out, arena);
        ASSERT_EQ(out.size(), 3u);
        std::multiset<Row> got;
        for (size_t r = 0; r < out[0].i64.size(); ++r) {
            got.emplace(out[0].i64[r], std::string(View(out[1].str[r])), BitsOf(out[2].f64[r]));
        }
        EXPECT_EQ(spilled.rows[p], want[p].size()) << p;
        EXPECT_TRUE(got == want[p]) << "partition " << p;
        if (!want[p].empty()) ++used;
    }
    EXPECT_EQ(used, kSpillPartitions);
}

}  // namespace

TEST_F(ParallelTempFileTest, PartitionedWriterRoundTrips) {
    const RandomTable table(100'000, 7, 25'000);
    SpillCounters counters;
    MemoryReservation reservation;
    PartitionedWriter writer(kRowArrays, dir_, &counters, &reservation);
    AddRows(writer, table);
    EXPECT_LE(reservation.Bytes(), kSpillPartitions * PartitionedWriter::kPartitionBufferBytes + TempFile::kWriteBufferBytes);
    EXPECT_GT(reservation.Bytes(), 0u);
    std::optional<SpillFile> spilled = writer.TakeFile();
    ASSERT_TRUE(spilled.has_value());
    EXPECT_EQ(reservation.Bytes(), 0u);
    EXPECT_EQ(counters.files.load(), 1u);
    EXPECT_EQ(counters.bytes_written.load(), spilled->file.Bytes());

    uint64_t bytes = 0;
    size_t many_blocks = 0;
    for (size_t p = 0; p < kSpillPartitions; ++p) {
        bytes += spilled->bytes[p];
        if (spilled->blocks[p].size() > 1) ++many_blocks;
    }
    EXPECT_EQ(bytes, spilled->file.Bytes());
    EXPECT_GT(many_blocks, kSpillPartitions / 2);
    ExpectPartitionsMatch(*spilled, table);
    EXPECT_EQ(counters.bytes_read.load(), spilled->file.Bytes());

    // A writer that got no rows has no file.
    PartitionedWriter idle(kRowArrays, dir_, &counters, &reservation);
    EXPECT_FALSE(idle.TakeFile().has_value());
    EXPECT_EQ(counters.files.load(), 1u);
}

TEST_F(ParallelTempFileTest, PartitionedWriterFlushesWhenRefused) {
    // The worker's whole floor is the only memory; the reservation already uses most of it.
    MemoryBudget budget(kWorkerMinimumBytes, 1);
    for (const size_t room : {size_t{100} << 10, size_t{0}}) {
        SCOPED_TRACE(room);
        const RandomTable table(room == 0 ? 3'000 : 40'000, 11, 10'000);
        MemoryReservation reservation(&budget, 0);
        const size_t held = kWorkerMinimumBytes - room;
        ASSERT_TRUE(reservation.Grow(held));
        PartitionedWriter writer(kRowArrays, dir_, nullptr, &reservation);
        AddRows(writer, table);
        EXPECT_LE(reservation.Bytes(), kWorkerMinimumBytes);
        std::optional<SpillFile> spilled = writer.TakeFile();
        ASSERT_TRUE(spilled.has_value());
        EXPECT_EQ(reservation.Bytes(), held);
        ExpectPartitionsMatch(*spilled, table);
        // With no room, each call writes one block per partition it adds to
        // (AddRows makes one call per even row, then one per partition for the odd rows).
        // With a little, buffers still fill.
        size_t blocks = 0;
        for (size_t p = 0; p < kSpillPartitions; ++p) blocks += spilled->blocks[p].size();
        if (room == 0) {
            // Each partition's grouped rows fit one buffer's payload, so they're one block.
            std::map<size_t, size_t> odd_payload;
            for (size_t i = 1; i < table.rows.size(); i += 2) {
                odd_payload[table.PartitionOfRow(i)] += sizeof(int64_t) + sizeof(uint32_t) + std::get<1>(table.rows[i]).size() + sizeof(double);
            }
            for (const auto& [p, bytes] : odd_payload) ASSERT_LE(bytes, PartitionedWriter::kPartitionBufferBytes) << p;
            EXPECT_EQ(blocks, (table.rows.size() + 1) / 2 + odd_payload.size());
        } else {
            EXPECT_LT(blocks, table.rows.size() / 4);
        }
    }
    EXPECT_EQ(budget.HeldBytes(), 0u);
}

namespace {

// FixedColumns' first three rows as one block, from the writer before NULL sections existed.
constexpr const char* kTodaysBlockHex =
    "fba81c9d04000000030000000000000073000000000000002a00000000000000f9ffffffffffffff07ca9a3b00000000984fc3dae74212ed4200000000000000fbffffffffffffffffffffffffffffff00000000000000000000000000000000000000000000f83f0000000000000080000000046bf414420200000000000000050000006162636166c3a9";

// Two hex digits per byte.
std::string HexOf(const std::vector<char>& bytes) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string hex;
    for (const char ch : bytes) {
        const auto b = static_cast<unsigned char>(ch);
        hex += kDigits[b >> 4];
        hex += kDigits[b & 15];
    }
    return hex;
}

// A block header read from a file's bytes at offset.
TempBlockHeader HeaderAt(const std::vector<char>& bytes, uint64_t offset) {
    TempBlockHeader h{};
    std::memcpy(&h, bytes.data() + offset, sizeof(h));
    return h;
}

const std::vector<ValueArray> kEveryArray = {ValueArray::I64, ValueArray::I128, ValueArray::F64, ValueArray::STR};

// Five rows of every array kind; the writers write the first three.
struct FixedColumns {
    StringArena arena;
    ColumnBuffer c0, c1, c2, c3;
    FixedColumns() {
        c0.i64 = {42, -7, 1'000'000'007, 5, 6};
        c1.i128 = {static_cast<__int128>(1234567890123LL) * 1'000'000'007 + 11, -5, 0, 8, 9};
        c2.f64 = {1.5, -0.0, 2.25e10, 3.0, 4.0};
        for (const char* s : {"ab", "", "caf\xc3\xa9", "d", "e"}) c3.str.push_back(arena.Copy(s));
    }
    [[nodiscard]] std::vector<const ColumnBuffer*> Columns() const { return {&c0, &c1, &c2, &c3}; }
    // Gives every column these NULL flags.
    void SetNulls(const std::vector<uint8_t>& flags) {
        for (ColumnBuffer* c : {&c0, &c1, &c2, &c3}) c->nulls = flags;
    }
};

// A budget whose only worker's floor another reservation holds, so the writer is refused.
struct Refused {
    MemoryBudget budget{kWorkerMinimumBytes, 1};
    MemoryReservation hog{&budget, 0};
    MemoryReservation room{&budget, 0};
    Refused() { EXPECT_TRUE(hog.Grow(kWorkerMinimumBytes)); }
};

// Overwrites a block's bytes from offset 0 with block, its CRC recomputed when asked.
void PatchBlock(int fd, std::vector<char> block, bool fix_crc) {
    if (fix_crc) {
        const TempBlockHeader h = HeaderAt(block, 0);
        const uint32_t crc = Crc32c(block.data() + sizeof(h.crc), sizeof(TempBlockHeader) - sizeof(h.crc) + h.payload_bytes);
        std::memcpy(block.data(), &crc, sizeof(crc));
    }
    ASSERT_EQ(::pwrite(fd, block.data(), block.size(), 0), static_cast<ssize_t>(block.size()));
}

}  // namespace

TEST_F(ParallelTempFileTest, NoNullBlockIsTodaysBytes) {
    // Every writer's file for the first three rows: one block, today's bytes.
    const auto files = [this](const FixedColumns& t) {
        const std::vector<uint32_t> rows = {0, 1, 2};
        std::vector<std::vector<char>> out;
        {
            SecondDescriptorScope second;
            TempFile f(dir_, nullptr);
            (void)f.WriteBlock(t.Columns(), kEveryArray, 0, 3);
            f.FinishWriting();
            out.push_back(second.Contents(f.Bytes()));
        }
        {
            SecondDescriptorScope second;
            TempFile f(dir_, nullptr);
            (void)f.WriteRows(t.Columns(), kEveryArray, rows.data(), rows.size());
            f.FinishWriting();
            out.push_back(second.Contents(f.Bytes()));
        }
        for (const bool refused : {false, true}) {
            SecondDescriptorScope second;
            Refused budget;
            PartitionedWriter writer(kEveryArray, dir_, nullptr, refused ? &budget.room : nullptr);
            writer.Add(5, t.Columns(), rows.data(), rows.size());
            std::optional<SpillFile> spilled = writer.TakeFile();
            EXPECT_TRUE(spilled.has_value());
            if (spilled) out.push_back(second.Contents(spilled->file.Bytes()));
        }
        return out;
    };

    FixedColumns plain;
    FixedColumns zeros;
    zeros.SetNulls({0, 0, 0, 0, 0});
    FixedColumns elsewhere;  // NULLs only in rows no writer writes
    elsewhere.SetNulls({0, 0, 0, 1, 1});
    for (const FixedColumns* t : {&plain, &zeros, &elsewhere}) {
        SCOPED_TRACE(t == &plain ? "no NULL arrays" : (t == &zeros ? "all-zero arrays" : "NULLs in other rows"));
        const std::vector<std::vector<char>> got = files(*t);
        ASSERT_EQ(got.size(), 4u);
        for (size_t w = 0; w < got.size(); ++w) {
            SCOPED_TRACE(w);
            EXPECT_EQ(HexOf(got[w]), kTodaysBlockHex);
            ASSERT_GE(got[w].size(), sizeof(TempBlockHeader));
            const TempBlockHeader h = HeaderAt(got[w], 0);
            EXPECT_EQ(h.columns, 4u) << "no NULL, so no flag";
            EXPECT_EQ(h.crc, HeaderAt(got[0], 0).crc);
        }
    }

    // Many blocks over every partition: zero arrays move no block cut, count or byte.
    const RandomTable table(20'000, 3, 5'000);
    ColumnBuffer ids = table.ids;
    ColumnBuffer texts = table.texts;
    ColumnBuffer doubles = table.doubles;
    for (ColumnBuffer* c : {&ids, &texts, &doubles}) c->nulls.assign(table.rows.size(), 0);
    std::vector<uint8_t> parts(table.rows.size());
    for (size_t i = 0; i < parts.size(); ++i) parts[i] = static_cast<uint8_t>(table.PartitionOfRow(i));
    // The file the writer makes from these columns; writes gets its pwrite calls.
    const auto file_of = [&](const std::vector<const ColumnBuffer*>& cols, size_t room, uint64_t& writes) {
        const uint64_t before = TempFile::WriteCallsForTest();
        MemoryBudget budget(kWorkerMinimumBytes, 1);
        MemoryReservation reservation(&budget, 0);
        EXPECT_TRUE(reservation.Grow(kWorkerMinimumBytes - room));
        SecondDescriptorScope second;
        PartitionedWriter writer(kRowArrays, dir_, nullptr, &reservation);
        for (size_t at = 0; at < parts.size(); at += 2048) {
            std::vector<ColumnBuffer> slice(cols.size());
            std::vector<uint32_t> rows;
            for (size_t i = at; i < std::min(parts.size(), at + 2048); ++i) rows.push_back(static_cast<uint32_t>(i));
            std::vector<const ColumnBuffer*> slice_cols;
            for (size_t c = 0; c < cols.size(); ++c) {
                const ColumnBuffer& from = *cols[c];
                for (const uint32_t r : rows) {
                    if (!from.i64.empty()) slice[c].i64.push_back(from.i64[r]);
                    if (!from.f64.empty()) slice[c].f64.push_back(from.f64[r]);
                    if (!from.str.empty()) slice[c].str.push_back(from.str[r]);
                    if (!from.nulls.empty()) slice[c].nulls.push_back(from.nulls[r]);
                }
                slice_cols.push_back(&slice[c]);
            }
            writer.AddByPartition(slice_cols, parts.data() + at, rows.size());
        }
        std::optional<SpillFile> spilled = writer.TakeFile();
        EXPECT_TRUE(spilled.has_value());
        writes = TempFile::WriteCallsForTest() - before;
        return spilled ? second.Contents(spilled->file.Bytes()) : std::vector<char>{};
    };
    for (const size_t room : {kWorkerMinimumBytes, size_t{100} << 10, size_t{0}}) {
        SCOPED_TRACE(room);
        uint64_t plain_writes = 0;
        uint64_t zeros_writes = 0;
        const std::vector<char> plain_file = file_of(table.Columns(), room, plain_writes);
        const std::vector<char> zeros_file = file_of({&ids, &texts, &doubles}, room, zeros_writes);
        EXPECT_GT(plain_file.size(), size_t{1} << 20);
        EXPECT_TRUE(plain_file == zeros_file) << plain_file.size() << " bytes against " << zeros_file.size();
        EXPECT_GT(plain_writes, 0u);
        EXPECT_EQ(plain_writes, zeros_writes) << "the same pwrite calls";
    }
}

TEST_F(ParallelTempFileTest, NullBlockRoundTrips) {
    // Every kind: I64 keeps all-zero flags, I128 and STR have NULLs, F64 no flags.
    // Rows 700-799 hold no NULL; rows 800-899 have NULLs only in the strings.
    constexpr size_t kRows = 3000;
    std::mt19937_64 rng(9);
    StringArena src;
    ColumnBuffer c0, c1, c2, c3;
    for (size_t i = 0; i < kRows; ++i) {
        const bool quiet = i >= 700 && i < 800;
        const bool null1 = !quiet && !(i >= 800 && i < 900) && i % 7 == 3;
        const bool null3 = !quiet && (i % 5 == 1 || i == 2999);
        c0.i64.push_back(static_cast<int64_t>(rng()));
        c1.i128.push_back(null1 ? 0 : static_cast<__int128>(static_cast<int64_t>(rng())) * 1'000'000'007);
        c2.f64.push_back(static_cast<double>(static_cast<int64_t>(rng())) / 3);
        std::string s = null3 ? "" : std::string(i % 500 == 0 ? 9000 : rng() % 30, static_cast<char>('a' + i % 26));
        c3.str.push_back(src.Copy(s));
        c0.nulls.push_back(0);
        c1.nulls.push_back(null1);
        c3.nulls.push_back(null3 ? (i % 3 == 0 ? 2 : 1) : 0);  // any nonzero flag is a NULL
    }
    const std::vector<const ColumnBuffer*> cols = {&c0, &c1, &c2, &c3};
    std::vector<uint32_t> gathered;
    for (int i = 0; i < 2500; ++i) gathered.push_back(static_cast<uint32_t>(rng() % kRows));

    // 100,000 integers, NULL every third: their flags alone pass a write buffer.
    ColumnBuffer wide;
    for (int64_t i = 0; i < 100'000; ++i) {
        wide.i64.push_back(i % 3 == 0 ? 0 : i);
        wide.nulls.push_back(i % 3 == 0);
    }

    TempFile g(dir_, nullptr);
    (void)g.WriteBlock({&wide}, {ValueArray::I64}, 0, wide.i64.size());
    g.FinishWriting();

    SpillCounters counters;
    SecondDescriptorScope second;
    TempFile f(dir_, &counters);
    ASSERT_GE(second.fd, 0);
    std::vector<uint64_t> at;
    at.push_back(f.WriteBlock(cols, kEveryArray, 0, 700));        // NULLs in two columns
    at.push_back(f.WriteBlock(cols, kEveryArray, 700, 100));      // no NULL
    at.push_back(f.WriteBlock(cols, kEveryArray, 800, 100));      // NULLs in the strings only
    at.push_back(f.WriteRows(cols, kEveryArray, gathered.data(), gathered.size()));
    at.push_back(f.WriteBlock(cols, kEveryArray, 900, kRows - 900));  // past a write buffer
    f.FinishWriting();
    const std::vector<char> bytes = second.Contents(f.Bytes());
    EXPECT_EQ(counters.bytes_written.load(), f.Bytes());

    // The first block's layout: the flag, then the columns' values, then the NULL section.
    {
        const TempBlockHeader h = HeaderAt(bytes, 0);
        EXPECT_EQ(h.columns, 4u | kBlockHasNulls);
        EXPECT_EQ(h.rows, 700u);
        uint64_t values = 700 * (sizeof(int64_t) + sizeof(__int128) + sizeof(double) + sizeof(uint32_t));
        for (size_t r = 0; r < 700; ++r) values += c3.str[r].size;
        EXPECT_EQ(NullSectionBytes(4, 2, 700), 4u + 2 * 700);
        ASSERT_EQ(h.payload_bytes, values + NullSectionBytes(4, 2, 700));
        const char* section = bytes.data() + sizeof(TempBlockHeader) + values;
        EXPECT_EQ(std::vector<char>(section, section + 4), (std::vector<char>{0, 1, 0, 1}));
        EXPECT_TRUE(std::equal(c1.nulls.begin(), c1.nulls.begin() + 700, section + 4));
        EXPECT_TRUE(std::equal(c3.nulls.begin(), c3.nulls.begin() + 700, section + 4 + 700)) << "flags go out as they are";
        EXPECT_EQ(HeaderAt(bytes, at[1]).columns, 4u) << "a block with no NULL has no flag";
        EXPECT_EQ(HeaderAt(bytes, at[2]).columns, 4u | kBlockHasNulls);
    }

    // The expected rows, in block order.
    std::vector<uint32_t> order;
    for (uint32_t r = 0; r < 900; ++r) order.push_back(r);
    order.insert(order.end(), gathered.begin(), gathered.end());
    for (uint32_t r = 900; r < kRows; ++r) order.push_back(r);

    StringArena arena;
    std::vector<ColumnBuffer> out;
    EXPECT_EQ(ReadAll(f, out, kEveryArray, arena), 5u);
    ASSERT_EQ(out.size(), 4u);
    ASSERT_EQ(out[0].i64.size(), order.size());
    EXPECT_TRUE(out[0].nulls.empty()) << "all-zero flags are never written";
    EXPECT_TRUE(out[2].nulls.empty());
    ASSERT_EQ(out[1].nulls.size(), order.size());
    ASSERT_EQ(out[3].nulls.size(), order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        const uint32_t r = order[i];
        ASSERT_EQ(out[0].i64[i], c0.i64[r]) << i;
        ASSERT_TRUE(out[1].i128[i] == c1.i128[r]) << i;
        ASSERT_EQ(BitsOf(out[2].f64[i]), BitsOf(c2.f64[r])) << i;
        ASSERT_TRUE(View(out[3].str[i]) == View(c3.str[r])) << i;
        ASSERT_EQ(out[1].nulls[i], c1.nulls[r]) << i;
        ASSERT_EQ(out[3].nulls[i], c3.nulls[r] != 0 ? 1 : 0) << i << ": restored flags are 0 or 1";
    }
    EXPECT_EQ(counters.bytes_read.load(), f.Bytes());

    // Read alone, a block keeps flags only for its columns that hold a NULL.
    std::vector<ColumnBuffer> quiet;
    uint64_t offset = at[1];
    ASSERT_TRUE(f.ReadBlock(&offset, quiet, kEveryArray, arena));
    for (const ColumnBuffer& c : quiet) EXPECT_TRUE(c.nulls.empty());
    std::vector<ColumnBuffer> strings_only;
    offset = at[2];
    ASSERT_TRUE(f.ReadBlock(&offset, strings_only, kEveryArray, arena));
    EXPECT_TRUE(strings_only[1].nulls.empty());
    for (size_t r = 0; r < 100; ++r) ASSERT_EQ(strings_only[3].nulls[r], c3.nulls[800 + r] != 0 ? 1 : 0) << r;

    // Appended after rows without flags, a block's flags line up behind zeros.
    offset = at[0];
    ASSERT_TRUE(f.ReadBlock(&offset, quiet, kEveryArray, arena));
    ASSERT_EQ(quiet[1].nulls.size(), 800u);
    EXPECT_EQ(std::count(quiet[1].nulls.begin(), quiet[1].nulls.begin() + 100, 1), 0);
    EXPECT_TRUE(std::equal(quiet[1].nulls.begin() + 100, quiet[1].nulls.end(), c1.nulls.begin()));

    std::vector<ColumnBuffer> big;
    offset = 0;
    ASSERT_TRUE(g.ReadBlock(&offset, big, {ValueArray::I64}, arena));
    EXPECT_EQ(big[0].i64, wide.i64);
    EXPECT_EQ(big[0].nulls, wide.nulls);
}

TEST_F(ParallelTempFileTest, DamagedNullSectionIsRefused) {
    // Ten rows: the integers NULL at row 2, the strings never NULL and without flags.
    const std::vector<ValueArray> arrays = {ValueArray::I64, ValueArray::STR};
    StringArena src;
    ColumnBuffer ids, texts;
    for (int i = 0; i < 10; ++i) {
        ids.i64.push_back(i == 2 ? 0 : i);
        ids.nulls.push_back(i == 2);
        texts.str.push_back(src.Copy("row " + std::to_string(i)));
    }
    uint64_t values = 10 * (sizeof(int64_t) + sizeof(uint32_t));
    for (const StringRef& s : texts.str) values += s.size;
    const uint64_t flags_at = sizeof(TempBlockHeader) + values;  // the integers' flag byte

    // Each case changes the block's bytes, with or without a matching CRC.
    struct Case {
        const char* what;
        bool fix_crc;
        std::function<void(std::vector<char>&)> change;
        const char* error;
    };
    const auto set_header = [](std::vector<char>& b, uint32_t columns, uint64_t payload) {
        std::memcpy(b.data() + offsetof(TempBlockHeader, columns), &columns, sizeof(columns));
        std::memcpy(b.data() + offsetof(TempBlockHeader, payload_bytes), &payload, sizeof(payload));
    };
    const uint64_t payload = values + NullSectionBytes(2, 1, 10);
    const std::vector<Case> cases = {
        {"flag byte, CRC left", false, [&](std::vector<char>& b) { b[flags_at] = static_cast<char>(~b[flags_at]); }, "damaged temp file: checksum mismatch"},
        {"flag byte flipped", true, [&](std::vector<char>& b) { b[flags_at] = static_cast<char>(~b[flags_at]); }, "damaged temp file: bad NULL flag for column 0"},
        {"flag byte 2", true, [&](std::vector<char>& b) { b[flags_at + 1] = 2; }, "damaged temp file: bad NULL flag for column 1"},
        {"a flag with no array", true, [&](std::vector<char>& b) { b[flags_at + 1] = 1; }, "damaged temp file: NULL array past the block"},
        {"short array", true, [&](std::vector<char>& b) { set_header(b, 2 | kBlockHasNulls, payload - 3); }, "damaged temp file: NULL array past the block"},
        {"no room for the flags", true, [&](std::vector<char>& b) { set_header(b, 2 | kBlockHasNulls, values + 1); }, "damaged temp file: NULL flags past the block"},
        {"flag cleared", true, [&](std::vector<char>& b) { set_header(b, 2, payload); }, "damaged temp file: block has extra bytes"},
        {"wrong count beside the flag", true, [&](std::vector<char>& b) { set_header(b, 3 | kBlockHasNulls, payload); }, "damaged temp file: block has 3 columns, expected 2"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.what);
        SecondDescriptorScope second;
        TempFile f(dir_, nullptr);
        ASSERT_GE(second.fd, 0);
        ASSERT_EQ(f.WriteBlock({&ids, &texts}, arrays, 0, 10), 0u);
        f.FinishWriting();
        std::vector<char> block = second.Contents(f.Bytes());
        ASSERT_EQ(HeaderAt(block, 0).payload_bytes, payload);
        ASSERT_EQ(HeaderAt(block, 0).columns, 2u | kBlockHasNulls);
        c.change(block);
        PatchBlock(second.fd, block, c.fix_crc);
        StringArena arena;
        std::vector<ColumnBuffer> out;
        uint64_t offset = 0;
        EXPECT_EQ(ErrorOf([&] { (void)f.ReadBlock(&offset, out, arrays, arena); }), c.error);
        EXPECT_TRUE(out.empty()) << "a bad block appends nothing";
    }

    // A block with no NULL given the flag, CRC fixed: no room for its flags.
    SecondDescriptorScope second;
    TempFile f(dir_, nullptr);
    ASSERT_GE(second.fd, 0);
    ColumnBuffer plain_ids = ids;
    plain_ids.nulls.clear();
    (void)f.WriteBlock({&plain_ids, &texts}, arrays, 0, 10);
    f.FinishWriting();
    std::vector<char> block = second.Contents(f.Bytes());
    ASSERT_EQ(HeaderAt(block, 0).columns, 2u);
    set_header(block, 2 | kBlockHasNulls, values);
    PatchBlock(second.fd, block, true);
    StringArena arena;
    std::vector<ColumnBuffer> out;
    uint64_t offset = 0;
    EXPECT_EQ(ErrorOf([&] { (void)f.ReadBlock(&offset, out, arrays, arena); }), "damaged temp file: NULL flags past the block");
}

}  // namespace shilmandb::parallel
