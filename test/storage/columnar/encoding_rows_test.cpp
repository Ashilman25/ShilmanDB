#include <gtest/gtest.h>
#include "buffer/buffer_pool_manager.hpp"
#include "buffer/lru_eviction_policy.hpp"
#include "common/exception.hpp"
#include "storage/columnar/columnar_table.hpp"
#include "storage/columnar/encoding.hpp"
#include "storage/columnar/string_arena.hpp"
#include "storage/disk_manager.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace shilmandb {
namespace {

constexpr Encoding kAllEncodings[] = {Encoding::CONSTANT, Encoding::PLAIN, Encoding::BITPACK,
                                      Encoding::DICTIONARY};

// Hands out a chunk's pages one at a time and counts each page's pins.
// A big-value page may be pinned beside its data page, one at a time.
// With poison on, an unpinned page's bytes are overwritten, so stale pointers show.
class CountingPages : public ChunkPages {
public:
    explicit CountingPages(const EncodedChunk& chunk, bool poison = false)
        : chunk_(chunk),
          poison_(poison),
          first_big_(chunk.meta.big_page_count <= chunk.meta.page_count ? chunk.meta.page_count - chunk.meta.big_page_count : 0),
          pins_(chunk.meta.page_count, 0),
          copy_(poison ? PAGE_SIZE : 0),
          big_copy_(poison ? PAGE_SIZE : 0) {}
    ~CountingPages() override {
        EXPECT_EQ(pinned_, kNone) << "a page is still pinned";
        EXPECT_EQ(pinned_big_, kNone) << "a big-value page is still pinned";
    }

    const char* Pin(uint32_t index) override {
        const bool big = index >= first_big_;
        uint32_t& slot = big ? pinned_big_ : pinned_;
        EXPECT_EQ(slot, kNone) << (big ? "two big-value pages pinned at once" : "two pages pinned at once");
        if (index >= chunk_.meta.page_count) {
            ADD_FAILURE() << "page " << index << " is past the chunk's " << chunk_.meta.page_count;
            throw DatabaseException("page past the chunk");
        }
        slot = index;
        ++pins_[index];
        const char* page = chunk_.pages.data() + static_cast<size_t>(index) * PAGE_SIZE;
        if (!poison_) return page;
        std::vector<char>& copy = big ? big_copy_ : copy_;
        std::memcpy(copy.data(), page, PAGE_SIZE);
        return copy.data();
    }
    void Unpin(uint32_t index) override {
        const bool big = index >= first_big_;
        uint32_t& slot = big ? pinned_big_ : pinned_;
        EXPECT_EQ(slot, index);
        slot = kNone;
        if (poison_) std::memset((big ? big_copy_ : copy_).data(), 0xAB, PAGE_SIZE);
    }

    // Records the walk's page list; big-value pages must never be in it.
    void Expect(const uint32_t* indexes, size_t n) override {
        for (size_t i = 0; i < n; ++i) EXPECT_LT(indexes[i], first_big_) << "a big-value page in a batch";
        expected_.insert(expected_.end(), indexes, indexes + n);
    }
    // Every page index the walks listed, in order.
    [[nodiscard]] const std::vector<uint32_t>& Expected() const { return expected_; }

    [[nodiscard]] const std::vector<uint32_t>& Pins() const { return pins_; }
    [[nodiscard]] uint32_t MaxPins() const { return pins_.empty() ? 0 : *std::max_element(pins_.begin(), pins_.end()); }
    [[nodiscard]] uint64_t TotalPins() const {
        uint64_t total = 0;
        for (uint32_t p : pins_) total += p;
        return total;
    }
    void ResetPins() { std::fill(pins_.begin(), pins_.end(), 0u); }

private:
    static constexpr uint32_t kNone = UINT32_MAX;
    const EncodedChunk& chunk_;
    bool poison_;
    uint32_t first_big_;
    std::vector<uint32_t> pins_;
    std::vector<char> copy_;      // the pinned page's bytes when poisoning
    std::vector<char> big_copy_;  // the pinned big-value page's bytes when poisoning
    std::vector<uint32_t> expected_;
    uint32_t pinned_{kNone};
    uint32_t pinned_big_{kNone};
};

// Compares two vectors row by row; doubles by their bits.
::testing::AssertionResult SameValues(const ColumnVector& a, const ColumnVector& b) {
    if (a.Size() != b.Size()) {
        return ::testing::AssertionFailure() << "sizes " << a.Size() << " vs " << b.Size();
    }
    for (size_t i = 0; i < a.Size(); ++i) {
        if (a.IsNull(i) != b.IsNull(i)) return ::testing::AssertionFailure() << "NULL flag at row " << i;
        if (a.IsNull(i)) continue;
        bool same = true;
        switch (a.Kind()) {
            case PhysicalKind::INT64:  same = a.GetInt(i) == b.GetInt(i); break;
            case PhysicalKind::INT128: same = a.GetWide(i) == b.GetWide(i); break;
            case PhysicalKind::DOUBLE: {
                const double x = a.GetDouble(i), y = b.GetDouble(i);
                same = std::memcmp(&x, &y, sizeof(double)) == 0;
                break;
            }
            case PhysicalKind::STRING: same = a.GetString(i) == b.GetString(i); break;
        }
        if (!same) return ::testing::AssertionFailure() << "value at row " << i;
    }
    return ::testing::AssertionSuccess();
}

// Appends row i of src to out.
void AppendRow(const ColumnVector& src, size_t i, ColumnVector& out) {
    if (src.IsNull(i)) {
        out.AppendNull();
        return;
    }
    switch (src.Kind()) {
        case PhysicalKind::INT64:  out.AppendInt(src.GetInt(i)); break;
        case PhysicalKind::INT128: out.AppendWide(src.GetWide(i)); break;
        case PhysicalKind::DOUBLE: out.AppendDouble(src.GetDouble(i)); break;
        case PhysicalKind::STRING: out.AppendString(src.GetString(i)); break;
    }
}

// Runs the DecodeRows overload for the type's kind and returns what it wrote.
ColumnVector DecodeRowsToVector(const EncodedChunk& chunk, const ColumnType& type, const uint32_t* rows, uint32_t n,
                                ChunkPages& pages, StringArena& arena) {
    ColumnVector out(type);
    switch (PhysicalKindOf(type)) {
        case PhysicalKind::INT64: {
            std::vector<int64_t> v(n);
            DecodeRows(chunk.meta, pages, type, rows, n, v.data());
            for (int64_t x : v) out.AppendInt(x);
            break;
        }
        case PhysicalKind::INT128: {
            std::vector<__int128> v(n);
            DecodeRows(chunk.meta, pages, type, rows, n, v.data());
            for (__int128 x : v) out.AppendWide(x);
            break;
        }
        case PhysicalKind::DOUBLE: {
            std::vector<double> v(n);
            DecodeRows(chunk.meta, pages, type, rows, n, v.data());
            for (double x : v) out.AppendDouble(x);
            break;
        }
        case PhysicalKind::STRING: {
            std::vector<StringRef> v(n);
            DecodeRows(chunk.meta, pages, type, rows, n, v.data(), arena);
            for (StringRef s : v) out.AppendString(View(s));
            break;
        }
    }
    return out;
}

// DecodeChunk's values, through pages of their own.
ColumnVector DecodeWhole(const EncodedChunk& chunk, const ColumnType& type) {
    CountingPages pages(chunk);
    ColumnVector out(type);
    DecodeChunk(chunk.meta, pages, out);
    return out;
}

// DecodeValue's value at each listed row, one call per row.
ColumnVector DecodeEach(const EncodedChunk& chunk, const ColumnType& type, const std::vector<uint32_t>& rows) {
    CountingPages pages(chunk);
    ColumnVector out(type);
    for (uint32_t r : rows) DecodeValue(chunk.meta, pages, r, out);
    return out;
}

// Rows 0 and count - 1, plus each other row with probability rate, ascending.
std::vector<uint32_t> RandomSubset(uint32_t count, double rate, std::mt19937_64& rng) {
    std::vector<uint32_t> rows;
    const bool all = rate >= 1.0;
    const uint64_t cut = all ? 0 : static_cast<uint64_t>(rate * 18446744073709551616.0);  // keep when rng() < cut
    for (uint32_t r = 0; r < count; ++r) {
        if (all || r == 0 || r + 1 == count || rng() < cut) rows.push_back(r);
    }
    return rows;
}

// 10 to the power n, as a 128-bit integer.
__int128 Pow10(int n) {
    __int128 v = 1;
    for (int i = 0; i < n; ++i) v *= 10;
    return v;
}

// A random value in [-(10^digits - 1), 10^digits - 1].
__int128 RandomScaled(int digits, std::mt19937_64& rng) {
    const __int128 limit = Pow10(digits);
    const auto raw = (static_cast<unsigned __int128>(rng()) << 64) | rng();
    const auto v = static_cast<__int128>(raw % static_cast<unsigned __int128>(limit));
    return (rng() & 1) ? -v : v;
}

// Lowercase letters, up to max_len of them.
std::string RandomString(size_t max_len, std::mt19937_64& rng) {
    std::string s(rng() % (max_len + 1), ' ');
    for (auto& c : s) c = static_cast<char>('a' + rng() % 26);
    return s;
}

// Appends one random value that fits the type.
void AppendRandom(ColumnVector& v, std::mt19937_64& rng) {
    const ColumnType& t = v.Type();
    switch (t.id) {
        case ColumnTypeId::BOOLEAN:   v.AppendInt(static_cast<int64_t>(rng() & 1)); break;
        case ColumnTypeId::SMALLINT:  v.AppendInt(static_cast<int16_t>(rng())); break;
        case ColumnTypeId::INTEGER:   v.AppendInt(static_cast<int32_t>(rng())); break;
        case ColumnTypeId::BIGINT:    v.AppendInt(static_cast<int64_t>(rng())); break;
        case ColumnTypeId::TIMESTAMP: v.AppendInt(static_cast<int64_t>(rng())); break;
        case ColumnTypeId::DATE:      v.AppendInt(-719528 + static_cast<int64_t>(rng() % 3652425)); break;
        case ColumnTypeId::NUMERIC:
            if (v.Kind() == PhysicalKind::INT64) {
                v.AppendInt(static_cast<int64_t>(RandomScaled(t.precision, rng)));
            } else {
                v.AppendWide(RandomScaled(t.precision, rng));
            }
            break;
        case ColumnTypeId::DOUBLE:
            v.AppendDouble(std::uniform_real_distribution<double>(-1e9, 1e9)(rng));
            break;
        case ColumnTypeId::VARCHAR: v.AppendString(RandomString(t.max_length, rng)); break;
        case ColumnTypeId::TEXT:    v.AppendString(RandomString(40, rng)); break;  // long ones have their own test
    }
}

// How a test vector's values are spread.
enum class Shape { RANDOM, FEW, NEAR, CONSTANT };

// The shape's name, for test traces.
const char* ShapeName(Shape s) {
    switch (s) {
        case Shape::RANDOM:   return "random";
        case Shape::FEW:      return "few";
        case Shape::NEAR:     return "near";
        case Shape::CONSTANT: return "constant";
    }
    return "?";
}

// n values of the type, no NULLs. FEW draws from 37 values; NEAR stays
// within 2^40 of -10^30 (wide NUMERIC only); CONSTANT repeats one value.
ColumnVector MakeVector(const ColumnType& type, size_t n, Shape shape, std::mt19937_64& rng) {
    ColumnVector v(type);
    v.Reserve(n);
    if (shape == Shape::NEAR) {
        for (size_t i = 0; i < n; ++i) v.AppendWide(-Pow10(30) + static_cast<__int128>(rng() % (uint64_t{1} << 40)));
        return v;
    }
    if (shape == Shape::RANDOM) {
        for (size_t i = 0; i < n; ++i) AppendRandom(v, rng);
        return v;
    }
    ColumnVector pool(type);
    const size_t distinct = shape == Shape::FEW ? 37 : 1;
    for (size_t i = 0; i < distinct; ++i) AppendRandom(pool, rng);
    for (size_t i = 0; i < n; ++i) AppendRow(pool, rng() % distinct, v);
    return v;
}

// One type of each storage kind and PLAIN width, wide NUMERIC included.
std::vector<ColumnType> EveryType() {
    return {ColumnType::Boolean(),      ColumnType::SmallInt(),      ColumnType::Integer(),
            ColumnType::BigInt(),       ColumnType::Numeric(15, 2),  ColumnType::Numeric(38, 6),
            ColumnType::Double(),       ColumnType::Date(),          ColumnType::Timestamp(),
            ColumnType::Varchar(25),    ColumnType::Text()};
}

// A copy of page index's header.
ColumnarPageHeader HeaderOf(const EncodedChunk& chunk, uint32_t index) {
    ColumnarPageHeader h;
    std::memcpy(&h, chunk.pages.data() + static_cast<size_t>(index) * PAGE_SIZE, sizeof(h));
    return h;
}

// The text of the DatabaseException f throws, or "" when it throws none.
template <typename F>
std::string ThrownText(F f) {
    try {
        f();
    } catch (const DatabaseException& e) {
        return e.what();
    }
    return "";
}

// DecodeRows gives DecodeChunk's values for all rows and a prefix, and DecodeValue's
// for random ascending subsets. No call pins a page twice.
void ExpectDecodeRowsMatches(const EncodedChunk& chunk, const ColumnType& type, std::mt19937_64& rng) {
    const uint32_t count = chunk.meta.value_count;
    const ColumnVector all = DecodeWhole(chunk, type);
    ASSERT_EQ(all.Size(), count);

    StringArena arena;
    CountingPages pages(chunk, true);
    EXPECT_TRUE(SameValues(DecodeRowsToVector(chunk, type, nullptr, count, pages, arena), all)) << "all rows";
    EXPECT_LE(pages.MaxPins(), 1u);

    // A prefix ends partway through a page.
    const uint32_t prefix = count / 2 + 1;
    ColumnVector head(type);
    for (uint32_t r = 0; r < prefix; ++r) AppendRow(all, r, head);
    pages.ResetPins();
    EXPECT_TRUE(SameValues(DecodeRowsToVector(chunk, type, nullptr, prefix, pages, arena), head)) << "prefix";
    EXPECT_LE(pages.MaxPins(), 1u);
    const ChunkMeta& meta = chunk.meta;
    for (size_t p = 0; p < meta.page_first_rows.size(); ++p) {
        const uint32_t want = meta.page_first_rows[p] < prefix ? 1 : 0;  // pages past the prefix stay unread
        EXPECT_EQ(pages.Pins()[meta.dict_page_count + p], want) << "data page " << p << " for a prefix of " << prefix;
    }

    for (double rate : {0.01, 0.2}) {
        const std::vector<uint32_t> rows = RandomSubset(count, rate, rng);
        const ColumnVector expected = DecodeEach(chunk, type, rows);
        pages.ResetPins();
        const auto n = static_cast<uint32_t>(rows.size());
        EXPECT_TRUE(SameValues(DecodeRowsToVector(chunk, type, rows.data(), n, pages, arena), expected)) << "rate " << rate;
        EXPECT_LE(pages.MaxPins(), 1u);
    }
}

// Runs the DecodeRows overload for the type's kind and throws the values away.
void DecodeRowsDiscard(const ChunkMeta& meta, ChunkPages& pages, const ColumnType& type, const uint32_t* rows, uint32_t n) {
    StringArena arena;
    switch (PhysicalKindOf(type)) {
        case PhysicalKind::INT64: {
            std::vector<int64_t> v(n);
            DecodeRows(meta, pages, type, rows, n, v.data());
            break;
        }
        case PhysicalKind::INT128: {
            std::vector<__int128> v(n);
            DecodeRows(meta, pages, type, rows, n, v.data());
            break;
        }
        case PhysicalKind::DOUBLE: {
            std::vector<double> v(n);
            DecodeRows(meta, pages, type, rows, n, v.data());
            break;
        }
        case PhysicalKind::STRING: {
            std::vector<StringRef> v(n);
            DecodeRows(meta, pages, type, rows, n, v.data(), arena);
            break;
        }
    }
}

// Whether a thrown text marks the chunk as damaged.
::testing::AssertionResult IsDamaged(const std::string& text) {
    if (text.rfind("damaged column", 0) == 0) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << (text.empty() ? "no throw" : text);
}

// DecodeRows refuses the chunk as damaged, for all rows and for just row,
// leaving no page pinned. With codes set, DecodeCodes refuses a DICTIONARY chunk too.
void ExpectRowsDamaged(const EncodedChunk& chunk, const ColumnType& type, uint32_t row, bool codes = true) {
    const ChunkMeta& meta = chunk.meta;
    const uint32_t one[] = {row};
    {
        CountingPages pages(chunk);
        EXPECT_TRUE(IsDamaged(ThrownText([&] { DecodeRowsDiscard(meta, pages, type, nullptr, meta.value_count); })))
            << "DecodeRows, all rows";
        EXPECT_TRUE(IsDamaged(ThrownText([&] { DecodeRowsDiscard(meta, pages, type, one, 1); }))) << "DecodeRows, row " << row;
    }
    if (codes && meta.encoding == Encoding::DICTIONARY) {
        CountingPages pages(chunk);
        std::vector<uint32_t> out(meta.value_count);
        EXPECT_TRUE(IsDamaged(ThrownText([&] { DecodeCodes(meta, pages, nullptr, meta.value_count, out.data()); })))
            << "DecodeCodes, all rows";
        EXPECT_TRUE(IsDamaged(ThrownText([&] { DecodeCodes(meta, pages, one, 1, out.data()); }))) << "DecodeCodes, row " << row;
    }
}

// Rewrites one page's value count and NULL flag.
void ForgeHeader(EncodedChunk& chunk, uint32_t index, uint16_t count, bool nulls) {
    char* page = chunk.pages.data() + static_cast<size_t>(index) * PAGE_SIZE;
    ColumnarPageHeader h;
    std::memcpy(&h, page, sizeof(h));
    h.value_count = count;
    if (nulls) h.flags = static_cast<uint8_t>(h.flags | kPageHasNulls);
    std::memcpy(page, &h, sizeof(h));
}

// Writes entry i of a PLAIN string page's offset table.
void SetStringOffset(EncodedChunk& chunk, uint32_t index, uint32_t i, uint16_t offset) {
    char* page = chunk.pages.data() + static_cast<size_t>(index) * PAGE_SIZE;
    std::memcpy(page + kPageHeaderSize + 2 * static_cast<size_t>(i), &offset, sizeof(offset));
}

// Reads entry i of a PLAIN string page's offset table.
uint16_t StringOffsetAt(const EncodedChunk& chunk, uint32_t index, uint32_t i) {
    uint16_t offset;
    std::memcpy(&offset, chunk.pages.data() + static_cast<size_t>(index) * PAGE_SIZE + kPageHeaderSize + 2 * static_cast<size_t>(i), sizeof(offset));
    return offset;
}

// Big BIGINTs that never repeat, so DICTIONARY has an entry per row.
ColumnVector DistinctBigInts(int n) {
    ColumnVector v(ColumnType::BigInt());
    for (int i = 0; i < n; ++i) v.AppendInt(i * 1000003LL * 1000003LL);
    return v;
}

// Records the order a decoder pins pages in; pages come from memory.
class OrderPages : public ChunkPages {
public:
    explicit OrderPages(const EncodedChunk& chunk) : chunk_(chunk) {}
    const char* Pin(uint32_t index) override {
        order_.push_back(index);
        return chunk_.pages.data() + static_cast<size_t>(index) * PAGE_SIZE;
    }
    void Unpin(uint32_t) override {}
    [[nodiscard]] const std::vector<uint32_t>& Order() const { return order_; }

private:
    const EncodedChunk& chunk_;
    std::vector<uint32_t> order_;
};

// A temp file name for this process.
std::string TempPath(const std::string& name) {
    return (std::filesystem::temp_directory_path() / ("shilmandb_encoding_rows_" + name + "_" + std::to_string(::getpid()))).string();
}

constexpr uint32_t kBatchRows = 100000;
constexpr uint32_t kBatchId = 0, kBatchWide = 1, kBatchRate = 2, kBatchNote = 3, kBatchWord = 4;
constexpr uint32_t kBatchNullRow = 7500;
constexpr size_t kBatchPool = 64 * kPinBatch;  // full batches, and the whole table fits

// One row group with chunks longer than a pin batch, and its values.
struct BatchTable {
    ColumnarTableMeta meta;
    std::vector<ColumnVector> values;
};

// Writes the table; with a NULL, b_rate holds one at kBatchNullRow.
BatchTable MakeBatchTable(DiskManager& disk, std::mt19937_64& rng, bool with_null = false) {
    BatchTable t;
    t.meta.oid = 1;
    t.meta.name = "batch";
    t.meta.columns = {{"b_id", 1, ColumnType::BigInt(), false},
                      {"b_wide", 2, ColumnType::Numeric(38, 6), false},
                      {"b_rate", 3, ColumnType::Double(), with_null},
                      {"b_note", 4, ColumnType::Text(), false},
                      {"b_word", 5, ColumnType::Text(), false}};
    for (uint32_t c = 0; c < kBatchWord; ++c) t.values.push_back(MakeVector(t.meta.columns[c].type, kBatchRows, Shape::RANDOM, rng));
    if (with_null) {
        ColumnVector rate(ColumnType::Double());
        for (uint32_t r = 0; r < kBatchRows; ++r) {
            if (r == kBatchNullRow) {
                rate.AppendNull();
            } else {
                AppendRow(t.values[kBatchRate], r, rate);
            }
        }
        t.values[kBatchRate] = std::move(rate);
    }

    // 4,000 long words: a dictionary over several pages
    std::vector<std::string> words;
    for (int i = 0; i < 4000; ++i) words.push_back("word_" + std::to_string(i) + std::string(25, static_cast<char>('a' + i % 26)));
    ColumnVector word(ColumnType::Text());
    for (uint32_t r = 0; r < kBatchRows; ++r) word.AppendString(words[rng() % words.size()]);
    t.values.push_back(std::move(word));

    RowGroupMeta group;
    group.row_count = kBatchRows;
    for (const ColumnVector& col : t.values) group.chunks.push_back(WriteChunk(&disk, col));
    t.meta.row_count = kBatchRows;
    t.meta.row_groups.push_back(std::move(group));
    return t;
}

// ReadRows for the column's kind, as a vector; rows null means 0..n-1.
ColumnVector ReadRowsToVector(const ColumnarTable& table, uint32_t column, const uint32_t* rows, uint32_t n, StringArena& arena) {
    const ColumnType& type = table.Meta().columns[column].type;
    ColumnVector got(type);
    switch (PhysicalKindOf(type)) {
        case PhysicalKind::INT64: {
            std::vector<int64_t> v(n);
            table.ReadRows(0, column, rows, n, v.data());
            for (int64_t x : v) got.AppendInt(x);
            break;
        }
        case PhysicalKind::INT128: {
            std::vector<__int128> v(n);
            table.ReadRows(0, column, rows, n, v.data());
            for (__int128 x : v) got.AppendWide(x);
            break;
        }
        case PhysicalKind::DOUBLE: {
            std::vector<double> v(n);
            table.ReadRows(0, column, rows, n, v.data());
            for (double x : v) got.AppendDouble(x);
            break;
        }
        case PhysicalKind::STRING: {
            std::vector<StringRef> v(n);
            table.ReadRows(0, column, rows, n, v.data(), arena);
            for (StringRef s : v) got.AppendString(View(s));
            break;
        }
    }
    return got;
}

// The listed rows of src, or all of them when rows is empty.
ColumnVector RowsOf(const ColumnVector& src, const std::vector<uint32_t>& rows) {
    ColumnVector out(src.Type());
    if (rows.empty()) {
        for (size_t r = 0; r < src.Size(); ++r) AppendRow(src, r, out);
    } else {
        for (uint32_t r : rows) AppendRow(src, r, out);
    }
    return out;
}

// The chunk page indexes a trace file lists, in order.
std::vector<uint32_t> TracedPages(const std::string& path, page_id_t first_page) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);  // the header
    std::vector<uint32_t> pages;
    while (std::getline(in, line)) {
        const auto pid = static_cast<page_id_t>(std::stoul(line.substr(line.find(',') + 1)));
        pages.push_back(pid - first_page);
    }
    return pages;
}

// True when no frame of the pool is pinned.
::testing::AssertionResult NothingPinned(const BufferPoolManager& bpm) {
    for (size_t f = 0; f < bpm.GetPoolSize(); ++f) {
        const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
        if (page.GetPinCount() != 0) {
            return ::testing::AssertionFailure() << "frame " << f << " holds page " << page.GetPageId() << " pinned " << page.GetPinCount() << " times";
        }
    }
    return ::testing::AssertionSuccess();
}

// Writes value into page's `bits` bits at bit position bit, one at a time.
void PutBits(char* page, size_t bit, uint32_t bits, uint64_t value) {
    for (uint32_t i = 0; i < bits; ++i) {
        const size_t b = bit + i;
        const auto one = static_cast<char>(1 << (b % 8));
        page[b / 8] = ((value >> i) & 1) != 0 ? static_cast<char>(page[b / 8] | one) : static_cast<char>(page[b / 8] & ~one);
    }
}

// The bit where data page p's packed values start, past its header and NULL bits.
size_t PackedBase(const EncodedChunk& chunk, uint32_t p) {
    const ColumnarPageHeader h = HeaderOf(chunk, chunk.meta.dict_page_count + p);
    const size_t null_bytes = (h.flags & kPageHasNulls) != 0 ? (h.value_count + 7) / 8 : 0;
    return (kPageHeaderSize + null_bytes) * 8;
}

// Overwrites the code at row with code, at its page's bit width.
void SetCode(EncodedChunk& chunk, uint32_t row, uint64_t code) {
    const auto& firsts = chunk.meta.page_first_rows;
    const auto p = static_cast<uint32_t>(std::upper_bound(firsts.begin(), firsts.end(), row) - firsts.begin() - 1);
    const uint32_t index = chunk.meta.dict_page_count + p;
    const uint32_t bits = HeaderOf(chunk, index).bit_width;
    char* page = chunk.pages.data() + static_cast<size_t>(index) * PAGE_SIZE;
    PutBits(page, PackedBase(chunk, p) + static_cast<size_t>(row - firsts[p]) * bits, bits, code);
}

// Rewrites a one-page DICTIONARY chunk's codes at `bits` bits each.
void RepackCodes(EncodedChunk& chunk, uint32_t bits, const std::vector<uint32_t>& codes) {
    ASSERT_EQ(chunk.meta.page_first_rows.size(), 1u);
    const uint32_t index = chunk.meta.dict_page_count;
    char* page = chunk.pages.data() + static_cast<size_t>(index) * PAGE_SIZE;
    ColumnarPageHeader h = HeaderOf(chunk, index);
    h.bit_width = static_cast<uint8_t>(bits);
    std::memcpy(page, &h, sizeof(h));
    const size_t base = PackedBase(chunk, 0);
    std::memset(page + base / 8, 0, PAGE_SIZE - base / 8);
    for (size_t i = 0; i < codes.size(); ++i) PutBits(page, base + i * bits, bits, codes[i]);
}

// The codes of rows 0..n-1, asked for by row.
std::vector<uint32_t> CodesByRow(const EncodedChunk& chunk, uint32_t n) {
    std::vector<uint32_t> rows(n);
    std::iota(rows.begin(), rows.end(), 0u);
    std::vector<uint32_t> out(n);
    CountingPages pages(chunk, true);
    DecodeCodes(chunk.meta, pages, rows.data(), n, out.data());
    return out;
}

// The codes of rows 0..n-1, read as one run.
std::vector<uint32_t> CodesAsRun(const EncodedChunk& chunk, uint32_t n) {
    std::vector<uint32_t> out(n);
    CountingPages pages(chunk, true);
    DecodeCodes(chunk.meta, pages, nullptr, n, out.data());
    return out;
}

// Run lengths up to usable: the first eight-row steps, around each page start,
// and each of the last 17 rows of the first page and of the run.
std::vector<uint32_t> RunEnds(const ChunkMeta& meta, uint32_t usable) {
    std::set<uint32_t> ends = {1, 7, 8, 9, 15, 16, 17, 63, 64, 65};
    for (size_t p = 1; p < meta.page_first_rows.size(); ++p) {
        for (uint32_t r : {meta.page_first_rows[p] - 1, meta.page_first_rows[p], meta.page_first_rows[p] + 1}) ends.insert(r);
    }
    const uint32_t first_end = meta.page_first_rows.size() > 1 ? meta.page_first_rows[1] : meta.value_count;
    for (uint32_t back = 0; back <= 16; ++back) {
        if (first_end > back) ends.insert(first_end - back);
        if (usable > back) ends.insert(usable - back);
    }
    std::vector<uint32_t> out;
    for (uint32_t n : ends) {
        if (n >= 1 && n <= usable) out.push_back(n);
    }
    return out;
}

// The thrown text for a code past the dictionary.
std::string PastText(uint64_t code) {
    return "damaged column page: dictionary code " + std::to_string(code) + " past the dictionary";
}

// bad lists (row, code) pairs, ascending by row, forged over clean codes.
// A run reports the first, a row its own; the rest read clean.
void ExpectCodesPast(const EncodedChunk& chunk, const std::vector<uint32_t>& clean, const std::vector<std::pair<uint32_t, uint64_t>>& bad) {
    const auto n = static_cast<uint32_t>(clean.size());
    std::vector<uint32_t> out(n);
    {
        CountingPages pages(chunk, true);
        EXPECT_EQ(ThrownText([&] { DecodeCodes(chunk.meta, pages, nullptr, n, out.data()); }), PastText(bad[0].second)) << "codes as a run";
        EXPECT_EQ(ThrownText([&] { DecodeRowsDiscard(chunk.meta, pages, ColumnType::BigInt(), nullptr, n); }), PastText(bad[0].second)) << "values as a run";
    }
    for (const auto& b : bad) {
        CountingPages pages(chunk, true);
        EXPECT_EQ(ThrownText([&] { DecodeCodes(chunk.meta, pages, &b.first, 1, out.data()); }), PastText(b.second)) << "row " << b.first;
    }

    // A run that stops just before the first one, and every other row, read clean.
    const uint32_t before = bad[0].first;
    EXPECT_EQ(CodesAsRun(chunk, before), std::vector<uint32_t>(clean.begin(), clean.begin() + before)) << "run of " << before;
    std::vector<uint32_t> others;
    for (uint32_t r = 0; r < n; ++r) {
        if (std::none_of(bad.begin(), bad.end(), [&](const auto& b) { return b.first == r; })) others.push_back(r);
    }
    std::vector<uint32_t> got(others.size());
    CountingPages pages(chunk, true);
    DecodeCodes(chunk.meta, pages, others.data(), static_cast<uint32_t>(others.size()), got.data());
    for (size_t k = 0; k < others.size(); ++k) ASSERT_EQ(got[k], clean[others[k]]) << "row " << others[k];
}

// n BIGINT rows over d distinct values, each one used, the rest random.
// With null_last, the last row is NULL.
ColumnVector CodedInts(uint32_t n, uint32_t d, bool null_last, std::mt19937_64& rng) {
    ColumnVector v(ColumnType::BigInt());
    for (uint32_t r = 0; r < n; ++r) {
        if (null_last && r + 1 == n) {
            v.AppendNull();
            break;
        }
        const uint32_t k = r < d ? r : static_cast<uint32_t>(rng() % d);
        v.AppendInt(static_cast<int64_t>(k) * 1000003);
    }
    return v;
}

}  // namespace

TEST(EncodingRowsTest, DecodeRowsEqualsDecodeChunk) {
    std::mt19937_64 rng(2026);
    std::set<std::pair<int, int>> covered;  // (kind, encoding) seen on several pages, or CONSTANT
    for (const auto& type : EveryType()) {
        const PhysicalKind kind = PhysicalKindOf(type);
        for (size_t n : {1u, 2047u, 65536u}) {
            for (Shape shape : {Shape::RANDOM, Shape::FEW, Shape::NEAR, Shape::CONSTANT}) {
                if (shape == Shape::NEAR && kind != PhysicalKind::INT128) continue;
                const ColumnVector v = MakeVector(type, n, shape, rng);
                for (Encoding e : kAllEncodings) {
                    const auto chunk = TryEncodeChunk(v, e);
                    if (!chunk) continue;
                    SCOPED_TRACE(ColumnTypeName(type) + " n=" + std::to_string(n) + " " + ShapeName(shape) +
                                 " encoding " + std::to_string(static_cast<int>(e)));
                    ExpectDecodeRowsMatches(*chunk, type, rng);
                    if (e == Encoding::CONSTANT || chunk->meta.page_count - chunk->meta.dict_page_count > 1) {
                        covered.insert({static_cast<int>(kind), static_cast<int>(e)});
                    }
                }
            }
        }
    }

    // Each kind with each encoding that applies to it, CONSTANT aside, spans several data pages.
    const auto pair = [](PhysicalKind k, Encoding e) { return std::make_pair(static_cast<int>(k), static_cast<int>(e)); };
    const std::set<std::pair<int, int>> want = {
        pair(PhysicalKind::INT64, Encoding::CONSTANT),  pair(PhysicalKind::INT64, Encoding::PLAIN),
        pair(PhysicalKind::INT64, Encoding::BITPACK),   pair(PhysicalKind::INT64, Encoding::DICTIONARY),
        pair(PhysicalKind::INT128, Encoding::CONSTANT), pair(PhysicalKind::INT128, Encoding::PLAIN),
        pair(PhysicalKind::INT128, Encoding::BITPACK),  pair(PhysicalKind::INT128, Encoding::DICTIONARY),
        pair(PhysicalKind::DOUBLE, Encoding::CONSTANT), pair(PhysicalKind::DOUBLE, Encoding::PLAIN),
        pair(PhysicalKind::DOUBLE, Encoding::DICTIONARY),
        pair(PhysicalKind::STRING, Encoding::CONSTANT), pair(PhysicalKind::STRING, Encoding::PLAIN),
        pair(PhysicalKind::STRING, Encoding::DICTIONARY),
    };
    EXPECT_EQ(covered, want);
}

TEST(EncodingRowsTest, DecodeRowsEveryBitWidth) {
    std::mt19937_64 rng(64);
    for (uint32_t w = 0; w <= 64; ++w) {
        SCOPED_TRACE("width " + std::to_string(w));
        const uint64_t mask = w == 64 ? ~uint64_t{0} : (uint64_t{1} << w) - 1;
        const int64_t lo = w == 0 ? 42 : (w == 64 ? INT64_MIN : -static_cast<int64_t>(mask / 2) - 1);
        const auto hi = static_cast<int64_t>(static_cast<uint64_t>(lo) + mask);

        // Enough values for several pages at the wider widths.
        ColumnVector v(ColumnType::BigInt());
        v.AppendInt(lo);
        v.AppendInt(hi);
        for (int i = 0; i < 6000; ++i) {
            v.AppendInt(static_cast<int64_t>(static_cast<uint64_t>(lo) + (mask == 0 ? 0 : rng() % mask)));
        }
        const auto chunk = TryEncodeChunk(v, Encoding::BITPACK);
        ASSERT_TRUE(chunk.has_value());
        EXPECT_EQ(HeaderOf(*chunk, 0).bit_width, w);
        ExpectDecodeRowsMatches(*chunk, v.Type(), rng);

        // The same widths for a wide NUMERIC, offset far from zero.
        ColumnVector wide(ColumnType::Numeric(38, 0));
        const __int128 base = -Pow10(30);
        wide.AppendWide(base);
        wide.AppendWide(base + static_cast<__int128>(mask));
        for (int i = 0; i < 1500; ++i) {
            wide.AppendWide(base + static_cast<__int128>(mask == 0 ? 0 : rng() % mask));
        }
        const auto wide_chunk = TryEncodeChunk(wide, Encoding::BITPACK);
        ASSERT_TRUE(wide_chunk.has_value());
        EXPECT_EQ(HeaderOf(*wide_chunk, 0).bit_width, w);
        ExpectDecodeRowsMatches(*wide_chunk, wide.Type(), rng);
    }

    // INT64_MIN and INT64_MAX together, through every encoding that applies.
    ColumnVector extremes(ColumnType::BigInt());
    for (int i = 0; i < 3000; ++i) {
        extremes.AppendInt(i % 3 == 0 ? INT64_MIN : (i % 3 == 1 ? INT64_MAX : 0));
    }
    ColumnVector stamps(ColumnType::Timestamp());
    for (int i = 0; i < 3000; ++i) stamps.AppendInt(i % 2 == 0 ? INT64_MIN : INT64_MAX);
    for (const ColumnVector* v : {&extremes, &stamps}) {
        for (Encoding e : kAllEncodings) {
            const auto chunk = TryEncodeChunk(*v, e);
            if (!chunk) continue;
            SCOPED_TRACE(ColumnTypeName(v->Type()) + " extremes, encoding " + std::to_string(static_cast<int>(e)));
            if (e == Encoding::BITPACK) EXPECT_EQ(HeaderOf(*chunk, 0).bit_width, 64);
            ExpectDecodeRowsMatches(*chunk, v->Type(), rng);
        }
    }
}

TEST(EncodingRowsTest, EachPageFetchedOnce) {
    std::mt19937_64 rng(7);
    const std::pair<ColumnType, Shape> cases[] = {
        {ColumnType::BigInt(), Shape::RANDOM},
        {ColumnType::Numeric(38, 6), Shape::NEAR},
        {ColumnType::Double(), Shape::RANDOM},
        {ColumnType::Text(), Shape::RANDOM},
        {ColumnType::Text(), Shape::FEW},
    };
    for (const auto& [type, shape] : cases) {
        const ColumnVector v = MakeVector(type, 65536, shape, rng);
        for (Encoding e : {Encoding::PLAIN, Encoding::BITPACK, Encoding::DICTIONARY}) {
            const auto chunk = TryEncodeChunk(v, e);
            if (!chunk) continue;
            SCOPED_TRACE(ColumnTypeName(type) + " " + ShapeName(shape) + " encoding " + std::to_string(static_cast<int>(e)));
            const ChunkMeta& meta = chunk->meta;
            const uint32_t dict_pages = meta.dict_page_count;
            const auto data_pages = static_cast<uint32_t>(meta.page_first_rows.size());
            ASSERT_GE(data_pages, 4u);

            // Requested rows: the middle of every data page, or of every even one.
            for (bool every_page : {true, false}) {
                std::vector<uint32_t> rows;
                std::vector<bool> holds(data_pages, false);
                for (uint32_t p = 0; p < data_pages; ++p) {
                    if (!every_page && p % 2 == 1) continue;
                    const uint32_t first = meta.page_first_rows[p];
                    const uint32_t end = p + 1 < data_pages ? meta.page_first_rows[p + 1] : meta.value_count;
                    rows.push_back(first + (end - first) / 2);
                    if (end - first > 2) rows.push_back(end - 1);
                    holds[p] = true;
                }
                std::sort(rows.begin(), rows.end());
                const auto n = static_cast<uint32_t>(rows.size());

                StringArena arena;
                CountingPages pages(*chunk);
                (void)DecodeRowsToVector(*chunk, type, rows.data(), n, pages, arena);
                for (uint32_t p = 0; p < data_pages; ++p) {
                    EXPECT_EQ(pages.Pins()[dict_pages + p], holds[p] ? 1u : 0u) << "data page " << p;
                }

                // A dictionary page is read once when it holds an entry in use, else never.
                if (e == Encoding::DICTIONARY) {
                    std::vector<uint32_t> codes(n);
                    CountingPages code_pages(*chunk);
                    DecodeCodes(meta, code_pages, rows.data(), n, codes.data());
                    for (uint32_t j = 0; j < dict_pages; ++j) {
                        EXPECT_EQ(code_pages.Pins()[j], 0u) << "codes read dictionary page " << j;
                        const uint32_t first = meta.dict_page_first_entries[j];
                        const uint32_t end = j + 1 < dict_pages ? meta.dict_page_first_entries[j + 1] : meta.dict_size;
                        const bool used = std::any_of(codes.begin(), codes.end(), [&](uint32_t c) { return c >= first && c < end; });
                        EXPECT_EQ(pages.Pins()[j], used ? 1u : 0u) << "dictionary page " << j;
                    }
                    for (uint32_t p = 0; p < data_pages; ++p) {
                        EXPECT_EQ(code_pages.Pins()[dict_pages + p], holds[p] ? 1u : 0u) << "codes, data page " << p;
                    }
                    if (!every_page) {
                        EXPECT_LT(pages.TotalPins(), meta.page_count) << "some pages were never needed";
                    }
                }
            }

            // All rows: every page exactly once.
            StringArena arena;
            CountingPages pages(*chunk);
            (void)DecodeRowsToVector(*chunk, type, nullptr, meta.value_count, pages, arena);
            for (uint32_t i = 0; i < meta.page_count; ++i) EXPECT_EQ(pages.Pins()[i], 1u) << "page " << i;

            if (e == Encoding::DICTIONARY && PhysicalKindOf(type) == PhysicalKind::STRING) {
                CountingPages dict_only(*chunk);
                std::vector<StringRef> entries;
                DecodeDictionary(meta, dict_only, type, entries, arena);
                for (uint32_t i = 0; i < meta.page_count; ++i) {
                    EXPECT_EQ(dict_only.Pins()[i], i < dict_pages ? 1u : 0u) << "DecodeDictionary, page " << i;
                }
            }
        }
    }
}

TEST(EncodingRowsTest, CodesAndDictionaryRebuildValues) {
    std::mt19937_64 rng(11);
    const std::pair<ColumnType, Shape> string_cases[] = {
        {ColumnType::Text(), Shape::FEW},
        {ColumnType::Text(), Shape::RANDOM},
        {ColumnType::Varchar(25), Shape::FEW},
    };
    for (const auto& [type, shape] : string_cases) {
        SCOPED_TRACE(ColumnTypeName(type) + " " + ShapeName(shape));
        const ColumnVector v = MakeVector(type, 20000, shape, rng);
        const auto chunk = TryEncodeChunk(v, Encoding::DICTIONARY);
        ASSERT_TRUE(chunk.has_value());
        const uint32_t count = chunk->meta.value_count;
        const ColumnVector all = DecodeWhole(*chunk, type);

        StringArena arena;
        std::vector<StringRef> entries;
        std::vector<uint32_t> codes(count);
        {
            CountingPages pages(*chunk, true);
            DecodeDictionary(chunk->meta, pages, type, entries, arena);
            DecodeCodes(chunk->meta, pages, nullptr, count, codes.data());
        }
        ASSERT_EQ(entries.size(), chunk->meta.dict_size);
        std::set<std::string> distinct;
        for (StringRef s : entries) distinct.emplace(View(s));
        EXPECT_EQ(distinct.size(), entries.size()) << "entries are distinct";

        for (uint32_t i = 0; i < count; ++i) {
            ASSERT_LT(codes[i], entries.size());
            ASSERT_EQ(View(entries[codes[i]]), all.GetString(i)) << "row " << i;
        }

        // A subset's codes are the same rows' codes from the whole decode.
        const std::vector<uint32_t> rows = RandomSubset(count, 0.05, rng);
        std::vector<uint32_t> some(rows.size());
        CountingPages pages(*chunk);
        DecodeCodes(chunk->meta, pages, rows.data(), static_cast<uint32_t>(rows.size()), some.data());
        for (size_t k = 0; k < rows.size(); ++k) EXPECT_EQ(some[k], codes[rows[k]]) << "row " << rows[k];

        // DecodeDictionary replaces what out held.
        std::vector<StringRef> again(3);
        DecodeDictionary(chunk->meta, pages, type, again, arena);
        EXPECT_EQ(again.size(), entries.size());
    }

    // Numeric dictionaries have codes too: equal codes mean equal values.
    for (const ColumnType& type : {ColumnType::BigInt(), ColumnType::Numeric(38, 6), ColumnType::Double()}) {
        SCOPED_TRACE(ColumnTypeName(type));
        const ColumnVector v = MakeVector(type, 20000, Shape::FEW, rng);
        const auto chunk = TryEncodeChunk(v, Encoding::DICTIONARY);
        ASSERT_TRUE(chunk.has_value());
        const uint32_t count = chunk->meta.value_count;
        const ColumnVector all = DecodeWhole(*chunk, type);

        std::vector<uint32_t> codes(count);
        CountingPages pages(*chunk);
        DecodeCodes(chunk->meta, pages, nullptr, count, codes.data());
        std::vector<int64_t> first_row(chunk->meta.dict_size, -1);
        for (uint32_t i = 0; i < count; ++i) {
            ASSERT_LT(codes[i], chunk->meta.dict_size);
            if (first_row[codes[i]] < 0) {
                first_row[codes[i]] = i;
                continue;
            }
            ColumnVector a(type), b(type);
            AppendRow(all, static_cast<size_t>(first_row[codes[i]]), a);
            AppendRow(all, i, b);
            ASSERT_TRUE(SameValues(a, b)) << "row " << i;
        }
        EXPECT_TRUE(std::all_of(first_row.begin(), first_row.end(), [](int64_t r) { return r >= 0; })) << "every entry used";

        std::vector<StringRef> entries;
        StringArena arena;
        EXPECT_FALSE(ThrownText([&] { DecodeDictionary(chunk->meta, pages, type, entries, arena); }).empty())
            << "DecodeDictionary takes string chunks only";
    }

    // Codes and the dictionary need a DICTIONARY chunk.
    const ColumnVector text = MakeVector(ColumnType::Text(), 500, Shape::FEW, rng);
    const auto plain = TryEncodeChunk(text, Encoding::PLAIN);
    ASSERT_TRUE(plain.has_value());
    CountingPages pages(*plain);
    std::vector<uint32_t> codes(text.Size());
    std::vector<StringRef> entries;
    StringArena arena;
    EXPECT_FALSE(ThrownText([&] { DecodeCodes(plain->meta, pages, nullptr, 500, codes.data()); }).empty());
    EXPECT_FALSE(ThrownText([&] { DecodeDictionary(plain->meta, pages, ColumnType::Text(), entries, arena); }).empty());
    EXPECT_EQ(pages.TotalPins(), 0u);
}

TEST(EncodingRowsTest, LongAndMultibyteStrings) {
    // Long values, 2- to 4-byte UTF-8 and empty strings, several of each.
    const std::string two = "\xC3\xA9";            // e acute
    const std::string three = "\xE2\x82\xAC";      // euro sign
    const std::string four = "\xF0\x9F\x98\x80";   // grinning face
    std::vector<std::string> kinds = {"", "a", two, three, four, two + "x" + three + four + "", "plain ascii"};
    for (int i = 0; i < 6; ++i) {
        std::string long_value(8000, static_cast<char>('A' + i));
        kinds.push_back(long_value);
    }
    std::string emoji_run;
    for (int i = 0; i < 2000; ++i) emoji_run += (i % 3 == 0 ? four : (i % 3 == 1 ? three + "b" : two + "cd"));
    kinds.push_back(emoji_run.substr(0, 8000));
    kinds.push_back(std::string(kMaxValueBytes, 'z'));

    std::vector<std::string> values;
    for (int i = 0; i < 400; ++i) values.push_back(kinds[(i * 7 + i / 13) % kinds.size()]);
    ColumnVector v(ColumnType::Text());
    for (const auto& s : values) v.AppendString(s);

    std::mt19937_64 rng(5);
    for (Encoding e : {Encoding::PLAIN, Encoding::DICTIONARY}) {
        SCOPED_TRACE("encoding " + std::to_string(static_cast<int>(e)));
        StringArena arena;
        const auto n = static_cast<uint32_t>(values.size());
        std::vector<StringRef> all(n);
        const std::vector<uint32_t> rows = RandomSubset(n, 0.2, rng);
        std::vector<StringRef> some(rows.size());
        std::vector<StringRef> entries;
        {
            auto chunk = std::make_unique<EncodedChunk>(*TryEncodeChunk(v, e));
            ASSERT_GE(chunk->meta.page_count, 8u);
            CountingPages pages(*chunk, true);
            DecodeRows(chunk->meta, pages, ColumnType::Text(), nullptr, n, all.data(), arena);
            DecodeRows(chunk->meta, pages, ColumnType::Text(), rows.data(), static_cast<uint32_t>(rows.size()), some.data(), arena);
            if (e == Encoding::DICTIONARY) DecodeDictionary(chunk->meta, pages, ColumnType::Text(), entries, arena);
        }
        // Every page is unpinned, poisoned and freed; the refs still read their bytes.
        for (uint32_t i = 0; i < n; ++i) ASSERT_EQ(View(all[i]), values[i]) << "row " << i;
        for (size_t k = 0; k < rows.size(); ++k) ASSERT_EQ(View(some[k]), values[rows[k]]) << "row " << rows[k];
        if (e == Encoding::DICTIONARY) {
            std::set<std::string> want(kinds.begin(), kinds.end());
            std::set<std::string> got;
            for (StringRef s : entries) got.emplace(View(s));
            EXPECT_EQ(got, want);
        }
    }

    // A CONSTANT chunk's value is copied too.
    ColumnVector same(ColumnType::Text());
    for (int i = 0; i < 50; ++i) same.AppendString(emoji_run.substr(0, 8000));
    StringArena arena;
    std::vector<StringRef> out(50);
    {
        auto chunk = std::make_unique<EncodedChunk>(*TryEncodeChunk(same, Encoding::CONSTANT));
        CountingPages pages(*chunk, true);
        DecodeRows(chunk->meta, pages, ColumnType::Text(), nullptr, 50, out.data(), arena);
    }
    for (StringRef s : out) EXPECT_EQ(View(s), emoji_run.substr(0, 8000));
}

// Big values come back through DecodeRows, copied before their pages are unpinned.
// Their pages are pinned one at a time beside the data page, never batched.
TEST(EncodingRowsTest, BigValuesDecodeRows) {
    std::mt19937_64 rng(77);
    const auto letters = [&](size_t n) {
        std::string s(n, ' ');
        for (char& c : s) c = static_cast<char>('a' + rng() % 26);
        return s;
    };
    std::vector<std::string> values;
    for (int i = 0; i < 2000; ++i) {
        const bool big = i % 61 == 0 || (i >= 1000 && i < 1004);  // four big values in a row too
        values.push_back(big ? letters(8156 + rng() % 30000) : RandomString(300, rng));
    }
    ColumnVector v(ColumnType::Text());
    for (const auto& s : values) v.AppendString(s);
    const EncodedChunk chunk = EncodeChunk(v);
    ASSERT_EQ(chunk.meta.encoding, Encoding::PLAIN);
    ASSERT_GE(chunk.meta.big_page_count, 37u);  // 37 big values, each on at least one page
    const ChunkMeta& meta = chunk.meta;
    const auto n = static_cast<uint32_t>(values.size());
    ExpectDecodeRowsMatches(chunk, ColumnType::Text(), rng);

    // Every page read once, only data pages listed, copies outliving the poisoned pages.
    StringArena arena;
    std::vector<StringRef> all(n);
    const std::vector<uint32_t> rows = RandomSubset(n, 0.3, rng);
    std::vector<StringRef> some(rows.size());
    {
        CountingPages pages(chunk, true);
        DecodeRows(meta, pages, ColumnType::Text(), nullptr, n, all.data(), arena);
        for (uint32_t i = 0; i < meta.page_count; ++i) EXPECT_EQ(pages.Pins()[i], 1u) << "page " << i;
        EXPECT_EQ(pages.Expected().size(), meta.page_first_rows.size());
        DecodeRows(meta, pages, ColumnType::Text(), rows.data(), static_cast<uint32_t>(rows.size()), some.data(), arena);
    }
    for (uint32_t i = 0; i < n; ++i) ASSERT_EQ(View(all[i]), values[i]) << "row " << i;
    for (size_t k = 0; k < rows.size(); ++k) ASSERT_EQ(View(some[k]), values[rows[k]]) << "row " << rows[k];

    // A forged reference on the first data page is refused, leaving nothing pinned.
    EncodedChunk forged = chunk;
    char* page = forged.pages.data();
    ColumnarPageHeader h;
    std::memcpy(&h, page, sizeof(h));
    ASSERT_EQ(h.flags, kPageBigValues);
    uint16_t slot0 = 0;
    std::memcpy(&slot0, page + kPageHeaderSize + (h.value_count + 7) / 8, sizeof(slot0));
    const BigValueRef outside{0, 9000};  // page 0 is the data page itself
    std::memcpy(page + slot0, &outside, sizeof(outside));
    ExpectRowsDamaged(forged, ColumnType::Text(), 0);

    // A NULL on a page with big values is still refused.
    ColumnVector with_null(ColumnType::Text());
    with_null.AppendString(letters(9000));
    with_null.AppendNull();
    const EncodedChunk null_chunk = EncodeChunk(with_null);
    CountingPages pages(null_chunk);
    EXPECT_EQ(ThrownText([&] { DecodeRowsDiscard(null_chunk.meta, pages, ColumnType::Text(), nullptr, 2); }),
              "damaged column chunk: row 1 is NULL");
}

// Given no NULL array, a NULL row still throws: no caller drops NULLs by accident.
TEST(EncodingRowsTest, NoArrayStillThrows) {
    std::mt19937_64 rng(3);
    for (const ColumnType& type : {ColumnType::BigInt(), ColumnType::Date(), ColumnType::Numeric(38, 6), ColumnType::Double(), ColumnType::Text()}) {
        const ColumnVector values = MakeVector(type, 5000, Shape::FEW, rng);
        ColumnVector v(type);
        for (uint32_t r = 0; r < 5000; ++r) {
            if (r == 3000 || r == 4321) {
                v.AppendNull();
            } else {
                AppendRow(values, r, v);
            }
        }
        for (Encoding e : {Encoding::PLAIN, Encoding::BITPACK, Encoding::DICTIONARY}) {
            const auto chunk = TryEncodeChunk(v, e);
            if (!chunk) continue;
            SCOPED_TRACE(ColumnTypeName(type) + " encoding " + std::to_string(static_cast<int>(e)));
            StringArena arena;
            CountingPages pages(*chunk);
            auto decode = [&](std::vector<uint32_t> rows) {
                return ThrownText([&] {
                    (void)DecodeRowsToVector(*chunk, type, rows.data(), static_cast<uint32_t>(rows.size()), pages, arena);
                });
            };
            EXPECT_EQ(ThrownText([&] { (void)DecodeRowsToVector(*chunk, type, nullptr, 5000, pages, arena); }),
                      "damaged column chunk: row 3000 is NULL");
            EXPECT_EQ(decode({10, 3000}), "damaged column chunk: row 3000 is NULL");
            EXPECT_EQ(decode({4321, 4999}), "damaged column chunk: row 4321 is NULL");

            // Rows around the NULLs still decode.
            const std::vector<uint32_t> fine = {0, 2999, 3001, 4320, 4322, 4999};
            EXPECT_EQ(decode(fine), "");
            EXPECT_TRUE(SameValues(DecodeRowsToVector(*chunk, type, fine.data(), 6, pages, arena), DecodeEach(*chunk, type, fine)));
            EXPECT_TRUE(SameValues(DecodeRowsToVector(*chunk, type, nullptr, 3000, pages, arena),
                                   DecodeEach(*chunk, type, RandomSubset(3000, 1.0, rng))));

            if (e == Encoding::DICTIONARY) {
                std::vector<uint32_t> codes(2);
                const uint32_t rows[] = {1, 4321};
                EXPECT_EQ(ThrownText([&] { DecodeCodes(chunk->meta, pages, rows, 2, codes.data()); }),
                          "damaged column chunk: row 4321 is NULL");
            }
        }

        // An all-NULL chunk is CONSTANT with no value.
        ColumnVector nulls(type);
        for (int i = 0; i < 100; ++i) nulls.AppendNull();
        const auto chunk = TryEncodeChunk(nulls, Encoding::CONSTANT);
        ASSERT_TRUE(chunk.has_value());
        ASSERT_FALSE(chunk->meta.constant.has_value());
        StringArena arena;
        CountingPages pages(*chunk);
        const uint32_t rows[] = {7, 8};
        EXPECT_EQ(ThrownText([&] { (void)DecodeRowsToVector(*chunk, type, rows, 2, pages, arena); }),
                  "damaged column chunk: row 7 is NULL");
        EXPECT_EQ(ThrownText([&] { (void)DecodeRowsToVector(*chunk, type, nullptr, 100, pages, arena); }),
                  "damaged column chunk: row 0 is NULL");
        EXPECT_EQ(ThrownText([&] { (void)DecodeRowsToVector(*chunk, type, nullptr, 0, pages, arena); }), "");
    }
}

// What DecodeRows wrote with a NULL array: each row's flag and raw value as text.
struct DecodedWithNulls {
    std::vector<uint8_t> flags;
    std::vector<std::string> values;  // integers in decimal, doubles as bits, strings as bytes
};

// A wide integer as text.
std::string WideText(__int128 x) {
    return std::to_string(static_cast<int64_t>(x >> 64)) + ":" + std::to_string(static_cast<uint64_t>(x));
}

// A double's bits as text.
std::string BitsText(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return std::to_string(bits);
}

// Runs DecodeRows with a NULL array. Both arrays start as junk,
// so a slot left unwritten shows.
DecodedWithNulls DecodeRowsWithNulls(const ChunkMeta& meta, const ColumnType& type, const uint32_t* rows, uint32_t n, ChunkPages& pages,
                                     StringArena& arena) {
    DecodedWithNulls out;
    out.flags.assign(n, 0xAB);
    switch (PhysicalKindOf(type)) {
        case PhysicalKind::INT64: {
            std::vector<int64_t> v(n, 0x5A5A5A5A5ALL);
            DecodeRows(meta, pages, type, rows, n, v.data(), out.flags.data());
            for (int64_t x : v) out.values.push_back(std::to_string(x));
            break;
        }
        case PhysicalKind::INT128: {
            std::vector<__int128> v(n, static_cast<__int128>(0x5A5A5A5A5ALL) << 70);
            DecodeRows(meta, pages, type, rows, n, v.data(), out.flags.data());
            for (__int128 x : v) out.values.push_back(WideText(x));
            break;
        }
        case PhysicalKind::DOUBLE: {
            std::vector<double> v(n, -77.25);
            DecodeRows(meta, pages, type, rows, n, v.data(), out.flags.data());
            for (double x : v) out.values.push_back(BitsText(x));
            break;
        }
        case PhysicalKind::STRING: {
            std::vector<StringRef> v(n, StringRef{"junk", 4});
            DecodeRows(meta, pages, type, rows, n, v.data(), arena, out.flags.data());
            for (StringRef s : v) {
                EXPECT_NE(s.data, nullptr) << "a string slot points at nothing";
                out.values.push_back(std::string(View(s)));
            }
            break;
        }
    }
    return out;
}

// Row r of v as DecodeRowsWithNulls shows it.
// A NULL row's placeholder is 0, 0.0 or empty.
std::string ExpectedText(const ColumnVector& v, size_t r) {
    switch (v.Kind()) {
        case PhysicalKind::INT64:  return v.IsNull(r) ? "0" : std::to_string(v.GetInt(r));
        case PhysicalKind::INT128: return WideText(v.IsNull(r) ? 0 : v.GetWide(r));
        case PhysicalKind::DOUBLE: return BitsText(v.IsNull(r) ? 0.0 : v.GetDouble(r));
        case PhysicalKind::STRING: return v.IsNull(r) ? std::string() : std::string(v.GetString(r));
    }
    return {};
}

// Flags and placeholders match v at the listed rows (nullptr: rows 0..n-1).
void ExpectNullDecode(const DecodedWithNulls& got, const ColumnVector& v, const uint32_t* rows, uint32_t n, const std::string& what) {
    ASSERT_EQ(got.flags.size(), n) << what;
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t r = rows != nullptr ? rows[k] : k;
        ASSERT_EQ(got.flags[k], v.IsNull(r) ? 1 : 0) << what << ", row " << r;
        ASSERT_EQ(got.values[k], ExpectedText(v, r)) << what << ", row " << r;
    }
}

// A test chunk's NULL rows: row 0, every seventh row, and the last.
bool NullRow(uint32_t r, uint32_t n) { return r == 0 || r % 7 == 3 || r + 1 == n; }

// n rows of the type, NULLs as NullRow says. Integers sit far from zero (BITPACK
// frames aren't 0), and the first non-NULL string becomes dictionary entry 0.
ColumnVector NullTestVector(const ColumnType& type, uint32_t n) {
    static const char* const kWords[] = {"alpha", "zeta", "", "mid word", "\xC3\xA9p\xC3\xA9\x65"};
    ColumnVector v(type);
    for (uint32_t r = 0; r < n; ++r) {
        if (NullRow(r, n)) {
            v.AppendNull();
            continue;
        }
        switch (PhysicalKindOf(type)) {
            case PhysicalKind::INT64:  v.AppendInt(type.id == ColumnTypeId::DATE ? 9000 + r % 37 : 5000 + static_cast<int64_t>(r % 41)); break;
            case PhysicalKind::INT128: v.AppendWide(-Pow10(30) + static_cast<__int128>(r % 43)); break;
            case PhysicalKind::DOUBLE: v.AppendDouble(static_cast<double>(r % 29) * 0.5 - 3.0); break;
            case PhysicalKind::STRING: v.AppendString(kWords[r % 5]); break;
        }
    }
    return v;
}

// Overwrites every PLAIN fixed-width NULL slot's bytes, so only a real placeholder reads 0.
void ForgeNullSlots(EncodedChunk& chunk, uint32_t width) {
    const ChunkMeta& meta = chunk.meta;
    for (size_t p = 0; p < meta.page_first_rows.size(); ++p) {
        char* page = chunk.pages.data() + (meta.dict_page_count + p) * PAGE_SIZE;
        ColumnarPageHeader h;
        std::memcpy(&h, page, sizeof(h));
        ASSERT_NE(h.flags & kPageHasNulls, 0) << "page " << p << " stores NULL bits";
        const auto* bits = reinterpret_cast<const uint8_t*>(page + kPageHeaderSize);
        char* data = page + kPageHeaderSize + (h.value_count + 7) / 8;
        for (uint32_t i = 0; i < h.value_count; ++i) {
            if (((bits[i >> 3] >> (i & 7)) & 1) != 0) std::memset(data + static_cast<size_t>(i) * width, 0x42, width);
        }
    }
}

// With a NULL array, each encoding writes a flag per row, a placeholder per NULL.
// A BITPACK NULL's frame value and a DICTIONARY NULL's real entry 0 never show.
TEST(EncodingRowsTest, NullArrayForEveryEncoding) {
    constexpr uint32_t kN = 5000;
    std::mt19937_64 rng(31);
    for (const ColumnType& type : {ColumnType::BigInt(), ColumnType::Integer(), ColumnType::Date(), ColumnType::Timestamp(),
                                   ColumnType::Numeric(15, 2), ColumnType::Numeric(38, 6), ColumnType::Double(), ColumnType::Text()}) {
        const ColumnVector v = NullTestVector(type, kN);
        const bool integer = PhysicalKindOf(type) == PhysicalKind::INT64 || PhysicalKindOf(type) == PhysicalKind::INT128;
        for (Encoding e : {Encoding::PLAIN, Encoding::BITPACK, Encoding::DICTIONARY}) {
            std::optional<EncodedChunk> chunk = TryEncodeChunk(v, e);
            if (e == Encoding::BITPACK && !integer) continue;
            ASSERT_TRUE(chunk.has_value()) << ColumnTypeName(type) << " encoding " << static_cast<int>(e);
            SCOPED_TRACE(ColumnTypeName(type) + " encoding " + std::to_string(static_cast<int>(e)));
            ASSERT_EQ(chunk->meta.null_count, v.NullCount());
            if (e == Encoding::BITPACK) {
                // The frame is the page minimum, far from zero.
                const ColumnarPageHeader h = HeaderOf(*chunk, 0);
                int64_t low = 0;
                std::memcpy(&low, h.fields, sizeof(low));
                EXPECT_NE(low, 0) << "the frame value is nonzero";
            }
            if (e == Encoding::PLAIN && PhysicalKindOf(type) != PhysicalKind::STRING) ForgeNullSlots(*chunk, PlainWidth(type));
            if (e == Encoding::DICTIONARY && PhysicalKindOf(type) == PhysicalKind::STRING) {
                CountingPages dict_pages(*chunk);
                StringArena dict_arena;
                std::vector<StringRef> entries;
                DecodeDictionary(chunk->meta, dict_pages, type, entries, dict_arena);
                ASSERT_FALSE(entries.empty());
                EXPECT_EQ(View(entries[0]), "zeta") << "entry 0 is a real value";
            }

            StringArena arena;
            CountingPages pages(*chunk, true);
            ExpectNullDecode(DecodeRowsWithNulls(chunk->meta, type, nullptr, kN, pages, arena), v, nullptr, kN, "every row");
            EXPECT_LE(pages.MaxPins(), 1u);
            ExpectNullDecode(DecodeRowsWithNulls(chunk->meta, type, nullptr, 2501, pages, arena), v, nullptr, 2501, "a prefix");
            for (double rate : {0.01, 0.3}) {
                const std::vector<uint32_t> rows = RandomSubset(kN, rate, rng);
                const auto n = static_cast<uint32_t>(rows.size());
                ExpectNullDecode(DecodeRowsWithNulls(chunk->meta, type, rows.data(), n, pages, arena), v, rows.data(), n,
                                 "rate " + std::to_string(rate));
            }
            // Only NULL rows: a dictionary chunk reads no entry for them.
            const std::vector<uint32_t> only_nulls = {0, 3, 10, 17, kN - 1};
            pages.ResetPins();
            ExpectNullDecode(DecodeRowsWithNulls(chunk->meta, type, only_nulls.data(), 5, pages, arena), v, only_nulls.data(), 5, "only NULLs");
            for (uint32_t d = 0; d < chunk->meta.dict_page_count; ++d) EXPECT_EQ(pages.Pins()[d], 0u) << "dictionary page " << d;

            if (e == Encoding::DICTIONARY) {
                // Codes: a NULL slot holds code 0; the rest point at their values.
                std::vector<uint32_t> codes(kN, 0xABCDu);
                std::vector<uint8_t> flags(kN, 0xAB);
                DecodeCodes(chunk->meta, pages, nullptr, kN, codes.data(), flags.data());
                const std::vector<uint32_t> rows = RandomSubset(kN, 0.2, rng);
                const auto n = static_cast<uint32_t>(rows.size());
                std::vector<uint32_t> some(n, 0xABCDu);
                std::vector<uint8_t> some_flags(n, 0xAB);
                DecodeCodes(chunk->meta, pages, rows.data(), n, some.data(), some_flags.data());
                const ColumnVector all = DecodeWhole(*chunk, type);
                for (uint32_t r = 0; r < kN; ++r) {
                    ASSERT_EQ(flags[r], v.IsNull(r) ? 1 : 0) << "row " << r;
                    if (v.IsNull(r)) ASSERT_EQ(codes[r], 0u) << "row " << r;
                    ASSERT_LT(codes[r], chunk->meta.dict_size) << "row " << r;
                }
                for (uint32_t k = 0; k < n; ++k) {
                    ASSERT_EQ(some_flags[k], flags[rows[k]]) << "row " << rows[k];
                    ASSERT_EQ(some[k], codes[rows[k]]) << "row " << rows[k];
                }
                ASSERT_TRUE(SameValues(all, v));
            }
        }

        // Every page of a chunk holding a NULL stores NULL bits, even pages without one;
        // a stored chunk with no NULL has none, so its flags come from MarkNulls' clearing.
        constexpr uint32_t kFew = 40000;  // several data pages in every encoding
        for (const bool one_null : {true, false}) {
            ColumnVector few(type);
            for (uint32_t r = 0; r < kFew; ++r) {
                if (one_null && r == 0) {
                    few.AppendNull();
                } else {
                    AppendRow(v, NullRow(r % kN, kN) ? 1 : r % kN, few);
                }
            }
            for (Encoding e : {Encoding::PLAIN, Encoding::BITPACK, Encoding::DICTIONARY}) {
                if (e == Encoding::BITPACK && !integer) continue;
                const std::optional<EncodedChunk> chunk = TryEncodeChunk(few, e);
                ASSERT_TRUE(chunk.has_value());
                ASSERT_GT(chunk->meta.page_first_rows.size(), 1u);
                const std::string what = std::string(one_null ? "one NULL" : "no NULL") + ", encoding " + std::to_string(static_cast<int>(e));
                const uint8_t page_flags = HeaderOf(*chunk, chunk->meta.dict_page_count + 1).flags;
                EXPECT_EQ((page_flags & kPageHasNulls) != 0, one_null) << what << ": the second data page's NULL bits";
                StringArena arena;
                CountingPages pages(*chunk);
                ExpectNullDecode(DecodeRowsWithNulls(chunk->meta, type, nullptr, kFew, pages, arena), few, nullptr, kFew, what);
                const std::vector<uint32_t> rows = RandomSubset(kFew, 0.05, rng);
                const auto n = static_cast<uint32_t>(rows.size());
                ExpectNullDecode(DecodeRowsWithNulls(chunk->meta, type, rows.data(), n, pages, arena), few, rows.data(), n, what + ", sparse");
                if (e == Encoding::DICTIONARY) {
                    std::vector<uint32_t> codes(kFew, 0xABCDu);
                    std::vector<uint8_t> flags(kFew, 0xAB);
                    DecodeCodes(chunk->meta, pages, nullptr, kFew, codes.data(), flags.data());
                    for (uint32_t r = 0; r < kFew; ++r) ASSERT_EQ(flags[r], few.IsNull(r) ? 1 : 0) << what << ", row " << r;
                }
            }
        }

        // An all-NULL chunk is CONSTANT with no value: every flag set, every slot a placeholder.
        ColumnVector nulls(type);
        for (int i = 0; i < 100; ++i) nulls.AppendNull();
        const auto constant = TryEncodeChunk(nulls, Encoding::CONSTANT);
        ASSERT_TRUE(constant.has_value());
        ASSERT_FALSE(constant->meta.constant.has_value());
        StringArena arena;
        CountingPages pages(*constant);
        ExpectNullDecode(DecodeRowsWithNulls(constant->meta, type, nullptr, 100, pages, arena), nulls, nullptr, 100, "all NULL");
        const uint32_t two[] = {7, 8};
        ExpectNullDecode(DecodeRowsWithNulls(constant->meta, type, two, 2, pages, arena), nulls, two, 2, "all NULL, two rows");

        // A chunk with no NULL given an array: every flag cleared.
        ColumnVector same(type);
        for (int i = 0; i < 100; ++i) AppendRow(v, 1, same);
        const auto filled = TryEncodeChunk(same, Encoding::CONSTANT);
        ASSERT_TRUE(filled.has_value());
        CountingPages filled_pages(*filled);
        ExpectNullDecode(DecodeRowsWithNulls(filled->meta, type, nullptr, 100, filled_pages, arena), same, nullptr, 100, "no NULLs");
    }
}

TEST(EncodingRowsTest, BadRequestsThrow) {
    std::mt19937_64 rng(9);
    const ColumnVector ints = MakeVector(ColumnType::BigInt(), 3000, Shape::RANDOM, rng);
    const auto chunk = TryEncodeChunk(ints, Encoding::PLAIN);
    ASSERT_TRUE(chunk.has_value());
    CountingPages pages(*chunk);
    StringArena arena;

    // An overload that doesn't match the type's physical kind.
    std::vector<__int128> wides(3);
    std::vector<double> doubles(3);
    std::vector<StringRef> strings(3);
    std::vector<int64_t> out(3000);
    EXPECT_FALSE(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::BigInt(), nullptr, 3, wides.data()); }).empty());
    EXPECT_FALSE(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::BigInt(), nullptr, 3, doubles.data()); }).empty());
    EXPECT_FALSE(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::BigInt(), nullptr, 3, strings.data(), arena); }).empty());
    EXPECT_FALSE(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::Text(), nullptr, 3, out.data()); }).empty());
    EXPECT_FALSE(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::Numeric(38, 2), nullptr, 3, out.data()); }).empty());

    // Rows past the chunk, out of order, or more than it holds.
    const uint32_t past[] = {5, 3000};
    const uint32_t backwards[] = {9, 4};
    EXPECT_EQ(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::BigInt(), past, 2, out.data()); }),
              "row 3000 is past the chunk's 3000 values");
    EXPECT_FALSE(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::BigInt(), backwards, 2, out.data()); }).empty());
    EXPECT_EQ(ThrownText([&] { DecodeRows(chunk->meta, pages, ColumnType::BigInt(), nullptr, 3001, out.data()); }),
              "row 3000 is past the chunk's 3000 values");
    EXPECT_EQ(pages.TotalPins(), 0u) << "a bad request pins nothing";

    // No rows pin nothing; a repeated row reads twice.
    DecodeRows(chunk->meta, pages, ColumnType::BigInt(), nullptr, 0, out.data());
    EXPECT_EQ(pages.TotalPins(), 0u);
    const uint32_t twice[] = {5, 5, 2999};
    DecodeRows(chunk->meta, pages, ColumnType::BigInt(), twice, 3, out.data());
    EXPECT_EQ(out[0], ints.GetInt(5));
    EXPECT_EQ(out[1], ints.GetInt(5));
    EXPECT_EQ(out[2], ints.GetInt(2999));

    // BITPACK on a DOUBLE column is a damaged chunk, as DecodeChunk says.
    ColumnVector widths(ColumnType::BigInt());
    for (int i = 0; i < 100; ++i) widths.AppendInt(i);
    const auto packed = TryEncodeChunk(widths, Encoding::BITPACK);
    ASSERT_TRUE(packed.has_value());
    CountingPages packed_pages(*packed);
    std::vector<double> hundred(100);
    EXPECT_EQ(ThrownText([&] { DecodeRows(packed->meta, packed_pages, ColumnType::Double(), nullptr, 100, hundred.data()); })
                  .rfind("damaged column page", 0),
              0u);
}

TEST(EncodingRowsTest, ColumnarTableReadRowsMatchReadChunk) {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("shilmandb_encoding_rows_" + std::to_string(::getpid()) + ".db"))
                                 .string();
    std::filesystem::remove(path);
    {
        DiskManager disk(path);
        ColumnarTableMeta meta;
        meta.oid = 1;
        meta.name = "orders";
        meta.columns = {{"o_id", 1, ColumnType::BigInt(), false},
                        {"o_price", 2, ColumnType::Numeric(15, 2), false},
                        {"o_big", 3, ColumnType::Numeric(38, 6), false},
                        {"o_rate", 4, ColumnType::Double(), false},
                        {"o_word", 5, ColumnType::Text(), false}};
        constexpr uint32_t kOid = 0, kWord = 4;
        const uint32_t group_rows[] = {9000, 37};
        const char* const words[] = {"alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"};

        std::mt19937_64 rng(42);
        for (uint32_t rows : group_rows) {
            std::vector<ColumnVector> cols;
            for (const ColumnMeta& c : meta.columns) cols.push_back(MakeVector(c.type, rows, Shape::RANDOM, rng));
            cols[kWord] = ColumnVector(ColumnType::Text());
            for (uint32_t r = 0; r < rows; ++r) cols[kWord].AppendString(words[rng() % 7]);
            RowGroupMeta group;
            group.row_count = rows;
            for (const ColumnVector& col : cols) group.chunks.push_back(WriteChunk(&disk, col));
            meta.row_count += rows;
            meta.row_groups.push_back(std::move(group));
        }

        BufferPoolManager bpm(16, &disk, std::make_unique<LRUEvictionPolicy>(16));
        const ColumnarTable table(&bpm, meta);
        StringArena arena;
        for (size_t g = 0; g < table.RowGroupCount(); ++g) {
            const uint32_t rows = table.RowGroupRows(g);
            const std::vector<uint32_t> subset = RandomSubset(rows, 0.1, rng);
            const auto n = static_cast<uint32_t>(subset.size());
            for (uint32_t c = 0; c < meta.columns.size(); ++c) {
                SCOPED_TRACE("group " + std::to_string(g) + " column " + meta.columns[c].name);
                const ColumnType& type = meta.columns[c].type;
                ColumnVector expected(type);
                table.ReadChunk(g, c, expected);
                ColumnVector expected_subset(type);
                for (uint32_t r : subset) AppendRow(expected, r, expected_subset);
                EXPECT_EQ(&table.ChunkAt(g, c), &table.Meta().row_groups[g].chunks[c]);

                for (int pass = 0; pass < 2; ++pass) {
                    const uint32_t* list = pass == 0 ? nullptr : subset.data();
                    const uint32_t count = pass == 0 ? rows : n;
                    ColumnVector got(type);
                    switch (PhysicalKindOf(type)) {
                        case PhysicalKind::INT64: {
                            std::vector<int64_t> v(count);
                            table.ReadRows(g, c, list, count, v.data());
                            for (int64_t x : v) got.AppendInt(x);
                            break;
                        }
                        case PhysicalKind::INT128: {
                            std::vector<__int128> v(count);
                            table.ReadRows(g, c, list, count, v.data());
                            for (__int128 x : v) got.AppendWide(x);
                            break;
                        }
                        case PhysicalKind::DOUBLE: {
                            std::vector<double> v(count);
                            table.ReadRows(g, c, list, count, v.data());
                            for (double x : v) got.AppendDouble(x);
                            break;
                        }
                        case PhysicalKind::STRING: {
                            std::vector<StringRef> v(count);
                            table.ReadRows(g, c, list, count, v.data(), arena);
                            for (StringRef s : v) got.AppendString(View(s));
                            break;
                        }
                    }
                    EXPECT_TRUE(SameValues(got, pass == 0 ? expected : expected_subset)) << "pass " << pass;
                }
            }

            // The big group's word column is a dictionary: its codes index its entries.
            if (g == 0) ASSERT_EQ(table.ChunkAt(g, kWord).encoding, Encoding::DICTIONARY);
            if (table.ChunkAt(g, kWord).encoding != Encoding::DICTIONARY) continue;
            ColumnVector words_read(ColumnType::Text());
            table.ReadChunk(g, kWord, words_read);
            std::vector<StringRef> entries;
            table.ReadDictionary(g, kWord, entries, arena);
            std::vector<uint32_t> codes(n);
            table.ReadCodes(g, kWord, subset.data(), n, codes.data());
            for (uint32_t k = 0; k < n; ++k) {
                ASSERT_LT(codes[k], entries.size());
                EXPECT_EQ(View(entries[codes[k]]), words_read.GetString(subset[k]));
            }
        }

        // The same checks as ReadChunk: group, column and the column's type.
        std::vector<int64_t> ints(4);
        std::vector<StringRef> strings(4);
        std::vector<StringRef> entries;
        EXPECT_EQ(ThrownText([&] { (void)table.ChunkAt(2, 0); }), "orders: no row group 2");
        EXPECT_EQ(ThrownText([&] { (void)table.ChunkAt(0, 9); }), "orders: no column 9");
        EXPECT_EQ(ThrownText([&] { table.ReadRows(2, kOid, nullptr, 4, ints.data()); }), "orders: no row group 2");
        EXPECT_EQ(ThrownText([&] { table.ReadRows(0, 9, nullptr, 4, ints.data()); }), "orders: no column 9");
        EXPECT_EQ(ThrownText([&] { table.ReadRows(0, kWord, nullptr, 4, ints.data()); }).rfind("orders: column o_word is TEXT", 0), 0u);
        EXPECT_EQ(ThrownText([&] { table.ReadRows(0, kOid, nullptr, 4, strings.data(), arena); }).rfind("orders: column o_id is BIGINT", 0), 0u);
        EXPECT_EQ(ThrownText([&] { table.ReadDictionary(0, kOid, entries, arena); }).rfind("orders: column o_id is BIGINT", 0), 0u);
        std::vector<uint32_t> codes(4);
        ASSERT_NE(table.ChunkAt(0, kOid).encoding, Encoding::DICTIONARY);
        ASSERT_NE(table.ChunkAt(1, kWord).encoding, Encoding::DICTIONARY);
        EXPECT_EQ(ThrownText([&] { table.ReadCodes(0, kOid, nullptr, 4, codes.data()); }), "orders: column o_id has no dictionary in row group 0");
        EXPECT_EQ(ThrownText([&] { table.ReadDictionary(1, kWord, entries, arena); }), "orders: column o_word has no dictionary in row group 1");

        // Every read unpinned its pages.
        EXPECT_NO_THROW(bpm.DropAllPages());
    }
    std::filesystem::remove(path);
}

// The damaged pages EncodingTest forges for DecodeChunk, through the new decoders.
TEST(EncodingRowsTest, DamagedPagesThrow) {
    std::mt19937_64 rng(1);

    // A page of the wrong kind.
    const ColumnVector text = MakeVector(ColumnType::Text(), 100, Shape::RANDOM, rng);
    EncodedChunk kind = *TryEncodeChunk(text, Encoding::PLAIN);
    kind.pages[offsetof(ColumnarPageHeader, kind)] = static_cast<char>(PageKind::DICTIONARY);
    ExpectRowsDamaged(kind, text.Type(), 0);

    // A bit width past 64.
    ColumnVector small(ColumnType::BigInt());
    for (int64_t x : {1, 5, 9, 200}) small.AppendInt(x);
    EncodedChunk wide = *TryEncodeChunk(small, Encoding::BITPACK);
    wide.pages[offsetof(ColumnarPageHeader, bit_width)] = 65;
    ExpectRowsDamaged(wide, small.Type(), 1);

    // A value count too big for the page, with and without NULL bits.
    ColumnVector ints(ColumnType::BigInt());
    for (int64_t x : {5, 900, 17, 5, 900, 17, 42, 5, 900, 17}) ints.AppendInt(x);
    ColumnVector words(ColumnType::Text());
    for (const char* w : {"alpha", "bravo", "charlie", "delta", "echo", "alpha", "bravo"}) words.AppendString(w);
    const std::pair<const ColumnVector*, Encoding> cases[] = {
        {&ints, Encoding::PLAIN}, {&words, Encoding::PLAIN}, {&ints, Encoding::BITPACK},
        {&ints, Encoding::DICTIONARY}, {&words, Encoding::DICTIONARY}};
    for (const auto& [values, encoding] : cases) {
        for (bool nulls : {false, true}) {
            SCOPED_TRACE(ColumnTypeName(values->Type()) + " encoding " + std::to_string(static_cast<int>(encoding)) +
                         (nulls ? " with" : " without") + " NULL bits");
            EncodedChunk chunk = *TryEncodeChunk(*values, encoding);
            ASSERT_EQ(chunk.meta.page_first_rows.size(), 1u);
            ForgeHeader(chunk, chunk.meta.dict_page_count, 65535, nulls);
            chunk.meta.value_count = 65535;
            ExpectRowsDamaged(chunk, values->Type(), 65534);
        }
    }

    // 1,010 BIGINTs fit a page alone, but not after their NULL bits.
    ColumnVector longs = DistinctBigInts(1010);
    EncodedChunk crowded = *TryEncodeChunk(longs, Encoding::PLAIN);
    ASSERT_EQ(crowded.meta.page_first_rows.size(), 1u);
    ForgeHeader(crowded, 0, 1010, true);
    ExpectRowsDamaged(crowded, longs.Type(), 1009);

    // A string starting inside the header or the offset table.
    ColumnVector five(ColumnType::Text());
    for (const char* w : {"alpha", "bravo", "charlie", "delta", "echo"}) five.AppendString(w);
    for (uint16_t from : {uint16_t{4}, uint16_t{kPageHeaderSize + 2}}) {
        SCOPED_TRACE("string starts at byte " + std::to_string(from));
        EncodedChunk chunk = *TryEncodeChunk(five, Encoding::PLAIN);
        SetStringOffset(chunk, 0, 0, from);
        ExpectRowsDamaged(chunk, five.Type(), 0);
    }

    // The catalog's page starts disagree with a data page's own header.
    const ColumnVector distinct = DistinctBigInts(1500);
    EncodedChunk shifted = *TryEncodeChunk(distinct, Encoding::PLAIN);
    ASSERT_EQ(shifted.meta.page_first_rows, (std::vector<uint32_t>{0, 1020}));
    shifted.meta.page_first_rows[1] = 1015;
    ExpectRowsDamaged(shifted, distinct.Type(), 1015);

    // The same for a dictionary page; codes never read the dictionary.
    EncodedChunk coded = *TryEncodeChunk(distinct, Encoding::DICTIONARY);
    ASSERT_EQ(coded.meta.dict_page_first_entries, (std::vector<uint32_t>{0, 1020}));
    coded.meta.dict_page_first_entries[1] = 1015;
    ExpectRowsDamaged(coded, distinct.Type(), 1015, false);
}

// A code past the dictionary among many codes, read in bulk and by row.
TEST(EncodingRowsTest, DamagedCodeThrows) {
    ColumnVector ints(ColumnType::BigInt());
    ColumnVector words(ColumnType::Text());
    const char* const five[] = {"alpha", "bravo", "charlie", "delta", "echo"};
    for (int i = 0; i < 3000; ++i) {
        ints.AppendInt((i % 5) * 1000003LL);
        words.AppendString(five[i % 5]);
    }
    constexpr uint32_t kRow = 1234;
    for (const ColumnVector* v : {&ints, &words}) {
        SCOPED_TRACE(ColumnTypeName(v->Type()));
        EncodedChunk chunk = *TryEncodeChunk(*v, Encoding::DICTIONARY);
        const uint32_t data_page = chunk.meta.dict_page_count;
        ASSERT_EQ(chunk.meta.dict_size, 5u);
        ASSERT_EQ(chunk.meta.page_first_rows.size(), 1u) << "one page holds every code";
        ASSERT_EQ(HeaderOf(chunk, data_page).bit_width, 3);

        // Code 7 at kRow: three set bits, each past the 5 entries.
        char* page = chunk.pages.data() + static_cast<size_t>(data_page) * PAGE_SIZE;
        const size_t bit = kPageHeaderSize * 8 + static_cast<size_t>(kRow) * 3;
        for (size_t b = bit; b < bit + 3; ++b) page[b / 8] = static_cast<char>(page[b / 8] | (1 << (b % 8)));

        // Bulk codes first: without its check DecodeRows would index past its tables.
        CountingPages pages(chunk);
        std::vector<uint32_t> codes(3000);
        const std::string bulk = ThrownText([&] { DecodeCodes(chunk.meta, pages, nullptr, 3000, codes.data()); });
        ASSERT_EQ(bulk, "damaged column page: dictionary code 7 past the dictionary");
        ExpectRowsDamaged(chunk, v->Type(), kRow);

        // Rows on either side of it still decode.
        const std::vector<uint32_t> around = {0, kRow - 1, kRow + 1, 2999};
        StringArena arena;
        EXPECT_TRUE(SameValues(DecodeRowsToVector(chunk, v->Type(), around.data(), 4, pages, arena), DecodeEach(chunk, v->Type(), around)));
    }
}

// Codes read as a run equal codes read by row at every width,
// for runs ending anywhere on a page, with and without NULL bits moving them.
TEST(EncodingRowsTest, CodeRunsMatchRowsEveryWidth) {
    std::mt19937_64 rng(16);

    // The writer's widths: none for one entry, then 1 to 16 bits.
    for (uint32_t bits = 0; bits <= 16; ++bits) {
        std::set<uint32_t> sizes = {bits == 0 ? 1u : (1u << (bits - 1)) + 1, 1u << bits};
        for (uint32_t d : sizes) {
            for (bool null_last : {false, true}) {
                SCOPED_TRACE("width " + std::to_string(bits) + ", " + std::to_string(d) + " entries" + (null_last ? ", a NULL last" : ""));
                const uint32_t n = std::min<uint32_t>(65536, std::max<uint32_t>(4 * d, 5000));
                const ColumnVector v = CodedInts(n, d, null_last, rng);
                const EncodedChunk chunk = *TryEncodeChunk(v, Encoding::DICTIONARY);
                ASSERT_EQ(HeaderOf(chunk, chunk.meta.dict_page_count).bit_width, bits);

                const uint32_t usable = null_last ? n - 1 : n;
                const std::vector<uint32_t> by_row = CodesByRow(chunk, usable);
                for (uint32_t end : RunEnds(chunk.meta, usable)) {
                    ASSERT_EQ(CodesAsRun(chunk, end), std::vector<uint32_t>(by_row.begin(), by_row.begin() + end)) << "run of " << end;
                }

                // Values through the codes are DecodeChunk's.
                const ColumnVector whole = DecodeWhole(chunk, v.Type());
                ColumnVector head(v.Type());
                for (uint32_t r = 0; r < usable; ++r) AppendRow(whole, r, head);
                StringArena arena;
                CountingPages pages(chunk, true);
                EXPECT_TRUE(SameValues(DecodeRowsToVector(chunk, v.Type(), nullptr, usable, pages, arena), head));
            }
        }
    }

    // Wider codes than the writer makes, forged on one page, still match.
    const EncodedChunk base = *TryEncodeChunk(CodedInts(1000, 5, false, rng), Encoding::DICTIONARY);
    const std::vector<uint32_t> codes = CodesByRow(base, 1000);
    for (uint32_t bits = 3; bits <= 64; ++bits) {
        SCOPED_TRACE("forged width " + std::to_string(bits));
        EncodedChunk chunk = base;
        RepackCodes(chunk, bits, codes);
        ASSERT_EQ(CodesByRow(chunk, 1000), codes);
        for (uint32_t end : RunEnds(chunk.meta, 1000)) {
            ASSERT_EQ(CodesAsRun(chunk, end), std::vector<uint32_t>(codes.begin(), codes.begin() + end)) << "run of " << end;
        }
    }
}

// BITPACK values read as a run equal those read by row and DecodeChunk's,
// at every width, for runs ending anywhere, with and without NULL bits.
TEST(EncodingRowsTest, PackedRunsMatchRowsEveryWidth) {
    std::mt19937_64 rng(18);
    for (uint32_t w = 0; w <= 64; ++w) {
        const uint64_t mask = w == 64 ? ~uint64_t{0} : (uint64_t{1} << w) - 1;
        for (bool wide : {false, true}) {
            for (bool null_last : {false, true}) {
                SCOPED_TRACE("width " + std::to_string(w) + (wide ? ", wide" : "") + (null_last ? ", a NULL last" : ""));
                const ColumnType type = wide ? ColumnType::Numeric(38, 0) : ColumnType::BigInt();
                const uint32_t n = wide ? 1500 : 3000;

                // The frame sits low for 64-bit values and far from zero for wide ones.
                const int64_t lo = w == 0 ? 42 : (w == 64 ? INT64_MIN : -static_cast<int64_t>(mask / 2) - 1);
                const __int128 wide_lo = -Pow10(30);
                ColumnVector v(type);
                for (uint32_t r = 0; r < n; ++r) {
                    if (null_last && r + 1 == n) {
                        v.AppendNull();
                        break;
                    }
                    const uint64_t offset = r == 0 ? 0 : (r == 1 ? mask : (mask == 0 ? 0 : rng() % mask));
                    if (wide) {
                        v.AppendWide(wide_lo + static_cast<__int128>(offset));
                    } else {
                        v.AppendInt(static_cast<int64_t>(static_cast<uint64_t>(lo) + offset));
                    }
                }
                const EncodedChunk chunk = *TryEncodeChunk(v, Encoding::BITPACK);
                ASSERT_EQ(HeaderOf(chunk, 0).bit_width, w);

                const uint32_t usable = null_last ? n - 1 : n;
                const ColumnVector whole = DecodeWhole(chunk, type);
                std::vector<uint32_t> rows(usable);
                std::iota(rows.begin(), rows.end(), 0u);
                StringArena arena;
                CountingPages pages(chunk, true);
                const ColumnVector by_row = DecodeRowsToVector(chunk, type, rows.data(), usable, pages, arena);
                for (uint32_t r = 0; r < usable; ++r) {
                    ASSERT_TRUE(wide ? by_row.GetWide(r) == whole.GetWide(r) : by_row.GetInt(r) == whole.GetInt(r)) << "row " << r;
                }
                for (uint32_t end : RunEnds(chunk.meta, usable)) {
                    if (wide) {
                        std::vector<__int128> got(end);
                        DecodeRows(chunk.meta, pages, type, nullptr, end, got.data());
                        for (uint32_t r = 0; r < end; ++r) ASSERT_TRUE(got[r] == whole.GetWide(r)) << "run of " << end << ", row " << r;
                    } else {
                        std::vector<int64_t> got(end);
                        DecodeRows(chunk.meta, pages, type, nullptr, end, got.data());
                        for (uint32_t r = 0; r < end; ++r) ASSERT_EQ(got[r], whole.GetInt(r)) << "run of " << end << ", row " << r;
                    }
                }
            }
        }
    }
}

// A code past the dictionary throws its exact text, as a run or by row,
// at every width, early on a page, at its end, or on a later page.
TEST(EncodingRowsTest, CodePastTheDictionaryEveryWidth) {
    std::mt19937_64 rng(17);

    // The writer's widths, one entry past a power of two: top codes are past it.
    for (uint32_t bits = 2; bits <= 16; ++bits) {
        const uint32_t d = (1u << (bits - 1)) + 1;
        const uint32_t n = std::min<uint32_t>(65536, std::max<uint32_t>(4 * d, 5000));
        const EncodedChunk clean = *TryEncodeChunk(CodedInts(n, d, false, rng), Encoding::DICTIONARY);
        ASSERT_EQ(clean.meta.dict_size, d);
        const std::vector<uint32_t> codes = CodesByRow(clean, n);
        const uint64_t top = (uint64_t{1} << bits) - 1;
        const auto& firsts = clean.meta.page_first_rows;
        const uint32_t first_end = firsts.size() > 1 ? firsts[1] : n;

        std::vector<std::vector<std::pair<uint32_t, uint64_t>>> cases = {
            {{100, d}, {200, top}},  // the first one is reported, not the largest
            {{first_end - 1, top}},  // the first page's last code
            {{n - 1, d}},            // the chunk's last code
        };
        if (firsts.size() > 1) cases.push_back({{firsts[1], top}});
        for (const auto& bad : cases) {
            SCOPED_TRACE("width " + std::to_string(bits) + ", row " + std::to_string(bad[0].first));
            EncodedChunk chunk = clean;
            for (const auto& [row, code] : bad) SetCode(chunk, row, code);
            ExpectCodesPast(chunk, codes, bad);
        }
    }

    // One bit for one entry: the chunk claims fewer entries than its codes use.
    ColumnVector two(ColumnType::BigInt());
    for (int r = 0; r < 3000; ++r) two.AppendInt(r == 300 || r == 700 ? 9 : 4);
    EncodedChunk one_bit = *TryEncodeChunk(two, Encoding::DICTIONARY);
    ASSERT_EQ(HeaderOf(one_bit, one_bit.meta.dict_page_count).bit_width, 1);
    const std::vector<uint32_t> two_codes = CodesByRow(one_bit, 3000);
    one_bit.meta.dict_size = 1;
    {
        SCOPED_TRACE("width 1");
        ExpectCodesPast(one_bit, two_codes, {{300, 1}, {700, 1}});
    }

    // Wider codes than the writer makes, forged on one page.
    const EncodedChunk base = *TryEncodeChunk(CodedInts(1000, 5, false, rng), Encoding::DICTIONARY);
    const std::vector<uint32_t> codes = CodesByRow(base, 1000);
    for (uint32_t bits = 17; bits <= 32; ++bits) {
        const uint64_t top = (uint64_t{1} << bits) - 1;
        for (const std::vector<std::pair<uint32_t, uint64_t>>& bad :
             {std::vector<std::pair<uint32_t, uint64_t>>{{100, 5}, {200, top}}, std::vector<std::pair<uint32_t, uint64_t>>{{999, top}}}) {
            SCOPED_TRACE("forged width " + std::to_string(bits) + ", row " + std::to_string(bad[0].first));
            EncodedChunk chunk = base;
            RepackCodes(chunk, bits, codes);
            for (const auto& [row, code] : bad) SetCode(chunk, row, code);
            ExpectCodesPast(chunk, codes, bad);
        }
    }
}

// String offsets that go backwards mid-page, or past the page, are refused.
TEST(EncodingRowsTest, DamagedStringOffsetsThrow) {
    ColumnVector words(ColumnType::Text());
    for (int i = 0; i < 2000; ++i) words.AppendString("word" + std::to_string(i));
    const EncodedChunk clean = *TryEncodeChunk(words, Encoding::PLAIN);
    ASSERT_GE(clean.meta.page_first_rows.size(), 2u);
    const uint32_t on_first_page = clean.meta.page_first_rows[1];
    ASSERT_GT(on_first_page, 10u);

    // Slot 5 ends before it starts.
    EncodedChunk backwards = clean;
    SetStringOffset(backwards, 0, 6, static_cast<uint16_t>(StringOffsetAt(clean, 0, 5) - 1));
    ExpectRowsDamaged(backwards, words.Type(), 5);

    // The first page's last string ends past the page; later pages keep reads in bounds.
    EncodedChunk past = clean;
    SetStringOffset(past, 0, on_first_page, static_cast<uint16_t>(PAGE_SIZE + 100));
    ExpectRowsDamaged(past, words.Type(), on_first_page - 1);

    // The same through a dictionary page.
    EncodedChunk coded = *TryEncodeChunk(words, Encoding::DICTIONARY);
    ASSERT_GE(coded.meta.dict_page_count, 2u);
    SetStringOffset(coded, 0, 6, static_cast<uint16_t>(StringOffsetAt(coded, 0, 5) - 1));
    ExpectRowsDamaged(coded, words.Type(), 5, false);
    CountingPages pages(coded);
    std::vector<StringRef> entries;
    StringArena arena;
    EXPECT_TRUE(IsDamaged(ThrownText([&] { DecodeDictionary(coded.meta, pages, words.Type(), entries, arena); })));
}

// A page holding fewer values than its page list says is refused.
TEST(EncodingRowsTest, PageValueCountMismatchThrows) {
    const ColumnVector distinct = DistinctBigInts(1500);

    // A data page: rows on it, and all rows, are refused.
    EncodedChunk plain = *TryEncodeChunk(distinct, Encoding::PLAIN);
    ASSERT_EQ(plain.meta.page_first_rows, (std::vector<uint32_t>{0, 1020}));
    ForgeHeader(plain, 0, 1019, false);
    ExpectRowsDamaged(plain, distinct.Type(), 5);

    // A page of codes.
    EncodedChunk codes = *TryEncodeChunk(distinct, Encoding::DICTIONARY);
    ASSERT_EQ(codes.meta.page_first_rows.size(), 1u);
    ForgeHeader(codes, codes.meta.dict_page_count, 1499, false);
    ExpectRowsDamaged(codes, distinct.Type(), 5);

    // A dictionary page; row 0 holds entry 0, on the first dictionary page.
    EncodedChunk entries = *TryEncodeChunk(distinct, Encoding::DICTIONARY);
    ASSERT_EQ(entries.meta.dict_page_first_entries, (std::vector<uint32_t>{0, 1020}));
    ForgeHeader(entries, 0, 1019, false);
    ExpectRowsDamaged(entries, distinct.Type(), 0, false);

    // A string dictionary page, through DecodeDictionary too.
    ColumnVector words(ColumnType::Text());
    for (int i = 0; i < 3000; ++i) words.AppendString("entry" + std::to_string(i));
    EncodedChunk text = *TryEncodeChunk(words, Encoding::DICTIONARY);
    ASSERT_GE(text.meta.dict_page_count, 2u);
    ForgeHeader(text, 0, static_cast<uint16_t>(text.meta.dict_page_first_entries[1] - 1), false);
    ExpectRowsDamaged(text, words.Type(), 0, false);
    CountingPages pages(text);
    std::vector<StringRef> out;
    StringArena arena;
    EXPECT_TRUE(IsDamaged(ThrownText([&] { DecodeDictionary(text.meta, pages, words.Type(), out, arena); })));
}

// Broken page lists throw before any pin: bad counts, or values without a page.
TEST(EncodingRowsTest, BrokenPageListThrows) {
    const ColumnVector distinct = DistinctBigInts(1500);
    const EncodedChunk plain = *TryEncodeChunk(distinct, Encoding::PLAIN);
    const EncodedChunk coded = *TryEncodeChunk(distinct, Encoding::DICTIONARY);
    ASSERT_EQ(coded.meta.dict_page_count, 2u);
    ASSERT_EQ(coded.meta.page_first_rows.size(), 1u);

    // No data pages for 1,500 values: nothing would be written.
    EncodedChunk no_pages = plain;
    no_pages.meta.page_first_rows.clear();
    no_pages.meta.page_count = 0;
    no_pages.pages.clear();
    ExpectRowsDamaged(no_pages, distinct.Type(), 7);

    // Fewer pages than the lists name.
    EncodedChunk short_count = plain;
    short_count.meta.page_count = 1;
    ExpectRowsDamaged(short_count, distinct.Type(), 1400);

    // A dictionary page list shorter than its page count.
    EncodedChunk lost_list = coded;
    lost_list.meta.dict_page_first_entries.clear();
    ExpectRowsDamaged(lost_list, distinct.Type(), 7);

    // No dictionary pages for 1,500 entries: the data page alone, its codes intact.
    EncodedChunk no_dictionary = coded;
    no_dictionary.pages.erase(no_dictionary.pages.begin(), no_dictionary.pages.begin() + 2 * PAGE_SIZE);
    no_dictionary.meta.dict_page_first_entries.clear();
    no_dictionary.meta.dict_page_count = 0;
    no_dictionary.meta.page_count = 1;
    ExpectRowsDamaged(no_dictionary, distinct.Type(), 7);

    // Page 0 forged to agree with a start of 1: only the begin-at-0 check stops
    // row 0 from reading slot -1, far outside the page.
    EncodedChunk agreeing = plain;
    agreeing.meta.page_first_rows = {1, 1020};
    ColumnarPageHeader h;
    std::memcpy(&h, agreeing.pages.data(), sizeof(h));
    h.first_row = 1;
    h.value_count = 1019;
    std::memcpy(agreeing.pages.data(), &h, sizeof(h));
    ExpectRowsDamaged(agreeing, distinct.Type(), 0);

    // Starts that don't begin at 0, don't rise, or run past the values.
    for (const std::vector<uint32_t>& starts : {std::vector<uint32_t>{1, 1020}, std::vector<uint32_t>{0, 0},
                                                std::vector<uint32_t>{0, 1600}}) {
        SCOPED_TRACE("starts " + std::to_string(starts[0]) + ", " + std::to_string(starts[1]));
        EncodedChunk chunk = plain;
        chunk.meta.page_first_rows = starts;
        ExpectRowsDamaged(chunk, distinct.Type(), 1100);
    }
}

// An encoding byte no decoder knows is refused, not left unwritten.
TEST(EncodingRowsTest, UnknownEncodingThrows) {
    std::mt19937_64 rng(13);
    for (const ColumnType& type : {ColumnType::BigInt(), ColumnType::Numeric(38, 6), ColumnType::Double(), ColumnType::Text()}) {
        SCOPED_TRACE(ColumnTypeName(type));
        const ColumnVector v = MakeVector(type, 3000, Shape::RANDOM, rng);
        EncodedChunk chunk = *TryEncodeChunk(v, Encoding::PLAIN);
        chunk.meta.encoding = static_cast<Encoding>(9);
        ExpectRowsDamaged(chunk, type, 10);
        CountingPages pages(chunk);
        DecodeRowsDiscard(chunk.meta, pages, type, nullptr, 0);  // no rows asked, nothing read
        EXPECT_EQ(pages.TotalPins(), 0u);
    }
}

// The batched readers give the stored values and pin exactly the walk's pages, in order.
TEST(EncodingRowsTest, BatchedReadsMatchThePageWalk) {
    const std::string path = TempPath("batch") + ".db";
    const std::string trace = TempPath("batch_trace") + ".csv";
    std::filesystem::remove(path);
    std::mt19937_64 rng(77);
    {
        DiskManager disk(path);
        const BatchTable t = MakeBatchTable(disk, rng);
        const ChunkMeta& words = t.meta.row_groups[0].chunks[kBatchWord];
        ASSERT_EQ(words.encoding, Encoding::DICTIONARY);
        ASSERT_GT(words.dict_page_count, 2u);

        // Every row, a sparse list skipping pages, a dense list, and a middle band
        std::vector<std::vector<uint32_t>> lists = {{}, RandomSubset(kBatchRows, 0.002, rng), RandomSubset(kBatchRows, 0.3, rng), {}};
        for (uint32_t r = 30000; r < 31500; r += 3) lists[3].push_back(r);

        // A pool with room for full batches, and one whose batches are 4 pages
        const std::pair<bool, size_t> setups[] = {{false, kBatchPool}, {true, kBatchPool}, {false, 8}, {true, 8}};
        for (const auto& [concurrent, frames] : setups) {
            SCOPED_TRACE(std::string(concurrent ? "concurrent" : "plain") + ", " + std::to_string(frames) + " frames");
            BufferPoolManager bpm(frames, &disk, std::make_unique<LRUEvictionPolicy>(frames));
            bpm.SetConcurrent(concurrent);
            const ColumnarTable table(&bpm, t.meta);
            StringArena arena;

            for (uint32_t c = 0; c < t.meta.columns.size(); ++c) {
                const ColumnType& type = t.meta.columns[c].type;
                const ChunkMeta& chunk = table.ChunkAt(0, c);
                const EncodedChunk memory = EncodeChunk(t.values[c]);
                ASSERT_EQ(memory.meta.page_count, chunk.page_count);
                if (c != kBatchWord) ASSERT_GT(chunk.page_count, kPinBatch) << t.meta.columns[c].name;
                for (size_t l = 0; l < lists.size(); ++l) {
                    SCOPED_TRACE(t.meta.columns[c].name + " list " + std::to_string(l));
                    const uint32_t* rows = lists[l].empty() ? nullptr : lists[l].data();
                    const auto n = lists[l].empty() ? kBatchRows : static_cast<uint32_t>(lists[l].size());

                    OrderPages walk(memory);
                    StringArena scratch;
                    (void)DecodeRowsToVector(memory, type, rows, n, walk, scratch);

                    bpm.EnableTracing(trace);
                    const ColumnVector got = ReadRowsToVector(table, c, rows, n, arena);
                    bpm.DisableTracing();
                    EXPECT_TRUE(SameValues(got, RowsOf(t.values[c], lists[l])));
                    EXPECT_EQ(TracedPages(trace, chunk.first_page), walk.Order());
                    EXPECT_TRUE(NothingPinned(bpm));
                }
            }

            // Codes and the dictionary, through the same batches
            const EncodedChunk memory = EncodeChunk(t.values[kBatchWord]);
            for (size_t l = 0; l < lists.size(); ++l) {
                SCOPED_TRACE("codes, list " + std::to_string(l));
                const uint32_t* rows = lists[l].empty() ? nullptr : lists[l].data();
                const auto n = lists[l].empty() ? kBatchRows : static_cast<uint32_t>(lists[l].size());
                OrderPages walk(memory);
                std::vector<uint32_t> want(n), got(n);
                DecodeCodes(memory.meta, walk, rows, n, want.data());
                bpm.EnableTracing(trace);
                table.ReadCodes(0, kBatchWord, rows, n, got.data());
                bpm.DisableTracing();
                EXPECT_EQ(got, want);
                EXPECT_EQ(TracedPages(trace, words.first_page), walk.Order());
            }
            OrderPages walk(memory);
            std::vector<StringRef> want, got;
            StringArena scratch;
            DecodeDictionary(memory.meta, walk, ColumnType::Text(), want, scratch);
            bpm.EnableTracing(trace);
            table.ReadDictionary(0, kBatchWord, got, arena);
            bpm.DisableTracing();
            ASSERT_EQ(got.size(), want.size());
            for (size_t e = 0; e < got.size(); ++e) EXPECT_EQ(View(got[e]), View(want[e])) << "entry " << e;
            EXPECT_EQ(TracedPages(trace, words.first_page), walk.Order());

            EXPECT_TRUE(NothingPinned(bpm));
            EXPECT_NO_THROW(bpm.DropAllPages());
            bpm.SetConcurrent(false);
        }
    }
    std::filesystem::remove(path);
    std::filesystem::remove(trace);
}

// A checksum failure or a NULL partway through a batch throws, leaving no pin.
TEST(EncodingRowsTest, BatchedReadsLeaveNoPinOnRefusal) {
    const std::string path = TempPath("batch_refusal") + ".db";
    std::filesystem::remove(path);
    std::mt19937_64 rng(78);
    {
        DiskManager disk(path);
        const BatchTable t = MakeBatchTable(disk, rng, true);

        // Damage data page 5 of b_id on disk, behind its checksum
        const ChunkMeta& ids = t.meta.row_groups[0].chunks[kBatchId];
        const page_id_t damaged = ids.first_page + ids.dict_page_count + 5;
        std::vector<char> page(PAGE_SIZE);
        disk.ReadPage(damaged, page.data());
        page[100] = static_cast<char>(page[100] ^ 0x5A);
        disk.WritePage(damaged, page.data());

        // The rows on every b_id page but the damaged one
        std::vector<uint32_t> around;
        const uint32_t skip_from = ids.page_first_rows[5], skip_to = ids.page_first_rows[6];
        for (uint32_t r = 0; r < kBatchRows; ++r) {
            if (r < skip_from || r >= skip_to) around.push_back(r);
        }

        for (const bool concurrent : {false, true}) {
            SCOPED_TRACE(concurrent ? "concurrent" : "plain");
            BufferPoolManager bpm(kBatchPool, &disk, std::make_unique<LRUEvictionPolicy>(kBatchPool));
            bpm.SetConcurrent(concurrent);
            const ColumnarTable table(&bpm, t.meta);
            StringArena arena;

            EXPECT_EQ(ThrownText([&] { (void)ReadRowsToVector(table, kBatchId, nullptr, kBatchRows, arena); }),
                      "batch: page " + std::to_string(damaged) + " failed its checksum");
            EXPECT_TRUE(NothingPinned(bpm));
            EXPECT_TRUE(SameValues(ReadRowsToVector(table, kBatchId, around.data(), static_cast<uint32_t>(around.size()), arena),
                                   RowsOf(t.values[kBatchId], around)));

            EXPECT_EQ(ThrownText([&] { (void)ReadRowsToVector(table, kBatchRate, nullptr, kBatchRows, arena); }),
                      "damaged column chunk: row " + std::to_string(kBatchNullRow) + " is NULL");
            EXPECT_TRUE(NothingPinned(bpm));
            EXPECT_NO_THROW(bpm.DropAllPages());
            bpm.SetConcurrent(false);
        }
    }
    std::filesystem::remove(path);
}

// A pool smaller than a batch, or nearly full of pins, still reads every row.
TEST(EncodingRowsTest, BatchedReadsInASmallPool) {
    const std::string path = TempPath("batch_small") + ".db";
    std::filesystem::remove(path);
    std::mt19937_64 rng(79);
    {
        DiskManager disk(path);
        const BatchTable t = MakeBatchTable(disk, rng);
        const ChunkMeta& notes = t.meta.row_groups[0].chunks[kBatchNote];
        const ChunkMeta& ids = t.meta.row_groups[0].chunks[kBatchId];

        for (const bool concurrent : {false, true}) {
            SCOPED_TRACE(concurrent ? "concurrent" : "plain");
            {
                BufferPoolManager bpm(8, &disk, std::make_unique<LRUEvictionPolicy>(8));
                bpm.SetConcurrent(concurrent);
                const ColumnarTable table(&bpm, t.meta);
                StringArena arena;
                for (const uint32_t c : {kBatchId, kBatchWord}) {
                    EXPECT_TRUE(SameValues(ReadRowsToVector(table, c, nullptr, kBatchRows, arena), t.values[c])) << "column " << c;
                }
                EXPECT_TRUE(NothingPinned(bpm));
                bpm.SetConcurrent(false);
            }

            // Two frames free: each batch is a short prefix; the reader takes the rest later
            const size_t frames = 128;
            ASSERT_GT(notes.page_count, frames);
            BufferPoolManager bpm(frames, &disk, std::make_unique<LRUEvictionPolicy>(frames));
            bpm.SetConcurrent(concurrent);
            const ColumnarTable table(&bpm, t.meta);
            StringArena arena;
            for (page_id_t i = 0; i + 2 < frames; ++i) ASSERT_NE(bpm.FetchPage(notes.first_page + i), nullptr);
            EXPECT_TRUE(SameValues(ReadRowsToVector(table, kBatchId, nullptr, kBatchRows, arena), t.values[kBatchId]));

            // No frame at all is today's error
            for (page_id_t i = frames - 2; i < frames; ++i) ASSERT_NE(bpm.FetchPage(notes.first_page + i), nullptr);
            EXPECT_EQ(ThrownText([&] { (void)ReadRowsToVector(table, kBatchId, nullptr, kBatchRows, arena); }),
                      "batch: no free frame for page " + std::to_string(ids.first_page));
            for (page_id_t i = 0; i < frames; ++i) EXPECT_TRUE(bpm.UnpinPage(notes.first_page + i, false));
            EXPECT_TRUE(NothingPinned(bpm));
            EXPECT_NO_THROW(bpm.DropAllPages());
            bpm.SetConcurrent(false);
        }
    }
    std::filesystem::remove(path);
}


// Many workers on a small pool still read:
// their batches together keep to half the pool.
TEST(EncodingRowsTest, BatchedReadsManyWorkersOnASmallPool) {
    constexpr size_t kFrames = 64;
    constexpr unsigned kWorkers = 48;  // one page each fits, two each would not
    const std::string path = TempPath("batch_workers") + ".db";
    std::filesystem::remove(path);
    std::mt19937_64 rng(80);
    {
        DiskManager disk(path);
        const BatchTable t = MakeBatchTable(disk, rng);
        BufferPoolManager bpm(kFrames, &disk, std::make_unique<LRUEvictionPolicy>(kFrames));
        const ColumnarTable table(&bpm, t.meta);
        const uint32_t columns[] = {kBatchId, kBatchWide, kBatchRate};

        std::atomic<int> refused{0}, wrong{0};
        bpm.SetConcurrent(true, kWorkers);
        EXPECT_EQ(bpm.ConcurrentWorkers(), kWorkers);
        std::vector<std::thread> threads;
        for (unsigned w = 0; w < kWorkers; ++w) {
            threads.emplace_back([&, w] {
                StringArena arena;
                for (unsigned round = 0; round < 3; ++round) {
                    const uint32_t c = columns[(w + round) % 3];
                    try {
                        if (!SameValues(ReadRowsToVector(table, c, nullptr, kBatchRows, arena), t.values[c])) wrong.fetch_add(1);
                    } catch (const DatabaseException&) {
                        refused.fetch_add(1);
                    }
                }
            });
        }
        for (auto& thread : threads) thread.join();
        bpm.SetConcurrent(false);

        EXPECT_EQ(bpm.ConcurrentWorkers(), 1u);
        EXPECT_EQ(refused.load(), 0);
        EXPECT_EQ(wrong.load(), 0);
        EXPECT_TRUE(NothingPinned(bpm));
        EXPECT_NO_THROW(bpm.DropAllPages());
    }
    std::filesystem::remove(path);
}

}  // namespace shilmandb
