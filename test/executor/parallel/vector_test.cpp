#include <gtest/gtest.h>
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/vector.hpp"
#include "storage/columnar/string_arena.hpp"
#include "types/column_type.hpp"
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

namespace {

// A string of len bytes that names its index at both ends, so overlaps show.
std::string MakeString(uint32_t i, size_t len) {
    std::string s(len, static_cast<char>('a' + i % 26));
    const std::string tag = std::to_string(i);
    if (len >= 2 * tag.size()) {
        s.replace(0, tag.size(), tag);
        s.replace(len - tag.size(), tag.size(), tag);
    }
    return s;
}

// Counts the refs whose bytes no longer match their original string.
size_t CountMismatches(const std::vector<StringRef>& refs, const std::vector<std::string>& originals) {
    size_t mismatches = 0;
    for (size_t i = 0; i < refs.size(); ++i) {
        if (View(refs[i]) != originals[i]) {
            ++mismatches;
        }
    }
    return mismatches;
}

// Builds a VType by hand for the expected side of a comparison.
VType Expect(Kind kind, TypeId result, uint8_t scale = 0, bool wide = false) {
    VType t;
    t.kind = kind;
    t.scale = scale;
    t.wide = wide;
    t.result = result;
    return t;
}

// A BIGINT vector whose rows [0, n) hold first, first + 1, ...
// Rows in null_rows are NULL with placeholder 0; none leaves the array unused.
Vector Ints(int64_t first, uint32_t n, const std::vector<uint32_t>& null_rows = {}) {
    Vector v(VTypeOf(ColumnType::BigInt()));
    for (uint32_t i = 0; i < n; ++i) v.I64()[i] = first + i;
    if (!null_rows.empty()) {
        uint8_t* nulls = v.MutableNulls();
        for (uint32_t r : null_rows) {
            nulls[r] = 1;
            v.I64()[r] = 0;
        }
    }
    return v;
}

// A store with one column per vector, every vector's rows [0, n) appended.
ColumnStore StoreOf(const std::vector<const Vector*>& columns, uint32_t n) {
    ColumnStore s(columns.size());
    Selection sel;
    sel.SetAll(n);
    for (size_t c = 0; c < columns.size(); ++c) Append(*columns[c], sel, s.columns[c], s.arena);
    s.rows = n;
    return s;
}

// The rows whose flag is set in a buffer; none when it has no array.
std::vector<size_t> NullRows(const ColumnBuffer& b) {
    std::vector<size_t> rows;
    for (size_t r = 0; r < b.nulls.size(); ++r) {
        if (b.nulls[r] != 0) rows.push_back(r);
    }
    return rows;
}

// The rows of a vector's first n that read NULL.
std::vector<uint32_t> NullRows(const Vector& v, uint32_t n) {
    std::vector<uint32_t> rows;
    for (uint32_t r = 0; r < n; ++r) {
        if (v.IsNullAt(r)) rows.push_back(r);
    }
    return rows;
}

}  // namespace

TEST(ParallelVectorTest, StringArenaKeepsBytesUntilClear) {
    StringArena arena;
    std::vector<std::string> originals;
    std::vector<StringRef> refs;
    originals.reserve(10'000);
    refs.reserve(10'000);

    // 9,001 is prime, so the lengths cover every size from 0 to 9,000 bytes.
    size_t total = 0;
    for (uint32_t i = 0; i < 10'000; ++i) {
        originals.push_back(MakeString(i, (i * 7919u) % 9001u));
        refs.push_back(arena.Copy(originals.back()));
        total += originals.back().size();
    }
    EXPECT_EQ(CountMismatches(refs, originals), 0u);
    EXPECT_GE(arena.BytesUsed(), total);

    // A value bigger than a block gets its own, and nothing earlier moves.
    originals.push_back(MakeString(10'000, 100'000));
    refs.push_back(arena.Copy(originals.back()));
    total += originals.back().size();
    EXPECT_EQ(CountMismatches(refs, originals), 0u);
    EXPECT_GE(arena.BytesUsed(), total);

    arena.Clear();
    EXPECT_EQ(arena.BytesUsed(), 0u);
    const StringRef again = arena.Copy("after clear");
    EXPECT_EQ(View(again), "after clear");
    EXPECT_EQ(View(arena.Copy("")), "");
    EXPECT_NE(arena.Copy("").data, nullptr);

    // A later copy that needs a new block leaves the reused first block alone.
    const std::string fill = MakeString(20'000, StringArena::kBlockSize);
    const StringRef full = arena.Copy(fill);
    EXPECT_EQ(View(again), "after clear");
    EXPECT_EQ(View(full), fill);
}

TEST(ParallelVectorTest, StringArenaBytesHeldCountsBlocks) {
    StringArena arena;
    EXPECT_EQ(arena.BytesHeld(), 0u);
    EXPECT_EQ(View(arena.Copy("")), "");
    EXPECT_EQ(arena.BytesHeld(), 0u) << "an empty copy takes no block";

    // One short string takes a whole block; a big value takes exactly its bytes.
    (void)arena.Copy("abc");
    EXPECT_EQ(arena.BytesUsed(), 3u);
    EXPECT_EQ(arena.BytesHeld(), StringArena::kBlockSize);
    const std::string big(100'000, 'b');
    (void)arena.Copy(big);
    EXPECT_EQ(arena.BytesHeld(), StringArena::kBlockSize + big.size());

    // A string that won't fit the rest of the block starts a second one.
    (void)arena.Copy(std::string(StringArena::kBlockSize - 2, 'c'));
    EXPECT_EQ(arena.BytesHeld(), 2 * StringArena::kBlockSize + big.size());

    // Clear keeps the first block only.
    arena.Clear();
    EXPECT_EQ(arena.BytesHeld(), StringArena::kBlockSize);
}

TEST(ParallelVectorTest, VTypeOfCoversEveryStorageType) {
    struct Case {
        ColumnType storage;
        VType expected;
    };
    const std::vector<Case> cases = {
        {ColumnType::Boolean(), Expect(Kind::INTEGER, TypeId::INTEGER)},
        {ColumnType::SmallInt(), Expect(Kind::INTEGER, TypeId::INTEGER)},
        {ColumnType::Integer(), Expect(Kind::INTEGER, TypeId::INTEGER)},
        {ColumnType::BigInt(), Expect(Kind::INTEGER, TypeId::BIGINT)},
        {ColumnType::Numeric(15, 2), Expect(Kind::DECIMAL, TypeId::DECIMAL, 2, false)},
        {ColumnType::Numeric(18, 4), Expect(Kind::DECIMAL, TypeId::DECIMAL, 4, false)},
        {ColumnType::Numeric(19, 0), Expect(Kind::DECIMAL, TypeId::DECIMAL, 0, true)},
        {ColumnType::Numeric(20, 2), Expect(Kind::DECIMAL, TypeId::DECIMAL, 2, true)},
        {ColumnType::Numeric(38, 10), Expect(Kind::DECIMAL, TypeId::DECIMAL, 10, true)},
        {ColumnType::Double(), Expect(Kind::DOUBLE, TypeId::DECIMAL)},
        {ColumnType::Date(), Expect(Kind::DATE, TypeId::DATE)},
        {ColumnType::Timestamp(), Expect(Kind::STRING, TypeId::VARCHAR)},
        {ColumnType::Varchar(25), Expect(Kind::STRING, TypeId::VARCHAR)},
        {ColumnType::Text(), Expect(Kind::STRING, TypeId::VARCHAR)},
    };

    for (const Case& c : cases) {
        SCOPED_TRACE(ColumnTypeName(c.storage));
        const VType got = VTypeOf(c.storage);
        EXPECT_TRUE(got == c.expected);
        EXPECT_EQ(got.kind, c.expected.kind);
        EXPECT_EQ(got.scale, c.expected.scale);
        EXPECT_EQ(got.wide, c.expected.wide);
        EXPECT_EQ(got.result, c.expected.result);

        // Must agree with what the columnar scan hands the executor today.
        EXPECT_EQ(got.result, ExecutorType(c.storage));
        EXPECT_EQ(got.wide, PhysicalKindOf(c.storage) == PhysicalKind::INT128);
    }

    // Every one of the ten storage ids is in the table above.
    std::vector<bool> seen(11, false);
    for (const Case& c : cases) {
        seen[static_cast<size_t>(c.storage.id)] = true;
    }
    for (int id = 1; id <= 10; ++id) {
        EXPECT_TRUE(seen[id]) << "storage id " << id << " has no case";
    }

    EXPECT_FALSE(VTypeOf(ColumnType::Numeric(15, 2)) == VTypeOf(ColumnType::Numeric(20, 2)));
    EXPECT_FALSE(VTypeOf(ColumnType::Numeric(15, 2)) == VTypeOf(ColumnType::Numeric(15, 3)));
    EXPECT_FALSE(VTypeOf(ColumnType::Integer()) == VTypeOf(ColumnType::BigInt()));
}

TEST(ParallelVectorTest, VectorDictionaryAndPlainReadTheSame) {
    StringArena arena;
    const std::vector<StringRef> entries = {arena.Copy("AIR"), arena.Copy("MAIL"), arena.Copy(""),
                                            arena.Copy("REG AIR")};
    const VType text = VTypeOf(ColumnType::Text());
    Vector dict(text);
    Vector plain(text);
    EXPECT_TRUE(dict.Type() == text);

    dict.SetDictionary(&entries);
    EXPECT_TRUE(dict.IsDictionary());
    EXPECT_FALSE(plain.IsDictionary());
    EXPECT_EQ(&dict.Entries(), &entries);

    for (uint32_t row = 0; row < kBatchSize; ++row) {
        const auto code = static_cast<uint32_t>((row * 5 + 1) % entries.size());
        dict.Codes()[row] = code;
        plain.Str()[row] = entries[code];
    }

    size_t mismatches = 0;
    for (uint32_t row = 0; row < kBatchSize; ++row) {
        const uint32_t code = dict.Codes()[row];
        if (View(dict.StrAt(row)) != View(plain.StrAt(row)) || View(dict.StrAt(row)) != View(entries[code])) {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u);

    dict.SetDictionary(nullptr);
    EXPECT_FALSE(dict.IsDictionary());
}

TEST(ParallelVectorTest, SelectionSetAllAndNarrow) {
    Selection sel;
    sel.SetAll(5);
    EXPECT_TRUE(sel.IsAll());
    EXPECT_EQ(sel.Size(), 5u);
    for (uint32_t i = 0; i < 5; ++i) {
        EXPECT_EQ(sel[i], i);
    }

    sel.Data()[0] = 1;
    sel.Data()[1] = 3;
    sel.Resize(2);
    EXPECT_FALSE(sel.IsAll());
    EXPECT_EQ(sel.Size(), 2u);
    EXPECT_EQ(sel[0], 1u);
    EXPECT_EQ(sel[1], 3u);

    // Reset makes every row active and returns dictionary slots to plain form.
    StringArena arena;
    const std::vector<StringRef> entries = {arena.Copy("x")};
    Batch batch;
    batch.slots.emplace_back(VTypeOf(ColumnType::Integer()));
    batch.slots.emplace_back(VTypeOf(ColumnType::Text()));
    batch.slots[1].SetDictionary(&entries);
    batch.sel.Resize(0);
    batch.Reset(7);
    EXPECT_EQ(batch.rows, 7u);
    EXPECT_EQ(batch.Active(), 7u);
    EXPECT_TRUE(batch.sel.IsAll());
    EXPECT_FALSE(batch.slots[1].IsDictionary());
}

TEST(ParallelVectorTest, NullsStartUnused) {
    Vector v(VTypeOf(ColumnType::Integer()));
    EXPECT_FALSE(v.HasNulls());
    EXPECT_EQ(v.Nulls(), nullptr);
    EXPECT_FALSE(v.IsNullAt(0));
    EXPECT_FALSE(v.IsNullAt(kBatchSize - 1));

    // The first use zero-fills a whole batch of flags.
    uint8_t* nulls = v.MutableNulls();
    ASSERT_NE(nulls, nullptr);
    EXPECT_TRUE(v.HasNulls());
    EXPECT_EQ(v.Nulls(), nulls);
    EXPECT_EQ(std::count(nulls, nulls + kBatchSize, uint8_t{0}), static_cast<std::ptrdiff_t>(kBatchSize));
    nulls[3] = 1;
    EXPECT_TRUE(v.IsNullAt(3));
    EXPECT_FALSE(v.IsNullAt(4));

    // A later call keeps the flags already written.
    EXPECT_EQ(v.MutableNulls(), nulls);
    EXPECT_TRUE(v.IsNullAt(3));

    // A copy has flags of its own; a move takes them along.
    Vector copy = v;
    copy.MutableNulls()[5] = 1;
    EXPECT_TRUE(copy.IsNullAt(3));
    EXPECT_TRUE(copy.IsNullAt(5));
    EXPECT_FALSE(v.IsNullAt(5));
    Vector moved = std::move(copy);
    EXPECT_TRUE(moved.IsNullAt(3));
    EXPECT_TRUE(moved.IsNullAt(5));

    // Cleared, no row reads NULL; the next use starts from zeros in the same memory.
    v.ClearNulls();
    EXPECT_FALSE(v.HasNulls());
    EXPECT_EQ(v.Nulls(), nullptr);
    EXPECT_FALSE(v.IsNullAt(3));
    EXPECT_EQ(v.MutableNulls(), nulls);
    EXPECT_FALSE(v.IsNullAt(3));
}

TEST(ParallelVectorTest, ResetClearsNulls) {
    StringArena arena;
    const std::vector<StringRef> entries = {arena.Copy("x")};
    Batch batch;
    batch.slots.emplace_back(VTypeOf(ColumnType::Integer()));
    batch.slots.emplace_back(VTypeOf(ColumnType::Text()));
    batch.slots.emplace_back(VTypeOf(ColumnType::Numeric(20, 2)));
    batch.slots.emplace_back(VTypeOf(ColumnType::Double()));
    batch.Reset(4);
    batch.slots[1].SetDictionary(&entries);
    for (Vector& slot : batch.slots) slot.MutableNulls()[1] = 1;

    batch.Reset(4);
    for (const Vector& slot : batch.slots) {
        EXPECT_FALSE(slot.HasNulls());
        EXPECT_EQ(slot.Nulls(), nullptr);
        EXPECT_FALSE(slot.IsNullAt(1));
    }
}

TEST(ParallelColumnBufferTest, AppendMakesTheArrayOnTheFirstNull) {
    ColumnBuffer buf;
    StringArena arena;
    Selection all;
    all.SetAll(3);

    // No array, or only zeros on the chosen rows: still no array.
    Append(Ints(0, 3), all, buf, arena);
    Vector unused_flags = Ints(10, 4, {3});
    Append(unused_flags, all, buf, arena);
    EXPECT_FALSE(BufferHasNulls(buf));
    EXPECT_TRUE(buf.nulls.empty());

    // The first NULL copied makes the array, zeros for every row before it.
    Selection picked;
    picked.Data()[0] = 1;
    picked.Data()[1] = 3;
    picked.Resize(2);
    Append(unused_flags, picked, buf, arena);
    EXPECT_TRUE(BufferHasNulls(buf));
    ASSERT_EQ(buf.nulls.size(), 8u);
    EXPECT_EQ(NullRows(buf), (std::vector<size_t>{7}));
    EXPECT_EQ(buf.i64[6], 11);
    EXPECT_EQ(buf.i64[7], 0);

    // Rows from a vector with no array add zeros once the array exists.
    Append(Ints(20, 3), all, buf, arena);
    ASSERT_EQ(buf.nulls.size(), 11u);
    EXPECT_EQ(NullRows(buf), (std::vector<size_t>{7}));

    // Cleared, the buffer holds no array again.
    ClearBuffer(buf);
    EXPECT_FALSE(BufferHasNulls(buf));
}

TEST(ParallelColumnBufferTest, DictionaryNullBecomesAnEmptyString) {
    // Code 0 is a real entry, so a NULL row must not carry its text.
    StringArena arena;
    const std::vector<StringRef> entries = {arena.Copy("AIR"), arena.Copy("MAIL")};
    Vector dict(VTypeOf(ColumnType::Text()));
    dict.SetDictionary(&entries);
    dict.Codes()[0] = 1;
    dict.Codes()[1] = 0;  // NULL, placeholder code 0
    dict.Codes()[2] = 0;
    dict.MutableNulls()[1] = 1;

    Selection all;
    all.SetAll(3);
    ColumnBuffer buf;
    StringArena copies;
    Append(dict, all, buf, copies);
    ASSERT_EQ(buf.str.size(), 3u);
    EXPECT_EQ(View(buf.str[0]), "MAIL");
    EXPECT_EQ(View(buf.str[1]), "");
    EXPECT_EQ(View(buf.str[2]), "AIR");
    EXPECT_EQ(NullRows(buf), (std::vector<size_t>{1}));

    Vector plain(VTypeOf(ColumnType::Text()));
    const uint32_t rows[] = {1, 2};
    Gather(dict, rows, 2, plain);
    EXPECT_FALSE(plain.IsDictionary());
    EXPECT_EQ(View(plain.StrAt(0)), "");
    EXPECT_EQ(View(plain.StrAt(1)), "AIR");
    EXPECT_EQ(NullRows(plain, 2), (std::vector<uint32_t>{0}));
}

TEST(ParallelColumnBufferTest, GatherMixesPartsWithAndWithoutNulls) {
    // Three parts, only the middle one with a NULL (its row 1, row 4 overall).
    const Vector a = Ints(0, 3);
    const Vector b = Ints(10, 3, {1});
    const Vector c = Ints(20, 2);
    ColumnStore pa = StoreOf({&a}, 3);
    ColumnStore pb = StoreOf({&b}, 3);
    ColumnStore pc = StoreOf({&c}, 2);
    ColumnStore merged(1);
    AbsorbAll(merged, {ValueArray::I64}, {&pa, &pb, &pc});
    ASSERT_EQ(merged.rows, 8u);
    ASSERT_EQ(merged.columns[0].nulls.size(), 8u);
    EXPECT_EQ(NullRows(merged.columns[0]), (std::vector<size_t>{4}));

    // Rows picked across the parts keep their own flags.
    Vector out(VTypeOf(ColumnType::BigInt()));
    const uint32_t picks[] = {4, 0, 6, 4, 7};
    Gather(merged.columns[0], picks, 5, out);
    EXPECT_EQ(NullRows(out, 5), (std::vector<uint32_t>{0, 3}));
    EXPECT_EQ(out.I64()[1], 0);
    EXPECT_EQ(out.I64()[2], 20);
    EXPECT_EQ(out.I64()[4], 21);

    // Gathering from a buffer with no array leaves no NULL behind.
    const Vector plain = Ints(100, 8);
    ColumnStore no_nulls = StoreOf({&plain}, 8);
    Gather(no_nulls.columns[0], picks, 5, out);
    EXPECT_FALSE(out.HasNulls());
    EXPECT_TRUE(NullRows(out, 5).empty());
    EXPECT_EQ(out.I64()[0], 104);

    // The same between vectors: flags follow the rows, and none follow a vector with none.
    Vector from_vec(VTypeOf(ColumnType::BigInt()));
    const uint32_t row_one[] = {1};
    const uint32_t row_zero[] = {0};
    Gather(b, row_one, 1, from_vec);
    EXPECT_EQ(NullRows(from_vec, 1), (std::vector<uint32_t>{0}));
    Gather(a, row_zero, 1, from_vec);
    EXPECT_FALSE(from_vec.HasNulls());
    EXPECT_EQ(from_vec.I64()[0], 0);
}

TEST(ParallelColumnBufferTest, AbsorbAllKeepsNullsOfOnePart) {
    // Two columns; only the second store has a NULL, in column 0.
    const Vector c0a = Ints(0, 2);
    const Vector c0b = Ints(10, 3, {0, 2});
    const Vector c0c = Ints(20, 2);
    const Vector c1 = Ints(50, 3);
    ColumnStore s1 = StoreOf({&c0a, &c1}, 2);
    ColumnStore s2 = StoreOf({&c0b, &c1}, 3);
    ColumnStore s3 = StoreOf({&c0c, &c1}, 2);
    ColumnStore to(2);
    AbsorbAll(to, {ValueArray::I64, ValueArray::I64}, {&s1, &s2, &s3});
    ASSERT_EQ(to.rows, 7u);
    ASSERT_EQ(to.columns[0].i64.size(), 7u);
    ASSERT_EQ(to.columns[0].nulls.size(), 7u);
    EXPECT_EQ(NullRows(to.columns[0]), (std::vector<size_t>{2, 4}));
    EXPECT_FALSE(BufferHasNulls(to.columns[1]));
    EXPECT_TRUE(s2.columns[0].nulls.empty());

    // A lone store moves whole, flags and all.
    ColumnStore lone = StoreOf({&c0b, &c1}, 3);
    ColumnStore whole(2);
    AbsorbAll(whole, {ValueArray::I64, ValueArray::I64}, {&lone});
    EXPECT_EQ(NullRows(whole.columns[0]), (std::vector<size_t>{0, 2}));
    EXPECT_FALSE(BufferHasNulls(whole.columns[1]));

    // Rows already there without flags get zeros ahead of the NULL part's.
    ColumnStore held = StoreOf({&c0a, &c1}, 2);
    ColumnStore more = StoreOf({&c0b, &c1}, 3);
    AbsorbAll(held, {ValueArray::I64, ValueArray::I64}, {&more});
    ASSERT_EQ(held.columns[0].nulls.size(), 5u);
    EXPECT_EQ(NullRows(held.columns[0]), (std::vector<size_t>{2, 4}));

    // Absorb one store at a time: zeros for the parts with no array, either side.
    ColumnStore first = StoreOf({&c0b, &c1}, 3);
    ColumnStore second = StoreOf({&c0a, &c1}, 2);
    first.Absorb(std::move(second));
    ASSERT_EQ(first.columns[0].nulls.size(), 5u);
    EXPECT_EQ(NullRows(first.columns[0]), (std::vector<size_t>{0, 2}));
    ColumnStore third = StoreOf({&c0a, &c1}, 2);
    ColumnStore fourth = StoreOf({&c0b, &c1}, 3);
    third.Absorb(std::move(fourth));
    ASSERT_EQ(third.columns[0].nulls.size(), 5u);
    EXPECT_EQ(NullRows(third.columns[0]), (std::vector<size_t>{2, 4}));
    EXPECT_FALSE(BufferHasNulls(third.columns[1]));
}

TEST(ParallelColumnBufferTest, CopyRowsAndExtendKeepNullsInLine) {
    const Vector with = Ints(10, 4, {2});
    const Vector without = Ints(0, 3);
    ColumnStore src = StoreOf({&with}, 4);
    ColumnStore dst = StoreOf({&without}, 3);
    StringArena arena;

    // Rows copied from a buffer with flags: zeros first for the rows already there.
    const uint32_t rows[] = {2, 0, 3};
    CopyRows(src.columns[0], ValueArray::I64, rows, 3, dst.columns[0], arena);
    ASSERT_EQ(dst.columns[0].i64.size(), 6u);
    ASSERT_EQ(dst.columns[0].nulls.size(), 6u);
    EXPECT_EQ(NullRows(dst.columns[0]), (std::vector<size_t>{3}));

    // Rows from a buffer with none add zeros.
    ColumnStore plain = StoreOf({&without}, 3);
    const uint32_t plain_rows[] = {0, 2};
    CopyRows(plain.columns[0], ValueArray::I64, plain_rows, 2, dst.columns[0], arena);
    ASSERT_EQ(dst.columns[0].nulls.size(), 8u);
    EXPECT_EQ(NullRows(dst.columns[0]), (std::vector<size_t>{3}));

    // Neither side with flags: still none.
    ColumnBuffer none;
    CopyRows(plain.columns[0], ValueArray::I64, plain_rows, 2, none, arena);
    EXPECT_FALSE(BufferHasNulls(none));

    // Reserve keeps the flags; Extend lines them up whichever side has them.
    Reserve(dst.columns[0], ValueArray::I64, 64);
    EXPECT_EQ(dst.columns[0].nulls.size(), 8u);
    EXPECT_GE(dst.columns[0].nulls.capacity(), 64u);
    ColumnStore tail = StoreOf({&without}, 3);
    Extend(dst.columns[0], std::move(tail.columns[0]));
    ASSERT_EQ(dst.columns[0].nulls.size(), 11u);
    EXPECT_EQ(NullRows(dst.columns[0]), (std::vector<size_t>{3}));
    ColumnStore head = StoreOf({&without}, 3);
    ColumnStore flagged = StoreOf({&with}, 4);
    Extend(head.columns[0], std::move(flagged.columns[0]));
    ASSERT_EQ(head.columns[0].nulls.size(), 7u);
    EXPECT_EQ(NullRows(head.columns[0]), (std::vector<size_t>{5}));
    EXPECT_TRUE(flagged.columns[0].nulls.empty());
}

}  // namespace shilmandb::parallel
