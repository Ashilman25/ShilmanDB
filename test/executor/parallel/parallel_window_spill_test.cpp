#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/sort.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/window.hpp"
#include "executor/parallel/window_walk.hpp"
#include "window_harness.hpp"

namespace shilmandb::parallel {
namespace {

using namespace window_test;

// Everything written as it comes, then only the floors: one worker and eighteen each.
const std::vector<Way> kSpillWays = {{1, 0, 3, 21, 0, 0, true}, {18, 0, 40, 22, 0, 0, true}, {1, 0, 3, 23, 0, 0, false, true}, {18, 0, 40, 24, 0, 0, false, true}};

// A small room on a floor, so that hardly anything else is granted.
constexpr size_t kOneStep = kFloorStepBytes;

// The first n numbers whose rows share a spill partition at levels 0 to `level`, and no two of them one at the next.
std::vector<int32_t> KeysAlike(size_t n, int level) {
    std::vector<int32_t> keys;
    std::array<size_t, kMaxSpillLevel + 1> together{};
    std::set<size_t> next;
    for (int32_t k = 0; keys.size() < n; ++k) {
        const uint64_t hash = detail::FoldKey(0, static_cast<uint64_t>(k));
        bool alike = true;
        for (int l = 0; l <= level && alike; ++l) alike = keys.empty() || SpillPartitionOf(hash, l) == together[static_cast<size_t>(l)];
        if (!alike || !next.insert(SpillPartitionOf(hash, level + 1)).second) continue;
        for (int l = 0; l <= level; ++l) together[static_cast<size_t>(l)] = SpillPartitionOf(hash, l);
        keys.push_back(k);
    }
    return keys;
}

// Adds up a hash of every cell by column, so two runs compare whatever order their rows come in
// and no row is kept. Slot 0 is the row's id.
class Sums : public Sink {
public:
    struct Local : LocalState {
        std::vector<uint64_t> columns;
        uint64_t rows{0};
        uint64_t batches{0};
        uint64_t most_text{0};
    };

    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        l.columns.resize(in.slots.size());
        l.rows += in.Active();
        ++l.batches;
        uint64_t text = 0;
        for (const Vector& v : in.slots) {
            if (v.Type().kind != Kind::STRING) continue;
            for (uint32_t i = 0; i < in.Active(); ++i) {
                const bool again = i > 0 && v.StrAt(in.sel[i]).data == v.StrAt(in.sel[i - 1]).data;
                text += again ? 0 : v.StrAt(in.sel[i]).size;
            }
        }
        l.most_text = std::max(l.most_text, text);
        for (size_t c = 0; c < in.slots.size(); ++c) {
            const Vector& v = in.slots[c];
            uint64_t hash = 0;
            for (uint32_t i = 0; i < in.Active(); ++i) {
                const auto id = static_cast<uint64_t>(in.slots[0].I64()[in.sel[i]]);
                const auto same_text = [&](uint32_t a, uint32_t b) { return !v.IsNullAt(a) && !v.IsNullAt(b) && v.StrAt(a).data == v.StrAt(b).data && v.StrAt(a).size == v.StrAt(b).size; };
                const bool again = i > 0 && v.Type().kind == Kind::STRING && same_text(in.sel[i], in.sel[i - 1]);
                if (!again) hash = CellHash(v, in.sel[i]);
                l.columns[c] += detail::HashMix(detail::HashMix(id + 1) ^ hash);
            }
        }
    }

    void Combine(std::unique_ptr<LocalState> local) override {
        const auto& l = static_cast<Local&>(*local);
        rows += l.rows;
        batches += l.batches;
        most_text = std::max(most_text, l.most_text);
        columns.resize(std::max(columns.size(), l.columns.size()));
        for (size_t c = 0; c < l.columns.size(); ++c) columns[c] += l.columns[c];
    }

    void Finalize(QueryContext&) override {}

    std::vector<uint64_t> columns;
    uint64_t rows{0};
    uint64_t batches{0};
    uint64_t most_text{0};  // the string bytes one batch brought, a string on many rows once

private:
    static uint64_t CellHash(const Vector& v, uint32_t at) {
        if (v.IsNullAt(at)) return detail::kNullKeyBits;
        switch (ArrayOf(v.Type())) {
            case ValueArray::I64: return static_cast<uint64_t>(v.I64()[at]);
            case ValueArray::I128: return detail::WideBits(v.I128()[at]);
            case ValueArray::F64: return test::hand::Bits(v.F64()[at]);
            case ValueArray::STR: return detail::HashBytes(View(v.StrAt(at)));
        }
        return 0;
    }
};

// Keeps the rows, and looks at each batch before it does.
class Watch : public Collect {
public:
    explicit Watch(std::function<void(const Batch&)> look) : look_(std::move(look)) {}
    void Consume(Batch& in, LocalState& local) const override {
        look_(in);
        Collect::Consume(in, local);
    }

private:
    std::function<void(const Batch&)> look_;
};

// How many descriptors this process has open.
size_t OpenDescriptors() {
    std::error_code ec;
    size_t n = 0;
    for (std::filesystem::directory_iterator it("/dev/fd", ec), end; !ec && it != end; it.increment(ec)) ++n;
    return n;
}

// Makes every temp write fail while alive.
class FailWritesScope {
public:
    FailWritesScope() { TempFile::FailWritesForTest(ENOSPC); }
    ~FailWritesScope() { TempFile::FailWritesForTest(0); }
    FailWritesScope(const FailWritesScope&) = delete;
    FailWritesScope& operator=(const FailWritesScope&) = delete;
};

// Keeps a second descriptor on each temp file opened while alive, to damage it through.
class SecondDescriptors {
public:
    SecondDescriptors() {
        TempFile::SetOpenHookForTest([this](const std::string& path) { fds_.push_back(::open(path.c_str(), O_RDWR)); });
    }
    ~SecondDescriptors() {
        TempFile::SetOpenHookForTest(nullptr);
        for (const int fd : fds_) ::close(fd);
    }
    SecondDescriptors(const SecondDescriptors&) = delete;
    SecondDescriptors& operator=(const SecondDescriptors&) = delete;

    // Flips one byte in every 1,000 of the file opened last.
    void DamageLast() const {
        ASSERT_FALSE(fds_.empty());
        const off_t size = ::lseek(fds_.back(), 0, SEEK_END);
        for (off_t at = 500; at < size; at += 1000) {
            char byte = 0;
            ASSERT_EQ(::pread(fds_.back(), &byte, 1, at), 1);
            byte = static_cast<char>(byte ^ 0x40);
            ASSERT_EQ(::pwrite(fds_.back(), &byte, 1, at), 1);
        }
    }
    [[nodiscard]] size_t Opened() const { return fds_.size(); }

private:
    std::vector<int> fds_;
};

class ParallelWindowSpillTest : public ::testing::Test {
protected:
    // The same rows as one worker gives in memory, to the last bit, each way.
    static void ExpectAsInMemory(const HandTable& t, const Window& w, const std::vector<Way>& ways) {
        const auto bits = [](const std::vector<Row>& rows) { return Texts(rows, rows.empty() ? 0 : rows[0].size()); };
        const std::vector<std::string> want = bits(RunWindow(t, w, Way{1}));
        ASSERT_EQ(want.size(), t.rows.size());
        for (const Way& way : ways) {
            const std::vector<std::string> got = bits(RunWindow(t, w, way));
            ASSERT_EQ(got.size(), want.size()) << NameOf(way);
            const auto differ = std::mismatch(got.begin(), got.end(), want.begin());
            EXPECT_TRUE(differ.first == got.end()) << NameOf(way) << "\n     got " << *differ.first << "\nexpected " << *differ.second;
        }
    }

    // The window gives these rows, worked out by hand.
    static Seen ExpectRows(const HandTable& t, const Window& w, const Way& way, const std::vector<Row>& want, MemoryBudget* budget = nullptr) {
        Seen seen;
        EXPECT_EQ(Difference(RunWindow(t, w, way, &seen, budget), want, w.kept.size()), "") << NameOf(way);
        return seen;
    }

    static std::string ErrorOf(const HandTable& t, const Window& w, const Way& way, const std::function<void()>& between = {}) {
        return MessageOf([&] { (void)RunWindow(t, w, way, nullptr, nullptr, between); });
    }
};

// ---- The same answers ----

TEST_F(ParallelWindowSpillTest, SpilledMatchesInMemory) {
    std::vector<Way> ways = kSpillWays;
    ways.push_back({18, 64, 40, 25, 1000, 100, true});         // nothing is cut once it's on disk
    ways.push_back({18, 64, 40, 26, 1000, 100, false, true});  // nor when the floors don't hold it
    ways.push_back({1, 0, 3, 27, 0, 0, true, true, 100, kOneStep});
    const auto order = [](size_t, size_t k) { return k < 2000 ? k / 3 : (k < 2900 ? 700 : k); };
    std::vector<size_t> sizes{5000, 700, 3000};
    sizes.insert(sizes.end(), 300, 3);
    const HandTable t = EveryKind(sizes, order);
    ExpectAsInMemory(t, Window{{1}, {{2, false, true}}, EveryCall(), {0, 1}}, ways);
    ExpectAsInMemory(t, Window{{}, {{2, true, false}}, EveryCall(), {0, 7}}, ways);
    ExpectAsInMemory(t, Window{{7, 6}, {{2, true, true}, {4, false, false}}, EveryCall(), {0}}, ways);  // text and doubles, with NULLs
    Window unordered{{1}, {}, EveryCall(), {0}};
    for (Call& call : unordered.calls) call.order_keys = 0;
    ExpectAsInMemory(t, unordered, ways);
    for (const bool nulls : {false, true}) {
        std::vector<Call> calls;
        for (size_t c = 3; c < 10; ++c) {
            for (const Func f : {Func::COUNT, Func::MIN, Func::MAX}) calls.push_back(Agg(f, {c}, c % 2));
            if (c < 8) calls.push_back(Agg(Func::SUM, {c}, 1));
            if (c < 8) calls.push_back(Agg(Func::AVG, {c}, 0));
        }
        ExpectAsInMemory(Aggregable(nulls), Window{{1}, {{2, true, false}}, calls, {0}}, ways);
        ExpectAsInMemory(Aggregable(nulls), Window{{}, {{2, true, false}}, calls, {0}}, ways);
    }
    // No row at all, and one.
    for (const size_t n : {size_t{0}, size_t{1}}) {
        const HandTable few = EveryKind({n}, order);
        ExpectAsInMemory(few, Window{{1}, {{2, true, false}}, EveryCall(), {0}}, ways);
        ExpectAsInMemory(few, Window{{}, {{2, true, false}}, EveryCall(), {0}}, ways);
    }
}

TEST_F(ParallelWindowSpillTest, OnePartitionBiggerThanMemory) {
    // The worker that walks it can hold 8 MiB, under half of its rows.
    const HandTable t = EveryKind({400000}, [](size_t, size_t k) { return k < 300000 ? k / 3 : (k < 390000 ? 100000 : k); });
    for (const std::vector<size_t>& partition : {std::vector<size_t>{1}, std::vector<size_t>{}}) {
        const Window w{partition, {{2, true, false}}, EveryCall(), {0, 1}};
        Sums want;
        RunInto(t, w, Way{18}, want);
        ASSERT_EQ(want.rows, t.rows.size());
        for (const unsigned threads : {1u, 18u}) {
            const Way way{threads, 0, 40, threads, 0, 0, false, true};
            SCOPED_TRACE(NameOf(way) + (partition.empty() ? ", no partitions" : ""));
            Sums got;
            Seen seen;
            RunInto(t, w, way, got, &seen);
            EXPECT_EQ(got.rows, want.rows);
            EXPECT_EQ(got.columns, want.columns);
            EXPECT_EQ(seen.disk_pieces, 1u);
            EXPECT_EQ(seen.splits, 0u);  // one hash, so parting it would be for nothing
            EXPECT_EQ(seen.spilled_partitions, partition.empty() ? 0u : 1u);
            EXPECT_EQ(seen.partitions, seen.spilled_partitions);
        }
    }
}

// ---- Edges ----

// Calls that read a few rows away, far away, and anywhere in the partition.
std::vector<Call> FarCalls() {
    std::vector<Call> calls = EveryCall();
    for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD}) {
        for (const size_t value : {size_t{3}, size_t{7}}) {
            for (const size_t distance : {size_t{10}, size_t{11}, size_t{8}}) calls.push_back(Call{f, {value, distance}, 1, Func::COUNT, true});
        }
    }
    calls.push_back(Call{WindowFunc::NTH_VALUE, {7, 11}, 1});
    calls.push_back(Call{WindowFunc::LAST_VALUE, {3}, 1});
    calls.push_back(Call{WindowFunc::DENSE_RANK, {}, 0});
    return calls;
}

// EveryKind with the distances 3 and 50 as columns 10 and 11.
HandTable WithDistances(const std::vector<size_t>& sizes, const std::function<size_t(size_t, size_t)>& order) {
    HandTable t = EveryKind(sizes, order);
    t.types.insert(t.types.end(), {kInt, kInt});
    for (Row& row : t.rows) row.insert(row.end(), {I(3), I(50)});
    return t;
}

TEST_F(ParallelWindowSpillTest, EdgesOnDisk) {
    // Blocks of 7 rows: ties of 3, then of 400, then none, and everything a call reads lies some blocks away.
    const HandTable t = WithDistances({1200}, [](size_t, size_t k) { return k < 500 ? k / 3 : (k < 900 ? 300 : k); });
    for (const size_t block_rows : {size_t{7}, size_t{1}}) {
        for (const std::vector<HandKey>& order : {std::vector<HandKey>{{2, true, false}}, std::vector<HandKey>{{7, false, true}, {2, true, false}}}) {
            const Window w{{}, order, FarCalls(), {0, 7}};
            const Seen seen = ExpectRows(t, w, Way{1, 0, 3, 1, 0, 0, true, false, block_rows}, ByHand(t, w));
            EXPECT_EQ(seen.disk_pieces, 1u);
        }
    }

    // Partitions of many sizes in one piece on disk: keys no split parts in time, and long text so that they don't fit.
    const std::vector<int32_t> keys = KeysAlike(6, 1);
    HandTable many = WithDistances({700, 1, 7, 300, 14, 900}, [](size_t p, size_t k) { return p == 3 ? 0 : k / 4; });
    for (Row& row : many.rows) {
        row[1] = I(keys[static_cast<size_t>(row[1].integer_)]);
        if (!row[7].IsNull()) row[7] = S(row[7].varchar_ + std::string(700, 'x'));
    }
    const Window by_p{{1}, {{2, true, false}}, FarCalls(), {0, 1}};
    const std::vector<Row> want = ByHand(many, by_p);
    for (const unsigned threads : {1u, 18u}) {
        const Seen seen = ExpectRows(many, by_p, Way{threads, 0, 40, 2, 0, 0, false, true, 7, kOneStep}, want);
        EXPECT_EQ(seen.spilled_partitions, 1u);
        EXPECT_EQ(seen.splits, 1u);  // it put every row in one part, so there's no second one
        EXPECT_EQ(seen.disk_pieces, 1u);
    }
}

TEST_F(ParallelWindowSpillTest, KeysTieOnEveryPath) {
    // NaNs of different bits, both zeros and NULLs: as a partition key they go to one spill partition from memory
    // and from disk, and as an order key they tie across blocks.
    const Value doubles[] = {D(NaNOf(1)), D(-NaNOf(2)), D(NaNOf(77)), D(-0.0), D(0.0), kNull, D(1.5)};
    std::mt19937 rng(41);
    HandTable t{{kInt, kDouble, kStr, kDouble}, {}};
    for (int32_t i = 0; i < 9000; ++i) t.rows.push_back({I(i), doubles[rng() % 7], rng() % 5 == 0 ? kNull : S(std::string(rng() % 2 == 0 ? 0 : 900, 'k')), doubles[rng() % 7]});
    const auto calls = [](size_t keys) {
        return std::vector<Call>{Agg(Func::COUNT, {}, keys), Agg(Func::SUM, {0}, keys), Call{WindowFunc::RANK, {}, keys}, Call{WindowFunc::LAST_VALUE, {0}, keys}, Call{WindowFunc::LAG, {3}, keys}};
    };
    const std::vector<Window> windows = {{{1}, {{3, true, false}}, calls(1), {0, 1, 2}}, {{1, 2}, {{3, false, true}}, calls(1), {0, 2, 3}}, {{}, {{1, true, true}, {3, false, false}}, calls(2), {0, 1, 2}}, {{3}, {}, calls(0), {0, 2, 3}}};
    // 16 MiB and what comes after, so some rows end up on disk and some still in memory.
    HandTable big = t;
    for (int copy = 1; copy < 6; ++copy) {
        for (size_t i = 0; i < 9000; ++i) {
            big.rows.push_back(big.rows[i]);
            big.rows.back()[0] = I(static_cast<int32_t>(big.rows.size() - 1));
        }
    }
    size_t mixed = 0;
    for (const Window& w : windows) {
        std::vector<Row> want = ByHand(t, w);
        for (Way way : kSpillWays) {
            (void)ExpectRows(t, w, way, want);
            way.block_rows = 7;
            if (way.squeezed) way.floor_left = kOneStep;
            (void)ExpectRows(t, w, way, want);
        }
        want = ByHand(big, w);
        for (const unsigned threads : {1u, 2u}) {
            MemoryBudget budget(threads * kWorkerMinimumBytes + 2 * kGrantBytes, threads);
            const Seen seen = ExpectRows(big, w, Way{threads, 0, 40, 28}, want, &budget);
            if (threads > 1) continue;  // here it depends on who takes which rows
            EXPECT_GT(seen.written, 0u);
            mixed += seen.held > 0 ? 1 : 0;
        }
    }
    EXPECT_EQ(mixed, 2u);  // the second window's text is a key too, so it ends on a spill, and the third keeps nothing in memory
}

TEST_F(ParallelWindowSpillTest, PartitionsStillInMemory) {
    // One partition fills the memory and spills. Forty have a row each, and some of those come after the spill,
    // so nothing of theirs is on disk.
    HandTable t{{kInt, kInt, kStr}, {}};
    for (int32_t i = 0; i < 24000; ++i) t.rows.push_back({I(i), I(i < 40 ? i + 1 : 0), S(std::string(900, static_cast<char>('a' + i % 26)))});
    const Window w{{1}, kById, {Call{WindowFunc::ROW_NUMBER, {}, 1}, Agg(Func::COUNT, {}, 0), Call{WindowFunc::LAG, {2}, 1}}, {0, 1, 2}};
    MemoryBudget budget(kWorkerMinimumBytes + 2 * kGrantBytes, 1);
    const Seen seen = ExpectRows(t, w, Way{1, 0, 3, 29}, ByHand(t, w), &budget);
    EXPECT_GT(seen.spilled_partitions, 0u);
    EXPECT_GT(seen.pieces, seen.spilled_partitions);
    EXPECT_GT(seen.held, 0u);
}

// ---- Which way a piece goes ----

TEST_F(ParallelWindowSpillTest, SplitsBeforeItGivesUp) {
    // Three partitions in one spill partition: 12 MB together, 4 MB each. Then the same in text, where the fixed columns alone would fit.
    const std::vector<int32_t> keys = KeysAlike(3, 0);
    HandTable numbers{{kInt, kInt, kInt}, {}};
    for (int32_t i = 0; i < 240000; ++i) numbers.rows.push_back({I(i), I(keys[static_cast<size_t>(i) % 3]), I(i / 7 * 7919 % 1000)});
    HandTable text{{kInt, kInt, kStr}, {}};
    for (int32_t i = 0; i < 36000; ++i) text.rows.push_back({I(i), I(keys[static_cast<size_t>(i) % 3]), S(std::string(300, static_cast<char>('a' + i % 26)))});
    for (const HandTable* t : {&numbers, &text}) {
        const Window w{{1}, {{2, true, false}}, {Call{WindowFunc::RANK, {}, 1}, Agg(Func::SUM, {0}, 1), Agg(Func::COUNT, {}, 0)}, {0, 1}};
        Sums want;
        RunInto(*t, w, Way{18}, want);
        for (const unsigned threads : {1u, 18u}) {
            Sums got;
            Seen seen;
            RunInto(*t, w, Way{threads, 0, 40, 3, 0, 0, false, true}, got, &seen);
            EXPECT_EQ(got.rows, want.rows);
            EXPECT_EQ(got.columns, want.columns);
            EXPECT_EQ(seen.spilled_partitions, 1u);
            EXPECT_EQ(seen.splits, 1u);
            EXPECT_EQ(seen.disk_pieces, 0u);
            EXPECT_EQ(seen.read, seen.written);  // nothing is read before it's known to fit
        }
    }
    // A piece no bigger than what sorting it on disk would hold is taken whatever the budget says.
    const HandTable many = EveryKind(std::vector<size_t>(200, 30), [](size_t, size_t k) { return k / 2; });
    const Window by_p{{1}, {{2, true, false}}, EveryCall(), {0, 1}};
    const Seen seen = ExpectRows(many, by_p, Way{1, 0, 3, 5, 0, 0, false, true, 0, 1}, ByHand(many, by_p));
    EXPECT_GT(seen.spilled_partitions, 50u);
    EXPECT_EQ(seen.splits + seen.disk_pieces, 0u);
}

TEST_F(ParallelWindowSpillTest, RefusedPiecesGoToDiskFromMemory) {
    // The sink's 5 MB take both shared grants, and next to nothing is left to copy a piece with,
    // so it's parted, or sorted, from where it lies.
    struct Case {
        std::vector<size_t> sizes;
        std::vector<size_t> partition;
        size_t splits;
        size_t disk_pieces;
    };
    for (const Case& c : {Case{{14000, 14000, 14000}, {1}, 1, 3}, Case{{42000}, {1}, 0, 1}, Case{{14000, 28000}, {}, 0, 1}}) {
        const HandTable t = EveryKind(c.sizes, [](size_t, size_t k) { return k / 5; });
        const Window w{c.partition, {{2, true, false}}, EveryCall(), {0, 1}};
        Sums want;
        RunInto(t, w, Way{18}, want);
        for (const unsigned threads : {1u, 2u}) {
            SCOPED_TRACE(std::to_string(c.sizes.size()) + " partitions, " + std::to_string(threads) + " threads");
            MemoryBudget budget(threads * kWorkerMinimumBytes + 2 * kGrantBytes, threads);
            Sums got;
            Seen seen;
            RunInto(t, w, Way{threads, 0, 40, 4, 0, 0, false, false, 0, kOneStep}, got, &seen, &budget);
            EXPECT_EQ(got.rows, want.rows);
            EXPECT_EQ(got.columns, want.columns);
            EXPECT_EQ(seen.held, 2 * kGrantBytes);
            EXPECT_EQ(seen.spilled_partitions, 0u);
            EXPECT_EQ(seen.splits, c.splits);
            EXPECT_EQ(seen.disk_pieces, c.disk_pieces);
        }
    }
}

TEST_F(ParallelWindowSpillTest, SomePiecesCutAndOthersRefused) {
    // Ranges are granted piece by piece, so they can take the room another whole piece needs. That takes 14 MB:
    // a floor and two grants. With 68 MiB past the floors one piece is cut and one grant is left for the other three.
    constexpr size_t kEach = 200000;
    HandTable t{{kInt, kInt, kInt, kInt}, {}};
    std::mt19937 rng(42);
    for (size_t i = 0; i < 4 * kEach; ++i) t.rows.push_back({I(static_cast<int32_t>(i)), I(static_cast<int32_t>(i % 4)), I(static_cast<int32_t>(rng() % 5000)), I(static_cast<int32_t>(rng() % 100))});
    const Window w{{1}, {{2, true, false}}, {Call{WindowFunc::RANK, {}, 1}, Agg(Func::SUM, {3}, 1)}, {0, 1, 2, 3, 2, 3}};
    Sums want;
    RunInto(t, w, Way{18}, want);
    size_t both = 0;
    for (const size_t more : {0, 16, 52, 68, 84, 160}) {
        MemoryBudget budget(2 * kWorkerMinimumBytes + (more << 20), 2);
        Sums got;
        Seen seen;
        RunInto(t, w, Way{2}, got, &seen, &budget);
        EXPECT_EQ(got.rows, want.rows) << more << " MiB";
        EXPECT_EQ(got.columns, want.columns) << more << " MiB";
        both += seen.ranges > 0 && seen.splits + seen.disk_pieces > 0 ? 1 : 0;
        if (more == 160) EXPECT_EQ(seen.written, 0u);
    }
    EXPECT_GT(both, 0u);
}

TEST_F(ParallelWindowSpillTest, RangesLeaveRoomForWholePieces) {
    // One partition to cut and one just too small for that, 248 bytes a row: the ranges would take 16 of the 44 MiB
    // past the floors and the rows have 28, but then the whole piece, 12 MiB, wouldn't fit.
    std::vector<int32_t> keys;
    for (int32_t k = 0; keys.size() < 2; ++k) {
        const uint64_t top = detail::FoldKey(0, static_cast<uint64_t>(k)) >> 62;
        if (keys.empty() ? top == 0 : top == 1) keys.push_back(k);
    }
    HandTable t{{kInt, kInt}, {}};
    for (int32_t i = 0; i < 109000; ++i) t.rows.push_back({I(i), I(keys[i < 60000 ? 0 : 1])});
    const Window w{{1}, kById, {Call{WindowFunc::ROW_NUMBER, {}, 1}}, std::vector<size_t>(28, 0)};
    Sums want;
    RunInto(t, w, Way{1}, want);
    for (const size_t more : {44, 80}) {
        MemoryBudget budget(2 * kWorkerMinimumBytes + (more << 20), 2);
        Sums got;
        Seen seen;
        RunInto(t, w, Way{2, 50000, 40, 5, 50000, 10000}, got, &seen, &budget);
        EXPECT_EQ(got.columns, want.columns);
        EXPECT_EQ(seen.held >> 20, more == 44 ? 28u : 44u);
        EXPECT_EQ(seen.ranges, more == 44 ? 0u : 6u);
        EXPECT_EQ(seen.written, 0u);
    }
}

// ---- What a piece on disk reads and holds ----

TEST_F(ParallelWindowSpillTest, MergesFitTheirRoom) {
    // A run for each of 60 batches. A merge past two runs holds no more than was counted for it, so they go down in passes.
    HandTable t{{kInt, kInt, kStr}, {}};
    for (int32_t i = 0; i < 60 * 2048; ++i) t.rows.push_back({I(i), I(i * 7919 % 100003), S("some text " + std::to_string(i % 1000))});
    const Window w{{}, {{1, true, false}}, {Call{WindowFunc::ROW_NUMBER, {}, 1}, Call{WindowFunc::LAG, {2}, 1}}, {0}};
    Sums want;
    RunInto(t, w, Way{1}, want);
    for (const size_t left : {kOneStep, 16 * kOneStep, size_t{0}}) {
        SCOPED_TRACE(left);
        size_t most_runs = 0;
        bool past = false;
        SetSortMergeHookForTest([&](const SortMergeState& m) {
            most_runs = std::max(most_runs, m.runs);
            past = past || (m.runs > 2 && m.loaded_bytes > m.counted_bytes);
        });
        Sums got;
        RunInto(t, w, Way{1, 0, 60, 6, 0, 0, true, true, 0, left}, got);
        SetSortMergeHookForTest(nullptr);
        EXPECT_EQ(got.columns, want.columns);
        EXPECT_FALSE(past);
        EXPECT_EQ(most_runs, left == kOneStep ? 2u : (left == 0 ? 31u : 3u));
    }
}

TEST_F(ParallelWindowSpillTest, BlockReadsGrowWithTheRows) {
    // Six calls that read from as many places, one partition, and no room for more than a block.
    const auto reads = [](size_t n, size_t left) {
        HandTable t{{kInt, kInt, kInt, kStr, kInt, kInt}, {}};
        for (size_t i = 0; i < n; ++i) t.rows.push_back({I(static_cast<int32_t>(i)), I(static_cast<int32_t>(i / 10)), I(static_cast<int32_t>(i * 7919 % 1000)), S("s" + std::to_string(i % 500)), I(3), I(3000)});
        const Window w{{}, {{1, true, false}}, {Call{WindowFunc::LAG, {2, 4}, 1}, Call{WindowFunc::LEAD, {3, 5}, 1}, Call{WindowFunc::FIRST_VALUE, {3}, 1}, Call{WindowFunc::CUME_DIST, {}, 1}, Agg(Func::SUM, {2}, 1), Agg(Func::MAX, {3}, 1)}, {0, 1}};
        Sums got;
        Seen seen;
        RunInto(t, w, Way{1, 0, 3, 1, 0, 0, true, true, 500, left}, got, &seen);
        EXPECT_EQ(got.rows, n);
        EXPECT_EQ(seen.disk_pieces, 1u);
        return seen.block_reads;
    };
    // 40 blocks of rows and as many of marks, then four times that. Two columns, six calls and their readers
    // each come back to a block a few times when just one stays, and hardly ever when the floor is free.
    const size_t small = reads(20000, kOneStep);
    const size_t large = reads(80000, kOneStep);
    RecordProperty("small", static_cast<int>(small));
    RecordProperty("large", static_cast<int>(large));
    EXPECT_GT(small, 4 * 80u);
    EXPECT_LE(small, 12 * 80u);
    EXPECT_LE(large, 5 * small);
    EXPECT_LE(reads(20000, 0), 100u);  // a block ends early where a run did
}

// Rows in one partition: id, text, a distance from -3000 to 3000, 5000, a small number. One text in a hundred is 20 KB.
HandTable OnePartition(size_t n, bool long_text) {
    std::mt19937 rng(45);
    HandTable t{{kInt, kStr, kInt, kInt, kInt}, {}};
    for (size_t i = 0; i < n; ++i) {
        const bool big = long_text && rng() % 100 == 0;
        t.rows.push_back({I(static_cast<int32_t>(i)), S(big ? std::string(20000, static_cast<char>('A' + i % 26)) : "s" + std::to_string(i % 100)), I(static_cast<int32_t>(rng() % 6001) - 3000), I(5000), I(static_cast<int32_t>(i % 1000))});
    }
    return t;
}

// Reads a piece on disk with this much of the floor left, at two sizes, and checks that it reads each block at most
// `times` times, counting the marks', and answers as in memory. Returns the bigger run's batches and text.
Sums ExpectReads(const std::string& name, bool long_text, const Window& w, size_t left, double times) {
    Sums got;
    for (const size_t n : {size_t{12000}, size_t{24000}}) {
        SCOPED_TRACE(name + ", " + std::to_string(n) + " rows, " + std::to_string(left) + " bytes left");
        const HandTable t = OnePartition(n, long_text);
        Sums want;
        RunInto(t, w, Way{1}, want);
        Seen seen;
        got = Sums();
        RunInto(t, w, Way{1, 0, 3, 7, 0, 0, true, true, 0, left}, got, &seen);
        EXPECT_EQ(got.columns, want.columns);
        EXPECT_EQ(seen.disk_pieces, 1u);
        EXPECT_GT(seen.block_writes, 0u);
        EXPECT_LE(static_cast<double>(seen.block_reads), times * static_cast<double>(seen.block_writes));
    }
    return got;
}

// The id, then this many more columns.
std::vector<size_t> Wide(size_t columns) {
    std::vector<size_t> kept(columns + 1, 4);
    kept[0] = 0;
    return kept;
}

TEST_F(ParallelWindowSpillTest, WideRowsAreReadOnce) {
    // A batch of these spans many blocks, and each column reads the same ones.
    const Window w{{}, kById, {Call{WindowFunc::ROW_NUMBER, {}, 1}}, Wide(150)};
    for (const size_t left : {size_t{0}, 16 * kOneStep, kOneStep}) ExpectReads("150 columns", false, w, left, 2);

    // So do calls: each its own column, all at about the same rows.
    std::vector<Call> calls;
    for (int i = 0; i < 30; ++i) {
        calls.push_back(Agg(Func::SUM, {4}, 1));
        calls.push_back(Call{WindowFunc::LAG, {4}, 1});
    }
    for (const size_t left : {size_t{0}, 16 * kOneStep, kOneStep}) ExpectReads("60 calls", false, Window{{}, kById, calls, Wide(100)}, left, 2);
}

TEST_F(ParallelWindowSpillTest, OneLongStringDoesntSlowTheRest) {
    const std::vector<Call> calls = {Call{WindowFunc::LAG, {1}, 1}, Call{WindowFunc::LEAD, {1}, 1}, Call{WindowFunc::FIRST_VALUE, {1}, 1}, Agg(Func::MAX, {1}, 1)};
    const Window w{{}, kById, calls, {0, 1}};
    for (const size_t left : {size_t{0}, 16 * kOneStep, kOneStep}) {
        const Sums got = ExpectReads("text", true, w, left, 2);
        EXPECT_LE(got.batches, 1000u) << left;  // not a row each: 24,000 rows, 240 of them long
        if (left == kOneStep) EXPECT_LE(got.most_text, size_t{128} << 10);  // what's kept when nothing is granted
    }
    // Text that no call reads is held back too, at a run block's worth.
    const Sums got = ExpectReads("text handed up", true, Window{{}, kById, {Call{WindowFunc::ROW_NUMBER, {}, 1}}, {0, 1}}, 0, 2);
    EXPECT_LE(got.most_text, size_t{300} << 10);
}

TEST_F(ParallelWindowSpillTest, FarAndScatteredReadsStayFew) {
    // Wide rows and long text, looked back at from 5,000 rows away.
    const std::vector<Call> far = {Call{WindowFunc::LAG, {4, 3}, 1}, Call{WindowFunc::LAG, {1, 3}, 1}};
    std::vector<size_t> kept = Wide(100);
    kept.push_back(1);
    ExpectReads("far", true, Window{{}, kById, far, kept}, 0, 2.4);
    ExpectReads("far", true, Window{{}, kById, far, kept}, 16 * kOneStep, 4);
    ExpectReads("far", true, Window{{}, kById, far, kept}, kOneStep, 6);

    // A distance of its own for each row: with room for the 6,000 rows around it, wide ones too, their blocks stay.
    const std::vector<Call> scattered = {Call{WindowFunc::LAG, {4, 2}, 1}, Call{WindowFunc::LAG, {1, 2}, 1}};
    ExpectReads("scattered", false, Window{{}, kById, scattered, {0}}, 0, 2);
    ExpectReads("scattered", false, Window{{}, kById, scattered, {0}}, kOneStep, 16);
    ExpectReads("scattered long text", true, Window{{}, kById, scattered, {0, 1}}, 0, 2);
    // Without it each batch, 150 rows of long text, goes over the 6,000 around it again. That's the same for any size.
    EXPECT_LE(ExpectReads("scattered long text", true, Window{{}, kById, scattered, {0, 1}}, kOneStep, 90).most_text, size_t{150} << 10);
    ExpectReads("scattered wide", false, Window{{}, kById, {Call{WindowFunc::LAG, {4, 2}, 1}}, Wide(100)}, 0, 2);
}

// A window drawn from a seed whose pieces don't fit in what's left of the floor, and the calls in it that cost more
// by their nature.
struct RandomShape {
    std::string name;
    HandTable t{{kInt, kStr, kInt, kInt, kInt, kInt, kInt, kInt, kInt}, {}};
    Window w;
    Way way;
    size_t own_passes{0};  // aggregates over long ties: each adds them up by itself, so each reads the piece once more
    size_t scattered{0};   // calls with a distance of its own for each row: each answer may lie in another block, but
                           // a batch's rows share the blocks, so it's far from one a row
    size_t readers{0};     // calls that read a value, each at a place of its own
    size_t longest{0};     // the longest text

    explicit RandomShape(uint32_t seed) {
        std::mt19937 rng(seed);
        const auto pick = [&rng](size_t n) { return static_cast<size_t>(rng() % n); };
        const auto number = [](size_t n) { return I(static_cast<int32_t>(n)); };

        // Every tenth has the whole floor and more bytes than it holds, most of them text. The others are small.
        const bool past_the_floor = seed % 10 == 0;
        const size_t left = past_the_floor ? 0 : std::vector<size_t>{0, 16 * kOneStep, kOneStep}[pick(3)];
        // Columns 0 to 8: id, text, partition, order, a number, then the distances 1, far, past the edge, and one a row.
        const size_t columns = pick(3) == 0 && !past_the_floor ? 1 + pick(150) : 1 + pick(12);
        const size_t text = past_the_floor ? 2 + pick(3) : pick(5);
        const size_t big_text = pick(2) == 0 ? 2000 + pick(60000) : 70000 + pick(300000);  // past 64 KiB it's a block alone
        longest = std::vector<size_t>{0, 12, (past_the_floor ? 2000 : 100) + pick(4000), big_text, big_text}[text];
        const size_t one_in = text < 3 ? 1 : past_the_floor ? std::max<size_t>(1, longest / 3000) : 20 + pick(400);
        const size_t row_bytes = 60 + 8 * columns + (text == 0 ? 0 : longest / one_in);
        const size_t bytes = past_the_floor ? size_t{19} << 19 : left == 16 * kOneStep ? size_t{2} << 20 : size_t{1} << 20;
        const size_t rows = std::min<size_t>(6000, 300 + bytes / row_bytes);
        const size_t partitions = std::vector<size_t>{1, 1, 4, 40}[pick(4)];
        const size_t ties = std::vector<size_t>{1, 7, rows}[pick(3)];
        const std::vector<int32_t> keys = KeysAlike(partitions, 1);  // no first split parts them
        const size_t far = std::max<size_t>(1, rows / partitions / 3);
        for (size_t i = 0; i < rows; ++i) {
            const size_t p = i * partitions / rows;
            const bool big = one_in == 1 || pick(one_in) == 0 || (text == 4 && i * partitions % rows < partitions);  // and with 4 each partition's first
            const Value word = text == 0 || pick(50) == 0 ? kNull : S(big ? std::string(longest, static_cast<char>('a' + pick(26))) : "s" + std::to_string(i % 100));
            t.rows.push_back({number(i), word, I(keys[p]), number(i / ties), number(pick(1000)), I(1), number(far), number(rows), number(1 + pick(rows))});
        }

        // Under a PARTITION BY a piece that fits is read in memory, so it's there only when none does.
        const size_t room = left == 0 ? kWorkerMinimumBytes : left;
        if (rows * row_bytes / partitions > room + room / 8 && pick(4) > 0) w.partition = {2};
        w.order = {{3, true, false}, {0, true, false}};
        w.kept.assign(columns, 4);
        w.kept[0] = 0;
        if (text > 0 && pick(3) > 0) w.kept.push_back(1);
        const size_t distances = pick(3) == 0 ? 5 : 4;  // most shapes have no distance a row, so their reads are bound as they are
        for (size_t c = 1 + pick(10); c > 0; --c) {
            const size_t value = text > 0 && pick(2) == 0 ? 1 : 4;
            const size_t distance = std::vector<size_t>{5, 5, 6, 7, 8}[pick(distances)];
            const size_t order_keys = pick(3);
            const std::vector<Func> on_text = {Func::COUNT, Func::MIN, Func::MAX};
            const std::vector<Func> on_numbers = {Func::COUNT, Func::MIN, Func::MAX, Func::SUM, Func::AVG};
            switch (pick(7)) {
                case 0: w.calls.push_back(Call{std::vector<WindowFunc>{WindowFunc::ROW_NUMBER, WindowFunc::RANK, WindowFunc::DENSE_RANK, WindowFunc::PERCENT_RANK, WindowFunc::CUME_DIST}[pick(5)], {}, order_keys}); break;
                case 1: w.calls.push_back(Call{WindowFunc::NTILE, {5}, order_keys}); break;
                case 2:
                case 3:
                    w.calls.push_back(Call{pick(2) == 0 ? WindowFunc::LAG : WindowFunc::LEAD, {value, distance}, order_keys, Func::COUNT, pick(2) == 0});
                    scattered += distance == 8 ? 1 : 0;
                    break;
                case 4: w.calls.push_back(Call{pick(2) == 0 ? WindowFunc::FIRST_VALUE : WindowFunc::LAST_VALUE, {value}, order_keys}); break;
                case 5:
                    w.calls.push_back(Call{WindowFunc::NTH_VALUE, {value, distance}, order_keys});
                    scattered += distance == 8 ? 1 : 0;
                    break;
                default:
                    w.calls.push_back(value == 1 ? Agg(on_text[pick(3)], {value}, order_keys) : Agg(on_numbers[pick(5)], {value}, order_keys));
                    own_passes += order_keys == 0 || (order_keys == 1 && ties > 7) ? 1 : 0;
            }
            const WindowFunc func = w.calls.back().func;
            readers += w.calls.back().args.empty() || func == WindowFunc::NTILE ? 0 : 1;
        }
        way = Way{1, 0, 3, seed, 0, 0, true, true, 0, left};
        name = "seed " + std::to_string(seed) + ": " + std::to_string(rows) + " rows, " + std::to_string(columns) + " columns, text " + std::to_string(text) + " of " + std::to_string(longest) + ", 1 in " + std::to_string(one_in) + ", " + std::to_string(partitions) + " partitions" + (w.partition.empty() ? " as one" : "") + ", ties of " + std::to_string(ties) + ", " + std::to_string(way.floor_left >> 10) + " KiB left, calls";
        for (const Call& call : w.calls) name += std::string(" ") + WindowFuncName(call.func) + (call.func == WindowFunc::AGGREGATE ? std::to_string(static_cast<int>(call.aggregate)) : "") + "(" + (call.args.empty() ? "" : (call.args[0] == 1 ? "text" : "n")) + (call.args.size() > 1 ? ", " + std::vector<std::string>{"1", "far", "edge", "own"}[call.args[1] - 5] : "") + ")" + std::to_string(call.order_keys);
    }
};

// What reading a shape back took, for each block and row of it.
struct ShapeCost {
    bool same{false};    // the answers are those from memory
    bool on_disk{false};
    bool past_the_floor{false};  // it had the whole floor, and more bytes than that
    double reads{0};     // blocks read for each written, less what those calls are allowed: for each reader, and the rows
    double batches{0};   // batches for each block written
    double bytes{0};     // bytes read back for each written, the sorting's too
    size_t text{0};      // the most text bytes in a batch
};

ShapeCost CostOf(const RandomShape& shape) {
    Sums want, got;
    RunInto(shape.t, shape.w, Way{1}, want);
    Seen seen;
    RunInto(shape.t, shape.w, shape.way, got, &seen);
    ShapeCost cost;
    cost.same = got.rows == want.rows && got.columns == want.columns;
    cost.on_disk = seen.disk_pieces > 0;
    cost.past_the_floor = cost.on_disk && shape.way.floor_left == 0 && seen.written > kWorkerMinimumBytes;
    if (!cost.on_disk) return cost;
    const auto blocks = static_cast<double>(seen.block_writes);
    const size_t allowed = shape.own_passes * seen.block_writes + shape.scattered * shape.t.rows.size() / 2;
    cost.reads = (static_cast<double>(seen.block_reads) - static_cast<double>(allowed)) / blocks / static_cast<double>(1 + shape.readers);
    cost.batches = static_cast<double>(got.batches) / blocks;
    cost.bytes = static_cast<double>(seen.read) / static_cast<double>(seen.written);
    cost.text = got.most_text;
    return cost;
}

TEST_F(ParallelWindowSpillTest, RandomShapesStayCheap) {
    // What a batch costs may not grow with the columns, the text or the ties, and going wrong there shows no wrong
    // row. So it's bounded over shapes nobody picked. The bounds are for these seeds: 16 of 21,000 others read more.
    size_t on_disk = 0;
    size_t past_the_floor = 0;
    std::vector<uint32_t> seeds(37);
    std::iota(seeds.begin(), seeds.end(), 3977u);
    seeds.push_back(4511);  // with a distance a row that shows when a batch goes back to a block for each of its rows
    for (const uint32_t seed : seeds) {
        const RandomShape shape(seed);
        SCOPED_TRACE(shape.name);
        const ShapeCost cost = CostOf(shape);
        EXPECT_TRUE(cost.same);
        if (!cost.on_disk) continue;
        ++on_disk;
        past_the_floor += cost.past_the_floor ? 1 : 0;
        EXPECT_LE(cost.reads, shape.scattered == 0 ? 2.5 : 4.5);
        EXPECT_LE(cost.batches, 10.0);
        EXPECT_LE(cost.text, size_t{3} << 20);
        if (shape.scattered == 0) EXPECT_LE(cost.bytes, 20.0);  // a block a row is any number of times the bytes
    }
    EXPECT_GE(on_disk, 34u);
    EXPECT_GE(past_the_floor, 3u);
}

TEST_F(ParallelWindowSpillTest, OneRowForManyAnswers) {
    // Every row answers with the partition's first text, or with a NULL, or with the first two in turn. Such a text is
    // copied once a batch however often it's the answer, so the batches stay long.
    struct Case {
        std::string name;
        size_t text;  // the bytes of the first two texts: more than a block's, or room for two in a batch
        Call call;
    };
    for (const Case& c : {Case{"the first row", 300000, Call{WindowFunc::NTH_VALUE, {1, 2}, 1}}, Case{"before the first", 300000, Call{WindowFunc::LAG, {1, 3}, 1}},
                          Case{"past the last", 300000, Call{WindowFunc::LEAD, {1, 3}, 1}}, Case{"two in turn", 15000, Call{WindowFunc::NTH_VALUE, {1, 4}, 1}}}) {
        HandTable t{{kInt, kStr, kInt, kInt, kInt}, {}};
        for (int32_t i = 0; i < 20000; ++i) t.rows.push_back({I(i), S(i < 2 || i > 19997 ? std::string(c.text, static_cast<char>('a' + i % 26)) : "s" + std::to_string(i % 100)), I(1), I(10000), I(1 + i % 2)});
        const Window w{{}, kById, {c.call, Call{WindowFunc::LAG, {1, 2}, 1}}, {0}};
        Sums want;
        RunInto(t, w, Way{1}, want);
        for (const size_t left : {size_t{0}, 16 * kOneStep, kOneStep}) {
            SCOPED_TRACE(c.name + ", " + std::to_string(left) + " bytes left");
            Sums got;
            Seen seen;
            RunInto(t, w, Way{1, 0, 3, 9, 0, 0, true, true, 0, left}, got, &seen);
            EXPECT_EQ(got.columns, want.columns);
            EXPECT_LE(got.batches, 100u);
            EXPECT_LE(seen.block_reads, 8 * seen.block_writes);
        }
    }
}

TEST_F(ParallelWindowSpillTest, RepeatsCountOnceButTheyCount) {
    // Forty texts of 15 KB in turn, over and over. A batch may repeat those it has, but it holds no more than its room.
    HandTable t{{kInt, kStr, kInt}, {}};
    for (int32_t i = 0; i < 3000; ++i) t.rows.push_back({I(i), S(i < 40 ? std::string(15000, static_cast<char>('0' + i)) : "s"), I(1 + i % 40)});
    const Window w{{}, kById, {Call{WindowFunc::NTH_VALUE, {1, 2}, 1}}, {0}};
    Sums want, got;
    RunInto(t, w, Way{1}, want);
    RunInto(t, w, Way{1, 0, 3, 10, 0, 0, true, true, 0, kOneStep}, got);
    EXPECT_EQ(got.columns, want.columns);
    EXPECT_LE(got.most_text, size_t{150} << 10);
}

TEST_F(ParallelWindowSpillTest, BigStrings) {
    // 100 KB each, far more of them than the floor holds.
    std::mt19937 rng(43);
    const HandTable t = Partitioned({kStr, kInt}, {150, 90, 1}, [&rng](size_t, size_t k) {
        std::string text(100000, static_cast<char>('a' + rng() % 26));
        text.replace(50000, 6, std::to_string(100000 + rng() % 900000));
        return Row{k % 11 == 5 ? kNull : S(text), I(static_cast<int32_t>(k / 2))};
    });
    const std::vector<Call> calls = {Call{WindowFunc::LAG, {2}, 1}, Agg(Func::MAX, {2}, 1), Call{WindowFunc::FIRST_VALUE, {2}, 1}, Agg(Func::MIN, {2}, 0)};
    for (const std::vector<size_t>& partition : {std::vector<size_t>{}, std::vector<size_t>{1}}) {
        const Window w{partition, {{3, true, false}}, calls, {0, 2}};
        const std::vector<Row> want = ByHand(t, w);
        for (const Way& way : kSpillWays) (void)ExpectRows(t, w, way, want);
    }

    // A batch over a piece on disk brings about a block's worth of text for each thing it reads.
    size_t most = 0;
    size_t shared = 0;
    Watch out([&](const Batch& in) {
        size_t bytes = 0;
        for (size_t c = 1; c < in.slots.size(); ++c) {
            std::set<const char*> seen;
            for (uint32_t i = 0; i < in.Active(); ++i) {
                const StringRef s = in.slots[c].StrAt(in.sel[i]);
                if (s.size == 0) continue;
                if (seen.insert(s.data).second) bytes += s.size;
            }
        }
        const StringRef a = in.slots[4].StrAt(in.sel[0]);  // the first value, alike on every row
        for (uint32_t i = 1; i < in.Active(); ++i) shared += in.slots[4].StrAt(in.sel[i]).data == a.data ? 1 : 0;
        most = std::max(most, bytes);
    });
    RunInto(t, Window{{}, {{3, true, false}}, calls, {0, 2}}, Way{1, 0, 3, 1, 0, 0, true, true}, out);
    EXPECT_EQ(out.rows.size(), t.rows.size());
    EXPECT_GT(most, 0u);
    EXPECT_LE(most, size_t{5} * 600000);
    EXPECT_GT(shared, 0u);  // copied once
}

TEST_F(ParallelWindowSpillTest, LongStringsFarFromShortOnes) {
    // The rows of a batch are short, but what they look back at isn't: the batch stops early, and every other call
    // goes on from there.
    HandTable t{{kInt, kInt, kStr, kInt, kInt, kInt}, {}};
    std::mt19937 rng(44);
    for (int32_t i = 0; i < 6000; ++i) {
        t.rows.push_back({I(i), I(i / 700), S(i % 3000 < 900 ? std::string(4000, 'L') + std::to_string(i) : "s" + std::to_string(i % 40)), I(1000), I(static_cast<int32_t>(rng() % 3000) - 500), I(1 + i / 300)});
    }
    const std::vector<Call> calls = {Agg(Func::SUM, {0}, 1),
                                     Call{WindowFunc::LAG, {2, 3}, 1, Func::COUNT, true},
                                     Call{WindowFunc::NTILE, {5}, 1},
                                     Call{WindowFunc::LEAD, {2, 4}, 1},
                                     Call{WindowFunc::NTH_VALUE, {2, 5}, 1},
                                     Call{WindowFunc::NTH_VALUE, {2, 0}, 1},
                                     Agg(Func::MAX, {2}, 1),
                                     Call{WindowFunc::CUME_DIST, {}, 1},
                                     Call{WindowFunc::DENSE_RANK, {}, 1},
                                     Agg(Func::COUNT, {2}, 0)};
    for (Row& row : t.rows) row[0] = I(row[0].integer_ + 1);  // nth_value counts from 1
    size_t most = 0;
    size_t shortest = kBatchSize;
    Watch out([&](const Batch& in) {
        size_t bytes = 0;
        for (const Vector& v : in.slots) {
            if (v.Type().kind != Kind::STRING) continue;
            std::set<const char*> seen;
            for (uint32_t i = 0; i < in.Active(); ++i) {
                if (seen.insert(v.StrAt(in.sel[i]).data).second) bytes += v.StrAt(in.sel[i]).size;
            }
        }
        most = std::max(most, bytes);
        shortest = std::min<size_t>(shortest, in.Active());
    });
    const Window w{{}, {{1, true, false}}, calls, {0, 2}};
    const std::vector<Row> want = ByHand(t, w);
    for (const size_t left : {size_t{0}, kOneStep}) {
        RunInto(t, w, Way{1, 0, 3, 1, 0, 0, true, true, 0, left}, out);
        EXPECT_EQ(Difference(out.rows, want, 2), "");
        out.rows.clear();
    }
    EXPECT_LE(most, size_t{6} * 300000);  // 2,048 of the long ones would be 8 MB a call
    EXPECT_LT(shortest, 500u);
}

// Rows in window order that hand out only a few strings at a time, and check that nobody asks for more.
class FewStrings : public SortedPiece {
public:
    static constexpr uint32_t kMost = 13;

    FewStrings(const HandTable& sorted, size_t partition, size_t order) : t_(sorted), partition_(partition), order_(order) {}

    size_t Rows() const override { return t_.rows.size(); }
    bool StartsTies(size_t row, size_t order_keys) override {
        ++marks;
        const auto differs = [&](size_t c) { return CellText(t_.rows[row][c], true) != CellText(t_.rows[row - 1][c], true); };
        return row == 0 || differs(partition_) || (order_keys > 0 && differs(order_));
    }
    uint32_t AtOnce(const uint64_t*, uint32_t n) override { return std::min(n, 1 + 7 * ++asked_ % kMost); }
    uint32_t Stretch(const uint64_t* rows, uint32_t n, bool texts) override { return texts ? AtOnce(rows, n) : n; }
    bool StopsEarly() const override { return true; }
    void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena& strings) override {
        const bool text = out.Type().kind == Kind::STRING;
        if (text) EXPECT_LE(n, kMost);
        for (uint32_t i = 0; i < n && text; ++i) {
            texts += i == 0 || rows[i] != rows[i - 1] ? 1 : 0;
            text_row = rows[i];
        }
        if (text) out.SetDictionary(nullptr);
        out.ClearNulls();
        for (uint32_t i = 0; i < n; ++i) {
            const Value& cell = t_.rows[rows[i]][column];
            Put(out, i, cell, i);
            if (text && !cell.IsNull()) out.Str()[i] = strings.Copy(cell.varchar_);
        }
    }

    size_t marks{0};   // looked at
    size_t texts{0};   // read, neighbours of the same row as one
    uint64_t text_row{0};  // the last of those

private:
    const HandTable& t_;
    size_t partition_;
    size_t order_;
    uint32_t asked_{0};
};

TEST_F(ParallelWindowSpillTest, BatchesThatStopEarlyGoOnRight) {
    // The ids are in window order already. Whatever a batch stops at, every call goes on where the next one starts, and no partition's end is looked for twice.
    const HandTable t = WithDistances({700, 3, 1, 500, 40}, [](size_t, size_t k) { return k < 300 ? k / 40 : k; });
    const Window w{{1}, {{2, true, false}, {0, true, false}}, FarCalls(), {}};
    const std::vector<Row> want = ByHand(t, w);
    std::vector<WalkCall> calls;
    std::vector<VType> types;
    const WindowSpec spec = SpecOf(w, LayoutOf(t));
    for (size_t c = 0; c < w.calls.size(); ++c) {
        WalkCall call;
        call.func = w.calls[c].func;
        call.aggregate = w.calls[c].aggregate;
        call.args = w.calls[c].args;
        if (!call.args.empty()) call.value = t.types[call.args[0]];
        call.order_keys = w.calls[c].order_keys;
        call.flags_default = w.calls[c].flag;
        calls.push_back(call);
        types.push_back(WindowOutputType(spec.calls[c]));
        if (call.flags_default) types.push_back(kInt);
    }
    WindowWalk walk(calls);
    FewStrings piece(t, 1, 2);
    walk.Start(piece);
    std::vector<Row> got;
    Batch out;
    size_t batches = 0;
    for (size_t first = 0; first < t.rows.size(); ++batches) {
        const auto asked = static_cast<uint32_t>(std::min<size_t>(kBatchSize, t.rows.size() - first));
        ShapeBatch(out, types);
        out.Reset(asked);
        const uint32_t n = walk.Fill(first, asked, out, 0);
        ASSERT_GT(n, 0u);
        ASSERT_LE(n, asked);
        for (uint32_t i = 0; i < n; ++i) {
            Row row;
            for (const Vector& v : out.slots) row.push_back(Get(v, i));
            got.push_back(std::move(row));
        }
        first += n;
    }
    EXPECT_GT(batches, t.rows.size() / FewStrings::kMost);
    EXPECT_EQ(Difference(got, want, 0), "");
    EXPECT_LE(piece.marks, 3 * t.rows.size());  // once a row for the partitions and for the ties
}

TEST_F(ParallelWindowSpillTest, NullAnswersReadNothing) {
    // nth_value past the end is NULL on every row. A batch reads one row's text for all of them, one it's at.
    const HandTable t = WithDistances({900}, [](size_t, size_t k) { return k; });
    HandTable past = t;
    for (Row& row : past.rows) row[10] = I(5000);
    WalkCall call;
    call.func = WindowFunc::NTH_VALUE;
    call.args = {7, 10};
    call.value = kStr;
    call.order_keys = 1;
    WindowWalk walk({call});
    FewStrings piece(past, 1, 2);
    walk.Start(piece);
    Batch out;
    size_t batches = 0;
    for (size_t first = 0; first < past.rows.size(); ++batches) {
        const auto asked = static_cast<uint32_t>(std::min<size_t>(kBatchSize, past.rows.size() - first));
        ShapeBatch(out, {kStr});
        out.Reset(asked);
        const uint32_t n = walk.Fill(first, asked, out, 0);
        for (uint32_t i = 0; i < n; ++i) ASSERT_TRUE(out.slots[0].IsNullAt(i));
        ASSERT_EQ(piece.text_row, first);
        first += n;
    }
    EXPECT_EQ(piece.texts, batches);
}

// ---- Errors ----

// One piece that splits, one that goes to disk through sorted runs, and one that's merged from the sink's own runs.
struct Shapes {
    HandTable split{{kInt, kInt, kInt, kStr}, {}};
    HandTable lone{{kInt, kInt, kInt, kStr}, {}};
    Window by_p{{1}, {{0, true, false}}, {Call{WindowFunc::NTH_VALUE, {0, 2}, 1}, Agg(Func::MAX, {3}, 1)}, {0}};
    Window whole{{}, {{0, true, false}}, {Call{WindowFunc::NTH_VALUE, {0, 2}, 1}, Agg(Func::MAX, {3}, 1)}, {0}};
    Way squeezed{1, 0, 3, 1, 0, 0, false, true, 0, kOneStep};

    Shapes() {
        const std::vector<int32_t> keys = KeysAlike(3, 0);
        for (int32_t i = 0; i < 6000; ++i) {
            split.rows.push_back({I(i), I(keys[static_cast<size_t>(i) % 3]), I(1), S(std::string(300, static_cast<char>('a' + i % 26)))});
            lone.rows.push_back(split.rows.back());
            lone.rows.back()[1] = I(4);
        }
    }
};

TEST_F(ParallelWindowSpillTest, APieceStaysCountedWhileItsWalked) {
    // Every row is in one piece, so it's the same whichever worker walks it. The bounds are what the rows can't do without.
    const std::string text(200, 'x');
    const Window w{{1}, {{2, true, false}}, {Call{WindowFunc::RANK, {}, 1}}, {0, 2, 3}};
    const size_t kept = 8 + 8 + sizeof(StringRef);
    const size_t taken = 8 + 8 + kept + text.size() + sizeof(uint32_t);  // the sink's: both keys and a row number too
    const size_t sorted = kept + 2 * sizeof(uint32_t);                   // the piece's: a row number and a mark
    for (const bool spilled : {false, true}) {
        // What the sink holds may stay on one worker's floor. From disk the text alone takes more than the spare
        // grant, so it shows when either half of the piece isn't counted.
        const size_t n = spilled ? 60000 : 15000;
        const size_t needed = n * (spilled ? sorted + text.size() : taken + sorted);
        const HandTable t = Partitioned({kInt, kStr}, {n}, [&text](size_t, size_t k) { return Row{I(static_cast<int32_t>(k % 100)), S(text)}; });
        ASSERT_TRUE(spilled ? needed > kGrantBytes : n * taken < kKeptFloorBytes);
        for (const unsigned threads : {1u, 4u}) {
            const Way way{threads, 0, 40, 5, 0, 0, spilled};
            SCOPED_TRACE(NameOf(way));
            MemoryBudget budget(threads * kWorkerMinimumBytes + (spilled ? 4 * kGrantBytes : 0), threads);
            size_t least = std::numeric_limits<size_t>::max();
            Watch out([&](const Batch&) { least = std::min(least, budget.HeldBytes()); });
            Seen seen;
            RunInto(t, w, way, out, &seen, &budget);
            EXPECT_EQ(out.rows.size(), n);
            EXPECT_EQ(seen.disk_pieces, 0u);
            EXPECT_EQ(seen.written > 0, spilled);
            EXPECT_GE(least, needed);
        }
    }
}

TEST_F(ParallelWindowSpillTest, NothingLeaks) {
    const Shapes shapes;
    const size_t descriptors = OpenDescriptors();
    const std::string bad = "22016: argument of nth_value must be greater than zero";
    // The last row's count is 0, so the walk fails when most of it is done. RunInto looks at what's left behind.
    for (HandTable t : {shapes.split, shapes.lone}) {
        t.rows.back()[2] = I(0);
        for (const Window& w : {shapes.by_p, shapes.whole}) {
            for (const Way& way : kSpillWays) EXPECT_EQ(ErrorOf(t, w, way), bad) << NameOf(way);
            EXPECT_EQ(ErrorOf(t, w, shapes.squeezed), bad);
        }
    }
    EXPECT_EQ(OpenDescriptors(), descriptors);

    // Through a query: no page stays pinned either, nor when a LIMIT stops reading halfway.
    const std::string base = (std::filesystem::temp_directory_path() / ("shilmandb_window_leak_" + std::to_string(::getpid()))).string();
    std::filesystem::remove(base + ".db");
    {
        std::ofstream text(base + ".tbl", std::ios::binary);
        for (int i = 0; i < 30000; ++i) text << i << '|' << i % 5 << '|' << (i == 29999 ? 0 : 1) << '|' << std::string(300, static_cast<char>('a' + i % 26)) << '\n';
    }
    {
        Database db(base + ".db", 512);
        db.SetTempDirectory(base + "_spill/deeper");
        db.LoadTable("t", Schema({Column("id", ColumnType::Integer()), Column("p", ColumnType::Integer()), Column("n", ColumnType::Integer()), Column("s", ColumnType::Varchar(300))}), base + ".tbl");
        const auto run = [&db](const std::string& sql, unsigned threads, bool everything) {
            QueryOptions options;
            options.threads = threads;
            options.memory_limit = threads * kWorkerMinimumBytes;
            options.spill_everything = everything;
            size_t rows = 0;
            const std::string error = MessageOf([&] { rows = db.ExecuteSQL(sql, options).tuples.size(); });
            EXPECT_FALSE(std::filesystem::exists(db.GetTempDirectory())) << sql;
            EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(db.GetTempDirectory()).parent_path())) << sql;
            BufferPoolManager* bpm = db.GetBufferPoolManager();
            for (size_t f = 0; f < bpm->GetPoolSize(); ++f) EXPECT_EQ(bpm->GetPage(static_cast<frame_id_t>(f)).GetPinCount(), 0) << sql;
            return error.empty() ? std::to_string(rows) : error;
        };
        const size_t before = OpenDescriptors();
        for (const unsigned threads : {1u, 18u}) {
            for (const bool everything : {false, true}) {
                EXPECT_EQ(run("SELECT id, nth_value(s, n) OVER (ORDER BY id) AS v, lag(s) OVER (ORDER BY id) AS l FROM t", threads, everything), bad);
                EXPECT_EQ(run("SELECT id, nth_value(s, n) OVER (PARTITION BY p ORDER BY id) AS v FROM t", threads, everything), bad);
                EXPECT_EQ(run("SELECT id, lag(s) OVER (ORDER BY id) AS l FROM t LIMIT 5", threads, everything), "5");
                EXPECT_EQ(run("SELECT id, lag(s) OVER (PARTITION BY p ORDER BY id) AS l FROM t ORDER BY l LIMIT 7", threads, everything), "7");
            }
        }
        EXPECT_EQ(OpenDescriptors(), before);
    }
    std::filesystem::remove(base + ".db");
    std::filesystem::remove(base + ".tbl");
}

TEST_F(ParallelWindowSpillTest, FailedWritesGiveEverythingBack) {
    const Shapes shapes;
    const size_t descriptors = OpenDescriptors();
    const auto full = [](const std::string& error) { return error.rfind("53100: out of temp space in ", 0) == 0; };

    // While the sink spills: as rows come in, or when it finishes.
    {
        const FailWritesScope fail;
        for (const Window& w : {shapes.by_p, shapes.whole}) {
            for (const Way& way : kSpillWays) EXPECT_TRUE(full(ErrorOf(shapes.split, w, way))) << NameOf(way);
        }
    }
    // Once the sink is done the first write is a split's, a sorted run's, or the final merge's.
    struct Case {
        const HandTable& t;
        const Window& w;
        size_t splits;
        size_t disk_pieces;
        size_t files;  // opened at least while the window is read
    };
    for (const Case& c : {Case{shapes.split, shapes.by_p, 1, 0, 1}, Case{shapes.lone, shapes.by_p, 0, 1, 2}, Case{shapes.split, shapes.whole, 0, 1, 1}}) {
        SCOPED_TRACE(std::to_string(c.splits) + " splits, " + std::to_string(c.disk_pieces) + " pieces on disk");
        Seen seen;
        size_t files = 0;
        {
            const SecondDescriptors opened;
            size_t before = 0;
            (void)RunWindow(c.t, c.w, shapes.squeezed, &seen, nullptr, [&] { before = opened.Opened(); });
            files = opened.Opened() - before;
        }
        EXPECT_EQ(seen.splits, c.splits);
        if (c.splits == 0) EXPECT_EQ(seen.disk_pieces, c.disk_pieces);
        EXPECT_GE(files, c.files);

        // Writes fail from the k-th file on that the reading pipeline opens.
        for (size_t k = 1; k <= files; ++k) {
            size_t left = 0;
            EXPECT_TRUE(full(ErrorOf(c.t, c.w, shapes.squeezed, [&] {
                left = k;
                TempFile::SetOpenHookForTest([&left](const std::string&) {
                    if (--left == 0) TempFile::FailWritesForTest(ENOSPC);
                });
            }))) << "file " << k;
            TempFile::SetOpenHookForTest(nullptr);
            TempFile::FailWritesForTest(0);
        }
    }
    EXPECT_EQ(OpenDescriptors(), descriptors);
}

TEST_F(ParallelWindowSpillTest, DamagedBlocksGiveEverythingBack) {
    const Shapes shapes;
    const size_t descriptors = OpenDescriptors();
    const auto damaged = [](const std::string& error) { return error.rfind("XX001: damaged temp file: ", 0) == 0; };
    // The sink's file, read by a piece that fits, by a split, by sorted runs and by a merge.
    for (const Window& w : {shapes.by_p, shapes.whole}) {
        for (const HandTable* t : {&shapes.split, &shapes.lone}) {
            for (const Way& way : {kSpillWays[0], shapes.squeezed}) {
                const SecondDescriptors opened;
                EXPECT_TRUE(damaged(ErrorOf(*t, w, way, [&] { opened.DamageLast(); }))) << NameOf(way);
            }
        }
    }
    // The piece itself, once its first batch is out.
    {
        const SecondDescriptors opened;
        bool done = false;
        Watch out([&](const Batch&) {
            if (!done) opened.DamageLast();
            done = true;
        });
        EXPECT_TRUE(damaged(MessageOf([&] { RunInto(shapes.lone, shapes.whole, shapes.squeezed, out); })));
        EXPECT_TRUE(done);
    }
    EXPECT_EQ(OpenDescriptors(), descriptors);
}

}  // namespace
}  // namespace shilmandb::parallel
