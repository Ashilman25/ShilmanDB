#include <gtest/gtest.h>
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/memory_budget.hpp"
#include <unistd.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

namespace {

constexpr size_t kMiB = size_t{1} << 20;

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

}  // namespace

// The budget on its own, plus a small columnar table for the database tests.
class ParallelMemoryBudgetTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::string tbl_file_;
    std::unique_ptr<Database> db_;

    void TearDown() override {
        db_.reset();
        if (!db_file_.empty()) std::filesystem::remove(db_file_);
        if (!tbl_file_.empty()) std::filesystem::remove(tbl_file_);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() / ("shilmandb_memory_budget_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // A database holding columnar table t(k, v): 5,000 rows, 50 values of k.
    void OpenDatabase() {
        db_file_ = TempPath(".db");
        tbl_file_ = TempPath("_t.tbl");
        std::filesystem::remove(db_file_);
        {
            std::ofstream out(tbl_file_, std::ios::binary);
            for (int r = 0; r < 5000; ++r) out << r % 50 << '|' << r << '\n';
        }
        db_ = std::make_unique<Database>(db_file_);
        LoadOptions load;
        load.storage = StorageKind::COLUMNAR;
        load.threads = 2;
        db_->LoadTable("t", Schema({Column("k", ColumnType::Integer()), Column("v", ColumnType::Integer())}), tbl_file_, load);
    }

    // Runs the aggregate query in this mode, with these threads and this limit.
    QueryResult Run(ExecutionMode mode, unsigned threads, std::optional<size_t> limit, bool spill_everything = false) {
        QueryOptions options;
        options.mode = mode;
        options.threads = threads;
        options.memory_limit = limit;
        options.spill_everything = spill_everything;
        return db_->ExecuteSQL("SELECT k, SUM(v), COUNT(*) FROM t GROUP BY k", options);
    }
};

TEST_F(ParallelMemoryBudgetTest, FloorsAreHeldBack) {
    MemoryBudget b(4 * kWorkerMinimumBytes, 4);
    MemoryReservation hog(&b, 0);
    while (hog.Grow(kGrantBytes)) {}
    EXPECT_EQ(hog.Bytes(), kWorkerMinimumBytes) << "only its own floor: nothing is left beyond the floors";
    MemoryReservation other(&b, 3);
    EXPECT_TRUE(other.Grow(kWorkerMinimumBytes));  // its floor is still there
    EXPECT_FALSE(other.Grow(1));
    EXPECT_EQ(other.Bytes(), kWorkerMinimumBytes) << "a refused Grow changes nothing";
    EXPECT_LE(b.PeakBytes(), b.Limit());
    EXPECT_EQ(b.HeldBytes(), 2 * kWorkerMinimumBytes);
}

TEST_F(ParallelMemoryBudgetTest, GrantsBeyondTheFloorsAreShared) {
    MemoryBudget b(2 * kWorkerMinimumBytes + 3 * kGrantBytes, 2);
    MemoryReservation hog(&b, 0);
    while (hog.Grow(kGrantBytes)) {}
    EXPECT_EQ(hog.Bytes(), kWorkerMinimumBytes + 3 * kGrantBytes);
    MemoryReservation other(&b, 1);
    EXPECT_TRUE(other.Grow(kWorkerMinimumBytes));
    EXPECT_FALSE(other.Grow(1));
    EXPECT_EQ(b.PeakBytes(), b.Limit());

    // Shrinking the hog hands its shared grants back to everyone; it keeps one spare.
    hog.Shrink(hog.Bytes());
    EXPECT_EQ(hog.Bytes(), 0u);
    EXPECT_TRUE(other.Grow(3 * kGrantBytes));
    EXPECT_EQ(b.HeldBytes(), kWorkerMinimumBytes + 3 * kGrantBytes + kGrantBytes);
}

TEST_F(ParallelMemoryBudgetTest, GrowsInWholeGrants) {
    MemoryBudget b(64 * kMiB, 1);
    MemoryReservation r(&b, 0);
    EXPECT_TRUE(r.Grow(1));
    EXPECT_EQ(r.Bytes(), 1u);
    EXPECT_EQ(b.HeldBytes(), kGrantBytes);
    EXPECT_TRUE(r.Grow(kGrantBytes - 1));
    EXPECT_EQ(b.HeldBytes(), kGrantBytes) << "fits the grant already held";
    EXPECT_TRUE(r.Grow(1));
    EXPECT_EQ(b.HeldBytes(), 2 * kGrantBytes);

    // A request bigger than a grant rounds up to whole grants.
    EXPECT_TRUE(r.Grow(3 * kGrantBytes));
    EXPECT_EQ(r.Bytes(), 4 * kGrantBytes + 1);
    EXPECT_EQ(b.HeldBytes(), 5 * kGrantBytes);

    // Too big for the whole budget: refused, nothing changes.
    EXPECT_FALSE(r.Grow(std::numeric_limits<size_t>::max()));
    EXPECT_FALSE(r.Grow(64 * kMiB));
    EXPECT_EQ(r.Bytes(), 4 * kGrantBytes + 1);
    EXPECT_EQ(b.HeldBytes(), 5 * kGrantBytes);

    // Shrinking keeps the grants still needed plus one spare.
    r.Shrink(2 * kGrantBytes);
    EXPECT_EQ(b.HeldBytes(), 4 * kGrantBytes);
    r.Shrink(r.Bytes());
    EXPECT_EQ(b.HeldBytes(), kGrantBytes);
    r = MemoryReservation();
    EXPECT_EQ(b.HeldBytes(), 0u) << "destruction returns the spare too";
    EXPECT_EQ(b.PeakBytes(), kWorkerMinimumBytes + 3 * kGrantBytes) << "floors plus the most granted beyond them";
}

TEST_F(ParallelMemoryBudgetTest, SpareGrantStopsChurnOnABoundary) {
    MemoryBudget b(64 * kMiB, 1);
    MemoryReservation r(&b, 0);
    ASSERT_TRUE(r.Grow(3 * kGrantBytes));
    ASSERT_TRUE(r.Grow(1));
    const size_t held = b.HeldBytes();
    EXPECT_EQ(held, 4 * kGrantBytes);
    for (int i = 0; i < 100; ++i) {
        r.Shrink(1);
        EXPECT_EQ(b.HeldBytes(), held) << "round " << i;
        ASSERT_TRUE(r.Grow(1));
        EXPECT_EQ(b.HeldBytes(), held) << "round " << i;
    }
    // More than one grant of slack goes back, down to one spare.
    r.Shrink(2 * kGrantBytes + 1);
    EXPECT_EQ(b.HeldBytes(), 2 * kGrantBytes);
    r = MemoryReservation();
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, LeaveFloorMovesEverythingWhenThereIsRoom) {
    MemoryBudget b(2 * kWorkerMinimumBytes + 40 * kMiB, 2);
    {
        MemoryReservation kept(&b, 0);
        ASSERT_TRUE(kept.Grow(6 * kMiB));
        EXPECT_EQ(b.HeldBytes(), kWorkerMinimumBytes) << "all on worker 0's floor";
        EXPECT_EQ(kept.LeaveFloor(), 0u);
        EXPECT_EQ(b.HeldBytes(), kWorkerMinimumBytes) << "moved, not freed";
        EXPECT_EQ(kept.Bytes(), 6 * kMiB);

        // The next breaker on worker 0 gets its whole floor.
        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes));
        EXPECT_EQ(b.HeldBytes(), 2 * kWorkerMinimumBytes);

        // Shrinking and growing after the move keep the counts right.
        kept.Shrink(kept.Bytes());
        EXPECT_EQ(b.HeldBytes(), kWorkerMinimumBytes + kGrantBytes);
        ASSERT_TRUE(kept.Grow(3 * kGrantBytes));
        EXPECT_EQ(kept.LeaveFloor(), 0u) << "worker 0's floor is taken, so these came from the shared pool";
        EXPECT_LE(b.HeldBytes(), b.Limit());
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_LE(b.PeakBytes(), b.Limit());

    // Nothing to move without a budget.
    MemoryReservation none;
    ASSERT_TRUE(none.Grow(kMiB));
    EXPECT_EQ(none.LeaveFloor(), 0u);
    MemoryReservation null_budget(nullptr, 3);
    EXPECT_EQ(null_budget.LeaveFloor(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, LeaveFloorMovesWhatFitsWhenSharedIsNearlyFull) {
    // One grant of room beyond the floors.
    MemoryBudget b(2 * kWorkerMinimumBytes + kGrantBytes, 2);
    {
        MemoryReservation kept(&b, 0);
        ASSERT_TRUE(kept.Grow(kWorkerMinimumBytes));
        const size_t held = b.HeldBytes();
        EXPECT_EQ(kept.LeaveFloor(), kWorkerMinimumBytes - kGrantBytes) << "one grant fits";
        EXPECT_EQ(b.HeldBytes(), held);
        EXPECT_LE(b.HeldBytes(), b.Limit());
        EXPECT_EQ(kept.LeaveFloor(), kWorkerMinimumBytes - kGrantBytes) << "no room left";

        // Worker 0 has one grant of floor back; the shared pool is full.
        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kGrantBytes));
        EXPECT_FALSE(next.Grow(1));
        EXPECT_EQ(b.HeldBytes(), b.Limit() - kWorkerMinimumBytes);
        EXPECT_EQ(b.PeakBytes(), b.Limit());
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, SpillShrinkLeaveFloorLoopFreesTheFloor) {
    // One grant of room beyond the floors: LeaveFloor can't move everything.
    MemoryBudget b(2 * kWorkerMinimumBytes + kGrantBytes, 2);
    {
        MemoryReservation kept(&b, 0);
        ASSERT_TRUE(kept.Grow(kWorkerMinimumBytes));
        size_t left = kept.LeaveFloor();
        EXPECT_EQ(left, kGrantBytes);
        int rounds = 0;
        while (left > 0 && rounds++ < 10) {
            kept.Shrink(left);  // the caller spilled this much
            left = kept.LeaveFloor();
        }
        EXPECT_EQ(left, 0u);
        EXPECT_EQ(kept.Bytes(), kGrantBytes) << "what moved to the shared pool stays in memory";
        EXPECT_LE(b.HeldBytes(), b.Limit());

        // The next breaker on worker 0 gets its whole floor.
        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes));
    }
    EXPECT_EQ(b.HeldBytes(), 0u);

    // Unused floor slack goes back before anything moves.
    {
        MemoryReservation kept(&b, 0);
        ASSERT_TRUE(kept.Grow(kWorkerMinimumBytes));
        kept.Shrink(kGrantBytes);  // a spare grant of floor kept
        EXPECT_EQ(b.HeldBytes(), kWorkerMinimumBytes);
        EXPECT_EQ(kept.LeaveFloor(), 0u);
        EXPECT_EQ(b.HeldBytes(), kGrantBytes);

        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes));
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

namespace {

// Runs the caller's loop on 6 MiB (not whole grants) with this much shared room.
void LeaveFloorOnPartialGrants(size_t shared_room, size_t first_left, size_t stays) {
    MemoryBudget b(2 * kWorkerMinimumBytes + shared_room, 2);
    {
        MemoryReservation kept(&b, 0);
        ASSERT_TRUE(kept.Grow(6 * kMiB));
        size_t left = kept.LeaveFloor();
        EXPECT_EQ(left, first_left) << "exactly the floor bytes in use";
        int rounds = 0;
        while (left > 0 && rounds++ < 10) {
            ASSERT_LE(left, kept.Bytes()) << "never more than the reservation uses";
            kept.Shrink(left);  // the caller spilled this much
            left = kept.LeaveFloor();
        }
        EXPECT_EQ(left, 0u);
        EXPECT_EQ(rounds, 1) << "one spill is enough";
        EXPECT_EQ(kept.Bytes(), stays);
        EXPECT_LE(b.HeldBytes(), b.Limit());

        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes)) << "the next breaker on worker 0 gets its whole floor";
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

}  // namespace

TEST_F(ParallelMemoryBudgetTest, LeaveFloorOnPartialGrantsWithNoSharedRoom) {
    LeaveFloorOnPartialGrants(0, 6 * kMiB, 0);
}

TEST_F(ParallelMemoryBudgetTest, LeaveFloorOnPartialGrantsWithOneSharedGrant) {
    LeaveFloorOnPartialGrants(kGrantBytes, 2 * kMiB, kGrantBytes);
}

namespace {

// One reservation per worker, each holding `bytes` on its floor.
std::vector<MemoryReservation> PartsOnFloors(MemoryBudget& b, unsigned workers, size_t bytes) {
    std::vector<MemoryReservation> parts;
    for (unsigned w = 0; w < workers; ++w) {
        parts.emplace_back(&b, w);
        EXPECT_TRUE(parts.back().Grow(bytes));
    }
    return parts;
}

// Every byte of every part, for Pool.
std::vector<PoolPart> AllOf(std::vector<MemoryReservation>& parts) {
    std::vector<PoolPart> list;
    for (MemoryReservation& p : parts) list.push_back(PoolPart{&p, p.Bytes()});
    return list;
}

}  // namespace

TEST_F(ParallelMemoryBudgetTest, PoolHoldsSmallPartsInOneGrant) {
    // 18 workers hold 70 KB each on a floor grant; one grant of shared room.
    constexpr unsigned kWorkers = 18;
    constexpr size_t kPart = 70 * 1000;
    MemoryBudget b(kWorkers * kWorkerMinimumBytes + kGrantBytes, kWorkers);
    {
        std::vector<MemoryReservation> parts = PartsOnFloors(b, kWorkers, kPart);
        EXPECT_EQ(b.HeldBytes(), kWorkers * kGrantBytes);
        MemoryReservation pooled(&b, 0);
        ASSERT_TRUE(pooled.Pool(AllOf(parts)));
        EXPECT_EQ(pooled.Bytes(), kWorkers * kPart);
        EXPECT_EQ(b.HeldBytes(), kGrantBytes) << "rounded up once";
        for (const MemoryReservation& p : parts) EXPECT_EQ(p.Bytes(), 0u);

        // Every worker's next breaker gets its whole floor.
        std::vector<MemoryReservation> next = PartsOnFloors(b, kWorkers, kWorkerMinimumBytes);
        EXPECT_EQ(b.HeldBytes(), b.Limit());
        EXPECT_LE(b.PeakBytes(), b.Limit());
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, PoolIsRefusedWithNoSharedRoom) {
    // Just the floors: the parts can't leave them, and a refused Pool changes nothing.
    constexpr unsigned kWorkers = 18;
    constexpr size_t kPart = 70 * 1000;
    MemoryBudget b(kWorkers * kWorkerMinimumBytes, kWorkers);
    {
        std::vector<MemoryReservation> parts = PartsOnFloors(b, kWorkers, kPart);
        for (MemoryReservation& p : parts) EXPECT_EQ(p.LeaveFloor(), kPart);
        const size_t held = b.HeldBytes();
        const size_t peak = b.PeakBytes();
        MemoryReservation pooled(&b, 0);
        EXPECT_FALSE(pooled.Pool(AllOf(parts)));
        EXPECT_EQ(pooled.Bytes(), 0u);
        EXPECT_EQ(b.HeldBytes(), held);
        EXPECT_EQ(b.PeakBytes(), peak);
        for (unsigned w = 0; w < kWorkers; ++w) {
            EXPECT_EQ(parts[w].Bytes(), kPart);
            EXPECT_EQ(parts[w].LeaveFloor(), kPart) << "still on its floor";
            MemoryReservation probe(&b, w);
            EXPECT_TRUE(probe.Grow(kGrantBytes));
            EXPECT_FALSE(probe.Grow(1)) << "worker " << w << "'s floor still has its part's grant";
        }
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, PoolCountsTheSharedGrantsPartsGiveUp) {
    // Workers 0 and 1 moved 1 MiB each to shared grants; worker 2 can't.
    // Their two shared grants cover the one grant the three need; the other goes back.
    MemoryBudget b(3 * kWorkerMinimumBytes + 2 * kGrantBytes, 3);
    {
        std::vector<MemoryReservation> parts = PartsOnFloors(b, 3, kMiB);
        EXPECT_EQ(parts[0].LeaveFloor(), 0u);
        EXPECT_EQ(parts[1].LeaveFloor(), 0u);
        EXPECT_EQ(parts[2].LeaveFloor(), kMiB) << "no shared room left";
        MemoryReservation pooled(&b, 0);
        ASSERT_TRUE(pooled.Pool(AllOf(parts)));
        EXPECT_EQ(pooled.Bytes(), 3 * kMiB);
        EXPECT_EQ(b.HeldBytes(), kGrantBytes);
        // Free now: every floor and one shared grant.
        MemoryReservation other(&b, 2);
        EXPECT_TRUE(other.Grow(kWorkerMinimumBytes + kGrantBytes));
        EXPECT_FALSE(other.Grow(1));
    }
    EXPECT_EQ(b.HeldBytes(), 0u);

    // One part on a shared grant, one on a floor: one more grant, not two.
    for (const size_t room : {size_t{1}, size_t{2}}) {
        MemoryBudget c(2 * kWorkerMinimumBytes + room * kGrantBytes, 2);
        {
            std::vector<MemoryReservation> parts = PartsOnFloors(c, 2, 5 * kMiB / 2);
            EXPECT_EQ(parts[0].LeaveFloor(), 0u);
            const size_t held = c.HeldBytes();
            MemoryReservation pooled(&c, 0);
            EXPECT_EQ(pooled.Pool(AllOf(parts)), room == 2) << room << " grants of room";
            EXPECT_EQ(c.HeldBytes(), room == 2 ? 2 * kGrantBytes : held) << room << " grants of room";
        }
        EXPECT_EQ(c.HeldBytes(), 0u);
    }
}

TEST_F(ParallelMemoryBudgetTest, PartsKeepWhatTheyHoldForSomethingElse) {
    // 9 MiB on two floor grants and a shared one, 8 MiB of it pooled.
    // The part keeps 1 MiB on its shared grant, so its floor empties.
    MemoryBudget b(kWorkerMinimumBytes + 3 * kGrantBytes, 1);
    {
        MemoryReservation part(&b, 0);
        ASSERT_TRUE(part.Grow(9 * kMiB));
        MemoryReservation pooled(&b, 0);
        ASSERT_TRUE(pooled.Pool({PoolPart{&part, 8 * kMiB}}));
        EXPECT_EQ(part.Bytes(), kMiB);
        EXPECT_EQ(pooled.Bytes(), 8 * kMiB);
        EXPECT_EQ(b.HeldBytes(), 3 * kGrantBytes);
        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes)) << "the floor is free";
        part.Shrink(kMiB);
        EXPECT_EQ(part.LeaveFloor(), 0u);
        EXPECT_EQ(b.HeldBytes(), b.Limit() - kGrantBytes) << "the part's grant went back";
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, PooledReservationGrowsFromTheSharedPoolOnly) {
    // Four workers hold 1 MiB each on a floor; three grants of shared room.
    MemoryBudget b(4 * kWorkerMinimumBytes + 3 * kGrantBytes, 4);
    {
        std::vector<MemoryReservation> parts = PartsOnFloors(b, 4, kMiB);
        MemoryReservation pooled(&b, 0);
        ASSERT_TRUE(pooled.Pool(AllOf(parts)));
        EXPECT_EQ(b.HeldBytes(), kGrantBytes);

        // Grows take shared grants; worker 0's free floor is never touched.
        EXPECT_TRUE(pooled.Grow(8 * kMiB));
        EXPECT_EQ(b.HeldBytes(), 3 * kGrantBytes);
        EXPECT_FALSE(pooled.Grow(1)) << "the shared pool is full, and the floors aren't for it";
        EXPECT_EQ(pooled.Bytes(), 12 * kMiB);
        {
            MemoryReservation floor(&b, 0);
            EXPECT_TRUE(floor.Grow(kWorkerMinimumBytes)) << "worker 0's floor is whole";
        }

        // Shrink keeps one spare grant; LeaveFloor frees it and finds nothing on a floor.
        pooled.Shrink(8 * kMiB);
        EXPECT_EQ(b.HeldBytes(), 2 * kGrantBytes);
        EXPECT_EQ(pooled.LeaveFloor(), 0u);
        EXPECT_EQ(b.HeldBytes(), kGrantBytes);

        // Moved and assigned, it still never takes a floor grant.
        MemoryReservation moved(std::move(pooled));
        EXPECT_EQ(moved.Bytes(), 4 * kMiB);
        EXPECT_EQ(pooled.Bytes(), 0u);  // NOLINT: a moved-from reservation holds nothing
        MemoryReservation assigned;
        assigned = std::move(moved);
        MemoryReservation hog(&b, 1);
        ASSERT_TRUE(hog.Grow(kWorkerMinimumBytes + 2 * kGrantBytes));
        EXPECT_FALSE(assigned.Grow(kGrantBytes)) << "the shared pool is full again";
        hog = MemoryReservation();
        EXPECT_TRUE(assigned.Grow(kGrantBytes));
        EXPECT_EQ(b.HeldBytes(), 2 * kGrantBytes);

        // Destroyed on another thread, it gives every grant back.
        std::thread([&assigned] { MemoryReservation mine(std::move(assigned)); }).join();
        EXPECT_EQ(b.HeldBytes(), 0u);
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_LE(b.PeakBytes(), b.Limit());
}

TEST_F(ParallelMemoryBudgetTest, PoolWithoutABudgetSumsTheBytes) {
    MemoryReservation a;
    MemoryReservation c;
    ASSERT_TRUE(a.Grow(5));
    ASSERT_TRUE(c.Grow(7));
    MemoryReservation pooled;
    EXPECT_TRUE(pooled.Pool({PoolPart{&a, 5}, PoolPart{&c, 3}}));
    EXPECT_EQ(pooled.Bytes(), 8u);
    EXPECT_EQ(a.Bytes(), 0u);
    EXPECT_EQ(c.Bytes(), 4u);
    EXPECT_TRUE(pooled.Grow(std::numeric_limits<size_t>::max() / 2));
}

TEST_F(ParallelMemoryBudgetTest, PoolPartsPoolsEveryPartAndMarksIt) {
    // Workers 0 and 1 each count 1 MiB. Worker 2 counts nothing
    // but keeps a spare floor grant. Pooled, they share one shared grant,
    // the spare goes back, and every floor is free.
    struct Part {
        MemoryReservation reservation;
        size_t counted{0};
        bool pooled{false};
    };
    MemoryBudget b(3 * kWorkerMinimumBytes + kGrantBytes, 3);
    {
        std::vector<Part> parts(3);
        for (unsigned w = 0; w < 3; ++w) {
            parts[w].reservation = MemoryReservation(&b, w);
            ASSERT_TRUE(parts[w].reservation.Grow(kMiB));
            parts[w].counted = kMiB;
        }
        parts[2].reservation.Shrink(kMiB);
        parts[2].counted = 0;
        EXPECT_EQ(b.HeldBytes(), 3 * kGrantBytes);
        const auto part_at = [&parts](size_t i) -> Part& { return parts[i]; };
        const auto counted = [](const Part& p) { return p.counted; };
        EXPECT_FALSE(PoolParts(nullptr, parts.size(), part_at, counted).has_value()) << "nothing pools without a budget";
        EXPECT_FALSE(parts[0].pooled);

        std::optional<MemoryReservation> pooled = PoolParts(&b, parts.size(), part_at, counted);
        ASSERT_TRUE(pooled.has_value());
        EXPECT_EQ(pooled->Bytes(), 2 * kMiB);
        for (const Part& p : parts) EXPECT_TRUE(p.pooled);
        EXPECT_EQ(b.HeldBytes(), kGrantBytes) << "the spare floor grant went back too";
        std::vector<MemoryReservation> next = PartsOnFloors(b, 3, kWorkerMinimumBytes);
        EXPECT_EQ(b.HeldBytes(), b.Limit());
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, TooSmallForThreadsThrows) {
    EXPECT_THROW(MemoryBudget(18 * kWorkerMinimumBytes - 1, 18), DatabaseException);
    EXPECT_EQ(ErrorOf([] { MemoryBudget b(18 * kWorkerMinimumBytes - 1, 18); }),
              "memory limit 150994943 is too small for 18 threads (needs at least 150994944)");
    MemoryBudget exact(18 * kWorkerMinimumBytes, 18);
    EXPECT_EQ(exact.Limit(), 18 * kWorkerMinimumBytes);
    EXPECT_EQ(exact.HeldBytes(), 0u);
    EXPECT_EQ(exact.PeakBytes(), 18 * kWorkerMinimumBytes) << "the floors count from the start";
}

TEST_F(ParallelMemoryBudgetTest, DestructionReturnsEverything) {
    MemoryBudget b(64 * kMiB, 2);
    {
        MemoryReservation a(&b, 0);
        MemoryReservation c(&b, 1);
        ASSERT_TRUE(a.Grow(20 * kMiB));
        ASSERT_TRUE(c.Grow(5 * kMiB));
        EXPECT_GT(b.HeldBytes(), 0u);
    }
    EXPECT_EQ(b.HeldBytes(), 0u);

    // Also when a throw leaves the scope.
    try {
        MemoryReservation a(&b, 0);
        ASSERT_TRUE(a.Grow(30 * kMiB));
        throw DatabaseException("unwind");
    } catch (const DatabaseException&) {
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, MovesHandOverTheBytes) {
    MemoryBudget b(64 * kMiB, 1);
    MemoryReservation a(&b, 0);
    ASSERT_TRUE(a.Grow(10 * kMiB));
    const size_t held = b.HeldBytes();

    MemoryReservation moved(std::move(a));
    EXPECT_EQ(moved.Bytes(), 10 * kMiB);
    EXPECT_EQ(a.Bytes(), 0u);  // NOLINT: a moved-from reservation holds nothing
    EXPECT_EQ(b.HeldBytes(), held);

    // Assigning over a reservation returns what it held first.
    MemoryReservation other(&b, 0);
    ASSERT_TRUE(other.Grow(20 * kMiB));
    other = std::move(moved);
    EXPECT_EQ(other.Bytes(), 10 * kMiB);
    EXPECT_EQ(b.HeldBytes(), held);
    other = MemoryReservation();
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, MovesCarryTheWorkersReservationCount) {
    // A worker's floor unit shows how many reservations it counts:
    // a grant for one, a step for two or more.
    MemoryBudget b(kWorkerMinimumBytes, 1);
    {
        // Move construction: the new one takes the old one's place in the count.
        MemoryReservation a(&b, 0);
        auto moved = std::make_unique<MemoryReservation>(std::move(a));
        ASSERT_TRUE(moved->Grow(1));
        EXPECT_EQ(b.FloorBytes(0), kGrantBytes) << "one reservation counted, not two";
        {
            MemoryReservation gone(std::move(*moved));
            moved.reset();  // destroying a moved-from reservation leaves the count alone
            MemoryReservation next(&b, 0);
            ASSERT_TRUE(next.Grow(1));
            EXPECT_EQ(b.FloorBytes(0), kGrantBytes + kFloorStepBytes) << "two counted: next takes a step";
        }
        EXPECT_EQ(b.FloorBytes(0), 0u);
    }
    {
        // Move assignment: the target leaves the count, then takes the source's place.
        MemoryReservation x(&b, 0);
        auto y = std::make_unique<MemoryReservation>(&b, 0);
        x = std::move(*y);
        y.reset();
        ASSERT_TRUE(x.Grow(1));
        EXPECT_EQ(b.FloorBytes(0), kGrantBytes) << "one reservation counted after the assignment";
        MemoryReservation z(&b, 0);
        ASSERT_TRUE(z.Grow(1));
        EXPECT_EQ(b.FloorBytes(0), kGrantBytes + kFloorStepBytes) << "two counted: z takes a step";
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, PooledReservationLeavesTheCountOnce) {
    // One worker, one shared grant. The pooled reservation stops counting on the floor
    // when it pools, and neither its move nor its end counts it out again.
    MemoryBudget b(kWorkerMinimumBytes + kGrantBytes, 1);
    MemoryReservation part(&b, 0);
    {
        auto pooled = std::make_unique<MemoryReservation>(&b, 0);
        ASSERT_TRUE(part.Grow(kMiB));
        ASSERT_TRUE(pooled->Pool({PoolPart{&part, kMiB}}));
        EXPECT_EQ(b.FloorBytes(0), 0u);

        // Only part counts now, so it takes a whole grant.
        ASSERT_TRUE(part.Grow(1));
        EXPECT_EQ(b.FloorBytes(0), kGrantBytes) << "the pooled one left the count";

        MemoryReservation moved(std::move(*pooled));
        pooled.reset();
        EXPECT_EQ(moved.Bytes(), kMiB);
    }
    // Still one counted: a second one takes a step, so nothing was counted out twice.
    MemoryReservation next(&b, 0);
    ASSERT_TRUE(next.Grow(1));
    EXPECT_EQ(b.FloorBytes(0), kGrantBytes + kFloorStepBytes);
}

TEST_F(ParallelMemoryBudgetTest, NoBudgetAlwaysGrows) {
    MemoryReservation r;
    EXPECT_TRUE(r.Grow(std::numeric_limits<size_t>::max() / 2));
    EXPECT_TRUE(r.Grow(5));
    r.Shrink(5);
    EXPECT_EQ(r.Bytes(), std::numeric_limits<size_t>::max() / 2);
}

TEST_F(ParallelMemoryBudgetTest, ManyThreadsNeverPassTheCeiling) {
    // 16 threads, two per worker index, so workers' floors are shared.
    constexpr unsigned kThreads = 16;
    constexpr unsigned kWorkers = 8;
    MemoryBudget b(kWorkers * kWorkerMinimumBytes + 40 * kMiB, kWorkers);
    std::atomic<bool> done{false};
    std::atomic<bool> over{false};
    std::atomic<uint64_t> refused{0};

    std::thread watcher([&] {
        while (!done.load()) {
            if (b.HeldBytes() > b.Limit()) over.store(true);
        }
    });
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937_64 rng(t + 1);
            MemoryReservation r[2] = {MemoryReservation(&b, t % kWorkers), MemoryReservation(&b, t % kWorkers)};
            for (int i = 0; i < 20000; ++i) {
                MemoryReservation& one = r[rng() % 2];
                if (rng() % 20 == 0) {
                    (void)one.LeaveFloor();
                } else if (rng() % 3 != 0) {
                    if (!one.Grow(rng() % (3 * kMiB))) refused.fetch_add(1);
                } else if (one.Bytes() > 0) {
                    one.Shrink(rng() % (one.Bytes() + 1));
                }
                if (b.HeldBytes() > b.Limit()) over.store(true);
            }
        });
    }
    for (auto& t : threads) t.join();
    done.store(true);
    watcher.join();

    EXPECT_FALSE(over.load()) << "held bytes passed the limit";
    EXPECT_GT(refused.load(), 0u) << "the budget was never full, so the test proved little";
    EXPECT_LE(b.PeakBytes(), b.Limit());
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, SixReservationsOnAWorkerAllGetRoom) {
    // One worker's floor, shared by six breakers that ask for 100 KB at a time.
    MemoryBudget b(kWorkerMinimumBytes, 1);
    {
        std::vector<MemoryReservation> six;
        six.reserve(6);
        for (int i = 0; i < 6; ++i) six.emplace_back(&b, 0);
        for (size_t i = 0; i < six.size(); ++i) EXPECT_TRUE(six[i].Grow(100 * 1000)) << "reservation " << i << " got no room";

        // In turn, until the floor is gone.
        for (bool grew = true; grew;) {
            grew = false;
            for (MemoryReservation& r : six) grew = r.Grow(100 * 1000) || grew;
        }
        size_t used = 0;
        for (size_t i = 0; i < six.size(); ++i) {
            EXPECT_GE(six[i].Bytes(), kMiB) << "reservation " << i << " got a fair share";
            used += six[i].Bytes();
        }
        EXPECT_GE(used, kWorkerMinimumBytes - kWorkerMinimumBytes / 16) << "rounding wastes little of the floor";
        EXPECT_LE(b.FloorBytes(0), kWorkerMinimumBytes);
        EXPECT_EQ(b.HeldBytes(), b.FloorBytes(0));
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_EQ(b.FloorBytes(0), 0u);
}

TEST_F(ParallelMemoryBudgetTest, LoneReservationSwitchesToStepsAtItsNextTake) {
    MemoryBudget b(kWorkerMinimumBytes, 1);
    MemoryReservation first(&b, 0);
    ASSERT_TRUE(first.Grow(1));
    EXPECT_EQ(b.FloorBytes(0), kGrantBytes) << "alone on its worker, it takes whole grants";

    // A second breaker on the worker. The first keeps its grant until it next takes
    // more; from then on its floor bytes round to steps, so a Shrink trims them.
    MemoryReservation second(&b, 0);
    first.Shrink(0);
    EXPECT_EQ(b.FloorBytes(0), kGrantBytes);
    ASSERT_TRUE(first.Grow(kGrantBytes));
    EXPECT_EQ(b.FloorBytes(0), kGrantBytes + kFloorStepBytes) << "one step past its grant";
    first.Shrink(kGrantBytes);
    EXPECT_EQ(b.FloorBytes(0), 2 * kFloorStepBytes) << "its byte plus a spare step";
    EXPECT_TRUE(second.Grow(kWorkerMinimumBytes - 2 * kFloorStepBytes));
    EXPECT_EQ(b.FloorBytes(0), kWorkerMinimumBytes);
    EXPECT_FALSE(second.Grow(1));
}

TEST_F(ParallelMemoryBudgetTest, SharedFloorSpareIsAStepAndSharedSpareAGrant) {
    // Two breakers on one worker, four grants of room beyond its floor.
    MemoryBudget b(kWorkerMinimumBytes + 4 * kGrantBytes, 1);
    MemoryReservation big(&b, 0);
    MemoryReservation small(&b, 0);
    ASSERT_TRUE(big.Grow(6 * kMiB));
    EXPECT_EQ(b.FloorBytes(0), 6 * kMiB) << "steps, not whole grants";
    big.Shrink(6 * kMiB);
    EXPECT_EQ(b.FloorBytes(0), kFloorStepBytes) << "a spare step, not a spare grant";

    // Alternating on a step boundary stays off the floor's count.
    ASSERT_TRUE(big.Grow(kFloorStepBytes));
    ASSERT_TRUE(big.Grow(1));
    EXPECT_EQ(b.FloorBytes(0), 2 * kFloorStepBytes);
    for (int i = 0; i < 100; ++i) {
        big.Shrink(1);
        EXPECT_EQ(b.FloorBytes(0), 2 * kFloorStepBytes) << "round " << i;
        ASSERT_TRUE(big.Grow(1));
        EXPECT_EQ(b.FloorBytes(0), 2 * kFloorStepBytes) << "round " << i;
    }

    // The rest of the floor is the small one's.
    EXPECT_TRUE(small.Grow(kWorkerMinimumBytes - 2 * kFloorStepBytes));
    EXPECT_EQ(b.FloorBytes(0), kWorkerMinimumBytes);

    // Past the floor, big takes a shared grant.
    // It keeps it while it swings by less than one.
    ASSERT_TRUE(big.Grow(kGrantBytes - kFloorStepBytes));
    const size_t shared = b.HeldBytes() - b.FloorBytes(0);
    EXPECT_EQ(shared, kGrantBytes);
    for (int i = 0; i < 100; ++i) {
        big.Shrink(kGrantBytes - kFloorStepBytes);
        EXPECT_EQ(b.HeldBytes() - b.FloorBytes(0), shared) << "round " << i;
        ASSERT_TRUE(big.Grow(kGrantBytes - kFloorStepBytes));
        EXPECT_EQ(b.HeldBytes() - b.FloorBytes(0), shared) << "round " << i;
    }
    EXPECT_LE(b.FloorBytes(0), kWorkerMinimumBytes);
}

TEST_F(ParallelMemoryBudgetTest, ShrinkGivesBackTheSharedGrantWhenTheFloorCovers) {
    // Two breakers on one worker, one grant of room beyond its floor.
    // a takes the floor's last 2 MiB and a shared grant.
    // Then c frees its 6 MiB.
    MemoryBudget b(kWorkerMinimumBytes + kGrantBytes, 1);
    MemoryReservation c(&b, 0);
    MemoryReservation a(&b, 0);
    ASSERT_TRUE(c.Grow(6 * kMiB));
    ASSERT_TRUE(a.Grow(3 * kMiB));
    ASSERT_EQ(b.HeldBytes() - b.FloorBytes(0), kGrantBytes);
    c.Shrink(6 * kMiB);

    // a's 1 MiB and its spare step fit the floor it holds,
    // so the shared grant goes back.
    a.Shrink(2 * kMiB);
    EXPECT_EQ(b.HeldBytes() - b.FloorBytes(0), 0u) << "no shared grant kept as a spare";
    EXPECT_EQ(b.FloorBytes(0), kMiB + 2 * kFloorStepBytes) << "a's byte count and spare step, and c's spare step";

    // So another breaker can take the shared grant.
    MemoryReservation other(&b, 0);
    ASSERT_TRUE(other.Pool({}));
    EXPECT_TRUE(other.Grow(1));
}

TEST_F(ParallelMemoryBudgetTest, LeaveFloorMovesStepsIntoWholeSharedGrants) {
    // Two breakers on worker 0; one grant of room beyond the floors.
    MemoryBudget b(2 * kWorkerMinimumBytes + kGrantBytes, 2);
    {
        MemoryReservation kept(&b, 0);
        MemoryReservation other(&b, 0);
        ASSERT_TRUE(kept.Grow(6 * kMiB + 1));
        ASSERT_TRUE(other.Grow(kMiB));
        EXPECT_EQ(b.FloorBytes(0), 7 * kMiB + kFloorStepBytes);

        // One shared grant takes 4 MiB of kept's floor bytes; the rest stays in use.
        size_t left = kept.LeaveFloor();
        EXPECT_EQ(left, 2 * kMiB + 1);
        EXPECT_EQ(b.FloorBytes(0), 3 * kMiB + kFloorStepBytes);
        EXPECT_LE(b.HeldBytes(), b.Limit());

        int rounds = 0;
        while (left > 0 && rounds++ < 10) {
            kept.Shrink(left);  // the caller spilled this much
            left = kept.LeaveFloor();
        }
        EXPECT_EQ(left, 0u);
        EXPECT_EQ(kept.Bytes(), kGrantBytes) << "what moved to the shared pool stays in memory";
        EXPECT_EQ(b.FloorBytes(0), kMiB) << "only the other breaker's bytes";

        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes - kMiB)) << "the next breaker gets the rest of the floor";
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_EQ(b.FloorBytes(0), 0u);
}

TEST_F(ParallelMemoryBudgetTest, PoolTakesPartsHeldInSteps) {
    // Two breakers on each of three workers; the parts hold 70 KB each in steps.
    constexpr unsigned kWorkers = 3;
    constexpr size_t kPart = 70 * 1000;
    for (const size_t room : {kGrantBytes, size_t{0}}) {
        SCOPED_TRACE(room);
        MemoryBudget b(kWorkers * kWorkerMinimumBytes + room, kWorkers);
        {
            std::vector<MemoryReservation> parts;
            std::vector<MemoryReservation> others;
            for (unsigned w = 0; w < kWorkers; ++w) {
                parts.emplace_back(&b, w);
                others.emplace_back(&b, w);
            }
            for (MemoryReservation& p : parts) ASSERT_TRUE(p.Grow(kPart));
            EXPECT_EQ(b.HeldBytes(), kWorkers * 2 * kFloorStepBytes);

            MemoryReservation pooled(&b, 0);
            const bool fits = room > 0;
            EXPECT_EQ(pooled.Pool(AllOf(parts)), fits);
            if (fits) {
                EXPECT_EQ(pooled.Bytes(), kWorkers * kPart);
                EXPECT_EQ(b.HeldBytes(), kGrantBytes) << "rounded up once, in a shared grant";
                for (unsigned w = 0; w < kWorkers; ++w) EXPECT_EQ(b.FloorBytes(w), 0u) << "worker " << w;
                for (MemoryReservation& o : others) EXPECT_TRUE(o.Grow(kWorkerMinimumBytes)) << "every floor is whole again";
                EXPECT_EQ(b.HeldBytes(), b.Limit());
            } else {
                // Refused: nothing moved, every part still on its floor.
                EXPECT_EQ(pooled.Bytes(), 0u);
                EXPECT_EQ(b.HeldBytes(), kWorkers * 2 * kFloorStepBytes);
                for (const MemoryReservation& p : parts) EXPECT_EQ(p.Bytes(), kPart);
                for (MemoryReservation& o : others) EXPECT_FALSE(o.Grow(kWorkerMinimumBytes - kFloorStepBytes)) << "the part's steps are still taken";
            }
        }
        EXPECT_EQ(b.HeldBytes(), 0u);
    }
}

TEST_F(ParallelMemoryBudgetTest, FloorsAndCeilingHoldUnderRandomSharing) {
    // 16 threads over 12 workers: workers 0-3 have two threads, the rest one.
    // Each thread makes and drops up to three reservations,
    // so a worker goes from one breaker to several.
    constexpr unsigned kThreads = 16;
    constexpr unsigned kWorkers = 12;
    MemoryBudget b(kWorkers * kWorkerMinimumBytes + 24 * kMiB, kWorkers);
    std::atomic<bool> done{false};
    std::atomic<bool> over{false};
    std::atomic<bool> floor_over{false};
    std::atomic<uint64_t> refused{0};
    std::atomic<uint64_t> pools{0};
    const auto check = [&] {
        if (b.HeldBytes() > b.Limit()) over.store(true);
        for (unsigned w = 0; w < kWorkers; ++w) {
            if (b.FloorBytes(w) > kWorkerMinimumBytes) floor_over.store(true);
        }
    };

    std::thread watcher([&] {
        while (!done.load()) check();
    });
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            const unsigned worker = t % kWorkers;
            std::mt19937_64 rng(t + 101);
            std::optional<MemoryReservation> r[3];
            MemoryReservation pooled;  // bytes pooled off the floors, grown from the shared pool
            for (int i = 0; i < 20000; ++i) {
                std::optional<MemoryReservation>& one = r[rng() % 3];
                const uint64_t op = rng() % 100;
                if (!one) {
                    one.emplace(&b, worker);
                } else if (op < 3) {
                    one.reset();
                } else if (op < 8) {
                    (void)one->LeaveFloor();
                } else if (op < 10) {
                    std::vector<PoolPart> parts;
                    for (std::optional<MemoryReservation>& x : r) {
                        if (x && x->Bytes() > 0) parts.push_back(PoolPart{&*x, rng() % (x->Bytes() + 1)});
                    }
                    MemoryReservation fresh(&b, worker);
                    if (fresh.Pool(parts)) {
                        pooled = std::move(fresh);
                        pools.fetch_add(1);
                    }
                } else if (op < 14) {
                    if (!pooled.Grow(rng() % kMiB)) refused.fetch_add(1);
                } else if (op < 18) {
                    if (pooled.Bytes() > 0) pooled.Shrink(rng() % (pooled.Bytes() + 1));
                } else if (op < 60) {
                    if (!one->Grow(rng() % (2 * kMiB))) refused.fetch_add(1);
                } else if (one->Bytes() > 0) {
                    one->Shrink(rng() % (one->Bytes() + 1));
                }
                check();
            }
        });
    }
    for (auto& t : threads) t.join();
    done.store(true);
    watcher.join();

    EXPECT_FALSE(over.load()) << "held bytes passed the limit";
    EXPECT_FALSE(floor_over.load()) << "a worker's floor bytes passed its floor";
    EXPECT_GT(refused.load(), 0u) << "the budget was never full, so the test proved little";
    EXPECT_GT(pools.load(), 0u);
    EXPECT_LE(b.PeakBytes(), b.Limit());
    EXPECT_EQ(b.HeldBytes(), 0u) << "every byte back once the reservations are gone";
    for (unsigned w = 0; w < kWorkers; ++w) EXPECT_EQ(b.FloorBytes(w), 0u) << "worker " << w;
}

TEST_F(ParallelMemoryBudgetTest, KeptStateLeavesTheNextBreakerTheFloorLessTheCap) {
    // Just the floors, so nothing can pool.
    // A finished state of exactly the cap stays on worker 0.
    MemoryBudget b(2 * kWorkerMinimumBytes, 2);
    {
        MemoryReservation finished(&b, 0);
        ASSERT_TRUE(finished.Grow(kKeptFloorBytes));
        ASSERT_TRUE(MemoryReservation::KeepOnFloors({&finished}));
        EXPECT_TRUE(finished.Kept());
        EXPECT_EQ(b.KeptBytes(0), kKeptFloorBytes);
        EXPECT_EQ(b.FloorBytes(0), kKeptFloorBytes);
        EXPECT_EQ(finished.LeaveFloor(), 0u) << "kept state may stay on its floor";
        EXPECT_EQ(b.FloorBytes(0), kKeptFloorBytes) << "and nothing moved";

        // The next pipeline's breaker finds the rest of the floor, and no more.
        MemoryReservation next(&b, 0);
        EXPECT_TRUE(next.Grow(kWorkerMinimumBytes - kKeptFloorBytes));
        EXPECT_FALSE(next.Grow(1));
        MemoryReservation other(&b, 1);
        EXPECT_TRUE(other.Grow(kWorkerMinimumBytes)) << "worker 1's floor is untouched";
        EXPECT_EQ(b.HeldBytes(), b.Limit());

        // A move carries the kept count; the moved-from one holds nothing.
        MemoryReservation moved = std::move(finished);
        EXPECT_TRUE(moved.Kept());
        EXPECT_FALSE(finished.Kept());
        EXPECT_EQ(b.KeptBytes(0), kKeptFloorBytes);
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_EQ(b.KeptBytes(0), 0u);
    EXPECT_EQ(b.FloorBytes(0), 0u);
}

TEST_F(ParallelMemoryBudgetTest, KeptStateHoldsStepsTakesNoMoreKeepsNoSpare) {
    MemoryBudget b(kWorkerMinimumBytes, 1);
    {
        constexpr size_t kState = 300 * 1000;  // 4.6 steps
        MemoryReservation finished(&b, 0);
        ASSERT_TRUE(finished.Grow(kState));
        EXPECT_EQ(b.FloorBytes(0), kGrantBytes) << "alone on its worker, it took a whole grant";

        ASSERT_TRUE(MemoryReservation::KeepOnFloors({&finished}));
        EXPECT_EQ(b.FloorBytes(0), 5 * kFloorStepBytes) << "kept, it holds whole steps";
        EXPECT_EQ(b.KeptBytes(0), 5 * kFloorStepBytes);

        EXPECT_TRUE(finished.Grow(5 * kFloorStepBytes - kState)) << "what it holds still covers this";
        EXPECT_FALSE(finished.Grow(1)) << "but it takes nothing more from the budget";
        EXPECT_EQ(b.FloorBytes(0), 5 * kFloorStepBytes);

        finished.Shrink(3 * kFloorStepBytes);
        EXPECT_EQ(b.FloorBytes(0), 2 * kFloorStepBytes) << "no spare step kept";
        EXPECT_EQ(b.KeptBytes(0), 2 * kFloorStepBytes);
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_EQ(b.KeptBytes(0), 0u);
}

TEST_F(ParallelMemoryBudgetTest, KeepOnFloorsIsAllOrNothing) {
    MemoryBudget b(2 * kWorkerMinimumBytes, 2);
    {
        MemoryReservation small(&b, 0);
        MemoryReservation big(&b, 1);
        ASSERT_TRUE(small.Grow(kMiB));
        ASSERT_TRUE(big.Grow(kKeptFloorBytes + 1));
        const size_t held = b.HeldBytes();

        EXPECT_FALSE(MemoryReservation::KeepOnFloors({&small, &big})) << "worker 1's part is past the cap";
        EXPECT_FALSE(small.Kept());
        EXPECT_FALSE(big.Kept());
        EXPECT_EQ(b.HeldBytes(), held) << "refused, nothing was trimmed";
        EXPECT_EQ(b.KeptBytes(0), 0u);
        EXPECT_EQ(b.KeptBytes(1), 0u);
        EXPECT_EQ(big.LeaveFloor(), kKeptFloorBytes + 1) << "the big part leaves its floor as before";

        // Two parts on one worker count together: 1 MiB and 3 MiB and a step.
        MemoryReservation more(&b, 0);
        ASSERT_TRUE(more.Grow(kKeptFloorBytes - kMiB + kFloorStepBytes));
        EXPECT_FALSE(MemoryReservation::KeepOnFloors({&small, &more}));
        EXPECT_TRUE(MemoryReservation::KeepOnFloors({&small}));
        EXPECT_EQ(b.KeptBytes(0), kMiB);

        MemoryReservation none;
        EXPECT_FALSE(MemoryReservation::KeepOnFloors({&none})) << "without a budget there's nothing to keep";
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, KeptStatesAcrossPipelinesShareTheCap) {
    MemoryBudget b(kWorkerMinimumBytes, 1);
    {
        MemoryReservation first(&b, 0);
        ASSERT_TRUE(first.Grow(3 * kMiB));
        ASSERT_TRUE(MemoryReservation::KeepOnFloors({&first}));
        EXPECT_EQ(b.KeptBytes(0), 3 * kMiB);

        // A later pipeline's state: beside the first, 2 MiB passes the cap; 1 MiB fits.
        MemoryReservation second(&b, 0);
        ASSERT_TRUE(second.Grow(2 * kMiB));
        EXPECT_FALSE(MemoryReservation::KeepOnFloors({&second}));
        EXPECT_EQ(b.KeptBytes(0), 3 * kMiB);
        second.Shrink(kMiB);  // the caller spilled half
        EXPECT_TRUE(MemoryReservation::KeepOnFloors({&second}));
        EXPECT_EQ(b.KeptBytes(0), kKeptFloorBytes);

        // Not one more step fits; the next breaker still finds the floor less the cap.
        MemoryReservation third(&b, 0);
        ASSERT_TRUE(third.Grow(1));
        EXPECT_FALSE(MemoryReservation::KeepOnFloors({&third}));
        EXPECT_TRUE(third.Grow(kWorkerMinimumBytes - kKeptFloorBytes - 1));
        EXPECT_EQ(b.HeldBytes(), b.Limit());

        // Once the first state goes, its room is free to keep again.
        first = MemoryReservation();
        EXPECT_EQ(b.KeptBytes(0), kMiB);
        third.Shrink(third.Bytes() - 2 * kMiB);
        EXPECT_TRUE(MemoryReservation::KeepOnFloors({&third}));
        EXPECT_EQ(b.KeptBytes(0), 3 * kMiB);
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
    EXPECT_EQ(b.KeptBytes(0), 0u);
}

TEST_F(ParallelMemoryBudgetTest, KeptPartsPoolLater) {
    // One grant of shared room: a kept part can still pool, freeing its floor.
    MemoryBudget b(kWorkerMinimumBytes + kGrantBytes, 1);
    {
        MemoryReservation part(&b, 0);
        ASSERT_TRUE(part.Grow(kMiB));
        ASSERT_TRUE(MemoryReservation::KeepOnFloors({&part}));
        MemoryReservation pooled(&b, 0);
        ASSERT_TRUE(pooled.Pool({PoolPart{&part, part.Bytes()}}));
        EXPECT_EQ(b.KeptBytes(0), 0u);
        EXPECT_EQ(b.FloorBytes(0), 0u);
        EXPECT_EQ(b.HeldBytes(), kGrantBytes);
    }
    EXPECT_EQ(b.HeldBytes(), 0u);
}

TEST_F(ParallelMemoryBudgetTest, KeptBytesStayWithinTheCapAtRandom) {
    // One thread, as at Finalize: reservations on four workers grow, shrink, leave,
    // pool, keep and go at random, and every count stays within its bounds.
    constexpr unsigned kWorkers = 4;
    MemoryBudget b(kWorkers * kWorkerMinimumBytes + 2 * kGrantBytes, kWorkers);
    std::mt19937_64 rng(2026);
    uint64_t kept = 0;
    uint64_t refused = 0;
    {
        std::vector<std::optional<MemoryReservation>> r(12);
        std::vector<MemoryReservation> pools;
        for (int i = 0; i < 20000; ++i) {
            const size_t k = rng() % r.size();
            std::optional<MemoryReservation>& one = r[k];
            const uint64_t op = rng() % 100;
            if (!one) {
                one.emplace(&b, static_cast<unsigned>(k % kWorkers));
            } else if (op < 5) {
                one.reset();
            } else if (op < 15) {
                std::vector<MemoryReservation*> parts;
                for (std::optional<MemoryReservation>& x : r) {
                    if (x && !x->Kept() && rng() % 3 == 0) parts.push_back(&*x);
                }
                if (MemoryReservation::KeepOnFloors(parts)) {
                    ++kept;
                } else {
                    ++refused;
                }
            } else if (op < 20) {
                (void)one->LeaveFloor();
            } else if (op < 23) {
                std::vector<PoolPart> parts;
                for (std::optional<MemoryReservation>& x : r) {
                    if (x && x->Bytes() > 0 && rng() % 2 == 0) parts.push_back(PoolPart{&*x, rng() % (x->Bytes() + 1)});
                }
                MemoryReservation fresh(&b, 0);
                if (fresh.Pool(parts)) pools.push_back(std::move(fresh));
                if (pools.size() > 3) pools.erase(pools.begin());
            } else if (op < 65) {
                (void)one->Grow(rng() % (3 * kMiB));
            } else if (one->Bytes() > 0) {
                one->Shrink(rng() % (one->Bytes() + 1));
            }
            ASSERT_LE(b.HeldBytes(), b.Limit()) << "op " << i;
            for (unsigned w = 0; w < kWorkers; ++w) {
                ASSERT_LE(b.KeptBytes(w), kKeptFloorBytes) << "op " << i << ", worker " << w;
                ASSERT_LE(b.KeptBytes(w), b.FloorBytes(w)) << "op " << i << ", worker " << w;
                ASSERT_LE(b.FloorBytes(w), kWorkerMinimumBytes) << "op " << i << ", worker " << w;
            }
        }
    }
    EXPECT_GT(kept, 0u);
    EXPECT_GT(refused, 0u);
    EXPECT_EQ(b.HeldBytes(), 0u);
    for (unsigned w = 0; w < kWorkers; ++w) {
        EXPECT_EQ(b.KeptBytes(w), 0u) << "worker " << w;
        EXPECT_EQ(b.FloorBytes(w), 0u) << "worker " << w;
    }
}

TEST_F(ParallelMemoryBudgetTest, DefaultsComeFromTheMachineAndTheFile) {
    EXPECT_GT(DefaultMemoryLimit(), 0u);
    OpenDatabase();
    EXPECT_EQ(db_->GetDefaultMemoryLimit(), DefaultMemoryLimit());
    EXPECT_EQ(db_->GetTempDirectory(), db_file_ + ".tmp");
    db_->SetDefaultMemoryLimit(64 * kMiB);
    EXPECT_EQ(db_->GetDefaultMemoryLimit(), 64 * kMiB);
    db_->SetTempDirectory("/some/where");
    EXPECT_EQ(db_->GetTempDirectory(), "/some/where");
}

TEST_F(ParallelMemoryBudgetTest, StatsReportTheLimit) {
    OpenDatabase();
    for (unsigned threads : {2u, 1u}) {
        const QueryResult r = Run(ExecutionMode::PARALLEL, threads, 256 * kMiB);
        EXPECT_EQ(r.tuples.size(), 50u);
        const ParallelQueryStats& s = db_->LastParallelStats();
        EXPECT_EQ(s.threads, threads);
        EXPECT_EQ(s.memory_limit, 256 * kMiB);
        EXPECT_GT(s.peak_tracked_bytes, 0u);
        EXPECT_GE(s.peak_tracked_bytes, threads * kWorkerMinimumBytes) << "the floors count";
        EXPECT_LE(s.peak_tracked_bytes, s.memory_limit);
        EXPECT_EQ(s.spill_bytes_written, 0u);
        EXPECT_EQ(s.spill_bytes_read, 0u);
        EXPECT_EQ(s.spill_files, 0u);
        EXPECT_EQ(s.spill_partitions, 0u);
        EXPECT_EQ(s.spill_time.count(), 0);
    }

    // Without a limit the query takes the database's default.
    (void)Run(ExecutionMode::PARALLEL, 2, std::nullopt);
    EXPECT_EQ(db_->LastParallelStats().memory_limit, db_->GetDefaultMemoryLimit());
    db_->SetDefaultMemoryLimit(64 * kMiB);
    (void)Run(ExecutionMode::PARALLEL, 2, std::nullopt);
    EXPECT_EQ(db_->LastParallelStats().memory_limit, 64 * kMiB);

    // Tuple and vectorized modes ignore the limit and spill_everything, and leave the stats alone.
    for (ExecutionMode mode : {ExecutionMode::TUPLE, ExecutionMode::VECTORIZED}) {
        const QueryResult want = Run(mode, 0, size_t{1}, true);
        EXPECT_EQ(want.tuples.size(), 50u);
        EXPECT_EQ(db_->LastParallelStats().memory_limit, 64 * kMiB);
    }
}

TEST_F(ParallelMemoryBudgetTest, TooSmallLimitFailsTheQueryOnly) {
    OpenDatabase();
    (void)Run(ExecutionMode::PARALLEL, 2, 256 * kMiB);
    const ParallelQueryStats before = db_->LastParallelStats();

    const size_t limit = 2 * kWorkerMinimumBytes - 1;
    EXPECT_EQ(ErrorOf([&] { (void)Run(ExecutionMode::PARALLEL, 2, limit); }),
              "memory limit 16777215 is too small for 2 threads (needs at least 16777216)");
    // The error keeps the last stats.
    EXPECT_EQ(db_->LastParallelStats().memory_limit, before.memory_limit);
    EXPECT_EQ(db_->LastParallelStats().morsels, before.morsels);
    EXPECT_EQ(db_->LastParallelStats().peak_tracked_bytes, before.peak_tracked_bytes);

    // One thread fits the same limit, and the database still works.
    const QueryResult r = Run(ExecutionMode::PARALLEL, 1, limit);
    EXPECT_EQ(r.tuples.size(), 50u);
    EXPECT_EQ(db_->LastParallelStats().memory_limit, limit);
}

#ifndef NDEBUG
TEST(ParallelMemoryBudgetDeathTest, ShrinkingMoreThanHeldAsserts) {
    MemoryBudget b(64 * kMiB, 1);
    MemoryReservation r(&b, 0);
    ASSERT_TRUE(r.Grow(10));
    EXPECT_DEATH(r.Shrink(11), "Shrink past what the reservation holds");
}

TEST(ParallelMemoryBudgetDeathTest, PoolingAPartTwiceAsserts) {
    MemoryBudget b(64 * kMiB, 1);
    MemoryReservation part(&b, 0);
    ASSERT_TRUE(part.Grow(10));
    MemoryReservation pooled(&b, 0);
    EXPECT_DEATH((void)pooled.Pool({PoolPart{&part, 5}, PoolPart{&part, 5}}), "a part listed twice");
}

TEST(ParallelMemoryBudgetDeathTest, ReservationOutlivingItsBudgetAsserts) {
    const auto outlive = [] {
        std::optional<MemoryReservation> r;
        MemoryBudget b(64 * kMiB, 1);
        r.emplace(&b, 0);
        (void)r->Grow(10);
    };
    EXPECT_DEATH(outlive(), "a reservation outlived its memory budget");
}
#endif

}  // namespace shilmandb::parallel
