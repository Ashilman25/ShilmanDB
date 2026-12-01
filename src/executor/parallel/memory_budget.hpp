#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

// Memory beyond the floors goes out in grants of this size,
// and so does a floor with one reservation.
inline constexpr size_t kGrantBytes = size_t{4} << 20;

// Memory held back for each worker, so one worker can't starve the rest.
inline constexpr size_t kWorkerMinimumBytes = size_t{8} << 20;

static_assert(kWorkerMinimumBytes % kGrantBytes == 0, "a floor is whole grants");

// A floor shared by several reservations goes out in steps of this size:
// one spill partition buffer, so every breaker on a worker gets some room.
inline constexpr size_t kFloorStepBytes = size_t{64} << 10;

static_assert(kGrantBytes % kFloorStepBytes == 0, "a grant is whole steps");

// Finished state one worker may keep on its floor at once, when nothing can pool
inline constexpr size_t kKeptFloorBytes = kWorkerMinimumBytes / 2;

static_assert(kKeptFloorBytes % kFloorStepBytes == 0, "kept state is whole steps");

// Spill totals for a query, added to by every worker,
// and the temp directories its spills made.
struct SpillCounters {
    std::atomic<uint64_t> bytes_written{0}, bytes_read{0}, files{0}, partitions{0};
    std::atomic<int64_t> nanos{0};  // time writing and reading, summed over workers
    std::mutex dirs_mutex;
    std::vector<std::string> made_dirs;  // guarded by dirs_mutex
};

// One query's operator memory: a ceiling, a minimum held back per worker, grants beyond it.
// Safe to use from any thread; held bytes never pass the limit.
class MemoryBudget {
public:
    MemoryBudget(size_t limit_bytes, unsigned workers);  // throws the too-small error
    ~MemoryBudget();                                     // Debug: every reservation and grant came back

    MemoryBudget(const MemoryBudget&) = delete;
    MemoryBudget& operator=(const MemoryBudget&) = delete;

    [[nodiscard]] size_t Limit() const { return limit_; }

    // Bytes granted to live reservations right now, floors and beyond; 0 once all are gone.
    [[nodiscard]] size_t HeldBytes() const;

    // Every floor plus the most granted beyond them, so it starts at the floors.
    // Bytes LeaveFloor moves to the shared pool count again here.
    [[nodiscard]] size_t PeakBytes() const;  // floors included

    // Bytes taken from this worker's floor right now, by all its reservations.
    [[nodiscard]] size_t FloorBytes(unsigned worker) const;

    // The part of FloorBytes that kept finished state holds; at most kKeptFloorBytes.
    [[nodiscard]] size_t KeptBytes(unsigned worker) const;

private:
    friend class MemoryReservation;

    // One worker's floor: what its reservations took, and how many it has.
    // Each on its own cache line, so workers never write to a shared one.
    struct alignas(128) WorkerFloor {
        std::atomic<size_t> used{0};
        std::atomic<unsigned> reservations{0};
        std::atomic<size_t> kept{0};
    };

    // A worker's floor unit: a grant for its only reservation, else a step.
    [[nodiscard]] size_t FloorUnit(unsigned worker) const;

    // Takes `bytes` for a worker, free floor first, the rest in whole shared grants.
    // All or nothing.
    [[nodiscard]] bool Take(unsigned worker, size_t bytes, size_t& from_floor, size_t& from_shared);

    // Takes `bytes` (whole grants) from the shared pool alone; all or nothing.
    [[nodiscard]] bool TakeShared(size_t bytes);

    // Gives back what Take handed out.
    void Give(unsigned worker, size_t from_floor, size_t from_shared);

    // Moves up to `bytes` of a worker's floor use into whole shared grants (`granted`).
    // Returns the floor bytes moved.
    [[nodiscard]] size_t MoveToShared(unsigned worker, size_t bytes, size_t& granted);

    size_t limit_;
    unsigned workers_;
    size_t shared_capacity_;                            // the limit minus every floor
    std::unique_ptr<WorkerFloor[]> floors_;  // per worker, shared by its reservations
    std::atomic<size_t> shared_used_{0};
    std::atomic<size_t> shared_peak_{0};
};

class MemoryReservation;

// Bytes one reservation hands over to MemoryReservation::Pool.
struct PoolPart {
    MemoryReservation* from{nullptr};
    size_t bytes{0};
};

// What one worker holds for one breaker; returns everything when destroyed. Movable, not copyable.
// One reservation is used by one thread at a time.
class MemoryReservation {
public:
    MemoryReservation() = default;  // no budget: every Grow succeeds
    MemoryReservation(MemoryBudget* budget, unsigned worker);
    ~MemoryReservation();

    MemoryReservation(MemoryReservation&& other) noexcept;
    MemoryReservation& operator=(MemoryReservation&& other) noexcept;
    MemoryReservation(const MemoryReservation&) = delete;
    MemoryReservation& operator=(const MemoryReservation&) = delete;

    // False: over the budget, so spill. A kept reservation never takes more.
    [[nodiscard]] bool Grow(size_t bytes);

    // Stops using bytes; keeps a spare so the next Grow needn't touch the budget:
    // a shared grant, or one floor unit: a grant alone, else a step.
    // A kept reservation keeps no spare.
    void Shrink(size_t bytes);

    [[nodiscard]] size_t Bytes() const { return bytes_; }

    // At Finalize, for state outliving its pipeline: frees slack, moves floor bytes to shared.
    // Returns floor bytes in use; loop spill, Shrink(spilled), LeaveFloor() until it returns 0.
    // A kept reservation may stay on its floor: 0, nothing moved.
    [[nodiscard]] size_t LeaveFloor();

    // Moves the parts' bytes here, rounded once, held and grown in shared grants only.
    // All or nothing: false and unchanged if the shared pool can't; parts drop unneeded grants.
    [[nodiscard]] bool Pool(const std::vector<PoolPart>& parts);

    // At Finalize, when nothing can pool: keeps finished parts on their floors, in steps,
    // if each worker's kept state stays within kKeptFloorBytes. All or nothing.
    // One caller at a time: at Finalize, on the calling thread.
    [[nodiscard]] static bool KeepOnFloors(const std::vector<MemoryReservation*>& parts);

    // True once KeepOnFloors kept this reservation.
    [[nodiscard]] bool Kept() const { return kept_; }

private:
    // What still covers bytes_, {floor bytes in whole units, shared grants}, past a spare
    // if asked. Floor bytes cover first, so shared grants go back first;
    // after LeaveFloor shared grants cover first, so floor bytes go back first.
    [[nodiscard]] std::pair<size_t, size_t> Needed(bool keep_spare, size_t unit) const;

    // Hands back shared grants and floor units no longer needed, past a spare if asked.
    // After LeaveFloor, floor bytes go first and the spare is only ever a shared grant.
    void ReleaseSlack(bool keep_spare);

    // Gives floor and shared bytes back to the budget, and to the worker's kept count.
    void GiveBack(size_t floor, size_t shared);

    // Gives back everything and stops counting on the worker's floor.
    void Drop();

    MemoryBudget* budget_{nullptr};
    unsigned worker_{0};
    size_t bytes_{0};        // what the owner says it uses
    size_t from_floor_{0};   // taken from the worker's floor, in whole steps
    size_t from_shared_{0};  // grants taken beyond the floors
    size_t floor_unit_{kGrantBytes};  // set at each take: a grant if alone on the worker, else a step
    bool left_floor_{false}; // LeaveFloor was called: give floor bytes back first
    bool shared_only_{false}; // holds pooled bytes: grows from the shared pool alone
    bool kept_{false};        // finished state kept on its floor: counted there, takes no more
};

// Pools each part's bytes_of(part) into one shared reservation and sets each part's `pooled`.
// nullopt, with nothing changed, without a budget or when the shared pool refuses.
template <typename PartAt, typename BytesOf>
[[nodiscard]] std::optional<MemoryReservation> PoolParts(MemoryBudget* budget, size_t count, PartAt part_at, BytesOf bytes_of) {
    if (budget == nullptr) return std::nullopt;
    std::vector<PoolPart> list;
    list.reserve(count);
    for (size_t i = 0; i < count; ++i) list.push_back(PoolPart{&part_at(i).reservation, bytes_of(part_at(i))});
    MemoryReservation pooled(budget, 0);
    if (!pooled.Pool(list)) return std::nullopt;
    for (size_t i = 0; i < count; ++i) part_at(i).pooled = true;
    return pooled;
}

[[nodiscard]] size_t DefaultMemoryLimit();  // physical memory / 4

// Tests only: lowers the kept cap to `bytes`; kKeptFloorBytes restores it.
// At 0 no floor bytes are kept; a part needing none is still marked kept.
// Set on the calling thread between queries; KeepOnFloors reads it at Finalize.
void SetKeptFloorBytesForTest(size_t bytes);

}  // namespace shilmandb::parallel
