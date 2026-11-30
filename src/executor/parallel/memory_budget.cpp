#include "executor/parallel/memory_budget.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <cassert>
#include <limits>
#include <string>
#include <utility>

#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

namespace shilmandb::parallel {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

// The whole units that cover bytes.
constexpr size_t RoundUp(size_t bytes, size_t unit) {
    return (bytes / unit + (bytes % unit != 0 ? 1 : 0)) * unit;
}

// The whole grants that cover bytes.
constexpr size_t RoundUpToGrants(size_t bytes) {
    return RoundUp(bytes, kGrantBytes);
}

// What's left of a after b, or 0.
constexpr size_t Above(size_t a, size_t b) {
    return a > b ? a - b : 0;
}

// The part of `held` that covers `need` in whole units.
constexpr size_t Cover(size_t held, size_t need, size_t unit) {
    return std::min(held, RoundUp(need, unit));
}

// The most bytes a reservation counts: room to round up and add a spare grant.
constexpr size_t kMostGranted = std::numeric_limits<size_t>::max() / kGrantBytes * kGrantBytes - kGrantBytes;

// True when no reservation is listed twice.
[[maybe_unused]] bool ListedOnce(const std::vector<PoolPart>& parts) {
    std::vector<const MemoryReservation*> seen;
    for (const PoolPart& p : parts) seen.push_back(p.from);
    std::sort(seen.begin(), seen.end());
    return std::adjacent_find(seen.begin(), seen.end()) == seen.end();
}

// Raises peak to at least value.
void RaiseTo(std::atomic<size_t>& peak, size_t value) {
    size_t cur = peak.load(kRelaxed);
    while (cur < value && !peak.compare_exchange_weak(cur, value, kRelaxed)) {}
}

}  // namespace

// Refuses a limit that can't hold every worker's floor.
MemoryBudget::MemoryBudget(size_t limit_bytes, unsigned workers) : limit_(limit_bytes), workers_(workers), floors_(std::make_unique<WorkerFloor[]>(workers)) {
    const size_t floors = size_t{workers} * kWorkerMinimumBytes;
    if (limit_bytes < floors) {
        throw DatabaseException("memory limit " + std::to_string(limit_bytes) + " is too small for " + std::to_string(workers) + " threads (needs at least " + std::to_string(floors) + ")");
    }
    shared_capacity_ = limit_bytes - floors;
}

// Every reservation must go before its budget; Debug checks that all did, grants and all.
MemoryBudget::~MemoryBudget() {
#ifndef NDEBUG
    unsigned live = 0;
    for (unsigned w = 0; w < workers_; ++w) live += floors_[w].reservations.load(kRelaxed);
    assert(HeldBytes() == 0 && live == 0 && "a reservation outlived its memory budget");
#endif
}

// Each part stays within its share of the limit, so the sum can't pass it.
size_t MemoryBudget::HeldBytes() const {
    size_t held = shared_used_.load(kRelaxed);
    for (unsigned w = 0; w < workers_; ++w) held += floors_[w].used.load(kRelaxed);
    return held;
}

// The floors are counted whether or not they're used.
size_t MemoryBudget::PeakBytes() const {
    return size_t{workers_} * kWorkerMinimumBytes + shared_peak_.load(kRelaxed);
}

// What the worker's reservations hold on its floor.
size_t MemoryBudget::FloorBytes(unsigned worker) const {
    return floors_[worker].used.load(kRelaxed);
}

// One reservation has the floor to itself, so whole grants waste nothing others could use.
size_t MemoryBudget::FloorUnit(unsigned worker) const {
    return floors_[worker].reservations.load(kRelaxed) > 1 ? kFloorStepBytes : kGrantBytes;
}

// The floor's free bytes first, the rest as shared grants; undone if those fail.
bool MemoryBudget::Take(unsigned worker, size_t bytes, size_t& from_floor, size_t& from_shared) {
    std::atomic<size_t>& floor = floors_[worker].used;
    size_t used = floor.load(kRelaxed);
    size_t take = 0;
    do {
        take = std::min(bytes, kWorkerMinimumBytes - used);
    } while (take > 0 && !floor.compare_exchange_weak(used, used + take, kRelaxed));

    const size_t rest = RoundUpToGrants(bytes - take);
    if (rest > 0 && !TakeShared(rest)) {
        if (take > 0) floor.fetch_sub(take, kRelaxed);
        return false;
    }
    from_floor = take;
    from_shared = rest;
    return true;
}

// Raises the shared count, or leaves it alone if that would pass its capacity.
bool MemoryBudget::TakeShared(size_t bytes) {
    size_t shared = shared_used_.load(kRelaxed);
    do {
        if (bytes > shared_capacity_ - shared) return false;
    } while (!shared_used_.compare_exchange_weak(shared, shared + bytes, kRelaxed));
    RaiseTo(shared_peak_, shared + bytes);
    return true;
}

// Lowers the counters by what a reservation hands back.
void MemoryBudget::Give(unsigned worker, size_t from_floor, size_t from_shared) {
    if (from_floor > 0) floors_[worker].used.fetch_sub(from_floor, kRelaxed);
    if (from_shared > 0) shared_used_.fetch_sub(from_shared, kRelaxed);
}

// Whole grants, as room allows, each holding up to a grant of floor bytes.
// The shared count rises first, so the floor bytes stay taken while it can fail.
size_t MemoryBudget::MoveToShared(unsigned worker, size_t bytes, size_t& granted) {
    size_t shared = shared_used_.load(kRelaxed);
    size_t grants = 0;
    do {
        const size_t room = (shared_capacity_ - shared) / kGrantBytes * kGrantBytes;
        grants = std::min(RoundUpToGrants(bytes), room);
    } while (grants > 0 && !shared_used_.compare_exchange_weak(shared, shared + grants, kRelaxed));

    granted = grants;
    if (grants == 0) return 0;
    RaiseTo(shared_peak_, shared + grants);
    const size_t moved = std::min(bytes, grants);
    floors_[worker].used.fetch_sub(moved, kRelaxed);
    return moved;
}

// The worker index picks the floor this reservation draws on; the floor counts it.
MemoryReservation::MemoryReservation(MemoryBudget* budget, unsigned worker) : budget_(budget), worker_(worker) {
    if (budget_ == nullptr) return;
    if (worker >= budget_->workers_) {
        throw DatabaseException("worker " + std::to_string(worker) + " is past the budget's " + std::to_string(budget_->workers_) + " workers");
    }
    budget_->floors_[worker].reservations.fetch_add(1, kRelaxed);
}

// Gives back every grant, spare included.
MemoryReservation::~MemoryReservation() {
    Drop();
}

// Takes over other's grants and its place on the floor; other is left holding nothing.
MemoryReservation::MemoryReservation(MemoryReservation&& other) noexcept : budget_(std::exchange(other.budget_, nullptr)),
      worker_(std::exchange(other.worker_, 0)), bytes_(std::exchange(other.bytes_, 0)), from_floor_(std::exchange(other.from_floor_, 0)), from_shared_(std::exchange(other.from_shared_, 0)),
      floor_unit_(std::exchange(other.floor_unit_, kGrantBytes)), left_floor_(std::exchange(other.left_floor_, false)), shared_only_(std::exchange(other.shared_only_, false)) {}

// Returns what this held, then takes over other's bytes.
MemoryReservation& MemoryReservation::operator=(MemoryReservation&& other) noexcept {
    if (this == &other) return *this;
    Drop();

    budget_ = std::exchange(other.budget_, nullptr);
    worker_ = std::exchange(other.worker_, 0);

    bytes_ = std::exchange(other.bytes_, 0);
    from_floor_ = std::exchange(other.from_floor_, 0);
    from_shared_ = std::exchange(other.from_shared_, 0);
    floor_unit_ = std::exchange(other.floor_unit_, kGrantBytes);
    left_floor_ = std::exchange(other.left_floor_, false);
    shared_only_ = std::exchange(other.shared_only_, false);
    return *this;
}

// Gives back every grant; a pooled one already stopped counting on the floor.
void MemoryReservation::Drop() {
    bytes_ = 0;
    ReleaseSlack(false);
    if (budget_ != nullptr && !shared_only_) budget_->floors_[worker_].reservations.fetch_sub(1, kRelaxed);
}

// Fits in what's held without touching the budget; else takes floor units, then whole grants.
bool MemoryReservation::Grow(size_t bytes) {
    if (budget_ == nullptr) {
        bytes_ += bytes;
        return true;
    }
    const size_t limit = budget_->Limit();
    if (bytes > limit - bytes_) return false;
    const size_t total = bytes_ + bytes;
    const size_t held = from_floor_ + from_shared_;
    if (total <= held) {
        bytes_ = total;
        return true;
    }

    if (total > kMostGranted) return false;
    size_t floor = 0;
    size_t shared = 0;
    if (shared_only_) {
        shared = RoundUpToGrants(total) - held;
        if (!budget_->TakeShared(shared)) return false;
    } else {
        floor_unit_ = budget_->FloorUnit(worker_);
        if (!budget_->Take(worker_, RoundUp(total, floor_unit_) - held, floor, shared)) return false;
    }
    from_floor_ += floor;
    from_shared_ += shared;
    bytes_ = total;
    return true;
}

// Keeps a spare, so alternating Grow and Shrink on a boundary stays local.
// After LeaveFloor it frees floor bytes first and keeps no spare on the floor.
void MemoryReservation::Shrink(size_t bytes) {
    assert(bytes <= bytes_ && "Shrink past what the reservation holds");
    bytes_ -= std::min(bytes, bytes_);
    ReleaseSlack(true);
}

// Frees unused bytes, floor first, then moves floor bytes in use to shared grants.
// Its own split follows the counters, so later releases go to the right one.
size_t MemoryReservation::LeaveFloor() {
    if (budget_ == nullptr) return 0;
    left_floor_ = true;
    ReleaseSlack(false);
    if (from_floor_ == 0) return 0;
    size_t granted = 0;
    const size_t moved = budget_->MoveToShared(worker_, from_floor_, granted);
    from_floor_ -= moved;
    from_shared_ += granted;
    return bytes_ > from_shared_ ? bytes_ - from_shared_ : 0;
}

// Each part keeps what its other bytes need, shared first, and from now on
// gives back floor bytes first. The shared count rises before floor counts fall.
bool MemoryReservation::Pool(const std::vector<PoolPart>& parts) {
    assert(ListedOnce(parts) && "a part listed twice would count its shared grants twice");
    size_t total = bytes_;
    for (const PoolPart& p : parts) {
        assert(p.from != this && p.from->budget_ == budget_ && "parts pool into another reservation of their budget");
        assert(p.bytes <= p.from->bytes_ && "Pool past what a part holds");
        total += p.bytes;
    }
    if (budget_ == nullptr) {
        for (const PoolPart& p : parts) p.from->bytes_ -= p.bytes;
        bytes_ = total;
        return true;
    }
    assert(from_floor_ == 0 && "a pooling reservation holds no floor grants");

    // Shared grants already here, and those the parts give up, count toward the need.
    size_t have = from_shared_;
    for (const PoolPart& p : parts) {
        const MemoryReservation& r = *p.from;
        have += r.from_shared_ - std::min(r.from_shared_, RoundUpToGrants(r.bytes_ - p.bytes));
    }
    const size_t need = RoundUpToGrants(total);
    if (need > have && !budget_->TakeShared(need - have)) return false;

    // It can't fail now. Held in shared grants only, it stops counting on the floor.
    if (!shared_only_) budget_->floors_[worker_].reservations.fetch_sub(1, kRelaxed);
    shared_only_ = true;
    for (const PoolPart& p : parts) {
        MemoryReservation& r = *p.from;
        r.bytes_ -= p.bytes;
        const size_t keep_shared = std::min(r.from_shared_, RoundUpToGrants(r.bytes_));
        const size_t keep_floor = Cover(r.from_floor_, Above(r.bytes_, keep_shared), r.floor_unit_);
        assert(keep_floor + keep_shared >= r.bytes_ && "a part held fewer grants than its bytes need");
        budget_->Give(r.worker_, r.from_floor_ - keep_floor, 0);
        r.from_floor_ = keep_floor;
        r.from_shared_ = keep_shared;
        r.left_floor_ = true;
    }
    if (have > need) budget_->Give(worker_, 0, have - need);
    bytes_ = total;
    from_shared_ = need;
    return true;
}

// Keeps what bytes_ still needs, in grants and floor units. Shared grants go back first,
// for others, except after LeaveFloor, when the floor must empty for the next pipeline.
// A spare grant on the shared side keeps churn there off the shared count.
void MemoryReservation::ReleaseSlack(bool keep_spare) {
    if (budget_ == nullptr) return;
    const size_t shared_spare = keep_spare ? kGrantBytes : 0;
    size_t keep_floor = 0;
    size_t keep_shared = 0;
    if (left_floor_) {
        keep_floor = Cover(from_floor_, Above(bytes_, from_shared_), floor_unit_);
        keep_shared = Cover(from_shared_, Above(bytes_ + shared_spare, keep_floor), kGrantBytes);
    } else {
        const size_t floor_spare = keep_spare ? floor_unit_ : 0;
        keep_shared = Cover(from_shared_, Above(bytes_ + shared_spare, from_floor_), kGrantBytes);
        keep_floor = Cover(from_floor_, Above(bytes_ + floor_spare, keep_shared), floor_unit_);
    }
    const size_t floor = from_floor_ - keep_floor;
    const size_t shared = from_shared_ - keep_shared;
    if (floor == 0 && shared == 0) return;
    budget_->Give(worker_, floor, shared);
    from_floor_ = keep_floor;
    from_shared_ = keep_shared;
}

// A quarter of the machine's memory; 1 GiB if the system won't say.
size_t DefaultMemoryLimit() {
    uint64_t physical = 0;
#ifdef __APPLE__
    size_t size = sizeof(physical);
    if (sysctlbyname("hw.memsize", &physical, &size, nullptr, 0) != 0) physical = 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) physical = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
#endif
    if (physical == 0) return size_t{1} << 30;
    return static_cast<size_t>(physical / 4);
}

}  // namespace shilmandb::parallel
