#include <gtest/gtest.h>
#include "buffer/buffer_pool_manager.hpp"
#include "buffer/eviction_policy_factory.hpp"
#include "common/exception.hpp"
#include "storage/columnar/encoding.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace shilmandb {
namespace {

// The policies the engine can run without a model
constexpr EvictionPolicyKind kKinds[] = {
    EvictionPolicyKind::LRU, EvictionPolicyKind::CLOCK, EvictionPolicyKind::LRU2,
    EvictionPolicyKind::ARC, EvictionPolicyKind::LIRS,
};

// One call the pool made on its policy
struct PolicyCall {
    enum class Kind : uint8_t { RECORD, RECORD_PAGE, RECORD_TYPED, SET_EVICTABLE, EVICT, EVICT_PAGE, REMOVE, RESET };
    Kind kind{Kind::RECORD};
    frame_id_t frame{0};
    page_id_t page{INVALID_PAGE_ID};
    int64_t detail{0};  // the access type, the evictable flag, or the victim (-1 for none)

    bool operator==(const PolicyCall& other) const {
        return kind == other.kind && frame == other.frame && page == other.page && detail == other.detail;
    }
};

std::ostream& operator<<(std::ostream& out, const PolicyCall& call) {
    return out << "{kind " << static_cast<int>(call.kind) << ", frame " << call.frame << ", page " << call.page
               << ", detail " << call.detail << "}";
}

// Forwards every call to a real policy and writes each one down
class RecordingPolicy : public EvictionPolicy {
public:
    using Kind = PolicyCall::Kind;

    explicit RecordingPolicy(std::unique_ptr<EvictionPolicy> inner) : inner_(std::move(inner)) {}

    void RecordAccess(frame_id_t frame_id) override {
        calls_.push_back({Kind::RECORD, frame_id, INVALID_PAGE_ID, 0});
        inner_->RecordAccess(frame_id);
    }
    void RecordAccess(frame_id_t frame_id, page_id_t page_id) override {
        calls_.push_back({Kind::RECORD_PAGE, frame_id, page_id, 0});
        inner_->RecordAccess(frame_id, page_id);
    }
    void RecordAccess(frame_id_t frame_id, page_id_t page_id, AccessType type) override {
        calls_.push_back({Kind::RECORD_TYPED, frame_id, page_id, static_cast<int64_t>(type)});
        inner_->RecordAccess(frame_id, page_id, type);
    }
    void SetEvictable(frame_id_t frame_id, bool evictable) override {
        calls_.push_back({Kind::SET_EVICTABLE, frame_id, INVALID_PAGE_ID, evictable ? 1 : 0});
        inner_->SetEvictable(frame_id, evictable);
    }
    std::optional<frame_id_t> Evict() override {
        const auto victim = inner_->Evict();
        calls_.push_back({Kind::EVICT, 0, INVALID_PAGE_ID, victim ? static_cast<int64_t>(*victim) : -1});
        return victim;
    }
    std::optional<frame_id_t> Evict(page_id_t incoming_page) override {
        const auto victim = inner_->Evict(incoming_page);
        calls_.push_back({Kind::EVICT_PAGE, 0, incoming_page, victim ? static_cast<int64_t>(*victim) : -1});
        return victim;
    }
    void Remove(frame_id_t frame_id) override {
        calls_.push_back({Kind::REMOVE, frame_id, INVALID_PAGE_ID, 0});
        inner_->Remove(frame_id);
    }
    size_t Size() const override { return inner_->Size(); }
    [[nodiscard]] bool UsesAccessTypes() const override { return inner_->UsesAccessTypes(); }
    void Reset() override {
        calls_.push_back({Kind::RESET, 0, INVALID_PAGE_ID, 0});
        inner_->Reset();
    }

    [[nodiscard]] const std::vector<PolicyCall>& Calls() const { return calls_; }

private:
    std::unique_ptr<EvictionPolicy> inner_;
    std::vector<PolicyCall> calls_;
};

// Records like RecordingPolicy, and can make one page's next RecordAccess sleep,
// which the pool calls with its latch held
class StallingPolicy : public RecordingPolicy {
public:
    using RecordingPolicy::RecordingPolicy;

    void RecordAccess(frame_id_t frame_id, page_id_t page_id) override {
        if (stall_page_.load() == page_id) {
            stall_page_.store(INVALID_PAGE_ID);
            stalled_.store(true);
            std::this_thread::sleep_for(stall_for_);
        }
        RecordingPolicy::RecordAccess(frame_id, page_id);
    }

    // Set before the stalling thread starts
    void StallNext(page_id_t page_id, std::chrono::milliseconds how_long) {
        stall_for_ = how_long;
        stall_page_.store(page_id);
    }
    void WaitUntilStalled() const {
        while (!stalled_.load()) std::this_thread::yield();
    }

private:
    std::atomic<page_id_t> stall_page_{INVALID_PAGE_ID};
    std::atomic<bool> stalled_{false};
    std::chrono::milliseconds stall_for_{0};
};

// Holds threads until all of them have arrived, then lets them go together
class StartGate {
public:
    explicit StartGate(int count) : waiting_(count) {}

    void ArriveAndWait() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (--waiting_ == 0) {
            cv_.notify_all();
            return;
        }
        cv_.wait(lock, [this] { return waiting_ == 0; });
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    int waiting_;
};

// Aborts with a message if not done in time, so a deadlock fails, not hangs
class Watchdog {
public:
    Watchdog(std::chrono::seconds limit, std::string what)
        : thread_([this, limit, what = std::move(what)] {
              std::unique_lock<std::mutex> lock(mutex_);
              if (!cv_.wait_for(lock, limit, [this] { return done_; })) {
                  std::fprintf(stderr, "watchdog: %s did not finish in %lld s\n", what.c_str(),
                               static_cast<long long>(limit.count()));
                  std::abort();
              }
          }) {}

    ~Watchdog() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }

    Watchdog(const Watchdog&) = delete;
    Watchdog& operator=(const Watchdog&) = delete;

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_{false};
    std::thread thread_;  // last, so the members above exist before it starts
};

// Writes count plain pages, each starting with its own page id
void WritePlainPages(const std::string& path, page_id_t count) {
    DiskManager dm(path);
    std::vector<char> page(PAGE_SIZE, 0);
    for (page_id_t pid = 0; pid < count; ++pid) {
        std::memcpy(page.data(), &pid, sizeof(pid));
        dm.WritePage(pid, page.data());
    }
}

constexpr size_t kPayloadStart = kPageHeaderSize;

// The payload byte at offset i of page pid
char PayloadByte(page_id_t pid, size_t i) {
    return static_cast<char>((pid * 131u + i * 7u) & 0xFFu);
}

// Writes count sealed columnar data pages; each payload names its page
void WriteColumnarPages(const std::string& path, page_id_t count) {
    DiskManager dm(path);
    std::vector<char> page(PAGE_SIZE, 0);
    for (page_id_t pid = 0; pid < count; ++pid) {
        ColumnarPageHeader header;
        header.kind = static_cast<uint8_t>(PageKind::DATA);
        header.encoding = static_cast<uint8_t>(Encoding::PLAIN);
        header.first_row = pid;
        std::memcpy(page.data(), &header, sizeof(header));
        std::memcpy(page.data() + kPayloadStart, &pid, sizeof(pid));
        for (size_t i = kPayloadStart + sizeof(pid); i < PAGE_SIZE; ++i) {
            page[i] = PayloadByte(pid, i);
        }
        SealPages(page.data(), 1, pid);
        dm.WritePage(pid, page.data());
    }
}

// True when the page's checksum holds for pid and its payload names pid
bool ColumnarPageIs(const char* page, page_id_t pid) {
    if (!VerifyPage(page, pid)) return false;
    page_id_t stored;
    std::memcpy(&stored, page + kPayloadStart, sizeof(stored));
    if (stored != pid) return false;
    for (size_t i = kPayloadStart + sizeof(pid); i < PAGE_SIZE; ++i) {
        if (page[i] != PayloadByte(pid, i)) return false;
    }
    return true;
}

std::string ReadFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Batch lengths around the 64 pages a columnar reader pins at once
constexpr size_t kEdgeBatchSizes[] = {1, 63, 64, 65};
// Edge batches start here, past the pages that fill or hold the pool
constexpr page_id_t kEdgeFirstPage = 300;

// Pages first, first + 1, ..., count of them
std::vector<page_id_t> PageRun(page_id_t first, size_t count) {
    std::vector<page_id_t> pages(count);
    std::iota(pages.begin(), pages.end(), first);
    return pages;
}

// Every frame's pin count, in frame order
std::vector<int> PinCounts(const BufferPoolManager& bpm) {
    std::vector<int> pins;
    for (size_t f = 0; f < bpm.GetPoolSize(); ++f) pins.push_back(bpm.GetPage(static_cast<frame_id_t>(f)).GetPinCount());
    return pins;
}

// The page each frame holds, in frame order
std::vector<page_id_t> FramePages(const BufferPoolManager& bpm) {
    std::vector<page_id_t> held;
    for (size_t f = 0; f < bpm.GetPoolSize(); ++f) held.push_back(bpm.GetPage(static_cast<frame_id_t>(f)).GetPageId());
    return held;
}

// Read calls a batch makes: one per run of adjacent misses its walk pins.
// The walk stops at a page it is already reading; the rest go singly.
uint64_t ExpectedBatchReads(const std::vector<page_id_t>& ids, const std::vector<bool>& miss, size_t got) {
    size_t walk_end = got;
    std::set<page_id_t> missed;
    for (size_t i = 0; i < got; ++i) {
        if (missed.count(ids[i]) > 0) {
            walk_end = i;
            break;
        }
        if (miss[i]) missed.insert(ids[i]);
    }
    uint64_t runs = 0;
    for (size_t i = 0; i < walk_end; ++i) {
        // The engine's run rule, invalid-page checks included
        const bool follows = i > 0 && miss[i - 1] && ids[i - 1] != INVALID_PAGE_ID && ids[i] != INVALID_PAGE_ID &&
                             ids[i] == ids[i - 1] + 1;
        if (miss[i] && !follows) ++runs;
    }
    return runs;
}

// Two pools over one file and policy kind: the mode off, and on
struct OffOnPools {
    OffOnPools(const std::string& path, size_t frames, EvictionPolicyKind kind) : off_dm(path), on_dm(path) {
        auto off_policy = std::make_unique<RecordingPolicy>(MakeEvictionPolicy(kind, frames));
        auto on_policy = std::make_unique<RecordingPolicy>(MakeEvictionPolicy(kind, frames));
        off_calls = off_policy.get();
        on_calls = on_policy.get();
        off = std::make_unique<BufferPoolManager>(frames, &off_dm, std::move(off_policy));
        on = std::make_unique<BufferPoolManager>(frames, &on_dm, std::move(on_policy));
        on->SetConcurrent(true);
    }
    ~OffOnPools() { on->SetConcurrent(false); }

    OffOnPools(const OffOnPools&) = delete;
    OffOnPools& operator=(const OffOnPools&) = delete;

    DiskManager off_dm;
    DiskManager on_dm;
    const RecordingPolicy* off_calls{nullptr};
    const RecordingPolicy* on_calls{nullptr};
    std::unique_ptr<BufferPoolManager> off;
    std::unique_ptr<BufferPoolManager> on;
};

// Both pools' policies saw the same calls, in the same order
void ExpectSameCalls(const RecordingPolicy& off, const RecordingPolicy& on) {
    ASSERT_EQ(off.Calls().size(), on.Calls().size());
    for (size_t i = 0; i < off.Calls().size(); ++i) {
        ASSERT_EQ(off.Calls()[i], on.Calls()[i]) << "policy call " << i;
    }
}

// Everything a twin run produced
struct TwinRun {
    std::vector<PolicyCall> calls;
    std::vector<int64_t> results;  // what each operation returned
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t visits{0};
    std::string trace;
};

enum class TwinMode { OFF, ON, ON_THEN_OFF };

constexpr size_t kTwinFrames = 64;
constexpr page_id_t kTwinStartPages = 360;
constexpr page_id_t kTwinMaxPages = 400;
constexpr int kTwinOps = 200000;
constexpr size_t kTwinMaxPinned = 8;
constexpr uint32_t kTwinSeed = 20261118;
constexpr int kBatchTwinOps = 40000;
constexpr size_t kBatchTwinMaxRun = 40;
constexpr size_t kBatchTwinMaxHeld = 2;  // batches pinned at once; with the single pins, more than the pool

class BufferPoolConcurrentTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::string twin_file_;
    std::string trace_file_;
    std::string twin_trace_file_;

    void SetUp() override {
        const auto dir = std::filesystem::temp_directory_path();
        const std::string pid = std::to_string(::getpid());
        db_file_ = (dir / ("shilmandb_bpm_concurrent_" + pid + ".db")).string();
        twin_file_ = (dir / ("shilmandb_bpm_concurrent_twin_" + pid + ".db")).string();
        trace_file_ = (dir / ("shilmandb_bpm_concurrent_" + pid + ".csv")).string();
        twin_trace_file_ = (dir / ("shilmandb_bpm_concurrent_twin_" + pid + ".csv")).string();
        RemoveFiles();
    }

    void TearDown() override { RemoveFiles(); }

    void RemoveFiles() {
        for (const auto& path : {db_file_, twin_file_, trace_file_, twin_trace_file_}) {
            std::filesystem::remove(path);
        }
    }

    // Runs one fixed random sequence of fetches, unpins, new pages and flushes
    static void RunTwin(const std::string& db_path, const std::string& trace_path, EvictionPolicyKind kind,
                        TwinMode mode, TwinRun* out) {
        std::filesystem::remove(db_path);
        WritePlainPages(db_path, kTwinStartPages);
        DiskManager dm(db_path);
        auto recorder = std::make_unique<RecordingPolicy>(MakeEvictionPolicy(kind, kTwinFrames));
        const RecordingPolicy* recording = recorder.get();
        BufferPoolManager bpm(kTwinFrames, &dm, std::move(recorder));

        if (mode == TwinMode::ON_THEN_OFF) {
            bpm.SetConcurrent(true);
            bpm.SetConcurrent(false);
        }
        if (mode == TwinMode::ON) {
            bpm.SetConcurrent(true);
            ASSERT_TRUE(bpm.IsConcurrent());
        }
        bpm.EnableTracing(trace_path);

        std::mt19937 rng(kTwinSeed);
        std::vector<page_id_t> pinned;
        const Page* first_frame = &bpm.GetPage(0);
        auto& results = out->results;

        // Hot pages half the time, so there are hits and repeats as well as misses
        auto pick_page = [&] {
            const page_id_t pages = dm.GetNumPages();
            return rng() % 2 == 0 ? static_cast<page_id_t>(rng() % 80) : static_cast<page_id_t>(rng() % pages);
        };

        for (int op = 0; op < kTwinOps; ++op) {
            const uint32_t roll = rng() % 100;
            if (roll < 2 && dm.GetNumPages() < kTwinMaxPages) {
                page_id_t pid;
                Page* page = bpm.NewPage(&pid);
                ASSERT_NE(page, nullptr) << "op " << op;
                std::memcpy(page->GetData(), &pid, sizeof(pid));
                results.push_back(pid);
                results.push_back(page - first_frame);
                results.push_back(bpm.UnpinPage(pid, true));
            } else if (roll < 4) {
                results.push_back(bpm.FlushPage(pick_page()));
            } else if (roll < 54 && pinned.size() < kTwinMaxPinned) {
                const page_id_t pid = rng() % 4 == 0 && !pinned.empty() ? pinned.back() : pick_page();
                Page* page = bpm.FetchPage(pid);
                ASSERT_NE(page, nullptr) << "op " << op;
                page_id_t stored;
                std::memcpy(&stored, page->GetData(), sizeof(stored));
                ASSERT_EQ(stored, pid) << "op " << op;
                results.push_back(page - first_frame);
                pinned.push_back(pid);
            } else if (!pinned.empty()) {
                const size_t index = rng() % pinned.size();
                const page_id_t pid = pinned[index];
                pinned.erase(pinned.begin() + static_cast<std::ptrdiff_t>(index));
                const bool dirty = rng() % 10 < 3;
                results.push_back(bpm.UnpinPage(pid, dirty));
            }
        }
        for (const page_id_t pid : pinned) {
            results.push_back(bpm.UnpinPage(pid, false));
        }

        out->hits = bpm.GetHitCount();
        out->misses = bpm.GetMissCount();
        out->visits = bpm.GetVisitCount();
        bpm.DisableTracing();
        bpm.SetConcurrent(false);
        out->calls = recording->Calls();
        out->trace = ReadFile(trace_path);
    }

    // A fixed random mix of single and batch fetches and unpins; batches may repeat pages
    static void RunBatchTwin(const std::string& db_path, const std::string& trace_path, EvictionPolicyKind kind,
                             bool concurrent, TwinRun* out) {
        std::filesystem::remove(db_path);
        WritePlainPages(db_path, kTwinStartPages);
        DiskManager dm(db_path);
        auto recorder = std::make_unique<RecordingPolicy>(MakeEvictionPolicy(kind, kTwinFrames));
        const RecordingPolicy* recording = recorder.get();
        BufferPoolManager bpm(kTwinFrames, &dm, std::move(recorder));
        if (concurrent) bpm.SetConcurrent(true);
        bpm.EnableTracing(trace_path);

        std::mt19937 rng(kTwinSeed + 1);
        std::vector<page_id_t> pinned;
        std::vector<std::vector<page_id_t>> batches;  // batches still pinned
        const Page* first_frame = &bpm.GetPage(0);
        auto& results = out->results;
        auto pick_page = [&] {
            return rng() % 2 == 0 ? static_cast<page_id_t>(rng() % 80) : static_cast<page_id_t>(rng() % kTwinStartPages);
        };
        int short_batches = 0, repeat_batches = 0;

        for (int op = 0; op < kBatchTwinOps; ++op) {
            const uint32_t roll = rng() % 100;
            if (roll < 30 && pinned.size() < kTwinMaxPinned) {
                const page_id_t pid = pick_page();
                Page* page = bpm.FetchPage(pid);
                results.push_back(page == nullptr ? -1 : page - first_frame);  // batches may hold every frame
                if (page != nullptr) pinned.push_back(pid);
            } else if (roll < 55 && batches.size() < kBatchTwinMaxHeld) {
                const size_t length = 1 + rng() % kBatchTwinMaxRun;
                std::vector<page_id_t> ids;
                const uint32_t shape = rng() % 3;
                const page_id_t start = pick_page();
                for (size_t i = 0; i < length; ++i) {
                    if (shape == 0) {
                        ids.push_back((start + static_cast<page_id_t>(i)) % kTwinStartPages);  // a run, like a chunk
                    } else if (shape == 1 || ids.empty() || rng() % 4 != 0) {
                        ids.push_back(pick_page());
                    } else {
                        ids.push_back(ids[rng() % ids.size()]);  // a page this batch already holds
                    }
                }
                std::vector<Page*> pages(length, nullptr);
                const size_t got = bpm.FetchPages(ids.data(), ids.size(), pages.data());
                results.push_back(static_cast<int64_t>(got));
                if (got < length) ++short_batches;
                if (std::set<page_id_t>(ids.begin(), ids.end()).size() < ids.size()) ++repeat_batches;
                for (size_t i = 0; i < got; ++i) {
                    page_id_t stored;
                    std::memcpy(&stored, pages[i]->GetData(), sizeof(stored));
                    ASSERT_EQ(stored, ids[i]) << "op " << op << " entry " << i;
                    results.push_back(pages[i] - first_frame);
                }
                ids.resize(got);
                batches.push_back(std::move(ids));
            } else if (roll < 75 && !batches.empty()) {
                const size_t index = rng() % batches.size();
                bpm.UnpinPages(batches[index].data(), batches[index].size());
                batches.erase(batches.begin() + static_cast<std::ptrdiff_t>(index));
            } else if (!pinned.empty()) {
                const size_t index = rng() % pinned.size();
                const page_id_t pid = pinned[index];
                pinned.erase(pinned.begin() + static_cast<std::ptrdiff_t>(index));
                results.push_back(bpm.UnpinPage(pid, rng() % 10 < 3));
            }
        }
        EXPECT_GT(short_batches, 0) << "some batches should outgrow the pool";
        EXPECT_GT(repeat_batches, 0) << "some batches should repeat a page";
        for (const auto& batch : batches) bpm.UnpinPages(batch.data(), batch.size());
        for (const page_id_t pid : pinned) results.push_back(bpm.UnpinPage(pid, false));
        for (size_t f = 0; f < kTwinFrames; ++f) {
            results.push_back(bpm.GetPage(static_cast<frame_id_t>(f)).GetPinCount());
        }

        out->hits = bpm.GetHitCount();
        out->misses = bpm.GetMissCount();
        out->visits = bpm.GetVisitCount();
        bpm.DisableTracing();
        bpm.SetConcurrent(false);
        out->calls = recording->Calls();
        out->trace = ReadFile(trace_path);
    }

    // Twin runs must match call for call, result for result, byte for byte
    static void ExpectSameRun(const TwinRun& plain, const TwinRun& other) {
        ASSERT_EQ(plain.calls.size(), other.calls.size());
        for (size_t i = 0; i < plain.calls.size(); ++i) {
            ASSERT_EQ(plain.calls[i], other.calls[i]) << "policy call " << i;
        }
        ASSERT_EQ(plain.results.size(), other.results.size());
        for (size_t i = 0; i < plain.results.size(); ++i) {
            ASSERT_EQ(plain.results[i], other.results[i]) << "result " << i;
        }
        EXPECT_EQ(plain.hits, other.hits);
        EXPECT_EQ(plain.misses, other.misses);
        EXPECT_EQ(plain.visits, other.visits);
        EXPECT_GT(plain.hits, 0u);
        EXPECT_GT(plain.misses, 0u);
        EXPECT_FALSE(plain.trace.empty());
        EXPECT_TRUE(plain.trace == other.trace) << "trace files differ";
    }
};

// One thread with the mode on makes the same policy calls, stats and trace
TEST_F(BufferPoolConcurrentTest, TwinSequencesDecideIdentically) {
    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        TwinRun plain, concurrent;
        RunTwin(db_file_, trace_file_, kind, TwinMode::OFF, &plain);
        RunTwin(twin_file_, twin_trace_file_, kind, TwinMode::ON, &concurrent);
        ExpectSameRun(plain, concurrent);
    }
}

// Switching on and back off before any work changes nothing
TEST_F(BufferPoolConcurrentTest, SwitchedOnThenOffIsToday) {
    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        TwinRun plain, switched;
        RunTwin(db_file_, trace_file_, kind, TwinMode::OFF, &plain);
        RunTwin(twin_file_, twin_trace_file_, kind, TwinMode::ON_THEN_OFF, &switched);
        ExpectSameRun(plain, switched);
    }
}

// Many threads fetch random pages through a small pool; every page they see is whole
TEST_F(BufferPoolConcurrentTest, StressManyThreads) {
    constexpr page_id_t kPages = 2000;
    constexpr size_t kFrames = 128;
    constexpr int kThreads = 16;
    constexpr auto kRunTime = std::chrono::seconds(3);
    WriteColumnarPages(db_file_, kPages);

    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        DiskManager dm(db_file_);
        auto policy = MakeEvictionPolicy(kind, kFrames);
        const EvictionPolicy* raw_policy = policy.get();
        BufferPoolManager bpm(kFrames, &dm, std::move(policy));

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> fetches{0}, bad_pages{0}, null_fetches{0}, failed_unpins{0};
        {
            Watchdog watchdog(std::chrono::seconds(30), "StressManyThreads");
            bpm.SetConcurrent(true);
            StartGate gate(kThreads);
            std::vector<std::thread> workers;
            for (int t = 0; t < kThreads; ++t) {
                workers.emplace_back([&, t] {
                    std::mt19937 rng(static_cast<uint32_t>(1000 + t));
                    gate.ArriveAndWait();
                    while (!stop.load(std::memory_order_relaxed)) {
                        const auto pid = static_cast<page_id_t>(rng() % kPages);
                        Page* page = bpm.FetchPage(pid);
                        if (page == nullptr) {
                            null_fetches.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        fetches.fetch_add(1, std::memory_order_relaxed);
                        if (page->GetPageId() != pid || !ColumnarPageIs(page->GetData(), pid)) {
                            bad_pages.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            page->MarkVerified();
                        }
                        const bool dirty = rng() % 16 == 0;
                        if (!bpm.UnpinPage(pid, dirty)) {
                            failed_unpins.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                });
            }
            std::this_thread::sleep_for(kRunTime);
            stop.store(true);
            for (auto& worker : workers) worker.join();
            bpm.SetConcurrent(false);
        }

        EXPECT_GT(fetches.load(), 0u);
        EXPECT_EQ(bad_pages.load(), 0u);
        EXPECT_EQ(null_fetches.load(), 0u);
        EXPECT_EQ(failed_unpins.load(), 0u);
        EXPECT_EQ(bpm.GetHitCount() + bpm.GetMissCount(), fetches.load());
        EXPECT_EQ(dm.GetReadStats().reads, bpm.GetMissCount());

        // Nothing pinned, and the frames holding a page are exactly the policy's evictable ones
        size_t resident = 0;
        for (size_t f = 0; f < kFrames; ++f) {
            const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
            EXPECT_EQ(page.GetPinCount(), 0) << "frame " << f;
            if (page.GetPageId() != INVALID_PAGE_ID) ++resident;
        }
        EXPECT_EQ(resident, raw_policy->Size());
        EXPECT_GE(bpm.GetLatchWaitTime().count(), 0);
        bpm.ResetStats();
        EXPECT_EQ(bpm.GetLatchWaitTime().count(), 0);
        EXPECT_NO_THROW(bpm.DropAllPages());
    }
}

// Threads that ask for a page while it loads wait for that one read
TEST_F(BufferPoolConcurrentTest, LoadingPageIsReadOnce) {
    constexpr int kThreads = 8;
    constexpr page_id_t kPage = 2;
    WritePlainPages(db_file_, 4);
    DiskManager dm(db_file_);
    BufferPoolManager bpm(16, &dm, MakeEvictionPolicy(EvictionPolicyKind::LRU, 16));
    dm.SetReadPenalty(std::chrono::milliseconds(40));
    const uint64_t reads_before = dm.GetReadStats().reads;

    std::vector<Page*> seen(kThreads, nullptr);
    std::atomic<int> wrong_data{0};
    {
        Watchdog watchdog(std::chrono::seconds(30), "LoadingPageIsReadOnce");
        bpm.SetConcurrent(true);
        StartGate fetch_gate(kThreads), unpin_gate(kThreads);
        std::vector<std::thread> workers;
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t] {
                fetch_gate.ArriveAndWait();
                Page* page = bpm.FetchPage(kPage);
                seen[t] = page;
                page_id_t stored = INVALID_PAGE_ID;
                if (page != nullptr) std::memcpy(&stored, page->GetData(), sizeof(stored));
                if (stored != kPage) wrong_data.fetch_add(1);
                unpin_gate.ArriveAndWait();  // all hold the page at once
                if (page != nullptr) (void)bpm.UnpinPage(kPage, false);
            });
        }
        for (auto& worker : workers) worker.join();
        bpm.SetConcurrent(false);
    }
    dm.SetReadPenalty(std::chrono::microseconds(0));

    EXPECT_EQ(dm.GetReadStats().reads - reads_before, 1u);
    EXPECT_EQ(bpm.GetMissCount(), 1u);
    EXPECT_EQ(bpm.GetHitCount(), static_cast<uint64_t>(kThreads - 1));
    EXPECT_EQ(wrong_data.load(), 0);
    for (Page* page : seen) {
        ASSERT_NE(page, nullptr);
        EXPECT_EQ(page, seen[0]);
        EXPECT_EQ(page->GetPinCount(), 0);
    }
}

// A failed read reaches every thread that asked, and gives its frame back
TEST_F(BufferPoolConcurrentTest, FailedReadWakesWaiters) {
    constexpr int kThreads = 4;
    constexpr int kRounds = 200;
    constexpr size_t kFrames = 8;
    WritePlainPages(db_file_, kFrames);

    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        DiskManager dm(db_file_);
        BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(kind, kFrames));

        std::atomic<int> thrown{0}, io_thrown{0};
        {
            Watchdog watchdog(std::chrono::seconds(30), "FailedReadWakesWaiters");
            bpm.SetConcurrent(true);
            for (int round = 0; round < kRounds; ++round) {
                StartGate gate(kThreads);
                std::vector<std::thread> workers;
                for (int t = 0; t < kThreads; ++t) {
                    workers.emplace_back([&] {
                        gate.ArriveAndWait();
                        try {
                            (void)bpm.FetchPage(INVALID_PAGE_ID);
                        } catch (const IOException&) {
                            io_thrown.fetch_add(1);
                            thrown.fetch_add(1);
                        } catch (const DatabaseException&) {
                            thrown.fetch_add(1);
                        }
                    });
                }
                for (auto& worker : workers) worker.join();
            }
            bpm.SetConcurrent(false);
        }

        EXPECT_EQ(thrown.load(), kThreads * kRounds);
        // ARC, LRU-2 and LIRS refuse the invalid page id in RecordAccess, before the read
        if (kind == EvictionPolicyKind::LRU || kind == EvictionPolicyKind::CLOCK) {
            EXPECT_EQ(io_thrown.load(), kThreads * kRounds);
        }
        EXPECT_EQ(bpm.GetMissCount(), 0u);
        EXPECT_EQ(bpm.GetHitCount(), 0u);
        EXPECT_EQ(bpm.GetVisitCount(), 0u);
        for (size_t f = 0; f < kFrames; ++f) {
            const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
            EXPECT_EQ(page.GetPinCount(), 0) << "frame " << f;
            EXPECT_EQ(page.GetPageId(), INVALID_PAGE_ID) << "frame " << f;
        }

        // Every frame is free: a full pool of real pages fits at once
        for (page_id_t pid = 0; pid < kFrames; ++pid) {
            ASSERT_NE(bpm.FetchPage(pid), nullptr) << "page " << pid;
        }
        for (page_id_t pid = 0; pid < kFrames; ++pid) {
            EXPECT_TRUE(bpm.UnpinPage(pid, false));
        }
    }
}

// DropAllPages with the mode on writes out dirty pages and empties the pool
TEST_F(BufferPoolConcurrentTest, DropAllPagesWhileConcurrent) {
    constexpr size_t kFrames = 8;
    constexpr page_id_t kPages = 12;
    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        WritePlainPages(db_file_, kPages);
        DiskManager dm(db_file_);
        auto policy = MakeEvictionPolicy(kind, kFrames);
        const EvictionPolicy* raw_policy = policy.get();
        BufferPoolManager bpm(kFrames, &dm, std::move(policy));
        bpm.SetConcurrent(true);

        // Fill the pool, leaving one page pinned and every page dirty
        for (page_id_t pid = 0; pid < kFrames; ++pid) {
            Page* page = bpm.FetchPage(pid);
            ASSERT_NE(page, nullptr);
            page->GetData()[100] = 'd';
            if (pid != 0) ASSERT_TRUE(bpm.UnpinPage(pid, true));
        }
        EXPECT_THROW(bpm.DropAllPages(), DatabaseException);
        EXPECT_EQ(bpm.GetPage(0).GetPageId(), 0u);  // a refused drop leaves the pool alone
        ASSERT_TRUE(bpm.UnpinPage(0, true));

        ASSERT_NO_THROW(bpm.DropAllPages());
        for (size_t f = 0; f < kFrames; ++f) {
            EXPECT_EQ(bpm.GetPage(static_cast<frame_id_t>(f)).GetPageId(), INVALID_PAGE_ID) << "frame " << f;
        }
        EXPECT_EQ(raw_policy->Size(), 0u);

        // Fetches work after, in order from frame 0, and see the written-out bytes
        const uint64_t misses_before = bpm.GetMissCount();
        for (page_id_t pid = 0; pid < kFrames; ++pid) {
            Page* page = bpm.FetchPage(pid);
            ASSERT_NE(page, nullptr);
            EXPECT_EQ(page, &bpm.GetPage(static_cast<frame_id_t>(pid)));
            EXPECT_EQ(page->GetData()[100], 'd') << "page " << pid;
        }
        EXPECT_EQ(bpm.GetMissCount() - misses_before, kFrames);
        for (page_id_t pid = 0; pid < kFrames; ++pid) {
            EXPECT_TRUE(bpm.UnpinPage(pid, false));
        }
        bpm.SetConcurrent(false);
    }
}

// Batches with the mode on make the same policy calls, stats and trace as loops
TEST_F(BufferPoolConcurrentTest, BatchTwinSequencesDecideIdentically) {
    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        TwinRun plain, concurrent;
        RunBatchTwin(db_file_, trace_file_, kind, false, &plain);
        RunBatchTwin(twin_file_, twin_trace_file_, kind, true, &concurrent);
        ExpectSameRun(plain, concurrent);
    }
}

// Many threads pin random batches through a small pool; every page they see is whole
TEST_F(BufferPoolConcurrentTest, BatchStressManyThreads) {
    constexpr page_id_t kPages = 2000;
    constexpr size_t kFrames = 128;
    constexpr int kThreads = 16;
    constexpr size_t kMaxRun = 16;
    constexpr auto kRunTime = std::chrono::seconds(3);
    WriteColumnarPages(db_file_, kPages);

    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        DiskManager dm(db_file_);
        auto policy = MakeEvictionPolicy(kind, kFrames);
        const EvictionPolicy* raw_policy = policy.get();
        BufferPoolManager bpm(kFrames, &dm, std::move(policy));

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> fetches{0}, batches{0}, short_batches{0}, bad_pages{0};
        {
            Watchdog watchdog(std::chrono::seconds(30), "BatchStressManyThreads");
            bpm.SetConcurrent(true);
            StartGate gate(kThreads);
            std::vector<std::thread> workers;
            for (int t = 0; t < kThreads; ++t) {
                workers.emplace_back([&, t] {
                    std::mt19937 rng(static_cast<uint32_t>(2000 + t));
                    std::vector<page_id_t> ids;
                    std::vector<Page*> pages(kMaxRun, nullptr);
                    gate.ArriveAndWait();
                    while (!stop.load(std::memory_order_relaxed)) {
                        // Runs like a chunk's pages, or scattered pages from a hot set that overlap
                        ids.clear();
                        const size_t length = 1 + rng() % kMaxRun;
                        const auto start = static_cast<page_id_t>(rng() % kPages);
                        const bool run = rng() % 2 == 0;
                        for (size_t i = 0; i < length; ++i) {
                            ids.push_back(run ? (start + static_cast<page_id_t>(i)) % kPages : static_cast<page_id_t>(rng() % 300));
                        }
                        const size_t got = bpm.FetchPages(ids.data(), ids.size(), pages.data());
                        batches.fetch_add(1, std::memory_order_relaxed);
                        if (got < length) short_batches.fetch_add(1, std::memory_order_relaxed);
                        fetches.fetch_add(got, std::memory_order_relaxed);
                        for (size_t i = 0; i < got; ++i) {
                            if (pages[i]->GetPageId() != ids[i] || !ColumnarPageIs(pages[i]->GetData(), ids[i])) {
                                bad_pages.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                pages[i]->MarkVerified();
                            }
                        }
                        bpm.UnpinPages(ids.data(), got);
                    }
                });
            }
            std::this_thread::sleep_for(kRunTime);
            stop.store(true);
            for (auto& worker : workers) worker.join();
            bpm.SetConcurrent(false);
        }

        EXPECT_GT(fetches.load(), 0u);
        EXPECT_GT(batches.load(), short_batches.load());
        EXPECT_EQ(bad_pages.load(), 0u);
        EXPECT_EQ(bpm.GetHitCount() + bpm.GetMissCount(), fetches.load());
        EXPECT_EQ(dm.GetReadStats().reads, bpm.GetMissCount());

        // Nothing pinned, and the frames holding a page are exactly the policy's evictable ones
        size_t resident = 0;
        for (size_t f = 0; f < kFrames; ++f) {
            const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
            EXPECT_EQ(page.GetPinCount(), 0) << "frame " << f;
            if (page.GetPageId() != INVALID_PAGE_ID) ++resident;
        }
        EXPECT_EQ(resident, raw_policy->Size());
        EXPECT_NO_THROW(bpm.DropAllPages());
    }
}

// A batch longer than the free frames pins a prefix, and nothing more
TEST_F(BufferPoolConcurrentTest, BatchPrefixWhenPoolIsFull) {
    constexpr size_t kFrames = 8;
    WritePlainPages(db_file_, 20);
    for (const auto kind : kKinds) {
        for (const bool concurrent : {false, true}) {
            SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)) + (concurrent ? " on" : " off"));
            DiskManager dm(db_file_);
            BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(kind, kFrames));
            bpm.SetConcurrent(concurrent);

            // Five frames held, three free
            for (page_id_t pid = 0; pid < 5; ++pid) ASSERT_NE(bpm.FetchPage(pid), nullptr);
            const page_id_t ids[] = {10, 11, 12, 13, 14, 15};
            Page* pages[6] = {};
            ASSERT_EQ(bpm.FetchPages(ids, 6, pages), 3u);
            for (size_t i = 0; i < 3; ++i) {
                page_id_t stored;
                std::memcpy(&stored, pages[i]->GetData(), sizeof(stored));
                EXPECT_EQ(stored, ids[i]);
            }
            EXPECT_EQ(pages[3], nullptr);
            EXPECT_EQ(bpm.GetMissCount(), 8u);

            // A full pool pins nothing
            const page_id_t more[] = {16, 17};
            EXPECT_EQ(bpm.FetchPages(more, 2, pages), 0u);

            bpm.UnpinPages(ids, 3);
            for (page_id_t pid = 0; pid < 5; ++pid) EXPECT_TRUE(bpm.UnpinPage(pid, false));
            for (size_t f = 0; f < kFrames; ++f) {
                EXPECT_EQ(bpm.GetPage(static_cast<frame_id_t>(f)).GetPinCount(), 0) << "frame " << f;
            }
            const page_id_t none[] = {0};
            EXPECT_EQ(bpm.FetchPages(none, 0, pages), 0u);
            EXPECT_NO_THROW(bpm.DropAllPages());
            bpm.SetConcurrent(false);
        }
    }
}

// A failed read in a batch rethrows and leaves no pin; earlier pages stay resident
TEST_F(BufferPoolConcurrentTest, BatchFailedReadUnpinsAll) {
    constexpr size_t kFrames = 8;
    WritePlainPages(db_file_, kFrames);
    for (const auto kind : {EvictionPolicyKind::LRU, EvictionPolicyKind::CLOCK}) {
        for (const bool concurrent : {false, true}) {
            SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)) + (concurrent ? " on" : " off"));
            DiskManager dm(db_file_);
            auto policy = MakeEvictionPolicy(kind, kFrames);
            const EvictionPolicy* raw_policy = policy.get();
            BufferPoolManager bpm(kFrames, &dm, std::move(policy));
            bpm.SetConcurrent(concurrent);
            ASSERT_NE(bpm.FetchPage(1), nullptr);
            ASSERT_TRUE(bpm.UnpinPage(1, false));

            // Page 0 a miss, page 1 a hit, the failure, then two misses never kept
            const page_id_t ids[] = {0, 1, INVALID_PAGE_ID, 2, 3};
            Page* pages[5] = {};
            EXPECT_THROW((void)bpm.FetchPages(ids, 5, pages), IOException);
            EXPECT_EQ(bpm.GetMissCount(), 2u);
            EXPECT_EQ(bpm.GetHitCount(), 1u);

            size_t resident = 0;
            for (size_t f = 0; f < kFrames; ++f) {
                const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
                EXPECT_EQ(page.GetPinCount(), 0) << "frame " << f;
                if (page.GetPageId() == INVALID_PAGE_ID) continue;
                ++resident;
                EXPECT_TRUE(page.GetPageId() == 0 || page.GetPageId() == 1) << "frame " << f << " holds " << page.GetPageId();
            }
            EXPECT_EQ(resident, 2u);
            EXPECT_EQ(raw_policy->Size(), 2u);

            // Every frame is usable: a full pool of real pages fits at once
            std::vector<page_id_t> all;
            for (page_id_t pid = 0; pid < kFrames; ++pid) all.push_back(pid);
            Page* full[kFrames] = {};
            ASSERT_EQ(bpm.FetchPages(all.data(), all.size(), full), kFrames);
            bpm.UnpinPages(all.data(), all.size());
            EXPECT_NO_THROW(bpm.DropAllPages());
            bpm.SetConcurrent(false);
        }
    }
}

// Threads whose batches meet a failing load all throw, and every frame comes back
TEST_F(BufferPoolConcurrentTest, BatchFailedReadWakesWaiters) {
    constexpr int kThreads = 4;
    constexpr int kRounds = 100;
    constexpr size_t kFrames = 8;
    WritePlainPages(db_file_, kFrames);

    for (const auto kind : kKinds) {
        SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)));
        DiskManager dm(db_file_);
        BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(kind, kFrames));

        std::atomic<int> thrown{0}, io_thrown{0};
        {
            Watchdog watchdog(std::chrono::seconds(30), "BatchFailedReadWakesWaiters");
            bpm.SetConcurrent(true);
            for (int round = 0; round < kRounds; ++round) {
                StartGate gate(kThreads);
                std::vector<std::thread> workers;
                for (int t = 0; t < kThreads; ++t) {
                    workers.emplace_back([&] {
                        const page_id_t ids[] = {INVALID_PAGE_ID, 5};
                        Page* pages[2] = {};
                        gate.ArriveAndWait();
                        try {
                            (void)bpm.FetchPages(ids, 2, pages);
                        } catch (const IOException&) {
                            io_thrown.fetch_add(1);
                            thrown.fetch_add(1);
                        } catch (const DatabaseException&) {
                            thrown.fetch_add(1);
                        }
                    });
                }
                for (auto& worker : workers) worker.join();
            }
            bpm.SetConcurrent(false);
        }

        EXPECT_EQ(thrown.load(), kThreads * kRounds);
        if (kind == EvictionPolicyKind::LRU || kind == EvictionPolicyKind::CLOCK) {
            EXPECT_EQ(io_thrown.load(), kThreads * kRounds);
        }
        EXPECT_EQ(bpm.GetMissCount(), 0u);
        EXPECT_EQ(bpm.GetHitCount(), 0u);
        EXPECT_EQ(bpm.GetVisitCount(), 0u);
        for (size_t f = 0; f < kFrames; ++f) {
            const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
            EXPECT_EQ(page.GetPinCount(), 0) << "frame " << f;
            EXPECT_EQ(page.GetPageId(), INVALID_PAGE_ID) << "frame " << f;
        }
    }
}

// A batch that meets a page another thread is loading waits for that one read
TEST_F(BufferPoolConcurrentTest, BatchWaitsForLoadingPage) {
    constexpr int kThreads = 8;
    WritePlainPages(db_file_, 4);
    DiskManager dm(db_file_);
    BufferPoolManager bpm(16, &dm, MakeEvictionPolicy(EvictionPolicyKind::LRU, 16));
    dm.SetReadPenalty(std::chrono::milliseconds(40));
    const uint64_t reads_before = dm.GetReadStats().reads;

    std::vector<Page*> seen(kThreads, nullptr);
    std::atomic<int> wrong{0};
    {
        Watchdog watchdog(std::chrono::seconds(30), "BatchWaitsForLoadingPage");
        bpm.SetConcurrent(true);
        StartGate fetch_gate(kThreads), unpin_gate(kThreads);
        std::vector<std::thread> workers;
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t] {
                // Half ask for pages 2 then 3, half for 3 then 2
                const page_id_t ids[] = {t % 2 == 0 ? 2u : 3u, t % 2 == 0 ? 3u : 2u};
                Page* pages[2] = {};
                fetch_gate.ArriveAndWait();
                const size_t got = bpm.FetchPages(ids, 2, pages);
                if (got != 2) wrong.fetch_add(1);
                for (size_t i = 0; i < got; ++i) {
                    page_id_t stored = INVALID_PAGE_ID;
                    std::memcpy(&stored, pages[i]->GetData(), sizeof(stored));
                    if (stored != ids[i]) wrong.fetch_add(1);
                    if (ids[i] == 2) seen[t] = pages[i];
                }
                unpin_gate.ArriveAndWait();  // all hold both pages at once
                bpm.UnpinPages(ids, got);
            });
        }
        for (auto& worker : workers) worker.join();
        bpm.SetConcurrent(false);
    }
    dm.SetReadPenalty(std::chrono::microseconds(0));

    EXPECT_EQ(wrong.load(), 0);
    EXPECT_EQ(dm.GetReadStats().reads - reads_before, 2u);
    EXPECT_EQ(bpm.GetMissCount(), 2u);
    EXPECT_EQ(bpm.GetHitCount(), static_cast<uint64_t>(2 * kThreads - 2));
    for (Page* page : seen) {
        ASSERT_NE(page, nullptr);
        EXPECT_EQ(page, seen[0]);
        EXPECT_EQ(page->GetPinCount(), 0);
    }
}

// A batch pins its resident pages, then waits on another thread's read with them held
TEST_F(BufferPoolConcurrentTest, BatchHoldsPinsWhileWaiting) {
    constexpr size_t kFrames = 16;
    constexpr page_id_t kLoading = 3;
    WritePlainPages(db_file_, 8);
    DiskManager dm(db_file_);
    BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(EvictionPolicyKind::LRU, kFrames));
    for (const page_id_t pid : {2u, 4u, 5u, 6u}) {
        ASSERT_NE(bpm.FetchPage(pid), nullptr);
        ASSERT_TRUE(bpm.UnpinPage(pid, false));
    }
    bpm.EnableTracing(trace_file_);
    dm.SetReadPenalty(std::chrono::seconds(2));  // a long read, so the batch surely meets it
    const uint64_t reads_before = dm.GetReadStats().reads;

    const page_id_t ids[] = {2, 4, kLoading, 5, 6};
    Page* pages[5] = {};
    size_t got = 0;
    {
        Watchdog watchdog(std::chrono::seconds(30), "BatchHoldsPinsWhileWaiting");
        bpm.SetConcurrent(true, 2);
        std::thread loader([&] {
            if (bpm.FetchPage(kLoading) != nullptr) (void)bpm.UnpinPage(kLoading, false);
        });

        // Start the batch once page 3 sits in a frame, pinned, mid-read
        auto page_three_loading = [&] {
            for (size_t f = 0; f < kFrames; ++f) {
                const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
                if (page.GetPageId() == kLoading && page.GetPinCount() > 0) return true;
            }
            return false;
        };
        while (!page_three_loading()) std::this_thread::yield();
        got = bpm.FetchPages(ids, 5, pages);
        loader.join();
        bpm.SetConcurrent(false);
    }
    dm.SetReadPenalty(std::chrono::microseconds(0));
    bpm.DisableTracing();

    ASSERT_EQ(got, 5u);
    for (size_t i = 0; i < got; ++i) {
        page_id_t stored = INVALID_PAGE_ID;
        std::memcpy(&stored, pages[i]->GetData(), sizeof(stored));
        EXPECT_EQ(stored, ids[i]) << "entry " << i;
    }
    EXPECT_EQ(dm.GetReadStats().reads - reads_before, 1u);  // page 3, once

    // The batch counted 2 and 4 before the loader's 3, so its walk met page 3 mid-read
    std::vector<page_id_t> traced;
    std::istringstream trace(ReadFile(trace_file_));
    std::string line;
    std::getline(trace, line);
    while (std::getline(trace, line)) traced.push_back(static_cast<page_id_t>(std::stoul(line.substr(line.find(',') + 1))));
    EXPECT_EQ(traced, (std::vector<page_id_t>{2, 4, kLoading, kLoading, 5, 6}));

    bpm.UnpinPages(ids, got);
    for (size_t f = 0; f < kFrames; ++f) {
        EXPECT_EQ(bpm.GetPage(static_cast<frame_id_t>(f)).GetPinCount(), 0) << "frame " << f;
    }
}

// Each run of adjacent misses is one read, into the same frames as one-by-one
TEST_F(BufferPoolConcurrentTest, AdjacentMissesReadTogether) {
    constexpr size_t kFrames = 32;
    WriteColumnarPages(db_file_, 64);

    struct Case {
        std::vector<page_id_t> warm;  // fetched and unpinned first, so hits in the batch
        std::vector<page_id_t> ids;
        uint64_t runs;
    };
    std::vector<page_id_t> sixteen;
    for (page_id_t pid = 10; pid < 26; ++pid) sixteen.push_back(pid);
    const Case cases[] = {
        {{}, sixteen, 1},
        // Runs 30-32, 35-36 and 40-42 around two hits and a gap, then a step back
        {{33, 34}, {30, 31, 32, 33, 34, 35, 36, 40, 41, 42, 51, 50}, 5},
    };

    for (const auto kind : kKinds) {
        for (const auto& c : cases) {
            SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)) + ", " + std::to_string(c.ids.size()) + " pages");
            DiskManager dm(db_file_), twin_dm(db_file_);
            BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(kind, kFrames));
            BufferPoolManager twin(kFrames, &twin_dm, MakeEvictionPolicy(kind, kFrames));
            bpm.SetConcurrent(true);
            twin.SetConcurrent(true);
            for (const page_id_t pid : c.warm) {
                ASSERT_NE(bpm.FetchPage(pid), nullptr);
                ASSERT_TRUE(bpm.UnpinPage(pid, false));
                ASSERT_NE(twin.FetchPage(pid), nullptr);
                ASSERT_TRUE(twin.UnpinPage(pid, false));
            }
            const uint64_t reads_before = dm.GetReadStats().reads;
            const uint64_t batches_before = dm.GetBatchReadCount();

            std::vector<Page*> pages(c.ids.size(), nullptr);
            ASSERT_EQ(bpm.FetchPages(c.ids.data(), c.ids.size(), pages.data()), c.ids.size());
            const uint64_t misses = c.ids.size() - c.warm.size();
            EXPECT_EQ(dm.GetReadStats().reads - reads_before, misses);
            EXPECT_EQ(dm.GetBatchReadCount() - batches_before, c.runs);

            // The twin fetches one at a time, each miss its own ReadPage
            for (size_t i = 0; i < c.ids.size(); ++i) {
                const Page* one = twin.FetchPage(c.ids[i]);
                ASSERT_NE(one, nullptr);
                EXPECT_EQ(pages[i] - &bpm.GetPage(0), one - &twin.GetPage(0)) << "entry " << i;
                EXPECT_EQ(std::memcmp(pages[i]->GetData(), one->GetData(), PAGE_SIZE), 0) << "entry " << i;
                EXPECT_TRUE(ColumnarPageIs(pages[i]->GetData(), c.ids[i])) << "entry " << i;
            }
            EXPECT_EQ(twin_dm.GetBatchReadCount(), 0u);
            EXPECT_EQ(bpm.GetMissCount(), twin.GetMissCount());
            EXPECT_EQ(bpm.GetHitCount(), twin.GetHitCount());
            EXPECT_EQ(bpm.GetVisitCount(), twin.GetVisitCount());

            bpm.UnpinPages(c.ids.data(), c.ids.size());
            twin.UnpinPages(c.ids.data(), c.ids.size());
            bpm.SetConcurrent(false);
            twin.SetConcurrent(false);
        }
    }
}

// A run never takes in INVALID_PAGE_ID, so the page before it is still kept
TEST_F(BufferPoolConcurrentTest, BatchRunStopsAtInvalidPage) {
    constexpr size_t kFrames = 8;
    WritePlainPages(db_file_, 4);
    for (const auto kind : {EvictionPolicyKind::LRU, EvictionPolicyKind::CLOCK}) {
        for (const bool concurrent : {false, true}) {
            SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)) + (concurrent ? " on" : " off"));
            DiskManager dm(db_file_);
            BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(kind, kFrames));
            bpm.SetConcurrent(concurrent);

            // Page 0 follows INVALID_PAGE_ID when the ids wrap around
            const page_id_t ids[] = {INVALID_PAGE_ID - 1, INVALID_PAGE_ID, 0};
            Page* pages[3] = {};
            EXPECT_THROW((void)bpm.FetchPages(ids, 3, pages), IOException);
            EXPECT_EQ(bpm.GetMissCount(), 1u);
            EXPECT_EQ(dm.GetReadStats().reads, 1u);

            size_t resident = 0;
            for (size_t f = 0; f < kFrames; ++f) {
                const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
                EXPECT_EQ(page.GetPinCount(), 0) << "frame " << f;
                if (page.GetPageId() == INVALID_PAGE_ID) continue;
                ++resident;
                EXPECT_EQ(page.GetPageId(), INVALID_PAGE_ID - 1) << "frame " << f;
            }
            EXPECT_EQ(resident, 1u);
            EXPECT_NO_THROW(bpm.DropAllPages());
            bpm.SetConcurrent(false);
        }
    }
}

// Batches of 1 to 65 pages behave like the mode-off loop, call for call
TEST_F(BufferPoolConcurrentTest, BatchEdgeSizesMatchOffMode) {
    constexpr size_t kFrames = 200;
    WriteColumnarPages(db_file_, 600);

    struct Case {
        std::string name;
        std::vector<page_id_t> warm;  // fetched and unpinned first, odd pages dirty when warm_dirty
        std::vector<page_id_t> held;  // fetched first and pinned until the batch is given back
        std::vector<page_id_t> ids;
        bool warm_dirty{false};
    };

    for (const size_t n : kEdgeBatchSizes) {
        std::vector<Case> cases;
        cases.push_back({"adjacent misses", {}, {}, PageRun(kEdgeFirstPage, n)});
        Case scattered{"scattered misses", {}, {}, {}};
        for (size_t i = 0; i < n; ++i) scattered.ids.push_back(kEdgeFirstPage + static_cast<page_id_t>(2 * i));
        cases.push_back(scattered);
        cases.push_back({"all hits", PageRun(kEdgeFirstPage, n), {}, PageRun(kEdgeFirstPage, n)});
        // Runs of two misses between hits, ending with a step back
        Case mixed{"mixed", {}, {}, PageRun(kEdgeFirstPage, n)};
        for (size_t i = 1; i < n; i += 3) mixed.warm.push_back(kEdgeFirstPage + static_cast<page_id_t>(i));
        if (n >= 2) std::swap(mixed.ids[n - 2], mixed.ids[n - 1]);
        cases.push_back(mixed);
        // A full pool, so every miss evicts, some victims dirty
        cases.push_back({"evicting", PageRun(0, kFrames), {}, PageRun(kEdgeFirstPage, n), true});
        if (n >= 3) {
            // A page this batch is reading itself, then one more page after the walk stops
            Case repeat{"repeat near the end", {}, {}, PageRun(kEdgeFirstPage, n)};
            repeat.ids[n - 2] = repeat.ids[(n - 1) / 2];
            cases.push_back(repeat);
        }
        const size_t free_frames = n >= 3 ? n - 3 : 0;
        cases.push_back({"out of frames", {}, PageRun(0, kFrames - free_frames), PageRun(kEdgeFirstPage, n)});

        for (const auto kind : kKinds) {
            for (const auto& c : cases) {
                SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)) + ", " + std::to_string(n) + " pages, " + c.name);
                OffOnPools pools(db_file_, kFrames, kind);
                BufferPoolManager& off = *pools.off;
                BufferPoolManager& on = *pools.on;
                off.EnableTracing(trace_file_);
                on.EnableTracing(twin_trace_file_);
                for (BufferPoolManager* bpm : {&off, &on}) {
                    for (const page_id_t pid : c.warm) {
                        ASSERT_NE(bpm->FetchPage(pid), nullptr);
                        ASSERT_TRUE(bpm->UnpinPage(pid, c.warm_dirty && pid % 2 == 1));
                    }
                    for (const page_id_t pid : c.held) ASSERT_NE(bpm->FetchPage(pid), nullptr);
                }
                const uint64_t reads_before = pools.on_dm.GetReadStats().reads;
                const uint64_t batches_before = pools.on_dm.GetBatchReadCount();
                const uint64_t misses_before = on.GetMissCount();

                // The mode-off loop, one page at a time, noting which pages miss
                std::vector<Page*> off_pages(n, nullptr);
                std::vector<bool> miss(n, false);
                size_t off_got = 0;
                for (; off_got < n; ++off_got) {
                    const uint64_t misses = off.GetMissCount();
                    Page* page = off.FetchPage(c.ids[off_got]);
                    if (page == nullptr) break;
                    off_pages[off_got] = page;
                    miss[off_got] = off.GetMissCount() > misses;
                }

                std::vector<Page*> on_pages(n, nullptr);
                const size_t got = on.FetchPages(c.ids.data(), n, on_pages.data());
                ASSERT_EQ(got, off_got);
                EXPECT_EQ(got, c.held.empty() ? n : kFrames - c.held.size());  // held pages leave a prefix
                for (size_t i = 0; i < got; ++i) {
                    EXPECT_EQ(on_pages[i] - &on.GetPage(0), off_pages[i] - &off.GetPage(0)) << "entry " << i;
                    EXPECT_TRUE(ColumnarPageIs(on_pages[i]->GetData(), c.ids[i])) << "entry " << i;
                }
                const uint64_t misses = on.GetMissCount() - misses_before;
                EXPECT_EQ(misses, static_cast<uint64_t>(std::count(miss.begin(), miss.end(), true)));
                EXPECT_EQ(pools.on_dm.GetReadStats().reads - reads_before, misses);
                EXPECT_EQ(pools.on_dm.GetBatchReadCount() - batches_before, ExpectedBatchReads(c.ids, miss, got));
                EXPECT_EQ(on.GetHitCount(), off.GetHitCount());
                EXPECT_EQ(on.GetMissCount(), off.GetMissCount());
                EXPECT_EQ(on.GetVisitCount(), off.GetVisitCount());
                EXPECT_EQ(PinCounts(on), PinCounts(off));

                // Given back, nothing stays pinned, and the frames hold the same pages
                on.UnpinPages(c.ids.data(), got);
                off.UnpinPages(c.ids.data(), got);
                for (BufferPoolManager* bpm : {&off, &on}) {
                    for (const page_id_t pid : c.held) EXPECT_TRUE(bpm->UnpinPage(pid, false));
                    EXPECT_EQ(PinCounts(*bpm), std::vector<int>(kFrames, 0));
                }
                EXPECT_EQ(FramePages(on), FramePages(off));
                off.DisableTracing();
                on.DisableTracing();
                ExpectSameCalls(*pools.off_calls, *pools.on_calls);
                EXPECT_TRUE(ReadFile(trace_file_) == ReadFile(twin_trace_file_)) << "trace files differ";
            }
        }
    }
}

// A failed read at either end of a batch leaves no pin
TEST_F(BufferPoolConcurrentTest, BatchEdgeSizesFailedRead) {
    constexpr size_t kFrames = 200;
    WriteColumnarPages(db_file_, 600);

    for (const auto kind : kKinds) {
        // LRU and CLOCK fail at the read, as the mode-off loop does; the others refuse
        // the invalid page in the walk's RecordAccess, before any read
        const bool fails_at_read = kind == EvictionPolicyKind::LRU || kind == EvictionPolicyKind::CLOCK;
        for (const size_t n : kEdgeBatchSizes) {
            std::vector<size_t> bad_entries{0};
            if (n > 1) bad_entries.push_back(n - 1);
            for (const size_t bad : bad_entries) {
                SCOPED_TRACE(std::string(EvictionPolicyKindName(kind)) + ", " + std::to_string(n) + " pages, bad entry " +
                             std::to_string(bad));
                std::vector<page_id_t> ids = PageRun(kEdgeFirstPage, n);
                ids[bad] = INVALID_PAGE_ID;
                std::vector<page_id_t> warm;
                std::vector<bool> miss(n, true);
                for (size_t i = 1; i < n; i += 3) {
                    if (i == bad) continue;
                    warm.push_back(ids[i]);
                    miss[i] = false;
                }

                OffOnPools pools(db_file_, kFrames, kind);
                BufferPoolManager& off = *pools.off;
                BufferPoolManager& on = *pools.on;
                for (BufferPoolManager* bpm : {&off, &on}) {
                    for (const page_id_t pid : warm) {
                        ASSERT_NE(bpm->FetchPage(pid), nullptr);
                        ASSERT_TRUE(bpm->UnpinPage(pid, false));
                    }
                }
                const auto frames_before = FramePages(on);
                const uint64_t hits_before = on.GetHitCount();
                const uint64_t misses_before = on.GetMissCount();
                const uint64_t reads_before = pools.on_dm.GetReadStats().reads;
                const uint64_t batches_before = pools.on_dm.GetBatchReadCount();

                std::vector<Page*> pages(n, nullptr);
                std::string on_error;
                try {
                    (void)on.FetchPages(ids.data(), n, pages.data());
                } catch (const std::exception& e) {
                    on_error = e.what();
                }
                EXPECT_FALSE(on_error.empty()) << "the batch should throw";
                EXPECT_EQ(PinCounts(on), std::vector<int>(kFrames, 0));

                if (fails_at_read) {
                    std::string off_error;
                    try {
                        (void)off.FetchPages(ids.data(), n, pages.data());
                    } catch (const std::exception& e) {
                        off_error = e.what();
                    }
                    EXPECT_EQ(on_error, off_error);
                    EXPECT_EQ(PinCounts(off), std::vector<int>(kFrames, 0));
                    EXPECT_EQ(on.GetHitCount(), off.GetHitCount());
                    EXPECT_EQ(on.GetMissCount(), off.GetMissCount());
                    EXPECT_EQ(on.GetVisitCount(), off.GetVisitCount());
                    EXPECT_EQ(FramePages(on), FramePages(off));
                    EXPECT_EQ(pools.on_dm.GetBatchReadCount() - batches_before, ExpectedBatchReads(ids, miss, bad));
                    EXPECT_EQ(pools.on_dm.GetReadStats().reads - reads_before,
                              static_cast<uint64_t>(std::count(miss.begin(), miss.begin() + static_cast<std::ptrdiff_t>(bad), true)));
                } else {
                    EXPECT_EQ(on.GetHitCount(), hits_before);
                    EXPECT_EQ(on.GetMissCount(), misses_before);
                    EXPECT_EQ(pools.on_dm.GetReadStats().reads, reads_before);
                    EXPECT_EQ(FramePages(on), frames_before);
                }

                // Every frame is usable after: a whole-pool batch, longer than any pin batch
                const auto all = PageRun(0, kFrames);
                std::vector<Page*> full(kFrames, nullptr);
                ASSERT_EQ(on.FetchPages(all.data(), all.size(), full.data()), kFrames);
                for (size_t i = 0; i < kFrames; ++i) {
                    EXPECT_TRUE(ColumnarPageIs(full[i]->GetData(), all[i])) << "entry " << i;
                }
                on.UnpinPages(all.data(), all.size());
                EXPECT_EQ(PinCounts(on), std::vector<int>(kFrames, 0));
            }
        }
    }
}

// Batches of 1 to 65 pages wait for a page another thread is reading
TEST_F(BufferPoolConcurrentTest, BatchEdgeSizesWaitForLoadingPage) {
    constexpr size_t kFrames = 200;
    WriteColumnarPages(db_file_, 600);

    for (const size_t n : kEdgeBatchSizes) {
        SCOPED_TRACE(std::to_string(n) + " pages");
        DiskManager dm(db_file_);
        BufferPoolManager bpm(kFrames, &dm, MakeEvictionPolicy(EvictionPolicyKind::LRU, kFrames));
        const auto ids = PageRun(kEdgeFirstPage, n);
        const page_id_t loading = ids.back();
        for (size_t i = 0; i + 1 < n; ++i) {
            ASSERT_NE(bpm.FetchPage(ids[i]), nullptr);
            ASSERT_TRUE(bpm.UnpinPage(ids[i], false));
        }
        bpm.ResetStats();
        bpm.EnableTracing(trace_file_);
        dm.SetReadPenalty(std::chrono::milliseconds(500));  // a long read, so the batch surely meets it
        const uint64_t reads_before = dm.GetReadStats().reads;

        std::vector<Page*> pages(n, nullptr);
        size_t got = 0;
        {
            Watchdog watchdog(std::chrono::seconds(30), "BatchEdgeSizesWaitForLoadingPage");
            bpm.SetConcurrent(true, 2);
            std::thread loader([&] {
                if (bpm.FetchPage(loading) != nullptr) (void)bpm.UnpinPage(loading, false);
            });

            // Start the batch once the last page sits in a frame, pinned, mid-read
            auto mid_read = [&] {
                for (size_t f = 0; f < kFrames; ++f) {
                    const Page& page = bpm.GetPage(static_cast<frame_id_t>(f));
                    if (page.GetPageId() == loading && page.GetPinCount() > 0) return true;
                }
                return false;
            };
            while (!mid_read()) std::this_thread::yield();
            got = bpm.FetchPages(ids.data(), n, pages.data());
            // Back only once the loader's read was counted
            EXPECT_EQ(bpm.GetMissCount(), 1u);
            loader.join();
            bpm.SetConcurrent(false);
        }
        dm.SetReadPenalty(std::chrono::microseconds(0));
        bpm.DisableTracing();

        ASSERT_EQ(got, n);
        for (size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(ColumnarPageIs(pages[i]->GetData(), ids[i])) << "entry " << i;
        }
        EXPECT_EQ(dm.GetReadStats().reads - reads_before, 1u);
        EXPECT_EQ(bpm.GetMissCount(), 1u);
        EXPECT_EQ(bpm.GetHitCount(), static_cast<uint64_t>(n));

        // The walk counted its n - 1 hits before the loader's read finished
        std::vector<page_id_t> traced;
        std::istringstream trace(ReadFile(trace_file_));
        std::string line;
        std::getline(trace, line);
        while (std::getline(trace, line)) traced.push_back(static_cast<page_id_t>(std::stoul(line.substr(line.find(',') + 1))));
        std::vector<page_id_t> expected(ids.begin(), ids.end() - 1);
        expected.push_back(loading);
        expected.push_back(loading);
        EXPECT_EQ(traced, expected);

        bpm.UnpinPages(ids.data(), got);
        EXPECT_EQ(PinCounts(bpm), std::vector<int>(kFrames, 0));
    }
}

// A thread blocked behind a long latch hold has its whole wait counted
TEST_F(BufferPoolConcurrentTest, LatchWaitCountsTheWholeWait) {
    constexpr size_t kFrames = 8;
    constexpr auto kHold = std::chrono::milliseconds(30);
    WritePlainPages(db_file_, 4);
    DiskManager dm(db_file_);
    auto policy = std::make_unique<StallingPolicy>(MakeEvictionPolicy(EvictionPolicyKind::LRU, kFrames));
    StallingPolicy* stalling = policy.get();
    BufferPoolManager bpm(kFrames, &dm, std::move(policy));
    ASSERT_NE(bpm.FetchPage(1), nullptr);
    ASSERT_TRUE(bpm.UnpinPage(1, false));

    std::chrono::nanoseconds waited{0}, counted{0};
    {
        Watchdog watchdog(std::chrono::seconds(30), "LatchWaitCountsTheWholeWait");
        bpm.SetConcurrent(true, 2);
        bpm.ResetStats();
        stalling->StallNext(1, kHold);
        std::atomic<bool> unpin{false};
        std::thread holder([&] {
            Page* page = bpm.FetchPage(1);  // a hit whose RecordAccess sleeps under the latch
            while (!unpin.load()) std::this_thread::yield();
            if (page != nullptr) (void)bpm.UnpinPage(1, false);
        });

        // Only this thread waits, so the count is exactly its wait
        stalling->WaitUntilStalled();
        const auto start = std::chrono::steady_clock::now();
        (void)bpm.GetHitCount();
        waited = std::chrono::steady_clock::now() - start;
        counted = bpm.GetLatchWaitTime();
        unpin.store(true);
        holder.join();
        bpm.SetConcurrent(false);
    }

    EXPECT_GE(counted, std::chrono::nanoseconds(std::chrono::milliseconds(5)));
    EXPECT_LE(counted, waited);
    EXPECT_GE(counted, waited - std::chrono::milliseconds(2));
    EXPECT_EQ(bpm.GetHitCount(), 1u);
    for (size_t f = 0; f < kFrames; ++f) {
        EXPECT_EQ(bpm.GetPage(static_cast<frame_id_t>(f)).GetPinCount(), 0) << "frame " << f;
    }
}

// The worker count given with the mode on is kept, and off resets it to 1
TEST_F(BufferPoolConcurrentTest, ConcurrentWorkersFollowTheMode) {
    WritePlainPages(db_file_, 1);
    DiskManager dm(db_file_);
    BufferPoolManager bpm(4, &dm, MakeEvictionPolicy(EvictionPolicyKind::LRU, 4));
    EXPECT_EQ(bpm.ConcurrentWorkers(), 1u);
    bpm.SetConcurrent(true, 18);
    EXPECT_EQ(bpm.ConcurrentWorkers(), 18u);
    bpm.SetConcurrent(true);
    EXPECT_EQ(bpm.ConcurrentWorkers(), 1u);
    bpm.SetConcurrent(true, 0);
    EXPECT_EQ(bpm.ConcurrentWorkers(), 1u);
    bpm.SetConcurrent(true, 5);
    bpm.SetConcurrent(false);
    EXPECT_EQ(bpm.ConcurrentWorkers(), 1u);
    EXPECT_FALSE(bpm.IsConcurrent());
}

}  // namespace
}  // namespace shilmandb
