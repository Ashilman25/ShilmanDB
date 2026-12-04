#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "buffer/buffer_pool_manager.hpp"
#include "catalog/catalog.hpp"
#include "engine/database.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/temp_file.hpp"
#include "integration/parallel_random_queries.hpp"
#include "reference/reference.hpp"
#include "tpch/tpch_workload.hpp"

// Spilling end to end: the TPC-H queries with every breaker spilling, at the
// smallest budget the threads allow, and with temp writes failing partway.
namespace shilmandb {
namespace {

using parallel::kWorkerMinimumBytes;
using parallel::TempBlockHeader;
using parallel::TempFile;

constexpr unsigned kThreadCounts[] = {1, 2, 4, 18};
constexpr unsigned kFailureThreads = 18;
constexpr size_t kPoolPages = 4096;

// Lowers the kept cap while alive; the default cap again afterwards.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { parallel::SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// One scale factor's data directory ("0.01" or "0.1"), or "" without the data.
std::string FindDataDir(const std::string& sf) {
    for (const std::string up : {"", "../", "../../"}) {
        const std::string dir = up + "bench/tpch_data/sf" + sf + "/";
        if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
    }
    return {};
}

// A TPC-H shard: a scale factor and a thread count.
struct Shard {
    std::string sf;
    unsigned threads;
};

// A shard's name, like SF0_1_4Threads.
std::string NameOf(const Shard& shard) {
    std::string sf = shard.sf;
    for (char& ch : sf) {
        if (ch == '.') ch = '_';
    }
    return "SF" + sf + "_" + std::to_string(shard.threads) + "Threads";
}

// Shows a shard by its name, so ctest's test names match gtest's.
void PrintTo(const Shard& shard, std::ostream* os) { *os << NameOf(shard); }

// Every shard. SF=0.01's skip without data; SF=0.1's are listed only when its data is
// there at listing time, since CI generates only SF=0.01 and fails on any skip.
std::vector<Shard> Shards() {
    std::vector<Shard> shards;
    for (const std::string sf : {"0.01", "0.1"}) {
        if (sf != "0.01" && FindDataDir(sf).empty()) continue;
        for (const unsigned threads : kThreadCounts) shards.push_back(Shard{sf, threads});
    }
    return shards;
}

// Every row's bytes, then a flag per column: a NULL equals only a NULL.
std::vector<std::string> RowsWithNulls(const QueryResult& r) {
    std::vector<std::string> rows;
    for (const Tuple& t : r.tuples) {
        std::string row(t.GetData(), t.GetLength());
        for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) row += t.IsNull(c) ? '1' : '0';
        rows.push_back(std::move(row));
    }
    return rows;
}

// "" when types and rows (bytes and NULL flags) match, in order when ordered,
// else as multisets; otherwise the first difference.
std::string RowsDifference(const QueryResult& got, const QueryResult& want, bool ordered) {
    if (got.schema.GetColumnCount() != want.schema.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
        if (got.schema.GetColumn(c).type != want.schema.GetColumn(c).type) return "column " + std::to_string(c) + " has another type";
    }
    std::vector<std::string> x = RowsWithNulls(got);
    std::vector<std::string> y = RowsWithNulls(want);
    if (!ordered) {
        std::sort(x.begin(), x.end());
        std::sort(y.begin(), y.end());
    }
    if (x.size() != y.size()) return std::to_string(x.size()) + " rows, expected " + std::to_string(y.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] != y[i]) return (ordered ? "row " : "sorted row ") + std::to_string(i) + " differs in its bytes or NULL flags";
    }
    return "";
}

// Descriptors this process has open, counted from /dev/fd.
size_t OpenDescriptors() {
    std::error_code ec;
    size_t n = 0;
    for (std::filesystem::directory_iterator it("/dev/fd", ec), end; !ec && it != end; it.increment(ec)) ++n;
    return n;
}

// Makes every temp write fail with this errno while alive.
class FailWritesScope {
public:
    explicit FailWritesScope(int error_number) { TempFile::FailWritesForTest(error_number); }
    ~FailWritesScope() { TempFile::FailWritesForTest(0); }
    FailWritesScope(const FailWritesScope&) = delete;
    FailWritesScope& operator=(const FailWritesScope&) = delete;
};

// Calls hook with each new temp file's path while alive; then writes work again.
class OpenHookScope {
public:
    explicit OpenHookScope(std::function<void(const std::string&)> hook) { TempFile::SetOpenHookForTest(std::move(hook)); }
    ~OpenHookScope() {
        TempFile::SetOpenHookForTest(nullptr);
        TempFile::FailWritesForTest(0);
    }
    OpenHookScope(const OpenHookScope&) = delete;
    OpenHookScope& operator=(const OpenHookScope&) = delete;
};

// A row's cells as text, for failure messages.
std::string Describe(const QueryResult& r, size_t row) {
    std::string out;
    for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) out += r.tuples[row].GetValue(r.schema, c).ToString() + " | ";
    return out;
}

// "" when types and rows match in order, byte for byte; else the first difference.
// Every TPC-H query is ordered or one row, so the order is fixed.
std::string ExactDifference(const QueryResult& got, const QueryResult& want) {
    if (got.schema.GetColumnCount() != want.schema.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
        if (got.schema.GetColumn(c).type != want.schema.GetColumn(c).type) return "column " + std::to_string(c) + " has another type";
    }
    if (got.tuples.size() != want.tuples.size()) return std::to_string(got.tuples.size()) + " rows, expected " + std::to_string(want.tuples.size());
    for (size_t i = 0; i < got.tuples.size(); ++i) {
        const Tuple& x = got.tuples[i];
        const Tuple& y = want.tuples[i];
        if (x.GetLength() != y.GetLength() || std::memcmp(x.GetData(), y.GetData(), x.GetLength()) != 0) {
            return "row " + std::to_string(i) + ": got " + Describe(got, i) + "expected " + Describe(want, i);
        }
    }
    return "";
}

// A parallel query's threads, memory limit (unset = the default) and spill switch.
struct RunSettings {
    unsigned threads{1};
    std::optional<size_t> memory_limit;
    bool spill_everything{false};
};

// Runs sql in the parallel executor with these settings.
QueryResult RunParallel(Database& db, const std::string& sql, const RunSettings& settings) {
    QueryOptions options;
    options.mode = ExecutionMode::PARALLEL;
    options.threads = settings.threads;
    options.memory_limit = settings.memory_limit;
    options.spill_everything = settings.spill_everything;
    return db.ExecuteSQL(sql, options);
}

// What a run gave: its rows, or the text it threw.
struct RunOutcome {
    QueryResult result;
    std::string error;
    bool threw{false};
};

// Runs sql like RunParallel, catching what it throws.
RunOutcome OutcomeOf(Database& db, const std::string& sql, const RunSettings& settings) {
    RunOutcome out;
    try {
        out.result = RunParallel(db, sql, settings);
    } catch (const std::exception& e) {
        out.threw = true;
        out.error = e.what();
    }
    return out;
}

// The temp directory has no entries, or doesn't exist; false if either can't be told.
bool TempDirEmpty(const Database& db) {
    std::error_code ec;
    const bool exists = std::filesystem::exists(db.GetTempDirectory(), ec);
    if (ec) return false;
    if (!exists) return true;
    const bool empty = std::filesystem::is_empty(db.GetTempDirectory(), ec);
    return !ec && empty;
}

// TPC-H loaded columnar, one database per scale factor and index setting,
// shared by the tests of one process and loaded on first use.
class ParallelSpillTest : public ::testing::TestWithParam<Shard> {
protected:
    static std::map<std::string, std::unique_ptr<Database>> dbs_;
    static std::string base_;
    Database* db_{nullptr};

    static void SetUpTestSuite() {
        base_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_spill_test_" + std::to_string(::getpid()))).string();
    }

    // Closes every database before its file and temp directory go.
    static void TearDownTestSuite() {
        for (auto& [key, db] : dbs_) {
            const std::string file = base_ + "_" + key + ".db";
            const std::string temp_dir = db->GetTempDirectory();
            db.reset();
            std::filesystem::remove(file);
            std::filesystem::remove_all(temp_dir);
        }
        dbs_.clear();
    }

    // The database for sf with or without the 8 indexes, or nullptr without the data.
    static Database* Db(const std::string& sf, bool indexes) {
        const std::string data_dir = FindDataDir(sf);
        if (data_dir.empty()) return nullptr;
        const std::string key = "sf" + sf + (indexes ? "_indexed" : "_plain");
        auto& slot = dbs_[key];
        if (slot) return slot.get();
        const std::string file = base_ + "_" + key + ".db";
        std::filesystem::remove(file);
        slot = std::make_unique<Database>(file, kPoolPages);
        slot->SetTempDirectory(file + "_spill");
        std::filesystem::remove_all(slot->GetTempDirectory());
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        for (const auto& td : tpch::TableDescs()) slot->LoadTable(td.name, td.schema, data_dir + td.tbl_file, options);
        auto* catalog = slot->GetCatalog();
        if (indexes) {
            for (const auto& idx : tpch::IndexDescs()) (void)catalog->CreateIndex(idx.index_name, idx.table_name, idx.column_name);
        }
        for (const auto& td : tpch::TableDescs()) catalog->UpdateTableStats(td.name);
        return slot.get();
    }

    // This shard's database with or without the indexes. Skips without the data:
    // callers check IsSkipped().
    void NeedShardDb(bool indexes) {
        db_ = Db(GetParam().sf, indexes);
        if (db_ == nullptr) GTEST_SKIP() << "TPC-H SF=" << GetParam().sf << " data not found. Run bench/tpch/generate_tpch_data.sh first.";
    }
};

std::map<std::string, std::unique_ptr<Database>> ParallelSpillTest::dbs_;
std::string ParallelSpillTest::base_;

INSTANTIATE_TEST_SUITE_P(Shards, ParallelSpillTest, ::testing::ValuesIn(Shards()),
                         [](const ::testing::TestParamInfo<Shard>& info) { return NameOf(info.param); });

TEST_P(ParallelSpillTest, TpchSpillEverythingIsByteIdentical) {
    const unsigned threads = GetParam().threads;
    for (const bool indexes : {false, true}) {
        NeedShardDb(indexes);
        if (IsSkipped()) return;
        for (const auto& q : tpch::Queries()) {
            SCOPED_TRACE(q.tag + (indexes ? " with indexes" : " without indexes"));
            RunSettings settings;
            settings.threads = threads;
            const QueryResult want = RunParallel(*db_, q.sql, settings);
            ASSERT_EQ(db_->LastParallelStats().spill_files, 0u) << "the default limit spills nothing";
            ASSERT_FALSE(want.tuples.empty());

            settings.spill_everything = true;
            const QueryResult got = RunParallel(*db_, q.sql, settings);
            const ParallelQueryStats stats = db_->LastParallelStats();
            EXPECT_EQ(stats.threads, threads);
            EXPECT_EQ(ExactDifference(got, want), "");
            // Every query has a breaker, and each breaker reads back what it wrote.
            EXPECT_GT(stats.spill_files, 0u);
            EXPECT_GT(stats.spill_bytes_written, 0u);
            EXPECT_GT(stats.spill_bytes_read, 0u);
        }
        EXPECT_TRUE(TempDirEmpty(*db_));
    }
}

TEST_P(ParallelSpillTest, TinyBudgetMatches) {
    NeedShardDb(false);
    if (IsSkipped()) return;
    const unsigned threads = GetParam().threads;
    const size_t floors = threads * kWorkerMinimumBytes;
    for (const auto& q : tpch::Queries()) {
        SCOPED_TRACE(q.tag);
        RunSettings settings;
        settings.threads = threads;
        const QueryResult want = RunParallel(*db_, q.sql, settings);

        settings.memory_limit = floors;
        const QueryResult got = RunParallel(*db_, q.sql, settings);
        const ParallelQueryStats stats = db_->LastParallelStats();
        EXPECT_EQ(ExactDifference(got, want), "");
        EXPECT_EQ(stats.memory_limit, floors);
        EXPECT_LE(stats.peak_tracked_bytes, floors);
        // With only the floors there's no shared pool, so state a breaker keeps for the
        // next pipeline stays on its floor when it fits the kept cap.
        // At SF=0.01 all of it does.
        if (GetParam().sf == "0.01") {
            const char* const kept_rule = "relies on the kept cap: small finished state stays on its floor";
            EXPECT_EQ(stats.spill_files, 0u) << kept_rule;
            EXPECT_EQ(stats.spill_bytes_written, 0u) << kept_rule;
        }
        RecordProperty(q.tag + "_spill_bytes_written", std::to_string(stats.spill_bytes_written));

        // At kept cap 0 every finished state leaves its floor, so every query spills.
        const KeptCapScope no_keep(0);
        const QueryResult spilled = RunParallel(*db_, q.sql, settings);
        const ParallelQueryStats no_keep_stats = db_->LastParallelStats();
        EXPECT_EQ(ExactDifference(spilled, want), "") << "kept cap 0";
        EXPECT_LE(no_keep_stats.peak_tracked_bytes, floors) << "kept cap 0";
        const char* const floors_rule = "with no shared room and no kept cap, kept state spills at Finalize";
        EXPECT_GT(no_keep_stats.spill_files, 0u) << floors_rule;
        EXPECT_GT(no_keep_stats.spill_bytes_written, 0u) << floors_rule;
        RecordProperty(q.tag + "_no_keep_spill_bytes_written", std::to_string(no_keep_stats.spill_bytes_written));
    }
    EXPECT_TRUE(TempDirEmpty(*db_));
}

// Random queries over tables a tenth NULL: spilling everything changes no byte or flag.
// Queries reading DOUBLEs and unordered LIMITs, which may legitimately differ, are left out.
TEST_F(ParallelSpillTest, NullTablesSpillByteIdentical) {
    constexpr int kSeeds = 12;
    constexpr int kQueriesPerSeed = 8;
    const std::string base = base_ + "_nulls";
    int failures = 0;
    int compared = 0;
    int spilled = 0;
    int null_cells = 0;
    int left_joins = 0;  // queries run here that have a LEFT join
    for (int seed = 1; seed <= kSeeds; ++seed) {
        test::Rng rng = test::SeedRng(seed);
        const std::vector<test::TableData> tables = test::SeedTables(rng, seed, true, true);
        std::filesystem::remove(base + ".db");
        {
            Database db(base + ".db", kPoolPages);
            db.SetTempDirectory(base + "_spill");
            LoadOptions options;
            options.threads = 4;
            options.null_text = test::kNullText;
            for (const test::TableData& t : tables) {
                const std::string path = base + "_" + t.name + ".tbl";
                test::WriteTable(t, path);
                db.LoadTable(t.name, test::SchemaOf(t), path, options);
                std::filesystem::remove(path);
            }
            test::QueryGen gen(rng, tables);
            for (int n = 0; n < kQueriesPerSeed; ++n) {
                const test::GeneratedQuery q = gen.Next();
                if (q.uses_double || (q.keys.empty() && q.limit >= 0)) continue;
                const std::string sql = q.Sql();
                if (sql.find(" LEFT JOIN ") != std::string::npos) ++left_joins;
                for (const unsigned threads : {1u, 4u}) {
                    RunSettings settings;
                    settings.threads = threads;
                    const RunOutcome want = OutcomeOf(db, sql, settings);
                    settings.spill_everything = true;
                    const RunOutcome got = OutcomeOf(db, sql, settings);
                    if (!got.threw) spilled += db.LastParallelStats().spill_files > 0 ? 1 : 0;
                    // Both runs throw the same text, or neither does; a throwing query is left out.
                    std::string why;
                    if (want.threw != got.threw) {
                        why = want.threw ? "only the unspilled run threw: " + want.error : "only the spilled run threw: " + got.error;
                    } else if (want.threw) {
                        if (got.error != want.error) why = "threw '" + got.error + "' spilled, '" + want.error + "' not";
                    } else {
                        why = RowsDifference(got.result, want.result, !q.keys.empty());
                        for (const Tuple& t : want.result.tuples) {
                            for (uint32_t c = 0; c < want.result.schema.GetColumnCount(); ++c) null_cells += t.IsNull(c) ? 1 : 0;
                        }
                        ++compared;
                    }
                    if (!why.empty() && ++failures <= 20) ADD_FAILURE() << "seed " << seed << ", query " << n << ", " << threads << " threads: " << sql << "\n  " << why;
                }
            }
            EXPECT_TRUE(TempDirEmpty(db));
        }
        std::filesystem::remove(base + ".db");
        std::filesystem::remove_all(base + "_spill");
    }
    EXPECT_EQ(failures, 0);
    EXPECT_GT(compared, 0);
    EXPECT_GT(spilled, 0) << "some runs spill";
    EXPECT_GT(null_cells, 0) << "NULLs reach the answers";
    EXPECT_GT(left_joins, 0) << "some queries have a LEFT join";
    RecordProperty("compared", compared);
    RecordProperty("spilled", spilled);
    RecordProperty("null_cells", null_cells);
    RecordProperty("left_joins", left_joins);
}

// After a failed spill: the pool's mode off, no page pinned, the pool drops,
// the temp directory empty and no descriptor left open.
void ExpectNothingLeft(Database& db, size_t descriptors, const std::string& label) {
    BufferPoolManager* bpm = db.GetBufferPoolManager();
    EXPECT_FALSE(bpm->IsConcurrent()) << label;
    for (size_t f = 0; f < bpm->GetPoolSize(); ++f) {
        ASSERT_EQ(bpm->GetPage(static_cast<frame_id_t>(f)).GetPinCount(), 0) << label << ": frame " << f << " stayed pinned";
    }
    EXPECT_NO_THROW(bpm->DropAllPages()) << label;
    EXPECT_TRUE(TempDirEmpty(db)) << label;
    EXPECT_EQ(OpenDescriptors(), descriptors) << label;
}

// Runs sql, returning what it threw, or "" when it answered (into *result if given).
std::string RunCaught(Database& db, const std::string& sql, const RunSettings& settings, QueryResult* result = nullptr) {
    try {
        QueryResult r = RunParallel(db, sql, settings);
        if (result != nullptr) *result = std::move(r);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// Flips the checksum's first byte in every block of the temp file open on fd.
void DamageEveryBlock(int fd) {
    const off_t size = ::lseek(fd, 0, SEEK_END);
    off_t at = 0;
    while (at + static_cast<off_t>(sizeof(TempBlockHeader)) <= size) {
        TempBlockHeader header{};
        ASSERT_EQ(::pread(fd, &header, sizeof(header), at), static_cast<ssize_t>(sizeof(header)));
        header.crc ^= 0xFFu;
        ASSERT_EQ(::pwrite(fd, &header, sizeof(header), at), static_cast<ssize_t>(sizeof(header)));
        at += static_cast<off_t>(sizeof(TempBlockHeader) + header.payload_bytes);
    }
}

TEST_F(ParallelSpillTest, FailureMidSpillLeavesNothing) {
    const std::string sf = FindDataDir("0.1").empty() ? "0.01" : "0.1";
    Database* db = Db(sf, false);
    if (db == nullptr) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
    const std::string no_space = "out of temp space in " + db->GetTempDirectory() + " while spilling: " + std::strerror(ENOSPC);
    const std::string reference_sql = "SELECT n_name, r_name FROM nation JOIN region ON n_regionkey = r_regionkey ORDER BY n_name";
    const QueryResult reference_want = reference::RunQuery(*db, reference_sql);
    ASSERT_EQ(reference_want.tuples.size(), 25u);

    // Q3's joins spill, so their spill phase runs; Q1 spills only in aggregate and sort.
    for (const std::string tag : {"Q3", "Q1"}) {
        const std::string sql = tpch::FindQuery(tag)->sql;
        RunSettings settings;
        settings.threads = kFailureThreads;
        const QueryResult want = RunParallel(*db, sql, settings);
        settings.spill_everything = true;

        // Every write fails, from the first; then writes fail from the n-th file opened on.
        int threw = 0;
        for (const int fail_from : {0, 1, 4, 16}) {
            const std::string label = "SF=" + sf + " " + tag + (fail_from == 0 ? ", every write failing" : ", writes failing from file " + std::to_string(fail_from));
            const size_t descriptors = OpenDescriptors();
            ASSERT_GT(descriptors, 0u) << "can't list /dev/fd";
            std::atomic<int> opened{0};
            std::string error;
            QueryResult got;
            {
                OpenHookScope hook([&opened, fail_from](const std::string&) {
                    if (opened.fetch_add(1) + 1 == fail_from) TempFile::FailWritesForTest(ENOSPC);
                });
                std::optional<FailWritesScope> fail;
                if (fail_from == 0) fail.emplace(ENOSPC);
                error = RunCaught(*db, sql, settings, &got);
            }
            // Once writes are armed a write follows the file's opening, so it must fail.
            const bool armed = opened.load() >= std::max(fail_from, 1);
            if (armed) EXPECT_FALSE(error.empty()) << label << ": " << opened.load() << " files opened, yet no write failed";
            if (!error.empty()) {
                ++threw;
                EXPECT_EQ(error, no_space) << label;
            } else {
                EXPECT_EQ(ExactDifference(got, want), "") << label << ": no write failed, so it must answer";
            }
            ExpectNothingLeft(*db, descriptors, label);

            // The same database answers again: spilling everything, then through the reference.
            const QueryResult again = RunParallel(*db, sql, settings);
            EXPECT_EQ(ExactDifference(again, want), "") << label;
            EXPECT_GT(db->LastParallelStats().spill_files, 0u) << label;
            EXPECT_EQ(ExactDifference(reference::RunQuery(*db, reference_sql), reference_want), "") << label;
        }
        EXPECT_GE(threw, 2) << tag << ": failing from the start, and from the first file, always throws";
        RecordProperty(tag + "_runs_that_threw", threw);
    }

    // A block damaged once its file is finished, read in Q3's spill phase,
    // at 1 thread and at 18. Q3's first pipeline (the first join's build) runs
    // on one worker, so it opens one file, finished once a later pipeline
    // opens the next. Every file opened so far is damaged then.
    const std::string q3 = tpch::FindQuery("Q3")->sql;
    for (const unsigned threads : {1u, kFailureThreads}) {
        const std::string label = "SF=" + sf + " Q3, damaged block, " + std::to_string(threads) + " threads";
        RunSettings settings;
        settings.threads = threads;
        const QueryResult want = RunParallel(*db, q3, settings);
        settings.spill_everything = true;
        const size_t descriptors = OpenDescriptors();
        BufferPoolManager* bpm = db->GetBufferPoolManager();
        std::mutex mutex;
        std::vector<int> kept;  // a second descriptor on each file opened before the damage
        int opened = 0;
        bool first_serial = false;
        std::string error;
        {
            OpenHookScope hook([&](const std::string& path) {
                const std::lock_guard<std::mutex> lock(mutex);
                if (++opened == 1) {
                    first_serial = !bpm->IsConcurrent();
                    kept.push_back(::open(path.c_str(), O_RDWR | O_CLOEXEC));
                } else if (opened == 2) {
                    for (const int fd : kept) {
                        if (fd >= 0) DamageEveryBlock(fd);
                    }
                }
            });
            error = RunCaught(*db, q3, settings);
        }
        ASSERT_EQ(kept.size(), 1u) << label;
        ASSERT_GE(kept[0], 0) << label << ": couldn't open the first temp file";
        ::close(kept[0]);
        EXPECT_TRUE(first_serial) << label << ": the first pipeline ran on several workers, so its file may not be finished";
        EXPECT_GE(opened, 2) << label;
        EXPECT_EQ(error, "damaged temp file: checksum mismatch") << label;
        ExpectNothingLeft(*db, descriptors, label);
        EXPECT_EQ(ExactDifference(RunParallel(*db, q3, settings), want), "") << label << ": after the damaged block";
    }
}

// A grouped, sorted query on one small columnar table of several row groups,
// for what spilling leaves behind in the temp directory.
class ParallelTempDirectoryTest : public ::testing::Test {
protected:
    static constexpr int64_t kRows = 150000;
    static constexpr int64_t kGroups = 97;
    static constexpr const char* kSql = "SELECT b, COUNT(*), SUM(a) FROM t GROUP BY b ORDER BY b";
    std::string base_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        base_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_temp_dir_test_" + std::to_string(::getpid()))).string();
        RemoveFiles();
        {
            std::ofstream tbl(base_ + ".tbl");
            for (int64_t n = 0; n < kRows; ++n) tbl << n << "|" << n % kGroups << "\n";
        }
        db_ = std::make_unique<Database>(base_ + ".db", kPoolPages);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        db_->LoadTable("t", Schema({Column("a", ColumnType::BigInt()), Column("b", ColumnType::BigInt())}), base_ + ".tbl", options);
    }

    void TearDown() override {
        db_.reset();
        RemoveFiles();
    }

    // Removes every file and directory this test may have made.
    void RemoveFiles() const {
        for (const std::string suffix : {".db", ".tbl"}) std::filesystem::remove(base_ + suffix);
        for (const std::string suffix : {".db.tmp", "_outer", "_existing", "_failing"}) std::filesystem::remove_all(base_ + suffix);
    }

    // Runs the query with every breaker spilling; fails the test if it didn't spill.
    void RunSpilling(unsigned threads) {
        RunSettings settings;
        settings.threads = threads;
        settings.spill_everything = true;
        const QueryResult result = RunParallel(*db_, kSql, settings);
        EXPECT_EQ(result.tuples.size(), static_cast<size_t>(kGroups));
        ASSERT_GT(db_->LastParallelStats().spill_files, 0u) << "the query has to spill for this test to mean anything";
    }
};

TEST_F(ParallelTempDirectoryTest, DefaultDirectoryGoesAfterSpilling) {
    const std::string dir = db_->GetTempDirectory();
    ASSERT_EQ(dir, base_ + ".db.tmp");
    ASSERT_FALSE(std::filesystem::exists(dir));
    RunSpilling(4);
    EXPECT_FALSE(std::filesystem::exists(dir));
}

TEST_F(ParallelTempDirectoryTest, MissingNestedDirectoriesGo) {
    const std::string outer = base_ + "_outer";
    ASSERT_FALSE(std::filesystem::exists(outer));
    db_->SetTempDirectory(outer + "/inner");
    RunSpilling(4);
    EXPECT_FALSE(std::filesystem::exists(outer + "/inner"));
    EXPECT_FALSE(std::filesystem::exists(outer));
}

TEST_F(ParallelTempDirectoryTest, DirectoriesThatWereThereStay) {
    const std::string existing = base_ + "_existing";
    ASSERT_TRUE(std::filesystem::create_directory(existing));

    // A missing directory under it goes; it stays
    db_->SetTempDirectory(existing + "/inner");
    RunSpilling(1);
    EXPECT_FALSE(std::filesystem::exists(existing + "/inner"));
    EXPECT_TRUE(std::filesystem::is_directory(existing));

    // As the temp directory itself, it stays too
    db_->SetTempDirectory(existing);
    RunSpilling(1);
    EXPECT_TRUE(std::filesystem::is_directory(existing));
    EXPECT_TRUE(std::filesystem::is_empty(existing));
}

TEST_F(ParallelTempDirectoryTest, FailedSpillLeavesNoDirectory) {
    const std::string failing = base_ + "_failing";
    const std::string dir = failing + "/inner";
    db_->SetTempDirectory(dir);
    RunSettings settings;
    settings.threads = 4;
    settings.spill_everything = true;
    std::string error;
    {
        const FailWritesScope fail(ENOSPC);
        error = RunCaught(*db_, kSql, settings);
    }
    EXPECT_EQ(error, "out of temp space in " + dir + " while spilling: " + std::strerror(ENOSPC));
    EXPECT_FALSE(std::filesystem::exists(dir));
    EXPECT_FALSE(std::filesystem::exists(failing));
}

}  // namespace
}  // namespace shilmandb
