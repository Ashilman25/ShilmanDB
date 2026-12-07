#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engine/database.hpp"
#include "executor/parallel/sort.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

// OFFSET over a sort, over DISTINCT ON and over unordered rows, on a table
// of five row groups: the same rows at one and 18 threads, spilled or not.
namespace shilmandb {
namespace {

constexpr size_t kRows = 4 * 65536 + 4000;  // five row groups
constexpr unsigned kThreads = 18;
constexpr size_t kStride = 7919;  // a prime that doesn't divide kRows, so pg_v is a permutation
constexpr size_t kKeys = 1000;    // pg_k's values
constexpr size_t kFewKeys = 50;   // "pg_k < 50" keeps 5% of the rows, in every row group
constexpr size_t kNone = std::numeric_limits<size_t>::max();  // no LIMIT

// Row r's sort value: every value in [0, kRows) exactly once.
size_t ValueOf(size_t r) { return (r * kStride) % kRows; }

// Row r's string, wide enough that a spilled sort writes real blocks.
std::string StringOf(size_t r) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "row-%07zu-padded-out-to-a-wider-string", r);
    return buf;
}

// Writes every row as a .tbl line.
void WriteRows(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    for (size_t r = 0; r < kRows; ++r) out << r << '|' << ValueOf(r) << '|' << r % kKeys << '|' << StringOf(r) << "|\n";
}

// The rows a LIMIT and OFFSET keep of n rows.
size_t Kept(size_t n, size_t offset, size_t limit) {
    if (offset >= n) return 0;
    return std::min(n - offset, limit);
}

// The paging clause for a LIMIT (kNone for none) and an OFFSET.
std::string Paging(size_t offset, size_t limit) {
    std::string out;
    if (limit != kNone) out += " LIMIT " + std::to_string(limit);
    return out + " OFFSET " + std::to_string(offset);
}

// One way to run a query.
struct RunConfig {
    std::string name;
    QueryOptions options;
};

// One thread and 18 threads.
std::vector<RunConfig> Unspilled() {
    QueryOptions one;
    one.threads = 1;
    QueryOptions many;
    many.threads = kThreads;
    return {{"one thread", one}, {"18 threads", many}};
}

// One thread and 18 threads, every breaker spilling everything it holds.
std::vector<RunConfig> Spilled() {
    std::vector<RunConfig> configs = Unspilled();
    for (RunConfig& config : configs) {
        config.name += ", spilled";
        config.options.spill_everything = true;
    }
    return configs;
}

// Every row as text, cells split by '|'.
std::vector<std::string> TextRows(const QueryResult& result) {
    std::vector<std::string> rows;
    rows.reserve(result.tuples.size());
    for (const Tuple& t : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            row += (c > 0 ? "|" : "") + (t.IsNull(c) ? std::string("NULL") : t.GetValue(result.schema, c).ToString());
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

// Caps the sort's merge fan-in while alive, so a merge takes several passes.
struct FanInScope {
    explicit FanInScope(size_t most) { parallel::SetSortFanInForTest(most); }
    ~FanInScope() { parallel::SetSortFanInForTest(0); }
    FanInScope(const FanInScope&) = delete;
    FanInScope& operator=(const FanInScope&) = delete;
};

// The generated table, loaded once for the suite.
class ParallelPagingTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;
    static std::vector<size_t> by_value_;  // every row, in pg_v order
    static std::vector<size_t> few_;       // the rows with pg_k < kFewKeys, in pg_v order

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_paging_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(file_ + "_spill");

        const std::string path = file_ + "_pg.tbl";
        WriteRows(path);
        db_->LoadTable("pg",
                       Schema({Column("pg_id", TypeId::INTEGER), Column("pg_v", TypeId::INTEGER), Column("pg_k", TypeId::INTEGER),
                               Column("pg_s", ColumnType::Varchar(48))}),
                       path);
        std::filesystem::remove(path);
        by_value_.assign(kRows, 0);
        for (size_t r = 0; r < kRows; ++r) by_value_[ValueOf(r)] = r;
        for (const size_t r : by_value_) {
            if (r % kKeys < kFewKeys) few_.push_back(r);
        }
    }

    // Also runs when the setup threw part way, so db_ may be empty.
    static void TearDownTestSuite() {
        const std::string temp_dir = db_ ? db_->GetTempDirectory() : file_ + "_spill";
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir);
        by_value_.clear();
        few_.clear();
    }

    // pg_id, then pg_s when with_strings, of the sorted rows a page keeps.
    static std::vector<std::string> Page(const std::vector<size_t>& sorted, size_t offset, size_t limit, bool with_strings) {
        std::vector<std::string> rows;
        const size_t kept = Kept(sorted.size(), offset, limit);
        for (size_t i = offset; i < offset + kept; ++i) {
            const size_t r = sorted[i];
            rows.push_back(std::to_string(r) + (with_strings ? "|" + StringOf(r) : ""));
        }
        return rows;
    }

    // The database's plan for sql, as ExecuteSQL makes it.
    static std::unique_ptr<PlanNode> PlanOf(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.Plan(std::move(*Parser(sql).Parse()));
    }

    // Each pg_k below kFewKeys with its row of largest pg_v, keys ascending.
    static std::vector<std::string> LastPerKey() {
        std::vector<size_t> best(kFewKeys, 0);
        for (const size_t r : few_) best[r % kKeys] = r;  // few_ is in pg_v order
        std::vector<std::string> out;
        for (size_t k = 0; k < kFewKeys; ++k) out.push_back(std::to_string(k) + "|" + std::to_string(best[k]));
        return out;
    }
};

std::unique_ptr<Database> ParallelPagingTest::db_;
std::string ParallelPagingTest::file_;
std::vector<size_t> ParallelPagingTest::by_value_;
std::vector<size_t> ParallelPagingTest::few_;

// OFFSET over a sort at batch, row group and result edges, with and
// without a LIMIT, so the top n keeps limit + offset rows at every split.
TEST_F(ParallelPagingTest, OffsetOverSortAtEveryBoundary) {
    std::vector<std::pair<size_t, size_t>> pages;
    for (const size_t offset : {size_t{0}, size_t{2049}, size_t{65536}, kRows - 1, kRows, kRows + 1}) {
        for (const size_t limit : {kNone, size_t{1}, size_t{3000}}) pages.emplace_back(offset, limit);
    }
    // A LIMIT ending one short of, exactly at and one past the last row.
    for (const size_t limit : {size_t{4}, size_t{5}, size_t{6}}) pages.emplace_back(kRows - 5, limit);

    for (const auto& [offset, limit] : pages) {
        const std::string sql = "SELECT pg_id FROM pg ORDER BY pg_v" + Paging(offset, limit);
        SCOPED_TRACE(sql);
        const std::vector<std::string> want = Page(by_value_, offset, limit, false);
        for (const RunConfig& config : Unspilled()) {
            SCOPED_TRACE(config.name);
            const QueryResult result = db_->ExecuteSQL(sql, config.options);
            EXPECT_EQ(result.tuples.size(), want.size());
            EXPECT_TRUE(TextRows(result) == want) << "the page holds other rows";
        }
    }

    // The offset rides the LIMIT right above the sort, under the projection that drops
    // the hidden key, so the sort still folds it into a top n.
    const auto plan = PlanOf("SELECT pg_id FROM pg ORDER BY pg_v LIMIT 5 OFFSET 7");
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::LIMIT);
    const auto& limit = static_cast<const LimitPlanNode&>(*plan->children[0]);
    EXPECT_EQ(limit.limit, 5);
    EXPECT_EQ(limit.offset, 7);
    EXPECT_FALSE(limit.no_limit);
    EXPECT_EQ(limit.children[0]->type, PlanNodeType::SORT);
}

// A spilled sort merges its runs, in several passes when its fan-in is capped,
// and still drops exactly the first offset rows. A filter in every row group
// keeps the sorts small.
TEST_F(ParallelPagingTest, OffsetOverSpilledSort) {
    const size_t n = few_.size();
    for (const size_t fan_in : {size_t{0}, size_t{2}}) {
        FanInScope cap(fan_in);
        SCOPED_TRACE(fan_in == 0 ? "default fan-in" : "fan-in 2");
        for (const size_t offset : {size_t{0}, size_t{2049}, n - 1, n, n + 7}) {
            for (const size_t limit : {kNone, size_t{3}, size_t{3000}}) {
                const std::string sql = "SELECT pg_id, pg_s FROM pg WHERE pg_k < " + std::to_string(kFewKeys) + " ORDER BY pg_v" + Paging(offset, limit);
                SCOPED_TRACE(sql);
                const std::vector<std::string> want = Page(few_, offset, limit, true);
                for (const RunConfig& config : Spilled()) {
                    SCOPED_TRACE(config.name);
                    const QueryResult result = db_->ExecuteSQL(sql, config.options);
                    EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "the sort should spill";
                    EXPECT_EQ(result.tuples.size(), want.size());
                    EXPECT_TRUE(TextRows(result) == want) << "the page holds other rows";
                }
            }
        }
    }
}

// Without ORDER BY which rows OFFSET skips is unspecified, but how many come back isn't:
// the shared counter hands out row numbers, so workers keep exactly the page's count.
TEST_F(ParallelPagingTest, UnorderedOffsetCounts) {
    // pg_k < 500 keeps the first half of every run of kKeys rows.
    const size_t filtered = (kRows / kKeys) * (kKeys / 2) + std::min<size_t>(kRows % kKeys, kKeys / 2);

    // Each shape's SQL, its row count and what each of its rows must be.
    struct Shape {
        std::string sql;
        size_t rows;
        bool (*valid)(const std::string& row);
    };
    const std::vector<Shape> shapes = {
        {"SELECT pg_id FROM pg", kRows, [](const std::string& row) { return std::stoul(row) < kRows; }},
        {"SELECT pg_id FROM pg WHERE pg_k < 500", filtered, [](const std::string& row) { return std::stoul(row) % kKeys < kKeys / 2; }},
        {"SELECT pg_k, COUNT(*) FROM pg GROUP BY pg_k", kKeys,
         [](const std::string& row) {
             const size_t k = std::stoul(row.substr(0, row.find('|')));
             const size_t count = std::stoul(row.substr(row.find('|') + 1));
             return k < kKeys && count == kRows / kKeys + (k < kRows % kKeys ? 1 : 0);
         }},
        // HAVING narrows each batch in place, so the LIMIT sees a selection, not every row.
        {"SELECT pg_k, COUNT(*) FROM pg GROUP BY pg_k HAVING COUNT(*) > " + std::to_string(kRows / kKeys), kRows % kKeys,
         [](const std::string& row) {
             const size_t k = std::stoul(row.substr(0, row.find('|')));
             return k < kRows % kKeys && std::stoul(row.substr(row.find('|') + 1)) == kRows / kKeys + 1;
         }},
    };
    for (const Shape& shape : shapes) {
        for (const size_t offset : {size_t{0}, size_t{1}, size_t{2048}, size_t{65536}, shape.rows / 2, shape.rows - 1, shape.rows, shape.rows + 1}) {
            for (const size_t limit : {kNone, size_t{0}, size_t{5}, size_t{2049}}) {
                const std::string sql = shape.sql + Paging(offset, limit);
                SCOPED_TRACE(sql);
                for (const RunConfig& config : Unspilled()) {
                    SCOPED_TRACE(config.name);
                    const QueryResult result = db_->ExecuteSQL(sql, config.options);
                    EXPECT_EQ(result.tuples.size(), Kept(shape.rows, offset, limit));
                    // Every row is one the query gives, and none comes twice.
                    std::set<std::string> distinct;
                    for (const std::string& row : TextRows(result)) {
                        EXPECT_TRUE(shape.valid(row)) << "a row the query doesn't give: " << row;
                        EXPECT_TRUE(distinct.insert(row).second) << "a repeated row: " << row;
                    }
                }
            }
        }
    }
}

// LIMIT 0 keeps nothing whatever the offset: the sort holds no row, so nothing spills.
TEST_F(ParallelPagingTest, LimitZeroWithOffset) {
    for (const std::string sql : {"SELECT pg_id FROM pg ORDER BY pg_v LIMIT 0 OFFSET 5", "SELECT pg_id, pg_s FROM pg ORDER BY pg_s DESC LIMIT 0 OFFSET 100000",
                                  "SELECT pg_id FROM pg LIMIT 0 OFFSET 5", "SELECT pg_id FROM pg OFFSET 5 LIMIT 0"}) {
        SCOPED_TRACE(sql);
        std::vector<RunConfig> configs = Unspilled();
        const std::vector<RunConfig> spilled = Spilled();
        configs.insert(configs.end(), spilled.begin(), spilled.end());
        for (const RunConfig& config : configs) {
            SCOPED_TRACE(config.name);
            EXPECT_EQ(db_->ExecuteSQL(sql, config.options).tuples.size(), 0u);
            EXPECT_EQ(db_->LastParallelStats().spill_bytes_written, 0u) << "a LIMIT 0 sort should hold nothing";
        }
    }
}

// An OFFSET above DISTINCT ON skips kept rows, never sorted ones: the LIMIT stays
// above DistinctOn with its offset, and the sort keeps every row.
TEST_F(ParallelPagingTest, OffsetAboveDistinctOn) {
    const std::vector<std::string> per_key = LastPerKey();
    const std::string select = "SELECT DISTINCT ON (pg_k) pg_k, pg_id FROM pg WHERE pg_k < " + std::to_string(kFewKeys) + " ORDER BY pg_k, pg_v DESC";

    // pg_v is a hidden key, so a projection drops it above the LIMIT.
    const std::string dumped = test::DumpPlan(*PlanOf(select + " LIMIT 2 OFFSET 3"));
    EXPECT_EQ(dumped.find("Projection\n"), 0u) << dumped;
    EXPECT_NE(dumped.find("| limit: 2\n  | offset: 3\n    DistinctOn\n"), std::string::npos) << dumped;

    std::vector<RunConfig> configs = Unspilled();
    const std::vector<RunConfig> spilled = Spilled();
    configs.insert(configs.end(), spilled.begin(), spilled.end());
    for (const size_t offset : {size_t{0}, size_t{1}, kFewKeys - 2, kFewKeys - 1, kFewKeys, kFewKeys + 1}) {
        for (const size_t limit : {kNone, size_t{2}, kFewKeys}) {
            const std::string sql = select + Paging(offset, limit);
            SCOPED_TRACE(sql);
            const size_t kept = Kept(kFewKeys, offset, limit);
            const std::vector<std::string> want(per_key.begin() + static_cast<std::ptrdiff_t>(std::min(offset, kFewKeys)),
                                                per_key.begin() + static_cast<std::ptrdiff_t>(std::min(offset, kFewKeys) + kept));
            for (const RunConfig& config : configs) {
                SCOPED_TRACE(config.name);
                EXPECT_TRUE(TextRows(db_->ExecuteSQL(sql, config.options)) == want) << "the page holds other keys";
            }
        }
    }
}

}  // namespace
}  // namespace shilmandb
