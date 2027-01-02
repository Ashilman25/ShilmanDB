#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/hash_aggregate.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/materialize.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

// UNION, INTERSECT and EXCEPT, with and without ALL, over tables of several row groups:
// the same rows at one and 18 threads, spilled and squeezed to the floors,
// against sets computed here. UNION ALL feeds its parent's sink straight from each branch:
// the result, a sort, an aggregate and a join's build side.
namespace shilmandb {
namespace {

using parallel::kWorkerMinimumBytes;

constexpr size_t kLeftRows = 2 * 65536 + 2000;  // three row groups
constexpr size_t kRightRows = 65536 + 2000;     // two row groups
constexpr unsigned kThreads = 18;

// One generated row; a NULL cell is empty. m counts its column's scale units.
struct Row {
    int id{0};
    std::optional<int> k;
    std::optional<std::string> s;
    std::optional<int64_t> m;
    std::optional<int64_t> b;  // r only
};

// A key's string: wide enough that squeezed states spill, NULL now and then.
std::optional<std::string> StringFor(int k) {
    if (k % 11 == 0) return std::nullopt;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "value-%05d-padded-out-to-a-wider-string", k % 9000);
    return std::string(buf);
}

// A NULL key's string: a few orphans and some NULLs.
std::optional<std::string> OrphanFor(size_t r, size_t kinds) {
    if (r % 3 == 0) return std::nullopt;
    return "orphan-" + std::to_string(r % kinds);
}

// Row r of l: each key about four times, money in cents.
Row LeftAt(size_t r) {
    Row row;
    row.id = static_cast<int>(r);
    if (r % 97 != 0) row.k = static_cast<int>(r % 30000);
    row.s = row.k ? StringFor(*row.k) : OrphanFor(r, 5);
    if (r % 83 != 0) row.m = static_cast<int64_t>((r * 7) % 100000);
    return row;
}

// Row r of rt: keys overlap l's from 15000 to 29999, money in ten-thousandths,
// and big integers past 32 bits now and then.
Row RightAt(size_t r) {
    Row row;
    row.id = static_cast<int>(r);
    if (r % 89 != 0) row.k = static_cast<int>(r % 25000) + 15000;
    row.s = row.k ? StringFor(*row.k) : OrphanFor(r, 7);
    if (r % 79 != 0) row.m = static_cast<int64_t>((r * 3) % 400000) * 25;
    if (r % 71 != 0) row.b = static_cast<int64_t>(r % 40000) - 5000 + (r % 5 == 0 ? int64_t{4000000000} : 0);
    return row;
}

// A scaled integer as a NUMERIC literal with `scale` digits after the point.
std::string ScaledText(int64_t v, int scale) {
    const bool negative = v < 0;
    const uint64_t magnitude = negative ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    uint64_t unit = 1;
    for (int i = 0; i < scale; ++i) unit *= 10;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%llu.%0*llu", negative ? "-" : "", static_cast<unsigned long long>(magnitude / unit), scale,
                  static_cast<unsigned long long>(magnitude % unit));
    return buf;
}

// A cell as a .tbl field, \N for NULL.
template <typename T, typename Text>
std::string Field(const std::optional<T>& v, Text text) {
    return v ? text(*v) : "\\N";
}

// Writes .tbl lines: id, k, s, m at `scale`, and b if with_b.
void WriteRows(const std::string& path, size_t count, const std::function<Row(size_t)>& at, int scale, bool with_b) {
    std::ofstream out(path, std::ios::binary);
    const auto number = [](int64_t v) { return std::to_string(v); };
    for (size_t r = 0; r < count; ++r) {
        const Row row = at(r);
        out << row.id << '|' << Field(row.k, [](int v) { return std::to_string(v); }) << '|' << Field(row.s, [](const std::string& v) { return v; })
            << '|' << Field(row.m, [scale](int64_t v) { return ScaledText(v, scale); }) << '|';
        if (with_b) out << Field(row.b, number) << '|';
        out << '\n';
    }
}

// A cell as the results print it: NULL as NULL.
std::string Cell(const std::optional<int>& v) { return v ? std::to_string(*v) : "NULL"; }
std::string Cell(const std::optional<int64_t>& v) { return v ? std::to_string(*v) : "NULL"; }
std::string Cell(const std::optional<std::string>& v) { return v ? *v : "NULL"; }

// Every row as text, cells split by '|', NULL as NULL; sorted unless ordered.
std::vector<std::string> TextRows(const std::vector<Tuple>& tuples, const Schema& schema, bool ordered = false) {
    std::vector<std::string> rows;
    rows.reserve(tuples.size());
    for (const Tuple& t : tuples) {
        std::string row;
        for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) {
            row += (c > 0 ? "|" : "") + (t.IsNull(c) ? std::string("NULL") : t.GetValue(schema, c).ToString());
        }
        rows.push_back(std::move(row));
    }
    if (!ordered) std::sort(rows.begin(), rows.end());
    return rows;
}

// Counts of each row's text.
using Counts = std::map<std::string, int64_t>;

// The rows a set operation gives from each side's counts, sorted as text.
std::vector<std::string> SetOf(SetOpKind kind, bool all, const Counts& left, const Counts& right) {
    Counts out;
    if (kind == SetOpKind::UNION) {
        out = left;
        for (const auto& [row, n] : right) out[row] += n;
        if (!all) {
            for (auto& [row, n] : out) n = 1;
        }
    } else {
        for (const auto& [row, l] : left) {
            const auto found = right.find(row);
            const int64_t r = found == right.end() ? 0 : found->second;
            int64_t n = 0;
            if (kind == SetOpKind::INTERSECT) n = all ? std::min(l, r) : (r > 0 ? 1 : 0);
            if (kind == SetOpKind::EXCEPT) n = all ? std::max<int64_t>(l - r, 0) : (r == 0 ? 1 : 0);
            if (n > 0) out[row] = n;
        }
    }
    std::vector<std::string> rows;
    for (const auto& [row, n] : out) rows.insert(rows.end(), static_cast<size_t>(n), row);
    std::sort(rows.begin(), rows.end());
    return rows;
}

// Lowers the kept cap while it lives; kKeptFloorBytes comes back after.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { parallel::SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// Picks the hash join's build side while it lives: 0 right, 1 left.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// One way to run a query. Squeezed means only the floors and a kept
// cap of 0, so every breaker's state must spill.
struct RunConfig {
    std::string name;
    QueryOptions options;
    bool squeezed{false};
};

// One thread, 18 threads, 18 spilling everything, and 18 squeezed.
std::vector<RunConfig> Configs() {
    QueryOptions one;
    one.threads = 1;
    QueryOptions many;
    many.threads = kThreads;
    QueryOptions spilled = many;
    spilled.spill_everything = true;
    QueryOptions squeezed = many;
    squeezed.memory_limit = kThreads * kWorkerMinimumBytes;
    return {{"one thread", one, false}, {"18 threads", many, false}, {"spilled", spilled, false}, {"squeezed", squeezed, true}};
}

const char* KindName(SetOpKind kind) {
    switch (kind) {
        case SetOpKind::UNION: return "UNION";
        case SetOpKind::INTERSECT: return "INTERSECT";
        case SetOpKind::EXCEPT: return "EXCEPT";
    }
    return "?";
}

// Every node of this type under root, depth first.
void FindAll(const PlanNode& root, PlanNodeType type, std::vector<const PlanNode*>& out) {
    if (root.type == type) out.push_back(&root);
    for (const auto& child : root.children) FindAll(*child, type, out);
}

// A run where pipelines feeding a shared sink before its last one spilled everything.
struct FeederRun {
    std::vector<std::string> rows;
    size_t feeders{0};       // pipelines feeding a shared sink of the asked type before its last
    uint64_t spilled{0};     // what the spill measure counted while those pipelines ran
    uint64_t written{0};     // bytes every pipeline spilled
};

// Two tables loaded once, and a worker pool for plans run by hand.
class ParallelSetOpTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::unique_ptr<parallel::WorkerPool> pool_;
    static std::string file_;
    static std::string temp_dir_;
    static std::vector<Row> left_;
    static std::vector<Row> right_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_set_op_" + std::to_string(::getpid()) + ".db")).string();
        temp_dir_ = file_ + "_spill";
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(temp_dir_);
        LoadOptions options;
        options.null_text = "\\N";

        const std::string left_path = file_ + "_l.tbl";
        WriteRows(left_path, kLeftRows, LeftAt, 2, false);
        db_->LoadTable("l",
                       Schema({Column("l_id", TypeId::INTEGER), Column("l_k", TypeId::INTEGER, true), Column("l_s", ColumnType::Varchar(48), true),
                               Column("l_m", ColumnType::Numeric(15, 2), true)}),
                       left_path, options);
        std::filesystem::remove(left_path);

        const std::string right_path = file_ + "_r.tbl";
        WriteRows(right_path, kRightRows, RightAt, 4, true);
        db_->LoadTable("rt",
                       Schema({Column("r_id", TypeId::INTEGER), Column("r_k", TypeId::INTEGER, true), Column("r_s", ColumnType::Varchar(48), true),
                               Column("r_m", ColumnType::Numeric(24, 4), true), Column("r_b", TypeId::BIGINT, true)}),
                       right_path, options);
        std::filesystem::remove(right_path);

        for (size_t r = 0; r < kLeftRows; ++r) left_.push_back(LeftAt(r));
        for (size_t r = 0; r < kRightRows; ++r) right_.push_back(RightAt(r));
        pool_ = std::make_unique<parallel::WorkerPool>(kThreads);
    }

    // Also runs when the setup threw part way.
    static void TearDownTestSuite() {
        pool_.reset();
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir_);
        left_.clear();
        right_.clear();
    }

    // Runs sql every way; each run's rows must equal want, in order when ordered.
    // With squeeze_spills, a squeezed run must spill: the query has a breaker.
    static void ExpectEverywhere(const std::string& sql, const std::vector<std::string>& want, bool ordered = false, bool squeeze_spills = true) {
        SCOPED_TRACE(sql);
        for (const RunConfig& config : Configs()) {
            SCOPED_TRACE(config.name);
            std::optional<KeptCapScope> cap;
            if (config.squeezed) cap.emplace(0);
            const QueryResult result = db_->ExecuteSQL(sql, config.options);
            if (config.squeezed && squeeze_spills) {
                EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "the squeezed run should spill";
            }
            const std::vector<std::string> got = TextRows(result.tuples, result.schema, ordered);
            EXPECT_EQ(got.size(), want.size());
            EXPECT_TRUE(got == want) << "rows differ from the ones computed here";
        }
    }

    // The database's plan for sql.
    static std::unique_ptr<PlanNode> PlanFor(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
    }

    // Runs root's pipelines one at a time at 18 threads. One feeding a
    // shared sink before its last spills everything; the others don't.
    // measure counts the feeders' spills (bytes written, unless given);
    // inspect sees the plan once it has run.
    static FeederRun RunWithSpillingFeeders(const PlanNode& root, PlanNodeType sink_type, bool ordered, std::function<uint64_t()> measure = nullptr,
                                            const std::function<void(const parallel::PhysicalPlan&)>& inspect = nullptr) {
        parallel::MemoryBudget budget(size_t{4} << 30, kThreads);
        parallel::SpillCounters counters;
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), kThreads, pool_.get()};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        if (!measure) measure = [&counters] { return counters.bytes_written.load(); };
        FeederRun out;
        std::vector<Tuple> tuples;
        {
            parallel::PhysicalPlan plan = parallel::CompilePlan(root, ctx);
            for (parallel::Pipeline& p : plan.pipelines) {
                const bool feeds = !p.finalizes_sink;
                if (feeds && p.sink_node != nullptr && p.sink_node->type == sink_type) ++out.feeders;
                ctx.spill_everything = feeds;
                const uint64_t before = measure();
                parallel::RunPipeline(p, ctx);
                if (feeds) out.spilled += measure() - before;
            }
            tuples = plan.result->TakeTuples();
            if (inspect) inspect(plan);
        }
        out.written = counters.bytes_written.load();
        parallel::RemoveMadeDirectories(counters);
        EXPECT_EQ(budget.HeldBytes(), 0u);
        out.rows = TextRows(tuples, root.output_schema, ordered);
        return out;
    }

    // Each side's (k, s) rows, counted as text.
    static Counts PairCounts(const std::vector<Row>& rows) {
        Counts counts;
        for (const Row& row : rows) ++counts[Cell(row.k) + "|" + Cell(row.s)];
        return counts;
    }

    // Each side's k, counted as text.
    static Counts KeyCounts(const std::vector<Row>& rows) {
        Counts counts;
        for (const Row& row : rows) ++counts[Cell(row.k)];
        return counts;
    }
};

std::unique_ptr<Database> ParallelSetOpTest::db_;
std::unique_ptr<parallel::WorkerPool> ParallelSetOpTest::pool_;
std::string ParallelSetOpTest::file_;
std::string ParallelSetOpTest::temp_dir_;
std::vector<Row> ParallelSetOpTest::left_;
std::vector<Row> ParallelSetOpTest::right_;

// Every kind, with and without ALL, over (k, s) pairs with NULLs and repeats.
TEST_F(ParallelSetOpTest, EachKindMatchesTheSetsComputedHere) {
    const Counts left = PairCounts(left_);
    const Counts right = PairCounts(right_);
    for (const SetOpKind kind : {SetOpKind::UNION, SetOpKind::INTERSECT, SetOpKind::EXCEPT}) {
        for (const bool all : {false, true}) {
            const std::string op = std::string(KindName(kind)) + (all ? " ALL" : "");
            const std::vector<std::string> want = SetOf(kind, all, left, right);
            ASSERT_FALSE(want.empty()) << op;
            // UNION ALL has no breaker, so nothing of it can spill.
            ExpectEverywhere("SELECT l_k, l_s FROM l " + op + " SELECT r_k, r_s FROM rt", want, false, kind != SetOpKind::UNION || !all);
        }
    }
}

// NULLs are one key: a NULL row thrice on the left, once on the
// right, leaves two under EXCEPT ALL. The tables' NULL keys count alike.
TEST_F(ParallelSetOpTest, NullRowsCountTogether) {
    for (const size_t r : {size_t{97}, size_t{194}, size_t{291}}) ASSERT_FALSE(left_[r].k);
    ASSERT_FALSE(right_[89].k);
    const std::string three = "SELECT l_k FROM l WHERE l_id IN (97, 194, 291)";
    const std::string one = "SELECT r_k FROM rt WHERE r_id = 89";
    const std::vector<std::string> nulls(4, "NULL");
    ExpectEverywhere(three + " EXCEPT ALL " + one, {"NULL", "NULL"});
    ExpectEverywhere(three + " INTERSECT ALL " + one, {"NULL"});
    ExpectEverywhere(three + " EXCEPT " + one, {});
    ExpectEverywhere(three + " UNION " + one, {"NULL"});
    ExpectEverywhere(three + " UNION ALL " + one, nulls, false, false);

    const auto nulls_in = [](const std::vector<Row>& rows) {
        return std::count_if(rows.begin(), rows.end(), [](const Row& row) { return !row.k; });
    };
    const int64_t left_nulls = nulls_in(left_);
    const int64_t right_nulls = nulls_in(right_);
    ASSERT_GT(left_nulls, right_nulls);
    const std::string sql = "SELECT count(*) FROM (SELECT l_k FROM l EXCEPT ALL SELECT r_k FROM rt) x WHERE l_k IS NULL";
    ExpectEverywhere(sql, {std::to_string(left_nulls - right_nulls)});
}

// The result sink fed by both branches; one branch's aggregate spills when squeezed.
TEST_F(ParallelSetOpTest, UnionAllFeedsTheResultSink) {
    const std::string sql = "SELECT l_k, count(*) FROM l GROUP BY l_k UNION ALL SELECT r_k, r_b FROM rt";
    std::vector<std::string> want;
    for (const auto& [k, n] : KeyCounts(left_)) want.push_back(k + "|" + std::to_string(n));
    for (const Row& row : right_) want.push_back(Cell(row.k) + "|" + Cell(row.b));
    std::sort(want.begin(), want.end());
    ExpectEverywhere(sql, want);

    // Two pipelines end in the result sink: the first doesn't finalize it.
    const auto plan = PlanFor(sql);
    ASSERT_EQ(plan->type, PlanNodeType::SET_OP);
    parallel::MemoryBudget budget(size_t{4} << 30, kThreads);
    parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), kThreads, pool_.get()};
    ctx.budget = &budget;
    const parallel::PhysicalPlan compiled = parallel::CompilePlan(*plan, ctx);
    const auto feeds_result = [&](const parallel::Pipeline& p) { return p.sink == compiled.result; };
    EXPECT_EQ(std::count_if(compiled.pipelines.begin(), compiled.pipelines.end(), feeds_result), 2);
    EXPECT_FALSE(std::find_if(compiled.pipelines.begin(), compiled.pipelines.end(), feeds_result)->finalizes_sink);
}

// A sort fed by both branches: ORDER BY over UNION ALL, the first branch's
// pipeline spilling everything, the second's nothing.
TEST_F(ParallelSetOpTest, UnionAllFeedsASort) {
    std::vector<std::pair<std::optional<int>, std::optional<std::string>>> pairs;
    for (const Row& row : left_) pairs.emplace_back(row.k, row.s);
    for (const Row& row : right_) pairs.emplace_back(row.k, row.s);
    // NULLs last, as ORDER BY sorts ascending.
    const auto before = [](const auto& a, const auto& b) {
        if (a.first != b.first) return b.first ? (a.first && *a.first < *b.first) : static_cast<bool>(a.first);
        return b.second ? (a.second && *a.second < *b.second) : static_cast<bool>(a.second);
    };
    std::sort(pairs.begin(), pairs.end(), before);
    std::vector<std::string> want;
    for (const auto& [k, s] : pairs) want.push_back(Cell(k) + "|" + Cell(s));

    const std::string sql = "SELECT l_k, l_s FROM l UNION ALL SELECT r_k, r_s FROM rt ORDER BY 1, 2";
    ExpectEverywhere(sql, want, true);
    const FeederRun run = RunWithSpillingFeeders(*PlanFor(sql), PlanNodeType::SORT, true);
    EXPECT_EQ(run.feeders, 1u);
    EXPECT_GT(run.spilled, 0u);
    EXPECT_TRUE(run.rows == want);
}

// An aggregate fed by both branches: GROUP BY and DISTINCT over UNION ALL.
TEST_F(ParallelSetOpTest, UnionAllFeedsAnAggregate) {
    Counts keys = KeyCounts(left_);
    for (const auto& [k, n] : KeyCounts(right_)) keys[k] += n;
    std::vector<std::string> grouped;
    std::vector<std::string> distinct;
    for (const auto& [k, n] : keys) {
        grouped.push_back(k + "|" + std::to_string(n));
        distinct.push_back(k);
    }
    std::sort(grouped.begin(), grouped.end());
    std::sort(distinct.begin(), distinct.end());

    const std::string inner = "(SELECT l_k AS k FROM l UNION ALL SELECT r_k FROM rt) x";
    const std::string group_sql = "SELECT k, count(*) FROM " + inner + " GROUP BY k";
    const std::string distinct_sql = "SELECT DISTINCT k FROM " + inner;
    ExpectEverywhere(group_sql, grouped);
    ExpectEverywhere(distinct_sql, distinct);
    for (const auto& [sql, want] : {std::make_pair(group_sql, grouped), std::make_pair(distinct_sql, distinct)}) {
        SCOPED_TRACE(sql);
        // A spilled table's partitions reach the file when the sink finalizes.
        const FeederRun run = RunWithSpillingFeeders(*PlanFor(sql), PlanNodeType::AGGREGATE, false, parallel::AggregateSpillsForTest);
        EXPECT_EQ(run.feeders, 1u);
        EXPECT_GT(run.spilled, 0u);
        EXPECT_GT(run.written, 0u);
        EXPECT_TRUE(run.rows == want);
    }
}

// A derived UNION ALL on a hash join's build side, both branches feeding the
// build; probing instead, its branches end in a buffer the join reads.
TEST_F(ParallelSetOpTest, UnionAllFeedsAJoinBuild) {
    const std::string sql =
        "SELECT l.l_id, x.k FROM l JOIN (SELECT r_k AS k FROM rt UNION ALL SELECT l_k FROM l WHERE l_id < 2000) x ON l.l_id = x.k";
    std::vector<std::string> want;
    const auto add = [&](const std::optional<int>& k) {
        if (k && *k >= 0 && static_cast<size_t>(*k) < kLeftRows) want.push_back(std::to_string(*k) + "|" + std::to_string(*k));
    };
    for (const Row& row : right_) add(row.k);
    for (size_t r = 0; r < 2000; ++r) add(left_[r].k);
    std::sort(want.begin(), want.end());

    const auto plan = PlanFor(sql);
    std::vector<const PlanNode*> joins;
    FindAll(*plan, PlanNodeType::HASH_JOIN, joins);
    ASSERT_EQ(joins.size(), 1u);
    std::vector<const PlanNode*> unions;
    FindAll(*joins[0]->children[0], PlanNodeType::SET_OP, unions);
    const int union_side = unions.empty() ? 0 : 1;  // the side the union's child is: 1 the left

    for (const int side : {union_side, 1 - union_side}) {
        SCOPED_TRACE(side == union_side ? "the union builds" : "the union probes");
        const BuildSideScope scope(side);
        ExpectEverywhere(sql, want);
    }
    // The first branch's rows mark every partition spilled; their blocks reach the file
    // when the build finalizes.
    const BuildSideScope builds(union_side);
    std::optional<parallel::HashJoinInfo> info;
    const FeederRun run = RunWithSpillingFeeders(*plan, PlanNodeType::HASH_JOIN, false, nullptr, [&](const parallel::PhysicalPlan& compiled) {
        for (const auto& op : compiled.operators) {
            if (auto found = parallel::InspectHashJoin(*op)) info = found;
        }
    });
    EXPECT_EQ(run.feeders, 1u);
    EXPECT_GT(run.written, 0u);
    ASSERT_TRUE(info.has_value());
    EXPECT_EQ(info->build_left, union_side == 1);
    EXPECT_GT(info->spilled_partitions, 0u);
    EXPECT_TRUE(run.rows == want);

    // A LEFT join keeps every union row, building either side.
    const std::string left_sql =
        "SELECT l.l_id, x.k FROM (SELECT r_k AS k FROM rt UNION ALL SELECT l_k FROM l WHERE l_id < 2000) x LEFT JOIN l ON l.l_id = x.k";
    std::vector<std::string> padded;
    const auto keep = [&](const std::optional<int>& k) {
        const bool found = k && *k >= 0 && static_cast<size_t>(*k) < kLeftRows;
        padded.push_back((found ? std::to_string(*k) : std::string("NULL")) + "|" + Cell(k));
    };
    for (const Row& row : right_) keep(row.k);
    for (size_t r = 0; r < 2000; ++r) keep(left_[r].k);
    std::sort(padded.begin(), padded.end());
    for (const int side : {0, 1}) {
        SCOPED_TRACE(side == 0 ? "the right child builds" : "the left child builds");
        const BuildSideScope scope(side);
        ExpectEverywhere(left_sql, padded);
    }
}

// A nested-loop join reads a UNION ALL on each side: its right side's branches
// feed the join's sink, its left side's end in a buffer the join streams.
TEST_F(ParallelSetOpTest, UnionAllOnBothSidesOfANestedLoopJoin) {
    std::vector<int> outer;
    for (size_t r = 0; r < 300; ++r) {
        if (right_[r].k) outer.push_back(*right_[r].k);
    }
    for (size_t r = 0; r < 200; ++r) {
        if (left_[r].k) outer.push_back(*left_[r].k);
    }
    std::vector<int> inner{7, 20000};
    for (size_t r = 0; r < 50; ++r) {
        if (right_[r].k) inner.push_back(*right_[r].k);
    }
    int64_t pairs = 0;
    for (const int x : outer) pairs += std::count_if(inner.begin(), inner.end(), [x](int y) { return x < y; });
    const std::string sql = "SELECT count(*) FROM (SELECT r_k AS k FROM rt WHERE r_id < 300 UNION ALL SELECT l_k FROM l WHERE l_id < 200) x "
                            "JOIN (SELECT r_k AS j FROM rt WHERE r_id < 50 UNION ALL SELECT 7 UNION ALL SELECT 20000) y ON x.k < y.j";
    const auto plan = PlanFor(sql);
    std::vector<const PlanNode*> loops;
    FindAll(*plan, PlanNodeType::NESTED_LOOP_JOIN, loops);
    ASSERT_EQ(loops.size(), 1u);
    for (const auto& side : loops[0]->children) {
        std::vector<const PlanNode*> unions;
        FindAll(*side, PlanNodeType::SET_OP, unions);
        EXPECT_FALSE(unions.empty());
    }
    ExpectEverywhere(sql, {std::to_string(pairs)});
}

// A WITH query computed once from a UNION ALL: both branches feed its buffer,
// which two readers read; the first branch's pipeline spills its blocks.
TEST_F(ParallelSetOpTest, UnionAllFeedsABuffer) {
    Counts keys;
    for (size_t r = 0; r < 3000; ++r) ++keys[Cell(left_[r].k)];
    for (size_t r = 0; r < 3000; ++r) ++keys[Cell(right_[r].k)];
    std::vector<std::string> want;
    for (const auto& [k, n] : keys) want.push_back(k + "|" + std::to_string(2 * n));
    std::sort(want.begin(), want.end());

    const std::string sql = "WITH c AS (SELECT l_k AS k FROM l WHERE l_id < 3000 UNION ALL SELECT r_k FROM rt WHERE r_id < 3000) "
                            "SELECT k, count(*) FROM (SELECT k FROM c UNION ALL SELECT k FROM c) z GROUP BY k";
    ExpectEverywhere(sql, want);
    const auto plan = PlanFor(sql);
    ASSERT_EQ(plan->type, PlanNodeType::MATERIALIZE);
    const FeederRun run = RunWithSpillingFeeders(*plan, PlanNodeType::MATERIALIZE, false, parallel::MaterializeBlocksSpilledForTest);
    EXPECT_EQ(run.feeders, 1u);
    EXPECT_GT(run.spilled, 0u);
    EXPECT_TRUE(run.rows == want);
}

// A branch's own LIMIT cuts only that branch; one over the whole cuts all.
TEST_F(ParallelSetOpTest, BranchLimitCutsOnlyItsBranch) {
    std::vector<std::string> right_keys;
    for (const Row& row : right_) right_keys.push_back(Cell(row.k));
    const auto count_from_right = [&](size_t limited) {
        return std::to_string(limited + kRightRows);
    };
    // Unordered, its LIMIT picks any 100 of l's rows; all of rt still comes.
    ExpectEverywhere("SELECT count(*) FROM ((SELECT l_k FROM l LIMIT 100) UNION ALL SELECT r_k FROM rt) x", {count_from_right(100)});
    ExpectEverywhere("SELECT count(*) FROM (SELECT r_k FROM rt UNION ALL (SELECT l_k FROM l LIMIT 100)) x", {count_from_right(100)});
    // Keys of 30000 and up are rt's alone.
    size_t high = 0;
    for (const Row& row : right_) high += row.k && *row.k >= 30000 ? 1 : 0;
    ExpectEverywhere("SELECT count(*) FROM ((SELECT l_k AS k FROM l LIMIT 100) UNION ALL SELECT r_k FROM rt) x WHERE k >= 30000", {std::to_string(high)});

    // Ordered, the branch keeps l's 100 smallest keys.
    std::vector<int> keys;
    for (const Row& row : left_) {
        if (row.k) keys.push_back(*row.k);
    }
    std::sort(keys.begin(), keys.end());
    std::vector<std::string> want = right_keys;
    for (size_t i = 0; i < 100; ++i) want.push_back(std::to_string(keys[i]));
    std::sort(want.begin(), want.end());
    ExpectEverywhere("(SELECT l_k FROM l ORDER BY l_k LIMIT 100) UNION ALL SELECT r_k FROM rt", want);

    // Over the whole, exactly the limit, the offset counted across both branches;
    // at the result its sink stops the second branch once the first fills it.
    ExpectEverywhere("SELECT count(*) FROM (SELECT l_k FROM l UNION ALL SELECT r_k FROM rt LIMIT 1000) x", {"1000"});
    ExpectEverywhere("SELECT count(*) FROM (SELECT l_k FROM l UNION ALL SELECT r_k FROM rt OFFSET " + std::to_string(kLeftRows - 10) + ") x",
                     {std::to_string(kRightRows + 10)});
    for (const RunConfig& config : Configs()) {
        SCOPED_TRACE(config.name);
        for (const auto& [sql, rows] : {std::make_pair(std::string("SELECT l_k FROM l UNION ALL SELECT r_k FROM rt LIMIT 1000"), size_t{1000}),
                                        std::make_pair("SELECT l_k FROM l UNION ALL SELECT r_k FROM rt LIMIT 500 OFFSET " + std::to_string(kLeftRows - 200),
                                                       size_t{500})}) {
            EXPECT_EQ(db_->ExecuteSQL(sql, config.options).tuples.size(), rows) << sql;
        }
    }
}

// A branch's unordered LIMIT under sinks that watch limits: the result,
// and a MATERIALIZED WITH's buffer. Every row of the other branch comes,
// in either order, and the limited branch stops reading early.
TEST_F(ParallelSetOpTest, BranchLimitUnderSinksThatWatchLimits) {
    size_t high = 0;  // keys of 30000 and up are rt's alone
    for (const Row& row : right_) high += row.k && *row.k >= 30000 ? 1 : 0;
    const std::string limited = "(SELECT l_k FROM l LIMIT 100)";
    const std::string rest = "SELECT r_k FROM rt";
    const std::string sqls[] = {
        limited + " UNION ALL " + rest,
        rest + " UNION ALL " + limited,
        "WITH c AS MATERIALIZED (" + limited + " UNION ALL " + rest + ") SELECT * FROM c",
        "WITH c AS MATERIALIZED (" + rest + " UNION ALL " + limited + ") SELECT * FROM c",
    };
    for (const std::string& sql : sqls) {
        SCOPED_TRACE(sql);
        for (const RunConfig& config : Configs()) {
            SCOPED_TRACE(config.name);
            std::optional<KeptCapScope> cap;
            if (config.squeezed) cap.emplace(0);
            QueryOptions options = config.options;
            options.analyze = true;
            const QueryResult result = db_->ExecuteSQL(sql, options);
            if (config.squeezed) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "the squeezed run should spill its buffer";
            EXPECT_EQ(result.tuples.size(), 100 + kRightRows);
            size_t from_right = 0;
            for (const Tuple& t : result.tuples) from_right += !t.IsNull(0) && t.GetValue(result.schema, 0).integer_ >= 30000 ? 1 : 0;
            EXPECT_EQ(from_right, high);

            // A scan counts each row group it starts; one thread starts one, then stops.
            const auto& ops = result.profile.operators;
            const auto scan = std::find_if(ops.begin(), ops.end(), [](const OperatorProfile& op) { return op.name == "SeqScan l"; });
            ASSERT_NE(scan, ops.end());
            if (config.options.threads == 1) EXPECT_EQ(scan->rows, 65536u) << "l's scan should stop after its first row group";
        }
    }
}

// Each column's branches meet in one type: integers widen to bigint, exact decimals
// to the larger scale, and a NULL literal takes the other side's type.
TEST_F(ParallelSetOpTest, TypesUnifyExactly) {
    // INTEGER with BIGINT, past 32 bits too.
    Counts left_keys = KeyCounts(left_);
    Counts big;
    for (const Row& row : right_) ++big[Cell(row.b)];
    ExpectEverywhere("SELECT l_k FROM l UNION SELECT r_b FROM rt", SetOf(SetOpKind::UNION, false, left_keys, big));
    ExpectEverywhere("SELECT l_k FROM l INTERSECT ALL SELECT r_b FROM rt", SetOf(SetOpKind::INTERSECT, true, left_keys, big));

    // NUMERIC(15,2) beside NUMERIC(24,4): equal at any scale, in ten-thousandths.
    std::map<int64_t, int64_t> left_money;
    std::map<int64_t, int64_t> right_money;
    for (const Row& row : left_) {
        if (row.m) ++left_money[*row.m * 100];
    }
    for (const Row& row : right_) {
        if (row.m) ++right_money[*row.m];
    }
    std::vector<int64_t> both;
    for (const auto& [v, n] : left_money) {
        if (right_money.count(v) != 0) both.push_back(v);
    }
    ASSERT_GT(both.size(), 100u);
    for (const RunConfig& config : Configs()) {
        SCOPED_TRACE(config.name);
        std::optional<KeptCapScope> cap;
        if (config.squeezed) cap.emplace(0);
        const QueryResult result = db_->ExecuteSQL("SELECT l_m FROM l INTERSECT SELECT r_m FROM rt", config.options);
        if (config.squeezed) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "the squeezed run should spill";
        ASSERT_EQ(result.schema.GetColumn(0).type, TypeId::DECIMAL);
        std::vector<double> got;
        size_t nulls = 0;  // both sides have NULLs, which are one row
        for (const Tuple& t : result.tuples) {
            if (t.IsNull(0)) {
                ++nulls;
            } else {
                got.push_back(t.GetValue(result.schema, 0).decimal_);
            }
        }
        std::sort(got.begin(), got.end());
        EXPECT_EQ(nulls, 1u);
        ASSERT_EQ(got.size(), both.size());
        for (size_t i = 0; i < both.size(); ++i) EXPECT_NEAR(got[i], static_cast<double>(both[i]) / 10000.0, 1e-9) << i;
    }

    // A NULL literal branch beside integers, then decimals; rt's row 0 has none.
    ExpectEverywhere("SELECT l_k FROM l WHERE l_id < 3 UNION ALL SELECT NULL", {"1", "2", "NULL", "NULL"}, false, false);
    for (const RunConfig& config : Configs()) {
        SCOPED_TRACE(config.name);
        std::optional<KeptCapScope> cap;
        if (config.squeezed) cap.emplace(0);
        const QueryResult decimals = db_->ExecuteSQL("SELECT NULL UNION SELECT r_m FROM rt WHERE r_id < 3", config.options);
        if (config.squeezed) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "the squeezed run should spill";
        ASSERT_EQ(decimals.schema.GetColumn(0).type, TypeId::DECIMAL);
        std::vector<double> values;
        size_t nulls = 0;
        for (const Tuple& t : decimals.tuples) {
            if (t.IsNull(0)) {
                ++nulls;
            } else {
                values.push_back(t.GetValue(decimals.schema, 0).decimal_);
            }
        }
        std::sort(values.begin(), values.end());
        EXPECT_EQ(nulls, 1u);
        ASSERT_EQ(values.size(), 2u);
        EXPECT_NEAR(values[0], 0.0075, 1e-12);
        EXPECT_NEAR(values[1], 0.015, 1e-12);
    }
}

// A small table of whole numbers in five columns, NULLs in all but n_id, a value past 32 bits
// in n_b and n_d, loaded the first time a test asks. Returns each column's values, counted.
const std::map<std::string, Counts>& LoadNumbers(Database& db, const std::string& path) {
    static std::map<std::string, Counts> columns;
    if (db.GetCatalog()->GetTable("nums") != nullptr) return columns;
    columns.clear();
    std::ofstream out(path, std::ios::binary);
    for (int64_t r = 0; r < 2500; ++r) {
        const auto value = [&](int64_t step, int64_t null_every) {
            return r % null_every == 0 ? std::string("\\N") : std::to_string(r * step % 80 - 40);
        };
        const std::vector<std::pair<std::string, std::string>> cells = {
            {"n_id", std::to_string(r % 60)}, {"n_i", value(3, 7)}, {"n_b", r % 11 == 0 ? "5000000000" : value(7, 9)}, {"n_d", r % 13 == 0 ? "5000000000" : value(9, 5)}, {"n_w", value(1, 6)}};
        for (const auto& [name, cell] : cells) {
            out << cell << '|';
            ++columns[name][cell == "\\N" ? "NULL" : cell];
        }
        out << '\n';
    }
    out.close();
    LoadOptions options;
    options.null_text = "\\N";
    db.LoadTable("nums",
                 Schema({Column("n_id", TypeId::INTEGER), Column("n_i", TypeId::INTEGER, true), Column("n_b", TypeId::BIGINT, true), Column("n_d", ColumnType::Numeric(16, 0), true),
                         Column("n_w", ColumnType::Numeric(30, 0), true)}),
                 path, options);
    std::filesystem::remove(path);
    return columns;
}

// Rows of whole numbers as a DECIMAL column prints them.
std::vector<std::string> AsDecimals(std::vector<std::string> rows) {
    for (std::string& row : rows) row += row == "NULL" ? "" : ".0";
    std::sort(rows.begin(), rows.end());
    return rows;
}

// count(x), count(*), sum(x), min(x) and max(x) over a set operation's rows of whole numbers.
std::string AggregatesOver(const std::vector<std::string>& rows) {
    int64_t sum = 0;
    std::vector<int64_t> values;
    for (const std::string& row : rows) {
        if (row != "NULL") values.push_back(std::stoll(row));
    }
    for (const int64_t v : values) sum += v;
    const std::string counts = std::to_string(values.size()) + "|" + std::to_string(rows.size()) + "|";
    if (values.empty()) return counts + "NULL|NULL|NULL";
    const auto [least, greatest] = std::minmax_element(values.begin(), values.end());
    return counts + std::to_string(sum) + ".0|" + std::to_string(*least) + ".0|" + std::to_string(*greatest) + ".0";
}

// An integer beside a NUMERIC with no decimals is handed up as a NUMERIC like the other
// branch's, in both orders, and everything above reads it as one.
TEST_F(ParallelSetOpTest, IntegersMeetNumericsOfScaleZero) {
    const std::map<std::string, Counts>& columns = LoadNumbers(*db_, file_ + "_n.tbl");
    for (const auto& [left, right] : std::vector<std::pair<std::string, std::string>>{{"n_i", "n_d"}, {"n_d", "n_i"}, {"n_d", "n_id"}, {"n_b", "n_d"}, {"n_d", "n_b"}, {"n_i", "n_w"}, {"n_w", "n_b"}}) {
        for (const SetOpKind kind : {SetOpKind::UNION, SetOpKind::INTERSECT, SetOpKind::EXCEPT}) {
            for (const bool all : {false, true}) {
                const std::string rows = "SELECT " + left + " AS x FROM nums " + KindName(kind) + (all ? " ALL" : "") + " SELECT " + right + " FROM nums";
                SCOPED_TRACE(rows);
                const std::vector<std::string> want = SetOf(kind, all, columns.at(left), columns.at(right));
                for (const RunConfig& config : Configs()) {
                    if (config.squeezed || config.name == "18 threads") continue;  // too small to squeeze, and spilled runs 18 too
                    SCOPED_TRACE(config.name);
                    const auto run = [&](const std::string& sql) {
                        const QueryResult result = db_->ExecuteSQL(sql, config.options);
                        return TextRows(result.tuples, result.schema);
                    };
                    EXPECT_EQ(run(rows), AsDecimals(want));
                    EXPECT_EQ(run("SELECT count(x), count(*), sum(x), min(x), max(x) FROM (" + rows + ") q"), std::vector<std::string>{AggregatesOver(want)});
                }
            }
        }
    }
    // A chain takes the wider form from any of its branches.
    Counts all = columns.at("n_i");
    for (const char* more : {"n_id", "n_d", "n_b"}) {
        for (const auto& [row, n] : columns.at(more)) all[row] += n;
    }
    ExpectEverywhere("SELECT n_i FROM nums UNION SELECT n_id FROM nums UNION SELECT n_d FROM nums UNION SELECT n_b FROM nums", AsDecimals(SetOf(SetOpKind::UNION, false, all, {})), false, false);
    ExpectEverywhere("SELECT count(*) FROM (SELECT n_i FROM nums UNION ALL SELECT n_id FROM nums UNION ALL SELECT n_d FROM nums) q", {"7500"}, false, false);
}

// INTERSECT's rows are on both sides and EXCEPT's on the left, so a NULL gets through only
// where every one of those sides may hold one. The plan, the layout and the rows agree.
TEST_F(ParallelSetOpTest, NullableOnlyWhereANullGetsThrough) {
    (void)LoadNumbers(*db_, file_ + "_n.tbl");
    for (const auto& [left, right] : std::vector<std::pair<std::string, std::string>>{{"n_id", "n_id"}, {"n_id", "n_i"}, {"n_i", "n_id"}, {"n_i", "n_b"}}) {
        for (const SetOpKind kind : {SetOpKind::UNION, SetOpKind::INTERSECT, SetOpKind::EXCEPT}) {
            for (const bool all : {false, true}) {
                const std::string rows = "SELECT " + left + " AS x FROM nums " + KindName(kind) + (all ? " ALL" : "") + " SELECT " + right + " FROM nums WHERE n_id < 20";
                SCOPED_TRACE(rows);
                const bool l = left != "n_id";
                const bool r = right != "n_id";
                const bool nullable = kind == SetOpKind::UNION ? l || r : kind == SetOpKind::INTERSECT ? l && r : l;
                EXPECT_EQ(PlanFor(rows)->output_schema.GetColumn(0).nullable, nullable);
                for (const RunConfig& config : Configs()) {
                    if (config.squeezed || config.name == "18 threads") continue;  // too small to squeeze, and spilled runs 18 too
                    SCOPED_TRACE(config.name);
                    const auto run = [&](const std::string& sql) {
                        const QueryResult result = db_->ExecuteSQL(sql, config.options);
                        return TextRows(result.tuples, result.schema);
                    };
                    const std::vector<std::string> got = run(rows);
                    if (!nullable) EXPECT_EQ(std::count(got.begin(), got.end(), "NULL"), 0);
                    // Each reader takes the no-NULL path when the column can't hold one.
                    const std::string from = " FROM (SELECT x + 1 AS a FROM (" + rows + ") q) z";
                    const std::string size = std::to_string(got.size());
                    const std::string values = std::to_string(got.size() - static_cast<size_t>(std::count(got.begin(), got.end(), "NULL")));
                    EXPECT_EQ(run("SELECT count(a), count(*)" + from), std::vector<std::string>{values + "|" + size});
                    EXPECT_EQ(run("SELECT count(a), count(total), count(low)" + std::string(" FROM (SELECT a, sum(a) AS total, min(a) AS low") + from + " GROUP BY a) g"),
                              run("SELECT count(a), count(a), count(a)" + std::string(" FROM (SELECT DISTINCT a") + from + ") g"));
                    EXPECT_EQ(run("SELECT count(a), sum(a)" + from).front().substr(0, values.size() + 1), values + "|");
                    EXPECT_EQ(run("SELECT count(c), count(s) FROM (SELECT count(a) OVER () AS c, sum(a) OVER (ORDER BY a) AS s" + from + ") w"), std::vector<std::string>{size + "|" + size});
                }
            }
        }
    }
}

// A 42804 names each side's type as Postgres 17 does: a table's own varchar
// or double column, read straight through, keeps that name; others go by type.
TEST_F(ParallelSetOpTest, MismatchTextNamesEachSidesType) {
    test::LoadColumnarRows(*db_, "fp", Schema({Column("fp_f", ColumnType::Double(), true)}), {{Value(1.5)}});
    const auto text = [](const std::string& sql) {
        try {
            (void)db_->ExplainJoinOrder(sql);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return std::string("no error");
    };
    const std::pair<const char*, const char*> cases[] = {
        // Derived, computed and VALUES columns are named by type.
        {"SELECT x FROM (SELECT l_m AS x FROM l) d UNION SELECT r_s FROM rt", "UNION types numeric and character varying"},
        {"SELECT x FROM (SELECT sum(l_m) AS x FROM l) d UNION SELECT r_s FROM rt", "UNION types numeric and character varying"},
        {"SELECT x FROM (SELECT l_s AS x FROM l) d UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT x FROM (SELECT l_m * 2 AS x FROM l) d UNION SELECT r_s FROM rt", "UNION types numeric and character varying"},
        {"SELECT x FROM (VALUES (1.5)) v(x) UNION SELECT r_s FROM rt", "UNION types numeric and character varying"},
        {"WITH c AS MATERIALIZED (SELECT l_m AS x FROM l) SELECT x FROM c UNION SELECT r_s FROM rt", "UNION types numeric and character varying"},
        {"SELECT r_s FROM rt UNION SELECT x FROM (SELECT l_m AS x FROM l) d", "UNION types character varying and numeric"},
        {"SELECT 1 UNION SELECT x FROM (SELECT l_s AS x FROM l) d", "UNION types integer and character varying"},
        {"SELECT x FROM (SELECT l_m AS x FROM l) d EXCEPT SELECT r_s FROM rt", "EXCEPT types numeric and character varying"},
        // A table's own columns keep their names, read straight through.
        {"SELECT fp_f FROM fp UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT l_s FROM l INTERSECT SELECT 1", "INTERSECT types character varying and integer"},
        {"SELECT x FROM (SELECT fp_f AS x FROM fp ORDER BY 1 LIMIT 1) d UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT l_s FROM l WHERE false UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT x FROM (SELECT l_s AS x FROM l) d WHERE false UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT x FROM (SELECT l_m AS x FROM l) d WHERE false UNION SELECT r_s FROM rt", "UNION types numeric and character varying"},
        {"WITH c AS MATERIALIZED (SELECT fp_f FROM fp) SELECT fp_f FROM c UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"WITH c AS MATERIALIZED (SELECT l_s FROM l) SELECT l_s FROM c UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT rt.r_s FROM l LEFT JOIN rt ON l.l_k = rt.r_k UNION SELECT 1", "UNION types character varying and integer"},
        {"WITH c AS (SELECT l_s FROM l) SELECT l_s FROM c UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT x FROM (SELECT l_s AS x FROM l GROUP BY l_s) d UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT l_s, count(DISTINCT l_k) FROM l GROUP BY l_s UNION SELECT 1, 2", "UNION types character varying and integer"},
        {"(SELECT l_s FROM l ORDER BY l_k LIMIT 1) UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT l_s FROM l ORDER BY l_s LIMIT 1) UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT DISTINCT l_s FROM l UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT DISTINCT ON (l_k) l_s, l_k FROM l ORDER BY l_k) UNION SELECT 1, 2", "UNION types character varying and integer"},
        // SUM, AVG, MIN and MAX of a double give a double; others go by type.
        {"SELECT min(fp_f) FROM fp UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT sum(fp_f) FROM fp UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT avg(fp_f) FROM fp UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT x FROM (SELECT max(fp_f) AS x FROM fp) d UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT x FROM (SELECT min(fp_f) AS x FROM fp GROUP BY fp_f) d UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT sum(DISTINCT fp_f) FROM fp UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT count(fp_f) FROM fp UNION SELECT r_s FROM rt", "UNION types bigint and character varying"},
        {"SELECT max(l_s) FROM l UNION SELECT 1", "UNION types text and integer"},
        // An inner set operation's column is double precision when a branch is,
        // text when a branch is text or all are untyped literals, else varchar.
        {"SELECT x FROM (SELECT fp_f AS x FROM fp UNION SELECT fp_f FROM fp) d UNION SELECT r_s FROM rt", "UNION types double precision and character varying"},
        {"SELECT x FROM (SELECT l_s AS x FROM l UNION SELECT r_s FROM rt) d UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT l_s FROM l UNION SELECT 'a') UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT 'a' UNION SELECT l_s FROM l) UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT NULL UNION SELECT l_s FROM l) UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT l_s FROM l UNION SELECT NULL) UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT x FROM (SELECT l_s AS x FROM l UNION ALL SELECT 'b') d UNION SELECT 1", "UNION types character varying and integer"},
        {"SELECT x FROM (SELECT 'a' AS x UNION SELECT l_s FROM l) d UNION SELECT 1", "UNION types character varying and integer"},
        {"(SELECT 'a' UNION SELECT 'b') UNION SELECT 1", "UNION types text and integer"},
        {"(SELECT 'a' UNION ALL SELECT 'b' UNION ALL SELECT l_s FROM l) UNION SELECT 1", "UNION types text and integer"},
    };
    for (const auto& [sql, types] : cases) EXPECT_EQ(text(sql), "42804 " + std::string(types) + " cannot be matched") << sql;
}

// Longer chains: three UNION ALL branches, a UNION over a UNION ALL,
// and EXCEPT ALL and INTERSECT ALL of a bracketed UNION ALL.
TEST_F(ParallelSetOpTest, ChainsNest) {
    const Counts left = KeyCounts(left_);
    const Counts right = KeyCounts(right_);
    Counts twice_right = right;
    for (auto& [k, n] : twice_right) n *= 2;
    Counts all3 = left;
    for (const auto& [k, n] : twice_right) all3[k] += n;
    ExpectEverywhere("SELECT l_k FROM l UNION ALL SELECT r_k FROM rt UNION ALL SELECT r_k FROM rt", SetOf(SetOpKind::UNION, true, all3, {}), false, false);
    // A branch that is a UNION ALL under a projection: both its pipelines feed.
    ExpectEverywhere("SELECT * FROM (SELECT l_k FROM l UNION ALL SELECT r_k FROM rt) x UNION ALL SELECT r_k FROM rt", SetOf(SetOpKind::UNION, true, all3, {}),
                     false, false);
    ExpectEverywhere("SELECT l_k FROM l UNION ALL SELECT r_k FROM rt UNION SELECT r_k FROM rt", SetOf(SetOpKind::UNION, false, left, right));
    ExpectEverywhere("SELECT l_k FROM l EXCEPT ALL (SELECT r_k FROM rt UNION ALL SELECT r_k FROM rt)", SetOf(SetOpKind::EXCEPT, true, left, twice_right));
    ExpectEverywhere("SELECT l_k FROM l INTERSECT ALL (SELECT r_k FROM rt UNION ALL SELECT r_k FROM rt)", SetOf(SetOpKind::INTERSECT, true, left, twice_right));
}

// The plan: a SetOp node over its branches, columns of its own, an
// empty report, estimates of the sum, the smaller side or the left,
// and analyze's names.
TEST_F(ParallelSetOpTest, PlanReportAndEstimates) {
    const auto plan = PlanFor("SELECT l_k AS key, l_s FROM l INTERSECT ALL SELECT r_k, r_s FROM rt");
    ASSERT_EQ(plan->type, PlanNodeType::SET_OP);
    const auto& node = static_cast<const SetOpPlanNode&>(*plan);
    EXPECT_EQ(node.kind, SetOpKind::INTERSECT);
    EXPECT_TRUE(node.all);
    ASSERT_EQ(node.children.size(), 2u);
    EXPECT_EQ(node.output_schema.GetColumn(0).name, "key");
    EXPECT_EQ(node.output_schema.GetColumn(1).name, "l_s");
    for (uint32_t c = 0; c < 2; ++c) {
        const uint32_t id = node.output_schema.GetColumn(c).id;
        EXPECT_NE(id, 0u);
        for (const auto& child : node.children) {
            for (const Column& column : child->output_schema.GetColumns()) EXPECT_NE(column.id, id) << "column " << c;
        }
    }
    EXPECT_NE(test::DumpPlan(*plan).find("SetOp INTERSECT ALL\n"), std::string::npos) << test::DumpPlan(*plan);

    const JoinOrderInfo report = db_->ExplainJoinOrder("SELECT l_k FROM l UNION SELECT r_k FROM rt ORDER BY 1 LIMIT 3");
    EXPECT_EQ(report.source, JoinOrderSource::SINGLE_TABLE);
    EXPECT_TRUE(report.tables.empty());

    // A slot's estimate is its set operation's.
    const auto estimate = [](const std::string& op) {
        const JoinOrderInfo info = db_->ExplainJoinOrder("SELECT 1 FROM l JOIN (SELECT l_k AS k FROM l " + op + " SELECT r_k FROM rt) x ON l.l_id = x.k");
        return info.est_scan_rows.at(1);
    };
    EXPECT_DOUBLE_EQ(estimate("UNION ALL"), static_cast<double>(kLeftRows + kRightRows));
    EXPECT_DOUBLE_EQ(estimate("UNION"), static_cast<double>(kLeftRows + kRightRows));
    EXPECT_DOUBLE_EQ(estimate("INTERSECT"), static_cast<double>(kRightRows));
    EXPECT_DOUBLE_EQ(estimate("EXCEPT ALL"), static_cast<double>(kLeftRows));

    QueryOptions analyze;
    analyze.threads = kThreads;
    analyze.analyze = true;
    const QueryResult result = db_->ExecuteSQL("SELECT l_k FROM l EXCEPT ALL SELECT r_k FROM rt", analyze);
    ASSERT_FALSE(result.profile.operators.empty());
    EXPECT_EQ(result.profile.operators[0].name, "SetOp EXCEPT ALL");
    EXPECT_EQ(result.profile.operators[0].rows, result.tuples.size());
}

// Parse(), the frozen reference's entry, still refuses set operations; the database plans them.
TEST_F(ParallelSetOpTest, ParseStillRefusesSetOperations) {
    const auto state = [](const std::function<void()>& run) {
        try {
            run();
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return std::string("no error");
    };
    EXPECT_EQ(state([] { (void)Parser("SELECT l_k FROM l UNION SELECT r_k FROM rt").Parse(); }), "0A000 UNION isn't supported yet");
    EXPECT_EQ(state([] { (void)db_->ExplainJoinOrder("SELECT l_k FROM l EXCEPT SELECT r_k FROM rt"); }), "no error");
}

}  // namespace
}  // namespace shilmandb
