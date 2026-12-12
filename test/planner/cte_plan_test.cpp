#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/materialize.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "sql/sql_test_file.hpp"

// WITH queries: planned in place when used once, computed once into a buffer
// when used twice or MATERIALIZED, never planned when unused.
namespace shilmandb {
namespace {

using parallel::kWorkerMinimumBytes;

constexpr size_t kRows = 2 * 65536 + 5000;  // three row groups
constexpr unsigned kThreads = 18;

// m_c's few values, so its chunks are dictionary coded.
const char* const kModes[] = {"AIR", "FOB", "MAIL", "RAIL", "REG AIR", "SHIP", "TRUCK"};

// Row r of m as a .tbl line, \N for NULL.
// Keys repeat so joins fan out; some cells are NULL.
std::string LineAt(size_t r) {
    char s[64];
    std::snprintf(s, sizeof(s), "value-%06zu-padded-out-to-a-wider-string", (r * 13) % 70000);
    const long long cents = static_cast<long long>((r * 19) % 2500000) * 7 - 5000000;
    char n[64];
    std::snprintf(n, sizeof(n), "%s%lld.%02lld", cents < 0 ? "-" : "", (cents < 0 ? -cents : cents) / 100, (cents < 0 ? -cents : cents) % 100);
    std::string line = std::to_string(r) + "|";
    line += (r % 101 != 0 ? std::to_string((r * 7) % 5000) : "\\N") + "|";
    line += (r % 89 != 0 ? std::string(s) : "\\N") + "|";
    line += (r % 83 != 0 ? std::string(n) : "\\N") + "|";
    line += (r % 61 != 0 ? std::string(kModes[(r * 3) % 7]) : "\\N") + "|";
    return line;
}

// What fn throws: its SQLSTATE, a space, then its text; or "no error".
std::string StateOf(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

// Every row as text, cells split by '|', NULL as NULL, sorted.
std::vector<std::string> TextRows(const std::vector<Tuple>& tuples, const Schema& schema) {
    std::vector<std::string> rows;
    rows.reserve(tuples.size());
    for (const Tuple& t : tuples) {
        std::string row;
        for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) {
            row += (c > 0 ? "|" : "") + (t.IsNull(c) ? std::string("NULL") : t.GetValue(schema, c).ToString());
        }
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// A result's rows as text, sorted.
std::vector<std::string> TextRows(const QueryResult& result) { return TextRows(result.tuples, result.schema); }

// Every node of this type under root, depth first.
std::vector<const PlanNode*> FindAll(const PlanNode& root, PlanNodeType type) {
    std::vector<const PlanNode*> out;
    const std::function<void(const PlanNode&)> walk = [&](const PlanNode& node) {
        if (node.type == type) out.push_back(&node);
        for (const auto& child : node.children) walk(*child);
    };
    walk(root);
    return out;
}

// The table scans of `table` under root.
size_t ScansOf(const PlanNode& root, const std::string& table) {
    const auto scans = FindAll(root, PlanNodeType::SEQ_SCAN);
    return static_cast<size_t>(std::count_if(scans.begin(), scans.end(), [&](const PlanNode* s) { return static_cast<const SeqScanPlanNode*>(s)->table_name == table; }));
}

// Every column id the nodes that make columns give out, every level included.
void MadeIds(const PlanNode& node, std::vector<uint32_t>& ids) {
    const bool makes = node.type == PlanNodeType::SEQ_SCAN || node.type == PlanNodeType::INDEX_SCAN || node.type == PlanNodeType::PROJECTION ||
                       node.type == PlanNodeType::AGGREGATE || node.type == PlanNodeType::VALUES || node.type == PlanNodeType::CTE_SCAN;
    if (makes) {
        for (const Column& c : node.output_schema.GetColumns()) ids.push_back(c.id);
    }
    for (const auto& child : node.children) MadeIds(*child, ids);
}

// Lowers the kept cap while it lives; kKeptFloorBytes comes back after.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { parallel::SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// Picks the hash join's build side while it lives: 0 the right, 1 the left.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// One way to run a query: threads, the memory limit, spilling everything, and
// squeezed: only the floors and a kept cap of 0, so a buffer must spill.
struct RunConfig {
    std::string name;
    unsigned threads{1};
    std::optional<size_t> limit;
    bool spill_everything{false};
    bool squeezed{false};
};

// One thread, 18 threads, 18 spilling everything, and 18 with only their floors.
std::vector<RunConfig> Configs() {
    return {{"one thread", 1, std::nullopt, false, false},
            {"18 threads", kThreads, std::nullopt, false, false},
            {"spilled", kThreads, std::nullopt, true, false},
            {"squeezed", kThreads, kThreads * kWorkerMinimumBytes, false, true}};
}

// The same config as QueryOptions for ExecuteSQL.
QueryOptions OptionsFor(const RunConfig& config) {
    QueryOptions options;
    options.threads = config.threads;
    options.memory_limit = config.limit;
    options.spill_everything = config.spill_everything;
    return options;
}

}  // namespace

// m (three row groups, NULLs, strings, decimals, a dictionary-coded column),
// small(k 0..59, name) and never, a table created but never loaded.
class ParallelCtePlanTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::unique_ptr<parallel::WorkerPool> pool_;
    static std::string file_;
    static std::string temp_dir_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_cte_plan_" + std::to_string(::getpid()) + ".db")).string();
        temp_dir_ = file_ + "_spill";
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(temp_dir_);

        const std::string path = file_ + "_m.tbl";
        {
            std::ofstream out(path, std::ios::binary);
            for (size_t r = 0; r < kRows; ++r) out << LineAt(r) << '\n';
        }
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable("m",
                       Schema({Column("m_id", TypeId::INTEGER), Column("m_k", TypeId::INTEGER, true), Column("m_s", ColumnType::Varchar(48), true),
                               Column("m_n", ColumnType::Numeric(24, 2), true), Column("m_c", ColumnType::Varchar(8), true)}),
                       path, options);
        std::filesystem::remove(path);

        std::vector<std::vector<Value>> small;
        for (int32_t k = 0; k < 60; ++k) small.push_back({Value(k), Value("n" + std::to_string(k))});
        test::LoadColumnarRows(*db_, "small", Schema({Column("k", TypeId::INTEGER), Column("name", ColumnType::Varchar(8))}), small);
        (void)db_->GetCatalog()->CreateTable("never", Schema({Column("a", TypeId::INTEGER)}));
        pool_ = std::make_unique<parallel::WorkerPool>(kThreads);
    }

    // Also runs when the setup threw part way.
    static void TearDownTestSuite() {
        pool_.reset();
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir_);
    }

    // The database's plan for sql, with its join report and slot nodes.
    struct Planned {
        std::unique_ptr<PlanNode> plan;
        JoinOrderInfo info;
        std::vector<const PlanNode*> scans;
    };

    static Planned PlanFor(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        Planned out;
        out.plan = planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        out.info = planner.GetJoinOrderInfo();
        out.scans = planner.GetScanNodes();
        return out;
    }

    // The text form of sql's plan.
    static std::string Dump(const std::string& sql) { return test::DumpPlan(*PlanFor(sql).plan); }

    // sql's rows, sorted, on these threads, spilling everything if asked.
    static std::vector<std::string> Run(const std::string& sql, unsigned threads = 1, bool spill = false) {
        QueryOptions options;
        options.threads = threads;
        options.spill_everything = spill;
        return TextRows(db_->ExecuteSQL(sql, options));
    }

    // The database's plan for sql, run as ExecuteSQL runs it, under its own budget.
    // The plan is gone before this returns, so the budget must hold nothing.
    static std::vector<std::string> RunPlanned(const std::string& sql, const RunConfig& config) {
        std::optional<KeptCapScope> cap;
        if (config.squeezed) cap.emplace(0);
        const auto plan = PlanFor(sql).plan;
        parallel::MemoryBudget budget(config.limit.value_or(size_t{4} << 30), config.threads);
        parallel::SpillCounters counters;
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), config.threads, config.threads > 1 ? pool_.get() : nullptr};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        ctx.spill_everything = config.spill_everything;
        const std::vector<Tuple> tuples = parallel::RunParallelQuery(*plan, ctx);
        EXPECT_EQ(budget.HeldBytes(), 0u) << config.name;
        return TextRows(tuples, plan->output_schema);
    }
};

std::unique_ptr<Database> ParallelCtePlanTest::db_;
std::unique_ptr<parallel::WorkerPool> ParallelCtePlanTest::pool_;
std::string ParallelCtePlanTest::file_;
std::string ParallelCtePlanTest::temp_dir_;

// Used once, a WITH query is planned in place exactly as the same derived table.
TEST_F(ParallelCtePlanTest, UsedOnceIsInlined) {
    const std::pair<std::string, std::string> pairs[] = {
        {"WITH c AS (SELECT m_id, m_k, m_c FROM m WHERE m_k >= 4000) SELECT m_c, count(*) FROM c GROUP BY m_c",
         "SELECT m_c, count(*) FROM (SELECT m_id, m_k, m_c FROM m WHERE m_k >= 4000) c GROUP BY m_c"},
        {"WITH c AS (SELECT k, name FROM small WHERE k < 10) SELECT count(*), max(c.name) FROM m JOIN c ON m.m_k = c.k",
         "SELECT count(*), max(c.name) FROM m JOIN (SELECT k, name FROM small WHERE k < 10) c ON m.m_k = c.k"},
        {"WITH c (p, q) AS (SELECT k, name FROM small) SELECT z.q FROM c AS z WHERE z.p < 3",
         "SELECT z.q FROM (SELECT k, name FROM small) AS z (p, q) WHERE z.p < 3"},
    };
    for (const auto& [with, derived] : pairs) {
        const Planned p = PlanFor(with);
        EXPECT_TRUE(FindAll(*p.plan, PlanNodeType::MATERIALIZE).empty()) << with;
        EXPECT_TRUE(FindAll(*p.plan, PlanNodeType::CTE_SCAN).empty()) << with;
        EXPECT_EQ(test::DumpPlan(*p.plan), Dump(derived)) << with;
        const auto want = Run(derived);
        ASSERT_FALSE(want.empty()) << derived;
        EXPECT_EQ(Run(with), want) << with;
        EXPECT_EQ(Run(with, kThreads), want) << with;
    }
    EXPECT_EQ(PlanFor(pairs[1].first).info.tables, (std::vector<std::string>{"m", "c"}));
    EXPECT_EQ(PlanFor(pairs[2].first).info.tables, (std::vector<std::string>{"z"}));
}

// Used twice: one Materialize computes the definition, read by two CteScans
// with their own column ids; the answers equal the query planned at each reference.
TEST_F(ParallelCtePlanTest, UsedTwiceIsComputedOnce) {
    const std::string body = " (SELECT m_id, m_k, m_s FROM m WHERE m_k >= 4000) SELECT x.m_k, count(*), max(y.m_s) FROM c x JOIN c y ON x.m_id = y.m_id GROUP BY x.m_k";
    const std::string sql = "WITH c AS" + body;
    const Planned p = PlanFor(sql);
    ASSERT_EQ(p.plan->type, PlanNodeType::MATERIALIZE);
    EXPECT_EQ(static_cast<const MaterializePlanNode&>(*p.plan).name, "c");
    EXPECT_EQ(FindAll(*p.plan, PlanNodeType::MATERIALIZE).size(), 1u);
    const auto readers = FindAll(*p.plan, PlanNodeType::CTE_SCAN);
    ASSERT_EQ(readers.size(), 2u);
    EXPECT_EQ(ScansOf(*p.plan, "m"), 1u);
    EXPECT_EQ(ScansOf(*p.plan->children[0], "m"), 1u);
    EXPECT_TRUE(FindAll(*p.plan->children[0], PlanNodeType::CTE_SCAN).empty());

    // Each reader has the definition's columns, in order, under ids of its own.
    const Schema& definition = p.plan->children[0]->output_schema;
    for (const PlanNode* reader : readers) {
        EXPECT_EQ(static_cast<const CteScanPlanNode*>(reader)->name, "c");
        ASSERT_EQ(reader->output_schema.GetColumnCount(), definition.GetColumnCount());
        for (uint32_t c = 0; c < definition.GetColumnCount(); ++c) {
            EXPECT_EQ(reader->output_schema.GetColumn(c).name, definition.GetColumn(c).name);
            EXPECT_EQ(reader->output_schema.GetColumn(c).type, definition.GetColumn(c).type);
            EXPECT_NE(reader->output_schema.GetColumn(c).id, definition.GetColumn(c).id);
        }
    }
    std::vector<uint32_t> ids;
    MadeIds(*p.plan, ids);
    EXPECT_EQ(std::count(ids.begin(), ids.end(), 0u), 0);
    EXPECT_EQ(std::set<uint32_t>(ids.begin(), ids.end()).size(), ids.size());

    // Both readers are the join's children; the report names them by their aliases.
    const auto joins = FindAll(*p.plan, PlanNodeType::HASH_JOIN);
    ASSERT_EQ(joins.size(), 1u);
    for (const auto& child : joins[0]->children) EXPECT_EQ(child->type, PlanNodeType::CTE_SCAN);
    EXPECT_EQ(p.info.tables, (std::vector<std::string>{"x", "y"}));
    EXPECT_EQ(p.info.source, JoinOrderSource::CLASSICAL);
    ASSERT_EQ(p.info.est_scan_rows.size(), 2u);
    EXPECT_EQ(p.info.est_scan_rows[0], p.info.est_scan_rows[1]);
    EXPECT_GT(p.info.est_scan_rows[0], 0.0);

    const auto want = Run("WITH c AS NOT MATERIALIZED" + body);
    ASSERT_FALSE(want.empty());
    for (const RunConfig& config : {Configs()[0], Configs()[1], Configs()[2]}) {
        const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
        EXPECT_EQ(Run(sql, config.threads, config.spill_everything), want) << config.name;
        EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, 1u) << config.name;
    }

    // Postgres counts every reference: in a derived table, in a later WITH query,
    // and in a WITH query nobody reads.
    for (const std::string twice : {"WITH c AS (SELECT m_id FROM m) SELECT count(*) FROM (SELECT m_id FROM c WHERE m_id < 5) x JOIN c ON x.m_id = c.m_id",
                                    "WITH c AS (SELECT m_id FROM m), d AS (SELECT m_id FROM c) SELECT count(*) FROM d x JOIN c y ON x.m_id = y.m_id"}) {
        const Planned q = PlanFor(twice);
        EXPECT_EQ(FindAll(*q.plan, PlanNodeType::MATERIALIZE).size(), 1u) << twice;
        EXPECT_EQ(FindAll(*q.plan, PlanNodeType::CTE_SCAN).size(), 2u) << twice;
        EXPECT_EQ(ScansOf(*q.plan, "m"), 1u) << twice;
    }
    EXPECT_EQ(Run("WITH c AS (SELECT m_id FROM m) SELECT count(*) FROM (SELECT m_id FROM c WHERE m_id < 5) x JOIN c ON x.m_id = c.m_id", kThreads),
              (std::vector<std::string>{"5"}));
    const std::string unused_reader = "WITH a AS (SELECT m_id FROM m), c AS (SELECT m_id FROM a) SELECT count(*) FROM a";
    const Planned counted = PlanFor(unused_reader);
    EXPECT_EQ(FindAll(*counted.plan, PlanNodeType::MATERIALIZE).size(), 1u);
    EXPECT_EQ(FindAll(*counted.plan, PlanNodeType::CTE_SCAN).size(), 1u);
    EXPECT_EQ(Run(unused_reader, kThreads), (std::vector<std::string>{std::to_string(kRows)}));
}

// MATERIALIZED computes a query used once into the buffer anyway.
TEST_F(ParallelCtePlanTest, MaterializedKeywordForcesIt) {
    const std::string sql = "WITH c AS MATERIALIZED (SELECT m_id, m_k FROM m WHERE m_k >= 4000) SELECT count(*), sum(m_k) FROM c";
    const Planned p = PlanFor(sql);
    ASSERT_EQ(p.plan->type, PlanNodeType::MATERIALIZE);
    EXPECT_EQ(FindAll(*p.plan, PlanNodeType::CTE_SCAN).size(), 1u);
    EXPECT_EQ(p.info.tables, (std::vector<std::string>{"c"}));
    EXPECT_EQ(p.info.source, JoinOrderSource::SINGLE_TABLE);

    const auto want = Run("SELECT count(*), sum(m_k) FROM (SELECT m_id, m_k FROM m WHERE m_k >= 4000) c");
    for (const RunConfig& config : Configs()) {
        std::optional<KeptCapScope> cap;
        if (config.squeezed) cap.emplace(0);
        const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
        const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
        EXPECT_EQ(TextRows(db_->ExecuteSQL(sql, OptionsFor(config))), want) << config.name;
        EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, 1u) << config.name;
        if (config.squeezed) EXPECT_GT(parallel::MaterializeBlocksSpilledForTest() - spilled, 0u);
    }

    // analyze names the buffer and its reader; the slot's scan_rows are what it hands up.
    QueryOptions options;
    options.threads = 1;
    options.analyze = true;
    const auto result = db_->ExecuteSQL(sql, options);
    std::vector<std::string> names;
    for (const OperatorProfile& op : result.profile.operators) names.push_back(op.name);
    EXPECT_NE(std::find(names.begin(), names.end(), "Materialize c"), names.end());
    EXPECT_NE(std::find(names.begin(), names.end(), "CteScan c"), names.end());
    const auto count = Run("SELECT count(*) FROM m WHERE m_k >= 4000");
    ASSERT_EQ(result.profile.scan_rows.size(), 1u);
    EXPECT_EQ(std::to_string(result.profile.scan_rows[0]), count.at(0));
}

// NOT MATERIALIZED plans the query at each reference, as two derived tables.
TEST_F(ParallelCtePlanTest, NotMaterializedInlinesEach) {
    const std::string definition = "(SELECT m_id, m_k, m_n FROM m WHERE m_k IS NULL OR m_k >= 4500)";
    const std::string reader = " SELECT x.m_k, count(*), sum(y.m_n) FROM c x JOIN c y ON x.m_id = y.m_id GROUP BY x.m_k";
    const std::string sql = "WITH c AS NOT MATERIALIZED " + definition + reader;
    const Planned p = PlanFor(sql);
    EXPECT_TRUE(FindAll(*p.plan, PlanNodeType::MATERIALIZE).empty());
    EXPECT_TRUE(FindAll(*p.plan, PlanNodeType::CTE_SCAN).empty());
    EXPECT_EQ(ScansOf(*p.plan, "m"), 2u);
    EXPECT_EQ(test::DumpPlan(*p.plan), Dump("SELECT x.m_k, count(*), sum(y.m_n) FROM " + definition + " x JOIN " + definition + " y ON x.m_id = y.m_id GROUP BY x.m_k"));
    EXPECT_EQ(p.info.tables, (std::vector<std::string>{"x", "y"}));

    std::vector<uint32_t> ids;
    MadeIds(*p.plan, ids);
    EXPECT_EQ(std::set<uint32_t>(ids.begin(), ids.end()).size(), ids.size());

    const auto want = Run("WITH c AS " + definition + reader);
    ASSERT_FALSE(want.empty());
    EXPECT_EQ(Run(sql), want);
    EXPECT_EQ(Run(sql, kThreads), want);
    EXPECT_EQ(Run(sql, kThreads, true), want);
}

// An unused query is resolved, so its name errors raise, but never planned or run.
TEST_F(ParallelCtePlanTest, UnusedIsNeverPlanned) {
    const std::string plain = "SELECT count(*) FROM small";
    for (const std::string with : {"WITH c AS (SELECT * FROM m), d AS MATERIALIZED (SELECT m_k FROM m) ",
                                   "WITH a AS MATERIALIZED (SELECT m_id FROM m), c AS (SELECT m_id FROM a) ",
                                   "WITH c AS (SELECT * FROM never) ",
                                   "WITH c AS (SELECT 1 / 0 AS z), d AS (SELECT m_id FROM m LIMIT -1), e AS (SELECT 1 FROM m WHERE 1 / 0 = 1) "}) {
        const Planned p = PlanFor(with + plain);
        EXPECT_EQ(test::DumpPlan(*p.plan), Dump(plain)) << with;
        EXPECT_EQ(ScansOf(*p.plan, "m"), 0u) << with;
        EXPECT_EQ(p.info.tables, (std::vector<std::string>{"small"})) << with;
        EXPECT_EQ(Run(with + plain), (std::vector<std::string>{"60"})) << with;
        EXPECT_EQ(Run(with + plain, kThreads), (std::vector<std::string>{"60"})) << with;
    }
    EXPECT_EQ(Run("WITH c AS (SELECT 1 / 0 AS z) SELECT 1"), (std::vector<std::string>{"1"}));

    // Used, the same queries fail.
    EXPECT_EQ(StateOf([] { (void)Run("WITH c AS (SELECT * FROM never) SELECT * FROM c"); }), "55000 table 'never' was created but never loaded");
    EXPECT_EQ(StateOf([] { (void)Run("WITH c AS (SELECT 1 / 0 AS z) SELECT * FROM c"); }), "22012 Division by zero");
    EXPECT_EQ(StateOf([] { (void)Run("WITH d AS (SELECT m_id FROM m LIMIT -1) SELECT count(*) FROM d"); }), "2201W LIMIT must not be negative");

    // Its names, types and grouping are still checked, in Postgres's order.
    const std::pair<std::string, std::string> errors[] = {
        {"WITH c AS (SELECT nope FROM m) SELECT 1", "42703 column \"nope\" does not exist"},
        {"WITH c AS (SELECT * FROM nope) SELECT 1", "42P01 Table not found: nope"},
        {"WITH c AS (SELECT m_id, count(*) FROM m) SELECT 1", "42803 column \"m.m_id\" must appear in the GROUP BY clause or be used in an aggregate function"},
        {"WITH c (p, q) AS (SELECT 1) SELECT 1", "42P10 WITH query \"c\" has 1 columns available but 2 columns specified"},
        {"WITH c AS (SELECT zz) SELECT * FROM nope", "42703 column \"zz\" does not exist"},
    };
    for (const auto& e : errors) {
        const std::string& sql = e.first;
        EXPECT_EQ(StateOf([&] { (void)Run(sql); }), e.second) << sql;
        EXPECT_EQ(StateOf([&] { (void)db_->ExplainJoinOrder(sql); }), e.second) << sql;
    }
}

// Scope: later queries see earlier ones; a query hides a table of its name;
// a forward reference and a duplicate name are refused with Postgres's texts.
TEST_F(ParallelCtePlanTest, ScopeAndNames) {
    const std::pair<std::string, std::string> errors[] = {
        {"WITH d AS (SELECT m_id FROM c), c AS (SELECT m_id FROM m) SELECT * FROM d", "42P01 relation \"c\" does not exist"},
        {"WITH c AS (SELECT * FROM c) SELECT * FROM c", "42P01 relation \"c\" does not exist"},
        {"WITH c AS (SELECT nope), c AS (SELECT 2) SELECT 1", "42712 WITH query name \"c\" specified more than once"},
        {"WITH c AS (SELECT 1 AS a) SELECT * FROM c, c", "42712 table name \"c\" specified more than once"},
        {"WITH c AS (SELECT 1 AS a) SELECT c.a FROM c x", "42P01 invalid reference to FROM-clause entry for table \"c\""},
        {"WITH c AS (SELECT k FROM small) SELECT * FROM c x (a, b)", "42P10 table \"x\" has 1 columns available but 2 columns specified"},
    };
    for (const auto& e : errors) {
        const std::string& sql = e.first;
        EXPECT_EQ(StateOf([&] { (void)Run(sql); }), e.second) << sql;
    }

    // A query named like a table hides it, except inside itself and before it.
    EXPECT_EQ(Run("WITH small AS (SELECT 99 AS k) SELECT k FROM small"), (std::vector<std::string>{"99"}));
    EXPECT_EQ(Run("WITH small AS (SELECT k FROM small WHERE k < 3) SELECT count(*) FROM small"), (std::vector<std::string>{"3"}));
    EXPECT_EQ(Run("WITH d AS (SELECT count(*) FROM small), small AS (SELECT 99 AS k) SELECT * FROM d"), (std::vector<std::string>{"60"}));

    // An inner WITH sees the outer queries; one planned in place keeps its own scope.
    EXPECT_EQ(Run("WITH c AS (SELECT 1 AS x) SELECT * FROM (WITH c AS (SELECT x + 1 AS x FROM c) SELECT x FROM c) s"), (std::vector<std::string>{"2"}));
    EXPECT_EQ(Run("WITH a AS (SELECT 1 AS v), c AS (SELECT v FROM a) SELECT * FROM (WITH a AS (SELECT 2 AS v) SELECT c.v AS cv, a.v AS av FROM c, a) s"),
              (std::vector<std::string>{"1|2"}));
}

// A buffer whose readers all fold away (a WHERE false) is dropped, never run;
// so is one read only by such a buffer's definition.
TEST_F(ParallelCtePlanTest, FoldedReadersRunNothing) {
    for (const std::string sql : {"WITH c AS (SELECT * FROM never) SELECT 1 FROM c x, c y WHERE false",
                                  "WITH c AS MATERIALIZED (SELECT * FROM never) SELECT 1 FROM c WHERE false",
                                  "WITH c AS (SELECT 1 / (k - k) AS z FROM small) SELECT 1 FROM c x, c y WHERE false",
                                  "WITH c AS MATERIALIZED (SELECT 1 / (k - k) AS z FROM small) SELECT 1 FROM c x, c y WHERE false",
                                  "WITH a AS (SELECT * FROM never), b AS (SELECT x.a FROM a x, a y) SELECT 1 FROM b p, b q WHERE false"}) {
        EXPECT_TRUE(FindAll(*PlanFor(sql).plan, PlanNodeType::MATERIALIZE).empty()) << sql;
        for (const unsigned threads : {1u, kThreads}) {
            EXPECT_EQ(StateOf([&] { EXPECT_TRUE(Run(sql, threads).empty()) << sql; }), "no error") << sql << " threads " << threads;
        }
    }

    // A buffer still read keeps its Materialize, and its definition runs.
    EXPECT_EQ(StateOf([] { (void)Run("WITH c AS (SELECT * FROM never) SELECT 1 FROM c x, c y"); }), "55000 table 'never' was created but never loaded");
    const std::string kept = "WITH a AS (SELECT k FROM small WHERE k < 3), b AS (SELECT x.k FROM a x, a y) SELECT count(*) FROM a, (SELECT 1 FROM b p, b q WHERE false) s";
    const Planned planned = PlanFor(kept);
    const auto buffers = FindAll(*planned.plan, PlanNodeType::MATERIALIZE);
    ASSERT_EQ(buffers.size(), 1u);
    EXPECT_EQ(static_cast<const MaterializePlanNode*>(buffers[0])->name, "a");
    EXPECT_EQ(Run(kept, kThreads), (std::vector<std::string>{"0"}));
}

// A query planned in place under an inner buffer of its name
// still reads the outer one.
TEST_F(ParallelCtePlanTest, ShadowedNamesReadTheirOwnBuffer) {
    const std::string sql =
        "WITH x AS MATERIALIZED (SELECT count(*) AS v FROM m) SELECT * FROM "
        "(WITH c AS (SELECT v FROM x), x AS MATERIALIZED (SELECT count(*) AS v FROM small) SELECT c.v AS cv, x.v AS xv FROM c, x) s";
    const Planned p = PlanFor(sql);
    EXPECT_EQ(FindAll(*p.plan, PlanNodeType::MATERIALIZE).size(), 2u);
    for (const unsigned threads : {1u, kThreads}) {
        EXPECT_EQ(Run(sql, threads), (std::vector<std::string>{std::to_string(kRows) + "|60"})) << threads;
    }
}

// A query read twice, one reader building the join and the other probing it,
// in memory, spilled, and squeezed to the floors so the buffer must spill;
// answers equal the query planned at each reference, every grant comes back,
// and the buffer goes once.
TEST_F(ParallelCtePlanTest, ReadTwiceUnderATightBudget) {
    const std::string body =
        " (SELECT * FROM m WHERE m_k IS NULL OR m_k >= 500) SELECT x.m_k, count(*), sum(y.m_n), min(y.m_s), max(x.m_s), count(x.m_n), "
        "min(x.m_c), max(y.m_c) FROM c x JOIN c y ON x.m_id = y.m_id GROUP BY x.m_k";
    const std::string sql = "WITH c AS" + body;
    const auto want = Run("WITH c AS NOT MATERIALIZED" + body);
    ASSERT_GT(want.size(), 100u);

    for (int side : {0, 1}) {
        const BuildSideScope build(side);
        for (const RunConfig& config : Configs()) {
            const std::string where = config.name + ", build " + std::to_string(side);
            std::optional<KeptCapScope> cap;
            if (config.squeezed) cap.emplace(0);
            const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
            const uint64_t read = parallel::MaterializeBlocksReadForTest();
            const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
            EXPECT_EQ(TextRows(db_->ExecuteSQL(sql, OptionsFor(config))), want) << where;

            const uint64_t written = parallel::MaterializeBlocksSpilledForTest() - spilled;
            if (config.spill_everything || config.squeezed) {
                EXPECT_GT(written, 0u) << where;
                EXPECT_EQ(parallel::MaterializeBlocksReadForTest() - read, 2 * written) << where;
            } else {
                EXPECT_EQ(written, 0u) << where;
            }
            EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, 1u) << where;
        }
        // The same plan under a budget of its own gives every byte back.
        for (const RunConfig& config : {Configs()[2], Configs()[3]}) EXPECT_EQ(RunPlanned(sql, config), want) << config.name;
    }

    // The harness's case over its fixtures, squeezed too, against Postgres's rows.
    // The guard outlives the database, so the file goes even when an assert fails.
    struct RemoveFile {
        std::string path;
        ~RemoveFile() { std::filesystem::remove(path); }
    } const fixtures_file{(std::filesystem::temp_directory_path() / ("shilmandb_cte_fixtures_" + std::to_string(::getpid()) + ".db")).string()};
    Database fixtures(fixtures_file.path);
    fixtures.SetTempDirectory(temp_dir_);
    test::LoadSqlFixtures(fixtures, std::string(SQL_TEST_DIR) + "/fixtures");
    std::optional<test::SqlCase> two_readers;
    for (const test::SqlCase& c : test::ReadSqlTestFile(std::string(SQL_TEST_DIR) + "/with.test")) {
        if (c.label == "one reader builds the join, the other probes it") two_readers = c;
    }
    ASSERT_TRUE(two_readers.has_value());
    for (int side : {0, 1}) {
        const BuildSideScope build(side);
        for (const RunConfig& config : Configs()) {
            std::optional<KeptCapScope> cap;
            if (config.squeezed) cap.emplace(0);
            const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
            EXPECT_EQ(test::CheckSqlCase(fixtures, *two_readers, OptionsFor(config)), "") << config.name << ", build " << side;
            if (config.squeezed) {
                EXPECT_GT(parallel::MaterializeBlocksSpilledForTest() - spilled, 0u) << "build " << side;
            }
        }
    }
}

// The database plans WITH; the bare planner, the frozen reference's, still refuses it.
TEST_F(ParallelCtePlanTest, BarePlannerStillRefuses) {
    const std::string refused = "0A000 WITH isn't supported yet";
    EXPECT_EQ(StateOf([] { (void)Parser("WITH c AS (SELECT 1) SELECT * FROM c").Parse(); }), refused);
    EXPECT_EQ(StateOf([] {
                  Planner planner(db_->GetCatalog());
                  (void)planner.PlanQuery(std::move(*Parser("WITH c AS (SELECT k FROM small) SELECT * FROM c").ParseQuery()), CteScope{});
              }),
              refused);
    EXPECT_EQ(StateOf([] {
                  Planner planner(db_->GetCatalog());
                  (void)planner.Plan(std::move(*Parser("SELECT * FROM (WITH c AS (SELECT 1) SELECT * FROM c) x").Parse()));
              }),
              "0A000 a subquery in FROM isn't supported yet");
    EXPECT_EQ(Run("SELECT * FROM (WITH c AS (SELECT 1 AS a) SELECT * FROM c) x"), (std::vector<std::string>{"1"}));
    EXPECT_EQ(StateOf([] { (void)Run("WITH RECURSIVE r AS (SELECT 1) SELECT * FROM r"); }),
              "0A000 Parse error at line 1, column 1: WITH RECURSIVE isn't supported yet");
}

// The model only saw tables, so it never sees a FROM reading a WITH query.
#ifdef SHILMANDB_HAS_LIBTORCH
TEST_F(ParallelCtePlanTest, LearnedModelNotAsked) {
    const std::string file = (std::filesystem::temp_directory_path() / ("shilmandb_cte_learned_" + std::to_string(::getpid()) + ".db")).string();
    std::filesystem::remove(file);
    {
        Database db(file, DEFAULT_BUFFER_POOL_SIZE, EvictionPolicyKind::LRU, "", JOIN_MODEL_PATH);
        test::LoadColumnarInts(db, "a", Schema({Column("a_k", TypeId::INTEGER), Column("a_v", TypeId::INTEGER)}), {{1, 10}, {2, 20}, {3, 30}});
        test::LoadColumnarInts(db, "b", Schema({Column("b_k", TypeId::INTEGER), Column("b_w", TypeId::INTEGER)}), {{1, 100}, {2, 200}});
        test::LoadColumnarInts(db, "c", Schema({Column("c_k", TypeId::INTEGER), Column("c_x", TypeId::INTEGER)}), {{1, 6}});

        const auto tables = db.ExplainJoinOrder("SELECT * FROM a JOIN b ON a.a_k = b.b_k JOIN c ON b.b_k = c.c_k");
        EXPECT_FALSE(tables.model_order.empty());

        for (const std::string sql : {"WITH x AS (SELECT b_k FROM b) SELECT * FROM a JOIN x ON a.a_k = x.b_k JOIN c ON x.b_k = c.c_k",
                                      "WITH x AS MATERIALIZED (SELECT b_k FROM b) SELECT * FROM a JOIN x ON a.a_k = x.b_k JOIN c ON x.b_k = c.c_k",
                                      "WITH x AS (SELECT b_k FROM b) SELECT * FROM a JOIN x ON a.a_k = x.b_k JOIN x y ON x.b_k = y.b_k JOIN c ON y.b_k = c.c_k",
                                      "WITH b AS (SELECT b_k FROM b) SELECT * FROM a JOIN b ON a.a_k = b.b_k JOIN c ON b.b_k = c.c_k"}) {
            const auto info = db.ExplainJoinOrder(sql);
            EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL) << sql;
            EXPECT_TRUE(info.model_order.empty()) << sql;
            EXPECT_EQ(db.ExecuteSQL(sql).tuples.size(), 1u) << sql;
        }
    }
    std::filesystem::remove(file);
}
#endif

}  // namespace shilmandb
