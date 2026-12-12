#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/materialize.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "storage/columnar/columnar_table.hpp"
#include "storage/columnar/string_arena.hpp"

// The materialize buffer: a CTE's rows computed once and read twice, from memory
// and spilled, a sink fed by two pipelines, and a LIMIT that a join streams.
namespace shilmandb {
namespace {

using parallel::kGrantBytes;
using parallel::kWorkerMinimumBytes;

constexpr size_t kRows = 2 * 65536 + 5000;  // three row groups
constexpr unsigned kThreads = 18;

// The definition every read-twice plan materializes.
const char* const kDefinition = "SELECT * FROM m WHERE m_k IS NULL OR m_k >= 500";

// m_c's few values, so its chunks are dictionary coded.
const char* const kModes[] = {"AIR", "FOB", "MAIL", "RAIL", "REG AIR", "SHIP", "TRUCK"};

// One generated row of m; a NULL key, string, amount or mode is empty.
struct Row {
    int id{0};
    std::optional<int> k;
    std::optional<std::string> s;
    std::optional<int64_t> cents;
    std::optional<std::string> mode;
};

// Row r of m: keys repeat so joins fan out; some cells are NULL.
Row RowAt(size_t r) {
    Row row;
    row.id = static_cast<int>(r);
    if (r % 101 != 0) row.k = static_cast<int>((r * 7) % 5000);
    if (r % 89 != 0) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "value-%06zu-padded-out-to-a-wider-string", (r * 13) % 70000);
        row.s = buf;
    }
    if (r % 83 != 0) row.cents = static_cast<int64_t>((r * 19) % 2500000) * 7 - 5000000;
    if (r % 61 != 0) row.mode = kModes[(r * 3) % 7];
    return row;
}

// Cents as a NUMERIC literal, such as -70.05.
std::string CentsText(int64_t cents) {
    const long long magnitude = cents < 0 ? -cents : cents;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%lld.%02lld", cents < 0 ? "-" : "", magnitude / 100, magnitude % 100);
    return buf;
}

// Writes every row of m as a .tbl line, \N for NULL.
void WriteRows(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    for (size_t r = 0; r < kRows; ++r) {
        const Row row = RowAt(r);
        out << row.id << '|' << (row.k ? std::to_string(*row.k) : "\\N") << '|' << (row.s ? *row.s : "\\N") << '|'
            << (row.cents ? CentsText(*row.cents) : "\\N") << '|' << (row.mode ? *row.mode : "\\N") << "|\n";
    }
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

// One way to run a query: threads, the memory limit, spilling everything,
// and squeezed: a kept cap of 0, so the buffer can't stay on the floors.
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

// Every node of this type under root, depth first.
void FindAll(const PlanNode& root, PlanNodeType type, std::vector<const PlanNode*>& out) {
    if (root.type == type) out.push_back(&root);
    for (const auto& child : root.children) FindAll(*child, type, out);
}

// The generated table, loaded once, and a worker pool for hand-run plans.
class ParallelMaterializeTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::unique_ptr<parallel::WorkerPool> pool_;
    static std::string file_;
    static std::string temp_dir_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_materialize_" + std::to_string(::getpid()) + ".db")).string();
        temp_dir_ = file_ + "_spill";
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(temp_dir_);

        const std::string path = file_ + "_m.tbl";
        WriteRows(path);
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable("m",
                       Schema({Column("m_id", TypeId::INTEGER), Column("m_k", TypeId::INTEGER, true), Column("m_s", ColumnType::Varchar(48), true),
                               Column("m_n", ColumnType::Numeric(24, 2), true), Column("m_c", ColumnType::Varchar(8), true)}),
                       path, options);
        std::filesystem::remove(path);
        pool_ = std::make_unique<parallel::WorkerPool>(kThreads);
    }

    // Also runs when the setup threw part way.
    static void TearDownTestSuite() {
        pool_.reset();
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir_);
    }

    // The database's plan for sql, in a forced join order if given.
    static std::unique_ptr<PlanNode> PlanFor(const std::string& sql, const std::vector<int>& order = {}) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        if (!order.empty()) planner.SetForcedJoinOrder(order);
        return planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
    }

    // kDefinition's plan without its projection, which only copies m's columns in order.
    // The fused scan then hands the buffer its dictionary-coded vectors as they are.
    static std::unique_ptr<PlanNode> DefinitionPlan() {
        auto plan = PlanFor(kDefinition);
        EXPECT_EQ(plan->type, PlanNodeType::PROJECTION);
        if (plan->type != PlanNodeType::PROJECTION) return plan;
        const auto& projection = static_cast<const ProjectionPlanNode&>(*plan);
        for (size_t c = 0; c < projection.expressions.size(); ++c) {
            const auto* ref = dynamic_cast<const ColumnRef*>(projection.expressions[c].get());
            EXPECT_TRUE(ref != nullptr && ref->bound_index == c) << "column " << c;
        }
        return std::move(plan->children[0]);
    }

    // Swaps every scan of m under node for a CteScan of buffer c, same columns.
    static void ReadBuffer(std::unique_ptr<PlanNode>& node) {
        if (node->type == PlanNodeType::SEQ_SCAN && static_cast<const SeqScanPlanNode&>(*node).table_name == "m") {
            node = std::make_unique<CteScanPlanNode>(node->output_schema, "c");
            return;
        }
        for (auto& child : node->children) ReadBuffer(child);
    }

    // reader's plan with m read from buffer c, under a Materialize filling c
    // from kDefinition: m's rows, computed once.
    static std::unique_ptr<PlanNode> MaterializedPlan(const std::string& reader, const std::vector<int>& order = {}) {
        auto definition = DefinitionPlan();
        auto consumer = PlanFor(reader, order);
        ReadBuffer(consumer);
        auto root = std::make_unique<MaterializePlanNode>(consumer->output_schema, "c");
        root->children.push_back(std::move(definition));
        root->children.push_back(std::move(consumer));
        return root;
    }

    // reader with each scan of m swapped for the definition, as a derived table.
    static std::string Inlined(std::string reader) {
        const std::string inlined = std::string("(") + kDefinition + ")";
        for (const char* alias : {" x", " y"}) {
            const std::string from = std::string("m") + alias;
            const size_t at = reader.find(from);
            if (at != std::string::npos) reader.replace(at, from.size(), inlined + alias);
        }
        return reader;
    }

    // Runs a hand-built plan as ExecuteSQL does, with its own budget,
    // which holds nothing once the plan is gone. Rows sorted, as text.
    static std::vector<std::string> RunPlan(const PlanNode& root, const RunConfig& config, parallel::SpillCounters* counters = nullptr) {
        std::optional<KeptCapScope> cap;
        if (config.squeezed) cap.emplace(0);
        parallel::MemoryBudget budget(config.limit.value_or(size_t{4} << 30), config.threads);
        parallel::SpillCounters own;
        parallel::QueryContext ctx = ContextFor(config, budget, counters != nullptr ? *counters : own);
        const std::vector<Tuple> tuples = parallel::RunParallelQuery(root, ctx);
        EXPECT_EQ(budget.HeldBytes(), 0u) << config.name;
        return TextRows(tuples, root.output_schema);
    }

    // Runs a hand-built plan that must fail; returns its SQLSTATE, a space, its text.
    // The plan is gone before this returns, so its budget must hold nothing.
    static std::string ErrorOfPlan(const PlanNode& root, const RunConfig& config) {
        parallel::MemoryBudget budget(config.limit.value_or(size_t{4} << 30), config.threads);
        parallel::SpillCounters counters;
        parallel::QueryContext ctx = ContextFor(config, budget, counters);
        std::string error = "no error";
        try {
            (void)parallel::RunParallelQuery(root, ctx);
        } catch (const DatabaseException& e) {
            error = std::string(e.State().Code()) + " " + e.what();
        }
        EXPECT_EQ(budget.HeldBytes(), 0u) << config.name;
        return error;
    }

    // A query's context as ExecuteSQL builds it, over this budget and these counters.
    static parallel::QueryContext ContextFor(const RunConfig& config, parallel::MemoryBudget& budget, parallel::SpillCounters& counters) {
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), config.threads, config.threads > 1 ? pool_.get() : nullptr};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        ctx.spill_everything = config.spill_everything;
        return ctx;
    }

    // The inlined query's rows, at one thread with no squeeze.
    static std::vector<std::string> Expected(const std::string& reader) {
        QueryOptions options;
        options.threads = 1;
        const QueryResult result = db_->ExecuteSQL(Inlined(reader), options);
        return TextRows(result.tuples, result.schema);
    }
};

std::unique_ptr<Database> ParallelMaterializeTest::db_;
std::unique_ptr<parallel::WorkerPool> ParallelMaterializeTest::pool_;
std::string ParallelMaterializeTest::file_;
std::string ParallelMaterializeTest::temp_dir_;

// Each reader reads the buffer once: x joins y, both the buffer.
const char* const kGrouped =
    "SELECT x.m_k, count(*), sum(y.m_n), min(y.m_s), max(x.m_s), count(x.m_n), min(x.m_c), max(y.m_c) FROM m x JOIN m y ON x.m_id = y.m_id GROUP BY x.m_k";
const char* const kFannedOut = "SELECT x.m_id, x.m_s, x.m_c, y.m_id, y.m_n, y.m_c FROM m x JOIN m y ON x.m_id = y.m_k WHERE x.m_id BETWEEN 500 AND 900";

// The buffer read twice from memory: nothing spilled or read back, and the
// answers equal the inlined query's at one and 18 threads.
TEST_F(ParallelMaterializeTest, ReadTwiceFromMemory) {
    for (const char* reader : {kGrouped, kFannedOut}) {
        const std::vector<std::string> want = Expected(reader);
        ASSERT_FALSE(want.empty()) << reader;
        const auto plan = MaterializedPlan(reader);
        std::vector<const PlanNode*> scans;
        FindAll(*plan, PlanNodeType::CTE_SCAN, scans);
        ASSERT_EQ(scans.size(), 2u);

        for (const RunConfig& config : {Configs()[0], Configs()[1]}) {
            const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
            const uint64_t read = parallel::MaterializeBlocksReadForTest();
            const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
            EXPECT_EQ(RunPlan(*plan, config), want) << reader << " " << config.name;
            EXPECT_EQ(parallel::MaterializeBlocksSpilledForTest(), spilled) << config.name;
            EXPECT_EQ(parallel::MaterializeBlocksReadForTest(), read) << config.name;
            EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, 1u) << config.name;
        }
    }
}

// Spilled everything, or squeezed to the floors with nothing kept: the buffer writes
// its blocks, and both readers read every block back.
TEST_F(ParallelMaterializeTest, ReadTwiceSpilled) {
    for (const char* reader : {kGrouped, kFannedOut}) {
        const std::vector<std::string> want = Expected(reader);
        ASSERT_FALSE(want.empty()) << reader;
        const auto plan = MaterializedPlan(reader);
        for (const RunConfig& config : {Configs()[2], Configs()[3]}) {
            const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
            const uint64_t read = parallel::MaterializeBlocksReadForTest();
            parallel::SpillCounters counters;
            EXPECT_EQ(RunPlan(*plan, config, &counters), want) << reader << " " << config.name;
            const uint64_t written = parallel::MaterializeBlocksSpilledForTest() - spilled;
            EXPECT_GT(written, 0u) << reader << " " << config.name;
            EXPECT_EQ(parallel::MaterializeBlocksReadForTest() - read, 2 * written) << reader << " " << config.name;
            EXPECT_GT(counters.bytes_read.load(), 0u) << config.name;
        }
    }
}

// One reader builds the join and the other probes it, either way round,
// in memory, spilled and squeezed; the answers never change.
TEST_F(ParallelMaterializeTest, OneReaderBuildsOneProbes) {
    const std::vector<std::string> want = Expected(kGrouped);
    const auto plan = MaterializedPlan(kGrouped);
    std::vector<const PlanNode*> joins;
    FindAll(*plan, PlanNodeType::HASH_JOIN, joins);
    ASSERT_EQ(joins.size(), 1u);
    for (const auto& child : joins[0]->children) EXPECT_EQ(child->type, PlanNodeType::CTE_SCAN);

    for (int side : {0, 1}) {
        const BuildSideScope build(side);
        {
            // The build pipeline and the probe pipeline each start from a reader.
            parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
            const parallel::PhysicalPlan compiled = parallel::CompilePlan(*plan, ctx);
            size_t readers = 0;
            for (const parallel::Pipeline& p : compiled.pipelines) {
                if (p.source_node == nullptr || p.source_node->type != PlanNodeType::CTE_SCAN) continue;
                ++readers;
                if (p.sink_node == joins[0]) continue;
                std::optional<parallel::HashJoinInfo> info;
                for (const parallel::Operator* op : p.operators) {
                    if (!info) info = parallel::InspectHashJoin(*op);
                }
                ASSERT_TRUE(info.has_value());
                EXPECT_EQ(info->build_left, side == 1);
            }
            EXPECT_EQ(readers, 2u);
        }
        for (const RunConfig& config : Configs()) {
            const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
            EXPECT_EQ(RunPlan(*plan, config), want) << "build " << side << " " << config.name;
            if (config.squeezed) EXPECT_GT(parallel::MaterializeBlocksSpilledForTest() - spilled, 0u) << "build " << side;
        }
    }
}

// The buffer goes right after its last reader's pipeline, not before, and
// once: in memory it holds grants until then.
TEST_F(ParallelMaterializeTest, FreedAfterLastReader) {
    const std::vector<std::string> want = Expected(kFannedOut);
    for (const RunConfig& config : {Configs()[1], Configs()[2]}) {
        const auto root = MaterializedPlan(kFannedOut);
        parallel::MemoryBudget budget(size_t{4} << 30, config.threads);
        parallel::SpillCounters counters;
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), config.threads, pool_.get()};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        ctx.spill_everything = config.spill_everything;
        {
            parallel::PhysicalPlan plan = parallel::CompilePlan(*root, ctx);
            std::vector<size_t> readers;
            for (size_t i = 0; i < plan.pipelines.size(); ++i) {
                const PlanNode* source = plan.pipelines[i].source_node;
                if (source != nullptr && source->type == PlanNodeType::CTE_SCAN) readers.push_back(i);
            }
            ASSERT_EQ(readers.size(), 2u);
            EXPECT_EQ(plan.pipelines[readers[0]].depends_on.front(), 0u);
            EXPECT_EQ(plan.pipelines[readers[1]].depends_on.front(), 0u);

            const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
            for (size_t i = 0; i < plan.pipelines.size(); ++i) {
                parallel::RunPipeline(plan.pipelines[i], ctx);
                EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, i >= readers[1] ? 1u : 0u) << config.name << " pipeline " << i;
                if (!config.spill_everything && i < readers[1]) {
                    EXPECT_GT(budget.HeldBytes(), 0u) << config.name << " pipeline " << i;
                }
            }
            EXPECT_EQ(budget.HeldBytes(), 0u) << config.name;
            EXPECT_EQ(TextRows(plan.result->TakeTuples(), root->output_schema), want) << config.name;
        }
        parallel::RemoveMadeDirectories(counters);
    }
}

// Every grant comes back, at every budget: Debug's ~MemoryBudget checks
// each reservation and kept byte; every build checks nothing is held after.
TEST_F(ParallelMaterializeTest, GrantsAllReturn) {
    const auto plan = MaterializedPlan(kGrouped);
    const std::vector<std::string> want = Expected(kGrouped);
    const size_t floors = kThreads * kWorkerMinimumBytes;
    for (size_t grants : {0, 1, 4, 64}) {
        for (bool squeezed : {false, true}) {
            const RunConfig config{"floors + " + std::to_string(grants) + " grants", kThreads, floors + grants * kGrantBytes, false, squeezed};
            EXPECT_EQ(RunPlan(*plan, config), want) << config.name << (squeezed ? ", nothing kept" : "");
        }
    }
    const RunConfig one{"one thread, its floor", 1, kWorkerMinimumBytes, false, true};
    EXPECT_EQ(RunPlan(*plan, one), want);

    // The joined LIMIT's buffer, through the database's own budget.
    const std::string sql = "SELECT count(*), count(DISTINCT x.m_id) FROM m b JOIN (SELECT m_id FROM m LIMIT 500) x ON b.m_id = x.m_id";
    for (int side : {0, 1}) {
        const BuildSideScope build(side);
        for (const RunConfig& config : Configs()) {
            std::optional<KeptCapScope> cap;
            if (config.squeezed) cap.emplace(0);
            const QueryResult result = db_->ExecuteSQL(sql, OptionsFor(config));
            EXPECT_EQ(TextRows(result.tuples, result.schema), (std::vector<std::string>{"500|500"})) << config.name;
            if (config.squeezed) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "build " << side;
        }
    }
}

const parallel::VType kInt{};
const parallel::VType kStr{parallel::Kind::STRING, 0, false, TypeId::VARCHAR};
const parallel::VType kWide{parallel::Kind::DECIMAL, 2, true, TypeId::DECIMAL};

// Rows from first, count of them, over `morsels` morsels, 1,000 a batch at most:
// an id, a string NULL every 7th row and a wide decimal NULL every 11th.
class GenSource : public parallel::Source {
public:
    struct Local : parallel::LocalState {
        size_t next{0};
        size_t end{0};
        std::vector<std::string> strings;  // this batch's string bytes
    };

    GenSource(size_t first, size_t count, size_t morsels) : first_(first), count_(count), morsels_(morsels) {}

    void Prepare(parallel::QueryContext&) override {}
    [[nodiscard]] size_t MorselCount() const override { return morsels_; }
    [[nodiscard]] std::unique_ptr<parallel::LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void StartMorsel(size_t morsel, parallel::LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        l.next = first_ + count_ * morsel / morsels_;
        l.end = first_ + count_ * (morsel + 1) / morsels_;
    }

    bool NextBatch(parallel::LocalState& local, parallel::Batch& out) const override {
        auto& l = static_cast<Local&>(local);
        if (l.next >= l.end) return false;
        const auto n = static_cast<uint32_t>(std::min<size_t>(1000, l.end - l.next));
        parallel::ShapeBatch(out, {kInt, kStr, kWide});
        out.Reset(n);
        l.strings.clear();
        l.strings.reserve(n);
        uint8_t* string_nulls = out.slots[1].MutableNulls();
        uint8_t* wide_nulls = out.slots[2].MutableNulls();
        for (uint32_t i = 0; i < n; ++i) {
            const size_t id = l.next + i;
            out.slots[0].I64()[i] = static_cast<int64_t>(id);
            l.strings.push_back("gen-" + std::to_string(id) + "-padding");
            string_nulls[i] = id % 7 == 0 ? 1 : 0;
            out.slots[1].Str()[i] = string_nulls[i] != 0 ? StringRef{"", 0} : StringRef{l.strings.back().data(), static_cast<uint32_t>(l.strings.back().size())};
            wide_nulls[i] = id % 11 == 0 ? 1 : 0;
            out.slots[2].I128()[i] = wide_nulls[i] != 0 ? 0 : static_cast<__int128>(id) * 1000003;
        }
        l.next += n;
        return true;
    }

    // Every row this source gives, as RowText writes it.
    [[nodiscard]] std::vector<std::string> Rows() const {
        std::vector<std::string> rows;
        for (size_t id = first_; id < first_ + count_; ++id) {
            rows.push_back(std::to_string(id) + "|" + (id % 7 == 0 ? "NULL" : "gen-" + std::to_string(id) + "-padding") + "|" +
                           (id % 11 == 0 ? "NULL" : std::to_string(static_cast<int64_t>(id) * 1000003)));
        }
        return rows;
    }

private:
    size_t first_;
    size_t count_;
    size_t morsels_;
};

// Keeps every row it's given as text: id|string|scaled decimal.
class TextSink : public parallel::Sink {
public:
    struct Local : parallel::LocalState {
        std::vector<std::string> rows;
    };

    [[nodiscard]] std::unique_ptr<parallel::LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(parallel::Batch& in, parallel::LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        for (uint32_t k = 0; k < in.Active(); ++k) {
            const uint32_t r = in.sel[k];
            const StringRef s = in.slots[1].StrAt(r);
            l.rows.push_back(std::to_string(in.slots[0].I64()[r]) + "|" + (in.slots[1].IsNullAt(r) ? "NULL" : std::string(s.data, s.size)) + "|" +
                             (in.slots[2].IsNullAt(r) ? "NULL" : std::to_string(static_cast<int64_t>(in.slots[2].I128()[r]))));
        }
    }

    void Combine(std::unique_ptr<parallel::LocalState> local) override {
        auto& l = static_cast<Local&>(*local);
        rows.insert(rows.end(), l.rows.begin(), l.rows.end());
    }

    void Finalize(parallel::QueryContext&) override {}

    std::vector<std::string> rows;
};

// Passes every call to a real sink, counting Combine, Finalize and the batches
// whose slot `watched` comes dictionary coded.
class CountingSink : public parallel::Sink {
public:
    explicit CountingSink(parallel::Sink& inner, int watched = -1) : inner_(inner), watched_(watched) {}

    [[nodiscard]] std::unique_ptr<parallel::LocalState> MakeLocal() const override { return inner_.MakeLocal(); }
    [[nodiscard]] std::unique_ptr<parallel::LocalState> MakeWorkerLocal(const parallel::QueryContext& ctx, unsigned worker) const override {
        return inner_.MakeWorkerLocal(ctx, worker);
    }
    void Consume(parallel::Batch& in, parallel::LocalState& local) const override {
        if (watched_ >= 0 && in.Active() > 0 && in.slots[static_cast<size_t>(watched_)].IsDictionary()) dictionary_batches.fetch_add(1);
        inner_.Consume(in, local);
    }
    void Combine(std::unique_ptr<parallel::LocalState> local) override {
        ++combines;
        inner_.Combine(std::move(local));
    }
    void Finalize(parallel::QueryContext& ctx) override {
        ++finalizes;
        inner_.Finalize(ctx);
    }
    [[nodiscard]] bool Done() const override { return inner_.Done(); }

    int combines{0};
    int finalizes{0};
    mutable std::atomic<uint64_t> dictionary_batches{0};  // workers add to it

private:
    parallel::Sink& inner_;
    int watched_;
};

// Keeps every row as text: an integer slot, then a string slot or NULL.
class IdTextSink : public parallel::Sink {
public:
    struct Local : parallel::LocalState {
        std::vector<std::string> rows;
    };

    [[nodiscard]] std::unique_ptr<parallel::LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(parallel::Batch& in, parallel::LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        for (uint32_t k = 0; k < in.Active(); ++k) {
            const uint32_t r = in.sel[k];
            const StringRef s = in.slots[1].StrAt(r);
            l.rows.push_back(std::to_string(in.slots[0].I64()[r]) + "|" + (in.slots[1].IsNullAt(r) ? "NULL" : std::string(s.data, s.size)));
        }
    }

    void Combine(std::unique_ptr<parallel::LocalState> local) override {
        auto& l = static_cast<Local&>(*local);
        rows.insert(rows.end(), l.rows.begin(), l.rows.end());
    }

    void Finalize(parallel::QueryContext&) override {}

    std::vector<std::string> rows;
};

// Two pipelines feed one buffer, the first spilling everything, the second not:
// Finalize runs once, after the second; every worker's part arrives; nothing
// is counted twice; the reader gets every row; every grant comes back.
TEST_F(ParallelMaterializeTest, SinkFedByTwoPipelines) {
    constexpr size_t kSpilledRows = 200000;
    constexpr size_t kKeptRows = 50000;
    parallel::MemoryBudget budget(size_t{1} << 30, kThreads);
    parallel::SpillCounters counters;
    parallel::QueryContext ctx{nullptr, nullptr, kThreads, pool_.get()};
    ctx.budget = &budget;
    ctx.spill = &counters;
    ctx.temp_dir = &temp_dir_;

    GenSource spilling(0, kSpilledRows, 40);
    GenSource kept(kSpilledRows, kKeptRows, 10);
    {
        parallel::MaterializeSpec spec;
        spec.columns = {0, 1, 2};
        spec.types = {kInt, kStr, kWide};
        parallel::MaterializeSink buffer(std::move(spec));
        CountingSink sink(buffer);
        auto reader = buffer.MakeReader({0, 1, 2});
        TextSink out;

        parallel::Pipeline first{&spilling, {}, &sink, {}};
        first.finalizes_sink = false;
        parallel::Pipeline second{&kept, {}, &sink, {}};
        parallel::Pipeline read{reader.get(), {}, &out, {1}};

        const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
        const uint64_t blocks_read = parallel::MaterializeBlocksReadForTest();
        ctx.spill_everything = true;
        parallel::RunPipeline(first, ctx);
        EXPECT_EQ(sink.finalizes, 0);
        EXPECT_EQ(sink.combines, static_cast<int>(kThreads));  // 40 morsels: every worker made a part
        const uint64_t written = counters.bytes_written.load();
        const uint64_t spilled_blocks = parallel::MaterializeBlocksSpilledForTest() - spilled;
        EXPECT_GT(written, 0u);
        EXPECT_GT(spilled_blocks, 0u);

        ctx.spill_everything = false;
        parallel::RunPipeline(second, ctx);
        EXPECT_EQ(sink.finalizes, 1);
        EXPECT_EQ(sink.combines, static_cast<int>(kThreads + 10));
        EXPECT_EQ(counters.bytes_written.load(), written) << "the second pipeline and Finalize wrote nothing";
        EXPECT_EQ(parallel::MaterializeBlocksSpilledForTest() - spilled, spilled_blocks);

        // The kept rows are pooled, off every floor; the spilled ones count nothing.
        for (unsigned w = 0; w < kThreads; ++w) EXPECT_EQ(budget.FloorBytes(w), 0u) << "worker " << w;
        EXPECT_GE(budget.HeldBytes(), kKeptRows * 40);
        EXPECT_LT(budget.HeldBytes(), kSpilledRows * 40);

        parallel::RunPipeline(read, ctx);
        EXPECT_EQ(parallel::MaterializeBlocksReadForTest() - blocks_read, spilled_blocks);
        EXPECT_EQ(budget.HeldBytes(), 0u);

        std::vector<std::string> want = spilling.Rows();
        const std::vector<std::string> more = kept.Rows();
        want.insert(want.end(), more.begin(), more.end());
        std::sort(want.begin(), want.end());
        std::sort(out.rows.begin(), out.rows.end());
        EXPECT_EQ(out.rows, want);
    }
    parallel::RemoveMadeDirectories(counters);
    EXPECT_EQ(budget.HeldBytes(), 0u);
}

// A shared sink finalized before its last pipeline is refused before anything runs.
TEST_F(ParallelMaterializeTest, SharedSinkFinalizedByItsLastPipelineOnly) {
    GenSource a(0, 100, 1);
    GenSource b(100, 100, 1);
    parallel::MaterializeSpec spec;
    spec.columns = {0, 1, 2};
    spec.types = {kInt, kStr, kWide};
    parallel::PhysicalPlan plan;
    auto buffer = std::make_unique<parallel::MaterializeSink>(std::move(spec));
    plan.pipelines.push_back(parallel::Pipeline{&a, {}, buffer.get(), {}});
    plan.pipelines.push_back(parallel::Pipeline{&b, {}, buffer.get(), {}});
    parallel::QueryContext ctx{nullptr, nullptr, 1};
    try {
        (void)parallel::RunPhysicalPlan(plan, ctx);
        ADD_FAILURE() << "a shared sink finalized early ran";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(std::string(e.State().Code()), "XX000");
        EXPECT_STREQ(e.what(), "the parallel executor's pipeline 0 finalizes a sink that pipeline 1 still feeds");
    }
    plan.pipelines[0].finalizes_sink = false;
    plan.pipelines[1].finalizes_sink = false;
    try {
        (void)parallel::RunPhysicalPlan(plan, ctx);
        ADD_FAILURE() << "a sink nobody finalizes ran";
    } catch (const DatabaseException& e) {
        EXPECT_STREQ(e.what(), "the parallel executor's pipeline 1 feeds a sink no later pipeline finalizes");
    }

    // A reader depending on the feeder that doesn't finalize would read nothing.
    plan.pipelines[1].finalizes_sink = true;
    auto reader = buffer->MakeReader({0, 1, 2});
    TextSink out;
    plan.pipelines.push_back(parallel::Pipeline{reader.get(), {}, &out, {0}});
    parallel::ResultSink result(Schema(std::vector<Column>{}), parallel::InputLayout{});  // never fed
    plan.result = &result;
    try {
        (void)parallel::RunPhysicalPlan(plan, ctx);
        ADD_FAILURE() << "a reader of an unfinished buffer ran";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(std::string(e.State().Code()), "XX000");
        EXPECT_STREQ(e.what(), "the parallel executor's pipeline 2 depends on pipeline 0, which doesn't finalize its sink");
    }
    EXPECT_TRUE(out.rows.empty());

    // Depending on the last feeder, it reads both feeders' rows.
    plan.pipelines[2].depends_on = {1};
    (void)parallel::RunPhysicalPlan(plan, ctx);
    EXPECT_EQ(out.rows.size(), 200u);
}

// A LIMIT in a joined FROM item: where the join streams it, its pipeline
// ends in a buffer that stops at the limit; where it builds, no buffer.
// 500 real rows everywhere.
TEST_F(ParallelMaterializeTest, LimitInsideAJoinedSlot) {
    const std::string rows = "SELECT x.m_id, x.m_s FROM m b JOIN (SELECT m_id, m_s FROM m LIMIT 500) x ON b.m_id = x.m_id";
    const std::string counted = "SELECT count(*) FROM m b JOIN (SELECT m_id FROM m LIMIT 500 OFFSET 70000) x ON b.m_id = x.m_id";
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        for (int side : {0, 1}) {
            const BuildSideScope build(side);
            // x is the right child in order 0 1; side 0 builds the right child.
            const bool x_builds = (order[1] == 1) == (side == 0);
            for (const RunConfig& config : Configs()) {
                std::optional<KeptCapScope> cap;
                if (config.squeezed) cap.emplace(0);
                QueryOptions options = OptionsFor(config);
                options.forced_join_order = order;
                const std::string where = "order " + std::to_string(order[0]) + std::to_string(order[1]) + " build " + std::to_string(side) + " " + config.name;

                const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
                const QueryResult result = db_->ExecuteSQL(rows, options);
                if (config.squeezed) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << where;
                EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, x_builds ? 0u : 1u) << where;
                ASSERT_EQ(result.tuples.size(), 500u) << where;
                std::set<int32_t> ids;
                for (const Tuple& t : result.tuples) {
                    const int32_t id = t.GetValue(result.schema, 0).integer_;
                    ids.insert(id);
                    const Row row = RowAt(static_cast<size_t>(id));
                    EXPECT_EQ(t.IsNull(1), !row.s) << where << " id " << id;
                    if (row.s && !t.IsNull(1)) {
                        EXPECT_EQ(t.GetValue(result.schema, 1).ToString(), *row.s) << where;
                    }
                }
                EXPECT_EQ(ids.size(), 500u) << where;

                const QueryResult count = db_->ExecuteSQL(counted, options);
                EXPECT_EQ(TextRows(count.tuples, count.schema), (std::vector<std::string>{"500"})) << where;
                if (config.squeezed) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << where;
            }
        }
    }

    // A nested loop join whose ON is always true: 7 rows times 5.
    // x streams in order 0 1, and is the right side in order 1 0.
    const std::string crossed = "SELECT x.m_id, y.m_id FROM (SELECT m_id FROM m LIMIT 7) x JOIN (SELECT m_id FROM m WHERE m_id < 5) y ON x.m_id > y.m_id - 1000000";
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        for (const RunConfig& config : Configs()) {
            std::optional<KeptCapScope> cap;
            if (config.squeezed) cap.emplace(0);
            QueryOptions options = OptionsFor(config);
            options.forced_join_order = order;
            const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
            const QueryResult result = db_->ExecuteSQL(crossed, options);
            EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, order[0] == 0 ? 1u : 0u) << config.name;
            // In order 0 1 x's buffer spills; a nested loop's right side never does.
            if (config.squeezed && order[0] == 0) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u);
            EXPECT_EQ(result.tuples.size(), 35u) << config.name;
            std::map<int32_t, int> per_x;
            for (const Tuple& t : result.tuples) ++per_x[t.GetValue(result.schema, 0).integer_];
            EXPECT_EQ(per_x.size(), 7u) << config.name;
            for (const auto& [id, n] : per_x) EXPECT_EQ(n, 5) << config.name << " x " << id;
        }
    }
}

// m_c reaches the buffer dictionary coded, straight from the scan, and its values
// come back exactly: in memory, spilled, and squeezed so the buffer must spill.
TEST_F(ParallelMaterializeTest, DictionaryStringsComeBackExactly) {
    const ColumnarTable& table = *db_->GetCatalog()->GetTable("m")->columnar;
    const auto definition = DefinitionPlan();
    std::vector<std::string> want;
    for (size_t r = 0; r < kRows; ++r) {
        const Row row = RowAt(r);
        if (!row.k || *row.k >= 500) want.push_back(std::to_string(row.id) + "|" + row.mode.value_or("NULL"));
    }
    std::sort(want.begin(), want.end());

    for (const RunConfig& config : {Configs()[1], Configs()[2], Configs()[3]}) {
        std::optional<KeptCapScope> cap;
        if (config.squeezed) cap.emplace(0);
        parallel::MemoryBudget budget(config.limit.value_or(size_t{4} << 30), config.threads);
        parallel::SpillCounters counters;
        parallel::QueryContext ctx = ContextFor(config, budget, counters);
        {
            // The definition's one pipeline: m's scan with its filter fused, slot c holding column c.
            parallel::PhysicalPlan compiled = parallel::CompilePlan(*definition, ctx);
            ASSERT_EQ(compiled.pipelines.size(), 1u);
            ASSERT_TRUE(compiled.pipelines[0].operators.empty());
            parallel::MaterializeSpec spec;
            for (uint32_t c = 0; c < table.Meta().columns.size(); ++c) {
                spec.columns.push_back(c);
                spec.types.push_back(parallel::VTypeOf(table.Meta().columns[c].type));
            }
            parallel::MaterializeSink buffer(std::move(spec));
            CountingSink sink(buffer, 4);
            auto reader = buffer.MakeReader({0, 4});
            IdTextSink out;
            parallel::Pipeline fill{compiled.pipelines[0].source, {}, &sink, {}};
            parallel::Pipeline read{reader.get(), {}, &out, {0}};

            const uint64_t spilled = parallel::MaterializeBlocksSpilledForTest();
            parallel::RunPipeline(fill, ctx);
            EXPECT_GT(sink.dictionary_batches.load(), 0u) << config.name;
            EXPECT_EQ(parallel::MaterializeBlocksSpilledForTest() > spilled, config.spill_everything || config.squeezed) << config.name;
            parallel::RunPipeline(read, ctx);
            std::sort(out.rows.begin(), out.rows.end());
            EXPECT_EQ(out.rows, want) << config.name;
            EXPECT_EQ(budget.HeldBytes(), 0u) << config.name;
        }
        parallel::RemoveMadeDirectories(counters);
    }
}

// One reader stops at a LIMIT, last or first; the other reads every block.
// Each buffer goes once, and nothing is held after: 1 and 18 threads, spilled.
TEST_F(ParallelMaterializeTest, OneReaderStopsEarly) {
    struct Case {
        const char* sql;
        int side;          // the build side, or -1 by estimate
        uint64_t buffers;  // made and freed
    };
    // Last: the probe reader stops at the result's LIMIT. First: x probes, so its
    // LIMIT ends its reader's pipeline in a second buffer, then b builds from every block.
    const std::vector<Case> cases = {
        {"SELECT x.m_id, y.m_s FROM m x JOIN m y ON x.m_id = y.m_id LIMIT 10", -1, 1},
        {"SELECT b.m_id, x.m_s FROM m b JOIN (SELECT m_id, m_s FROM m LIMIT 10) x ON b.m_id = x.m_id", 1, 2},
    };
    for (const Case& c : cases) {
        const BuildSideScope build(c.side);
        const auto plan = MaterializedPlan(c.sql, {0, 1});
        for (const RunConfig& config : {Configs()[0], Configs()[1], Configs()[2]}) {
            const std::string where = std::string(c.sql) + ", " + config.name;
            const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
            const std::vector<std::string> rows = RunPlan(*plan, config);
            EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, c.buffers) << where;
            ASSERT_EQ(rows.size(), 10u) << where;
            std::set<int> ids;
            for (const std::string& row : rows) {
                const size_t bar = row.find('|');
                const int id = std::stoi(row.substr(0, bar));
                ids.insert(id);
                const Row want = RowAt(static_cast<size_t>(id));
                EXPECT_TRUE(!want.k || *want.k >= 500) << where << ": id " << id << " isn't in the definition";
                EXPECT_EQ(row.substr(bar + 1), want.s.value_or("NULL")) << where;
            }
            EXPECT_EQ(ids.size(), 10u) << where;
        }
    }
}

// A reader raises 22012: first, while the other reader still holds the buffer,
// then last. The buffer goes once, with the plan, and nothing is held after.
TEST_F(ParallelMaterializeTest, ReaderErrorFreesTheBuffer) {
    const std::string sql = "SELECT x.m_id, y.z FROM m x JOIN (SELECT m_id, 1 / (m_k - m_k) AS z FROM m) y ON x.m_id = y.m_id";
    // Side 0 builds y, whose pipeline runs first; side 1 builds x; y probes last.
    for (int side : {0, 1}) {
        const BuildSideScope build(side);
        const auto plan = MaterializedPlan(sql, {0, 1});
        for (const RunConfig& config : {Configs()[0], Configs()[1], Configs()[2]}) {
            const uint64_t freed = parallel::MaterializeBuffersFreedForTest();
            EXPECT_EQ(ErrorOfPlan(*plan, config), "22012 Division by zero") << "build " << side << ", " << config.name;
            EXPECT_EQ(parallel::MaterializeBuffersFreedForTest() - freed, 1u) << "build " << side << ", " << config.name;
        }
    }
}

// DumpPlan names both new nodes, and the Materialize's children are the
// definition, then the plan reading it.
TEST_F(ParallelMaterializeTest, DumpShowsTheBufferAndItsReaders) {
    const auto plan = MaterializedPlan(kFannedOut);
    const std::string dump = test::DumpPlan(*plan);
    EXPECT_EQ(dump.rfind("Materialize c\n", 0), 0u) << dump;
    size_t readers = 0;
    for (size_t at = dump.find("CteScan c\n"); at != std::string::npos; at = dump.find("CteScan c\n", at + 1)) ++readers;
    EXPECT_EQ(readers, 2u) << dump;
    EXPECT_EQ(plan->children[0]->output_schema.GetColumnCount(), 5u);
    EXPECT_EQ(plan->children[1]->output_schema.GetColumnCount(), plan->output_schema.GetColumnCount());
}

}  // namespace
}  // namespace shilmandb
