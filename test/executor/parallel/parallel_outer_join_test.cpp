#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

// RIGHT and FULL joins end to end: NULL keys on both sides, either side built,
// unspilled, spilled, squeezed and with loads capped, on 1 and 18 threads,
// against answers worked out here. Then how the planner takes them.
namespace shilmandb {
namespace {

constexpr size_t kGroups = 40;
constexpr size_t kRows = (kGroups - 1) * 65536 + 1000;  // 40 row groups
constexpr unsigned kThreads = 18;

// Row r of big: b_id = r, b_k from 0 to 599 (NULL every 11th row), b_v = r % 1000,
// b_l 1 on every 991st row (else 0) and b_r 1 on every 983rd row from the 5th.
std::optional<int64_t> KeyAt(size_t r) {
    if (r % 11 == 0) return std::nullopt;
    return static_cast<int64_t>((r / 7) % 600);
}

// The rows of the left side, and of the right.
bool InLeft(size_t r) { return r % 991 == 0; }
bool InRight(size_t r) { return r % 983 == 5; }

// One side's row: its id, key and value.
struct SideRow {
    int64_t id{0};
    std::optional<int64_t> k;
    int64_t v{0};
};

// One side of a join: its SQL as a FROM item, and its rows.
struct Side {
    std::string sql;
    std::vector<SideRow> rows;
};

// The rows of big passing keep, keys moved up by shift, as FROM item `alias`.
Side SideOf(const std::string& alias, const std::string& where, int64_t shift, const std::function<bool(size_t)>& keep) {
    Side side;
    side.sql = "(SELECT b_id AS id, b_k + " + std::to_string(shift) + " AS k, b_v AS v FROM big WHERE " + where + ") " + alias;
    for (size_t r = 0; r < kRows; ++r) {
        if (!keep(r)) continue;
        const std::optional<int64_t> k = KeyAt(r);
        side.rows.push_back(SideRow{static_cast<int64_t>(r), k ? std::optional<int64_t>(*k + shift) : std::nullopt, static_cast<int64_t>(r % 1000)});
    }
    return side;
}

// A cell as the tests print it.
std::string Cell(const std::optional<int64_t>& v) { return v ? std::to_string(*v) : "NULL"; }

// A joined row as the tests print it: the left's id and v, then the right's.
std::string JoinedRow(const SideRow* l, const SideRow* r) {
    const auto id = [](const SideRow* s) { return s ? std::optional<int64_t>(s->id) : std::nullopt; };
    const auto v = [](const SideRow* s) { return s ? std::optional<int64_t>(s->v) : std::nullopt; };
    return Cell(id(l)) + "|" + Cell(v(l)) + "|" + Cell(id(r)) + "|" + Cell(v(r));
}

// The join written out: pairs with equal keys passing `residual`, then the
// kept sides' rows no pair took, beside NULLs. Sorted, so rows compare as multisets.
std::vector<std::string> Expected(const Side& left, const Side& right, bool keep_left, bool keep_right, bool residual) {
    std::vector<std::string> rows;
    std::vector<bool> right_matched(right.rows.size(), false);
    for (const SideRow& l : left.rows) {
        bool matched = false;
        for (size_t j = 0; j < right.rows.size(); ++j) {
            const SideRow& r = right.rows[j];
            if (!l.k || !r.k || *l.k != *r.k || (residual && !(l.v < r.v))) continue;
            rows.push_back(JoinedRow(&l, &r));
            matched = true;
            right_matched[j] = true;
        }
        if (keep_left && !matched) rows.push_back(JoinedRow(&l, nullptr));
    }
    for (size_t j = 0; j < right.rows.size() && keep_right; ++j) {
        if (!right_matched[j]) rows.push_back(JoinedRow(nullptr, &right.rows[j]));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// A result's rows as text, NULL cells as NULL, sorted.
std::vector<std::string> RowsOf(const Schema& schema, const std::vector<Tuple>& tuples) {
    std::vector<std::string> rows;
    for (const Tuple& t : tuples) {
        std::string row;
        for (uint32_t c = 0; c < schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + (t.IsNull(c) ? std::string("NULL") : t.GetValue(schema, c).ToString());
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// Picks the hash join's build side while it lives: 0 right, 1 left.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// Caps the build rows a spilled load holds, while alive.
class LoadCapScope {
public:
    explicit LoadCapScope(size_t most) { parallel::SetHashJoinLoadRowsForTest(most); }
    ~LoadCapScope() { parallel::SetHashJoinLoadRowsForTest(0); }
    LoadCapScope(const LoadCapScope&) = delete;
    LoadCapScope& operator=(const LoadCapScope&) = delete;
};

// Lowers the kept cap while alive; the default cap again afterwards.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { parallel::SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// Which runs must spill or split: a squeezed run building the right side, or the left,
// holds rows it must spill; capped loads split pieces and load some in chunks.
struct Spills {
    bool right{true};
    bool left{true};
    bool pieces{true};
};

// What a compiled run gave: its rows and every hash join's pieces.
struct CompiledRun {
    std::vector<std::string> rows;
    size_t joins{0};
    size_t splits{0};
    size_t chunked{0};
    bool built_left{false};  // the last hash join's build side
};

// big (40 row groups) loaded once when a test needs it; small tables a, b, c, one and others.
class ParallelOuterJoinTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::unique_ptr<parallel::WorkerPool> pool_;
    static std::string file_;
    static std::string temp_dir_;
    static bool big_loaded_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_outer_join_" + std::to_string(::getpid()) + ".db")).string();
        temp_dir_ = file_ + "_spill";
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(temp_dir_);
        Load("a", Schema({Column("k", TypeId::INTEGER, true), Column("x", TypeId::INTEGER, true)}), "1|10\n2|20\n\\N|30\n3|\\N\n");
        Load("b", Schema({Column("k", TypeId::INTEGER, true), Column("y", TypeId::INTEGER, true)}), "1|100\n1|101\n2|200\n\\N|300\n4|400\n");
        Load("c", Schema({Column("k", TypeId::INTEGER, true), Column("z", ColumnType::Varchar(4), true)}), "1|c1\n4|c4\n5|c5\n\\N|cn\n");
        Load("one", Schema({Column("x", TypeId::INTEGER, true)}), "1\n");
        Load("dbl", Schema({Column("k", ColumnType::Double(), true)}), "1.5\n2\n");
        Load("num", Schema({Column("k", ColumnType::Numeric(10, 2), true)}), "1.50\n3\n");
        Load("dates", Schema({Column("d", TypeId::DATE, true)}), "2024-01-01\n");
        pool_ = std::make_unique<parallel::WorkerPool>(kThreads);
    }

    // Also runs when the setup threw part way.
    static void TearDownTestSuite() {
        pool_.reset();
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir_);
        big_loaded_ = false;
    }

    // Loads rows written as text, \N for NULL.
    static void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = file_ + "_" + name + ".tbl";
        std::ofstream(path, std::ios::binary) << text;
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    // big: b_id, b_k and b_v over 40 row groups.
    static void NeedBig() {
        if (big_loaded_) return;
        std::string text;
        text.reserve(kRows * 16);
        for (size_t r = 0; r < kRows; ++r) {
            const std::optional<int64_t> k = KeyAt(r);
            text += std::to_string(r) + "|" + (k ? std::to_string(*k) : "\\N") + "|" + std::to_string(r % 1000) + "|" + (InLeft(r) ? "1" : "0") + "|" +
                    (InRight(r) ? "1" : "0") + "\n";
        }
        Load("big",
             Schema({Column("b_id", TypeId::INTEGER), Column("b_k", TypeId::INTEGER, true), Column("b_v", TypeId::INTEGER), Column("b_l", TypeId::INTEGER),
                     Column("b_r", TypeId::INTEGER)}),
             text);
        big_loaded_ = true;
    }

    // Runs sql as ExecuteSQL does, keeping the compiled plan to read its hash joins.
    static CompiledRun RunCompiled(const std::string& sql, unsigned threads) {
        const auto plan = db_->MakePlanner(QueryOptions{}).PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        parallel::MemoryBudget budget(db_->GetDefaultMemoryLimit(), threads);
        parallel::SpillCounters spill;
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), threads, threads > 1 ? pool_.get() : nullptr};
        ctx.budget = &budget;
        ctx.spill = &spill;
        ctx.temp_dir = &temp_dir_;
        ctx.spill_everything = true;
        CompiledRun out;
        try {
            parallel::PhysicalPlan physical = parallel::CompilePlan(*plan, ctx);
            out.rows = RowsOf(plan->output_schema, parallel::RunPhysicalPlan(physical, ctx));
            for (const auto& op : physical.operators) {
                if (const auto info = parallel::InspectHashJoin(*op)) {
                    ++out.joins;
                    out.splits += info->splits;
                    out.chunked += info->chunked_pieces;
                    out.built_left = info->build_left;
                }
            }
        } catch (...) {
            parallel::RemoveMadeDirectories(spill);
            throw;
        }
        parallel::RemoveMadeDirectories(spill);
        return out;
    }

    // Runs sql with each build side, on 1 and 18 threads: unspilled, spilling everything,
    // squeezed to the floors and spilled with loads capped at two rows.
    static void ExpectEveryWay(const std::string& sql, const std::vector<std::string>& want, Spills spills = {}) {
        SCOPED_TRACE(sql);
        for (const int side : {0, 1}) {
            const BuildSideScope scope(side);
            for (const unsigned threads : {1u, kThreads}) {
                const std::string where = "side " + std::to_string(side) + ", " + std::to_string(threads) + " threads";
                QueryOptions options;
                options.threads = threads;
                EXPECT_EQ(Rows(sql, options), want) << where;

                options.spill_everything = true;
                EXPECT_EQ(Rows(sql, options), want) << where << ", spilled";

                options.spill_everything = false;
                options.memory_limit = threads * parallel::kWorkerMinimumBytes;
                {
                    const KeptCapScope cap(0);
                    EXPECT_EQ(Rows(sql, options), want) << where << ", squeezed";
                }
                if (side == 1 ? spills.left : spills.right) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << where << ": the squeezed run should spill";

                const LoadCapScope cap(2);
                const CompiledRun run = RunCompiled(sql, threads);
                EXPECT_EQ(run.rows, want) << where << ", capped";
                EXPECT_EQ(run.joins, 1u) << where;
                EXPECT_EQ(run.built_left, side == 1) << where;
                if (spills.pieces) {
                    EXPECT_GT(run.splits, 0u) << where << ", capped";
                    EXPECT_GT(run.chunked, 0u) << where << ", capped";
                }
            }
        }
    }

    // The query's rows, sorted.
    static std::vector<std::string> Rows(const std::string& sql, const QueryOptions& options = {}) {
        const QueryResult result = db_->ExecuteSQL(sql, options);
        return RowsOf(result.schema, result.tuples);
    }

    // What the query threw, as "<code> <text>", or "" when it answered.
    static std::string ErrorOf(const std::string& sql) {
        try {
            (void)db_->ExecuteSQL(sql);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "";
    }

    // The database's plan for sql, as text.
    static std::string PlanText(const std::string& sql) {
        const auto plan = db_->MakePlanner(QueryOptions{}).PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        return test::DumpPlan(*plan);
    }

    // The left side: every 991st row, keys 0 to 599. The right: every 983rd row
    // from the 5th, keys 300 to 899. Keys 300 to 599 meet; NULL keys never do.
    static Side Left() { return SideOf("l", "b_l = 1", 0, InLeft); }
    static Side Right() { return SideOf("r", "b_r = 1", 300, InRight); }
};

std::unique_ptr<Database> ParallelOuterJoinTest::db_;
std::unique_ptr<parallel::WorkerPool> ParallelOuterJoinTest::pool_;
std::string ParallelOuterJoinTest::file_;
std::string ParallelOuterJoinTest::temp_dir_;
bool ParallelOuterJoinTest::big_loaded_ = false;

const std::string kColumns = "SELECT l.id, l.v, r.id, r.v FROM ";

TEST_F(ParallelOuterJoinTest, RightPadsTheLeft) {
    NeedBig();
    const Side l = Left();
    const Side r = Right();
    ASSERT_GT(l.rows.size(), 2000u);
    ASSERT_GT(r.rows.size(), 2000u);
    for (const bool residual : {false, true}) {
        const std::vector<std::string> want = Expected(l, r, false, true, residual);
        ASSERT_GT(want.size(), r.rows.size());
        const std::string on = " ON l.k = r.k" + std::string(residual ? " AND l.v < r.v" : "");
        // One item on the left: a LEFT join of the right side.
        ExpectEveryWay(kColumns + l.sql + " RIGHT JOIN " + r.sql + on, want);
        // Two items on the left: the hash join keeps its right side.
        ExpectEveryWay(kColumns + l.sql + " CROSS JOIN one RIGHT JOIN " + r.sql + on, want);
    }
}

TEST_F(ParallelOuterJoinTest, FullPadsBoth) {
    NeedBig();
    const Side l = Left();
    const Side r = Right();
    for (const bool residual : {false, true}) {
        const std::vector<std::string> want = Expected(l, r, true, true, residual);
        ASSERT_GT(want.size(), l.rows.size() + 1000);
        const std::string on = " ON l.k = r.k" + std::string(residual ? " AND l.v < r.v" : "");
        ExpectEveryWay(kColumns + l.sql + " FULL JOIN " + r.sql + on, want);
        // The key written the other way round, and a FULL OUTER JOIN.
        ExpectEveryWay(kColumns + l.sql + " FULL OUTER JOIN " + r.sql + " ON r.k = l.k" + (residual ? " AND l.v < r.v" : ""), want);
    }
}

TEST_F(ParallelOuterJoinTest, FullWithEmptyBuildSide) {
    // Either side empty, and either side built: every row of the other goes out padded,
    // as it probes or after the probe.
    NeedBig();
    const Side l = Left();
    const Side r = Right();
    const Side none = SideOf("r", "b_id < 0", 300, [](size_t) { return false; });
    const Side none_left = SideOf("l", "b_id < 0", 0, [](size_t) { return false; });
    ExpectEveryWay(kColumns + l.sql + " FULL JOIN " + none.sql + " ON l.k = r.k", Expected(l, none, true, true, false), {false, true, false});
    ExpectEveryWay(kColumns + none_left.sql + " FULL JOIN " + r.sql + " ON l.k = r.k", Expected(none_left, r, true, true, false), {true, false, false});
    ExpectEveryWay(kColumns + none_left.sql + " FULL JOIN " + none.sql + " ON l.k = r.k", {}, {false, false, false});
}

TEST_F(ParallelOuterJoinTest, FullAllKeysNull) {
    // Every key NULL on both sides: nothing pairs, every row goes out padded,
    // the build side's from the rows kept aside.
    NeedBig();
    const Side l = SideOf("l", "b_l = 1 AND b_k IS NULL", 0, [](size_t r) { return InLeft(r) && !KeyAt(r); });
    const Side r = SideOf("r", "b_r = 1 AND b_k IS NULL", 300, [](size_t r) { return InRight(r) && !KeyAt(r); });
    ASSERT_GT(l.rows.size(), 100u);
    ASSERT_GT(r.rows.size(), 100u);
    const std::vector<std::string> want = Expected(l, r, true, true, false);
    ASSERT_EQ(want.size(), l.rows.size() + r.rows.size());
    ExpectEveryWay(kColumns + l.sql + " FULL JOIN " + r.sql + " ON l.k = r.k", want, {true, true, false});
    // RIGHT of two items pads the left side the same way; built, the left's rows go, as nothing keeps them.
    const std::vector<std::string> right = Expected(l, r, false, true, false);
    ExpectEveryWay(kColumns + l.sql + " CROSS JOIN one RIGHT JOIN " + r.sql + " ON l.k = r.k", right, {true, false, false});
}

TEST_F(ParallelOuterJoinTest, OneSlotRightBecomesLeft) {
    // A RIGHT join of one item is that item LEFT-joined after the right side, so an
    // ON with no equality answers too, on the nested-loop join (Postgres's answer).
    const std::string sql = "SELECT * FROM a RIGHT JOIN b ON a.k < b.k";
    const std::vector<std::string> want = {"1|10|2|200", "1|10|4|400", "2|20|4|400", "3|NULL|4|400", "NULL|NULL|1|100", "NULL|NULL|1|101", "NULL|NULL|NULL|300"};
    for (const unsigned threads : {1u, kThreads}) {
        QueryOptions options;
        options.threads = threads;
        EXPECT_EQ(Rows(sql, options), want) << threads << " threads";
    }
    const std::string plan = PlanText(sql);
    EXPECT_NE(plan.find("NestedLoopJoin LEFT"), std::string::npos) << plan;
    EXPECT_LT(plan.find("SeqScan b"), plan.find("SeqScan a")) << plan;
    // b must come first, so the search finds just this order (it was WRITTEN before the search).
    const JoinOrderInfo info = db_->ExplainJoinOrder(sql);
    EXPECT_EQ(info.order, (std::vector<int>{1, 0}));
    EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL);

    // With a key it's a hash join; a term on b alone stays in the match.
    EXPECT_EQ(Rows("SELECT a.x, b.y FROM a RIGHT JOIN b ON a.k = b.k AND b.y > 100"),
              (std::vector<std::string>{"10|101", "20|200", "NULL|100", "NULL|300", "NULL|400"}));
    // A term on a alone filters a.
    EXPECT_EQ(Rows("SELECT a.x, b.y FROM a RIGHT JOIN b ON a.k = b.k AND a.x > 10"),
              (std::vector<std::string>{"20|200", "NULL|100", "NULL|101", "NULL|300", "NULL|400"}));
}

TEST_F(ParallelOuterJoinTest, MultiSlotRightNeedsAnEquality) {
    const std::string text = "0A000 RIGHT JOIN over more than one table needs an equality between its sides";
    EXPECT_EQ(ErrorOf("SELECT * FROM a JOIN c ON a.k = c.k RIGHT JOIN b ON a.k < b.k"), text);
    EXPECT_EQ(ErrorOf("SELECT * FROM a JOIN c ON a.k = c.k RIGHT JOIN b ON a.k = c.k"), text) << "an equality of one side only";
    EXPECT_EQ(ErrorOf("SELECT * FROM a CROSS JOIN one RIGHT JOIN b ON true"), text);
    EXPECT_EQ(ErrorOf("SELECT * FROM a CROSS JOIN one RIGHT JOIN b ON a.k + 0 = b.k"), text);

    // With one it answers as Postgres does.
    const std::string sql = "SELECT a.x, b.y, c.z FROM a JOIN b ON a.k = b.k RIGHT JOIN c ON c.k = b.k";
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|100|c1", "10|101|c1", "NULL|NULL|c4", "NULL|NULL|c5", "NULL|NULL|cn"}));
    const std::string plan = PlanText(sql);
    EXPECT_NE(plan.find("HashJoin RIGHT"), std::string::npos) << plan;
}

TEST_F(ParallelOuterJoinTest, FullNeedsAnEquality) {
    const std::string text = "0A000 FULL JOIN is only supported with merge-joinable or hash-joinable join conditions";
    for (const std::string on : {"a.k < b.k", "a.k = b.k OR a.x = 30", "a.x = 30", "true", "false", "a.k + 0 = b.k"}) {
        EXPECT_EQ(ErrorOf("SELECT * FROM a FULL JOIN b ON " + on), text) << on;
    }
    // A key beside other terms answers, as in Postgres.
    EXPECT_EQ(Rows("SELECT a.x, b.y FROM a FULL JOIN b ON a.k = b.k AND a.x > 10"),
              (std::vector<std::string>{"10|NULL", "20|200", "30|NULL", "NULL|100", "NULL|101", "NULL|300", "NULL|400", "NULL|NULL"}));
    EXPECT_EQ(Rows("SELECT count(*) FROM a FULL JOIN b ON true AND a.k = b.k"), (std::vector<std::string>{"7"}));
    EXPECT_NE(PlanText("SELECT * FROM a FULL JOIN b ON a.k = b.k").find("HashJoin FULL"), std::string::npos);

    // As in Postgres: nothing read needs no key, and a constant's error comes first.
    EXPECT_EQ(Rows("SELECT * FROM a FULL JOIN b ON true WHERE false"), std::vector<std::string>{});
    EXPECT_EQ(Rows("SELECT * FROM a FULL JOIN b ON true JOIN c ON false"), std::vector<std::string>{});
    EXPECT_EQ(ErrorOf("SELECT * FROM a FULL JOIN b ON 1 / 0 = 1"), "22012 division by zero");
    // An unused WITH query is only resolved, never computed, so its constant raises nothing:
    // the keyless join is refused (Postgres answers 1, a gap pinned in the harness).
    EXPECT_EQ(ErrorOf("WITH c AS (SELECT 1 FROM a FULL JOIN b ON 1 / 0 = 1) SELECT 1"), text);
    EXPECT_EQ(ErrorOf("WITH c AS (SELECT 1 FROM a FULL JOIN b ON true) SELECT 1"), text);
}

TEST_F(ParallelOuterJoinTest, CommaItemsJoinAfterAFullJoin) {
    // one, a FULL JOIN b: a FULL join of a and b, then one beside every row,
    // padded ones included; a false inner ON inside the FULL join's left side
    // empties that side only.
    EXPECT_EQ(Rows("SELECT one.x, a.x, b.y FROM one, a FULL JOIN b ON a.k = b.k WHERE b.y IS NULL OR a.x IS NULL"),
              (std::vector<std::string>{"1|30|NULL", "1|NULL|300", "1|NULL|400", "1|NULL|NULL"}));
    EXPECT_EQ(Rows("SELECT a.x, c.z, b.y FROM a JOIN c ON false FULL JOIN b ON a.k = b.k"),
              (std::vector<std::string>{"NULL|NULL|100", "NULL|NULL|101", "NULL|NULL|200", "NULL|NULL|300", "NULL|NULL|400"}));
    EXPECT_EQ(Rows("SELECT a.x, c.z, b.y FROM a JOIN c ON a.k = c.k AND c.z = 'c1' FULL JOIN b ON a.k = b.k"),
              (std::vector<std::string>{"10|c1|100", "10|c1|101", "NULL|NULL|200", "NULL|NULL|300", "NULL|NULL|400"}));
}

TEST_F(ParallelOuterJoinTest, FullUsingMergesBothSides) {
    // The merged k is a's when it isn't NULL, else b's; it reads both sides.
    EXPECT_EQ(Rows("SELECT k, x, y FROM a FULL JOIN b USING (k)"),
              (std::vector<std::string>{"1|10|100", "1|10|101", "2|20|200", "3|NULL|NULL", "4|NULL|400", "NULL|30|NULL", "NULL|NULL|300"}));
    EXPECT_EQ(Rows("SELECT k, count(*) FROM a FULL JOIN b USING (k) GROUP BY k"), (std::vector<std::string>{"1|2", "2|1", "3|1", "4|1", "NULL|2"}));
    EXPECT_EQ(Rows("SELECT k FROM a FULL JOIN b USING (k) WHERE k > 2"), (std::vector<std::string>{"3", "4"}));
    // Three FULL joins on the merged column.
    EXPECT_EQ(Rows("SELECT k, x, y, z FROM a FULL JOIN b USING (k) FULL JOIN c USING (k)").size(), 9u);
    // Over a double and a numeric, Postgres names the merged column double precision.
    EXPECT_EQ(ErrorOf("SELECT k FROM dbl FULL JOIN num USING (k) UNION SELECT d FROM dates"), "42804 UNION types double precision and date cannot be matched");
    EXPECT_EQ(Rows("SELECT k FROM dbl FULL JOIN num USING (k)"), (std::vector<std::string>{"1.5", "2.0", "3.0"}));
    // With nothing read, the merged column is still there to read.
    EXPECT_EQ(Rows("SELECT k, x FROM a FULL JOIN b USING (k) WHERE false"), std::vector<std::string>{});
    EXPECT_EQ(Rows("SELECT k FROM a FULL JOIN b USING (k) JOIN c USING (k)"), (std::vector<std::string>{"1", "1", "4"}));
}

}  // namespace
}  // namespace shilmandb
