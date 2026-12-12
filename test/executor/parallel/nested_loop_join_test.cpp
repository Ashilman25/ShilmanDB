#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/basic_operators.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/nested_loop_join.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "reference/reference.hpp"

namespace shilmandb::parallel {
namespace {

constexpr uint32_t kBigRows = 70000;  // two row groups

const char* const kWords[] = {"alpha", "beta", "", "gamma delta", "épée"};

const VType kInt{};
const VType kStr{Kind::STRING, 0, false, TypeId::VARCHAR};

// A result row: its non-decimal cells as text and its decimals as numbers.
struct Row {
    std::vector<std::string> text;
    std::vector<double> decimals;

    bool operator<(const Row& o) const { return text != o.text ? text < o.text : decimals < o.decimals; }
};

// Row i of a result, split into text cells and decimals.
Row RowOf(const QueryResult& r, size_t i) {
    Row row;
    for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) {
        const Value v = r.tuples[i].GetValue(r.schema, c);
        if (v.type_ == TypeId::DECIMAL) {
            row.decimals.push_back(v.decimal_);
        } else {
            row.text.push_back(v.ToString());
        }
    }
    return row;
}

// Exact text cells, decimals within SameResult's 1e-6 relative.
bool SameRow(const Row& x, const Row& y) {
    if (x.text != y.text || x.decimals.size() != y.decimals.size()) return false;
    for (size_t d = 0; d < x.decimals.size(); ++d) {
        const double a = x.decimals[d];
        const double b = y.decimals[d];
        if (std::abs(a - b) > 1e-6 * std::max({1.0, std::abs(a), std::abs(b)})) return false;
    }
    return true;
}

// A row as one line of text, for failure messages.
std::string Describe(const Row& row) {
    std::string out;
    for (const auto& t : row.text) out += t + " | ";
    for (double d : row.decimals) out += std::to_string(d) + " | ";
    return out;
}

// Every row of a result, sorted so results compare as multisets.
std::vector<Row> SortedRows(const QueryResult& r) {
    std::vector<Row> rows;
    rows.reserve(r.tuples.size());
    for (size_t i = 0; i < r.tuples.size(); ++i) rows.push_back(RowOf(r, i));
    std::sort(rows.begin(), rows.end());
    return rows;
}

// How got and want first differ as multisets of rows, or "" when they match.
std::string Difference(const QueryResult& got, const QueryResult& want) {
    if (got.schema.GetColumnCount() != want.schema.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
        if (got.schema.GetColumn(c).type != want.schema.GetColumn(c).type) return "column " + std::to_string(c) + " has another type";
    }
    if (got.tuples.size() != want.tuples.size()) {
        return std::to_string(got.tuples.size()) + " rows, expected " + std::to_string(want.tuples.size());
    }
    const std::vector<Row> x = SortedRows(got);
    const std::vector<Row> y = SortedRows(want);
    for (size_t i = 0; i < x.size(); ++i) {
        if (!SameRow(x[i], y[i])) return "row " + std::to_string(i) + ": got " + Describe(x[i]) + "expected " + Describe(y[i]);
    }
    return "";
}

// Signed cents as text with two decimals.
std::string Money(int64_t cents) {
    const int64_t abs = cents < 0 ? -cents : cents;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%lld.%02lld", cents < 0 ? "-" : "", static_cast<long long>(abs / 100),
                  static_cast<long long>(abs % 100));
    return buf;
}

// A batch of n integers from first, one slot, every row active.
Batch IntBatch(int64_t first, uint32_t n) {
    Batch b;
    ShapeBatch(b, {kInt});
    b.Reset(n);
    for (uint32_t i = 0; i < n; ++i) b.slots[0].I64()[i] = first + i;
    return b;
}

// What one worker saw come out of the join.
struct Seen {
    std::vector<std::pair<int64_t, int64_t>> pairs;  // (left value, right value)
    std::vector<std::string> names;                  // the right side's string per pair
    int calls{0};
};

// Reads a join output's active rows: left int, right int, right string.
void Collect(const Batch& out, Seen& seen) {
    for (uint32_t k = 0; k < out.Active(); ++k) {
        const uint32_t r = out.sel[k];
        seen.pairs.emplace_back(out.slots[0].I64()[r], out.slots[1].I64()[r]);
        seen.names.emplace_back(View(out.slots[2].StrAt(r)));
    }
}

// Rows 0..rows-1 in morsels, one batch each: slot 0
// the row, slot 1 a string of `len` bytes.
class IntTextInput : public Source {
public:
    struct Local : LocalState {
        std::vector<std::string> text;
        uint32_t first{0};
        uint32_t count{0};
        bool left{false};
    };

    IntTextInput(uint32_t rows, size_t morsels, size_t len) : rows_(rows), morsels_(morsels), len_(len) {}

    void Prepare(QueryContext&) override {}
    size_t MorselCount() const override { return morsels_; }
    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        l.first = static_cast<uint32_t>(uint64_t{rows_} * morsel / morsels_);
        l.count = static_cast<uint32_t>(uint64_t{rows_} * (morsel + 1) / morsels_) - l.first;
        l.text.assign(l.count, std::string());
        for (uint32_t i = 0; i < l.count; ++i) l.text[i] = std::string(len_, static_cast<char>('a' + (l.first + i) % 26));
        l.left = l.count > 0;
    }

    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<Local&>(local);
        if (!l.left) return false;
        l.left = false;
        ShapeBatch(out, {kInt, kStr});
        out.Reset(l.count);
        for (uint32_t i = 0; i < l.count; ++i) {
            out.slots[0].I64()[i] = l.first + i;
            out.slots[1].Str()[i] = StringRef{l.text[i].data(), static_cast<uint32_t>(l.text[i].size())};
        }
        return true;
    }

private:
    uint32_t rows_;
    size_t morsels_;
    size_t len_;
};

// Counts the rows it's given; safe from any thread.
class CountSink : public Sink {
public:
    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<LocalState>(); }
    void Consume(Batch& in, LocalState&) const override { rows.fetch_add(in.Active()); }
    void Combine(std::unique_ptr<LocalState>) override {}
    void Finalize(QueryContext&) override {}
    mutable std::atomic<uint64_t> rows{0};
};

class ParallelNestedLoopJoinTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::vector<std::string> tbl_files_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        db_file_ = TempPath(".db");
        std::filesystem::remove(db_file_);
        db_ = std::make_unique<Database>(db_file_);

        // Binding ignores table names, so every table's columns have their own names.
        std::string a;
        for (uint32_t r = 0; r < 300; ++r) {
            a += std::to_string((r * 37) % 500) + "|" + Money(static_cast<int64_t>((r * 7919) % 100000) - 50000) + "|" +
                 kWords[r % 5] + "|a-note-" + std::to_string(r) + (r % 9 == 0 ? " ünï" : "") + "\n";
        }
        Load("a", Schema({Column("a_x", ColumnType::Integer()), Column("a_m", ColumnType::Numeric(15, 2)),
                          Column("a_s", ColumnType::Varchar(16)), Column("a_n", ColumnType::Text())}),
             a);

        std::string b;
        char buf[128];
        for (uint32_t r = 0; r < 200; ++r) {
            // The trailing delimiter keeps an empty last field.
            std::snprintf(buf, sizeof(buf), "%u|%.2f|%s|\n", (r * 53) % 400, r / 4.0 - 20.5, kWords[r % 4]);
            b += buf;
        }
        Load("b", Schema({Column("b_y", ColumnType::Integer()), Column("b_f", ColumnType::Double()),
                          Column("b_t", ColumnType::Varchar(16))}),
             b);

        std::string c;
        for (uint32_t r = 0; r < 50; ++r) c += std::to_string((r * 9) % 450) + "|c-" + std::to_string(r) + "\n";
        Load("c", Schema({Column("c_z", ColumnType::Integer()), Column("c_w", ColumnType::Text())}), c);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(db_file_);
        for (const auto& f : tbl_files_) std::filesystem::remove(f);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() /
                ("shilmandb_parallel_nested_loop_join_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // Loads text into a columnar table on two threads.
    void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = TempPath("_" + name + ".tbl");
        std::ofstream(path, std::ios::binary) << text;
        tbl_files_.push_back(path);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        options.threads = 2;
        db_->LoadTable(name, schema, path, options);
    }

    // Runs sql in the given mode; threads matters only for PARALLEL.
    QueryResult Run(const std::string& sql, ExecutionMode mode, unsigned threads = 1) {
        QueryOptions options;
        options.mode = mode;
        options.threads = threads;
        return db_->ExecuteSQL(sql, options);
    }

    // Runs sql through the reference.
    QueryResult Reference(const std::string& sql) { return reference::RunQuery(*db_, sql); }

    // PARALLEL against the reference as multisets; returns the row count.
    size_t Check(const std::string& sql) {
        const QueryResult want = Reference(sql);
        EXPECT_EQ(Difference(Run(sql, ExecutionMode::PARALLEL), want), "") << sql;
        return want.tuples.size();
    }
};

TEST_F(ParallelNestedLoopJoinTest, NestedLoopMatchesReference) {
    // a.x < b.y over 300 x 200 rows, written as ON and as WHERE.
    const size_t on = Check("SELECT a_x, b_y, a_s, b_t FROM a JOIN b ON a_x < b_y");
    EXPECT_GT(on, 1000u);
    EXPECT_LT(on, 60000u);
    EXPECT_EQ(Check("SELECT * FROM a, b WHERE a_x < b_y"), on);

    // A column only the predicate reads; mixed types; strings on both sides.
    EXPECT_EQ(Check("SELECT a_x FROM a JOIN b ON a_x < b_y"), on);
    EXPECT_GT(Check("SELECT a_x, b_y, a_m, b_f, a_n FROM a, b WHERE a_m < b_f AND a_s <> b_t"), 0u);

    // No predicate: every pair, also when one side hands up no column.
    EXPECT_EQ(Check("SELECT a_x, b_y FROM a, b"), 60000u);
    size_t small_b = 0;
    for (uint32_t r = 0; r < 200; ++r) small_b += (r * 53) % 400 < 40 ? 1 : 0;
    EXPECT_EQ(Check("SELECT a_s FROM a, b WHERE b_y < 40"), 300u * small_b);

    // An empty side, on the right and on the left, with and without a predicate.
    EXPECT_EQ(Check("SELECT a_x, b_y FROM a JOIN b ON a_x < b_y WHERE b_y > 100000"), 0u);
    EXPECT_EQ(Check("SELECT a_x, b_y FROM a JOIN b ON a_x < b_y WHERE a_x > 100000"), 0u);
    EXPECT_EQ(Check("SELECT a_x, b_y FROM a, b WHERE b_y > 100000"), 0u);
    EXPECT_EQ(Check("SELECT a_x, b_y FROM a, b WHERE a_x > 100000"), 0u);

    // Two joins: the second one's left batches arrive with narrowed selections.
    EXPECT_GT(Check("SELECT a_x, b_y, c_z, c_w FROM a, b, c WHERE a_x < b_y AND b_y < c_z AND c_z < 100"), 100u);

    // A sort above the join, compared in order (the sort keys are unique).
    const std::string sorted = "SELECT a_x, b_y, a_n FROM a JOIN b ON a_x < b_y WHERE a_x + b_y > 600 ORDER BY a_n, b_y";
    const QueryResult want = Reference(sorted);
    const QueryResult got = Run(sorted, ExecutionMode::PARALLEL);
    ASSERT_EQ(got.tuples.size(), want.tuples.size());
    ASSERT_GT(got.tuples.size(), 0u);
    for (size_t i = 0; i < got.tuples.size(); ++i) {
        ASSERT_TRUE(SameRow(RowOf(got, i), RowOf(want, i))) << "row " << i;
    }
}

TEST_F(ParallelNestedLoopJoinTest, ManyMorselsOnOneSide) {
    std::string big;
    for (uint32_t r = 0; r < kBigRows; ++r) big += std::to_string(r) + "|" + kWords[r % 5] + "|\n";
    Load("big", Schema({Column("big_x", ColumnType::Integer()), Column("big_s", ColumnType::Varchar(16))}), big);
    ASSERT_EQ(db_->GetCatalog()->GetTable("big")->columnar->RowGroupCount(), 2u);

    // Five right rows; the big table on each side of the join in turn.
    const std::string sql = "SELECT big_x, b_y, big_s, b_t FROM big, b WHERE big_x + b_y > 69000 AND b_y < 10";
    const QueryResult want = Reference(sql);
    EXPECT_GT(want.tuples.size(), 4000u);
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        QueryOptions options;
        options.mode = ExecutionMode::PARALLEL;
        options.threads = 1;
        options.forced_join_order = order;
        const QueryResult got = db_->ExecuteSQL(sql, options);
        EXPECT_EQ(got.profile.join.order, order);
        EXPECT_EQ(Difference(got, want), "") << "order " << order[0] << ", " << order[1];
    }
}

TEST_F(ParallelNestedLoopJoinTest, PipelinesInDependencyOrder) {
    // A plan and what it compiled to; the pipelines point into the plan.
    struct Compiled {
        std::unique_ptr<PlanNode> root;
        PhysicalPlan physical;
    };
    QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
    const auto compile = [&](const std::string& sql) {
        Compiled c;
        Planner planner(db_->GetCatalog());
        c.root = planner.Plan(std::move(*Parser(sql).Parse()));
        c.physical = CompilePlan(*c.root, ctx);
        return c;
    };
    // Every dependency comes first, and only the last pipeline ends in the result.
    const auto check_order = [](const PhysicalPlan& plan, const std::string& sql) {
        for (size_t i = 0; i < plan.pipelines.size(); ++i) {
            const Pipeline& p = plan.pipelines[i];
            EXPECT_NE(p.source, nullptr) << sql << ", pipeline " << i;
            for (size_t d : p.depends_on) EXPECT_LT(d, i) << sql << ", pipeline " << i;
            EXPECT_EQ(p.sink == plan.result, i + 1 == plan.pipelines.size()) << sql << ", pipeline " << i;
        }
    };
    const auto has_limit_operator = [](const PhysicalPlan& plan) {
        return std::any_of(plan.operators.begin(), plan.operators.end(),
                           [](const auto& op) { return dynamic_cast<const LimitOperator*>(op.get()) != nullptr; });
    };

    // The right side's pipeline runs first, into the join's sink.
    const std::string join = "SELECT a_x, b_y FROM a JOIN b ON a_x < b_y";
    const Compiled one = compile(join);
    check_order(one.physical, join);
    ASSERT_EQ(one.physical.pipelines.size(), 2u);
    EXPECT_EQ(one.physical.pipelines[1].depends_on, std::vector<size_t>{0});

    // Two joins and a sort: both right sides, joins into the sort, then the result.
    // The LIMIT becomes the sort's top n, so no limit operator is left.
    const std::string two = "SELECT a_x, b_y, c_z FROM a, b, c WHERE a_x < b_y AND b_y < c_z ORDER BY a_x, b_y, c_z LIMIT 5";
    const Compiled sorted = compile(two);
    check_order(sorted.physical, two);
    ASSERT_EQ(sorted.physical.pipelines.size(), 4u);
    std::vector<size_t> joins_depend = sorted.physical.pipelines[2].depends_on;
    std::sort(joins_depend.begin(), joins_depend.end());
    EXPECT_EQ(joins_depend, (std::vector<size_t>{0, 1}));
    EXPECT_EQ(sorted.physical.pipelines[3].depends_on, std::vector<size_t>{2});
    EXPECT_TRUE(sorted.physical.pipelines[3].operators.empty());
    EXPECT_FALSE(has_limit_operator(sorted.physical));

    // A LIMIT with no sort stays an operator; the result's pipeline stops at it.
    const std::string limited = join + " LIMIT 5";
    Compiled cut = compile(limited);
    check_order(cut.physical, limited);
    ASSERT_TRUE(has_limit_operator(cut.physical));
    for (Pipeline& p : cut.physical.pipelines) RunPipeline(p, ctx);
    EXPECT_TRUE(cut.physical.result->Done());
    EXPECT_EQ(cut.physical.result->TakeTuples().size(), 5u);
}

TEST_F(ParallelNestedLoopJoinTest, LimitBelowAJoinEndsInABuffer) {
    // A LIMIT under the join's streaming side, as a joined derived table gives.
    // Its counter would cut the join's output short, so its pipeline ends in a buffer.
    const Schema& a = db_->GetCatalog()->GetTable("a")->schema;
    const Schema& b = db_->GetCatalog()->GetTable("b")->schema;
    std::vector<Column> joined = a.GetColumns();
    joined.insert(joined.end(), b.GetColumns().begin(), b.GetColumns().end());
    auto limit = std::make_unique<LimitPlanNode>(a, 5);
    limit->children.push_back(std::make_unique<SeqScanPlanNode>(a, "a"));
    NestedLoopJoinPlanNode join(Schema(joined), nullptr);
    join.children.push_back(std::move(limit));
    join.children.push_back(std::make_unique<SeqScanPlanNode>(b, "b"));

    // b's rows, a's rows into the buffer, then the buffer through the join.
    QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
    PhysicalPlan plan = CompilePlan(join, ctx);
    ASSERT_EQ(plan.pipelines.size(), 3u);
    std::vector<size_t> depends = plan.pipelines[2].depends_on;
    std::sort(depends.begin(), depends.end());
    EXPECT_EQ(depends, (std::vector<size_t>{0, 1}));
    const std::vector<Tuple> rows = RunPhysicalPlan(plan, ctx);

    // Five of a's rows, each with every one of b's 200.
    std::map<int32_t, int> per_a;
    for (const Tuple& t : rows) ++per_a[t.GetValue(join.output_schema, 0).integer_];
    EXPECT_EQ(rows.size(), 5u * 200u);
    EXPECT_EQ(per_a.size(), 5u);
    for (const auto& [x, n] : per_a) EXPECT_EQ(n, 200) << "a_x " << x;
}

TEST_F(ParallelNestedLoopJoinTest, CursorLivesInEachWorkersState) {
    // Every pair (no predicate): left int, then the right side's int and string.
    NestedLoopSpec spec;
    spec.left_slots = {0};
    spec.right_slots = {0, 1};
    spec.types = {kInt, kInt, kStr};
    auto made = MakeNestedLoopJoin(std::move(spec));
    Sink& sink = *made.first;
    Operator& join = *made.second;
    QueryContext ctx{nullptr, nullptr};

    // Three right rows; their strings are wiped once consumed, so the sink must copy them.
    std::vector<std::string> names = {"first", "ünï", ""};
    Batch right;
    ShapeBatch(right, {kInt, kStr});
    right.Reset(3);
    for (uint32_t i = 0; i < 3; ++i) {
        right.slots[0].I64()[i] = 100 * (i + 1);
        right.slots[1].Str()[i] = StringRef{names[i].data(), static_cast<uint32_t>(names[i].size())};
    }
    auto right_local = sink.MakeLocal();
    sink.Consume(right, *right_local);
    sink.Combine(std::move(right_local));
    sink.Combine(sink.MakeLocal());  // a worker that saw nothing
    for (std::string& s : names) std::fill(s.begin(), s.end(), '#');
    sink.Finalize(ctx);

    // Two workers take turns; a full batch needs one call per right row.
    Batch left1 = IntBatch(0, kBatchSize);
    Batch left2 = IntBatch(10000, 1000);
    // A narrowed selection: rows 5..504 of the second batch.
    for (uint32_t i = 0; i < 500; ++i) left2.sel.Data()[i] = static_cast<uint16_t>(5 + i);
    left2.sel.Resize(500);

    auto w1 = join.MakeLocal();
    auto w2 = join.MakeLocal();
    Batch out1;
    Batch out2;
    Seen seen1;
    Seen seen2;
    bool more1 = true;
    bool more2 = true;
    // A cursor two workers shared would never finish, so the loop is bounded.
    for (int guard = 0; (more1 || more2) && guard < 100; ++guard) {
        if (more1) {
            more1 = join.Execute(left1, out1, w1.get()) == OpResult::HAVE_MORE_OUTPUT;
            Collect(out1, seen1);
            ++seen1.calls;
        }
        if (more2) {
            more2 = join.Execute(left2, out2, w2.get()) == OpResult::HAVE_MORE_OUTPUT;
            Collect(out2, seen2);
            ++seen2.calls;
        }
    }
    ASSERT_FALSE(more1 || more2) << "a worker never finished its batch";
    EXPECT_EQ(seen1.calls, 3);
    EXPECT_EQ(seen2.calls, 1);  // 500 rows x 3 right rows fit one batch

    const auto expect = [](const Seen& seen, int64_t first, uint32_t n) {
        std::vector<std::pair<int64_t, int64_t>> want;
        std::vector<std::pair<int64_t, int64_t>> got = seen.pairs;
        for (uint32_t i = 0; i < n; ++i) {
            for (int64_t r = 1; r <= 3; ++r) want.emplace_back(first + i, 100 * r);
        }
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, want);
        for (size_t i = 0; i < seen.pairs.size(); ++i) {
            const int64_t r = seen.pairs[i].second;
            EXPECT_EQ(seen.names[i], r == 100 ? "first" : (r == 200 ? "ünï" : "")) << "pair " << i;
        }
    };
    expect(seen1, 0, kBatchSize);
    expect(seen2, 10005, 500);

    // The next batch on a worker starts from the first right row again.
    Batch left3 = IntBatch(-7, 2);
    Seen seen3;
    EXPECT_EQ(join.Execute(left3, out1, w1.get()), OpResult::NEED_INPUT);
    Collect(out1, seen3);
    expect(seen3, -7, 2);
}

TEST_F(ParallelNestedLoopJoinTest, EmptyRightSideGivesNothing) {
    NestedLoopSpec spec;
    spec.left_slots = {0};
    spec.right_slots = {0, 1};
    spec.types = {kInt, kInt, kStr};
    auto made = MakeNestedLoopJoin(std::move(spec));
    QueryContext ctx{nullptr, nullptr};
    made.first->Combine(made.first->MakeLocal());
    made.first->Finalize(ctx);

    Batch left = IntBatch(0, 10);
    Batch out;
    auto local = made.second->MakeLocal();
    EXPECT_EQ(made.second->Execute(left, out, local.get()), OpResult::NEED_INPUT);
    EXPECT_EQ(out.Active(), 0u);
}

TEST_F(ParallelNestedLoopJoinTest, RightSideOverTheBudgetThrows) {
    WorkerPool pool(4);
    // Joins 20 left rows with `right` rows of 8,000-byte strings under a limit; how many
    // pairs came out, or what it threw. between runs after the right side is finalized.
    const auto run = [&](unsigned threads, std::optional<size_t> limit, uint32_t right, const std::function<void(MemoryBudget*)>& between = {}) {
        std::optional<MemoryBudget> budget;
        if (limit) budget.emplace(*limit, threads);
        MemoryBudget* b = budget ? &*budget : nullptr;
        std::string error;
        uint64_t pairs = 0;
        {
            NestedLoopSpec spec;
            spec.left_slots = {0};
            spec.right_slots = {0, 1};
            spec.types = {kInt, kInt, kStr};
            auto made = MakeNestedLoopJoin(std::move(spec));
            IntTextInput right_input(right, 8, 8000);
            IntTextInput left_input(20, 2, 3);
            CountSink out;
            QueryContext ctx{nullptr, nullptr, threads, threads > 1 ? &pool : nullptr};
            ctx.budget = b;
            Pipeline right_side{&right_input, {}, made.first.get(), {}};
            Pipeline left_side{&left_input, {made.second.get()}, &out, {0}};
            try {
                RunPipeline(right_side, ctx);
                if (between) between(b);
                RunPipeline(left_side, ctx);
                if (b != nullptr) EXPECT_EQ(b->HeldBytes(), 0u) << "the right rows go once the join's pipeline ends";
            } catch (const std::exception& e) {
                error = e.what();
            }
            pairs = out.rows.load();
        }
        if (b != nullptr) EXPECT_EQ(b->HeldBytes(), 0u);
        return std::make_pair(pairs, error);
    };

    for (const unsigned threads : {1u, 4u}) {
        // 1,500 rows of about 8 KB per thread pass the floors
        // summed, so some worker passes its own; there's no shared room.
        const size_t limit = threads * kWorkerMinimumBytes;
        const uint32_t rows = threads * 1500;
        const auto over = run(threads, limit, rows);
        EXPECT_EQ(over.second, "the nested-loop join's right side needs more than the memory limit (" + std::to_string(limit) + " bytes)")
            << threads << " threads";

        // No budget never throws.
        const auto unlimited = run(threads, std::nullopt, rows);
        EXPECT_EQ(unlimited.second, "");
        EXPECT_EQ(unlimited.first, 20u * rows);

        // Rows that fit stay counted between the pipelines,
        // on the floor when there's no shared room.
        for (const size_t room : {size_t{0}, threads * kGrantBytes}) {
            bool held = false;
            const auto fits = run(threads, limit + room, 400, [&](MemoryBudget* b) { held = b->HeldBytes() > 0; });
            EXPECT_EQ(fits.second, "") << threads << " threads, room " << room;
            EXPECT_EQ(fits.first, 8000u);
            EXPECT_TRUE(held);
        }
    }
}

TEST_F(ParallelNestedLoopJoinTest, SmallRightPartsLeaveTheFloorsTogether) {
    // Four workers keep 10 rows of 8,000-byte strings each, one floor grant apiece.
    // With one grant of shared room, one part could move alone; pooled, they share it,
    // so every floor is free for the next pipeline. With just floors, each part stays.
    constexpr unsigned kWorkers = 4;
    constexpr uint32_t kPerWorker = 10;
    for (const size_t room : {kGrantBytes, size_t{0}}) {
        MemoryBudget budget(kWorkers * kWorkerMinimumBytes + room, kWorkers);
        {
            NestedLoopSpec spec;
            spec.left_slots = {0};
            spec.right_slots = {0, 1};
            spec.types = {kInt, kInt, kStr};
            auto made = MakeNestedLoopJoin(std::move(spec));
            QueryContext ctx{nullptr, nullptr, kWorkers};
            ctx.budget = &budget;
            const IntTextInput right(kWorkers * kPerWorker, kWorkers, 8000);
            for (unsigned w = 0; w < kWorkers; ++w) {
                auto local = made.first->MakeWorkerLocal(ctx, w);
                auto in = right.MakeLocal();
                right.StartMorsel(w, *in);
                Batch b;
                while (right.NextBatch(*in, b)) made.first->Consume(b, *local);
                made.first->Combine(std::move(local));
            }
            made.first->Finalize(ctx);
            if (room > 0) {
                EXPECT_EQ(budget.HeldBytes(), kGrantBytes) << "one grant for every part's rows";
                std::vector<MemoryReservation> next;
                for (unsigned w = 0; w < kWorkers; ++w) {
                    next.emplace_back(&budget, w);
                    EXPECT_TRUE(next.back().Grow(kWorkerMinimumBytes)) << "worker " << w << "'s floor is free";
                }
            } else {
                EXPECT_EQ(budget.HeldBytes(), kWorkers * kGrantBytes) << "each part keeps its floor grant";
            }

            // The join still pairs every right row.
            CountSink out;
            IntTextInput left(20, 2, 3);
            Pipeline left_side{&left, {made.second.get()}, &out, {0}};
            RunPipeline(left_side, ctx);
            EXPECT_EQ(out.rows.load(), 20u * kWorkers * kPerWorker) << "room " << room;
            EXPECT_EQ(budget.HeldBytes(), 0u) << "the right rows go once the join's pipeline ends";
        }
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
}

TEST_F(ParallelNestedLoopJoinTest, HashBuildBelowLeavesTheRightSideItsFloor) {
    // One thread, with its floor as the limit.
    // l joins r by key in a hash join, then n in a nested-loop join.
    // The hash build (about 3 MiB) finishes before the right side (about 6 MiB)
    // is collected. Kept on the floor, the build would leave the right side 5 MiB,
    // and the query would throw. It spills instead, and the query answers.
    std::string l;
    std::string r;
    std::string n;
    for (uint32_t i = 0; i < 2000; ++i) l += std::to_string(i) + "|" + std::to_string(i % 100) + "\n";
    for (uint32_t i = 0; i < 1000; ++i) r += std::to_string(2 * i) + "|r" + std::to_string(i) + std::string(3000, static_cast<char>('a' + i % 26)) + "\n";
    for (uint32_t i = 0; i < 2000; ++i) n += std::to_string(i % 500 == 0 ? 1000 : -1) + "|n" + std::to_string(i) + std::string(3000, static_cast<char>('a' + i % 26)) + "\n";
    Load("l", Schema({Column("l_k", ColumnType::Integer()), Column("l_x", ColumnType::Integer())}), l);
    Load("r", Schema({Column("r_k", ColumnType::Integer()), Column("r_s", ColumnType::Text())}), r);
    Load("n", Schema({Column("n_y", ColumnType::Integer()), Column("n_t", ColumnType::Text())}), n);

    // Forced order l, r, n; r is smaller, so it builds.
    // Each even l_k under 2,000 meets r once, then four n rows (n_y = 1000).
    const std::string sql = "SELECT l_k, n_y FROM l, r, n WHERE l_k = r_k AND l_x < n_y AND r_s <> n_t";
    QueryOptions options;
    options.mode = ExecutionMode::PARALLEL;
    options.threads = 1;
    options.forced_join_order = std::vector<int>{0, 1, 2};
    const QueryResult want = db_->ExecuteSQL(sql, options);
    std::vector<std::pair<int64_t, int64_t>> pairs;
    for (uint32_t i = 0; i < want.tuples.size(); ++i) pairs.emplace_back(want.tuples[i].GetValue(want.schema, 0).integer_, want.tuples[i].GetValue(want.schema, 1).integer_);
    std::sort(pairs.begin(), pairs.end());
    ASSERT_EQ(pairs.size(), 1000u * 4);
    for (size_t i = 0; i < pairs.size(); ++i) ASSERT_EQ(pairs[i], std::make_pair(static_cast<int64_t>(i / 4 * 2), int64_t{1000})) << "row " << i;

    options.memory_limit = kWorkerMinimumBytes;
    QueryResult got;
    std::string error;
    try {
        got = db_->ExecuteSQL(sql, options);
    } catch (const std::exception& e) {
        error = e.what();
    }
    ASSERT_EQ(error, "") << "a build kept on the floor left the right side too little room";
    EXPECT_EQ(got.profile.join.order, *options.forced_join_order);
    EXPECT_EQ(Difference(got, want), "");
    const ParallelQueryStats stats = db_->LastParallelStats();
    EXPECT_GT(stats.spill_files, 0u) << "the build went to disk instead";
    EXPECT_LE(stats.peak_tracked_bytes, kWorkerMinimumBytes);
    std::error_code ec;
    EXPECT_TRUE(!std::filesystem::exists(db_->GetTempDirectory(), ec) || std::filesystem::is_empty(db_->GetTempDirectory(), ec));
}

TEST_F(ParallelNestedLoopJoinTest, OnlyANestedLoopJoinOrSpillingEverythingStopsKeeping) {
    // The context after compiling sql; spill_everything is set first.
    const auto compiled = [&](const std::string& sql, bool spill_everything) {
        QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
        ctx.spill_everything = spill_everything;
        Planner planner(db_->GetCatalog());
        const std::unique_ptr<PlanNode> root = planner.Plan(std::move(*Parser(sql).Parse()));
        (void)CompilePlan(*root, ctx);
        return ctx;
    };
    const std::string hash = "SELECT a_x, b_y FROM a JOIN b ON a_x = b_y";
    const std::string loop = "SELECT a_x, b_y FROM a JOIN b ON a_x < b_y";
    const std::string both = "SELECT a_x, b_y, c_z FROM a, b, c WHERE a_x = b_y AND b_y < c_z";
    EXPECT_FALSE(compiled(hash, false).nested_loop_join);
    EXPECT_TRUE(compiled(hash, false).MayKeepOnFloors());
    EXPECT_FALSE(compiled(hash, true).MayKeepOnFloors());
    EXPECT_TRUE(compiled(loop, false).nested_loop_join);
    EXPECT_FALSE(compiled(loop, false).MayKeepOnFloors());
    EXPECT_TRUE(compiled(both, false).nested_loop_join);
    EXPECT_FALSE(compiled(both, false).MayKeepOnFloors());
}

// A column reference bound to candidate column c.
std::unique_ptr<Expression> RefTo(uint32_t c) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = "c" + std::to_string(c);
    ref->bound_index = c;
    return ref;
}

// left < right.
std::unique_ptr<Expression> Less(std::unique_ptr<Expression> left, std::unique_ptr<Expression> right) {
    auto e = std::make_unique<BinaryOp>();
    e->op = BinaryOp::Op::LT;
    e->left = std::move(left);
    e->right = std::move(right);
    return e;
}

TEST_F(ParallelNestedLoopJoinTest, NullPredicateDoesNotPair) {
    // Hand-fed: left x, one NULL with 1 behind it. Right rows k, v and s,
    // v and s NULL in turn, values behind the flags that would pass if read.
    // Candidates: x, k, v, s.
    struct Right {
        int64_t k;
        std::optional<int64_t> v;
        int64_t v_behind;
        std::optional<std::string> s;
    };
    const std::vector<Right> right = {{0, 4, 0, "a"},  {1, std::nullopt, 100, "b"}, {2, -1, 0, std::nullopt}, {3, std::nullopt, -100, "d"},
                                      {4, 2, 0, "e"},  {5, 6, 0, std::nullopt},     {6, std::nullopt, 7, "g"},  {7, 0, 0, "h"}};
    const std::vector<std::optional<int64_t>> left = {0, 1, std::nullopt, 3, 5};
    const std::string junk = "junk";

    InputLayout cand;
    cand.slot_of_column = {0, 1, 2, 3};
    cand.slot_types = {kInt, kInt, kInt, kStr};
    cand.slot_precision = {0, 0, 0, 0};
    cand.slot_nullable = {1, 1, 1, 1};

    // A candidate pair as (x, k, v or NULL, s or NULL).
    using Pair = std::tuple<std::optional<int64_t>, int64_t, std::optional<int64_t>, std::optional<std::string>>;
    const auto run = [&](std::unique_ptr<Expression> predicate) {
        NestedLoopSpec spec;
        spec.left_slots = {0};
        spec.right_slots = {0, 1, 2};
        spec.types = {kInt, kInt, kInt, kStr};
        spec.predicate = CompiledExpr::Compile(*predicate, cand);
        auto made = MakeNestedLoopJoin(std::move(spec));
        QueryContext ctx{nullptr, nullptr};
        Batch r;
        ShapeBatch(r, {kInt, kInt, kStr});
        r.Reset(static_cast<uint32_t>(right.size()));
        uint8_t* v_nulls = r.slots[1].MutableNulls();
        uint8_t* s_nulls = r.slots[2].MutableNulls();
        for (size_t i = 0; i < right.size(); ++i) {
            r.slots[0].I64()[i] = right[i].k;
            r.slots[1].I64()[i] = right[i].v.value_or(right[i].v_behind);
            v_nulls[i] = right[i].v ? 0 : 1;
            const std::string& s = right[i].s ? *right[i].s : junk;
            r.slots[2].Str()[i] = StringRef{s.data(), static_cast<uint32_t>(s.size())};
            s_nulls[i] = right[i].s ? 0 : 1;
        }
        auto sink_local = made.first->MakeLocal();
        made.first->Consume(r, *sink_local);
        made.first->Combine(std::move(sink_local));
        made.first->Finalize(ctx);

        Batch l;
        ShapeBatch(l, {kInt});
        l.Reset(static_cast<uint32_t>(left.size()));
        uint8_t* x_nulls = l.slots[0].MutableNulls();
        for (size_t i = 0; i < left.size(); ++i) {
            l.slots[0].I64()[i] = left[i].value_or(1);
            x_nulls[i] = left[i] ? 0 : 1;
        }
        auto local = made.second->MakeLocal();
        std::vector<Pair> got;
        Batch out;
        for (OpResult result = OpResult::HAVE_MORE_OUTPUT; result == OpResult::HAVE_MORE_OUTPUT;) {
            result = made.second->Execute(l, out, local.get());
            for (uint32_t k = 0; k < out.Active(); ++k) {
                const uint32_t i = out.sel[k];
                const auto value = [&](size_t slot) {
                    return out.slots[slot].IsNullAt(i) ? std::nullopt : std::optional<int64_t>(out.slots[slot].I64()[i]);
                };
                const std::optional<std::string> s =
                    out.slots[3].IsNullAt(i) ? std::nullopt : std::optional<std::string>(std::string(View(out.slots[3].StrAt(i))));
                got.emplace_back(value(0), out.slots[1].I64()[i], value(2), s);
            }
        }
        std::sort(got.begin(), got.end());
        return got;
    };
    // Every pair whose test is TRUE, written by hand; NULL is never TRUE.
    const auto pairs = [&](const std::function<std::optional<bool>(const std::optional<int64_t>&, const Right&)>& test) {
        std::vector<Pair> want;
        for (const auto& x : left) {
            for (const Right& r : right) {
                if (test(x, r) == std::optional<bool>(true)) want.emplace_back(x, r.k, r.v, r.s);
            }
        }
        std::sort(want.begin(), want.end());
        return want;
    };
    const auto less = [](const std::optional<int64_t>& a, const std::optional<int64_t>& b) -> std::optional<bool> {
        if (!a || !b) return std::nullopt;
        return *a < *b;
    };

    // x < v: a NULL on either side never pairs.
    const auto x_below_v = pairs([&](const std::optional<int64_t>& x, const Right& r) { return less(x, r.v); });
    EXPECT_EQ(run(Less(RefTo(0), RefTo(2))), x_below_v);
    EXPECT_FALSE(x_below_v.empty());

    // NOT (x < v): still NULL, so still no pair, whatever sits behind the flags.
    auto negated = std::make_unique<UnaryOp>();
    negated->op = UnaryOp::Op::NOT;
    negated->operand = Less(RefTo(0), RefTo(2));
    const auto not_below = pairs([&](const std::optional<int64_t>& x, const Right& r) -> std::optional<bool> {
        const std::optional<bool> b = less(x, r.v);
        if (!b) return std::nullopt;
        return !*b;
    });
    EXPECT_EQ(run(std::move(negated)), not_below);
    EXPECT_EQ(x_below_v.size() + not_below.size(), 4u * 5u) << "only the 4 non-NULL x times the 5 non-NULL v pair either way";

    // v IS NULL pairs exactly the NULL rows; their flags come through the right store.
    auto is_null = std::make_unique<NullTest>();
    is_null->operand = RefTo(2);
    EXPECT_EQ(run(std::move(is_null)), pairs([](const std::optional<int64_t>&, const Right& r) { return std::optional<bool>(!r.v); }));

    // x < k reads no NULL, and the right side's NULLs come out unchanged.
    const auto x_below_k = pairs([&](const std::optional<int64_t>& x, const Right& r) { return less(x, r.k); });
    EXPECT_EQ(run(Less(RefTo(0), RefTo(1))), x_below_k);
    EXPECT_TRUE(std::any_of(x_below_k.begin(), x_below_k.end(), [](const Pair& p) { return !std::get<3>(p); }));

    // Through SQL at 1 and 18 threads, in both join orders. With a NULL beside
    // the test a pair is TRUE, FALSE or NULL; only TRUE pairs.
    std::vector<std::pair<int64_t, int64_t>> below;
    std::vector<std::pair<int64_t, int64_t>> not_below_sql;
    for (uint32_t ra = 0; ra < 300; ++ra) {
        for (uint32_t rb = 0; rb < 200; ++rb) {
            const int64_t x = (ra * 37) % 500;
            const int64_t y = (rb * 53) % 400;
            (x < y ? below : not_below_sql).emplace_back(x, y);
        }
    }
    std::sort(below.begin(), below.end());
    std::sort(not_below_sql.begin(), not_below_sql.end());
    const std::vector<std::pair<int64_t, int64_t>> none;
    const std::vector<std::pair<std::string, const std::vector<std::pair<int64_t, int64_t>>*>> queries = {
        {"SELECT a_x, b_y FROM a JOIN b ON (a_x < b_y) OR NULL", &below},
        {"SELECT a_x, b_y FROM a JOIN b ON NOT ((a_x < b_y) OR NULL)", &none},
        {"SELECT a_x, b_y FROM a JOIN b ON NOT ((a_x < b_y) AND NULL)", &not_below_sql},
        {"SELECT a_x, b_y FROM a, b WHERE NOT ((a_x < b_y) AND NULL)", &not_below_sql},
    };
    for (const auto& [sql, want] : queries) {
        for (const unsigned threads : {1u, 18u}) {
            for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
                QueryOptions options;
                options.threads = threads;
                options.forced_join_order = order;
                const QueryResult got = db_->ExecuteSQL(sql, options);
                std::vector<std::pair<int64_t, int64_t>> rows;
                for (const Tuple& t : got.tuples) rows.emplace_back(t.GetValue(got.schema, 0).integer_, t.GetValue(got.schema, 1).integer_);
                std::sort(rows.begin(), rows.end());
                EXPECT_EQ(rows, *want) << sql << ", " << threads << " threads, order " << order[0];
            }
        }
    }

    // The right rows' NULL flags count against the budget, a byte a row per column
    // keeping them. 500,000 rows of two integers take 8,000,000 bytes, inside one
    // 8 MiB floor; with flags, 8,500,000.
    for (const bool with_nulls : {false, true}) {
        MemoryBudget budget(kWorkerMinimumBytes, 1);
        std::string error;
        {
            NestedLoopSpec spec;
            spec.left_slots = {0};
            spec.right_slots = {0, 1};
            spec.types = {kInt, kInt, kInt};
            auto made = MakeNestedLoopJoin(std::move(spec));
            QueryContext ctx{nullptr, nullptr};
            ctx.budget = &budget;
            auto local = made.first->MakeWorkerLocal(ctx, 0);
            Batch b;
            ShapeBatch(b, {kInt, kInt});
            try {
                for (uint32_t at = 0; at < 500000; at += kBatchSize) {
                    const uint32_t n = std::min<uint32_t>(kBatchSize, 500000 - at);
                    b.Reset(n);
                    for (uint32_t i = 0; i < n; ++i) {
                        b.slots[0].I64()[i] = at + i;
                        b.slots[1].I64()[i] = at + i;
                    }
                    if (with_nulls) b.slots[1].MutableNulls()[0] = 1;
                    made.first->Consume(b, *local);
                }
            } catch (const std::exception& e) {
                error = e.what();
            }
        }
        EXPECT_EQ(error, with_nulls ? "the nested-loop join's right side needs more than the memory limit (" + std::to_string(kWorkerMinimumBytes) + " bytes)" : "");
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
}

TEST_F(ParallelNestedLoopJoinTest, LeftPadsUnmatchedAndEmptyRight) {
    // Hand-fed: left x, one NULL; right k. Pairs where x < k, then each
    // left row no pair passed goes out once with a NULL k. A NULL test
    // is no pair, and with no right row at all every left row is padded.
    using Out = std::pair<std::optional<int64_t>, std::optional<int64_t>>;
    InputLayout cand;
    cand.slot_of_column = {0, 1};
    cand.slot_types = {kInt, kInt};
    cand.slot_precision = {0, 0};
    cand.slot_nullable = {1, 1};
    const auto run = [&](const std::vector<int64_t>& right, const std::vector<std::optional<int64_t>>& left, bool predicate, int* calls) {
        NestedLoopSpec spec;
        spec.left_slots = {0};
        spec.right_slots = {0};
        spec.types = {kInt, kInt};
        if (predicate) spec.predicate = CompiledExpr::Compile(*Less(RefTo(0), RefTo(1)), cand);
        spec.left_outer = true;
        auto made = MakeNestedLoopJoin(std::move(spec));
        QueryContext ctx{nullptr, nullptr};
        Batch r = IntBatch(0, static_cast<uint32_t>(right.size()));
        for (size_t i = 0; i < right.size(); ++i) r.slots[0].I64()[i] = right[i];
        auto sink_local = made.first->MakeLocal();
        if (!right.empty()) made.first->Consume(r, *sink_local);
        made.first->Combine(std::move(sink_local));
        made.first->Finalize(ctx);

        Batch l = IntBatch(0, static_cast<uint32_t>(left.size()));
        uint8_t* nulls = l.slots[0].MutableNulls();
        for (size_t i = 0; i < left.size(); ++i) {
            l.slots[0].I64()[i] = left[i].value_or(1);
            nulls[i] = left[i] ? 0 : 1;
        }
        auto local = made.second->MakeLocal();
        std::vector<Out> got;
        Batch out;
        for (OpResult result = OpResult::HAVE_MORE_OUTPUT; result == OpResult::HAVE_MORE_OUTPUT;) {
            result = made.second->Execute(l, out, local.get());
            ++*calls;
            for (uint32_t k = 0; k < out.Active(); ++k) {
                const uint32_t i = out.sel[k];
                const auto cell = [&](size_t s) { return out.slots[s].IsNullAt(i) ? std::nullopt : std::optional<int64_t>(out.slots[s].I64()[i]); };
                got.emplace_back(cell(0), cell(1));
            }
        }
        std::sort(got.begin(), got.end());
        return got;
    };
    // Every pair whose test is TRUE, then each left row with none beside a NULL.
    const auto expected = [](const std::vector<int64_t>& right, const std::vector<std::optional<int64_t>>& left, bool predicate) {
        std::vector<Out> want;
        for (const auto& x : left) {
            size_t kept = 0;
            for (const int64_t k : right) {
                if (predicate && !(x && *x < k)) continue;
                want.emplace_back(x, k);
                ++kept;
            }
            if (kept == 0) want.emplace_back(x, std::nullopt);
        }
        std::sort(want.begin(), want.end());
        return want;
    };

    const std::vector<int64_t> right = {3, 5, 10};
    const std::vector<std::optional<int64_t>> left = {0, 4, 7, 12, std::nullopt};
    for (const bool predicate : {true, false}) {
        int calls = 0;
        EXPECT_EQ(run(right, left, predicate, &calls), expected(right, left, predicate)) << "predicate " << predicate;
        // Without a predicate every left row pairs, so nothing is padded.
        EXPECT_EQ(calls, predicate ? 2 : 1) << "the pairs, then the padded rows";
        calls = 0;
        const auto all_padded = run({}, left, predicate, &calls);
        EXPECT_EQ(all_padded, expected({}, left, predicate));
        EXPECT_EQ(all_padded.size(), left.size());
        EXPECT_EQ(calls, 1);
    }

    // A full left batch against 4 right rows: a block of pairs per right row,
    // then the 1,048 rows no right row passed.
    std::vector<std::optional<int64_t>> full;
    for (int64_t x = 0; x < kBatchSize; ++x) full.emplace_back(x);
    int calls = 0;
    const auto got = run({3, 5, 10, 1000}, full, true, &calls);
    EXPECT_EQ(got, expected({3, 5, 10, 1000}, full, true));
    EXPECT_EQ(got.size(), 1018u + 1048u);
    EXPECT_EQ(calls, 5);

    // Through SQL at 1 and 18 threads, against the rows SetUp writes.
    std::vector<std::pair<int64_t, std::optional<int64_t>>> want;
    std::vector<std::pair<int64_t, std::optional<int64_t>>> want_empty;
    for (uint32_t ra = 0; ra < 300; ++ra) {
        const int64_t x = (ra * 37) % 500;
        size_t kept = 0;
        for (uint32_t rb = 0; rb < 200; ++rb) {
            const int64_t y = (rb * 53) % 400;
            if (x >= y) continue;
            want.emplace_back(x, y);
            ++kept;
        }
        if (kept == 0) want.emplace_back(x, std::nullopt);
        want_empty.emplace_back(x, std::nullopt);
    }
    std::sort(want.begin(), want.end());
    std::sort(want_empty.begin(), want_empty.end());
    ASSERT_LT(want.size(), 60000u);

    // Two row groups on the left, so two workers run it.
    std::string big;
    for (uint32_t r = 0; r < kBigRows; ++r) big += std::to_string(r) + "|\n";
    Load("big", Schema({Column("big_x", ColumnType::Integer())}), big);
    std::vector<std::pair<int64_t, std::optional<int64_t>>> want_big;
    for (int64_t x = 0; x < kBigRows; ++x) {
        size_t kept = 0;
        for (uint32_t r = 0; r < 50; ++r) {
            const int64_t z = (r * 9) % 450;
            if (x >= z) continue;
            want_big.emplace_back(x, z);
            ++kept;
        }
        if (kept == 0) want_big.emplace_back(x, std::nullopt);
    }
    std::sort(want_big.begin(), want_big.end());

    const std::vector<std::pair<std::string, const std::vector<std::pair<int64_t, std::optional<int64_t>>>*>> queries = {
        {"SELECT a_x, b_y FROM a LEFT JOIN b ON a_x < b_y", &want},
        // The right-only term filters b's scan, leaving it empty.
        {"SELECT a_x, b_y FROM a LEFT JOIN b ON a_x < b_y AND b_y > 100000", &want_empty},
        {"SELECT big_x, c_z FROM big LEFT JOIN c ON big_x < c_z", &want_big},
    };
    for (const auto& [sql, expect] : queries) {
        for (const unsigned threads : {1u, 18u}) {
            QueryOptions options;
            options.threads = threads;
            const QueryResult result = db_->ExecuteSQL(sql, options);
            std::vector<std::pair<int64_t, std::optional<int64_t>>> rows;
            for (const Tuple& t : result.tuples) {
                rows.emplace_back(t.GetValue(result.schema, 0).integer_,
                                  t.IsNull(1) ? std::nullopt : std::optional<int64_t>(t.GetValue(result.schema, 1).integer_));
            }
            std::sort(rows.begin(), rows.end());
            EXPECT_EQ(rows, *expect) << sql << ", " << threads << " threads";
        }
    }
}

}  // namespace
}  // namespace shilmandb::parallel
