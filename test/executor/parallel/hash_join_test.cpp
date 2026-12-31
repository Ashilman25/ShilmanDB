#include <gtest/gtest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "engine/database.hpp"
#include "executor/parallel/basic_operators.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/hash_aggregate.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "integration/tpch_sqlite_answers.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "reference/reference.hpp"
#include "tpch/tpch_workload.hpp"

namespace shilmandb::parallel {
namespace {

constexpr uint32_t kBigRows = 70000;  // two row groups, so two morsels

const char* const kWords[] = {"alpha", "beta", "", "gamma delta", "épée"};

const VType kInt{};
const VType kStr{Kind::STRING, 0, false, TypeId::VARCHAR};

// Runs fn and returns what it threw, or "" if it didn't throw.
template <typename Fn>
std::string ErrorOf(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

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

// How two sorted row lists first differ, or "" when they match.
std::string RowsDifference(const std::vector<Row>& x, const std::vector<Row>& y) {
    if (x.size() != y.size()) return std::to_string(x.size()) + " rows, expected " + std::to_string(y.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (!SameRow(x[i], y[i])) return "row " + std::to_string(i) + ": got " + Describe(x[i]) + "expected " + Describe(y[i]);
    }
    return "";
}

// How got and want first differ as multisets of rows, or "" when they match.
std::string Difference(const QueryResult& got, const QueryResult& want) {
    if (got.schema.GetColumnCount() != want.schema.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
        if (got.schema.GetColumn(c).type != want.schema.GetColumn(c).type) return "column " + std::to_string(c) + " has another type";
    }
    return RowsDifference(SortedRows(got), SortedRows(want));
}

// Signed cents as text with two decimals.
std::string Money(int64_t cents) {
    const int64_t abs = cents < 0 ? -cents : cents;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%lld.%02lld", cents < 0 ? "-" : "", static_cast<long long>(abs / 100),
                  static_cast<long long>(abs % 100));
    return buf;
}

// An 8,000-byte string ending in multibyte text; the filler changes with r.
std::string BigText(uint32_t r) {
    return std::string(7994, static_cast<char>('a' + r % 26)) + "épée";
}

// A column reference bound to plan column c.
std::unique_ptr<CompiledExpr> Col(uint32_t c, const InputLayout& in) {
    ColumnRef ref;
    ref.column_name = "c" + std::to_string(c);
    ref.bound_index = c;
    return CompiledExpr::Compile(ref, in);
}

// A layout where column k sits in slot k.
InputLayout LayoutOf(const std::vector<VType>& types) {
    InputLayout in;
    for (size_t k = 0; k < types.size(); ++k) in.slot_of_column.push_back(static_cast<int>(k));
    in.slot_types = types;
    in.slot_precision.assign(types.size(), 0);
    return in;
}

// A string the batch points at; the caller keeps it alive.
StringRef Ref(const std::string& s) {
    return StringRef{s.data(), static_cast<uint32_t>(s.size())};
}

// How a hand-fed batch holds its strings: plain, one dictionary entry per row,
// or shared entries (each distinct string once, after one no row uses).
enum class Coding { PLAIN, ENTRY_PER_ROW, SHARED_ENTRIES };

// Points slot's rows at strs in the given coding; entries backs a dictionary.
void FillStrings(Vector& slot, const std::vector<std::string>& strs, Coding coding, std::vector<StringRef>& entries) {
    entries.clear();
    if (coding == Coding::PLAIN) {
        for (size_t i = 0; i < strs.size(); ++i) slot.Str()[i] = Ref(strs[i]);
        return;
    }
    if (coding == Coding::SHARED_ENTRIES) entries.push_back(StringRef{"never used", 10});
    std::map<std::string, uint32_t> code_of;
    for (size_t i = 0; i < strs.size(); ++i) {
        const auto found = code_of.find(strs[i]);
        if (coding == Coding::SHARED_ENTRIES && found != code_of.end()) {
            slot.Codes()[i] = found->second;
            continue;
        }
        code_of[strs[i]] = static_cast<uint32_t>(entries.size());
        slot.Codes()[i] = static_cast<uint32_t>(entries.size());
        entries.push_back(Ref(strs[i]));
    }
    slot.SetDictionary(&entries);
}

// The topmost hash join of a plan, or nullptr.
HashJoinPlanNode* TopHashJoin(PlanNode* node) {
    if (node->type == PlanNodeType::HASH_JOIN) return static_cast<HashJoinPlanNode*>(node);
    for (auto& child : node->children) {
        if (auto* found = TopHashJoin(child.get())) return found;
    }
    return nullptr;
}

// a = b over two of the schema's columns, bound to them by index and id.
std::unique_ptr<Expression> BoundEquality(const Schema& schema, const std::string& a, const std::string& b) {
    const auto ref = [&](const std::string& name) {
        auto col = std::make_unique<ColumnRef>();
        col->column_name = name;
        for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
            if (schema.GetColumn(i).name != name) continue;
            col->column_id = schema.GetColumn(i).id;
            col->bound_index = i;
        }
        return col;
    };
    auto eq = std::make_unique<BinaryOp>();
    eq->op = BinaryOp::Op::EQ;
    eq->left = ref(a);
    eq->right = ref(b);
    return eq;
}

// True when a scan of table sits somewhere under node.
bool Holds(const PlanNode& node, const std::string& table) {
    if (node.type == PlanNodeType::SEQ_SCAN && static_cast<const SeqScanPlanNode&>(node).table_name == table) return true;
    return std::any_of(node.children.begin(), node.children.end(), [&](const auto& c) { return Holds(*c, table); });
}

// A hand-fed join over int keys. Build slots: key, payload; probe slots: key, value.
// The output is the probe value, then the payload, when the right side builds.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> IntJoin(bool build_left) {
    const InputLayout two = LayoutOf({kInt, kInt});
    JoinSpec spec;
    spec.build_key = Col(0, two);
    spec.probe_key = Col(0, two);
    spec.build_payload = {1};
    spec.probe_slots = {1};
    spec.types = {kInt, kInt};
    spec.build_left = build_left;
    return MakeHashJoin(std::move(spec));
}

// A batch of (key, value) rows, every row active.
Batch PairBatch(const std::vector<std::pair<int64_t, int64_t>>& rows) {
    Batch b;
    ShapeBatch(b, {kInt, kInt});
    b.Reset(static_cast<uint32_t>(rows.size()));
    for (size_t i = 0; i < rows.size(); ++i) {
        b.slots[0].I64()[i] = rows[i].first;
        b.slots[1].I64()[i] = rows[i].second;
    }
    return b;
}

// Runs one probe batch through the join until it asks for input.
// Returns (slot 0, slot 1) of every output row; counts the calls.
std::vector<std::pair<int64_t, int64_t>> Drain(Operator& op, Batch& in, LocalState* local, int* calls = nullptr,
                                               std::vector<uint32_t>* sizes = nullptr) {
    std::vector<std::pair<int64_t, int64_t>> got;
    Batch out;
    for (int guard = 0; guard < 100000; ++guard) {
        const OpResult result = op.Execute(in, out, local);
        if (calls != nullptr) ++*calls;
        if (sizes != nullptr) sizes->push_back(out.Active());
        for (uint32_t k = 0; k < out.Active(); ++k) {
            const uint32_t r = out.sel[k];
            got.emplace_back(out.slots[0].I64()[r], out.slots[1].I64()[r]);
        }
        if (result == OpResult::NEED_INPUT) return got;
    }
    ADD_FAILURE() << "the join never asked for input";
    return got;
}

class ParallelHashJoinTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::vector<std::string> extra_files_;
    std::unique_ptr<Database> db_;

    // Key k in 1..50 has k copies in l and 51 - k in r.
    // Keys 51..60 are only in l, 61..75 only in r.
    struct LRow {
        int64_t k, j, m, v;
        std::string s;
    };
    struct RRow {
        int64_t k, j, y, cents;
        std::string t;
    };
    std::vector<LRow> l_rows_;
    std::vector<RRow> r_rows_;

    void SetUp() override {
        db_file_ = TempPath(".db");
        std::filesystem::remove(db_file_);
        db_ = std::make_unique<Database>(db_file_);

        for (int64_t k = 1; k <= 60; ++k) {
            const int64_t copies = k <= 50 ? k : 1;
            for (int64_t c = 0; c < copies; ++c) l_rows_.push_back({k, (k * 100 + c) % 3, c % 4, k * 100 + c, kWords[(k + c) % 5]});
        }
        for (int64_t k = 1; k <= 75; ++k) {
            if (k > 50 && k <= 60) continue;
            const int64_t copies = k <= 50 ? 51 - k : 1;
            for (int64_t c = 0; c < copies; ++c) {
                r_rows_.push_back({k, c % 3, k * 100 + 20 - c, k * 1000 + c * 7 - 30000,
                                   "t" + std::to_string(k) + "-" + std::to_string(c) + (c % 3 == 0 ? " ünï" : "")});
            }
        }
        // Scatter the keys, so equal keys don't sit together.
        std::vector<LRow> l_scattered;
        for (size_t i = 0; i < l_rows_.size(); ++i) l_scattered.push_back(l_rows_[(i * 37) % l_rows_.size()]);
        std::string l;
        for (const LRow& r : l_scattered) {
            l += std::to_string(r.k) + "|" + std::to_string(r.j) + "|" + std::to_string(r.m) + "|" + std::to_string(r.v) + "|" + r.s + "|\n";
        }
        Load("l", Schema({Column("l_k", ColumnType::Integer()), Column("l_j", ColumnType::Integer()), Column("l_m", ColumnType::Integer()),
                          Column("l_v", ColumnType::Integer()), Column("l_s", ColumnType::Varchar(16))}),
             l);
        std::string r;
        for (const RRow& x : r_rows_) {
            r += std::to_string(x.k) + "|" + std::to_string(x.j) + "|" + std::to_string(x.y) + "|" + Money(x.cents) + "|" + x.t + "|\n";
        }
        Load("r", Schema({Column("r_k", ColumnType::Integer()), Column("r_j", ColumnType::Integer()), Column("r_y", ColumnType::Integer()),
                          Column("r_w", ColumnType::Numeric(15, 2)), Column("r_t", ColumnType::Text())}),
             r);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(db_file_);
        for (const auto& f : extra_files_) std::filesystem::remove(f);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() /
                ("shilmandb_parallel_hash_join_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // Loads text into a columnar table on two threads.
    void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = TempPath("_" + name + ".tbl");
        std::ofstream(path, std::ios::binary) << text;
        extra_files_.push_back(path);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        options.threads = 2;
        db_->LoadTable(name, schema, path, options);
    }

    // Runs sql on db in one mode, maybe with a forced join order.
    static QueryResult RunOn(Database& db, const std::string& sql, ExecutionMode mode, unsigned threads = 1,
                             std::optional<std::vector<int>> order = std::nullopt) {
        QueryOptions options;
        options.mode = mode;
        options.threads = threads;
        options.forced_join_order = std::move(order);
        return db.ExecuteSQL(sql, options);
    }

    // The same on this test's database.
    QueryResult Run(const std::string& sql, ExecutionMode mode, unsigned threads = 1, std::optional<std::vector<int>> order = std::nullopt) {
        return RunOn(*db_, sql, mode, threads, std::move(order));
    }

    // Runs sql through the reference on db.
    static QueryResult ReferenceOn(Database& db, const std::string& sql) { return reference::RunQuery(db, sql); }

    // The same on this test's database.
    QueryResult Reference(const std::string& sql) { return ReferenceOn(*db_, sql); }

    // PARALLEL against the reference as multisets, in both join orders; returns the row count.
    size_t Check(const std::string& sql) {
        const QueryResult want = Reference(sql);
        for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
            for (const unsigned threads : {1u, 18u}) {
                EXPECT_EQ(Difference(Run(sql, ExecutionMode::PARALLEL, threads, order), want), "") << sql << ", order " << order[0];
            }
        }
        return want.tuples.size();
    }

    // The plan ExecuteSQL would run in PARALLEL mode.
    static std::unique_ptr<PlanNode> PlanOn(Database& db, const std::string& sql, std::optional<std::vector<int>> order = std::nullopt) {
        QueryOptions options;
        options.mode = ExecutionMode::PARALLEL;
        options.forced_join_order = std::move(order);
        Planner planner = db.MakePlanner(options);
        return planner.Plan(std::move(*Parser(sql).Parse()));
    }

    // The same on this test's database.
    std::unique_ptr<PlanNode> Plan(const std::string& sql, std::optional<std::vector<int>> order = std::nullopt) {
        return PlanOn(*db_, sql, std::move(order));
    }

    // A plan whose topmost hash join builds the side asked for, through its estimates.
    std::unique_ptr<PlanNode> PlanBuilding(const std::string& sql, bool build_left, std::optional<std::vector<int>> order = std::nullopt) {
        auto root = Plan(sql, std::move(order));
        HashJoinPlanNode* join = TopHashJoin(root.get());
        EXPECT_NE(join, nullptr) << sql;
        if (join != nullptr) {
            join->est_left_rows = build_left ? 10.0 : 20.0;
            join->est_right_rows = build_left ? 20.0 : 10.0;
        }
        return root;
    }

    // A compiled plan's rows, and what its topmost hash join saw.
    struct Compiled {
        QueryResult result;
        HashJoinInfo top;  // the last hash join the compiler added, which is the topmost
        size_t joins{0};
        size_t pipelines{0};
    };

    // Compiles a plan, runs its pipelines in order and inspects its hash joins.
    static Compiled RunPlanOn(Database& db, const PlanNode& root, unsigned threads = 1) {
        QueryContext ctx{db.GetBufferPoolManager(), db.GetCatalog(), threads};
        PhysicalPlan physical = CompilePlan(root, ctx);
        for (Pipeline& p : physical.pipelines) RunPipeline(p, ctx);
        Compiled c{QueryResult{root.output_schema, physical.result->TakeTuples(), {}}, {}, 0, physical.pipelines.size()};
        for (const auto& op : physical.operators) {
            if (const auto info = InspectHashJoin(*op)) {
                c.top = *info;
                ++c.joins;
            }
        }
        return c;
    }

    // The same on this test's database.
    Compiled RunPlan(const PlanNode& root, unsigned threads = 1) { return RunPlanOn(*db_, root, threads); }

    // The SF=0.01 TPC-H data, or "" when it hasn't been generated.
    static std::string FindTpchDir() {
        for (const std::string dir : {"bench/tpch_data/sf0.01/", "../bench/tpch_data/sf0.01/", "../../bench/tpch_data/sf0.01/"}) {
            if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
        }
        return "";
    }

    // All of SF=0.01 TPC-H, stored by column, no indexes, in its own file.
    std::unique_ptr<Database> LoadTpch(const std::string& dir) {
        const std::string file = TempPath("_tpch.db");
        std::filesystem::remove(file);
        extra_files_.push_back(file);
        auto tpch = std::make_unique<Database>(file, 4096);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        for (const auto& td : tpch::TableDescs()) tpch->LoadTable(td.name, td.schema, dir + td.tbl_file, options);
        return tpch;
    }
};

//  Answers against references

TEST_F(ParallelHashJoinTest, DuplicatesOnBothSides) {
    // A nested loop over the generated rows is the reference.
    std::vector<Row> want;
    for (const LRow& a : l_rows_) {
        for (const RRow& b : r_rows_) {
            if (a.k != b.k) continue;
            want.push_back(Row{{std::to_string(a.k), std::to_string(a.v), a.s, std::to_string(b.k), b.t}, {static_cast<double>(b.cents) / 100.0}});
        }
    }
    std::sort(want.begin(), want.end());
    ASSERT_EQ(want.size(), 22100u);  // the sum of k * (51 - k) for k = 1..50

    const std::string sql = "SELECT l_k, l_v, l_s, r_k, r_w, r_t FROM l JOIN r ON l_k = r_k";
    EXPECT_EQ(RowsDifference(SortedRows(Reference(sql)), want), "");
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        for (const unsigned threads : {1u, 3u, 18u}) {
            const QueryResult got = Run(sql, ExecutionMode::PARALLEL, threads, order);
            EXPECT_EQ(got.profile.join.order, order);
            EXPECT_EQ(RowsDifference(SortedRows(got), want), "") << "order " << order[0] << ", threads " << threads;
        }
        // Both build sides, forced through the estimates.
        for (const bool build_left : {false, true}) {
            const Compiled c = RunPlan(*PlanBuilding(sql, build_left, order));
            EXPECT_EQ(c.top.build_left, build_left);
            EXPECT_EQ(c.top.build_rows, build_left == (order[0] == 0) ? l_rows_.size() : r_rows_.size());
            EXPECT_EQ(RowsDifference(SortedRows(c.result), want), "") << "order " << order[0] << ", build_left " << build_left;
        }
    }

    // A LIMIT above the join keeps rows the join really makes.
    const QueryResult some = Run(sql + " LIMIT 7", ExecutionMode::PARALLEL, 1);
    ASSERT_EQ(some.tuples.size(), 7u);
    for (size_t i = 0; i < some.tuples.size(); ++i) {
        const Row row = RowOf(some, i);
        EXPECT_TRUE(std::any_of(want.begin(), want.end(), [&](const Row& w) { return SameRow(w, row); })) << Describe(row);
    }
}

TEST_F(ParallelHashJoinTest, NoMatches) {
    // l's keys stop at 60 and r's only-right keys start at 61.
    EXPECT_EQ(Check("SELECT l_k, r_k, r_t FROM l JOIN r ON l_k = r_k WHERE l_k > 50 AND r_k > 50"), 0u);
    // Every row has a key, just never a matching one.
    EXPECT_EQ(Check("SELECT l_k, r_k FROM l JOIN r ON l_v = r_k"), 0u);
}

TEST_F(ParallelHashJoinTest, EmptyBuildSide) {
    for (const bool build_left : {false, true}) {
        const std::string empty_side = build_left ? "l_k" : "r_k";
        const std::string sql = "SELECT l_k, l_s, r_k, r_t FROM l JOIN r ON l_k = r_k WHERE " + empty_side + " > 1000";
        const Compiled c = RunPlan(*PlanBuilding(sql, build_left, std::vector<int>{0, 1}));
        EXPECT_EQ(c.top.build_left, build_left);
        EXPECT_EQ(c.top.build_rows, 0u);
        EXPECT_TRUE(c.result.tuples.empty());
        EXPECT_EQ(Difference(c.result, Reference(sql)), "");
    }

    // A hand-fed join: nothing built, then a full probe batch.
    auto made = IntJoin(false);
    QueryContext ctx{nullptr, nullptr};
    made.first->Combine(made.first->MakeLocal());
    made.first->Finalize(ctx);
    Batch probe = PairBatch({{1, 10}, {2, 20}, {3, 30}});
    auto local = made.second->MakeLocal();
    int calls = 0;
    EXPECT_TRUE(Drain(*made.second, probe, local.get(), &calls).empty());
    EXPECT_EQ(calls, 1);
}

TEST_F(ParallelHashJoinTest, EmptyProbeSide) {
    for (const bool build_left : {false, true}) {
        const std::string empty_side = build_left ? "r_k" : "l_k";
        const std::string sql = "SELECT l_k, l_s, r_k, r_t FROM l JOIN r ON l_k = r_k WHERE " + empty_side + " > 1000";
        const Compiled c = RunPlan(*PlanBuilding(sql, build_left, std::vector<int>{0, 1}));
        EXPECT_EQ(c.top.build_left, build_left);
        EXPECT_EQ(c.top.build_rows, build_left ? l_rows_.size() : r_rows_.size());
        EXPECT_TRUE(c.result.tuples.empty());
    }

    // A hand-fed join: rows built, then a probe batch with no active rows.
    auto made = IntJoin(false);
    QueryContext ctx{nullptr, nullptr};
    auto build = made.first->MakeLocal();
    Batch rows = PairBatch({{1, 100}, {2, 200}});
    made.first->Consume(rows, *build);
    made.first->Combine(std::move(build));
    made.first->Finalize(ctx);
    Batch probe = PairBatch({{1, 10}, {2, 20}});
    probe.sel.Resize(0);
    auto local = made.second->MakeLocal();
    EXPECT_TRUE(Drain(*made.second, probe, local.get()).empty());
    // The local is ready for the next batch.
    Batch next = PairBatch({{2, 20}});
    EXPECT_EQ(Drain(*made.second, next, local.get()), (std::vector<std::pair<int64_t, int64_t>>{{20, 200}}));
}

TEST_F(ParallelHashJoinTest, BuildEitherSide) {
    const std::string sql = "SELECT l_k, l_v, l_s, r_w, r_t FROM l JOIN r ON l_k = r_k WHERE l_v < 3000";
    const QueryResult want = Reference(sql);
    ASSERT_GT(want.tuples.size(), 1000u);
    for (const bool build_left : {false, true}) {
        const Compiled c = RunPlan(*PlanBuilding(sql, build_left));
        EXPECT_EQ(c.joins, 1u);
        EXPECT_EQ(c.pipelines, 2u);  // the build side, then the probe side into the result
        EXPECT_EQ(c.top.build_left, build_left);
        EXPECT_FALSE(c.top.has_residual);
        EXPECT_EQ(Difference(c.result, want), "") << "build_left " << build_left;
    }

    // The estimates decide: the smaller known side builds; an unknown builds right;
    // a tie builds left only when the planner marked it.
    const auto builds_left = [&](double left, double right, bool tie_builds_left = false) {
        auto root = Plan(sql);
        HashJoinPlanNode* join = TopHashJoin(root.get());
        join->est_left_rows = left;
        join->est_right_rows = right;
        join->tie_builds_left = tie_builds_left;
        return RunPlan(*root).top.build_left;
    };
    EXPECT_TRUE(builds_left(5.0, 6.0));
    EXPECT_FALSE(builds_left(6.0, 5.0));
    EXPECT_FALSE(builds_left(5.0, 5.0, false));
    EXPECT_TRUE(builds_left(5.0, 5.0, true));
    EXPECT_FALSE(builds_left(-1.0, 5.0));
    EXPECT_FALSE(builds_left(5.0, -1.0));
    // The mark only breaks a tie: a smaller estimate or an unknown still decides.
    EXPECT_FALSE(builds_left(6.0, 5.0, true));
    EXPECT_FALSE(builds_left(-1.0, -1.0, true));

    // Hand-fed: the same pairs whichever side builds; the left side's slots come first.
    const std::vector<std::pair<int64_t, int64_t>> build_rows = {{1, 100}, {2, 200}, {2, 201}, {4, 400}};
    const std::vector<std::pair<int64_t, int64_t>> probe_rows = {{2, 20}, {3, 30}, {1, 10}, {2, 21}};
    for (const bool build_left : {false, true}) {
        auto made = IntJoin(build_left);
        QueryContext ctx{nullptr, nullptr};
        auto build = made.first->MakeLocal();
        Batch rows = PairBatch(build_rows);
        made.first->Consume(rows, *build);
        made.first->Combine(std::move(build));
        made.first->Finalize(ctx);
        Batch probe = PairBatch(probe_rows);
        auto local = made.second->MakeLocal();
        auto got = Drain(*made.second, probe, local.get());
        if (build_left) {
            for (auto& p : got) std::swap(p.first, p.second);  // payload first when the left side builds
        }
        std::sort(got.begin(), got.end());
        EXPECT_EQ(got, (std::vector<std::pair<int64_t, int64_t>>{{10, 100}, {20, 200}, {20, 201}, {21, 200}, {21, 201}}))
            << "build_left " << build_left;
    }
}

TEST_F(ParallelHashJoinTest, ManyOutputPairsPerBatch) {
    // 100,000 build rows share key 7, ten have key 8.
    auto made = IntJoin(false);
    Sink& sink = *made.first;
    Operator& join = *made.second;
    QueryContext ctx{nullptr, nullptr};
    auto w1 = sink.MakeLocal();
    auto w2 = sink.MakeLocal();
    for (int64_t first = 0; first < 100000; first += kBatchSize) {
        std::vector<std::pair<int64_t, int64_t>> rows;
        for (int64_t i = first; i < std::min<int64_t>(first + kBatchSize, 100000); ++i) rows.emplace_back(7, i);
        Batch b = PairBatch(rows);
        sink.Consume(b, (first / kBatchSize) % 2 == 0 ? *w1 : *w2);
    }
    std::vector<std::pair<int64_t, int64_t>> eights;
    for (int64_t i = 0; i < 10; ++i) eights.emplace_back(8, 1000000 + i);
    Batch e = PairBatch(eights);
    sink.Consume(e, *w2);
    sink.Combine(std::move(w1));
    sink.Combine(std::move(w2));
    sink.Finalize(ctx);
    EXPECT_EQ(InspectHashJoin(join)->build_rows, 100010u);

    // One probe batch: key 7 once, key 8 once, key 9 not built.
    Batch probe = PairBatch({{9, -9}, {7, -7}, {5, -5}, {8, -8}});
    probe.sel.Data()[0] = 0;
    probe.sel.Data()[1] = 1;
    probe.sel.Data()[2] = 3;  // key 5 is not active
    probe.sel.Resize(3);
    auto local = join.MakeLocal();
    int calls = 0;
    std::vector<uint32_t> sizes;
    const auto got = Drain(join, probe, local.get(), &calls, &sizes);
    ASSERT_EQ(got.size(), 100010u);
    EXPECT_EQ(calls, 49);  // 100,010 pairs, 2,048 per batch
    for (size_t i = 0; i + 1 < sizes.size(); ++i) EXPECT_EQ(sizes[i], kBatchSize) << "batch " << i;
    std::vector<int> seen(100000, 0);
    size_t eight_pairs = 0;
    for (const auto& p : got) {
        if (p.first == -7) {
            ASSERT_GE(p.second, 0);
            ASSERT_LT(p.second, 100000);
            ++seen[static_cast<size_t>(p.second)];
        } else {
            EXPECT_EQ(p.first, -8);
            EXPECT_GE(p.second, 1000000);
            ++eight_pairs;
        }
    }
    EXPECT_EQ(eight_pairs, 10u);
    EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));

    // Two workers take turns, each with its own cursor.
    Batch p1 = PairBatch({{7, 1}});
    Batch p2 = PairBatch({{8, 2}, {7, 3}});
    auto l1 = join.MakeLocal();
    auto l2 = join.MakeLocal();
    Batch o1;
    Batch o2;
    size_t n1 = 0;
    size_t n2 = 0;
    bool more1 = true;
    bool more2 = true;
    for (int guard = 0; (more1 || more2) && guard < 1000; ++guard) {
        if (more1) {
            more1 = join.Execute(p1, o1, l1.get()) == OpResult::HAVE_MORE_OUTPUT;
            n1 += o1.Active();
        }
        if (more2) {
            more2 = join.Execute(p2, o2, l2.get()) == OpResult::HAVE_MORE_OUTPUT;
            n2 += o2.Active();
        }
    }
    EXPECT_FALSE(more1 || more2);
    EXPECT_EQ(n1, 100000u);
    EXPECT_EQ(n2, 100010u);
}

TEST_F(ParallelHashJoinTest, ResidualPredicate) {
    // The planner puts a.x < b.y in a filter above the join.
    const std::string sql = "SELECT l_k, l_v, r_y, r_t FROM l JOIN r ON l_k = r_k WHERE l_v < r_y";
    const QueryResult want = Reference(sql);
    ASSERT_GT(want.tuples.size(), 100u);
    ASSERT_LT(want.tuples.size(), 22100u);
    EXPECT_EQ(Check(sql), want.tuples.size());

    // Moved into the join's own predicate, on either side of the key, it's the residual.
    for (const bool key_first : {true, false}) {
        auto root = Plan(sql);
        ASSERT_EQ(root->children[0]->type, PlanNodeType::FILTER);
        auto* filter = static_cast<FilterPlanNode*>(root->children[0].get());
        ASSERT_EQ(filter->children[0]->type, PlanNodeType::HASH_JOIN);
        std::unique_ptr<PlanNode> join_node = std::move(filter->children[0]);
        auto* join = static_cast<HashJoinPlanNode*>(join_node.get());
        auto both = std::make_unique<BinaryOp>();
        both->op = BinaryOp::Op::AND;
        both->left = key_first ? std::move(join->join_predicate) : std::move(filter->predicate);
        both->right = key_first ? std::move(filter->predicate) : std::move(join->join_predicate);
        join->join_predicate = std::move(both);
        root->children[0] = std::move(join_node);
        for (const bool build_left : {false, true}) {
            join->est_left_rows = build_left ? 1.0 : 2.0;
            join->est_right_rows = build_left ? 2.0 : 1.0;
            const Compiled c = RunPlan(*root);
            EXPECT_TRUE(c.top.has_residual);
            EXPECT_EQ(c.top.build_left, build_left);
            EXPECT_EQ(Difference(c.result, want), "") << "key_first " << key_first << ", build_left " << build_left;
        }
    }

    // A second key equality stays in the join, as its residual.
    const std::string two_keys = "SELECT l_k, l_j, r_j, r_t FROM l JOIN r ON l_k = r_k AND l_j = r_j";
    EXPECT_GT(Check(two_keys), 1000u);
    EXPECT_TRUE(RunPlan(*Plan(two_keys)).top.has_residual);
    // One key alone leaves no residual: the key's equality is never tested twice.
    EXPECT_FALSE(RunPlan(*Plan("SELECT l_k, r_t FROM l JOIN r ON l_k = r_k")).top.has_residual);
}

TEST_F(ParallelHashJoinTest, SameSideEqualityIsSkipped) {
    // An ON term naming two l columns filters l's scan, as in WHERE, so both
    // planners answer it. Before, it stayed in the ON and the reference refused it.
    const std::string sql = "SELECT l_k, l_j, l_m, r_t FROM l JOIN r ON l_j = l_m AND l_k = r_k";
    const QueryResult want = Reference("SELECT l_k, l_j, l_m, r_t FROM l JOIN r ON l_k = r_k WHERE l_j = l_m");
    ASSERT_GT(want.tuples.size(), 100u);
    EXPECT_EQ(Difference(Reference(sql), want), "");
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        EXPECT_EQ(Difference(Run(sql, ExecutionMode::PARALLEL, 1, order), want), "") << "order " << order[0];
    }
    EXPECT_FALSE(RunPlan(*Plan(sql)).top.has_residual);

    // Put first in the join's predicate by hand, it's skipped for the key
    // and kept as the residual, with l on either side.
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        auto root = Plan("SELECT l_k, l_j, l_m, r_t FROM l JOIN r ON l_k = r_k", order);
        HashJoinPlanNode* join = TopHashJoin(root.get());
        ASSERT_NE(join, nullptr) << "order " << order[0];
        auto both = std::make_unique<BinaryOp>();
        both->op = BinaryOp::Op::AND;
        both->left = BoundEquality(join->output_schema, "l_j", "l_m");
        both->right = std::move(join->join_predicate);
        join->join_predicate = std::move(both);
        const Compiled c = RunPlan(*root);
        EXPECT_TRUE(c.top.has_residual) << "order " << order[0];
        EXPECT_EQ(Difference(c.result, want), "") << "order " << order[0];
    }
}

TEST_F(ParallelHashJoinTest, SharedColumnNameKeysReadTheirOwnTable) {
    // Both tables have a column k. Names resolve to their table,
    // so ka.k and kb.k each read their own k, in either join order.
    Load("ka", Schema({Column("k", ColumnType::Integer()), Column("x", ColumnType::Integer())}), "1|5|\n2|5|\n3|6|\n");
    Load("kb", Schema({Column("k", ColumnType::Integer()), Column("y", ColumnType::Integer())}), "1|5|\n3|6|\n4|5|\n");
    struct Case {
        std::string sql;
        size_t rows;
    };
    const std::vector<Case> cases = {
        {"SELECT x, y FROM ka JOIN kb ON ka.k = kb.k AND ka.x = kb.y", 2},
        {"SELECT x, y FROM ka JOIN kb ON ka.k = kb.k", 2},
        {"SELECT x, y FROM ka, kb WHERE ka.k = kb.k AND x = y", 2},
        // x = y is the key and ka.k = kb.k the residual, reading each table's k.
        // Before names resolved, the residual read one column twice and gave 5 rows.
        {"SELECT x, y FROM ka JOIN kb ON ka.x = kb.y AND ka.k = kb.k", 2},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.sql);
        const QueryResult want = Reference(c.sql);
        EXPECT_EQ(want.tuples.size(), c.rows);
        // How a run differs from want, or what it threw.
        const auto differs = [&](auto run) {
            try {
                return Difference(run(), want);
            } catch (const std::exception& e) {
                return std::string("threw: ") + e.what();
            }
        };
        for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
            EXPECT_EQ(differs([&] { return Run(c.sql, ExecutionMode::PARALLEL, 1, order); }), "") << "order " << order[0];
        }
        for (const bool build_left : {false, true}) {
            EXPECT_EQ(differs([&] { return RunPlan(*PlanBuilding(c.sql, build_left)).result; }), "") << "build_left " << build_left;
        }
    }
}

TEST_F(ParallelHashJoinTest, NoEquiKeyIsRefused) {
    // Only a same-side equality in the join's predicate: no key, today's error text.
    auto root = Plan("SELECT l_k, l_j, l_m, r_k FROM l JOIN r ON l_k = r_k", std::vector<int>{0, 1});
    HashJoinPlanNode* join = TopHashJoin(root.get());
    ASSERT_NE(join, nullptr);
    join->join_predicate = BoundEquality(join->output_schema, "l_j", "l_m");
    QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
    EXPECT_EQ(ErrorOf([&] { (void)CompilePlan(*root, ctx); }), "HashJoinExecutor: no equi-join predicate found");
}

TEST_F(ParallelHashJoinTest, KeyWithAnIdIsNeverFoundByName) {
    // A key column with an id but no binding is refused, never found by name.
    for (const bool left_side : {true, false}) {
        auto root = Plan("SELECT l_k, r_t FROM l JOIN r ON l_k = r_k");
        HashJoinPlanNode* join = TopHashJoin(root.get());
        ASSERT_NE(join, nullptr);
        auto& eq = static_cast<BinaryOp&>(*join->join_predicate);
        ASSERT_EQ(eq.op, BinaryOp::Op::EQ);
        auto& unbound = static_cast<ColumnRef&>(left_side ? *eq.left : *eq.right);
        ASSERT_NE(unbound.column_id, 0u);
        unbound.bound_index.reset();
        QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
        EXPECT_EQ(ErrorOf([&] { (void)CompilePlan(*root, ctx); }), "HashJoinExecutor: no equi-join predicate found") << left_side;
    }
}

//  Key types

TEST_F(ParallelHashJoinTest, MixedIntegerKeysMatchByValueAnIntendedDifference) {
    // ka_i = r and kb_b = kb_i = 2r: twenty keys meet.
    std::string a;
    std::string b;
    for (uint32_t r = 0; r < 40; ++r) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%u|%.1f|\n", r, r / 2.0);
        a += buf;
        std::snprintf(buf, sizeof(buf), "%u|%u|%u.%s|\n", 2 * r, 2 * r, r, r % 2 == 0 ? "00" : "25");
        b += buf;
    }
    Load("ka", Schema({Column("ka_i", ColumnType::Integer()), Column("ka_f", ColumnType::Double())}), a);
    Load("kb", Schema({Column("kb_i", ColumnType::Integer()), Column("kb_b", ColumnType::BigInt()), Column("kb_m", ColumnType::Numeric(15, 2))}), b);

    // Today's hash mixes in the type, so INTEGER and BIGINT keys never meet,
    // a silent wrong answer. This executor compares keys by value.
    const std::string mixed = "SELECT ka_i, kb_i FROM ka JOIN kb ON ka_i = kb_b";
    EXPECT_TRUE(Reference(mixed).tuples.empty());
    const QueryResult same_type = Reference("SELECT ka_i, kb_i FROM ka JOIN kb ON ka_i = kb_i");
    ASSERT_EQ(same_type.tuples.size(), 20u);
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        EXPECT_EQ(Difference(Run(mixed, ExecutionMode::PARALLEL, 1, order), same_type), "") << "order " << order[0];
    }

    // An integer against a decimal meets r.00, by value (today: never).
    const std::string to_decimal = "SELECT ka_i, kb_m FROM ka JOIN kb ON ka_i = kb_m";
    EXPECT_TRUE(Reference(to_decimal).tuples.empty());
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        const QueryResult got = Run(to_decimal, ExecutionMode::PARALLEL, 1, order);
        ASSERT_EQ(got.tuples.size(), 20u) << "order " << order[0];
        for (const Tuple& t : got.tuples) EXPECT_EQ(static_cast<double>(t.GetValue(got.schema, 0).integer_), t.GetValue(got.schema, 1).decimal_);
    }

    // A double against an integer compares as doubles (today: never).
    // ka_f = r / 2 meets 0, 2, ..., 18.
    const std::string to_double = "SELECT ka_f, kb_i FROM ka JOIN kb ON ka_f = kb_i";
    EXPECT_TRUE(Reference(to_double).tuples.empty());
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        const QueryResult got = Run(to_double, ExecutionMode::PARALLEL, 1, order);
        ASSERT_EQ(got.tuples.size(), 10u) << "order " << order[0];
        for (const Tuple& t : got.tuples) EXPECT_EQ(t.GetValue(got.schema, 0).decimal_, static_cast<double>(t.GetValue(got.schema, 1).integer_));
    }
}

TEST_F(ParallelHashJoinTest, DecimalDoubleDateAndStringKeys) {
    std::string a;
    std::string b;
    for (uint32_t r = 0; r < 40; ++r) {
        char buf[256];
        // ka_f starts at -0.0, which must meet 0.00.
        std::snprintf(buf, sizeof(buf), "%u.25|%.1f|1995-01-%02u|s%u|%u|%u.00|\n", r, r == 0 ? -0.0 : r / 2.0, r % 28 + 1, r % 13, r, r);
        a += buf;
        // kb_w's last row has 38 digits: rescaled to two decimals it would pass 38.
        const std::string w = r == 39 ? std::string(38, '9') : std::to_string(r);
        std::snprintf(buf, sizeof(buf), "%u.%s|%u.%s|%u.2500|1995-01-%02u|s%u|%u|%s|\n", r, r % 2 == 0 ? "00" : "25", r, r % 3 == 0 ? "250" : "255", r,
                      r % 20 + 1, r % 7, r, w.c_str());
        b += buf;
    }
    Load("ka", Schema({Column("ka_m", ColumnType::Numeric(15, 2)), Column("ka_f", ColumnType::Double()), Column("ka_d", ColumnType::Date()),
                       Column("ka_s", ColumnType::Varchar(16)), Column("ka_i", ColumnType::Integer()), Column("ka_c", ColumnType::Numeric(15, 2))}),
         a);
    Load("kb", Schema({Column("kb_m", ColumnType::Numeric(15, 2)), Column("kb_n", ColumnType::Numeric(25, 3)), Column("kb_q", ColumnType::Numeric(12, 4)),
                       Column("kb_d", ColumnType::Date()), Column("kb_s", ColumnType::Text()), Column("kb_i", ColumnType::Integer()),
                       Column("kb_w", ColumnType::Numeric(38, 0))}),
         b);

    // Scales 2 against 3 (wide) and 4 meet exactly; 2 against 2; doubles against decimals.
    EXPECT_EQ(Check("SELECT ka_m, kb_n, ka_i, kb_i FROM ka JOIN kb ON ka_m = kb_n"), 14u);
    EXPECT_EQ(Check("SELECT ka_m, kb_q, ka_i, kb_i FROM ka JOIN kb ON ka_m = kb_q"), 40u);
    EXPECT_EQ(Check("SELECT ka_m, kb_m, ka_i, kb_i FROM ka JOIN kb ON ka_m = kb_m"), 20u);
    EXPECT_EQ(Check("SELECT ka_f, kb_m, ka_i, kb_i FROM ka JOIN kb ON ka_f = kb_m"), 10u);
    // A key that would pass 38 digits once rescaled matches nothing, and nothing throws.
    EXPECT_EQ(Check("SELECT ka_c, kb_w, ka_i, kb_i FROM ka JOIN kb ON ka_c = kb_w"), 39u);
    EXPECT_GT(Check("SELECT ka_d, kb_d, ka_i, kb_i FROM ka JOIN kb ON ka_d = kb_d"), 30u);
    EXPECT_GT(Check("SELECT ka_s, kb_s, ka_i, kb_i FROM ka JOIN kb ON ka_s = kb_s"), 30u);

    // Keys that can't compare are refused before anything runs, left side's type first.
    EXPECT_EQ(ErrorOf([&] { (void)Run("SELECT ka_i FROM ka JOIN kb ON ka_d = kb_s", ExecutionMode::PARALLEL, 1, std::vector<int>{0, 1}); }),
              "the parallel executor can't join keys of types DATE and STRING");
    EXPECT_EQ(ErrorOf([&] { (void)Run("SELECT ka_i FROM ka JOIN kb ON ka_d = kb_s", ExecutionMode::PARALLEL, 1, std::vector<int>{1, 0}); }),
              "the parallel executor can't join keys of types STRING and DATE");
    EXPECT_EQ(ErrorOf([&] { (void)Run("SELECT ka_i FROM ka JOIN kb ON ka_s = kb_i", ExecutionMode::PARALLEL, 1, std::vector<int>{0, 1}); }),
              "the parallel executor can't join keys of types STRING and INTEGER");
    EXPECT_EQ(ErrorOf([&] { (void)Run("SELECT ka_i FROM ka JOIN kb ON ka_d = kb_i", ExecutionMode::PARALLEL, 1, std::vector<int>{0, 1}); }),
              "the parallel executor can't join keys of types DATE and INTEGER");
}

//  Strings and partitions

TEST_F(ParallelHashJoinTest, PayloadStringsOutliveMorsel) {
    // Hand-fed: string keys and payloads whose bytes are wiped once consumed.
    const InputLayout in = LayoutOf({kStr, kStr, kInt});
    JoinSpec spec;
    spec.build_key = Col(0, in);
    spec.probe_key = Col(0, LayoutOf({kStr}));
    spec.build_payload = {1, 2};
    spec.probe_slots = {0};
    spec.types = {kStr, kStr, kInt};
    auto made = MakeHashJoin(std::move(spec));
    QueryContext ctx{nullptr, nullptr};

    std::vector<std::string> keys = {"k-big", "k-ünï", "k-empty", "k-dict"};
    std::vector<std::string> payloads = {BigText(3), "ünï épée", "", "from a dictionary"};
    const std::vector<std::string> want_payloads = payloads;
    auto build_local = made.first->MakeLocal();

    // Rows 0..2 come plain.
    Batch plain;
    ShapeBatch(plain, {kStr, kStr, kInt});
    plain.Reset(3);
    for (uint32_t i = 0; i < 3; ++i) {
        plain.slots[0].Str()[i] = Ref(keys[i]);
        plain.slots[1].Str()[i] = Ref(payloads[i]);
        plain.slots[2].I64()[i] = i;
    }
    made.first->Consume(plain, *build_local);

    // Row 3 comes through dictionaries, as a scan hands them up.
    std::vector<StringRef> key_entries = {Ref(keys[0]), Ref(keys[3])};
    std::vector<StringRef> payload_entries = {Ref(payloads[3])};
    Batch dict;
    ShapeBatch(dict, {kStr, kStr, kInt});
    dict.Reset(1);
    dict.slots[0].SetDictionary(&key_entries);
    dict.slots[0].Codes()[0] = 1;
    dict.slots[1].SetDictionary(&payload_entries);
    dict.slots[1].Codes()[0] = 0;
    dict.slots[2].I64()[0] = 3;
    made.first->Consume(dict, *build_local);
    made.first->Combine(std::move(build_local));

    // The batches' bytes and dictionaries die with their morsel.
    for (std::string& s : keys) std::fill(s.begin(), s.end(), '#');
    for (std::string& s : payloads) std::fill(s.begin(), s.end(), '#');
    key_entries.assign(key_entries.size(), StringRef{});
    payload_entries.assign(payload_entries.size(), StringRef{});
    made.first->Finalize(ctx);

    const std::vector<std::string> probe_keys = {"k-dict", "k-big", "nope", "k-empty", "k-ünï"};
    Batch probe;
    ShapeBatch(probe, {kStr});
    probe.Reset(static_cast<uint32_t>(probe_keys.size()));
    for (uint32_t i = 0; i < probe_keys.size(); ++i) probe.slots[0].Str()[i] = Ref(probe_keys[i]);
    auto local = made.second->MakeLocal();
    Batch out;
    ASSERT_EQ(made.second->Execute(probe, out, local.get()), OpResult::NEED_INPUT);
    ASSERT_EQ(out.Active(), 4u);
    std::map<std::string, std::pair<std::string, int64_t>> got;
    for (uint32_t k = 0; k < out.Active(); ++k) {
        const uint32_t r = out.sel[k];
        got[std::string(View(out.slots[0].StrAt(r)))] = {std::string(View(out.slots[1].StrAt(r))), out.slots[2].I64()[r]};
    }
    EXPECT_EQ(got["k-big"], std::make_pair(want_payloads[0], int64_t{0}));
    EXPECT_EQ(got["k-ünï"], std::make_pair(want_payloads[1], int64_t{1}));
    EXPECT_EQ(got["k-empty"], std::make_pair(want_payloads[2], int64_t{2}));
    EXPECT_EQ(got["k-dict"], std::make_pair(want_payloads[3], int64_t{3}));

    // Through SQL: two morsels on each side, 8,000-byte and multibyte strings on one.
    const auto pl_text = [](uint32_t r) { return r % 5000 == 7 ? BigText(r) : "w" + std::to_string(r) + (r % 9 == 0 ? " ünï" : ""); };
    std::string pl;
    std::string pr;
    for (uint32_t r = 0; r < kBigRows; ++r) {
        pl += std::to_string(r) + "|" + pl_text(r) + "|\n";
        pr += std::to_string(kBigRows - 1 - r) + "|" + kWords[r % 5] + "|\n";
    }
    Load("pl", Schema({Column("pl_k", ColumnType::Integer()), Column("pl_s", ColumnType::Text())}), pl);
    Load("pr", Schema({Column("pr_k", ColumnType::Integer()), Column("pr_t", ColumnType::Varchar(16))}), pr);
    ASSERT_EQ(db_->GetCatalog()->GetTable("pl")->columnar->RowGroupCount(), 2u);

    const std::string sql = "SELECT pl_k, pl_s, pr_t FROM pl JOIN pr ON pl_k = pr_k";
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        for (const bool build_left : {false, true}) {
            const Compiled c = RunPlan(*PlanBuilding(sql, build_left, order));
            ASSERT_EQ(c.result.tuples.size(), kBigRows);
            size_t big = 0;
            for (const Tuple& t : c.result.tuples) {
                const auto k = static_cast<uint32_t>(t.GetValue(c.result.schema, 0).integer_);
                const std::string s = t.GetValue(c.result.schema, 1).varchar_;
                ASSERT_EQ(s, pl_text(k)) << "key " << k;
                ASSERT_EQ(t.GetValue(c.result.schema, 2).varchar_, kWords[(kBigRows - 1 - k) % 5]) << "key " << k;
                big += s.size() == 8000 ? 1 : 0;
            }
            EXPECT_EQ(big, 14u);
        }
    }
}

TEST_F(ParallelHashJoinTest, ManyPartitions) {
    // 300,000 build rows from two workers, key 3i + 1 and payload i.
    constexpr int64_t kRows = 300000;
    ASSERT_GT(JoinPartitionCount(kRows, 1), 1u);
    EXPECT_EQ(JoinPartitionCount(kJoinRowsPerPartition, 18), 1u);
    auto made = IntJoin(false);
    QueryContext ctx{nullptr, nullptr};
    auto w1 = made.first->MakeLocal();
    auto w2 = made.first->MakeLocal();
    for (int64_t first = 0; first < kRows; first += kBatchSize) {
        std::vector<std::pair<int64_t, int64_t>> rows;
        for (int64_t i = first; i < std::min<int64_t>(first + kBatchSize, kRows); ++i) rows.emplace_back(3 * i + 1, i);
        Batch b = PairBatch(rows);
        made.first->Consume(b, (first / kBatchSize) % 3 == 0 ? *w1 : *w2);
    }
    made.first->Combine(std::move(w1));
    made.first->Combine(std::move(w2));
    made.first->Finalize(ctx);
    const HashJoinInfo info = *InspectHashJoin(*made.second);
    EXPECT_EQ(info.build_rows, static_cast<size_t>(kRows));
    EXPECT_EQ(info.partitions, JoinPartitionCount(kRows, 1));

    // Probes keys 0 to 3 * kRows; one in three matches exactly its row.
    std::vector<int> seen(kRows, 0);
    auto local = made.second->MakeLocal();
    size_t pairs = 0;
    for (int64_t first = 0; first < 3 * kRows; first += kBatchSize) {
        std::vector<std::pair<int64_t, int64_t>> rows;
        for (int64_t key = first; key < std::min<int64_t>(first + kBatchSize, 3 * kRows); ++key) rows.emplace_back(key, key);
        Batch probe = PairBatch(rows);
        for (const auto& p : Drain(*made.second, probe, local.get())) {
            ASSERT_EQ(p.first, 3 * p.second + 1);
            ++seen[static_cast<size_t>(p.second)];
            ++pairs;
        }
    }
    EXPECT_EQ(pairs, static_cast<size_t>(kRows));
    EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
}

TEST_F(ParallelHashJoinTest, DictionaryProbeKeys) {
    // Built from plain strings, probed through a dictionary, as a scan hands strings up.
    const InputLayout two = LayoutOf({kStr, kInt});
    JoinSpec spec;
    spec.build_key = Col(0, two);
    spec.probe_key = Col(0, two);
    spec.build_payload = {1};
    spec.probe_slots = {0, 1};
    spec.types = {kStr, kInt, kInt};
    auto made = MakeHashJoin(std::move(spec));
    QueryContext ctx{nullptr, nullptr};
    const std::vector<std::string> keys = {"alpha", "épée", "", "beta"};
    Batch build;
    ShapeBatch(build, {kStr, kInt});
    build.Reset(4);
    for (uint32_t i = 0; i < 4; ++i) {
        build.slots[0].Str()[i] = Ref(keys[i]);
        build.slots[1].I64()[i] = 100 + i;
    }
    auto build_local = made.first->MakeLocal();
    made.first->Consume(build, *build_local);
    made.first->Combine(std::move(build_local));
    made.first->Finalize(ctx);

    // Five entries, one never built; codes repeat and skip entries; row 2 is inactive.
    const std::vector<std::string> words = {"beta", "gamma", "", "épée", "alpha"};
    std::vector<StringRef> entries;
    for (const std::string& w : words) entries.push_back(Ref(w));
    const uint32_t codes[] = {3, 1, 0, 4, 2, 3};
    Batch probe;
    ShapeBatch(probe, {kStr, kInt});
    probe.Reset(6);
    probe.slots[0].SetDictionary(&entries);
    for (uint32_t i = 0; i < 6; ++i) {
        probe.slots[0].Codes()[i] = codes[i];
        probe.slots[1].I64()[i] = i;
    }
    const uint16_t active[] = {0, 1, 3, 4, 5};
    std::copy(std::begin(active), std::end(active), probe.sel.Data());
    probe.sel.Resize(5);

    auto local = made.second->MakeLocal();
    Batch out;
    ASSERT_EQ(made.second->Execute(probe, out, local.get()), OpResult::NEED_INPUT);
    EXPECT_FALSE(out.slots[0].IsDictionary());
    std::vector<std::tuple<std::string, int64_t, int64_t>> got;
    for (uint32_t k = 0; k < out.Active(); ++k) {
        const uint32_t r = out.sel[k];
        got.emplace_back(std::string(View(out.slots[0].StrAt(r))), out.slots[1].I64()[r], out.slots[2].I64()[r]);
    }
    std::sort(got.begin(), got.end());
    EXPECT_EQ(got, (std::vector<std::tuple<std::string, int64_t, int64_t>>{{"", 4, 102}, {"alpha", 3, 100}, {"épée", 0, 101}, {"épée", 5, 101}}));
}

// Slot 0 behind an expression, never read in place:
// CASE WHEN c1 = c1 THEN c0 ELSE c0 END.
std::unique_ptr<CompiledExpr> ComputedStringKey(const InputLayout& in) {
    const auto ref = [](uint32_t c) {
        auto r = std::make_unique<ColumnRef>();
        r->column_name = "c" + std::to_string(c);
        r->bound_index = c;
        return r;
    };
    auto same = std::make_unique<BinaryOp>();
    same->op = BinaryOp::Op::EQ;
    same->left = ref(1);
    same->right = ref(1);
    CaseExpression pick;
    pick.when_clauses.emplace_back(std::move(same), ref(0));
    pick.else_clause = ref(0);
    return CompiledExpr::Compile(pick, in);
}

TEST_F(ParallelHashJoinTest, DictionaryAndPlainKeysPairAlike) {
    // Key m as text: long, empty and multibyte ones among them.
    const auto key = [](uint32_t m) -> std::string {
        if (m == 5) return std::string(300, 'x') + "-5";
        if (m == 7) return "";
        if (m == 11) return "épée";
        return "k-" + std::to_string(m);
    };
    constexpr uint32_t kBuildRows = 3000;
    constexpr uint32_t kProbeRows = 2500;
    constexpr uint32_t kBuildBatch = 500;
    constexpr uint32_t kProbeBatch = 400;
    const Coding cycle[] = {Coding::PLAIN, Coding::SHARED_ENTRIES, Coding::ENTRY_PER_ROW, Coding::SHARED_ENTRIES};
    using Pick = std::function<Coding(size_t)>;
    const Pick cycled = [&cycle](size_t b) { return cycle[b % 4]; };
    const Pick shifted = [&cycle](size_t b) { return cycle[(b + 1) % 4]; };
    const Pick shared = [](size_t) { return Coding::SHARED_ENTRIES; };
    const Pick plain = [](size_t) { return Coding::PLAIN; };
    // Each side's coding, and whether its key is computed rather than read in place.
    struct Run {
        Pick build;
        Pick probe;
        bool computed_build;
        bool computed_probe;
    };
    const std::vector<Run> runs = {
        {cycled, shifted, false, false},
        {shared, plain, false, false},
        {plain, shared, false, false},
        {cycled, shifted, true, false},
        {shifted, cycled, false, true},
    };

    // Build row x has key x % 37 and payload x;
    // probe row j has key j % 45 and value j.
    // Every fifth build row and every fourth probe row is inactive.
    const InputLayout two = LayoutOf({kStr, kInt});
    for (size_t r = 0; r < runs.size(); ++r) {
        JoinSpec spec;
        spec.build_key = runs[r].computed_build ? ComputedStringKey(two) : Col(0, two);
        spec.probe_key = runs[r].computed_probe ? ComputedStringKey(two) : Col(0, two);
        spec.build_payload = {1};
        spec.probe_slots = {1};
        spec.types = {kInt, kInt};
        Batch shape;
        ShapeBatch(shape, {kStr, kInt});
        EXPECT_EQ(spec.build_key->Direct(shape) == nullptr, runs[r].computed_build) << "run " << r;
        EXPECT_EQ(spec.probe_key->Direct(shape) == nullptr, runs[r].computed_probe) << "run " << r;
        auto made = MakeHashJoin(std::move(spec));
        QueryContext ctx{nullptr, nullptr};

        auto w0 = made.first->MakeLocal();
        auto w1 = made.first->MakeLocal();
        for (uint32_t at = 0; at < kBuildRows; at += kBuildBatch) {
            const size_t b = at / kBuildBatch;
            std::vector<std::string> strs;
            std::vector<StringRef> entries;
            Batch build;
            ShapeBatch(build, {kStr, kInt});
            build.Reset(kBuildBatch);
            uint32_t kept = 0;
            for (uint32_t i = 0; i < kBuildBatch; ++i) {
                strs.push_back(key((at + i) % 37));
                build.slots[1].I64()[i] = at + i;
                if ((at + i) % 5 != 4) build.sel.Data()[kept++] = static_cast<uint16_t>(i);
            }
            build.sel.Resize(kept);
            FillStrings(build.slots[0], strs, runs[r].build(b), entries);
            made.first->Consume(build, b % 2 == 0 ? *w0 : *w1);
        }
        made.first->Combine(std::move(w0));
        made.first->Combine(std::move(w1));
        made.first->Finalize(ctx);

        auto local = made.second->MakeLocal();
        std::vector<std::pair<int64_t, int64_t>> got;
        std::vector<std::pair<int64_t, int64_t>> want;
        for (uint32_t at = 0; at < kProbeRows; at += kProbeBatch) {
            const uint32_t n = std::min(kProbeBatch, kProbeRows - at);
            std::vector<std::string> strs;
            std::vector<StringRef> entries;
            Batch probe;
            ShapeBatch(probe, {kStr, kInt});
            probe.Reset(n);
            uint32_t kept = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t j = at + i;
                strs.push_back(key(j % 45));
                probe.slots[1].I64()[i] = j;
                if (i % 4 == 3) continue;
                probe.sel.Data()[kept++] = static_cast<uint16_t>(i);
                for (uint32_t x = j % 45; j % 45 < 37 && x < kBuildRows; x += 37) {
                    if (x % 5 != 4) want.emplace_back(j, x);
                }
            }
            probe.sel.Resize(kept);
            FillStrings(probe.slots[0], strs, runs[r].probe(at / kProbeBatch), entries);
            const auto pairs = Drain(*made.second, probe, local.get());
            got.insert(got.end(), pairs.begin(), pairs.end());
        }
        std::sort(got.begin(), got.end());
        std::sort(want.begin(), want.end());
        EXPECT_GT(want.size(), 100000u);
        EXPECT_EQ(got.size(), want.size()) << "run " << r;
        EXPECT_TRUE(got == want) << "run " << r;
    }
}

TEST_F(ParallelHashJoinTest, NanKeysMeet) {
    // Hand-fed doubles: a NaN equals every NaN, as Value's == says, whatever its bits.
    const VType kDouble{Kind::DOUBLE, 0, false, TypeId::DECIMAL};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const InputLayout two = LayoutOf({kDouble, kInt});
    JoinSpec spec;
    spec.build_key = Col(0, two);
    spec.probe_key = Col(0, two);
    spec.build_payload = {1};
    spec.probe_slots = {1};
    spec.types = {kInt, kInt};
    auto made = MakeHashJoin(std::move(spec));
    QueryContext ctx{nullptr, nullptr};
    const auto doubles = [&](const std::vector<double>& keys, int64_t first) {
        Batch b;
        ShapeBatch(b, {kDouble, kInt});
        b.Reset(static_cast<uint32_t>(keys.size()));
        for (size_t i = 0; i < keys.size(); ++i) {
            b.slots[0].F64()[i] = keys[i];
            b.slots[1].I64()[i] = first + static_cast<int64_t>(i);
        }
        return b;
    };
    Batch build = doubles({nan, 1.5, -nan, 2.0}, 0);
    auto build_local = made.first->MakeLocal();
    made.first->Consume(build, *build_local);
    made.first->Combine(std::move(build_local));
    made.first->Finalize(ctx);
    EXPECT_EQ(InspectHashJoin(*made.second)->build_rows, 4u);

    Batch probe = doubles({nan, 1.5, -nan, 2.0, -0.0}, 10);
    auto local = made.second->MakeLocal();
    auto got = Drain(*made.second, probe, local.get());
    std::sort(got.begin(), got.end());
    EXPECT_EQ(got, (std::vector<std::pair<int64_t, int64_t>>{{10, 0}, {10, 2}, {11, 1}, {12, 0}, {12, 2}, {13, 3}}));

    // Through SQL, against the reference, which compares by Value too: 3 NaNs meet 2, as in Postgres.
    Load("na", Schema({Column("na_f", ColumnType::Double()), Column("na_i", ColumnType::Integer())}), "nan|0\n1.5|1\nNaN|2\n-nan|3\n");
    Load("nb", Schema({Column("nb_f", ColumnType::Double()), Column("nb_i", ColumnType::Integer())}), "nan|0\n1.5|1\nNAN|2\n");
    const std::string sql = "SELECT na_i, nb_i FROM na JOIN nb ON na_f = nb_f";
    EXPECT_EQ(Reference(sql).tuples.size(), 7u);
    EXPECT_EQ(Check(sql), 7u);
}

//  TPC-H shapes

TEST_F(ParallelHashJoinTest, Q3AndQ5ShapeAnswers) {
    const std::string dir = FindTpchDir();
    if (dir.empty()) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
    const auto tpch = LoadTpch(dir);
    for (const char* tag : {"Q3", "Q5"}) {
        const std::string sql = tpch::FindQuery(tag)->sql;
        test::CsvTable want;
        ASSERT_EQ(test::ReadSqliteAnswer(tag, &want), "");
        ASSERT_GT(want.rows.size(), 0u) << tag;
        for (const unsigned threads : {1u, 18u}) {
            const QueryResult got = RunOn(*tpch, sql, ExecutionMode::PARALLEL, threads);
            EXPECT_EQ(test::SqliteAnswerDifference(tag, got), "") << tag << ", threads " << threads;
        }
    }
}

TEST_F(ParallelHashJoinTest, Q10BuildsOrdersSide) {
    const std::string dir = FindTpchDir();
    if (dir.empty()) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
    const auto tpch = LoadTpch(dir);
    const std::string q10 = tpch::FindQuery("Q10")->sql;

    // The last join adds lineitem to a side holding orders.
    const auto root = PlanOn(*tpch, q10);
    const HashJoinPlanNode* last = TopHashJoin(root.get());
    ASSERT_NE(last, nullptr);
    const bool orders_left = Holds(*last->children[0], "orders");
    ASSERT_NE(orders_left, Holds(*last->children[1], "orders"));
    ASSERT_TRUE(Holds(*last->children[orders_left ? 1 : 0], "lineitem"));
    ASSERT_FALSE(Holds(*last->children[orders_left ? 0 : 1], "lineitem"));

    // It builds the orders side: the window's 611 orders, never the 14,902 returned lineitems.
    const auto count = [&](const std::string& sql) {
        const QueryResult r = ReferenceOn(*tpch, sql);
        return static_cast<int64_t>(r.tuples.at(0).GetValue(r.schema, 0).integer_);
    };
    const int64_t window = count("SELECT COUNT(*) FROM orders WHERE o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01'");
    const int64_t returned = count("SELECT COUNT(*) FROM lineitem WHERE l_returnflag = 'R'");
    ASSERT_GT(window, 0);
    ASSERT_GT(returned, window);
    const Compiled c = RunPlanOn(*tpch, *root);
    EXPECT_EQ(c.top.build_left, orders_left);
    EXPECT_EQ(c.top.build_rows, static_cast<size_t>(window));

    // And its answer is SQLite's.
    test::CsvTable want;
    ASSERT_EQ(test::ReadSqliteAnswer("Q10", &want), "");
    ASSERT_EQ(want.rows.size(), 20u);
    EXPECT_EQ(test::SqliteAnswerDifference("Q10", c.result), "");
    for (const unsigned threads : {1u, 18u}) {
        const QueryResult got = RunOn(*tpch, q10, ExecutionMode::PARALLEL, threads);
        EXPECT_EQ(test::SqliteAnswerDifference("Q10", got), "") << "threads " << threads;
    }
}

//  Spilling

constexpr unsigned kSpillThreads = 4;
constexpr size_t kSpillMorsels = 8;  // enough for every worker
constexpr size_t kMiB = size_t{1} << 20;

const VType kDouble{Kind::DOUBLE, 0, false, TypeId::DECIMAL};
const VType kWide3{Kind::DECIMAL, 3, true, TypeId::DECIMAL};

// One row of a hand-fed join side: slots k, s, v, f, w.
struct JoinRow {
    int64_t k{0};
    std::string s;
    int64_t v{0};
    double f{0.0};
    __int128 w{0};
    uint8_t nulls{0};  // bit s set: slot s is NULL, whatever value sits behind it
};

using JoinRowMaker = std::function<JoinRow(uint32_t)>;

// Slots: k INTEGER, s VARCHAR, v INTEGER, f DOUBLE, w NUMERIC(30,3).
const std::vector<VType>& SideTypes() {
    static const std::vector<VType> types = {kInt, kStr, kInt, kDouble, kWide3};
    return types;
}

// One side's rows: how many, made how, and whether s is dictionary-coded.
struct SideData {
    uint32_t rows{0};
    JoinRowMaker make;
    bool dictionary{false};
    size_t morsels{kSpillMorsels};
};

// Hands out a side's rows in morsels, s plain or dictionary-coded.
// Batches of 2,048, 1,000, 7 and 333 rows in turn.
// A morsel's strings are wiped when its worker starts another or finishes,
// so a join that kept a pointer instead of a copy reads '#'.
class SideInput : public Source {
public:
    struct Local : LocalState {
        std::vector<JoinRow> rows;
        std::vector<std::string> distinct;
        std::vector<StringRef> entries;
        std::vector<uint32_t> codes;
        size_t next{0};
        size_t batch{0};

        ~Local() override { Wipe(); }

        void Wipe() {
            for (JoinRow& r : rows) std::fill(r.s.begin(), r.s.end(), '#');
            for (std::string& s : distinct) std::fill(s.begin(), s.end(), '#');
        }
    };

    explicit SideInput(SideData data) : data_(std::move(data)) {}

    void Prepare(QueryContext&) override {}
    size_t MorselCount() const override { return data_.morsels; }
    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        l.Wipe();
        l.rows.clear();
        l.distinct.clear();
        l.entries.clear();
        l.codes.clear();
        const auto begin = static_cast<uint32_t>(uint64_t{data_.rows} * morsel / data_.morsels);
        const auto end = static_cast<uint32_t>(uint64_t{data_.rows} * (morsel + 1) / data_.morsels);
        for (uint32_t i = begin; i < end; ++i) l.rows.push_back(data_.make(i));
        if (data_.dictionary) {
            std::unordered_map<std::string, uint32_t> code_of;
            for (const JoinRow& r : l.rows) {
                const auto found = code_of.find(r.s);
                if (found != code_of.end()) {
                    l.codes.push_back(found->second);
                    continue;
                }
                const auto code = static_cast<uint32_t>(l.distinct.size());
                code_of.emplace(r.s, code);
                l.distinct.push_back(r.s);
                l.codes.push_back(code);
            }
            for (const std::string& s : l.distinct) l.entries.push_back(Ref(s));
        }
        l.next = 0;
        l.batch = 0;
    }

    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<Local&>(local);
        if (l.next >= l.rows.size()) return false;
        static constexpr uint32_t kSizes[] = {kBatchSize, 1000, 7, 333};
        const auto n = static_cast<uint32_t>(std::min<size_t>(kSizes[l.batch++ % 4], l.rows.size() - l.next));
        ShapeBatch(out, SideTypes());
        out.Reset(n);
        for (uint32_t i = 0; i < n; ++i) {
            const JoinRow& r = l.rows[l.next + i];
            out.slots[0].I64()[i] = r.k;
            out.slots[2].I64()[i] = r.v;
            out.slots[3].F64()[i] = r.f;
            out.slots[4].I128()[i] = r.w;
            if (!data_.dictionary) out.slots[1].Str()[i] = Ref(r.s);
        }
        if (data_.dictionary) {
            out.slots[1].SetDictionary(&l.entries);
            for (uint32_t i = 0; i < n; ++i) out.slots[1].Codes()[i] = l.codes[l.next + i];
        }
        SetNulls(l, n, out);
        l.next += n;
        return true;
    }

private:
    // Flags the batch's NULL slots; a coded NULL string points at entry 0.
    void SetNulls(const Local& l, uint32_t n, Batch& out) const {
        for (uint32_t s = 0; s < out.slots.size(); ++s) {
            const auto null_at = [&](uint32_t i) { return (l.rows[l.next + i].nulls >> s & 1) != 0; };
            bool any = false;
            for (uint32_t i = 0; i < n && !any; ++i) any = null_at(i);
            if (!any) continue;
            uint8_t* flags = out.slots[s].MutableNulls();
            for (uint32_t i = 0; i < n; ++i) {
                flags[i] = null_at(i) ? 1 : 0;
                if (flags[i] != 0 && s == 1 && data_.dictionary) out.slots[1].Codes()[i] = 0;
            }
        }
    }

    SideData data_;
};

// Appends raw bytes.
void AppendRaw(std::string& out, const void* data, size_t n) {
    out.append(static_cast<const char*>(data), n);
}

// What a NULL cell writes in place of its bytes.
constexpr char kNullCell[] = "<NULL>";

// Appends a cell's exact bytes: numbers raw, strings length-prefixed, NULL as kNullCell.
void AppendCell(const Vector& v, uint32_t row, std::string& out) {
    if (v.IsNullAt(row)) {
        out += kNullCell;
        return;
    }
    switch (ArrayOf(v.Type())) {
        case ValueArray::I64: AppendRaw(out, &v.I64()[row], sizeof(int64_t)); break;
        case ValueArray::I128: AppendRaw(out, &v.I128()[row], sizeof(__int128)); break;
        case ValueArray::F64: AppendRaw(out, &v.F64()[row], sizeof(double)); break;
        case ValueArray::STR: {
            const StringRef s = v.StrAt(row);
            AppendRaw(out, &s.size, sizeof(s.size));
            AppendRaw(out, s.data, s.size);
            break;
        }
    }
}

// Keeps every row as its cells' exact bytes;
// done once a watched limit is used up.
class BytesSink : public Sink {
public:
    struct Local : LocalState {
        std::vector<std::string> rows;
    };

    explicit BytesSink(const LimitCounter* limit = nullptr) : limit_(limit) {}

    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        for (uint32_t i = 0; i < in.Active(); ++i) {
            std::string row;
            for (const Vector& v : in.slots) AppendCell(v, in.sel[i], row);
            l.rows.push_back(std::move(row));
        }
    }

    void Combine(std::unique_ptr<LocalState> local) override {
        auto& l = static_cast<Local&>(*local);
        rows.insert(rows.end(), std::make_move_iterator(l.rows.begin()), std::make_move_iterator(l.rows.end()));
    }

    void Finalize(QueryContext&) override {}

    bool Done() const override { return limit_ != nullptr && limit_->Reached(); }

    std::vector<std::string> rows;

private:
    const LimitCounter* limit_;
};

// "" when both hold the same rows, byte for byte, in any order.
std::string BytesDifference(std::vector<std::string> got, std::vector<std::string> want) {
    if (got.size() != want.size()) return std::to_string(got.size()) + " rows, expected " + std::to_string(want.size());
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) return "sorted row " + std::to_string(i) + " differs";
    }
    return "";
}

// "" when both results have the same types and tuples byte for byte, any order.
std::string ExactMultisetDifference(const QueryResult& got, const QueryResult& want) {
    if (got.schema.GetColumnCount() != want.schema.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
        if (got.schema.GetColumn(c).type != want.schema.GetColumn(c).type) return "column " + std::to_string(c) + " has another type";
    }
    const auto bytes = [](const QueryResult& r) {
        std::vector<std::string> out;
        for (const Tuple& t : r.tuples) out.emplace_back(t.GetData(), t.GetLength());
        return out;
    };
    return BytesDifference(bytes(got), bytes(want));
}

// A column reference bound to plan column c, uncompiled.
std::unique_ptr<Expression> RefTo(uint32_t c) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = "c" + std::to_string(c);
    ref->bound_index = c;
    return ref;
}

// An integer literal.
std::unique_ptr<Expression> IntLiteral(int32_t v) {
    auto lit = std::make_unique<Literal>();
    lit->value = Value(v);
    return lit;
}

// left op right over the layout.
std::unique_ptr<CompiledExpr> Compare(BinaryOp::Op op, std::unique_ptr<Expression> left, std::unique_ptr<Expression> right, const InputLayout& in) {
    BinaryOp cmp;
    cmp.op = op;
    cmp.left = std::move(left);
    cmp.right = std::move(right);
    return CompiledExpr::Compile(cmp, in);
}

// A join of two hand-fed sides, on slot 0 by default, keeping every slot.
struct JoinCase {
    SideData build;
    SideData probe;
    bool build_left{false};
    bool residual{false};  // keeps pairs whose left v is below their right v
    std::string label;
    uint32_t build_key_slot{0};
    uint32_t probe_key_slot{0};
    bool nullable{false};  // every slot may hold NULLs
    bool left_outer{false};  // left rows no pair passes go out with NULL right slots
    bool right_outer{false};  // right rows no pair passes go out with NULL left slots
};

// The join's output types: the left side's slots, then the right side's.
std::vector<VType> JoinTypes() {
    std::vector<VType> types = SideTypes();
    types.insert(types.end(), SideTypes().begin(), SideTypes().end());
    return types;
}

// A layout of these types, every slot nullable when asked.
InputLayout LayoutOf(const std::vector<VType>& types, bool nullable) {
    InputLayout in = LayoutOf(types);
    if (nullable) in.slot_nullable.assign(types.size(), 1);
    return in;
}

// The join's output layout: every slot nullable when asked, and each padded side.
InputLayout OutputLayout(const JoinCase& c) {
    InputLayout out = LayoutOf(JoinTypes(), c.nullable);
    const auto side = static_cast<std::ptrdiff_t>(SideTypes().size());
    out.slot_nullable.resize(out.slot_types.size(), 0);
    if (c.left_outer) std::fill(out.slot_nullable.begin() + side, out.slot_nullable.end(), uint8_t{1});
    if (c.right_outer) std::fill(out.slot_nullable.begin(), out.slot_nullable.begin() + side, uint8_t{1});
    return out;
}

// The case's join spec over SideInput batches.
JoinSpec SpecOf(const JoinCase& c) {
    const InputLayout side = LayoutOf(SideTypes(), c.nullable);
    JoinSpec spec;
    spec.build_key = Col(c.build_key_slot, side);
    spec.probe_key = Col(c.probe_key_slot, side);
    spec.build_payload = {0, 1, 2, 3, 4};
    spec.probe_slots = {0, 1, 2, 3, 4};
    spec.types = JoinTypes();
    spec.build_left = c.build_left;
    spec.left_outer = c.left_outer;
    spec.right_outer = c.right_outer;
    if (c.residual) spec.residual = Compare(BinaryOp::Op::LT, RefTo(2), RefTo(7), OutputLayout(c));
    return spec;
}

// How one spill run is set up.
struct JoinSpillConfig {
    unsigned threads{1};
    bool spill_everything{false};
    std::optional<size_t> limit;  // the budget's limit; none means no budget
    size_t held_build{0};         // bytes the test holds on every worker's floor while the builds run
    size_t held_probe{0};         // the same while the probe pipelines run
    int fail_writes{0};           // errno every temp write fails with; 0 for none
    size_t fail_from{0};          // the pipeline whose writes fail first
    bool expect_error{false};     // the run should throw even without failing writes
    size_t load_cap{0};           // most build rows a spilled load holds; 0 for no cap
};

// No budget at all.
JoinSpillConfig Unspilled(unsigned threads) {
    JoinSpillConfig c;
    c.threads = threads;
    return c;
}

// Every breaker spills everything it holds; a budget of just the floors.
JoinSpillConfig Everything(unsigned threads) {
    JoinSpillConfig c = Unspilled(threads);
    c.spill_everything = true;
    c.limit = threads * kWorkerMinimumBytes;
    return c;
}

// The builds get `grants` of shared room between
// them: every floor is held until the probe.
JoinSpillConfig Squeezed(unsigned threads, size_t grants) {
    JoinSpillConfig c = Unspilled(threads);
    c.limit = threads * kWorkerMinimumBytes + grants * kGrantBytes;
    c.held_build = kWorkerMinimumBytes;
    return c;
}

// The pipelines one run executes in order, and what owns their parts.
struct SpillPlan {
    std::vector<std::unique_ptr<Source>> sources;
    std::vector<std::unique_ptr<Operator>> operators;
    std::vector<std::unique_ptr<Sink>> sinks;
    std::vector<Pipeline> pipelines;
    size_t first_probe{1};               // pipelines before this one are builds
    std::vector<const Operator*> joins;  // probe operators, inspected after the run
    BytesSink* out{nullptr};
};

// What a run gave and spilled.
struct JoinSpillResult {
    std::vector<std::string> rows;
    std::vector<HashJoinInfo> joins;  // one per probe operator, in plan order
    uint64_t files{0};
    uint64_t written{0};
    uint64_t read{0};
    uint64_t partitions{0};
    size_t held_after_finalize{0};  // hand-fed runs: the budget's held bytes right after Finalize
    size_t kept_after_finalize{0};  // hand-fed runs: the part of those kept on the floors
    bool floors_free{false};        // hand-fed runs: every worker could take its whole floor then
    bool next_finds_room{false};    // hand-fed runs: every worker could take its floor less the kept cap
    std::string error;              // what the run threw, if it did

    [[nodiscard]] const HashJoinInfo& Join() const { return joins.at(0); }
};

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

// Caps the build rows a spilled load holds, while alive.
class LoadCapScope {
public:
    explicit LoadCapScope(size_t most) { SetHashJoinLoadRowsForTest(most); }
    ~LoadCapScope() { SetHashJoinLoadRowsForTest(0); }
    LoadCapScope(const LoadCapScope&) = delete;
    LoadCapScope& operator=(const LoadCapScope&) = delete;
};

// Picks the child a compiled hash join builds while alive; by estimate again afterwards.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// Lowers the kept cap while alive; the default cap again afterwards.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { SetKeptFloorBytesForTest(kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// Runs a hook with each new temp file's path while alive.
class OpenHookScope {
public:
    explicit OpenHookScope(std::function<void(const std::string&)> hook) { TempFile::SetOpenHookForTest(std::move(hook)); }
    ~OpenHookScope() { TempFile::SetOpenHookForTest(nullptr); }
    OpenHookScope(const OpenHookScope&) = delete;
    OpenHookScope& operator=(const OpenHookScope&) = delete;
};

// Opens a second descriptor on every new temp file while alive; closes them when done.
class SecondDescriptors {
public:
    SecondDescriptors() {
        TempFile::SetOpenHookForTest([this](const std::string& path) {
            const int fd = ::open(path.c_str(), O_RDWR);
            const std::lock_guard<std::mutex> lock(mutex_);
            fds_.push_back(fd);
        });
    }
    ~SecondDescriptors() { Close(); }
    SecondDescriptors(const SecondDescriptors&) = delete;
    SecondDescriptors& operator=(const SecondDescriptors&) = delete;

    // Flips every bit of the byte at offset in
    // each file open so far; how many it flipped.
    size_t FlipByte(uint64_t offset) {
        const std::lock_guard<std::mutex> lock(mutex_);
        size_t flipped = 0;
        for (const int fd : fds_) {
            unsigned char b = 0;
            if (fd < 0 || ::pread(fd, &b, 1, static_cast<off_t>(offset)) != 1) continue;
            b = static_cast<unsigned char>(~b);
            if (::pwrite(fd, &b, 1, static_cast<off_t>(offset)) == 1) ++flipped;
        }
        return flipped;
    }

    // Stops watching and closes every descriptor.
    void Close() {
        TempFile::SetOpenHookForTest(nullptr);
        const std::lock_guard<std::mutex> lock(mutex_);
        for (const int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
        fds_.clear();
    }

private:
    std::mutex mutex_;
    std::vector<int> fds_;
};

// The spill partition of a lone INTEGER key at one level.
size_t KeyPartition(int64_t k, int level = 0) {
    return SpillPartitionOf(detail::FoldKey(0, static_cast<uint64_t>(k)), level);
}

// The first `per` keys from 0 up that land in each level-0 partition.
std::vector<std::vector<int64_t>> KeysByPartition(size_t per) {
    std::vector<std::vector<int64_t>> keys(kSpillPartitions);
    size_t full = 0;
    for (int64_t k = 0; full < kSpillPartitions; ++k) {
        std::vector<int64_t>& mine = keys[KeyPartition(k)];
        if (mine.size() == per) continue;
        mine.push_back(k);
        if (mine.size() == per) ++full;
    }
    return keys;
}

// The first n keys from 0 up that land in level-0 partition q.
std::vector<int64_t> KeysIn(size_t q, size_t n) {
    std::vector<int64_t> keys;
    for (int64_t k = 0; keys.size() < n; ++k) {
        if (KeyPartition(k) == q) keys.push_back(k);
    }
    return keys;
}

// A plain side row: strings of `len` bytes that change
// with i, v = i, f and w from i.
JoinRow PlainRow(int64_t k, uint32_t i, size_t len = 12) {
    std::string s = "s" + std::to_string(i) + "-";
    s.resize(len, static_cast<char>('a' + i % 26));
    return JoinRow{k, s, static_cast<int64_t>(i), i * 0.25 - 7.5, static_cast<__int128>(i) * 1000003 - 4000000};
}

// True when the directory has no entries, or doesn't exist yet.
bool DirEmpty(const std::string& dir) {
    std::error_code ec;
    return !std::filesystem::exists(dir, ec) || std::filesystem::is_empty(dir, ec);
}

// Runs a plan's pipelines in order under the config, spilling into temp_dir, on pool
// past one thread; between(i, budget) runs before pipeline i > 0. Afterwards no grant,
// temp file or descriptor is left.
JoinSpillResult RunSpillIn(const std::string& temp_dir, WorkerPool* pool, const std::string& label, const JoinSpillConfig& cfg,
                           const std::function<SpillPlan()>& make, const std::function<void(size_t, MemoryBudget*)>& between = {}) {
    const std::string where = label + ", " + std::to_string(cfg.threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                              (cfg.limit ? ", limit " + std::to_string(*cfg.limit) : "") + ", held " + std::to_string(cfg.held_build) + " / " +
                              std::to_string(cfg.held_probe);
    const size_t descriptors = OpenDescriptors();
    EXPECT_GT(descriptors, 0u) << "can't list /dev/fd";
    // The budget comes first, so everything counted in it goes before it.
    std::optional<MemoryBudget> budget;
    if (cfg.limit) budget.emplace(*cfg.limit, cfg.threads);
    MemoryBudget* b = budget ? &*budget : nullptr;
    std::vector<MemoryReservation> held;
    const auto hold = [&](size_t bytes) {
        held.clear();
        for (unsigned w = 0; w < cfg.threads && bytes > 0; ++w) {
            held.emplace_back(b, w);
            EXPECT_TRUE(held.back().Grow(bytes)) << where;
        }
    };
    SpillCounters counters;
    JoinSpillResult result;
    {
        const LoadCapScope cap(cfg.load_cap);
        SpillPlan plan = make();
        QueryContext ctx{nullptr, nullptr, cfg.threads, cfg.threads > 1 ? pool : nullptr};
        ctx.budget = b;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir;
        ctx.spill_everything = cfg.spill_everything;
        try {
            std::optional<FailWritesScope> fail;
            hold(cfg.held_build);
            for (size_t i = 0; i < plan.pipelines.size(); ++i) {
                if (i == plan.first_probe) hold(cfg.held_probe);
                if (i > 0 && between) between(i, b);
                if (cfg.fail_writes != 0 && i == cfg.fail_from) fail.emplace(cfg.fail_writes);
                RunPipeline(plan.pipelines[i], ctx);
            }
        } catch (const std::exception& e) {
            result.error = e.what();
        }
        for (const Operator* op : plan.joins) result.joins.push_back(InspectHashJoin(*op).value_or(HashJoinInfo{}));
        if (plan.out != nullptr) result.rows = std::move(plan.out->rows);
    }
    held.clear();
    EXPECT_EQ(result.error.empty(), cfg.fail_writes == 0 && !cfg.expect_error) << where << ": " << result.error;
    if (!cfg.limit && !cfg.spill_everything) EXPECT_EQ(counters.files.load(), 0u) << where;
    if (b != nullptr) EXPECT_EQ(b->HeldBytes(), 0u) << where;
    EXPECT_TRUE(DirEmpty(temp_dir)) << where;
    EXPECT_EQ(OpenDescriptors(), descriptors) << where;
    result.files = counters.files.load();
    result.written = counters.bytes_written.load();
    result.read = counters.bytes_read.load();
    result.partitions = counters.partitions.load();
    return result;
}

// The build pipeline, then the probe pipeline through `above` into a bytes sink.
SpillPlan OneJoin(const JoinCase& c, std::vector<std::unique_ptr<Operator>> above = {}, const LimitCounter* limit = nullptr) {
    SpillPlan plan;
    auto made = MakeHashJoin(SpecOf(c));
    plan.sources.push_back(std::make_unique<SideInput>(c.build));
    plan.sources.push_back(std::make_unique<SideInput>(c.probe));
    plan.joins.push_back(made.second.get());
    auto out = std::make_unique<BytesSink>(limit);
    plan.out = out.get();
    plan.pipelines.push_back(Pipeline{plan.sources[0].get(), {}, made.first.get(), {}});
    Pipeline probe{plan.sources[1].get(), {made.second.get()}, out.get(), {0}};
    for (auto& op : above) probe.operators.push_back(op.get());
    plan.pipelines.push_back(std::move(probe));
    plan.sinks.push_back(std::move(made.first));
    plan.sinks.push_back(std::move(out));
    plan.operators.push_back(std::move(made.second));
    for (auto& op : above) plan.operators.push_back(std::move(op));
    return plan;
}

class ParallelHashJoinSpillTest : public ParallelHashJoinTest {
protected:
    std::string temp_dir_;
    std::unique_ptr<WorkerPool> pool_;

    void SetUp() override {
        ParallelHashJoinTest::SetUp();
        temp_dir_ = TempPath("_spill_dir");
        std::filesystem::remove_all(temp_dir_);
        db_->SetTempDirectory(temp_dir_);
        pool_ = std::make_unique<WorkerPool>(kSpillThreads);
    }

    void TearDown() override {
        pool_.reset();
        ParallelHashJoinTest::TearDown();
        std::filesystem::remove_all(temp_dir_);
    }

    // The temp directory has no entries, or doesn't exist yet.
    bool TempDirEmpty() const { return DirEmpty(temp_dir_); }

    // RunSpillIn on this fixture's temp directory and workers.
    JoinSpillResult RunSpill(const std::string& label, const JoinSpillConfig& cfg, const std::function<SpillPlan()>& make,
                             const std::function<void(size_t, MemoryBudget*)>& between = {}) {
        return RunSpillIn(temp_dir_, pool_.get(), label, cfg, make, between);
    }

    // One join's run with no extra steps.
    JoinSpillResult RunJoin(const JoinCase& c, const JoinSpillConfig& cfg, const std::function<void(size_t, MemoryBudget*)>& between = {}) {
        return RunSpill(c.label, cfg, [&c] { return OneJoin(c); }, between);
    }

    // A query with these threads, spilling everything or not.
    QueryResult RunWith(const std::string& sql, unsigned threads, bool spill_everything, bool analyze = false) {
        QueryOptions options;
        options.mode = ExecutionMode::PARALLEL;
        options.threads = threads;
        options.spill_everything = spill_everything;
        options.analyze = analyze;
        return db_->ExecuteSQL(sql, options);
    }

    // A join on k keeping only each side's v, so its rows hold no strings.
    // The output is the probe's v, then the build's.
    static JoinSpec NarrowSpec() {
        const InputLayout side = LayoutOf(SideTypes());
        JoinSpec spec;
        spec.build_key = Col(0, side);
        spec.probe_key = Col(0, side);
        spec.build_payload = {2};
        spec.probe_slots = {2};
        spec.types = {kInt, kInt};
        return spec;
    }

    // True when a fresh reservation on every worker can take `bytes` of its floor.
    // The shared pool is filled first, so a probe can't borrow shared room
    // to cover a grant left on a floor.
    static bool FloorsFree(MemoryBudget& budget, unsigned workers, size_t bytes = kWorkerMinimumBytes) {
        MemoryReservation filler(&budget, 0);
        if (!filler.Pool({})) return false;  // shared grants only from now on
        while (filler.Grow(kGrantBytes)) {}
        for (unsigned w = 0; w < workers; ++w) {
            MemoryReservation probe(&budget, w);
            if (!probe.Grow(bytes)) return false;
        }
        return true;
    }

    // Feeds one morsel of a side to a build worker's local.
    static void Feed(const Sink& sink, LocalState& local, const SideInput& in, size_t morsel) {
        auto source = in.MakeLocal();
        in.StartMorsel(morsel, *source);
        Batch b;
        while (in.NextBatch(*source, b)) sink.Consume(b, local);
    }

    // Probes a finalized join through a pipeline, so spilled partitions join in its spill phase.
    static std::vector<std::string> Probe(Operator& join, const SideData& probe, QueryContext& ctx) {
        SideInput in(probe);
        BytesSink out;
        Pipeline p{&in, {&join}, &out, {}};
        RunPipeline(p, ctx);
        return std::move(out.rows);
    }

    // A narrow join fed by hand, morsel m to worker m % workers, then probed.
    // Finalize uses pool when set. Afterwards no grant or temp file is left.
    JoinSpillResult HandFedJoin(const SideData& build, const SideData& probe, std::optional<size_t> limit, unsigned workers, WorkerPool* pool) {
        std::optional<MemoryBudget> budget;
        if (limit) budget.emplace(*limit, workers);
        SpillCounters counters;
        JoinSpillResult result;
        {
            auto made = MakeHashJoin(NarrowSpec());
            QueryContext ctx{nullptr, nullptr, workers, pool};
            ctx.budget = budget ? &*budget : nullptr;
            ctx.spill = &counters;
            ctx.temp_dir = &temp_dir_;
            const SideInput in(build);
            for (unsigned w = 0; w < workers; ++w) {
                auto local = made.first->MakeWorkerLocal(ctx, w);
                for (size_t m = w; m < build.morsels; m += workers) Feed(*made.first, *local, in, m);
                made.first->Combine(std::move(local));
            }
            made.first->Finalize(ctx);
            if (budget) {
                result.held_after_finalize = budget->HeldBytes();
                for (unsigned w = 0; w < workers; ++w) result.kept_after_finalize += budget->KeptBytes(w);
                result.floors_free = FloorsFree(*budget, workers);
                result.next_finds_room = FloorsFree(*budget, workers, kWorkerMinimumBytes - kKeptFloorBytes);
            }
            result.rows = Probe(*made.second, probe, ctx);
            result.joins.push_back(*InspectHashJoin(*made.second));
        }
        if (budget) EXPECT_EQ(budget->HeldBytes(), 0u);
        EXPECT_TRUE(TempDirEmpty());
        result.files = counters.files.load();
        result.written = counters.bytes_written.load();
        result.partitions = counters.partitions.load();
        return result;
    }
};

TEST_F(ParallelHashJoinSpillTest, BuildSpillsLargestPartitionsFirst) {
    // Partition q holds (q + 1) * 40 build rows over 10 keys. Each partition's
    // rows arrive at its share's pace, so at any moment the higher partition holds more.
    const auto keys = KeysByPartition(10);
    struct Placed {
        double at;
        int64_t k;
    };
    std::vector<Placed> placed;
    for (size_t q = 0; q < kSpillPartitions; ++q) {
        const size_t n = (q + 1) * 40;
        for (size_t j = 0; j < n; ++j) placed.push_back(Placed{(static_cast<double>(j) + 0.5) / static_cast<double>(n), keys[q][j % 10]});
    }
    std::stable_sort(placed.begin(), placed.end(), [](const Placed& a, const Placed& b) { return a.at < b.at; });
    std::vector<int64_t> build_keys;
    for (const Placed& p : placed) build_keys.push_back(p.k);
    std::vector<int64_t> probe_keys;
    for (const auto& mine : keys) probe_keys.insert(probe_keys.end(), mine.begin(), mine.end());

    JoinCase c;
    c.label = "largest first";
    c.build = SideData{static_cast<uint32_t>(build_keys.size()), [&build_keys](uint32_t i) { return PlainRow(build_keys[i], i, 24); }};
    c.probe = SideData{static_cast<uint32_t>(probe_keys.size()), [&probe_keys](uint32_t i) { return PlainRow(probe_keys[i], i); }};
    const JoinSpillResult want = RunJoin(c, Unspilled(1));
    ASSERT_EQ(want.rows.size(), build_keys.size());

    for (const unsigned threads : {1u, kSpillThreads}) {
        // The builds get one shared grant between them.
        const JoinSpillResult got = RunJoin(c, Squeezed(threads, 1));
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
        EXPECT_GT(got.files, 0u);
        EXPECT_GT(got.written, 0u);
        const HashJoinInfo& info = got.Join();
        EXPECT_GT(info.spilled_partitions, 0u);
        EXPECT_EQ(got.partitions, info.spilled_partitions);
        EXPECT_EQ(static_cast<size_t>(__builtin_popcountll(info.spilled_mask)), info.spilled_partitions);
        EXPECT_EQ(info.build_rows, build_keys.size());
        // Several workers sharing one grant may each spill all they hold; one worker keeps some.
        if (threads > 1) continue;
        EXPECT_LT(info.spilled_partitions, kSpillPartitions);
        // One worker marks the largest partition each time, so the spilled ones are the highest.
        const size_t kept = kSpillPartitions - info.spilled_partitions;
        EXPECT_EQ(info.spilled_mask, ~uint64_t{0} << kept) << std::hex << info.spilled_mask;
    }
}

TEST_F(ParallelHashJoinSpillTest, ProbeRowsOfSpilledPartitionsReenter) {
    // 600 keys, 12 build rows of about 1,100 bytes
    // and 3 probe rows each, in every partition.
    JoinCase c;
    c.label = "reenter";
    c.build = SideData{7200, [](uint32_t i) { return PlainRow(i % 600, i, 1000); }};
    c.probe = SideData{1800, [](uint32_t i) { return PlainRow(i % 600, i, 30); }, true};

    // A filter on the build side's v, then COUNT,
    // SUM(v), MIN(s), SUM(w) of it by the probe key.
    const auto make = [&c] {
        SpillPlan plan;
        auto join = MakeHashJoin(SpecOf(c));
        const InputLayout out = LayoutOf(JoinTypes());
        auto filter = std::make_unique<FilterOperator>(Compare(BinaryOp::Op::LT, RefTo(7), IntLiteral(5000), out));
        AggregateSpec agg;
        agg.keys.push_back(Col(0, out));
        agg.out_types.push_back(kInt);
        for (const auto& [func, col] : std::vector<std::pair<Aggregate::Func, int>>{
                 {Aggregate::Func::COUNT, -1}, {Aggregate::Func::SUM, 7}, {Aggregate::Func::MIN, 6}, {Aggregate::Func::SUM, 9}}) {
            agg.funcs.push_back(func);
            agg.args.push_back(col < 0 ? nullptr : Col(static_cast<uint32_t>(col), out));
            agg.out_types.push_back(AggregateOutputType(func, agg.args.back().get()));
        }
        auto grouped = MakeHashAggregate(std::move(agg));
        auto rows = std::make_unique<BytesSink>();
        plan.out = rows.get();
        plan.sources.push_back(std::make_unique<SideInput>(c.build));
        plan.sources.push_back(std::make_unique<SideInput>(c.probe));
        plan.joins.push_back(join.second.get());
        plan.pipelines.push_back(Pipeline{plan.sources[0].get(), {}, join.first.get(), {}});
        plan.pipelines.push_back(Pipeline{plan.sources[1].get(), {join.second.get(), filter.get()}, grouped.first.get(), {0}});
        plan.pipelines.push_back(Pipeline{grouped.second.get(), {}, rows.get(), {1}});
        plan.sources.push_back(std::move(grouped.second));
        plan.sinks.push_back(std::move(join.first));
        plan.sinks.push_back(std::move(grouped.first));
        plan.sinks.push_back(std::move(rows));
        plan.operators.push_back(std::move(join.second));
        plan.operators.push_back(std::move(filter));
        return plan;
    };
    const JoinSpillResult want = RunSpill(c.label, Unspilled(1), make);
    ASSERT_EQ(want.rows.size(), 600u);

    for (const unsigned threads : {1u, kSpillThreads}) {
        EXPECT_EQ(BytesDifference(RunSpill(c.label, Unspilled(threads), make).rows, want.rows), "") << threads << " threads";
        for (const JoinSpillConfig& cfg : {Everything(threads), Squeezed(threads, 1)}) {
            const JoinSpillResult got = RunSpill(c.label, cfg, make);
            EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads, everything " << cfg.spill_everything;
            EXPECT_GT(got.files, 0u);
            EXPECT_GT(got.written, 0u);
            EXPECT_GT(got.Join().spilled_partitions, 0u);
            EXPECT_GT(got.Join().partitions_started, 0u);
        }
    }
}

TEST_F(ParallelHashJoinSpillTest, TwoSpilledJoinsInOnePipeline) {
    // The first join's output meets the second build on the first build's v.
    const SideData first_build{6000, [](uint32_t i) { return JoinRow{i % 500, "a" + std::to_string(i), i % 300, i * 0.5, i}; }};
    const SideData second_build{600, [](uint32_t i) { return PlainRow(i % 300, i, 20); }, true};
    const SideData probe{2000, [](uint32_t i) { return PlainRow(i % 600, i); }};
    const auto make = [&] {
        SpillPlan plan;
        JoinCase first;
        first.build = first_build;
        auto a = MakeHashJoin(SpecOf(first));
        std::vector<VType> a_out = JoinTypes();
        JoinSpec spec;
        spec.build_key = Col(0, LayoutOf(SideTypes()));
        spec.probe_key = Col(7, LayoutOf(a_out));
        spec.build_payload = {0, 1, 2, 3, 4};
        spec.probe_slots = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        spec.types = a_out;
        spec.types.insert(spec.types.end(), SideTypes().begin(), SideTypes().end());
        auto b = MakeHashJoin(std::move(spec));
        auto rows = std::make_unique<BytesSink>();
        plan.out = rows.get();
        plan.sources.push_back(std::make_unique<SideInput>(first_build));
        plan.sources.push_back(std::make_unique<SideInput>(second_build));
        plan.sources.push_back(std::make_unique<SideInput>(probe));
        plan.joins = {a.second.get(), b.second.get()};
        plan.pipelines.push_back(Pipeline{plan.sources[0].get(), {}, a.first.get(), {}});
        plan.pipelines.push_back(Pipeline{plan.sources[1].get(), {}, b.first.get(), {}});
        plan.pipelines.push_back(Pipeline{plan.sources[2].get(), {a.second.get(), b.second.get()}, rows.get(), {0, 1}});
        plan.first_probe = 2;
        plan.sinks.push_back(std::move(a.first));
        plan.sinks.push_back(std::move(b.first));
        plan.sinks.push_back(std::move(rows));
        plan.operators.push_back(std::move(a.second));
        plan.operators.push_back(std::move(b.second));
        return plan;
    };
    const JoinSpillResult want = RunSpill("two joins", Unspilled(1), make);
    ASSERT_GT(want.rows.size(), 10000u);

    for (const unsigned threads : {1u, kSpillThreads}) {
        EXPECT_EQ(BytesDifference(RunSpill("two joins", Unspilled(threads), make).rows, want.rows), "") << threads << " threads";
        // Both builds spill everything, so every row the second join sees came out of the
        // first join's spill phase, and the second join spills those in turn.
        const JoinSpillResult got = RunSpill("two joins", Everything(threads), make);
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
        ASSERT_EQ(got.joins.size(), 2u);
        for (const HashJoinInfo& info : got.joins) {
            EXPECT_GT(info.spilled_partitions, 0u);
            EXPECT_EQ(info.spilled_partitions, static_cast<size_t>(__builtin_popcountll(info.spilled_mask)));
            EXPECT_GT(info.partitions_started, 0u);
        }
        EXPECT_GT(got.files, 0u);
        EXPECT_GT(got.written, 0u);
        EXPECT_EQ(got.partitions, got.joins[0].spilled_partitions + got.joins[1].spilled_partitions);
    }
}

TEST_F(ParallelHashJoinSpillTest, RecursiveSplit) {
    // 2,000 keys of one level-0 partition, 4 build rows and 2 probe rows each.
    const std::vector<int64_t> keys = KeysIn(5, 2000);
    JoinCase c;
    c.label = "split";
    c.build = SideData{8000, [&keys](uint32_t i) { return PlainRow(keys[i % 2000], i); }};
    c.probe = SideData{4000, [&keys](uint32_t i) { return PlainRow(keys[(i * 7) % 2000], i); }};
    c.residual = true;
    const JoinSpillResult want = RunJoin(c, Unspilled(1));
    ASSERT_GT(want.rows.size(), 1000u);

    for (const unsigned threads : {1u, kSpillThreads}) {
        // The test cap: the partition's 8,000 rows won't load whole, so it splits once.
        JoinSpillConfig capped = Everything(threads);
        capped.load_cap = 1000;
        const JoinSpillResult got = RunJoin(c, capped);
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
        EXPECT_EQ(got.Join().spilled_partitions, 1u);
        EXPECT_EQ(got.Join().partitions_started, 1u);
        EXPECT_EQ(got.Join().splits, 1u);
        EXPECT_EQ(got.Join().chunked_pieces, 0u);
        EXPECT_EQ(got.partitions, 1u);
        EXPECT_GT(got.files, 0u);
        EXPECT_GT(got.written, 0u);
        if (threads == 1) EXPECT_EQ(got.files, 4u) << "a build and a probe file, then one of each from the split";

        // The budget: the probe's worker has one grant, less than the partition needs,
        // but enough for each piece of a split.
        JoinSpillConfig tight = Everything(threads);
        tight.held_probe = kWorkerMinimumBytes - kGrantBytes;
        JoinCase wide = c;
        wide.build = SideData{40000, [&keys](uint32_t i) { return PlainRow(keys[i % 2000], i, 40); }};
        const JoinSpillResult wide_want = RunJoin(wide, Unspilled(1));
        const JoinSpillResult split = RunJoin(wide, tight);
        EXPECT_EQ(BytesDifference(split.rows, wide_want.rows), "") << threads << " threads";
        EXPECT_EQ(split.Join().splits, 1u);
        EXPECT_EQ(split.Join().chunked_pieces, 0u);
        EXPECT_GT(split.written, 0u);
    }
}

TEST_F(ParallelHashJoinSpillTest, OneKeyBiggerThanTheBudget) {
    // Key 7 holds 30,000 of 33,334 build rows (90%), about 9 MB, past one grant.
    // The other keys share its level-0 partition.
    std::vector<int64_t> others;
    for (const int64_t k : KeysIn(KeyPartition(7), 601)) {
        if (k != 7) others.push_back(k);
    }
    ASSERT_GE(others.size(), 600u);
    JoinCase c;
    c.label = "one big key";
    c.build = SideData{33334, [&others](uint32_t i) { return PlainRow(i < 30000 ? 7 : others[i % 500], i, 200); }};
    c.probe = SideData{2002, [&others](uint32_t i) { return PlainRow(i < 2 ? 7 : others[i % 600], i); }};
    const JoinSpillResult want = RunJoin(c, Unspilled(1));
    ASSERT_GT(want.rows.size(), 60000u);

    for (const unsigned threads : {1u, kSpillThreads}) {
        // Each probe worker has one grant, so key 7's rows load in chunks.
        JoinSpillConfig cfg = Everything(threads);
        cfg.held_probe = kWorkerMinimumBytes - kGrantBytes;
        const JoinSpillResult got = RunJoin(c, cfg);
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
        EXPECT_EQ(got.Join().spilled_partitions, 1u);
        EXPECT_GE(got.Join().chunked_pieces, 1u);
        EXPECT_GE(got.Join().loads, got.Join().chunked_pieces + 2) << "key 7's piece loads in several chunks";
        EXPECT_GT(got.files, 0u);
        EXPECT_GT(got.written, 0u);

        // With the test cap instead of the budget: a
        // split that leaves every row in one piece.
        JoinCase alone = c;
        alone.build = SideData{3000, [](uint32_t i) { return PlainRow(7, i); }};
        alone.probe = SideData{50, [](uint32_t i) { return PlainRow(i % 2 == 0 ? 7 : 8, i); }};
        const JoinSpillResult alone_want = RunJoin(alone, Unspilled(1));
        JoinSpillConfig capped = Everything(threads);
        capped.load_cap = 300;
        const JoinSpillResult chunked = RunJoin(alone, capped);
        EXPECT_EQ(BytesDifference(chunked.rows, alone_want.rows), "") << threads << " threads";
        EXPECT_EQ(chunked.Join().splits, 1u);
        EXPECT_EQ(chunked.Join().chunked_pieces, 1u);
        EXPECT_GE(chunked.Join().loads, 3u) << "a block or two per chunk";
        EXPECT_GT(chunked.files, 0u);
        EXPECT_GT(chunked.written, 0u);
    }
}

TEST_F(ParallelHashJoinSpillTest, EmptyBuildAndAlmostNoBudget) {
    const SideData probe{5000, [](uint32_t i) { return PlainRow(i % 700, i); }};
    for (const unsigned threads : {1u, kSpillThreads}) {
        // A budget whose floors are all held, from the first row to the last.
        JoinSpillConfig none = Unspilled(threads);
        none.limit = threads * kWorkerMinimumBytes;
        none.held_build = kWorkerMinimumBytes;
        none.held_probe = kWorkerMinimumBytes;
        JoinSpillConfig none_everything = none;
        none_everything.spill_everything = true;

        // An empty build side never spills, whatever the budget.
        JoinCase empty;
        empty.label = "empty build";
        empty.build = SideData{0, [](uint32_t i) { return PlainRow(0, i); }};
        empty.probe = probe;
        for (const JoinSpillConfig& cfg : {Unspilled(threads), Everything(threads), none, none_everything}) {
            const JoinSpillResult got = RunJoin(empty, cfg);
            EXPECT_TRUE(got.rows.empty()) << threads << " threads";
            EXPECT_EQ(got.files, 0u);
            EXPECT_EQ(got.Join().spilled_partitions, 0u);
            EXPECT_EQ(got.Join().build_rows, 0u);
        }

        // A few build rows with no memory at all: every row
        // spills, and the phase loads one block at a time.
        JoinCase few = empty;
        few.label = "few rows";
        few.build = SideData{50, [](uint32_t i) { return PlainRow(i * 13 % 700, i); }};
        const JoinSpillResult want = RunJoin(few, Unspilled(1));
        ASSERT_GT(want.rows.size(), 0u);
        for (const JoinSpillConfig& cfg : {none, none_everything}) {
            const JoinSpillResult got = RunJoin(few, cfg);
            EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
            EXPECT_GT(got.files, 0u);
            EXPECT_GT(got.written, 0u);
            EXPECT_GT(got.Join().spilled_partitions, 0u);
        }
    }
}

TEST_F(ParallelHashJoinSpillTest, PayloadStringsSurvive) {
    // Strings on both sides: empty, multibyte, 8,000 bytes and short, plain and coded.
    const auto text = [](uint32_t i) -> std::string {
        switch (i % 5) {
            case 0: return "";
            case 1: return "épée ünï " + std::to_string(i % 7);
            case 2: return BigText(i % 3);
            case 3: return "w" + std::to_string(i % 11);
            default: return kWords[i % 5];
        }
    };
    for (const bool dictionary : {false, true}) {
        for (const bool build_left : {false, true}) {
            JoinCase c;
            c.label = std::string("strings") + (dictionary ? ", coded" : "") + (build_left ? ", build left" : "");
            c.build_left = build_left;
            c.build = SideData{3000, [&text](uint32_t i) { return JoinRow{i % 300, text(i), i, -0.0, -static_cast<__int128>(i)}; }, dictionary};
            c.probe = SideData{3000, [&text](uint32_t i) { return JoinRow{(i * 7) % 350, text(i + 2), i, i * 1.5, i}; }, dictionary};
            const JoinSpillResult want = RunJoin(c, Unspilled(1));
            ASSERT_GT(want.rows.size(), 1000u);
            for (const unsigned threads : {1u, kSpillThreads}) {
                for (const JoinSpillConfig& cfg : {Everything(threads), Squeezed(threads, 1)}) {
                    const JoinSpillResult got = RunJoin(c, cfg);
                    EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << c.label << ", " << threads << " threads";
                    EXPECT_GT(got.files, 0u);
                    EXPECT_GT(got.written, 0u);
                    EXPECT_GT(got.Join().spilled_partitions, 0u);
                }
            }
        }
    }

    // Through SQL: the l and r tables, spilled against unspilled, byte for byte.
    const std::string sql = "SELECT l_k, l_v, l_s, r_k, r_w, r_t FROM l JOIN r ON l_k = r_k";
    const QueryResult want = RunWith(sql, 1, false, true);
    for (const unsigned threads : {1u, 2u}) {
        const QueryResult got = RunWith(sql, threads, true, true);
        EXPECT_EQ(ExactMultisetDifference(got, want), "") << threads << " threads";
        const ParallelQueryStats& stats = db_->LastParallelStats();
        EXPECT_GT(stats.spill_files, 0u);
        EXPECT_GT(stats.spill_bytes_written, 0u);
        EXPECT_GT(stats.spill_partitions, 0u);
        // Analyze charges the spill phase's rows to the join, as morsels' are.
        ASSERT_EQ(got.profile.operators.size(), want.profile.operators.size());
        for (size_t i = 0; i < got.profile.operators.size(); ++i) {
            EXPECT_EQ(got.profile.operators[i].name, want.profile.operators[i].name);
            EXPECT_EQ(got.profile.operators[i].rows, want.profile.operators[i].rows) << got.profile.operators[i].name;
        }
    }
    EXPECT_TRUE(TempDirEmpty());
}

TEST_F(ParallelHashJoinSpillTest, LimitStopsTheSpillPhase) {
    // 640 keys over every partition, 10 build rows each; a LIMIT 5 above the join.
    const auto keys = KeysByPartition(10);
    std::vector<int64_t> all;
    for (const auto& mine : keys) all.insert(all.end(), mine.begin(), mine.end());
    JoinCase c;
    c.label = "limit";
    c.build = SideData{6400, [&all](uint32_t i) { return PlainRow(all[i % 640], i); }};
    c.probe = SideData{640, [&all](uint32_t i) { return PlainRow(all[i], i); }};
    const JoinSpillResult every = RunJoin(c, Unspilled(1));
    ASSERT_EQ(every.rows.size(), 6400u);

    const auto make = [&c] {
        std::vector<std::unique_ptr<Operator>> above;
        auto limit = std::make_unique<LimitOperator>(5);
        const LimitCounter* counter = &limit->Counter();
        above.push_back(std::move(limit));
        return OneJoin(c, std::move(above), counter);
    };
    for (const unsigned threads : {1u, kSpillThreads}) {
        const JoinSpillResult got = RunSpill(c.label, Everything(threads), make);
        ASSERT_EQ(got.rows.size(), 5u) << threads << " threads";
        for (const std::string& row : got.rows) EXPECT_NE(std::find(every.rows.begin(), every.rows.end(), row), every.rows.end());
        EXPECT_EQ(got.Join().spilled_partitions, kSpillPartitions);
        EXPECT_GT(got.Join().partitions_started, 0u);
        EXPECT_LT(got.Join().partitions_started, kSpillPartitions / 2) << threads << " threads";
        EXPECT_LT(got.read, got.written);
    }
}

TEST_F(ParallelHashJoinSpillTest, FailedWriteLeavesNothingBehind) {
    const std::string reason = "out of temp space in " + temp_dir_ + " while spilling: " + std::strerror(ENOSPC);
    JoinCase c;
    c.label = "failing";
    c.build = SideData{20000, [](uint32_t i) { return PlainRow(i % 700, i, 300); }};
    c.probe = SideData{3000, [](uint32_t i) { return PlainRow(i % 700, i, 300); }};
    const JoinSpillResult want = RunJoin(c, Unspilled(1));

    // One partition and one morsel per side: the
    // third temp file is the spill phase's split.
    const std::vector<int64_t> keys = KeysIn(9, 500);
    JoinCase one = c;
    one.build = SideData{20000, [&keys](uint32_t i) { return PlainRow(keys[i % 500], i, 300); }, false, 1};
    one.probe = SideData{3000, [&keys](uint32_t i) { return PlainRow(keys[i % 500], i, 300); }, false, 1};

    for (const unsigned threads : {1u, kSpillThreads}) {
        // In the build, then in the probe's morsels.
        for (const size_t from : {size_t{0}, size_t{1}}) {
            JoinSpillConfig cfg = Everything(threads);
            cfg.fail_writes = ENOSPC;
            cfg.fail_from = from;
            const JoinSpillResult failed = RunJoin(c, cfg);
            EXPECT_EQ(failed.error, reason) << threads << " threads, from " << from;
            EXPECT_TRUE(failed.rows.empty());
        }
        // In the spill phase, splitting a partition past the cap.
        {
            JoinSpillConfig cfg = Everything(threads);
            cfg.expect_error = true;
            cfg.load_cap = 2000;
            std::atomic<int> opened{0};
            const OpenHookScope hook([&opened](const std::string&) {
                if (opened.fetch_add(1) == 2) TempFile::FailWritesForTest(ENOSPC);
            });
            const JoinSpillResult failed = RunJoin(one, cfg);
            TempFile::FailWritesForTest(0);
            EXPECT_GE(opened.load(), 3) << threads << " threads";
            EXPECT_EQ(failed.error, reason) << threads << " threads, in the split";
        }
        // The next join answers.
        const JoinSpillResult next = RunJoin(c, Everything(threads));
        EXPECT_EQ(BytesDifference(next.rows, want.rows), "") << threads << " threads";
        EXPECT_GT(next.files, 0u);
    }
}

TEST_F(ParallelHashJoinSpillTest, DamagedSpillIsRefused) {
    JoinCase c;
    c.label = "damaged";
    c.build = SideData{4000, [](uint32_t i) { return PlainRow(i % 400, i); }};
    c.probe = SideData{1000, [](uint32_t i) { return PlainRow(i % 400, i); }};
    for (const unsigned threads : {1u, kSpillThreads}) {
        SecondDescriptors second;
        size_t flipped = 0;
        JoinSpillConfig cfg = Everything(threads);
        cfg.expect_error = true;
        // Between the pipelines, a byte of every build file's first block's payload flips.
        const JoinSpillResult got = RunSpill(c.label, cfg, [&c] { return OneJoin(c); }, [&](size_t, MemoryBudget*) {
            flipped = second.FlipByte(sizeof(TempBlockHeader) + 3);
            second.Close();
        });
        EXPECT_GT(flipped, 0u);
        EXPECT_EQ(got.error, "damaged temp file: checksum mismatch") << threads << " threads";
    }
}

TEST_F(ParallelHashJoinSpillTest, BuildStaysInMemoryOffTheFloor) {
    JoinCase c;
    c.label = "off the floor";
    c.build = SideData{16000, [](uint32_t i) { return PlainRow(i % 2000, i); }};
    c.probe = SideData{2000, [](uint32_t i) { return PlainRow(i, i); }};
    const JoinSpillResult want = RunJoin(c, Unspilled(1));
    for (const unsigned threads : {1u, kSpillThreads}) {
        // Each worker's rows fit one grant, and there
        // is a grant of shared room per worker.
        JoinSpillConfig cfg = Unspilled(threads);
        cfg.limit = threads * (kWorkerMinimumBytes + kGrantBytes);
        bool checked = false;
        const JoinSpillResult got = RunJoin(c, cfg, [&](size_t, MemoryBudget* b) {
            EXPECT_GT(b->HeldBytes(), 0u);
            EXPECT_GT(b->PeakBytes(), threads * kWorkerMinimumBytes) << "LeaveFloor moved the table to the shared pool";
            checked = true;
        });
        EXPECT_TRUE(checked);
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
        EXPECT_EQ(got.files, 0u);
        EXPECT_EQ(got.Join().spilled_partitions, 0u);
    }
}

TEST_F(ParallelHashJoinSpillTest, SpilledKeysOfEveryForm) {
    // Keys: strings (some multibyte), doubles (-0.0 and +0.0 meet, and so do NaNs),
    // wide decimals, and integers against wide decimals.
    const auto make = [](uint32_t i, uint32_t keys) {
        const uint32_t k = i % keys;
        JoinRow r;
        r.k = k;
        r.s = (k % 3 == 0 ? "ключ " : "key ") + std::to_string(k);
        r.v = i;
        r.f = k == 0 ? (i % 2 == 0 ? -0.0 : 0.0) : (k == 1 ? std::nan("") : k * 0.5);
        r.w = static_cast<__int128>(k) * 1000;
        return r;
    };
    struct Form {
        uint32_t build_slot;
        uint32_t probe_slot;
        const char* label;
    };
    for (const Form& form : {Form{1, 1, "string keys"}, Form{3, 3, "double keys"}, Form{4, 4, "wide decimal keys"},
                             Form{0, 4, "integer against wide decimal keys"}}) {
        JoinCase c;
        c.label = form.label;
        c.build_key_slot = form.build_slot;
        c.probe_key_slot = form.probe_slot;
        c.build = SideData{6000, [make](uint32_t i) { return make(i, 400); }, true};
        c.probe = SideData{1500, [make](uint32_t i) { return make(i * 7, 450); }};
        const JoinSpillResult want = RunJoin(c, Unspilled(1));
        ASSERT_GT(want.rows.size(), 1000u) << c.label;
        for (const unsigned threads : {1u, kSpillThreads}) {
            // Everything spilled, or no room at all while building.
            for (const JoinSpillConfig& cfg : {Everything(threads), Squeezed(threads, 0)}) {
                const JoinSpillResult got = RunJoin(c, cfg);
                EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << c.label << ", " << threads << " threads";
                EXPECT_GT(got.files, 0u);
                EXPECT_GT(got.written, 0u);
                EXPECT_GT(got.Join().spilled_partitions, 0u);
            }
        }
    }
}

TEST_F(ParallelHashJoinSpillTest, TablesKeepWorkerAndArrivalOrder) {
    // Nothing spills: key 7's pairs come in worker order, then each worker's arrival order.
    {
        MemoryBudget budget(2 * (kWorkerMinimumBytes + kGrantBytes), 2);
        SpillCounters counters;
        {
            auto made = IntJoin(false);
            QueryContext ctx{nullptr, nullptr, 2};
            ctx.budget = &budget;
            ctx.spill = &counters;
            ctx.temp_dir = &temp_dir_;
            auto w0 = made.first->MakeWorkerLocal(ctx, 0);
            auto w1 = made.first->MakeWorkerLocal(ctx, 1);
            Batch a = PairBatch({{7, 10}, {8, 1}, {7, 11}});
            Batch b = PairBatch({{7, 20}, {7, 21}});
            Batch c = PairBatch({{7, 12}});
            made.first->Consume(a, *w0);
            made.first->Consume(b, *w1);
            made.first->Consume(c, *w0);
            made.first->Combine(std::move(w0));
            made.first->Combine(std::move(w1));
            made.first->Finalize(ctx);
            EXPECT_GT(budget.HeldBytes(), 0u);
            Batch probe = PairBatch({{7, -7}});
            auto local = made.second->MakeLocal();
            EXPECT_EQ(Drain(*made.second, probe, local.get()), (std::vector<std::pair<int64_t, int64_t>>{{-7, 10}, {-7, 11}, {-7, 12}, {-7, 20}, {-7, 21}}));
            EXPECT_EQ(InspectHashJoin(*made.second)->spilled_partitions, 0u);
        }
        EXPECT_EQ(budget.HeldBytes(), 0u);
        EXPECT_EQ(counters.files.load(), 0u);
    }

    // One worker whose build spills switches to rows by partition; key 7's partition stays
    // in memory, and its rows keep their arrival order.
    MemoryBudget budget(kWorkerMinimumBytes + 2 * kGrantBytes, 1);
    SpillCounters counters;
    {
        MemoryReservation floor(&budget, 0);
        ASSERT_TRUE(floor.Grow(kWorkerMinimumBytes));
        auto made = IntJoin(false);
        QueryContext ctx{nullptr, nullptr, 1};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        auto w = made.first->MakeWorkerLocal(ctx, 0);
        const size_t seven = KeyPartition(7);
        int64_t filler = 1000;
        for (int64_t batch = 0; batch < 150; ++batch) {
            std::vector<std::pair<int64_t, int64_t>> rows;
            rows.emplace_back(7, batch);
            while (rows.size() < kBatchSize) {
                if (KeyPartition(++filler) != seven) rows.emplace_back(filler, filler);
            }
            Batch b = PairBatch(rows);
            made.first->Consume(b, *w);
        }
        made.first->Combine(std::move(w));
        made.first->Finalize(ctx);
        const HashJoinInfo info = *InspectHashJoin(*made.second);
        EXPECT_GT(info.spilled_partitions, 0u);
        ASSERT_EQ(info.spilled_mask >> seven & 1, 0u) << "key 7's partition stays in memory";
        Batch probe = PairBatch({{7, -7}});
        auto local = made.second->MakeLocal();
        std::vector<std::pair<int64_t, int64_t>> want;
        for (int64_t batch = 0; batch < 150; ++batch) want.emplace_back(-7, batch);
        EXPECT_EQ(Drain(*made.second, probe, local.get()), want);
        EXPECT_GT(counters.files.load(), 0u);
    }
    EXPECT_EQ(budget.HeldBytes(), 0u);
    EXPECT_TRUE(TempDirEmpty());
}

TEST_F(ParallelHashJoinSpillTest, FinalizeSpillsWhatCantLeaveTheFloor) {
    // Each worker's rows fit its floor, so Consume never spills; with no shared room
    // they can't leave the floor at Finalize. They fit the kept cap, so they stay;
    // with the cap at 0 they go to disk there.
    JoinCase c;
    c.label = "finalize spill";
    c.build = SideData{20000, [](uint32_t i) { return PlainRow(i % 2000, i); }};
    c.probe = SideData{3000, [](uint32_t i) { return PlainRow(i % 2500, i); }};
    const JoinSpillResult want = RunJoin(c, Unspilled(1));
    ASSERT_GT(want.rows.size(), 10000u);
    for (const unsigned threads : {1u, kSpillThreads}) {
        JoinSpillConfig cfg = Unspilled(threads);
        cfg.limit = threads * kWorkerMinimumBytes;
        const JoinSpillResult got = RunJoin(c, cfg);
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << threads << " threads";
        EXPECT_EQ(got.files, 0u);
        EXPECT_EQ(got.written, 0u);
        EXPECT_EQ(got.Join().spilled_partitions, 0u);

        const KeptCapScope no_keep(0);
        const JoinSpillResult spilled = RunJoin(c, cfg);
        EXPECT_EQ(BytesDifference(spilled.rows, want.rows), "") << threads << " threads, kept cap 0";
        EXPECT_GT(spilled.files, 0u) << threads << " threads, kept cap 0";
        EXPECT_GT(spilled.written, 0u) << threads << " threads, kept cap 0";
        EXPECT_GT(spilled.Join().spilled_partitions, 0u) << threads << " threads, kept cap 0";
    }
}

TEST_F(ParallelHashJoinSpillTest, FinishedTableHoldsNoSpareGrant) {
    // 95,000 rows of 48 bytes need two grants; without their 8-byte hashes, one.
    MemoryBudget budget(kWorkerMinimumBytes + 2 * kGrantBytes, 1);
    {
        auto made = IntJoin(false);
        QueryContext ctx{nullptr, nullptr, 1};
        ctx.budget = &budget;
        ctx.temp_dir = &temp_dir_;
        auto w = made.first->MakeWorkerLocal(ctx, 0);
        for (int64_t first = 0; first < 95000; first += kBatchSize) {
            std::vector<std::pair<int64_t, int64_t>> rows;
            for (int64_t i = first; i < std::min<int64_t>(first + kBatchSize, 95000); ++i) rows.emplace_back(i, i);
            Batch b = PairBatch(rows);
            made.first->Consume(b, *w);
        }
        made.first->Combine(std::move(w));
        made.first->Finalize(ctx);
        EXPECT_EQ(InspectHashJoin(*made.second)->build_rows, 95000u);
        EXPECT_EQ(InspectHashJoin(*made.second)->spilled_partitions, 0u);
        EXPECT_EQ(budget.HeldBytes(), kGrantBytes) << "the table keeps the one grant it uses, no spare";
    }
    EXPECT_EQ(budget.HeldBytes(), 0u);
}

TEST_F(ParallelHashJoinSpillTest, FinalizeSpillsOnlyWhatTheFloorsNeed) {
    // Four workers each keep 160,000 rows of 48 bytes, two grants, on their floors.
    // Shared room holds three workers' grants: pooled, the rows need eight, so they
    // can't pool at first. A quarter of the rows go, then the rest pool.
    constexpr unsigned kWorkers = 4;
    constexpr uint32_t kPerWorker = 160000;
    const SideData build{kPerWorker * kWorkers, [](uint32_t i) { return PlainRow(i % 150000, i); }, false, kWorkers};
    const SideData probe{30000, [](uint32_t i) { return PlainRow(i * 7 % 200000, i); }};
    const JoinSpillResult want = HandFedJoin(build, probe, std::nullopt, kWorkers, nullptr);
    ASSERT_GT(want.rows.size(), 10000u);

    for (WorkerPool* pool : {static_cast<WorkerPool*>(nullptr), pool_.get()}) {
        const JoinSpillResult got = HandFedJoin(build, probe, kWorkers * kWorkerMinimumBytes + 6 * kGrantBytes, kWorkers, pool);
        const char* where = pool != nullptr ? "on the pool" : "serial";
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << where;
        EXPECT_GT(got.files, 0u) << where;
        EXPECT_GT(got.written, 0u) << where;
        EXPECT_GT(got.Join().spilled_partitions, 0u) << where;
        EXPECT_LT(got.Join().spilled_partitions, kSpillPartitions / 2) << where << ": only enough partitions to free the floors";
        EXPECT_EQ(got.partitions, got.Join().spilled_partitions) << where;
        EXPECT_TRUE(got.floors_free) << where << ": every floor is free";
    }
}

TEST_F(ParallelHashJoinSpillTest, FinalizePoolsSmallPartsInsteadOfSpilling) {
    // Each worker keeps 1,500 rows of 48 bytes, under one grant, on its floor.
    // With one grant of shared room, one part could move alone; pooled, all fit.
    for (const unsigned workers : {4u, 18u}) {
        const SideData build{workers * 1500, [](uint32_t i) { return PlainRow(i % 5000, i); }, false, workers};
        const SideData probe{6000, [](uint32_t i) { return PlainRow(i * 7 % 5500, i); }};
        const JoinSpillResult want = HandFedJoin(build, probe, std::nullopt, workers, nullptr);
        ASSERT_GT(want.rows.size(), 1000u);
        const size_t floors = workers * kWorkerMinimumBytes;
        for (WorkerPool* pool : {static_cast<WorkerPool*>(nullptr), pool_.get()}) {
            const std::string where = std::to_string(workers) + " workers" + (pool != nullptr ? ", on the pool" : ", serial");
            const JoinSpillResult got = HandFedJoin(build, probe, floors + kGrantBytes, workers, pool);
            EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << where;
            EXPECT_EQ(got.files, 0u) << where;
            EXPECT_EQ(got.written, 0u) << where;
            EXPECT_EQ(got.partitions, 0u) << where;
            EXPECT_EQ(got.Join().spilled_partitions, 0u) << where;
            EXPECT_EQ(got.held_after_finalize, kGrantBytes) << where << ": the table holds one grant";
            EXPECT_TRUE(got.floors_free) << where;
        }

        // Just the floors: no shared room to pool into, but each part fits the kept
        // cap, so the rows stay counted on their floors instead of spilling at Finalize.
        const JoinSpillResult tight = HandFedJoin(build, probe, floors, workers, pool_.get());
        EXPECT_EQ(BytesDifference(tight.rows, want.rows), "") << workers << " workers, floors only";
        EXPECT_EQ(tight.files, 0u) << workers << " workers, floors only";
        EXPECT_EQ(tight.Join().spilled_partitions, 0u) << workers << " workers, floors only";
        EXPECT_EQ(tight.held_after_finalize, tight.kept_after_finalize) << workers << " workers, floors only";
    }
}

TEST_F(ParallelHashJoinSpillTest, FinishedTablePoolsSoTheNextBreakerFindsRoom) {
    // Four workers keep 1,500 rows each, one floor grant apiece. With a shared grant
    // per worker, each part could leave its floor alone; pooled, they take one grant.
    // A second build on worker 0 then needs two shared grants beside its floor,
    // so it fits only if the first table left the room.
    constexpr unsigned kWorkers = 4;
    const SideData build{kWorkers * 1500, [](uint32_t i) { return PlainRow(i % 5000, i); }, false, kWorkers};
    const SideData probe{6000, [](uint32_t i) { return PlainRow(i * 7 % 5500, i); }};
    const JoinSpillResult want = HandFedJoin(build, probe, std::nullopt, kWorkers, nullptr);
    MemoryBudget budget(kWorkers * (kWorkerMinimumBytes + kGrantBytes), kWorkers);
    SpillCounters counters;
    {
        QueryContext ctx{nullptr, nullptr, kWorkers, pool_.get()};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        auto first = MakeHashJoin(NarrowSpec());
        const SideInput small(build);
        for (unsigned w = 0; w < kWorkers; ++w) {
            auto local = first.first->MakeWorkerLocal(ctx, w);
            Feed(*first.first, *local, small, w);
            first.first->Combine(std::move(local));
        }
        first.first->Finalize(ctx);
        EXPECT_EQ(budget.HeldBytes(), kGrantBytes) << "the first table holds one grant, not one per part";

        // 300,000 rows of 48 bytes: two floor grants and two shared ones.
        auto second = MakeHashJoin(NarrowSpec());
        const SideInput big(SideData{300000, [](uint32_t i) { return PlainRow(i, i); }, false, 1});
        auto local = second.first->MakeWorkerLocal(ctx, 0);
        Feed(*second.first, *local, big, 0);
        EXPECT_EQ(counters.files.load(), 0u) << "the second build found its shared grants";
        EXPECT_EQ(budget.HeldBytes(), 5 * kGrantBytes);

        // The first table still answers.
        EXPECT_EQ(BytesDifference(Probe(*first.second, probe, ctx), want.rows), "");
    }
    EXPECT_EQ(budget.HeldBytes(), 0u);
    EXPECT_TRUE(TempDirEmpty());
}

TEST_F(ParallelHashJoinSpillTest, SmallBuildStaysOnItsFloorsWhenNothingCanPool) {
    // Just the floors, so nothing can pool. Each worker's 1,500 rows of 48 bytes fit
    // the kept cap, so they stay counted on its floor.
    // No partition spills, and no probe row is written.
    for (const unsigned workers : {4u, 18u}) {
        const SideData build{workers * 1500, [](uint32_t i) { return PlainRow(i % 5000, i); }, false, workers};
        const SideData probe{6000, [](uint32_t i) { return PlainRow(i * 7 % 5500, i); }};
        const JoinSpillResult want = HandFedJoin(build, probe, std::nullopt, workers, nullptr);
        for (WorkerPool* pool : {static_cast<WorkerPool*>(nullptr), pool_.get()}) {
            const std::string where = std::to_string(workers) + " workers" + (pool != nullptr ? ", on the pool" : ", serial");
            const JoinSpillResult got = HandFedJoin(build, probe, workers * kWorkerMinimumBytes, workers, pool);
            EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << where;
            EXPECT_EQ(got.files, 0u) << where << ": nothing written, build or probe";
            EXPECT_EQ(got.written, 0u) << where;
            EXPECT_EQ(got.Join().spilled_partitions, 0u) << where;
            EXPECT_EQ(got.Join().spilled_mask, 0u) << where << ": no probe row diverted";
            EXPECT_GT(got.held_after_finalize, 0u) << where << ": the table stays counted";
            EXPECT_EQ(got.kept_after_finalize, got.held_after_finalize) << where << ": all of it kept on the floors";
            EXPECT_LE(got.kept_after_finalize, workers * kKeptFloorBytes) << where;
            EXPECT_FALSE(got.floors_free) << where << ": the floors aren't whole while the table lives";
            EXPECT_TRUE(got.next_finds_room) << where << ": the next pipeline finds each floor less the cap";
        }
    }
}

TEST_F(ParallelHashJoinSpillTest, BuildPastTheKeptCapLeavesTheFloorsAsBefore) {
    // Just the floors. Each of four workers holds 100,000 rows of 48 bytes, 4.8 MB:
    // on its floor while building, but past the kept cap,
    // so the rows leave the floors as before.
    constexpr unsigned kWorkers = 4;
    const SideData build{kWorkers * 100000, [](uint32_t i) { return PlainRow(i % 150000, i); }, false, kWorkers};
    const SideData probe{30000, [](uint32_t i) { return PlainRow(i * 7 % 200000, i); }};
    const JoinSpillResult want = HandFedJoin(build, probe, std::nullopt, kWorkers, nullptr);
    ASSERT_GT(want.rows.size(), 10000u);
    for (WorkerPool* pool : {static_cast<WorkerPool*>(nullptr), pool_.get()}) {
        const char* where = pool != nullptr ? "on the pool" : "serial";
        const JoinSpillResult got = HandFedJoin(build, probe, kWorkers * kWorkerMinimumBytes, kWorkers, pool);
        EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << where;
        EXPECT_GT(got.files, 0u) << where;
        EXPECT_GT(got.Join().spilled_partitions, 0u) << where;
        EXPECT_EQ(got.held_after_finalize, 0u) << where << ": every floor left";
        EXPECT_EQ(got.kept_after_finalize, 0u) << where;
        EXPECT_TRUE(got.floors_free) << where;
    }
}

TEST_F(ParallelHashJoinSpillTest, PartitionsMarkedWhileBuildingSpillAndTheRestStays) {
    // Just the floors, two workers. While the build runs, the test holds all
    // but 1 MiB of each floor, so the build marks partitions and writes them out.
    // The test lets go before Finalize: marked partitions go to disk from every part,
    // and the rest fits the cap and stays.
    constexpr unsigned kWorkers = 2;
    const SideData build{kWorkers * 40000, [](uint32_t i) { return PlainRow(i % 5000, i); }, false, kWorkers};
    const SideData probe{6000, [](uint32_t i) { return PlainRow(i * 7 % 5500, i); }};
    const JoinSpillResult want = HandFedJoin(build, probe, std::nullopt, kWorkers, nullptr);
    MemoryBudget budget(kWorkers * kWorkerMinimumBytes, kWorkers);
    SpillCounters counters;
    std::vector<std::string> rows;
    {
        QueryContext ctx{nullptr, nullptr, kWorkers, pool_.get()};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        auto made = MakeHashJoin(NarrowSpec());
        const SideInput in(build);
        std::vector<std::unique_ptr<LocalState>> locals;
        for (unsigned w = 0; w < kWorkers; ++w) locals.push_back(made.first->MakeWorkerLocal(ctx, w));
        {
            std::vector<MemoryReservation> squeeze;
            for (unsigned w = 0; w < kWorkers; ++w) {
                squeeze.emplace_back(&budget, w);
                ASSERT_TRUE(squeeze.back().Grow(kWorkerMinimumBytes - kMiB));
            }
            for (unsigned w = 0; w < kWorkers; ++w) Feed(*made.first, *locals[w], in, w);
        }
        for (auto& local : locals) made.first->Combine(std::move(local));
        made.first->Finalize(ctx);

        const HashJoinInfo info = *InspectHashJoin(*made.second);
        EXPECT_GT(info.spilled_partitions, 0u) << "partitions marked while building";
        EXPECT_LT(info.spilled_partitions, kSpillPartitions) << "the rest stayed in memory";
        for (unsigned w = 0; w < kWorkers; ++w) {
            EXPECT_GT(budget.KeptBytes(w), 0u) << "worker " << w;
            EXPECT_LE(budget.KeptBytes(w), kKeptFloorBytes) << "worker " << w;
        }
        rows = Probe(*made.second, probe, ctx);
    }
    EXPECT_EQ(BytesDifference(rows, want.rows), "");
    EXPECT_GT(counters.files.load(), 0u);
    EXPECT_EQ(budget.HeldBytes(), 0u);
    EXPECT_TRUE(TempDirEmpty());
}

TEST_F(ParallelHashJoinSpillTest, KeptTablesShareOneCapPerWorker) {
    // Just the floors, two workers, three builds alive at once. The first keeps 60,000
    // rows per worker on its floors (2.3 MiB once its hashes go). The second, 20,000
    // per worker, fits the cap beside it and stays. The third, 50,000, would pass it.
    constexpr unsigned kWorkers = 2;
    const auto side = [](uint32_t per_worker) { return SideData{kWorkers * per_worker, [](uint32_t i) { return PlainRow(i % 5000, i); }, false, kWorkers}; };
    const SideData probe{6000, [](uint32_t i) { return PlainRow(i * 7 % 5500, i); }};
    const uint32_t sizes[] = {60000, 20000, 50000};
    std::vector<std::vector<std::string>> want;
    for (const uint32_t per : sizes) want.push_back(HandFedJoin(side(per), probe, std::nullopt, kWorkers, nullptr).rows);

    MemoryBudget budget(kWorkers * kWorkerMinimumBytes, kWorkers);
    SpillCounters counters;
    {
        QueryContext ctx{nullptr, nullptr, kWorkers, pool_.get()};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        std::vector<std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>>> joins;
        std::vector<size_t> kept_before(kWorkers, 0);
        for (size_t j = 0; j < 3; ++j) {
            SCOPED_TRACE("build " + std::to_string(j));
            for (unsigned w = 0; w < kWorkers; ++w) kept_before[w] = budget.KeptBytes(w);
            joins.push_back(MakeHashJoin(NarrowSpec()));
            const SideInput in(side(sizes[j]));
            for (unsigned w = 0; w < kWorkers; ++w) {
                auto local = joins.back().first->MakeWorkerLocal(ctx, w);
                Feed(*joins.back().first, *local, in, w);
                joins.back().first->Combine(std::move(local));
            }
            joins.back().first->Finalize(ctx);
            const bool stays = j < 2;
            EXPECT_EQ(counters.files.load() == 0, stays);
            EXPECT_EQ(InspectHashJoin(*joins.back().second)->spilled_partitions == 0, stays);
            for (unsigned w = 0; w < kWorkers; ++w) {
                EXPECT_LE(budget.KeptBytes(w), kKeptFloorBytes) << "worker " << w;
                if (stays) EXPECT_GT(budget.KeptBytes(w), kept_before[w]) << "worker " << w;
                if (!stays) EXPECT_EQ(budget.KeptBytes(w), kept_before[w]) << "worker " << w;
            }
        }
        EXPECT_GT(budget.KeptBytes(0), 2 * kMiB);
        EXPECT_TRUE(FloorsFree(budget, kWorkers, kWorkerMinimumBytes - kKeptFloorBytes)) << "the next pipeline finds each floor less the cap";
        for (size_t j = 0; j < 3; ++j) EXPECT_EQ(BytesDifference(Probe(*joins[j].second, probe, ctx), want[j]), "") << "build " << j;
    }
    EXPECT_EQ(budget.HeldBytes(), 0u);
    EXPECT_TRUE(TempDirEmpty());
}

TEST_F(ParallelHashJoinSpillTest, SpilledRowsKeepArrivalOrder) {
    // Worker 1 holds key 7's rows 0 and 1 when worker 0, out of room,
    // marks its partition. Worker 1's later rows 4 and 5 must reach disk after them.
    MemoryBudget budget(2 * kWorkerMinimumBytes, 2);
    SpillCounters counters;
    std::vector<std::string> rows;
    {
        MemoryReservation floor(&budget, 0);
        ASSERT_TRUE(floor.Grow(kWorkerMinimumBytes));
        auto made = MakeHashJoin(NarrowSpec());
        QueryContext ctx{nullptr, nullptr, 2};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir_;
        const SideInput in(SideData{6, [](uint32_t i) { return PlainRow(7, i); }, false, 3});
        auto w0 = made.first->MakeWorkerLocal(ctx, 0);
        auto w1 = made.first->MakeWorkerLocal(ctx, 1);
        Feed(*made.first, *w1, in, 0);
        Feed(*made.first, *w0, in, 1);
        Feed(*made.first, *w1, in, 2);
        made.first->Combine(std::move(w0));
        made.first->Combine(std::move(w1));
        made.first->Finalize(ctx);
        EXPECT_EQ(InspectHashJoin(*made.second)->spilled_mask, uint64_t{1} << KeyPartition(7));
        floor = MemoryReservation();  // the probe gets worker 0's floor
        ctx.threads = 1;
        rows = Probe(*made.second, SideData{1, [](uint32_t) { return PlainRow(7, 1000); }, false, 1}, ctx);
    }
    // Worker 0's file is read first, then worker 1's, each in the order written.
    std::vector<int64_t> build_v;
    for (const std::string& row : rows) {
        ASSERT_EQ(row.size(), 2 * sizeof(int64_t));
        int64_t v = 0;
        std::memcpy(&v, row.data() + sizeof(int64_t), sizeof(v));
        build_v.push_back(v);
    }
    EXPECT_EQ(build_v, (std::vector<int64_t>{2, 3, 0, 1, 4, 5}));
    EXPECT_GT(counters.files.load(), 0u);
    EXPECT_EQ(budget.HeldBytes(), 0u);
    EXPECT_TRUE(TempDirEmpty());
}

TEST(ParallelColumnStoreTest, AbsorbAllSizesOnceAndFreesEachStore) {
    // Stores of 5,000, 3 and 7,000 rows, each an integer and a string.
    const std::vector<ValueArray> arrays = {ValueArray::I64, ValueArray::STR};
    std::vector<ColumnStore> parts;
    std::vector<std::pair<int64_t, std::string>> want;
    for (const size_t n : {size_t{5000}, size_t{3}, size_t{7000}}) {
        ColumnStore& s = parts.emplace_back(arrays.size());
        for (size_t i = 0; i < n; ++i) {
            const auto v = static_cast<int64_t>(want.size());
            want.emplace_back(v, "row " + std::to_string(v));
            s.columns[0].i64.push_back(v);
            s.columns[1].str.push_back(s.arena.Copy(want.back().second));
        }
        s.rows = n;
    }

    ColumnStore to(arrays.size());
    AbsorbAll(to, arrays, {&parts[0], &parts[1], &parts[2]});
    ASSERT_EQ(to.rows, want.size());
    EXPECT_EQ(to.columns[0].i64.capacity(), want.size()) << "sized once, with no room to spare";
    EXPECT_EQ(to.columns[1].str.capacity(), want.size());
    for (const ColumnStore& s : parts) {
        EXPECT_EQ(s.rows, 0u);
        EXPECT_EQ(s.columns[0].i64.capacity(), 0u) << "each store's copy is freed";
        EXPECT_EQ(s.columns[1].str.capacity(), 0u);
    }
    for (size_t i = 0; i < want.size(); ++i) {
        ASSERT_EQ(to.columns[0].i64[i], want[i].first);
        ASSERT_EQ(View(to.columns[1].str[i]), want[i].second) << "strings stay valid";
    }

    // A lone store into an empty one moves whole: nothing is copied.
    ColumnStore lone(arrays.size());
    lone.columns[0].i64 = {4, 5, 6};
    lone.columns[1].str.resize(3);
    lone.rows = 3;
    const int64_t* values = lone.columns[0].i64.data();
    ColumnStore into(arrays.size());
    AbsorbAll(into, arrays, {&lone});
    EXPECT_EQ(into.rows, 3u);
    EXPECT_EQ(into.columns[0].i64.data(), values);
}

TEST_F(ParallelHashJoinSpillTest, SplitsSplitAgainDownToTheDeepestLevel) {
    // 2,000 keys in one level-0 partition, 4 build and 2 coded probe rows each.
    // Small load caps make pieces split again, so several splits' files are live at once.
    const std::vector<int64_t> keys = KeysIn(5, 2000);
    for (const bool build_left : {false, true}) {
        JoinCase c;
        c.label = build_left ? "nested splits, build left" : "nested splits";
        c.build_left = build_left;
        c.residual = true;
        c.build = SideData{8000, [&keys](uint32_t i) { return PlainRow(keys[i % 2000], i); }};
        c.probe = SideData{4000, [&keys](uint32_t i) { return PlainRow(keys[(i * 7) % 2000], i); }, true};
        const JoinSpillResult want = RunJoin(c, Unspilled(1));
        ASSERT_GT(want.rows.size(), 1000u);

        for (const unsigned threads : {1u, kSpillThreads}) {
            // A cap of 60: each level-1 piece (about 124 rows) splits again.
            JoinSpillConfig cfg = Everything(threads);
            cfg.load_cap = 60;
            const JoinSpillResult twice = RunJoin(c, cfg);
            EXPECT_EQ(BytesDifference(twice.rows, want.rows), "") << c.label << ", " << threads << " threads, cap 60";
            EXPECT_GT(twice.Join().splits, kSpillPartitions) << "the partition's split, then one per level-1 piece";
            EXPECT_EQ(twice.Join().deepest_level, 2);
            EXPECT_EQ(twice.Join().chunked_pieces, 0u);

            // Cap 3, below one key's rows: pieces split to the deepest level, then chunk.
            cfg.load_cap = 3;
            const JoinSpillResult deep = RunJoin(c, cfg);
            EXPECT_EQ(BytesDifference(deep.rows, want.rows), "") << c.label << ", " << threads << " threads, cap 3";
            EXPECT_EQ(deep.Join().deepest_level, kMaxSpillLevel) << "no piece splits past the deepest level";
            EXPECT_GT(deep.Join().chunked_pieces, 0u);
            EXPECT_GT(deep.Join().splits, twice.Join().splits);
            EXPECT_GT(deep.files, twice.files);
            EXPECT_GT(deep.written, 0u);
        }
    }
}

TEST_F(ParallelHashJoinSpillTest, ValuesOver64KiBSpill) {
    // Values past the writer's 64 KiB buffers go to disk as blocks of their own,
    // then through whole loads, splits and chunks.
    const std::vector<int64_t> keys = KeysIn(9, 40);
    JoinCase payloads;
    payloads.label = "big payloads";
    payloads.build = SideData{240, [&keys](uint32_t i) { return PlainRow(keys[i % 40], i, i % 10 == 0 ? 100000 + i : 20); }};
    payloads.probe = SideData{80, [&keys](uint32_t i) { return PlainRow(keys[(i * 3) % 40], i, i % 7 == 0 ? 70000 + i : 10); }};

    // Every key string is over 64 KiB, the probe's dictionary-coded.
    const auto key_text = [](uint32_t k) { return std::string(80000 + k % 5, static_cast<char>('a' + k % 26)) + std::to_string(k); };
    JoinCase keyed;
    keyed.label = "big string keys";
    keyed.build_key_slot = 1;
    keyed.probe_key_slot = 1;
    keyed.build = SideData{200, [&key_text](uint32_t i) {
                               JoinRow r = PlainRow(i % 25, i);
                               r.s = key_text(i % 25);
                               return r;
                           }};
    keyed.probe = SideData{60, [&key_text](uint32_t i) {
                               JoinRow r = PlainRow(i % 30, i);
                               r.s = key_text(i % 30);
                               return r;
                           }, true};

    for (const JoinCase* c : {&payloads, &keyed}) {
        const JoinSpillResult want = RunJoin(*c, Unspilled(1));
        ASSERT_GT(want.rows.size(), 100u) << c->label;
        for (const unsigned threads : {1u, kSpillThreads}) {
            JoinSpillConfig cfg = Everything(threads);
            const JoinSpillResult whole = RunJoin(*c, cfg);
            EXPECT_EQ(BytesDifference(whole.rows, want.rows), "") << c->label << ", " << threads << " threads, whole loads";
            EXPECT_EQ(whole.Join().splits, 0u);
            EXPECT_GT(whole.written, 0u);

            cfg.load_cap = 3;
            const JoinSpillResult capped = RunJoin(*c, cfg);
            EXPECT_EQ(BytesDifference(capped.rows, want.rows), "") << c->label << ", " << threads << " threads, capped loads";
            EXPECT_GT(capped.Join().splits, 0u);
            EXPECT_GT(capped.Join().chunked_pieces, 0u);
        }
    }
}

//  NULLs

TEST_F(ParallelHashJoinSpillTest, NullFlagsCountInTheBuild) {
    // 80,000 build rows of one integer payload, kept on one floor. Their NULL flags,
    // a byte a row once the payload holds a NULL, count in what's kept.
    const auto build = [](bool nulls) {
        return SideData{80000, [nulls](uint32_t i) {
                            JoinRow r = PlainRow(i % 5000, i, 0);
                            if (nulls && i % 10 == 0) r.nulls |= 1u << 2;
                            return r;
                        }};
    };
    const SideData probe{100, [](uint32_t i) { return PlainRow(i, i, 0); }};
    const JoinSpillResult plain = HandFedJoin(build(false), probe, kWorkerMinimumBytes, 1, nullptr);
    const JoinSpillResult flagged = HandFedJoin(build(true), probe, kWorkerMinimumBytes, 1, nullptr);
    EXPECT_EQ(plain.files, 0u);
    EXPECT_EQ(flagged.files, 0u);
    EXPECT_EQ(flagged.rows.size(), plain.rows.size());
    ASSERT_GT(plain.kept_after_finalize, 0u);
    EXPECT_GE(flagged.kept_after_finalize, plain.kept_after_finalize + 80000 - kFloorStepBytes);
}

// Appends one side row's slots as BytesSink writes them.
void AppendSide(const JoinRow& r, std::string& out) {
    const auto cell = [&](uint32_t slot, const void* data, size_t n) {
        if ((r.nulls >> slot & 1) != 0) {
            out += kNullCell;
        } else {
            AppendRaw(out, data, n);
        }
    };
    std::string text;
    const auto size = static_cast<uint32_t>(r.s.size());
    AppendRaw(text, &size, sizeof(size));
    text += r.s;
    cell(0, &r.k, sizeof(r.k));
    cell(1, text.data(), text.size());
    cell(2, &r.v, sizeof(r.v));
    cell(3, &r.f, sizeof(r.f));
    cell(4, &r.w, sizeof(r.w));
}

// What a row's key slot joins on, every NaN alike; nullopt when it matches nothing (NULL).
// k and w meet as thousandths, as an INTEGER key meets a NUMERIC(30,3) one.
std::optional<std::string> KeyText(const JoinRow& r, uint32_t slot) {
    if ((r.nulls >> slot & 1) != 0) return std::nullopt;
    const auto bytes = [](const auto& x) { return std::string(reinterpret_cast<const char*>(&x), sizeof(x)); };
    switch (slot) {
        case 0: return "n" + bytes(static_cast<__int128>(r.k) * 1000);
        case 1: return "s" + r.s;
        case 3: return std::isnan(r.f) ? std::string("nan") : "f" + bytes(r.f == 0.0 ? 0.0 : r.f);
        default: return "n" + bytes(r.w);
    }
}

// The same join with its sides swapped and the other child built: a LEFT case
// building its right side becomes the one building its left side, and back.
JoinCase Twin(const JoinCase& c) {
    JoinCase t = c;
    std::swap(t.build, t.probe);
    std::swap(t.build_key_slot, t.probe_key_slot);
    t.build_left = !c.build_left;
    t.label = c.label + (t.build_left ? ", build left" : ", build right");
    return t;
}

// The join written without the code under test, as BytesSink rows: pairs whose keys
// meet and, with the case's residual, whose left v is below their right v.
// A LEFT case adds each left row no pair kept, beside NULL right slots;
// padded counts them. One building its left side is worked out as its twin.
std::vector<std::string> ExpectedJoin(const JoinCase& c, size_t* padded = nullptr) {
    if (c.left_outer && c.build_left) return ExpectedJoin(Twin(c), padded);
    std::vector<JoinRow> build;
    std::unordered_multimap<std::string, size_t> by_key;
    for (uint32_t i = 0; i < c.build.rows; ++i) {
        build.push_back(c.build.make(i));
        if (const auto key = KeyText(build.back(), c.build_key_slot)) by_key.emplace(*key, build.size() - 1);
    }
    std::vector<std::string> rows;
    if (padded != nullptr) *padded = 0;
    for (uint32_t i = 0; i < c.probe.rows; ++i) {
        const JoinRow probe = c.probe.make(i);
        const auto key = KeyText(probe, c.probe_key_slot);
        size_t kept = 0;
        const auto range = key ? by_key.equal_range(*key) : std::make_pair(by_key.end(), by_key.end());
        for (auto it = range.first; it != range.second; ++it) {
            const JoinRow& left = c.build_left ? build[it->second] : probe;
            const JoinRow& right = c.build_left ? probe : build[it->second];
            // A NULL v makes the residual NULL, which keeps nothing.
            if (c.residual && ((left.nulls | right.nulls) >> 2 & 1) != 0) continue;
            if (c.residual && !(left.v < right.v)) continue;
            std::string row;
            AppendSide(left, row);
            AppendSide(right, row);
            rows.push_back(std::move(row));
            ++kept;
        }
        if (!c.left_outer || kept > 0) continue;
        std::string row;
        AppendSide(probe, row);
        for (size_t s = 0; s < SideTypes().size(); ++s) row += kNullCell;
        rows.push_back(std::move(row));
        if (padded != nullptr) ++*padded;
    }
    return rows;
}

// Build rows whose key can match something.
size_t MatchableRows(const SideData& side, uint32_t key_slot) {
    size_t n = 0;
    for (uint32_t i = 0; i < side.rows; ++i) n += KeyText(side.make(i), key_slot) ? 1 : 0;
    return n;
}

// Rows of `keys` keys with every slot filled. Every 5th row's key slot is NULL,
// a key that would match behind it; every 10th, from the 3rd, NULL with
// a placeholder behind it (key 0 matches). v is NULL every 7th row.
JoinRow NullKeyRow(uint32_t i, uint32_t keys, uint32_t key_slot) {
    const uint32_t k = i % keys;
    JoinRow r;
    r.k = k;
    r.s = (k % 3 == 0 ? "ключ " : "key ") + std::to_string(k);
    r.v = i;
    r.f = k == 0 ? (i % 2 == 0 ? -0.0 : 0.0) : k * 0.5;
    r.w = static_cast<__int128>(k) * 1000;
    if (i % 5 == 1) r.nulls |= static_cast<uint8_t>(1u << key_slot);
    if (i % 10 == 3) {
        r.nulls |= static_cast<uint8_t>(1u << key_slot);
        r.k = 0;
        r.s.clear();
        r.f = 0.0;
        r.w = 0;
    }
    if (i % 7 == 2) r.nulls |= 1u << 2;
    return r;
}

TEST_F(ParallelHashJoinTest, NullKeysNeverMatch) {
    // Hand-fed int keys, both build sides: a NULL with key 5 behind it,
    // a NULL with the placeholder 0 behind it, and the same on the probe side.
    const InputLayout two = LayoutOf({kInt, kInt}, true);
    const auto batch = [](const std::vector<int64_t>& keys, const std::vector<uint8_t>& nulls, int64_t first) {
        Batch b = PairBatch({});
        b.Reset(static_cast<uint32_t>(keys.size()));
        uint8_t* flags = b.slots[0].MutableNulls();
        for (size_t i = 0; i < keys.size(); ++i) {
            b.slots[0].I64()[i] = keys[i];
            b.slots[1].I64()[i] = first + static_cast<int64_t>(i);
            flags[i] = nulls[i];
        }
        return b;
    };
    for (const bool build_left : {false, true}) {
        JoinSpec spec;
        spec.build_key = Col(0, two);
        spec.probe_key = Col(0, two);
        spec.build_payload = {1};
        spec.probe_slots = {1};
        spec.types = {kInt, kInt};
        spec.build_left = build_left;
        auto made = MakeHashJoin(std::move(spec));
        QueryContext ctx{nullptr, nullptr};
        Batch build = batch({5, 0, 5, 7, 0}, {1, 1, 0, 0, 0}, 0);
        auto build_local = made.first->MakeLocal();
        made.first->Consume(build, *build_local);
        made.first->Combine(std::move(build_local));
        made.first->Finalize(ctx);
        EXPECT_EQ(InspectHashJoin(*made.second)->build_rows, 3u) << "NULL keys are never kept";

        Batch probe = batch({5, 0, 7, 0, 5}, {0, 0, 0, 1, 1}, 10);
        auto local = made.second->MakeLocal();
        auto got = Drain(*made.second, probe, local.get());
        std::sort(got.begin(), got.end());
        // The output is the left side's slot, then the right side's.
        std::vector<std::pair<int64_t, int64_t>> want = {{10, 2}, {11, 4}, {12, 3}};
        if (build_left) {
            for (auto& [a, b] : want) std::swap(a, b);
            std::sort(want.begin(), want.end());
        }
        EXPECT_EQ(got, want) << (build_left ? "build left" : "build right");
    }

    // Every key form, strings plain and coded, both build sides, spilled and not.
    // A coded NULL key reads as entry 0, a real key, unless it's masked.
    // String keys run with the probe plain, then coded, so both sides meet coded NULLs.
    WorkerPool pool(kSpillThreads);
    const std::string dir = TempPath("_null_keys_dir");
    std::filesystem::remove_all(dir);
    struct Form {
        uint32_t build_slot;
        uint32_t probe_slot;
        const char* label;
    };
    for (const Form& form : {Form{0, 0, "integer keys"}, Form{1, 1, "string keys"}, Form{3, 3, "double keys"}, Form{4, 4, "wide decimal keys"},
                             Form{0, 4, "integer against wide decimal keys"}}) {
        for (const bool build_left : {false, true}) {
            for (const bool probe_coded : {false, true}) {
                if (!probe_coded && form.build_slot != 1) continue;  // only string keys mix codings
                JoinCase c;
                c.label = std::string(form.label) + (build_left ? ", build left" : "") + (probe_coded ? ", probe coded" : ", probe plain");
                c.nullable = true;
                c.build_left = build_left;
                c.build_key_slot = form.build_slot;
                c.probe_key_slot = form.probe_slot;
                c.build = SideData{3000, [form](uint32_t i) { return NullKeyRow(i, 300, form.build_slot); }, true};
                c.probe = SideData{1500, [form](uint32_t i) { return NullKeyRow(i * 7, 350, form.probe_slot); }, probe_coded};
                const std::vector<std::string> want = ExpectedJoin(c);
                ASSERT_GT(want.size(), 1000u) << c.label;
                const size_t matchable = MatchableRows(c.build, c.build_key_slot);
                for (const unsigned threads : {1u, kSpillThreads}) {
                    for (const JoinSpillConfig& cfg : {Unspilled(threads), Everything(threads), Squeezed(threads, 0)}) {
                        const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
                        const std::string where = c.label + ", " + std::to_string(threads) + " threads" + (cfg.limit ? ", spilled" : "");
                        EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                        EXPECT_EQ(got.Join().build_rows, matchable) << where << ": NULL keys are dropped before any spill";
                        if (cfg.limit) EXPECT_GT(got.Join().spilled_partitions, 0u) << where;
                    }
                }
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, NullPayloadsSurviveSpills) {
    // Every payload slot NULL in its own pattern on both sides, values behind the flags;
    // long and multibyte strings, plain and coded. Through stores, spilled build
    // and probe rows, whole loads, splits and chunks, and out of the join.
    const auto make = [](uint32_t i, uint32_t keys) {
        JoinRow r;
        r.k = i % keys;
        r.s = i % 37 == 4 ? BigText(i % 3) : (i % 4 == 0 ? "épée " : "s ") + std::to_string(i % 40);
        r.v = static_cast<int64_t>(i % 50);
        r.f = i % 11 == 6 ? std::nan("") : i * 0.25 - 3.0;
        r.w = static_cast<__int128>(i) * 1000000007 - 5;
        if (i % 5 == 1) r.nulls |= 1u << 1;
        if (i % 7 == 3) r.nulls |= 1u << 2;
        if (i % 4 == 2) r.nulls |= 1u << 3;
        if (i % 6 == 5) r.nulls |= 1u << 4;
        return r;
    };
    WorkerPool pool(kSpillThreads);
    const std::string dir = TempPath("_null_payloads_dir");
    std::filesystem::remove_all(dir);
    for (const bool dictionary : {false, true}) {
        for (const bool build_left : {false, true}) {
            for (const bool residual : {false, true}) {
                if (residual && dictionary) continue;
                JoinCase c;
                c.label = std::string("NULL payloads") + (dictionary ? ", coded" : "") + (build_left ? ", build left" : "") + (residual ? ", residual" : "");
                c.nullable = true;
                c.build_left = build_left;
                c.residual = residual;
                c.build = SideData{3000, [make](uint32_t i) { return make(i, 300); }, dictionary};
                c.probe = SideData{1000, [make](uint32_t i) { return make(i * 3 + 1, 320); }, dictionary};
                const std::vector<std::string> want = ExpectedJoin(c);
                ASSERT_GT(want.size(), 1000u) << c.label;
                for (const unsigned threads : {1u, kSpillThreads}) {
                    JoinSpillConfig capped = Everything(threads);
                    capped.load_cap = 40;
                    for (const JoinSpillConfig& cfg : {Unspilled(threads), Everything(threads), Squeezed(threads, 0), capped}) {
                        const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
                        const std::string where = c.label + ", " + std::to_string(threads) + " threads" + (cfg.limit ? ", spilled" : "") +
                                                  (cfg.load_cap != 0 ? ", capped" : "");
                        EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                        if (!cfg.limit) continue;
                        EXPECT_GT(got.files, 0u) << where;
                        EXPECT_GT(got.Join().spilled_partitions, 0u) << where;
                        if (cfg.load_cap != 0) EXPECT_GT(got.Join().splits, 0u) << where;
                    }
                }
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, DivertedRowsAreNotInvalidRows) {
    // Probe rows of spilled partitions go to disk for the spill phase; rows whose
    // key is NULL can't match and never go. The join counts the two apart:
    // a NULL key whose value lands in a spilled partition is invalid, not diverted.
    // Build rows of about 700 bytes: one thread squeezed to a grant spills some partitions.
    const auto make = [](uint32_t i, uint32_t keys, bool nulls) {
        JoinRow r = PlainRow(i % keys, i, nulls ? 12 : 700);
        if (nulls && i % 4 == 1) r.nulls |= 1u;
        return r;
    };
    WorkerPool pool(kSpillThreads);
    const std::string dir = TempPath("_diverted_dir");
    std::filesystem::remove_all(dir);
    for (const bool build_left : {false, true}) {
        JoinCase c;
        c.label = build_left ? "diverted, build left" : "diverted";
        c.nullable = true;
        c.build_left = build_left;
        c.build = SideData{6400, [make](uint32_t i) { return make(i, 640, false); }};
        c.probe = SideData{3200, [make](uint32_t i) { return make(i * 3, 700, true); }};
        const std::vector<std::string> want = ExpectedJoin(c);
        size_t nulls = 0;
        std::vector<int64_t> valid_keys;
        for (uint32_t i = 0; i < c.probe.rows; ++i) {
            const JoinRow r = c.probe.make(i);
            if ((r.nulls & 1) != 0) {
                ++nulls;
            } else {
                valid_keys.push_back(r.k);
            }
        }
        ASSERT_EQ(nulls, 800u);
        for (const unsigned threads : {1u, kSpillThreads}) {
            for (const JoinSpillConfig& cfg : {Unspilled(threads), Squeezed(threads, 1), Everything(threads)}) {
                const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
                const std::string where = c.label + ", " + std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                          (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
                EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                const HashJoinInfo& info = got.Join();
                size_t diverted = 0;
                for (const int64_t k : valid_keys) diverted += (info.spilled_mask >> KeyPartition(k) & 1) != 0 ? 1 : 0;
                EXPECT_EQ(info.probe_rows_invalid, nulls) << where;
                EXPECT_EQ(info.probe_rows_diverted, diverted) << where;
                if (cfg.limit) {
                    EXPECT_GT(info.probe_rows_diverted, 0u) << where;
                } else {
                    EXPECT_EQ(info.probe_rows_diverted, 0u) << where;
                }
                // One thread squeezed keeps some partitions in memory: rows are walked and diverted.
                if (threads == 1 && cfg.limit && !cfg.spill_everything) EXPECT_LT(info.probe_rows_diverted, valid_keys.size()) << where;
            }
        }
    }
    std::filesystem::remove_all(dir);
}

//  LEFT joins, the probe side preserved

constexpr unsigned kLeftThreads = 18;  // every core here; workers past a side's morsels sit idle

// A LEFT case's runs: unspilled, spilling everything, and the builds squeezed to no shared room.
std::vector<JoinSpillConfig> LeftConfigs(unsigned threads) {
    return {Unspilled(threads), Everything(threads), Squeezed(threads, 0)};
}

// One output row of a hand-fed join of two int slots; nullopt is NULL.
using NullablePair = std::pair<std::optional<int64_t>, std::optional<int64_t>>;

// A batch of (key, value) rows, all active; nullopt is NULL with 0 behind it.
Batch NullablePairBatch(const std::vector<NullablePair>& rows) {
    Batch b;
    ShapeBatch(b, {kInt, kInt});
    b.Reset(static_cast<uint32_t>(rows.size()));
    uint8_t* key_nulls = b.slots[0].MutableNulls();
    uint8_t* value_nulls = b.slots[1].MutableNulls();
    for (size_t i = 0; i < rows.size(); ++i) {
        b.slots[0].I64()[i] = rows[i].first.value_or(0);
        b.slots[1].I64()[i] = rows[i].second.value_or(0);
        key_nulls[i] = rows[i].first ? 0 : 1;
        value_nulls[i] = rows[i].second ? 0 : 1;
    }
    return b;
}

// Appends a batch's active rows of two int slots, NULL cells as nullopt.
void AddNullablePairs(const Batch& out, std::vector<NullablePair>& got) {
    for (uint32_t k = 0; k < out.Active(); ++k) {
        const uint32_t r = out.sel[k];
        const auto cell = [&](size_t s) { return out.slots[s].IsNullAt(r) ? std::nullopt : std::optional<int64_t>(out.slots[s].I64()[r]); };
        got.emplace_back(cell(0), cell(1));
    }
}

// Runs one probe batch through the join until it asks for input; the rows sorted,
// NULL cells as nullopt. Counts the calls.
std::vector<NullablePair> DrainNullable(Operator& op, Batch& in, LocalState* local, int* calls = nullptr) {
    std::vector<NullablePair> got;
    Batch out;
    for (int guard = 0; guard < 1000; ++guard) {
        const OpResult result = op.Execute(in, out, local);
        if (calls != nullptr) ++*calls;
        AddNullablePairs(out, got);
        if (result == OpResult::NEED_INPUT) break;
    }
    std::sort(got.begin(), got.end());
    return got;
}

// Runs every unmatched task of a probed join on one local; the rows sorted.
std::vector<NullablePair> DrainUnmatched(const Operator& op, LocalState* local) {
    std::vector<NullablePair> got;
    Batch out;
    for (size_t t = 0; t < op.UnmatchedTaskCount(); ++t) {
        op.StartUnmatchedTask(t, local);
        for (int guard = 0; guard < 1000 && op.NextUnmatchedBatch(local, out); ++guard) AddNullablePairs(out, got);
    }
    std::sort(got.begin(), got.end());
    return got;
}

// A hand-fed LEFT join of (key, value) left rows against (key, payload) right rows:
// the value, then the payload. With the residual, a pair needs value < payload.
// The right side builds unless build_left.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> LeftIntJoin(bool residual, bool build_left = false) {
    const InputLayout two = LayoutOf({kInt, kInt}, true);
    JoinSpec spec;
    spec.build_key = Col(0, two);
    spec.probe_key = Col(0, two);
    spec.build_payload = {1};
    spec.probe_slots = {1};
    spec.types = {kInt, kInt};
    spec.build_left = build_left;
    spec.left_outer = true;
    if (residual) spec.residual = Compare(BinaryOp::Op::LT, RefTo(0), RefTo(1), two);
    return MakeHashJoin(std::move(spec));
}

// Sorted, so pairs compare as multisets.
std::vector<NullablePair> Sorted(std::vector<NullablePair> rows) {
    std::sort(rows.begin(), rows.end());
    return rows;
}

TEST_F(ParallelHashJoinTest, LeftProbePreservedPadsUnmatched) {
    // Hand-fed: key 3 and the NULL key match nothing. With the residual, 250's pairs are
    // FALSE and the NULL value's pair is NULL, so those rows go out padded too.
    const auto null = std::nullopt;
    const std::vector<NullablePair> build_rows = {{1, 100}, {2, 200}, {2, 201}, {4, 400}, {null, 500}};
    const std::vector<NullablePair> probe_rows = {{2, 20}, {3, 30}, {1, 10}, {2, 250}, {4, null}, {null, 50}};
    for (const bool residual : {false, true}) {
        auto made = LeftIntJoin(residual);
        QueryContext ctx{nullptr, nullptr};
        Batch rows = NullablePairBatch(build_rows);
        auto build = made.first->MakeLocal();
        made.first->Consume(rows, *build);
        made.first->Combine(std::move(build));
        made.first->Finalize(ctx);
        Batch probe = NullablePairBatch(probe_rows);
        auto local = made.second->MakeLocal();
        const std::vector<NullablePair> want =
            residual ? Sorted({{20, 200}, {20, 201}, {10, 100}, {250, null}, {null, null}, {30, null}, {50, null}})
                     : Sorted({{20, 200}, {20, 201}, {10, 100}, {250, 200}, {250, 201}, {null, 400}, {30, null}, {50, null}});
        EXPECT_EQ(DrainNullable(*made.second, probe, local.get()), want) << "residual " << residual;
        EXPECT_EQ(InspectHashJoin(*made.second)->probe_rows_padded, residual ? 4u : 2u);
        // The local is ready for the next batch.
        Batch next = NullablePairBatch({{9, 90}, {1, 11}});
        EXPECT_EQ(DrainNullable(*made.second, next, local.get()), Sorted({{11, 100}, {90, null}}));
    }

    // Hand-fed, nothing built: one call pads every row, the NULL key's too.
    {
        auto made = LeftIntJoin(false);
        QueryContext ctx{nullptr, nullptr};
        made.first->Combine(made.first->MakeLocal());
        made.first->Finalize(ctx);
        Batch probe = NullablePairBatch(probe_rows);
        auto local = made.second->MakeLocal();
        int calls = 0;
        EXPECT_EQ(DrainNullable(*made.second, probe, local.get(), &calls), Sorted({{20, null}, {30, null}, {10, null}, {250, null}, {null, null}, {50, null}}));
        EXPECT_EQ(calls, 1);
    }

    // NULL keys on both sides and the residual's FALSE and NULL, with a build side
    // and an empty one, on 1 and 18 threads, spilled and not, against ExpectedJoin.
    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_pads_dir");
    std::filesystem::remove_all(dir);
    for (const uint32_t build_rows : {3000u, 0u}) {
        for (const bool residual : {false, true}) {
            JoinCase c;
            c.label = std::string("LEFT") + (build_rows == 0 ? ", empty build" : "") + (residual ? ", residual" : "");
            c.nullable = true;
            c.left_outer = true;
            c.residual = residual;
            c.build = SideData{build_rows, [](uint32_t i) { return NullKeyRow(i, 300, 0); }, true, kLeftThreads};
            c.probe = SideData{1500, [](uint32_t i) { return NullKeyRow(i * 7, 350, 0); }, false, kLeftThreads};
            size_t padded = 0;
            const std::vector<std::string> want = ExpectedJoin(c, &padded);
            ASSERT_GT(padded, 0u) << c.label;
            if (build_rows > 0) ASSERT_GT(want.size(), padded + 1000) << c.label;
            for (const unsigned threads : {1u, kLeftThreads}) {
                for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
                    const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
                    const std::string where = c.label + ", " + std::to_string(threads) + " threads" + (cfg.limit ? ", spilled" : "");
                    EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                    EXPECT_EQ(got.Join().probe_rows_padded, padded) << where;
                    if (cfg.limit && build_rows > 0) EXPECT_GT(got.Join().spilled_partitions, 0u) << where;
                }
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftProbePreservedWhenEveryBuildRowSpilled) {
    // Build keys sit in the even level-0 partitions only. Spilling everything leaves
    // no build row in memory: probe rows of the odd partitions stay off disk
    // and go out padded with the morsels; the even ones' rows come back
    // in the spill phase, matched or padded. NULL keys never go to disk.
    const auto keys = KeysByPartition(8);
    std::vector<int64_t> build_keys;
    std::vector<int64_t> probe_keys;
    uint64_t build_mask = 0;
    for (size_t q = 0; q < kSpillPartitions; ++q) {
        probe_keys.insert(probe_keys.end(), keys[q].begin(), keys[q].end());
        if (q % 2 != 0) continue;
        build_keys.insert(build_keys.end(), keys[q].begin(), keys[q].begin() + 4);
        build_mask |= uint64_t{1} << q;
    }
    JoinCase c;
    c.label = "LEFT, every build row spilled";
    c.nullable = true;
    c.left_outer = true;
    c.residual = true;
    c.build = SideData{static_cast<uint32_t>(build_keys.size() * 3), [&build_keys](uint32_t i) { return PlainRow(build_keys[i % build_keys.size()], i, 20); }, false,
                       kLeftThreads};
    c.probe = SideData{static_cast<uint32_t>(probe_keys.size() * 2),
                       [&probe_keys](uint32_t i) {
                           JoinRow r = PlainRow(probe_keys[i % probe_keys.size()], i);
                           if (i % 9 == 4) r.nulls |= 1u;        // a NULL key
                           if (i % 11 == 6) r.nulls |= 1u << 2;  // a NULL v, so the residual is NULL
                           return r;
                       },
                       false, kLeftThreads};
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    size_t invalid = 0;
    size_t to_disk = 0;
    size_t stay = 0;  // rows of partitions without build rows: padded with the morsels
    for (uint32_t i = 0; i < c.probe.rows; ++i) {
        const JoinRow r = c.probe.make(i);
        if ((r.nulls & 1) != 0) {
            ++invalid;
        } else if ((build_mask >> KeyPartition(r.k) & 1) != 0) {
            ++to_disk;
        } else {
            ++stay;
        }
    }
    ASSERT_GT(stay, 0u);
    ASSERT_GT(padded, invalid + stay) << "some rows that went to disk come back padded";
    ASSERT_GT(want.size(), padded);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_spilled_dir");
    std::filesystem::remove_all(dir);
    for (const unsigned threads : {1u, kLeftThreads}) {
        for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
            const std::string where = c.label + ", " + std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                      (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.probe_rows_padded, padded) << where;
            EXPECT_EQ(info.probe_rows_invalid, invalid) << where;
            if (!cfg.spill_everything) continue;
            // Every partition holding build rows went to disk, and only those.
            EXPECT_EQ(info.spilled_mask, build_mask) << where;
            EXPECT_EQ(info.build_rows, c.build.rows) << where;
            EXPECT_EQ(info.partitions_started, info.spilled_partitions) << where;
            EXPECT_EQ(info.probe_rows_diverted, to_disk) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftProbePreservedChunkedPiece) {
    // 3,000 build rows of key 7, loaded at most 300 at a time: the level-0
    // piece splits into one part, which then loads in chunks. Probe rows: key 7
    // paired by most build rows or by three, by none (v too big, or NULL),
    // and keys sharing 7's piece at both levels that match nothing. Whether a row
    // matched is kept across every chunk; rows of 2,000 bytes fill several probe blocks.
    std::vector<int64_t> neighbours;
    for (int64_t k = 8; neighbours.size() < 3; ++k) {
        if (KeyPartition(k) == KeyPartition(7) && KeyPartition(k, 1) == KeyPartition(7, 1)) neighbours.push_back(k);
    }
    JoinCase c;
    c.label = "LEFT, chunked piece";
    c.nullable = true;
    c.left_outer = true;
    c.residual = true;
    c.build = SideData{3000, [](uint32_t i) { return PlainRow(7, i); }, false, kLeftThreads};
    c.probe = SideData{80,
                       [neighbours](uint32_t i) {
                           JoinRow r = PlainRow(7, i, 2000);
                           switch (i % 5) {
                               case 0: break;                            // v = i: most build rows pass
                               case 1: r.v = 2996; break;                // build rows 2997 to 2999 pass
                               case 2: r.v = 5000; break;                // no build row passes
                               case 3: r.nulls |= 1u << 2; break;        // a NULL v never passes
                               default: r.k = neighbours[i % 3]; break;  // shares the piece, matches nothing
                           }
                           return r;
                       },
                       false, kLeftThreads};
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    ASSERT_EQ(padded, 48u);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_chunked_dir");
    std::filesystem::remove_all(dir);
    for (const unsigned threads : {1u, kLeftThreads}) {
        EXPECT_EQ(BytesDifference(RunSpillIn(dir, &pool, c.label, Unspilled(threads), [&c] { return OneJoin(c); }).rows, want), "")
            << threads << " threads";
        // Spilling everything, or squeezed to no room while building.
        for (JoinSpillConfig capped : {Everything(threads), Squeezed(threads, 0)}) {
            capped.load_cap = 300;
            const std::string where = std::to_string(threads) + " threads" + (capped.spill_everything ? ", everything" : ", squeezed");
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, capped, [&c] { return OneJoin(c); });
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.spilled_partitions, 1u) << where;
            EXPECT_EQ(info.splits, 1u) << where;
            EXPECT_EQ(info.chunked_pieces, 1u) << where;
            EXPECT_GE(info.loads, 3u) << where << ": a block or two per chunk";
            EXPECT_EQ(info.probe_rows_diverted, 80u) << where;
            EXPECT_EQ(info.probe_rows_padded, padded) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftProbePreservedSplitKeepsProbeOnlyPieces) {
    // 2,000 keys of one level-0 partition; build rows only for keys in an even level-1
    // part. With loads capped at 1,000 rows the partition splits once. Its odd parts
    // hold probe rows alone, and a LEFT join still runs them, padding every row.
    const std::vector<int64_t> keys = KeysIn(5, 2000);
    std::vector<int64_t> build_keys;
    uint64_t probe_parts = 0;
    for (const int64_t k : keys) {
        probe_parts |= uint64_t{1} << KeyPartition(k, 1);
        if (KeyPartition(k, 1) % 2 == 0) build_keys.push_back(k);
    }
    JoinCase c;
    c.label = "LEFT, split";
    c.left_outer = true;
    c.build = SideData{static_cast<uint32_t>(build_keys.size() * 4), [&build_keys](uint32_t i) { return PlainRow(build_keys[i % build_keys.size()], i); }, false,
                       kLeftThreads};
    c.probe = SideData{4000, [&keys](uint32_t i) { return PlainRow(keys[(i * 7) % 2000], i); }, false, kLeftThreads};
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    ASSERT_GT(padded, 1000u);
    ASSERT_GT(build_keys.size() * 4, 1000u);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_split_dir");
    std::filesystem::remove_all(dir);
    for (const unsigned threads : {1u, kLeftThreads}) {
        EXPECT_EQ(BytesDifference(RunSpillIn(dir, &pool, c.label, Unspilled(threads), [&c] { return OneJoin(c); }).rows, want), "")
            << threads << " threads";
        for (JoinSpillConfig capped : {Everything(threads), Squeezed(threads, 0)}) {
            capped.load_cap = 1000;
            const std::string where = std::to_string(threads) + " threads" + (capped.spill_everything ? ", everything" : ", squeezed");
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, capped, [&c] { return OneJoin(c); });
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.spilled_partitions, 1u) << where;
            EXPECT_EQ(info.splits, 1u) << where;
            EXPECT_EQ(info.chunked_pieces, 0u) << where;
            EXPECT_EQ(info.deepest_level, 1) << where;
            // One load per level-1 part with probe rows: an odd one loads no build row.
            EXPECT_EQ(info.loads, static_cast<size_t>(__builtin_popcountll(probe_parts))) << where;
            EXPECT_EQ(info.probe_rows_padded, padded) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftUnderALimit) {
    // A LIMIT 5 above a LEFT join whose left rows find right rows half the
    // time, and above one with an empty right side, so every row is padded.
    // Built on the right, padded left rows come with the probe; built on the
    // left, after it, so the limit may stop the join in either phase.
    const auto keys = KeysByPartition(10);
    std::vector<int64_t> all;
    for (const auto& mine : keys) all.insert(all.end(), mine.begin(), mine.end());
    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_limit_dir");
    std::filesystem::remove_all(dir);
    for (const uint32_t build_rows : {6400u, 0u}) {
        JoinCase c;
        c.label = build_rows == 0 ? "LEFT limit, empty build" : "LEFT limit";
        c.left_outer = true;
        c.build = SideData{build_rows, [&all](uint32_t i) { return PlainRow(all[i % 640], i); }, false, kLeftThreads};
        c.probe = SideData{1280, [&all](uint32_t i) { return PlainRow(i % 2 == 0 ? all[i / 2] : 100000 + i, i); }, false, kLeftThreads};
        size_t padded = 0;
        const std::vector<std::string> every = ExpectedJoin(c, &padded);
        ASSERT_EQ(padded, build_rows == 0 ? 1280u : 640u);
        for (const JoinCase& run : {c, Twin(c)}) {
            const auto make = [&run] {
                std::vector<std::unique_ptr<Operator>> above;
                auto limit = std::make_unique<LimitOperator>(5);
                const LimitCounter* counter = &limit->Counter();
                above.push_back(std::move(limit));
                return OneJoin(run, std::move(above), counter);
            };
            for (const unsigned threads : {1u, kLeftThreads}) {
                for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
                    const JoinSpillResult got = RunSpillIn(dir, &pool, run.label, cfg, make);
                    const std::string where = run.label + ", " + std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                              (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
                    ASSERT_EQ(got.rows.size(), 5u) << where;
                    for (const std::string& row : got.rows) EXPECT_NE(std::find(every.begin(), every.end(), row), every.end()) << where;
                    // Every row the join gives differs from the others, so none came out twice.
                    std::vector<std::string> sorted = got.rows;
                    std::sort(sorted.begin(), sorted.end());
                    EXPECT_EQ(std::adjacent_find(sorted.begin(), sorted.end()), sorted.end()) << where;
                }
            }
        }
    }
    std::filesystem::remove_all(dir);
}

//  LEFT joins, the build side preserved

TEST_F(ParallelHashJoinTest, LeftBuildPreservedPadsUnmatched) {
    // Hand-fed, the left side built: key 3 and the NULL key match nothing,
    // so their rows go out after the probe. With the residual, 250's pairs are
    // FALSE and the NULL value's pair is NULL, so those rows go out padded too.
    // The NULL key's row never enters the table; it waits aside, in its own task.
    const auto null = std::nullopt;
    const std::vector<NullablePair> left_rows = {{2, 20}, {3, 30}, {1, 10}, {2, 250}, {4, null}, {null, 50}};
    const std::vector<NullablePair> right_rows = {{1, 100}, {2, 200}, {2, 201}, {4, 400}, {null, 500}};
    for (const bool residual : {false, true}) {
        const std::string where = residual ? "residual" : "no residual";
        auto made = LeftIntJoin(residual, true);
        QueryContext ctx{nullptr, nullptr};
        Batch rows = NullablePairBatch(left_rows);
        auto build = made.first->MakeLocal();
        made.first->Consume(rows, *build);
        made.first->Combine(std::move(build));
        made.first->Finalize(ctx);
        const HashJoinInfo built = *InspectHashJoin(*made.second);
        EXPECT_TRUE(built.build_left) << where;
        EXPECT_EQ(built.build_rows, 5u) << where;
        EXPECT_EQ(built.unmatchable_rows, 1u) << where;
        EXPECT_EQ(made.second->UnmatchedTaskCount(), 2u) << where << ": the one partition, then the unmatchable rows";

        Batch probe = NullablePairBatch(right_rows);
        auto local = made.second->MakeLocal();
        std::vector<NullablePair> got = DrainNullable(*made.second, probe, local.get());
        const std::vector<NullablePair> padded = DrainUnmatched(*made.second, local.get());
        EXPECT_EQ(padded, residual ? Sorted({{250, null}, {null, null}, {30, null}, {50, null}}) : Sorted({{30, null}, {50, null}})) << where;
        got.insert(got.end(), padded.begin(), padded.end());
        const std::vector<NullablePair> want =
            residual ? Sorted({{20, 200}, {20, 201}, {10, 100}, {250, null}, {null, null}, {30, null}, {50, null}})
                     : Sorted({{20, 200}, {20, 201}, {10, 100}, {250, 200}, {250, 201}, {null, 400}, {30, null}, {50, null}});
        EXPECT_EQ(Sorted(got), want) << where;
        EXPECT_EQ(InspectHashJoin(*made.second)->build_rows_padded, residual ? 4u : 2u) << where;
        EXPECT_EQ(InspectHashJoin(*made.second)->probe_rows_padded, 0u) << where;
    }

    // Hand-fed, nothing probed: every left row goes out padded, the NULL key's too.
    // Nothing built: no task, and right rows pair with nothing.
    {
        auto made = LeftIntJoin(false, true);
        QueryContext ctx{nullptr, nullptr};
        Batch rows = NullablePairBatch(left_rows);
        auto build = made.first->MakeLocal();
        made.first->Consume(rows, *build);
        made.first->Combine(std::move(build));
        made.first->Finalize(ctx);
        auto local = made.second->MakeLocal();
        EXPECT_EQ(DrainUnmatched(*made.second, local.get()), Sorted({{20, null}, {30, null}, {10, null}, {250, null}, {null, null}, {50, null}}));
    }
    {
        auto made = LeftIntJoin(false, true);
        QueryContext ctx{nullptr, nullptr};
        made.first->Combine(made.first->MakeLocal());
        made.first->Finalize(ctx);
        EXPECT_EQ(made.second->UnmatchedTaskCount(), 0u);
        Batch probe = NullablePairBatch(right_rows);
        auto local = made.second->MakeLocal();
        EXPECT_TRUE(DrainNullable(*made.second, probe, local.get()).empty());
    }

    // Hand-fed, every left key NULL, one worker. With its floor free, about 5.4 MB
    // of rows fit it while building, but Finalize can neither pool them (no shared
    // room) nor keep them (past the kept cap): they go to disk, freeing the floor
    // for the next breaker. With its floor held by another breaker, they go to disk
    // as they arrive.
    const std::string dir = TempPath("_left_build_pads_dir");
    std::filesystem::remove_all(dir);
    for (const bool floor_held : {false, true}) {
        const std::string where = floor_held ? "floor held" : "floor free";
        const uint32_t batches = floor_held ? 3 : 110;
        MemoryBudget budget(kWorkerMinimumBytes, 1);
        SpillCounters counters;
        {
            MemoryReservation other(&budget, 0);
            if (floor_held) ASSERT_TRUE(other.Grow(kWorkerMinimumBytes)) << where;
            auto made = LeftIntJoin(false, true);
            QueryContext ctx{nullptr, nullptr};
            ctx.budget = &budget;
            ctx.spill = &counters;
            ctx.temp_dir = &dir;
            auto build = made.first->MakeWorkerLocal(ctx, 0);
            for (uint32_t b = 0; b < batches; ++b) {
                std::vector<NullablePair> keyless;
                for (uint32_t i = 0; i < kBatchSize; ++i) keyless.emplace_back(std::nullopt, static_cast<int64_t>(b * kBatchSize + i));
                Batch rows = NullablePairBatch(keyless);
                made.first->Consume(rows, *build);
            }
            EXPECT_EQ(counters.files.load(), floor_held ? 1u : 0u) << where << ": written while building only when refused";
            made.first->Combine(std::move(build));
            made.first->Finalize(ctx);
            EXPECT_EQ(counters.files.load(), 1u) << where;
            if (!floor_held) {
                MemoryReservation next(&budget, 0);
                EXPECT_TRUE(next.Grow(kWorkerMinimumBytes)) << where << ": the floor is free again";
            }
            EXPECT_EQ(InspectHashJoin(*made.second)->unmatchable_rows, batches * kBatchSize) << where;
            auto local = made.second->MakeLocal();
            const std::vector<NullablePair> padded = DrainUnmatched(*made.second, local.get());
            ASSERT_EQ(padded.size(), batches * kBatchSize) << where;
            for (uint32_t i = 0; i < padded.size(); ++i) ASSERT_EQ(padded[i], NullablePair(static_cast<int64_t>(i), std::nullopt)) << where << ", row " << i;
        }
        EXPECT_EQ(budget.HeldBytes(), 0u) << where;
        EXPECT_TRUE(DirEmpty(dir)) << where;
    }

    // NULL keys on both sides and the residual's FALSE and NULL, with a right side
    // and an empty one, on 1 and 18 threads, spilled and not: the same rows
    // as building the right side, and as ExpectedJoin. The left side's NULL keys
    // are kept aside, never dropped.
    WorkerPool pool(kLeftThreads);
    for (const uint32_t right_rows_count : {3000u, 0u}) {
        for (const bool residual : {false, true}) {
            JoinCase c;
            c.label = std::string("LEFT") + (right_rows_count == 0 ? ", empty right" : "") + (residual ? ", residual" : "");
            c.nullable = true;
            c.left_outer = true;
            c.residual = residual;
            c.build = SideData{right_rows_count, [](uint32_t i) { return NullKeyRow(i, 300, 0); }, true, kLeftThreads};
            c.probe = SideData{1500, [](uint32_t i) { return NullKeyRow(i * 7, 350, 0); }, false, kLeftThreads};
            const JoinCase twin = Twin(c);
            size_t padded = 0;
            const std::vector<std::string> want = ExpectedJoin(c, &padded);
            const size_t matchable = MatchableRows(twin.build, 0);
            ASSERT_GT(padded, 0u) << c.label;
            ASSERT_LT(matchable, twin.build.rows) << c.label;
            if (right_rows_count > 0) ASSERT_GT(want.size(), padded + 1000) << c.label;
            for (const unsigned threads : {1u, kLeftThreads}) {
                for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
                    const JoinSpillResult got = RunSpillIn(dir, &pool, twin.label, cfg, [&twin] { return OneJoin(twin); });
                    const JoinSpillResult other = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
                    const std::string where = twin.label + ", " + std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                              (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
                    EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                    EXPECT_EQ(BytesDifference(got.rows, other.rows), "") << where << ": against the right side built";
                    const HashJoinInfo& info = got.Join();
                    EXPECT_TRUE(info.build_left) << where;
                    EXPECT_EQ(info.build_rows, matchable) << where;
                    EXPECT_EQ(info.unmatchable_rows, twin.build.rows - matchable) << where;
                    EXPECT_EQ(info.build_rows_padded, padded) << where;
                    EXPECT_EQ(info.probe_rows_padded, 0u) << where;
                    if (cfg.limit) EXPECT_GT(info.spilled_partitions, 0u) << where;
                }
            }
        }
    }

    // Every left key NULL: the table stays empty, the one task is the rows aside,
    // and only they can go to disk.
    JoinCase keyless;
    keyless.label = "LEFT built left, every key NULL";
    keyless.nullable = true;
    keyless.left_outer = true;
    keyless.build_left = true;
    keyless.build = SideData{2000,
                             [](uint32_t i) {
                                 JoinRow r = PlainRow(i % 50, i);
                                 r.nulls |= 1u;
                                 return r;
                             },
                             false, kLeftThreads};
    keyless.probe = SideData{500, [](uint32_t i) { return PlainRow(i % 50, i); }, false, kLeftThreads};
    size_t keyless_padded = 0;
    const std::vector<std::string> keyless_want = ExpectedJoin(keyless, &keyless_padded);
    ASSERT_EQ(keyless_padded, 2000u);
    ASSERT_EQ(keyless_want.size(), 2000u);
    for (const unsigned threads : {1u, kLeftThreads}) {
        for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
            const JoinSpillResult got = RunSpillIn(dir, &pool, keyless.label, cfg, [&keyless] { return OneJoin(keyless); });
            const std::string where = keyless.label + ", " + std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                      (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
            EXPECT_EQ(BytesDifference(got.rows, keyless_want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.build_rows, 0u) << where;
            EXPECT_EQ(info.unmatchable_rows, 2000u) << where;
            EXPECT_EQ(info.build_rows_padded, 2000u) << where;
            EXPECT_EQ(info.spilled_partitions, 0u) << where;
            if (cfg.limit) EXPECT_GT(got.files, 0u) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftBuildPreservedMatchedFlagsAcrossWorkers) {
    // The left side built: 70,000 rows of distinct keys, so the table has several
    // partitions. 20,000 right rows over 64 morsels hit the multiples of 7 below 35,000,
    // each four times from morsels far apart, so several workers may flag one row.
    // Every other left row goes out padded once, whichever workers probed.
    JoinCase c;
    c.label = "LEFT built left, flags across workers";
    c.left_outer = true;
    c.build_left = true;
    c.build = SideData{70000, [](uint32_t i) { return PlainRow(i, i, 4); }, false, kLeftThreads};
    c.probe = SideData{20000, [](uint32_t j) { return PlainRow((j * 7) % 35000, j, 4); }, false, 64};
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    ASSERT_EQ(padded, 65000u);
    ASSERT_EQ(want.size(), 85000u);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_flags_dir");
    std::filesystem::remove_all(dir);
    const JoinCase twin = Twin(c);
    EXPECT_EQ(BytesDifference(RunSpillIn(dir, &pool, twin.label, Unspilled(kLeftThreads), [&twin] { return OneJoin(twin); }).rows, want), "")
        << "the right side built";
    for (const unsigned threads : {1u, kLeftThreads}) {
        for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
            const std::string where = std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                      (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.build_rows_padded, padded) << where;
            if (cfg.limit) continue;
            EXPECT_EQ(info.partitions, JoinPartitionCount(70000, threads)) << where;
            EXPECT_GE(info.partitions, 2u) << where;
            EXPECT_EQ(info.spilled_partitions, 0u) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftBuildPreservedSpilledAndChunked) {
    // The left side built: 3,000 rows of key 7 (v = i),
    // loaded at most 300 at a time, so the level-0 piece splits into one part,
    // which loads in chunks. Each chunk must see every probe block before
    // its rows no pair kept go out: right rows of 2,000 bytes fill several
    // blocks; only the last right row (v = 2,500) pairs left rows 500 to 2,499.
    // Left rows with a NULL v (the residual is NULL), keys sharing 7's piece
    // and NULL keys go out padded too; NULL keys wait aside, never in a chain.
    std::vector<int64_t> neighbours;
    for (int64_t k = 8; neighbours.size() < 3; ++k) {
        if (KeyPartition(k) == KeyPartition(7) && KeyPartition(k, 1) == KeyPartition(7, 1)) neighbours.push_back(k);
    }
    JoinCase c;
    c.label = "LEFT built left, chunked piece";
    c.nullable = true;
    c.left_outer = true;
    c.build_left = true;
    c.residual = true;
    c.build = SideData{3000,
                       [neighbours](uint32_t i) {
                           JoinRow r = PlainRow(7, i);
                           if (i % 97 == 3) r.k = neighbours[i % 3];  // shares the piece, matches nothing
                           if (i % 101 == 7) r.nulls |= 1u;           // a NULL key
                           if (i % 89 == 11) r.nulls |= 1u << 2;      // a NULL v, so the residual is NULL
                           return r;
                       },
                       false, kLeftThreads};
    c.probe = SideData{80,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(7, i, 2000);
                           r.v = i == 79 ? 2500 : (i % 4 == 0 ? 500 : -1);
                           if (i % 4 == 1) r.nulls |= 1u << 2;  // a NULL v never passes
                           return r;
                       },
                       false, kLeftThreads};
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    const size_t unmatchable = c.build.rows - MatchableRows(c.build, 0);
    ASSERT_GT(unmatchable, 0u);
    ASSERT_GT(padded, 500u + unmatchable);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_build_chunked_dir");
    std::filesystem::remove_all(dir);
    const JoinCase twin = Twin(c);
    for (const unsigned threads : {1u, kLeftThreads}) {
        EXPECT_EQ(BytesDifference(RunSpillIn(dir, &pool, twin.label, Unspilled(threads), [&twin] { return OneJoin(twin); }).rows, want), "")
            << threads << " threads, the right side built";
        JoinSpillConfig capped = Everything(threads);
        capped.load_cap = 300;
        std::vector<JoinSpillConfig> configs = LeftConfigs(threads);
        configs.push_back(capped);
        for (const JoinSpillConfig& cfg : configs) {
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, cfg, [&c] { return OneJoin(c); });
            const std::string where = std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                      (cfg.limit && !cfg.spill_everything ? ", squeezed" : "") + (cfg.load_cap != 0 ? ", capped" : "");
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.build_rows_padded, padded) << where;
            EXPECT_EQ(info.unmatchable_rows, unmatchable) << where;
            if (cfg.load_cap == 0) continue;
            EXPECT_EQ(info.spilled_partitions, 1u) << where;
            EXPECT_EQ(info.splits, 1u) << where;
            EXPECT_EQ(info.chunked_pieces, 1u) << where;
            EXPECT_GE(info.loads, 3u) << where << ": a block or two per chunk";
            EXPECT_EQ(info.probe_rows_diverted, 80u) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftBuildPreservedSplitKeepsBuildOnlyPieces) {
    // The left side built: 4,000 rows over 2,000 keys of level-0 partition 5,
    // and 1,200 rows over 50 keys of partition 9. Right rows only for partition 5's
    // keys in an even level-1 part. With loads capped at 1,000 rows partition 5
    // splits once: its odd parts hold left rows alone, and they still run,
    // padding every row. Partition 9 has no right row at all: past the cap,
    // it loads in chunks instead of splitting, as it pairs nothing.
    const std::vector<int64_t> keys = KeysIn(5, 2000);
    const std::vector<int64_t> lone = KeysIn(9, 50);
    std::vector<int64_t> probe_keys;
    uint64_t build_parts = 0;
    for (const int64_t k : keys) {
        build_parts |= uint64_t{1} << KeyPartition(k, 1);
        if (KeyPartition(k, 1) % 2 == 0) probe_keys.push_back(k);
    }
    JoinCase c;
    c.label = "LEFT built left, split";
    c.left_outer = true;
    c.build_left = true;
    c.build = SideData{5200, [&keys, &lone](uint32_t i) { return PlainRow(i < 4000 ? keys[(i * 7) % 2000] : lone[i % 50], i); }, false, kLeftThreads};
    c.probe = SideData{static_cast<uint32_t>(probe_keys.size() * 4), [&probe_keys](uint32_t i) { return PlainRow(probe_keys[i % probe_keys.size()], i); },
                       false, kLeftThreads};
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    ASSERT_GT(padded, 1000u + 1200u);
    ASSERT_GT(probe_keys.size() * 4, 1000u);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_build_split_dir");
    std::filesystem::remove_all(dir);
    const JoinCase twin = Twin(c);
    for (const unsigned threads : {1u, kLeftThreads}) {
        EXPECT_EQ(BytesDifference(RunSpillIn(dir, &pool, c.label, Unspilled(threads), [&c] { return OneJoin(c); }).rows, want), "")
            << threads << " threads";
        for (JoinSpillConfig capped : {Everything(threads), Squeezed(threads, 0)}) {
            capped.load_cap = 1000;
            const std::string where = std::to_string(threads) + " threads" + (capped.spill_everything ? ", everything" : ", squeezed");
            const JoinSpillResult other = RunSpillIn(dir, &pool, twin.label, capped, [&twin] { return OneJoin(twin); });
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, capped, [&c] { return OneJoin(c); });
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            EXPECT_EQ(BytesDifference(got.rows, other.rows), "") << where << ": against the right side built";
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(info.spilled_partitions, 2u) << where;
            EXPECT_EQ(info.partitions_started, 2u) << where;
            EXPECT_EQ(info.splits, 1u) << where;
            EXPECT_EQ(info.chunked_pieces, 1u) << where;
            EXPECT_EQ(info.deepest_level, 1) << where;
            // A load per level-1 part with left rows, odd ones too, then partition 9's chunks.
            EXPECT_GE(info.loads, static_cast<size_t>(__builtin_popcountll(build_parts)) + 1) << where;
            EXPECT_EQ(info.build_rows_padded, padded) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, LeftBuildPreservedUnmatchedRowsReachASpilledJoin) {
    // A LEFT join building its left side L feeds a second join on L's v,
    // built from S. L's keys 0 to 199 and its NULL keys meet no right
    // row, so they go out padded. With every build spilled, the NULL keys' rows leave
    // in the first join's unmatched phase and the second join sends them to disk:
    // its spill phase must come after, or they're lost.
    const SideData left{3000,
                        [](uint32_t i) {
                            JoinRow r = PlainRow(i % 400, i);
                            r.v = i % 250;
                            if (i % 13 == 5) r.nulls |= 1u;
                            return r;
                        },
                        false, kLeftThreads};
    const SideData right{1500, [](uint32_t i) { return PlainRow(200 + i % 600, i); }, false, kLeftThreads};
    const SideData third{400, [](uint32_t i) { return PlainRow(i % 200, i, 20); }, true, kLeftThreads};
    JoinCase first;
    first.label = "LEFT built left, then a join";
    first.nullable = true;
    first.left_outer = true;
    first.build_left = true;
    first.build = left;
    first.probe = right;
    const auto make = [&third](const JoinCase& c) {
        SpillPlan plan;
        auto a = MakeHashJoin(SpecOf(c));
        JoinSpec spec;
        spec.build_key = Col(0, LayoutOf(SideTypes()));
        spec.probe_key = Col(2, OutputLayout(c));
        spec.build_payload = {0, 1, 2, 3, 4};
        spec.probe_slots = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        spec.types = JoinTypes();
        spec.types.insert(spec.types.end(), SideTypes().begin(), SideTypes().end());
        auto b = MakeHashJoin(std::move(spec));
        auto rows = std::make_unique<BytesSink>();
        plan.out = rows.get();
        plan.sources.push_back(std::make_unique<SideInput>(c.build));
        plan.sources.push_back(std::make_unique<SideInput>(third));
        plan.sources.push_back(std::make_unique<SideInput>(c.probe));
        plan.joins = {a.second.get(), b.second.get()};
        plan.pipelines.push_back(Pipeline{plan.sources[0].get(), {}, a.first.get(), {}});
        plan.pipelines.push_back(Pipeline{plan.sources[1].get(), {}, b.first.get(), {}});
        plan.pipelines.push_back(Pipeline{plan.sources[2].get(), {a.second.get(), b.second.get()}, rows.get(), {0, 1}});
        plan.first_probe = 2;
        plan.sinks.push_back(std::move(a.first));
        plan.sinks.push_back(std::move(b.first));
        plan.sinks.push_back(std::move(rows));
        plan.operators.push_back(std::move(a.second));
        plan.operators.push_back(std::move(b.second));
        return plan;
    };

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_then_join_dir");
    std::filesystem::remove_all(dir);
    const JoinCase twin = Twin(first);
    const JoinSpillResult want = RunSpillIn(dir, &pool, twin.label, Unspilled(1), [&] { return make(twin); });
    ASSERT_GT(want.rows.size(), 2000u);
    ASSERT_GT(want.Join().probe_rows_padded, 1000u);
    for (const unsigned threads : {1u, kLeftThreads}) {
        for (const JoinSpillConfig& cfg : LeftConfigs(threads)) {
            const JoinSpillResult got = RunSpillIn(dir, &pool, first.label, cfg, [&] { return make(first); });
            const std::string where = std::to_string(threads) + " threads" + (cfg.spill_everything ? ", everything" : "") +
                                      (cfg.limit && !cfg.spill_everything ? ", squeezed" : "");
            EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << where << ": against the first join built on its right";
            ASSERT_EQ(got.joins.size(), 2u) << where;
            EXPECT_EQ(got.joins[0].build_rows_padded, want.Join().probe_rows_padded) << where;
            if (!cfg.limit) continue;
            EXPECT_GT(got.joins[0].unmatchable_rows, 0u) << where;
            EXPECT_GT(got.joins[1].spilled_partitions, 0u) << where;
            EXPECT_GT(got.joins[1].probe_rows_diverted, 0u) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

// A LEFT case's padded left rows by where they pad.
struct PaddedHomes {
    size_t keyless{0};  // a NULL key pads outside any spilled partition
    size_t memory{0};   // a key of an in-memory partition
    size_t disk{0};     // a key of a partition in spilled_mask
};

// Splits a LEFT case's padded left rows by their int key on slot 0.
PaddedHomes PaddedByHome(const JoinCase& c, uint64_t spilled_mask) {
    const SideData& left_side = c.build_left ? c.build : c.probe;
    const SideData& right_side = c.build_left ? c.probe : c.build;
    std::unordered_multimap<int64_t, JoinRow> right;
    for (uint32_t i = 0; i < right_side.rows; ++i) {
        const JoinRow r = right_side.make(i);
        if ((r.nulls & 1) == 0) right.emplace(r.k, r);
    }
    PaddedHomes padded;
    for (uint32_t i = 0; i < left_side.rows; ++i) {
        const JoinRow l = left_side.make(i);
        if ((l.nulls & 1) != 0) {
            ++padded.keyless;
            continue;
        }
        const auto range = right.equal_range(l.k);
        const bool kept = std::any_of(range.first, range.second, [&](const auto& entry) {
            const JoinRow& r = entry.second;
            return !c.residual || (((l.nulls | r.nulls) >> 2 & 1) == 0 && l.v < r.v);
        });
        if (kept) continue;
        ++((spilled_mask >> KeyPartition(l.k) & 1) != 0 ? padded.disk : padded.memory);
    }
    return padded;
}

// Build rows with an int key on slot 0 whose partition stayed in memory.
size_t BuildRowsInMemory(const SideData& build, uint64_t spilled_mask) {
    size_t n = 0;
    for (uint32_t i = 0; i < build.rows; ++i) {
        const JoinRow r = build.make(i);
        if ((r.nulls & 1) == 0 && (spilled_mask >> KeyPartition(r.k) & 1) == 0) ++n;
    }
    return n;
}

TEST_F(ParallelHashJoinTest, LeftPartlySpilledBuild) {
    // Build rows of about 700 bytes, 4.5 MB in all. Squeezed to one grant,
    // one thread keeps some partitions in memory and writes the rest out.
    // NULL keys on both sides, and the residual's FALSE and NULL. Probe batches
    // mix pairs from memory, rows sent to disk and padded rows. Built on the left,
    // in-memory partitions pad in the unmatched phase, spilled ones in the spill phase.
    const auto big = [](uint32_t i) {
        JoinRow r = PlainRow(i % 640, i, 700);
        if (i % 9 == 4) r.nulls |= 1u;       // a NULL key
        if (i % 7 == 2) r.nulls |= 1u << 2;  // a NULL v, so the residual is NULL
        return r;
    };
    const auto small = [](uint32_t i) {
        JoinRow r = PlainRow((i * 3) % 800, i);  // keys 640 to 799 match nothing
        if (i % 11 == 6) r.nulls |= 1u;
        if (i % 13 == 5) r.nulls |= 1u << 2;
        return r;
    };
    JoinCase probe_kept;
    probe_kept.label = "LEFT, partly spilled";
    probe_kept.nullable = true;
    probe_kept.left_outer = true;
    probe_kept.residual = true;
    probe_kept.build = SideData{6400, big, false, kLeftThreads};
    probe_kept.probe = SideData{3200, small, false, kLeftThreads};
    JoinCase build_kept = probe_kept;
    build_kept.label = "LEFT built left, partly spilled";
    build_kept.build_left = true;

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_left_partly_dir");
    std::filesystem::remove_all(dir);
    for (const JoinCase& c : {probe_kept, build_kept}) {
        size_t padded = 0;
        const std::vector<std::string> want = ExpectedJoin(c, &padded);
        ASSERT_GT(padded, 0u) << c.label;
        for (const unsigned threads : {1u, kLeftThreads}) {
            const JoinSpillResult got = RunSpillIn(dir, &pool, c.label, Squeezed(threads, 1), [&c] { return OneJoin(c); });
            const std::string where = c.label + ", " + std::to_string(threads) + " threads";
            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
            const HashJoinInfo& info = got.Join();
            EXPECT_EQ(c.build_left ? info.build_rows_padded : info.probe_rows_padded, padded) << where;
            EXPECT_GT(info.spilled_partitions, 0u) << where;
            if (threads != 1) continue;
            // One thread keeps rows of some partitions in memory, and keyed rows
            // pad from both homes, NULL keys aside.
            EXPECT_LT(info.spilled_partitions, kSpillPartitions) << where;
            EXPECT_GT(BuildRowsInMemory(c.build, info.spilled_mask), 0u) << where;
            const PaddedHomes homes = PaddedByHome(c, info.spilled_mask);
            EXPECT_EQ(homes.keyless + homes.memory + homes.disk, padded) << where;
            EXPECT_GT(homes.memory, 0u) << where;
            EXPECT_GT(homes.disk, 0u) << where;
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinSpillTest, LeftBuildKeepsItsTableOnItsFloorOnceUnmatchableRowsLeave) {
    // The left side built on one worker with just its floor, so nothing can pool.
    // Its keyed rows fit the kept cap, but not beside its NULL-key rows. At Finalize
    // those go to disk, and then the table stays on the floor: no partition spills.
    JoinCase c;
    c.label = "LEFT built left, unmatchable rows past the kept cap";
    c.nullable = true;
    c.left_outer = true;
    c.build_left = true;
    c.build = SideData{6600, [](uint32_t i) {
                           JoinRow r = PlainRow(i % 500, i);
                           if (i % 3 != 0) r.nulls |= 1u;  // two rows in three have a NULL key
                           return r;
                       }};
    c.probe = SideData{1000, [](uint32_t i) { return PlainRow((i * 2) % 700, i); }};  // even keys: odd ones pad
    size_t padded = 0;
    const std::vector<std::string> want = ExpectedJoin(c, &padded);
    const size_t unmatchable = c.build.rows - MatchableRows(c.build, 0);
    ASSERT_GT(padded, unmatchable);

    JoinSpillConfig cfg = Unspilled(1);
    cfg.limit = kWorkerMinimumBytes;
    const KeptCapScope cap(512 * 1024);
    const JoinSpillResult got = RunJoin(c, cfg);
    EXPECT_EQ(BytesDifference(got.rows, want), "");
    const HashJoinInfo& info = got.Join();
    EXPECT_EQ(info.unmatchable_rows, unmatchable);
    EXPECT_EQ(info.build_rows_padded, padded);
    EXPECT_EQ(got.files, 1u) << "the unmatchable rows' file, and nothing else";
    EXPECT_EQ(info.spilled_partitions, 0u);
    EXPECT_EQ(info.spilled_mask, 0u);
}

TEST_F(ParallelHashJoinTest, LeftJoinEndToEnd) {
    // Two small tables with NULLs, through ExecuteSQL, against answers worked out here.
    struct P {
        std::optional<int64_t> k;
        int64_t v;
        std::optional<std::string> s;
    };
    struct Q {
        std::optional<int64_t> k;
        std::optional<int64_t> w;
        std::string t;
    };
    std::vector<P> p;
    std::vector<Q> q;
    for (int64_t i = 0; i < 40; ++i) {
        p.push_back({i % 7 == 3 ? std::nullopt : std::optional<int64_t>(i % 13), i, i % 5 == 2 ? std::nullopt : std::optional<std::string>("p" + std::to_string(i))});
    }
    for (int64_t i = 0; i < 30; ++i) {
        q.push_back({i % 6 == 4 ? std::nullopt : std::optional<int64_t>(i % 9), i % 4 == 1 ? std::nullopt : std::optional<int64_t>(i * 3 % 50), "q" + std::to_string(i)});
    }
    const auto field = [](const auto& v) -> std::string {
        if (!v) return "\\N";
        std::ostringstream out;
        out << *v;
        return out.str();
    };
    std::string p_text;
    for (const P& r : p) p_text += field(r.k) + "|" + std::to_string(r.v) + "|" + field(r.s) + "\n";
    std::string q_text;
    for (const Q& r : q) q_text += field(r.k) + "|" + field(r.w) + "|" + r.t + "\n";
    const auto load = [&](const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = TempPath("_" + name + ".tbl");
        std::ofstream(path, std::ios::binary) << text;
        extra_files_.push_back(path);
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
    };
    load("p", Schema({Column("p_k", ColumnType::Integer(), true), Column("p_v", ColumnType::Integer()), Column("p_s", ColumnType::Varchar(8), true)}), p_text);
    load("q", Schema({Column("q_k", ColumnType::Integer(), true), Column("q_w", ColumnType::Integer(), true), Column("q_t", ColumnType::Text())}), q_text);

    // A cell as the tests print it.
    const auto text = [](const auto& v) -> std::string {
        if (!v) return "NULL";
        std::ostringstream out;
        out << *v;
        return out.str();
    };
    const auto same_key = [](const P& a, const Q& b) { return a.k && b.k && *a.k == *b.k; };
    // Each p row's pairs that pass `on`, or the row once with q's NULLs.
    const auto left_join = [&](const std::function<bool(const P&, const Q&)>& on, const std::function<std::string(const P&, const Q*)>& cells) {
        std::vector<std::string> rows;
        for (const P& a : p) {
            size_t kept = 0;
            for (const Q& b : q) {
                if (!on(a, b)) continue;
                rows.push_back(cells(a, &b));
                ++kept;
            }
            if (kept == 0) rows.push_back(cells(a, nullptr));
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    const auto none = std::optional<int64_t>();
    std::vector<std::pair<std::string, std::vector<std::string>>> cases;
    cases.emplace_back("SELECT p_v, p_s, q_k, q_t FROM p LEFT JOIN q ON p_k = q_k",
                       left_join(same_key, [&](const P& a, const Q* b) {
                           return text(std::optional<int64_t>(a.v)) + "|" + text(a.s) + "|" + text(b ? b->k : none) + "|" + (b ? b->t : "NULL");
                       }));
    // The residual is NULL where q_w is, and that pair isn't kept.
    cases.emplace_back("SELECT p_v, q_w FROM p LEFT JOIN q ON p_k = q_k AND p_v < q_w",
                       left_join([&](const P& a, const Q& b) { return same_key(a, b) && b.w && a.v < *b.w; },
                                 [&](const P& a, const Q* b) { return std::to_string(a.v) + "|" + text(b ? b->w : none); }));
    // A term on p alone decides matches, never which p rows come out.
    cases.emplace_back("SELECT p_v, q_t FROM p LEFT JOIN q ON p_k = q_k AND p_v > 20",
                       left_join([&](const P& a, const Q& b) { return same_key(a, b) && a.v > 20; },
                                 [&](const P& a, const Q* b) { return std::to_string(a.v) + "|" + (b ? b->t : "NULL"); }));
    // q_t is never NULL in q, so only padded rows pass.
    {
        std::vector<std::string> unmatched;
        for (const P& a : p) {
            if (std::none_of(q.begin(), q.end(), [&](const Q& b) { return same_key(a, b); })) unmatched.push_back(std::to_string(a.v));
        }
        std::sort(unmatched.begin(), unmatched.end());
        ASSERT_FALSE(unmatched.empty());
        cases.emplace_back("SELECT p_v FROM p LEFT JOIN q ON p_k = q_k WHERE q_t IS NULL", unmatched);
    }
    // Aggregates above see the padded side as NULL: COUNT(q_k) skips it, COUNT(*) doesn't.
    {
        std::map<std::optional<int64_t>, std::tuple<int64_t, int64_t, std::optional<int64_t>>> groups;
        for (const P& a : p) {
            auto& [count_k, count_all, most] = groups[a.k];
            size_t kept = 0;
            for (const Q& b : q) {
                if (!same_key(a, b)) continue;
                ++kept;
                ++count_k;
                ++count_all;
                if (b.w && (!most || *b.w > *most)) most = b.w;
            }
            if (kept == 0) ++count_all;
        }
        std::vector<std::string> rows;
        for (const auto& [k, g] : groups) {
            rows.push_back(text(k) + "|" + std::to_string(std::get<0>(g)) + "|" + std::to_string(std::get<1>(g)) + "|" + text(std::get<2>(g)));
        }
        std::sort(rows.begin(), rows.end());
        cases.emplace_back("SELECT p_k, COUNT(q_k), COUNT(*), MAX(q_w) FROM p LEFT JOIN q ON p_k = q_k GROUP BY p_k", rows);
    }
    // No key equality: a nested-loop join; p_v from 24 up pairs with nothing.
    // q_t is NOT NULL in q, yet NULL once padded.
    const auto doubled_below = [](const P& a, const Q& b) { return b.w && a.v * 2 < *b.w; };
    cases.emplace_back("SELECT p_v, q_t FROM p LEFT JOIN q ON p_v * 2 < q_w",
                       left_join(doubled_below, [](const P& a, const Q* b) { return std::to_string(a.v) + "|" + (b ? b->t : "NULL"); }));
    {
        std::vector<std::string> rows;
        for (const P& a : p) {
            const auto n = std::count_if(q.begin(), q.end(), [&](const Q& b) { return doubled_below(a, b); });
            rows.push_back(std::to_string(a.v) + "|" + std::to_string(n));
        }
        std::sort(rows.begin(), rows.end());
        ASSERT_NE(std::find(rows.begin(), rows.end(), "39|0"), rows.end());
        cases.emplace_back("SELECT p_v, COUNT(q_t) FROM p LEFT JOIN q ON p_v * 2 < q_w GROUP BY p_v", rows);
    }
    // Joins that hand up no column still count their padded rows.
    for (const bool keyed : {true, false}) {
        const auto rows = left_join(keyed ? std::function<bool(const P&, const Q&)>(same_key) : doubled_below, [](const P&, const Q*) { return std::string(); });
        const std::string on = keyed ? "p_k = q_k" : "p_v * 2 < q_w";
        cases.emplace_back("SELECT COUNT(*) FROM p LEFT JOIN q ON " + on, std::vector<std::string>{std::to_string(rows.size())});
    }

    // A result's rows as text, NULL cells as NULL, sorted.
    const auto rows_of = [](const QueryResult& r) {
        std::vector<std::string> rows;
        for (const Tuple& t : r.tuples) {
            std::string row;
            for (uint32_t col = 0; col < r.schema.GetColumnCount(); ++col) row += (col > 0 ? "|" : "") + (t.IsNull(col) ? "NULL" : t.GetValue(r.schema, col).ToString());
            rows.push_back(row);
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    // Each hash join builds by its estimates, then its right child, then its left.
    for (const int side : {-1, 0, 1}) {
        const BuildSideScope scope(side);
        for (const unsigned threads : {1u, kLeftThreads}) {
            for (const bool spill : {false, true}) {
                QueryOptions options;
                options.threads = threads;
                options.spill_everything = spill;
                const std::string where = std::to_string(threads) + " threads" + (spill ? ", spilled" : "") + ", side " + std::to_string(side);
                for (const auto& [sql, want] : cases) EXPECT_EQ(rows_of(db_->ExecuteSQL(sql, options)), want) << sql << ", " << where;

                // Under a LIMIT: three of the rows each join gives, none twice,
                // since p_v and q_t are unique.
                for (const size_t c : {size_t{0}, size_t{5}}) {
                    const std::string limited = cases[c].first + " LIMIT 3";
                    const std::vector<std::string> some = rows_of(db_->ExecuteSQL(limited, options));
                    ASSERT_EQ(some.size(), 3u) << limited << ", " << where;
                    for (const std::string& row : some) EXPECT_NE(std::find(cases[c].second.begin(), cases[c].second.end(), row), cases[c].second.end()) << limited;
                    EXPECT_EQ(std::adjacent_find(some.begin(), some.end()), some.end()) << limited << ", " << where;
                }
            }
        }
    }
}

//  RIGHT and FULL joins

// A RIGHT case's runs: LEFT's three, then spilling everything with loads capped at two rows.
std::vector<JoinSpillConfig> RightConfigs(unsigned threads) {
    std::vector<JoinSpillConfig> configs = LeftConfigs(threads);
    JoinSpillConfig capped = Everything(threads);
    capped.load_cap = 2;
    configs.push_back(capped);
    return configs;
}

// A FULL case's runs: RIGHT's, then squeezed to no shared room with loads capped at two rows.
std::vector<JoinSpillConfig> FullConfigs(unsigned threads) {
    std::vector<JoinSpillConfig> configs = RightConfigs(threads);
    JoinSpillConfig capped = Squeezed(threads, 0);
    capped.load_cap = 2;
    configs.push_back(capped);
    return configs;
}

// How a spill run is named in messages.
std::string ConfigName(const JoinSpillConfig& cfg) {
    return std::to_string(cfg.threads) + " threads" + (cfg.spill_everything ? ", everything" : "") + (cfg.limit && !cfg.spill_everything ? ", squeezed" : "") +
           (cfg.load_cap != 0 ? ", capped" : "");
}

// What an outer join pads, by side.
struct OuterPadded {
    size_t probe{0};
    size_t build{0};
};

// Any outer join written out, as BytesSink rows: the pairs ExpectedJoin makes, then
// each preserved left row no pair kept, then each preserved right row, beside NULLs.
std::vector<std::string> ExpectedOuterJoin(const JoinCase& c, OuterPadded* padded = nullptr) {
    std::vector<JoinRow> build;
    std::vector<JoinRow> probe;
    for (uint32_t i = 0; i < c.build.rows; ++i) build.push_back(c.build.make(i));
    for (uint32_t i = 0; i < c.probe.rows; ++i) probe.push_back(c.probe.make(i));
    const std::vector<JoinRow>& left = c.build_left ? build : probe;
    const std::vector<JoinRow>& right = c.build_left ? probe : build;
    const uint32_t left_key = c.build_left ? c.build_key_slot : c.probe_key_slot;
    const uint32_t right_key = c.build_left ? c.probe_key_slot : c.build_key_slot;

    std::unordered_multimap<std::string, size_t> by_key;
    for (size_t j = 0; j < right.size(); ++j) {
        if (const auto key = KeyText(right[j], right_key)) by_key.emplace(*key, j);
    }
    const std::string nulls = [] {
        std::string cells;
        for (size_t s = 0; s < SideTypes().size(); ++s) cells += kNullCell;
        return cells;
    }();
    std::vector<std::string> rows;
    std::vector<uint8_t> right_matched(right.size(), 0);
    size_t left_padded = 0;
    for (const JoinRow& a : left) {
        const auto key = KeyText(a, left_key);
        const auto range = key ? by_key.equal_range(*key) : std::make_pair(by_key.end(), by_key.end());
        size_t kept = 0;
        for (auto it = range.first; it != range.second; ++it) {
            const JoinRow& b = right[it->second];
            // A NULL v makes the residual NULL, which keeps nothing.
            if (c.residual && ((a.nulls | b.nulls) >> 2 & 1) != 0) continue;
            if (c.residual && !(a.v < b.v)) continue;
            std::string row;
            AppendSide(a, row);
            AppendSide(b, row);
            rows.push_back(std::move(row));
            right_matched[it->second] = 1;
            ++kept;
        }
        if (!c.left_outer || kept > 0) continue;
        std::string row;
        AppendSide(a, row);
        rows.push_back(row + nulls);
        ++left_padded;
    }
    size_t right_padded = 0;
    for (size_t j = 0; j < right.size() && c.right_outer; ++j) {
        if (right_matched[j] != 0) continue;
        std::string row = nulls;
        AppendSide(right[j], row);
        rows.push_back(std::move(row));
        ++right_padded;
    }
    if (padded != nullptr) {
        padded->build = c.build_left ? left_padded : right_padded;
        padded->probe = c.build_left ? right_padded : left_padded;
    }
    return rows;
}

// A hand-fed outer join of (key, value) left rows against (key, payload) right rows:
// the value, then the payload. With the residual, a pair needs value < payload.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> OuterIntJoin(bool left_outer, bool right_outer, bool residual, bool build_left) {
    const InputLayout two = LayoutOf({kInt, kInt}, true);
    JoinSpec spec;
    spec.build_key = Col(0, two);
    spec.probe_key = Col(0, two);
    spec.build_payload = {1};
    spec.probe_slots = {1};
    spec.types = {kInt, kInt};
    spec.build_left = build_left;
    spec.left_outer = left_outer;
    spec.right_outer = right_outer;
    if (residual) spec.residual = Compare(BinaryOp::Op::LT, RefTo(0), RefTo(1), two);
    return MakeHashJoin(std::move(spec));
}

TEST_F(ParallelHashJoinTest, RightAndFullPadByHand) {
    // Hand-fed: left key 3 and the NULL key match nothing, nor do right keys 5 and NULL.
    // With the residual, 250's pairs are FALSE and the NULL value's pair is NULL.
    // RIGHT pads the right rows no pair kept; FULL also the left ones. Either side builds.
    const auto null = std::nullopt;
    const std::vector<NullablePair> left_rows = {{2, 20}, {3, 30}, {1, 10}, {2, 250}, {4, null}, {null, 50}};
    const std::vector<NullablePair> right_rows = {{1, 100}, {2, 200}, {2, 201}, {4, 400}, {null, 500}, {5, 600}};
    const std::vector<NullablePair> pairs = {{20, 200}, {20, 201}, {10, 100}, {250, 200}, {250, 201}, {null, 400}};
    const std::vector<NullablePair> kept_pairs = {{20, 200}, {20, 201}, {10, 100}};
    for (const bool full : {false, true}) {
        for (const bool residual : {false, true}) {
            std::vector<NullablePair> want = residual ? kept_pairs : pairs;
            const std::vector<NullablePair> right_padded = residual ? std::vector<NullablePair>{{null, 400}, {null, 500}, {null, 600}} : std::vector<NullablePair>{{null, 500}, {null, 600}};
            const std::vector<NullablePair> left_padded = residual ? std::vector<NullablePair>{{30, null}, {250, null}, {null, null}, {50, null}} : std::vector<NullablePair>{{30, null}, {50, null}};
            want.insert(want.end(), right_padded.begin(), right_padded.end());
            if (full) want.insert(want.end(), left_padded.begin(), left_padded.end());
            for (const bool build_left : {false, true}) {
                const std::string where = std::string(full ? "FULL" : "RIGHT") + (residual ? ", residual" : "") + (build_left ? ", build left" : ", build right");
                auto made = OuterIntJoin(full, true, residual, build_left);
                QueryContext ctx{nullptr, nullptr};
                Batch rows = NullablePairBatch(build_left ? left_rows : right_rows);
                auto build = made.first->MakeLocal();
                made.first->Consume(rows, *build);
                made.first->Combine(std::move(build));
                made.first->Finalize(ctx);
                Batch probe = NullablePairBatch(build_left ? right_rows : left_rows);
                auto local = made.second->MakeLocal();
                std::vector<NullablePair> got = DrainNullable(*made.second, probe, local.get());
                const std::vector<NullablePair> after = DrainUnmatched(*made.second, local.get());
                got.insert(got.end(), after.begin(), after.end());
                EXPECT_EQ(Sorted(got), Sorted(want)) << where;
                const HashJoinInfo info = *InspectHashJoin(*made.second);
                const size_t probe_padded = (build_left ? right_padded : left_padded).size();
                const size_t build_padded = (build_left ? left_padded : right_padded).size();
                const bool pads_probe = build_left || full;
                const bool pads_build = !build_left || full;
                EXPECT_EQ(info.probe_rows_padded, pads_probe ? probe_padded : 0u) << where;
                EXPECT_EQ(info.build_rows_padded, pads_build ? build_padded : 0u) << where;
                EXPECT_EQ(info.unmatchable_rows, pads_build ? 1u : 0u) << where << ": the build side's NULL key waits aside";
            }
        }
    }

    // FULL with nothing built: every probe row goes out at once, and the build's
    // unmatched phase has nothing; with nothing probed, every build row goes out after.
    for (const bool build_left : {false, true}) {
        auto made = OuterIntJoin(true, true, false, build_left);
        QueryContext ctx{nullptr, nullptr};
        made.first->Combine(made.first->MakeLocal());
        made.first->Finalize(ctx);
        Batch probe = NullablePairBatch(left_rows);
        auto local = made.second->MakeLocal();
        std::vector<NullablePair> got = DrainNullable(*made.second, probe, local.get());
        EXPECT_EQ(made.second->UnmatchedTaskCount(), 0u);
        EXPECT_EQ(got.size(), left_rows.size()) << "build left " << build_left;
        for (const NullablePair& p : got) EXPECT_FALSE(build_left ? p.first.has_value() : p.second.has_value());
    }
}

TEST_F(ParallelHashJoinTest, RightAndFullPadEveryPreservedRow) {
    // NULL keys on both sides and the residual's FALSE and NULL, against an empty side and
    // a side whose every key is NULL, with each side built, on 1 and 18 threads, unspilled,
    // spilled, squeezed and with loads capped, against ExpectedOuterJoin.
    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_outer_pads_dir");
    std::filesystem::remove_all(dir);
    enum class Right { kKeys, kEmpty, kEveryKeyNull };
    for (const bool full : {false, true}) {
        for (const Right right : {Right::kKeys, Right::kEmpty, Right::kEveryKeyNull}) {
            for (const bool residual : {false, true}) {
                JoinCase c;
                c.label = std::string(full ? "FULL" : "RIGHT") + (right == Right::kEmpty ? ", empty right" : right == Right::kEveryKeyNull ? ", every right key NULL" : "") +
                          (residual ? ", residual" : "");
                c.nullable = true;
                c.left_outer = full;
                c.right_outer = true;
                c.residual = residual;
                const uint32_t right_rows = right == Right::kEmpty ? 0 : 3000;
                c.build = SideData{right_rows,
                                   [right](uint32_t i) {
                                       JoinRow r = NullKeyRow(i, 300, 0);
                                       if (right == Right::kEveryKeyNull) r.nulls |= 1u;
                                       return r;
                                   },
                                   true, kLeftThreads};
                c.probe = SideData{1500, [](uint32_t i) { return NullKeyRow(i * 7, 350, 0); }, false, kLeftThreads};
                OuterPadded padded;
                const std::vector<std::string> want = ExpectedOuterJoin(c, &padded);
                if (right == Right::kKeys) {
                    ASSERT_GT(padded.build, 0u) << c.label;
                    ASSERT_GT(want.size(), padded.build + padded.probe + 1000) << c.label;
                }
                if (full) ASSERT_GT(padded.probe, 0u) << c.label;
                for (const JoinCase& one : {c, Twin(c)}) {
                    OuterPadded side_padded;
                    (void)ExpectedOuterJoin(one, &side_padded);
                    for (const unsigned threads : {1u, kLeftThreads}) {
                        for (const JoinSpillConfig& cfg : full ? FullConfigs(threads) : RightConfigs(threads)) {
                            const JoinSpillResult got = RunSpillIn(dir, &pool, one.label, cfg, [&one] { return OneJoin(one); });
                            const std::string where = one.label + (one.build_left ? ", build left, " : ", build right, ") + ConfigName(cfg);
                            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                            const HashJoinInfo& info = got.Join();
                            EXPECT_EQ(info.build_left, one.build_left) << where;
                            EXPECT_EQ(info.probe_rows_padded, side_padded.probe) << where;
                            EXPECT_EQ(info.build_rows_padded, side_padded.build) << where;
                            const bool keys_built = MatchableRows(one.build, one.build_key_slot) > 0;
                            if (cfg.limit && keys_built) EXPECT_GT(info.spilled_partitions, 0u) << where;
                            if (cfg.limit && !keys_built && one.build.rows > 0) EXPECT_GT(got.files, 0u) << where << ": the unmatchable rows go to disk";
                            if (cfg.load_cap != 0 && keys_built && right == Right::kKeys) {
                                EXPECT_GT(info.splits, 0u) << where;
                                EXPECT_GT(info.chunked_pieces, 0u) << where;
                            }
                        }
                    }
                }
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, FullChunkedPieceKeepsBothSidesFlags) {
    // 3,000 left rows of key 7 (v = i), loaded at most 300 at a time when they build,
    // so the level-0 piece splits into one part, which loads in chunks; then the
    // 80 right rows of 2,000 bytes fill several probe blocks. Only right row 79
    // (v = 2,500) pairs left rows 500 to 2,499; right rows with v = 500 pair those
    // below 500. Left rows of NULL keys, NULL v and keys sharing 7's piece, and
    // right rows of NULL v, go out padded too. Each side builds in turn.
    std::vector<int64_t> neighbours;
    for (int64_t k = 8; neighbours.size() < 3; ++k) {
        if (KeyPartition(k) == KeyPartition(7) && KeyPartition(k, 1) == KeyPartition(7, 1)) neighbours.push_back(k);
    }
    JoinCase c;
    c.label = "FULL, chunked piece";
    c.nullable = true;
    c.left_outer = true;
    c.right_outer = true;
    c.build_left = true;
    c.residual = true;
    c.build = SideData{3000,
                       [neighbours](uint32_t i) {
                           JoinRow r = PlainRow(7, i);
                           if (i % 97 == 3) r.k = neighbours[i % 3];
                           if (i % 101 == 7) r.nulls |= 1u;
                           if (i % 89 == 11) r.nulls |= 1u << 2;
                           return r;
                       },
                       false, kLeftThreads};
    c.probe = SideData{80,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(7, i, 2000);
                           r.v = i == 79 ? 2500 : (i % 4 == 0 ? 500 : -1);
                           if (i % 4 == 1) r.nulls |= 1u << 2;
                           return r;
                       },
                       false, kLeftThreads};
    OuterPadded padded;
    const std::vector<std::string> want = ExpectedOuterJoin(c, &padded);
    ASSERT_GT(padded.build, 500u);
    ASSERT_GT(padded.probe, 30u);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_full_chunked_dir");
    std::filesystem::remove_all(dir);
    for (const JoinCase& one : {c, Twin(c)}) {
        OuterPadded side_padded;
        (void)ExpectedOuterJoin(one, &side_padded);
        for (const unsigned threads : {1u, kLeftThreads}) {
            std::vector<JoinSpillConfig> configs = FullConfigs(threads);
            for (JoinSpillConfig capped : {Everything(threads), Squeezed(threads, 0)}) {
                capped.load_cap = 300;
                configs.push_back(capped);
            }
            for (const JoinSpillConfig& cfg : configs) {
                const JoinSpillResult got = RunSpillIn(dir, &pool, one.label, cfg, [&one] { return OneJoin(one); });
                const std::string where = one.label + (one.build_left ? ", build left, " : ", build right, ") + ConfigName(cfg);
                EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                const HashJoinInfo& info = got.Join();
                EXPECT_EQ(info.probe_rows_padded, side_padded.probe) << where;
                EXPECT_EQ(info.build_rows_padded, side_padded.build) << where;
                if (cfg.load_cap != 300 || !one.build_left) continue;
                EXPECT_EQ(info.spilled_partitions, 1u) << where;
                EXPECT_EQ(info.splits, 1u) << where;
                EXPECT_EQ(info.chunked_pieces, 1u) << where;
                EXPECT_GE(info.loads, 3u) << where << ": a block or two per chunk";
                EXPECT_EQ(info.probe_rows_diverted, 80u) << where;
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, FullSplitKeepsPiecesOfEitherSide) {
    // 2,000 keys of level-0 partition 5. Left rows for the keys in level-1 parts
    // 0 and 1 mod 4, right rows for parts 0 and 2 mod 4. With loads capped at
    // 1,000 rows the partition splits once; parts with rows of one side alone
    // still run, padding every row, on either side built.
    const std::vector<int64_t> keys = KeysIn(5, 2000);
    std::vector<int64_t> left_keys;
    std::vector<int64_t> right_keys;
    uint64_t parts = 0;
    for (const int64_t k : keys) {
        const size_t part = KeyPartition(k, 1);
        if (part % 4 == 0 || part % 4 == 1) left_keys.push_back(k);
        if (part % 4 == 0 || part % 4 == 2) right_keys.push_back(k);
        if (part % 4 != 3) parts |= uint64_t{1} << part;
    }
    JoinCase c;
    c.label = "FULL, split";
    c.left_outer = true;
    c.right_outer = true;
    c.build_left = true;
    c.build = SideData{static_cast<uint32_t>(left_keys.size() * 3), [&left_keys](uint32_t i) { return PlainRow(left_keys[i % left_keys.size()], i); }, false,
                       kLeftThreads};
    c.probe = SideData{static_cast<uint32_t>(right_keys.size() * 2), [&right_keys](uint32_t i) { return PlainRow(right_keys[i % right_keys.size()], i); }, false,
                       kLeftThreads};
    OuterPadded padded;
    const std::vector<std::string> want = ExpectedOuterJoin(c, &padded);
    ASSERT_GT(padded.build, 500u);
    ASSERT_GT(padded.probe, 500u);
    ASSERT_GT(c.build.rows, 1000u);

    WorkerPool pool(kLeftThreads);
    const std::string dir = TempPath("_full_split_dir");
    std::filesystem::remove_all(dir);
    for (const JoinCase& one : {c, Twin(c)}) {
        OuterPadded side_padded;
        (void)ExpectedOuterJoin(one, &side_padded);
        for (const unsigned threads : {1u, kLeftThreads}) {
            for (JoinSpillConfig capped : {Everything(threads), Squeezed(threads, 0)}) {
                capped.load_cap = 1000;
                const std::string where = one.label + (one.build_left ? ", build left, " : ", build right, ") + ConfigName(capped);
                const JoinSpillResult got = RunSpillIn(dir, &pool, one.label, capped, [&one] { return OneJoin(one); });
                EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                const HashJoinInfo& info = got.Join();
                EXPECT_EQ(info.spilled_partitions, 1u) << where;
                EXPECT_EQ(info.splits, 1u) << where;
                EXPECT_EQ(info.chunked_pieces, 0u) << where;
                EXPECT_EQ(info.deepest_level, 1) << where;
                // One load per level-1 part with rows on either side.
                EXPECT_EQ(info.loads, static_cast<size_t>(__builtin_popcountll(parts))) << where;
                EXPECT_EQ(info.probe_rows_padded, side_padded.probe) << where;
                EXPECT_EQ(info.build_rows_padded, side_padded.build) << where;
            }
        }
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ParallelHashJoinTest, BuildSideSeamPicksTheChild) {
    // The test seam overrides the estimates for an inner join.
    const std::string sql = "SELECT l_k, l_v, r_t FROM l JOIN r ON l_k = r_k WHERE l_v < 3000";
    const QueryResult want = Reference(sql);
    ASSERT_GT(want.tuples.size(), 1000u);
    for (const bool estimate_left : {false, true}) {
        for (const int side : {0, 1}) {
            const BuildSideScope scope(side);
            const Compiled c = RunPlan(*PlanBuilding(sql, estimate_left));
            EXPECT_EQ(c.top.build_left, side == 1) << "estimate left " << estimate_left;
            EXPECT_EQ(Difference(c.result, want), "") << "side " << side;
        }
        EXPECT_EQ(RunPlan(*PlanBuilding(sql, estimate_left)).top.build_left, estimate_left) << "by estimate once the scope ends";
    }

    // A LEFT join builds by the seam or the estimates too.
    // Each pair of key k, then l's keys 51 to 60 padded:
    // probe rows when r builds, build rows when l does.
    const std::string left = "SELECT l_k, l_v, r_t FROM l LEFT JOIN r ON l_k = r_k";
    for (const bool estimate_left : {false, true}) {
        for (const int side : {-1, 0, 1}) {
            const BuildSideScope scope(side);
            const Compiled c = RunPlan(*PlanBuilding(left, estimate_left));
            const bool built_left = side < 0 ? estimate_left : side == 1;
            const std::string where = "side " + std::to_string(side) + ", estimate left " + std::to_string(estimate_left);
            EXPECT_EQ(c.top.build_left, built_left) << where;
            EXPECT_EQ(c.result.tuples.size(), 22110u) << where;
            EXPECT_EQ(c.top.probe_rows_padded, built_left ? 0u : 10u) << where;
            EXPECT_EQ(c.top.build_rows_padded, built_left ? 10u : 0u) << where;
        }
    }
}

}  // namespace
}  // namespace shilmandb::parallel
