#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/nested_loop_join.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "planner/plan_dump.hpp"
#include "planner/plan_node.hpp"

// Semi and anti joins: each left row once when some pair passes the whole
// condition, or when none does; the null-aware anti join of NOT IN. Hand-fed
// sides through the hash and nested-loop joins, either side built, unspilled,
// spilled, squeezed and with loads capped, on 1 and 18 threads, against
// answers worked out here; then plans built by hand through the compiler.
namespace shilmandb::parallel {
namespace {

constexpr unsigned kThreads = 18;  // every core here; workers past a side's morsels sit idle

const VType kInt{};
const VType kStr{Kind::STRING, 0, false, TypeId::VARCHAR};
const VType kDouble{Kind::DOUBLE, 0, false, TypeId::DECIMAL};
const VType kWide3{Kind::DECIMAL, 3, true, TypeId::DECIMAL};

// A column reference bound to plan column c, uncompiled.
std::unique_ptr<Expression> RefTo(uint32_t c, const std::string& name = "") {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = name.empty() ? "c" + std::to_string(c) : name;
    ref->bound_index = c;
    return ref;
}

// An integer literal.
std::unique_ptr<Expression> IntLiteral(int32_t v) {
    auto lit = std::make_unique<Literal>();
    lit->value = Value(v);
    return lit;
}

// left op right, uncompiled.
std::unique_ptr<Expression> Binary(BinaryOp::Op op, std::unique_ptr<Expression> left, std::unique_ptr<Expression> right) {
    auto bin = std::make_unique<BinaryOp>();
    bin->op = op;
    bin->left = std::move(left);
    bin->right = std::move(right);
    return bin;
}

// A column reference bound to plan column c, compiled over the layout.
std::unique_ptr<CompiledExpr> Col(uint32_t c, const InputLayout& in) {
    return CompiledExpr::Compile(*RefTo(c), in);
}

// A layout where column k sits in slot k, every slot nullable.
InputLayout LayoutOf(const std::vector<VType>& types) {
    InputLayout in;
    for (size_t k = 0; k < types.size(); ++k) in.slot_of_column.push_back(static_cast<int>(k));
    in.slot_types = types;
    in.slot_precision.assign(types.size(), 0);
    in.slot_nullable.assign(types.size(), 1);
    return in;
}

// A string the batch points at; the caller keeps it alive.
StringRef Ref(const std::string& s) {
    return StringRef{s.data(), static_cast<uint32_t>(s.size())};
}

//  Hand-fed sides

// One row of a hand-fed side: slots k, s, v, f, w.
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

// A pair's slots: the left side's, then the right side's.
std::vector<VType> PairTypes() {
    std::vector<VType> types = SideTypes();
    types.insert(types.end(), SideTypes().begin(), SideTypes().end());
    return types;
}

// One side's rows: how many, made how, whether s is dictionary-coded, in how many morsels.
struct SideData {
    uint32_t rows{0};
    JoinRowMaker make;
    bool dictionary{false};
    size_t morsels{kThreads};
};

// Hands out a side's rows in morsels, s plain or dictionary-coded, in batches
// of 2,048, 1,000, 7 and 333 rows in turn. A morsel's strings are wiped when its
// worker starts another or finishes, so a kept pointer instead of a copy reads '#'.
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

// A side's row as AppendCell writes it.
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

// Keeps every row as its cells' exact bytes, and checks each batch has the
// left side's slots alone.
class BytesSink : public Sink {
public:
    struct Local : LocalState {
        std::vector<std::string> rows;
        bool wide{false};  // a batch came with more slots than one side has
    };

    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        if (in.slots.size() != SideTypes().size()) l.wide = true;
        for (uint32_t i = 0; i < in.Active(); ++i) {
            std::string row;
            for (const Vector& v : in.slots) AppendCell(v, in.sel[i], row);
            l.rows.push_back(std::move(row));
        }
    }

    void Combine(std::unique_ptr<LocalState> local) override {
        auto& l = static_cast<Local&>(*local);
        wide = wide || l.wide;
        rows.insert(rows.end(), std::make_move_iterator(l.rows.begin()), std::make_move_iterator(l.rows.end()));
    }

    void Finalize(QueryContext&) override {}

    std::vector<std::string> rows;
    bool wide{false};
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

// True when a row's key slot is NULL.
bool KeyIsNull(const JoinRow& r, uint32_t slot) {
    return (r.nulls >> slot & 1) != 0;
}

// What a row's key slot joins on; nullopt when it matches nothing (NULL or NaN).
std::optional<std::string> KeyText(const JoinRow& r, uint32_t slot) {
    if (KeyIsNull(r, slot)) return std::nullopt;
    const auto bytes = [](const auto& x) { return std::string(reinterpret_cast<const char*>(&x), sizeof(x)); };
    switch (slot) {
        case 0: return "n" + bytes(static_cast<__int128>(r.k) * 1000);
        case 1: return "s" + r.s;
        case 3: return std::isnan(r.f) ? std::nullopt : std::optional<std::string>("f" + bytes(r.f == 0.0 ? 0.0 : r.f));
        default: return "n" + bytes(r.w);
    }
}

// The spill partition of a lone INTEGER key at one level.
size_t KeyPartition(int64_t k, int level = 0) {
    return SpillPartitionOf(detail::FoldKey(0, static_cast<uint64_t>(k)), level);
}

// A plain row: strings of `len` bytes that change with i, v = i, f and w from i.
JoinRow PlainRow(int64_t k, uint32_t i, size_t len = 12) {
    std::string s = "s" + std::to_string(i) + "-";
    s.resize(len, static_cast<char>('a' + i % 26));
    return JoinRow{k, s, static_cast<int64_t>(i), i * 0.25 - 7.5, static_cast<__int128>(i) * 1000003 - 4000000};
}

//  Runs

// How one run is set up.
struct JoinSpillConfig {
    unsigned threads{1};
    bool spill_everything{false};
    std::optional<size_t> limit;  // the budget's limit; none means no budget
    size_t held_build{0};         // bytes the test holds on every worker's floor while the build runs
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

// No shared room, and every floor held while the build runs, so it spills.
JoinSpillConfig Squeezed(unsigned threads) {
    JoinSpillConfig c = Unspilled(threads);
    c.limit = threads * kWorkerMinimumBytes;
    c.held_build = kWorkerMinimumBytes;
    return c;
}

// Each mode's runs: unspilled, spilling everything, squeezed, and both of those
// with loads capped at two rows, so pieces split and load in chunks.
std::vector<JoinSpillConfig> Configs(unsigned threads) {
    std::vector<JoinSpillConfig> configs = {Unspilled(threads), Everything(threads), Squeezed(threads)};
    for (JoinSpillConfig capped : {Everything(threads), Squeezed(threads)}) {
        capped.load_cap = 2;
        configs.push_back(capped);
    }
    return configs;
}

// How a run is named in messages.
std::string ConfigName(const JoinSpillConfig& cfg) {
    return std::to_string(cfg.threads) + " threads" + (cfg.spill_everything ? ", everything" : "") + (cfg.held_build > 0 ? ", squeezed" : "") +
           (cfg.load_cap != 0 ? ", capped" : "");
}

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

// The pipelines one run executes in order, and what owns their parts.
struct SpillPlan {
    std::vector<std::unique_ptr<Source>> sources;
    std::vector<std::unique_ptr<Operator>> operators;
    std::vector<std::unique_ptr<Sink>> sinks;
    std::vector<Pipeline> pipelines;
    const Operator* join{nullptr};  // the hash join's probe operator, inspected after the run
    BytesSink* out{nullptr};
};

// What a run gave and spilled.
struct JoinSpillResult {
    std::vector<std::string> rows;
    bool wide{false};
    HashJoinInfo info;
    uint64_t written{0};
    std::string error;
};

// True when the directory has no entries, or doesn't exist yet.
bool DirEmpty(const std::string& dir) {
    std::error_code ec;
    return !std::filesystem::exists(dir, ec) || std::filesystem::is_empty(dir, ec);
}

// Runs a plan's pipelines in order under the config, spilling into temp_dir, on pool
// past one thread. Afterwards no grant or temp file is left.
JoinSpillResult RunSpillIn(const std::string& temp_dir, WorkerPool* pool, const std::string& where, const JoinSpillConfig& cfg, const std::function<SpillPlan()>& make) {
    std::optional<MemoryBudget> budget;
    if (cfg.limit) budget.emplace(*cfg.limit, cfg.threads);
    MemoryBudget* b = budget ? &*budget : nullptr;
    std::vector<MemoryReservation> held;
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
            for (unsigned w = 0; w < cfg.threads && cfg.held_build > 0; ++w) {
                held.emplace_back(b, w);
                EXPECT_TRUE(held.back().Grow(cfg.held_build)) << where;
            }
            for (size_t i = 0; i < plan.pipelines.size(); ++i) {
                if (i == 1) held.clear();
                RunPipeline(plan.pipelines[i], ctx);
            }
        } catch (const std::exception& e) {
            result.error = e.what();
        }
        if (plan.join != nullptr) result.info = InspectHashJoin(*plan.join).value_or(HashJoinInfo{});
        result.rows = std::move(plan.out->rows);
        result.wide = plan.out->wide;
    }
    held.clear();
    EXPECT_EQ(result.error, "") << where;
    if (b != nullptr) EXPECT_EQ(b->HeldBytes(), 0u) << where;
    EXPECT_TRUE(DirEmpty(temp_dir)) << where;
    result.written = counters.bytes_written.load();
    return result;
}

// The build pipeline into the join's sink, then the probe pipeline through it into a bytes sink.
SpillPlan TwoPipelines(std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> made, const SideData& build, const SideData& probe, bool hash) {
    SpillPlan plan;
    plan.sources.push_back(std::make_unique<SideInput>(build));
    plan.sources.push_back(std::make_unique<SideInput>(probe));
    if (hash) plan.join = made.second.get();
    auto out = std::make_unique<BytesSink>();
    plan.out = out.get();
    plan.pipelines.push_back(Pipeline{plan.sources[0].get(), {}, made.first.get(), {}});
    plan.pipelines.push_back(Pipeline{plan.sources[1].get(), {made.second.get()}, out.get(), {0}});
    plan.sinks.push_back(std::move(made.first));
    plan.sinks.push_back(std::move(out));
    plan.operators.push_back(std::move(made.second));
    return plan;
}

//  Hash join cases

// A semi or anti join of the outer side (left, the rows kept) against the inner side
// (right, the subquery), on one key slot each. The residual keeps pairs whose
// outer v differs from the inner v, as Q21's suppkeys must.
struct SemiCase {
    SideData outer;
    SideData inner;
    uint32_t outer_key{0};
    uint32_t inner_key{0};
    JoinMode mode{JoinMode::SEMI};
    bool null_aware{false};
    bool residual{false};
    bool build_left{false};
    std::string label;
};

// The case's join spec: every slot of both sides kept, the left side's first.
JoinSpec SpecOf(const SemiCase& c) {
    const InputLayout side = LayoutOf(SideTypes());
    JoinSpec spec;
    spec.build_key = Col(c.build_left ? c.outer_key : c.inner_key, side);
    spec.probe_key = Col(c.build_left ? c.inner_key : c.outer_key, side);
    spec.build_payload = {0, 1, 2, 3, 4};
    spec.probe_slots = {0, 1, 2, 3, 4};
    spec.types = PairTypes();
    spec.build_left = c.build_left;
    spec.mode = c.mode;
    spec.null_aware = c.null_aware;
    if (c.residual) spec.residual = CompiledExpr::Compile(*Binary(BinaryOp::Op::NEQ, RefTo(2), RefTo(7)), LayoutOf(PairTypes()));
    return spec;
}

// The case's two pipelines.
SpillPlan CasePlan(const SemiCase& c) {
    return TwoPipelines(MakeHashJoin(SpecOf(c)), c.build_left ? c.outer : c.inner, c.build_left ? c.inner : c.outer, true);
}

// The case's name, its build side and the run's config.
std::string Where(const SemiCase& c, const JoinSpillConfig& cfg) {
    return c.label + (c.mode == JoinMode::SEMI ? ", SEMI" : c.null_aware ? ", null-aware ANTI" : ", ANTI") + (c.residual ? ", residual" : "") +
           (c.build_left ? ", build left, " : ", build right, ") + ConfigName(cfg);
}

// What the subquery side holds, for a null-aware anti join.
struct InnerCounts {
    uint64_t rows{0};
    uint64_t null_keys{0};
};

// The join written without the code under test, as BytesSink rows: each outer row
// once, when some inner row's key meets its key (and, with the residual, their v's are
// both set and differ) for SEMI, or when none does for ANTI. A null-aware ANTI keeps
// every row over an empty inner side, none over one holding a NULL key, and otherwise
// only rows whose own key isn't NULL.
std::vector<std::string> ExpectedFilter(const SemiCase& c, InnerCounts* counts = nullptr) {
    std::vector<JoinRow> inner;
    std::unordered_multimap<std::string, size_t> by_key;
    bool inner_null = false;
    for (uint32_t i = 0; i < c.inner.rows; ++i) {
        inner.push_back(c.inner.make(i));
        if (const auto key = KeyText(inner.back(), c.inner_key)) by_key.emplace(*key, inner.size() - 1);
        inner_null = inner_null || KeyIsNull(inner.back(), c.inner_key);
    }
    if (counts != nullptr) {
        counts->rows = inner.size();
        counts->null_keys = static_cast<uint64_t>(std::count_if(inner.begin(), inner.end(), [&c](const JoinRow& r) { return KeyIsNull(r, c.inner_key); }));
    }
    std::vector<std::string> rows;
    for (uint32_t i = 0; i < c.outer.rows; ++i) {
        const JoinRow a = c.outer.make(i);
        const auto key = KeyText(a, c.outer_key);
        bool passed = false;
        const auto range = key ? by_key.equal_range(*key) : std::make_pair(by_key.end(), by_key.end());
        for (auto it = range.first; it != range.second && !passed; ++it) {
            const JoinRow& b = inner[it->second];
            // A NULL v makes the residual NULL, which passes nothing.
            passed = !c.residual || (((a.nulls | b.nulls) >> 2 & 1) == 0 && a.v != b.v);
        }
        bool keep = c.mode == JoinMode::SEMI ? passed : !passed;
        if (c.mode == JoinMode::ANTI && c.null_aware && !inner.empty()) keep = keep && !inner_null && !KeyIsNull(a, c.outer_key);
        if (c.mode == JoinMode::ANTI && c.null_aware && inner.empty()) keep = true;
        if (!keep) continue;
        std::string row;
        AppendSide(a, row);
        rows.push_back(std::move(row));
    }
    return rows;
}

// Build rows whose key can match something.
size_t MatchableRows(const SideData& side, uint32_t key_slot) {
    size_t n = 0;
    for (uint32_t i = 0; i < side.rows; ++i) n += KeyText(side.make(i), key_slot) ? 1 : 0;
    return n;
}

// The same case building the other child.
SemiCase OtherSide(const SemiCase& c) {
    SemiCase t = c;
    t.build_left = !c.build_left;
    return t;
}

class ParallelSemiJoinTest : public ::testing::Test {
protected:
    std::string temp_dir_;
    std::unique_ptr<WorkerPool> pool_;

    void SetUp() override {
        temp_dir_ = TempPath("_spill_dir");
        std::filesystem::remove_all(temp_dir_);
        pool_ = std::make_unique<WorkerPool>(kThreads);
    }

    void TearDown() override {
        pool_.reset();
        std::filesystem::remove_all(temp_dir_);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() / ("shilmandb_parallel_semi_join_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // Runs the case on each build side, every config, 1 and 18 threads, against
    // ExpectedFilter. Squeezed and spilled runs assert they spilled; capped runs, when
    // asked, that pieces split and loaded in chunks. Returns how many rows it expects.
    size_t CheckEveryWay(const SemiCase& c, bool expect_chunks = false, const std::function<std::vector<JoinSpillConfig>(unsigned)>& configs = Configs) {
        InnerCounts counts;
        const std::vector<std::string> want = ExpectedFilter(c, &counts);
        for (const SemiCase& one : {c, OtherSide(c)}) {
            const SideData& build = one.build_left ? one.outer : one.inner;
            const size_t matchable = MatchableRows(build, one.build_left ? one.outer_key : one.inner_key);
            for (const unsigned threads : {1u, kThreads}) {
                for (const JoinSpillConfig& cfg : configs(threads)) {
                    const std::string where = Where(one, cfg);
                    const JoinSpillResult got = RunSpillIn(temp_dir_, pool_.get(), where, cfg, [&one] { return CasePlan(one); });
                    EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                    EXPECT_FALSE(got.wide) << where << ": only the left side's slots go out";
                    EXPECT_EQ(got.info.build_left, one.build_left) << where;
                    EXPECT_EQ(got.info.probe_rows_padded, 0u) << where;
                    EXPECT_EQ(got.info.build_rows_padded, 0u) << where;
                    if (one.null_aware) {
                        EXPECT_EQ(got.info.subquery_rows, counts.rows) << where;
                        EXPECT_EQ(got.info.subquery_null_keys, counts.null_keys) << where;
                    }
                    if (cfg.limit && matchable > 0) {
                        EXPECT_GT(got.written, 0u) << where << ": the build went to disk";
                        EXPECT_GT(got.info.spilled_partitions, 0u) << where;
                    }
                    if (expect_chunks && cfg.load_cap != 0 && matchable > 0) {
                        EXPECT_GT(got.info.chunked_pieces, 0u) << where;
                        if (one.mode == JoinMode::SEMI) EXPECT_GT(got.info.splits, 0u) << where;
                    }
                }
            }
        }
        return want.size();
    }
};

// An outer row: key i % keys, NULL on every 9th row from the 4th; v = i.
JoinRow OuterRow(uint32_t i, uint32_t keys) {
    JoinRow r = PlainRow(static_cast<int64_t>(i % keys), i);
    if (i % 9 == 4) r.nulls |= 1u;
    return r;
}

TEST_F(ParallelSemiJoinTest, SemiEmitsEachRowOnce) {
    // 3,000 outer rows over keys 0..299 with NULL keys among them. Inner key k has
    // no row (k % 4 == 0), one (1), two (2) or fifty (3), with NULL keys too, so
    // a semi join must hand out each matched outer row once however many inner
    // rows it meets. Every outer v is unique, so a row going out twice shows.
    std::vector<int64_t> inner_keys;
    for (int64_t k = 0; k < 300; ++k) {
        static constexpr int kCopies[] = {0, 1, 2, 50};
        for (int c = 0; c < kCopies[k % 4]; ++c) inner_keys.push_back(k);
    }
    SemiCase c;
    c.label = "duplicate inner keys";
    c.outer = SideData{3000, [](uint32_t i) { return OuterRow(i, 300); }, false};
    c.inner = SideData{static_cast<uint32_t>(inner_keys.size() + 40),
                       [inner_keys](uint32_t i) {
                           // The last 40 rows hold NULL keys.
                           JoinRow r = PlainRow(i < inner_keys.size() ? inner_keys[i] : 0, i);
                           if (i >= inner_keys.size()) r.nulls |= 1u;
                           return r;
                       },
                       true};
    for (const JoinMode mode : {JoinMode::SEMI, JoinMode::ANTI}) {
        c.mode = mode;
        const size_t rows = CheckEveryWay(c, true);
        // A quarter of the keys meet nothing, and the NULL keys never match.
        if (mode == JoinMode::SEMI) EXPECT_GT(rows, 2000u);
        if (mode == JoinMode::ANTI) EXPECT_GT(rows, 900u);
    }

    // On string keys, dictionary-coded on the inner side, the same.
    c.outer_key = 1;
    c.inner_key = 1;
    c.outer.make = [](uint32_t i) {
        JoinRow r = OuterRow(i, 300);
        r.s = "key " + std::to_string(i % 300);
        if (i % 9 == 4) r.nulls = 2u;
        return r;
    };
    c.inner.make = [inner_keys](uint32_t i) {
        JoinRow r = PlainRow(0, i);
        r.s = i < inner_keys.size() ? "key " + std::to_string(inner_keys[i]) : "";
        if (i >= inner_keys.size()) r.nulls |= 2u;
        return r;
    };
    for (const JoinMode mode : {JoinMode::SEMI, JoinMode::ANTI}) {
        c.mode = mode;
        c.label = "duplicate inner string keys";
        EXPECT_GT(CheckEveryWay(c), 900u);
    }
}

TEST_F(ParallelSemiJoinTest, AntiKeepsNullKeys) {
    // A plain anti join keeps outer rows whose key matches nothing: NULL keys and
    // NaN keys among them, whatever the inner side holds. Inner sides: keys with
    // NULLs, empty, and every key NULL. A semi join keeps none of those.
    enum class Inner { kKeys, kEmpty, kEveryKeyNull };
    for (const uint32_t key : {0u, 3u}) {
        for (const Inner inner : {Inner::kKeys, Inner::kEmpty, Inner::kEveryKeyNull}) {
            SemiCase c;
            c.label = std::string(key == 0 ? "int keys" : "double keys") + (inner == Inner::kEmpty ? ", empty inner" : inner == Inner::kEveryKeyNull ? ", every inner key NULL" : "");
            c.outer_key = key;
            c.inner_key = key;
            c.outer = SideData{2500,
                               [](uint32_t i) {
                                   JoinRow r = PlainRow(i % 200, i);
                                   r.f = (i % 200) * 0.5;
                                   if (i % 7 == 2) r.nulls |= 1u | 8u;
                                   if (i % 11 == 6) r.f = std::nan("");
                                   return r;
                               },
                               false};
            c.inner = SideData{inner == Inner::kEmpty ? 0u : 1500u,
                               [inner](uint32_t i) {
                                   JoinRow r = PlainRow((i * 3) % 300, i);
                                   r.f = ((i * 3) % 300) * 0.5;
                                   if (i % 5 == 0 || inner == Inner::kEveryKeyNull) r.nulls |= 1u | 8u;
                                   if (i % 13 == 1) r.f = std::nan("");
                                   return r;
                               },
                               true};
            c.mode = JoinMode::ANTI;
            const size_t kept = CheckEveryWay(c);
            // At least every NULL outer key goes out.
            EXPECT_GE(kept, 2500u / 7) << c.label;
            if (inner != Inner::kKeys) EXPECT_EQ(kept, 2500u) << c.label;
            c.mode = JoinMode::SEMI;
            const size_t matched = CheckEveryWay(c);
            if (inner != Inner::kKeys) EXPECT_EQ(matched, 0u) << c.label;
            if (inner == Inner::kKeys) EXPECT_EQ(matched + kept, 2500u) << c.label;
        }
    }
}

TEST_F(ParallelSemiJoinTest, ResidualDecidesTheMatch) {
    // Q21's shape: a pair counts only when the outer and inner v differ.
    // Outer key k's rows all have v = k % 5. Inner key k has: (k % 4 == 0) one row
    // with that same v, so its pairs exist but none passes; (1) three rows with it
    // and one with v + 1, so one passes; (2) no row; (3) a row with a NULL v,
    // whose pair is NULL. Outer rows with a NULL v pass no pair; NULL keys meet none.
    std::vector<std::pair<int64_t, int64_t>> inner_rows;  // key, v; v -1 is NULL
    for (int64_t k = 0; k < 400; ++k) {
        switch (k % 4) {
            case 0: inner_rows.emplace_back(k, k % 5); break;
            case 1:
                for (int c = 0; c < 3; ++c) inner_rows.emplace_back(k, k % 5);
                inner_rows.emplace_back(k, k % 5 + 1);
                break;
            case 2: break;
            default: inner_rows.emplace_back(k, -1); break;
        }
    }
    SemiCase c;
    c.label = "Q21's shape";
    c.residual = true;
    c.outer = SideData{4000,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(i % 400, i);
                           r.v = (i % 400) % 5;
                           if (i % 13 == 6) r.nulls |= 4u;
                           if (i % 17 == 3) r.nulls |= 1u;
                           return r;
                       },
                       false};
    c.inner = SideData{static_cast<uint32_t>(inner_rows.size()),
                       [inner_rows](uint32_t i) {
                           JoinRow r = PlainRow(inner_rows[i].first, i);
                           r.v = inner_rows[i].second;
                           if (r.v < 0) r.nulls |= 4u;
                           return r;
                       },
                       false};
    c.mode = JoinMode::SEMI;
    const size_t semi = CheckEveryWay(c);
    c.mode = JoinMode::ANTI;
    const size_t anti = CheckEveryWay(c);
    EXPECT_EQ(semi + anti, 4000u);
    // Only keys k % 4 == 1 with a set v pass: about a quarter, less the NULL v's and keys.
    EXPECT_GT(semi, 800u);
    EXPECT_LT(semi, 1000u);
}

TEST_F(ParallelSemiJoinTest, ChunkedPieceFlagsSpanProbeBlocks) {
    // One key, too big to load whole: 3,000 inner rows of key 7 with v = 5, but for one
    // with v = 6, and 4,000 outer rows of key 7 with 200-byte strings, so a spilled piece
    // loads in chunks of 300 rows and its probe rows fill many blocks. Outer rows with
    // v = 5 pass only against the one v = 6, in one chunk; with v = 6, every chunk; a
    // NULL v, none. Flags must land on the right rows across chunks and blocks.
    SemiCase c;
    c.label = "chunked piece";
    c.residual = true;
    c.inner = SideData{3000,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(7, i);
                           r.v = i == 2111 ? 6 : 5;
                           return r;
                       },
                       false};
    c.outer = SideData{4000,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(7, i, 200);
                           r.v = i % 3 == 0 ? 5 : 6;
                           if (i % 3 == 2) r.nulls |= 4u;
                           return r;
                       },
                       false};
    const auto capped = [](unsigned threads) {
        std::vector<JoinSpillConfig> configs;
        for (JoinSpillConfig cfg : {Everything(threads), Squeezed(threads)}) {
            cfg.load_cap = 300;
            configs.push_back(cfg);
        }
        return configs;
    };
    for (const JoinMode mode : {JoinMode::SEMI, JoinMode::ANTI}) {
        c.mode = mode;
        const size_t kept = CheckEveryWay(c, true, capped);
        EXPECT_EQ(kept, mode == JoinMode::SEMI ? 2667u : 1333u);
    }
}

TEST_F(ParallelSemiJoinTest, NullAwareAntiFollowsTheTable) {
    // x NOT IN (S), uncorrelated: S empty keeps every outer row, a NULL x included;
    // S holding a NULL keeps none; otherwise rows with a non-NULL x and no match.
    // The NULL in S sits first, in the middle or last, so it arrives in any morsel;
    // no row may go out before every row of S is seen. Outer sides with NULL keys and
    // with every key NULL; int keys, and double keys whose NaN matches nothing
    // (never NULL). Every row of the table on each build side, spilled and chunked.
    enum class Inner { kEmpty, kNullFirst, kNullMiddle, kNullLast, kNoNull };
    for (const uint32_t key : {0u, 3u}) {
        for (const bool every_outer_null : {false, true}) {
            for (const Inner inner : {Inner::kEmpty, Inner::kNullFirst, Inner::kNullMiddle, Inner::kNullLast, Inner::kNoNull}) {
                static const char* const kNames[] = {"empty S", "S's NULL first", "S's NULL in the middle", "S's NULL last", "S with no NULL"};
                SemiCase c;
                c.label = std::string(key == 0 ? "int keys, " : "double keys, ") + (every_outer_null ? "every outer key NULL, " : "") + kNames[static_cast<int>(inner)];
                c.mode = JoinMode::ANTI;
                c.null_aware = true;
                c.outer_key = key;
                c.inner_key = key;
                c.outer = SideData{3000,
                                   [every_outer_null](uint32_t i) {
                                       JoinRow r = PlainRow(i % 500, i);
                                       r.f = (i % 500) * 0.25;
                                       if (i % 8 == 3 || every_outer_null) r.nulls |= 1u | 8u;
                                       if (i % 19 == 7) r.f = std::nan("");
                                       return r;
                                   },
                                   false};
                const uint32_t rows = inner == Inner::kEmpty ? 0 : 2000;
                const uint32_t null_at = inner == Inner::kNullFirst ? 0 : inner == Inner::kNullMiddle ? 1000 : inner == Inner::kNullLast ? rows - 1 : rows;
                c.inner = SideData{rows,
                                   [null_at](uint32_t i) {
                                       // Every third key of 0..749, so outer keys meet a match or not.
                                       JoinRow r = PlainRow((i % 250) * 3, i);
                                       r.f = ((i % 250) * 3) * 0.25;
                                       if (i == null_at) r.nulls |= 1u | 8u;
                                       if (i % 23 == 9) r.f = std::nan("");
                                       return r;
                                   },
                                   true};
                // Chunks only where rows of both sides reach the spill phase.
                const size_t kept = CheckEveryWay(c, inner == Inner::kNoNull && !every_outer_null);
                const bool holds_null = inner != Inner::kEmpty && inner != Inner::kNoNull;
                if (inner == Inner::kEmpty) EXPECT_EQ(kept, 3000u) << c.label;
                if (holds_null || every_outer_null) {
                    if (inner != Inner::kEmpty) EXPECT_EQ(kept, 0u) << c.label;
                }
                if (inner == Inner::kNoNull && !every_outer_null) {
                    EXPECT_GT(kept, 1000u) << c.label;
                    EXPECT_LT(kept, 3000u - 3000u / 8) << c.label << ": NULL keys go";
                }
            }
        }
    }

    // A plain ANTI over the same rows keeps the NULL outer keys a null-aware one drops.
    SemiCase c;
    c.label = "plain beside null-aware";
    c.mode = JoinMode::ANTI;
    c.outer = SideData{1000, [](uint32_t i) { return OuterRow(i, 100); }, false};
    c.inner = SideData{300, [](uint32_t i) { return PlainRow((i % 50) * 2, i); }, false};
    const size_t plain = ExpectedFilter(c).size();
    c.null_aware = true;
    const size_t aware = CheckEveryWay(c);
    EXPECT_EQ(plain - aware, (1000u + 4) / 9) << "the rows with a NULL key";
}

//  Nested-loop join

// A nested-loop semi or anti join of the outer side against the inner side, its
// condition one comparison of two slots: outer slot `slot` op inner slot `slot`.
struct LoopCase {
    SideData outer;
    SideData inner;
    JoinMode mode{JoinMode::SEMI};
    bool null_aware{false};
    BinaryOp::Op op{BinaryOp::Op::LT};
    uint32_t slot{2};
    bool has_predicate{true};
    std::string label;
};

// The case's two pipelines; the inner side is materialized first.
SpillPlan LoopPlan(const LoopCase& c) {
    NestedLoopSpec spec;
    spec.left_slots = {0, 1, 2, 3, 4};
    spec.right_slots = {0, 1, 2, 3, 4};
    spec.types = PairTypes();
    spec.mode = c.mode;
    spec.null_aware = c.null_aware;
    if (c.has_predicate) spec.predicate = CompiledExpr::Compile(*Binary(c.op, RefTo(c.slot), RefTo(5 + c.slot)), LayoutOf(PairTypes()));
    return TwoPipelines(MakeNestedLoopJoin(std::move(spec)), c.inner, c.outer, false);
}

// A slot's value as a number, for the loop's comparison; nullopt when NULL.
std::optional<int64_t> SlotValue(const JoinRow& r, uint32_t slot) {
    if ((r.nulls >> slot & 1) != 0) return std::nullopt;
    return slot == 0 ? r.k : r.v;
}

// The loop join written out with three-valued logic: SEMI keeps an outer row some
// pair makes TRUE; ANTI one no pair does; a null-aware ANTI one every pair makes FALSE.
std::vector<std::string> ExpectedLoop(const LoopCase& c) {
    std::vector<JoinRow> inner;
    for (uint32_t i = 0; i < c.inner.rows; ++i) inner.push_back(c.inner.make(i));
    std::vector<std::string> rows;
    for (uint32_t i = 0; i < c.outer.rows; ++i) {
        const JoinRow a = c.outer.make(i);
        bool any_true = false;
        bool all_false = true;
        for (const JoinRow& b : inner) {
            if (!c.has_predicate) {
                any_true = true;
                all_false = false;
                continue;
            }
            const auto x = SlotValue(a, c.slot);
            const auto y = SlotValue(b, c.slot);
            if (!x || !y) {
                all_false = false;
                continue;
            }
            const bool t = c.op == BinaryOp::Op::LT ? *x < *y : *x == *y;
            any_true = any_true || t;
            all_false = all_false && !t;
        }
        const bool keep = c.mode == JoinMode::SEMI ? any_true : c.null_aware ? all_false : !any_true;
        if (!keep) continue;
        std::string row;
        AppendSide(a, row);
        rows.push_back(std::move(row));
    }
    return rows;
}

TEST_F(ParallelSemiJoinTest, NestedLoopSemiAndAnti) {
    // No keys, the condition alone: outer v < inner v, with NULL v's on both sides,
    // and outer k = inner k for the null-aware anti join's three-valued test.
    // An empty inner side gives no row to SEMI and every row to ANTI; with no
    // condition at all, a non-empty one gives every row to SEMI and none to ANTI.
    for (const uint32_t inner_rows : {0u, 1u, 40u, 700u}) {
        for (const bool has_predicate : {true, false}) {
            for (const bool equality : {false, true}) {
                if (!has_predicate && equality) continue;
                for (const JoinMode mode : {JoinMode::SEMI, JoinMode::ANTI}) {
                    for (const bool null_aware : {false, true}) {
                        if (null_aware && mode != JoinMode::ANTI) continue;
                        LoopCase c;
                        c.mode = mode;
                        c.null_aware = null_aware;
                        c.has_predicate = has_predicate;
                        c.op = equality ? BinaryOp::Op::EQ : BinaryOp::Op::LT;
                        c.slot = equality ? 0 : 2;
                        c.outer = SideData{2500,
                                           [](uint32_t i) {
                                               JoinRow r = PlainRow(i % 60, (i * 37) % 2500);
                                               if (i % 9 == 2) r.nulls |= 4u;
                                               if (i % 10 == 7) r.nulls |= 1u;
                                               return r;
                                           },
                                           false};
                        c.inner = SideData{inner_rows,
                                           [](uint32_t i) {
                                               JoinRow r = PlainRow((i * 2) % 50, 1200 + i);
                                               if (i % 11 == 5) r.nulls |= 4u;
                                               if (i == 30) r.nulls |= 1u;
                                               return r;
                                           },
                                           false};
                        c.label = std::to_string(inner_rows) + " inner rows" + (has_predicate ? (equality ? ", k = k" : ", v < v") : ", no condition") +
                                  (mode == JoinMode::SEMI ? ", SEMI" : null_aware ? ", null-aware ANTI" : ", ANTI");
                        const std::vector<std::string> want = ExpectedLoop(c);
                        if (inner_rows == 0) EXPECT_EQ(want.size(), mode == JoinMode::SEMI ? 0u : 2500u) << c.label;
                        if (inner_rows > 0 && !has_predicate) EXPECT_EQ(want.size(), mode == JoinMode::SEMI ? 2500u : 0u) << c.label;
                        for (const unsigned threads : {1u, kThreads}) {
                            const JoinSpillConfig cfg = Unspilled(threads);
                            const std::string where = c.label + ", " + ConfigName(cfg);
                            const JoinSpillResult got = RunSpillIn(temp_dir_, pool_.get(), where, cfg, [&c] { return LoopPlan(c); });
                            EXPECT_EQ(BytesDifference(got.rows, want), "") << where;
                            EXPECT_FALSE(got.wide) << where << ": only the left side's slots go out";
                        }
                    }
                }
            }
        }
    }
}

//  Plans through the compiler

// o: o_k (NULL every 97th row from the 5th) = (i * 7) % 900, o_v = i % 100, o_s = "o<i>";
// two row groups. s: s_k = (j % 450) * 2, NULL at j = 777, s_v = j % 100, s_j = j.
constexpr uint32_t kOuterRows = 70000;
constexpr uint32_t kInnerRows = 3000;
constexpr uint32_t kInnerNullAt = 777;

std::optional<int64_t> OuterKey(uint32_t i) {
    if (i % 97 == 5) return std::nullopt;
    return static_cast<int64_t>((uint64_t{i} * 7) % 900);
}

std::optional<int64_t> InnerKey(uint32_t j) {
    if (j == kInnerNullAt) return std::nullopt;
    return static_cast<int64_t>((j % 450) * 2);
}

class ParallelSemiJoinPlanTest : public ParallelSemiJoinTest {
protected:
    static std::unique_ptr<Database> db_;
    static std::string db_file_;

    static void SetUpTestSuite() {
        db_file_ = TempPath("_plans.db");
        std::filesystem::remove(db_file_);
        db_ = std::make_unique<Database>(db_file_, 4096);
        std::string o;
        for (uint32_t i = 0; i < kOuterRows; ++i) {
            const auto k = OuterKey(i);
            o += (k ? std::to_string(*k) : "\\N") + "|" + std::to_string(i % 100) + "|o" + std::to_string(i) + "|\n";
        }
        Load("o", Schema({Column("o_k", ColumnType::Integer(), true), Column("o_v", ColumnType::Integer()), Column("o_s", ColumnType::Varchar(16))}), o);
        std::string s;
        for (uint32_t j = 0; j < kInnerRows; ++j) {
            const auto k = InnerKey(j);
            s += (k ? std::to_string(*k) : "\\N") + "|" + std::to_string(j % 100) + "|" + std::to_string(j) + "|\n";
        }
        Load("s", Schema({Column("s_k", ColumnType::Integer(), true), Column("s_v", ColumnType::Integer()), Column("s_j", ColumnType::Integer())}), s);
    }

    static void TearDownTestSuite() {
        db_.reset();
        std::filesystem::remove(db_file_);
    }

    // Loads text into a columnar table, "\N" read as NULL.
    static void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = TempPath("_" + name + ".tbl");
        std::ofstream(path, std::ios::binary) << text;
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    // A scan of a whole table.
    static std::unique_ptr<PlanNode> Scan(const std::string& table) {
        return std::make_unique<SeqScanPlanNode>(db_->GetCatalog()->GetTable(table)->schema, table);
    }

    // The child's rows that pass a predicate over its columns.
    static std::unique_ptr<PlanNode> Filtered(std::unique_ptr<PlanNode> child, std::unique_ptr<Expression> predicate) {
        auto filter = std::make_unique<FilterPlanNode>(child->output_schema, std::move(predicate));
        filter->children.push_back(std::move(child));
        return filter;
    }

    // A semi or anti join's node over o and s: its columns are o's, its condition reads
    // o's columns as 0..2 and s's as 3..5.
    static std::unique_ptr<PlanNode> Join(bool hash, JoinType type, bool null_aware, std::unique_ptr<PlanNode> inner, std::unique_ptr<Expression> condition) {
        std::unique_ptr<PlanNode> outer = Scan("o");
        Schema schema = outer->output_schema;
        std::unique_ptr<PlanNode> node;
        if (hash) {
            auto join = std::make_unique<HashJoinPlanNode>(std::move(schema), std::move(condition));
            join->join_type = type;
            join->null_aware = null_aware;
            node = std::move(join);
        } else {
            auto join = std::make_unique<NestedLoopJoinPlanNode>(std::move(schema), std::move(condition));
            join->join_type = type;
            join->null_aware = null_aware;
            node = std::move(join);
        }
        node->children.push_back(std::move(outer));
        node->children.push_back(std::move(inner));
        return node;
    }

    // o_k = s_k.
    static std::unique_ptr<Expression> KeysMeet() { return Binary(BinaryOp::Op::EQ, RefTo(0, "o_k"), RefTo(3, "s_k")); }

    // How a plan run is squeezed.
    enum class Squeeze { kNone, kEverything, kFloors, kEverythingCapped };

    // What a run gave.
    struct PlanRun {
        std::vector<std::string> rows;
        std::optional<HashJoinInfo> info;
        uint64_t written{0};
    };

    // Compiles and runs a plan at these threads, spilling into the fixture's directory.
    PlanRun RunPlan(const PlanNode& root, unsigned threads, Squeeze squeeze) {
        const KeptCapScope kept(squeeze == Squeeze::kFloors ? 0 : kKeptFloorBytes);
        const LoadCapScope cap(squeeze == Squeeze::kEverythingCapped ? 2 : 0);
        const size_t limit = squeeze == Squeeze::kNone ? size_t{4} << 30 : threads * kWorkerMinimumBytes;
        MemoryBudget budget(limit, threads);
        SpillCounters counters;
        PlanRun run;
        {
            QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), threads, threads > 1 ? pool_.get() : nullptr};
            ctx.budget = &budget;
            ctx.spill = &counters;
            ctx.temp_dir = &temp_dir_;
            ctx.spill_everything = squeeze == Squeeze::kEverything || squeeze == Squeeze::kEverythingCapped;
            PhysicalPlan physical = CompilePlan(root, ctx);
            const std::vector<Tuple> tuples = RunPhysicalPlan(physical, ctx);
            for (const Tuple& t : tuples) {
                std::string row;
                for (uint32_t c = 0; c < root.output_schema.GetColumnCount(); ++c) {
                    row += (t.IsNull(c) ? std::string("NULL") : t.GetValue(root.output_schema, c).ToString()) + "|";
                }
                run.rows.push_back(std::move(row));
            }
            for (const auto& op : physical.operators) {
                if (const auto info = InspectHashJoin(*op)) run.info = info;
            }
        }
        run.written = counters.bytes_written.load();
        std::filesystem::remove_all(temp_dir_);
        return run;
    }

    // The o rows `keep` picks, as RunPlan writes them.
    static std::vector<std::string> OuterRows(const std::function<bool(uint32_t)>& keep) {
        std::vector<std::string> rows;
        for (uint32_t i = 0; i < kOuterRows; ++i) {
            if (!keep(i)) continue;
            const auto k = OuterKey(i);
            rows.push_back((k ? std::to_string(*k) : std::string("NULL")) + "|" + std::to_string(i % 100) + "|o" + std::to_string(i) + "|");
        }
        return rows;
    }

    // Runs a hash plan on each build side and a loop plan once, at 1 and 18 threads,
    // unspilled, spilled, squeezed and capped, against want. Squeezed hash runs that
    // build rows assert they spilled.
    void CheckPlan(const std::function<std::unique_ptr<PlanNode>()>& make, bool hash, const std::vector<std::string>& want, const std::string& label) {
        const std::unique_ptr<PlanNode> plan = make();
        for (const int side : hash ? std::vector<int>{0, 1} : std::vector<int>{-1}) {
            const BuildSideScope scope(side);
            for (const unsigned threads : {1u, kThreads}) {
                for (const Squeeze squeeze : {Squeeze::kNone, Squeeze::kEverything, Squeeze::kFloors, Squeeze::kEverythingCapped}) {
                    if (!hash && squeeze != Squeeze::kNone) continue;
                    const std::string where = label + ", side " + std::to_string(side) + ", " + std::to_string(threads) + " threads, squeeze " + std::to_string(static_cast<int>(squeeze));
                    const PlanRun run = RunPlan(*plan, threads, squeeze);
                    EXPECT_EQ(BytesDifference(run.rows, want), "") << where;
                    if (!hash) continue;
                    ASSERT_TRUE(run.info.has_value()) << where;
                    EXPECT_EQ(run.info->build_left, side == 1) << where;
                    if (squeeze != Squeeze::kNone && run.info->build_rows > 0) EXPECT_GT(run.written, 0u) << where << ": the build went to disk";
                }
            }
        }
    }
};

std::unique_ptr<Database> ParallelSemiJoinPlanTest::db_;
std::string ParallelSemiJoinPlanTest::db_file_;

TEST_F(ParallelSemiJoinPlanTest, HashSemiAndAntiPlans) {
    // o SEMI s on o_k = s_k keeps the rows of even keys; ANTI the odd ones and the NULLs.
    const auto even = [](uint32_t i) { return OuterKey(i) && *OuterKey(i) % 2 == 0; };
    CheckPlan([] { return Join(true, JoinType::SEMI, false, Scan("s"), KeysMeet()); }, true, OuterRows(even), "SEMI");
    CheckPlan([] { return Join(true, JoinType::ANTI, false, Scan("s"), KeysMeet()); }, true, OuterRows([&even](uint32_t i) { return !even(i); }), "ANTI");

    // With a residual over both sides, a pair passes when o_v < s_v.
    std::unordered_map<int64_t, int64_t> most_v;  // per s key, its largest s_v
    for (uint32_t j = 0; j < kInnerRows; ++j) {
        if (const auto k = InnerKey(j)) most_v[*k] = std::max<int64_t>(most_v[*k], j % 100);
    }
    const auto passes = [&most_v](uint32_t i) {
        const auto k = OuterKey(i);
        if (!k) return false;
        const auto found = most_v.find(*k);
        return found != most_v.end() && static_cast<int64_t>(i % 100) < found->second;
    };
    const auto residual = [] { return Binary(BinaryOp::Op::AND, KeysMeet(), Binary(BinaryOp::Op::LT, RefTo(1, "o_v"), RefTo(4, "s_v"))); };
    const std::vector<std::string> semi = OuterRows(passes);
    const std::vector<std::string> anti = OuterRows([&passes](uint32_t i) { return !passes(i); });
    ASSERT_GT(semi.size(), 10000u);
    ASSERT_GT(anti.size(), 10000u);
    CheckPlan([&residual] { return Join(true, JoinType::SEMI, false, Scan("s"), residual()); }, true, semi, "SEMI, residual");
    CheckPlan([&residual] { return Join(true, JoinType::ANTI, false, Scan("s"), residual()); }, true, anti, "ANTI, residual");
}

TEST_F(ParallelSemiJoinPlanTest, NullAwareAntiPlans) {
    // o_k NOT IN (s_k ...): s holds a NULL key, so nothing; without it (s_j <> 777)
    // the odd keys; with no s row (s_j < 0) every o row, NULL keys included.
    const auto without = [](int32_t j) { return Binary(BinaryOp::Op::NEQ, RefTo(2, "s_j"), IntLiteral(j)); };
    CheckPlan([] { return Join(true, JoinType::ANTI, true, Scan("s"), KeysMeet()); }, true, {}, "null-aware ANTI, S holds a NULL");
    CheckPlan([&without] { return Join(true, JoinType::ANTI, true, Filtered(Scan("s"), without(static_cast<int32_t>(kInnerNullAt))), KeysMeet()); }, true,
              OuterRows([](uint32_t i) { return OuterKey(i) && *OuterKey(i) % 2 == 1; }), "null-aware ANTI, S with no NULL");
    CheckPlan([] { return Join(true, JoinType::ANTI, true, Filtered(Scan("s"), Binary(BinaryOp::Op::LT, RefTo(2, "s_j"), IntLiteral(0))), KeysMeet()); }, true,
              OuterRows([](uint32_t) { return true; }), "null-aware ANTI, empty S");
}

TEST_F(ParallelSemiJoinPlanTest, NestedLoopPlans) {
    // s cut to j < 40, plus j = 777 (its NULL key) where asked. SEMI on o_v < s_v keeps
    // o_v below the largest s_v (39); ANTI the rest. A null-aware ANTI on o_k = s_k keeps
    // the rows whose key meets no s key, and none once the NULL comes along. No s row:
    // SEMI nothing, ANTI everything.
    const auto inner = [](bool with_null) {
        std::unique_ptr<Expression> cut = Binary(BinaryOp::Op::LT, RefTo(2, "s_j"), IntLiteral(40));
        if (with_null) cut = Binary(BinaryOp::Op::OR, std::move(cut), Binary(BinaryOp::Op::EQ, RefTo(2, "s_j"), IntLiteral(static_cast<int32_t>(kInnerNullAt))));
        return Filtered(Scan("s"), std::move(cut));
    };
    const auto less = [] { return Binary(BinaryOp::Op::LT, RefTo(1, "o_v"), RefTo(4, "s_v")); };
    CheckPlan([&] { return Join(false, JoinType::SEMI, false, inner(false), less()); }, false, OuterRows([](uint32_t i) { return i % 100 < 39; }), "loop SEMI");
    CheckPlan([&] { return Join(false, JoinType::ANTI, false, inner(false), less()); }, false, OuterRows([](uint32_t i) { return i % 100 >= 39; }), "loop ANTI");
    const auto met = [](uint32_t i) {
        const auto k = OuterKey(i);
        return k && *k % 2 == 0 && *k < 80;
    };
    CheckPlan([&] { return Join(false, JoinType::ANTI, true, inner(false), KeysMeet()); }, false, OuterRows([&met](uint32_t i) { return OuterKey(i) && !met(i); }),
              "loop null-aware ANTI, S with no NULL");
    CheckPlan([&] { return Join(false, JoinType::ANTI, true, inner(true), KeysMeet()); }, false, {}, "loop null-aware ANTI, S holds a NULL");
    const auto none = [] { return Filtered(Scan("s"), Binary(BinaryOp::Op::LT, RefTo(2, "s_j"), IntLiteral(0))); };
    CheckPlan([&] { return Join(false, JoinType::SEMI, false, none(), less()); }, false, {}, "loop SEMI, empty S");
    CheckPlan([&] { return Join(false, JoinType::ANTI, false, none(), less()); }, false, OuterRows([](uint32_t) { return true; }), "loop ANTI, empty S");
}

TEST_F(ParallelSemiJoinPlanTest, MarkAndSingleAreRefusedAndDumpsNameTheMode) {
    // MARK and SINGLE have no executor yet: XX000 before anything runs.
    for (const bool hash : {true, false}) {
        for (const JoinType type : {JoinType::MARK, JoinType::SINGLE}) {
            const std::unique_ptr<PlanNode> plan = Join(hash, type, false, Scan("s"), KeysMeet());
            QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
            try {
                (void)CompilePlan(*plan, ctx);
                ADD_FAILURE() << JoinTypeName(type) << " compiled";
            } catch (const DatabaseException& e) {
                EXPECT_EQ(e.State(), sqlstate::kInternalError);
                EXPECT_EQ(std::string(e.what()), std::string("the parallel executor can't run a ") + JoinTypeName(type) + " join yet");
            }
        }
    }
    EXPECT_STREQ(JoinTypeName(JoinType::SEMI), "SEMI");
    EXPECT_STREQ(JoinTypeName(JoinType::ANTI), "ANTI");
    EXPECT_STREQ(JoinTypeName(JoinType::MARK), "MARK");
    EXPECT_STREQ(JoinTypeName(JoinType::SINGLE), "SINGLE");

    // The dump names the mode, and null_aware only when set.
    const std::string anti = test::DumpPlan(*Join(true, JoinType::ANTI, true, Scan("s"), KeysMeet()));
    EXPECT_NE(anti.find("HashJoin ANTI null_aware\n"), std::string::npos) << anti;
    const std::string semi = test::DumpPlan(*Join(false, JoinType::SEMI, false, Scan("s"), KeysMeet()));
    EXPECT_NE(semi.find("NestedLoopJoin SEMI\n"), std::string::npos) << semi;
}

TEST_F(ParallelSemiJoinPlanTest, NullAwareAntiTakesNoResidual) {
    // A null-aware anti join is keyed on its comparison alone: a residual is XX000,
    // whether the spec is made by hand or compiled from a plan.
    const auto expect_refused = [](const std::function<void()>& run, const std::string& where) {
        try {
            run();
            ADD_FAILURE() << where << ": not refused";
        } catch (const DatabaseException& e) {
            EXPECT_EQ(e.State(), sqlstate::kInternalError) << where;
            EXPECT_EQ(std::string(e.what()), "a null-aware anti join can't take a residual") << where;
        }
    };
    for (const bool build_left : {false, true}) {
        SemiCase c;
        c.mode = JoinMode::ANTI;
        c.null_aware = true;
        c.residual = true;
        c.build_left = build_left;
        expect_refused([&c] { (void)MakeHashJoin(SpecOf(c)); }, build_left ? "by hand, build left" : "by hand, build right");
    }
    const std::unique_ptr<PlanNode> plan =
        Join(true, JoinType::ANTI, true, Scan("s"), Binary(BinaryOp::Op::AND, KeysMeet(), Binary(BinaryOp::Op::LT, RefTo(1, "o_v"), RefTo(4, "s_v"))));
    QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
    expect_refused([&] { (void)CompilePlan(*plan, ctx); }, "compiled");

    // The same join without its residual, or not null-aware, still compiles.
    (void)CompilePlan(*Join(true, JoinType::ANTI, true, Scan("s"), KeysMeet()), ctx);
    (void)CompilePlan(*Join(true, JoinType::ANTI, false, Scan("s"), Binary(BinaryOp::Op::AND, KeysMeet(), Binary(BinaryOp::Op::LT, RefTo(1, "o_v"), RefTo(4, "s_v")))), ctx);
}

}  // namespace
}  // namespace shilmandb::parallel
