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

// Mark and single joins and NULL-safe keys. A mark join hands up each left row
// once with a 1 / 0 / NULL mark, as IN and EXISTS give values; a single join is a
// LEFT join that raises 21000 when a left row finds a second match, as a scalar
// subquery does. NULL-safe keys meet NULL with NULL and NaN with NaN. Hand-fed
// sides through the hash and nested-loop joins, unspilled, spilled, squeezed and
// with loads capped, on 1 and 18 threads, against answers worked out here; then
// plans built by hand through the compiler.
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

// Keeps every row as its cells' exact bytes, and notes a batch whose width isn't `slots`.
class BytesSink : public Sink {
public:
    struct Local : LocalState {
        std::vector<std::string> rows;
        bool wrong_width{false};
    };

    explicit BytesSink(size_t slots) : slots_(slots) {}

    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        if (in.slots.size() != slots_) l.wrong_width = true;
        for (uint32_t i = 0; i < in.Active(); ++i) {
            std::string row;
            for (const Vector& v : in.slots) AppendCell(v, in.sel[i], row);
            l.rows.push_back(std::move(row));
        }
    }

    void Combine(std::unique_ptr<LocalState> local) override {
        auto& l = static_cast<Local&>(*local);
        wrong_width = wrong_width || l.wrong_width;
        rows.insert(rows.end(), std::make_move_iterator(l.rows.begin()), std::make_move_iterator(l.rows.end()));
    }

    void Finalize(QueryContext&) override {}

    std::vector<std::string> rows;
    bool wrong_width{false};

private:
    size_t slots_;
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

// What a run gave and spilled, or the error it raised.
struct JoinSpillResult {
    std::vector<std::string> rows;
    bool wrong_width{false};
    HashJoinInfo info;
    uint64_t written{0};
    std::string error;
    std::string state;  // the error's SQLSTATE
};

// True when the directory has no entries, or doesn't exist yet.
bool DirEmpty(const std::string& dir) {
    std::error_code ec;
    return !std::filesystem::exists(dir, ec) || std::filesystem::is_empty(dir, ec);
}

// Runs a plan's pipelines in order under the config, spilling into temp_dir, on pool
// past one thread, keeping any error. Afterwards no grant or temp file is left.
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
        } catch (const DatabaseException& e) {
            result.error = e.what();
            result.state = std::string(e.State().Code());
        } catch (const std::exception& e) {
            result.error = e.what();
        }
        if (plan.join != nullptr) result.info = InspectHashJoin(*plan.join).value_or(HashJoinInfo{});
        result.rows = std::move(plan.out->rows);
        result.wrong_width = plan.out->wrong_width;
    }
    held.clear();
    if (b != nullptr) EXPECT_EQ(b->HeldBytes(), 0u) << where;
    EXPECT_TRUE(DirEmpty(temp_dir)) << where;
    result.written = counters.bytes_written.load();
    return result;
}

// The build pipeline into the join's sink, then the probe pipeline through it into a
// bytes sink expecting `slots` slots.
SpillPlan TwoPipelines(std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> made, const SideData& build, const SideData& probe, bool hash, size_t slots) {
    SpillPlan plan;
    plan.sources.push_back(std::make_unique<SideInput>(build));
    plan.sources.push_back(std::make_unique<SideInput>(probe));
    if (hash) plan.join = made.second.get();
    auto out = std::make_unique<BytesSink>(slots);
    plan.out = out.get();
    plan.pipelines.push_back(Pipeline{plan.sources[0].get(), {}, made.first.get(), {}});
    plan.pipelines.push_back(Pipeline{plan.sources[1].get(), {made.second.get()}, out.get(), {0}});
    plan.sinks.push_back(std::move(made.first));
    plan.sinks.push_back(std::move(out));
    plan.operators.push_back(std::move(made.second));
    return plan;
}

// operand IS NULL, uncompiled.
std::unique_ptr<Expression> IsNull(std::unique_ptr<Expression> operand) {
    auto test = std::make_unique<NullTest>();
    test->operand = std::move(operand);
    return test;
}

// The error a single join raises on a second match.
constexpr char kSecondRow[] = "more than one row returned by a subquery used as an expression";

// A pair's first right slot.
constexpr uint32_t kRight = 5;

//  Cases

// A join of the outer side (left, every row kept) against the inner side (right, the
// subquery). A hash join meets the `key` slots; `check` compares outer and inner
// `check_slot`, as the hash join's residual or the loop's whole predicate. A mark
// join's NULL predicate is outer v IS NULL OR inner v IS NULL.
struct JoinCase {
    SideData outer;
    SideData inner;
    bool hash{true};
    uint32_t key{0};
    std::optional<BinaryOp::Op> check;
    uint32_t check_slot{2};
    JoinMode mode{JoinMode::MARK};
    bool left_outer{false};  // pairs only: LEFT
    bool null_aware{false};
    bool null_v{false};      // the mark's NULL predicate
    bool null_safe{false};
    bool build_left{false};  // pairs only
    std::string label;
};

// What goes out: the left's slots and a mark, or a pair's.
size_t OutSlots(const JoinCase& c) {
    return c.mode == JoinMode::MARK ? SideTypes().size() + 1 : PairTypes().size();
}

// The case's check over a pair's layout: outer slot op inner slot.
std::unique_ptr<CompiledExpr> CheckOf(const JoinCase& c) {
    if (!c.check) return nullptr;
    return CompiledExpr::Compile(*Binary(*c.check, RefTo(c.check_slot), RefTo(kRight + c.check_slot)), LayoutOf(PairTypes()));
}

// outer v IS NULL OR inner v IS NULL, over a pair's layout.
std::unique_ptr<CompiledExpr> NullVOf(const JoinCase& c) {
    if (!c.null_v) return nullptr;
    return CompiledExpr::Compile(*Binary(BinaryOp::Op::OR, IsNull(RefTo(2)), IsNull(RefTo(kRight + 2))), LayoutOf(PairTypes()));
}

// The case's hash join spec: every slot of both sides kept, the left side's first.
JoinSpec SpecOf(const JoinCase& c) {
    const InputLayout side = LayoutOf(SideTypes());
    JoinSpec spec;
    spec.build_key = Col(c.key, side);
    spec.probe_key = Col(c.key, side);
    spec.build_payload = {0, 1, 2, 3, 4};
    spec.probe_slots = {0, 1, 2, 3, 4};
    spec.types = PairTypes();
    spec.residual = CheckOf(c);
    spec.build_left = c.build_left;
    spec.left_outer = c.left_outer || c.mode == JoinMode::SINGLE;
    spec.mode = c.mode;
    spec.null_aware = c.null_aware;
    spec.mark_null = NullVOf(c);
    spec.null_safe = c.null_safe;
    return spec;
}

// The case's nested-loop spec, the inner side materialized first.
NestedLoopSpec LoopSpecOf(const JoinCase& c) {
    NestedLoopSpec spec;
    spec.left_slots = {0, 1, 2, 3, 4};
    spec.right_slots = {0, 1, 2, 3, 4};
    spec.types = PairTypes();
    spec.predicate = CheckOf(c);
    spec.left_outer = c.left_outer || c.mode == JoinMode::SINGLE;
    spec.mode = c.mode;
    spec.null_aware = c.null_aware;
    spec.mark_null = NullVOf(c);
    return spec;
}

// The case's two pipelines.
SpillPlan CasePlan(const JoinCase& c) {
    if (!c.hash) return TwoPipelines(MakeNestedLoopJoin(LoopSpecOf(c)), c.inner, c.outer, false, OutSlots(c));
    return TwoPipelines(MakeHashJoin(SpecOf(c)), c.build_left ? c.outer : c.inner, c.build_left ? c.inner : c.outer, true, OutSlots(c));
}

// The case's name, its build side and the run's config.
std::string Where(const JoinCase& c, const JoinSpillConfig& cfg) {
    static const char* const kModes[] = {"pairs", "SEMI", "ANTI", "MARK", "SINGLE"};
    return c.label + ", " + (c.hash ? "hash " : "loop ") + kModes[static_cast<int>(c.mode)] + (c.left_outer ? " LEFT" : "") + (c.null_aware ? ", null-aware" : "") +
           (c.null_safe ? ", NULL-safe" : "") + (c.build_left ? ", build left, " : ", build right, ") + ConfigName(cfg);
}

// A slot's key under NULL-safe keys: NULL meets NULL and NaN meets NaN.
std::optional<std::string> SafeKeyText(const JoinRow& r, uint32_t slot) {
    if (KeyIsNull(r, slot)) return std::string("null");
    if (slot == 3 && std::isnan(r.f)) return std::string("nan");
    return KeyText(r, slot);
}

// An integer slot's value (k or v); nullopt when NULL.
std::optional<int64_t> SlotValue(const JoinRow& r, uint32_t slot) {
    if (KeyIsNull(r, slot)) return std::nullopt;
    return slot == 0 ? r.k : r.v;
}

// outer op inner on one slot, three-valued: nullopt when either side is NULL.
std::optional<bool> Compare(const JoinRow& a, const JoinRow& b, uint32_t slot, BinaryOp::Op op) {
    const auto x = SlotValue(a, slot);
    const auto y = SlotValue(b, slot);
    if (!x || !y) return std::nullopt;
    switch (op) {
        case BinaryOp::Op::EQ: return *x == *y;
        case BinaryOp::Op::NEQ: return *x != *y;
        case BinaryOp::Op::LT: return *x < *y;
        default: break;
    }
    ADD_FAILURE() << "an operator the cases don't use";
    return std::nullopt;
}

// A side's row of NULLs, as padding writes it.
std::string NullSide() {
    JoinRow r;
    r.nulls = 0x1f;
    std::string out;
    AppendSide(r, out);
    return out;
}

// The answer worked out without the code under test.
struct Expected {
    std::vector<std::string> rows;
    bool raises{false};  // a left row finds a second match
    size_t ones{0};      // marks of each value
    size_t zeros{0};
    size_t nulls{0};
};

// The case written out row by row. A hash join's candidates are the inner rows whose
// key meets the outer row's; a loop's, every inner row. A candidate passes when the
// check is TRUE (or there's none). A mark is 1 when one passes, else NULL when a
// candidate makes the NULL predicate TRUE, or a null-aware loop's check NULL, or a
// null-aware hash join's inner side has rows and the outer key or an inner key is
// NULL; else 0. A single join raises when a row has two passing candidates.
Expected ExpectedOf(const JoinCase& c) {
    std::vector<JoinRow> inner;
    std::unordered_multimap<std::string, size_t> by_key;
    bool inner_null_key = false;
    const auto key_of = [&c](const JoinRow& r) { return c.null_safe ? SafeKeyText(r, c.key) : KeyText(r, c.key); };
    for (uint32_t i = 0; i < c.inner.rows; ++i) {
        inner.push_back(c.inner.make(i));
        if (const auto key = key_of(inner.back())) by_key.emplace(*key, inner.size() - 1);
        inner_null_key = inner_null_key || KeyIsNull(inner.back(), c.key);
    }
    Expected e;
    for (uint32_t i = 0; i < c.outer.rows; ++i) {
        const JoinRow a = c.outer.make(i);
        std::vector<size_t> candidates;
        if (c.hash) {
            const auto key = key_of(a);
            const auto range = key ? by_key.equal_range(*key) : std::make_pair(by_key.end(), by_key.end());
            for (auto it = range.first; it != range.second; ++it) candidates.push_back(it->second);
        } else {
            for (size_t j = 0; j < inner.size(); ++j) candidates.push_back(j);
        }
        std::vector<size_t> passing;
        bool maybe = false;
        for (const size_t j : candidates) {
            const JoinRow& b = inner[j];
            const std::optional<bool> t = c.check ? Compare(a, b, c.check_slot, *c.check) : std::optional<bool>(true);
            if (t.value_or(false)) passing.push_back(j);
            if (c.null_v && (KeyIsNull(a, 2) || KeyIsNull(b, 2))) maybe = true;
            if (!c.hash && c.null_aware && !t) maybe = true;
        }
        std::string row;
        AppendSide(a, row);
        switch (c.mode) {
            case JoinMode::MARK: {
                if (c.hash && c.null_aware && !inner.empty() && (KeyIsNull(a, c.key) || inner_null_key)) maybe = true;
                if (!passing.empty()) {
                    const int64_t one = 1;
                    AppendRaw(row, &one, sizeof(one));
                    ++e.ones;
                } else if (maybe) {
                    row += kNullCell;
                    ++e.nulls;
                } else {
                    const int64_t zero = 0;
                    AppendRaw(row, &zero, sizeof(zero));
                    ++e.zeros;
                }
                e.rows.push_back(std::move(row));
                break;
            }
            case JoinMode::SINGLE:
                if (passing.size() >= 2) e.raises = true;
                if (passing.size() == 1) AppendSide(inner[passing[0]], row);
                if (passing.empty()) row += NullSide();
                e.rows.push_back(std::move(row));
                break;
            default:
                for (const size_t j : passing) {
                    std::string pair = row;
                    AppendSide(inner[j], pair);
                    e.rows.push_back(std::move(pair));
                }
                if (passing.empty() && c.left_outer) e.rows.push_back(row + NullSide());
                break;
        }
    }
    return e;
}

// Build rows whose key can meet something.
size_t MatchableRows(const JoinCase& c) {
    const SideData& side = c.build_left ? c.outer : c.inner;
    size_t n = 0;
    for (uint32_t i = 0; i < side.rows; ++i) n += (c.null_safe ? SafeKeyText(side.make(i), c.key) : KeyText(side.make(i), c.key)) ? 1 : 0;
    return n;
}

// Loads capped at 300 rows, so one big key loads in chunks.
std::vector<JoinSpillConfig> ChunkConfigs(unsigned threads) {
    std::vector<JoinSpillConfig> configs;
    for (JoinSpillConfig cfg : {Everything(threads), Squeezed(threads)}) {
        cfg.load_cap = 300;
        configs.push_back(cfg);
    }
    return configs;
}

// The nested-loop join doesn't spill: unspilled only.
std::vector<JoinSpillConfig> LoopConfigs(unsigned threads) {
    return {Unspilled(threads)};
}

class ParallelMarkJoinTest : public ::testing::Test {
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
        return (std::filesystem::temp_directory_path() / ("shilmandb_parallel_mark_join_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // Runs the case in every config, at 1 and 18 threads, against ExpectedOf: the same
    // rows, or 21000 wherever a row finds a second match. Hash runs check the build
    // side, and that squeezed and spilled runs went to disk; capped runs, when asked,
    // that pieces loaded in chunks. Returns the expected answer.
    Expected CheckEveryWay(const JoinCase& c, bool expect_chunks = false, const std::function<std::vector<JoinSpillConfig>(unsigned)>& configs = Configs) {
        const Expected want = ExpectedOf(c);
        const size_t matchable = c.hash ? MatchableRows(c) : 0;
        for (const unsigned threads : {1u, kThreads}) {
            for (const JoinSpillConfig& cfg : configs(threads)) {
                const std::string where = Where(c, cfg);
                const JoinSpillResult got = RunSpillIn(temp_dir_, pool_.get(), where, cfg, [&c] { return CasePlan(c); });
                if (want.raises) {
                    EXPECT_EQ(got.state, "21000") << where << ": " << got.error;
                    EXPECT_EQ(got.error, kSecondRow) << where;
                    continue;
                }
                EXPECT_EQ(got.error, "") << where;
                EXPECT_EQ(BytesDifference(got.rows, want.rows), "") << where;
                EXPECT_FALSE(got.wrong_width) << where;
                if (!c.hash) continue;
                EXPECT_EQ(got.info.build_left, c.build_left) << where;
                if (cfg.limit && matchable > 0) {
                    EXPECT_GT(got.written, 0u) << where << ": the build went to disk";
                    EXPECT_GT(got.info.spilled_partitions, 0u) << where;
                }
                if (expect_chunks && cfg.load_cap != 0 && matchable > 0) EXPECT_GT(got.info.chunked_pieces, 0u) << where;
            }
        }
        return want;
    }
};

//  Mark joins

// The probes' x values over and over: 0, 1, 2, 3 and NULL.
JoinRow ProbeX(uint32_t i) {
    JoinRow r = PlainRow(i % 5, i);
    if (i % 5 == 4) r.nulls |= 1u;
    return r;
}

// What S holds for x IN (S).
enum class Inner { kOneAndNull, kEmpty, kOnlyNull, kNullFirst, kNullMiddle, kNullLast, kNoNull };

// S with `rows` rows: key 1 alone for {1, NULL}; else every third key of 0..747, its NULL
// first, in the middle or last.
SideData InnerOf(Inner inner, uint32_t rows) {
    const uint32_t null_at = inner == Inner::kNullFirst ? 0 : inner == Inner::kNullMiddle || inner == Inner::kOneAndNull ? rows / 2 : inner == Inner::kNullLast ? rows - 1 : rows;
    return SideData{rows,
                    [inner, null_at](uint32_t i) {
                        JoinRow r = PlainRow(inner == Inner::kOneAndNull ? 1 : (i % 250) * 3, i);
                        if (i == null_at || inner == Inner::kOnlyNull) r.nulls |= 1u;
                        return r;
                    },
                    true};
}

TEST_F(ParallelMarkJoinTest, MarkIsThreeValued) {
    // x IN (S) as a value, uncorrelated: keyed on x alone and null-aware. TRUE where x
    // meets a key of S; else NULL when S has rows and x or a key of S is NULL; else
    // FALSE. An empty S gives FALSE, a NULL x too. The probes' S = {1, NULL}, {} and
    // {NULL} come first, then S's NULL first, in the middle and last, so it reaches
    // any morsel, and S with no NULL. The same through the nested-loop join, whose
    // x = s is NULL for a NULL on either side.
    static const char* const kNames[] = {"S = {1, NULL}", "S empty", "S = {NULL}", "S's NULL first", "S's NULL in the middle", "S's NULL last", "S with no NULL"};
    for (const Inner inner : {Inner::kOneAndNull, Inner::kEmpty, Inner::kOnlyNull, Inner::kNullFirst, Inner::kNullMiddle, Inner::kNullLast, Inner::kNoNull}) {
        const bool probe = inner == Inner::kOneAndNull || inner == Inner::kEmpty || inner == Inner::kOnlyNull;
        JoinCase c;
        c.label = kNames[static_cast<int>(inner)];
        c.null_aware = true;
        if (probe) {
            c.outer = SideData{3000, ProbeX, false};
        } else {
            c.outer = SideData{3000,
                               [](uint32_t i) {
                                   JoinRow r = PlainRow(i % 500, i);
                                   if (i % 8 == 3) r.nulls |= 1u;
                                   return r;
                               },
                               false};
        }
        const uint32_t rows = inner == Inner::kEmpty ? 0 : 2000;
        c.inner = InnerOf(inner, rows);
        const Expected e = CheckEveryWay(c);
        switch (inner) {
            case Inner::kOneAndNull:
                EXPECT_EQ(e.ones, 600u);
                EXPECT_EQ(e.nulls, 2400u);
                break;
            case Inner::kEmpty: EXPECT_EQ(e.zeros, 3000u); break;
            case Inner::kOnlyNull: EXPECT_EQ(e.nulls, 3000u); break;
            case Inner::kNoNull:
                EXPECT_GT(e.ones, 0u);
                EXPECT_GT(e.zeros, 0u);
                EXPECT_EQ(e.nulls, 375u) << "the NULL x's alone";
                break;
            default:
                EXPECT_GT(e.ones, 0u);
                EXPECT_EQ(e.zeros, 0u);
                break;
        }

        JoinCase loop = c;
        loop.hash = false;
        loop.check = BinaryOp::Op::EQ;
        loop.check_slot = 0;
        loop.inner = InnerOf(inner, std::min<uint32_t>(rows, 300));  // the loop pairs every row with every row
        const Expected looped = CheckEveryWay(loop, false, LoopConfigs);
        if (inner == Inner::kOneAndNull) EXPECT_EQ(looped.nulls, 2400u);
    }
}

TEST_F(ParallelMarkJoinTest, MarkCorrelatedInUsesThePairs) {
    // x IN (SELECT s FROM u WHERE u.k = t.k) as a value: keyed on k, the residual
    // x = s, and the NULL predicate x IS NULL OR s IS NULL over the pairs. A group
    // whose S holds a NULL s gives NULL where no s meets x; a NULL x with a non-empty
    // group, NULL; an empty group (k of 30 and up, or a NULL k), FALSE.
    JoinCase c;
    c.label = "correlated IN";
    c.check = BinaryOp::Op::EQ;
    c.null_v = true;
    c.outer = SideData{4000,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(i % 40, i);
                           r.v = i % 7;
                           if (i % 11 == 3) r.nulls |= 4u;
                           if (i % 13 == 6) r.nulls |= 1u;
                           return r;
                       },
                       false};
    c.inner = SideData{900,
                       [](uint32_t j) {
                           JoinRow r = PlainRow(j % 30, j);
                           r.v = j % 5;
                           if (j < 30 && j % 4 == 1) r.nulls |= 4u;
                           return r;
                       },
                       true};
    const Expected e = CheckEveryWay(c);
    EXPECT_GT(e.ones, 0u);
    EXPECT_GT(e.zeros, 0u);
    EXPECT_GT(e.nulls, 0u);

    // The nested loop, with no keys: x IN (S) through the NULL predicate alone, its
    // check x = s and x IS NULL OR s IS NULL over every pair. S holds NULL v's, so a
    // row no s meets is NULL; with S cut to its first row (v = 0, no NULL), 0
    // unless x is NULL.
    for (const uint32_t rows : {300u, 1u}) {
        JoinCase loop = c;
        loop.hash = false;
        loop.label = "IN by the loop, " + std::to_string(rows) + " inner rows";
        loop.inner.rows = rows;
        const Expected looped = CheckEveryWay(loop, false, LoopConfigs);
        EXPECT_GT(looped.ones, 0u) << loop.label;
        EXPECT_GT(rows == 1 ? looped.zeros : looped.nulls, 0u) << loop.label;
    }

    // One key too big to load whole, so the pairs and the NULL predicate meet each
    // outer row across chunks: inner rows of key 7 hold v = i % 50 + 100, but row
    // 2,111 holds v = 5 and row 1,234 a NULL v. Outer v = 5 meets row 2,111 alone;
    // other values, only the NULL.
    JoinCase big;
    big.label = "correlated IN over chunks";
    big.check = BinaryOp::Op::EQ;
    big.null_v = true;
    big.inner = SideData{3000,
                         [](uint32_t i) {
                             JoinRow r = PlainRow(7, i);
                             r.v = i == 2111 ? 5 : i % 50 + 100;
                             if (i == 1234) r.nulls |= 4u;
                             return r;
                         },
                         false};
    big.outer = SideData{4000,
                         [](uint32_t i) {
                             JoinRow r = PlainRow(i % 5 == 4 ? 8 : 7, i, 200);
                             r.v = i % 3 == 0 ? 5 : 6;
                             return r;
                         },
                         false};
    const Expected chunked = CheckEveryWay(big, true, ChunkConfigs);
    EXPECT_EQ(chunked.zeros, 800u) << "key 8 meets no group";
    EXPECT_GT(chunked.ones, 0u);
    EXPECT_GT(chunked.nulls, 0u);
}

TEST_F(ParallelMarkJoinTest, MarkExistsIsTwoValued) {
    // EXISTS (SELECT 1 FROM u WHERE u.k = t.k [AND u.v <> t.v]) as a value: TRUE or
    // FALSE only, a NULL key or v on either side included. String keys, dictionary-coded
    // inside; inner keys meet 0, 1, 2 or 50 times.
    std::vector<uint32_t> inner_keys;
    for (uint32_t k = 0; k < 200; ++k) {
        static constexpr int kCopies[] = {0, 1, 2, 50};
        for (int n = 0; n < kCopies[k % 4]; ++n) inner_keys.push_back(k);
    }
    for (const bool residual : {false, true}) {
        JoinCase c;
        c.label = residual ? "EXISTS with u.v <> t.v" : "EXISTS";
        c.key = 1;
        if (residual) c.check = BinaryOp::Op::NEQ;
        c.outer = SideData{3000,
                           [](uint32_t i) {
                               JoinRow r = PlainRow(0, i);
                               r.s = "key" + std::to_string(i % 230);
                               r.v = i % 3;
                               if (i % 17 == 4) r.nulls |= 2u;
                               if (i % 10 == 1) r.nulls |= 4u;
                               return r;
                           },
                           true};
        c.inner = SideData{static_cast<uint32_t>(inner_keys.size() + 30),
                           [inner_keys](uint32_t i) {
                               JoinRow r = PlainRow(0, i);
                               r.s = i < inner_keys.size() ? "key" + std::to_string(inner_keys[i]) : "nokey";
                               r.v = i % 2;
                               if (i >= inner_keys.size()) r.nulls |= 2u;
                               if (i % 9 == 0) r.nulls |= 4u;
                               return r;
                           },
                           true};
        const Expected e = CheckEveryWay(c);
        EXPECT_EQ(e.nulls, 0u) << c.label;
        EXPECT_GT(e.ones, 0u) << c.label;
        EXPECT_GT(e.zeros, 0u) << c.label;
    }
}

//  Single joins

TEST_F(ParallelMarkJoinTest, SingleRaisesOnlyWhenARowFindsASecondMatch) {
    // (SELECT u.v FROM u WHERE u.k = t.k) as a value: LEFT semantics, one inner row or
    // NULLs per outer row. Inner key k has no row (k % 3 == 0), one (1) or two (2), and
    // some keys are NULL. Outer rows meeting at most one row answer; one outer row
    // meeting two raises 21000; no outer row at all answers.
    std::vector<int64_t> inner_keys;
    for (int64_t k = 0; k < 300; ++k) {
        for (int n = 0; n < static_cast<int>(k % 3); ++n) inner_keys.push_back(k);
    }
    const SideData inner{static_cast<uint32_t>(inner_keys.size() + 40),
                         [inner_keys](uint32_t i) {
                             JoinRow r = PlainRow(i < inner_keys.size() ? inner_keys[i] : 1, i);
                             if (i >= inner_keys.size()) r.nulls |= 1u;
                             return r;
                         },
                         true};
    // Keys k % 3 != 2 (0 or 1 match), with NULL keys.
    const auto at_most_one = [](uint32_t i) {
        JoinRow r = PlainRow(static_cast<int64_t>((i % 200) / 2 * 3 + i % 2), i);
        if (i % 9 == 4) r.nulls |= 1u;
        return r;
    };
    JoinCase c;
    c.mode = JoinMode::SINGLE;
    c.inner = inner;

    c.label = "keys with at most one match";
    c.outer = SideData{3000, at_most_one, false};
    Expected e = CheckEveryWay(c);
    EXPECT_FALSE(e.raises);
    EXPECT_EQ(e.rows.size(), 3000u);

    c.label = "one key with two matches";
    c.outer = SideData{3000,
                       [at_most_one](uint32_t i) {
                           JoinRow r = at_most_one(i);
                           if (i == 2717) r = PlainRow(5, i);
                           return r;
                       },
                       false};
    e = CheckEveryWay(c);
    EXPECT_TRUE(e.raises);

    c.label = "no outer row";
    c.outer = SideData{0, at_most_one, false};
    e = CheckEveryWay(c);
    EXPECT_FALSE(e.raises);
    EXPECT_TRUE(e.rows.empty());

    // The residual decides what a match is: keys 5 and 8 each have two rows, v 3 and
    // 10. With u.v = t.v an outer v of 3 meets one and 4 none; with u.v <> t.v, 4
    // meets both.
    c.label = "residual picks one";
    c.check = BinaryOp::Op::EQ;
    c.inner.make = [inner_keys](uint32_t i) {
        JoinRow r = PlainRow(i < inner_keys.size() ? inner_keys[i] : 1, i);
        if (i >= inner_keys.size()) r.nulls |= 1u;
        r.v = i % 2 == 0 ? 3 : 10;
        return r;
    };
    c.outer = SideData{3000,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(5 + (i % 2) * 3, i);  // keys 5 and 8, each with two rows
                           r.v = i % 3 == 0 ? 3 : 4;
                           if (i % 7 == 2) r.nulls |= 4u;
                           return r;
                       },
                       false};
    e = CheckEveryWay(c);
    EXPECT_FALSE(e.raises);
    c.label = "residual passes both";
    c.check = BinaryOp::Op::NEQ;
    e = CheckEveryWay(c);
    EXPECT_TRUE(e.raises);

    // One key too big to load whole: a second match in another chunk still raises.
    // Inner rows of key 7 hold v = 1000 + i but rows 10 and 2,500 hold v = 5 and row
    // 1,200 holds v = 6; outer rows meet one row (v = 6) or none, or, once v = 5
    // comes along, two.
    JoinCase big;
    big.mode = JoinMode::SINGLE;
    big.check = BinaryOp::Op::EQ;
    big.inner = SideData{3000,
                         [](uint32_t i) {
                             JoinRow r = PlainRow(7, i, 200);
                             r.v = i == 10 || i == 2500 ? 5 : i == 1200 ? 6 : 1000 + i;
                             return r;
                         },
                         false};
    big.label = "chunked, at most one";
    big.outer = SideData{4000,
                         [](uint32_t i) {
                             JoinRow r = PlainRow(7, i, 200);
                             r.v = i % 2 == 0 ? 6 : 8;
                             if (i % 5 == 1) r.nulls |= 4u;
                             return r;
                         },
                         false};
    e = CheckEveryWay(big, true, ChunkConfigs);
    EXPECT_FALSE(e.raises);
    big.label = "chunked, two in different chunks";
    big.outer = SideData{4000,
                         [](uint32_t i) {
                             JoinRow r = PlainRow(7, i, 200);
                             r.v = i == 3999 ? 5 : 6;
                             return r;
                         },
                         false};
    e = CheckEveryWay(big, true, ChunkConfigs);
    EXPECT_TRUE(e.raises);
}

TEST_F(ParallelMarkJoinTest, SingleNestedLoopZeroOneTwoRows) {
    // An uncorrelated scalar: a single nested-loop join with no predicate. No inner row
    // pads every outer row with NULLs; one pairs it with each; two raise 21000 once an
    // outer row arrives, but not when none does.
    const SideData outer{2500, [](uint32_t i) { return ProbeX(i); }, false};
    for (const uint32_t rows : {0u, 1u, 2u}) {
        for (const uint32_t outer_rows : {2500u, 0u}) {
            JoinCase c;
            c.hash = false;
            c.mode = JoinMode::SINGLE;
            c.label = std::to_string(rows) + " inner rows, " + std::to_string(outer_rows) + " outer rows";
            c.outer = outer;
            c.outer.rows = outer_rows;
            c.inner = SideData{rows, [](uint32_t i) { return PlainRow(40 + i, 9000 + i); }, false};
            const Expected e = CheckEveryWay(c, false, LoopConfigs);
            EXPECT_EQ(e.raises, rows == 2 && outer_rows > 0) << c.label;
        }
    }

    // A correlated predicate, t.v < u.v, over inner v = 100 and 200: v below 100 meets
    // both, so only rows of v 100 and up answer.
    JoinCase c;
    c.hash = false;
    c.mode = JoinMode::SINGLE;
    c.check = BinaryOp::Op::LT;
    c.inner = SideData{2, [](uint32_t i) { return PlainRow(0, 100 * (i + 1)); }, false};
    c.label = "t.v < u.v, v from 100";
    c.outer = SideData{2000,
                       [](uint32_t i) {
                           JoinRow r = PlainRow(0, 100 + i % 300);
                           if (i % 9 == 5) r.nulls |= 4u;
                           return r;
                       },
                       false};
    Expected e = CheckEveryWay(c, false, LoopConfigs);
    EXPECT_FALSE(e.raises);
    c.label = "t.v < u.v, v from 0";
    c.outer.make = [](uint32_t i) { return PlainRow(0, i % 300); };
    e = CheckEveryWay(c, false, LoopConfigs);
    EXPECT_TRUE(e.raises);
}

//  NULL-safe keys

TEST_F(ParallelMarkJoinTest, NullSafeKeyMatchesNullAndNaN) {
    // NULL-safe keys meet NULL with NULL and NaN with NaN (and -0.0 with 0.0), a value
    // never NULL. Such rows take the table like any other: no key counts as matching
    // nothing. Integer, string and double keys; inner, LEFT and single joins.
    struct KeyCase {
        uint32_t key;
        const char* name;
    };
    for (const KeyCase& k : {KeyCase{0, "int keys"}, KeyCase{1, "string keys"}, KeyCase{3, "double keys"}}) {
        JoinCase c;
        c.null_safe = true;
        c.key = k.key;
        c.mode = JoinMode::PAIRS;
        c.outer = SideData{3000,
                           [](uint32_t i) {
                               JoinRow r = PlainRow(i % 100, i);
                               r.s = "key" + std::to_string(i % 90);
                               r.f = i % 60 == 20 ? -0.0 : (i % 60) * 0.5 - 10;
                               if (i % 11 == 3) r.f = std::nan("");
                               if (i % 7 == 2) r.nulls |= 1u | 2u | 8u;
                               return r;
                           },
                           true};
        c.inner = SideData{500,
                           [](uint32_t j) {
                               JoinRow r = PlainRow(j % 120, 5000 + j);
                               r.s = "key" + std::to_string(j % 110);
                               r.f = (j % 70) * 0.5 - 10;
                               if (j % 13 == 6) r.f = std::nan("1");
                               if (j % 9 == 4) r.nulls |= 1u | 2u | 8u;
                               return r;
                           },
                           false};
        for (const bool left_outer : {false, true}) {
            for (const bool build_left : {false, true}) {
                c.left_outer = left_outer;
                c.build_left = build_left;
                c.label = std::string(k.name) + (left_outer ? ", LEFT" : ", inner");
                const Expected e = CheckEveryWay(c);
                EXPECT_GT(e.rows.size(), 3000u) << c.label;
            }
        }

        // The same keys not NULL-safe pair fewer rows.
        c.null_safe = false;
        c.left_outer = false;
        c.build_left = false;
        const size_t plain = ExpectedOf(c).rows.size();
        c.null_safe = true;
        EXPECT_LT(plain, ExpectedOf(c).rows.size()) << k.name;

        // A single join over inner keys met at most once, one NULL and one NaN among them.
        JoinCase single = c;
        single.mode = JoinMode::SINGLE;
        single.inner = SideData{150,
                                [](uint32_t j) {
                                    JoinRow r = PlainRow(j, 5000 + j);
                                    r.s = "key" + std::to_string(j);
                                    r.f = j * 0.5 - 10;
                                    if (j == 70) r.f = std::nan("");
                                    if (j == 149) r.nulls |= 1u | 2u | 8u;
                                    return r;
                                },
                                true};
        single.label = std::string(k.name) + ", single";
        const Expected e = CheckEveryWay(single);
        EXPECT_FALSE(e.raises) << single.label;

        // The same inner side holding a NULL key twice (row 148 too), or, for doubles, a
        // NaN twice (row 69 too): an outer NULL (or NaN) key meets two rows and raises.
        for (const bool nan : {false, true}) {
            if (nan && k.key != 3) continue;
            JoinCase twice = single;
            twice.label = std::string(k.name) + (nan ? ", single, NaN twice" : ", single, NULL twice");
            const JoinRowMaker base = single.inner.make;
            twice.inner.make = [base, nan](uint32_t j) {
                JoinRow r = base(j);
                if (!nan && j == 148) r.nulls |= 1u | 2u | 8u;
                if (nan && j == 69) r.f = std::nan("2");
                return r;
            };
            const Expected raised = CheckEveryWay(twice);
            EXPECT_TRUE(raised.raises) << twice.label;
        }
    }

    // No key goes the way of a key that matches nothing.
    JoinCase c;
    c.null_safe = true;
    c.mode = JoinMode::PAIRS;
    c.left_outer = true;
    c.build_left = true;
    c.key = 3;
    c.label = "NULL and NaN keys only";
    const auto odd = [](uint32_t i) {
        JoinRow r = PlainRow(0, i);
        r.f = std::nan("");
        if (i % 2 == 0) r.nulls |= 8u;
        return r;
    };
    c.outer = SideData{400, odd, false};
    c.inner = SideData{30, odd, false};
    const JoinSpillResult got = RunSpillIn(temp_dir_, pool_.get(), c.label, Unspilled(kThreads), [&c] { return CasePlan(c); });
    EXPECT_EQ(got.error, "");
    EXPECT_EQ(BytesDifference(got.rows, ExpectedOf(c).rows), "");
    EXPECT_EQ(got.rows.size(), 200u * 15 + 200u * 15);
    EXPECT_EQ(got.info.probe_rows_invalid, 0u);
    EXPECT_EQ(got.info.unmatchable_rows, 0u);
    EXPECT_EQ(got.info.build_rows_padded, 0u);
}

TEST_F(ParallelMarkJoinTest, SpecsNoPlanMakesAreRefused) {
    // Backstops: a mark or single join building its left side, a single join that
    // isn't LEFT, a NULL predicate on any other mode, a null-aware mark join with a
    // residual, and null-aware NULL-safe keys are XX000.
    const auto refused = [](const std::function<void()>& run, const std::string& text) {
        try {
            run();
            ADD_FAILURE() << text << ": not refused";
        } catch (const DatabaseException& e) {
            EXPECT_EQ(e.State(), sqlstate::kInternalError) << text;
            EXPECT_EQ(std::string(e.what()), text);
        }
    };
    JoinCase c;
    c.inner = SideData{1, ProbeX, false};
    c.outer = c.inner;
    c.build_left = true;
    refused([&c] { (void)MakeHashJoin(SpecOf(c)); }, "the parallel executor's hash join can't build a MARK or SINGLE join's left side");
    c.mode = JoinMode::SINGLE;
    refused([&c] { (void)MakeHashJoin(SpecOf(c)); }, "the parallel executor's hash join can't build a MARK or SINGLE join's left side");
    c.build_left = false;
    JoinSpec spec = SpecOf(c);
    spec.left_outer = false;
    refused([&spec] { (void)MakeHashJoin(std::move(spec)); }, "the parallel executor runs a SINGLE join as a LEFT join");
    c.mode = JoinMode::MARK;
    spec = SpecOf(c);
    spec.left_outer = true;
    refused([&spec] { (void)MakeHashJoin(std::move(spec)); }, "the parallel executor's hash join can't be outer and MARK at once");
    c.mode = JoinMode::SEMI;
    c.null_v = true;
    refused([&c] { (void)MakeHashJoin(SpecOf(c)); }, "the parallel executor takes a NULL predicate only on a MARK join");
    c.hash = false;
    refused([&c] { (void)MakeNestedLoopJoin(LoopSpecOf(c)); }, "the parallel executor takes a NULL predicate only on a MARK join");
    c.hash = true;
    c.null_v = false;
    c.mode = JoinMode::MARK;
    c.null_aware = true;
    c.check = BinaryOp::Op::EQ;
    refused([&c] { (void)MakeHashJoin(SpecOf(c)); }, "a null-aware mark join can't take a residual");
    c.check.reset();
    c.null_safe = true;
    refused([&c] { (void)MakeHashJoin(SpecOf(c)); }, "a null-aware join can't take NULL-safe keys");
    c.null_safe = false;
    c.null_aware = false;
    c.hash = false;
    NestedLoopSpec loop = LoopSpecOf(c);
    loop.left_outer = true;
    refused([&loop] { (void)MakeNestedLoopJoin(std::move(loop)); }, "the parallel executor's nested-loop join can't be LEFT and MARK at once");
    c.mode = JoinMode::SINGLE;
    loop = LoopSpecOf(c);
    loop.left_outer = false;
    refused([&loop] { (void)MakeNestedLoopJoin(std::move(loop)); }, "the parallel executor runs a SINGLE join as a LEFT join");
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

// A key as RunPlan writes it.
std::string KeyCell(const std::optional<int64_t>& k) {
    return k ? std::to_string(*k) : std::string("NULL");
}

class ParallelMarkJoinPlanTest : public ParallelMarkJoinTest {
protected:
    static std::unique_ptr<Database> db_;
    static std::string db_file_;

    static void SetUpTestSuite() {
        db_file_ = TempPath("_plans.db");
        std::filesystem::remove(db_file_);
        db_ = std::make_unique<Database>(db_file_, 4096);
        std::string o;
        for (uint32_t i = 0; i < kOuterRows; ++i) o += (OuterKey(i) ? std::to_string(*OuterKey(i)) : "\\N") + "|" + std::to_string(i % 100) + "|o" + std::to_string(i) + "|\n";
        Load("o", Schema({Column("o_k", ColumnType::Integer(), true), Column("o_v", ColumnType::Integer()), Column("o_s", ColumnType::Varchar(16))}), o);
        std::string s;
        for (uint32_t j = 0; j < kInnerRows; ++j) s += (InnerKey(j) ? std::to_string(*InnerKey(j)) : "\\N") + "|" + std::to_string(j % 100) + "|" + std::to_string(j) + "|\n";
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

    // s's rows with s_j below j.
    static std::unique_ptr<PlanNode> InnerBelow(int32_t j) { return Filtered(Scan("s"), Binary(BinaryOp::Op::LT, RefTo(2, "s_j"), IntLiteral(j))); }

    // A mark or single join's node over outer (o's columns) and inner (s's): a mark
    // join's columns are o's and a nullable INTEGER mark, a single join's o's and s's,
    // s's nullable. Its condition reads o's columns as 0..2 and s's as 3..5.
    static std::unique_ptr<PlanNode> Join(bool hash, JoinType type, std::unique_ptr<PlanNode> outer, std::unique_ptr<PlanNode> inner, std::unique_ptr<Expression> condition) {
        std::vector<Column> columns = outer->output_schema.GetColumns();
        if (type == JoinType::MARK) columns.emplace_back("mark", TypeId::INTEGER, true);
        if (type == JoinType::SINGLE) {
            for (Column column : inner->output_schema.GetColumns()) {
                column.nullable = true;
                columns.push_back(std::move(column));
            }
        }
        std::unique_ptr<PlanNode> node;
        if (hash) {
            auto join = std::make_unique<HashJoinPlanNode>(Schema(std::move(columns)), std::move(condition));
            join->join_type = type;
            node = std::move(join);
        } else {
            auto join = std::make_unique<NestedLoopJoinPlanNode>(Schema(std::move(columns)), std::move(condition));
            join->join_type = type;
            node = std::move(join);
        }
        node->children.push_back(std::move(outer));
        node->children.push_back(std::move(inner));
        return node;
    }

    // Sets a hash join node's null_aware.
    static std::unique_ptr<PlanNode> NullAware(std::unique_ptr<PlanNode> node) {
        static_cast<HashJoinPlanNode&>(*node).null_aware = true;
        return node;
    }

    // o_k = s_k.
    static std::unique_ptr<Expression> KeysMeet() { return Binary(BinaryOp::Op::EQ, RefTo(0, "o_k"), RefTo(3, "s_k")); }

    // How a plan run is squeezed.
    enum class Squeeze { kNone, kEverything, kFloors, kEverythingCapped };

    // What a run gave, or the error it raised.
    struct PlanRun {
        std::vector<std::string> rows;
        std::optional<HashJoinInfo> info;
        uint64_t written{0};
        std::string error;
        std::string state;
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
            try {
                const std::vector<Tuple> tuples = RunPhysicalPlan(physical, ctx);
                for (const Tuple& t : tuples) {
                    std::string row;
                    for (uint32_t c = 0; c < root.output_schema.GetColumnCount(); ++c) row += (t.IsNull(c) ? std::string("NULL") : t.GetValue(root.output_schema, c).ToString()) + "|";
                    run.rows.push_back(std::move(row));
                }
            } catch (const DatabaseException& e) {
                run.error = e.what();
                run.state = std::string(e.State().Code());
            }
            for (const auto& op : physical.operators) {
                if (const auto info = InspectHashJoin(*op)) run.info = info;
            }
        }
        run.written = counters.bytes_written.load();
        std::filesystem::remove_all(temp_dir_);
        return run;
    }

    // The o rows `keep` picks, each followed by `more(i)`, as RunPlan writes them.
    static std::vector<std::string> OuterRows(const std::function<bool(uint32_t)>& keep, const std::function<std::string(uint32_t)>& more) {
        std::vector<std::string> rows;
        for (uint32_t i = 0; i < kOuterRows; ++i) {
            if (keep(i)) rows.push_back(KeyCell(OuterKey(i)) + "|" + std::to_string(i % 100) + "|o" + std::to_string(i) + "|" + more(i));
        }
        return rows;
    }

    // Runs a plan at 1 and 18 threads against want (or 21000 when `raises`). A hash plan
    // runs with the build side left to the estimate and forced to each child, and must
    // build the right child (the subquery) every time: unspilled, spilled, squeezed
    // (asserting it spilled) and capped. A loop plan runs unspilled.
    void CheckPlan(const std::function<std::unique_ptr<PlanNode>()>& make, bool hash, const std::vector<std::string>& want, bool raises, const std::string& label) {
        const std::unique_ptr<PlanNode> plan = make();
        for (const int side : hash ? std::vector<int>{-1, 0, 1} : std::vector<int>{-1}) {
            const BuildSideScope scope(side);
            for (const unsigned threads : {1u, kThreads}) {
                for (const Squeeze squeeze : {Squeeze::kNone, Squeeze::kEverything, Squeeze::kFloors, Squeeze::kEverythingCapped}) {
                    if (!hash && squeeze != Squeeze::kNone) continue;
                    const std::string where = label + ", side " + std::to_string(side) + ", " + std::to_string(threads) + " threads, squeeze " + std::to_string(static_cast<int>(squeeze));
                    const PlanRun run = RunPlan(*plan, threads, squeeze);
                    if (raises) {
                        EXPECT_EQ(run.state, "21000") << where << ": " << run.error;
                        EXPECT_EQ(run.error, kSecondRow) << where;
                    } else {
                        EXPECT_EQ(run.error, "") << where;
                        EXPECT_EQ(BytesDifference(run.rows, want), "") << where;
                    }
                    if (!hash) continue;
                    ASSERT_TRUE(run.info.has_value()) << where;
                    EXPECT_FALSE(run.info->build_left) << where << ": the subquery side builds";
                    if (squeeze != Squeeze::kNone && run.info->build_rows > 0) EXPECT_GT(run.written, 0u) << where << ": the build went to disk";
                }
            }
        }
    }
};

std::unique_ptr<Database> ParallelMarkJoinPlanTest::db_;
std::string ParallelMarkJoinPlanTest::db_file_;

TEST_F(ParallelMarkJoinPlanTest, MarkPlans) {
    // o_k IN (SELECT s_k FROM s) as a value: s's keys are the even ones below 900.
    // With s's NULL: even keys 1, the rest NULL. Without it: odd keys 0, NULL keys
    // NULL. With no s row: every mark 0.
    const auto all = [](uint32_t) { return true; };
    const auto even = [](uint32_t i) { return OuterKey(i) && *OuterKey(i) % 2 == 0; };
    CheckPlan([] { return NullAware(Join(true, JoinType::MARK, Scan("o"), Scan("s"), KeysMeet())); }, true,
              OuterRows(all, [&even](uint32_t i) { return std::string(even(i) ? "1|" : "NULL|"); }), false, "IN, S holds a NULL");
    CheckPlan([] { return NullAware(Join(true, JoinType::MARK, Scan("o"), InnerBelow(static_cast<int32_t>(kInnerNullAt)), KeysMeet())); }, true,
              OuterRows(all, [&even](uint32_t i) { return std::string(!OuterKey(i) ? "NULL|" : even(i) ? "1|" : "0|"); }), false, "IN, S with no NULL");
    CheckPlan([] { return NullAware(Join(true, JoinType::MARK, Scan("o"), InnerBelow(0), KeysMeet())); }, true, OuterRows(all, [](uint32_t) { return std::string("0|"); }), false,
              "IN, empty S");

    // EXISTS (SELECT 1 FROM s WHERE s_k = o_k AND o_v < s_v): TRUE or FALSE only.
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
    CheckPlan([] { return Join(true, JoinType::MARK, Scan("o"), Scan("s"), Binary(BinaryOp::Op::AND, KeysMeet(), Binary(BinaryOp::Op::LT, RefTo(1, "o_v"), RefTo(4, "s_v")))); },
              true, OuterRows(all, [&passes](uint32_t i) { return std::string(passes(i) ? "1|" : "0|"); }), false, "EXISTS");

    // A correlated IN with a NULL predicate: o_v IN (SELECT s_v FROM s WHERE s_k = o_k
    // AND s_j < 400). These columns are NOT NULL, so s_j >= 390 stands in for
    // o_v IS NULL OR s_v IS NULL. Key k's one s row holds j = k / 2 and v = j % 100:
    // 1 when o_v meets it, else NULL when j >= 390, else 0; odd and NULL keys 0.
    CheckPlan(
        [] {
            auto node = Join(true, JoinType::MARK, Scan("o"), InnerBelow(400), Binary(BinaryOp::Op::AND, KeysMeet(), Binary(BinaryOp::Op::EQ, RefTo(1, "o_v"), RefTo(4, "s_v"))));
            static_cast<HashJoinPlanNode&>(*node).mark_null_predicate = Binary(BinaryOp::Op::GTE, RefTo(5, "s_j"), IntLiteral(390));
            return node;
        },
        true,
        OuterRows(all,
                  [](uint32_t i) {
                      const auto k = OuterKey(i);
                      if (!k || *k % 2 != 0 || *k / 2 >= 400) return std::string("0|");
                      const int64_t j = *k / 2;
                      if (static_cast<int64_t>(i % 100) == j % 100) return std::string("1|");
                      return std::string(j >= 390 ? "NULL|" : "0|");
                  }),
        false, "correlated IN");
}

TEST_F(ParallelMarkJoinPlanTest, SinglePlans) {
    // (SELECT s_v FROM s WHERE s_k = o_k) as a value. With s_j < 450 each even key has
    // one s row: o rows pair with it or get NULLs. With s_j < 451, key 0 has two: o's
    // key-0 rows raise 21000, unless o is cut to keys other than 0 first, or to no row.
    const auto all = [](uint32_t) { return true; };
    const auto s_row = [](uint32_t i) {
        const auto k = OuterKey(i);
        if (!k || *k % 2 != 0) return std::string("NULL|NULL|NULL|");
        const int64_t j = *k / 2;
        return std::to_string(*k) + "|" + std::to_string(j % 100) + "|" + std::to_string(j) + "|";
    };
    CheckPlan([] { return Join(true, JoinType::SINGLE, Scan("o"), InnerBelow(450), KeysMeet()); }, true, OuterRows(all, s_row), false, "one s row per key");
    CheckPlan([] { return Join(true, JoinType::SINGLE, Scan("o"), InnerBelow(451), KeysMeet()); }, true, {}, true, "key 0 twice");
    const auto not_zero = [] { return Filtered(Scan("o"), Binary(BinaryOp::Op::NEQ, RefTo(0, "o_k"), IntLiteral(0))); };
    CheckPlan([&not_zero] { return Join(true, JoinType::SINGLE, not_zero(), InnerBelow(451), KeysMeet()); }, true,
              OuterRows([](uint32_t i) { return OuterKey(i) && *OuterKey(i) != 0; }, s_row), false, "key 0 twice, o cut to other keys");
    const auto no_o = [] { return Filtered(Scan("o"), Binary(BinaryOp::Op::LT, RefTo(1, "o_v"), IntLiteral(0))); };
    CheckPlan([&no_o] { return Join(true, JoinType::SINGLE, no_o(), InnerBelow(451), KeysMeet()); }, true, {}, false, "key 0 twice, no o row");

    // Uncorrelated, on the nested loop with no predicate: no s row pads, one pairs,
    // two raise, and two over no o row answer.
    CheckPlan([] { return Join(false, JoinType::SINGLE, Scan("o"), InnerBelow(0), nullptr); }, false, OuterRows(all, [](uint32_t) { return std::string("NULL|NULL|NULL|"); }), false,
              "loop, no s row");
    CheckPlan([] { return Join(false, JoinType::SINGLE, Scan("o"), InnerBelow(1), nullptr); }, false, OuterRows(all, [](uint32_t) { return std::string("0|0|0|"); }), false,
              "loop, one s row");
    CheckPlan([] { return Join(false, JoinType::SINGLE, Scan("o"), InnerBelow(2), nullptr); }, false, {}, true, "loop, two s rows");
    CheckPlan([&no_o] { return Join(false, JoinType::SINGLE, no_o(), InnerBelow(2), nullptr); }, false, {}, false, "loop, two s rows, no o row");
}

TEST_F(ParallelMarkJoinPlanTest, NullSafeKeyPlansAndDumps) {
    // A NULL-safe key: o's NULL keys meet s's NULL key (j = 777), once each.
    const auto s_row = [](uint32_t i) {
        const auto k = OuterKey(i);
        if (!k) return std::string("NULL|77|777|");
        if (*k % 2 != 0) return std::string("NULL|NULL|NULL|");
        const int64_t j = *k / 2;
        return std::to_string(*k) + "|" + std::to_string(j % 100) + "|" + std::to_string(j) + "|";
    };
    const auto inner = [] {
        return Filtered(Scan("s"), Binary(BinaryOp::Op::OR, Binary(BinaryOp::Op::LT, RefTo(2, "s_j"), IntLiteral(450)),
                                          Binary(BinaryOp::Op::EQ, RefTo(2, "s_j"), IntLiteral(static_cast<int32_t>(kInnerNullAt)))));
    };
    const auto make = [&inner] {
        auto node = Join(true, JoinType::SINGLE, Scan("o"), inner(), KeysMeet());
        static_cast<HashJoinPlanNode&>(*node).null_safe_key = true;
        return node;
    };
    CheckPlan(make, true, OuterRows([](uint32_t) { return true; }, s_row), false, "NULL-safe single");

    // A nested-loop node has no keys to make NULL-safe: XX000.
    auto loop = Join(false, JoinType::SINGLE, Scan("o"), InnerBelow(1), nullptr);
    static_cast<NestedLoopJoinPlanNode&>(*loop).null_safe_key = true;
    QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
    try {
        (void)CompilePlan(*loop, ctx);
        ADD_FAILURE() << "a NULL-safe nested loop compiled";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State(), sqlstate::kInternalError);
        EXPECT_STREQ(e.what(), "the parallel executor's nested-loop join has no NULL-safe keys");
    }

    // The dump names null_safe and the NULL predicate only when set.
    const std::string safe = test::DumpPlan(*make());
    EXPECT_NE(safe.find("HashJoin SINGLE null_safe\n"), std::string::npos) << safe;
    auto marked = NullAware(Join(true, JoinType::MARK, Scan("o"), Scan("s"), KeysMeet()));
    static_cast<HashJoinPlanNode&>(*marked).mark_null_predicate = IsNull(RefTo(1, "o_v"));
    const std::string mark = test::DumpPlan(*marked);
    EXPECT_NE(mark.find("HashJoin MARK null_aware\n"), std::string::npos) << mark;
    EXPECT_NE(mark.find("| mark_null: "), std::string::npos) << mark;
    const std::string plain = test::DumpPlan(*Join(true, JoinType::MARK, Scan("o"), Scan("s"), KeysMeet()));
    EXPECT_EQ(plain.find("mark_null"), std::string::npos) << plain;
}

}  // namespace
}  // namespace shilmandb::parallel
