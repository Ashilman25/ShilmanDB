#pragma once
// Windows over tables written by hand, run as a query would run them, for the window tests.
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/temp_file.hpp"
#include "executor/parallel/window.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "parser/ast.hpp"
#include "window_check.hpp"

namespace shilmandb::parallel::window_test {

using Func = Aggregate::Func;
using test::HandCall;
using test::HandKey;
using test::WindowByHand;

inline constexpr unsigned kPoolThreads = 18;

const VType kInt{};
const VType kBig{Kind::INTEGER, 0, false, TypeId::BIGINT};
const VType kStr{Kind::STRING, 0, false, TypeId::VARCHAR};
const VType kMoney{Kind::DECIMAL, 2, false, TypeId::DECIMAL};
const VType kWide{Kind::DECIMAL, 3, true, TypeId::DECIMAL};
const VType kDouble{Kind::DOUBLE, 0, false, TypeId::DECIMAL};
const VType kDate{Kind::DATE, 0, false, TypeId::DATE};

// ---- Hand-written tables ----

using Row = std::vector<Value>;

// Rows as the slow check reads them: a NUMERIC is its text, NULL is Value().
struct HandTable {
    std::vector<VType> types;
    std::vector<Row> rows;
};

const Value kNull;

inline Value I(int32_t v) { return Value(v); }
inline Value B(int64_t v) { return Value(v); }
inline Value D(double v) { return Value(v); }
inline Value S(const std::string& v) { return Value(v); }

// A NaN with this payload, so two of them differ in their bits.
inline double NaNOf(uint64_t payload) {
    const uint64_t bits = 0x7ff8000000000000ULL | payload;
    double d = 0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

inline bool IsNumeric(const VType& t) { return t.kind == Kind::DECIMAL; }

// Writes one cell. A NULL's slot gets a value no NULL should ever show.
inline void Put(Vector& v, uint32_t at, const Value& cell, uint32_t junk) {
    if (cell.IsNull()) v.MutableNulls()[at] = 1;
    const VType& t = v.Type();
    switch (ArrayOf(t)) {
        case ValueArray::I64:
            if (cell.IsNull()) {
                v.I64()[at] = 700000 + junk;
            } else {
                v.I64()[at] = IsNumeric(t) ? static_cast<int64_t>(test::hand::ReadNumeric(cell.varchar_).digits) : test::hand::Whole(cell);
            }
            break;
        case ValueArray::I128: v.I128()[at] = cell.IsNull() ? __int128{700000} + junk : test::hand::ReadNumeric(cell.varchar_).digits; break;
        case ValueArray::F64: v.F64()[at] = cell.IsNull() ? 700000.5 + junk : cell.decimal_; break;
        case ValueArray::STR: v.Str()[at] = StringRef{"", 0}; break;  // the source points it at its bytes
    }
}

// Reads one cell back in the same form.
inline Value Get(const Vector& v, uint32_t at) {
    if (v.IsNullAt(at)) return Value();
    const VType& t = v.Type();
    switch (ArrayOf(t)) {
        case ValueArray::I64:
            if (IsNumeric(t)) return S(test::hand::WriteNumeric(v.I64()[at], t.scale));
            if (t.kind == Kind::DATE) return Value::MakeDate(static_cast<int32_t>(v.I64()[at]));
            return t.result == TypeId::BIGINT ? B(v.I64()[at]) : I(static_cast<int32_t>(v.I64()[at]));
        case ValueArray::I128: return S(test::hand::WriteNumeric(v.I128()[at], t.scale));
        case ValueArray::F64: return D(v.F64()[at]);
        case ValueArray::STR: return S(std::string(View(v.StrAt(at))));
    }
    return Value();
}

// Hands out a table's rows in morsels, in an order drawn from seed. Batches are full, then
// 1,000, 7 and 333 rows; every other one leaves junk rows outside its selection, every third
// codes its strings. A batch's strings are wiped before the next one, so a kept pointer reads '#'.
class HandInput : public Source {
public:
    struct Local : LocalState {
        size_t next{0};
        size_t end{0};
        size_t batch{0};
        std::vector<std::string> bytes;
        std::vector<std::vector<StringRef>> entries;

        ~Local() override { Wipe(); }
        void Wipe() {
            for (std::string& s : bytes) std::fill(s.begin(), s.end(), '#');
        }
    };

    HandInput(const HandTable& table, size_t morsels, uint32_t seed) : table_(table), morsels_(morsels), order_(table.rows.size()) {
        std::iota(order_.begin(), order_.end(), size_t{0});
        std::mt19937 rng(seed);
        std::shuffle(order_.begin(), order_.end(), rng);
    }

    void Prepare(QueryContext&) override {}
    size_t MorselCount() const override { return morsels_; }
    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void StartMorsel(size_t morsel, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        l.next = order_.size() * morsel / morsels_;
        l.end = order_.size() * (morsel + 1) / morsels_;
        l.batch = morsel;
    }

    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<Local&>(local);
        l.Wipe();
        l.bytes.clear();
        l.entries.clear();
        if (l.next >= l.end) return false;
        static constexpr uint32_t kSizes[] = {kBatchSize, 1000, 7, 333};
        const bool sparse = l.batch % 2 == 1;
        const bool coded = l.batch % 3 == 2;
        const auto n = static_cast<uint32_t>(std::min<size_t>(sparse ? kSizes[l.batch % 4] : kBatchSize, l.end - l.next));
        const uint32_t step = sparse ? 2 : 1;
        ShapeBatch(out, table_.types);
        out.Reset(n * step);
        l.bytes.reserve(static_cast<size_t>(n) * step * table_.types.size());
        l.entries.resize(table_.types.size());
        for (size_t c = 0; c < table_.types.size(); ++c) {
            Vector& v = out.slots[c];
            for (uint32_t at = 0; at < n * step; ++at) {
                const bool active = at % step == 0;
                const Value cell = active ? table_.rows[order_[l.next + at / step]][c] : Junk(table_.types[c]);
                Put(v, at, cell, at);
                if (v.Type().kind != Kind::STRING) continue;
                l.bytes.push_back(cell.IsNull() ? "" : cell.varchar_);
                v.Str()[at] = StringRef{l.bytes.back().data(), static_cast<uint32_t>(l.bytes.back().size())};
            }
            if (v.Type().kind == Kind::STRING && coded) {
                for (uint32_t at = 0; at < n * step; ++at) {
                    l.entries[c].push_back(v.Str()[at]);
                    v.Codes()[at] = at;
                }
                v.SetDictionary(&l.entries[c]);
            }
        }
        if (sparse) {
            for (uint32_t i = 0; i < n; ++i) out.sel.Data()[i] = static_cast<uint16_t>(i * step);
            out.sel.Resize(n);
        }
        l.next += n;
        ++l.batch;
        return true;
    }

private:
    // A cell of a row nobody should read.
    static Value Junk(const VType& t) {
        switch (t.kind) {
            case Kind::STRING: return S("a row left out");
            case Kind::DOUBLE: return D(-12345.5);
            case Kind::DECIMAL: return S("-99");
            case Kind::DATE: return Value::MakeDate(-99);
            case Kind::INTEGER: return B(-99);
        }
        return Value();
    }

    const HandTable& table_;
    size_t morsels_;
    std::vector<size_t> order_;
};

// Keeps every row it's handed, as values.
class Collect : public Sink {
public:
    struct Local : LocalState {
        std::vector<Row> rows;
    };

    std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<Local>(); }

    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<Local&>(local);
        for (uint32_t i = 0; i < in.Active(); ++i) {
            Row row;
            for (const Vector& v : in.slots) row.push_back(Get(v, in.sel[i]));
            l.rows.push_back(std::move(row));
        }
    }

    void Combine(std::unique_ptr<LocalState> local) override {
        auto& l = static_cast<Local&>(*local);
        rows.insert(rows.end(), std::make_move_iterator(l.rows.begin()), std::make_move_iterator(l.rows.end()));
    }

    void Finalize(QueryContext&) override {}

    std::vector<Row> rows;
};

// ---- A window over a hand-written table ----

struct Call {
    WindowFunc func;
    std::vector<size_t> args;
    size_t order_keys{0};
    Func aggregate{Func::COUNT};
    bool flag{false};
    bool computed{false};               // each argument behind a CASE that gives it back unchanged
    std::optional<int32_t> literal{};  // the last argument written as this number; its column holds it too
};

inline Call Agg(Func f, std::vector<size_t> args, size_t order_keys) {
    return Call{WindowFunc::AGGREGATE, std::move(args), order_keys, f};
}

struct Window {
    std::vector<size_t> partition;
    std::vector<HandKey> order;
    std::vector<Call> calls;
    std::vector<size_t> kept;
};

inline std::unique_ptr<Expression> RefTo(size_t c) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = "c" + std::to_string(c);
    ref->bound_index = static_cast<uint32_t>(c);
    return ref;
}

inline std::unique_ptr<CompiledExpr> Col(size_t c, const InputLayout& in) {
    return CompiledExpr::Compile(*RefTo(c), in);
}

// Column c behind a CASE that gives it back unchanged, never read in place.
inline std::unique_ptr<CompiledExpr> SameValue(size_t c, const InputLayout& in) {
    auto always = std::make_unique<BinaryOp>();
    always->op = BinaryOp::Op::EQ;
    always->left = RefTo(0);
    always->right = RefTo(0);
    CaseExpression pick;
    pick.when_clauses.emplace_back(std::move(always), RefTo(c));
    pick.else_clause = RefTo(c);
    return CompiledExpr::Compile(pick, in);
}

inline std::unique_ptr<CompiledExpr> Number(int32_t v, const InputLayout& in) {
    Literal literal;
    literal.value = Value(v);
    return CompiledExpr::Compile(literal, in);
}

// A slot is nullable when its column holds a NULL.
inline InputLayout LayoutOf(const HandTable& t) {
    InputLayout in;
    in.slot_types = t.types;
    for (size_t c = 0; c < t.types.size(); ++c) {
        in.slot_of_column.push_back(static_cast<int>(c));
        in.slot_precision.push_back(IsNumeric(t.types[c]) ? (t.types[c].wide ? 38 : 15) : 0);
        in.slot_nullable.push_back(std::any_of(t.rows.begin(), t.rows.end(), [c](const Row& r) { return r[c].IsNull(); }) ? 1 : 0);
    }
    return in;
}

inline WindowSpec SpecOf(const Window& w, const InputLayout& in) {
    WindowSpec spec;
    for (const size_t c : w.partition) spec.partition_keys.push_back(Col(c, in));
    for (const HandKey& key : w.order) {
        spec.order_keys.push_back(Col(key.column, in));
        spec.ascending.push_back(key.ascending);
        spec.nulls_first.push_back(key.nulls_first);
    }
    for (const Call& c : w.calls) {
        WindowCallSpec call;
        call.func = c.func;
        call.aggregate = c.aggregate;
        for (const size_t a : c.args) call.args.push_back(c.computed ? SameValue(a, in) : Col(a, in));
        if (c.literal) call.args.back() = Number(*c.literal, in);
        call.order_keys = c.order_keys;
        call.flags_default = c.flag;
        spec.calls.push_back(std::move(call));
    }
    for (const size_t c : w.kept) {
        spec.columns.push_back(static_cast<uint32_t>(c));
        spec.types.push_back(in.slot_types[c]);
    }
    return spec;
}

// What each output row should be: the kept columns, then each call's answer and flag.
inline std::vector<Row> ByHand(const HandTable& t, const Window& w) {
    HandCall call;
    call.partition = w.partition;
    call.order = w.order;
    call.rest = w.kept;
    for (const Call& c : w.calls) call.rest.insert(call.rest.end(), c.args.begin(), c.args.end());
    for (const VType& type : t.types) call.numeric.push_back(IsNumeric(type));

    std::vector<Row> out(t.rows.size());
    for (size_t r = 0; r < t.rows.size(); ++r) {
        for (const size_t c : w.kept) out[r].push_back(t.rows[r][c]);
    }
    for (const Call& c : w.calls) {
        call.func = c.func;
        call.aggregate = c.aggregate;
        call.args = c.args;
        call.order_keys = c.order_keys;
        for (const bool flag : {false, true}) {
            if (flag && !c.flag) continue;
            call.wants_flag = flag;
            const std::vector<Value> answers = WindowByHand(t.rows, call);
            for (size_t r = 0; r < out.size(); ++r) out[r].push_back(answers[r]);
        }
    }
    return out;
}

// A cell as text that tells apart everything but two NaNs, or those too.
inline std::string CellText(const Value& v, bool nan_bits) {
    if (v.IsNull()) return "NULL";
    if (v.type_ == TypeId::DECIMAL) {
        if (std::isnan(v.decimal_) && !nan_bits) return "d:NaN";
        char text[32];
        std::snprintf(text, sizeof(text), "d:%016llx", static_cast<unsigned long long>(test::hand::Bits(v.decimal_)));
        return text;
    }
    return std::to_string(static_cast<int>(v.type_)) + ":" + (v.type_ == TypeId::VARCHAR ? v.varchar_ : std::to_string(test::hand::Whole(v)));
}

// Rows as text, sorted, since a window's rows come in no set order. Kept doubles keep their bits.
inline std::vector<std::string> Texts(const std::vector<Row>& rows, size_t kept) {
    std::vector<std::string> out;
    for (const Row& row : rows) {
        std::string text;
        for (size_t c = 0; c < row.size(); ++c) text += CellText(row[c], c < kept) + " | ";
        out.push_back(std::move(text));
    }
    std::sort(out.begin(), out.end());
    return out;
}

// "" when both hold the same rows in any order, else the first that differ.
inline std::string Difference(const std::vector<Row>& got, const std::vector<Row>& want, size_t kept) {
    const std::vector<std::string> x = Texts(got, kept);
    const std::vector<std::string> y = Texts(want, kept);
    if (x.size() != y.size()) return std::to_string(x.size()) + " rows, expected " + std::to_string(y.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] != y[i]) return "row " + std::to_string(i) + "\n     got " + x[i] + "\nexpected " + y[i];
    }
    return "";
}

// Sets the window's sizes while alive; the defaults again afterwards.
class SizesScope {
public:
    explicit SizesScope(size_t piece_rows, size_t split_rows = 0, size_t range_rows = 0) {
        WindowSizes sizes;
        sizes.piece_rows = piece_rows;
        sizes.split_rows = split_rows;
        sizes.range_rows = range_rows;
        SetWindowSizesForTest(sizes);
    }
    ~SizesScope() { SetWindowSizesForTest(WindowSizes{}); }
    SizesScope(const SizesScope&) = delete;
    SizesScope& operator=(const SizesScope&) = delete;
};

// How to run one window. A size of 0 means the default.
struct Way {
    unsigned threads{1};
    size_t piece_rows{0};
    size_t morsels{40};
    uint32_t seed{1};
    size_t split_rows{0};
    size_t range_rows{0};
    bool spill_everything{false};
    bool squeezed{false};    // only the floors, and nothing may stay on them between the pipelines
    size_t block_rows{0};    // the most rows in a block of a piece on disk
    size_t floor_left{0};    // what others leave of each floor while the window is read; 0 is all of it
};

inline std::string NameOf(const Way& way) {
    std::string text = std::to_string(way.threads) + " threads, " + std::to_string(way.piece_rows) + " rows a piece";
    if (way.split_rows > 0) text += ", ranges of " + std::to_string(way.range_rows) + " past " + std::to_string(way.split_rows);
    if (way.spill_everything) text += ", everything spilled";
    if (way.squeezed) text += ", squeezed";
    if (way.block_rows > 0) text += ", blocks of " + std::to_string(way.block_rows);
    if (way.floor_left > 0) text += ", " + std::to_string(way.floor_left) + " bytes of floor left";
    return text;
}

// What run throws, as "code: text"; "" when it doesn't.
template <typename Fn>
inline std::string MessageOf(Fn&& run) {
    try {
        run();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + ": " + e.what();
    }
    return "";
}

// Rows of partitions of these sizes: id, p, then what make adds for the k-th row of partition p.
template <typename Make>
inline HandTable Partitioned(std::vector<VType> types, const std::vector<size_t>& sizes, Make make) {
    HandTable t;
    t.types = {kInt, kInt};
    t.types.insert(t.types.end(), types.begin(), types.end());
    int32_t id = 0;
    for (size_t p = 0; p < sizes.size(); ++p) {
        for (size_t k = 0; k < sizes[p]; ++k) {
            Row row{I(id), I(static_cast<int32_t>(p))};
            for (Value& v : make(p, k)) row.push_back(std::move(v));
            t.rows.push_back(std::move(row));
            ++id;
        }
    }
    return t;
}

// big, then `few` partitions of two rows and `few` of one.
inline std::vector<size_t> Sizes(size_t big, size_t few) {
    std::vector<size_t> sizes{big};
    sizes.insert(sizes.end(), few, 2);
    sizes.insert(sizes.end(), few, 1);
    return sizes;
}

const std::vector<HandKey> kById{{0, true, false}};

// Every kind of column an aggregate takes: id, p, o, then INTEGER, BIGINT, NUMERIC narrow
// and wide, DOUBLE, DATE, VARCHAR. With nulls, a third of the cells, a partition's first ones
// and all of partition 1's are NULL.
inline HandTable Aggregable(bool nulls) {
    std::mt19937_64 rng(7);
    return Partitioned({kInt, kInt, kBig, kMoney, kWide, kDouble, kDate, kStr}, {2100, 40, 9, 3, 1, 1}, [&rng, nulls](size_t p, size_t k) {
        const auto small = static_cast<int32_t>(rng() % 2000001) - 1000000;
        const auto big = static_cast<int64_t>((rng() >> 2) * (rng() % 4 == 0 ? ~uint64_t{0} : 3));  // unsigned, since it may wrap
        const __int128 wide = static_cast<__int128>(big) * 1000000007;
        Row row{I(small), B(big), S(test::hand::WriteNumeric(big / 100, 2)), S(test::hand::WriteNumeric(wide, 3)), D(small / 10.0), Value::MakeDate(small / 100),
                S("s" + std::to_string(small % 1000))};
        for (Value& v : row) {
            if (nulls && (p == 1 || k < 3 || rng() % 3 == 0)) v = Value();
        }
        row.insert(row.begin(), I(static_cast<int32_t>(k < 60 ? k * 2 / 3 : k / 7 * 7)));
        return row;
    });
}

// A row of every kind of value after id and p: o from order(p, k), then an INTEGER, NUMERIC narrow and wide,
// a DOUBLE, a VARCHAR, a distance and a count. One in seven is NULL, and a partition's first 150 counts are.
inline HandTable EveryKind(const std::vector<size_t>& sizes, const std::function<size_t(size_t, size_t)>& order) {
    std::mt19937_64 rng(31);
    return Partitioned({kInt, kInt, kMoney, kWide, kDouble, kStr, kInt, kInt}, sizes, [&](size_t p, size_t k) {
        const auto v = static_cast<int32_t>(rng() % 2001) - 1000;
        const auto far = static_cast<int32_t>(rng() % 6001) - 3000;
        Row row{I(v), S(test::hand::WriteNumeric(v * 37, 2)), S(test::hand::WriteNumeric((__int128{1} << 70) * v, 3)), D(std::ldexp(v / 3.0, static_cast<int>(rng() % 40))),
                S("s" + std::to_string(v % 100)), I(far), I(static_cast<int32_t>(3 + p % 5))};
        for (Value& cell : row) {
            if (rng() % 7 == 0) cell = Value();
        }
        if (k < 150) row.back() = Value();
        row.insert(row.begin(), I(static_cast<int32_t>(order(p, k))));
        return row;
    });
}

// Every function over EveryKind's columns, each aggregate running and whole.
inline std::vector<Call> EveryCall() {
    std::vector<Call> calls;
    for (const WindowFunc f : {WindowFunc::ROW_NUMBER, WindowFunc::RANK, WindowFunc::DENSE_RANK, WindowFunc::PERCENT_RANK, WindowFunc::CUME_DIST}) calls.push_back(Call{f, {}, 1});
    calls.push_back(Call{WindowFunc::NTILE, {9}, 1});
    for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD}) {
        calls.push_back(Call{f, {7}, 1});
        calls.push_back(Call{f, {3, 8}, 1, Func::COUNT, true});
    }
    calls.push_back(Call{WindowFunc::FIRST_VALUE, {7}, 1});
    calls.push_back(Call{WindowFunc::LAST_VALUE, {7}, 1});
    calls.push_back(Call{WindowFunc::NTH_VALUE, {7, 9}, 1});
    for (const size_t keys : {size_t{0}, size_t{1}}) {
        calls.push_back(Agg(Func::COUNT, {}, keys));
        calls.push_back(Agg(Func::COUNT, {3}, keys));
        for (const size_t c : {size_t{3}, size_t{4}, size_t{5}, size_t{6}}) calls.push_back(Agg(Func::SUM, {c}, keys));
        for (const size_t c : {size_t{5}, size_t{6}}) calls.push_back(Agg(Func::AVG, {c}, keys));
        for (const size_t c : {size_t{3}, size_t{5}, size_t{6}, size_t{7}}) {
            calls.push_back(Agg(Func::MIN, {c}, keys));
            calls.push_back(Agg(Func::MAX, {c}, keys));
        }
    }
    return calls;
}

// ---- Running one ----

// One pool for the binary; its threads wait between runs.
inline WorkerPool& Pool() {
    static WorkerPool pool(kPoolThreads);
    return pool;
}

// Lowers what finished state may keep on the floors while alive.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { SetKeptFloorBytesForTest(kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// Caps the rows in a block of a piece on disk while alive.
class BlockRowsScope {
public:
    explicit BlockRowsScope(size_t rows) { SetWindowBlockRowsForTest(rows); }
    ~BlockRowsScope() { SetWindowBlockRowsForTest(0); }
    BlockRowsScope(const BlockRowsScope&) = delete;
    BlockRowsScope& operator=(const BlockRowsScope&) = delete;
};

// A directory for one run's spills. When the run ends, well or not, nothing may be left in it.
class SpillDir {
public:
    SpillDir() {
        static std::atomic<int> next{0};
        path = (std::filesystem::temp_directory_path() / ("shilmandb_window_spill_" + std::to_string(::getpid()) + "_" + std::to_string(next++))).string();
        std::filesystem::remove_all(path);
    }
    ~SpillDir() {
        RemoveMadeDirectories(counters);
        EXPECT_FALSE(std::filesystem::exists(path)) << "a spill left something behind";
        std::filesystem::remove_all(path);
    }
    SpillDir(const SpillDir&) = delete;
    SpillDir& operator=(const SpillDir&) = delete;

    std::string path;
    SpillCounters counters;
};

// What a run did besides answering.
struct Seen : WindowInfo {
    uint64_t written{0};     // bytes spilled,
    uint64_t read{0};        // and read back
    uint64_t partitions{0};  // the query's own count
    size_t held{0};          // bytes counted between the two pipelines
};

// Takes each worker's floor but for `left` bytes while alive, as another breaker would.
class FloorHog {
public:
    FloorHog(MemoryBudget& budget, unsigned threads, size_t left) {
        for (unsigned w = 0; w < threads; ++w) {
            MemoryReservation& hog = taken_.emplace_back(&budget, w);
            taken_.emplace_back(&budget, w);  // a second one, so the floor goes out in small steps
            while (budget.FloorBytes(w) + left < kWorkerMinimumBytes) EXPECT_TRUE(hog.Grow(kFloorStepBytes));
        }
    }

private:
    std::deque<MemoryReservation> taken_;
};

// Runs the window through two pipelines, as a query would, its rows into out. between runs once the
// window has taken its rows. Everything counted, opened or made is gone after it, error or not.
inline void RunInto(const HandTable& t, const Window& w, const Way& way, Sink& out, Seen* seen = nullptr, MemoryBudget* budget = nullptr, const std::function<void()>& between = {}) {
    const SizesScope sizes(way.piece_rows, way.split_rows, way.range_rows);
    const BlockRowsScope blocks(way.block_rows);
    const KeptCapScope cap(way.squeezed ? 0 : kKeptFloorBytes);
    std::optional<MemoryBudget> floors;
    if (way.squeezed && budget == nullptr) budget = &floors.emplace(way.threads * kWorkerMinimumBytes, way.threads);
    SpillDir dir;
    struct GivenBack {
        const MemoryBudget* budget;
        ~GivenBack() {
            if (budget != nullptr) EXPECT_EQ(budget->HeldBytes(), 0u);
        }
    };
    const GivenBack given_back{budget};

    HandInput input(t, way.morsels, way.seed);
    auto made = MakeWindow(SpecOf(w, LayoutOf(t)));
    QueryContext ctx{nullptr, nullptr, way.threads, way.threads > 1 ? &Pool() : nullptr};
    ctx.budget = budget;
    ctx.spill = &dir.counters;
    ctx.temp_dir = &dir.path;
    ctx.spill_everything = way.spill_everything;
    Pipeline in{&input, {}, made.first.get(), {}};
    Pipeline read{made.second.get(), {}, &out, {0}};
    RunPipeline(in, ctx);
    const size_t held = budget != nullptr ? budget->HeldBytes() : 0;
    if (between) between();
    {
        std::optional<FloorHog> hog;
        if (way.floor_left > 0) hog.emplace(*budget, way.threads, way.floor_left);
        RunPipeline(read, ctx);
    }
    if (seen != nullptr) {
        static_cast<WindowInfo&>(*seen) = InspectWindow(*made.second);
        seen->written = dir.counters.bytes_written;
        seen->read = dir.counters.bytes_read;
        seen->partitions = dir.counters.partitions;
        seen->held = held;
    }
    if ((floors || way.spill_everything) && !t.rows.empty()) EXPECT_GT(dir.counters.bytes_written, 0u) << NameOf(way) << " didn't spill";
}

inline std::vector<Row> RunWindow(const HandTable& t, const Window& w, const Way& way, Seen* seen = nullptr, MemoryBudget* budget = nullptr, const std::function<void()>& between = {}) {
    Collect out;
    RunInto(t, w, way, out, seen, budget, between);
    return std::move(out.rows);
}

}  // namespace shilmandb::parallel::window_test
