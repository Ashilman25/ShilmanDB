#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/decimal.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/hash_aggregate.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/scan_source.hpp"
#include "executor/parallel/window.hpp"
#include "executor/parallel/window_walk.hpp"
#include "executor/parallel/worker_pool.hpp"
#include "parser/ast.hpp"
#include "storage/columnar/columnar_table.hpp"
#include "window_check.hpp"

namespace shilmandb::parallel {
namespace {

using Func = Aggregate::Func;
using test::HandCall;
using test::HandKey;
using test::WindowByHand;

constexpr unsigned kPoolThreads = 18;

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

Value I(int32_t v) { return Value(v); }
Value B(int64_t v) { return Value(v); }
Value D(double v) { return Value(v); }
Value S(const std::string& v) { return Value(v); }

// A NaN with this payload, so two of them differ in their bits.
double NaNOf(uint64_t payload) {
    const uint64_t bits = 0x7ff8000000000000ULL | payload;
    double d = 0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

bool IsNumeric(const VType& t) { return t.kind == Kind::DECIMAL; }

// Writes one cell. A NULL's slot gets a value no NULL should ever show.
void Put(Vector& v, uint32_t at, const Value& cell, uint32_t junk) {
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
Value Get(const Vector& v, uint32_t at) {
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

Call Agg(Func f, std::vector<size_t> args, size_t order_keys) {
    return Call{WindowFunc::AGGREGATE, std::move(args), order_keys, f};
}

struct Window {
    std::vector<size_t> partition;
    std::vector<HandKey> order;
    std::vector<Call> calls;
    std::vector<size_t> kept;
};

std::unique_ptr<Expression> RefTo(size_t c) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = "c" + std::to_string(c);
    ref->bound_index = static_cast<uint32_t>(c);
    return ref;
}

std::unique_ptr<CompiledExpr> Col(size_t c, const InputLayout& in) {
    return CompiledExpr::Compile(*RefTo(c), in);
}

// Column c behind a CASE that gives it back unchanged, never read in place.
std::unique_ptr<CompiledExpr> SameValue(size_t c, const InputLayout& in) {
    auto always = std::make_unique<BinaryOp>();
    always->op = BinaryOp::Op::EQ;
    always->left = RefTo(0);
    always->right = RefTo(0);
    CaseExpression pick;
    pick.when_clauses.emplace_back(std::move(always), RefTo(c));
    pick.else_clause = RefTo(c);
    return CompiledExpr::Compile(pick, in);
}

std::unique_ptr<CompiledExpr> Number(int32_t v, const InputLayout& in) {
    Literal literal;
    literal.value = Value(v);
    return CompiledExpr::Compile(literal, in);
}

// A slot is nullable when its column holds a NULL.
InputLayout LayoutOf(const HandTable& t) {
    InputLayout in;
    in.slot_types = t.types;
    for (size_t c = 0; c < t.types.size(); ++c) {
        in.slot_of_column.push_back(static_cast<int>(c));
        in.slot_precision.push_back(IsNumeric(t.types[c]) ? (t.types[c].wide ? 38 : 15) : 0);
        in.slot_nullable.push_back(std::any_of(t.rows.begin(), t.rows.end(), [c](const Row& r) { return r[c].IsNull(); }) ? 1 : 0);
    }
    return in;
}

WindowSpec SpecOf(const Window& w, const InputLayout& in) {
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
std::vector<Row> ByHand(const HandTable& t, const Window& w) {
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
std::string CellText(const Value& v, bool nan_bits) {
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
std::vector<std::string> Texts(const std::vector<Row>& rows, size_t kept) {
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
std::string Difference(const std::vector<Row>& got, const std::vector<Row>& want, size_t kept) {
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
};

std::string NameOf(const Way& way) {
    std::string text = std::to_string(way.threads) + " threads, " + std::to_string(way.piece_rows) + " rows a piece";
    if (way.split_rows > 0) text += ", ranges of " + std::to_string(way.range_rows) + " past " + std::to_string(way.split_rows);
    return text;
}

// What run throws, as "code: text"; "" when it doesn't.
template <typename Fn>
std::string MessageOf(Fn&& run) {
    try {
        run();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + ": " + e.what();
    }
    return "";
}

// The last three cut big pieces into ranges; the last one also leaves small pieces whole beside them.
const Way kWays[] = {{1, 0, 3, 1}, {1, 64, 40, 2}, {2, 64, 40, 3}, {18, 0, 40, 4}, {18, 64, 40, 5}, {2, 0, 40, 6, 1000, 100}, {18, 0, 40, 7, 500, 77}, {18, 64, 40, 8, 100, 33}};

class ParallelWindowTest : public ::testing::Test {
protected:
    // One pool for the binary; its threads wait between runs.
    static WorkerPool& Pool() {
        static WorkerPool pool(kPoolThreads);
        return pool;
    }

    // Runs the window through two pipelines, as a query would, and returns its rows.
    static std::vector<Row> Run(const HandTable& t, const Window& w, const Way& way, WindowInfo* info = nullptr, MemoryBudget* budget = nullptr) {
        SizesScope sizes(way.piece_rows, way.split_rows, way.range_rows);
        HandInput input(t, way.morsels, way.seed);
        auto made = MakeWindow(SpecOf(w, LayoutOf(t)));
        Collect out;
        QueryContext ctx{nullptr, nullptr, way.threads, way.threads > 1 ? &Pool() : nullptr};
        ctx.budget = budget;
        Pipeline in{&input, {}, made.first.get(), {}};
        Pipeline read{made.second.get(), {}, &out, {0}};
        RunPipeline(in, ctx);
        RunPipeline(read, ctx);
        if (info != nullptr) *info = InspectWindow(*made.second);
        return std::move(out.rows);
    }

    // The window gives the rows worked out by hand, every way.
    static void ExpectByHand(const HandTable& t, const Window& w) {
        const std::vector<Row> want = ByHand(t, w);
        for (const Way& way : kWays) {
            EXPECT_EQ(Difference(Run(t, w, way), want, w.kept.size()), "") << NameOf(way);
        }
    }

    // The window answers as one worker does with whole pieces, to the last bit, and each way cuts something.
    static void ExpectAsUncut(const HandTable& t, const Window& w, const std::vector<Way>& ways) {
        const auto bits = [](const std::vector<Row>& rows) { return Texts(rows, rows.empty() ? 0 : rows[0].size()); };
        const std::vector<std::string> want = bits(Run(t, w, Way{1}));
        ASSERT_EQ(want.size(), t.rows.size());
        for (const Way& way : ways) {
            WindowInfo info;
            const std::vector<std::string> got = bits(Run(t, w, way, &info));
            EXPECT_GT(info.ranges, 1u) << NameOf(way);
            ASSERT_EQ(got.size(), want.size()) << NameOf(way);
            const auto differ = std::mismatch(got.begin(), got.end(), want.begin());
            EXPECT_TRUE(differ.first == got.end()) << NameOf(way) << "\n     got " << *differ.first << "\nexpected " << *differ.second;
        }
    }

    // One call's answers in the order of the ids kept as column 0, the same every way.
    // flag asks for the last column, the call's flag.
    static std::vector<Value> Answers(const HandTable& t, const Window& w, bool flag = false) {
        std::vector<Value> first;
        for (const Way& way : kWays) {
            std::vector<Row> rows = Run(t, w, way);
            std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a[0].integer_ < b[0].integer_; });
            std::vector<Value> answers;
            for (const Row& row : rows) answers.push_back(flag ? row.back() : row[w.kept.size()]);
            if (first.empty()) first = answers;
            EXPECT_EQ(TextOf(answers), TextOf(first)) << NameOf(way);
        }
        return first;
    }

    // Answers as one line, for comparing with a written one.
    static std::string TextOf(const std::vector<Value>& answers) {
        std::string text;
        for (const Value& v : answers) text += (text.empty() ? "" : " ") + (v.IsNull() ? "NULL" : v.ToString());
        return text;
    }

    // What the window throws, as "code: text"; "" when it answers.
    static std::string ErrorOf(const HandTable& t, const Window& w, const Way& way = Way{}, MemoryBudget* budget = nullptr) {
        return MessageOf([&] { (void)Run(t, w, way, nullptr, budget); });
    }
};

// Rows of partitions of these sizes: id, p, then what make adds for the k-th row of partition p.
template <typename Make>
HandTable Partitioned(std::vector<VType> types, const std::vector<size_t>& sizes, Make make) {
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
std::vector<size_t> Sizes(size_t big, size_t few) {
    std::vector<size_t> sizes{big};
    sizes.insert(sizes.end(), few, 2);
    sizes.insert(sizes.end(), few, 1);
    return sizes;
}

const std::vector<HandKey> kById{{0, true, false}};

// ---- Each function against the plain definition ----

TEST_F(ParallelWindowTest, RankingFunctions) {
    // o ties half the rows in twos, o2 parts some of those.
    const HandTable t = Partitioned({kInt, kInt, kInt}, Sizes(5000, 300), [](size_t p, size_t k) {
        const size_t o = k % 4 == 1 ? k - 1 : k;
        return Row{I(static_cast<int32_t>(o)), I(static_cast<int32_t>(k % 8 < 4 ? 0 : k)), I(static_cast<int32_t>(1 + p % 7))};
    });
    Window w{{1}, {{2, true, false}, {3, false, false}}, {}, {0, 1, 2}};
    for (const size_t keys : {size_t{0}, size_t{1}, size_t{2}}) {
        for (const WindowFunc f : {WindowFunc::ROW_NUMBER, WindowFunc::RANK, WindowFunc::DENSE_RANK, WindowFunc::PERCENT_RANK, WindowFunc::CUME_DIST}) {
            w.calls.push_back(Call{f, {}, keys});
        }
    }
    w.calls.push_back(Call{WindowFunc::NTILE, {4}, 1});
    ExpectByHand(t, w);

    w.partition.clear();
    ExpectByHand(t, w);
}

TEST_F(ParallelWindowTest, NtileEdges) {
    const auto ntile = [](const HandTable& t, std::vector<HandKey> order) {
        return TextOf(Answers(t, Window{{}, std::move(order), {Call{WindowFunc::NTILE, {1}, 1}}, {0}}));
    };
    const auto numbered = [](size_t n, const Value& buckets) {
        HandTable t{{kInt, kInt}, {}};
        for (size_t i = 0; i < n; ++i) t.rows.push_back({I(static_cast<int32_t>(i + 1)), buckets});
        return t;
    };
    // Bigger buckets first; one row a bucket when the rows run out; ties are split.
    EXPECT_EQ(ntile(numbered(10, I(3)), kById), "1 1 1 1 2 2 2 3 3 3");
    EXPECT_EQ(ntile(numbered(10, I(4)), kById), "1 1 1 2 2 2 3 3 4 4");
    EXPECT_EQ(ntile(numbered(3, I(100)), kById), "1 2 3");
    EXPECT_EQ(ntile(numbered(3, I(1)), kById), "1 1 1");
    EXPECT_EQ(ntile(numbered(4, I(2)), {{1, true, false}}), "1 1 2 2");
    EXPECT_EQ(ntile(numbered(3, I(std::numeric_limits<int32_t>::max())), kById), "1 2 3");
    EXPECT_EQ(ntile(numbered(3, kNull), kById), "NULL NULL NULL");

    // A column is read on the first row alone, or on the first row where it isn't NULL.
    EXPECT_EQ(ntile({{kInt, kInt}, {{I(6), I(1)}, {I(7), I(2)}, {I(8), I(2)}}}, {{0, false, false}}), "2 1 1");
    EXPECT_EQ(ntile({{kInt, kInt}, {{I(1), I(5)}, {I(2), I(7)}, {I(3), kNull}, {I(4), I(2)}, {I(5), I(9)}, {I(13), I(4)}}}, {{1, true, true}}), "1 2 NULL 1 2 1");
    EXPECT_EQ(ntile({{kInt, kInt}, {{I(1), I(1)}, {I(2), I(0)}, {I(3), I(-3)}}}, kById), "1 1 1");

    for (const int32_t bad : {0, -1}) {
        const Window w{{}, kById, {Call{WindowFunc::NTILE, {1}, 1}}, {0}};
        EXPECT_EQ(ErrorOf(numbered(5, I(bad)), w), "22014: argument of ntile must be greater than zero");
        EXPECT_EQ(ErrorOf(numbered(5, I(bad)), w, Way{18, 2}), "22014: argument of ntile must be greater than zero");
        EXPECT_EQ(ErrorOf(numbered(0, I(bad)), w), "");
    }

    // The first rows' NULLs, and buckets that end at a batch's edge or past it.
    const HandTable t = Partitioned({kInt}, {5000, 2048, 4096, 3, 1}, [](size_t p, size_t k) {
        const bool null = p == 0 && k < 2100;
        return Row{null ? kNull : I(static_cast<int32_t>(p == 2 ? 2 : 7 + p))};
    });
    ExpectByHand(t, Window{{1}, kById, {Call{WindowFunc::NTILE, {2}, 1}, Call{WindowFunc::NTILE, {2}, 0, Func::COUNT, false, true}}, {0}});
}

// ids 1 to 5 and 13 of the first partition the recorded answers below come from.
HandTable SixRows() {
    return {{kInt, kInt}, {{I(1), I(5)}, {I(2), I(7)}, {I(3), kNull}, {I(4), I(2)}, {I(5), I(9)}, {I(13), I(4)}}};
}

TEST_F(ParallelWindowTest, LagAndLead) {
    // Postgres's answers over the six rows; column 2 is the offset.
    const auto six = [](WindowFunc f, const Value& offset, bool flag = false) {
        HandTable t = SixRows();
        t.types.push_back(kInt);
        for (Row& row : t.rows) row.push_back(offset);
        return TextOf(Answers(t, Window{{}, kById, {Call{f, {1, 2}, 1, Func::COUNT, true}}, {0}}, flag));
    };
    constexpr int32_t kMost = std::numeric_limits<int32_t>::max();
    constexpr int32_t kLeast = std::numeric_limits<int32_t>::min();
    EXPECT_EQ(six(WindowFunc::LAG, I(1)), "NULL 5 7 NULL 2 9");
    EXPECT_EQ(six(WindowFunc::LEAD, I(1)), "7 NULL 2 9 4 NULL");
    EXPECT_EQ(six(WindowFunc::LAG, I(0)), "5 7 NULL 2 9 4");
    EXPECT_EQ(six(WindowFunc::LEAD, I(0)), "5 7 NULL 2 9 4");
    EXPECT_EQ(six(WindowFunc::LAG, I(-1)), "7 NULL 2 9 4 NULL");
    EXPECT_EQ(six(WindowFunc::LEAD, I(-1)), "NULL 5 7 NULL 2 9");
    EXPECT_EQ(six(WindowFunc::LAG, kNull), "NULL NULL NULL NULL NULL NULL");
    // The default is for a row that isn't there: never for a NULL offset, nor for a NULL found.
    EXPECT_EQ(six(WindowFunc::LAG, I(1), true), "1 0 0 0 0 0");
    EXPECT_EQ(six(WindowFunc::LEAD, I(-1), true), "1 0 0 0 0 0");
    EXPECT_EQ(six(WindowFunc::LAG, I(0), true), "0 0 0 0 0 0");
    EXPECT_EQ(six(WindowFunc::LAG, kNull, true), "0 0 0 0 0 0");
    EXPECT_EQ(six(WindowFunc::LAG, I(100), true), "1 1 1 1 1 1");
    for (const int32_t far : {kMost, kLeast}) {
        for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD}) {
            EXPECT_EQ(six(f, I(far)), "NULL NULL NULL NULL NULL NULL") << far;
            EXPECT_EQ(six(f, I(far), true), "1 1 1 1 1 1") << far;
        }
    }

    // Bigger partitions, over a NOT NULL value, one with NULLs and a string.
    std::mt19937 rng(5);
    const HandTable t = Partitioned({kInt, kInt, kStr, kInt, kInt, kInt, kInt, kInt, kInt}, Sizes(5000, 100), [&rng](size_t, size_t k) {
        const auto v = static_cast<int32_t>(rng() % 100000);
        const auto at = static_cast<int32_t>(rng() % 9);
        return Row{I(v), k % 5 == 2 ? kNull : I(v), k % 7 == 3 ? kNull : S("word " + std::to_string(v)), I(0), I(3), I(-1), I(2500), kNull,
                   at == 0 ? kNull : I(at - 4)};
    });
    Window w{{1}, kById, {}, {0, 2}};
    for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD}) {
        for (const size_t value : {size_t{2}, size_t{3}, size_t{4}}) {
            w.calls.push_back(Call{f, {value}, 1, Func::COUNT, true});
            for (size_t offset = 5; offset < 11; ++offset) w.calls.push_back(Call{f, {value, offset}, 1, Func::COUNT, true});
        }
        w.calls.push_back(Call{f, {3, 6}, 0, Func::COUNT, true, true});
        w.calls.push_back(Call{f, {4, 6}, 0, Func::COUNT, false, false, 3});
    }
    ExpectByHand(t, w);
}

TEST_F(ParallelWindowTest, ValuesOfTheFrame) {
    // Postgres's answers over partition 1 of the recorded table, whose order column ties 1 and 2.
    HandTable six{{kInt, kInt, kInt, kInt}, {}};
    const Value o[] = {I(10), I(10), I(20), I(30), kNull, kNull};
    for (size_t i = 0; i < 6; ++i) six.rows.push_back({SixRows().rows[i][0], SixRows().rows[i][1], o[i], I(2)});
    const auto over = [&six](WindowFunc f, std::vector<size_t> args, size_t keys) {
        return TextOf(Answers(six, Window{{}, {{2, true, false}}, {Call{f, std::move(args), keys}}, {0}}));
    };
    EXPECT_EQ(over(WindowFunc::LAST_VALUE, {0}, 1), "2 2 3 4 13 13");
    EXPECT_EQ(over(WindowFunc::LAST_VALUE, {0}, 0), "13 13 13 13 13 13");
    EXPECT_EQ(over(WindowFunc::FIRST_VALUE, {0}, 1), "1 1 1 1 1 1");
    EXPECT_EQ(over(WindowFunc::NTH_VALUE, {1, 3}, 1), "7 7 7 7 7 7");

    std::mt19937 rng(6);
    const HandTable t = Partitioned({kInt, kInt, kStr, kInt, kInt, kInt, kInt, kInt}, Sizes(5000, 200), [&rng](size_t, size_t k) {
        const auto v = static_cast<int32_t>(rng() % 100000);
        const auto at = static_cast<int32_t>(rng() % 50);
        return Row{I(static_cast<int32_t>(k / 3)), k % 4 == 0 ? kNull : I(v), S("value " + std::to_string(v)), I(1), I(2), I(100000), kNull, at == 0 ? kNull : I(at)};
    });
    Window w{{1}, {{2, false, false}}, {}, {0}};
    for (const size_t keys : {size_t{0}, size_t{1}}) {
        for (const size_t value : {size_t{0}, size_t{3}, size_t{4}}) {
            w.calls.push_back(Call{WindowFunc::FIRST_VALUE, {value}, keys});
            w.calls.push_back(Call{WindowFunc::LAST_VALUE, {value}, keys});
            for (size_t n = 5; n < 10; ++n) w.calls.push_back(Call{WindowFunc::NTH_VALUE, {value, n}, keys});
        }
    }
    ExpectByHand(t, w);

    // One row's 0 is enough, and no row at all isn't.
    HandTable zero{{kInt, kInt}, {{I(1), I(1)}, {I(2), kNull}, {I(3), I(0)}}};
    const Window nth{{}, kById, {Call{WindowFunc::NTH_VALUE, {0, 1}, 1}}, {0}};
    EXPECT_EQ(ErrorOf(zero, nth), "22016: argument of nth_value must be greater than zero");
    zero.rows[2][1] = I(-1);
    EXPECT_EQ(ErrorOf(zero, nth), "22016: argument of nth_value must be greater than zero");
    zero.rows[2][1] = I(std::numeric_limits<int32_t>::max());
    EXPECT_EQ(TextOf(Answers(zero, nth)), "1 NULL NULL");
    zero.rows.clear();
    EXPECT_EQ(ErrorOf(zero, nth), "");
}

// Every kind of column an aggregate takes: id, p, o, then INTEGER, BIGINT, NUMERIC narrow
// and wide, DOUBLE, DATE, VARCHAR. With nulls, a third of the cells, a partition's first ones
// and all of partition 1's are NULL.
HandTable Aggregable(bool nulls) {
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

TEST_F(ParallelWindowTest, RunningAndWholeAggregates) {
    for (const bool nulls : {false, true}) {
        SCOPED_TRACE(nulls ? "with NULLs" : "no NULLs");
        const HandTable t = Aggregable(nulls);
        Window w{{1}, {{2, true, false}}, {}, {0}};
        for (const size_t keys : {size_t{0}, size_t{1}}) {
            w.calls.push_back(Agg(Func::COUNT, {}, keys));
            for (size_t c = 3; c < 10; ++c) {
                w.calls.push_back(Agg(Func::COUNT, {c}, keys));
                w.calls.push_back(Agg(Func::MIN, {c}, keys));
                w.calls.push_back(Agg(Func::MAX, {c}, keys));
                if (c >= 8) continue;
                w.calls.push_back(Agg(Func::SUM, {c}, keys));
                w.calls.push_back(Agg(Func::AVG, {c}, keys));
            }
            Call computed = Agg(Func::SUM, {5}, keys);
            computed.computed = true;
            w.calls.push_back(computed);
        }
        ExpectByHand(t, w);
    }
}

// ---- Ties, NULLs and NaNs ----

TEST_F(ParallelWindowTest, KeysThatTie) {
    // Two NaNs, the two zeros and NULL, among plain numbers.
    const Value doubles[] = {D(NaNOf(1)), D(NaNOf(2)), D(-NaNOf(3)), D(-0.0), D(0.0), kNull, D(1.5), D(-2.5), D(std::numeric_limits<double>::infinity())};
    std::mt19937 rng(8);
    const HandTable t = Partitioned({kDouble, kDouble, kStr, kInt, kWide}, {3000}, [&](size_t, size_t k) {
        const auto pick = [&rng](int32_t n) { return static_cast<int32_t>(rng() % static_cast<uint32_t>(n)); };
        const int32_t s = pick(4);
        const int32_t i = pick(5);
        const int32_t w = pick(5);
        return Row{doubles[rng() % 9], doubles[rng() % 9], s == 0 ? kNull : S(s == 1 ? "" : "k" + std::to_string(s)), i == 0 ? kNull : I(i - 2),
                   w == 0 ? kNull : S(test::hand::WriteNumeric((__int128{1} << 90) * (w - 2), 3)), };
    });
    const auto calls = [](size_t keys) {
        return std::vector<Call>{Call{WindowFunc::ROW_NUMBER, {}, keys}, Call{WindowFunc::RANK, {}, keys}, Call{WindowFunc::DENSE_RANK, {}, keys}, Call{WindowFunc::CUME_DIST, {}, keys},
                                 Agg(Func::COUNT, {}, keys), Call{WindowFunc::LAST_VALUE, {0}, keys}, Agg(Func::SUM, {0}, keys), Agg(Func::MAX, {2}, keys)};
    };
    for (const bool ascending : {true, false}) {
        for (const bool nulls_first : {true, false}) {
            SCOPED_TRACE(std::string(ascending ? "ascending" : "descending") + (nulls_first ? ", NULLs first" : ", NULLs last"));
            // The kept doubles come up with the bits they went in with, whatever their keys tie with.
            ExpectByHand(t, Window{{2}, {{3, ascending, nulls_first}}, calls(1), {0, 2, 3}});
            ExpectByHand(t, Window{{4, 5}, {{6, ascending, nulls_first}, {2, !ascending, nulls_first}}, calls(1), {0, 2}});
            ExpectByHand(t, Window{{}, {{4, ascending, nulls_first}, {5, ascending, !nulls_first}, {3, ascending, nulls_first}}, calls(3), {0, 3}});
        }
    }

    // The same by hand: three partitions, one of the NaNs, one of the zeros, one of the NULLs.
    HandTable few{{kInt, kDouble}, {{I(1), D(NaNOf(1))}, {I(2), D(-NaNOf(2))}, {I(3), D(-0.0)}, {I(4), D(0.0)}, {I(5), kNull}, {I(6), kNull}, {I(7), D(NaNOf(9))}}};
    EXPECT_EQ(TextOf(Answers(few, Window{{1}, {}, {Agg(Func::COUNT, {}, 0)}, {0}})), "3 3 2 2 2 2 3");
    EXPECT_EQ(TextOf(Answers(few, Window{{}, {{1, true, false}}, {Call{WindowFunc::RANK, {}, 1}}, {0}})), "3 3 1 1 6 6 3");
    EXPECT_EQ(TextOf(Answers(few, Window{{}, {{1, false, true}}, {Call{WindowFunc::RANK, {}, 1}}, {0}})), "3 3 6 6 1 1 3");
    EXPECT_EQ(TextOf(Answers(few, Window{{}, {{1, true, true}}, {Call{WindowFunc::LAST_VALUE, {0}, 1}}, {0}})), "7 7 4 4 6 6 7");
}

TEST_F(ParallelWindowTest, TiesCrossBatches) {
    // A tie group of 5,000 rows from row 1,000 on, one that ends at a batch's edge,
    // and a partition that starts inside a batch.
    const HandTable t = Partitioned({kInt, kInt, kStr, kInt}, {8192, 5000, 1, 3000}, [](size_t p, size_t k) {
        size_t o = k;
        if (p == 0) o = k < 1000 ? k / 2 : (k < 6000 ? 1000 : (k < 6144 ? 6000 : k / 16 * 16));
        if (p == 1) o = 0;
        if (p == 3) o = k / 5;
        return Row{I(static_cast<int32_t>(o)), k % 11 == 0 ? kNull : I(static_cast<int32_t>(k)), S("t" + std::to_string(k % 97)), I(1500)};
    });
    Window w{{1}, {{2, true, false}}, {}, {0}};
    for (const WindowFunc f : {WindowFunc::ROW_NUMBER, WindowFunc::RANK, WindowFunc::DENSE_RANK, WindowFunc::PERCENT_RANK, WindowFunc::CUME_DIST}) w.calls.push_back(Call{f, {}, 1});
    for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD, WindowFunc::FIRST_VALUE, WindowFunc::LAST_VALUE}) w.calls.push_back(Call{f, {3}, 1});
    w.calls.push_back(Call{WindowFunc::NTH_VALUE, {3, 5}, 1});
    for (const Func f : {Func::COUNT, Func::SUM, Func::AVG, Func::MIN, Func::MAX}) w.calls.push_back(Agg(f, {3}, 1));
    w.calls.push_back(Agg(Func::MIN, {4}, 1));
    w.calls.push_back(Agg(Func::MAX, {4}, 1));
    ExpectByHand(t, w);
}

TEST_F(ParallelWindowTest, StringsOutliveTheirBatch) {
    const HandTable t = Partitioned({kStr, kStr, kStr}, {2500, 300, 20, 1}, [](size_t p, size_t k) {
        const std::string pad(k % 40, static_cast<char>('a' + k % 26));
        return Row{S("partition " + std::to_string(p)), k % 9 == 0 ? kNull : S(pad + std::to_string(k / 20)), S("handed up " + std::to_string(k) + pad)};
    });
    Window w{{2}, {{3, false, true}}, {}, {4, 2, 0}};
    for (const size_t keys : {size_t{0}, size_t{1}}) {
        for (const size_t value : {size_t{3}, size_t{4}}) {
            for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD, WindowFunc::FIRST_VALUE, WindowFunc::LAST_VALUE}) w.calls.push_back(Call{f, {value}, keys});
            w.calls.push_back(Agg(Func::MIN, {value}, keys));
            w.calls.push_back(Agg(Func::MAX, {value}, keys));
        }
    }
    ExpectByHand(t, w);
}

// ---- Nothing to hold on to ----

TEST_F(ParallelWindowTest, NothingToHold) {
    for (const size_t n : {size_t{0}, size_t{1}, size_t{100000}}) {
        // No column at all, then one nobody reads.
        for (const bool column : {false, true}) {
            HandTable t{column ? std::vector<VType>{kInt} : std::vector<VType>{}, std::vector<Row>(n, column ? Row{I(4)} : Row{})};
            const Window w{{}, {}, {Agg(Func::COUNT, {}, 0), Call{WindowFunc::RANK, {}, 0}}, {}};
            for (const Way& way : kWays) {
                WindowInfo info;
                const std::vector<Row> rows = Run(t, w, way, &info);
                ASSERT_EQ(rows.size(), n);
                for (const Row& row : rows) {
                    ASSERT_EQ(row.size(), 2u);
                    ASSERT_EQ(row[0].bigint_, static_cast<int64_t>(n));
                    ASSERT_EQ(row[1].bigint_, 1);
                }
                EXPECT_EQ(info.pieces, n == 0 ? 0u : 1u);
            }
        }
    }
    // row_number still counts to the end.
    const HandTable t{{}, std::vector<Row>(5000)};
    std::vector<Row> rows = Run(t, Window{{}, {}, {Call{WindowFunc::ROW_NUMBER, {}, 0}}, {}}, Way{18});
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a[0].bigint_ < b[0].bigint_; });
    ASSERT_EQ(rows.size(), 5000u);
    for (size_t i = 0; i < rows.size(); ++i) ASSERT_EQ(rows[i][0].bigint_, static_cast<int64_t>(i + 1));
}

TEST_F(ParallelWindowTest, StaleNullsAreCleared) {
    // Every answer of the first batch is NULL and none of the second's; x is NULL in the first batch.
    HandTable t{{kInt, kInt, kStr, kInt}, {}};
    for (int32_t i = 0; i < 4096; ++i) t.rows.push_back({I(i), i < 2048 ? kNull : I(i), i < 2048 ? kNull : S("s" + std::to_string(i)), I(2048)});
    Window w{{}, kById, {}, {0, 1, 2}};
    w.calls = {Call{WindowFunc::LAG, {0, 3}, 1, Func::COUNT, true}, Agg(Func::SUM, {1}, 1), Agg(Func::AVG, {1}, 1), Agg(Func::MAX, {1}, 1), Agg(Func::MIN, {2}, 1),
               Call{WindowFunc::LAST_VALUE, {2}, 1}, Call{WindowFunc::NTILE, {1}, 1}, Agg(Func::COUNT, {1}, 1), Call{WindowFunc::RANK, {}, 1}, Agg(Func::SUM, {0}, 1)};

    HandInput input(t, 1, 1);
    const WindowSpec spec = SpecOf(w, LayoutOf(t));
    std::vector<bool> may_be_null(w.kept.size(), true);
    may_be_null[0] = false;
    for (const WindowCallSpec& call : spec.calls) {
        may_be_null.push_back(WindowMayBeNull(call));
        if (call.flags_default) may_be_null.push_back(false);
    }
    auto made = MakeWindow(SpecOf(w, LayoutOf(t)));
    QueryContext ctx{nullptr, nullptr};
    Collect ignored;
    Pipeline in{&input, {}, made.first.get(), {}};
    RunPipeline(in, ctx);
    made.second->Prepare(ctx);
    ASSERT_EQ(made.second->MorselCount(), 1u);
    auto local = made.second->MakeLocal();
    made.second->StartMorsel(0, *local);
    Batch out;
    for (int b = 0; b < 2; ++b) {
        ASSERT_TRUE(made.second->NextBatch(*local, out));
        ASSERT_EQ(out.Active(), 2048u);
        ASSERT_EQ(out.slots.size(), may_be_null.size());
        for (size_t c = 0; c < out.slots.size(); ++c) {
            if (!may_be_null[c]) EXPECT_FALSE(out.slots[c].HasNulls()) << "batch " << b << ", column " << c;
            for (uint32_t i = 0; i < 2048; ++i) ASSERT_EQ(out.slots[c].IsNullAt(i), b == 0 && may_be_null[c]) << "batch " << b << ", column " << c << ", row " << i;
        }
    }
    EXPECT_FALSE(made.second->NextBatch(*local, out));
}

// ---- The same answer every run ----

TEST_F(ParallelWindowTest, SameAnswerEveryRun) {
    // Few keys and few values, so most ties are broken by a value or not at all.
    HandTable t{{kInt, kInt, kStr, kDouble}, {}};
    std::mt19937 rng(9);
    for (int i = 0; i < 6000; ++i) {
        t.rows.push_back({I(static_cast<int32_t>(rng() % 7)), I(static_cast<int32_t>(rng() % 50)), S("v" + std::to_string(rng() % 300)),
                          rng() % 3 == 0 ? D(rng() % 2 == 0 ? -0.0 : 0.0) : D(rng() % 2 == 0 ? NaNOf(1) : NaNOf(2))});
    }
    const std::vector<Window> windows = {
        // Ties go by the kept columns.
        {{0}, {{1, true, false}}, {Call{WindowFunc::ROW_NUMBER, {}, 1}, Call{WindowFunc::NTILE, {1}, 1, Func::COUNT, false, false, 9}}, {0, 1, 2, 3}},
        // Only the argument tells tied rows apart, and nobody hands it up.
        {{0}, {{1, true, false}}, {Call{WindowFunc::LAG, {2}, 1}, Call{WindowFunc::FIRST_VALUE, {2}, 1}}, {0, 1}},
        {{0}, {{1, false, false}}, {Call{WindowFunc::LAG, {2}, 1, Func::COUNT, false, true}, Call{WindowFunc::FIRST_VALUE, {2}, 1, Func::COUNT, false, true}}, {0, 1}},
        {{}, {{1, true, false}}, {Call{WindowFunc::LAG, {3}, 1}, Call{WindowFunc::LAST_VALUE, {2}, 1}}, {1}},
        // A sum of doubles depends on the order they're added in.
        {{0}, {{1, true, false}}, {Agg(Func::SUM, {4}, 1), Agg(Func::AVG, {4}, 0)}, {0, 1}},
    };
    t.types.push_back(kDouble);
    for (Row& row : t.rows) row.push_back(D(std::ldexp(1.0 / static_cast<double>(1 + rng() % 1000), static_cast<int>(rng() % 60))));
    for (size_t at = 0; at < windows.size(); ++at) {
        const Window& w = windows[at];
        // Two NaNs are told apart here: a lag that swaps them has moved.
        const auto bits = [&w](const std::vector<Row>& rows) { return Texts(rows, rows.empty() ? 0 : w.kept.size() + w.calls.size()); };
        const std::vector<std::string> first = bits(Run(t, w, Way{1}));
        ASSERT_EQ(first.size(), t.rows.size());
        for (uint32_t run = 0; run < 5; ++run) {
            EXPECT_TRUE(bits(Run(t, w, Way{1, run % 2 == 0 ? size_t{0} : size_t{100}, 40, 10 + run})) == first) << "window " << at << ", run " << run << ", 1 thread";
            EXPECT_TRUE(bits(Run(t, w, Way{18, run % 2 == 0 ? size_t{0} : size_t{100}, 40, 20 + run})) == first) << "window " << at << ", run " << run << ", 18 threads";
        }
    }
}

// ---- Pieces ----

TEST_F(ParallelWindowTest, PiecesHoldAboutAsManyRowsAsAsked) {
    const HandTable t = Partitioned({}, std::vector<size_t>(2000, 5), [](size_t, size_t) { return Row{}; });
    const Window by_p{{1}, kById, {Call{WindowFunc::ROW_NUMBER, {}, 1}}, {0}};
    WindowInfo info;
    (void)Run(t, by_p, Way{2, 0}, &info);
    EXPECT_EQ(info.pieces, 1u);  // 10,000 rows fit one
    (void)Run(t, by_p, Way{2, 1000}, &info);
    EXPECT_EQ(info.pieces, 16u);
    (void)Run(t, by_p, Way{2, 1}, &info);
    EXPECT_GT(info.pieces, 512u);  // at most 1,024, a few of them empty
    EXPECT_LE(info.pieces, kMaxWindowPieces);
    EXPECT_EQ(info.ranges, 0u);
    EXPECT_EQ(info.spilled_partitions, 0u);

    // Without a partition key every row belongs together.
    (void)Run(t, Window{{}, kById, {Call{WindowFunc::ROW_NUMBER, {}, 1}}, {0}}, Way{18, 1}, &info);
    EXPECT_EQ(info.pieces, 1u);
}

TEST_F(ParallelWindowTest, KeptBytesAreCounted) {
    const std::string refused = "XX000: the window doesn't fit in the memory limit";
    const HandTable t = Partitioned({kStr}, std::vector<size_t>(100, 500), [](size_t, size_t k) { return Row{S(std::string(200, static_cast<char>('a' + k % 26)))}; });
    const Window w{{1}, kById, {Call{WindowFunc::LAG, {2}, 1}}, {0, 2}};
    {
        // 50,000 rows of 200 string bytes don't fit one worker's 8 MiB.
        MemoryBudget budget(kWorkerMinimumBytes, 1);
        EXPECT_EQ(ErrorOf(t, w, Way{1}, &budget), refused);
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    for (const unsigned threads : {1u, 18u}) {
        MemoryBudget budget(threads * kWorkerMinimumBytes + (size_t{128} << 20), threads);
        EXPECT_EQ(Difference(Run(t, w, Way{threads, 1000}, nullptr, &budget), ByHand(t, w), 2), "");
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    {
        // No strings: two keys and three kept columns of 8 bytes, a hash of 8, a row number of 4, and
        // a NULL flag for the column that has one, as a key and as kept. The first batch past 8 MiB
        // is refused, so a single byte a row left out would let another one in.
        const HandTable ints{{kInt, kInt, kInt}, {{I(0), I(0), kNull}}};
        MemoryBudget budget(kWorkerMinimumBytes, 1);
        auto made = MakeWindow(SpecOf(Window{{0}, {{2, true, false}}, {Call{WindowFunc::LAG, {2}, 1}}, {0, 1, 2}}, LayoutOf(ints)));
        QueryContext ctx{nullptr, nullptr};
        ctx.budget = &budget;
        auto local = made.first->MakeWorkerLocal(ctx, 0);
        Batch in;
        ShapeBatch(in, ints.types);
        in.Reset(kBatchSize);
        in.slots[2].MutableNulls()[5] = 1;
        constexpr size_t kRowBytes = 2 * 8 + 3 * 8 + 8 + 4 + 2;
        size_t taken = 0;
        EXPECT_EQ(MessageOf([&] {
                      for (; taken < 1000; ++taken) made.first->Consume(in, *local);
                  }),
                  refused);
        EXPECT_EQ(taken, kWorkerMinimumBytes / (kBatchSize * kRowBytes));
        local.reset();
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    // The worker's rows stay on its floor, 48 bytes each: a key, four kept columns, a row number and
    // four NULL flags. The piece takes 52, with its marks, from the rest of the 8 MiB. Both go out in
    // 64 KiB steps, and at 83,900 rows they need 62 and 67 of the 128: one byte a row less would fit.
    for (const size_t n : {size_t{60000}, size_t{83900}}) {
        SCOPED_TRACE(n);
        const HandTable ints = Partitioned({kInt, kInt, kInt}, {n}, [](size_t, size_t k) {
            const Value v = k % 3 == 0 ? kNull : I(static_cast<int32_t>(k));
            return Row{v, v, v};
        });
        MemoryBudget budget(kWorkerMinimumBytes, 1);
        HandInput input(ints, 3, 1);
        auto made = MakeWindow(SpecOf(Window{{}, {{2, true, false}}, {Call{WindowFunc::RANK, {}, 1}}, {0, 2, 3, 4}}, LayoutOf(ints)));
        Collect out;
        QueryContext ctx{nullptr, nullptr};
        ctx.budget = &budget;
        Pipeline in{&input, {}, made.first.get(), {}};
        Pipeline read{made.second.get(), {}, &out, {0}};
        EXPECT_EQ(MessageOf([&] { RunPipeline(in, ctx); }), "") << "the sink's rows fit";
        EXPECT_EQ(MessageOf([&] { RunPipeline(read, ctx); }), n == 60000 ? "" : refused);
        if (n == 60000) EXPECT_EQ(out.rows.size(), n);
        made.first.reset();
        made.second.reset();
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
}

// ---- Big pieces, cut into ranges ----

// Two and eighteen workers, ranges far smaller than the partitions below.
const std::vector<Way> kCuts = {{18, 0, 40, 11, 1000, 100}, {2, 0, 7, 12, 1000, 333}};

// A row of every kind of value after id and p: o from order(p, k), then an INTEGER, NUMERIC narrow and wide,
// a DOUBLE, a VARCHAR, a distance and a count. One in seven is NULL, and a partition's first 150 counts are.
HandTable EveryKind(const std::vector<size_t>& sizes, const std::function<size_t(size_t, size_t)>& order) {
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
std::vector<Call> EveryCall() {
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

TEST_F(ParallelWindowTest, RangesMatchPieces) {
    // Ties of 3 rows, then one of 900 from row 5,000 on, longer than several ranges, and none at the end.
    const auto order = [](size_t, size_t k) { return k < 5000 ? k / 3 : (k < 5900 ? 2000 : k); };
    const Window by_p{{1}, {{2, false, true}}, EveryCall(), {0, 1}};
    ExpectAsUncut(EveryKind({100000}, order), Window{{}, {{2, true, false}}, EveryCall(), {0}}, kCuts);

    std::vector<size_t> sizes{9000, 7000, 12000};
    sizes.insert(sizes.end(), 1000, 3);
    const HandTable huge = EveryKind(sizes, order);
    ExpectAsUncut(huge, by_p, kCuts);
    ExpectAsUncut(huge, by_p, {{18, 64, 40, 13, 1000, 100}});
    // All of one partition tied, then partitions with no order at all.
    ExpectAsUncut(EveryKind({6000, 6000}, [](size_t p, size_t k) { return p == 0 ? 0 : k / 700; }), by_p, kCuts);
    Window unordered{{1}, {}, EveryCall(), {0}};
    for (Call& call : unordered.calls) call.order_keys = 0;
    ExpectAsUncut(huge, unordered, kCuts);
}

TEST_F(ParallelWindowTest, AlikeRowsStillSplit) {
    // No column at all, at the usual sizes.
    constexpr size_t kRows = 200000;
    const HandTable t{{}, std::vector<Row>(kRows)};
    for (const Way& way : {Way{18}, Way{2, 0, 1, 1}}) {
        WindowInfo info;
        const std::vector<Row> rows = Run(t, Window{{}, {}, {Agg(Func::COUNT, {}, 0), Call{WindowFunc::ROW_NUMBER, {}, 0}}, {}}, way, &info);
        EXPECT_GE(info.ranges, 4u);
        EXPECT_EQ(info.pieces, 1u);
        ASSERT_EQ(rows.size(), kRows);
        std::vector<uint8_t> seen(kRows, 0);
        for (const Row& row : rows) {
            ASSERT_EQ(row[0].bigint_, static_cast<int64_t>(kRows));
            ++seen[static_cast<size_t>(row[1].bigint_ - 1)];
        }
        EXPECT_EQ(std::count(seen.begin(), seen.end(), 1), static_cast<std::ptrdiff_t>(kRows));
    }
    // At or under the size a piece is cut from, and with one worker, it stays whole.
    WindowInfo info;
    (void)Run(HandTable{{}, std::vector<Row>(1000)}, Window{{}, {}, {Agg(Func::COUNT, {}, 0)}, {}}, Way{18, 0, 40, 1, 1000, 100}, &info);
    EXPECT_EQ(info.ranges, 0u);
    (void)Run(t, Window{{}, {}, {Agg(Func::COUNT, {}, 0)}, {}}, Way{1}, &info);
    EXPECT_EQ(info.ranges, 0u);
    // Far more rows than ranges allowed.
    (void)Run(HandTable{{}, std::vector<Row>(5000)}, Window{{}, {}, {Agg(Func::COUNT, {}, 0)}, {}}, Way{18, 0, 40, 1, 1, 1}, &info);
    EXPECT_EQ(info.ranges, 1024u);
}

TEST_F(ParallelWindowTest, DoubleSumsDontDependOnCuts) {
    // Numbers of very different sizes, so another order or another grouping changes the last bits.
    std::mt19937_64 rng(32);
    HandTable t = Partitioned({kDouble, kInt}, {30000}, [&rng](size_t, size_t k) {
        const double v = std::ldexp(1.0 / static_cast<double>(1 + rng() % 1000), static_cast<int>(rng() % 80)) * (rng() % 2 == 0 ? 1 : -1);
        return Row{rng() % 50 == 0 ? kNull : D(v), I(static_cast<int32_t>(k / 6000))};
    });
    std::vector<Value> running, whole;
    double sum = 0.0;
    for (const Row& row : t.rows) {
        if (!row[2].IsNull()) sum += row[2].decimal_;
        running.push_back(D(sum));
    }
    whole.assign(t.rows.size(), D(sum));
    for (const unsigned threads : {1u, 2u, 18u}) {
        for (const size_t range_rows : {size_t{100}, size_t{777}, size_t{5000}}) {
            const Way way{threads, 0, 40, static_cast<uint32_t>(range_rows), 1000, range_rows};
            SCOPED_TRACE(NameOf(way));
            WindowInfo info;
            std::vector<Row> rows = Run(t, Window{{}, kById, {Agg(Func::SUM, {2}, 1), Agg(Func::SUM, {2}, 0)}, {0}}, way, &info);
            EXPECT_EQ(info.ranges > 1, threads > 1);
            ASSERT_EQ(rows.size(), t.rows.size());
            size_t wrong = 0;
            for (const Row& row : rows) {
                const auto id = static_cast<size_t>(row[0].integer_);
                wrong += CellText(row[1], true) == CellText(running[id], true) && CellText(row[2], true) == CellText(whole[id], true) ? 0 : 1;
            }
            EXPECT_EQ(wrong, 0u);
        }
    }
    // Partitions that begin and end inside ranges, tied in twos.
    for (Row& row : t.rows) row[1] = I(row[0].integer_ / 2);
    ExpectAsUncut(t, Window{{3}, {{1, true, false}}, {Agg(Func::SUM, {2}, 1), Agg(Func::AVG, {2}, 1), Agg(Func::AVG, {2}, 0)}, {0}}, {{2, 0, 40, 14, 1000, 100}, {18, 0, 40, 15, 1000, 777}, {18, 0, 40, 16, 1000, 5000}});

    // NaNs of different signs and payloads: a few, many, and one made by adding infinities. The last column stays infinite.
    constexpr double kInf = std::numeric_limits<double>::infinity();
    const HandTable odd = Partitioned({kDouble, kDouble, kDouble, kDouble, kInt}, {1000}, [&rng](size_t, size_t k) {
        const double v = 1.5 + static_cast<double>(k % 9);
        const double nan = rng() % 2 == 0 ? NaNOf(rng() % 100) : -NaNOf(rng() % 100);
        return Row{D(k == 3 ? -NaNOf(3) : (k == 5 ? NaNOf(5) : v)), rng() % 10 == 0 ? D(nan) : D(v), D(k == 10 ? kInf : (k == 700 ? -kInf : (k == 800 ? -NaNOf(8) : v))), D(k % 100 == 50 ? -kInf : v),
                   I(static_cast<int32_t>(k / 150))};
    });
    for (const std::vector<size_t>& partition : {std::vector<size_t>{}, std::vector<size_t>{6}}) {
        Window w{partition, kById, {}, {0}};
        for (const size_t keys : {size_t{0}, size_t{1}}) {
            for (size_t c = 2; c < 6; ++c) {
                w.calls.push_back(Agg(Func::SUM, {c}, keys));
                w.calls.push_back(Agg(Func::AVG, {c}, keys));
            }
        }
        const std::vector<Way> ways = {{18, 0, 40, 17, 1, 1}, {2, 0, 40, 18, 1, 4}, {18, 0, 40, 19, 1, 77}};
        ExpectAsUncut(odd, w, ways);
        for (const Way& way : ways) EXPECT_EQ(Difference(Run(odd, w, way), ByHand(odd, w), 1), "") << NameOf(way);
    }
}

TEST_F(ParallelWindowTest, ErrorsInOneRange) {
    const std::string too_wide = "22003: NUMERIC result is too wide";
    // 38 digits, three of them decimals: two of these are too many, and too many for 128 bits.
    const std::string most = "9" + std::string(34, '0') + ".000";
    const auto table = [](size_t n, const std::function<std::string(size_t)>& value) {
        HandTable t{{kInt, kWide, kInt}, {}};
        for (size_t i = 0; i < n; ++i) t.rows.push_back({I(static_cast<int32_t>(i)), S(value(i)), I(static_cast<int32_t>(i / 1000))});
        return t;
    };
    const auto windows = [] {
        std::vector<Window> all;
        for (const Func f : {Func::SUM, Func::AVG}) {
            for (const size_t keys : {size_t{0}, size_t{1}}) {
                all.push_back(Window{{}, kById, {Agg(f, {1}, keys)}, {0}});
                all.push_back(Window{{2}, kById, {Agg(f, {1}, keys)}, {0}});
            }
        }
        return all;
    };
    const Way cut{18, 0, 40, 17, 1000, 100};
    const Way ways[] = {{1}, {2, 0, 40, 18, 1000, 777}, cut};

    // Past 38 digits in the middle range, for good or for one row; both ways round.
    for (const std::string& sign : {std::string(), std::string("-")}) {
        const std::string back = sign.empty() ? "-" : "";
        const HandTable middle = table(5000, [&](size_t i) { return i == 2500 || i == 2520 ? sign + most : "1.000"; });
        // Too many for 128 bits on the way, then only for 38 digits.
        const HandTable passing = table(5000, [&](size_t i) { return i == 2500 || i == 2501 ? sign + most : (i == 2502 || i == 2503 ? back + most : "1.000"); });
        const std::string less = "6" + most.substr(1);
        const HandTable just_passing = table(5000, [&](size_t i) { return i == 2500 || i == 2501 ? sign + less : (i == 2502 || i == 2503 ? back + less : "1.000"); });
        for (const Window& w : windows()) {
            for (const Way& way : ways) {
                EXPECT_EQ(ErrorOf(middle, w, way), too_wide) << NameOf(way);
                EXPECT_EQ(ErrorOf(passing, w, way), too_wide) << NameOf(way);
                EXPECT_EQ(ErrorOf(just_passing, w, way), too_wide) << NameOf(way);
            }
        }
        // Rows 2,501 to 2,600 alone come to twice as much as fits, yet no running sum does.
        const HandTable swings = table(5000, [&](size_t i) { return i == 2050 ? sign + most : (i == 2530 || i == 2531 ? back + most : (i == 2900 ? sign + most : "0.000")); });
        for (const Window& w : windows()) {
            if (!w.partition.empty()) continue;
            const std::vector<Row> want = ByHand(swings, w);
            for (const Way& way : ways) EXPECT_EQ(Difference(Run(swings, w, way), want, 1), "") << NameOf(way);
        }
    }

    // No worker is left running: the same pool answers at once.
    WindowInfo info;
    EXPECT_EQ(Run(table(5000, [](size_t) { return "1.000"; }), windows()[0], cut, &info).size(), 5000u);
    EXPECT_GT(info.ranges, 1u);

    // Numbers near the edge at random: cut anywhere, the same rows or the same error.
    std::mt19937 rng(33);
    size_t failed = 0;
    for (int round = 0; round < 60; ++round) {
        const HandTable t = [&] {
            const std::string half = "4" + std::string(34, '9') + ".000";
            const std::string values[] = {"0.000", "1.000", "-1.000", half, "-" + half, most, "-" + most};
            const uint32_t kinds = round % 3 == 0 ? 7 : 5;
            HandTable made = table(1200, [&](size_t) { return rng() % 200 == 0 ? values[rng() % kinds] : values[rng() % 3]; });
            for (Row& row : made.rows) {
                if (rng() % 9 == 0) row[1] = kNull;
                row[2] = I(static_cast<int32_t>(rng() % 3));
            }
            return made;
        }();
        const Window w = windows()[rng() % 8];
        const std::string want = ErrorOf(t, w, Way{1});
        failed += want.empty() ? 0 : 1;
        for (const size_t range_rows : {size_t{1}, size_t{10}, size_t{150}}) {
            const Way way{18, 0, 40, static_cast<uint32_t>(rng()), 10, range_rows};
            ASSERT_EQ(ErrorOf(t, w, way), want) << "round " << round << ", " << NameOf(way);
            if (want.empty()) ASSERT_EQ(Difference(Run(t, w, way), Run(t, w, Way{1}), 1), "") << "round " << round << ", " << NameOf(way);
        }
    }
    EXPECT_GT(failed, 5u);
    EXPECT_LT(failed, 55u);

    // A bad count is read on the partition's first row that has one, ranges before the rows it's for.
    for (const int32_t bad : {0, -7}) {
        HandTable t = table(5000, [](size_t) { return "1.000"; });
        for (size_t i = 0; i < t.rows.size(); ++i) t.rows[i][2] = i < 450 ? kNull : (i == 450 ? I(bad) : I(4));
        for (const Way& way : ways) EXPECT_EQ(ErrorOf(t, Window{{}, kById, {Call{WindowFunc::NTILE, {2}, 1}}, {0}}, way), "22014: argument of ntile must be greater than zero") << NameOf(way);
        t.rows[450][2] = I(4);
        t.rows[451][2] = I(bad);  // nobody reads this one
        for (const Way& way : ways) EXPECT_EQ(ErrorOf(t, Window{{}, kById, {Call{WindowFunc::NTILE, {2}, 1}}, {0}}, way), "") << NameOf(way);
    }
}

TEST_F(ParallelWindowTest, CutAtEveryRow) {
    // A range for each row: every partition and tie group ends exactly at a cut, and those of two rows or more go on over whole ranges.
    const HandTable t = EveryKind({300, 1, 2, 250, 1, 1, 170}, [](size_t p, size_t k) { return p == 3 ? 0 : (k < 40 ? 0 : k / 3); });
    const std::vector<Window> windows = {{{1}, {{2, true, false}}, EveryCall(), {0}}, {{}, {{2, false, false}}, EveryCall(), {7, 0}}, {{}, {{1, true, false}, {2, true, true}}, EveryCall(), {0, 6}}};
    for (const Window& w : windows) {
        const std::vector<Row> want = ByHand(t, w);
        for (const size_t range_rows : {size_t{1}, size_t{2}, size_t{7}}) {
            for (const unsigned threads : {2u, 18u}) {
                const Way way{threads, 0, 40, threads, 1, range_rows};
                WindowInfo info;
                EXPECT_EQ(Difference(Run(t, w, way, &info), want, w.kept.size()), "") << NameOf(way);
                EXPECT_EQ(info.ranges, (t.rows.size() + range_rows - 1) / range_rows);
            }
        }
    }
}

TEST_F(ParallelWindowTest, KeysAtACut) {
    // Few keys, so cuts fall among NaNs of different bits, both zeros and NULLs, and calls that tie by one, two or three of them.
    const Value doubles[] = {D(NaNOf(1)), D(NaNOf(2)), D(-NaNOf(3)), D(-0.0), D(0.0), kNull, D(1.5)};
    const Value words[] = {kNull, S(""), S("a"), S("ab")};
    std::mt19937 rng(34);
    HandTable t{{kInt, kDouble, kStr, kInt, kDouble}, {}};
    for (int32_t i = 0; i < 900; ++i) t.rows.push_back({I(i), doubles[rng() % 7], words[rng() % 4], rng() % 4 == 0 ? kNull : I(static_cast<int32_t>(rng() % 3)), doubles[rng() % 7]});
    std::vector<Call> calls;
    for (const size_t keys : {size_t{3}, size_t{1}, size_t{0}, size_t{2}}) {
        for (const WindowFunc f : {WindowFunc::RANK, WindowFunc::DENSE_RANK, WindowFunc::CUME_DIST}) calls.push_back(Call{f, {}, keys});
        calls.push_back(Call{WindowFunc::LAST_VALUE, {0}, keys});
        for (const Func f : {Func::COUNT, Func::MIN, Func::MAX}) calls.push_back(Agg(f, {4}, keys));
        calls.push_back(Agg(Func::SUM, {0}, keys));
    }
    for (const bool ascending : {true, false}) {
        for (const std::vector<size_t>& partition : {std::vector<size_t>{}, std::vector<size_t>{1}, std::vector<size_t>{2, 4}}) {
            const Window w{partition, {{1, ascending, true}, {2, !ascending, false}, {3, ascending, ascending}}, calls, {0, 1}};
            const std::vector<Row> want = ByHand(t, w);
            for (const size_t range_rows : {size_t{1}, size_t{25}}) {
                WindowInfo info;
                const Way way{18, 0, 40, 19, 20, range_rows};
                EXPECT_EQ(Difference(Run(t, w, way, &info), want, 2), "") << NameOf(way);
                EXPECT_GT(info.ranges, 1u);
            }
        }
    }
}

TEST_F(ParallelWindowTest, RandomWindowsInRanges) {
    const std::vector<Call> every = EveryCall();
    for (uint32_t seed = 0; seed < 40; ++seed) {
        std::mt19937 rng(1000 + seed);
        const auto pick = [&rng](size_t n) { return static_cast<size_t>(rng() % n); };
        std::vector<size_t> sizes;
        for (size_t p = 1 + pick(6); p > 0; --p) sizes.push_back(pick(3) == 0 ? 1 + pick(4) : 1 + pick(500));
        const size_t spread = 1 + pick(60);
        const HandTable t = EveryKind(sizes, [&](size_t, size_t) { return pick(spread); });
        Window w{{}, {{2, pick(2) == 0, pick(2) == 0}, {3, pick(2) == 0, pick(2) == 0}}, {}, {0}};
        if (pick(3) > 0) w.partition.push_back(1);
        if (pick(4) == 0) w.partition.push_back(7);
        if (pick(2) == 0) w.kept.push_back(6);
        for (size_t c = 1 + pick(8); c > 0; --c) {
            w.calls.push_back(every[pick(every.size())]);
            w.calls.back().order_keys = pick(3);
        }
        const Way way{pick(2) == 0 ? 2u : 18u, pick(2) == 0 ? size_t{0} : 1 + pick(200), 1 + pick(40), seed, 1 + pick(100), 1 + pick(60)};
        ASSERT_EQ(Difference(Run(t, w, way), ByHand(t, w), w.kept.size()), "") << "seed " << seed << ", " << NameOf(way);
    }
}

TEST_F(ParallelWindowTest, OnePartHoldsNearlyAllRows) {
    // One morsel, so one worker keeps every row: the usual sizes, more rows than one worker looks up at a time.
    std::mt19937 rng(35);
    HandTable t{{kInt, kInt}, {}};
    for (int32_t i = 0; i < 140000; ++i) t.rows.push_back({I(i), I(static_cast<int32_t>(rng() % 50000))});
    ExpectAsUncut(t, Window{{}, {{1, true, false}}, {Call{WindowFunc::RANK, {}, 1}, Agg(Func::SUM, {0}, 1)}, {0}}, {{18, 0, 1, 1}});
}

TEST_F(ParallelWindowTest, RangesAreCounted) {
    const HandTable t = Partitioned({kInt, kInt, kInt}, {60000}, [](size_t, size_t k) {
        const Value v = k % 3 == 0 ? kNull : I(static_cast<int32_t>(k));
        return Row{v, v, v};
    });
    const Window w{{}, {{2, true, false}}, {Call{WindowFunc::RANK, {}, 1}}, {0, 2, 3, 4}};
    const Way cut{18, 0, 40, 1, 1000, 1000};
    const std::vector<Row> want = Run(t, w, Way{1});
    {
        // Nothing beyond the floors: the piece stays whole, and one worker still answers.
        MemoryBudget budget(18 * kWorkerMinimumBytes, 18);
        WindowInfo info;
        EXPECT_EQ(Difference(Run(t, w, cut, &info, &budget), want, 4), "");
        EXPECT_EQ(info.ranges, 0u);
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    {
        MemoryBudget budget(18 * kWorkerMinimumBytes + (size_t{64} << 20), 18);
        WindowInfo info;
        EXPECT_EQ(Difference(Run(t, w, cut, &info, &budget), want, 4), "");
        EXPECT_EQ(info.ranges, 60u);
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    // 48 bytes a row for the workers' rows, one grant, and while they're cut 56 for the ranges: a key, four kept
    // columns, a row number, a mark, four NULL flags and a second row number. Past the floors there are two grants,
    // so at 75,000 rows the ranges are refused, and one byte a row less would fit. Once cut only the ranges are left.
    for (const size_t n : {size_t{74500}, size_t{75000}}) {
        SCOPED_TRACE(n);
        const HandTable ints = Partitioned({kInt, kInt, kInt}, {n}, [](size_t, size_t k) {
            const Value v = k % 3 == 0 ? kNull : I(static_cast<int32_t>(k));
            return Row{v, v, v};
        });
        MemoryBudget budget(2 * kWorkerMinimumBytes + 2 * kGrantBytes, 2);
        const SizesScope sizes(0, 1000, 20000);
        HandInput input(ints, 40, 1);
        auto made = MakeWindow(SpecOf(w, LayoutOf(ints)));
        Collect out;
        QueryContext ctx{nullptr, nullptr, 2, &Pool()};
        ctx.budget = &budget;
        Pipeline in{&input, {}, made.first.get(), {}};
        Pipeline read{made.second.get(), {}, &out, {0}};
        RunPipeline(in, ctx);
        EXPECT_EQ(budget.HeldBytes(), kGrantBytes);
        RunPipeline(read, ctx);
        EXPECT_EQ(InspectWindow(*made.second).ranges, n == 74500 ? 4u : 0u);
        EXPECT_EQ(out.rows.size(), n);
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    {
        // The workers' strings stay, and stay counted.
        const HandTable words = Partitioned({kStr}, {30000}, [](size_t, size_t k) { return Row{S(std::string(200, static_cast<char>('a' + k % 26)))}; });
        const Window kept{{}, kById, {Agg(Func::MAX, {2}, 1)}, {0, 2}};
        MemoryBudget budget(18 * kWorkerMinimumBytes + (size_t{64} << 20), 18);
        const SizesScope sizes(0, 1000, 1000);
        HandInput input(words, 40, 1);
        auto made = MakeWindow(SpecOf(kept, LayoutOf(words)));
        Collect out;
        QueryContext ctx{nullptr, nullptr, 18, &Pool()};
        ctx.budget = &budget;
        Pipeline in{&input, {}, made.first.get(), {}};
        Pipeline read{made.second.get(), {}, &out, {0}};
        RunPipeline(in, ctx);
        EXPECT_EQ(budget.HeldBytes(), 3 * kGrantBytes);  // 6,000,000 bytes of strings, and the ranges
        RunPipeline(read, ctx);
        EXPECT_EQ(Difference(out.rows, Run(words, kept, Way{1}), 2), "");
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
    {
        // An error in one range gives everything back.
        MemoryBudget budget(18 * kWorkerMinimumBytes + (size_t{64} << 20), 18);
        HandTable bad = t;
        bad.rows[30000][2] = I(-5);
        EXPECT_EQ(ErrorOf(bad, Window{{}, kById, {Call{WindowFunc::NTH_VALUE, {0, 2}, 1}}, {0}}, cut, &budget), "22016: argument of nth_value must be greater than zero");
        EXPECT_EQ(budget.HeldBytes(), 0u);
    }
}

// ---- Types and errors ----

TEST_F(ParallelWindowTest, OutputTypesAndNulls) {
    HandTable t{{kInt, kBig, kMoney, kWide, kDouble, kDate, kStr, kInt}, {{I(1), B(1), S("1.00"), S("1.000"), D(1), Value::MakeDate(1), S("a"), kNull}}};
    const InputLayout in = LayoutOf(t);
    const auto call = [&in](WindowFunc f, const std::vector<size_t>& args, Func agg = Func::COUNT) {
        WindowSpec spec = SpecOf(Window{{}, {}, {Call{f, args, 0, agg}}, {}}, in);
        return std::move(spec.calls[0]);
    };
    const auto type = [&](WindowFunc f, const std::vector<size_t>& args, Func agg = Func::COUNT) { return WindowOutputType(call(f, args, agg)); };
    const auto nullable = [&](WindowFunc f, const std::vector<size_t>& args, Func agg = Func::COUNT) { return WindowMayBeNull(call(f, args, agg)); };
    for (const WindowFunc f : {WindowFunc::ROW_NUMBER, WindowFunc::RANK, WindowFunc::DENSE_RANK}) {
        EXPECT_TRUE(type(f, {}) == kBig);
        EXPECT_FALSE(nullable(f, {}));
    }
    for (const WindowFunc f : {WindowFunc::PERCENT_RANK, WindowFunc::CUME_DIST}) {
        EXPECT_TRUE(type(f, {}) == kDouble);
        EXPECT_FALSE(nullable(f, {}));
    }
    EXPECT_TRUE(type(WindowFunc::NTILE, {0}) == kInt);
    EXPECT_FALSE(nullable(WindowFunc::NTILE, {0}));
    EXPECT_TRUE(nullable(WindowFunc::NTILE, {7}));
    for (size_t c = 0; c < 7; ++c) {
        for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD, WindowFunc::FIRST_VALUE, WindowFunc::LAST_VALUE}) EXPECT_TRUE(type(f, {c}) == t.types[c]);
        EXPECT_TRUE(type(WindowFunc::NTH_VALUE, {c, 0}) == t.types[c]);
        EXPECT_TRUE(type(WindowFunc::AGGREGATE, {c}, Func::MIN) == t.types[c]);
        for (const Func f : {Func::SUM, Func::AVG, Func::MAX, Func::COUNT}) {
            const std::unique_ptr<CompiledExpr> arg = Col(c, in);
            EXPECT_TRUE(type(WindowFunc::AGGREGATE, {c}, f) == AggregateOutputType(f, arg.get()));
        }
    }
    EXPECT_TRUE(type(WindowFunc::AGGREGATE, {}) == kBig);
    EXPECT_FALSE(nullable(WindowFunc::AGGREGATE, {}));
    EXPECT_FALSE(nullable(WindowFunc::AGGREGATE, {7}));
    for (const size_t c : {size_t{0}, size_t{7}}) {
        for (const WindowFunc f : {WindowFunc::LAG, WindowFunc::LEAD}) EXPECT_TRUE(nullable(f, {c}));
        EXPECT_TRUE(nullable(WindowFunc::NTH_VALUE, {c, 0}));
        for (const WindowFunc f : {WindowFunc::FIRST_VALUE, WindowFunc::LAST_VALUE}) EXPECT_EQ(nullable(f, {c}), c == 7);
        for (const Func f : {Func::SUM, Func::AVG, Func::MIN, Func::MAX}) EXPECT_EQ(nullable(WindowFunc::AGGREGATE, {c}, f), c == 7);
    }
}

// What an aggregate over the whole table throws, as "code: text".
std::string PlainAggregateError(const HandTable& t, size_t column, Func f) {
    const InputLayout in = LayoutOf(t);
    AggregateSpec spec;
    spec.funcs = {f};
    spec.args.push_back(Col(column, in));
    spec.out_types = {AggregateOutputType(f, spec.args[0].get())};
    spec.global = true;
    auto made = MakeHashAggregate(std::move(spec));
    HandInput input(t, 1, 1);
    QueryContext ctx{nullptr, nullptr};
    Pipeline p{&input, {}, made.first.get(), {}};
    return MessageOf([&] { RunPipeline(p, ctx); });
}

TEST_F(ParallelWindowTest, AggregatesFailAsPlainOnesDo) {
    // A sum past 38 digits, whole or running; the average keeps the same sum.
    const std::string big(35, '9');
    HandTable t{{kInt, kWide, kStr}, {}};
    for (int32_t i = 0; i < 5000; ++i) t.rows.push_back({I(i), S((i < 2500 ? "1" : big) + ".000"), S("x")});
    const std::string too_wide = PlainAggregateError(t, 1, Func::SUM);
    EXPECT_EQ(too_wide, "22003: NUMERIC result is too wide");
    for (const Func f : {Func::SUM, Func::AVG}) {
        for (const size_t keys : {size_t{0}, size_t{1}}) {
            for (const Way& way : kWays) EXPECT_EQ(ErrorOf(t, Window{{}, kById, {Agg(f, {1}, keys)}, {0}}, way), too_wide);
        }
    }
    // Text can't be added up, but no rows at all still answer.
    const std::string not_numeric = PlainAggregateError(t, 2, Func::SUM);
    EXPECT_EQ(not_numeric, "42883: Cannot aggregate non-numeric type");
    EXPECT_EQ(ErrorOf(t, Window{{}, kById, {Agg(Func::SUM, {2}, 1)}, {0}}), not_numeric);
    t.rows.clear();
    EXPECT_EQ(ErrorOf(t, Window{{}, kById, {Agg(Func::SUM, {2}, 1)}, {0}}), "");
}

TEST_F(ParallelWindowTest, SpecsThatDontAddUpAreRefused) {
    const HandTable t{{kInt, kStr}, {{I(1), S("a")}}};
    const InputLayout in = LayoutOf(t);
    const auto refused = [&in](const Window& w, const std::function<void(WindowSpec&)>& change = {}) {
        WindowSpec spec = SpecOf(w, in);
        if (change) change(spec);
        try {
            (void)MakeWindow(std::move(spec));
        } catch (const DatabaseException& e) {
            return e.State() == sqlstate::kInternalError;
        }
        return false;
    };
    const Window good{{0}, kById, {Call{WindowFunc::RANK, {}, 1}}, {0, 1}};
    EXPECT_FALSE(refused(good));
    EXPECT_TRUE(refused(good, [](WindowSpec& s) { s.ascending.clear(); }));
    EXPECT_TRUE(refused(good, [](WindowSpec& s) { s.nulls_first.push_back(true); }));
    EXPECT_TRUE(refused(good, [](WindowSpec& s) { s.types.pop_back(); }));
    EXPECT_TRUE(refused(good, [](WindowSpec& s) { s.calls[0].order_keys = 2; }));
    EXPECT_TRUE(refused(good, [](WindowSpec& s) { s.calls[0].flags_default = true; }));
    const auto one = [](const Call& call) { return Window{{}, kById, {call}, {0}}; };
    EXPECT_TRUE(refused(one(Call{WindowFunc::RANK, {0}})));
    EXPECT_TRUE(refused(one(Call{WindowFunc::NTILE, {}})));
    EXPECT_TRUE(refused(one(Call{WindowFunc::NTILE, {1}})));
    EXPECT_TRUE(refused(one(Call{WindowFunc::LAG, {}})));
    EXPECT_TRUE(refused(one(Call{WindowFunc::LAG, {0, 1}})));
    EXPECT_TRUE(refused(one(Call{WindowFunc::NTH_VALUE, {0}})));
    EXPECT_TRUE(refused(one(Agg(Func::SUM, {}, 1))));
    EXPECT_TRUE(refused(one(Agg(Func::SUM_COUNTS, {0}, 1))));
}

// ---- The walk by itself ----

// A sorted piece kept as small blocks, only a few of them loaded, as one read back from a file
// would be. Strings live only in the arena the caller gave, so one kept past its Clear goes wrong.
class BlockPiece : public SortedPiece {
public:
    BlockPiece(const HandTable& sorted, std::vector<size_t> partition, std::vector<HandKey> order, size_t block_rows, size_t most_loaded)
        : t_(sorted), partition_(std::move(partition)), order_(std::move(order)), block_rows_(block_rows), most_loaded_(most_loaded) {}

    size_t Rows() const override { return t_.rows.size(); }
    bool StartsTies(size_t row, size_t order_keys) override {
        (void)At(row);
        if (row == 0) return true;
        const auto differs = [&](size_t c) { return CellText(t_.rows[row][c], true) != CellText(t_.rows[row - 1][c], true); };
        for (const size_t c : partition_) {
            if (differs(c)) return true;
        }
        for (size_t k = 0; k < order_keys; ++k) {
            if (differs(order_[k].column)) return true;
        }
        return false;
    }

    void Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena& strings) override {
        ++reads;
        if (out.Type().kind == Kind::STRING) out.SetDictionary(nullptr);
        out.ClearNulls();
        for (uint32_t i = 0; i < n; ++i) {
            const Row& row = At(rows[i]);
            Put(out, i, row[column], i);
            if (out.Type().kind == Kind::STRING && !row[column].IsNull()) out.Str()[i] = strings.Copy(row[column].varchar_);
        }
    }

    size_t loads{0};  // of blocks
    size_t reads{0};  // calls of Gather

private:
    struct Block {
        size_t number;
        std::vector<Row> rows;
    };

    // The row, its block loaded first if it isn't; the block read longest ago makes room.
    const Row& At(size_t row) {
        const size_t number = row / block_rows_;
        auto found = std::find_if(loaded_.begin(), loaded_.end(), [number](const Block& b) { return b.number == number; });
        if (found == loaded_.end()) {
            ++loads;
            if (loaded_.size() == most_loaded_) loaded_.pop_back();
            const auto first = t_.rows.begin() + static_cast<std::ptrdiff_t>(number * block_rows_);
            const auto last = t_.rows.begin() + static_cast<std::ptrdiff_t>(std::min(t_.rows.size(), (number + 1) * block_rows_));
            loaded_.push_front(Block{number, std::vector<Row>(first, last)});
        } else {
            loaded_.splice(loaded_.begin(), loaded_, found);
        }
        return loaded_.front().rows[row % block_rows_];
    }

    const HandTable& t_;
    std::vector<size_t> partition_;
    std::vector<HandKey> order_;
    size_t block_rows_;
    size_t most_loaded_;
    std::list<Block> loaded_;
};

TEST_F(ParallelWindowTest, TheWalkOnlyMovesForward) {
    // Already in window order: id, p, o, an INTEGER with NULLs, a string, offsets, buckets.
    // The last partition's strings ascend, so each is a new greatest.
    const HandTable t = Partitioned({kInt, kInt, kStr, kInt, kInt, kInt}, {6000, 3, 1, 2000, 6000}, [](size_t p, size_t k) {
        const size_t o = p == 4 ? (k < 5000 ? 0 : k) : k / 12;
        return Row{I(static_cast<int32_t>(o)), k % 6 == 0 ? kNull : I(static_cast<int32_t>((k * 7919) % 100000)), S("string " + std::to_string(p == 4 ? 100000 + k : (k * 31) % 5000)), I(3), I(-50), I(4)};
    });
    const std::vector<Call> calls = {
        Call{WindowFunc::ROW_NUMBER, {}, 1},       Call{WindowFunc::DENSE_RANK, {}, 1},    Call{WindowFunc::CUME_DIST, {}, 1},      Call{WindowFunc::NTILE, {7}, 1},
        Call{WindowFunc::LAG, {4, 5}, 1},          Call{WindowFunc::LEAD, {4, 5}, 1},      Call{WindowFunc::LAG, {4, 6}, 1},        Call{WindowFunc::LAG, {3}, 1},
        Call{WindowFunc::FIRST_VALUE, {4}, 1},     Call{WindowFunc::LAST_VALUE, {4}, 1},   Call{WindowFunc::NTH_VALUE, {4, 5}, 1},  Agg(Func::SUM, {3}, 1),
        Agg(Func::AVG, {3}, 0),                    Agg(Func::MIN, {4}, 1),                 Agg(Func::MAX, {4}, 1),                  Agg(Func::MAX, {4}, 0),
        Agg(Func::COUNT, {}, 1),                   Agg(Func::COUNT, {3}, 1)};
    constexpr size_t kBlockRows = 100;
    const size_t blocks = t.rows.size() / kBlockRows + 1;
    const InputLayout in = LayoutOf(t);
    for (const Call& call : calls) {
        const Window w{{1}, {{2, true, false}}, {call}, {}};
        SCOPED_TRACE(std::string(WindowFuncName(call.func)) + ", aggregate " + std::to_string(static_cast<int>(call.aggregate)) + ", keys " + std::to_string(call.order_keys));
        const std::vector<Row> want = ByHand(t, Window{{1}, {{2, true, false}, {0, true, false}}, {call}, {}});
        const WindowSpec spec = SpecOf(w, in);
        WalkCall walk_call;
        walk_call.func = call.func;
        walk_call.aggregate = call.aggregate;
        walk_call.args = call.args;
        if (!call.args.empty()) walk_call.value = t.types[call.args[0]];
        walk_call.order_keys = call.order_keys;
        WindowWalk walk({walk_call});
        Batch out;
        // Twice, so a second piece starts afresh; the batches end anywhere.
        for (const uint32_t batch : {kBatchSize, uint32_t{777}}) {
            BlockPiece piece(t, w.partition, w.order, kBlockRows, 8);
            walk.Start(piece);
            size_t wrong = 0;
            size_t batches = 0;
            for (size_t first = 0; first < t.rows.size(); first += batch) {
                const auto n = static_cast<uint32_t>(std::min<size_t>(batch, t.rows.size() - first));
                ShapeBatch(out, {WindowOutputType(spec.calls[0])});
                out.Reset(n);
                walk.Fill(first, n, out, 0);
                ++batches;
                for (uint32_t i = 0; i < n; ++i) wrong += CellText(Get(out.slots[0], i), false) == CellText(want[first + i][0], false) ? 0 : 1;
            }
            EXPECT_EQ(wrong, 0u);
            // The row, its ties' end, its partition's end, and what the call reads: each passes every block about once.
            EXPECT_LE(piece.loads, 8 * blocks);
            // A batch's answers in one read, and a few for each stretch of a column, never one for a row.
            EXPECT_LE(piece.reads, batches + 3 * (t.rows.size() / kBatchSize + 1));
        }
    }
}

// Rows 0 to n - 1, in partitions and ties of these sizes. Its column is the row's number, as a double or an INTEGER,
// or 10^37 as a wide NUMERIC. Counts what it's asked for.
class CountedPiece : public SortedPiece {
public:
    CountedPiece(size_t rows, size_t partition, size_t ties) : rows_(rows), partition_(partition), ties_(ties) {}

    size_t Rows() const override { return rows_; }
    bool StartsTies(size_t row, size_t order_keys) override {
        ++marks;
        return row % partition_ == 0 || (order_keys > 0 && row % ties_ == 0);
    }
    void Gather(size_t, const uint64_t* rows, uint32_t n, Vector& out, StringArena&) override {
        values += n;
        out.ClearNulls();
        for (uint32_t i = 0; i < n; ++i) {
            if (out.Type().kind == Kind::DOUBLE) {
                out.F64()[i] = static_cast<double>(rows[i]);
            } else if (out.Type().kind == Kind::DECIMAL) {
                out.I128()[i] = Pow10(37);
            } else {
                out.I64()[i] = static_cast<int64_t>(rows[i]);
            }
        }
    }

    size_t marks{0};   // looked at
    size_t values{0};  // read

private:
    size_t rows_;
    size_t partition_;
    size_t ties_;
};

TEST_F(ParallelWindowTest, RangesHandOverWhatTheyKnow) {
    constexpr size_t kRows = 200000;
    constexpr size_t kRanges = 2000;
    // One partition with no order, one all tied, one of ties longer than many ranges, one without ties, and partitions that end at cuts.
    struct Shape {
        size_t partition;
        size_t ties;
        size_t keys;
    };
    for (const Shape& shape : {Shape{kRows, 1, 0}, Shape{kRows, kRows, 1}, Shape{kRows, 30000, 1}, Shape{kRows, 1, 1}, Shape{1000, 50, 1}, Shape{70000, 333, 1}}) {
        for (const bool real : {false, true}) {
            for (const Func f : {Func::SUM, Func::MAX, Func::COUNT}) {
                SCOPED_TRACE(std::to_string(shape.partition) + " / " + std::to_string(shape.ties) + ", keys " + std::to_string(shape.keys) + (real ? ", doubles " : " ") + std::to_string(static_cast<int>(f)));
                WalkCall call;
                call.func = WindowFunc::AGGREGATE;
                call.aggregate = f;
                call.args = {0};
                call.value = real ? kDouble : kInt;
                call.order_keys = shape.keys;
                WindowWalk walk({call});
                CountedPiece piece(kRows, shape.partition, shape.ties);
                const auto first = [](size_t r) { return kRows * r / kRanges; };
                std::vector<RangeSum> sums;
                for (size_t r = 0; r < kRanges; ++r) sums.push_back(walk.AddUp(piece, first(r), first(r + 1)));
                const std::vector<WalkPoint> points = walk.Chain(piece, sums);
                ASSERT_EQ(points.size(), kRanges + 1);

                size_t wrong = 0;
                Batch out;
                for (size_t r = kRanges; r-- > 0;) {  // in any order
                    walk.Start(piece, points[r], points[r + 1]);
                    const auto n = static_cast<uint32_t>(first(r + 1) - first(r));
                    ShapeBatch(out, {f == Func::SUM ? (real ? kDouble : VType{Kind::DECIMAL, 0, true, TypeId::DECIMAL}) : (f == Func::MAX ? call.value : kBig)});
                    out.Reset(n);
                    walk.Fill(first(r), n, out, 0);
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint64_t row = first(r) + i;
                        const uint64_t from = row / shape.partition * shape.partition;
                        const uint64_t end = std::min<uint64_t>({kRows, from + shape.partition, shape.keys == 0 ? kRows : (row / shape.ties + 1) * shape.ties});
                        const uint64_t want = f == Func::SUM ? (from + end - 1) * (end - from) / 2 : (f == Func::MAX ? end - 1 : end - from);
                        const Vector& v = out.slots[0];
                        const auto got = v.Type().kind == Kind::DOUBLE ? static_cast<uint64_t>(v.F64()[i]) : (ArrayOf(v.Type()) == ValueArray::I128 ? static_cast<uint64_t>(v.I128()[i]) : static_cast<uint64_t>(v.I64()[i]));
                        wrong += got == want ? 0 : 1;
                    }
                }
                EXPECT_EQ(wrong, 0u);
                // At most once to add a range up, to chain it and to walk it, however many ranges a tie group covers.
                EXPECT_LE(piece.values, 3 * kRows);
                EXPECT_LE(piece.marks, 8 * kRows);
                // One total for every row: nobody adds it up again to answer.
                if (shape.partition == kRows && (shape.keys == 0 || shape.ties == kRows)) EXPECT_LE(piece.values, kRows + kRows / 10);
            }
        }
    }
}

TEST_F(ParallelWindowTest, RangesPastAnErrorFailToo) {
    // Row 9 is one too many for 38 digits, and row 0's count is 0. The ranges after them can't answer, but the next partition can.
    WalkCall sum;
    sum.func = WindowFunc::AGGREGATE;
    sum.aggregate = Func::SUM;
    sum.args = {0};
    sum.value = VType{Kind::DECIMAL, 0, true, TypeId::DECIMAL};
    sum.order_keys = 1;
    WalkCall ntile;
    ntile.func = WindowFunc::NTILE;
    ntile.args = {0};
    ntile.value = kInt;
    const std::pair<WalkCall, std::string> cases[] = {{sum, "22003: NUMERIC result is too wide"}, {ntile, "22014: argument of ntile must be greater than zero"}};
    for (const auto& [call, error] : cases) {
        WindowWalk walk({call});
        CountedPiece piece(35, 30, 1);
        std::vector<RangeSum> sums;
        for (size_t first = 0; first < 35; first += 5) sums.push_back(walk.AddUp(piece, first, first + 5));
        const std::vector<WalkPoint> points = walk.Chain(piece, sums);
        for (size_t r = 0; r < 7; ++r) {
            const bool past = r > 0 && r < 6 && (call.func == WindowFunc::NTILE || r > 1);
            EXPECT_EQ(MessageOf([&] { walk.Start(piece, points[r], points[r + 1]); }), past ? error : "") << "range " << r;
        }
    }
}

// ---- A stored table of 40 row groups ----

TEST_F(ParallelWindowTest, FortyRowGroups) {
    constexpr size_t kGroups = 40;
    constexpr size_t kRows = (kGroups - 1) * 65536 + 1000;
    const std::string base = (std::filesystem::temp_directory_path() / ("shilmandb_window_test_" + std::to_string(::getpid()))).string();
    const std::string db_file = base + ".db";
    const std::string tbl = base + ".tbl";
    const auto cents = [](size_t r) { return (r * 7919) % 100000; };
    const auto order = [](size_t r) { return r % 13 == 0 ? std::optional<int32_t>() : std::optional<int32_t>(static_cast<int32_t>((r / 7) % 7)); };
    {
        std::string text;
        text.reserve(kRows * 28);
        char line[64];
        for (size_t r = 0; r < kRows; ++r) {
            const std::string o = order(r) ? std::to_string(*order(r)) : "\\N";
            std::snprintf(line, sizeof(line), "%zu|%zu.%02zu|%s|t%zu\n", r, cents(r) / 100, cents(r) % 100, o.c_str(), r % 1000);
            text += line;
        }
        std::ofstream(tbl, std::ios::binary) << text;
    }
    std::filesystem::remove(db_file);
    {
        Database db(db_file, 512);
        LoadOptions options;
        options.null_text = "\\N";
        db.LoadTable("wide", Schema({Column("id", ColumnType::Integer()), Column("amount", ColumnType::Numeric(12, 2)), Column("o", ColumnType::Integer(), true), Column("tag", ColumnType::Varchar(8))}),
                     tbl, options);
        const ColumnarTable& table = *db.GetCatalog()->GetTable("wide")->columnar;
        ASSERT_EQ(table.RowGroupCount(), kGroups);

        // One amount in ten, from every row group; about 25 rows of each.
        const auto scan = [&] {
            ScanSpec spec;
            spec.table = "wide";
            spec.columns = {0, 1, 2, 3};
            BinaryOp under;
            under.op = BinaryOp::Op::LT;
            under.left = RefTo(1);
            auto limit = std::make_unique<Literal>();
            limit->value = Value(int32_t{100});
            under.right = std::move(limit);
            AddConjuncts(spec, table, under);
            return MakeScanSource(std::move(spec));
        };
        Window w{{1}, {{2, true, false}}, {}, {0, 1}};
        w.calls = {Call{WindowFunc::ROW_NUMBER, {}, 1}, Call{WindowFunc::RANK, {}, 1}, Call{WindowFunc::LAG, {3}, 1}, Call{WindowFunc::LAST_VALUE, {3}, 1}, Agg(Func::SUM, {2}, 1), Agg(Func::COUNT, {}, 0)};

        // Whole partitions, the ones under 2.00, are enough to work out by hand.
        size_t rows = 0;
        HandTable few{{kInt, kMoney, kInt, kStr}, {}};
        for (size_t r = 0; r < kRows; ++r) {
            rows += cents(r) < 10000 ? 1 : 0;
            if (cents(r) < 200) few.rows.push_back({I(static_cast<int32_t>(r)), S(test::hand::WriteNumeric(cents(r), 2)), order(r) ? I(*order(r)) : kNull, S("t" + std::to_string(r % 1000))});
        }
        const std::vector<Row> want = ByHand(few, w);
        std::vector<std::string> first;
        for (const unsigned threads : {1u, 2u, 18u}) {
            SCOPED_TRACE(threads);
            auto made = MakeWindow(SpecOf(w, ScanLayout(table, {0, 1, 2, 3})));
            const std::unique_ptr<Source> source = scan();
            Collect out;
            QueryContext ctx{db.GetBufferPoolManager(), db.GetCatalog(), threads, threads > 1 ? &Pool() : nullptr};
            Pipeline in{source.get(), {}, made.first.get(), {}};
            Pipeline read{made.second.get(), {}, &out, {0}};
            RunPipeline(in, ctx);
            RunPipeline(read, ctx);
            EXPECT_EQ(InspectWindow(*made.second).pieces, 8u);  // about 250,000 rows
            ASSERT_EQ(out.rows.size(), rows);
            const std::vector<std::string> all = Texts(out.rows, 2);
            if (first.empty()) first = all;
            EXPECT_TRUE(all == first);
            std::vector<Row> checked;
            for (const Row& row : out.rows) {
                if (test::hand::ReadNumeric(row[1].varchar_).digits < 200) checked.push_back(row);
            }
            EXPECT_EQ(Difference(checked, want, 2), "");
        }
    }
    std::filesystem::remove(db_file);
    std::filesystem::remove(tbl);
}

// ---- Through SQL: what the planner writes around the operator ----

// g: partitions of 6, 3, 1 and a NULL one of 3, with ties and NULLs in o and a NULL in v.
// one holds a single 1.
class SqlTables {
public:
    SqlTables() {
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 256);
        Load("g", Schema({Column("id", TypeId::INTEGER), Column("p", TypeId::INTEGER, true), Column("o", TypeId::INTEGER, true), Column("v", TypeId::INTEGER, true)}),
             "1|1|10|5\n2|1|10|7\n3|1|20|\\N\n4|1|30|2\n5|1|\\N|9\n6|2|10|1\n7|2|20|4\n8|2|20|6\n9|3|10|8\n10|\\N|10|3\n11|\\N|20|5\n12|\\N|\\N|6\n13|1|\\N|4\n");
        Load("one", Schema({Column("x", TypeId::INTEGER, true)}), "1\n");
    }
    ~SqlTables() {
        db_.reset();
        std::filesystem::remove(file_);
    }
    SqlTables(const SqlTables&) = delete;
    SqlTables& operator=(const SqlTables&) = delete;

    // The last column of each row, in one line: the same at 1 and 18 threads, spilled, in
    // pieces of 2 rows, and with a range for each row.
    [[nodiscard]] std::string Last(const std::string& sql) const {
        std::string first;
        for (int way = 0; way < 5; ++way) {
            const SizesScope sizes(way == 3 ? 2 : 0, way == 4 ? 1 : 0, way == 4 ? 1 : 0);
            QueryOptions options;
            options.threads = way == 0 ? 1 : 18;
            options.spill_everything = way == 2;
            const QueryResult r = db_->ExecuteSQL(sql, options);
            const uint32_t c = r.schema.GetColumnCount() - 1;
            std::string text;
            for (const Tuple& t : r.tuples) {
                std::string cell = t.IsNull(c) ? "NULL" : t.GetValue(r.schema, c).ToString();
                if (cell.size() > 2 && cell.compare(cell.size() - 2, 2, ".0") == 0) cell.resize(cell.size() - 2);  // a whole sum
                text += (text.empty() ? "" : " ") + cell;
            }
            if (way == 0) first = text;
            EXPECT_EQ(text, first) << "way " << way << ": " << sql;
        }
        return first;
    }

    [[nodiscard]] std::string Error(const std::string& sql) const {
        return MessageOf([&] { (void)db_->ExecuteSQL(sql); });
    }

private:
    void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = file_ + "_" + name + ".tbl";
        std::ofstream(path, std::ios::binary) << text;
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    std::string file_ = (std::filesystem::temp_directory_path() / ("shilmandb_window_sql_" + std::to_string(::getpid()) + ".db")).string();
    std::unique_ptr<Database> db_;
};

TEST_F(ParallelWindowTest, DefaultsAreLazy) {
    const SqlTables t;
    // id - 2 is 0 on a row that has one before it, so its default is never worked out.
    EXPECT_EQ(t.Last("SELECT id, lag(id, 1, 1 / (id - 2)) OVER (ORDER BY id) AS l FROM g WHERE id < 5 ORDER BY id"), "-1 1 2 3");
    EXPECT_EQ(t.Error("SELECT id, lag(id, 1, 1 / (id - 1)) OVER (ORDER BY id) AS l FROM g WHERE id < 5"), "22012: Division by zero");

    // A NULL distance is NULL, never the default; so is a NULL value a row does have.
    EXPECT_EQ(t.Last("SELECT id, lag(id, NULL, -1) OVER (ORDER BY id) AS l FROM g WHERE id < 4 ORDER BY id"), "NULL NULL NULL");
    EXPECT_EQ(t.Last("SELECT id, lag(id, v, -1) OVER (ORDER BY id) AS l FROM g ORDER BY id"), "-1 -1 NULL 2 -1 5 3 2 1 7 6 6 9");
    EXPECT_EQ(t.Last("SELECT id, lead(v, 2, id * 100) OVER (ORDER BY id) AS l FROM g WHERE id < 6 ORDER BY id"), "NULL 2 9 400 500");
    EXPECT_EQ(t.Last("SELECT id, ntile(NULL) OVER (ORDER BY id) AS n FROM g WHERE id < 3 ORDER BY id"), "NULL NULL");
    EXPECT_EQ(t.Last("SELECT id, nth_value(id, NULL) OVER (ORDER BY id) AS n FROM g WHERE id < 3 ORDER BY id"), "NULL NULL");
    EXPECT_EQ(t.Last("SELECT id, lag(v, 1, NULL) OVER (ORDER BY id) AS l FROM g WHERE id < 5 ORDER BY id"), "NULL 5 7 NULL");

    // The two types meet, and a default that is a subquery's value is the row's own.
    EXPECT_EQ(t.Last("SELECT id, lag(id, 1, 1.5) OVER (ORDER BY id) AS l FROM g WHERE id < 3 ORDER BY id"), "1.5 1");
    EXPECT_EQ(t.Last("SELECT id, lead(v, 1, (SELECT max(i.v) FROM g i WHERE i.p = g.p)) OVER (PARTITION BY p ORDER BY id) AS l FROM g ORDER BY id"), "7 NULL 2 9 4 4 6 6 8 5 6 NULL 9");
}

TEST_F(ParallelWindowTest, SubqueryAroundAWindow) {
    const SqlTables t;
    const auto over_rows = [&](const std::string& test) { return t.Last("SELECT id, " + test + " AS b FROM g ORDER BY id"); };
    // The ranks are 1 1 6 10 11 1 6 6 1 1 6 11 11.
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) IN (SELECT v FROM g WHERE v > 5)"), "0 0 1 0 0 0 1 1 0 0 1 0 0");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) IN (SELECT v FROM g)"), "1 1 1 NULL NULL 1 1 1 1 1 1 NULL NULL");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) NOT IN (SELECT v FROM g WHERE v > 5)"), "1 1 0 1 1 1 0 0 1 1 0 1 1");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) NOT IN (SELECT v FROM g)"), "0 0 0 NULL NULL 0 0 0 0 0 0 NULL NULL");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) = ANY (SELECT v FROM g WHERE v > 5)"), "0 0 1 0 0 0 1 1 0 0 1 0 0");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) <> ALL (SELECT v FROM g WHERE v > 5)"), "1 1 0 1 1 1 0 0 1 1 0 1 1");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) > ALL (SELECT v FROM g WHERE v < 7)"), "0 0 0 1 1 0 0 0 0 0 0 1 1");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) > ALL (SELECT v FROM g)"), "0 0 0 NULL NULL 0 0 0 0 0 0 NULL NULL");
    // Its value may be NULL, or a default.
    EXPECT_EQ(over_rows("lag(v) OVER (ORDER BY id) IN (SELECT v FROM g WHERE v > 5)"), "NULL 0 1 NULL 0 1 0 0 1 1 0 0 1");
    EXPECT_EQ(over_rows("lag(v, 1, 9) OVER (ORDER BY id) IN (SELECT v FROM g WHERE v > 5)"), "1 0 1 NULL 0 1 0 0 1 1 0 0 1");

    // The subquery may read the outer row, by a key or any other way.
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) IN (SELECT i.v FROM g i WHERE i.p = g.p)"), "NULL NULL NULL NULL NULL 1 1 1 0 0 0 0 NULL");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) NOT IN (SELECT i.v FROM g i WHERE i.p = g.p)"), "NULL NULL NULL NULL NULL 0 0 0 1 1 1 1 NULL");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) IN (SELECT i.v FROM g i WHERE i.p < g.p OR i.id = g.id)"), "0 0 NULL 0 0 1 NULL 1 1 0 0 0 0");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) >= ANY (SELECT i.v FROM g i WHERE i.p = g.p)"), "NULL NULL 1 1 1 1 1 1 0 0 0 0 1");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY o) = (SELECT max(i.v) + 1 FROM g i WHERE i.p = g.p)"), "0 0 0 1 0 0 0 0 0 NULL NULL NULL 0");

    // Over groups, 1's count is 6, 3's 1, the others' 3, so the ranks are 4, 2, 1 and 2.
    const auto over_groups = [&](const std::string& test) { return t.Last("SELECT p, " + test + " AS b FROM g GROUP BY p ORDER BY p"); };
    EXPECT_EQ(over_groups("rank() OVER (ORDER BY count(*)) IN (SELECT v FROM g WHERE v < 4)"), "0 1 1 1");
    EXPECT_EQ(over_groups("rank() OVER (ORDER BY count(*)) NOT IN (SELECT v FROM g WHERE v < 4)"), "1 0 0 0");
    EXPECT_EQ(over_groups("rank() OVER (ORDER BY count(*)) = ANY (SELECT i.v FROM g i WHERE i.p = g.p)"), "1 0 0 0");
    EXPECT_EQ(over_groups("rank() OVER (ORDER BY count(*)) <> ALL (SELECT v FROM g WHERE v < 4)"), "1 0 0 0");
    EXPECT_EQ(over_groups("rank() OVER (ORDER BY count(*)) > ALL (SELECT v FROM g WHERE v < 3)"), "1 0 0 0");

    // No row, no group, and one group over no row.
    EXPECT_EQ(t.Last("SELECT rank() OVER (ORDER BY o) IN (SELECT 1) AS b FROM g WHERE 1 = 0"), "");
    EXPECT_EQ(t.Last("SELECT rank() OVER (ORDER BY count(*)) IN (SELECT 1) AS b FROM g WHERE 1 = 0 GROUP BY p"), "");
    EXPECT_EQ(t.Last("SELECT rank() OVER (ORDER BY count(*)) IN (SELECT 1) AS b FROM g WHERE 1 = 0"), "1");

    // A subquery inside the window: its argument and either kind of key.
    EXPECT_EQ(over_rows("sum((SELECT max(i.v) FROM g i WHERE i.p = g.p)) OVER (PARTITION BY p)"), "54 54 54 54 54 18 18 18 8 NULL NULL NULL 54");
    EXPECT_EQ(over_rows("count(*) OVER (PARTITION BY (SELECT count(*) FROM g i WHERE i.p = g.p))"), "6 6 6 6 6 3 3 3 1 3 3 3 6");
    EXPECT_EQ(over_rows("rank() OVER (ORDER BY (SELECT sum(i.v) FROM g i WHERE i.p = g.p))"), "5 5 5 5 5 2 2 2 1 11 11 11 5");
    EXPECT_EQ(over_rows("count(*) OVER (PARTITION BY EXISTS (SELECT 1 FROM g i WHERE i.p = g.p AND i.v > 8))"), "6 6 6 6 6 7 7 7 7 7 7 7 6");
}

}  // namespace
}  // namespace shilmandb::parallel
