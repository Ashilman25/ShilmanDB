#include <gtest/gtest.h>
#include <unistd.h>
#include "catalog/schema.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/decimal.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/vector.hpp"
#include "parser/ast.hpp"
#include "reference/expression_evaluator.hpp"
#include "reference/reference.hpp"
#include "types/column_type.hpp"
#include "types/tuple.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace shilmandb::parallel {

namespace {

using ExprPtr = std::unique_ptr<Expression>;
using Op = BinaryOp::Op;

// A column read by position, as the planner's binder leaves it.
ExprPtr Col(const std::string& name, uint32_t index) {
    auto c = std::make_unique<ColumnRef>();
    c->column_name = name;
    c->bound_index = index;
    return c;
}

// A literal holding v.
ExprPtr Lit(Value v) {
    auto l = std::make_unique<Literal>();
    l->value = std::move(v);
    return l;
}

// A decimal literal read the way the parser reads one, text kept.
ExprPtr Dec(const std::string& text) {
    auto l = std::make_unique<Literal>();
    l->value = Value(std::stod(text));
    l->text = text;
    return l;
}

ExprPtr Int(int32_t v) { return Lit(Value(v)); }
ExprPtr Str(const std::string& s) { return Lit(Value(s)); }

// A NULL literal, as the parser leaves one: Value() with no text.
ExprPtr Null() { return Lit(Value()); }

// `x IS NULL`, or `x IS NOT NULL` when negated.
ExprPtr IsNull(ExprPtr x, bool negated = false) {
    auto n = std::make_unique<NullTest>();
    n->operand = std::move(x);
    n->negated = negated;
    return n;
}

ExprPtr Bin(Op op, ExprPtr l, ExprPtr r) {
    auto b = std::make_unique<BinaryOp>();
    b->op = op;
    b->left = std::move(l);
    b->right = std::move(r);
    return b;
}

ExprPtr Un(UnaryOp::Op op, ExprPtr x) {
    auto u = std::make_unique<UnaryOp>();
    u->op = op;
    u->operand = std::move(x);
    return u;
}

// `lhs IN (values...)` as the parser builds it: a right-nested OR of equalities.
ExprPtr In(const Expression& lhs, std::vector<ExprPtr> values) {
    ExprPtr result = Bin(Op::EQ, lhs.Clone(), std::move(values.back()));
    values.pop_back();
    while (!values.empty()) {
        ExprPtr next = Bin(Op::EQ, lhs.Clone(), std::move(values.back()));
        values.pop_back();
        result = Bin(Op::OR, std::move(next), std::move(result));
    }
    return result;
}

// Clone() drops bound_index, so IN's clones get it back here.
void Rebind(Expression& e, uint32_t index) {
    if (e.type == ExprType::COLUMN_REF) {
        static_cast<ColumnRef&>(e).bound_index = index;
    } else if (e.type == ExprType::BINARY_OP) {
        auto& b = static_cast<BinaryOp&>(e);
        Rebind(*b.left, index);
        Rebind(*b.right, index);
    }
}

// Columns of a hand-built batch plus the layout that maps them.
struct TestBatch {
    InputLayout layout;
    Batch batch;
    std::deque<std::string> strings;                 // bytes the string vectors point at
    std::deque<std::vector<StringRef>> dictionaries;  // entries the dictionary vectors read

    // Adds a column and returns its plan index (also its slot).
    uint32_t Add(const ColumnType& type) {
        const auto index = static_cast<uint32_t>(layout.slot_types.size());
        layout.slot_of_column.push_back(static_cast<int>(index));
        layout.slot_types.push_back(VTypeOf(type));
        layout.slot_precision.push_back(type.id == ColumnTypeId::NUMERIC ? type.precision : 0);
        batch.slots.emplace_back(VTypeOf(type));
        return index;
    }

    uint32_t AddInts(const ColumnType& type, const std::vector<int64_t>& values) {
        const uint32_t c = Add(type);
        for (size_t i = 0; i < values.size(); ++i) batch.slots[c].I64()[i] = values[i];
        return c;
    }

    uint32_t AddDecimals(int precision, int scale, const std::vector<__int128>& raw) {
        const uint32_t c = Add(ColumnType::Numeric(precision, scale));
        Vector& v = batch.slots[c];
        for (size_t i = 0; i < raw.size(); ++i) {
            if (v.Type().wide) {
                v.I128()[i] = raw[i];
            } else {
                v.I64()[i] = static_cast<int64_t>(raw[i]);
            }
        }
        return c;
    }

    uint32_t AddDoubles(const std::vector<double>& values) {
        const uint32_t c = Add(ColumnType::Double());
        for (size_t i = 0; i < values.size(); ++i) batch.slots[c].F64()[i] = values[i];
        return c;
    }

    // Plain strings, or a dictionary of the distinct values with one code per row.
    uint32_t AddStrings(const std::vector<std::string>& values, bool dictionary = false) {
        const uint32_t c = Add(ColumnType::Varchar(100));
        Vector& v = batch.slots[c];
        if (!dictionary) {
            for (size_t i = 0; i < values.size(); ++i) {
                strings.push_back(values[i]);
                v.Str()[i] = StringRef{strings.back().data(), static_cast<uint32_t>(strings.back().size())};
            }
            return c;
        }
        dictionaries.emplace_back();
        std::vector<StringRef>& entries = dictionaries.back();
        std::vector<std::string> seen;
        for (size_t i = 0; i < values.size(); ++i) {
            size_t code = 0;
            while (code < seen.size() && seen[code] != values[i]) ++code;
            if (code == seen.size()) {
                seen.push_back(values[i]);
                strings.push_back(values[i]);
                entries.push_back(StringRef{strings.back().data(), static_cast<uint32_t>(strings.back().size())});
            }
            v.Codes()[i] = static_cast<uint32_t>(code);
        }
        v.SetDictionary(&entries);
        return c;
    }

    // Declares column c nullable; no row is NULL yet.
    void MakeNullable(uint32_t c) {
        layout.slot_nullable.resize(layout.slot_types.size(), 0);
        layout.slot_nullable[c] = 1;
    }

    // Marks rows NULL in column c, which becomes nullable. The values behind stay as written.
    void SetNull(uint32_t c, const std::vector<uint16_t>& rows) {
        MakeNullable(c);
        uint8_t* flags = batch.slots[c].MutableNulls();
        for (uint16_t r : rows) flags[r] = 1;
    }

    // Sets the row count; every row starts active. Dictionaries stay.
    void Finish(uint32_t rows) {
        batch.rows = rows;
        batch.sel.SetAll(rows);
    }
};

std::unique_ptr<CompiledExpr> Compile(const Expression& e, const TestBatch& t) {
    return CompiledExpr::Compile(e, t.layout);
}

// The rows Select keeps, starting from every row.
std::vector<uint16_t> Selected(const CompiledExpr& e, const TestBatch& t) {
    EvalScratch scratch;
    Selection sel;
    sel.SetAll(t.batch.rows);
    e.Select(t.batch, sel, scratch);
    return std::vector<uint16_t>(sel.Data(), sel.Data() + sel.Size());
}

// The rows Select keeps, starting from `rows`.
std::vector<uint16_t> SelectedFrom(const CompiledExpr& e, const TestBatch& t, const std::vector<uint16_t>& rows) {
    EvalScratch scratch;
    Selection sel;
    for (size_t i = 0; i < rows.size(); ++i) sel.Data()[i] = rows[i];
    sel.Resize(static_cast<uint32_t>(rows.size()));
    e.Select(t.batch, sel, scratch);
    return std::vector<uint16_t>(sel.Data(), sel.Data() + sel.Size());
}

// The rows SelectFalse keeps, starting from every row.
std::vector<uint16_t> SelectedFalse(const CompiledExpr& e, const TestBatch& t) {
    EvalScratch scratch;
    Selection sel;
    sel.SetAll(t.batch.rows);
    e.SelectFalse(t.batch, sel, scratch);
    return std::vector<uint16_t>(sel.Data(), sel.Data() + sel.Size());
}

// The rows SelectFalse keeps, starting from `rows`.
std::vector<uint16_t> SelectedFalseFrom(const CompiledExpr& e, const TestBatch& t, const std::vector<uint16_t>& rows) {
    EvalScratch scratch;
    Selection sel;
    for (size_t i = 0; i < rows.size(); ++i) sel.Data()[i] = rows[i];
    sel.Resize(static_cast<uint32_t>(rows.size()));
    e.SelectFalse(t.batch, sel, scratch);
    return std::vector<uint16_t>(sel.Data(), sel.Data() + sel.Size());
}

// Every row's value, in a fresh vector of the expression's type.
Vector EvaluateAll(const CompiledExpr& e, const TestBatch& t) {
    EvalScratch scratch;
    Vector out(e.Type());
    Selection rows;
    rows.SetAll(t.batch.rows);
    e.Evaluate(t.batch, rows, out, scratch);
    return out;
}

// One row's exact decimal, from whichever array the vector uses.
__int128 DecimalAt(const Vector& v, uint32_t row) {
    return v.Type().wide ? v.I128()[row] : static_cast<__int128>(v.I64()[row]);
}

// Runs fn and returns the DatabaseException text, or "" when nothing is thrown.
template <typename Fn>
std::string ErrorOf(Fn fn) {
    try {
        fn();
    } catch (const DatabaseException& e) {
        return e.what();
    }
    return "";
}

std::vector<uint16_t> Rows(std::initializer_list<uint16_t> r) { return std::vector<uint16_t>(r); }

// Three-valued truth: TRUE, FALSE and NULL.
constexpr int T = 1;
constexpr int F = 0;
constexpr int N = -1;

// Each row's truth from Evaluate: 1, 0 or NULL.
std::vector<int> Truth(const CompiledExpr& e, const TestBatch& t) {
    const Vector v = EvaluateAll(e, t);
    std::vector<int> out;
    for (uint32_t r = 0; r < t.batch.rows; ++r) out.push_back(v.IsNullAt(r) ? N : (v.I64()[r] != 0 ? T : F));
    return out;
}

// The rows of a truth list that hold `want`.
std::vector<uint16_t> RowsWith(const std::vector<int>& truth, int want) {
    std::vector<uint16_t> rows;
    for (size_t r = 0; r < truth.size(); ++r) {
        if (truth[r] == want) rows.push_back(static_cast<uint16_t>(r));
    }
    return rows;
}

// Evaluate, Select and SelectFalse all give the expected truths.
void ExpectTruth(const CompiledExpr& e, const TestBatch& t, const std::vector<int>& want, const std::string& what) {
    EXPECT_EQ(Truth(e, t), want) << what;
    EXPECT_EQ(Selected(e, t), RowsWith(want, T)) << what << " (Select)";
    EXPECT_EQ(SelectedFalse(e, t), RowsWith(want, F)) << what << " (SelectFalse)";
}

// Each row's NULL flag from Evaluate.
std::vector<bool> NullFlags(const Vector& v, uint32_t rows) {
    std::vector<bool> out;
    for (uint32_t r = 0; r < rows; ++r) out.push_back(v.IsNullAt(r));
    return out;
}

// Kleene's AND, OR and NOT over T, F and N.
int And3(int a, int b) {
    if (a == F || b == F) return F;
    return (a == N || b == N) ? N : T;
}
int Or3(int a, int b) {
    if (a == T || b == T) return T;
    return (a == N || b == N) ? N : F;
}
int Not3(int a) { return a == N ? N : (a == T ? F : T); }

}  // namespace

TEST(ParallelExpressionTest, CompareDecimalWithLiteral) {
    TestBatch t;
    const uint32_t disc = t.AddDecimals(15, 2, {3, 4, 5, 6, 7, 5});
    t.Finish(6);

    auto expr = Bin(Op::GTE, Col("l_discount", disc), Dec("0.05"));
    auto compiled = Compile(*expr, t);
    EXPECT_EQ(Selected(*compiled, t), Rows({2, 3, 4, 5}));

    const Vector out = EvaluateAll(*compiled, t);
    EXPECT_EQ(compiled->Type().kind, Kind::INTEGER);
    EXPECT_EQ(compiled->Type().result, TypeId::INTEGER);
    const std::vector<int64_t> expected = {0, 0, 1, 1, 1, 1};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(out.I64()[i], expected[i]) << "row " << i;
}

TEST(ParallelExpressionTest, LiteralWithMoreDecimalsThanColumn) {
    TestBatch t;
    const uint32_t disc = t.AddDecimals(15, 2, {3, 4, 5, 6, 7, 5});
    t.Finish(6);
    auto ge = Bin(Op::GTE, Col("l_discount", disc), Dec("0.055"));
    EXPECT_EQ(Selected(*Compile(*ge, t), t), Rows({3, 4}));

    // -0.055 arrives as NEGATE(0.055) and folds to exactly -55 at scale 3.
    TestBatch neg;
    const uint32_t d2 = neg.AddDecimals(15, 2, {-7, -6, -5, -4, 5, 6});
    neg.Finish(6);
    auto gt = Bin(Op::GT, Col("l_discount", d2), Un(UnaryOp::Op::NEGATE, Dec("0.055")));
    EXPECT_EQ(Selected(*Compile(*gt, neg), neg), Rows({2, 3, 4, 5}));
    auto le = Bin(Op::LTE, Col("l_discount", d2), Un(UnaryOp::Op::NEGATE, Dec("0.055")));
    EXPECT_EQ(Selected(*Compile(*le, neg), neg), Rows({0, 1}));
}

TEST(ParallelExpressionTest, MixedScaleAddAndCompare) {
    TestBatch t;
    const uint32_t a = t.AddDecimals(15, 2, {12345, -100, 0, 99999, -5, 1});
    const uint32_t b = t.AddDecimals(12, 4, {12345, 1000000, -1, -99999999, 50000, 0});
    t.Finish(6);

    auto sum = Bin(Op::ADD, Col("a", a), Col("b", b));
    auto compiled = Compile(*sum, t);
    EXPECT_EQ(compiled->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(compiled->Type().scale, 4);
    EXPECT_EQ(compiled->Type().result, TypeId::DECIMAL);
    const Vector out = EvaluateAll(*compiled, t);
    const std::vector<int64_t> expected = {1246845, 990000, -1, -90000099, 49500, 100};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_TRUE(DecimalAt(out, i) == expected[i]) << "row " << i;

    auto gt = Bin(Op::GT, Col("a", a), Col("b", b));
    EXPECT_EQ(Selected(*Compile(*gt, t), t), Rows({0, 2, 3, 5}));

    auto eq99 = Bin(Op::EQ, Bin(Op::ADD, Col("a", a), Col("b", b)), Dec("99.0"));
    EXPECT_EQ(Selected(*Compile(*eq99, t), t), Rows({1}));

    auto eq_neg = Bin(Op::EQ, Bin(Op::ADD, Col("a", a), Col("b", b)), Un(UnaryOp::Op::NEGATE, Dec("9000.0099")));
    EXPECT_EQ(Selected(*Compile(*eq_neg, t), t), Rows({3}));

    auto sub = Bin(Op::SUB, Col("b", b), Col("a", a));
    const Vector diff = EvaluateAll(*Compile(*sub, t), t);
    const std::vector<int64_t> expected_diff = {12345 - 1234500, 1000000 + 10000, -1, -99999999 - 9999900, 50500, -100};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_TRUE(DecimalAt(diff, i) == expected_diff[i]) << "row " << i;
}

TEST(ParallelExpressionTest, DoubleMeetsDecimal) {
    TestBatch t;
    const uint32_t d = t.AddDoubles({1.5, -2.25, 0.1, 3.0, 0.0, 1e10});
    const uint32_t n = t.AddDecimals(15, 2, {200, 1, 333, -7, 5, 10});
    t.Finish(6);

    auto product = Bin(Op::MUL, Col("d", d), Col("n", n));
    auto compiled = Compile(*product, t);
    EXPECT_EQ(compiled->Type().kind, Kind::DOUBLE);
    EXPECT_EQ(compiled->Type().result, TypeId::DECIMAL);
    const Vector out = EvaluateAll(*compiled, t);
    const std::vector<double> ds = {1.5, -2.25, 0.1, 3.0, 0.0, 1e10};
    const std::vector<int64_t> ns = {200, 1, 333, -7, 5, 10};
    for (uint32_t i = 0; i < 6; ++i) {
        EXPECT_EQ(out.F64()[i], ds[i] * DecimalToDouble(ns[i], 2)) << "row " << i;
    }

    // A decimal literal meeting a double is its original double again.
    auto plus = Bin(Op::ADD, Col("d", d), Dec("0.1"));
    const Vector sums = EvaluateAll(*Compile(*plus, t), t);
    for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(sums.F64()[i], ds[i] + 0.1) << "row " << i;

    auto lt = Bin(Op::LT, Col("d", d), Col("n", n));
    EXPECT_EQ(Selected(*Compile(*lt, t), t), Rows({0, 1, 2, 4}));
}

TEST(ParallelExpressionTest, RevenueIsExact) {
    TestBatch t;
    const std::vector<__int128> price = {1234567, 9999999999999, 100, 1, 4590000, 3333};
    const std::vector<__int128> disc = {5, 10, 0, 100, 7, 3};
    const uint32_t p = t.AddDecimals(15, 2, price);
    const uint32_t d = t.AddDecimals(15, 2, disc);
    t.Finish(6);

    auto revenue = Bin(Op::MUL, Col("l_extendedprice", p), Bin(Op::SUB, Int(1), Col("l_discount", d)));
    auto compiled = Compile(*revenue, t);
    EXPECT_EQ(compiled->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(compiled->Type().scale, 4);
    const Vector out = EvaluateAll(*compiled, t);
    for (uint32_t i = 0; i < 6; ++i) {
        EXPECT_TRUE(DecimalAt(out, i) == price[i] * (100 - disc[i])) << "row " << i;
    }
}

TEST(ParallelExpressionTest, WideResultsStayExact) {
    TestBatch t;
    const __int128 nines = 999999999999999999;  // 18 digits, a full NUMERIC(18,0)
    const uint32_t big = t.AddDecimals(18, 0, {nines, -nines, 1, 0, 123, -5});
    const uint32_t wide = t.AddDecimals(38, 0, {nines * nines, 1, 2, 3, 4, 5});
    t.Finish(6);

    // Past INT64_MAX: held in 128 bits, still exact.
    auto times = Bin(Op::MUL, Col("big", big), Int(100));
    auto compiled = Compile(*times, t);
    EXPECT_EQ(compiled->Type().kind, Kind::DECIMAL);
    EXPECT_TRUE(compiled->Type().wide);
    const Vector out = EvaluateAll(*compiled, t);
    EXPECT_TRUE(DecimalAt(out, 0) == nines * 100);
    EXPECT_TRUE(DecimalAt(out, 1) == -nines * 100);

    auto plus = Bin(Op::ADD, Col("big", big), Col("big", big));
    const Vector sums = EvaluateAll(*Compile(*plus, t), t);
    EXPECT_TRUE(DecimalAt(sums, 0) == nines * 2);

    // Past 38 digits throws, only for the rows evaluated.
    auto square = Bin(Op::MUL, Col("wide", wide), Col("wide", wide));
    auto sq = Compile(*square, t);
    EXPECT_EQ(ErrorOf([&] { (void)EvaluateAll(*sq, t); }), "NUMERIC result is too wide");
    EvalScratch scratch;
    Vector small(sq->Type());
    Selection rest;
    for (uint16_t i = 1; i < 6; ++i) rest.Data()[i - 1] = i;
    rest.Resize(5);
    sq->Evaluate(t.batch, rest, small, scratch);
    EXPECT_TRUE(DecimalAt(small, 5) == 25);
}

TEST(ParallelExpressionTest, DivisionRules) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {7, -7, 7, 0, 1, -1});
    const uint32_t y = t.AddInts(ColumnType::Integer(), {2, 2, -2, 5, 0, 3});
    const uint32_t n = t.AddDecimals(15, 2, {150, -150, 0, 1, -1, 99});
    const uint32_t d = t.AddDoubles({0.0, -0.0, 1.0, 2.0, 0.0, -0.0});
    const uint32_t b = t.AddInts(ColumnType::BigInt(), {-9, 9, 10, 11, 12, 13});
    t.Finish(6);

    auto int_div = Bin(Op::DIV, Col("x", x), Col("y", y));
    auto compiled = Compile(*int_div, t);
    EXPECT_EQ(compiled->Type().kind, Kind::INTEGER);
    EXPECT_EQ(compiled->Type().result, TypeId::INTEGER);
    EXPECT_EQ(ErrorOf([&] { (void)EvaluateAll(*compiled, t); }), "Division by zero");

    EvalScratch scratch;
    Vector out(compiled->Type());
    Selection nonzero;
    const std::vector<uint16_t> rows = {0, 1, 2, 3, 5};
    for (size_t i = 0; i < rows.size(); ++i) nonzero.Data()[i] = rows[i];
    nonzero.Resize(5);
    compiled->Evaluate(t.batch, nonzero, out, scratch);
    EXPECT_EQ(out.I64()[0], 3);
    EXPECT_EQ(out.I64()[1], -3);
    EXPECT_EQ(out.I64()[2], -3);
    EXPECT_EQ(out.I64()[3], 0);
    EXPECT_EQ(out.I64()[5], 0);

    auto by_zero = Bin(Op::DIV, Col("x", x), Int(0));
    EXPECT_EQ(ErrorOf([&] { (void)EvaluateAll(*Compile(*by_zero, t), t); }), "Division by zero");

    auto big_div = Bin(Op::DIV, Col("b", b), Int(4));
    auto big_compiled = Compile(*big_div, t);
    EXPECT_EQ(big_compiled->Type().result, TypeId::BIGINT);
    EXPECT_EQ(EvaluateAll(*big_compiled, t).I64()[0], -2);

    // A decimal or double side divides as doubles; any zero divisor gives +infinity.
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<ExprPtr> zero_divisors;
    zero_divisors.push_back(Int(0));
    zero_divisors.push_back(Dec("0.0"));
    zero_divisors.push_back(Un(UnaryOp::Op::NEGATE, Dec("0.0")));
    zero_divisors.push_back(Col("d", d));
    for (auto& divisor : zero_divisors) {
        auto dec_div = Bin(Op::DIV, Col("n", n), divisor->Clone());
        if (divisor->type == ExprType::COLUMN_REF) Rebind(*static_cast<BinaryOp&>(*dec_div).right, d);
        auto c = Compile(*dec_div, t);
        EXPECT_EQ(c->Type().kind, Kind::DOUBLE);
        EXPECT_EQ(c->Type().result, TypeId::DECIMAL);
        const Vector q = EvaluateAll(*c, t);
        const bool column = divisor->type == ExprType::COLUMN_REF;
        for (uint32_t i : {0u, 1u, 4u, 5u}) EXPECT_EQ(q.F64()[i], inf) << "row " << i;
        if (!column) {
            EXPECT_EQ(q.F64()[2], inf);  // 0 / 0 is +infinity too, as today
        }
    }

    auto dec_by_int = Bin(Op::DIV, Col("n", n), Col("y", y));
    const Vector q = EvaluateAll(*Compile(*dec_by_int, t), t);
    EXPECT_EQ(q.F64()[0], 1.5 / 2.0);
    EXPECT_EQ(q.F64()[4], inf);  // -0.01 / 0 is +infinity, not -infinity
}

TEST(ParallelExpressionTest, ShortCircuitSkipsErrors) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {0, 5, 20, 0, 2, -10});
    t.Finish(6);

    auto and_expr = Bin(Op::AND, Bin(Op::NEQ, Col("x", x), Int(0)),
                        Bin(Op::GT, Bin(Op::DIV, Int(10), Col("x", x)), Int(1)));
    auto and_c = Compile(*and_expr, t);
    EXPECT_EQ(Selected(*and_c, t), Rows({1, 4}));
    const Vector and_v = EvaluateAll(*and_c, t);
    const std::vector<int64_t> and_expected = {0, 1, 0, 0, 1, 0};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(and_v.I64()[i], and_expected[i]) << "row " << i;

    auto or_expr = Bin(Op::OR, Bin(Op::EQ, Col("x", x), Int(0)),
                       Bin(Op::GT, Bin(Op::DIV, Int(10), Col("x", x)), Int(1)));
    auto or_c = Compile(*or_expr, t);
    EXPECT_EQ(Selected(*or_c, t), Rows({0, 1, 3, 4}));
    const Vector or_v = EvaluateAll(*or_c, t);
    const std::vector<int64_t> or_expected = {1, 1, 0, 1, 1, 0};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(or_v.I64()[i], or_expected[i]) << "row " << i;

    // From a partial selection the OR keeps only rows it was given.
    EXPECT_EQ(SelectedFrom(*or_c, t, {1, 2, 3}), Rows({1, 3}));

    // Without the guard, the zero rows throw.
    auto unguarded = Bin(Op::GT, Bin(Op::DIV, Int(10), Col("x", x)), Int(1));
    EXPECT_EQ(ErrorOf([&] { (void)Selected(*Compile(*unguarded, t), t); }), "Division by zero");
}

TEST(ParallelExpressionTest, InListIsOneProbe) {
    for (const bool dictionary : {false, true}) {
        TestBatch t;
        const uint32_t mode = t.AddStrings({"MAIL", "SHIP", "AIR", "TRUCK", "MAIL", "RAIL"}, dictionary);
        t.Finish(6);

        auto col = Col("l_shipmode", mode);
        std::vector<ExprPtr> values;
        values.push_back(Str("MAIL"));
        values.push_back(Str("SHIP"));
        auto in = In(*col, std::move(values));
        Rebind(*in, mode);
        const std::vector<uint16_t> probe = Selected(*Compile(*in, t), t);

        // The same terms evaluated one at a time, then joined.
        std::vector<bool> any(6, false);
        for (const char* v : {"MAIL", "SHIP"}) {
            auto eq = Bin(Op::EQ, Col("l_shipmode", mode), Str(v));
            for (uint16_t r : Selected(*Compile(*eq, t), t)) any[r] = true;
        }
        std::vector<uint16_t> by_terms;
        for (uint16_t r = 0; r < 6; ++r) {
            if (any[r]) by_terms.push_back(r);
        }
        EXPECT_EQ(probe, by_terms) << "dictionary " << dictionary;
        EXPECT_EQ(probe, Rows({0, 1, 4}));
    }

    // Numbers: a literal with more decimals than the column never matches.
    TestBatch t;
    const uint32_t n = t.AddDecimals(15, 2, {5, 700, 6, 55, 0, 700});
    const uint32_t i = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    t.Finish(6);
    std::vector<ExprPtr> nums;
    nums.push_back(Dec("0.05"));
    nums.push_back(Dec("0.055"));
    nums.push_back(Int(7));
    auto ncol = Col("n", n);
    auto nin = In(*ncol, std::move(nums));
    Rebind(*nin, n);
    EXPECT_EQ(Selected(*Compile(*nin, t), t), Rows({0, 1, 5}));

    std::vector<ExprPtr> ints;
    ints.push_back(Int(2));
    ints.push_back(Dec("4.0"));
    ints.push_back(Dec("5.5"));
    auto icol = Col("i", i);
    auto iin = In(*icol, std::move(ints));
    Rebind(*iin, i);
    EXPECT_EQ(Selected(*Compile(*iin, t), t), Rows({1, 3}));
}

TEST(ParallelExpressionTest, LikeFastPathsMatchMatchLike) {
    const std::vector<std::string> values = {
        "PROMO BURNISHED COPPER", "LARGE POLISHED BRASS", "forest green metal", "abcdef", "PROMO%x", "%BRASS",
    };
    const std::vector<std::string> patterns = {"PROMO%", "%BRASS", "%green%", "a_c%", "%", "PROMO", "%a%c%"};
    for (const bool dictionary : {false, true}) {
        TestBatch t;
        const uint32_t s = t.AddStrings(values, dictionary);
        t.Finish(6);
        for (const std::string& pattern : patterns) {
            auto like = Bin(Op::LIKE, Col("p_type", s), Str(pattern));
            std::vector<uint16_t> expected;
            for (uint16_t r = 0; r < 6; ++r) {
                if (reference::MatchLike(values[r], pattern)) expected.push_back(r);
            }
            EXPECT_EQ(Selected(*Compile(*like, t), t), expected) << pattern << " dictionary " << dictionary;
        }
    }

    // A pattern that isn't a literal goes through MatchLike row by row.
    const std::vector<std::string> strs = {"abc", "abc", "xyz", "", "a", "%"};
    const std::vector<std::string> pats = {"a%", "_b_", "%z", "%", "", "%_"};
    TestBatch t;
    const uint32_t s = t.AddStrings(strs);
    const uint32_t p = t.AddStrings(pats);
    t.Finish(6);
    std::vector<uint16_t> expected;
    for (uint16_t r = 0; r < 6; ++r) {
        if (reference::MatchLike(strs[r], pats[r])) expected.push_back(r);
    }
    auto like = Bin(Op::LIKE, Col("s", s), Col("p", p));
    EXPECT_EQ(Selected(*Compile(*like, t), t), expected);
    EXPECT_EQ(expected, Rows({0, 1, 2, 3}));
}

TEST(ParallelExpressionTest, CaseEvaluatesBranchesOnTheirRows) {
    TestBatch t;
    const uint32_t prio =
        t.AddStrings({"1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW", "1-URGENT"}, true);
    const uint32_t x = t.AddInts(ColumnType::Integer(), {0, 5, 20, 0, 2, -10});
    t.Finish(6);

    // Q12's two CASEs.
    auto high = std::make_unique<CaseExpression>();
    high->when_clauses.emplace_back(Bin(Op::OR, Bin(Op::EQ, Col("o_orderpriority", prio), Str("1-URGENT")),
                                        Bin(Op::EQ, Col("o_orderpriority", prio), Str("2-HIGH"))),
                                    Int(1));
    high->else_clause = Int(0);
    auto low = std::make_unique<CaseExpression>();
    low->when_clauses.emplace_back(Bin(Op::AND, Bin(Op::NEQ, Col("o_orderpriority", prio), Str("1-URGENT")),
                                       Bin(Op::NEQ, Col("o_orderpriority", prio), Str("2-HIGH"))),
                                   Int(1));
    low->else_clause = Int(0);

    const Vector hv = EvaluateAll(*Compile(*high, t), t);
    const Vector lv = EvaluateAll(*Compile(*low, t), t);
    const std::vector<int64_t> high_expected = {1, 1, 0, 0, 0, 1};
    for (uint32_t i = 0; i < 6; ++i) {
        EXPECT_EQ(hv.I64()[i], high_expected[i]) << "row " << i;
        EXPECT_EQ(lv.I64()[i], 1 - high_expected[i]) << "row " << i;
    }

    // A branch that would divide by zero runs only on its own rows.
    auto guarded = std::make_unique<CaseExpression>();
    guarded->when_clauses.emplace_back(Bin(Op::NEQ, Col("x", x), Int(0)), Bin(Op::DIV, Int(10), Col("x", x)));
    guarded->else_clause = Un(UnaryOp::Op::NEGATE, Int(1));
    const Vector gv = EvaluateAll(*Compile(*guarded, t), t);
    const std::vector<int64_t> guarded_expected = {-1, 2, 0, -1, 5, -1};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(gv.I64()[i], guarded_expected[i]) << "row " << i;

    // Conditions run in order: a later WHEN never sees rows an earlier one took.
    auto ordered = std::make_unique<CaseExpression>();
    ordered->when_clauses.emplace_back(Bin(Op::EQ, Col("x", x), Int(0)), Int(100));
    ordered->when_clauses.emplace_back(Bin(Op::GT, Bin(Op::DIV, Int(10), Col("x", x)), Int(0)), Int(200));
    const Vector ov = EvaluateAll(*Compile(*ordered, t), t);
    const std::vector<int64_t> ordered_expected = {100, 200, 0, 100, 200, 0};  // no ELSE: NULL, placeholder 0
    for (uint32_t i = 0; i < 6; ++i) EXPECT_EQ(ov.I64()[i], ordered_expected[i]) << "row " << i;
    EXPECT_EQ(NullFlags(ov, 6), (std::vector<bool>{false, false, true, false, false, true}));

    // Mixed branch types take the common type: exact decimal at the larger scale.
    auto mixed = std::make_unique<CaseExpression>();
    mixed->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Dec("2.5"));
    mixed->else_clause = Col("x", x);
    auto mc = Compile(*mixed, t);
    EXPECT_EQ(mc->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(mc->Type().scale, 1);
    const Vector mv = EvaluateAll(*mc, t);
    const std::vector<int64_t> mixed_expected = {0, 25, 25, 0, 20, -100};
    for (uint32_t i = 0; i < 6; ++i) EXPECT_TRUE(DecimalAt(mv, i) == mixed_expected[i]) << "row " << i;

    // String results.
    auto label = std::make_unique<CaseExpression>();
    label->when_clauses.emplace_back(Bin(Op::LIKE, Col("o_orderpriority", prio), Str("1%")), Str("first"));
    label->else_clause = Col("o_orderpriority", prio);
    auto label_c = Compile(*label, t);  // string results may point into the tree's constants
    const Vector sv = EvaluateAll(*label_c, t);
    EXPECT_EQ(View(sv.StrAt(0)), "first");
    EXPECT_EQ(View(sv.StrAt(1)), "2-HIGH");
    EXPECT_EQ(View(sv.StrAt(5)), "first");
}

TEST(ParallelExpressionTest, DictionaryPredicateOncePerEntry) {
    const std::vector<std::string> entries = {"AIR", "MAIL", "SHIP"};
    std::vector<std::string> values(kBatchSize);
    for (uint32_t i = 0; i < kBatchSize; ++i) values[i] = entries[(i * 7 + i / 5) % 3];

    TestBatch dict;
    const uint32_t dc = dict.AddStrings(values, true);
    dict.Finish(kBatchSize);
    ASSERT_TRUE(dict.batch.slots[dc].IsDictionary());
    ASSERT_EQ(dict.batch.slots[dc].Entries().size(), 3u);
    TestBatch plain;
    const uint32_t pc = plain.AddStrings(values, false);
    plain.Finish(kBatchSize);

    // Every third row, so the partial path runs too.
    std::vector<uint16_t> some;
    for (uint16_t r = 0; r < kBatchSize; r += 3) some.push_back(r);

    auto make = [](uint32_t c, int which) -> ExprPtr {
        switch (which) {
            case 0:
                return Bin(Op::EQ, Col("m", c), Str("MAIL"));
            case 1:
                return Bin(Op::LT, Str("AIR"), Col("m", c));
            case 2: {
                auto col = Col("m", c);
                std::vector<ExprPtr> v;
                v.push_back(Str("MAIL"));
                v.push_back(Str("SHIP"));
                auto in = In(*col, std::move(v));
                Rebind(*in, c);
                return in;
            }
            case 3:
                return Bin(Op::LIKE, Col("m", c), Str("%AI%"));
            default:
                return Un(UnaryOp::Op::NOT, Bin(Op::LIKE, Col("m", c), Str("_HIP")));
        }
    };
    for (int which = 0; which < 5; ++which) {
        auto on_dict = Compile(*make(dc, which), dict);
        auto on_plain = Compile(*make(pc, which), plain);
        const std::vector<uint16_t> want = Selected(*on_plain, plain);
        EXPECT_EQ(Selected(*on_dict, dict), want) << "predicate " << which;
        EXPECT_FALSE(want.empty());
        EXPECT_EQ(SelectedFrom(*on_dict, dict, some), SelectedFrom(*on_plain, plain, some)) << "predicate " << which;
        const Vector dv = EvaluateAll(*on_dict, dict);
        const Vector pv = EvaluateAll(*on_plain, plain);
        for (uint32_t i = 0; i < kBatchSize; ++i) ASSERT_EQ(dv.I64()[i], pv.I64()[i]) << "row " << i;
    }
}

TEST(ParallelExpressionTest, CompileErrorsUseTodaysText) {
    TestBatch t;
    const uint32_t i = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    const uint32_t s = t.AddStrings({"a", "b", "c", "d", "e", "f"});
    const uint32_t dt = t.AddInts(ColumnType::Date(), {1, 2, 3, 4, 5, 6});
    t.Finish(6);

    auto error = [&](ExprPtr e) { return ErrorOf([&] { (void)Compile(*e, t); }); };
    EXPECT_EQ(error(Bin(Op::ADD, Col("s", s), Int(1))), "Type mismatch in arithmetic");
    EXPECT_EQ(error(Bin(Op::ADD, Col("dt", dt), Col("i", i))), "Type mismatch in arithmetic");
    EXPECT_EQ(error(Bin(Op::MUL, Col("s", s), Col("s", s))), "Arithmetic not supported for this type");
    EXPECT_EQ(error(Bin(Op::SUB, Col("dt", dt), Col("dt", dt))), "Arithmetic not supported for this type");
    EXPECT_EQ(error(Bin(Op::EQ, Col("s", s), Int(1))), "Type mismatch in comparison");
    EXPECT_EQ(error(Bin(Op::LT, Col("dt", dt), Int(1))), "Type mismatch in comparison");
    EXPECT_EQ(error(Bin(Op::GT, Col("s", s), Dec("1.5"))), "Type mismatch in comparison");
    EXPECT_EQ(error(Un(UnaryOp::Op::NEGATE, Col("dt", dt))), "NEGATE not supported for this type");
    EXPECT_EQ(error(Un(UnaryOp::Op::NEGATE, Col("s", s))), "NEGATE not supported for this type");

    auto agg = std::make_unique<Aggregate>();
    agg->func = Aggregate::Func::SUM;
    agg->arg = Col("i", i);
    EXPECT_EQ(error(std::move(agg)), "Cannot evaluate AGGREGATE or STAR expression in this context");
    EXPECT_EQ(error(std::make_unique<StarExpr>()), "Cannot evaluate AGGREGATE or STAR expression in this context");

    // The planner never hands over a subquery; one that reaches here is an internal error.
    auto sub = std::make_unique<SubqueryExpr>();
    sub->kind = SubqueryExpr::Kind::IN;
    sub->lhs = Col("i", i);
    EXPECT_EQ(error(Bin(Op::AND, Bin(Op::GT, Col("i", i), Int(1)), std::move(sub))), "the parallel executor can't run a subquery in an expression");
    try {
        (void)Compile(SubqueryExpr{}, t);
        ADD_FAILURE() << "a subquery compiled";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State(), sqlstate::kInternalError);
    }

    auto unbound = std::make_unique<ColumnRef>();
    unbound->column_name = "l_mystery";
    EXPECT_NE(error(std::move(unbound)).find("l_mystery"), std::string::npos);
    EXPECT_NE(error(Col("l_missing", 99)).find("l_missing"), std::string::npos);

    // A DATE against a string literal converts the literal once.
    auto date_eq = Bin(Op::EQ, Col("dt", dt), Str("1970-01-03"));
    EXPECT_EQ(Selected(*Compile(*date_eq, t), t), Rows({1}));
}

TEST(ParallelExpressionTest, IntendedCompileTimeRejections) {
    // These fail at compile time on purpose, even if no row would reach them.
    TestBatch t;
    const uint32_t i = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    const uint32_t s = t.AddStrings({"a", "b", "c", "d", "e", "f"});
    const uint32_t dt = t.AddInts(ColumnType::Date(), {1, 2, 3, 4, 5, 6});
    t.Finish(6);
    auto error = [&](ExprPtr e) { return ErrorOf([&] { (void)Compile(*e, t); }); };

    // LIKE on a side that isn't text (today compares ToString() texts).
    EXPECT_NE(error(Bin(Op::LIKE, Col("i", i), Str("1%"))).find("LIKE"), std::string::npos);

    // A DATE against a string that isn't a constant: no such operator, as in Postgres.
    auto date_vs_column = Bin(Op::EQ, Col("dt", dt), Col("s", s));
    try {
        (void)Compile(*date_vs_column, t);
        ADD_FAILURE() << "compiled";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State().Code(), "42883");
        EXPECT_STREQ(e.what(), "a DATE can only be compared with a constant string");
    }

    // A malformed date literal is refused once, at compile time, with 22007.
    auto bad_date = Bin(Op::LT, Col("dt", dt), Str("not-a-date"));
    try {
        (void)Compile(*bad_date, t);
        ADD_FAILURE() << "compiled";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State().Code(), "22007");
        EXPECT_STREQ(e.what(), "invalid date: 'not-a-date'");
    }

    // A CASE mixing strings and numbers, or dates and a string that isn't a constant.
    auto mixed = std::make_unique<CaseExpression>();
    mixed->when_clauses.emplace_back(Bin(Op::GT, Col("i", i), Int(3)), Str("big"));
    mixed->else_clause = Int(0);
    EXPECT_EQ(error(std::move(mixed)), "CASE results have types that don't mix");
    auto dates = std::make_unique<CaseExpression>();
    dates->when_clauses.emplace_back(Bin(Op::GT, Col("i", i), Int(3)), Col("dt", dt));
    dates->else_clause = Col("s", s);
    EXPECT_EQ(error(std::move(dates)), "CASE results have types that don't mix");
}

TEST(ParallelExpressionTest, CaseReadsConstantStringNextToDates) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 2, 9, 0, 4});
    const uint32_t dt = t.AddInts(ColumnType::Date(), {10, 11, 12, 13, 14, 15});
    t.Finish(6);

    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Col("dt", dt));
    c->else_clause = Str("1970-01-05");
    auto compiled = Compile(*c, t);
    EXPECT_EQ(compiled->Type().kind, Kind::DATE);
    const Vector v = EvaluateAll(*compiled, t);
    const std::vector<int64_t> expected = {4, 11, 4, 13, 4, 15};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(v.I64()[r], expected[r]) << "row " << r;
}

TEST(ParallelExpressionTest, IntendedDifferencesFromToday) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {5, -1, 2, 0, 9, -4});
    t.Finish(6);
    const Schema schema({Column("x", TypeId::INTEGER)});
    const Tuple positive(std::vector<Value>{Value(int32_t{5})}, schema);
    const Tuple negative(std::vector<Value>{Value(int32_t{-1})}, schema);

    // A CASE has one static type: 7 is DECIMAL, so / 2 is 3.5 (today 3).
    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(0)), Int(7));
    c->else_clause = Dec("0.5");
    auto half = Bin(Op::DIV, std::move(c), Int(2));
    auto compiled = Compile(*half, t);
    EXPECT_EQ(compiled->Type().kind, Kind::DOUBLE);
    const Vector v = EvaluateAll(*compiled, t);
    EXPECT_EQ(v.F64()[0], 3.5);
    EXPECT_EQ(v.F64()[1], 0.25);
    const Value today = reference::EvaluateExpression(half.get(), positive, schema);
    EXPECT_EQ(today.type_, TypeId::INTEGER);
    EXPECT_EQ(today.integer_, 3);

    // No ELSE over text or dates: NULL, '' or day 0 behind (today INTEGER 0).
    auto text = std::make_unique<CaseExpression>();
    text->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(0)), Str("yes"));
    auto text_c = Compile(*text, t);
    const Vector tv = EvaluateAll(*text_c, t);
    EXPECT_EQ(View(tv.StrAt(0)), "yes");
    EXPECT_EQ(View(tv.StrAt(1)), "");
    EXPECT_FALSE(tv.IsNullAt(0));
    EXPECT_TRUE(tv.IsNullAt(1));
    EXPECT_EQ(reference::EvaluateExpression(text.get(), negative, schema).type_, TypeId::INTEGER);

    auto day = std::make_unique<CaseExpression>();
    day->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(0)), Lit(Value::MakeDate(10)));
    auto day_c = Compile(*day, t);
    EXPECT_EQ(day_c->Type().kind, Kind::DATE);
    const Vector dv = EvaluateAll(*day_c, t);
    EXPECT_EQ(dv.I64()[0], 10);
    EXPECT_EQ(dv.I64()[1], 0);
    EXPECT_TRUE(dv.IsNullAt(1));
    EXPECT_EQ(reference::EvaluateExpression(day.get(), negative, schema).type_, TypeId::INTEGER);
}

TEST(ParallelExpressionTest, WideComparisonsAtExactTies) {
    // a is NUMERIC(38,2), held wide; b is NUMERIC(20,4). a needs two more
    // decimals, so `a op b` shifts the left side and `b op a` the right.
    const std::vector<__int128> as = {12345, 12345, 12345, -12345, -12345, -12345, 0, 7};
    const std::vector<__int128> bs = {1234500, 1234501, 1234499, -1234500, -1234499, -1234501, 0, 70001};
    TestBatch t;
    const uint32_t a = t.AddDecimals(38, 2, as);
    const uint32_t b = t.AddDecimals(20, 4, bs);
    t.Finish(8);

    for (const Op op : {Op::EQ, Op::NEQ, Op::LT, Op::LTE, Op::GT, Op::GTE}) {
        for (const bool a_left : {true, false}) {
            auto expr = a_left ? Bin(op, Col("a", a), Col("b", b)) : Bin(op, Col("b", b), Col("a", a));
            std::vector<uint16_t> expected;
            for (uint16_t r = 0; r < 8; ++r) {
                const __int128 l = a_left ? as[r] * 100 : bs[r];
                const __int128 rr = a_left ? bs[r] : as[r] * 100;
                const bool hit = op == Op::EQ ? l == rr : op == Op::NEQ ? l != rr : op == Op::LT ? l < rr
                               : op == Op::LTE ? l <= rr : op == Op::GT ? l > rr : l >= rr;
                if (hit) expected.push_back(r);
            }
            auto compiled = Compile(*expr, t);
            EXPECT_EQ(Selected(*compiled, t), expected) << "op " << static_cast<int>(op) << " a_left " << a_left;
            const Vector v = EvaluateAll(*compiled, t);
            for (uint16_t r = 0; r < 8; ++r) {
                const bool hit = std::find(expected.begin(), expected.end(), r) != expected.end();
                EXPECT_EQ(v.I64()[r], hit ? 1 : 0) << "op " << static_cast<int>(op) << " row " << r;
            }
        }
    }
}

TEST(ParallelExpressionTest, ProductPastScale38IsDouble) {
    TestBatch t;
    const std::vector<int64_t> xs = {0, 1, -3, 20, 5, -1};
    const uint32_t x = t.AddInts(ColumnType::Integer(), xs);
    t.Finish(6);

    // Ten multiplications by 1.0425 add up to 40 decimals: past 38, so doubles.
    auto chain = [&] {
        ExprPtr e = Col("x", x);
        for (int k = 0; k < 10; ++k) e = Bin(Op::MUL, std::move(e), Dec("1.0425"));
        return e;
    };
    auto close = [](double a, double b) {
        const double diff = a > b ? a - b : b - a;
        const double size = std::max({1.0, a > 0 ? a : -a, b > 0 ? b : -b});
        return diff <= 1e-12 * size;
    };
    auto expected = [&](int64_t v) {
        double d = static_cast<double>(v);
        for (int k = 0; k < 10; ++k) d *= 1.0425;
        return d;
    };

    auto plain = Compile(*chain(), t);
    EXPECT_EQ(plain->Type().kind, Kind::DOUBLE);
    EXPECT_EQ(plain->Type().result, TypeId::DECIMAL);
    const Vector pv = EvaluateAll(*plain, t);
    for (uint32_t r = 0; r < 6; ++r) EXPECT_TRUE(close(pv.F64()[r], expected(xs[r]))) << "row " << r;

    // Under a WHEN no row takes, and under one some rows take.
    for (const int limit : {100, 0}) {
        auto c = std::make_unique<CaseExpression>();
        c->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(limit)), chain());
        c->else_clause = Int(0);
        auto compiled = Compile(*c, t);
        EXPECT_EQ(compiled->Type().kind, Kind::DOUBLE);
        const Vector v = EvaluateAll(*compiled, t);
        for (uint32_t r = 0; r < 6; ++r) {
            const double want = xs[r] > limit ? expected(xs[r]) : 0.0;
            EXPECT_TRUE(close(v.F64()[r], want)) << "limit " << limit << " row " << r;
        }
    }
}

TEST(ParallelExpressionTest, InProbeMatchesOrChainOnWideColumn) {
    // 10^38 - 1 rounds to the double 1e38, so it equals 1e38.
    __int128 max = 1;
    for (int k = 0; k < 38; ++k) max *= 10;
    max -= 1;
    TestBatch t;
    const uint32_t c = t.AddDecimals(38, 0, {max, 1, 2, -max, 0, 5});
    t.Finish(6);

    const std::vector<std::vector<std::string>> lists = {{"1e38", "1"}, {"1e38", "1e40"}};
    const std::vector<std::vector<uint16_t>> want = {Rows({0, 1}), Rows({0})};
    for (size_t l = 0; l < lists.size(); ++l) {
        auto col = Col("c", c);
        std::vector<ExprPtr> values;
        for (const std::string& v : lists[l]) values.push_back(v == "1" ? Int(1) : Dec(v));
        auto in = In(*col, std::move(values));
        Rebind(*in, c);
        const std::vector<uint16_t> probe = Selected(*Compile(*in, t), t);

        std::vector<bool> any(6, false);
        for (const std::string& v : lists[l]) {
            auto eq = Bin(Op::EQ, Col("c", c), v == "1" ? Int(1) : Dec(v));
            for (uint16_t r : Selected(*Compile(*eq, t), t)) any[r] = true;
        }
        std::vector<uint16_t> chain;
        for (uint16_t r = 0; r < 6; ++r) {
            if (any[r]) chain.push_back(r);
        }
        EXPECT_EQ(probe, chain) << "list " << l;
        EXPECT_EQ(probe, want[l]) << "list " << l;
    }
}

TEST(ParallelExpressionTest, FastAndCheckedWideMathAgree) {
    // The same values as narrow NUMERIC(18,s) columns, whose digit bound lets the
    // kernels skip checks, and as wide NUMERIC(38,s) columns, which are checked.
    std::mt19937_64 rng(42);
    const int64_t limit = 999'999'999'999'999'999;
    std::uniform_int_distribution<int64_t> any(-limit, limit);
    std::vector<__int128> as(kBatchSize), bs(kBatchSize);
    for (uint32_t r = 0; r < kBatchSize; ++r) {
        as[r] = any(rng);
        bs[r] = any(rng);
    }
    TestBatch t;
    const uint32_t na = t.AddDecimals(18, 2, as);
    const uint32_t nb = t.AddDecimals(18, 4, bs);
    const uint32_t wa = t.AddDecimals(38, 2, as);
    const uint32_t wb = t.AddDecimals(38, 4, bs);
    t.Finish(kBatchSize);

    for (const Op op : {Op::ADD, Op::SUB, Op::MUL}) {
        auto fast = Compile(*Bin(op, Col("na", na), Col("nb", nb)), t);
        auto checked = Compile(*Bin(op, Col("wa", wa), Col("wb", wb)), t);
        auto mixed = Compile(*Bin(op, Col("na", na), Col("wb", wb)), t);
        ASSERT_TRUE(fast->Type().wide);
        ASSERT_EQ(fast->Type(), checked->Type());
        ASSERT_EQ(fast->Type(), mixed->Type());
        const Vector fv = EvaluateAll(*fast, t);
        const Vector cv = EvaluateAll(*checked, t);
        const Vector mv = EvaluateAll(*mixed, t);
        for (uint32_t r = 0; r < kBatchSize; ++r) {
            const __int128 want = op == Op::ADD ? as[r] * 100 + bs[r] : op == Op::SUB ? as[r] * 100 - bs[r] : as[r] * bs[r];
            ASSERT_TRUE(fv.I128()[r] == want) << "op " << static_cast<int>(op) << " row " << r;
            ASSERT_TRUE(cv.I128()[r] == want) << "op " << static_cast<int>(op) << " row " << r;
            ASSERT_TRUE(mv.I128()[r] == want) << "op " << static_cast<int>(op) << " row " << r;
        }
    }
}

TEST(ParallelExpressionTest, ConstantsFoldExactly) {
    TestBatch t;
    t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    t.Finish(6);

    auto neg = Compile(*Un(UnaryOp::Op::NEGATE, Dec("0.055")), t);
    EXPECT_EQ(neg->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(neg->Type().scale, 3);
    EXPECT_TRUE(DecimalAt(EvaluateAll(*neg, t), 4) == -55);

    auto three = Compile(*Bin(Op::ADD, Int(1), Int(2)), t);
    EXPECT_EQ(three->Type().kind, Kind::INTEGER);
    EXPECT_EQ(EvaluateAll(*three, t).I64()[5], 3);

    // A constant that throws waits for a row to throw on.
    auto bad = Compile(*Bin(Op::DIV, Int(1), Int(0)), t);
    EXPECT_EQ(ErrorOf([&] { (void)EvaluateAll(*bad, t); }), "Division by zero");
    EvalScratch scratch;
    Vector out(bad->Type());
    Selection none;
    none.Resize(0);
    bad->Evaluate(t.batch, none, out, scratch);

    // A wide product folds to a small value; a sum with it stays wide.
    auto big = [] { return Bin(Op::MUL, Dec("1000000000.5"), Dec("1000000000.5")); };
    auto wide_zero = Compile(*Bin(Op::ADD, Bin(Op::SUB, big(), big()), Dec("0.5")), t);
    EXPECT_EQ(wide_zero->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(wide_zero->Type().scale, 2);
    EXPECT_TRUE(DecimalAt(EvaluateAll(*wide_zero, t), 0) == 50);

    auto truth = Compile(*Bin(Op::AND, Int(1), Bin(Op::LT, Int(2), Int(3))), t);
    EXPECT_EQ(Selected(*truth, t).size(), 6u);
    auto never = Compile(*Dec("1.5"), t);
    EXPECT_TRUE(Selected(*never, t).empty());  // only a non-zero INTEGER is true
}

TEST(ParallelExpressionTest, DecimalLiteralsAreExactFromTheirText) {
    // The parser's text is exact up to 38 digits; the double alone only up to 15.
    const InputLayout none;
    const auto type_of = [&](const Expression& e) { return CompiledExpr::Compile(e, none)->Type(); };
    const VType written = type_of(*Dec("1234567890123456.78"));
    EXPECT_EQ(written.kind, Kind::DECIMAL);
    EXPECT_EQ(written.scale, 2);
    EXPECT_EQ(type_of(*Lit(Value(1234567890123456.78))).kind, Kind::DOUBLE);  // no text: today's double
    EXPECT_EQ(type_of(*Lit(Value(9007199254740993.0))).kind, Kind::DOUBLE);
    const VType short_value = type_of(*Lit(Value(0.055)));
    EXPECT_EQ(short_value.kind, Kind::DECIMAL);
    EXPECT_EQ(short_value.scale, 3);

    // Past 38 digits the text gives up, and the value is a double.
    EXPECT_EQ(type_of(*Dec(std::string(39, '9') + ".5")).kind, Kind::DOUBLE);

    // A value that no longer matches its text (the binder changed it) ignores the text.
    auto changed = std::make_unique<Literal>();
    changed->value = Value(2.5);
    changed->text = "1234567890123456.78";
    const VType rewritten = type_of(*changed);
    EXPECT_EQ(rewritten.kind, Kind::DECIMAL);
    EXPECT_EQ(rewritten.scale, 1);

    // A Clone keeps the text.
    const auto clone = Dec("1234567890123456.78")->Clone();
    EXPECT_EQ(static_cast<const Literal&>(*clone).text, std::optional<std::string>("1234567890123456.78"));
}

// A columnar table whose values need 16 to 18 digits.
class ParallelDecimalLiteralTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::string tbl_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        db_file_ = TempPath(".db");
        tbl_ = TempPath(".tbl");
        std::filesystem::remove(db_file_);
        std::ofstream(tbl_, std::ios::binary) << "1|123456789012345678|1234567890123456.78|9007199254740993|\n2|5|0.05|7|\n";
        db_ = std::make_unique<Database>(db_file_);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        options.threads = 1;
        db_->LoadTable("t", Schema({Column("id", ColumnType::Integer()), Column("n18", ColumnType::Numeric(18, 0)),
                                    Column("m18", ColumnType::Numeric(18, 2)), Column("big", ColumnType::BigInt())}),
                       tbl_, options);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(db_file_);
        std::filesystem::remove(tbl_);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() /
                ("shilmandb_parallel_expression_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // The ids of the rows this WHERE keeps in the parallel executor, sorted.
    std::vector<int32_t> Ids(const std::string& where) {
        QueryOptions options;
        options.mode = ExecutionMode::PARALLEL;
        options.threads = 1;
        return IdsOf(db_->ExecuteSQL("SELECT id FROM t WHERE " + where, options));
    }

    // The same through the reference.
    std::vector<int32_t> ReferenceIds(const std::string& where) {
        return IdsOf(reference::RunQuery(*db_, "SELECT id FROM t WHERE " + where));
    }

    // A result's ids, sorted.
    static std::vector<int32_t> IdsOf(const QueryResult& r) {
        std::vector<int32_t> ids;
        for (const Tuple& row : r.tuples) ids.push_back(row.GetValue(r.schema, 0).integer_);
        std::sort(ids.begin(), ids.end());
        return ids;
    }
};

TEST_F(ParallelDecimalLiteralTest, FullPrecisionLiteralsFindTheirRow) {
    for (const std::string where : {"m18 = 1234567890123456.78", "m18 >= 1234567890123456.78", "m18 IN (1234567890123456.78, 3)",
                                    "n18 = 123456789012345678.0", "n18 >= 123456789012345678.0", "n18 IN (123456789012345678.0, 3)",
                                    "big = 9007199254740993.0", "big >= 9007199254740993.0", "big IN (9007199254740993.0, 3)"}) {
        EXPECT_EQ(Ids(where), std::vector<int32_t>{1}) << where;
        EXPECT_EQ(ReferenceIds(where), std::vector<int32_t>{1}) << where;
    }
}

TEST_F(ParallelDecimalLiteralTest, IntendedDifferenceNeighbouringLiteralsDontMatch) {
    // Today both sides become the same double, so a neighbour matches too.
    // The new mode compares the exact values and finds nothing.
    for (const std::string where : {"m18 = 1234567890123456.77", "m18 >= 1234567890123456.79", "m18 IN (1234567890123456.77, 3)",
                                    "n18 = 123456789012345677.0", "big = 9007199254740992.0"}) {
        EXPECT_EQ(Ids(where), std::vector<int32_t>{}) << where;
        EXPECT_EQ(ReferenceIds(where), std::vector<int32_t>{1}) << where;
    }
}

TEST(ParallelExpressionTest, CollectColumnsSortedAndUnique) {
    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::GT, Col("e", 7), Col("b", 2)), Col("e", 7));
    c->else_clause = Bin(Op::ADD, Col("a", 0), Int(1));
    std::vector<uint32_t> cols;
    CollectColumns(*c, cols);
    EXPECT_EQ(cols, (std::vector<uint32_t>{0, 2, 7}));

    // A second expression adds to the same list.
    CollectColumns(*Bin(Op::EQ, Col("c", 5), Col("b", 2)), cols);
    EXPECT_EQ(cols, (std::vector<uint32_t>{0, 2, 5, 7}));
}

TEST(ParallelExpressionTest, ManyThreadsShareOneTree) {
    TestBatch t;
    std::vector<int64_t> xs(kBatchSize);
    std::vector<__int128> ns(kBatchSize);
    std::vector<std::string> ss(kBatchSize);
    for (uint32_t i = 0; i < kBatchSize; ++i) {
        xs[i] = static_cast<int64_t>(i % 17) - 8;
        ns[i] = static_cast<__int128>(i * 37 % 1000);
        ss[i] = (i % 3 == 0) ? "MAIL" : "SHIP";
    }
    const uint32_t x = t.AddInts(ColumnType::Integer(), xs);
    const uint32_t n = t.AddDecimals(15, 2, ns);
    const uint32_t s = t.AddStrings(ss, true);
    t.Finish(kBatchSize);

    auto cond = Bin(Op::AND, Bin(Op::NEQ, Col("x", x), Int(0)),
                    Bin(Op::OR, Bin(Op::EQ, Col("s", s), Str("MAIL")),
                        Bin(Op::GT, Bin(Op::MUL, Col("n", n), Bin(Op::DIV, Int(100), Col("x", x))), Dec("3.5"))));
    auto compiled = Compile(*cond, t);
    const std::vector<uint16_t> want = Selected(*compiled, t);

    std::vector<int> mismatches(4, 0);
    std::vector<std::thread> workers;
    for (int w = 0; w < 4; ++w) {
        workers.emplace_back([&, w] {
            EvalScratch scratch;
            for (int round = 0; round < 50; ++round) {
                Selection sel;
                sel.SetAll(kBatchSize);
                compiled->Select(t.batch, sel, scratch);
                if (std::vector<uint16_t>(sel.Data(), sel.Data() + sel.Size()) != want) ++mismatches[w];
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
    EXPECT_EQ(mismatches, (std::vector<int>{0, 0, 0, 0}));
}


TEST(ParallelExpressionTest, ComparisonsWithNullAreNull) {
    // Rows 1 and 3 are NULL in every column; the values behind them would match.
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 3, 3, 3, 3, 9});
    const uint32_t n = t.AddDecimals(15, 2, {100, 300, 300, 300, 300, 900});
    const uint32_t w = t.AddDecimals(38, 2, {100, 300, 300, 300, 300, 900});
    const uint32_t d = t.AddDoubles({1.0, 3.0, 3.0, 3.0, 3.0, 9.0});
    const uint32_t dt = t.AddInts(ColumnType::Date(), {1, 3, 3, 3, 3, 9});
    const uint32_t s = t.AddStrings({"a", "c", "c", "c", "c", "f"});
    const uint32_t y = t.AddInts(ColumnType::Integer(), {1, 3, 3, 3, 0, 9});
    for (uint32_t c : {x, n, w, d, dt, s}) t.SetNull(c, {1, 3});
    t.SetNull(y, {0, 1});
    t.Finish(6);

    struct Side {
        uint32_t column;
        std::function<ExprPtr()> three;
    };
    const std::vector<Side> sides = {
        {x, [] { return Int(3); }}, {n, [] { return Dec("3.00"); }}, {w, [] { return Dec("3.0"); }},
        {d, [] { return Dec("3.0"); }}, {dt, [] { return Lit(Value::MakeDate(3)); }}, {s, [] { return Str("c"); }},
    };
    for (const Side& side : sides) {
        const std::string what = "column " + std::to_string(side.column);
        auto eq = Compile(*Bin(Op::EQ, Col("c", side.column), side.three()), t);
        EXPECT_TRUE(eq->MayBeNull()) << what;
        ExpectTruth(*eq, t, {F, N, T, N, T, F}, what + " =");
        ExpectTruth(*Compile(*Bin(Op::NEQ, Col("c", side.column), side.three()), t), t, {T, N, F, N, F, T}, what + " <>");
        ExpectTruth(*Compile(*Bin(Op::GTE, side.three(), Col("c", side.column)), t), t, {T, N, T, N, T, F}, what + " literal >=");
    }

    // Two columns: NULL when either side is.
    ExpectTruth(*Compile(*Bin(Op::EQ, Col("x", x), Col("y", y)), t), t, {N, N, T, N, F, T}, "x = y");
    ExpectTruth(*Compile(*Bin(Op::LT, Col("y", y), Col("x", x)), t), t, {N, N, F, N, T, F}, "y < x");
    ExpectTruth(*Compile(*Bin(Op::GT, Col("w", w), Col("n", n)), t), t, {F, N, F, N, F, F}, "w > n");

    // From a partial selection, only those rows are kept.
    auto eq = Compile(*Bin(Op::EQ, Col("x", x), Int(3)), t);
    EXPECT_EQ(SelectedFrom(*eq, t, {1, 2, 3, 5}), Rows({2}));
    EXPECT_EQ(SelectedFalseFrom(*eq, t, {1, 2, 3, 5}), Rows({5}));
}

TEST(ParallelExpressionTest, KleeneAndOrNot) {
    // p and q take every pair of TRUE, FALSE and NULL, one row each.
    // A NULL holds 1 behind its flag, which would read as true if it leaked.
    const int kVals[3] = {T, F, N};
    std::vector<int64_t> pv, qv;
    std::vector<uint16_t> p_nulls, q_nulls;
    std::vector<int> p_truth, q_truth;
    for (int pi = 0; pi < 3; ++pi) {
        for (int qi = 0; qi < 3; ++qi) {
            const auto row = static_cast<uint16_t>(3 * pi + qi);
            pv.push_back(kVals[pi] == F ? 0 : 1);
            qv.push_back(kVals[qi] == F ? 0 : 1);
            if (kVals[pi] == N) p_nulls.push_back(row);
            if (kVals[qi] == N) q_nulls.push_back(row);
            p_truth.push_back(kVals[pi]);
            q_truth.push_back(kVals[qi]);
        }
    }
    TestBatch t;
    const uint32_t p = t.AddInts(ColumnType::Integer(), pv);
    const uint32_t q = t.AddInts(ColumnType::Integer(), qv);
    t.SetNull(p, p_nulls);
    t.SetNull(q, q_nulls);
    t.Finish(9);

    // The same tables through comparisons and through bare columns used as truths.
    for (const bool bare : {false, true}) {
        const auto leaf = [&](const char* name, uint32_t c) -> ExprPtr {
            return bare ? Col(name, c) : Bin(Op::EQ, Col(name, c), Int(1));
        };
        std::vector<int> want_and, want_or, want_not_p, want_not_and, want_not_or;
        for (size_t r = 0; r < 9; ++r) {
            want_and.push_back(And3(p_truth[r], q_truth[r]));
            want_or.push_back(Or3(p_truth[r], q_truth[r]));
            want_not_p.push_back(Not3(p_truth[r]));
            want_not_and.push_back(Not3(And3(p_truth[r], q_truth[r])));
            want_not_or.push_back(Not3(Or3(p_truth[r], q_truth[r])));
        }
        const std::string kind = bare ? "bare " : "compare ";
        ExpectTruth(*Compile(*leaf("p", p), t), t, p_truth, kind + "p");
        ExpectTruth(*Compile(*Bin(Op::AND, leaf("p", p), leaf("q", q)), t), t, want_and, kind + "p AND q");
        ExpectTruth(*Compile(*Bin(Op::OR, leaf("p", p), leaf("q", q)), t), t, want_or, kind + "p OR q");
        ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, leaf("p", p)), t), t, want_not_p, kind + "NOT p");
        ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::AND, leaf("p", p), leaf("q", q))), t), t, want_not_and, kind + "NOT (p AND q)");
        ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::OR, leaf("p", p), leaf("q", q))), t), t, want_not_or, kind + "NOT (p OR q)");
        ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Un(UnaryOp::Op::NOT, leaf("p", p))), t), t, p_truth, kind + "NOT NOT p");
    }
}

TEST(ParallelExpressionTest, NeverTrueNullableValuesAreFalseUnlessNull) {
    // BIGINT, DOUBLE and text as truths are never true: FALSE, or NULL where NULL.
    TestBatch t;
    const uint32_t b = t.AddInts(ColumnType::BigInt(), {5, 7, 0, 9});
    const uint32_t f = t.AddDoubles({1.5, 2.5, 0.0, 3.5});
    const uint32_t s = t.AddStrings({"a", "b", "", "c"});
    for (const uint32_t c : {b, f, s}) t.SetNull(c, {1, 3});
    t.Finish(4);

    for (const auto& [name, c] : {std::pair<std::string, uint32_t>{"b", b}, {"f", f}, {"s", s}}) {
        auto value = Compile(*Col(name, c), t);
        ASSERT_TRUE(value->MayBeNull()) << name;
        EXPECT_TRUE(Selected(*value, t).empty()) << name;
        EXPECT_EQ(SelectedFalse(*value, t), Rows({0, 2})) << name;
        EXPECT_EQ(SelectedFalseFrom(*value, t, Rows({1, 2, 3})), Rows({2})) << name;

        // WHERE NOT x keeps exactly the rows that aren't NULL.
        auto negated = Compile(*Un(UnaryOp::Op::NOT, Col(name, c)), t);
        EXPECT_EQ(Selected(*negated, t), Rows({0, 2})) << name;
        EXPECT_TRUE(SelectedFalse(*negated, t).empty()) << name;
        ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Un(UnaryOp::Op::NOT, Col(name, c))), t), t, {F, N, F, N}, "NOT NOT " + name);
    }
}

TEST(ParallelExpressionTest, IsNullAndIsNotNull) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 3, 7, 3, 9});
    const uint32_t y = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    const uint32_t k = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    const uint32_t s = t.AddStrings({"a", "b", "a", "b", "a", "b"}, true);
    t.SetNull(x, {1, 3});
    t.SetNull(y, {3, 4});
    t.SetNull(s, {0, 5});
    t.Finish(6);

    const auto check = [&](ExprPtr e, const std::vector<int>& want, const std::string& what) {
        auto c = Compile(*e, t);
        EXPECT_FALSE(c->MayBeNull()) << what;
        ExpectTruth(*c, t, want, what);
        EXPECT_FALSE(EvaluateAll(*c, t).HasNulls()) << what;
    };
    check(IsNull(Col("x", x)), {F, T, F, T, F, F}, "x IS NULL");
    check(IsNull(Col("x", x), true), {T, F, T, F, T, T}, "x IS NOT NULL");
    check(Un(UnaryOp::Op::NOT, IsNull(Col("x", x))), {T, F, T, F, T, T}, "NOT x IS NULL");
    check(IsNull(Col("k", k)), {F, F, F, F, F, F}, "k IS NULL, k not nullable");
    check(IsNull(Col("k", k), true), {T, T, T, T, T, T}, "k IS NOT NULL");
    check(IsNull(Bin(Op::ADD, Col("x", x), Col("y", y))), {F, T, F, T, T, F}, "x + y IS NULL");
    check(IsNull(Bin(Op::GT, Col("x", x), Int(2))), {F, T, F, T, F, F}, "(x > 2) IS NULL");
    check(IsNull(Col("s", s)), {T, F, F, F, F, T}, "dictionary s IS NULL");
    check(IsNull(Null()), {T, T, T, T, T, T}, "NULL IS NULL");
    check(IsNull(Int(5)), {F, F, F, F, F, F}, "5 IS NULL");
    check(IsNull(Null(), true), {F, F, F, F, F, F}, "NULL IS NOT NULL");

    // Beside a nullable term the AND may be NULL, but here no row is.
    auto guarded = Compile(*Bin(Op::AND, IsNull(Col("x", x), true), Bin(Op::GT, Col("x", x), Int(4))), t);
    ExpectTruth(*guarded, t, {F, F, F, F, F, T}, "x IS NOT NULL AND x > 4");
    EXPECT_FALSE(EvaluateAll(*guarded, t).HasNulls());
}

TEST(ParallelExpressionTest, ArithmeticPropagatesNull) {
    // NULL slots hold values that aren't placeholders; results get placeholders.
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 3, 7, 3, 9});
    const uint32_t y = t.AddInts(ColumnType::Integer(), {2, 2, 2, 2, 4, 4});
    const uint32_t n = t.AddDecimals(15, 2, {150, 250, 350, 450, 550, 650});
    const uint32_t d = t.AddDoubles({1.5, 2.5, 3.5, 4.5, 5.5, 6.5});
    const uint32_t k = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4, 5, 6});
    t.SetNull(x, {1, 3});
    t.SetNull(y, {3, 4});
    t.SetNull(n, {0});
    t.SetNull(d, {5});
    t.Finish(6);

    const auto ints = [&](ExprPtr e, const std::vector<bool>& nulls, const std::vector<int64_t>& values, const std::string& what) {
        auto c = Compile(*e, t);
        EXPECT_TRUE(c->MayBeNull()) << what;
        const Vector v = EvaluateAll(*c, t);
        EXPECT_EQ(NullFlags(v, 6), nulls) << what;
        for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(v.I64()[r], nulls[r] ? 0 : values[r]) << what << " row " << r;
    };
    ints(Bin(Op::ADD, Col("x", x), Col("y", y)), {false, true, false, true, true, false}, {3, 0, 5, 0, 0, 13}, "x + y");
    ints(Bin(Op::SUB, Col("x", x), Col("k", k)), {false, true, false, true, false, false}, {0, 0, 0, 0, -2, 3}, "x - k");
    ints(Bin(Op::MUL, Int(2), Col("y", y)), {false, false, false, true, true, false}, {4, 4, 4, 0, 0, 8}, "2 * y");
    ints(Bin(Op::DIV, Col("x", x), Col("y", y)), {false, true, false, true, true, false}, {0, 0, 1, 0, 0, 2}, "x / y");
    ints(Un(UnaryOp::Op::NEGATE, Col("x", x)), {false, true, false, true, false, false}, {-1, 0, -3, 0, -3, -9}, "-x");

    // Exact decimals: the integer side is cast, then added.
    auto sum = Compile(*Bin(Op::ADD, Col("n", n), Col("x", x)), t);
    EXPECT_EQ(sum->Type().kind, Kind::DECIMAL);
    const Vector sv = EvaluateAll(*sum, t);
    EXPECT_EQ(NullFlags(sv, 6), (std::vector<bool>{true, true, false, true, false, false}));
    const std::vector<int64_t> sums = {0, 0, 650, 0, 850, 1550};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_TRUE(DecimalAt(sv, r) == sums[r]) << "n + x row " << r;

    // Doubles.
    auto prod = Compile(*Bin(Op::MUL, Col("d", d), Col("x", x)), t);
    EXPECT_EQ(prod->Type().kind, Kind::DOUBLE);
    const Vector pv = EvaluateAll(*prod, t);
    EXPECT_EQ(NullFlags(pv, 6), (std::vector<bool>{false, true, false, true, false, true}));
    const std::vector<double> prods = {1.5, 0.0, 10.5, 0.0, 16.5, 0.0};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(pv.F64()[r], prods[r]) << "d * x row " << r;

    // A nullable column with no NULL rows in this batch gives no NULL array.
    TestBatch clean;
    const uint32_t cx = clean.AddInts(ColumnType::Integer(), {1, 2, 3});
    clean.MakeNullable(cx);
    clean.Finish(3);
    auto plus = Compile(*Bin(Op::ADD, Col("x", cx), Int(1)), clean);
    EXPECT_TRUE(plus->MayBeNull());
    const Vector cv = EvaluateAll(*plus, clean);
    EXPECT_FALSE(cv.HasNulls());
    EXPECT_EQ(cv.I64()[2], 4);
}

TEST(ParallelExpressionTest, CaseWithoutElseGivesNull) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 2, 9, 0, 4});
    const uint32_t y = t.AddInts(ColumnType::Integer(), {7, 8, 9, 10, 11, 12});
    const uint32_t dt = t.AddInts(ColumnType::Date(), {10, 11, 12, 13, 14, 15});
    t.SetNull(y, {3, 4});
    t.Finish(6);
    const std::vector<bool> untaken = {true, false, true, false, true, false};

    // Rows no WHEN takes are NULL, with the placeholder 0 behind.
    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Bin(Op::SUB, Col("x", x), Int(5)));
    auto compiled = Compile(*c, t);
    EXPECT_TRUE(compiled->MayBeNull());
    const Vector v = EvaluateAll(*compiled, t);
    EXPECT_EQ(NullFlags(v, 6), untaken);
    const std::vector<int64_t> values = {0, 0, 0, 4, 0, -1};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(v.I64()[r], values[r]) << "row " << r;
    // As a truth: NULL rows are neither true nor false.
    EXPECT_EQ(Selected(*compiled, t), Rows({3, 5}));
    EXPECT_EQ(SelectedFalse(*compiled, t), Rows({1}));

    // An explicit ELSE NULL is the same.
    auto else_null = std::make_unique<CaseExpression>();
    else_null->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Int(1));
    else_null->else_clause = Null();
    const Vector en = EvaluateAll(*Compile(*else_null, t), t);
    EXPECT_EQ(NullFlags(en, 6), untaken);

    // Text and dates: the placeholder is '' or day 0.
    auto text = std::make_unique<CaseExpression>();
    text->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Str("yes"));
    auto text_c = Compile(*text, t);  // string results may point into the tree's constants
    const Vector tv = EvaluateAll(*text_c, t);
    EXPECT_EQ(NullFlags(tv, 6), untaken);
    EXPECT_EQ(View(tv.StrAt(0)), "");
    EXPECT_EQ(View(tv.StrAt(1)), "yes");
    auto day = std::make_unique<CaseExpression>();
    day->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Col("dt", dt));
    const Vector dv = EvaluateAll(*Compile(*day, t), t);
    EXPECT_EQ(NullFlags(dv, 6), untaken);
    EXPECT_EQ(dv.I64()[2], 0);
    EXPECT_EQ(dv.I64()[3], 13);

    // A nullable branch keeps its NULLs though a later branch can't be NULL.
    auto mixed = std::make_unique<CaseExpression>();
    mixed->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Col("y", y));
    mixed->else_clause = Int(0);
    const Vector mv = EvaluateAll(*Compile(*mixed, t), t);
    EXPECT_EQ(NullFlags(mv, 6), (std::vector<bool>{false, false, false, true, false, false}));
    const std::vector<int64_t> mixed_values = {0, 8, 0, 0, 0, 12};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(mv.I64()[r], mixed_values[r]) << "row " << r;

    // With an ELSE that can't be NULL, nothing is.
    auto full = std::make_unique<CaseExpression>();
    full->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Int(1));
    full->else_clause = Int(2);
    auto full_c = Compile(*full, t);
    EXPECT_FALSE(full_c->MayBeNull());
    EXPECT_FALSE(EvaluateAll(*full_c, t).HasNulls());
}

TEST(ParallelExpressionTest, CaseWhenNullIsNotTaken) {
    // p's NULL rows hold 1, so a mask that leaks would take the first branch.
    TestBatch t;
    const uint32_t p = t.AddInts(ColumnType::Integer(), {1, 1, 0, 1, 0, 1});
    t.SetNull(p, {1, 3});
    t.Finish(6);

    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::EQ, Col("p", p), Int(1)), Int(10));
    c->else_clause = Int(20);
    const Vector v = EvaluateAll(*Compile(*c, t), t);
    EXPECT_FALSE(v.HasNulls());
    const std::vector<int64_t> want = {10, 20, 20, 20, 20, 10};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(v.I64()[r], want[r]) << "row " << r;

    // A NULL row moves on to the next WHEN.
    auto two = std::make_unique<CaseExpression>();
    two->when_clauses.emplace_back(Bin(Op::EQ, Col("p", p), Int(1)), Int(10));
    two->when_clauses.emplace_back(IsNull(Col("p", p)), Int(30));
    two->else_clause = Int(20);
    const Vector tv = EvaluateAll(*Compile(*two, t), t);
    const std::vector<int64_t> want_two = {10, 30, 20, 30, 20, 10};
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(tv.I64()[r], want_two[r]) << "row " << r;

    // A bare column as the condition: its NULL rows aren't taken either.
    auto bare = std::make_unique<CaseExpression>();
    bare->when_clauses.emplace_back(Col("p", p), Int(10));
    bare->else_clause = Int(20);
    const Vector bv = EvaluateAll(*Compile(*bare, t), t);
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(bv.I64()[r], want[r]) << "row " << r;

    // WHEN NULL never takes a row.
    auto never = std::make_unique<CaseExpression>();
    never->when_clauses.emplace_back(Null(), Int(1));
    never->else_clause = Int(2);
    auto nc = Compile(*never, t);
    EXPECT_FALSE(nc->MayBeNull());
    const Vector nv = EvaluateAll(*nc, t);
    for (uint32_t r = 0; r < 6; ++r) EXPECT_EQ(nv.I64()[r], 2) << "row " << r;
}

TEST(ParallelExpressionTest, InListWithNull) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 2, 3, 1, 5, 2});
    const uint32_t v = t.AddInts(ColumnType::Integer(), {1, 2, 3, 1, 5, 2});
    const uint32_t s = t.AddStrings({"a", "b", "c", "a", "e", "b"});
    const uint32_t d = t.AddDoubles({1.5, 2.5, 3.5, 1.5, 5.5, 2.5});
    t.SetNull(v, {0, 4});
    t.Finish(6);

    const auto in = [](const Expression& lhs, std::vector<ExprPtr> values, std::optional<uint32_t> column) {
        auto e = In(lhs, std::move(values));
        if (column) Rebind(*e, *column);
        return e;
    };
    const auto list = [](ExprPtr a, ExprPtr b) {
        std::vector<ExprPtr> values;
        values.push_back(std::move(a));
        values.push_back(std::move(b));
        return values;
    };

    // 1 IN (2, NULL) is NULL; NOT of it is NULL too.
    auto one = in(*Int(1), list(Int(2), Null()), std::nullopt);
    ExpectTruth(*Compile(*one, t), t, {N, N, N, N, N, N}, "1 IN (2, NULL)");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, std::move(one)), t), t, {N, N, N, N, N, N}, "1 NOT IN (2, NULL)");
    ExpectTruth(*Compile(*in(*Int(1), list(Int(1), Null()), std::nullopt), t), t, {T, T, T, T, T, T}, "1 IN (1, NULL)");

    // x IN (1, NULL): TRUE where x is 1, else NULL; NOT IN keeps nothing.
    auto xin = in(*Col("x", x), list(Int(1), Null()), x);
    ExpectTruth(*Compile(*xin, t), t, {T, N, N, T, N, N}, "x IN (1, NULL)");
    auto xnot = Compile(*Un(UnaryOp::Op::NOT, std::move(xin)), t);
    EXPECT_TRUE(Selected(*xnot, t).empty());
    ExpectTruth(*xnot, t, {F, N, N, F, N, N}, "x NOT IN (1, NULL)");

    // A nullable operand's NULL rows are NULL, with or without a listed NULL.
    ExpectTruth(*Compile(*in(*Col("v", v), list(Int(1), Int(2)), v), t), t, {N, T, F, T, N, T}, "v IN (1, 2)");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, in(*Col("v", v), list(Int(1), Int(2)), v)), t), t, {N, F, T, F, N, F}, "v NOT IN (1, 2)");
    ExpectTruth(*Compile(*in(*Col("v", v), list(Int(1), Null()), v), t), t, {N, N, N, T, N, N}, "v IN (1, NULL)");

    // Strings, doubles, and a list of only NULLs.
    ExpectTruth(*Compile(*in(*Col("s", s), list(Str("a"), Null()), s), t), t, {T, N, N, T, N, N}, "s IN ('a', NULL)");
    ExpectTruth(*Compile(*in(*Col("d", d), list(Dec("2.5"), Null()), d), t), t, {N, T, N, N, N, T}, "d IN (2.5, NULL)");
    ExpectTruth(*Compile(*in(*Col("x", x), list(Null(), Null()), x), t), t, {N, N, N, N, N, N}, "x IN (NULL, NULL)");
}

TEST(ParallelExpressionTest, LikeOnNull) {
    for (const bool dictionary : {false, true}) {
        // The NULL rows hold a text that matches.
        TestBatch t;
        const uint32_t s = t.AddStrings({"abc", "abc", "xbc", "abd", "a", "b"}, dictionary);
        const uint32_t p = t.AddStrings({"a%", "a%", "%c", "a%", "_", "%"});
        t.SetNull(s, {1, 3});
        t.SetNull(p, {4});
        t.Finish(6);
        const std::string mode = dictionary ? " dictionary" : " plain";

        ExpectTruth(*Compile(*Bin(Op::LIKE, Col("s", s), Str("a%")), t), t, {T, N, F, N, T, F}, "s LIKE 'a%'" + mode);
        ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::LIKE, Col("s", s), Str("a%"))), t), t, {F, N, T, N, F, T}, "NOT LIKE" + mode);
        ExpectTruth(*Compile(*Bin(Op::LIKE, Col("s", s), Str("%b%")), t), t, {T, N, T, N, F, T}, "s LIKE '%b%'" + mode);
        ExpectTruth(*Compile(*Bin(Op::LIKE, Col("s", s), Col("p", p)), t), t, {T, N, T, N, N, T}, "s LIKE p" + mode);
        ExpectTruth(*Compile(*Bin(Op::LIKE, Col("s", s), Null()), t), t, {N, N, N, N, N, N}, "s LIKE NULL" + mode);
        ExpectTruth(*Compile(*Bin(Op::LIKE, Null(), Str("a%")), t), t, {N, N, N, N, N, N}, "NULL LIKE 'a%'" + mode);
        // From one row the dictionary outgrows the selection, so rows test one by one.
        auto like = Compile(*Bin(Op::LIKE, Col("s", s), Str("a%")), t);
        EXPECT_TRUE(SelectedFrom(*like, t, {1}).empty()) << mode;
        EXPECT_TRUE(SelectedFalseFrom(*like, t, {1}).empty()) << mode;
    }
}

TEST(ParallelExpressionTest, NullConstantFolds) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 0, 7});
    const uint32_t n = t.AddDecimals(15, 2, {100, 250, 0, 700});
    const uint32_t dt = t.AddInts(ColumnType::Date(), {1, 2, 3, 4});
    t.Finish(4);
    const std::vector<int> all_null = {N, N, N, N};
    const std::vector<bool> nulls = {true, true, true, true};

    // A NULL takes the type of what it meets; arithmetic with it is NULL.
    auto plus = Compile(*Bin(Op::ADD, Null(), Int(1)), t);
    EXPECT_EQ(plus->Type().kind, Kind::INTEGER);
    EXPECT_EQ(plus->Type().result, TypeId::INTEGER);
    EXPECT_TRUE(plus->MayBeNull());
    EXPECT_EQ(NullFlags(EvaluateAll(*plus, t), 4), nulls);

    // x / NULL is NULL: no division, so no error, even over a zero.
    std::unique_ptr<CompiledExpr> by_null;
    EXPECT_EQ(ErrorOf([&] { by_null = Compile(*Bin(Op::DIV, Col("x", x), Null()), t); }), "");
    ASSERT_NE(by_null, nullptr);
    EXPECT_EQ(by_null->Type().result, TypeId::INTEGER);
    EXPECT_EQ(ErrorOf([&] { EXPECT_EQ(NullFlags(EvaluateAll(*by_null, t), 4), nulls); }), "");
    auto dec_by_null = Compile(*Bin(Op::DIV, Col("n", n), Null()), t);
    EXPECT_EQ(dec_by_null->Type().kind, Kind::DOUBLE);
    EXPECT_EQ(NullFlags(EvaluateAll(*dec_by_null, t), 4), nulls);
    auto dec_plus = Compile(*Bin(Op::ADD, Col("n", n), Null()), t);
    EXPECT_EQ(dec_plus->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(NullFlags(EvaluateAll(*dec_plus, t), 4), nulls);

    // Comparisons with NULL are NULL, so a filter keeps no row.
    ExpectTruth(*Compile(*Bin(Op::EQ, Null(), Null()), t), t, all_null, "NULL = NULL");
    ExpectTruth(*Compile(*Bin(Op::EQ, Col("x", x), Null()), t), t, all_null, "x = NULL");
    ExpectTruth(*Compile(*Bin(Op::LT, Null(), Col("dt", dt)), t), t, all_null, "NULL < dt");
    ExpectTruth(*Compile(*Bin(Op::GTE, Col("dt", dt), Null()), t), t, all_null, "dt >= NULL");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Null()), t), t, all_null, "NOT NULL");

    // AND and OR fold by Kleene's tables, not to NULL blindly.
    const auto truth = [] { return Bin(Op::EQ, Int(1), Int(1)); };
    const auto falsity = [] { return Bin(Op::EQ, Int(1), Int(0)); };
    auto false_and = Compile(*Bin(Op::AND, falsity(), Null()), t);
    EXPECT_FALSE(false_and->MayBeNull());
    ExpectTruth(*false_and, t, {F, F, F, F}, "FALSE AND NULL");
    auto true_or = Compile(*Bin(Op::OR, truth(), Null()), t);
    EXPECT_FALSE(true_or->MayBeNull());
    ExpectTruth(*true_or, t, {T, T, T, T}, "TRUE OR NULL");
    ExpectTruth(*Compile(*Bin(Op::AND, Null(), truth()), t), t, all_null, "NULL AND TRUE");
    ExpectTruth(*Compile(*Bin(Op::OR, Null(), falsity()), t), t, all_null, "NULL OR FALSE");
    ExpectTruth(*Compile(*Bin(Op::AND, Null(), falsity()), t), t, {F, F, F, F}, "NULL AND FALSE");

    // A bare NULL is text, as Postgres reads an unknown; negating it keeps it NULL.
    auto bare = Compile(*Null(), t);
    EXPECT_EQ(bare->Type().kind, Kind::STRING);
    EXPECT_EQ(bare->Type().result, TypeId::VARCHAR);
    const Vector bv = EvaluateAll(*bare, t);
    EXPECT_EQ(NullFlags(bv, 4), nulls);
    EXPECT_EQ(View(bv.StrAt(2)), "");
    EXPECT_EQ(Compile(*Un(UnaryOp::Op::NEGATE, Null()), t)->Type().result, TypeId::VARCHAR);
    EXPECT_EQ(Compile(*Bin(Op::ADD, Null(), Null()), t)->Type().result, TypeId::VARCHAR);
    EXPECT_EQ(Compile(*Bin(Op::ADD, Bin(Op::ADD, Null(), Null()), Int(1)), t)->Type().result, TypeId::INTEGER);

    // A NULL branch takes the other branches' type; only NULLs give text.
    auto branch = std::make_unique<CaseExpression>();
    branch->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Null());
    branch->else_clause = Dec("2.5");
    auto bc = Compile(*branch, t);
    EXPECT_EQ(bc->Type().kind, Kind::DECIMAL);
    EXPECT_EQ(bc->Type().scale, 1);
    const Vector cv = EvaluateAll(*bc, t);
    EXPECT_EQ(NullFlags(cv, 4), (std::vector<bool>{false, true, false, true}));
    EXPECT_TRUE(DecimalAt(cv, 0) == 25);
    auto only_null = std::make_unique<CaseExpression>();
    only_null->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Null());
    EXPECT_EQ(Compile(*only_null, t)->Type().result, TypeId::VARCHAR);
    auto date_null = std::make_unique<CaseExpression>();
    date_null->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(3)), Col("dt", dt));
    date_null->else_clause = Null();
    EXPECT_EQ(Compile(*date_null, t)->Type().kind, Kind::DATE);
}

TEST(ParallelExpressionTest, NullDivisorDoesNotThrow) {
    // y's NULL row holds 0, the placeholder; x's NULL row meets a real zero.
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {7, 8, 9, 10});
    const uint32_t y = t.AddInts(ColumnType::Integer(), {2, 0, 0, 5});
    const uint32_t n = t.AddDecimals(15, 2, {700, 800, 900, 1000});
    const uint32_t d = t.AddDoubles({1.0, 0.0, 0.0, 4.0});
    t.SetNull(x, {2});
    t.SetNull(y, {1});
    t.SetNull(d, {1, 2});
    t.Finish(4);
    const std::vector<bool> nulls = {false, true, true, false};

    auto int_div = Compile(*Bin(Op::DIV, Col("x", x), Col("y", y)), t);
    Vector iv(int_div->Type());
    EXPECT_EQ(ErrorOf([&] { iv = EvaluateAll(*int_div, t); }), "");
    EXPECT_EQ(NullFlags(iv, 4), nulls);
    EXPECT_EQ(iv.I64()[0], 3);
    EXPECT_EQ(iv.I64()[3], 2);
    EXPECT_EQ(ErrorOf([&] { (void)Selected(*Compile(*Bin(Op::GT, Bin(Op::DIV, Col("x", x), Col("y", y)), Int(0)), t), t); }), "");

    // Doubles: a NULL divisor is NULL, not +infinity.
    auto dec_div = Compile(*Bin(Op::DIV, Col("n", n), Col("y", y)), t);
    const Vector dv = EvaluateAll(*dec_div, t);
    EXPECT_EQ(NullFlags(dv, 4), (std::vector<bool>{false, true, false, false}));
    EXPECT_EQ(dv.F64()[1], 0.0);
    auto by_double = Compile(*Bin(Op::DIV, Col("x", x), Col("d", d)), t);
    const Vector bd = EvaluateAll(*by_double, t);
    EXPECT_EQ(NullFlags(bd, 4), nulls);
    EXPECT_EQ(bd.F64()[1], 0.0);
    EXPECT_EQ(bd.F64()[3], 2.5);

    // A real zero divisor still throws.
    TestBatch zero;
    const uint32_t zx = zero.AddInts(ColumnType::Integer(), {7, 8});
    const uint32_t zy = zero.AddInts(ColumnType::Integer(), {0, 1});
    zero.MakeNullable(zy);
    zero.Finish(2);
    EXPECT_EQ(ErrorOf([&] { (void)EvaluateAll(*Compile(*Bin(Op::DIV, Col("x", zx), Col("y", zy)), zero), zero); }), "Division by zero");
}

TEST(ParallelExpressionTest, NullInCheckedDecimalDoesNotThrow) {
    // 38 nines behind a NULL flag: a checked sum, product or rescale would overflow.
    __int128 nines = 0;
    for (int k = 0; k < 38; ++k) nines = nines * 10 + 9;
    TestBatch t;
    const uint32_t w = t.AddDecimals(38, 2, {100, nines, 300});
    const uint32_t z = t.AddDecimals(38, 0, {1, nines, 3});
    const uint32_t m = t.AddDecimals(10, 2, {5, 5, 5});
    t.SetNull(w, {1});
    t.SetNull(z, {1});
    t.Finish(3);
    const std::vector<bool> nulls = {false, true, false};

    const auto check = [&](ExprPtr e, const std::string& what, __int128 row0) {
        auto c = Compile(*e, t);
        ASSERT_TRUE(c->Type().wide) << what;
        Vector v(c->Type());
        EXPECT_EQ(ErrorOf([&] { v = EvaluateAll(*c, t); }), "") << what;
        EXPECT_EQ(NullFlags(v, 3), nulls) << what;
        EXPECT_TRUE(v.I128()[1] == 0) << what << ": placeholder";
        EXPECT_TRUE(v.I128()[0] == row0) << what;
    };
    check(Bin(Op::MUL, Col("w", w), Col("w", w)), "w * w", 10000);
    check(Bin(Op::ADD, Col("w", w), Col("w", w)), "w + w", 200);
    check(Bin(Op::SUB, Col("z", z), Col("m", m)), "z - m, z rescaled", 95);

    // Without the flag the same values throw.
    TestBatch open;
    const uint32_t ow = open.AddDecimals(38, 2, {100, nines});
    open.MakeNullable(ow);
    open.Finish(2);
    EXPECT_EQ(ErrorOf([&] { (void)EvaluateAll(*Compile(*Bin(Op::MUL, Col("w", ow), Col("w", ow)), open), open); }), "NUMERIC result is too wide");
}

TEST(ParallelExpressionTest, DictionaryNullIsNotEntryZero) {
    // Rows 1 and 3 are NULL and hold code 0, entry "MAIL".
    TestBatch t;
    const uint32_t s = t.AddStrings({"MAIL", "SHIP", "MAIL", "SHIP", "MAIL", "SHIP"}, true);
    t.batch.slots[s].Codes()[1] = 0;
    t.batch.slots[s].Codes()[3] = 0;
    t.SetNull(s, {1, 3});
    t.Finish(6);
    ASSERT_EQ(View(t.batch.slots[s].Entries()[0]), "MAIL");

    const auto in_list = [&] {
        auto col = Col("s", s);
        std::vector<ExprPtr> values;
        values.push_back(Str("MAIL"));
        values.push_back(Str("SHIP"));
        auto in = In(*col, std::move(values));
        Rebind(*in, s);
        return in;
    };
    ExpectTruth(*Compile(*Bin(Op::EQ, Col("s", s), Str("MAIL")), t), t, {T, N, T, N, T, F}, "s = 'MAIL'");
    ExpectTruth(*Compile(*Bin(Op::EQ, Str("MAIL"), Col("s", s)), t), t, {T, N, T, N, T, F}, "'MAIL' = s");
    ExpectTruth(*Compile(*Bin(Op::NEQ, Col("s", s), Str("MAIL")), t), t, {F, N, F, N, F, T}, "s <> 'MAIL'");
    ExpectTruth(*Compile(*Bin(Op::LT, Col("s", s), Str("SHIP")), t), t, {T, N, T, N, T, F}, "s < 'SHIP'");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::EQ, Col("s", s), Str("MAIL"))), t), t, {F, N, F, N, F, T}, "NOT s = 'MAIL'");
    ExpectTruth(*Compile(*Bin(Op::LIKE, Col("s", s), Str("MA%")), t), t, {T, N, T, N, T, F}, "s LIKE 'MA%'");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::LIKE, Col("s", s), Str("MA%"))), t), t, {F, N, F, N, F, T}, "s NOT LIKE 'MA%'");
    ExpectTruth(*Compile(*in_list(), t), t, {T, N, T, N, T, T}, "s IN ('MAIL', 'SHIP')");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, in_list()), t), t, {F, N, F, N, F, F}, "s NOT IN ('MAIL', 'SHIP')");
    ExpectTruth(*Compile(*Bin(Op::EQ, Col("s", s), Col("s", s)), t), t, {T, N, T, N, T, T}, "s = s");

    // One row at a time the dictionary is bigger than the selection.
    auto eq = Compile(*Bin(Op::EQ, Col("s", s), Str("MAIL")), t);
    EXPECT_TRUE(SelectedFrom(*eq, t, {1}).empty());
    EXPECT_TRUE(SelectedFalseFrom(*eq, t, {3}).empty());

    // Copied out, a NULL row is the empty placeholder, not "MAIL".
    const Vector v = EvaluateAll(*Compile(*Col("s", s), t), t);
    EXPECT_FALSE(v.IsDictionary());
    EXPECT_EQ(NullFlags(v, 6), (std::vector<bool>{false, true, false, true, false, false}));
    EXPECT_EQ(View(v.StrAt(1)), "");
    EXPECT_EQ(View(v.StrAt(2)), "MAIL");
}

TEST(ParallelExpressionTest, ScratchReuseLeavesNoNull) {
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 3, 7});
    const uint32_t k = t.AddInts(ColumnType::Integer(), {1, 2, 3, 4});
    t.SetNull(x, {1, 3});
    t.Finish(4);

    // One output vector, first written with NULLs, then by expressions that can't be NULL.
    auto nullable = Compile(*Bin(Op::ADD, Col("x", x), Int(1)), t);
    std::vector<std::unique_ptr<CompiledExpr>> never_null;
    never_null.push_back(Compile(*Bin(Op::ADD, Col("k", k), Int(1)), t));
    never_null.push_back(Compile(*Col("k", k), t));
    never_null.push_back(Compile(*Int(4), t));
    never_null.push_back(Compile(*IsNull(Col("x", x)), t));
    EvalScratch scratch;
    Selection rows;
    rows.SetAll(4);
    Vector out(nullable->Type());
    for (const auto& e : never_null) {
        nullable->Evaluate(t.batch, rows, out, scratch);
        ASSERT_TRUE(out.HasNulls());
        EXPECT_FALSE(e->MayBeNull());
        e->Evaluate(t.batch, rows, out, scratch);
        EXPECT_FALSE(out.HasNulls());
    }

    // The same tree and scratch over a batch with NULLs, then the same batch without.
    auto compare = Compile(*Bin(Op::GT, Bin(Op::MUL, Col("x", x), Int(2)), Int(4)), t);
    Vector truth(compare->Type());
    compare->Evaluate(t.batch, rows, truth, scratch);
    EXPECT_EQ(NullFlags(truth, 4), (std::vector<bool>{false, true, false, true}));
    t.batch.slots[x].ClearNulls();
    compare->Evaluate(t.batch, rows, truth, scratch);
    EXPECT_FALSE(truth.HasNulls());
    EXPECT_EQ(truth.I64()[1], 1);
    EXPECT_EQ(truth.I64()[3], 1);
    nullable->Evaluate(t.batch, rows, out, scratch);
    EXPECT_FALSE(out.HasNulls());
    EXPECT_EQ(out.I64()[3], 8);

    // ValuesFor into a reused vector: a computed value that can't be NULL clears it.
    t.SetNull(x, {0});
    (void)ValuesFor(*nullable, t.batch, out, scratch);
    ASSERT_TRUE(out.HasNulls());
    EXPECT_FALSE(ValuesFor(*never_null[0], t.batch, out, scratch).HasNulls());
}

TEST(ParallelExpressionTest, NotOfAndWithNulls) {
    // a and b hold values behind NULL flags that would change the answers.
    TestBatch t;
    const uint32_t a = t.AddInts(ColumnType::Integer(), {0, 2, 5, 9, 3, 9, 2, 0});
    const uint32_t b = t.AddInts(ColumnType::Integer(), {1, 3, 0, 0, 1, 0, 0, 5});
    t.SetNull(a, {3, 5});
    t.SetNull(b, {2, 5, 6});
    t.Finish(8);
    const std::vector<bool> a_null = {false, false, false, true, false, true, false, false};
    const std::vector<bool> b_null = {false, false, true, false, false, true, true, false};
    const std::vector<int64_t> av = {0, 2, 5, 9, 3, 9, 2, 0};
    const std::vector<int64_t> bv = {1, 3, 0, 0, 1, 0, 0, 5};
    const auto cmp = [](bool null, bool hit) { return null ? N : (hit ? T : F); };
    std::vector<int> a_gt_1, b_lt_2, a_ge_1, a_le_3;
    for (size_t r = 0; r < 8; ++r) {
        a_gt_1.push_back(cmp(a_null[r], av[r] > 1));
        b_lt_2.push_back(cmp(b_null[r], bv[r] < 2));
        a_ge_1.push_back(cmp(a_null[r], av[r] >= 1));
        a_le_3.push_back(cmp(a_null[r], av[r] <= 3));
    }
    std::vector<int> not_and, not_or, not_between;
    for (size_t r = 0; r < 8; ++r) {
        not_and.push_back(Not3(And3(a_gt_1[r], b_lt_2[r])));
        not_or.push_back(Not3(Or3(a_gt_1[r], b_lt_2[r])));
        not_between.push_back(Not3(And3(a_ge_1[r], a_le_3[r])));
    }
    const auto gt = [&] { return Bin(Op::GT, Col("a", a), Int(1)); };
    const auto lt = [&] { return Bin(Op::LT, Col("b", b), Int(2)); };
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::AND, gt(), lt())), t), t, not_and, "NOT (a > 1 AND b < 2)");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::OR, gt(), lt())), t), t, not_or, "NOT (a > 1 OR b < 2)");
    ExpectTruth(*Compile(*Un(UnaryOp::Op::NOT, Bin(Op::AND, Bin(Op::GTE, Col("a", a), Int(1)), Bin(Op::LTE, Col("a", a), Int(3)))), t), t,
                not_between, "a NOT BETWEEN 1 AND 3");

    // The AND chain filters and residuals compile to keeps only TRUE rows.
    auto p1 = gt();
    auto p2 = lt();
    auto chain = CompiledExpr::CompileAnd({p1.get(), p2.get()}, t.layout);
    std::vector<int> both;
    for (size_t r = 0; r < 8; ++r) both.push_back(And3(a_gt_1[r], b_lt_2[r]));
    ExpectTruth(*chain, t, both, "a > 1 AND b < 2, compiled as a chain");
}

TEST(ParallelExpressionTest, NoNullInputsRunTodaysPath) {
    // Slots that can't be NULL whose vectors wrongly carry NULL flags: nothing reads them.
    TestBatch t;
    const uint32_t x = t.AddInts(ColumnType::Integer(), {1, 5, 3, 7, 0, 9});
    const uint32_t s = t.AddStrings({"a", "b", "a", "b", "a", "b"}, true);
    const uint32_t n = t.AddDecimals(15, 2, {100, 0, 300, 0, 500, 600});
    for (uint32_t c : {x, s, n}) {
        uint8_t* flags = t.batch.slots[c].MutableNulls();
        flags[1] = 1;
        flags[3] = 1;
    }
    t.Finish(6);
    ASSERT_TRUE(t.layout.slot_nullable.empty());

    const auto check = [&](ExprPtr e, const std::vector<int>& want, const std::string& what) {
        auto c = Compile(*e, t);
        EXPECT_FALSE(c->MayBeNull()) << what;
        ExpectTruth(*c, t, want, what);
        EXPECT_FALSE(EvaluateAll(*c, t).HasNulls()) << what;
    };
    check(Bin(Op::GT, Col("x", x), Int(2)), {F, T, T, T, F, T}, "x > 2");
    check(Un(UnaryOp::Op::NOT, Bin(Op::GT, Col("x", x), Int(2))), {T, F, F, F, T, F}, "NOT x > 2");
    check(Bin(Op::EQ, Col("s", s), Str("b")), {F, T, F, T, F, T}, "s = 'b'");
    check(Bin(Op::LIKE, Col("s", s), Str("a%")), {T, F, T, F, T, F}, "s LIKE 'a%'");
    check(IsNull(Col("x", x)), {F, F, F, F, F, F}, "x IS NULL");
    check(Col("x", x), {T, T, T, T, F, T}, "x as a truth");
    check(Bin(Op::OR, Bin(Op::EQ, Col("x", x), Int(5)), Bin(Op::EQ, Col("x", x), Int(7))), {F, T, F, T, F, F}, "x IN (5, 7)");

    // Values: dividing by the 0s behind the flags gives +inf, as it always did.
    auto div = Compile(*Bin(Op::DIV, Dec("1.0"), Col("n", n)), t);
    EXPECT_FALSE(div->MayBeNull());
    const Vector dv = EvaluateAll(*div, t);
    EXPECT_FALSE(dv.HasNulls());
    EXPECT_EQ(dv.F64()[1], std::numeric_limits<double>::infinity());
    auto copy = Compile(*Col("s", s), t);
    const Vector sv = EvaluateAll(*copy, t);
    EXPECT_FALSE(sv.HasNulls());
    EXPECT_EQ(View(sv.StrAt(1)), "b");
    auto c = std::make_unique<CaseExpression>();
    c->when_clauses.emplace_back(Bin(Op::GT, Col("x", x), Int(4)), Col("x", x));
    c->else_clause = Int(0);
    auto cc = Compile(*c, t);
    EXPECT_FALSE(cc->MayBeNull());
    const Vector cv = EvaluateAll(*cc, t);
    EXPECT_FALSE(cv.HasNulls());
    EXPECT_EQ(cv.I64()[1], 5);
}

}  // namespace shilmandb::parallel
