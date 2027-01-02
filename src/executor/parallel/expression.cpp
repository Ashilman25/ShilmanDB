#include "executor/parallel/expression.hpp"
#include "common/exception.hpp"
#include "executor/parallel/decimal.hpp"
#include "types/double_order.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace shilmandb::parallel {


// Scratch: temporaries borrowed for one call and handed back after

namespace {

// Which array a vector keeps its values in; scratch vectors are shared by storage.
enum Storage : int { 
    kI64 = 0, 
    kI128 = 1, 
    kF64 = 2, 
    kStr = 3 
};

// INTEGER, DATE and narrow DECIMAL share the 64-bit array.
Storage StorageOf(const VType& t) {
    switch (t.kind) {
        case Kind::INTEGER:
        case Kind::DATE:
            return kI64;
        case Kind::DECIMAL:
            return t.wide ? kI128 : kI64;
        case Kind::DOUBLE:
            return kF64;
        case Kind::STRING:
            return kStr;
    }
    return kI64;
}

}  // namespace

// Hands EvalScratch's temporaries out and takes them back.
struct ScratchAccess {
    // A free vector with the same storage as t, or a new one.
    static std::unique_ptr<Vector> TakeVector(EvalScratch& s, const VType& t) {
        auto& pool = s.vectors_[StorageOf(t)];
        if (pool.empty()) return std::make_unique<Vector>(t);
        std::unique_ptr<Vector> v = std::move(pool.back());
        pool.pop_back();
        return v;
    }

    // Takes a vector back, in plain form and with no NULLs.
    static void GiveVector(EvalScratch& s, std::unique_ptr<Vector> v) {
        if (v->Type().kind == Kind::STRING) v->SetDictionary(nullptr);
        v->ClearNulls();
        s.vectors_[StorageOf(v->Type())].push_back(std::move(v));
    }

    // Selections and tables work the same way.
    static std::unique_ptr<Selection> TakeSelection(EvalScratch& s) {
        if (s.selections_.empty()) return std::make_unique<Selection>();
        std::unique_ptr<Selection> sel = std::move(s.selections_.back());
        s.selections_.pop_back();
        return sel;
    }

    static void GiveSelection(EvalScratch& s, std::unique_ptr<Selection> sel) {
        s.selections_.push_back(std::move(sel));
    }

    static std::unique_ptr<std::vector<uint8_t>> TakeTable(EvalScratch& s) {
        if (s.tables_.empty()) return std::make_unique<std::vector<uint8_t>>();
        std::unique_ptr<std::vector<uint8_t>> t = std::move(s.tables_.back());
        s.tables_.pop_back();
        return t;
    }

    static void GiveTable(EvalScratch& s, std::unique_ptr<std::vector<uint8_t>> t) {
        s.tables_.push_back(std::move(t));
    }
};

namespace {

// A scratch vector borrowed on first use, handed back when the scope ends.
class TempVector {
public:
    explicit TempVector(EvalScratch& s) : s_(s) {}
    ~TempVector() {
        if (v_) ScratchAccess::GiveVector(s_, std::move(v_));
    }
    TempVector(const TempVector&) = delete;
    TempVector& operator=(const TempVector&) = delete;

    // The borrowed vector; its storage matches t.
    Vector& Get(const VType& t) {
        if (!v_) v_ = ScratchAccess::TakeVector(s_, t);
        assert(StorageOf(v_->Type()) == StorageOf(t));
        return *v_;
    }

private:
    EvalScratch& s_;
    std::unique_ptr<Vector> v_;
};

// A scratch selection for the length of a scope.
class TempSelection {
public:
    explicit TempSelection(EvalScratch& s) : s_(s), sel_(ScratchAccess::TakeSelection(s)) {}
    ~TempSelection() { ScratchAccess::GiveSelection(s_, std::move(sel_)); }
    TempSelection(const TempSelection&) = delete;
    TempSelection& operator=(const TempSelection&) = delete;

    Selection& operator*() { return *sel_; }

private:
    EvalScratch& s_;
    std::unique_ptr<Selection> sel_;
};

// A scratch byte table (one entry per dictionary entry) for the length of a scope.
class TempTable {
public:
    explicit TempTable(EvalScratch& s) : s_(s), t_(ScratchAccess::TakeTable(s)) {}
    ~TempTable() { ScratchAccess::GiveTable(s_, std::move(t_)); }
    TempTable(const TempTable&) = delete;
    TempTable& operator=(const TempTable&) = delete;

    std::vector<uint8_t>& operator*() { return *t_; }

private:
    EvalScratch& s_;
    std::unique_ptr<std::vector<uint8_t>> t_;
};


// Selection helpers

// Calls fn(row) for every active row, skipping the index array for "all".
template <typename Fn>
void ForRows(const Selection& rows, Fn fn) {
    const uint32_t n = rows.Size();
    if (rows.IsAll()) {
        for (uint32_t i = 0; i < n; ++i) fn(i);
    } else {
        const uint16_t* idx = rows.Data();
        for (uint32_t k = 0; k < n; ++k) fn(static_cast<uint32_t>(idx[k]));
    }
}

// Keeps the first `kept` rows; an "all" selection nothing left stays "all".
void Narrow(Selection& sel, uint32_t kept) {
    if (!sel.IsAll() || kept != sel.Size()) sel.Resize(kept);
}

// Keeps the rows where keep(row) is true, compacting in place.
template <typename Keep>
void FilterRows(Selection& sel, Keep keep) {
    uint16_t* idx = sel.Data();
    const uint32_t n = sel.Size();
    uint32_t kept = 0;
    if (sel.IsAll()) {
        for (uint32_t i = 0; i < n; ++i) {
            idx[kept] = static_cast<uint16_t>(i);
            kept += keep(i) ? 1 : 0;
        }
    } else {
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t i = idx[k];
            idx[kept] = static_cast<uint16_t>(i);
            kept += keep(i) ? 1 : 0;
        }
    }
    Narrow(sel, kept);
}

// Copies from into to, keeping the "all" flag.
void CopySelection(const Selection& from, Selection& to) {
    if (from.IsAll()) {
        to.SetAll(from.Size());
        return;
    }
    std::memcpy(to.Data(), from.Data(), from.Size() * sizeof(uint16_t));
    to.Resize(from.Size());
}

// out = all minus part, where part is inside all. out may be all itself.
void Subtract(const Selection& all, const Selection& part, Selection& out) {
    const uint16_t* p = part.Data();
    const uint32_t pn = part.Size();
    const uint32_t total = all.Size();
    const bool was_all = all.IsAll();
    uint16_t* o = out.Data();
    uint32_t n = 0;
    uint32_t j = 0;

    ForRows(all, [&](uint32_t i) {
        if (j < pn && p[j] == i) {
            ++j;
        } else {
            o[n++] = static_cast<uint16_t>(i);
        }
    });

    if (was_all && n == total) {
        out.SetAll(n);
    } else {
        out.Resize(n);
    }
}

// Writes the union of two disjoint ascending selections into sel, which held both.
void MergeInto(const Selection& a, const Selection& b, Selection& sel) {
    const uint16_t* pa = a.Data();
    const uint16_t* pb = b.Data();
    const uint32_t na = a.Size();
    const uint32_t nb = b.Size();
    uint16_t* o = sel.Data();
    uint32_t i = 0;
    uint32_t j = 0;
    uint32_t n = 0;
    while (i < na && j < nb) o[n++] = pa[i] < pb[j] ? pa[i++] : pb[j++];
    while (i < na) o[n++] = pa[i++];
    while (j < nb) o[n++] = pb[j++];
    Narrow(sel, n);
}

// NULL flags

// A batch's worth of zero flags, read in place of a missing NULL array.
constexpr uint8_t kNoNulls[kBatchSize] = {};

// The array itself, or the zeros when there is none.
const uint8_t* OrNoNulls(const uint8_t* nulls) {
    return nulls != nullptr ? nulls : kNoNulls;
}

// Keeps the rows where test(row) == want that neither NULL array marks.
// With no arrays it's the plain filter; test never sees a NULL row.
template <typename Test>
void KeepRows(Selection& sel, const uint8_t* a, const uint8_t* b, bool want, Test test) {
    if (a == nullptr && b == nullptr) {
        if (want) {
            FilterRows(sel, test);
        } else {
            FilterRows(sel, [&test](uint32_t i) { return !test(i); });
        }
        return;
    }
    const uint8_t* na = OrNoNulls(a);
    const uint8_t* nb = OrNoNulls(b);
    FilterRows(sel, [&](uint32_t i) { return (na[i] | nb[i]) == 0 && test(i) == want; });
}

// Writes the placeholder (0, 0.0 or '') into each flagged row; strings must be plain.
void WritePlaceholders(const Selection& rows, const uint8_t* flags, Vector& out) {
    switch (StorageOf(out.Type())) {
        case kI64: {
            int64_t* o = out.I64();
            ForRows(rows, [&](uint32_t i) {
                if (flags[i] != 0) o[i] = 0;
            });
            break;
        }
        case kI128: {
            __int128* o = out.I128();
            ForRows(rows, [&](uint32_t i) {
                if (flags[i] != 0) o[i] = 0;
            });
            break;
        }
        case kF64: {
            double* o = out.F64();
            ForRows(rows, [&](uint32_t i) {
                if (flags[i] != 0) o[i] = 0.0;
            });
            break;
        }
        case kStr: {
            StringRef* o = out.Str();
            ForRows(rows, [&](uint32_t i) {
                if (flags[i] != 0) o[i] = StringRef{"", 0};
            });
            break;
        }
    }
}

// Copies the rows' flags (nullptr: none) into out with a placeholder behind
// each NULL; when no row is NULL, out's array goes out of use instead.
void SetNulls(const Selection& rows, const uint8_t* from, Vector& out) {
    bool any = false;
    if (from != nullptr) ForRows(rows, [&](uint32_t i) { any = any || from[i] != 0; });
    if (!any) {
        out.ClearNulls();
        return;
    }
    uint8_t* flags = out.MutableNulls();
    ForRows(rows, [&](uint32_t i) { flags[i] = from[i] != 0 ? 1 : 0; });
    WritePlaceholders(rows, flags, out);
}

// Runs kernel on the rows neither array marks NULL, so its checks skip NULL rows,
// then flags the NULL rows with placeholders. With no arrays: every row, no flags.
template <typename Kernel>
void RunStrict(const Selection& rows, const uint8_t* a, const uint8_t* b, Vector& out, EvalScratch& s, Kernel kernel) {
    if (a == nullptr && b == nullptr) {
        kernel(rows);
        out.ClearNulls();
        return;
    }
    const uint8_t* na = OrNoNulls(a);
    const uint8_t* nb = OrNoNulls(b);
    TempSelection valid(s);
    CopySelection(rows, *valid);
    FilterRows(*valid, [&](uint32_t i) { return (na[i] | nb[i]) == 0; });
    kernel(*valid);
    if ((*valid).Size() == rows.Size()) {
        out.ClearNulls();
        return;
    }
    uint8_t* flags = out.MutableNulls();
    ForRows(rows, [&](uint32_t i) { flags[i] = (na[i] | nb[i]) != 0 ? 1 : 0; });
    WritePlaceholders(rows, flags, out);
}

// Small helpers

// Only an INTEGER whose result is INTEGER can be true; nonzero means true.
bool CanBeTrue(const VType& t) {
    return t.kind == Kind::INTEGER && t.result == TypeId::INTEGER;
}

// Digits in |v|, at least 1.
uint8_t Digits(__int128 v) {
    unsigned __int128 m = v < 0 ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
    uint8_t d = 1;
    while (m >= 10) {
        m /= 10;
        ++d;
    }
    return d;
}

// Digits an integer that isn't a constant may need when it meets a decimal.
uint8_t IntegerPrecision(TypeId result) {
    return result == TypeId::BIGINT ? 19 : 10;
}

// Signed arithmetic that wraps instead of overflowing.
int64_t WrapAdd(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
int64_t WrapSub(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}
int64_t WrapMul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}
int64_t WrapNeg(int64_t a) {
    return static_cast<int64_t>(0 - static_cast<uint64_t>(a));
}

// a - b; throws past 38 digits.
__int128 CheckedSub(__int128 a, __int128 b) {
    __int128 d;
    if (__builtin_sub_overflow(a, b, &d) || !detail::FitsDecimal(d)) detail::ThrowTooWide();
    return d;
}

// True when both inputs are 64-bit, so a 128-bit result can't overflow.
template <typename X, typename Y>
constexpr bool kBothNarrow = std::is_same<X, int64_t>::value && std::is_same<Y, int64_t>::value;

// Wide sums and products whose digit bound says they fit 38 digits, unchecked.
// Two 64-bit inputs widen and multiply directly; wider ones wrap, never undefined.
template <typename X, typename Y>
__int128 FastAdd(X x, Y y) {
    if constexpr (kBothNarrow<X, Y>) return static_cast<__int128>(x) + y;
    return static_cast<__int128>(static_cast<unsigned __int128>(x) + static_cast<unsigned __int128>(y));
}
template <typename X, typename Y>
__int128 FastSub(X x, Y y) {
    if constexpr (kBothNarrow<X, Y>) return static_cast<__int128>(x) - y;
    return static_cast<__int128>(static_cast<unsigned __int128>(x) - static_cast<unsigned __int128>(y));
}
template <typename X, typename Y>
__int128 FastMul(X x, Y y) {
    if constexpr (kBothNarrow<X, Y>) return static_cast<__int128>(x) * y;
    return static_cast<__int128>(static_cast<unsigned __int128>(x) * static_cast<unsigned __int128>(y));
}

// Debug check that a trusted digit bound held.
__int128 Fits(__int128 v) {
    assert(detail::FitsDecimal(v) && "a column passed its declared precision");
    return v;
}

// The sign of a * 10^d - b, without overflowing.
int CompareShifted(__int128 a, __int128 b, uint8_t d) {
    const __int128 p = Pow10(d);
    const __int128 q = b / p;
    const __int128 r = b % p;
    if (a != q) return a < q ? -1 : 1;
    return r > 0 ? -1 : (r < 0 ? 1 : 0);
}

// Bytewise order, the same as std::string's.
int CompareBytes(StringRef a, StringRef b) {
    return View(a).compare(View(b));
}

// SQL LIKE over views: `_` is one byte, `%` any run, no escape.
bool MatchLikeView(std::string_view str, std::string_view pattern) {
    size_t si = 0;
    size_t pi = 0;
    size_t star_p = std::string_view::npos;
    size_t match_s = 0;
    while (si < str.size()) {
        if (pi < pattern.size() && (pattern[pi] == '_' || pattern[pi] == str[si])) {
            ++si;
            ++pi;
        } else if (pi < pattern.size() && pattern[pi] == '%') {
            star_p = pi++;
            match_s = si;
        } else if (star_p != std::string_view::npos) {
            pi = star_p + 1;
            si = ++match_s;
        } else {
            return false;
        }
    }
    while (pi < pattern.size() && pattern[pi] == '%') ++pi;
    return pi == pattern.size();
}

// A VType from its four fields.
constexpr VType MakeType(Kind kind, TypeId result, uint8_t scale = 0, bool wide = false) {
    VType t;
    t.kind = kind;
    t.scale = scale;
    t.wide = wide;
    t.result = result;
    return t;
}

constexpr VType kBoolType = MakeType(Kind::INTEGER, TypeId::INTEGER);
constexpr VType kDoubleType = MakeType(Kind::DOUBLE, TypeId::DECIMAL);

// The two comparisons the operators are made of; doubles go by their one order, as in Value.
template <typename T>
bool Same(T a, T b) { return a == b; }
template <typename T>
bool Before(T a, T b) { return a < b; }
// Two types don't compile: a big integer beside a double would silently lose digits.
template <typename A, typename B>
bool Same(A, B) = delete;
template <typename A, typename B>
bool Before(A, B) = delete;
// SameDouble with no branch: a filter's answers are too hard to guess for one.
inline bool Same(double a, double b) { return (a == b) | ((a != a) & (b != b)); }
inline bool Before(double a, double b) { return DoubleBefore(a, b); }

// A double that isn't a NaN, such as most constants: one plain compare then gives that order.
struct Number {
    double v;
};
inline bool Same(double a, Number b) { return a == b.v; }
inline bool Same(Number a, double b) { return a.v == b; }
inline bool Same(Number a, Number b) { return a.v == b.v; }
inline bool Before(double a, Number b) { return a < b.v; }
inline bool Before(Number a, double b) { return !(a.v >= b); }  // a NaN is above it
inline bool Before(Number a, Number b) { return a.v < b.v; }

// The comparison operators, written with those two only.
struct CmpEq {
    template <typename A, typename B>
    bool operator()(A a, B b) const { return Same(a, b); }
};
struct CmpNe {
    template <typename A, typename B>
    bool operator()(A a, B b) const { return !Same(a, b); }
};
struct CmpLt {
    template <typename A, typename B>
    bool operator()(A a, B b) const { return Before(a, b); }
};
struct CmpGt {
    template <typename A, typename B>
    bool operator()(A a, B b) const { return Before(b, a); }
};
struct CmpLe {
    template <typename A, typename B>
    bool operator()(A a, B b) const { return !Before(b, a); }
};
struct CmpGe {
    template <typename A, typename B>
    bool operator()(A a, B b) const { return !Before(a, b); }
};

// Calls fn with the functor for a comparison operator.
template <typename Fn>
void WithCmp(BinaryOp::Op op, Fn&& fn) {
    switch (op) {
        case BinaryOp::Op::EQ:
            fn(CmpEq{});
            return;
        case BinaryOp::Op::NEQ:
            fn(CmpNe{});
            return;
        case BinaryOp::Op::LT:
            fn(CmpLt{});
            return;
        case BinaryOp::Op::GT:
            fn(CmpGt{});
            return;
        case BinaryOp::Op::LTE:
            fn(CmpLe{});
            return;
        case BinaryOp::Op::GTE:
            fn(CmpGe{});
            return;
        default:
            assert(false && "not a comparison");
    }
}

// How the two sides of a comparison or arithmetic node are read.
enum class Domain : uint8_t { I64, WIDE, F64, STR };

// A child's values: an array indexed by row, or one constant for every row.
template <typename T>
struct VecArg {
    const T* p;
    T operator[](uint32_t i) const { return p[i]; }
};
template <typename T>
struct ConstArg {
    T v;
    T operator[](uint32_t) const { return v; }
};

// The array a vector keeps T in.
template <typename T>
const T* DataOf(const Vector& v);
template <>
const int64_t* DataOf<int64_t>(const Vector& v) { return v.I64(); }
template <>
const __int128* DataOf<__int128>(const Vector& v) { return v.I128(); }
template <>
const double* DataOf<double>(const Vector& v) { return v.F64(); }
template <typename T>
T* MutableDataOf(Vector& v);
template <>
int64_t* MutableDataOf<int64_t>(Vector& v) { return v.I64(); }
template <>
__int128* MutableDataOf<__int128>(Vector& v) { return v.I128(); }
template <>
double* MutableDataOf<double>(Vector& v) { return v.F64(); }

// out[i] = f(a[i], b[i]) for every active row.
template <typename A, typename B, typename O, typename F>
void Map2(const Selection& rows, const A& a, const B& b, O* out, F f) {
    const uint32_t n = rows.Size();
    if (rows.IsAll()) {
        for (uint32_t i = 0; i < n; ++i) out[i] = f(a[i], b[i]);
    } else {
        const uint16_t* idx = rows.Data();
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t i = idx[k];
            out[i] = f(a[i], b[i]);
        }
    }
}

// Nodes


class Node;
using NodePtr = std::unique_ptr<Node>;

// A compiled node: its type, its digit bound, whether it may be NULL,
// and how to read its values.
class Node : public CompiledExpr {
public:
    Node(VType type, uint8_t precision, bool may_be_null = false) : type_(type), precision_(precision), may_be_null_(may_be_null) {}

    [[nodiscard]] VType Type() const override { return type_; }

    // Fixed when the node is built.
    [[nodiscard]] bool MayBeNull() const final { return may_be_null_; }

    // Most digits a DECIMAL, or an integer meeting one, can hold.
    [[nodiscard]] uint8_t Precision() const { return precision_; }

    // True for a folded constant.
    [[nodiscard]] virtual bool IsConstant() const { return false; }

    // True when every child is a constant, so this node can fold.
    [[nodiscard]] virtual bool ChildrenConstant() const = 0;

    // True when a NULL constant child makes every row NULL, so it folds.
    [[nodiscard]] virtual bool NullChild() const { return false; }

    // Evaluates, then keeps the rows whose value is a true INTEGER and not NULL.
    void Select(const Batch& in, Selection& sel, EvalScratch& scratch) const override;

    // The rest of Select's rows when nothing can be NULL, else FalseRows.
    void SelectFalse(const Batch& in, Selection& sel, EvalScratch& scratch) const final;

protected:
    // SelectFalse for a node that may be NULL: rows neither true nor NULL.
    virtual void FalseRows(const Batch& in, Selection& sel, EvalScratch& scratch) const;

    // Debug check that out keeps values where this node writes them.
    void CheckOut(const Vector& out) const {
        assert(StorageOf(out.Type()) == StorageOf(type_) && "output vector has the wrong storage");
        (void)out;
    }

private:
    VType type_;
    uint8_t precision_;
    bool may_be_null_;
};

// A child's values for `rows`: its batch vector, or a scratch vector it fills.
const Vector& ValuesOf(const Node& n, const Batch& in, const Selection& rows, EvalScratch& s, TempVector& hold) {
    if (const Vector* v = n.Direct(in)) return *v;
    Vector& out = hold.Get(n.Type());
    n.Evaluate(in, rows, out, s);
    return out;
}

// A child's NULL flags in v; nullptr when the child can't be NULL.
const uint8_t* NullsOf(const Node& n, const Vector& v) {
    return n.MayBeNull() ? v.Nulls() : nullptr;
}

void Node::Select(const Batch& in, Selection& sel, EvalScratch& scratch) const {
    TempVector hold(scratch);
    const Vector& v = ValuesOf(*this, in, sel, scratch, hold);  // runs even when nothing can be true, for errors
    if (!CanBeTrue(type_)) {
        sel.Resize(0);
        return;
    }
    const int64_t* a = v.I64();
    KeepRows(sel, NullsOf(*this, v), nullptr, true, [a](uint32_t i) { return a[i] != 0; });
}

void Node::SelectFalse(const Batch& in, Selection& sel, EvalScratch& scratch) const {
    if (may_be_null_) {
        FalseRows(in, sel, scratch);
        return;
    }
    TempSelection yes(scratch);
    CopySelection(sel, *yes);
    Select(in, *yes, scratch);
    Subtract(sel, *yes, sel);
}

// Non-NULL rows whose value is zero; a never-true value is false wherever it isn't NULL.
void Node::FalseRows(const Batch& in, Selection& sel, EvalScratch& scratch) const {
    TempVector hold(scratch);
    const Vector& v = ValuesOf(*this, in, sel, scratch, hold);
    if (!CanBeTrue(type_)) {
        KeepRows(sel, NullsOf(*this, v), nullptr, true, [](uint32_t) { return true; });
        return;
    }
    const int64_t* a = v.I64();
    KeepRows(sel, NullsOf(*this, v), nullptr, true, [a](uint32_t i) { return a[i] == 0; });
}

// A node whose value is 1, 0 or NULL, built from Select and SelectFalse.
class PredicateNode : public Node {
public:
    explicit PredicateNode(bool may_be_null) : Node(kBoolType, 1, may_be_null) {}

    // 1 for the rows Select keeps, 0 for the others; when it may be NULL,
    // the rows neither Select nor SelectFalse keeps are NULL.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& scratch) const override {
        CheckOut(out);
        TempSelection yes(scratch);
        CopySelection(rows, *yes);
        Select(in, *yes, scratch);
        int64_t* o = out.I64();
        ForRows(rows, [o](uint32_t i) { o[i] = 0; });
        ForRows(*yes, [o](uint32_t i) { o[i] = 1; });
        if (!MayBeNull()) {
            out.ClearNulls();
            return;
        }
        TempSelection no(scratch);
        CopySelection(rows, *no);
        SelectFalse(in, *no, scratch);
        if ((*yes).Size() + (*no).Size() == rows.Size()) {
            out.ClearNulls();
            return;
        }
        uint8_t* flags = out.MutableNulls();
        ForRows(rows, [flags](uint32_t i) { flags[i] = 1; });
        ForRows(*yes, [flags](uint32_t i) { flags[i] = 0; });
        ForRows(*no, [flags](uint32_t i) { flags[i] = 0; });
    }

protected:
    // Every predicate that may be NULL says which rows are false.
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& scratch) const override = 0;
};

// Column 

// Reads one slot of the batch; nullable when the layout marks the slot.
class ColumnNode final : public Node {
public:
    ColumnNode(uint32_t slot, VType type, uint8_t precision, bool nullable) : Node(type, precision, nullable), slot_(slot) {}

    bool ChildrenConstant() const override { return false; }

    const Vector* Direct(const Batch& in) const override {
        assert(slot_ < in.slots.size() && "column slot past the batch");
        assert(StorageOf(in.slots[slot_].Type()) == StorageOf(Type()) && "slot holds another type");
        return &in.slots[slot_];
    }

    std::optional<uint32_t> Slot() const override { return slot_; }

    // Copies the rows' values and NULL flags; strings come out plain.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch&) const override {
        CheckOut(out);
        const Vector& src = *Direct(in);
        const uint8_t* nulls = NullsOf(*this, src);
        switch (StorageOf(Type())) {
            case kI64: {
                const int64_t* a = src.I64();
                int64_t* o = out.I64();
                ForRows(rows, [&](uint32_t i) { o[i] = a[i]; });
                break;
            }
            case kI128: {
                const __int128* a = src.I128();
                __int128* o = out.I128();
                ForRows(rows, [&](uint32_t i) { o[i] = a[i]; });
                break;
            }
            case kF64: {
                const double* a = src.F64();
                double* o = out.F64();
                ForRows(rows, [&](uint32_t i) { o[i] = a[i]; });
                break;
            }
            case kStr: {
                out.SetDictionary(nullptr);
                StringRef* o = out.Str();
                if (nulls != nullptr) {
                    // A dictionary NULL's code is never looked up.
                    ForRows(rows, [&](uint32_t i) { o[i] = nulls[i] != 0 ? StringRef{"", 0} : src.StrAt(i); });
                } else {
                    ForRows(rows, [&](uint32_t i) { o[i] = src.StrAt(i); });
                }
                break;
            }
        }
        SetNulls(rows, nulls, out);
    }

private:
    uint32_t slot_;
};

//  Constant 

// A literal or a folded sub-expression: one value, or NULL, for every row.
// A NULL literal starts untyped (text) and takes the type of what it meets.
class ConstantNode final : public Node {
public:
    ConstantNode(VType type, uint8_t precision, int64_t i64, __int128 i128, double f64, std::string str, bool null = false, bool untyped = false)
        : Node(type, precision, null), i64_(i64), i128_(i128), f64_(f64), str_(std::move(str)), untyped_(untyped) {}

    bool IsConstant() const override { return true; }
    bool ChildrenConstant() const override { return false; }

    // A NULL constant's values are the placeholders.
    bool IsNull() const { return MayBeNull(); }

    // A NULL literal no other side has typed yet.
    bool IsUntyped() const { return untyped_; }

    int64_t I64() const { return i64_; }
    __int128 I128() const { return Type().wide ? i128_ : i64_; }
    double F64() const { return f64_; }
    StringRef Str() const { return StringRef{str_.data(), static_cast<uint32_t>(str_.size())}; }

    // The constant as the type T a kernel reads.
    template <typename T>
    T As() const;

    void Evaluate(const Batch&, const Selection& rows, Vector& out, EvalScratch&) const override {
        CheckOut(out);
        switch (StorageOf(Type())) {
            case kI64: {
                int64_t* o = out.I64();
                ForRows(rows, [&](uint32_t i) { o[i] = i64_; });
                break;
            }
            case kI128: {
                __int128* o = out.I128();
                ForRows(rows, [&](uint32_t i) { o[i] = i128_; });
                break;
            }
            case kF64: {
                double* o = out.F64();
                ForRows(rows, [&](uint32_t i) { o[i] = f64_; });
                break;
            }
            case kStr: {
                out.SetDictionary(nullptr);
                StringRef* o = out.Str();
                const StringRef s = Str();
                ForRows(rows, [&](uint32_t i) { o[i] = s; });
                break;
            }
        }
        if (!IsNull()) {
            out.ClearNulls();
            return;
        }
        uint8_t* flags = out.MutableNulls();
        ForRows(rows, [flags](uint32_t i) { flags[i] = 1; });
    }

    void Select(const Batch&, Selection& sel, EvalScratch&) const override {
        if (IsNull() || !(CanBeTrue(Type()) && i64_ != 0)) sel.Resize(0);
    }

protected:
    void FalseRows(const Batch&, Selection& sel, EvalScratch&) const override { sel.Resize(0); }

private:
    int64_t i64_;
    __int128 i128_;
    double f64_;
    std::string str_;  // owns a string constant's bytes
    bool untyped_;
};

template <>
int64_t ConstantNode::As<int64_t>() const {
    assert(StorageOf(Type()) == kI64);
    return i64_;
}
template <>
__int128 ConstantNode::As<__int128>() const { return I128(); }
template <>
double ConstantNode::As<double>() const { return f64_; }

// A node already known to be a constant.
const ConstantNode& AsConstant(const Node& n) {
    assert(n.IsConstant());
    return static_cast<const ConstantNode&>(n);
}

// Constants of each kind; an integer's digits are its own.
NodePtr MakeInteger(int64_t v, TypeId result) {
    return std::make_unique<ConstantNode>(MakeType(Kind::INTEGER, result), Digits(v), v, 0, 0.0, std::string());
}

// An exact decimal constant, narrow while its digits fit 18.
NodePtr MakeDecimal(__int128 v, uint8_t scale) {
    const uint8_t p = std::max<uint8_t>(Digits(v), std::max<uint8_t>(scale, 1));
    const bool wide = p > 18;
    return std::make_unique<ConstantNode>(MakeType(Kind::DECIMAL, TypeId::DECIMAL, scale, wide), p, wide ? 0 : static_cast<int64_t>(v), wide ? v : 0, 0.0, std::string());
}

NodePtr MakeDouble(double v) {
    return std::make_unique<ConstantNode>(kDoubleType, 0, 0, 0, v, std::string());
}

NodePtr MakeDate(int64_t days) {
    return std::make_unique<ConstantNode>(MakeType(Kind::DATE, TypeId::DATE), 0, days, 0, 0.0, std::string());
}

NodePtr MakeString(std::string s) {
    return std::make_unique<ConstantNode>(MakeType(Kind::STRING, TypeId::VARCHAR), 0, 0, 0, 0.0, std::move(s));
}

// A NULL of type t for every row.
NodePtr MakeNull(const VType& t, uint8_t precision) {
    return std::make_unique<ConstantNode>(t, precision, 0, 0, 0.0, std::string(), true);
}

// A NULL literal: text, as Postgres reads an unknown, until another side types it.
NodePtr MakeUntypedNull() {
    return std::make_unique<ConstantNode>(MakeType(Kind::STRING, TypeId::VARCHAR), 0, 0, 0, 0.0, std::string(), true, true);
}

// True for a NULL constant, typed or not.
bool IsNullConstant(const Node& n) {
    return n.IsConstant() && AsConstant(n).IsNull();
}

// True for a NULL literal that hasn't met a type.
bool IsUntypedNull(const Node& n) {
    return n.IsConstant() && AsConstant(n).IsUntyped();
}

// An untyped NULL beside a typed side takes that side's type and digits.
void TypeNullLike(NodePtr& n, const Node& other) {
    if (IsUntypedNull(*n) && !IsUntypedNull(other)) n = MakeNull(other.Type(), other.Precision());
}

// Digits for a decimal: at least its scale and 1, and 19 when wide,
// so a wide value never meets a sum or product that narrows it.
uint8_t DecimalDigits(int digits, uint8_t scale, bool wide) {
    const int p = std::max({digits, static_cast<int>(scale), 1, wide ? 19 : 0});
    return static_cast<uint8_t>(std::min<int>(p, kMaxDecimalDigits));
}

// Row `row` of v as a constant of type t, the replaced node's type.
NodePtr ConstantFrom(const VType& t, const Vector& v, uint32_t row) {
    switch (t.kind) {
        case Kind::INTEGER:
            return MakeInteger(v.I64()[row], t.result);
        case Kind::DATE:
            return MakeDate(v.I64()[row]);
        case Kind::DECIMAL: {
            const __int128 x = t.wide ? v.I128()[row] : v.I64()[row];
            const uint8_t p = DecimalDigits(Digits(x), t.scale, t.wide);
            return std::make_unique<ConstantNode>(t, p, t.wide ? 0 : static_cast<int64_t>(x), t.wide ? x : 0, 0.0, std::string());
        }
        case Kind::DOUBLE:
            return MakeDouble(v.F64()[row]);
        case Kind::STRING:
            return MakeString(std::string(View(v.StrAt(row))));
    }
    return nullptr;
}

// Calls fn with the child as a VecArg or, for a constant, a ConstArg.
// nulls gets the child's NULL flags first, or nullptr when it has none.
template <typename T, typename Fn>
void WithArg(const Node& n, const Batch& in, const Selection& rows, EvalScratch& s, TempVector& hold, const uint8_t*& nulls, Fn&& fn) {
    if (n.IsConstant()) {
        assert(!IsNullConstant(n) && "a NULL constant folds before a kernel reads it");
        nulls = nullptr;
        fn(ConstArg<T>{AsConstant(n).As<T>()});
    } else {
        const Vector& v = ValuesOf(n, in, rows, s, hold);
        nulls = NullsOf(n, v);
        fn(VecArg<T>{DataOf<T>(v)});
    }
}

// The same for a decimal, read in whichever width it is held.
template <typename Fn>
void WithDecimalArg(const Node& n, const Batch& in, const Selection& rows, EvalScratch& s, TempVector& hold, const uint8_t*& nulls, Fn&& fn) {
    if (StorageOf(n.Type()) == kI128) {
        WithArg<__int128>(n, in, rows, s, hold, nulls, fn);
    } else {
        WithArg<int64_t>(n, in, rows, s, hold, nulls, fn);
    }
}

// Calls fn(a, b) with both children read as T, the left one first.
// ln and rn get their NULL flags.
template <typename T, typename Fn>
void WithArgs(const Node& l, const Node& r, const Batch& in, const Selection& rows, EvalScratch& s, const uint8_t*& ln, const uint8_t*& rn, Fn&& fn) {
    TempVector hl(s);
    TempVector hr(s);
    WithArg<T>(l, in, rows, s, hl, ln, [&](const auto& a) {
        WithArg<T>(r, in, rows, s, hr, rn, [&](const auto& b) { fn(a, b); });
    });
}

// Calls fn with a double child's values; a constant that isn't a NaN goes as a Number.
template <typename Fn>
void AsNumber(const VecArg<double>& a, Fn&& fn) { fn(a); }
template <typename Fn>
void AsNumber(const ConstArg<double>& a, Fn&& fn) {
    if (std::isnan(a.v)) {
        fn(a);
    } else {
        fn(ConstArg<Number>{Number{a.v}});
    }
}

// WithArgs for comparing two doubles.
template <typename Fn>
void WithDoubles(const Node& l, const Node& r, const Batch& in, const Selection& rows, EvalScratch& s, const uint8_t*& ln, const uint8_t*& rn, Fn&& fn) {
    WithArgs<double>(l, r, in, rows, s, ln, rn, [&](const auto& a, const auto& b) {
        AsNumber(a, [&](const auto& x) { AsNumber(b, [&](const auto& y) { fn(x, y); }); });
    });
}

// ---- Cast ----

enum class CastOp : uint8_t { INT_TO_DOUBLE, DECIMAL_TO_DOUBLE, TO_DECIMAL };

// Converts a child to a double, or to a wider or finer exact decimal.
class CastNode final : public Node {
public:
    // checked: a wide result may pass 38 digits, so each value is checked.
    CastNode(CastOp op, NodePtr child, VType to, uint8_t precision, bool checked = false)
        : Node(to, precision, child->MayBeNull()), op_(op), child_(std::move(child)), checked_(checked) {}

    bool ChildrenConstant() const override { return child_->IsConstant(); }
    bool NullChild() const override { return IsNullConstant(*child_); }

    // NULL rows stay NULL and are never converted, so a checked cast skips them.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& s) const override {
        CheckOut(out);
        TempVector hold(s);
        const Vector& src = ValuesOf(*child_, in, rows, s, hold);
        const VType from = child_->Type();
        RunStrict(rows, NullsOf(*child_, src), nullptr, out, s, [&](const Selection& on) {
            switch (op_) {
                case CastOp::INT_TO_DOUBLE: {
                    const int64_t* a = src.I64();
                    double* o = out.F64();
                    ForRows(on, [&](uint32_t i) { o[i] = static_cast<double>(a[i]); });
                    break;
                }
                case CastOp::DECIMAL_TO_DOUBLE: {
                    double* o = out.F64();
                    if (from.wide) {
                        const __int128* a = src.I128();
                        ForRows(on, [&](uint32_t i) { o[i] = DecimalToDouble(a[i], from.scale); });
                    } else {
                        const int64_t* a = src.I64();
                        ForRows(on, [&](uint32_t i) { o[i] = DecimalToDouble(a[i], from.scale); });
                    }
                    break;
                }
                case CastOp::TO_DECIMAL:
                    ToDecimal(src, from, on, out);
                    break;
            }
        });
    }

private:
    // Raises the scale (and maybe the width). Wide results are checked only when
    // the digit bound passes 38; otherwise they can't overflow.
    void ToDecimal(const Vector& src, const VType& from, const Selection& rows, Vector& out) const {
        const uint8_t from_scale = from.kind == Kind::DECIMAL ? from.scale : 0;
        const bool from_wide = from.kind == Kind::DECIMAL && from.wide;
        const uint8_t diff = static_cast<uint8_t>(Type().scale - from_scale);
        if (Type().wide) {
            __int128* o = out.I128();
            if (from_wide) {
                const __int128* a = src.I128();
                Widen(rows, a, diff, o);
            } else {
                const int64_t* a = src.I64();
                Widen(rows, a, diff, o);
            }
            return;
        }
        // Narrow to narrow: the digit bound says the product fits in 64 bits.
        assert(!from_wide && diff <= 18);
        const auto factor = static_cast<int64_t>(Pow10(diff));
        const int64_t* a = src.I64();
        int64_t* o = out.I64();
        ForRows(rows, [&](uint32_t i) { o[i] = WrapMul(a[i], factor); });
    }

    // o = a * 10^diff in 128 bits.
    template <typename T>
    void Widen(const Selection& rows, const T* a, uint8_t diff, __int128* o) const {
        if (diff == 0) {
            ForRows(rows, [&](uint32_t i) { o[i] = a[i]; });
        } else if (checked_) {
            const __int128 factor = Pow10(diff);
            ForRows(rows, [&](uint32_t i) { o[i] = CheckedMul(a[i], factor); });
        } else if (diff <= 18) {
            const auto factor = static_cast<int64_t>(Pow10(diff));
            ForRows(rows, [&](uint32_t i) { o[i] = Fits(FastMul(a[i], factor)); });
        } else {
            const __int128 factor = Pow10(diff);
            ForRows(rows, [&](uint32_t i) { o[i] = Fits(FastMul(a[i], factor)); });
        }
    }

    CastOp op_;
    NodePtr child_;
    bool checked_;
};

// ---- Arithmetic ----

// + - * / on two children already in one domain.
class ArithmeticNode final : public Node {
public:
    // WIDE takes either width on each side; checked: the result may pass 38 digits.
    ArithmeticNode(BinaryOp::Op op, Domain domain, NodePtr l, NodePtr r, VType type, uint8_t precision, bool checked = false)
        : Node(type, precision, l->MayBeNull() || r->MayBeNull()), op_(op), domain_(domain), l_(std::move(l)), r_(std::move(r)), checked_(checked) {}

    bool ChildrenConstant() const override { return l_->IsConstant() && r_->IsConstant(); }
    bool NullChild() const override { return IsNullConstant(*l_) || IsNullConstant(*r_); }

    // A row NULL on either side is NULL, and the kernel never sees it:
    // no division by its zero, no overflow check on its placeholder.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& s) const override {
        CheckOut(out);
        const uint8_t* ln = nullptr;
        const uint8_t* rn = nullptr;
        switch (domain_) {
            case Domain::I64:
                WithArgs<int64_t>(*l_, *r_, in, rows, s, ln, rn, [&](const auto& a, const auto& b) {
                    RunStrict(rows, ln, rn, out, s, [&](const Selection& on) { RunI64(on, a, b, out.I64()); });
                });
                break;
            case Domain::WIDE: {
                TempVector hl(s);
                TempVector hr(s);
                WithDecimalArg(*l_, in, rows, s, hl, ln, [&](const auto& a) {
                    WithDecimalArg(*r_, in, rows, s, hr, rn, [&](const auto& b) {
                        RunStrict(rows, ln, rn, out, s, [&](const Selection& on) { RunWide(on, a, b, out.I128()); });
                    });
                });
                break;
            }
            case Domain::F64:
                WithArgs<double>(*l_, *r_, in, rows, s, ln, rn, [&](const auto& a, const auto& b) {
                    RunStrict(rows, ln, rn, out, s, [&](const Selection& on) { RunF64(on, a, b, out.F64()); });
                });
                break;
            case Domain::STR:
                assert(false && "no string arithmetic");
                break;
        }
    }

private:
    // Integers and narrow decimals wrap; division truncates and throws on zero.
    template <typename A, typename B>
    void RunI64(const Selection& rows, const A& a, const B& b, int64_t* o) const {
        switch (op_) {
            case BinaryOp::Op::ADD:
                Map2(rows, a, b, o, WrapAdd);
                break;
            case BinaryOp::Op::SUB:
                Map2(rows, a, b, o, WrapSub);
                break;
            case BinaryOp::Op::MUL:
                Map2(rows, a, b, o, WrapMul);
                break;
            default:
                ForRows(rows, [&](uint32_t i) {
                    if (b[i] == 0) throw DatabaseException(sqlstate::kDivisionByZero, "Division by zero");
                });
                Map2(rows, a, b, o, [](int64_t x, int64_t y) { return y == -1 ? WrapNeg(x) : x / y; });
                break;
        }
    }

    // Wide decimals: checked past 38 digits only when the digit bound allows it.
    template <typename A, typename B>
    void RunWide(const Selection& rows, const A& a, const B& b, __int128* o) const {
        if (checked_) {
            switch (op_) {
                case BinaryOp::Op::ADD:
                    Map2(rows, a, b, o, [](__int128 x, __int128 y) { return CheckedAdd(x, y); });
                    break;
                case BinaryOp::Op::SUB:
                    Map2(rows, a, b, o, [](__int128 x, __int128 y) { return CheckedSub(x, y); });
                    break;
                default:
                    Map2(rows, a, b, o, [](__int128 x, __int128 y) { return CheckedMul(x, y); });
                    break;
            }
            return;
        }
        switch (op_) {
            case BinaryOp::Op::ADD:
                Map2(rows, a, b, o, [](auto x, auto y) { return Fits(FastAdd(x, y)); });
                break;
            case BinaryOp::Op::SUB:
                Map2(rows, a, b, o, [](auto x, auto y) { return Fits(FastSub(x, y)); });
                break;
            default:
                Map2(rows, a, b, o, [](auto x, auto y) { return Fits(FastMul(x, y)); });
                break;
        }
    }

    // Plain doubles; any zero divisor gives +infinity.
    template <typename A, typename B>
    void RunF64(const Selection& rows, const A& a, const B& b, double* o) const {
        switch (op_) {
            case BinaryOp::Op::ADD:
                Map2(rows, a, b, o, [](double x, double y) { return x + y; });
                break;
            case BinaryOp::Op::SUB:
                Map2(rows, a, b, o, [](double x, double y) { return x - y; });
                break;
            case BinaryOp::Op::MUL:
                Map2(rows, a, b, o, [](double x, double y) { return x * y; });
                break;
            default:
                Map2(rows, a, b, o, [](double x, double y) {
                    return y == 0.0 ? std::numeric_limits<double>::infinity() : x / y;
                });
                break;
        }
    }

    BinaryOp::Op op_;
    Domain domain_;
    NodePtr l_;
    NodePtr r_;
    bool checked_;
};

// Negate 

class NegateNode final : public Node {
public:
    explicit NegateNode(NodePtr child) : Node(child->Type(), child->Precision(), child->MayBeNull()), child_(std::move(child)) {}

    bool ChildrenConstant() const override { return child_->IsConstant(); }
    bool NullChild() const override { return IsNullConstant(*child_); }

    // NULL rows stay NULL with the placeholder.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& s) const override {
        CheckOut(out);
        TempVector hold(s);
        const Vector& src = ValuesOf(*child_, in, rows, s, hold);
        RunStrict(rows, NullsOf(*child_, src), nullptr, out, s, [&](const Selection& on) {
            switch (StorageOf(Type())) {
                case kI64: {
                    const int64_t* a = src.I64();
                    int64_t* o = out.I64();
                    ForRows(on, [&](uint32_t i) { o[i] = WrapNeg(a[i]); });
                    break;
                }
                case kI128: {
                    const __int128* a = src.I128();  // within 38 digits, so negating is safe
                    __int128* o = out.I128();
                    ForRows(on, [&](uint32_t i) { o[i] = -a[i]; });
                    break;
                }
                case kF64: {
                    const double* a = src.F64();
                    double* o = out.F64();
                    ForRows(on, [&](uint32_t i) { o[i] = -a[i]; });
                    break;
                }
                case kStr:
                    assert(false && "no string negation");
                    break;
            }
        });
    }

private:
    NodePtr child_;
};

// Keeps the rows where pred(string) == want, never a NULL row; nulls may be nullptr.
// On a dictionary no bigger than the selection, pred runs once per entry and rows
// look up their code; a NULL row's code is masked before it's looked up.
// Testing entries no row uses is safe only because string predicates never throw.
template <typename Pred>
void FilterStrings(const Vector& v, const uint8_t* nulls, Selection& sel, EvalScratch& s, bool want, Pred pred) {
    if (v.IsDictionary() && v.Entries().size() <= sel.Size()) {
        const std::vector<StringRef>& entries = v.Entries();
        TempTable table(s);
        std::vector<uint8_t>& t = *table;
        t.resize(entries.size());
        for (size_t e = 0; e < entries.size(); ++e) t[e] = pred(entries[e]) == want ? 1 : 0;
        const uint32_t* codes = v.Codes();
        const uint8_t* hit = t.data();
        if (nulls != nullptr) {
            FilterRows(sel, [&](uint32_t i) { return nulls[i] == 0 && hit[codes[i]] != 0; });
        } else {
            FilterRows(sel, [&](uint32_t i) { return hit[codes[i]] != 0; });
        }
        return;
    }
    KeepRows(sel, nulls, nullptr, want, [&](uint32_t i) { return pred(v.StrAt(i)); });
}

//  Compare 

// = <> < > <= >= on two children already in one domain.
// A row NULL on either side is NULL.
class CompareNode final : public PredicateNode {
public:
    CompareNode(BinaryOp::Op op, Domain domain, NodePtr l, NodePtr r, uint8_t shift_l, uint8_t shift_r) : PredicateNode(l->MayBeNull() || r->MayBeNull()), op_(op), domain_(domain), l_(std::move(l)), r_(std::move(r)), shift_l_(shift_l), shift_r_(shift_r) {}

    bool ChildrenConstant() const override { return l_->IsConstant() && r_->IsConstant(); }
    bool NullChild() const override { return IsNullConstant(*l_) || IsNullConstant(*r_); }

    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override { Filter(in, sel, s, true); }

    // Numbers write 1 / 0 directly, NULL where either side is; strings go through Select.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& s) const override {
        CheckOut(out);
        int64_t* o = out.I64();
        const uint8_t* ln = nullptr;
        const uint8_t* rn = nullptr;
        switch (domain_) {
            case Domain::I64:
                WithArgs<int64_t>(*l_, *r_, in, rows, s, ln, rn, [&](const auto& a, const auto& b) {
                    RunStrict(rows, ln, rn, out, s, [&](const Selection& on) {
                        WithCmp(op_, [&](auto cmp) { Map2(on, a, b, o, [cmp](int64_t x, int64_t y) -> int64_t { return cmp(x, y) ? 1 : 0; }); });
                    });
                });
                break;
            case Domain::F64:
                WithDoubles(*l_, *r_, in, rows, s, ln, rn, [&](const auto& a, const auto& b) {
                    RunStrict(rows, ln, rn, out, s, [&](const Selection& on) {
                        WithCmp(op_, [&](auto cmp) { Map2(on, a, b, o, [cmp](auto x, auto y) -> int64_t { return cmp(x, y) ? 1 : 0; }); });
                    });
                });
                break;
            case Domain::WIDE:
                WithArgs<__int128>(*l_, *r_, in, rows, s, ln, rn, [&](const auto& a, const auto& b) {
                    RunStrict(rows, ln, rn, out, s, [&](const Selection& on) {
                        WithCmp(op_, [&](auto cmp) {
                            Map2(on, a, b, o, [&](__int128 x, __int128 y) -> int64_t { return cmp(Wide(x, y), 0) ? 1 : 0; });
                        });
                    });
                });
                break;
            case Domain::STR:
                PredicateNode::Evaluate(in, rows, out, s);
                break;
        }
    }

protected:
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override { Filter(in, sel, s, false); }

private:
    // Keeps the rows, NULL on neither side, where the comparison is `want`.
    void Filter(const Batch& in, Selection& sel, EvalScratch& s, bool want) const {
        const uint8_t* ln = nullptr;
        const uint8_t* rn = nullptr;
        switch (domain_) {
            case Domain::I64:
                WithArgs<int64_t>(*l_, *r_, in, sel, s, ln, rn, [&](const auto& a, const auto& b) {
                    WithCmp(op_, [&](auto cmp) { KeepRows(sel, ln, rn, want, [&](uint32_t i) { return cmp(a[i], b[i]); }); });
                });
                break;
            case Domain::F64:
                WithDoubles(*l_, *r_, in, sel, s, ln, rn, [&](const auto& a, const auto& b) {
                    WithCmp(op_, [&](auto cmp) { KeepRows(sel, ln, rn, want, [&](uint32_t i) { return cmp(a[i], b[i]); }); });
                });
                break;
            case Domain::WIDE:
                WithArgs<__int128>(*l_, *r_, in, sel, s, ln, rn, [&](const auto& a, const auto& b) {
                    WithCmp(op_, [&](auto cmp) { KeepRows(sel, ln, rn, want, [&](uint32_t i) { return cmp(Wide(a[i], b[i]), 0); }); });
                });
                break;
            case Domain::STR:
                FilterStringRows(in, sel, s, want);
                break;
        }
    }

    // The sign of l - r once both sides sit at the common scale.
    int Wide(__int128 a, __int128 b) const {
        if (shift_l_ > 0) return CompareShifted(a, b, shift_l_);
        if (shift_r_ > 0) return -CompareShifted(b, a, shift_r_);
        return a < b ? -1 : (b < a ? 1 : 0);
    }

    // Bytewise; a dictionary side against a constant is tested once per entry.
    void FilterStringRows(const Batch& in, Selection& sel, EvalScratch& s, bool want) const {
        TempVector hl(s);
        TempVector hr(s);
        WithCmp(op_, [&](auto cmp) {
            if (r_->IsConstant()) {
                const StringRef c = AsConstant(*r_).Str();
                const Vector& v = ValuesOf(*l_, in, sel, s, hl);
                FilterStrings(v, NullsOf(*l_, v), sel, s, want, [&](StringRef x) { return cmp(CompareBytes(x, c), 0); });
            } else if (l_->IsConstant()) {
                const StringRef c = AsConstant(*l_).Str();
                const Vector& v = ValuesOf(*r_, in, sel, s, hr);
                FilterStrings(v, NullsOf(*r_, v), sel, s, want, [&](StringRef x) { return cmp(CompareBytes(c, x), 0); });
            } else {
                const Vector& lv = ValuesOf(*l_, in, sel, s, hl);
                const Vector& rv = ValuesOf(*r_, in, sel, s, hr);
                KeepRows(sel, NullsOf(*l_, lv), NullsOf(*r_, rv), want, [&](uint32_t i) { return cmp(CompareBytes(lv.StrAt(i), rv.StrAt(i)), 0); });
            }
        });
    }

    BinaryOp::Op op_;
    Domain domain_;
    NodePtr l_;
    NodePtr r_;
    uint8_t shift_l_;  // WIDE only: powers of ten the left side is behind
    uint8_t shift_r_;
};

// ---- AND / OR / NOT ----

// TRUE when both sides are, FALSE when either is. The right side never runs
// on rows the left side already decided.
class AndNode final : public PredicateNode {
public:
    AndNode(NodePtr l, NodePtr r) : PredicateNode(l->MayBeNull() || r->MayBeNull()), l_(std::move(l)), r_(std::move(r)) {}

    bool ChildrenConstant() const override { return l_->IsConstant() && r_->IsConstant(); }

    // The right side runs only on rows the left side left true.
    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override {
        l_->Select(in, sel, s);
        if (sel.Size() > 0) r_->Select(in, sel, s);
    }

protected:
    // The right side runs only on rows the left side left true or NULL.
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override {
        if (sel.Size() == 0) return;
        TempSelection left_false(s);
        CopySelection(sel, *left_false);
        l_->SelectFalse(in, *left_false, s);
        if ((*left_false).Size() == sel.Size()) return;  // every row is already false

        TempSelection rest(s);
        Subtract(sel, *left_false, *rest);
        r_->SelectFalse(in, *rest, s);
        MergeInto(*left_false, *rest, sel);
    }

private:
    NodePtr l_;
    NodePtr r_;
};

// TRUE when either side is, FALSE when both are.
class OrNode final : public PredicateNode {
public:
    OrNode(NodePtr l, NodePtr r) : PredicateNode(l->MayBeNull() || r->MayBeNull()), l_(std::move(l)), r_(std::move(r)) {}

    bool ChildrenConstant() const override { return l_->IsConstant() && r_->IsConstant(); }

    // The right side runs only on rows the left side left false or NULL.
    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override {
        if (sel.Size() == 0) return;
        TempSelection taken(s);
        CopySelection(sel, *taken);
        l_->Select(in, *taken, s);
        if ((*taken).Size() == sel.Size()) return;  // every row is already true

        TempSelection rest(s);
        Subtract(sel, *taken, *rest);
        r_->Select(in, *rest, s);
        MergeInto(*taken, *rest, sel);
    }

protected:
    // The right side runs only on rows the left side left false.
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override {
        l_->SelectFalse(in, sel, s);
        if (sel.Size() > 0) r_->SelectFalse(in, sel, s);
    }

private:
    NodePtr l_;
    NodePtr r_;
};

// Swaps TRUE and FALSE; NULL stays NULL. When the child can't be NULL,
// its false rows are the rest of its true ones.
class NotNode final : public PredicateNode {
public:
    explicit NotNode(NodePtr child) : PredicateNode(child->MayBeNull()), child_(std::move(child)) {}

    bool ChildrenConstant() const override { return child_->IsConstant(); }

    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override { child_->SelectFalse(in, sel, s); }

protected:
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override { child_->Select(in, sel, s); }

private:
    NodePtr child_;
};

// ---- IN ----

// `column IN (constants)` as one probe against a set. A NULL operand is NULL;
// with a NULL in the list, a row that matches nothing is NULL, never FALSE.
class InNode final : public PredicateNode {
public:
    InNode(NodePtr operand, Domain domain, std::vector<int64_t> ints, std::vector<double> doubles, std::vector<std::string> strings, bool has_null)
        : PredicateNode(operand->MayBeNull() || has_null), operand_(std::move(operand)), domain_(domain), ints_(std::move(ints)),
          doubles_(std::move(doubles)), strings_(std::move(strings)), has_null_(has_null) {
        std::sort(ints_.begin(), ints_.end());
    }

    bool ChildrenConstant() const override { return false; }

    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override { Filter(in, sel, s, true); }

protected:
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override {
        if (has_null_) {
            sel.Resize(0);
            return;
        }
        Filter(in, sel, s, false);
    }

private:
    // Keeps the non-NULL rows whose match is `want`.
    void Filter(const Batch& in, Selection& sel, EvalScratch& s, bool want) const {
        TempVector hold(s);
        const Vector& v = ValuesOf(*operand_, in, sel, s, hold);
        const uint8_t* nulls = NullsOf(*operand_, v);
        switch (domain_) {
            case Domain::I64: {
                const int64_t* a = v.I64();
                KeepRows(sel, nulls, nullptr, want, [&](uint32_t i) { return std::binary_search(ints_.begin(), ints_.end(), a[i]); });
                break;
            }
            case Domain::F64: {
                const double* a = v.F64();
                KeepRows(sel, nulls, nullptr, want, [&](uint32_t i) {
                    return std::any_of(doubles_.begin(), doubles_.end(), [&](double d) { return a[i] == d; });
                });
                break;
            }
            case Domain::STR:
                FilterStrings(v, nulls, sel, s, want, [&](StringRef x) {
                    const std::string_view sv = View(x);
                    return std::any_of(strings_.begin(), strings_.end(), [&](const std::string& c) { return sv == c; });
                });
                break;
            case Domain::WIDE:
                assert(false && "wide IN lists compile as OR chains");
                break;
        }
    }

    NodePtr operand_;
    Domain domain_;
    std::vector<int64_t> ints_;  // sorted
    std::vector<double> doubles_;  // none a NaN, so a plain == is enough
    std::vector<std::string> strings_;
    bool has_null_;  // the list holds a NULL
};

//  LIKE 

// A literal pattern's shape; only GENERAL needs the full matcher.
enum class LikeShape : uint8_t { PREFIX, SUFFIX, CONTAINS, GENERAL };

// The shape of a literal pattern, and its fixed text when it has one.
LikeShape ShapeOf(const std::string& p, std::string& needle) {
    auto plain = [](std::string_view s) { return s.find_first_of("%_") == std::string_view::npos; };
    const std::string_view v(p);
    if (!v.empty() && v.back() == '%' && plain(v.substr(0, v.size() - 1))) {
        needle = std::string(v.substr(0, v.size() - 1));
        return LikeShape::PREFIX;
    }
    if (!v.empty() && v.front() == '%' && plain(v.substr(1))) {
        needle = std::string(v.substr(1));
        return LikeShape::SUFFIX;
    }
    if (v.size() >= 2 && v.front() == '%' && v.back() == '%' && plain(v.substr(1, v.size() - 2))) {
        needle = std::string(v.substr(1, v.size() - 2));
        return LikeShape::CONTAINS;
    }
    return LikeShape::GENERAL;
}

// A row whose text or pattern is NULL is NULL.
class LikeNode final : public PredicateNode {
public:
    // pattern is nullptr when the pattern is the literal `text`.
    LikeNode(NodePtr str, NodePtr pattern, std::string text)
        : PredicateNode(str->MayBeNull() || (pattern && pattern->MayBeNull())), str_(std::move(str)), pattern_(std::move(pattern)), text_(std::move(text)) {
        shape_ = pattern_ ? LikeShape::GENERAL : ShapeOf(text_, needle_);
    }

    bool ChildrenConstant() const override { return str_->IsConstant() && (!pattern_ || pattern_->IsConstant()); }

    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override { Filter(in, sel, s, true); }

protected:
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override { Filter(in, sel, s, false); }

private:
    // Keeps the rows, NULL on neither side, whose match is `want`.
    void Filter(const Batch& in, Selection& sel, EvalScratch& s, bool want) const {
        TempVector hs(s);
        const Vector& v = ValuesOf(*str_, in, sel, s, hs);
        const uint8_t* str_nulls = NullsOf(*str_, v);
        if (!pattern_) {
            FilterStrings(v, str_nulls, sel, s, want, [this](StringRef x) { return Matches(View(x)); });
            return;
        }
        TempVector hp(s);
        const Vector& p = ValuesOf(*pattern_, in, sel, s, hp);
        KeepRows(sel, str_nulls, NullsOf(*pattern_, p), want, [&](uint32_t i) { return MatchLikeView(View(v.StrAt(i)), View(p.StrAt(i))); });
    }

    // Fast paths give MatchLikeView's answers only when the text has no '%', since
    // MatchLikeView lets a pattern '%' match a text '%' literally first.
    bool Matches(std::string_view x) const {
        if (shape_ == LikeShape::GENERAL || x.find('%') != std::string_view::npos) return MatchLikeView(x, text_);
        const size_t n = needle_.size();
        switch (shape_) {
            case LikeShape::PREFIX:
                return x.size() >= n && x.compare(0, n, needle_) == 0;
            case LikeShape::SUFFIX:
                return x.size() >= n && x.compare(x.size() - n, n, needle_) == 0;
            case LikeShape::CONTAINS:
                return x.find(needle_) != std::string_view::npos;
            case LikeShape::GENERAL:
                break;
        }
        return MatchLikeView(x, text_);
    }

    NodePtr str_;
    NodePtr pattern_;
    std::string text_;    // the literal pattern
    std::string needle_;  // its fixed text, for the fast paths
    LikeShape shape_{LikeShape::GENERAL};
};

// ---- IS [NOT] NULL ----

// TRUE or FALSE for every row, never NULL.
class NullTestNode final : public PredicateNode {
public:
    NullTestNode(NodePtr child, bool negated) : PredicateNode(false), child_(std::move(child)), negated_(negated) {}

    bool ChildrenConstant() const override { return child_->IsConstant(); }

    void Select(const Batch& in, Selection& sel, EvalScratch& s) const override { Keep(in, sel, s, !negated_); }

protected:
    // Never reached, since this node is never NULL; the answer would still be right.
    void FalseRows(const Batch& in, Selection& sel, EvalScratch& s) const override { Keep(in, sel, s, negated_); }

private:
    // Keeps the rows whose child is NULL (want_null) or isn't.
    void Keep(const Batch& in, Selection& sel, EvalScratch& s, bool want_null) const {
        TempVector hold(s);
        const Vector& v = ValuesOf(*child_, in, sel, s, hold);  // runs even when it can't be NULL, for errors
        const uint8_t* nulls = NullsOf(*child_, v);
        if (nulls == nullptr) {
            if (want_null) sel.Resize(0);
            return;
        }
        FilterRows(sel, [nulls, want_null](uint32_t i) { return (nulls[i] != 0) == want_null; });
    }

    NodePtr child_;
    bool negated_;  // IS NOT NULL
};

// ---- CASE ----

// True when a CASE may give NULL: no ELSE, or some result may be NULL.
bool CaseMayBeNull(const std::vector<std::pair<NodePtr, NodePtr>>& whens, const NodePtr& otherwise) {
    if (!otherwise || otherwise->MayBeNull()) return true;
    return std::any_of(whens.begin(), whens.end(), [](const auto& w) { return w.second->MayBeNull(); });
}

// WHENs run in order on rows still open; each THEN only on its rows.
// A WHEN takes its TRUE rows; FALSE and NULL rows move on.
// No ELSE gives NULL.
class CaseNode final : public Node {
public:
    CaseNode(VType type, uint8_t precision, std::vector<std::pair<NodePtr, NodePtr>> whens, NodePtr otherwise) : Node(type, precision, CaseMayBeNull(whens, otherwise)), whens_(std::move(whens)), else_(std::move(otherwise)) {}

    bool ChildrenConstant() const override {
        for (const auto& [cond, result] : whens_) {
            if (!cond->IsConstant() || !result->IsConstant()) return false;
        }
        return !else_ || else_->IsConstant();
    }

    // Results write into out on their rows; their NULL flags are gathered aside,
    // since each result sets or clears out's whole array.
    void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& s) const override {
        CheckOut(out);
        if (Type().kind == Kind::STRING) out.SetDictionary(nullptr);
        if (!MayBeNull()) {
            Branches(in, rows, out, s, nullptr);
            out.ClearNulls();
            return;
        }
        TempTable table(s);
        std::vector<uint8_t>& flags = *table;
        flags.resize(kBatchSize);
        ForRows(rows, [&](uint32_t i) { flags[i] = 1; });  // a row no branch takes stays NULL
        Branches(in, rows, out, s, flags.data());
        SetNulls(rows, flags.data(), out);
    }

private:
    // Runs the branches; with flags, copies each result's NULL flags for its rows.
    void Branches(const Batch& in, const Selection& rows, Vector& out, EvalScratch& s, uint8_t* flags) const {
        const auto keep_flags = [&](const Node& result, const Selection& on) {
            if (flags == nullptr) return;
            const uint8_t* from = NullsOf(result, out);
            ForRows(on, [&](uint32_t i) { flags[i] = from != nullptr ? from[i] : 0; });
        };
        TempSelection open(s);
        TempSelection taken(s);
        CopySelection(rows, *open);

        for (const auto& [cond, result] : whens_) {
            if ((*open).Size() == 0) return;
            CopySelection(*open, *taken);
            cond->Select(in, *taken, s);
            if ((*taken).Size() == 0) continue;
            result->Evaluate(in, *taken, out, s);
            keep_flags(*result, *taken);
            Subtract(*open, *taken, *open);
        }
        if ((*open).Size() == 0 || !else_) return;
        else_->Evaluate(in, *open, out, s);
        keep_flags(*else_, *open);
    }

    std::vector<std::pair<NodePtr, NodePtr>> whens_;
    NodePtr else_;  // nullptr when absent
};

// Typing and folding

// Runs a node with all-constant children once, on one row, keeping the value.
// A node that throws stays, so it throws only for rows that reach it.
// A strict node over a NULL constant is NULL unrun: x / NULL never divides.
NodePtr Fold(NodePtr n) {
    if (n->IsConstant()) return n;
    if (n->NullChild()) return MakeNull(n->Type(), n->Precision());
    if (!n->ChildrenConstant()) return n;
    try {
        Batch one;
        one.rows = 1;
        one.sel.SetAll(1);
        Vector out(n->Type());
        EvalScratch scratch;
        n->Evaluate(one, one.sel, out, scratch);
        if (out.IsNullAt(0)) return MakeNull(n->Type(), n->Precision());
        return ConstantFrom(n->Type(), out, 0);
    } catch (const std::exception&) {
        return n;
    }
}

// True for a decimal held in 128 bits.
bool IsWide(const VType& t) {
    return t.kind == Kind::DECIMAL && t.wide;
}

// A node's digits and scale, treating an integer as a decimal at scale 0.
struct DecimalInfo {
    int precision;
    int scale;
};

// The node's digits and scale.
DecimalInfo InfoOf(const Node& n) {
    const VType t = n.Type();
    return DecimalInfo{n.Precision(), t.kind == Kind::DECIMAL ? t.scale : 0};
}

// Digits capped at 38.
uint8_t CapDigits(int p) {
    return static_cast<uint8_t>(std::min<int>(p, kMaxDecimalDigits));
}

// The node as a double; integers and decimals convert, doubles pass through.
NodePtr ToDouble(NodePtr n) {
    switch (n->Type().kind) {
        case Kind::DOUBLE:
            return n;
        case Kind::INTEGER:
            return Fold(std::make_unique<CastNode>(CastOp::INT_TO_DOUBLE, std::move(n), kDoubleType, 0));
        case Kind::DECIMAL:
            return Fold(std::make_unique<CastNode>(CastOp::DECIMAL_TO_DOUBLE, std::move(n), kDoubleType, 0));
        default:
            assert(false && "only numbers convert to double");
            return n;
    }
}

// The node as an exact decimal at `scale` (never lower than its own) and width.
// An integer read at scale 0 in 64 bits needs no conversion.
NodePtr ToDecimal(NodePtr n, uint8_t scale, bool wide) {
    const VType t = n->Type();
    const DecimalInfo info = InfoOf(*n);
    const bool from_wide = IsWide(t);

    assert(info.scale <= scale && (!from_wide || wide));
    if (info.scale == scale && from_wide == wide) return n;
    const int bound = info.precision - info.scale + scale;
    const uint8_t p = DecimalDigits(bound, scale, wide);

    return Fold(std::make_unique<CastNode>(CastOp::TO_DECIMAL, std::move(n), MakeType(Kind::DECIMAL, TypeId::DECIMAL, scale, wide), p, bound > kMaxDecimalDigits));
}

// The node at `scale` for a sum: unchanged when already there, else narrow while
// the rescaled digits fit 18, else wide.
NodePtr RescaleForSum(NodePtr n, uint8_t scale) {
    const DecimalInfo info = InfoOf(*n);
    if (info.scale == scale) return n;
    const bool narrow = !IsWide(n->Type()) && info.precision - info.scale + scale <= 18;
    return ToDecimal(std::move(n), scale, !narrow);
}

// + - * /: a double side makes doubles, then exact decimals, then integers.
// A NULL takes the other side's type, and the node folds to NULL.
NodePtr MakeArithmetic(BinaryOp::Op op, NodePtr l, NodePtr r) {
    TypeNullLike(l, *r);
    TypeNullLike(r, *l);
    if (IsUntypedNull(*l)) return l;  // NULL with NULL: still untyped
    const VType lt = l->Type();
    const VType rt = r->Type();
    const TypeId common = CommonType(lt.result, rt.result);
    if (common == TypeId::INVALID) throw DatabaseException(sqlstate::kUndefinedFunction, "Type mismatch in arithmetic");
    if (common == TypeId::VARCHAR || common == TypeId::DATE) {
        throw DatabaseException(sqlstate::kUndefinedFunction, "Arithmetic not supported for this type");
    }
    const bool both_int = lt.kind == Kind::INTEGER && rt.kind == Kind::INTEGER;
    const VType int_type = MakeType(Kind::INTEGER, common);

    if (op == BinaryOp::Op::DIV) {
        if (both_int) {
            return Fold(std::make_unique<ArithmeticNode>(op, Domain::I64, std::move(l), std::move(r), int_type, IntegerPrecision(common)));
        }
        return Fold(std::make_unique<ArithmeticNode>(op, Domain::F64, ToDouble(std::move(l)), ToDouble(std::move(r)), kDoubleType, 0));
    }
    if (lt.kind == Kind::DOUBLE || rt.kind == Kind::DOUBLE) {
        return Fold(std::make_unique<ArithmeticNode>(op, Domain::F64, ToDouble(std::move(l)), ToDouble(std::move(r)), kDoubleType, 0));
    }
    if (both_int) {
        return Fold(std::make_unique<ArithmeticNode>(op, Domain::I64, std::move(l), std::move(r), int_type, IntegerPrecision(common)));
    }

    // Exact decimals: products add scales, sums and differences use the larger one.
    // Each side keeps its width; values are checked only when the bound passes 38.
    const DecimalInfo a = InfoOf(*l);
    const DecimalInfo b = InfoOf(*r);
    if (op == BinaryOp::Op::MUL) {
        const int scale = a.scale + b.scale;
        if (scale > kMaxDecimalDigits) {
            // Too many decimals to hold exactly: computed in doubles.
            return Fold(std::make_unique<ArithmeticNode>(op, Domain::F64, ToDouble(std::move(l)), ToDouble(std::move(r)), kDoubleType, 0));
        }
        const int bound = a.precision + b.precision;
        const uint8_t p = CapDigits(bound);
        const bool wide = p > 18;
        return Fold(std::make_unique<ArithmeticNode>(op, wide ? Domain::WIDE : Domain::I64, std::move(l), std::move(r), MakeType(Kind::DECIMAL, TypeId::DECIMAL, static_cast<uint8_t>(scale), wide), p, bound > kMaxDecimalDigits));
    }
    const int scale = std::max(a.scale, b.scale);
    const int bound = std::max(a.precision - a.scale, b.precision - b.scale) + scale + 1;
    const uint8_t p = CapDigits(bound);
    const bool wide = p > 18;
    NodePtr lw = RescaleForSum(std::move(l), static_cast<uint8_t>(scale));
    NodePtr rw = RescaleForSum(std::move(r), static_cast<uint8_t>(scale));
    return Fold(std::make_unique<ArithmeticNode>(op, wide ? Domain::WIDE : Domain::I64, std::move(lw), std::move(rw), MakeType(Kind::DECIMAL, TypeId::DECIMAL, static_cast<uint8_t>(scale), wide), p, bound > kMaxDecimalDigits));
}

// A string constant read as a DATE by Value::FromString, whose exceptions pass through.
NodePtr ParseDate(const Node& n) {
    const Value v = Value::FromString(TypeId::DATE, std::string(View(AsConstant(n).Str())));
    return MakeDate(v.date_);
}

// A string constant facing a DATE becomes a DATE, as Value::FromString reads it.
// A NULL one becomes a NULL DATE.
NodePtr DateFromString(NodePtr n, const VType& other) {
    if (n->Type().kind != Kind::STRING || other.kind != Kind::DATE) return n;
    if (!n->IsConstant()) throw DatabaseException(sqlstate::kUndefinedFunction, "a DATE can only be compared with a constant string");
    if (IsNullConstant(*n)) return MakeNull(other, 0);
    return ParseDate(*n);
}

// Two sides moved into one comparison domain.
struct Prepared {
    Domain domain{Domain::I64};
    NodePtr l;
    NodePtr r;
    uint8_t shift_l{0};
    uint8_t shift_r{0};
};

// Types a comparison: exact for decimals and integers, doubles when a double is there.
// A NULL takes the other side's type.
Prepared PrepareCompare(NodePtr l, NodePtr r) {
    TypeNullLike(l, *r);
    TypeNullLike(r, *l);
    l = DateFromString(std::move(l), r->Type());
    r = DateFromString(std::move(r), l->Type());
    const VType lt = l->Type();
    const VType rt = r->Type();
    if (CommonType(lt.result, rt.result) == TypeId::INVALID) throw DatabaseException(sqlstate::kUndefinedFunction, "Type mismatch in comparison");

    Prepared p;
    if (lt.kind == Kind::STRING) {
        p.domain = Domain::STR;
    } else if (lt.kind == Kind::DATE) {
        p.domain = Domain::I64;
    } else if (lt.kind == Kind::DOUBLE || rt.kind == Kind::DOUBLE) {
        p.domain = Domain::F64;
        l = ToDouble(std::move(l));
        r = ToDouble(std::move(r));
    } else if (lt.kind == Kind::INTEGER && rt.kind == Kind::INTEGER) {
        p.domain = Domain::I64;
    } else {
        const DecimalInfo a = InfoOf(*l);
        const DecimalInfo b = InfoOf(*r);
        const int scale = std::max(a.scale, b.scale);
        const bool narrow = !IsWide(lt) && !IsWide(rt) && a.precision - a.scale + scale <= 18 && b.precision - b.scale + scale <= 18;
        if (narrow) {
            p.domain = Domain::I64;
            l = ToDecimal(std::move(l), static_cast<uint8_t>(scale), false);
            r = ToDecimal(std::move(r), static_cast<uint8_t>(scale), false);
        } else {
            // Rescaling could pass 38 digits, so the kernel shifts while comparing.
            p.domain = Domain::WIDE;
            l = ToDecimal(std::move(l), static_cast<uint8_t>(a.scale), true);
            r = ToDecimal(std::move(r), static_cast<uint8_t>(b.scale), true);
            p.shift_l = static_cast<uint8_t>(scale - a.scale);
            p.shift_r = static_cast<uint8_t>(scale - b.scale);
        }
    }
    p.l = std::move(l);
    p.r = std::move(r);
    return p;
}

// One `column = literal` leaf of an IN list.
struct InLeaf {
    const ColumnRef* column;
    const Literal* literal;
};

// True for an OR tree whose leaves are all `column = literal`, one column.
bool CollectInLeaves(const Expression& e, std::vector<InLeaf>& leaves) {
    if (e.type != ExprType::BINARY_OP) return false;
    const auto& b = static_cast<const BinaryOp&>(e);
    if (b.op == BinaryOp::Op::OR) return CollectInLeaves(*b.left, leaves) && CollectInLeaves(*b.right, leaves);
    if (b.op != BinaryOp::Op::EQ) return false;

    const Expression* col = b.left.get();
    const Expression* lit = b.right.get();
    if (col->type == ExprType::LITERAL) std::swap(col, lit);
    if (col->type != ExprType::COLUMN_REF || lit->type != ExprType::LITERAL) return false;

    const auto* c = static_cast<const ColumnRef*>(col);
    if (!c->bound_index) return false;
    if (!leaves.empty() && *leaves.front().column->bound_index != *c->bound_index) return false;
    leaves.push_back(InLeaf{c, static_cast<const Literal*>(lit)});
    return true;
}

// Builds compiled nodes from bound expressions.
class Compiler {
public:
    explicit Compiler(const InputLayout& in) : in_(in) {}

    // Compiles one expression and everything under it.
    NodePtr Build(const Expression& e) {
        switch (e.type) {
            case ExprType::COLUMN_REF:
                return Column(static_cast<const ColumnRef&>(e));
            case ExprType::LITERAL:
                return Constant(static_cast<const Literal&>(e));
            case ExprType::BINARY_OP:
                return Binary(static_cast<const BinaryOp&>(e));
            case ExprType::UNARY_OP:
                return Unary(static_cast<const UnaryOp&>(e));
            case ExprType::CASE:
                return Case(static_cast<const CaseExpression&>(e));
            case ExprType::IS_NULL: {
                const auto& test = static_cast<const NullTest&>(e);
                return Fold(std::make_unique<NullTestNode>(Build(*test.operand), test.negated));
            }
            case ExprType::SUBQUERY:
                // The planner turns every subquery into a join first.
                throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't run a subquery in an expression");
            case ExprType::WINDOW:
                // Nor a window call: the planner reads its value from a column instead.
                throw DatabaseException(sqlstate::kInternalError, "a window call reached the executor");
            case ExprType::AGGREGATE:
            case ExprType::STAR:
                break;
        }
        throw DatabaseException(sqlstate::kGroupingError, "Cannot evaluate AGGREGATE or STAR expression in this context");
    }

private:
    // A bound column found in the layout; throws when it isn't there.
    // It may be NULL when the layout marks its slot nullable.
    NodePtr Column(const ColumnRef& c) {
        if (!c.bound_index) throw DatabaseException(sqlstate::kUndefinedColumn, "column '" + c.column_name + "' is not bound");
        const uint32_t index = *c.bound_index;
        const int slot = index < in_.slot_of_column.size() ? in_.slot_of_column[index] : -1;
        if (slot < 0 || static_cast<size_t>(slot) >= in_.slot_types.size()) {
            throw DatabaseException(sqlstate::kInternalError, "column '" + c.column_name + "' is not in the batch");
        }

        const VType t = in_.slot_types[static_cast<size_t>(slot)];
        uint8_t p = 0;
        if (t.kind == Kind::DECIMAL) {
            const size_t s = static_cast<size_t>(slot);
            const int given = s < in_.slot_precision.size() ? in_.slot_precision[s] : 0;
            assert((given == 0 || (given >= t.scale && given <= kMaxDecimalDigits && (t.wide || given <= 18))) && "slot precision doesn't fit the slot's type");
            p = given == 0 ? (t.wide ? 38 : 18) : DecimalDigits(t.wide ? given : std::min(given, 18), t.scale, t.wide);
        } else if (t.kind == Kind::INTEGER) {
            p = IntegerPrecision(t.result);
        }
        const auto s = static_cast<size_t>(slot);
        const bool nullable = s < in_.slot_nullable.size() && in_.slot_nullable[s] != 0;
        return std::make_unique<ColumnNode>(static_cast<uint32_t>(slot), t, p, nullable);
    }

    // A decimal literal is exact from its written text while its value still matches it,
    // else exact from a round-trip text of at most 15 digits, else a double.
    // A NULL literal is an untyped NULL.
    static NodePtr Constant(const Literal& lit) {
        const Value& v = lit.value;
        switch (v.type_) {
            case TypeId::INTEGER:
                return MakeInteger(v.integer_, TypeId::INTEGER);
            case TypeId::BIGINT:
                return MakeInteger(v.bigint_, TypeId::BIGINT);
            case TypeId::DECIMAL: {
                const std::optional<DecimalLiteral> d =
                    WrittenTextMatches(lit) ? DecimalFromText(*lit.text) : DecimalFromDouble(v.decimal_, kExactDoubleDigits);
                return d ? MakeDecimal(d->value, d->scale) : MakeDouble(v.decimal_);
            }
            case TypeId::VARCHAR:
                return MakeString(v.varchar_);
            case TypeId::DATE:
                return MakeDate(v.date_);
            case TypeId::INVALID:
                break;
        }
        return MakeUntypedNull();
    }

    // True when the literal's text is set and the binder left its value alone.
    static bool WrittenTextMatches(const Literal& lit) {
        if (!lit.text || lit.value.type_ != TypeId::DECIMAL) return false;
        const char* begin = lit.text->c_str();
        char* end = nullptr;
        const double parsed = std::strtod(begin, &end);
        return end == begin + lit.text->size() && parsed == lit.value.decimal_;
    }

    // AND, OR (maybe an IN list), LIKE, arithmetic and comparisons.
    NodePtr Binary(const BinaryOp& b) {
        switch (b.op) {
            case BinaryOp::Op::AND:
                return Fold(std::make_unique<AndNode>(Build(*b.left), Build(*b.right)));
            case BinaryOp::Op::OR: {
                std::vector<InLeaf> leaves;
                if (CollectInLeaves(b, leaves)) {
                    if (NodePtr in = InList(leaves)) return in;
                }
                return Fold(std::make_unique<OrNode>(Build(*b.left), Build(*b.right)));
            }
            case BinaryOp::Op::LIKE:
                return Like(Build(*b.left), Build(*b.right));
            case BinaryOp::Op::ADD:
            case BinaryOp::Op::SUB:
            case BinaryOp::Op::MUL:
            case BinaryOp::Op::DIV:
                return MakeArithmetic(b.op, Build(*b.left), Build(*b.right));
            default: {  // = <> < > <= >=
                Prepared p = PrepareCompare(Build(*b.left), Build(*b.right));
                return Fold(std::make_unique<CompareNode>(b.op, p.domain, std::move(p.l), std::move(p.r), p.shift_l, p.shift_r));
            }
        }
    }

    // One probe for an IN list; nullptr when the plain OR chain should run instead.
    // A NULL in the list matches nothing, but makes a row with no match NULL.
    NodePtr InList(const std::vector<InLeaf>& leaves) {
        NodePtr operand;
        Domain domain = Domain::I64;
        std::vector<int64_t> ints;
        std::vector<double> doubles;
        std::vector<std::string> strings;
        bool has_null = false;

        for (const InLeaf& leaf : leaves) {
            if (leaf.literal->value.IsNull()) {
                has_null = true;
                continue;
            }
            NodePtr col = Column(*leaf.column);
            const Node* raw = col.get();
            Prepared p = PrepareCompare(std::move(col), Constant(*leaf.literal));  // PrepareCompare's type errors
            if (p.domain == Domain::WIDE || !p.r->IsConstant()) return nullptr;
            if (p.l.get() != raw) {
                // An exact literal with more decimals than the column can never match.
                // A double rounds the column too (10^38 - 1 equals 1e38), so the chain decides.
                if (p.domain == Domain::I64) continue;
                return nullptr;
            }
            const ConstantNode& c = AsConstant(*p.r);
            switch (p.domain) {
                case Domain::I64:
                    ints.push_back(c.I64());
                    break;
                case Domain::F64:
                    if (std::isnan(c.F64())) return nullptr;  // the list's == never finds one
                    doubles.push_back(c.F64());
                    break;
                default:
                    strings.emplace_back(View(c.Str()));
                    break;
            }
            if (!operand) {
                operand = std::move(p.l);
                domain = p.domain;
            }
        }
        if (!operand) {
            // Nothing can match: NULL beside a NULL in the list,
            // else FALSE, or NULL on a NULL row (the OR chain).
            if (has_null) return MakeNull(kBoolType, 1);
            if (Column(*leaves.front().column)->MayBeNull()) return nullptr;
            return MakeInteger(0, TypeId::INTEGER);
        }
        return std::make_unique<InNode>(std::move(operand), domain, std::move(ints), std::move(doubles), std::move(strings), has_null);
    }

    // LIKE on strings only; a literal pattern is classified once.
    // A NULL side makes it NULL.
    static NodePtr Like(NodePtr str, NodePtr pattern) {
        if (str->Type().kind != Kind::STRING || pattern->Type().kind != Kind::STRING) {
            throw DatabaseException(sqlstate::kUndefinedFunction, "LIKE needs text on both sides");
        }
        if (IsNullConstant(*str) || IsNullConstant(*pattern)) return MakeNull(kBoolType, 1);
        if (pattern->IsConstant()) {
            std::string text(View(AsConstant(*pattern).Str()));
            return Fold(std::make_unique<LikeNode>(std::move(str), nullptr, std::move(text)));
        }
        return Fold(std::make_unique<LikeNode>(std::move(str), std::move(pattern), std::string()));
    }

    // NOT any value; NEGATE numbers only, or an untyped NULL, which stays as it is.
    NodePtr Unary(const UnaryOp& u) {
        NodePtr child = Build(*u.operand);
        if (u.op == UnaryOp::Op::NOT) return Fold(std::make_unique<NotNode>(std::move(child)));
        if (IsUntypedNull(*child)) return child;
        const Kind k = child->Type().kind;
        if (k == Kind::DATE || k == Kind::STRING) throw DatabaseException(sqlstate::kUndefinedFunction, "NEGATE not supported for this type");
        return Fold(std::make_unique<NegateNode>(std::move(child)));
    }

    // The CASE's type is the common type of its results, as the planner types it.
    // An untyped NULL result takes that type; with only NULL results it's text.
    NodePtr Case(const CaseExpression& c) {
        std::vector<std::pair<NodePtr, NodePtr>> whens;
        for (const auto& [cond, result] : c.when_clauses) whens.emplace_back(Build(*cond), Build(*result));
        NodePtr otherwise = c.else_clause ? Build(*c.else_clause) : nullptr;
        if (whens.empty()) {
            if (otherwise) return otherwise;
            throw DatabaseException(sqlstate::kInternalError, "CASE needs a WHEN");
        }

        std::vector<NodePtr*> results;
        std::vector<NodePtr*> nulls;  // untyped NULL results
        for (auto& w : whens) (IsUntypedNull(*w.second) ? nulls : results).push_back(&w.second);
        if (otherwise) (IsUntypedNull(*otherwise) ? nulls : results).push_back(&otherwise);
        if (results.empty()) {
            const VType text = (*nulls.front())->Type();
            return Fold(std::make_unique<CaseNode>(text, 0, std::move(whens), std::move(otherwise)));
        }

        // Next to DATE results, a constant string reads as a DATE, as comparisons do.
        const VType date = MakeType(Kind::DATE, TypeId::DATE);
        const bool any_date = std::any_of(results.begin(), results.end(), [](NodePtr* r) { return (*r)->Type().kind == Kind::DATE; });
        for (NodePtr* r : results) {
            if (!any_date || (*r)->Type().kind != Kind::STRING) continue;
            if (!(*r)->IsConstant()) throw DatabaseException(sqlstate::kDatatypeMismatch, "CASE results have types that don't mix");
            *r = IsNullConstant(**r) ? MakeNull(date, 0) : ParseDate(**r);
        }

        bool strings = true, dates = true, numbers = true, doubles = false, decimals = false;
        TypeId int_result = (*results.front())->Type().result;
        int int_digits = 0, scale = 0;
        for (NodePtr* r : results) {
            const VType t = (*r)->Type();
            strings = strings && t.kind == Kind::STRING;
            dates = dates && t.kind == Kind::DATE;
            numbers = numbers && (t.kind == Kind::INTEGER || t.kind == Kind::DECIMAL || t.kind == Kind::DOUBLE);
            doubles = doubles || t.kind == Kind::DOUBLE;
            decimals = decimals || t.kind == Kind::DECIMAL;
            
            if (t.kind == Kind::INTEGER) int_result = CommonType(int_result, t.result);
            if (t.kind == Kind::INTEGER || t.kind == Kind::DECIMAL) {
                const DecimalInfo info = InfoOf(**r);
                int_digits = std::max(int_digits, info.precision - info.scale);
                scale = std::max(scale, info.scale);
            }
        }

        VType type;
        uint8_t precision = 0;
        if (strings || dates) {
            type = (*results.front())->Type();
        } else if (!numbers) {
            throw DatabaseException(sqlstate::kDatatypeMismatch, "CASE results have types that don't mix");
        } else if (doubles) {
            type = kDoubleType;
            for (NodePtr* r : results) *r = ToDouble(std::move(*r));
        } else if (decimals) {
            precision = CapDigits(int_digits + scale);
            const bool wide = precision > 18;
            type = MakeType(Kind::DECIMAL, TypeId::DECIMAL, static_cast<uint8_t>(scale), wide);
            for (NodePtr* r : results) *r = ToDecimal(std::move(*r), static_cast<uint8_t>(scale), wide);
        } else {
            type = MakeType(Kind::INTEGER, int_result);
            precision = IntegerPrecision(int_result);
        }
        for (NodePtr* r : nulls) *r = MakeNull(type, precision);
        return Fold(std::make_unique<CaseNode>(type, precision, std::move(whens), std::move(otherwise)));
    }

    const InputLayout& in_;
};

// Adds every bound column the expression reads.
void Collect(const Expression& e, std::vector<uint32_t>& out) {
    switch (e.type) {
        case ExprType::COLUMN_REF: {
            const auto& c = static_cast<const ColumnRef&>(e);
            if (c.bound_index) out.push_back(*c.bound_index);
            break;
        }
        case ExprType::BINARY_OP: {
            const auto& b = static_cast<const BinaryOp&>(e);
            Collect(*b.left, out);
            Collect(*b.right, out);
            break;
        }
        case ExprType::UNARY_OP:
            Collect(*static_cast<const UnaryOp&>(e).operand, out);
            break;
        case ExprType::IS_NULL:
            Collect(*static_cast<const NullTest&>(e).operand, out);
            break;
        case ExprType::AGGREGATE: {
            const auto& a = static_cast<const Aggregate&>(e);
            if (a.arg) Collect(*a.arg, out);
            break;
        }
        case ExprType::CASE: {
            const auto& c = static_cast<const CaseExpression&>(e);
            for (const auto& [cond, result] : c.when_clauses) {
                Collect(*cond, out);
                Collect(*result, out);
            }
            if (c.else_clause) Collect(*c.else_clause, out);
            break;
        }
        case ExprType::SUBQUERY: {
            const auto& sub = static_cast<const SubqueryExpr&>(e);
            if (sub.lhs) Collect(*sub.lhs, out);
            break;
        }
        case ExprType::WINDOW:
            throw DatabaseException(sqlstate::kInternalError, "a window call reached the executor");
        case ExprType::LITERAL:
        case ExprType::STAR:
            break;
    }
}

}  // namespace

// Typing, folding and node building all happen here, once per expression.
std::unique_ptr<CompiledExpr> CompiledExpr::Compile(const Expression& expr, const InputLayout& in) {
    return Compiler(in).Build(expr);
}

// A left-deep chain of AND nodes:
// each part runs only on rows the ones before passed.
std::unique_ptr<CompiledExpr> CompiledExpr::CompileAnd(const std::vector<const Expression*>& parts, const InputLayout& in) {
    if (parts.empty()) return nullptr;
    Compiler compiler(in);
    NodePtr tree = compiler.Build(*parts[0]);
    for (size_t i = 1; i < parts.size(); ++i) tree = Fold(std::make_unique<AndNode>(std::move(tree), compiler.Build(*parts[i])));
    return tree;
}

// The form follows CASE's rules; each read is converted only when its form differs.
CommonColumn CompileCommonColumn(uint32_t column, const std::vector<const InputLayout*>& layouts, TypeId result) {
    ColumnRef ref;
    ref.column_name = "column " + std::to_string(column);
    ref.bound_index = column;
    std::vector<NodePtr> reads;
    for (const InputLayout* in : layouts) reads.push_back(Compiler(*in).Build(ref));
    const auto null_only = [result](const Node& n) { return result != TypeId::VARCHAR && n.Type().kind == Kind::STRING; };

    CommonColumn out;
    switch (result) {
        case TypeId::VARCHAR:
            out.type = MakeType(Kind::STRING, TypeId::VARCHAR);
            break;
        case TypeId::DATE:
            out.type = MakeType(Kind::DATE, TypeId::DATE);
            break;
        case TypeId::INTEGER:
        case TypeId::BIGINT:
            out.type = MakeType(Kind::INTEGER, result);
            out.precision = IntegerPrecision(result);
            break;
        case TypeId::DECIMAL: {
            bool doubles = false;
            int int_digits = 1;
            int scale = 0;
            for (const NodePtr& n : reads) {
                if (null_only(*n)) continue;
                doubles = doubles || n->Type().kind == Kind::DOUBLE;
                if (n->Type().kind == Kind::DOUBLE) continue;
                const DecimalInfo info = InfoOf(*n);
                int_digits = std::max(int_digits, info.precision - info.scale);
                scale = std::max(scale, info.scale);
            }
            if (doubles) {
                out.type = kDoubleType;
                break;
            }
            out.precision = CapDigits(int_digits + scale);
            out.type = MakeType(Kind::DECIMAL, TypeId::DECIMAL, static_cast<uint8_t>(scale), out.precision > 18);
            break;
        }
        case TypeId::INVALID:
            throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't give a column no type");
    }

    for (size_t i = 0; i < reads.size(); ++i) {
        NodePtr& n = reads[i];
        if (null_only(*n)) {
            n = MakeNull(out.type, out.precision);
        } else if (n->Type() != out.type) {
            switch (out.type.kind) {
                case Kind::DOUBLE:
                    n = ToDouble(std::move(n));
                    break;
                case Kind::DECIMAL:
                    n = ToDecimal(std::move(n), out.type.scale, out.type.wide);
                    // An integer at scale 0 comes back as it was, but what I hand up must be a decimal.
                    if (n->Type() != out.type) n = std::make_unique<CastNode>(CastOp::TO_DECIMAL, std::move(n), out.type, out.precision);
                    break;
                case Kind::INTEGER: {
                    // INTEGER and BIGINT share their storage: the slot is read as the wider one.
                    const auto slot = static_cast<uint32_t>(layouts[i]->slot_of_column[column]);
                    n = std::make_unique<ColumnNode>(slot, out.type, out.precision, n->MayBeNull());
                    break;
                }
                default:
                    throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't convert a column to its shared type");
            }
        }
        out.reads.push_back(std::move(n));
    }
    return out;
}

// A bare column's batch vector as is, else expr evaluated into out.
const Vector& ValuesFor(const CompiledExpr& expr, const Batch& in, Vector& out, EvalScratch& scratch) {
    if (const Vector* v = expr.Direct(in)) {
        assert(v->Type().kind == expr.Type().kind && v->Type().scale == expr.Type().scale && v->Type().wide == expr.Type().wide &&
               "a column's batch vector holds another type");
        return *v;
    }
    expr.Evaluate(in, in.sel, out, scratch);
    return out;
}

// Collects, then sorts and drops repeats across everything in out.
void CollectColumns(const Expression& expr, std::vector<uint32_t>& out) {
    Collect(expr, out);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

// An AND missing a side stays whole.
void SplitAnd(const Expression& expr, std::vector<const Expression*>& out) {
    if (expr.type == ExprType::BINARY_OP) {
        const auto& b = static_cast<const BinaryOp&>(expr);
        if (b.op == BinaryOp::Op::AND && b.left && b.right) {
            SplitAnd(*b.left, out);
            SplitAnd(*b.right, out);
            return;
        }
    }
    out.push_back(&expr);
}

}  // namespace shilmandb::parallel
