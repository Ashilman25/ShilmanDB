#include "executor/parallel/column_buffer.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iterator>
#include <utility>

namespace shilmandb::parallel {

namespace {

// Calls fn(row) for every active row.
template <typename Fn>
void ForActive(const Selection& sel, Fn fn) {
    for (uint32_t k = 0; k < sel.Size(); ++k) fn(static_cast<uint32_t>(sel[k]));
}

// out[i] = from[rows[i]] for the first n rows; from holds `size` values.
template <typename T>
void GatherArray(const T* from, size_t size, const uint32_t* rows, uint32_t n, T* out) {
    for (uint32_t i = 0; i < n; ++i) {
        assert(rows[i] < size && "gathered row past the end");
        out[i] = from[rows[i]];
    }
    (void)size;
}

// Moves from's items after to's, or takes from whole when to is empty.
template <typename T>
void MoveAfter(std::vector<T>& to, std::vector<T>& from) {
    if (to.empty()) {
        to = std::move(from);
    } else {
        to.insert(to.end(), std::make_move_iterator(from.begin()), std::make_move_iterator(from.end()));
    }
    from.clear();
}

// Appends from's items after to's, then frees from's memory.
template <typename T>
void AppendAndFree(std::vector<T>& to, std::vector<T>& from) {
    to.insert(to.end(), from.begin(), from.end());
    std::vector<T>().swap(from);
}

// A NULL string's placeholder: empty, pointing at real (empty) bytes.
constexpr char kNoBytes[] = "";
constexpr StringRef kNullString{kNoBytes, 0};

// Rows a buffer holds; only one value array is in use at a time.
size_t RowsIn(const ColumnBuffer& b) {
    return b.i64.size() + b.i128.size() + b.f64.size() + b.str.size();
}

// Adds the active rows' flags after the `before` rows nulls covers.
// With no flags given, adds zeros; nulls is made only on the first NULL taken.
void AppendNulls(const uint8_t* flags, const Selection& sel, std::vector<uint8_t>& nulls, size_t before) {
    assert((nulls.empty() || nulls.size() == before) && "NULL flags out of line with the rows");
    if (flags == nullptr) {
        nulls.resize(before + sel.Size(), 0);
        return;
    }
    
    uint32_t k = 0;
    if (nulls.empty()) {
        while (k < sel.Size() && flags[sel[k]] == 0) ++k;
        if (k == sel.Size()) return;
        nulls.assign(before + k, 0);
    }
    for (; k < sel.Size(); ++k) nulls.push_back(flags[sel[k]]);
}

// Moves from's flags after to's; a side with none counts as all zeros.
void MoveNullsAfter(std::vector<uint8_t>& to, size_t to_rows, std::vector<uint8_t>& from, size_t from_rows) {
    assert((to.empty() || to.size() == to_rows) && (from.empty() || from.size() == from_rows));
    if (from.empty()) {
        to.resize(to_rows + from_rows, 0);
        return;
    }
    to.resize(to_rows, 0);
    MoveAfter(to, from);
}

// Appends from's flags, or n zeros when it has none, then frees from's.
void AppendNullsAndFree(std::vector<uint8_t>& to, std::vector<uint8_t>& from, size_t n) {
    assert((from.empty() || from.size() == n) && "NULL flags out of line with the rows");
    if (from.empty()) {
        to.resize(to.size() + n, 0);
    } else {
        AppendAndFree(to, from);
    }
}

// Appends from's rows[0..n) to `to`, each string as place(string) gives it.
// One switch per call, then a plain loop over the rows.
template <typename Place>
void AddRows(const ColumnBuffer& from, ValueArray a, const uint32_t* rows, size_t n, ColumnBuffer& to, Place place) {
    const auto copy = [&](auto member) {
        const auto& in = from.*member;
        auto& out = to.*member;
        for (size_t i = 0; i < n; ++i) out.push_back(in[rows[i]]);
    };

    switch (a) {
        case ValueArray::I64: copy(&ColumnBuffer::i64); break;
        case ValueArray::I128: copy(&ColumnBuffer::i128); break;
        case ValueArray::F64: copy(&ColumnBuffer::f64); break;
        case ValueArray::STR:
            for (size_t i = 0; i < n; ++i) to.str.push_back(place(from.str[rows[i]]));
            break;
    }
    if (!from.nulls.empty() || !to.nulls.empty()) {
        const size_t before = RowsIn(to) - n;
        assert((from.nulls.empty() || from.nulls.size() == RowsIn(from)) && "NULL flags out of line with the rows copied from");
        assert((to.nulls.empty() || to.nulls.size() == before) && "NULL flags out of line with the rows copied to");
        to.nulls.resize(before + n, 0);
        if (!from.nulls.empty()) {
            for (size_t i = 0; i < n; ++i) to.nulls[before + i] = from.nulls[rows[i]];
        }
    }
}

}  // namespace

// Clears every array; a buffer uses only one, but this needn't know which.
void ClearBuffer(ColumnBuffer& b) {
    b.i64.clear();
    b.i128.clear();
    b.f64.clear();
    b.str.clear();
    b.nulls.clear();
}

// Strings go through StrAt, so plain and dictionary vectors both work.
// The flags are read only when the vector's array is in use.
void Append(const Vector& v, const Selection& sel, ColumnBuffer& buf, StringArena& arena) {
    const uint8_t* nulls = v.Nulls();
    switch (ArrayOf(v.Type())) {
        case ValueArray::STR:
            if (nulls == nullptr) {
                ForActive(sel, [&](uint32_t i) { buf.str.push_back(arena.Copy(View(v.StrAt(i)))); });
            } else {
                ForActive(sel, [&](uint32_t i) {
                    buf.str.push_back(nulls[i] != 0 ? kNullString : arena.Copy(View(v.StrAt(i))));
                });
            }
            break;
        case ValueArray::F64: {
            const double* a = v.F64();
            ForActive(sel, [&](uint32_t i) { buf.f64.push_back(a[i]); });
            break;
        }
        case ValueArray::I128: {
            const __int128* a = v.I128();
            ForActive(sel, [&](uint32_t i) { buf.i128.push_back(a[i]); });
            break;
        }
        case ValueArray::I64: {
            const int64_t* a = v.I64();
            ForActive(sel, [&](uint32_t i) { buf.i64.push_back(a[i]); });
            break;
        }
    }
    if (nulls != nullptr || !buf.nulls.empty()) AppendNulls(nulls, sel, buf.nulls, RowsIn(buf) - sel.Size());
}

// The vector ends up plain, so a dictionary left from an earlier batch is dropped.
void Gather(const ColumnBuffer& buf, const uint32_t* rows, uint32_t n, Vector& out) {
    assert(n <= kBatchSize && "gathered more rows than a vector holds");
    switch (ArrayOf(out.Type())) {
        case ValueArray::STR:
            out.SetDictionary(nullptr);
            GatherArray(buf.str.data(), buf.str.size(), rows, n, out.Str());
            break;
        case ValueArray::F64: GatherArray(buf.f64.data(), buf.f64.size(), rows, n, out.F64()); break;
        case ValueArray::I128: GatherArray(buf.i128.data(), buf.i128.size(), rows, n, out.I128()); break;
        case ValueArray::I64: GatherArray(buf.i64.data(), buf.i64.size(), rows, n, out.I64()); break;
    }
    if (buf.nulls.empty()) {
        out.ClearNulls();
    } else {
        GatherArray(buf.nulls.data(), buf.nulls.size(), rows, n, out.MutableNulls());
    }
}

// Flags come up all zero when they're first used, so rows from buffers without any stay unflagged.
void GatherMore(const ColumnBuffer& buf, const uint32_t* rows, uint32_t n, Vector& out, uint32_t at) {
    assert(at + n <= kBatchSize && "gathered more rows than a vector holds");
    if (at == 0) out.ClearNulls();
    switch (ArrayOf(out.Type())) {
        case ValueArray::STR:
            out.SetDictionary(nullptr);
            GatherArray(buf.str.data(), buf.str.size(), rows, n, out.Str() + at);
            break;
        case ValueArray::F64: GatherArray(buf.f64.data(), buf.f64.size(), rows, n, out.F64() + at); break;
        case ValueArray::I128: GatherArray(buf.i128.data(), buf.i128.size(), rows, n, out.I128() + at); break;
        case ValueArray::I64: GatherArray(buf.i64.data(), buf.i64.size(), rows, n, out.I64() + at); break;
    }
    if (!buf.nulls.empty()) GatherArray(buf.nulls.data(), buf.nulls.size(), rows, n, out.MutableNulls() + at);
}

// Reads strings through StrAt, so a dictionary vector gives plain strings.
void Gather(const Vector& from, const uint32_t* rows, uint32_t n, Vector& out) {
    assert(n <= kBatchSize && "gathered more rows than a vector holds");
    assert(from.Type() == out.Type() && "gathering into a vector of another type");
    const uint8_t* nulls = from.Nulls();
    switch (ArrayOf(from.Type())) {
        case ValueArray::STR: {
            out.SetDictionary(nullptr);
            StringRef* o = out.Str();
            if (nulls == nullptr) {
                for (uint32_t i = 0; i < n; ++i) o[i] = from.StrAt(rows[i]);
            } else {
                for (uint32_t i = 0; i < n; ++i) o[i] = nulls[rows[i]] != 0 ? kNullString : from.StrAt(rows[i]);
            }
            break;
        }
        case ValueArray::F64: GatherArray(from.F64(), kBatchSize, rows, n, out.F64()); break;
        case ValueArray::I128: GatherArray(from.I128(), kBatchSize, rows, n, out.I128()); break;
        case ValueArray::I64: GatherArray(from.I64(), kBatchSize, rows, n, out.I64()); break;
    }
    if (nulls == nullptr) {
        out.ClearNulls();
    } else {
        GatherArray(nulls, kBatchSize, rows, n, out.MutableNulls());
    }
}

// One switch per call, then a plain fill.
void FillNulls(Vector& out, uint32_t n) {
    assert(n <= kBatchSize && "filled more rows than a vector holds");
    switch (ArrayOf(out.Type())) {
        case ValueArray::STR:
            out.SetDictionary(nullptr);
            std::fill_n(out.Str(), n, kNullString);
            break;
        case ValueArray::F64: std::fill_n(out.F64(), n, 0.0); break;
        case ValueArray::I128: std::fill_n(out.I128(), n, __int128{0}); break;
        case ValueArray::I64: std::fill_n(out.I64(), n, int64_t{0}); break;
    }
    std::fill_n(out.MutableNulls(), n, uint8_t{1});
}

// Only one array is in use; moving all four is just as simple.
void Extend(ColumnBuffer& to, ColumnBuffer&& from) {
    if (!to.nulls.empty() || !from.nulls.empty()) MoveNullsAfter(to.nulls, RowsIn(to), from.nulls, RowsIn(from));
    MoveAfter(to.i64, from.i64);
    MoveAfter(to.i128, from.i128);
    MoveAfter(to.f64, from.f64);
    MoveAfter(to.str, from.str);
}

// Each string goes into arena.
void CopyRows(const ColumnBuffer& from, ValueArray a, const uint32_t* rows, size_t n, ColumnBuffer& to, StringArena& arena) {
    AddRows(from, a, rows, n, to, [&arena](StringRef s) { return arena.Copy(View(s)); });
}

// Each string stays where it is.
void AppendRows(const ColumnBuffer& from, ValueArray a, const uint32_t* rows, size_t n, ColumnBuffer& to) {
    AddRows(from, a, rows, n, to, [](StringRef s) { return s; });
}

// Only the array the type uses gets room, plus the NULL flags when kept.
void Reserve(ColumnBuffer& b, ValueArray a, size_t n) {
    switch (a) {
        case ValueArray::I64: b.i64.reserve(n); break;
        case ValueArray::I128: b.i128.reserve(n); break;
        case ValueArray::F64: b.f64.reserve(n); break;
        case ValueArray::STR: b.str.reserve(n); break;
    }
    if (!b.nulls.empty()) b.nulls.reserve(n);
}

// Signs, then NaN bits, break the ties that < leaves.
int TotalOrder(double a, double b) {
    const auto order = [](auto x, auto y) { return x < y ? -1 : (y < x ? 1 : 0); };
    const bool a_nan = std::isnan(a);
    const bool b_nan = std::isnan(b);
    
    if (a_nan != b_nan) return a_nan ? 1 : -1;
    if (a_nan) {
        uint64_t x = 0;
        uint64_t y = 0;
        std::memcpy(&x, &a, sizeof(a));
        std::memcpy(&y, &b, sizeof(b));
        return order(x, y);
    }
    const int c = order(a, b);
    return c != 0 ? c : order(std::signbit(b), std::signbit(a));
}

// A StringArena's blocks never move, so moving the arenas keeps every string in place.
void ColumnStore::Absorb(ColumnStore&& other) {
    assert(other.columns.size() == columns.size() && "absorbing a store with other columns");
    for (size_t k = 0; k < columns.size(); ++k) Extend(columns[k], std::move(other.columns[k]));
    absorbed.push_back(std::move(other.arena));
    for (StringArena& a : other.absorbed) absorbed.push_back(std::move(a));
    other.absorbed.clear();
    rows += other.rows;
    other.rows = 0;
}

// A column at a time, so at most one store's column is held twice.
void AbsorbAll(ColumnStore& to, const std::vector<ValueArray>& arrays, const std::vector<ColumnStore*>& from) {
    assert(arrays.size() == to.columns.size() && "absorbing with another row layout");
    if (from.size() == 1 && to.rows == 0) {
        to.Absorb(std::move(*from[0]));
        return;
    }
    
    size_t total = to.rows;
    for (const ColumnStore* s : from) total += s->rows;
    for (size_t c = 0; c < arrays.size(); ++c) {
        ColumnBuffer& out = to.columns[c];

        // A column keeps flags when any part has them; the others add zeros.
        bool keep_nulls = BufferHasNulls(out);
        for (const ColumnStore* s : from) {
            assert(s->columns.size() == to.columns.size() && "absorbing a store with other columns");
            keep_nulls = keep_nulls || BufferHasNulls(s->columns[c]);
        }
        assert((out.nulls.empty() || out.nulls.size() == RowsIn(out)) && "NULL flags out of line with the rows");
        if (keep_nulls) out.nulls.resize(RowsIn(out), 0);
        Reserve(out, arrays[c], total);
        for (ColumnStore* s : from) {
            ColumnBuffer& in = s->columns[c];
            if (keep_nulls) AppendNullsAndFree(out.nulls, in.nulls, RowsIn(in));
            AppendAndFree(out.i64, in.i64);
            AppendAndFree(out.i128, in.i128);
            AppendAndFree(out.f64, in.f64);
            AppendAndFree(out.str, in.str);
        }
        assert((!keep_nulls || out.nulls.size() == RowsIn(out)) && "NULL flags out of line after absorbing");
    }
    for (ColumnStore* s : from) {
        to.absorbed.push_back(std::move(s->arena));
        for (StringArena& a : s->absorbed) to.absorbed.push_back(std::move(a));
        s->absorbed.clear();
        to.rows += s->rows;
        s->rows = 0;
    }
}

}  // namespace shilmandb::parallel
