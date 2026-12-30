#pragma once
#include "executor/parallel/batch.hpp"
#include "executor/parallel/vector.hpp"
#include "storage/columnar/string_arena.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shilmandb::parallel {

// The array a type's values sit in, in a Vector or a ColumnBuffer.
enum class ValueArray : uint8_t { I64, I128, F64, STR };

// INTEGER, DATE and narrow DECIMAL share the 64-bit array; wide DECIMAL uses 128 bits.
[[nodiscard]] inline ValueArray ArrayOf(const VType& t) {
    switch (t.kind) {
        case Kind::STRING: return ValueArray::STR;
        case Kind::DOUBLE: return ValueArray::F64;
        case Kind::DECIMAL: return t.wide ? ValueArray::I128 : ValueArray::I64;
        case Kind::INTEGER:
        case Kind::DATE: return ValueArray::I64;
    }
    return ValueArray::I64;
}

// A total order on doubles: as < where it decides, then -0.0 first, NaN last.
// Returns -1, 0 or 1; NaNs order among themselves by their bits.
[[nodiscard]] int TotalOrder(double a, double b);

// One column's values kept past their batch, in the array its type uses.
// Strings point into an arena that whoever owns the buffer keeps alive.
struct ColumnBuffer {
    std::vector<int64_t> i64;    // INTEGER, DATE and narrow DECIMAL
    std::vector<__int128> i128;  // wide DECIMAL
    std::vector<double> f64;     // DOUBLE
    std::vector<StringRef> str;  // STRING
    std::vector<uint8_t> nulls;  // empty: no NULL; else one flag per row, 1 = NULL (may all be 0)
};

// True when the buffer keeps NULL flags, so a row may be NULL.
[[nodiscard]] inline bool BufferHasNulls(const ColumnBuffer& b) {
    return !b.nulls.empty();
}

// Bytes the columns' NULL flags take: a byte a row per column keeping them.
[[nodiscard]] inline size_t NullFlagBytes(const std::vector<ColumnBuffer>& columns) {
    size_t bytes = 0;
    for (const ColumnBuffer& c : columns) bytes += c.nulls.size();
    return bytes;
}

// Bytes one value takes in its array; a string counts its reference, not its bytes.
[[nodiscard]] constexpr size_t ArrayWidth(ValueArray a) {
    switch (a) {
        case ValueArray::I64: return sizeof(int64_t);
        case ValueArray::I128: return sizeof(__int128);
        case ValueArray::F64: return sizeof(double);
        case ValueArray::STR: return sizeof(StringRef);
    }
    return 0;
}

// Empties a buffer, keeping its memory for reuse.
void ClearBuffer(ColumnBuffer& b);

// Appends v's active rows to buf. Strings are copied into arena,
// since a morsel's bytes die when its worker starts the next one.
// buf gets flags on the first NULL it takes; a NULL string stays empty.
void Append(const Vector& v, const Selection& sel, ColumnBuffer& buf, StringArena& arena);

// Writes rows[0..n) of buf into out's rows 0..n-1, in that order.
// out's type picks the array; strings come out plain, pointing into buf's arena.
// NULL flags come along; out has none when buf has none.
void Gather(const ColumnBuffer& buf, const uint32_t* rows, uint32_t n, Vector& out);

// The same into out's rows from `at` on, keeping those before; at 0 out starts with no NULLs.
void GatherMore(const ColumnBuffer& buf, const uint32_t* rows, uint32_t n, Vector& out, uint32_t at);

// The same from a batch's vector: rows index from, plain or dictionary.
// Strings come out plain, pointing where from's strings point; a NULL one is empty.
void Gather(const Vector& from, const uint32_t* rows, uint32_t n, Vector& out);

// Fills out's rows 0..n-1 with NULLs: each holds its type's placeholder, flagged.
// A string vector ends up plain, its rows empty.
void FillNulls(Vector& out, uint32_t n);

// Moves from's values and NULL flags after to's; strings keep pointing where they did.
void Extend(ColumnBuffer& to, ColumnBuffer&& from);

// Appends from's rows[0..n), in that order, to `to`; strings are copied into arena.
// NULL flags come along when either buffer has them.
void CopyRows(const ColumnBuffer& from, ValueArray a, const uint32_t* rows, size_t n, ColumnBuffer& to, StringArena& arena);

// The same, but strings keep pointing where from's do.
void AppendRows(const ColumnBuffer& from, ValueArray a, const uint32_t* rows, size_t n, ColumnBuffer& to);

// Room for n values in the array a's values sit in.
void Reserve(ColumnBuffer& b, ValueArray a, size_t n);

// Rows kept past their batches: one buffer per column. New strings go into arena;
// arenas taken from other stores keep those stores' strings valid.
struct ColumnStore {
    std::vector<ColumnBuffer> columns;
    StringArena arena;
    std::vector<StringArena> absorbed;
    size_t rows{0};

    // n empty columns.
    explicit ColumnStore(size_t n = 0) : columns(n) {}

    // Moves other's rows after these; its arenas come along, so its strings stay valid.
    void Absorb(ColumnStore&& other);
};

// Moves each store's rows after to's, in order, arenas and all.
// Sizes each column once, frees each copy as it goes; a lone store moves whole.
void AbsorbAll(ColumnStore& to, const std::vector<ValueArray>& arrays, const std::vector<ColumnStore*>& from);

}  // namespace shilmandb::parallel
