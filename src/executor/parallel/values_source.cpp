#include "executor/parallel/values_source.hpp"
#include "common/exception.hpp"
#include "executor/parallel/decimal.hpp"
#include "executor/parallel/expression.hpp"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <utility>

namespace shilmandb::parallel {

namespace {

// One cell's value as its expression gave it.
struct Cell {
    VType type;
    bool null{false};
    __int128 whole{0};  // INTEGER, DATE and DECIMAL, in their own scale
    double f64{0.0};
    std::string str;
};

// Evaluates a constant expression on a batch of one row with no columns.
Cell Evaluate(const Expression& expr) {
    const auto compiled = CompiledExpr::Compile(expr, InputLayout{});
    Batch one;
    one.rows = 1;
    one.sel.SetAll(1);
    Vector out(compiled->Type());
    EvalScratch scratch;
    compiled->Evaluate(one, one.sel, out, scratch);

    Cell cell;
    cell.type = out.Type();
    cell.null = out.IsNullAt(0);
    if (cell.null) return cell;
    switch (cell.type.kind) {
        case Kind::INTEGER:
        case Kind::DATE:
            cell.whole = out.I64()[0];
            break;
        case Kind::DECIMAL:
            cell.whole = cell.type.wide ? out.I128()[0] : out.I64()[0];
            break;
        case Kind::DOUBLE:
            cell.f64 = out.F64()[0];
            break;
        case Kind::STRING: {
            const StringRef s = out.StrAt(0);
            cell.str.assign(s.data, s.size);
            break;
        }
    }
    return cell;
}

// The one form a column's cells widen to: its result type's kind; a decimal
// column is doubles when any cell is one, else exact at the largest scale.
VType FormOf(const std::vector<Cell>& cells, TypeId result) {
    VType t;
    t.result = result;
    switch (result) {
        case TypeId::VARCHAR:
            t.kind = Kind::STRING;
            return t;
        case TypeId::DATE:
            t.kind = Kind::DATE;
            return t;
        case TypeId::DECIMAL:
            break;
        default:
            t.kind = Kind::INTEGER;
            return t;
    }

    const auto exact = [](const Cell& c) { return c.null || c.type.kind == Kind::INTEGER || c.type.kind == Kind::DECIMAL; };
    const bool any_value = std::any_of(cells.begin(), cells.end(), [](const Cell& c) { return !c.null; });
    if (!any_value || !std::all_of(cells.begin(), cells.end(), exact)) {
        t.kind = Kind::DOUBLE;
        return t;
    }
    t.kind = Kind::DECIMAL;
    for (const Cell& c : cells) {
        if (!c.null && c.type.kind == Kind::DECIMAL) t.scale = std::max(t.scale, c.type.scale);
    }
    for (const Cell& c : cells) {
        if (c.null) continue;
        const __int128 v = Rescale(c.whole, c.type.kind == Kind::DECIMAL ? c.type.scale : 0, t.scale);
        if (v < std::numeric_limits<int64_t>::min() || v > std::numeric_limits<int64_t>::max()) t.wide = true;
    }
    return t;
}

// True when a `from` value fits a `to` column with no loss: the same kind,
// an integer as a decimal, or any number as a double.
bool Widens(Kind from, Kind to) {
    if (from == to) return true;
    if (to == Kind::DECIMAL) return from == Kind::INTEGER;
    return to == Kind::DOUBLE && (from == Kind::INTEGER || from == Kind::DECIMAL);
}

// Appends one cell to its column, widened to the column's form.
void Append(ValuesColumn& column, const Cell& cell, size_t row) {
    const VType& t = column.type;
    if (cell.null) {
        if (column.nulls.empty()) column.nulls.assign(row, 0);
        column.nulls.push_back(1);
    } else if (!column.nulls.empty()) {
        column.nulls.push_back(0);
    }

    if (!cell.null && !Widens(cell.type.kind, t.kind)) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't widen a VALUES cell to its column's type");
    }
    const uint8_t scale = cell.type.kind == Kind::DECIMAL ? cell.type.scale : 0;
    switch (t.kind) {
        case Kind::INTEGER:
        case Kind::DATE:
            column.i64.push_back(cell.null ? 0 : static_cast<int64_t>(cell.whole));
            return;
        case Kind::DECIMAL: {
            const __int128 v = cell.null ? 0 : Rescale(cell.whole, scale, t.scale);
            if (t.wide) {
                column.i128.push_back(v);
            } else {
                column.i64.push_back(static_cast<int64_t>(v));
            }
            return;
        }
        case Kind::DOUBLE: {
            double v = cell.f64;
            if (cell.null) v = 0.0;
            if (!cell.null && cell.type.kind != Kind::DOUBLE) v = DecimalToDouble(cell.whole, scale);
            column.f64.push_back(v);
            return;
        }
        case Kind::STRING:
            column.str.push_back(cell.null ? std::string() : cell.str);
            return;
    }
}

// Copies rows [from, from + n) of a column into a batch's slot.
void Fill(const ValuesColumn& column, size_t from, uint32_t n, Vector& out) {
    switch (column.type.kind) {
        case Kind::INTEGER:
        case Kind::DATE:
            std::copy_n(column.i64.begin() + static_cast<std::ptrdiff_t>(from), n, out.I64());
            break;
        case Kind::DECIMAL:
            if (column.type.wide) {
                std::copy_n(column.i128.begin() + static_cast<std::ptrdiff_t>(from), n, out.I128());
            } else {
                std::copy_n(column.i64.begin() + static_cast<std::ptrdiff_t>(from), n, out.I64());
            }
            break;
        case Kind::DOUBLE:
            std::copy_n(column.f64.begin() + static_cast<std::ptrdiff_t>(from), n, out.F64());
            break;
        case Kind::STRING:
            for (uint32_t i = 0; i < n; ++i) {
                const std::string& s = column.str[from + i];
                out.Str()[i] = StringRef{s.data(), static_cast<uint32_t>(s.size())};
            }
            break;
    }
    if (!column.nulls.empty()) std::copy_n(column.nulls.begin() + static_cast<std::ptrdiff_t>(from), n, out.MutableNulls());
}

// One worker's place in the rows.
struct ValuesLocal : LocalState {
    size_t next{0};
};

// Hands out its rows in one morsel, kBatchSize at a time; nothing is read.
class ValuesSource final : public Source {
public:
    ValuesSource(size_t rows, std::vector<VType> types, std::vector<ValuesColumn> columns) : rows_(rows), types_(std::move(types)), columns_(std::move(columns)) {}

    // The rows are known when the plan is built.
    void Prepare(QueryContext&) override {}

    // One morsel, so one worker hands out every row.
    [[nodiscard]] size_t MorselCount() const override { return 1; }

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override { return std::make_unique<ValuesLocal>(); }

    void StartMorsel(size_t, LocalState& local) const override { static_cast<ValuesLocal&>(local).next = 0; }

    // The next rows, each slot copied from its column; strings point into the columns.
    bool NextBatch(LocalState& local, Batch& out) const override {
        auto& l = static_cast<ValuesLocal&>(local);
        if (l.next >= rows_) return false;
        assert((types_.empty() || types_.size() == columns_.size()) && "a VALUES slot with no column behind it");
        const auto n = static_cast<uint32_t>(std::min<size_t>(kBatchSize, rows_ - l.next));
        ShapeBatch(out, types_);
        out.Reset(n);
        for (size_t k = 0; k < columns_.size(); ++k) Fill(columns_[k], l.next, n, out.slots[k]);
        l.next += n;
        return true;
    }

private:
    size_t rows_;
    std::vector<VType> types_;
    std::vector<ValuesColumn> columns_;
};

}  // namespace

std::vector<ValuesColumn> EvaluateValues(const std::vector<std::vector<const Expression*>>& cells, const std::vector<TypeId>& results) {
    // Every cell first, row by row, so the first error is the first row's.
    std::vector<std::vector<Cell>> by_column(results.size());
    for (const auto& row : cells) {
        if (row.size() != results.size()) throw DatabaseException(sqlstate::kInternalError, "a VALUES row has the wrong number of cells");
        for (size_t k = 0; k < row.size(); ++k) by_column[k].push_back(Evaluate(*row[k]));
    }

    std::vector<ValuesColumn> columns(results.size());
    for (size_t k = 0; k < results.size(); ++k) {
        columns[k].type = FormOf(by_column[k], results[k]);
        for (size_t r = 0; r < by_column[k].size(); ++r) Append(columns[k], by_column[k][r], r);
    }
    return columns;
}

std::unique_ptr<Source> MakeValuesSource(size_t rows, std::vector<VType> types) {
    if (rows > 0 && !types.empty()) throw DatabaseException(sqlstate::kInternalError, "the parallel executor can't run VALUES rows with columns yet");
    return std::make_unique<ValuesSource>(rows, std::move(types), std::vector<ValuesColumn>{});
}

std::unique_ptr<Source> MakeValuesSource(size_t rows, std::vector<ValuesColumn> columns) {
    std::vector<VType> types;
    for (const ValuesColumn& column : columns) types.push_back(column.type);
    return std::make_unique<ValuesSource>(rows, std::move(types), std::move(columns));
}

}  // namespace shilmandb::parallel
