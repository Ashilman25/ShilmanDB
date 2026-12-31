#include "executor/parallel/distinct_on.hpp"
#include "executor/parallel/column_buffer.hpp"
#include <cmath>
#include <string>
#include <utility>

namespace shilmandb::parallel {

namespace {

// One key of the last row seen; a string is copied, outliving its batch.
struct LastKey {
    bool null{false};
    int64_t i64{0};
    __int128 i128{0};
    double f64{0.0};
    std::string str;
};

// A worker's scratch, a vector per computed key, and the last row's keys.
struct DistinctOnLocal : LocalState {
    EvalScratch scratch;
    std::vector<std::unique_ptr<Vector>> values;
    std::vector<const Vector*> views;  // each key's values in the batch at hand
    std::vector<LastKey> last;
    bool has_last{false};
};

// Doubles that tie in the sort: NaNs only by their bits, 0 and -0 alike.
bool TiesInSort(double a, double b) {
    return std::isnan(a) || std::isnan(b) ? TotalOrder(a, b) == 0 : a == b;
}

// True when rows a and b of v hold one key.
bool SameRows(const Vector& v, uint32_t a, uint32_t b) {
    const bool a_null = v.IsNullAt(a);
    const bool b_null = v.IsNullAt(b);
    if (a_null || b_null) return a_null == b_null;
    switch (v.Type().kind) {
        case Kind::STRING: return View(v.StrAt(a)) == View(v.StrAt(b));
        case Kind::DOUBLE: return TiesInSort(v.F64()[a], v.F64()[b]);
        case Kind::DECIMAL: return v.Type().wide ? v.I128()[a] == v.I128()[b] : v.I64()[a] == v.I64()[b];
        case Kind::INTEGER:
        case Kind::DATE: return v.I64()[a] == v.I64()[b];
    }
    return false;
}

// True when row r of v holds the kept key.
bool SameAsLast(const Vector& v, uint32_t r, const LastKey& key) {
    const bool null = v.IsNullAt(r);
    if (null || key.null) return null == key.null;
    switch (v.Type().kind) {
        case Kind::STRING: return View(v.StrAt(r)) == key.str;
        case Kind::DOUBLE: return TiesInSort(v.F64()[r], key.f64);
        case Kind::DECIMAL: return v.Type().wide ? v.I128()[r] == key.i128 : v.I64()[r] == key.i64;
        case Kind::INTEGER:
        case Kind::DATE: return v.I64()[r] == key.i64;
    }
    return false;
}

// Copies row r of v into key.
void KeepLast(const Vector& v, uint32_t r, LastKey& key) {
    key.null = v.IsNullAt(r);
    if (key.null) return;
    switch (v.Type().kind) {
        case Kind::STRING: key.str.assign(View(v.StrAt(r))); break;
        case Kind::DOUBLE: key.f64 = v.F64()[r]; break;
        case Kind::DECIMAL:
            if (v.Type().wide) {
                key.i128 = v.I128()[r];
            } else {
                key.i64 = v.I64()[r];
            }
            break;
        case Kind::INTEGER:
        case Kind::DATE: key.i64 = v.I64()[r]; break;
    }
}

}  // namespace

DistinctOnOperator::DistinctOnOperator(std::vector<std::unique_ptr<CompiledExpr>> keys) : keys_(std::move(keys)) {}

// A vector for each key it may compute, and room for the last row's keys.
std::unique_ptr<LocalState> DistinctOnOperator::MakeLocal() const {
    auto local = std::make_unique<DistinctOnLocal>();
    for (const auto& key : keys_) local->values.push_back(std::make_unique<Vector>(key->Type()));
    local->views.resize(keys_.size());
    local->last.resize(keys_.size());
    return local;
}

// Narrows the selection to rows whose keys differ from the row before,
// the last batch's last row included, then hands the batch on by swapping.
OpResult DistinctOnOperator::Execute(Batch& in, Batch& out, LocalState* local) const {
    auto& l = static_cast<DistinctOnLocal&>(*local);
    const uint32_t n = in.Active();
    if (n > 0) {
        std::vector<const Vector*>& values = l.views;
        for (size_t k = 0; k < keys_.size(); ++k) values[k] = &ValuesFor(*keys_[k], in, *l.values[k], l.scratch);

        uint16_t* kept = in.sel.Data();
        uint32_t count = 0;
        uint16_t previous = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const uint16_t row = in.sel[i];
            bool same = i > 0 || l.has_last;
            for (size_t k = 0; k < keys_.size() && same; ++k) {
                same = i > 0 ? SameRows(*values[k], row, previous) : SameAsLast(*values[k], row, l.last[k]);
            }
            if (!same) kept[count++] = row;
            previous = row;
        }
        for (size_t k = 0; k < keys_.size(); ++k) KeepLast(*values[k], previous, l.last[k]);
        l.has_last = true;
        if (count < n) in.sel.Resize(count);
    }
    std::swap(in, out);
    return OpResult::NEED_INPUT;
}

}  // namespace shilmandb::parallel
