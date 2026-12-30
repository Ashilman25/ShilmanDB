#include "executor/parallel/window_walk.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <string_view>
#include <utility>

namespace shilmandb::parallel {

namespace {

// Empty strings point here, so their data is never null.
constexpr char kEmpty[] = "";

// Makes row i NULL, its value the type's placeholder.
void SetNull(Vector& out, uint32_t i) {
    out.MutableNulls()[i] = 1;
    switch (ArrayOf(out.Type())) {
        case ValueArray::I64: out.I64()[i] = 0; break;
        case ValueArray::I128: out.I128()[i] = 0; break;
        case ValueArray::F64: out.F64()[i] = 0.0; break;
        case ValueArray::STR: out.Str()[i] = StringRef{kEmpty, 0}; break;
    }
}

// Writes one value to rows i to i + m - 1, NULLs when nothing went into it.
template <typename T>
void WriteRun(Vector& flags, T* out, uint32_t i, uint32_t m, T value, bool null) {
    std::fill_n(out + i, m, null ? T{} : value);
    if (null) std::fill_n(flags.MutableNulls() + i, m, uint8_t{1});
}

[[noreturn]] void ThrowBadBuckets() {
    throw DatabaseException(sqlstate::kInvalidNtileArgument, "argument of ntile must be greater than zero");
}

// Every NaN as one: which of several a sum ends with is up to the compiler.
double OneNaN(double d) {
    return std::isnan(d) ? std::numeric_limits<double>::quiet_NaN() : d;
}

// What a call reads besides its own partition's first row and its own row.
struct Needs {
    bool ties{false};
    bool ties_end{false};
    bool partition_end{false};
};

Needs NeedsOf(const WalkCall& c) {
    switch (c.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::FIRST_VALUE: return {};
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK: return {true, false, false};
        case WindowFunc::PERCENT_RANK: return {true, false, true};
        case WindowFunc::CUME_DIST: return {true, true, true};
        case WindowFunc::NTILE:
        case WindowFunc::LEAD: return {false, false, true};
        case WindowFunc::LAG: return {false, false, c.args.size() > 1};  // a negative offset looks ahead
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE:
        case WindowFunc::AGGREGATE: return {true, true, false};
    }
    return {true, true, true};
}

}  // namespace

WindowWalk::WindowWalk(std::vector<WalkCall> calls) : rows_(kBatchSize), picked_(kBatchSize), missing_(kBatchSize) {
    constexpr VType kWhole{};
    (void)GroupsOf(0, false);
    size_t slot = 0;

    for (WalkCall& spec : calls) {
        Call c;
        const Needs needs = NeedsOf(spec);
        if (needs.partition_end) (void)GroupsOf(0, true);
        if (needs.ties) c.groups = GroupsOf(spec.order_keys, needs.ties_end);

        switch (spec.func) {
            case WindowFunc::NTILE: c.count.emplace(spec.args[0], kWhole); break;
            case WindowFunc::LAG:
            case WindowFunc::LEAD:
                if (spec.args.size() > 1) c.count.emplace(spec.args[1], kWhole);
                break;
            case WindowFunc::NTH_VALUE: c.count.emplace(spec.args[1], kWhole); break;
            case WindowFunc::AGGREGATE:
                c.kind = StateKindOf(spec.aggregate, spec.value);
                if (spec.args.empty()) break;
                c.value.emplace(spec.args[0], spec.value);
                if ((c.kind == StateKind::MIN || c.kind == StateKind::MAX) && spec.value.kind == Kind::STRING) c.best.emplace(spec.args[0], spec.value);
                break;
            default: break;
        }
        c.spec = std::move(spec);
        c.slot = slot;
        slot += c.spec.flags_default ? 2 : 1;
        calls_.push_back(std::move(c));
    }
}

size_t WindowWalk::GroupsOf(size_t keys, bool reads_end) {
    size_t at = 0;
    while (at < groups_.size() && groups_[at].keys != keys) ++at;
    if (at == groups_.size()) {
        Groups g;
        g.keys = keys;
        for (std::vector<uint64_t>* rows : {&g.starts, &g.ends, &g.numbers}) rows->resize(kBatchSize);
        groups_.push_back(std::move(g));
    }

    groups_[at].reads_end = groups_[at].reads_end || reads_end;
    return at;
}

void WindowWalk::Reset(SortedPiece& piece, uint64_t end) {
    piece_ = &piece;
    end_ = end;
    located_from_ = located_ = 0;
    for (Call& c : calls_) {
        for (std::optional<Reader>* r : {&c.value, &c.count, &c.best}) {
            if (*r) (*r)->held = 0;
        }
    }
}

// Every partition starts its calls' states over, so only the groups and readers are reset here.
void WindowWalk::Start(SortedPiece& piece) {
    Reset(piece, piece.Rows());
    for (Groups& g : groups_) {
        g.start = g.end = g.number = 0;
        g.last_end = end_;
    }
}

void WindowWalk::Start(SortedPiece& piece, const WalkPoint& from, const WalkPoint& to) {
    Reset(piece, to.row);
    for (size_t g = 0; g < groups_.size(); ++g) {
        groups_[g].start = from.groups[g].start;
        groups_[g].end = from.groups[g].end;
        groups_[g].number = from.groups[g].number;
        groups_[g].last_end = to.groups[g].end;
    }
    for (size_t i = 0; i < calls_.size(); ++i) {
        calls_[i].after = &to.calls[i];
        Resume(calls_[i], from.calls[i]);
    }
}

void WindowWalk::Resume(Call& c, const CallState& state) {
    static_cast<CallState&>(c) = state;
    if (c.failed) {
        if (c.spec.func == WindowFunc::NTILE) ThrowBadBuckets();
        detail::ThrowTooWide();
    }
    if (c.best && c.values > 0) {
        Load(*c.best, c.best_row, 1);
        c.best_text = c.best->values.StrAt(0);
    }
}

// The calls go in their written order, which decides whose error shows. Only where a batch may end early do the
// texts from anywhere go first, since the other calls remember what they've passed.
uint32_t WindowWalk::Fill(size_t first, uint32_t n, Batch& out, size_t slot) {
    assert(piece_ != nullptr && first + n <= end_ && "a batch past the walk's rows");
    strings_.Clear();
    n = LocateAll(first, n);
    const bool texts_first = piece_->StopsEarly();
    if (texts_first) {
        for (Call& c : calls_) {
            if (c.RoamsText()) n = Answer(c, first, n, out, slot);
        }
    }
    for (Call& c : calls_) {
        if (!texts_first || !c.RoamsText()) n = Answer(c, first, n, out, slot);
    }
    return n;
}

uint32_t WindowWalk::Answer(Call& c, size_t first, uint32_t n, Batch& out, size_t slot) {
    Vector& values = out.slots[slot + c.slot];
    switch (c.spec.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: FillRanks(c, first, n, values); break;
        case WindowFunc::NTILE: FillNtile(c, first, n, values); break;
        case WindowFunc::LAG:
        case WindowFunc::LEAD: return FillNeighbor(c, first, n, values, c.spec.flags_default ? &out.slots[slot + c.slot + 1] : nullptr);
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE: return FillFrameValue(c, first, n, values);
        case WindowFunc::AGGREGATE: FillAggregate(c, first, n, values); break;
    }
    return n;
}

// Finding a group again would look for its end again, however far that is.
uint32_t WindowWalk::LocateAll(size_t first, uint32_t n) {
    if (first >= located_) {
        for (Groups& g : groups_) Locate(g, first, n);
        located_from_ = first;
        located_ = first + n;
        return n;
    }
    
    const auto from = static_cast<std::ptrdiff_t>(first - located_from_);
    const auto to = static_cast<std::ptrdiff_t>(located_ - located_from_);
    for (Groups& g : groups_) {
        for (std::vector<uint64_t>* rows : {&g.starts, &g.ends, &g.numbers}) std::move(rows->begin() + from, rows->begin() + to, rows->begin());
    }
    located_from_ = first;
    return static_cast<uint32_t>(std::min<uint64_t>(n, located_ - first));
}

// When ends are read, the last one found is where the next group starts.
void WindowWalk::Locate(Groups& g, size_t first, uint32_t n) {
    const std::vector<uint64_t>& partition_starts = groups_[0].starts;
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t row = first + i;
        if (g.reads_end ? row == g.end : piece_->StartsTies(row, g.keys)) {
            g.start = row;
            if (g.reads_end) {
                for (g.end = row + 1; g.end < end_ && !piece_->StartsTies(g.end, g.keys);) ++g.end;
                if (g.end == end_) g.end = g.last_end;
            }
            g.number = g.keys == 0 || row == partition_starts[i] ? 1 : g.number + 1;
        }

        g.starts[i] = g.start;
        g.ends[i] = g.end;
        g.numbers[i] = g.number;
    }
}

void WindowWalk::Load(Reader& r, uint64_t first, uint32_t n) {
    std::iota(rows_.begin(), rows_.begin() + n, first);
    n = piece_->Stretch(rows_.data(), n, r.values.Type().kind == Kind::STRING);
    r.strings.Clear();
    piece_->Gather(r.column, rows_.data(), n, r.values, r.strings);
    r.first = first;
    r.held = n;
}

uint32_t WindowWalk::PlaceOf(Reader& r, uint64_t row) {
    assert(row < end_ && "a row past the walk's last read forward");
    if (!Holds(r, row)) Load(r, row, static_cast<uint32_t>(std::min<uint64_t>(kBatchSize, end_ - row)));
    return static_cast<uint32_t>(row - r.first);
}

void WindowWalk::GatherPicked(size_t column, uint32_t n, Vector& out) {
    piece_->Gather(column, picked_.data(), n, out, strings_);
    if (!any_missing_) return;
    for (uint32_t i = 0; i < n; ++i) {
        if (missing_[i] != 0) SetNull(out, i);
    }
    any_missing_ = false;
}

uint32_t WindowWalk::GatherPickedOf(const Call& c, uint32_t n, Vector& out) {
    if (c.RoamsText()) n = piece_->AtOnce(picked_.data(), n);
    GatherPicked(c.spec.args[0], n, out);
    return n;
}

void WindowWalk::FillRanks(const Call& c, size_t first, uint32_t n, Vector& out) {
    const Groups& partition = groups_[0];
    const Groups& ties = groups_[c.groups];
    switch (c.spec.func) {
        case WindowFunc::ROW_NUMBER: {
            int64_t* o = out.I64();
            for (uint32_t i = 0; i < n; ++i) o[i] = static_cast<int64_t>(first + i - partition.starts[i] + 1);
            break;
        }
        case WindowFunc::RANK: {
            int64_t* o = out.I64();
            for (uint32_t i = 0; i < n; ++i) o[i] = static_cast<int64_t>(ties.starts[i] - partition.starts[i] + 1);
            break;
        }
        case WindowFunc::DENSE_RANK: {
            int64_t* o = out.I64();
            for (uint32_t i = 0; i < n; ++i) o[i] = static_cast<int64_t>(ties.numbers[i]);
            break;
        }
        case WindowFunc::PERCENT_RANK: {
            double* o = out.F64();
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t rows = partition.ends[i] - partition.starts[i];
                o[i] = rows <= 1 ? 0.0 : static_cast<double>(ties.starts[i] - partition.starts[i]) / static_cast<double>(rows - 1);
            }
            break;
        }
        case WindowFunc::CUME_DIST: {
            double* o = out.F64();
            for (uint32_t i = 0; i < n; ++i) {
                o[i] = static_cast<double>(ties.ends[i] - partition.starts[i]) / static_cast<double>(partition.ends[i] - partition.starts[i]);
            }
            break;
        }
        default: throw DatabaseException(sqlstate::kInternalError, "not a window's rank");
    }
}

// The first buckets take one row more when the partition doesn't divide evenly.
// Rows before the first number are NULL, and dealing starts after them.
void WindowWalk::FillNtile(Call& c, size_t first, uint32_t n, Vector& out) {
    const Groups& partition = groups_[0];
    int64_t* o = out.I64();

    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t row = first + i;
        if (row == partition.starts[i]) c.buckets = 0;
        if (c.buckets == 0) {
            const uint32_t at = PlaceOf(*c.count, row);
            if (c.count->values.IsNullAt(at)) {
                SetNull(out, i);
                continue;
            }
            const int64_t buckets = c.count->values.I64()[at];
            if (buckets <= 0) ThrowBadBuckets();
            c.buckets = static_cast<uint64_t>(buckets);
            c.dealt_from = row;
        }
        const uint64_t rows = partition.ends[i] - partition.starts[i];
        const uint64_t size = rows / c.buckets;
        const uint64_t bigger = rows % c.buckets;
        const uint64_t in_bigger = bigger * (size + 1);  // at most rows, so with size 0 it's all of them
        const uint64_t place = row - c.dealt_from;
        o[i] = static_cast<int64_t>(1 + (place < in_bigger ? place / (size + 1) : bigger + (place - in_bigger) / size));
    }
}

// Distances are compared, never added to a row, so no offset overflows.
uint32_t WindowWalk::FillNeighbor(Call& c, size_t first, uint32_t n, Vector& out, Vector* flag) {
    const Groups& partition = groups_[0];
    int64_t* flags = flag != nullptr ? flag->I64() : nullptr;

    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t row = first + i;
        uint64_t distance = 1;
        bool ahead = c.spec.func == WindowFunc::LEAD;
        bool no_offset = false;
        if (c.count) {
            const uint32_t at = PlaceOf(*c.count, row);
            no_offset = c.count->values.IsNullAt(at);
            const int64_t offset = no_offset ? 0 : c.count->values.I64()[at];
            distance = offset < 0 ? uint64_t{0} - static_cast<uint64_t>(offset) : static_cast<uint64_t>(offset);
            ahead = ahead == (offset >= 0);
        }
        // Without an offset column a lag never looks ahead, so ends are there when they're read.
        const bool there = ahead ? distance < partition.ends[i] - row : distance <= row - partition.starts[i];
        if (no_offset) {
            PickNull(i, row);
        } else if (there) {
            Pick(i, ahead ? row + distance : row - distance);
        } else {
            PickNull(i, ahead ? partition.ends[i] - 1 : partition.starts[i]);
        }
        if (flags != nullptr) flags[i] = no_offset || there ? 0 : 1;
    }
    return GatherPickedOf(c, n, out);
}

// The default frame runs from the partition's first row to the row's last tie.
uint32_t WindowWalk::FillFrameValue(Call& c, size_t first, uint32_t n, Vector& out) {
    const Groups& partition = groups_[0];
    const Groups& ties = groups_[c.groups];
    for (uint32_t i = 0; i < n; ++i) {
        if (c.spec.func == WindowFunc::FIRST_VALUE) {
            Pick(i, partition.starts[i]);
            continue;
        }
        const uint64_t last = ties.ends[i] - 1;
        if (c.spec.func == WindowFunc::LAST_VALUE) {
            Pick(i, last);
            continue;
        }
        const uint32_t at = PlaceOf(*c.count, first + i);
        if (c.count->values.IsNullAt(at)) {
            PickNull(i, last);
            continue;
        }
        const int64_t nth = c.count->values.I64()[at];
        if (nth <= 0) throw DatabaseException(sqlstate::kInvalidNthValueArgument, "argument of nth_value must be greater than zero");
        const auto past_first = static_cast<uint64_t>(nth) - 1;
        if (past_first <= last - partition.starts[i]) {
            Pick(i, partition.starts[i] + past_first);
        } else {
            PickNull(i, last);
        }
    }
    return GatherPickedOf(c, n, out);
}

// Inlined, since a walk over short ties comes here for every row or two.
template <typename Add>
__attribute__((always_inline)) inline void WindowWalk::AddUntil(Call& c, uint64_t end, Add add) {
    Reader& r = *c.value;
    while (c.added < end) {
        if (c.best && !Holds(r, c.added)) KeepBestText(c);
        const uint32_t from = PlaceOf(r, c.added);
        const auto to = static_cast<uint32_t>(std::min<uint64_t>(end - r.first, r.held));
        const uint8_t* nulls = r.values.Nulls();
        for (uint32_t at = from; at < to; ++at) {
            if (nulls != nullptr && nulls[at] != 0) continue;
            add(at);
            ++c.values;
        }
        c.added = r.first + to;
    }
}

// Ties that go on past the walk's last row are added up already.
template <typename Add, typename Write>
void WindowWalk::OverTies(Call& c, size_t first, uint32_t n, Add add, Write write) {
    const Groups& partition = groups_[0];
    const Groups& ties = groups_[c.groups];

    for (uint32_t i = 0; i < n;) {
        const uint64_t row = first + i;
        const uint64_t end = ties.ends[i];
        if (row == partition.starts[i]) {
            c.added = row;
            c.values = 0;
            c.exact = 0;
            c.real = 0.0;
        }
        if (end > end_ && c.added < end) Resume(c, *c.after);
        AddUntil(c, end, add);
        const auto m = static_cast<uint32_t>(std::min<uint64_t>(end - row, n - i));
        write(i, m);
        i += m;
    }
}

// The first of equal values stays.
template <typename T>
auto WindowWalk::KeepBest(Call& c, const T* values, T& best) {
    return [&c, &best, values, min = c.kind == StateKind::MIN](uint32_t at) {
        if (c.values == 0 || (min ? ExtremeLess(values[at], best) : ExtremeLess(best, values[at]))) best = values[at];
    };
}

auto WindowWalk::KeepBestString(Call& c) {
    return [&c, min = c.kind == StateKind::MIN](uint32_t at) {
        const StringRef x = c.value->values.StrAt(at);
        if (c.values > 0 && !(min ? View(x) < View(c.best_text) : View(c.best_text) < View(x))) return;
        c.best_row = c.value->first + at;
        c.best_text = x;
    };
}

template <typename T>
void WindowWalk::FillExtreme(Call& c, size_t first, uint32_t n, const T* values, T& best, T* out, Vector& flags) {
    OverTies(c, first, n, KeepBest(c, values, best), [&](uint32_t i, uint32_t m) { WriteRun(flags, out, i, m, best, c.values == 0); });
}

// Nothing to do without a best yet, or when its bytes were kept already.
void WindowWalk::KeepBestText(Call& c) {
    if (c.values == 0 || !Holds(*c.value, c.best_row)) return;
    Load(*c.best, c.best_row, 1);
    c.best_text = c.best->values.StrAt(0);
}

// The answers are read by the best string's row; its bytes are only for comparing.
void WindowWalk::FillTextExtreme(Call& c, size_t first, uint32_t n, Vector& out) {
    OverTies(c, first, n, KeepBestString(c), [&](uint32_t i, uint32_t m) {
        for (uint32_t k = i; k < i + m; ++k) {
            if (c.values == 0) {
                PickNull(k, first + k);
            } else {
                Pick(k, c.best_row);
            }
        }
    });
    GatherPicked(c.spec.args[0], n, out);
}

void WindowWalk::FillAggregate(Call& c, size_t first, uint32_t n, Vector& out) {
    if (!c.value) {  // count(*)
        const Groups& partition = groups_[0];
        const Groups& ties = groups_[c.groups];
        int64_t* o = out.I64();
        for (uint32_t i = 0; i < n; ++i) o[i] = static_cast<int64_t>(ties.ends[i] - partition.starts[i]);
        return;
    }
    const Vector& v = c.value->values;
    const uint8_t scale = SumScale(c.spec.value);
    // Runs the exact sum over either width, writing what value() makes of it.
    const auto exact = [&](auto* o, auto value) {
        const auto write = [&](uint32_t i, uint32_t m) { WriteRun(out, o, i, m, value(), c.values == 0); };
        if (ArrayOf(c.spec.value) == ValueArray::I128) {
            const __int128* x = v.I128();
            OverTies(c, first, n, [&](uint32_t at) { c.exact = CheckedAdd(c.exact, x[at]); }, write);
        } else {
            const int64_t* x = v.I64();
            OverTies(c, first, n, [&](uint32_t at) { c.exact = CheckedAdd(c.exact, x[at]); }, write);
        }
    };
    const auto real = [&](auto value) {
        const double* x = v.F64();
        double* o = out.F64();
        OverTies(c, first, n, [&](uint32_t at) { c.real += x[at]; }, [&](uint32_t i, uint32_t m) { WriteRun(out, o, i, m, OneNaN(value()), c.values == 0); });
    };

    switch (c.kind) {
        case StateKind::COUNT: {
            int64_t* o = out.I64();
            OverTies(c, first, n, [](uint32_t) {}, [&](uint32_t i, uint32_t m) { std::fill_n(o + i, m, c.values); });
            break;
        }
        case StateKind::SUM_EXACT: exact(out.I128(), [&] { return c.exact; }); break;
        case StateKind::AVG_EXACT: exact(out.F64(), [&] { return AverageOf(c.exact, scale, c.values); }); break;
        case StateKind::SUM_DOUBLE: real([&] { return c.real; }); break;
        case StateKind::AVG_DOUBLE: real([&] { return AverageOf(c.real, c.values); }); break;
        case StateKind::MIN:
        case StateKind::MAX:
            switch (ArrayOf(c.spec.value)) {
                case ValueArray::I64: FillExtreme(c, first, n, v.I64(), c.best_i64, out.I64(), out); break;
                case ValueArray::I128: FillExtreme(c, first, n, v.I128(), c.best_i128, out.I128(), out); break;
                case ValueArray::F64: FillExtreme(c, first, n, v.F64(), c.best_f64, out.F64(), out); break;
                case ValueArray::STR: FillTextExtreme(c, first, n, out); break;
            }
            break;
        case StateKind::NOT_NUMERIC: ThrowNotNumeric();
    }
}

// ---- Ranges ----

size_t WindowWalk::PointBytes(size_t calls, size_t ranges) {
    return (ranges + 1) * (sizeof(WalkPoint) + (calls + 1) * sizeof(WalkPoint::Group) + calls * sizeof(CallState));
}

size_t WindowWalk::SumBytes(size_t calls, size_t ranges) {
    return ranges * (sizeof(RangeSum) + (calls + 1) * sizeof(RangeSum::Group) + calls * sizeof(RangeSum::Call));
}

// An exact sum may wrap here where the whole one doesn't, or pass the limit only on the way.
RangeSum::Part WindowWalk::PartOf(Call& c, uint64_t from, uint64_t end) {
    static_cast<CallState&>(c) = CallState{};
    c.added = from;
    RangeSum::Part part;
    const Vector& v = c.value->values;
    const auto exact = [&](const auto* x) {
        AddUntil(c, end, [&](uint32_t at) {
            if (__builtin_add_overflow(c.exact, static_cast<__int128>(x[at]), &c.exact)) part.by_row = true;
            part.low = std::min(part.low, c.exact);
            part.high = std::max(part.high, c.exact);
        });
    };

    switch (c.kind) {
        case StateKind::COUNT: AddUntil(c, end, [](uint32_t) {}); break;
        case StateKind::SUM_EXACT:
        case StateKind::AVG_EXACT:
            if (ArrayOf(c.spec.value) == ValueArray::I128) {
                exact(v.I128());
            } else {
                exact(v.I64());
            }
            break;
        case StateKind::SUM_DOUBLE:
        case StateKind::AVG_DOUBLE: AddUntil(c, end, [&c, x = v.F64()](uint32_t at) { c.real += x[at]; }); break;
        case StateKind::MIN:
        case StateKind::MAX:
            switch (ArrayOf(c.spec.value)) {
                case ValueArray::I64: AddUntil(c, end, KeepBest(c, v.I64(), c.best_i64)); break;
                case ValueArray::I128: AddUntil(c, end, KeepBest(c, v.I128(), c.best_i128)); break;
                case ValueArray::F64: AddUntil(c, end, KeepBest(c, v.F64(), c.best_f64)); break;
                case ValueArray::STR: AddUntil(c, end, KeepBestString(c)); break;
            }
            break;
        case StateKind::NOT_NUMERIC: break;
    }
    static_cast<CallState&>(part) = c;
    return part;
}

// A bad count fails the rows after it; the walk that reads it throws.
RangeSum::Part WindowWalk::CountIn(Call& c, uint64_t from, uint64_t end) {
    RangeSum::Part part;
    for (uint64_t row = from; row < end; ++row) {
        const uint32_t at = PlaceOf(*c.count, row);
        if (c.count->values.IsNullAt(at)) continue;
        const int64_t buckets = c.count->values.I64()[at];
        part.failed = buckets <= 0;
        part.buckets = part.failed ? 0 : static_cast<uint64_t>(buckets);
        part.dealt_from = row;
        break;
    }
    return part;
}

RangeSum WindowWalk::AddUp(SortedPiece& piece, uint64_t first, uint64_t end) {
    Reset(piece, end);
    RangeSum sum;
    sum.first = first;
    sum.end = end;
    for (const Groups& g : groups_) {
        RangeSum::Group group;
        group.next = end;
        for (uint64_t row = first + 1; row < end; ++row) {
            if (!piece.StartsTies(row, g.keys)) continue;
            if (group.last == 0) group.next = row;
            group.last = row;
            group.count = piece.StartsPartition(row) ? 1 : group.count + 1;
        }
        sum.groups.push_back(group);
    }

    const uint64_t partition = sum.groups[0].last;  // the last one to start after the first row, or 0
    const bool goes_on = end < piece.Rows() && !piece.StartsPartition(end);
    for (Call& c : calls_) {
        RangeSum::Call call;
        if (c.spec.func == WindowFunc::NTILE) {
            if (goes_on) call.tail = CountIn(c, partition > 0 ? partition : first, end);
        } else if (c.Adds()) {
            const bool real = c.kind == StateKind::SUM_DOUBLE || c.kind == StateKind::AVG_DOUBLE;
            const uint64_t next = piece.StartsTies(first, groups_[c.groups].keys) ? first : sum.groups[c.groups].next;
            if (next > first) {
                if (real) {
                    call.head.by_row = true;
                } else {
                    call.head = PartOf(c, first, next);
                }
            }
            call.split = partition > 0 ? partition : next;
            if (goes_on && call.split < end) {
                if (real && partition == 0 && !piece.StartsPartition(first)) {
                    call.tail.by_row = true;
                } else {
                    call.tail = PartOf(c, call.split, end);
                }
            }
        }
        sum.calls.push_back(std::move(call));
    }
    return sum;
}

void WindowWalk::Join(Call& c, CallState& state, const RangeSum::Part& part, uint64_t from, uint64_t end) {
    if (state.failed) return;
    if (c.spec.func == WindowFunc::NTILE) {
        if (state.buckets == 0) state = part;
        return;
    }
    if (part.by_row) {
        static_cast<CallState&>(c) = state;
        c.added = from;
        const Vector& v = c.value->values;
        if (v.Type().kind == Kind::DOUBLE) {
            AddUntil(c, end, [&c, x = v.F64()](uint32_t at) { c.real += x[at]; });
        } else {
            assert(ArrayOf(v.Type()) == ValueArray::I128 && "a 64-bit sum wrapped");
            AddUntil(c, end, [&c, x = v.I128()](uint32_t at) {
                if (!c.failed) c.failed = __builtin_add_overflow(c.exact, x[at], &c.exact) || !detail::FitsDecimal(c.exact);
            });
        }
        state = c;
        return;
    }
    if (part.values == 0) return;

    const bool min = c.kind == StateKind::MIN;
    const auto extreme = [&](auto best) {
        if (state.values == 0 || (min ? ExtremeLess(part.*best, state.*best) : ExtremeLess(state.*best, part.*best))) state.*best = part.*best;
    };
    switch (c.kind) {
        case StateKind::SUM_EXACT:
        case StateKind::AVG_EXACT: {
            // The sums on the way from here run from exact + low to exact + high.
            __int128 low = 0;
            __int128 high = 0;
            if (__builtin_add_overflow(state.exact, part.low, &low) || __builtin_add_overflow(state.exact, part.high, &high) || !detail::FitsDecimal(low) || !detail::FitsDecimal(high)) {
                state.failed = true;
                return;
            }
            state.exact += part.exact;
            break;
        }
        case StateKind::SUM_DOUBLE:
        case StateKind::AVG_DOUBLE:
            assert(state.values == 0 && "a double sum joined out of order");
            state.real = part.real;
            break;
        case StateKind::MIN:
        case StateKind::MAX:
            switch (ArrayOf(c.spec.value)) {
                case ValueArray::I64: extreme(&CallState::best_i64); break;
                case ValueArray::I128: extreme(&CallState::best_i128); break;
                case ValueArray::F64: extreme(&CallState::best_f64); break;
                case ValueArray::STR: {
                    bool better = state.values == 0;
                    if (!better) {
                        Load(*c.best, state.best_row, 1);
                        Load(*c.value, part.best_row, 1);
                        const std::string_view old = View(c.best->values.StrAt(0));
                        const std::string_view found = View(c.value->values.StrAt(0));
                        better = min ? found < old : old < found;
                    }
                    if (better) state.best_row = part.best_row;
                    break;
                }
            }
            break;
        case StateKind::COUNT:
        case StateKind::NOT_NUMERIC: break;
    }
    state.values += part.values;
}

// Starts, numbers and states go from the first range to the last, ends from the last to the first.
std::vector<WalkPoint> WindowWalk::Chain(SortedPiece& piece, const std::vector<RangeSum>& ranges) {
    Reset(piece, piece.Rows());
    std::vector<WalkPoint> points(ranges.size() + 1);
    for (WalkPoint& p : points) {
        p.groups.resize(groups_.size());
        p.calls.resize(calls_.size());
    }

    for (size_t r = 0; r < ranges.size(); ++r) {
        const RangeSum& range = ranges[r];
        WalkPoint& at = points[r];
        WalkPoint& after = points[r + 1];
        after.row = range.end;
        const bool new_partition = piece.StartsPartition(range.first);
        const bool starts_partition = range.groups[0].last > 0;
        for (size_t g = 0; g < groups_.size(); ++g) {
            const RangeSum::Group& sum = range.groups[g];
            const bool starts = piece.StartsTies(range.first, groups_[g].keys);
            const uint64_t number = new_partition ? 1 : at.groups[g].number + (starts ? 1 : 0);
            after.groups[g].start = sum.last > 0 ? sum.last : (starts ? range.first : at.groups[g].start);
            after.groups[g].number = (starts_partition ? 0 : number) + sum.count;
        }
        for (size_t i = 0; i < calls_.size(); ++i) {
            Call& c = calls_[i];
            const RangeSum::Call& sum = range.calls[i];
            CallState state = new_partition ? CallState{} : at.calls[i];
            Join(c, state, sum.head, range.first, range.groups[c.groups].next);
            at.calls[i] = state;
            if (starts_partition) state = CallState{};
            Join(c, state, sum.tail, sum.split, range.end);
            after.calls[i] = state;
        }
    }

    for (WalkPoint::Group& g : points.back().groups) g.end = piece.Rows();
    for (size_t r = ranges.size(); r-- > 0;) {
        const RangeSum& range = ranges[r];
        WalkPoint& at = points[r];
        const WalkPoint& after = points[r + 1];
        for (size_t g = 0; g < groups_.size(); ++g) {
            const RangeSum::Group& sum = range.groups[g];
            if (piece.StartsTies(range.first, groups_[g].keys)) {
                at.groups[g].end = range.first;
            } else {
                at.groups[g].end = sum.last > 0 ? sum.next : after.groups[g].end;
            }
        }
        for (size_t i = 0; i < calls_.size(); ++i) {
            if (!calls_[i].Adds()) continue;
            const uint64_t end = at.groups[calls_[i].groups].end;
            if (end > range.end) at.calls[i] = after.calls[i];
            at.calls[i].added = end;
        }
    }
    return points;
}

}  // namespace shilmandb::parallel
