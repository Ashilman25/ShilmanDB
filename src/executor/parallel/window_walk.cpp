#include "executor/parallel/window_walk.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <cassert>
#include <numeric>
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

// Every partition starts its calls' states over, so only the groups and readers are reset here.
void WindowWalk::Start(SortedPiece& piece) {
    piece_ = &piece;
    for (Groups& g : groups_) g.start = g.end = g.number = 0;
    for (Call& c : calls_) {
        for (std::optional<Reader>* r : {&c.value, &c.count, &c.best}) {
            if (*r) (*r)->held = 0;
        }
    }
}

void WindowWalk::Fill(size_t first, uint32_t n, Batch& out, size_t slot) {
    assert(piece_ != nullptr && first + n <= piece_->Rows() && "a batch past the piece's rows");
    strings_.Clear();
    for (Groups& g : groups_) Locate(g, first, n);
    for (Call& c : calls_) {
        Vector& values = out.slots[slot++];
        switch (c.spec.func) {
            case WindowFunc::ROW_NUMBER:
            case WindowFunc::RANK:
            case WindowFunc::DENSE_RANK:
            case WindowFunc::PERCENT_RANK:
            case WindowFunc::CUME_DIST: FillRanks(c, first, n, values); break;
            case WindowFunc::NTILE: FillNtile(c, first, n, values); break;
            case WindowFunc::LAG:
            case WindowFunc::LEAD: FillNeighbor(c, first, n, values, c.spec.flags_default ? &out.slots[slot++] : nullptr); break;
            case WindowFunc::FIRST_VALUE:
            case WindowFunc::LAST_VALUE:
            case WindowFunc::NTH_VALUE: FillFrameValue(c, first, n, values); break;
            case WindowFunc::AGGREGATE: FillAggregate(c, first, n, values); break;
        }
    }
}

// When ends are read, the last one found is where the next group starts.
void WindowWalk::Locate(Groups& g, size_t first, uint32_t n) {
    const std::vector<uint64_t>& partition_starts = groups_[0].starts;
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t row = first + i;
        if (g.reads_end ? row == g.end : piece_->StartsTies(row, g.keys)) {
            g.start = row;
            if (g.reads_end) {
                const uint64_t rows = piece_->Rows();
                for (g.end = row + 1; g.end < rows && !piece_->StartsTies(g.end, g.keys);) ++g.end;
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
    r.strings.Clear();
    piece_->Gather(r.column, rows_.data(), n, r.values, r.strings);
    r.first = first;
    r.held = n;
}

uint32_t WindowWalk::PlaceOf(Reader& r, uint64_t row) {
    if (!Holds(r, row)) Load(r, row, static_cast<uint32_t>(std::min<uint64_t>(kBatchSize, piece_->Rows() - row)));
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
            if (buckets <= 0) throw DatabaseException(sqlstate::kInvalidNtileArgument, "argument of ntile must be greater than zero");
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
void WindowWalk::FillNeighbor(Call& c, size_t first, uint32_t n, Vector& out, Vector* flag) {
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
    GatherPicked(c.spec.args[0], n, out);
}

// The default frame runs from the partition's first row to the row's last tie.
void WindowWalk::FillFrameValue(Call& c, size_t first, uint32_t n, Vector& out) {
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
    GatherPicked(c.spec.args[0], n, out);
}

template <typename Add, typename Write>
void WindowWalk::OverTies(Call& c, size_t first, uint32_t n, Add add, Write write) {
    const Groups& partition = groups_[0];
    const Groups& ties = groups_[c.groups];
    Reader& r = *c.value;
    
    for (uint32_t i = 0; i < n;) {
        const uint64_t row = first + i;
        const uint64_t end = ties.ends[i];
        if (row == partition.starts[i]) {
            c.added = row;
            c.values = 0;
            c.exact = 0;
            c.real = 0.0;
        }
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
        const auto m = static_cast<uint32_t>(std::min<uint64_t>(end - row, n - i));
        write(i, m);
        i += m;
    }
}

template <typename T>
void WindowWalk::FillExtreme(Call& c, size_t first, uint32_t n, const T* values, T& best, T* out, Vector& flags) {
    const bool min = c.kind == StateKind::MIN;
    OverTies(
        c, first, n,
        [&](uint32_t at) {
            if (c.values == 0 || (min ? ExtremeLess(values[at], best) : ExtremeLess(best, values[at]))) best = values[at];
        },
        [&](uint32_t i, uint32_t m) { WriteRun(flags, out, i, m, best, c.values == 0); });
}

// Nothing to do without a best yet, or when its bytes were kept already.
void WindowWalk::KeepBestText(Call& c) {
    if (c.values == 0 || !Holds(*c.value, c.best_row)) return;
    Load(*c.best, c.best_row, 1);
    c.best_text = c.best->values.StrAt(0);
}

// The answers are read by the best string's row; its bytes are only for comparing.
void WindowWalk::FillTextExtreme(Call& c, size_t first, uint32_t n, Vector& out) {
    const bool min = c.kind == StateKind::MIN;
    const Reader& r = *c.value;
    OverTies(
        c, first, n,
        [&](uint32_t at) {
            const StringRef x = r.values.StrAt(at);
            if (c.values > 0 && !(min ? View(x) < View(c.best_text) : View(c.best_text) < View(x))) return;
            c.best_row = r.first + at;
            c.best_text = x;
        },
        [&](uint32_t i, uint32_t m) {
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
        OverTies(c, first, n, [&](uint32_t at) { c.real += x[at]; }, [&](uint32_t i, uint32_t m) { WriteRun(out, o, i, m, value(), c.values == 0); });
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

}  // namespace shilmandb::parallel
