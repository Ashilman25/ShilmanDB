#include "executor/parallel/sorted_runs.hpp"
#include "common/exception.hpp"
#include "executor/parallel/sort.hpp"
#include "types/double_order.hpp"
#include <cassert>
#include <functional>
#include <iterator>
#include <numeric>

namespace shilmandb::parallel {

namespace {

// Set only by tests, while no sort runs; told what each merge holds.
std::function<void(const SortMergeState&)> test_merge_hook;

// -1, 0 or 1 using < alone, as Value does.
template <typename T>
int Order(const T& a, const T& b) {
    return a < b ? -1 : (b < a ? 1 : 0);
}

// Doubles as Value compares them, every NaN tied. Numbers that differ
// settle on < alone, so looking for a NaN costs them nothing.
int OrderDoubles(double a, double b) {
    if (a < b) return -1;
    if (b < a) return 1;
    return SameDouble(a, b) ? 0 : TotalOrder(a, b);
}

// True when x's row a or y's row b is NULL, their order in c:
// NULL ties NULL and comes after every value, NaN included.
bool EitherNull(const ColumnBuffer& x, uint32_t a, const ColumnBuffer& y, uint32_t b, int& c) {
    const bool x_null = BufferHasNulls(x) && x.nulls[a] != 0;
    const bool y_null = BufferHasNulls(y) && y.nulls[b] != 0;
    c = static_cast<int>(x_null) - static_cast<int>(y_null);
    return x_null || y_null;
}

// Row a of x against row b of y, as Value compares them.
// With kNulls, NULL comes after every value; without, no flag is read.
template <bool kNulls>
int CompareAt(const ColumnBuffer& x, uint32_t a, const ColumnBuffer& y, uint32_t b, const VType& t) {
    if constexpr (kNulls) {
        int c = 0;
        if (EitherNull(x, a, y, b, c)) return c;
    }
    switch (t.kind) {
        case Kind::STRING: {
            const int c = View(x.str[a]).compare(View(y.str[b]));  // unsigned bytes, then shorter first
            return (c > 0) - (c < 0);
        }
        case Kind::DOUBLE:
            return OrderDoubles(x.f64[a], y.f64[b]);
        case Kind::DECIMAL:
            return t.wide ? Order(x.i128[a], y.i128[b]) : Order(x.i64[a], y.i64[b]);
        case Kind::INTEGER:
        case Kind::DATE:
            return Order(x.i64[a], y.i64[b]);
    }
    return 0;
}

// CompareAt for breaking ties: doubles in a total order, so ties never keep input order.
template <bool kNulls>
int TieCompareAt(const ColumnBuffer& x, uint32_t a, const ColumnBuffer& y, uint32_t b, const VType& t) {
    if (t.kind != Kind::DOUBLE) return CompareAt<kNulls>(x, a, y, b, t);
    if constexpr (kNulls) {
        int c = 0;
        if (EitherNull(x, a, y, b, c)) return c;
    }
    return TotalOrder(x.f64[a], y.f64[b]);
}

// to = from's listed rows, in that order; strings still point where from's do.
// NULL flags come along when from keeps them.
void GatherRows(const ColumnBuffer& from, ValueArray a, const uint32_t* rows, size_t n, ColumnBuffer& to) {
    ClearBuffer(to);
    switch (a) {
        case ValueArray::I64:
            for (size_t i = 0; i < n; ++i) to.i64.push_back(from.i64[rows[i]]);
            break;
        case ValueArray::I128:
            for (size_t i = 0; i < n; ++i) to.i128.push_back(from.i128[rows[i]]);
            break;
        case ValueArray::F64:
            for (size_t i = 0; i < n; ++i) to.f64.push_back(from.f64[rows[i]]);
            break;
        case ValueArray::STR:
            for (size_t i = 0; i < n; ++i) to.str.push_back(from.str[rows[i]]);
            break;
    }
    if (BufferHasNulls(from)) {
        for (size_t i = 0; i < n; ++i) to.nulls.push_back(from.nulls[rows[i]]);
    }
}

// Sorts order by before, cut at the limit; partial_sort for a top n.
template <typename Before>
void SortRows(std::vector<uint32_t>& order, const std::optional<size_t>& limit, Before before) {
    if (limit && *limit < order.size()) {
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(*limit), order.end(), before);
        order.resize(*limit);
    } else {
        std::stable_sort(order.begin(), order.end(), before);
    }
}

// The type of each of the spec's keys.
std::vector<VType> KeyTypes(const SortSpec& spec) {
    std::vector<VType> types;
    for (const auto& key : spec.keys) types.push_back(key->Type());
    return types;
}

}  // namespace

SortLayout::SortLayout(std::vector<VType> keys, std::vector<bool> key_ascending, std::vector<bool> key_nulls_first, std::vector<VType> kept) : key_types(std::move(keys)), ascending(std::move(key_ascending)), nulls_first(std::move(key_nulls_first)), kept_types(std::move(kept)) {
    assert(key_types.size() == ascending.size() && "one direction per key");
    assert((nulls_first.empty() || nulls_first.size() == key_types.size()) && "one NULL order per key");
    if (nulls_first.empty()) std::transform(ascending.begin(), ascending.end(), std::back_inserter(nulls_first), [](bool asc) { return !asc; });
    for (const VType& t : key_types) arrays.push_back(ArrayOf(t));
    for (const VType& t : kept_types) arrays.push_back(ArrayOf(t));
    for (size_t c = 0; c < arrays.size(); ++c) {
        row_bytes += ArrayWidth(arrays[c]);
        if (c + 1 == key_types.size()) key_bytes = row_bytes;
        if (arrays[c] == ValueArray::STR) string_columns.push_back(c);
    }
    row_bytes += sizeof(uint32_t);
}

SortLayout::SortLayout(const SortSpec& spec) : SortLayout(KeyTypes(spec), spec.ascending, spec.nulls_first, spec.types) {
    assert(spec.columns.size() == spec.types.size() && "one type per kept column");
    if (spec.limit) limit = static_cast<size_t>(std::max<int64_t>(*spec.limit, 0));
    offset = spec.offset;
}

template <bool kNulls>
bool SortLayout::Before(const SortColumns& x, uint32_t a, const SortColumns& y, uint32_t b) const {
    for (size_t i = 0; i < key_types.size(); ++i) {
        if constexpr (kNulls) {
            int n = 0;
            if (EitherNull(x.keys[i], a, y.keys[i], b, n)) {
                if (n != 0) return (n > 0) == nulls_first[i];  // n > 0: only x is NULL
                continue;
            }
        }
        const int c = CompareAt<false>(x.keys[i], a, y.keys[i], b, key_types[i]);
        if (c != 0) return ascending[i] ? c < 0 : c > 0;
    }
    for (size_t k = 0; k < kept_types.size(); ++k) {
        const int c = TieCompareAt<kNulls>(x.kept[k], a, y.kept[k], b, kept_types[k]);
        if (c != 0) return c < 0;
    }
    return false;
}

// Built only here: in this file the comparisons above inline as the sort needs them to.
// Hidden, or macOS's linker sends each call through a stub.
template __attribute__((visibility("hidden"))) bool SortLayout::Before<false>(const SortColumns& x, uint32_t a, const SortColumns& y, uint32_t b) const;
template __attribute__((visibility("hidden"))) bool SortLayout::Before<true>(const SortColumns& x, uint32_t a, const SortColumns& y, uint32_t b) const;

void CheckSortRows(size_t rows) {
    if (rows > std::numeric_limits<uint32_t>::max()) throw DatabaseException(sqlstate::kProgramLimitExceeded, "the parallel executor can't sort more than 4294967295 rows");
}

std::vector<uint32_t> SortedOrder(const SortLayout& layout, const SortColumns& cols, size_t rows) {
    CheckSortRows(rows);
    std::vector<uint32_t> order(rows);
    std::iota(order.begin(), order.end(), 0u);
    return SortedOrder(layout, cols, std::move(order));
}

std::vector<uint32_t> SortedOrder(const SortLayout& layout, const SortColumns& cols, std::vector<uint32_t> rows) {
    if (layout.NullColumns(cols) > 0) {
        SortRows(rows, layout.limit, [&](uint32_t a, uint32_t b) { return layout.Before<true>(cols, a, cols, b); });
    } else {
        SortRows(rows, layout.limit, [&](uint32_t a, uint32_t b) { return layout.Before<false>(cols, a, cols, b); });
    }
    return rows;
}

// The sort is stable, so sampled rows alike in every column stay in the order they're kept.
RangeCuts CutsFrom(const SortLayout& layout, const std::vector<ColumnBuffer>& sample, const std::vector<RowPlace>& places, size_t ranges) {
    assert(ranges > 0 && ranges <= places.size() && "fewer sampled rows than ranges");
    const std::vector<uint32_t> order = SortedOrder(layout, layout.Columns(sample), places.size());
    std::vector<uint32_t> picked;
    RangeCuts cuts;
    for (size_t r = 1; r < ranges; ++r) {
        picked.push_back(order[r * order.size() / ranges]);
        cuts.places.push_back(places[picked.back()]);
    }

    cuts.rows.resize(sample.size());
    for (size_t c = 0; c < sample.size(); ++c) AppendRows(sample[c], layout.arrays[c], picked.data(), picked.size(), cuts.rows[c]);

    const SortColumns cols = layout.Columns(cuts.rows);
    const bool nulls = layout.NullColumns(cols) > 0;
    for (uint32_t c = 0; c < picked.size(); ++c) {
        const bool alike = c > 0 && !(nulls ? layout.Before<true>(cols, c - 1, cols, c) : layout.Before<false>(cols, c - 1, cols, c));
        cuts.alike_from.push_back(alike ? cuts.alike_from[c - 1] : c);
    }
    return cuts;
}

void FindRanges(const SortLayout& layout, const RangeCuts& cuts, const SortColumns& from, uint32_t store, const uint32_t* rows, size_t n, uint32_t* out) {
    const SortColumns cols = layout.Columns(cuts.rows);
    const auto count = static_cast<uint32_t>(cuts.places.size());
    // The first of cuts [low, high) that passes, or high; those after it pass too.
    const auto first_of = [](uint32_t low, uint32_t high, auto passes) {
        while (low < high) {
            const uint32_t mid = low + (high - low) / 2;
            if (passes(mid)) {
                high = mid;
            } else {
                low = mid + 1;
            }
        }
        return low;
    };
    
    const auto find = [&](auto before) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t row = rows[i];
            uint32_t range = first_of(0, count, [&](uint32_t c) { return before(from, row, cols, c); });
            // The cuts just passed may be alike with the row: then where they're kept decides.
            if (range > 0 && !before(cols, range - 1, from, row)) {
                range = first_of(cuts.alike_from[range - 1], range, [&](uint32_t c) {
                    const RowPlace& p = cuts.places[c];
                    return store != p.store ? store < p.store : row < p.row;
                });
            }
            out[i] = range;
        }
    };
    if (layout.NullColumns(from) + layout.NullColumns(cols) > 0) {
        find([&layout](const SortColumns& x, uint32_t a, const SortColumns& y, uint32_t b) { return layout.Before<true>(x, a, y, b); });
    } else {
        find([&layout](const SortColumns& x, uint32_t a, const SortColumns& y, uint32_t b) { return layout.Before<false>(x, a, y, b); });
    }
}

size_t RunsThatFit(const std::vector<const Run*>& runs, size_t first, size_t room, size_t most) {
    size_t n = 0;
    for (size_t bytes = 0; first + n < runs.size() && n < most; ++n) {
        const size_t slot = SlotBytes(*runs[first + n]);
        if (n >= 2 && bytes + slot > room) break;
        bytes += slot;
    }
    return n;
}

Run WriteRunBlocks(const SortLayout& layout, const SortColumns& cols, const std::vector<uint32_t>& order, TempFile& file) {
    std::vector<ColumnBuffer> block(layout.arrays.size());
    std::vector<const ColumnBuffer*> parts;
    for (const ColumnBuffer& b : block) parts.push_back(&b);
    Run run;
    run.file = &file;
    const size_t null_columns = layout.NullColumns(cols);

    for (size_t at = 0; at < order.size();) {
        size_t end = at;
        size_t bytes = 0;
        for (; end < order.size(); ++end) {
            const size_t row = layout.RowBytes(cols, order[end], null_columns);
            if (end > at && bytes + row > kRunBlockBytes) break;
            bytes += row;
        }
        for (size_t c = 0; c < block.size(); ++c) GatherRows(cols[c], layout.arrays[c], order.data() + at, end - at, block[c]);
        run.Add(RunBlock{file.WriteBlock(parts, layout.arrays, 0, end - at), static_cast<uint32_t>(end - at)}, bytes);
        at = end;
    }
    return run;
}

RunMerge::RunMerge(const SortLayout& layout, const std::vector<const Run*>& runs, size_t counted) : layout_(layout), cursors_(runs.size()), counted_(counted) {
    for (size_t i = 0; i < runs.size(); ++i) {
        Cursor& c = cursors_[i];
        c.run = runs[i];
        c.block.resize(layout_.arrays.size());
        if (c.run->blocks.empty()) continue;
        Load(c);
        heap_.push_back(static_cast<uint32_t>(i));
    }
    WithOrder([this](auto after) { std::make_heap(heap_.begin(), heap_.end(), after); });
    Report();
}

void RunMerge::Next(size_t max_rows, size_t max_bytes, std::vector<Pick>& picks) {
    Refill();
    picks.clear();
    // Nothing loads or drops inside the loop, so one order holds for the whole call.
    WithOrder([&](auto after) { NextWith(max_rows, max_bytes, picks, after); });
}

void RunMerge::Load(Cursor& c) {
    for (ColumnBuffer& b : c.block) ClearBuffer(b);
    c.arena.Clear();
    loaded_ -= std::exchange(c.bytes, 0);
    const RunBlock& block = c.run->blocks[c.next_block++];
    uint64_t offset = block.offset;

    if (!c.run->file->ReadBlock(&offset, c.block, layout_.arrays, c.arena)) {
        assert(false && "a run block offset past the file's end");
        throw DatabaseException(sqlstate::kDataCorrupted, "damaged temp file: a run block past the file's end");
    }
    c.row = 0;
    c.rows = block.rows;
    c.bytes = c.rows * layout_.row_bytes + c.arena.BytesUsed() + NullFlagBytes(c.block);
    loaded_ += c.bytes;
    SetNullColumns(c, layout_.NullColumns(layout_.Columns(c.block)));
}

void RunMerge::Drop(Cursor& c) {
    c.block = std::vector<ColumnBuffer>();
    c.arena = StringArena();
    loaded_ -= std::exchange(c.bytes, 0);
    SetNullColumns(c, 0);
}

void RunMerge::Refill() {
    for (const uint32_t id : exhausted_) {
        Cursor& c = cursors_[id];
        if (c.next_block == c.run->blocks.size()) {
            Drop(c);
            continue;
        }
        Load(c);
        heap_.push_back(id);
        WithOrder([this](auto after) { std::push_heap(heap_.begin(), heap_.end(), after); });
    }
    exhausted_.clear();
    Report();
}

void RunMerge::Report() const {
    assert((cursors_.size() <= 2 || loaded_ <= counted_) && "a merge's blocks outgrew their slots");
    if (test_merge_hook) test_merge_hook(SortMergeState{cursors_.size(), loaded_, counted_});
}

void GatherPicks(const RunMerge& merge, size_t c, const std::vector<Pick>& picks, Vector& out) {
    const size_t n = picks.size();
    out.ClearNulls();
    if (merge.HasNulls(c)) {
        uint8_t* flags = out.MutableNulls();
        for (size_t i = 0; i < n; ++i) flags[i] = merge.IsNull(picks[i], c) ? 1 : 0;
    }
    switch (ArrayOf(out.Type())) {
        case ValueArray::STR: {
            out.SetDictionary(nullptr);
            StringRef* o = out.Str();
            for (size_t i = 0; i < n; ++i) o[i] = merge.Column(picks[i].cursor, c).str[picks[i].row];
            break;
        }
        case ValueArray::F64: {
            double* o = out.F64();
            for (size_t i = 0; i < n; ++i) o[i] = merge.Column(picks[i].cursor, c).f64[picks[i].row];
            break;
        }
        case ValueArray::I128: {
            __int128* o = out.I128();
            for (size_t i = 0; i < n; ++i) o[i] = merge.Column(picks[i].cursor, c).i128[picks[i].row];
            break;
        }
        case ValueArray::I64: {
            int64_t* o = out.I64();
            for (size_t i = 0; i < n; ++i) o[i] = merge.Column(picks[i].cursor, c).i64[picks[i].row];
            break;
        }
    }
}

void GatherPicks(const RunMerge& merge, size_t c, ValueArray a, const std::vector<Pick>& picks, ColumnBuffer& to) {
    ClearBuffer(to);
    const auto copy = [&](auto member) {
        auto& out = to.*member;
        for (const Pick& p : picks) out.push_back((merge.Column(p.cursor, c).*member)[p.row]);
    };
    switch (a) {
        case ValueArray::I64: copy(&ColumnBuffer::i64); break;
        case ValueArray::I128: copy(&ColumnBuffer::i128); break;
        case ValueArray::F64: copy(&ColumnBuffer::f64); break;
        case ValueArray::STR: copy(&ColumnBuffer::str); break;
    }
    if (merge.HasNulls(c)) {
        for (const Pick& p : picks) to.nulls.push_back(merge.IsNull(p, c) ? 1 : 0);
    }
}

std::unique_ptr<MergedRuns> MergeOnce(const SortLayout& layout, const std::vector<const Run*>& runs, size_t room, size_t fan_in, const SpillPlace& place) {
    assert(fan_in >= 2 && "a merge reads at least two runs");
    room -= std::min(room, kRunBlockBytes);
    const size_t most = std::max<size_t>(2, fan_in - 1);

    auto pass = std::make_unique<MergedRuns>();
    pass->file = place.Open();
    
    std::vector<ColumnBuffer> block(layout.arrays.size());
    std::vector<const ColumnBuffer*> parts;
    for (const ColumnBuffer& b : block) parts.push_back(&b);
    std::vector<Pick> picks;

    for (size_t first = 0; first < runs.size();) {
        size_t n = RunsThatFit(runs, first, room, most);
        // Two runs make a better last group than one, when they fit.
        if (n > 2 && runs.size() - first - n == 1 && SlotBytes(*runs[first + n - 1]) + SlotBytes(*runs.back()) <= room) --n;
        const auto begin = runs.begin() + static_cast<std::ptrdiff_t>(first);
        RunMerge merge(layout, std::vector<const Run*>(begin, begin + static_cast<std::ptrdiff_t>(n)), room);
        first += n;

        Run run;
        run.file = pass->file.get();
        // A top n's run needs only its first n rows.
        for (size_t left = layout.limit.value_or(std::numeric_limits<size_t>::max()); left > 0; left -= picks.size()) {
            merge.Next(left, kRunBlockBytes, picks);
            if (picks.empty()) break;
            const size_t rows = picks.size();
            for (size_t c = 0; c < block.size(); ++c) GatherPicks(merge, c, layout.arrays[c], picks, block[c]);
            const uint64_t offset = pass->file->WriteBlock(parts, layout.arrays, 0, rows);
            run.Add(RunBlock{offset, static_cast<uint32_t>(rows)}, layout.BlockBytes(block, rows));
        }
        pass->runs.push_back(std::move(run));
    }
    pass->file->FinishWriting();
    return pass;
}

// Called by merges on whatever worker runs them.
void SetSortMergeHookForTest(std::function<void(const SortMergeState&)> hook) {
    test_merge_hook = std::move(hook);
}

}  // namespace shilmandb::parallel
