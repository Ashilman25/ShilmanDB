#include "executor/parallel/disk_piece.hpp"
#include "common/exception.hpp"
#include "executor/parallel/memory_budget.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

namespace shilmandb::parallel {

namespace {

// Rows in a block of marks: 64 KiB.
constexpr size_t kMarkRows = 16384;

// Marks each sorted row whose key differs from the row before's; NULL equals only NULL.
// Doubles were folded, so equal keys are equal numbers or both NaN.
void MarkChanges(const ColumnBuffer& key, const VType& type, const std::vector<uint32_t>& order, uint32_t mark, std::vector<uint32_t>& marks) {
    // Marks where same(a, b) is false for two neighbours that aren't NULL.
    const auto compare = [&](auto same) {
        for (size_t i = 1; i < order.size(); ++i) {
            const uint32_t a = order[i - 1];
            const uint32_t b = order[i];
            if (BufferHasNulls(key) && (key.nulls[a] != 0 || key.nulls[b] != 0)) {
                if (key.nulls[a] != key.nulls[b]) marks[i] = mark;
            } else if (!same(a, b)) {
                marks[i] = mark;
            }
        }
    };
    
    switch (ArrayOf(type)) {
        case ValueArray::I64: compare([&](uint32_t a, uint32_t b) { return key.i64[a] == key.i64[b]; }); break;
        case ValueArray::I128: compare([&](uint32_t a, uint32_t b) { return key.i128[a] == key.i128[b]; }); break;
        case ValueArray::F64: compare([&](uint32_t a, uint32_t b) { return key.f64[a] == key.f64[b] || (std::isnan(key.f64[a]) && std::isnan(key.f64[b])); }); break;
        case ValueArray::STR: compare([&](uint32_t a, uint32_t b) { return View(key.str[a]) == View(key.str[b]); }); break;
    }
}

}  // namespace

// From the last key to the first, so a row ends up with the first one that changed.
std::vector<uint32_t> MarksOf(const SortLayout& layout, const std::vector<ColumnBuffer>& keys, const std::vector<uint32_t>& order) {
    std::vector<uint32_t> marks(order.size(), static_cast<uint32_t>(keys.size()));
    for (size_t k = keys.size(); k-- > 0;) MarkChanges(keys[k], layout.key_types[k], order, static_cast<uint32_t>(k), marks);
    if (!marks.empty()) marks[0] = 0;
    return marks;
}

size_t GrowUpTo(MemoryReservation& reservation, size_t want) {
    size_t got = 0;
    while (got < want) {
        const size_t step = std::min(kRunBlockBytes, want - got);
        if (!reservation.Grow(step)) break;
        got += step;
    }
    return got;
}

const std::vector<ColumnBuffer>& BlockCache::At(size_t number) {
    Place& place = places_[number];
    if (place.held) {
        loaded_.splice(loaded_.begin(), loaded_, place.at);
        return loaded_.front().columns;
    }
    while (!loaded_.empty() && held_ + place.bytes > room_) {
        Place& last = places_[loaded_.back().number];
        held_ -= last.bytes;
        last.held = false;
        loaded_.pop_back();
    }

    Loaded& block = loaded_.emplace_front();
    block.number = number;
    place.held = true;
    place.at = loaded_.begin();

    held_ += place.bytes;
    uint64_t offset = place.offset;
    if (!file_.ReadBlock(&offset, block.columns, arrays_, block.strings)) throw DatabaseException(sqlstate::kDataCorrupted, "damaged temp file: a run block past the file's end");
    reads_.fetch_add(1, std::memory_order_relaxed);
    return block.columns;
}

// The row before a block's first may sit in a run block the merge has dropped, so its keys are copied.
DiskPiece::DiskPiece(const SortLayout& layout, size_t partition_keys, const std::vector<const Run*>& runs, size_t counted, const SpillPlace& place, size_t block_rows, std::atomic<size_t>& reads) : file_(place.Open()), partition_keys_(partition_keys), kept_(layout.arrays.begin() + static_cast<std::ptrdiff_t>(layout.key_types.size()), layout.arrays.end()), mark_rows_(block_rows != 0 ? block_rows : kMarkRows), rows_(*file_, kept_, reads), marks_(*file_, {ValueArray::I64}, reads), turn_(kBatchSize), first_(kBatchSize), lengths_(kBatchSize) {
    const size_t key_count = layout.key_types.size();
    RunMerge merge(layout, runs, counted);
    std::vector<Pick> picks;
    std::vector<ColumnBuffer> keys(key_count);
    std::vector<ColumnBuffer> kept(kept_.size());
    std::vector<ColumnBuffer> last(key_count);  // the keys of the last row written
    StringArena last_strings;
    std::vector<uint32_t> order;
    std::vector<uint32_t> waiting;  // marks not written yet

    for (;;) {
        merge.Next(block_rows != 0 ? block_rows : kBatchSize, kPieceBlockBytes, picks);
        if (picks.empty()) break;
        const auto n = static_cast<uint32_t>(picks.size());
        const bool follows = Rows() > 0;
        const uint32_t first = 0;
        for (size_t k = 0; k < key_count; ++k) {
            GatherPicks(merge, k, layout.arrays[k], picks, keys[k]);
            if (follows) AppendRows(last[k], layout.arrays[k], &first, 1, keys[k]);  // as row n, compared first
        }

        order.assign(follows ? 1 : 0, n);
        order.resize(order.size() + n);
        std::iota(order.end() - n, order.end(), 0u);
        const std::vector<uint32_t> marks = MarksOf(layout, keys, order);
        waiting.insert(waiting.end(), marks.end() - n, marks.end());

        // keys' strings are the merge's or last's, so last goes only after they're compared.
        last = std::vector<ColumnBuffer>(key_count);
        last_strings.Clear();
        const uint32_t end = n - 1;
        for (size_t k = 0; k < key_count; ++k) CopyRows(keys[k], layout.arrays[k], &end, 1, last[k], last_strings);

        for (size_t c = 0; c < kept.size(); ++c) GatherPicks(merge, key_count + c, kept_[c], picks, kept[c]);
        WriteRows(layout, kept, n);
        while (waiting.size() >= mark_rows_) WriteMarks(waiting, mark_rows_);
    }
    if (!waiting.empty()) WriteMarks(waiting, waiting.size());
    file_->FinishWriting();
}

void DiskPiece::WriteRows(const SortLayout& layout, const std::vector<ColumnBuffer>& block, size_t rows) {
    std::vector<const ColumnBuffer*> columns;
    for (const ColumnBuffer& b : block) columns.push_back(&b);
    Strings strings{0, 0};
    for (size_t r = 0; r < rows; ++r) {
        size_t bytes = 0;
        for (size_t c = 0; c < block.size(); ++c) bytes += kept_[c] == ValueArray::STR ? block[c].str[r].size : 0;
        strings.all += bytes;
        strings.longest = std::max(strings.longest, bytes);
    }

    // An arena takes whole blocks of memory, which count beside blocks as small as these.
    const size_t arena = (strings.all + StringArena::kBlockSize - 1) / StringArena::kBlockSize * StringArena::kBlockSize;
    const size_t bytes = rows * (layout.row_bytes - layout.key_bytes - sizeof(uint32_t)) + arena + NullFlagBytes(block);
    rows_.Add(file_->WriteBlock(columns, kept_, 0, rows), bytes);
    firsts_.push_back(firsts_.back() + rows);
    strings_.push_back(strings);
    longest_ = std::max(longest_, strings.longest);
    biggest_ = std::max(biggest_, bytes);
}

// Two marks to a 64-bit value.
void DiskPiece::WriteMarks(std::vector<uint32_t>& waiting, size_t rows) {
    ColumnBuffer packed;
    packed.i64.resize((rows + 1) / 2);
    std::memcpy(packed.i64.data(), waiting.data(), rows * sizeof(uint32_t));
    waiting.erase(waiting.begin(), waiting.begin() + static_cast<std::ptrdiff_t>(rows));
    marks_.Add(file_->WriteBlock({&packed}, {ValueArray::I64}, 0, packed.i64.size()), packed.i64.size() * sizeof(int64_t));
}

// Each place may ask for a run block's worth of rows on either side. A batch stops at half of what
// the blocks get (Stretch), so the same rows moved by a lag still fit, and every call that reads there shares them.
void DiskPiece::TakeRoom(MemoryReservation& reservation, size_t places, size_t string_reads) {
    reservation_ = &reservation;
    const size_t lists = rows_.ListBytes() + marks_.ListBytes() + firsts_.size() * sizeof(uint64_t) + strings_.size() * sizeof(Strings);
    const size_t each = kRunBlockBytes + 2 * longest_;  // a read stops at a block's worth, and its first and last row may be the longest
    const size_t strings = longest_ > 0 ? string_reads * each : 0;
    size_t room = GrowUpTo(reservation, lists + kRunBlockBytes + strings + (2 * places + 2) * std::max(biggest_, kRunBlockBytes));
    room -= std::min(room, lists);
    const auto take = [&room](size_t most) {
        const size_t taken = std::min(room, most);
        room -= taken;
        return taken;
    };

    marks_.SetRoom(take(std::min(kRunBlockBytes, room / 8)));
    const size_t counted = take(std::min(strings, room / 2));
    if (string_reads > 0) {
        const size_t share = counted / string_reads;
        read_bytes_ = std::max(share - std::min(share, 2 * longest_), kRunBlockBytes / 2 / string_reads);
    }
    rows_.SetRoom(std::max(room, kRunBlockBytes));
}

bool DiskPiece::StartsTies(size_t row, size_t order_keys) {
    if (row == 0) return true;
    if (row - first_marked_ >= marked_) {  // a row before the first wraps far past them
        const size_t number = row / mark_rows_;
        first_marked_ = number * mark_rows_;
        marked_ = 0;  // stays so if the read fails
        mark_ = reinterpret_cast<const char*>(marks_.At(number)[0].i64.data());
        marked_ = std::min<uint64_t>(mark_rows_, Rows() - first_marked_);
    }

    uint32_t mark = 0;
    std::memcpy(&mark, mark_ + (row - first_marked_) * sizeof(mark), sizeof(mark));
    return mark < partition_keys_ + order_keys;
}

void DiskPiece::Order(const uint64_t* rows, uint32_t n) {
    std::iota(turn_.begin(), turn_.begin() + n, 0u);
    if (std::is_sorted(rows, rows + n)) return;
    // A distance of its own for each row: they reach the same blocks for many batches, so more of them stay.
    if (!scattered_) rows_.SetRoom(rows_.Room() + GrowUpTo(*reservation_, kWorkerMinimumBytes));
    scattered_ = true;
    std::sort(turn_.begin(), turn_.begin() + n, [rows](uint32_t a, uint32_t b) { return rows[a] != rows[b] ? rows[a] < rows[b] : a < b; });
}

template <typename Fn>
void DiskPiece::EachBlock(const uint64_t* rows, uint32_t n, Fn fn) {
    Order(rows, n);
    for (uint32_t from = 0; from < n;) {
        const size_t block = BlockOf(rows[turn_[from]]);
        uint32_t to = from + 1;
        while (to < n && rows[turn_[to]] < firsts_[block + 1]) ++to;
        if (rows_.Held(block)) {
            fn(block, from, to);
        } else {
            later_.push_back(Turns{block, from, to});
        }
        from = to;
    }
    for (const Turns& t : later_) fn(t.block, t.from, t.to);
    later_.clear();
}

uint32_t DiskPiece::Stretch(const uint64_t* rows, uint32_t n, bool texts) {
    const uint64_t end = rows[0] + n;
    size_t block = BlockOf(rows[0]);
    size_t bytes = rows_.Bytes(block);

    while (firsts_[block + 1] < end && bytes + rows_.Bytes(block + 1) <= rows_.Room() / 2) bytes += rows_.Bytes(++block);
    n = static_cast<uint32_t>(std::min(end, firsts_[block + 1]) - rows[0]);
    return texts ? AtOnce(rows, n) : n;
}

// A row's text is copied once however many answers it is, so only its first counts. Mostly the blocks' longest rows
// are short enough, and nothing is read. Else the rows' own strings are added up, of about twice as many as should fit.
uint32_t DiskPiece::AtOnce(const uint64_t* rows, uint32_t n) {
    if (longest_ == 0) return n;
    Order(rows, n);
    for (uint32_t t = 0; t < n; ++t) first_[turn_[t]] = t == 0 || rows[turn_[t]] != rows[turn_[t - 1]] ? 1 : 0;

    size_t most = 0;
    size_t expected = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (first_[i] == 0) continue;
        if (expected > 2 * read_bytes_) {
            n = i;
            break;
        }
        const size_t b = BlockOf(rows[i]);
        most += strings_[b].longest;
        expected += strings_[b].all / (firsts_[b + 1] - firsts_[b]);
    }
    if (most <= read_bytes_) return n;

    EachBlock(rows, n, [&](size_t block, uint32_t from, uint32_t to) {
        const std::vector<ColumnBuffer>& in = rows_.At(block);
        std::for_each(turn_.begin() + from, turn_.begin() + to, [&](uint32_t i) { lengths_[i] = 0; });
        for (size_t c = 0; c < in.size(); ++c) {
            if (kept_[c] != ValueArray::STR) continue;
            for (uint32_t t = from; t < to; ++t) lengths_[turn_[t]] += in[c].str[rows[turn_[t]] - firsts_[block]].size;
        }
    });

    size_t bytes = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (first_[i] == 0) continue;
        bytes += lengths_[i];
        if (i > 0 && bytes > read_bytes_) return i;
    }
    return n;
}

void DiskPiece::Gather(size_t column, const uint64_t* rows, uint32_t n, Vector& out, StringArena& strings) {
    out.ClearNulls();
    if (kept_[column] == ValueArray::STR) out.SetDictionary(nullptr);
    EachBlock(rows, n, [&](size_t block, uint32_t from, uint32_t to) {
        const uint64_t first = firsts_[block];
        const ColumnBuffer& in = rows_.At(block)[column];
        const auto copy = [&](const auto& values, auto* o) {
            for (uint32_t i = from; i < to; ++i) o[turn_[i]] = values[rows[turn_[i]] - first];
        };
        
        switch (kept_[column]) {
            case ValueArray::I64: copy(in.i64, out.I64()); break;
            case ValueArray::I128: copy(in.i128, out.I128()); break;
            case ValueArray::F64: copy(in.f64, out.F64()); break;
            case ValueArray::STR: {
                StringRef* o = out.Str();
                for (uint32_t i = from; i < to; ++i) {
                    const bool again = i > from && rows[turn_[i]] == rows[turn_[i - 1]];
                    o[turn_[i]] = again ? o[turn_[i - 1]] : strings.Copy(View(in.str[rows[turn_[i]] - first]));
                }
                break;
            }
        }
        if (BufferHasNulls(in)) copy(in.nulls, out.MutableNulls());
    });
}

size_t DiskPiece::BlockOf(uint64_t row) {
    assert(row < Rows() && "a row past the piece's last");
    if (row < firsts_[block_] || row >= firsts_[block_ + 1]) block_ = static_cast<size_t>(std::upper_bound(firsts_.begin(), firsts_.end(), row) - firsts_.begin()) - 1;
    return block_;
}

}  // namespace shilmandb::parallel
