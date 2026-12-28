#include "executor/parallel/hash_join.hpp"
#include "common/exception.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/column_buffer.hpp"
#include "executor/parallel/decimal.hpp"
#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/spill_partitions.hpp"
#include "executor/parallel/temp_file.hpp"
#include "storage/columnar/string_arena.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>

namespace shilmandb::parallel {

namespace {

using detail::DoubleBits;
using detail::FoldKey;
using detail::HashBytes;
using detail::WideBits;

// Build rows one table may hold; ids are 32 bits and 0 ends a chain.
constexpr size_t kMaxBuildRows = std::numeric_limits<uint32_t>::max() - 1;

// The most partitions a build splits into.
constexpr size_t kMaxJoinPartitions = 1024;

//  Keys

// The form both sides' keys meet in.
enum class KeyForm : uint8_t { I64, I128, F64, STR };

// How one side's key values become the shared form.
struct KeyRule {
    KeyForm form{KeyForm::I64};
    VType from;         // this side's key type
    uint8_t scale{0};   // I128 only: the scale both sides take
};

// A kind's name, for error messages.
const char* KindName(Kind kind) {
    switch (kind) {
        case Kind::INTEGER: return "INTEGER";
        case Kind::DATE: return "DATE";
        case Kind::DECIMAL: return "DECIMAL";
        case Kind::DOUBLE: return "DOUBLE";
        case Kind::STRING: return "STRING";
    }
    return "UNKNOWN";
}

// Integers are decimals of scale 0.
bool IsExactNumber(const VType& t) {
    return t.kind == Kind::INTEGER || t.kind == Kind::DECIMAL;
}

// A decimal's scale, 0 for an integer.
uint8_t ScaleOf(const VType& t) {
    return t.kind == Kind::DECIMAL ? t.scale : 0;
}

// Where two key types meet, by kind, scale and width; never by result type.
std::pair<KeyRule, KeyRule> KeyRules(const VType& left, const VType& right) {
    KeyRule l{KeyForm::I64, left, 0};
    KeyRule r{KeyForm::I64, right, 0};
    const auto set = [&](KeyForm form, uint8_t scale) {
        l.form = r.form = form;
        l.scale = r.scale = scale;
    };
    const bool numbers = (IsExactNumber(left) || left.kind == Kind::DOUBLE) && (IsExactNumber(right) || right.kind == Kind::DOUBLE);
    if (left.kind == Kind::STRING && right.kind == Kind::STRING) {
        set(KeyForm::STR, 0);
    } else if (left.kind == Kind::DATE && right.kind == Kind::DATE) {
        set(KeyForm::I64, 0);
    } else if (numbers && (left.kind == Kind::DOUBLE || right.kind == Kind::DOUBLE)) {
        set(KeyForm::F64, 0);
    } else if (numbers) {
        // Same scale and both 64-bit stays as is; anything else meets exactly in 128 bits.
        const bool as_is = ScaleOf(left) == ScaleOf(right) && !left.wide && !right.wide;
        set(as_is ? KeyForm::I64 : KeyForm::I128, std::max(ScaleOf(left), ScaleOf(right)));
    } else {
        throw DatabaseException(sqlstate::kUndefinedFunction, std::string("the parallel executor can't join keys of types ") + KindName(left.kind) + " and " + KindName(right.kind));
    }
    return {l, r};
}

// One batch's keys in the shared form, with their hashes, by active position.
struct BatchKeys {
    std::vector<int64_t> i64;
    std::vector<__int128> i128;
    std::vector<double> f64;
    std::vector<StringRef> str;
    std::vector<uint64_t> hashes;
    std::vector<uint8_t> valid;  // 0: the key equals nothing (NULL, a NaN, or past 38 digits once rescaled)
    bool all_valid{true};
    std::vector<uint8_t> diverted;  // 1: the row went to disk for the spill phase
    bool any_diverted{false};
    std::vector<uint64_t> entry_hashes;  // a string key's dictionary entries, hashed
    const uint8_t* nulls{nullptr};       // the key vector's NULL flags, or null when it has none
    const Selection* sel{nullptr};       // the batch's selection the keys were read through
    bool null_safe{false};               // NULL meets NULL and NaN meets NaN, so every such key is valid

    // Room for a batch in the form's array.
    explicit BatchKeys(KeyForm form, bool safe = false) : hashes(kBatchSize), valid(kBatchSize, 1), diverted(kBatchSize, 0), null_safe(safe) {
        switch (form) {
            case KeyForm::I64: i64.resize(kBatchSize); break;
            case KeyForm::I128: i128.resize(kBatchSize); break;
            case KeyForm::F64: f64.resize(kBatchSize); break;
            case KeyForm::STR: str.resize(kBatchSize); break;
        }
    }

    // True when active row k's key can match.
    [[nodiscard]] bool Valid(uint32_t k) const { return all_valid || valid[k] != 0; }

    // True when active row k went to disk, so the in-memory walk skips it.
    [[nodiscard]] bool Diverted(uint32_t k) const { return any_diverted && diverted[k] != 0; }

    // True when active row k's key is NULL; a NaN or too-wide key isn't.
    [[nodiscard]] bool IsNull(uint32_t k) const { return nulls != nullptr && nulls[(*sel)[k]] != 0; }

    // How many of the first n keys are NULL.
    [[nodiscard]] uint64_t NullCount(uint32_t n) const {
        uint64_t count = 0;
        for (uint32_t k = 0; nulls != nullptr && k < n; ++k) count += IsNull(k) ? 1 : 0;
        return count;
    }
};

// Row i of v as a double, the way the columnar scan shows a decimal.
double AsDouble(const Vector& v, uint32_t i) {
    switch (v.Type().kind) {
        case Kind::DOUBLE: return v.F64()[i];
        case Kind::DECIMAL: return v.Type().wide ? DecimalToDouble(v.I128()[i], v.Type().scale) : DecimalToDouble(v.I64()[i], v.Type().scale);
        default: return static_cast<double>(v.I64()[i]);
    }
}

// The hash a NULL key gets; never looked up, as a NULL key matches nothing.
constexpr uint64_t kNullKeyHash = 0;

// The hash a NULL-safe NULL key gets, which every NULL key shares, as group keys do.
constexpr uint64_t kNullSafeKeyHash = FoldKey(0, detail::kNullKeyBits);

// A NULL string key's placeholder.
constexpr StringRef kNullKey{"", 0};

// Moves v's active rows into the rule's form, hashed; position k is active row k.
// A small dictionary's entries are hashed once each. With kNulls, a NULL row gets a
// placeholder and kNullKeyHash and is marked not valid; its value is never read.
// With kNullSafe, a NULL row stays valid with kNullSafeKeyHash, and so does a NaN.
template <bool kNulls, bool kNullSafe>
void NormalizeRows(const Vector& v, const uint8_t* nulls, const Selection& sel, uint32_t n, const KeyRule& rule, BatchKeys& out) {
    out.all_valid = true;
    if constexpr (kNulls && !kNullSafe) {
        for (uint32_t k = 0; k < n; ++k) {
            out.valid[k] = nulls[sel[k]] != 0 ? 0 : 1;
            out.all_valid = out.all_valid && out.valid[k] != 0;
        }
    }
    // True for a NULL row, after writing its placeholder hash; called only with kNulls.
    const auto null_row = [&out, nulls, &sel](uint32_t k) {
        if constexpr (kNullSafe) {
            if (nulls[sel[k]] == 0) return false;
            out.valid[k] = 1;
            out.hashes[k] = kNullSafeKeyHash;
            return true;
        } else {
            (void)nulls;
            (void)sel;
            if (out.valid[k] != 0) return false;
            out.hashes[k] = kNullKeyHash;
            return true;
        }
    };
    switch (rule.form) {
        case KeyForm::I64: {
            const int64_t* a = v.I64();
            for (uint32_t k = 0; k < n; ++k) {
                if (kNulls && null_row(k)) {
                    out.i64[k] = 0;
                    continue;
                }
                out.i64[k] = a[sel[k]];
                out.hashes[k] = FoldKey(0, static_cast<uint64_t>(out.i64[k]));
            }
            break;
        }
        case KeyForm::I128: {
            const __int128 factor = Pow10(static_cast<uint8_t>(rule.scale - ScaleOf(rule.from)));
            const bool wide = ArrayOf(rule.from) == ValueArray::I128;
            for (uint32_t k = 0; k < n; ++k) {
                if (kNulls && null_row(k)) {
                    out.i128[k] = 0;
                    continue;
                }
                const __int128 x = wide ? v.I128()[sel[k]] : v.I64()[sel[k]];
                __int128 y = 0;
                const bool fits = !detail::MulOverflow128(x, factor, &y) && detail::FitsDecimal(y);
                out.i128[k] = fits ? y : 0;
                out.valid[k] = fits ? 1 : 0;
                out.all_valid = out.all_valid && fits;
                out.hashes[k] = FoldKey(0, WideBits(out.i128[k]));
            }
            break;
        }
        case KeyForm::F64:
            for (uint32_t k = 0; k < n; ++k) {
                if (kNulls && null_row(k)) {
                    out.f64[k] = 0.0;
                    continue;
                }
                const double d = AsDouble(v, sel[k]);
                const bool number = kNullSafe || !std::isnan(d);
                out.f64[k] = d;
                out.valid[k] = number ? 1 : 0;
                out.all_valid = out.all_valid && number;
                out.hashes[k] = FoldKey(0, DoubleBits(d));
            }
            break;
        case KeyForm::STR:
            // A coded NULL's code 0 is a real entry, so it's never looked up.
            if (detail::HashEntries(v, n, out.entry_hashes)) {
                for (uint64_t& h : out.entry_hashes) h = FoldKey(0, h);
                const uint32_t* codes = v.Codes();
                for (uint32_t k = 0; k < n; ++k) {
                    if (kNulls && null_row(k)) {
                        out.str[k] = kNullKey;
                        continue;
                    }
                    out.str[k] = v.StrAt(sel[k]);
                    out.hashes[k] = out.entry_hashes[codes[sel[k]]];
                }
                break;
            }
            for (uint32_t k = 0; k < n; ++k) {
                if (kNulls && null_row(k)) {
                    out.str[k] = kNullKey;
                    continue;
                }
                out.str[k] = v.StrAt(sel[k]);
                out.hashes[k] = FoldKey(0, HashBytes(View(out.str[k])));
            }
            break;
    }
}

// The same, with the NULL-aware loops only while v's NULL array is in use.
// Decided once per batch; a new batch has no diverted rows yet.
void Normalize(const Vector& v, const Selection& sel, uint32_t n, const KeyRule& rule, BatchKeys& out) {
    out.any_diverted = false;
    const uint8_t* nulls = v.Nulls();
    out.nulls = nulls;
    out.sel = &sel;
    if (out.null_safe) {
        if (nulls == nullptr) {
            NormalizeRows<false, true>(v, nullptr, sel, n, rule, out);
        } else {
            NormalizeRows<true, true>(v, nulls, sel, n, rule, out);
        }
        return;
    }
    if (nulls == nullptr) {
        NormalizeRows<false, false>(v, nullptr, sel, n, rule, out);
    } else {
        NormalizeRows<true, false>(v, nulls, sel, n, rule, out);
    }
}

// Values a key buffer holds in its form's array.
size_t KeyCount(const ColumnBuffer& buf, KeyForm form) {
    switch (form) {
        case KeyForm::I64: return buf.i64.size();
        case KeyForm::I128: return buf.i128.size();
        case KeyForm::F64: return buf.f64.size();
        case KeyForm::STR: return buf.str.size();
    }
    return 0;
}

// NULL-safe keys: notes the newest key's NULL flag; flags start at the first NULL.
void PushKeyNull(ColumnBuffer& buf, KeyForm form, bool null) {
    if (buf.nulls.empty()) {
        if (!null) return;
        buf.nulls.assign(KeyCount(buf, form) - 1, 0);
    }
    buf.nulls.push_back(null ? 1 : 0);
}

// True when a kept key is NULL; only NULL-safe keys keep flags.
inline bool NullKey(const ColumnBuffer& buf, uint32_t g) {
    return !buf.nulls.empty() && buf.nulls[g] != 0;
}

// Doubles as NULL-safe keys meet: by value, and NaN meets NaN.
inline bool SameDoubleKey(double a, double b) {
    return a == b || (std::isnan(a) && std::isnan(b));
}

// Appends the valid keys among positions 0..n-1; strings are copied into arena.
// NULL-safe keys bring their NULL flags.
void AppendKeys(const BatchKeys& keys, uint32_t n, KeyForm form, ColumnBuffer& buf, StringArena& arena) {
    for (uint32_t k = 0; k < n; ++k) {
        if (!keys.Valid(k)) continue;
        switch (form) {
            case KeyForm::I64: buf.i64.push_back(keys.i64[k]); break;
            case KeyForm::I128: buf.i128.push_back(keys.i128[k]); break;
            case KeyForm::F64: buf.f64.push_back(keys.f64[k]); break;
            case KeyForm::STR: buf.str.push_back(arena.Copy(View(keys.str[k]))); break;
        }
        if (keys.null_safe) PushKeyNull(buf, form, keys.IsNull(k));
    }
}

// Appends the keys at positions[0..n) in the shared form; strings are copied into arena.
// NULL-safe keys bring their NULL flags.
void AppendKeysAt(const BatchKeys& keys, KeyForm form, const uint32_t* positions, uint32_t n, ColumnBuffer& buf, StringArena& arena) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t k = positions[i];
        switch (form) {
            case KeyForm::I64: buf.i64.push_back(keys.i64[k]); break;
            case KeyForm::I128: buf.i128.push_back(keys.i128[k]); break;
            case KeyForm::F64: buf.f64.push_back(keys.f64[k]); break;
            case KeyForm::STR: buf.str.push_back(arena.Copy(View(keys.str[k]))); break;
        }
        if (keys.null_safe) PushKeyNull(buf, form, keys.IsNull(k));
    }
}

// The array a key form's values sit in.
ValueArray ArrayOfForm(KeyForm form) {
    switch (form) {
        case KeyForm::I64: return ValueArray::I64;
        case KeyForm::I128: return ValueArray::I128;
        case KeyForm::F64: return ValueArray::F64;
        case KeyForm::STR: return ValueArray::STR;
    }
    return ValueArray::I64;
}

//  Kept rows

// Built, spilled and loaded rows share one layout:
// the key, its hash, then the kept slots.
constexpr size_t kKeyColumn = 0;
constexpr size_t kHashColumn = 1;
constexpr size_t kFirstKept = 2;

// Per row of the built table, its index: row id
// 4, hash 8, chain 4, bucket at most 8.
constexpr size_t kTableIndexBytes = 24;

// Per row loaded from disk, its chain 4 and bucket at most 8.
constexpr size_t kChainBytes = 12;

// A kept build side keeps a byte per build row:
// 1 once a pair kept it.
constexpr size_t kMatchedFlagBytes = 1;

// A row's matched flag: a pair passed; for MARK, a pair passed its NULL predicate.
constexpr uint8_t kPassedFlag = 1;
constexpr uint8_t kMaybeFlag = 2;

// A string in memory is a 16-byte reference; on disk, a 4-byte length.
constexpr size_t kStringRefExtra = sizeof(StringRef) - sizeof(uint32_t);

// Every partition marked spilled.
constexpr uint64_t kAllPartitions = ~uint64_t{0};

// A null-aware ANTI building its left side never reads an unmatchable row's hash,
// so the hash column notes whether its key is NULL: 1, else 0.
constexpr int64_t kNullKeyMark = 1;

// Set only by tests, on the calling thread. A spilled load past this many rows
// splits, or ends its chunk; 0 means no cap.
size_t test_load_rows = 0;

// Set only by tests, on the calling thread: the child a hash join builds,
// -1 by estimate, 0 the right, 1 the left.
int test_build_side = -1;

// The arrays of one side's rows: the key in
// the shared form, its hash, then the kept slots.
std::vector<ValueArray> RowArrays(KeyForm form, const std::vector<VType>& kept) {
    std::vector<ValueArray> arrays = {ArrayOfForm(form), ValueArray::I64};
    for (const VType& t : kept) arrays.push_back(ArrayOf(t));
    return arrays;
}

// Bytes a row takes in its arrays, strings counted by reference.
size_t FixedBytes(const std::vector<ValueArray>& arrays) {
    size_t bytes = 0;
    for (const ValueArray a : arrays) bytes += ArrayWidth(a);
    return bytes;
}

// How many of the arrays hold strings.
size_t StringColumns(const std::vector<ValueArray>& arrays) {
    return static_cast<size_t>(std::count(arrays.begin(), arrays.end(), ValueArray::STR));
}

// A store's columns as the pointers a writer takes.
std::vector<const ColumnBuffer*> ColumnsOf(const std::vector<ColumnBuffer>& columns) {
    std::vector<const ColumnBuffer*> out;
    for (const ColumnBuffer& c : columns) out.push_back(&c);
    return out;
}

// Empties a store, keeping its memory for the next batch.
void ClearStore(ColumnStore& store) {
    for (ColumnBuffer& c : store.columns) ClearBuffer(c);
    store.arena.Clear();
    store.rows = 0;
}

// Writes every row of columns (`rows` of them) to
// one partition, a batch of ids at a time.
void WriteAll(PartitionedWriter& writer, size_t partition, const std::vector<ColumnBuffer>& columns, size_t rows, std::vector<uint32_t>& ids) {
    const std::vector<const ColumnBuffer*> cols = ColumnsOf(columns);
    ids.resize(std::min<size_t>(kBatchSize, rows));
    for (size_t at = 0; at < rows; at += kBatchSize) {
        const size_t n = std::min<size_t>(kBatchSize, rows - at);
        for (size_t i = 0; i < n; ++i) ids[i] = static_cast<uint32_t>(at + i);
        writer.Add(partition, cols, ids.data(), n);
    }
}

//  The built table

// A hash's partition: its top bits, since buckets use the low ones.
inline size_t PartitionOf(uint64_t h, int bits) {
    return bits == 0 ? 0 : static_cast<size_t>(h >> (64 - bits));
}

// Chains by bucket over n rows: row j is entry j+1; 0 ends a chain.
struct ChainIndex {
    std::vector<uint32_t> buckets;  // a chain's first entry, 0 when empty; a power of two
    std::vector<uint32_t> next;     // per row: the next entry in its chain
    uint64_t mask{0};
};

// Links rows 0..n-1 into one chain per bucket, each in row order.
template <typename Hash>
void LinkChains(const Hash* hashes, size_t n, ChainIndex& c) {
    size_t buckets = 1;
    while (buckets < n) buckets *= 2;
    c.mask = buckets - 1;
    c.buckets.assign(buckets, 0);
    c.next.assign(n, 0);
    for (size_t j = n; j-- > 0;) {
        uint32_t& head = c.buckets[static_cast<uint64_t>(hashes[j]) & c.mask];
        c.next[j] = head;
        head = static_cast<uint32_t>(j + 1);
    }
}

// One hash partition: its rows and hashes, and their chains.
// It holds everything its build writes, so partitions can build at the same time.
struct Partition {
    std::vector<uint32_t> rows;    // build row ids, in arrival order
    std::vector<uint64_t> hashes;  // one per row here
    ChainIndex chains;             // over the rows here
};

// The finished build side: written by the sink's Finalize, read by the operator.
// Its reservations count what it keeps in memory, and go back when it's destroyed.
struct BuildTable {
    ColumnStore store;  // the key in the shared form, its hash (freed once built), the payload
    std::vector<Partition> partitions;
    int bits{0};        // a row's partition is its hash's top `bits` bits
    bool ready{false};
    std::vector<SpillFile> files;   // each spilling worker's rows of the spilled partitions
    std::vector<size_t> spilled;    // level-0 spill partitions on disk, ascending
    uint64_t spilled_mask{0};       // bit q set when partition q is on disk
    size_t spilled_rows{0};
    size_t load_rows{0};            // tests: the most rows a spilled load holds; 0 for no cap
    std::vector<MemoryReservation> reservations;  // the workers' counts of store and partitions

    ColumnStore unmatched;                   // under a null-aware ANTI, its hash column holds NULL marks (kNullKeyMark)
    std::vector<SpillFile> unmatched_files;  // partition 0 of each holds them
    size_t unmatched_rows{0};                // in memory and on disk
    std::unique_ptr<std::atomic<uint8_t>[]> matched;

    // A null-aware ANTI building its right side: that side's rows and NULL keys.
    uint64_t subquery_rows{0};
    uint64_t subquery_null_keys{0};
};

// Sends each build row to its partition, keeping arrival order within each.
void Scatter(const std::vector<int64_t>& hashes, BuildTable& t) {
    std::vector<size_t> counts(t.partitions.size(), 0);
    for (const int64_t h : hashes) ++counts[PartitionOf(static_cast<uint64_t>(h), t.bits)];
    for (size_t p = 0; p < counts.size(); ++p) {
        t.partitions[p].rows.reserve(counts[p]);
        t.partitions[p].hashes.reserve(counts[p]);
    }
    for (size_t g = 0; g < hashes.size(); ++g) {
        const auto h = static_cast<uint64_t>(hashes[g]);
        Partition& p = t.partitions[PartitionOf(h, t.bits)];
        p.rows.push_back(static_cast<uint32_t>(g));
        p.hashes.push_back(h);
    }
}

//  Sink

// One worker's rows of one spill partition, so it can be written and freed alone.
struct HeldRows {
    ColumnStore store;
    size_t bytes{0};  // the rows' estimated bytes, the arena's blocks included
};

// One worker's build rows: in arrival order while nothing spills, then by spill partition.
struct BuildLocal : LocalState {
    ColumnStore store;                // arrival order: key, hash, payload; emptied once partitioned
    std::vector<HeldRows> parts;      // one per spill partition, once spilling starts
    ColumnStore marked_rows;          // a batch's rows of marked partitions, on their way to disk
    Vector key_values;                // one batch's keys, when the key isn't a bare column
    BatchKeys keys;
    Selection keep;                   // the batch's rows whose key can match
    std::vector<uint8_t> part_of;     // per active row: its spill partition
    std::vector<uint32_t> order;      // the batch's valid rows, grouped by partition
    Selection pick;                   // one partition's rows of the batch
    std::vector<uint32_t> ids;        // row ids handed to the writer
    EvalScratch scratch;
    MemoryReservation reservation;    // the held rows, and the writer's buffers while it writes
    size_t held{0};                   // the rows' estimated bytes
    size_t counted{0};                // the part of the reservation that counts them
    bool pooled{false};               // Finalize moved that count into the table's pooled reservation
    const std::string* temp_dir{nullptr};
    SpillCounters* counters{nullptr};
    bool spill_everything{false};
    std::unique_ptr<PartitionedWriter> writer;  // made on the first spill; after the reservation it counts in

    // A kept build side: rows whose key matches nothing, kept aside.
    // Under a null-aware ANTI, their hash column holds NULL marks (kNullKeyMark).
    ColumnStore unmatched;
    size_t unmatched_bytes{0};  // their estimated bytes, part of held
    std::unique_ptr<PartitionedWriter> unmatched_writer;  // made when they first go to disk

    // A null-aware ANTI building its right side: the rows seen, and their NULL keys.
    uint64_t rows_seen{0};
    uint64_t null_keys{0};

    BuildLocal(VType key_type, KeyForm form, bool null_safe, size_t columns, size_t unmatched_columns)
        : store(columns), marked_rows(columns), key_values(key_type), keys(form, null_safe), part_of(kBatchSize), order(kBatchSize), unmatched(unmatched_columns) {}

    // True once spilling started and the rows are kept by spill partition.
    [[nodiscard]] bool Partitioned() const { return !parts.empty(); }
};

// True when any of the first n keys can match.
bool AnyValid(const BatchKeys& keys, uint32_t n) {
    if (keys.all_valid) return n > 0;
    return std::any_of(keys.valid.begin(), keys.valid.begin() + n, [](uint8_t v) { return v != 0; });
}

// What a build side keeps beside its rows.
struct BuildKeeps {
    bool unmatched{false};   // rows whose key matches nothing, aside
    bool flags{false};       // a matched flag per row
    bool counts{false};      // a null-aware ANTI's or MARK's right side: its rows and NULL keys counted
    bool null_marks{false};  // a null-aware ANTI's left side: unmatchable rows note a NULL key
    bool null_safe{false};   // NULL-safe keys
};

// Keeps the build rows, strings copied, then builds the table. Past the budget,
// rows are kept by spill partition and whole partitions go to disk, largest first.
// An outer join keeping its build side also keeps rows whose key matches nothing,
// aside; past the budget they go to disk first, as they're never probed.
// So does an ANTI building its left side; a SEMI there flags its rows only.
class BuildSink final : public Sink {
public:
    BuildSink(std::unique_ptr<CompiledExpr> key, KeyRule rule, std::vector<uint32_t> payload, std::vector<ValueArray> arrays, BuildKeeps keeps, SharedOutput<BuildTable> table)
        : key_(std::move(key)), rule_(rule), payload_(std::move(payload)), arrays_(std::move(arrays)), keep_unmatched_(keeps.unmatched), flag_rows_(keeps.flags),
          count_keys_(keeps.counts), mark_nulls_(keeps.null_marks), null_safe_(keeps.null_safe), row_bytes_(FixedBytes(arrays_) + kTableIndexBytes + (keeps.flags ? kMatchedFlagBytes : 0)),
          unmatched_row_bytes_(FixedBytes(arrays_)), table_(std::move(table)) {}

    // A local without a budget, so it never spills.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override {
        return std::make_unique<BuildLocal>(key_->Type(), rule_.form, null_safe_, arrays_.size(), keep_unmatched_ ? arrays_.size() : 0);
    }

    // A local counted against this worker's budget, spilling to the query's temp directory.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<BuildLocal>(key_->Type(), rule_.form, null_safe_, arrays_.size(), keep_unmatched_ ? arrays_.size() : 0);
        local->reservation = MemoryReservation(ctx.budget, worker);
        local->temp_dir = ctx.temp_dir;
        local->counters = ctx.spill;
        local->spill_everything = ctx.spill_everything;
        return local;
    }

    // Keeps rows whose key can match, in arrival order until spilling starts: a refused grant,
    // spill_everything, or a partition another worker marked. Then rows are kept by partition.
    void Consume(Batch& in, LocalState& local) const override {
        auto& l = static_cast<BuildLocal&>(local);
        const uint32_t n = in.Active();
        if (n == 0) return;
        Normalize(ValuesFor(*key_, in, l.key_values, l.scratch), in.sel, n, rule_, l.keys);
        if (count_keys_) {
            l.rows_seen += n;
            l.null_keys += l.keys.NullCount(n);
        }
        if (keep_unmatched_ && !l.keys.all_valid) KeepUnmatched(in, l, n);

        if (!l.Partitioned()) {
            if (l.spill_everything && AnyValid(l.keys, n)) marked_.fetch_or(kAllPartitions, std::memory_order_relaxed);
            if (marked_.load(std::memory_order_relaxed) == 0) {
                AppendArrival(in, l, n);
                if (Fits(l)) return;
                SortByPartition(l);
                SpillUntilCounted(l);
                return;
            }
            SortByPartition(l);
        }
        // Rows held for newly marked partitions go out before the batch's rows of them.
        const uint64_t marked = marked_.load(std::memory_order_relaxed);
        SpillMarked(l, marked);
        AppendPartitioned(in, l, n, marked);
        SpillUntilCounted(l);
    }

    // Keeps the worker's rows, arena and all, until Finalize.
    void Combine(std::unique_ptr<LocalState> local) override { parts_.push_back(std::move(local)); }

    // Pools the rows, keeps small ones on their floors, or leaves the floors and spills
    // what can't, then builds by partition. Rows join the table in worker order,
    // then each part's arrival or partition order.
    void Finalize(QueryContext& ctx) override {
        std::optional<MemoryReservation> pooled = LeaveFloors(ctx);

        BuildTable& t = table_.Mutable();
        t.store = ColumnStore(arrays_.size());
        std::vector<ColumnStore*> stores;  // every part's rows, in table order
        std::vector<ColumnStore*> unmatched;  // every part's unmatched rows still in memory
        std::vector<size_t> counted_rows;  // per reservation in t, the table rows it counts
        size_t pooled_rows = 0;
        for (size_t i = 0; i < parts_.size(); ++i) {
            BuildLocal& p = Part(i);
            t.subquery_rows += p.rows_seen;
            t.subquery_null_keys += p.null_keys;
            if (p.writer) {
                std::optional<SpillFile> file = p.writer->TakeFile();
                p.writer.reset();  // before its reservation moves
                if (file) t.files.push_back(std::move(*file));
            }
            if (p.unmatched_writer) {
                std::optional<SpillFile> file = p.unmatched_writer->TakeFile();
                p.unmatched_writer.reset();  // before its reservation moves
                if (file) t.unmatched_files.push_back(std::move(*file));
            }
            if (p.unmatched.rows > 0) unmatched.push_back(&p.unmatched);

            size_t rows = p.store.rows;
            if (p.store.rows > 0) stores.push_back(&p.store);
            for (HeldRows& held : p.parts) {
                if (held.store.rows == 0) continue;
                stores.push_back(&held.store);
                rows += held.store.rows;
            }
            counted_rows.push_back(p.pooled ? 0 : rows);
            if (p.pooled) pooled_rows += rows;
            t.reservations.push_back(std::move(p.reservation));
        }
        if (pooled) {
            counted_rows.push_back(pooled_rows);
            t.reservations.push_back(std::move(*pooled));
        }
        // Zero flags padded for parts without NULL arrays aren't counted (a byte a row).
        AbsorbAll(t.store, arrays_, stores);
        if (keep_unmatched_) {
            t.unmatched = ColumnStore(arrays_.size());
            AbsorbAll(t.unmatched, arrays_, unmatched);
            t.unmatched_rows = t.unmatched.rows;
            for (const SpillFile& f : t.unmatched_files) t.unmatched_rows += f.rows[0];
        }
        parts_.clear();
        // A marked partition with no rows on disk has nothing to join: not spilled.
        for (size_t q = 0; q < kSpillPartitions; ++q) {
            uint64_t rows = 0;
            for (const SpillFile& f : t.files) rows += f.rows[q];
            if (rows == 0) continue;
            t.spilled.push_back(q);
            t.spilled_mask |= uint64_t{1} << q;
            t.spilled_rows += rows;
        }
        // Unmatchable rows held in memory are padded by 32-bit row ids too.
        if (t.store.rows > kMaxBuildRows || t.unmatched.rows > kMaxBuildRows) {
            throw DatabaseException(sqlstate::kProgramLimitExceeded, "the parallel executor can't build a hash join of more than 4294967294 rows");
        }

        const size_t count = JoinPartitionCount(t.store.rows, ctx.threads);
        t.bits = __builtin_ctzll(count);
        t.partitions.assign(count, Partition{});
        Scatter(t.store.columns[kHashColumn].i64, t);
        // The partitions hold the hashes now, so the column and its count go.
        // LeaveFloor then gives back the spare grant Shrink keeps; kept rows keep none and stay.
        t.store.columns[kHashColumn] = ColumnBuffer();
        for (size_t i = 0; i < counted_rows.size(); ++i) {
            MemoryReservation& r = t.reservations[i];
            r.Shrink(std::min(r.Bytes(), counted_rows[i] * sizeof(int64_t)));
            (void)r.LeaveFloor();
        }
        ForEachTask(ctx, count, [&t](size_t p) { LinkChains(t.partitions[p].hashes.data(), t.partitions[p].hashes.size(), t.partitions[p].chains); });
        if (flag_rows_ && t.store.rows > 0) t.matched = std::make_unique<std::atomic<uint8_t>[]>(t.store.rows);
        t.load_rows = test_load_rows;
        t.ready = true;
        if (ctx.spill != nullptr) ctx.spill->partitions += t.spilled.size();
        SharedOutput<BuildTable> done = std::move(table_);  // the operator's reference is the last
    }

private:
    // Combined part i.
    [[nodiscard]] BuildLocal& Part(size_t i) { return static_cast<BuildLocal&>(*parts_[i]); }

    // The batch's rows whose key can match, after the rows held, as before spilling existed.
    void AppendArrival(const Batch& in, BuildLocal& l, uint32_t n) const {
        const Selection* keep = &in.sel;
        if (!l.keys.all_valid) {
            uint32_t kept = 0;
            for (uint32_t k = 0; k < n; ++k) {
                if (l.keys.valid[k] != 0) l.keep.Data()[kept++] = in.sel[k];
            }
            l.keep.Resize(kept);
            keep = &l.keep;
        }
        ColumnStore& s = l.store;
        AppendKeys(l.keys, n, rule_.form, s.columns[kKeyColumn], s.arena);
        std::vector<int64_t>& hashes = s.columns[kHashColumn].i64;
        for (uint32_t k = 0; k < n; ++k) {
            if (l.keys.Valid(k)) hashes.push_back(static_cast<int64_t>(l.keys.hashes[k]));
        }
        for (size_t p = 0; p < payload_.size(); ++p) Append(in.slots[payload_[p]], *keep, s.columns[kFirstKept + p], s.arena);
        s.rows += keep->Size();
        l.held = Bytes(s) + l.unmatched_bytes;
    }

    // A kept build side keeps the batch's rows whose key matches nothing,
    // in the same layout, keys and hashes as placeholders never read.
    void KeepUnmatched(const Batch& in, BuildLocal& l, uint32_t n) const {
        uint32_t m = 0;
        for (uint32_t k = 0; k < n; ++k) {
            if (l.keys.valid[k] == 0) l.order[m++] = k;
        }

        if (m == 0) return;
        AppendAt(in, l, l.order.data(), m, l.unmatched);
        if (mark_nulls_) {
            std::vector<int64_t>& marks = l.unmatched.columns[kHashColumn].i64;
            for (uint32_t i = 0; i < m; ++i) marks[marks.size() - m + i] = l.keys.IsNull(l.order[i]) ? kNullKeyMark : 0;
        }
        const size_t bytes = UnmatchedBytes(l.unmatched);
        l.held += bytes - l.unmatched_bytes;
        l.unmatched_bytes = bytes;
        if (l.spill_everything) (void)SpillUnmatched(l);
    }

    // Writes the worker's unmatched rows to its own file, uncounting them first;
    // false when it holds none. They're never probed, so one write and one read.
    [[nodiscard]] bool SpillUnmatched(BuildLocal& l) const {
        if (l.unmatched.rows == 0) return false;
        l.held -= l.unmatched_bytes;
        l.unmatched_bytes = 0;
        if (l.counted > l.held) {
            l.reservation.Shrink(l.counted - l.held);
            l.counted = l.held;
        }

        if (!l.unmatched_writer) l.unmatched_writer = std::make_unique<PartitionedWriter>(arrays_, SpillDirectory(l.temp_dir), l.counters, &l.reservation);
        WriteAll(*l.unmatched_writer, 0, l.unmatched.columns, l.unmatched.rows, l.ids);
        l.unmatched = ColumnStore(arrays_.size());
        l.unmatched_writer->Flush();
        return true;
    }

    // Brings the count to the rows held; refused, writes unmatched rows out, then tries again.
    [[nodiscard]] bool Fits(BuildLocal& l) const { return Recount(l) || (SpillUnmatched(l) && Recount(l)); }

    // Sorts the rows held into one store per spill partition, keeping arrival order within each.
    // Copies a column at a time, freeing each once copied.
    void SortByPartition(BuildLocal& l) const {
        ColumnStore& from = l.store;
        const std::vector<int64_t>& hashes = from.columns[kHashColumn].i64;
        std::array<size_t, kSpillPartitions + 1> offsets{};
        std::vector<uint8_t> part_of(from.rows);

        for (size_t r = 0; r < from.rows; ++r) {
            part_of[r] = static_cast<uint8_t>(SpillPartitionOf(static_cast<uint64_t>(hashes[r]), 0));
            ++offsets[part_of[r] + 1];
        }
        for (size_t q = 0; q < kSpillPartitions; ++q) offsets[q + 1] += offsets[q];
        std::array<size_t, kSpillPartitions> next{};
        std::copy(offsets.begin(), offsets.end() - 1, next.begin());
        std::vector<uint32_t> order(from.rows);
        for (size_t r = 0; r < from.rows; ++r) order[next[part_of[r]]++] = static_cast<uint32_t>(r);

        l.parts.resize(kSpillPartitions);
        for (HeldRows& p : l.parts) p.store = ColumnStore(arrays_.size());
        for (size_t c = 0; c < arrays_.size(); ++c) {
            for (size_t q = 0; q < kSpillPartitions; ++q) {
                ColumnStore& to = l.parts[q].store;
                CopyRows(from.columns[c], arrays_[c], order.data() + offsets[q], offsets[q + 1] - offsets[q], to.columns[c], to.arena);
            }
            from.columns[c] = ColumnBuffer();
        }
        l.held = l.unmatched_bytes;
        for (size_t q = 0; q < kSpillPartitions; ++q) {
            HeldRows& p = l.parts[q];
            p.store.rows = offsets[q + 1] - offsets[q];
            p.bytes = Bytes(p.store);
            l.held += p.bytes;
        }
        from = ColumnStore();
    }

    // The batch's valid rows by spill partition: kept, or written out when in marked.
    void AppendPartitioned(const Batch& in, BuildLocal& l, uint32_t n, uint64_t marked) const {
        std::array<uint32_t, kSpillPartitions + 1> offsets{};
        for (uint32_t k = 0; k < n; ++k) {
            if (!l.keys.Valid(k)) continue;
            l.part_of[k] = static_cast<uint8_t>(SpillPartitionOf(l.keys.hashes[k], 0));
            ++offsets[l.part_of[k] + 1];
        }

        for (size_t q = 0; q < kSpillPartitions; ++q) offsets[q + 1] += offsets[q];
        if (offsets[kSpillPartitions] == 0) return;
        std::array<uint32_t, kSpillPartitions> next{};
        std::copy(offsets.begin(), offsets.end() - 1, next.begin());
        for (uint32_t k = 0; k < n; ++k) {
            if (l.keys.Valid(k)) l.order[next[l.part_of[k]]++] = k;
        }

        for (size_t q = 0; q < kSpillPartitions; ++q) {
            const uint32_t count = offsets[q + 1] - offsets[q];
            if (count == 0) continue;
            const uint32_t* rows = l.order.data() + offsets[q];
            if ((marked >> q & 1) != 0) {
                AppendAt(in, l, rows, count, l.marked_rows);
                WriteAll(Writer(l), q, l.marked_rows.columns, l.marked_rows.rows, l.ids);
                ClearStore(l.marked_rows);
                continue;
            }
            HeldRows& part = l.parts[q];
            AppendAt(in, l, rows, count, part.store);
            const size_t bytes = Bytes(part.store);
            l.held += bytes - part.bytes;
            part.bytes = bytes;
        }
    }

    // A store's estimated bytes: its rows, the blocks its arena holds, and any NULL flags.
    [[nodiscard]] size_t Bytes(const ColumnStore& s) const { return s.rows * row_bytes_ + s.arena.BytesHeld() + NullFlagBytes(s.columns); }

    // The same for unmatched rows, which never get an index entry or a flag.
    [[nodiscard]] size_t UnmatchedBytes(const ColumnStore& s) const { return s.rows * unmatched_row_bytes_ + s.arena.BytesHeld() + NullFlagBytes(s.columns); }

    // Appends the batch's rows at key positions rows[0..n) to store: key, hash, then payload.
    void AppendAt(const Batch& in, BuildLocal& l, const uint32_t* rows, uint32_t n, ColumnStore& store) const {
        AppendKeysAt(l.keys, rule_.form, rows, n, store.columns[kKeyColumn], store.arena);
        std::vector<int64_t>& hashes = store.columns[kHashColumn].i64;
        for (uint32_t i = 0; i < n; ++i) hashes.push_back(static_cast<int64_t>(l.keys.hashes[rows[i]]));
        for (uint32_t i = 0; i < n; ++i) l.pick.Data()[i] = in.sel[rows[i]];
        l.pick.Resize(n);
        for (size_t s = 0; s < payload_.size(); ++s) Append(in.slots[payload_[s]], l.pick, store.columns[kFirstKept + s], store.arena);
        store.rows += n;
    }

    // The worker's writer, made on its first spill; its buffers count in the same reservation.
    [[nodiscard]] PartitionedWriter& Writer(BuildLocal& l) const {
        if (!l.writer) l.writer = std::make_unique<PartitionedWriter>(arrays_, SpillDirectory(l.temp_dir), l.counters, &l.reservation);
        return *l.writer;
    }

    // Brings the reservation to the held bytes; false when the budget refuses.
    [[nodiscard]] static bool Recount(BuildLocal& l) {
        assert(!l.pooled && "pooled rows are counted in the table's reservation");
        if (l.held < l.counted) {
            l.reservation.Shrink(l.counted - l.held);
        } else if (l.held > l.counted && !l.reservation.Grow(l.held - l.counted)) {
            return false;
        }
        l.counted = l.held;
        return true;
    }

    // Marks this worker's largest unmarked partition for every worker; false when it holds none.
    [[nodiscard]] bool MarkLargest(BuildLocal& l) const {
        const uint64_t marked = marked_.load(std::memory_order_relaxed);
        size_t largest = kSpillPartitions;
        for (size_t q = 0; q < kSpillPartitions; ++q) {
            if ((marked >> q & 1) != 0 || l.parts[q].store.rows == 0) continue;
            if (largest == kSpillPartitions || l.parts[q].bytes > l.parts[largest].bytes) largest = q;
        }
        if (largest == kSpillPartitions) return false;
        marked_.fetch_or(uint64_t{1} << largest, std::memory_order_relaxed);
        return true;
    }

    // Writes and frees this worker's rows of the partitions in marked, then flushes the writer.
    // Each partition is uncounted first, so the writer finds room.
    void SpillMarked(BuildLocal& l, uint64_t marked) const {
        bool wrote = false;
        for (size_t q = 0; q < kSpillPartitions; ++q) {
            HeldRows& part = l.parts[q];
            if ((marked >> q & 1) == 0 || part.store.rows == 0) continue;
            l.held -= part.bytes;
            if (l.counted > l.held) {
                l.reservation.Shrink(l.counted - l.held);
                l.counted = l.held;
            }
            WriteAll(Writer(l), q, part.store.columns, part.store.rows, l.ids);
            part = HeldRows{ColumnStore(arrays_.size()), 0};
            wrote = true;
        }
        if (wrote) l.writer->Flush();
    }

    // The same for every partition marked now.
    void SpillMarked(BuildLocal& l) const { SpillMarked(l, marked_.load(std::memory_order_relaxed)); }

    // Writes out the marked partitions, then marks the largest until what's left is counted.
    void SpillUntilCounted(BuildLocal& l) const {
        SpillMarked(l);
        while (!Fits(l) && MarkLargest(l)) SpillMarked(l);
    }

    // Pools every part's rows off the floors once marked rows hit disk; returns the pool.
    // Refused, what's still on the floors stays there if every part fits the kept cap;
    // else parts leave their floors and spill in rounds, retrying the pool after each.
    [[nodiscard]] std::optional<MemoryReservation> LeaveFloors(QueryContext& ctx) {
        const bool any_marked = marked_.load(std::memory_order_relaxed) != 0;
        std::optional<MemoryReservation> pooled;
        if (!any_marked) {
            pooled = PoolRows(ctx);
            if (pooled || KeepRows(ctx)) return pooled;
        }

        std::vector<size_t> stuck(parts_.size(), 0);  // per part: bytes that can't leave its floor
        const auto round = [&](const std::vector<size_t>& busy) {
            ForEachTask(ctx, busy.size(), [&](size_t k) { stuck[busy[k]] = WriteMarked(Part(busy[k])); });
            // A part may have finished before another made room, so each stuck one tries again.
            for (size_t i = 0; i < parts_.size(); ++i) {
                if (stuck[i] > 0) stuck[i] = Stuck(Part(i));
            }
        };

        // With nothing marked, a part in arrival order needs no task.
        std::vector<size_t> busy;
        for (size_t i = 0; i < parts_.size(); ++i) {
            if (any_marked || Part(i).Partitioned()) {
                busy.push_back(i);
            } else {
                stuck[i] = Stuck(Part(i));
            }
        }
        if (!busy.empty()) round(busy);
        bool on_floors = false;  // KeepRows kept every part on its floor
        if (any_marked) {
            pooled = PoolRows(ctx);
            on_floors = !pooled && KeepRows(ctx);
        }

        while (!pooled && !on_floors && std::any_of(stuck.begin(), stuck.end(), [](size_t s) { return s > 0; })) {
            std::vector<size_t> aside;
            for (size_t i = 0; i < parts_.size(); ++i) {
                if (stuck[i] > 0 && Part(i).unmatched.rows > 0) aside.push_back(i);
            }
            if (!aside.empty()) {
                ForEachTask(ctx, aside.size(), [&](size_t k) { (void)SpillUnmatched(Part(aside[k])); });
                for (size_t i = 0; i < parts_.size(); ++i) {
                    if (stuck[i] > 0) stuck[i] = Stuck(Part(i));
                }
                // With the unmatchable rows gone, what's left may fit the kept cap.
                pooled = PoolRows(ctx);
                on_floors = !pooled && KeepRows(ctx);
                continue;
            }

            // Rows still in arrival order sort by partition, so each partition's bytes are known.
            std::vector<size_t> arrival;
            for (size_t i = 0; i < parts_.size(); ++i) {
                if (!Part(i).Partitioned() && Part(i).store.rows > 0) arrival.push_back(i);
            }
            ForEachTask(ctx, arrival.size(), [&](size_t k) {
                SortByPartition(Part(arrival[k]));
                stuck[arrival[k]] = Stuck(Part(arrival[k]));
            });
            if (!MarkAcross(std::accumulate(stuck.begin(), stuck.end(), size_t{0}))) break;
            busy.clear();
            for (size_t i = 0; i < parts_.size(); ++i) {
                if (HoldsMarked(Part(i))) busy.push_back(i);
            }
            round(busy);
            pooled = PoolRows(ctx);
        }
        assert(std::none_of(parts_.begin(), parts_.end(), [this](const std::unique_ptr<LocalState>& p) { return HoldsMarked(static_cast<const BuildLocal&>(*p)); }) && "every marked partition's rows are on disk");
        return pooled;
    }

    // Pools every part's counted rows; nullopt, with nothing changed, when refused or when
    // a part holds rows it couldn't count. A writer's buffers stay with the part.
    [[nodiscard]] std::optional<MemoryReservation> PoolRows(QueryContext& ctx) {
        for (size_t i = 0; i < parts_.size(); ++i) {
            if (Part(i).held > Part(i).counted) return std::nullopt;
        }
        return PoolParts(ctx.budget, parts_.size(), [this](size_t i) -> BuildLocal& { return Part(i); }, [](const BuildLocal& p) { return p.counted; });
    }

    // Keeps every part's counted rows on its floor when all fit their workers' kept cap.
    // False, with nothing changed, otherwise, or when the query may keep nothing.
    [[nodiscard]] bool KeepRows(const QueryContext& ctx) {
        if (!ctx.MayKeepOnFloors()) return false;
        std::vector<MemoryReservation*> parts;
        for (size_t i = 0; i < parts_.size(); ++i) {
            BuildLocal& p = Part(i);
            if (p.held > p.counted) return false;
            assert((!p.writer || p.writer->Flushed()) && "a kept part's reservation counts only its rows");
            assert((!p.unmatched_writer || p.unmatched_writer->Flushed()) && "a kept part's reservation counts only its rows");
            parts.push_back(&p.reservation);
        }
        return MemoryReservation::KeepOnFloors(parts);
    }

    // Writes the part's rows of marked partitions, sorting arrival-order rows by partition
    // first. Returns the bytes it can't take off its floor.
    [[nodiscard]] size_t WriteMarked(BuildLocal& p) const {
        if (!p.Partitioned() && p.store.rows > 0 && marked_.load(std::memory_order_relaxed) != 0) SortByPartition(p);
        if (p.Partitioned()) SpillMarked(p);
        if (p.writer) p.writer->Flush();  // its buffers aren't the table's floor bytes
        return Stuck(p);
    }

    // Floor bytes the part can't move to the shared pool, plus rows it doesn't count.
    // Recounts first, since sorting by partition can make the rows bigger.
    [[nodiscard]] static size_t Stuck(BuildLocal& p) {
        (void)Recount(p);
        const size_t uncounted = p.held > p.counted ? p.held - p.counted : 0;
        return p.reservation.LeaveFloor() + uncounted;
    }

    // Marks unmarked partitions, largest by bytes summed across parts, until they cover need.
    // False when there's none left to mark.
    [[nodiscard]] bool MarkAcross(size_t need) {
        std::array<size_t, kSpillPartitions> bytes{};
        for (size_t i = 0; i < parts_.size(); ++i) {
            const BuildLocal& p = Part(i);
            if (!p.Partitioned()) continue;
            for (size_t q = 0; q < kSpillPartitions; ++q) {
                if (p.parts[q].store.rows > 0) bytes[q] += p.parts[q].bytes;
            }
        }
        uint64_t marked = marked_.load(std::memory_order_relaxed);
        bool any = false;
        for (size_t covered = 0; covered < need;) {
            size_t largest = kSpillPartitions;
            for (size_t q = 0; q < kSpillPartitions; ++q) {
                if ((marked >> q & 1) != 0 || bytes[q] == 0) continue;
                if (largest == kSpillPartitions || bytes[q] > bytes[largest]) largest = q;
            }
            if (largest == kSpillPartitions) break;
            marked |= uint64_t{1} << largest;
            covered += bytes[largest];
            any = true;
        }
        marked_.store(marked, std::memory_order_relaxed);
        return any;
    }

    // True when the part still holds rows of a marked partition.
    [[nodiscard]] bool HoldsMarked(const BuildLocal& p) const {
        const uint64_t marked = marked_.load(std::memory_order_relaxed);
        if (!p.Partitioned()) return marked != 0 && p.store.rows > 0;
        for (size_t q = 0; q < kSpillPartitions; ++q) {
            if ((marked >> q & 1) != 0 && p.parts[q].store.rows > 0) return true;
        }
        return false;
    }

    std::unique_ptr<CompiledExpr> key_;
    KeyRule rule_;
    std::vector<uint32_t> payload_;
    std::vector<ValueArray> arrays_;  // the row layout: key, hash, payload
    bool keep_unmatched_;             // a kept build side: rows matching nothing are kept
    bool flag_rows_;                  // each row gets a matched flag
    bool count_keys_;                 // the rows and NULL keys are counted
    bool mark_nulls_;                 // unmatchable rows note a NULL key in their hash column
    bool null_safe_;                  // NULL-safe keys: NULL and NaN keys are kept like any other
    size_t row_bytes_;                // a row's estimated bytes beside its strings
    size_t unmatched_row_bytes_;      // the same for a row kept aside
    SharedOutput<BuildTable> table_;
    std::vector<std::unique_ptr<LocalState>> parts_;  // one per worker, after Combine
    mutable std::atomic<uint64_t> marked_{0};         // spill partitions every worker writes out
};

//  Probe

// One piece of a spilled partition: its build and probe rows in some spill files.
struct SpillPiece {
    std::vector<const SpillFile*> build;
    std::vector<const SpillFile*> probe;
    size_t partition{0};  // within those files
    int level{0};
    bool chunked{false};  // loads its build rows a chunk at a time
};

// A split's two files, kept while pieces at `depth` or past it still read them.
struct SplitFiles {
    std::unique_ptr<SpillFile> build;
    std::unique_ptr<SpillFile> probe;
    size_t depth{0};
};

// The next block of one partition across a list of spill files.
struct BlockCursor {
    size_t file{0};
    size_t block{0};
};

// A worker's place in its probe batch, and its scratch; in the spill phase,
// the pieces left, the build rows loaded and the probe block streaming through them.
struct ProbeLocal : LocalState {
    Vector key_values;  // the batch's keys, when the key isn't a bare column
    BatchKeys keys;
    std::vector<uint32_t> probe_rows;  // per pair: its row in the probe batch, or the probe block
    std::vector<uint32_t> build_rows;  // per pair: its build row id, or its loaded row
    uint32_t next_active{0};           // the first active probe row not finished
    uint32_t resume{0};                // that row's next chain entry + 1, or 0 to start at its bucket
    bool pending{false};               // the current input still has rows to walk
    uint32_t pad_waiting{0};           // a kept probe side: the batch's unmatched rows in probe_rows, going out next
    std::vector<uint8_t> matched;      // a kept probe side: 1 once a pair kept the row (a batch's, a block's or a piece's)
    Batch pairs;                       // SEMI, ANTI and MARK: the pairs, tested and never handed up
    Selection mark_sel;                // MARK: the pairs its NULL predicate passes
    EvalScratch scratch;

    MemoryReservation reservation;  // the writer's buffers, then a spilled partition's loaded rows
    const std::string* temp_dir{nullptr};
    SpillCounters* counters{nullptr};
    unsigned worker{0};
    ColumnStore diverted_rows;     // a batch's rows of spilled partitions, on their way to disk
    std::vector<uint8_t> part_of;  // per diverted row: its spill partition
    std::vector<uint32_t> order;   // the diverted rows' batch positions
    Selection pick;
    std::unique_ptr<PartitionedWriter> writer;  // made on the first diverted row; after the reservation

    std::vector<SpillPiece> pieces;  // this partition's pieces not started, the next one last
    std::vector<SplitFiles> splits;  // the splits those pieces read, the newest last
    SpillPiece piece;                // the piece being joined
    bool in_piece{false};
    std::vector<ColumnBuffer> table;  // its build rows loaded: key, hash, payload
    StringArena table_arena;
    ChainIndex chains;
    size_t counted{0};                // what the reservation holds for the loaded rows
    BlockCursor next_build;           // chunks: the next build block
    BlockCursor next_probe;
    std::vector<ColumnBuffer> block;  // the probe block being streamed
    StringArena block_arena;
    uint32_t block_rows{0};
    uint32_t block_next{0};           // its first row not finished
    uint32_t block_resume{0};         // that row's next chain entry + 1, or 0 to start at its bucket
    uint64_t probe_base{0};           // chunked pieces keeping probe rows: the piece's rows in blocks before this one
    uint32_t pad_next{0};             // a kept probe side: the block's first row not yet padded or passed over
    bool pad_pass{false};             // chunked pieces keeping probe rows: the probe blocks stream once more to pad
    size_t mask_counted{0};           // what the reservation holds for a chunked piece's matched flags
    std::vector<ColumnBuffer> moving;  // a block on its way to a split
    StringArena moving_arena;
    std::vector<uint8_t> build_matched;  // a kept build side: 1 once a pair kept a loaded row
    size_t build_pad_next{0};            // its first loaded row not yet padded or passed over

    // The unmatched phase: the task, and the next row of its partition,
    // of the rows in memory matching nothing, or of a block of them from disk.
    size_t unmatched_task{0};
    size_t unmatched_next{0};
    bool stream_on_disk{false};
    std::vector<const SpillFile*> stream_files;
    BlockCursor stream_next;
    std::vector<ColumnBuffer> stream_block;
    StringArena stream_arena;
    size_t stream_rows{0};

    ProbeLocal(VType key_type, KeyForm form, bool null_safe, size_t columns) : key_values(key_type), keys(form, null_safe), probe_rows(kBatchSize), build_rows(kBatchSize), diverted_rows(columns), part_of(kBatchSize), order(kBatchSize) {}
};

// Pairs probe rows with matching build rows, up to a batch per call. Rows of
// spilled partitions go to disk instead; each spilled partition is joined in the spill phase.
// An outer join keeping its build side then pads the build rows
// no pair kept, in the unmatched phase; one keeping its probe side pads as it goes.
// SEMI and ANTI flag the left side's rows the same way and hand up those they keep;
// MARK hands up every left row with its mark. SINGLE pads as LEFT does, and raises
// when a left row's second pair passes.
class ProbeOperator final : public Operator {
public:
    ProbeOperator(JoinSpec spec, KeyRule rule, std::vector<ValueArray> build_arrays, std::vector<ValueArray> probe_arrays, std::shared_ptr<const BuildTable> table)
        : key_(std::move(spec.probe_key)), rule_(rule), probe_slots_(std::move(spec.probe_slots)), payload_count_(spec.build_payload.size()),
          types_(std::move(spec.types)), residual_(std::move(spec.residual)), mark_null_(std::move(spec.mark_null)), build_left_(spec.build_left),
          pad_probe_(spec.build_left ? spec.right_outer : spec.left_outer), pad_build_(spec.build_left ? spec.left_outer : spec.right_outer),
          mode_(spec.mode), keeps_left_(KeepsLeftRows(spec.mode)), null_aware_(spec.null_aware && spec.mode == JoinMode::ANTI),
          null_aware_mark_(spec.null_aware && spec.mode == JoinMode::MARK), single_(spec.mode == JoinMode::SINGLE), null_safe_(spec.null_safe),
          track_probe_(keeps_left_ ? !build_left_ : pad_probe_), track_build_(keeps_left_ ? build_left_ : pad_build_),
          alone_probe_(pad_probe_ || ((mode_ == JoinMode::ANTI || mode_ == JoinMode::MARK) && !build_left_)), alone_build_(pad_build_ || (mode_ == JoinMode::ANTI && build_left_)),
          out_types_(OutTypes(types_, build_left_ ? payload_count_ : probe_slots_.size(), mode_)),
          build_arrays_(std::move(build_arrays)), probe_arrays_(std::move(probe_arrays)),
          loaded_row_bytes_(FixedBytes(build_arrays_) + kChainBytes + (track_build_ ? kMatchedFlagBytes : 0)),
          loaded_string_extra_(StringColumns(build_arrays_) * kStringRefExtra + kChainBytes + (track_build_ ? kMatchedFlagBytes : 0)), table_(std::move(table)) {}

    // Each worker keeps its own cursor, so workers never share one.
    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override {
        return std::make_unique<ProbeLocal>(key_->Type(), rule_.form, null_safe_, probe_arrays_.size());
    }

    // A local counted against this worker's budget, spilling to the temp directory.
    // Runs on the calling thread before any worker, so it may size the file slots.
    [[nodiscard]] std::unique_ptr<LocalState> MakeWorkerLocal(const QueryContext& ctx, unsigned worker) const override {
        auto local = std::make_unique<ProbeLocal>(key_->Type(), rule_.form, null_safe_, probe_arrays_.size());
        local->reservation = MemoryReservation(ctx.budget, worker);
        local->temp_dir = ctx.temp_dir;
        local->counters = ctx.spill;
        local->worker = worker;
        if (probe_files_.size() < ctx.threads) probe_files_.resize(ctx.threads);
        return local;
    }

    // HAVE_MORE_OUTPUT while pairs, or a kept probe side's padded rows, may remain for this input;
    // in is left untouched.
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override {
        const BuildTable& t = *table_;
        assert(t.ready && "the build side must be finalized before the join runs");
        auto& l = static_cast<ProbeLocal&>(*local);
        if (keeps_left_) return KeepLeftRows(in, out, l);
        ShapeBatch(out, types_);
        const auto probe = [&](size_t s) -> const Vector& { return in.slots[probe_slots_[s]]; };
        if (l.pad_waiting > 0) {
            EmitPadded(probe, out, l, std::exchange(l.pad_waiting, 0));
            return OpResult::NEED_INPUT;
        }

        const uint32_t active = in.Active();
        if (!l.pending) {
            if (active == 0 || (t.store.rows == 0 && t.spilled_mask == 0)) {
                // Nothing can pair; a kept probe side pads every row.
                if (!pad_probe_) {
                    out.Reset(0);
                    return OpResult::NEED_INPUT;
                }
                for (uint32_t k = 0; k < active; ++k) l.probe_rows[k] = in.sel[k];
                EmitPadded(probe, out, l, active);
                return OpResult::NEED_INPUT;
            }
            Normalize(ValuesFor(*key_, in, l.key_values, l.scratch), in.sel, active, rule_, l.keys);
            if (t.spilled_mask != 0) Divert(in, active, l);
            if (pad_probe_) l.matched.assign(kBatchSize, 0);
            if (t.store.rows == 0) {
                CountInvalid(l.keys, active);
                if (!pad_probe_) {
                    out.Reset(0);
                    return OpResult::NEED_INPUT;
                }
                EmitPadded(probe, out, l, CollectUnmatched(in, active, l));
                return OpResult::NEED_INPUT;
            }
            l.next_active = 0;
            l.resume = 0;
            l.pending = true;
        }

        const uint32_t n = Pairs(in.sel, active, l);
        EmitPairs(probe, table_->store.columns, out, l, n);
        if (pad_probe_) MarkMatched(out, l, 0);
        if (pad_build_) MarkBuildMatched(out, l);
        if (l.next_active < active) return OpResult::HAVE_MORE_OUTPUT;
        l.pending = false;
        CountInvalid(l.keys, active);
        if (!pad_probe_) return OpResult::NEED_INPUT;

        // The rows no pair kept go out next, now if no pair is waiting.
        const uint32_t unmatched = CollectUnmatched(in, active, l);
        if (unmatched > 0 && out.Active() > 0) {
            l.pad_waiting = unmatched;
            return OpResult::HAVE_MORE_OUTPUT;
        }
        if (unmatched > 0) EmitPadded(probe, out, l, unmatched);
        return OpResult::NEED_INPUT;
    }

    // Hands the worker's diverted rows, flushed, to its own file slot.
    void FinishMorsels(LocalState* local) const override {
        auto& l = static_cast<ProbeLocal&>(*local);
        if (!l.writer) return;
        std::optional<SpillFile> file = l.writer->TakeFile();
        if (!file) return;
        if (l.worker >= probe_files_.size()) throw DatabaseException(sqlstate::kInternalError, "the hash join's probe has no spill file slot for worker " + std::to_string(l.worker));
        probe_files_[l.worker].push_back(std::move(*file));
    }

    [[nodiscard]] size_t SpilledPartitionCount() const override { return table_ != nullptr && table_->ready ? table_->spilled.size() : 0; }

    // Frees the last partition's state, then queues spilled partition p from every worker's files.
    // With no rows on either side it has no pairs, so nothing is queued.
    // An outer join queues the rows of each side it keeps: with none
    // on the other side, they go out padded.
    void StartSpilledPartition(size_t p, LocalState* local) const override {
        auto& l = static_cast<ProbeLocal&>(*local);
        const BuildTable& t = *table_;
        EndPiece(l);
        l.pieces.clear();
        l.splits.clear();
        if (EmitsNothing()) return;

        partitions_started_.fetch_add(1, std::memory_order_relaxed);
        SpillPiece piece;
        piece.partition = t.spilled.at(p);

        for (const SpillFile& f : t.files) {
            if (f.rows[piece.partition] > 0) piece.build.push_back(&f);
        }
        for (const std::vector<SpillFile>& slot : probe_files_) {
            for (const SpillFile& f : slot) {
                if (f.rows[piece.partition] > 0) piece.probe.push_back(&f);
            }
        }
        if (KeepsPiece(!piece.build.empty(), !piece.probe.empty())) l.pieces.push_back(std::move(piece));
    }

    // Loads a piece's build rows (whole or a chunk), then streams its probe blocks through.
    // A kept probe side pads each block's unmatched rows once its pairs
    // are done; a chunked piece's, in one more pass over its probe blocks
    // after the last chunk. A kept build side pads the loaded rows no pair
    // kept once every probe block has passed them. A FULL join does both.
    // What a batch points into is freed only in a later call.
    // SEMI and ANTI flag the same way, and hand up the kept left rows where padding would go.
    bool NextSpilledBatch(LocalState* local, Batch& out) const override {
        auto& l = static_cast<ProbeLocal&>(*local);
        ShapeBatch(out, out_types_);
        const auto probe = [&l](size_t s) -> const ColumnBuffer& { return l.block[kFirstKept + s]; };
        for (;;) {
            if (!l.in_piece) {
                // Pieces run newest first, so a split whose pieces all ran is the newest.
                while (!l.splits.empty() && l.splits.back().depth >= l.pieces.size()) l.splits.pop_back();
                if (l.pieces.empty()) {
                    out.Reset(0);
                    return false;
                }
                SpillPiece piece = std::move(l.pieces.back());
                l.pieces.pop_back();
                StartPiece(std::move(piece), l);
                continue;
            }
            if (l.block_next >= l.block_rows) {
                if (track_probe_ && (!l.piece.chunked || l.pad_pass) && l.pad_next < l.block_rows) {
                    if (PadBlock(probe, out, l)) return true;
                    continue;
                }
                if (NextProbeBlock(l)) {
                    if (track_probe_) StartBlockPadding(l);
                    continue;
                }
                if (track_build_ && PadLoaded(out, l)) return true;
                if (l.piece.chunked && NextBlock(l.piece.build, l.piece.partition, l.next_build) != nullptr) {
                    LoadChunk(l);
                    continue;
                }
                if (track_probe_ && l.piece.chunked && !l.pad_pass) {
                    StartPadPass(l);
                    continue;
                }
                EndPiece(l);
                continue;
            }
            const uint32_t n = BlockPairs(l);
            if (n == 0) continue;  // the block ran out with no pair
            if (keeps_left_) {
                const uint64_t base = l.piece.chunked ? l.probe_base : 0;
                FlagPairs(probe, l.table, l, n, base);
                if (track_probe_) MarkMatched(l.pairs, l, base);
                if (track_build_) MarkLoadedMatched(l.pairs, l);
                continue;
            }
            EmitPairs(probe, l.table, out, l, n);
            if (pad_probe_) MarkMatched(out, l, l.piece.chunked ? l.probe_base : 0);
            if (pad_build_) MarkLoadedMatched(out, l);
            return true;
        }
    }

    // A task per in-memory partition, then one for the rows whose key matches
    // nothing; none unless the build side is kept.
    [[nodiscard]] size_t UnmatchedTaskCount() const override {
        if (!track_build_ || table_ == nullptr || !table_->ready) return 0;
        return MemoryPartitions() + (table_->unmatched_rows > 0 ? 1 : 0);
    }

    // Starts task `task`: an in-memory partition's rows no pair kept,
    // or, after the partitions, the rows whose key matches nothing.
    void StartUnmatchedTask(size_t task, LocalState* local) const override {
        auto& l = static_cast<ProbeLocal&>(*local);
        l.unmatched_task = task;
        l.unmatched_next = 0;
        l.stream_on_disk = false;
        l.stream_rows = 0;
        l.stream_next = BlockCursor{};
        l.stream_files.clear();
        if (task < MemoryPartitions()) return;
        for (const SpillFile& f : table_->unmatched_files) l.stream_files.push_back(&f);
    }

    // Every probe phase is done, so the matched flags are final.
    // A SEMI building its left side hands up the flagged rows here, an ANTI the rest.
    bool NextUnmatchedBatch(LocalState* local, Batch& out) const override {
        auto& l = static_cast<ProbeLocal&>(*local);
        ShapeBatch(out, out_types_);
        const bool more = l.unmatched_task < MemoryPartitions() ? PadPartition(table_->partitions[l.unmatched_task], out, l) : PadUnmatchable(out, l);
        if (!more) out.Reset(0);
        return more;
    }

    // The probe pipeline is done: the table and the probe
    // files go, and what tests may ask is kept.
    void PipelineDone() override {
        done_info_ = TableInfo();
        table_.reset();
        probe_files_.clear();
    }

    // What tests may check.
    [[nodiscard]] HashJoinInfo Info() const {
        HashJoinInfo info = table_ != nullptr ? TableInfo() : done_info_;
        info.partitions_started = partitions_started_.load(std::memory_order_relaxed);
        info.splits = splits_.load(std::memory_order_relaxed);
        info.chunked_pieces = chunked_pieces_.load(std::memory_order_relaxed);
        info.loads = loads_.load(std::memory_order_relaxed);
        info.deepest_level = deepest_level_.load(std::memory_order_relaxed);
        info.probe_rows_diverted = probe_rows_diverted_.load(std::memory_order_relaxed);
        info.probe_rows_invalid = probe_rows_invalid_.load(std::memory_order_relaxed);
        info.probe_rows_padded = probe_rows_padded_.load(std::memory_order_relaxed);
        info.build_rows_padded = build_rows_padded_.load(std::memory_order_relaxed);
        if (build_left_) {
            info.subquery_rows = subquery_rows_.load(std::memory_order_relaxed);
            info.subquery_null_keys = subquery_null_keys_.load(std::memory_order_relaxed);
        }
        return info;
    }

private:
    // What the table says about the build side.
    [[nodiscard]] HashJoinInfo TableInfo() const {
        HashJoinInfo info;
        info.build_left = build_left_;
        info.has_residual = residual_ != nullptr;
        if (table_ == nullptr) return info;
        info.build_rows = table_->ready ? table_->store.rows + table_->spilled_rows : 0;
        info.partitions = table_->partitions.size();
        info.spilled_partitions = table_->spilled.size();
        info.spilled_mask = table_->spilled_mask;
        info.unmatchable_rows = table_->ready ? table_->unmatched_rows : 0;
        if (!build_left_ && table_->ready) {
            info.subquery_rows = table_->subquery_rows;
            info.subquery_null_keys = table_->subquery_null_keys;
        }
        return info;
    }

    // A piece pairs when both sides have rows; a kept side's rows run alone too,
    // and so do an ANTI's left rows.
    [[nodiscard]] bool KeepsPiece(bool any_build, bool any_probe) const {
        return (any_build && any_probe) || (alone_build_ && any_build) || (alone_probe_ && any_probe);
    }

    // What goes out: a pair's types; or the first `count`, the left side's, with
    // MARK's mark after them.
    static std::vector<VType> OutTypes(const std::vector<VType>& types, size_t count, JoinMode mode) {
        if (!KeepsLeftRows(mode)) return types;
        std::vector<VType> out(types.begin(), types.begin() + static_cast<std::ptrdiff_t>(count));
        if (mode == JoinMode::MARK) out.push_back(VType{});
        return out;
    }

    // True when a row with this matched flag goes out: SEMI hands up the flagged
    // rows; ANTI and the outer joins the others; MARK every row.
    [[nodiscard]] bool Emits(uint8_t flag) const { return mode_ == JoinMode::MARK || (flag != 0) == (mode_ == JoinMode::SEMI); }

    // MARK's NULL rule for a left row no pair passed: with null_aware, NULL when the
    // subquery side has rows and the row's key or one of the side's keys is NULL.
    [[nodiscard]] bool NullAwareMarkIsNull(bool key_null) const {
        return null_aware_mark_ && SubqueryRows() > 0 && (key_null || SubqueryNullKeys() > 0);
    }

    // SEMI, ANTI and MARK: writes n pairs into the scratch batch and keeps those the
    // residual passes. Before that, MARK flags the left rows (offset base in matched)
    // whose pair passes its NULL predicate.
    template <typename ProbeColumn>
    void FlagPairs(ProbeColumn probe, const std::vector<ColumnBuffer>& build, ProbeLocal& l, uint32_t n, uint64_t base) const {
        ShapeBatch(l.pairs, types_);
        if (mark_null_ == nullptr) {
            EmitPairs(probe, build, l.pairs, l, n);
            return;
        }
        GatherPairs(probe, build, l.pairs, l, n);
        l.mark_sel = l.pairs.sel;
        mark_null_->Select(l.pairs, l.mark_sel, l.scratch);
        uint8_t* flags = l.matched.data() + base;
        for (uint32_t i = 0; i < l.mark_sel.Size(); ++i) flags[l.probe_rows[l.mark_sel[i]]] |= kMaybeFlag;
        if (residual_ != nullptr && n > 0) residual_->Select(l.pairs, l.pairs.sel, l.scratch);
    }

    // MARK: hands up m left rows, probe rows probe_rows[0..m), each with its mark from
    // flags (by probe row): 1 when a pair passed, NULL when one passed the NULL
    // predicate or the null-aware rule says so, else 0. key_nulls flags the rows'
    // NULL keys, or is null when none can be.
    template <typename ProbeColumn>
    void EmitMarked(ProbeColumn probe, Batch& out, ProbeLocal& l, uint32_t m, const uint8_t* flags, const uint8_t* key_nulls) const {
        EmitPadded(probe, out, l, m);
        if (m == 0) return;
        Vector& mark = out.slots[probe_slots_.size()];
        int64_t* values = mark.I64();
        for (uint32_t i = 0; i < m; ++i) {
            const uint32_t row = l.probe_rows[i];
            const uint8_t flag = flags[row];
            values[i] = (flag & kPassedFlag) != 0 ? 1 : 0;
            const bool null = (flag & kPassedFlag) == 0 && ((flag & kMaybeFlag) != 0 || NullAwareMarkIsNull(key_nulls != nullptr && key_nulls[row] != 0));
            if (null) mark.MutableNulls()[i] = 1;
        }
    }

    // A null-aware ANTI: the subquery side's rows and NULL keys. Building the left,
    // they're the probe rows, complete once the morsels are done.
    [[nodiscard]] uint64_t SubqueryRows() const { return build_left_ ? subquery_rows_.load(std::memory_order_relaxed) : table_->subquery_rows; }
    [[nodiscard]] uint64_t SubqueryNullKeys() const {
        return build_left_ ? subquery_null_keys_.load(std::memory_order_relaxed) : table_->subquery_null_keys;
    }

    // A null-aware ANTI whose subquery side holds a NULL key keeps no row.
    [[nodiscard]] bool EmitsNothing() const { return null_aware_ && SubqueryNullKeys() > 0; }

    // SEMI, ANTI and MARK: walks every pair of the batch into a scratch batch, keeping
    // the ones the residual passes as flags. Building the right side, the batch's kept
    // left rows then go out, its rows on disk waiting for the spill phase; building
    // the left, the pairs only flag build rows, which go out once every probe row is
    // seen. A null-aware ANTI counts the subquery side first: building the right, its
    // sink did; building the left, it's these probe rows.
    OpResult KeepLeftRows(Batch& in, Batch& out, ProbeLocal& l) const {
        const BuildTable& t = *table_;
        ShapeBatch(out, out_types_);
        out.Reset(0);
        const uint32_t active = in.Active();
        if (active == 0) return OpResult::NEED_INPUT;
        const bool nothing_built = t.store.rows == 0 && t.spilled_mask == 0;
        if (build_left_) {
            if (nothing_built && !null_aware_) return OpResult::NEED_INPUT;
            Normalize(ValuesFor(*key_, in, l.key_values, l.scratch), in.sel, active, rule_, l.keys);
            if (null_aware_) {
                subquery_rows_.fetch_add(active, std::memory_order_relaxed);
                const uint64_t nulls = l.keys.NullCount(active);
                if (nulls > 0) subquery_null_keys_.fetch_add(nulls, std::memory_order_relaxed);
            }
            if (nothing_built) return OpResult::NEED_INPUT;
        } else {
            if (EmitsNothing() || (nothing_built && mode_ == JoinMode::SEMI)) return OpResult::NEED_INPUT;
            Normalize(ValuesFor(*key_, in, l.key_values, l.scratch), in.sel, active, rule_, l.keys);
        }
        if (t.spilled_mask != 0) Divert(in, active, l);
        if (!build_left_) l.matched.assign(kBatchSize, 0);
        const auto probe = [&](size_t s) -> const Vector& { return in.slots[probe_slots_[s]]; };
        if (t.store.rows > 0) {
            ShapeBatch(l.pairs, types_);
            l.next_active = 0;
            l.resume = 0;
            while (l.next_active < active) {
                const uint32_t n = Pairs(in.sel, active, l);
                if (n == 0) continue;  // the walk is done
                FlagPairs(probe, t.store.columns, l, n, 0);
                if (build_left_) {
                    MarkBuildMatched(l.pairs, l);
                } else {
                    MarkMatched(l.pairs, l, 0);
                }
            }
        }
        CountInvalid(l.keys, active);
        if (build_left_) return OpResult::NEED_INPUT;

        const bool drop_null_keys = null_aware_ && SubqueryRows() > 0;
        uint32_t m = 0;
        for (uint32_t k = 0; k < active; ++k) {
            const uint32_t row = in.sel[k];
            if (l.keys.Diverted(k) || !Emits(l.matched[row]) || (drop_null_keys && l.keys.IsNull(k))) continue;
            l.probe_rows[m++] = row;
        }
        if (mode_ == JoinMode::MARK) {
            EmitMarked(probe, out, l, m, l.matched.data(), l.keys.nulls);
        } else {
            EmitPadded(probe, out, l, m);
        }
        return OpResult::NEED_INPUT;
    }

    // In-memory partitions holding rows; none when every build row went to disk or matches nothing.
    [[nodiscard]] size_t MemoryPartitions() const { return table_->store.rows > 0 ? table_->partitions.size() : 0; }

    // A kept build side: flags the build rows of the pairs the residual kept.
    // Several workers may flag one row at once; flags only go from 0 to 1.
    void MarkBuildMatched(const Batch& out, const ProbeLocal& l) const {
        std::atomic<uint8_t>* matched = table_->matched.get();
        for (uint32_t i = 0; i < out.Active(); ++i) {
            std::atomic<uint8_t>& flag = matched[l.build_rows[out.sel[i]]];
            if (flag.load(std::memory_order_relaxed) == 0) flag.store(1, std::memory_order_relaxed);
        }
    }

    // The same in the spill phase, where a loaded piece's flags are the worker's own.
    static void MarkLoadedMatched(const Batch& out, ProbeLocal& l) {
        for (uint32_t i = 0; i < out.Active(); ++i) l.build_matched[l.build_rows[out.sel[i]]] = 1;
    }

    // A kept build side: writes m build rows, rows build_rows[0..m) of build,
    // beside NULL probe slots, each side in its output slots.
    // SEMI and ANTI hand up the build rows alone, as the build side is the left.
    void EmitBuildPadded(const std::vector<ColumnBuffer>& build, Batch& out, ProbeLocal& l, uint32_t m) const {
        out.Reset(m);
        const size_t first_probe = build_left_ ? payload_count_ : 0;
        const size_t first_payload = build_left_ ? 0 : probe_slots_.size();
        for (size_t s = 0; s < payload_count_; ++s) Gather(build[kFirstKept + s], l.build_rows.data(), m, out.slots[first_payload + s]);
        if (keeps_left_) return;
        for (size_t s = 0; s < probe_slots_.size(); ++s) FillNulls(out.slots[first_probe + s], m);
        build_rows_padded_.fetch_add(m, std::memory_order_relaxed);
    }

    // Pads up to a batch of the loaded rows no pair kept; false when none
    // is left. Called once every probe block has passed them.
    bool PadLoaded(Batch& out, ProbeLocal& l) const {
        if (EmitsNothing()) return false;
        uint32_t m = 0;
        for (; l.build_pad_next < l.build_matched.size() && m < kBatchSize; ++l.build_pad_next) {
            if (Emits(l.build_matched[l.build_pad_next])) l.build_rows[m++] = static_cast<uint32_t>(l.build_pad_next);
        }
        if (m == 0) return false;
        EmitBuildPadded(l.table, out, l, m);
        return true;
    }

    // Pads up to a batch of an in-memory partition's rows no pair kept;
    // false when none is left.
    bool PadPartition(const Partition& p, Batch& out, ProbeLocal& l) const {
        if (EmitsNothing()) return false;
        const std::atomic<uint8_t>* matched = table_->matched.get();
        uint32_t m = 0;
        for (; l.unmatched_next < p.rows.size() && m < kBatchSize; ++l.unmatched_next) {
            const uint32_t g = p.rows[l.unmatched_next];
            if (Emits(matched[g].load(std::memory_order_relaxed))) l.build_rows[m++] = g;
        }
        if (m == 0) return false;
        EmitBuildPadded(table_->store.columns, out, l, m);
        return true;
    }

    // Pads up to a batch of the rows whose key matches nothing: those in memory,
    // then each file's blocks, one read at a time; false when none is left.
    // A null-aware ANTI with a subquery row passes over the rows whose key is NULL.
    bool PadUnmatchable(Batch& out, ProbeLocal& l) const {
        if (EmitsNothing()) return false;
        const bool skip_null_keys = null_aware_ && SubqueryRows() > 0;
        for (;;) {
            const std::vector<ColumnBuffer>& rows = l.stream_on_disk ? l.stream_block : table_->unmatched.columns;
            const size_t count = l.stream_on_disk ? l.stream_rows : table_->unmatched.rows;
            if (l.unmatched_next < count && skip_null_keys) {
                const std::vector<int64_t>& marks = rows[kHashColumn].i64;
                uint32_t m = 0;
                for (; l.unmatched_next < count && m < kBatchSize; ++l.unmatched_next) {
                    if (marks[l.unmatched_next] != kNullKeyMark) l.build_rows[m++] = static_cast<uint32_t>(l.unmatched_next);
                }
                if (m == 0) continue;
                EmitBuildPadded(rows, out, l, m);
                return true;
            }
            if (l.unmatched_next < count) {
                const auto m = static_cast<uint32_t>(std::min<size_t>(kBatchSize, count - l.unmatched_next));
                for (uint32_t i = 0; i < m; ++i) l.build_rows[i] = static_cast<uint32_t>(l.unmatched_next + i);
                l.unmatched_next += m;
                EmitBuildPadded(rows, out, l, m);
                return true;
            }
            if (NextBlock(l.stream_files, 0, l.stream_next) == nullptr) return false;
            for (ColumnBuffer& c : l.stream_block) ClearBuffer(c);
            l.stream_arena.Clear();
            ReadNext(l.stream_files, 0, l.stream_next, l.stream_block, l.stream_arena);
            l.stream_rows = l.stream_block[kHashColumn].i64.size();
            l.stream_on_disk = true;
            l.unmatched_next = 0;
        }
    }

    // Collects pairs from the cursor on, for the key form in use.
    uint32_t Pairs(const Selection& sel, uint32_t active, ProbeLocal& l) const {
        const ColumnBuffer& built = table_->store.columns[kKeyColumn];
        const BatchKeys& keys = l.keys;
        if (null_safe_) return SafePairs(sel, active, l, built);
        switch (rule_.form) {
            case KeyForm::I64: return Walk(sel, active, l, [&](uint32_t g, uint32_t k) { return built.i64[g] == keys.i64[k]; });
            case KeyForm::I128: return Walk(sel, active, l, [&](uint32_t g, uint32_t k) { return built.i128[g] == keys.i128[k]; });
            case KeyForm::F64: return Walk(sel, active, l, [&](uint32_t g, uint32_t k) { return built.f64[g] == keys.f64[k]; });
            case KeyForm::STR: return Walk(sel, active, l, [&](uint32_t g, uint32_t k) { return View(built.str[g]) == View(keys.str[k]); });
        }
        return 0;
    }

    // The same for NULL-safe keys: NULL meets NULL, NaN meets NaN, a value never meets NULL.
    uint32_t SafePairs(const Selection& sel, uint32_t active, ProbeLocal& l, const ColumnBuffer& built) const {
        const BatchKeys& keys = l.keys;
        const auto walk = [&](auto equal) {
            return Walk(sel, active, l, [&](uint32_t g, uint32_t k) {
                const bool null = NullKey(built, g);
                return null == keys.IsNull(k) && (null || equal(g, k));
            });
        };
        switch (rule_.form) {
            case KeyForm::I64: return walk([&](uint32_t g, uint32_t k) { return built.i64[g] == keys.i64[k]; });
            case KeyForm::I128: return walk([&](uint32_t g, uint32_t k) { return built.i128[g] == keys.i128[k]; });
            case KeyForm::F64: return walk([&](uint32_t g, uint32_t k) { return SameDoubleKey(built.f64[g], keys.f64[k]); });
            case KeyForm::STR: return walk([&](uint32_t g, uint32_t k) { return View(built.str[g]) == View(keys.str[k]); });
        }
        return 0;
    }

    // Walks each active row's chain from the cursor until a batch of pairs is full;
    // the cursor then points at the first entry not yet looked at.
    template <typename Equal>
    uint32_t Walk(const Selection& sel, uint32_t active, ProbeLocal& l, Equal equal) const {
        const BuildTable& t = *table_;
        const BatchKeys& keys = l.keys;
        // Most batches skip no row, so one flag test a row decides it.
        const bool every_row = keys.all_valid && !keys.any_diverted;
        uint32_t n = 0;
        for (; l.next_active < active; ++l.next_active) {
            const uint32_t k = l.next_active;
            if (!every_row && (!keys.Valid(k) || keys.Diverted(k))) continue;
            const uint64_t h = keys.hashes[k];
            const Partition& p = t.partitions[PartitionOf(h, t.bits)];
            uint32_t entry = l.resume != 0 ? l.resume : p.chains.buckets[h & p.chains.mask];
            l.resume = 0;
            for (; entry != 0; entry = p.chains.next[entry - 1]) {
                if (n == kBatchSize) {
                    l.resume = entry;
                    return n;
                }
                const uint32_t j = entry - 1;
                if (p.hashes[j] == h && equal(p.rows[j], k)) {
                    l.probe_rows[n] = sel[k];
                    l.build_rows[n] = p.rows[j];
                    ++n;
                }
            }
        }
        return n;
    }

    // Writes n pairs in output order, left side's slots first, keeping those the residual passes.
    // probe(s) is probe slot s's column: a batch's vector, or a spilled block's.
    template <typename ProbeColumn>
    void EmitPairs(ProbeColumn probe, const std::vector<ColumnBuffer>& build, Batch& out, ProbeLocal& l, uint32_t n) const {
        GatherPairs(probe, build, out, l, n);
        if (residual_ != nullptr && n > 0) residual_->Select(out, out.sel, l.scratch);
    }

    // Writes n pairs in output order, left side's slots first, every one of them.
    template <typename ProbeColumn>
    void GatherPairs(ProbeColumn probe, const std::vector<ColumnBuffer>& build, Batch& out, ProbeLocal& l, uint32_t n) const {
        out.Reset(n);
        const size_t first_probe = build_left_ ? payload_count_ : 0;
        const size_t first_payload = build_left_ ? 0 : probe_slots_.size();
        for (size_t s = 0; s < probe_slots_.size(); ++s) Gather(probe(s), l.probe_rows.data(), n, out.slots[first_probe + s]);
        for (size_t s = 0; s < payload_count_; ++s) Gather(build[kFirstKept + s], l.build_rows.data(), n, out.slots[first_payload + s]);
    }

    // A kept probe side: flags the probe rows of the pairs the residual kept. A pair's probe
    // position counts from base in matched. SINGLE raises on a row's second pair.
    void MarkMatched(const Batch& out, ProbeLocal& l, uint64_t base) const {
        uint8_t* matched = l.matched.data() + base;
        if (single_) {
            for (uint32_t i = 0; i < out.Active(); ++i) {
                uint8_t& flag = matched[l.probe_rows[out.sel[i]]];
                if (flag != 0) throw DatabaseException(sqlstate::kCardinalityViolation, kSecondRowText);
                flag = kPassedFlag;
            }
            return;
        }
        for (uint32_t i = 0; i < out.Active(); ++i) matched[l.probe_rows[out.sel[i]]] = kPassedFlag;
    }

    // A kept probe side: puts the batch's rows no pair kept in probe_rows; rows on disk wait
    // for the spill phase. Returns how many.
    static uint32_t CollectUnmatched(const Batch& in, uint32_t active, ProbeLocal& l) {
        uint32_t m = 0;
        for (uint32_t k = 0; k < active; ++k) {
            const uint32_t row = in.sel[k];
            if (l.matched[row] == 0 && !l.keys.Diverted(k)) l.probe_rows[m++] = row;
        }
        return m;
    }

    // A kept probe side: writes m padded rows, probe rows probe_rows[0..m) beside NULL build slots.
    // SEMI and ANTI hand up the probe rows alone, as the probe side is the left.
    template <typename ProbeColumn>
    void EmitPadded(ProbeColumn probe, Batch& out, ProbeLocal& l, uint32_t m) const {
        out.Reset(m);
        if (m == 0) return;
        const size_t first_probe = build_left_ ? payload_count_ : 0;
        const size_t first_payload = build_left_ ? 0 : probe_slots_.size();
        for (size_t s = 0; s < probe_slots_.size(); ++s) Gather(probe(s), l.probe_rows.data(), m, out.slots[first_probe + s]);
        if (keeps_left_) return;
        for (size_t s = 0; s < payload_count_; ++s) FillNulls(out.slots[first_payload + s], m);
        probe_rows_padded_.fetch_add(m, std::memory_order_relaxed);
    }

    // A kept probe side: pads up to a batch of the block's unmatched rows; false when none's left.
    // MARK hands up every row with its mark; a row on disk never has a NULL key.
    template <typename ProbeColumn>
    bool PadBlock(ProbeColumn probe, Batch& out, ProbeLocal& l) const {
        const uint8_t* matched = l.matched.data() + (l.piece.chunked ? l.probe_base : 0);
        uint32_t m = 0;
        for (; l.pad_next < l.block_rows && m < kBatchSize; ++l.pad_next) {
            if (Emits(matched[l.pad_next])) l.probe_rows[m++] = l.pad_next;
        }
        if (m == 0) return false;
        if (mode_ == JoinMode::MARK) {
            EmitMarked(probe, out, l, m, matched, nullptr);
        } else {
            EmitPadded(probe, out, l, m);
        }
        return true;
    }

    // Tests: counts the batch's rows whose key can match nothing, once its walk is done.
    void CountInvalid(const BatchKeys& keys, uint32_t active) const {
        if (keys.all_valid) return;
        const auto n = std::count(keys.valid.begin(), keys.valid.begin() + active, uint8_t{0});
        if (n > 0) probe_rows_invalid_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
    }

    // Writes the batch's rows of spilled partitions to disk (key, hash, probe slots),
    // then marks them diverted so the walk skips them. Rows that can't match never go.
    void Divert(const Batch& in, uint32_t active, ProbeLocal& l) const {
        const uint64_t mask = table_->spilled_mask;
        BatchKeys& keys = l.keys;
        uint32_t n = 0;

        for (uint32_t k = 0; k < active; ++k) {
            if (!keys.Valid(k)) continue;
            const size_t q = SpillPartitionOf(keys.hashes[k], 0);
            if ((mask >> q & 1) == 0) continue;
            l.order[n] = k;
            l.part_of[n] = static_cast<uint8_t>(q);
            ++n;
        }
        if (n == 0) return;

        ColumnStore& d = l.diverted_rows;
        ClearStore(d);
        AppendKeysAt(keys, rule_.form, l.order.data(), n, d.columns[kKeyColumn], d.arena);

        for (uint32_t i = 0; i < n; ++i) d.columns[kHashColumn].i64.push_back(static_cast<int64_t>(keys.hashes[l.order[i]]));
        for (uint32_t i = 0; i < n; ++i) l.pick.Data()[i] = in.sel[l.order[i]];
        l.pick.Resize(n);
        for (size_t s = 0; s < probe_slots_.size(); ++s) Append(in.slots[probe_slots_[s]], l.pick, d.columns[kFirstKept + s], d.arena);
        d.rows = n;
        if (!l.writer) l.writer = std::make_unique<PartitionedWriter>(probe_arrays_, SpillDirectory(l.temp_dir), l.counters, &l.reservation);
        l.writer->AddByPartition(ColumnsOf(d.columns), l.part_of.data(), n);
        probe_rows_diverted_.fetch_add(n, std::memory_order_relaxed);

        std::fill(keys.diverted.begin(), keys.diverted.begin() + active, 0);
        keys.any_diverted = true;
        for (uint32_t i = 0; i < n; ++i) keys.diverted[l.order[i]] = 1;
    }

    // The next recorded block of one partition across
    // files, past the cursor; null at the end.
    static const uint64_t* NextBlock(const std::vector<const SpillFile*>& files, size_t partition, const BlockCursor& at) {
        BlockCursor c = at;
        while (c.file < files.size()) {
            const std::vector<uint64_t>& blocks = files[c.file]->blocks[partition];
            if (c.block < blocks.size()) return &blocks[c.block];
            ++c.file;
            c.block = 0;
        }
        return nullptr;
    }

    // Reads the block at the cursor into out
    // (appending), strings into arena, and moves past it.
    static void ReadNext(const std::vector<const SpillFile*>& files, size_t partition, BlockCursor& at, std::vector<ColumnBuffer>& out, StringArena& arena) {
        while (files[at.file]->blocks[partition].size() <= at.block) {
            ++at.file;
            at.block = 0;
        }
        const SpillFile& file = *files[at.file];
        file.ReadBlockAt(file.blocks[partition][at.block], out, arena);
        ++at.block;
    }

    // True when the reservation can grow at all (no rows are loaded here): a grant,
    // or one free floor step on a worker shared by several breakers.
    // Without it no split could fit, so the piece loads in chunks instead.
    [[nodiscard]] static bool CanHoldMore(ProbeLocal& l) {
        if (!l.reservation.Grow(1)) return false;
        l.reservation.Shrink(1);  // keeps what it took as a spare for the split
        return true;
    }

    // Loads the build rows whole if they fit, else splits at the next level.
    // At the deepest level, with no grant to spare, or after a one-part split: chunks.
    void StartPiece(SpillPiece piece, ProbeLocal& l) const {
        l.piece = std::move(piece);
        const size_t q = l.piece.partition;
        // Raises the deepest level seen to this piece's.
        for (int seen = deepest_level_.load(std::memory_order_relaxed); seen < l.piece.level;) {
            if (deepest_level_.compare_exchange_weak(seen, l.piece.level, std::memory_order_relaxed)) break;
        }
        uint64_t rows = 0;
        uint64_t bytes = 0;
        for (const SpillFile* f : l.piece.build) {
            rows += f->rows[q];
            bytes += f->bytes[q];
        }
        const size_t cap = table_->load_rows;
        const bool over_cap = cap != 0 && rows > cap;
        // Spilled bytes include the blocks' NULL flags; zeros padded while loading aren't counted.
        const size_t estimate = bytes + rows * loaded_string_extra_;
        bool fits = false;

        if (!l.piece.chunked && !over_cap && rows <= kMaxBuildRows) fits = l.reservation.Grow(estimate);
        if (fits) {
            l.counted = estimate;
            LoadWhole(l, rows);
        } else {
            if (!l.piece.chunked) {
                // A piece with no probe rows pairs nothing, so splitting it can't help.
                if (!l.piece.probe.empty() && l.piece.level < kMaxSpillLevel && (over_cap || CanHoldMore(l))) {
                    Split(l);
                    return;
                }
                l.piece.chunked = true;
            }
            chunked_pieces_.fetch_add(1, std::memory_order_relaxed);
            l.next_build = BlockCursor{};
            if (track_probe_) StartPieceFlags(l);
            LoadChunk(l);
        }
        l.in_piece = true;
    }

    // A kept probe side: a chunked piece keeps a byte per probe row across its chunks,
    // counted while the reservation allows; refused, they're kept anyway.
    static void StartPieceFlags(ProbeLocal& l) {
        uint64_t rows = 0;
        for (const SpillFile* f : l.piece.probe) rows += f->rows[l.piece.partition];
        l.matched.assign(rows, 0);
        if (l.reservation.Grow(rows)) l.mask_counted = rows;
    }

    // A kept probe side: a new probe block's padding starts at its first row. A chunked piece's
    // last pass only pads, so its pairs are skipped.
    static void StartBlockPadding(ProbeLocal& l) {
        l.pad_next = 0;
        if (!l.piece.chunked) {
            l.matched.assign(l.block_rows, 0);
        } else if (l.pad_pass) {
            l.block_next = l.block_rows;
        }
    }

    // A kept probe side: every chunk has run; the build rows go, the probe blocks stream again.
    static void StartPadPass(ProbeLocal& l) {
        ClearTable(l);
        l.pad_pass = true;
        RestartProbe(l);
    }

    // Every build block of the piece, into a table sized for them.
    void LoadWhole(ProbeLocal& l, uint64_t rows) const {
        l.table.assign(build_arrays_.size(), ColumnBuffer{});
        for (size_t c = 0; c < build_arrays_.size(); ++c) Reserve(l.table[c], build_arrays_[c], rows);
        BlockCursor at;
        while (NextBlock(l.piece.build, l.piece.partition, at) != nullptr) ReadNext(l.piece.build, l.piece.partition, at, l.table, l.table_arena);
        assert(l.table[kHashColumn].i64.size() == rows && "a piece loads every row its files recorded");
        Index(l);
    }

    // The next chunk of the piece's build rows: blocks while the reservation grows, at least
    // one even when it can't (that block stays uncounted), then the probe rows stream again.
    void LoadChunk(ProbeLocal& l) const {
        ClearTable(l);
        l.table.resize(build_arrays_.size());
        const size_t cap = table_->load_rows;
        while (NextBlock(l.piece.build, l.piece.partition, l.next_build) != nullptr) {
            ReadNext(l.piece.build, l.piece.partition, l.next_build, l.table, l.table_arena);
            const size_t rows = l.table[kHashColumn].i64.size();
            const size_t held = rows * loaded_row_bytes_ + l.table_arena.BytesHeld() + NullFlagBytes(l.table);
            if (held > l.counted) {
                if (!l.reservation.Grow(held - l.counted)) break;
                l.counted = held;
            }
            if ((cap != 0 && rows >= cap) || rows >= kMaxBuildRows / 2) break;
        }
        Index(l);
    }

    // Chains the loaded rows and counts the load. A kept build side
    // starts their flags, counted with the rows.
    void Index(ProbeLocal& l) const {
        const std::vector<int64_t>& hashes = l.table[kHashColumn].i64;
        LinkChains(hashes.data(), hashes.size(), l.chains);
        loads_.fetch_add(1, std::memory_order_relaxed);
        if (track_build_) {
            l.build_matched.assign(hashes.size(), 0);
            l.build_pad_next = 0;
        }
        RestartProbe(l);
    }

    // The piece's probe rows start again from their first block.
    static void RestartProbe(ProbeLocal& l) {
        l.next_probe = BlockCursor{};
        l.block_rows = 0;
        l.block_next = 0;
        l.block_resume = 0;
        l.probe_base = 0;
        l.pad_next = 0;
    }

    // Reads the piece's next probe block in place
    // of the last; false when none is left.
    static bool NextProbeBlock(ProbeLocal& l) {
        if (NextBlock(l.piece.probe, l.piece.partition, l.next_probe) == nullptr) return false;
        l.probe_base += l.block_rows;
        for (ColumnBuffer& c : l.block) ClearBuffer(c);
        l.block_arena.Clear();
        ReadNext(l.piece.probe, l.piece.partition, l.next_probe, l.block, l.block_arena);
        l.block_rows = static_cast<uint32_t>(l.block[kHashColumn].i64.size());
        l.block_next = 0;
        l.block_resume = 0;
        return true;
    }

    // Frees the loaded rows, and their flags, and uncounts them.
    static void ClearTable(ProbeLocal& l) {
        l.table.clear();
        l.table.shrink_to_fit();
        l.table_arena = StringArena();
        l.chains = ChainIndex();
        std::vector<uint8_t>().swap(l.build_matched);
        if (l.counted > 0) l.reservation.Shrink(std::exchange(l.counted, 0));
    }

    // The piece is done: its rows go, the probe block's memory stays for the next.
    // A chunked piece's flags go too, and their count.
    static void EndPiece(ProbeLocal& l) {
        ClearTable(l);
        l.in_piece = false;
        RestartProbe(l);
        l.pad_pass = false;
        if (l.piece.chunked) std::vector<uint8_t>().swap(l.matched);
        if (l.mask_counted > 0) l.reservation.Shrink(std::exchange(l.mask_counted, 0));
    }

    // Collects pairs from the probe block's cursor on, for the key form in use.
    uint32_t BlockPairs(ProbeLocal& l) const {
        const ColumnBuffer& built = l.table[kKeyColumn];
        const ColumnBuffer& probe = l.block[kKeyColumn];
        if (null_safe_) return SafeBlockPairs(l, built, probe);
        switch (rule_.form) {
            case KeyForm::I64: return WalkBlock(l, [&](uint32_t g, uint32_t i) { return built.i64[g] == probe.i64[i]; });
            case KeyForm::I128: return WalkBlock(l, [&](uint32_t g, uint32_t i) { return built.i128[g] == probe.i128[i]; });
            case KeyForm::F64: return WalkBlock(l, [&](uint32_t g, uint32_t i) { return built.f64[g] == probe.f64[i]; });
            case KeyForm::STR: return WalkBlock(l, [&](uint32_t g, uint32_t i) { return View(built.str[g]) == View(probe.str[i]); });
        }
        return 0;
    }

    // The same for NULL-safe keys, whose NULL flags came along to disk.
    uint32_t SafeBlockPairs(ProbeLocal& l, const ColumnBuffer& built, const ColumnBuffer& probe) const {
        const auto walk = [&](auto equal) {
            return WalkBlock(l, [&](uint32_t g, uint32_t i) {
                const bool null = NullKey(built, g);
                return null == NullKey(probe, i) && (null || equal(g, i));
            });
        };
        
        switch (rule_.form) {
            case KeyForm::I64: return walk([&](uint32_t g, uint32_t i) { return built.i64[g] == probe.i64[i]; });
            case KeyForm::I128: return walk([&](uint32_t g, uint32_t i) { return built.i128[g] == probe.i128[i]; });
            case KeyForm::F64: return walk([&](uint32_t g, uint32_t i) { return SameDoubleKey(built.f64[g], probe.f64[i]); });
            case KeyForm::STR: return walk([&](uint32_t g, uint32_t i) { return View(built.str[g]) == View(probe.str[i]); });
        }
        return 0;
    }

    // Walks each probe block row's chain over the loaded rows until a batch of
    // pairs is full; the cursor then points at the first entry not yet looked at.
    template <typename Equal>
    uint32_t WalkBlock(ProbeLocal& l, Equal equal) const {
        const ChainIndex& c = l.chains;
        const std::vector<int64_t>& built = l.table[kHashColumn].i64;
        const std::vector<int64_t>& probe = l.block[kHashColumn].i64;
        uint32_t n = 0;
        for (; l.block_next < l.block_rows; ++l.block_next) {
            const uint32_t i = l.block_next;
            const auto h = static_cast<uint64_t>(probe[i]);
            uint32_t entry = l.block_resume != 0 ? l.block_resume : c.buckets[h & c.mask];
            l.block_resume = 0;
            for (; entry != 0; entry = c.next[entry - 1]) {
                if (n == kBatchSize) {
                    l.block_resume = entry;
                    return n;
                }

                const uint32_t g = entry - 1;
                if (static_cast<uint64_t>(built[g]) == h && equal(g, i)) {
                    l.probe_rows[n] = i;
                    l.build_rows[n] = g;
                    ++n;
                }
            }
        }
        return n;
    }

    // Writes both sides again by next-level partition and queues each part with rows on both,
    // or with rows of a side the join keeps. A one-part split
    // marks its part chunked, since splitting again can't help.
    void Split(ProbeLocal& l) const {
        const SpillPiece in = l.piece;
        const int level = in.level + 1;
        splits_.fetch_add(1, std::memory_order_relaxed);
        std::unique_ptr<SpillFile> build = Repartition(in.build, in.partition, level, build_arrays_, l);

        if (build == nullptr) return;
        std::unique_ptr<SpillFile> probe = Repartition(in.probe, in.partition, level, probe_arrays_, l);
        if (probe == nullptr) return;
        const SpillFile* b = build.get();
        const SpillFile* p = probe.get();

        l.splits.push_back(SplitFiles{std::move(build), std::move(probe), l.pieces.size()});
        const auto parts = std::count_if(b->rows.begin(), b->rows.end(), [](uint64_t rows) { return rows > 0; });
        for (size_t q = 0; q < kSpillPartitions; ++q) {
            const bool any_build = b->rows[q] > 0;
            const bool any_probe = p->rows[q] > 0;
            if (!KeepsPiece(any_build, any_probe)) continue;
            SpillPiece next;
            next.build = {b};
            if (any_probe) next.probe = {p};
            next.partition = q;
            next.level = level;
            next.chunked = parts == 1 && b->rows[q] > 0;
            l.pieces.push_back(std::move(next));
        }
    }

    // One side's rows of a partition, written again by
    // their partition at `level`, a block at a time.
    std::unique_ptr<SpillFile> Repartition(const std::vector<const SpillFile*>& files, size_t partition, int level, const std::vector<ValueArray>& arrays, ProbeLocal& l) const {
        PartitionedWriter writer(arrays, SpillDirectory(l.temp_dir), l.counters, &l.reservation);
        BlockCursor at;
        
        while (NextBlock(files, partition, at) != nullptr) {
            for (ColumnBuffer& c : l.moving) ClearBuffer(c);
            l.moving_arena.Clear();
            ReadNext(files, partition, at, l.moving, l.moving_arena);
            const std::vector<int64_t>& hashes = l.moving[kHashColumn].i64;
            l.part_of.resize(std::max<size_t>(l.part_of.size(), hashes.size()));
            for (size_t r = 0; r < hashes.size(); ++r) l.part_of[r] = static_cast<uint8_t>(SpillPartitionOf(static_cast<uint64_t>(hashes[r]), level));
            writer.AddByPartition(ColumnsOf(l.moving), l.part_of.data(), hashes.size());
        }
        std::optional<SpillFile> file = writer.TakeFile();
        return file ? std::make_unique<SpillFile>(std::move(*file)) : nullptr;
    }

    std::unique_ptr<CompiledExpr> key_;
    KeyRule rule_;
    std::vector<uint32_t> probe_slots_;
    size_t payload_count_;
    std::vector<VType> types_;
    std::unique_ptr<CompiledExpr> residual_;
    std::unique_ptr<CompiledExpr> mark_null_;  // MARK's NULL predicate, over a pair; may be null
    bool build_left_;
    bool pad_probe_;                        // the probe side is kept: its rows no pair keeps go out padded
    bool pad_build_;                        // the build side is kept: its rows no pair keeps go out padded
    JoinMode mode_;
    bool keeps_left_;                       // SEMI, ANTI or MARK: the left side's rows go out, never pairs
    bool null_aware_;                       // a null-aware ANTI
    bool null_aware_mark_;                  // a null-aware MARK
    bool single_;                           // SINGLE: a left row's second passing pair raises
    bool null_safe_;                        // NULL-safe keys
    bool track_probe_;                      // the probe rows get matched flags: a kept probe side, or SEMI, ANTI or MARK building the right
    bool track_build_;                      // the build rows do: a kept build side, or SEMI or ANTI building the left (MARK never does)
    bool alone_probe_;                      // a spilled piece with probe rows alone still runs
    bool alone_build_;                      // and one with build rows alone
    std::vector<VType> out_types_;          // what goes out: a pair's types, or the left side's (and MARK's mark)
    std::vector<ValueArray> build_arrays_;  // spilled build rows: key, hash, payload
    std::vector<ValueArray> probe_arrays_;  // spilled probe rows: key, hash, probe slots
    size_t loaded_row_bytes_;               // a loaded row's bytes beside its strings
    size_t loaded_string_extra_;            // a loaded row's bytes past its spilled bytes
    std::shared_ptr<const BuildTable> table_;
    // Per worker, the files its diverted rows went to. Sized on the calling thread;
    // each worker appends only to its own, between phases.
    mutable std::vector<std::vector<SpillFile>> probe_files_;
    HashJoinInfo done_info_;  // what TableInfo said when the pipeline finished
    mutable std::atomic<size_t> partitions_started_{0};
    mutable std::atomic<size_t> splits_{0};
    mutable std::atomic<size_t> chunked_pieces_{0};
    mutable std::atomic<size_t> loads_{0};
    mutable std::atomic<int> deepest_level_{0};
    mutable std::atomic<uint64_t> probe_rows_diverted_{0};
    mutable std::atomic<uint64_t> probe_rows_invalid_{0};
    mutable std::atomic<uint64_t> probe_rows_padded_{0};
    mutable std::atomic<uint64_t> build_rows_padded_{0};
    mutable std::atomic<uint64_t> subquery_rows_{0};       // a null-aware ANTI building its left side: the probe rows
    mutable std::atomic<uint64_t> subquery_null_keys_{0};  // and their NULL keys
};

}  // namespace

// The sink and operator share the built table, so neither outlives what it reads.
// Spilled rows share one layout: the key in the shared form, its hash, kept slots.
std::pair<std::unique_ptr<Sink>, std::unique_ptr<Operator>> MakeHashJoin(JoinSpec spec) {
    if (spec.build_key == nullptr || spec.probe_key == nullptr) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's hash join needs both keys");
    const bool mark = spec.mode == JoinMode::MARK;
    if ((mark || spec.mode == JoinMode::SINGLE) && spec.build_left) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor's hash join can't build a MARK or SINGLE join's left side");
    }
    if (spec.mode == JoinMode::SINGLE && (!spec.left_outer || spec.right_outer)) throw DatabaseException(sqlstate::kInternalError, "the parallel executor runs a SINGLE join as a LEFT join");
    if (mark && (spec.left_outer || spec.right_outer)) throw DatabaseException(sqlstate::kInternalError, "the parallel executor's hash join can't be outer and MARK at once");
    const bool keeps_left = KeepsLeftRows(spec.mode);
    if (keeps_left && (spec.left_outer || spec.right_outer)) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor's hash join can't be outer and SEMI or ANTI at once");
    }
    if (spec.mark_null != nullptr && !mark) throw DatabaseException(sqlstate::kInternalError, "the parallel executor takes a NULL predicate only on a MARK join");
    if (spec.null_aware && spec.residual != nullptr) {
        throw DatabaseException(sqlstate::kInternalError, mark ? "a null-aware mark join can't take a residual" : "a null-aware anti join can't take a residual");
    }
    if (spec.null_aware && spec.null_safe) throw DatabaseException(sqlstate::kInternalError, "a null-aware join can't take NULL-safe keys");
    if (spec.types.size() != spec.build_payload.size() + spec.probe_slots.size()) {
        throw DatabaseException(sqlstate::kInternalError, "the parallel executor's hash join spec has mismatched lists");
    }
    const VType build = spec.build_key->Type();
    const VType probe = spec.probe_key->Type();
    const auto rules = spec.build_left ? KeyRules(build, probe) : KeyRules(probe, build);
    const KeyRule build_rule = spec.build_left ? rules.first : rules.second;
    const KeyRule probe_rule = spec.build_left ? rules.second : rules.first;

    const size_t payload_count = spec.build_payload.size();
    const size_t probe_count = spec.probe_slots.size();
    const auto payload_at = spec.types.begin() + static_cast<std::ptrdiff_t>(spec.build_left ? 0 : probe_count);
    const auto probe_at = spec.types.begin() + static_cast<std::ptrdiff_t>(spec.build_left ? payload_count : 0);
    std::vector<ValueArray> build_arrays = RowArrays(build_rule.form, std::vector<VType>(payload_at, payload_at + static_cast<std::ptrdiff_t>(payload_count)));
    std::vector<ValueArray> probe_arrays = RowArrays(probe_rule.form, std::vector<VType>(probe_at, probe_at + static_cast<std::ptrdiff_t>(probe_count)));

    SharedOutput<BuildTable> table;
    std::shared_ptr<const BuildTable> reader = table.Reader();
    // A kept build side keeps rows matching nothing and flags the rest. So does an ANTI
    // building its left side; a SEMI there only flags, as rows matching nothing never go.
    // A null-aware MARK counts its right side as a null-aware ANTI building the right does.
    BuildKeeps keeps;
    const bool null_aware = spec.null_aware && (spec.mode == JoinMode::ANTI || mark);
    keeps.null_safe = spec.null_safe;
    if (keeps_left) {
        keeps.flags = spec.build_left;
        keeps.unmatched = spec.build_left && spec.mode == JoinMode::ANTI;
        keeps.counts = null_aware && !spec.build_left;
        keeps.null_marks = null_aware && spec.build_left;
    } else {
        keeps.unmatched = spec.build_left ? spec.left_outer : spec.right_outer;
        keeps.flags = keeps.unmatched;
    }
    auto sink = std::make_unique<BuildSink>(std::move(spec.build_key), build_rule, spec.build_payload, build_arrays, keeps, std::move(table));
    auto op = std::make_unique<ProbeOperator>(std::move(spec), probe_rule, std::move(build_arrays), std::move(probe_arrays), std::move(reader));
    return {std::move(sink), std::move(op)};
}

// Enough partitions for about kJoinRowsPerPartition rows each, and at least one per thread.
size_t JoinPartitionCount(size_t rows, unsigned threads) {
    if (rows <= kJoinRowsPerPartition) return 1;
    const size_t want = std::max<size_t>({2, threads, (rows + kJoinRowsPerPartition - 1) / kJoinRowsPerPartition});
    size_t partitions = 2;
    while (partitions < want && partitions < kMaxJoinPartitions) partitions *= 2;
    return partitions;
}

// Only the probe operator knows its build side.
std::optional<HashJoinInfo> InspectHashJoin(const Operator& op) {
    const auto* probe = dynamic_cast<const ProbeOperator*>(&op);
    if (probe == nullptr) return std::nullopt;
    return probe->Info();
}

// Read once per join, by its build side's Finalize.
void SetHashJoinLoadRowsForTest(size_t most) {
    test_load_rows = most;
}

// Read by the compiler, once per hash join.
void SetHashJoinBuildSideForTest(int side) {
    test_build_side = side;
}

// The side the last SetHashJoinBuildSideForTest asked for.
int HashJoinBuildSideForTest() {
    return test_build_side;
}

}  // namespace shilmandb::parallel
