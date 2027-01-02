#include "executor/parallel/key_hash.hpp"
#include "executor/parallel/column_buffer.hpp"

namespace shilmandb::parallel::detail {

namespace {

// HashKey for a key with NULL rows: a NULL folds kNullKeyBits, never its placeholder,
// so every NULL hashes alike and a coded NULL never takes entry 0's hash.
void HashNullableKey(const Vector& v, const Selection& sel, uint32_t n, uint64_t* hashes, std::vector<uint64_t>& entry_hashes) {
    const uint8_t* nulls = v.Nulls();
    const auto fold = [&](auto bits) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = sel[i];
            hashes[i] = FoldKey(hashes[i], nulls[row] != 0 ? kNullKeyBits : bits(row));
        }
    };

    switch (ArrayOf(v.Type())) {
        case ValueArray::I64: {
            const int64_t* a = v.I64();
            fold([a](uint32_t row) { return static_cast<uint64_t>(a[row]); });
            break;
        }
        case ValueArray::I128: {
            const __int128* a = v.I128();
            fold([a](uint32_t row) { return WideBits(a[row]); });
            break;
        }
        case ValueArray::F64: {
            const double* a = v.F64();
            fold([a](uint32_t row) { return DoubleBits(a[row]); });
            break;
        }
        case ValueArray::STR:
            if (HashEntries(v, n, entry_hashes)) {
                const uint32_t* codes = v.Codes();
                fold([&entry_hashes, codes](uint32_t row) { return entry_hashes[codes[row]]; });
                break;
            }
            fold([&v](uint32_t row) { return HashBytes(View(v.StrAt(row))); });
            break;
    }
}

}  // namespace

// The NULL-aware loop only for a batch that has any.
void HashKey(const Vector& v, const Selection& sel, uint32_t n, uint64_t* hashes, std::vector<uint64_t>& entry_hashes) {
    if (v.Nulls() != nullptr) {
        HashNullableKey(v, sel, n, hashes, entry_hashes);
        return;
    }
    switch (ArrayOf(v.Type())) {
        case ValueArray::I64: {
            const int64_t* a = v.I64();
            for (uint32_t i = 0; i < n; ++i) hashes[i] = FoldKey(hashes[i], static_cast<uint64_t>(a[sel[i]]));
            break;
        }
        case ValueArray::I128: {
            const __int128* a = v.I128();
            for (uint32_t i = 0; i < n; ++i) hashes[i] = FoldKey(hashes[i], WideBits(a[sel[i]]));
            break;
        }
        case ValueArray::F64: {
            const double* a = v.F64();
            for (uint32_t i = 0; i < n; ++i) hashes[i] = FoldKey(hashes[i], DoubleBits(a[sel[i]]));
            break;
        }
        case ValueArray::STR:
            if (HashEntries(v, n, entry_hashes)) {
                const uint32_t* codes = v.Codes();
                for (uint32_t i = 0; i < n; ++i) hashes[i] = FoldKey(hashes[i], entry_hashes[codes[sel[i]]]);
                break;
            }
            for (uint32_t i = 0; i < n; ++i) hashes[i] = FoldKey(hashes[i], HashBytes(View(v.StrAt(sel[i]))));
            break;
    }
}

}  // namespace shilmandb::parallel::detail
