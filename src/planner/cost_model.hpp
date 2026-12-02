#pragma once

#include "catalog/schema.hpp"
#include "catalog/table_stats.hpp"
#include "parser/ast.hpp"
#include "types/types.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace shilmandb {

// What a scan costs, in microseconds. The CPU parts were measured on this engine; the page
// reads depend on where pages come from, so they follow the storage.
struct ScanCosts {
    static constexpr double kCachedPageReadUs = 0.6;   // from the OS file cache
    static constexpr double kDirectPageReadUs = 50.0;  // macOS direct I/O, to the SSD
    static constexpr double kScanRowUs = 0.06;         // CPU per row a sequential scan reads and filters
    static constexpr double kIndexRowUs = 0.07;        // CPU per row an index scan returns

    double seq_page_us{kCachedPageReadUs};
    double random_page_us{kCachedPageReadUs};
    double scan_row_us{kScanRowUs};
    double index_row_us{kIndexRowUs};

    // Both kinds of page read cost `us`; the CPU parts keep their measured values.
    [[nodiscard]] static constexpr ScanCosts ForPageRead(double us) { return {us, us, kScanRowUs, kIndexRowUs}; }
};

// What the parallel executor's scans of a columnar table cost, in microseconds.
// Fitted by least squares from forced seq and index plans, timed at 1 thread
// at SF=0.1 and SF=1 (2026-11-18); they pick the faster plan in all 22 measured cases.
// Index fetches assume scattered positions, so a range on a clustered key is overpriced.
struct ColumnarScanCosts {
    static constexpr double kPageUs = 0.0993;
    static constexpr double kValueUs = 0.00194;
    static constexpr double kIndexEntryUs = 0.0373;
    static constexpr double kPositionUs = 0.00290;

    double page_us{kPageUs};               // one chunk page through the pool
    double value_us{kValueUs};             // one value decoded and filtered by the parallel scan
    double index_entry_us{kIndexEntryUs};  // one B+tree entry walked
    double position_us{kPositionUs};       // one position decoded per read column
};

// Pages a position-ordered fetch touches: p * (1 - (1 - 1/p)^k) for k positions over p pages.
[[nodiscard]] double ExpectedPagesTouched(double pages, double positions);

struct CostModel {
    static constexpr double kMinSelectivity = 0.001;        
    static constexpr double kOpenRangeSelectivity = 0.33;   // heuristic for col > v / col < v
    static constexpr double kDefaultSelectivity = 0.1;      
    static constexpr double kIsNullSelectivity = 0.1;       // col IS NULL
    static constexpr double kIsNotNullSelectivity = 0.9;    // col IS NOT NULL
    static constexpr int kBTreeFanOut = 500;                // ~PAGE_SIZE / (key + pointer + overhead)

    [[nodiscard]] static double EstimateTablePages(uint64_t row_count, const Schema& schema);
    [[nodiscard]] static int EstimateTreeHeight(uint64_t row_count, TypeId key_type);

    // Fraction of rows that pass every predicate in `conjuncts` (an AND list). Range comparisons
    // on one column are merged into a single interval and priced from the column's min and max.
    // With `only_column`, predicates on other columns count as 1.0 (how one index is priced).
    [[nodiscard]] static double EstimateSelectivity(const std::vector<const Expression*>& conjuncts, const TableStats& stats, std::string_view only_column = {});

    // False only when some conjunct can't be true for any value in the ranges.
    // Anything it doesn't understand, or a column with no range, may match.
    [[nodiscard]] static bool MayMatch(const std::vector<const Expression*>& conjuncts, const std::unordered_map<std::string, MinMax>& ranges);

    // Rows a table's own filters keep: row_count * selectivity, at least 1 (0 for an empty table).
    [[nodiscard]] static double EstimateFilteredRows(const std::vector<const Expression*>& filters, const TableStats& stats);

    // The table's real page count when the stats have one, else an estimate from its row count.
    [[nodiscard]] static double TablePages(const TableStats& stats, const Schema& schema);

    [[nodiscard]] static double SeqScanCost(const TableStats& stats, const Schema& schema, const ScanCosts& costs = ScanCosts{});
    [[nodiscard]] static double IndexScanCost(uint64_t row_count, double selectivity, TypeId key_type, const ScanCosts& costs = ScanCosts{});
};

}  // namespace shilmandb
