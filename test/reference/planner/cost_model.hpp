#pragma once

#include "catalog/schema.hpp"
#include "catalog/table_stats.hpp"
#include "parser/ast.hpp"
#include "planner/cost_model.hpp"
#include "types/types.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace shilmandb::reference {

// Row and scan estimates, priced with the ScanCosts formulas only, and the row-group
// skip test the frozen columnar scan uses.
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

    [[nodiscard]] static double SeqScanCost(const TableStats& stats, const Schema& schema, const ScanCosts& costs);
    [[nodiscard]] static double IndexScanCost(uint64_t row_count, double selectivity, TypeId key_type, const ScanCosts& costs);
};

}  // namespace shilmandb::reference
