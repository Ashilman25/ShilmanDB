#pragma once
#include "executor/parallel/pipeline.hpp"
#include "parser/ast.hpp"
#include "types/types.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shilmandb::parallel {

// One column of constant rows, every row's value in the array its type uses.
// A NULL row holds a placeholder there.
struct ValuesColumn {
    VType type;
    std::vector<int64_t> i64;    // INTEGER, DATE and narrow DECIMAL
    std::vector<__int128> i128;  // wide DECIMAL
    std::vector<double> f64;     // DOUBLE
    std::vector<std::string> str;
    std::vector<uint8_t> nulls;  // 1 = NULL, one per row; empty when no row is
};

// Rows of constants: cells[r][k] is row r's value for column k, which leaves as results[k].
// Each cell is evaluated once, here, over no input, then widened to its column's form.
// Throws what a cell raises.
[[nodiscard]] std::vector<ValuesColumn> EvaluateValues(const std::vector<std::vector<const Expression*>>& cells, const std::vector<TypeId>& results);

// Rows that read no table: one morsel of `rows` rows, one slot per type.
// Its rows carry no columns, so types is empty unless rows is 0.
[[nodiscard]] std::unique_ptr<Source> MakeValuesSource(size_t rows, std::vector<VType> types);

// The same, its slots holding these columns' rows.
[[nodiscard]] std::unique_ptr<Source> MakeValuesSource(size_t rows, std::vector<ValuesColumn> columns);

}  // namespace shilmandb::parallel
