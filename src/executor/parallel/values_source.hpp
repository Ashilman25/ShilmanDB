#pragma once
#include "executor/parallel/pipeline.hpp"
#include <cstddef>
#include <memory>
#include <vector>

namespace shilmandb::parallel {

// Rows that read no table: one morsel of `rows` rows, one slot per type.
// Its rows carry no columns yet, so types is empty unless rows is 0.
[[nodiscard]] std::unique_ptr<Source> MakeValuesSource(size_t rows, std::vector<VType> types);

}  // namespace shilmandb::parallel
