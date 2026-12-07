#pragma once
#include "parser/ast.hpp"
#include "types/value.hpp"
#include <optional>

namespace shilmandb {

// Folds an expression that reads no column, as Postgres simplifies constants
[[nodiscard]] std::optional<Value> FoldConstant(const Expression& expr);

}  // namespace shilmandb
