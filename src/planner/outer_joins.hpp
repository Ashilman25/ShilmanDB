#pragma once
#include "parser/ast.hpp"
#include <functional>

namespace shilmandb {

// Picks the columns of the side an outer join may pad.
using InSide = std::function<bool(const ColumnRef&)>;

// NULL whenever every column in_side picks is NULL.
[[nodiscard]] bool NullWhenNull(const Expression& e, const InSide& in_side);

// False or NULL whenever every column in_side picks is NULL.
[[nodiscard]] bool IsStrictFor(const Expression& term, const InSide& in_side);

}  // namespace shilmandb
