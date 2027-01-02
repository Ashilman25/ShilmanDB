#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include "types/types.hpp"

namespace shilmandb {

// An expression's result type over rows of schema, or INVALID when only NULL literals
// decide it. COUNT is BIGINT.
[[nodiscard]] TypeId ResolveTypeOrUnknown(const Expression* expr, const Schema& schema);

// The same, VARCHAR when only NULL literals decide it: Postgres reads an unknown type as text.
[[nodiscard]] TypeId ResolveExprType(const Expression* expr, const Schema& schema);

// An aggregate's type: COUNT is BIGINT, SUM and AVG DECIMAL, MIN / MAX the argument's.
[[nodiscard]] TypeId AggregateType(Aggregate::Func func, const Expression* arg, const Schema& input);

// A window call's type: BIGINT for a rank, a value function's argument's (widened by a
// default, as a CASE's results are), an aggregate's as the plain one's.
[[nodiscard]] TypeId WindowCallType(const WindowCall& call, const Schema& input);

}  // namespace shilmandb
