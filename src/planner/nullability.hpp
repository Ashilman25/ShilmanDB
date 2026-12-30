#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"

namespace shilmandb {

// True when expr may give NULL for a row of input.
// global_aggregate: the query has no GROUP BY.
[[nodiscard]] bool MayBeNull(const Expression& expr, const Schema& input, bool global_aggregate = false);

// True when this aggregate may give NULL. COUNT and SUM_COUNTS never do;
// the others do on empty input or a NULL argument.
[[nodiscard]] bool AggregateMayBeNull(Aggregate::Func func, const Expression* arg, const Schema& input, bool global_aggregate);

// True when this window call may give NULL. Its frame always holds the row itself, so
// only a NULL argument, or a lag, lead or nth_value finding no row, makes one.
[[nodiscard]] bool WindowMayBeNull(const WindowCall& call, const Schema& input);

}  // namespace shilmandb
