#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"

namespace shilmandb::reference {

// True when expr may give NULL for a row of input.
// global_aggregate: the query has no GROUP BY.
[[nodiscard]] bool MayBeNull(const Expression& expr, const Schema& input, bool global_aggregate = false);

// True when this aggregate may give NULL. COUNT never does;
// the others do on empty input or a NULL argument.
[[nodiscard]] bool AggregateMayBeNull(Aggregate::Func func, const Expression* arg, const Schema& input, bool global_aggregate);

}  // namespace shilmandb::reference
