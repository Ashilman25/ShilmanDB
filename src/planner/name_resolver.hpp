#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include <optional>
#include <string>
#include <vector>

namespace shilmandb {

// One FROM item as names see it.
struct ScopeItem {
    std::string range_name;                 // its alias, else its table name
    std::optional<std::string> table_name;  // the catalog table behind it, if any
    Schema columns;                         // each column carries its plan id
};

// Ties every column name in stmt to one scope item's column, as Postgres does.
// ORDER BY and GROUP BY positions and aliases name select outputs instead.
void ResolveNames(SelectStatement& stmt, const std::vector<ScopeItem>& scope);

// An unaliased select item's output name: count_star, sum_<col>, a column's name, or expr.
[[nodiscard]] std::string DeriveColumnName(const Expression* expr);

// The output names the planner gives a resolved select list: each alias, else the derived
[[nodiscard]] std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list);

// True when an aggregate sits anywhere in expr; only agg(DISTINCT x) when distinct_only.
[[nodiscard]] bool HasAggregate(const Expression* expr, bool distinct_only = false);

// SameExpression for pointers: both missing, or both there and the same.
[[nodiscard]] bool ExpressionEquals(const Expression* a, const Expression* b);

}  // namespace shilmandb
