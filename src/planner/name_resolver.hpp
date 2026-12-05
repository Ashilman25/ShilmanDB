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
// Scope items are the FROM tables, then each JOIN's table, in written order.
// Fills ColumnRef::column_id, expands * and t.*, and marks ORDER BY items naming
// an output. Throws 42702, 42703, 42P01 or 42712 for names that don't resolve.
void ResolveNames(SelectStatement& stmt, const std::vector<ScopeItem>& scope);

// An unaliased select item's output name: count_star, sum_<col>, a column's name, or expr.
[[nodiscard]] std::string DeriveColumnName(const Expression* expr);

// The output names the planner gives a resolved select list: each alias, else the derived
// name, with an aggregate over an expression numbered by its place, as in sum_expr_0.
[[nodiscard]] std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list);

// True when two trees are the same expression: resolved columns by id, literals by value.
[[nodiscard]] bool ExpressionEquals(const Expression* a, const Expression* b);

}  // namespace shilmandb
