#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace shilmandb::reference {

// One FROM table as names see it.
struct ScopeItem {
    std::string range_name;                 // its alias, else its table name
    std::optional<std::string> table_name;  // the table it names
    Schema columns;                         // each column carries its plan id
};

// Makes FROM slot `slot`'s scope item.
using MakeScopeItem = std::function<ScopeItem(size_t slot)>;

// Ties every column name in stmt to one scope item's column, as Postgres does, making
// each FROM table as Postgres reaches it, so its errors come in Postgres's order.
// ORDER BY, GROUP BY and DISTINCT ON positions and aliases name select outputs instead.
// LIMIT and OFFSET must be able to be bigints and read no column.
std::vector<ScopeItem> ResolveNames(SelectStatement& stmt, const MakeScopeItem& make);

// An unaliased select item's output name: count_star, sum_<col>, a column's name, or expr.
[[nodiscard]] std::string DeriveColumnName(const Expression* expr);

// The output names the planner gives a resolved select list: each alias, else the derived one.
[[nodiscard]] std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list);

// True when an aggregate sits anywhere in expr; only agg(DISTINCT x) when distinct_only.
[[nodiscard]] bool HasAggregate(const Expression* expr, bool distinct_only = false);

// Both missing, or both there with the same shape, columns, operators and literals.
[[nodiscard]] bool ExpressionEquals(const Expression* a, const Expression* b);

}  // namespace shilmandb::reference
