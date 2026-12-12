#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace shilmandb {

// One FROM item as names see it.
struct ScopeItem {
    std::string range_name;                 // its alias, else its table name, else unnamed_subquery
    std::optional<std::string> table_name;  // the table or WITH query it names, if any
    Schema columns;                         // each column carries its plan id
    bool unnamed{false};                    // a subquery with no alias: no qualifier reaches it
};

// Makes FROM slot `slot`'s scope item, given the items made before it.
using MakeScopeItem = std::function<ScopeItem(size_t slot, const std::vector<ScopeItem>& made)>;

// Ties every column name in stmt to one scope item's column, as Postgres does.
// ORDER BY, GROUP BY and DISTINCT ON positions and aliases name select outputs instead.
// LIMIT and OFFSET must be able to be bigints and read no column.
void ResolveNames(SelectStatement& stmt, const std::vector<ScopeItem>& scope);

// The same, making each FROM item as Postgres reaches it, so its errors come in
// Postgres's order. outer: enclosing queries' items, known but out of reach.
std::vector<ScopeItem> ResolveNames(SelectStatement& stmt, const MakeScopeItem& make, const std::vector<ScopeItem>& outer = {});

// Resolves a VALUES list's rows in order, each against no FROM item, and checks
// each row's length once it's read, as Postgres does.
void ResolveValues(std::vector<std::vector<std::unique_ptr<Expression>>>& rows, const std::vector<ScopeItem>& outer);

// An unaliased select item's output name: count_star, sum_<col>, a column's name, or expr.
[[nodiscard]] std::string DeriveColumnName(const Expression* expr);

// The output names the planner gives a resolved select list: each alias, else the derived
[[nodiscard]] std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list);

// True when an aggregate sits anywhere in expr; only agg(DISTINCT x) when distinct_only.
[[nodiscard]] bool HasAggregate(const Expression* expr, bool distinct_only = false);

// SameExpression for pointers: both missing, or both there and the same.
[[nodiscard]] bool ExpressionEquals(const Expression* a, const Expression* b);

// True when a resolved sort key is one of stmt's DISTINCT ON keys:
// the same output, or an equal expression when neither names one.
[[nodiscard]] bool IsDistinctOnKey(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output);

// True when a resolved sort key is already one of stmt's ORDER BY items,
// by the same rule.
[[nodiscard]] bool InOrderBy(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output);

}  // namespace shilmandb
