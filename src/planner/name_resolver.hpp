#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include "types/types.hpp"
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace shilmandb {

// A column a USING or NATURAL join merges from its two sides.
struct MergedColumn {
    std::string name;
    uint32_t id{0};        // what a bare name reads: the left's, the right's for RIGHT, a new one for FULL
    uint32_t left_id{0};
    uint32_t right_id{0};
    TypeId type{TypeId::INVALID};
    std::string type_name;  // Postgres's name for its type
};

// One FROM item as names see it.
struct ScopeItem {
    std::string range_name;                 // its alias, else its table name, else unnamed_subquery
    std::optional<std::string> table_name;  // the table or WITH query it names, if any
    Schema columns;                         // each column carries its plan id
    bool unnamed{false};                    // a subquery with no alias: no qualifier reaches it
    std::vector<std::string> type_names;    // Postgres's name for each column's type; empty: by its type
    std::vector<MergedColumn> merged;       // on a USING or NATURAL join's right item, what it merges
    bool out_of_reach{false};               // in an enclosing level: known by name, but no name reaches it
};

// The items each enclosing query level shows a subquery's names, innermost first.
using EnclosingLevels = std::vector<const std::vector<ScopeItem>*>;

// What name resolution needs from a subquery once its query's names resolve.
struct SubqueryOutput {
    uint32_t columns{0};            // how many columns its query gives
    TypeId type{TypeId::INVALID};   // the first one's type
    std::string type_name;          // and Postgres's name for it
    bool typed{true};               // false when a nested subquery gives it: then it isn't checked here
};

// Resolves a subquery's query, given what the level it sits in shows it, and tells about its outputs.
using PlanSubquery = std::function<SubqueryOutput(SubqueryExpr& subquery, const std::vector<ScopeItem>& level)>;

// Makes FROM slot `slot`'s scope item, given the items made before it.
using MakeScopeItem = std::function<ScopeItem(size_t slot, const std::vector<ScopeItem>& made)>;

// Ties every column name in stmt to one scope item's column, as Postgres does.
// ORDER BY, GROUP BY and DISTINCT ON positions and aliases name select outputs instead.
// LIMIT and OFFSET must be able to be bigints and read no column.
// Each window call holds its whole definition after, named by nothing; stmt.windows keeps
// the ones no call uses, and window_groups says whether one of those holds an aggregate.
// With a window in the select list every output has an alias after: its OutputNames name.
void ResolveNames(SelectStatement& stmt, const std::vector<ScopeItem>& scope);

// The same, making each FROM item as Postgres reaches it, so its errors come in
// Postgres's order. outer: a FROM item's siblings and their enclosing items, known
// but out of reach. A USING or NATURAL join's ON becomes its merged pairs'
// equalities; a FULL join's merged columns take new ids from next_id.
// enclosing: the levels a subquery's names may reach, innermost first; a name this
// level lacks is looked for level by level outward, and records how far out it is.
// plan_subquery resolves each subquery where Postgres reads it: its query, then
// its left operand, then the two checked together. Without it a subquery's query
// is left as it is.
std::vector<ScopeItem> ResolveNames(SelectStatement& stmt, const MakeScopeItem& make, uint32_t& next_id, const std::vector<ScopeItem>& outer = {}, const EnclosingLevels& enclosing = {}, const PlanSubquery& plan_subquery = {});

// Resolves a VALUES list's rows in order, each against no FROM item, and checks
// each row's length once it's read, as Postgres does.
void ResolveValues(std::vector<std::vector<std::unique_ptr<Expression>>>& rows, const std::vector<ScopeItem>& outer, const EnclosingLevels& enclosing = {}, const PlanSubquery& plan_subquery = {});

// An unaliased select item's output name: count_star, sum_<col>, a column's name, a window
// function's, or expr. An aggregate over a window is named as the plain one.
[[nodiscard]] std::string DeriveColumnName(const Expression* expr);

// The output names the planner gives a resolved select list: each alias, else the derived
[[nodiscard]] std::vector<std::string> OutputNames(const std::vector<SelectItem>& select_list);

// True when an aggregate sits anywhere in expr; only agg(DISTINCT x) when distinct_only.
// A window call isn't one, but its arguments may hold one, and its keys, unless window_keys is off.
[[nodiscard]] bool HasAggregate(const Expression* expr, bool distinct_only = false, bool window_keys = true);

// True when a resolved SELECT works on groups: it has a GROUP BY, a HAVING or an aggregate
// anywhere in its outputs, its sort and DISTINCT ON keys, or its windows, used or not.
[[nodiscard]] bool IsGrouped(const SelectStatement& stmt);

// The type of a value function (lag, first_value, ...) from its arguments' types: its value's,
// widened by lag's or lead's default. An untyped one (a NULL, a string) takes the other's.
template <typename Type, typename Widen>
[[nodiscard]] Type WindowValueType(const std::vector<Type>& args, Type untyped, const Widen& widen) {
    const Type value = args.empty() ? untyped : args[0];
    const Type otherwise = args.size() < 3 ? untyped : args[2];
    if (value == untyped) return otherwise;
    return otherwise == untyped ? value : widen(value, otherwise);
}

// SameExpression for pointers: both missing, or both there and the same.
[[nodiscard]] bool ExpressionEquals(const Expression* a, const Expression* b);

// True when a resolved sort key is one of stmt's DISTINCT ON keys:
// the same output, or an equal expression when neither names one.
[[nodiscard]] bool IsDistinctOnKey(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output);

// True when a resolved sort key is already one of stmt's ORDER BY items,
// by the same rule.
[[nodiscard]] bool InOrderBy(const SelectStatement& stmt, const Expression* expr, const std::optional<size_t>& output);

}  // namespace shilmandb
