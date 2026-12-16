#pragma once
#include "parser/ast.hpp"
#include "planner/plan_node.hpp"
#include "planner/scan_columns.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace shilmandb {

// One subquery of a query level as the join that computes it: the subquery is
// the right child, the rows reading it the left.
struct SubqueryJoin {
    std::unique_ptr<PlanNode> plan;            // the subquery's rows
    JoinType type{JoinType::SINGLE};           // SEMI, ANTI, MARK or SINGLE
    std::unique_ptr<Expression> on;            // x = s over a pair; null when it has none
    std::unique_ptr<Expression> mark_null_on;  // a MARK join's NULL condition; set only by a correlated IN (later), null for now
    bool null_aware{false};                    // IN's and NOT IN's NULL rules: a NULL on either side may decide
    bool group_level{false};                   // works on the group rows, above the aggregate
    uint32_t result{0};                        // what the level reads: the value, the mark, or a filter's marker
    double rows{0.0};                          // the subquery's row estimate
    int slot{-1};                              // a keyed SEMI or ANTI from WHERE: its slot in the join search
    bool attached{false};
};

// A query level's subqueries, each now a join, and the columns the level reads them by.
struct LevelSubqueries {
    std::vector<SubqueryJoin> joins;
    std::unordered_map<uint32_t, size_t> join_of;  // each join's columns and marker, by id
    std::unordered_set<uint32_t> markers;          // a filter join's marker: its term is the join itself

    // True when expr reads a join's column or marker.
    [[nodiscard]] bool Reads(const Expression* expr) const;
};

// A subquery's query, planned.
struct SubqueryPlan {
    std::unique_ptr<PlanNode> root;
    double rows{0.0};
};

// Plans a subquery's query as written; with exists, only whether it has a row matters.
using PlanSubqueryQuery = std::function<SubqueryPlan(const SubqueryExpr& subquery, bool exists)>;

// True when the subquery reads a column from outside its own query.
[[nodiscard]] bool IsCorrelated(const SubqueryExpr& subquery);

// Calls visit on each subquery in expr at its own level: inside left operands, never
// inside a subquery's query.
void ForEachSubquery(const Expression* expr, const std::function<void(const SubqueryExpr&)>& visit);

// Drops what EXISTS never reads, as Postgres does: the select list, GROUP BY, DISTINCT,
// ORDER BY and a positive LIMIT, unless an aggregate, HAVING or OFFSET decides the rows.
void SimplifyExistsQuery(QueryStatement& query);

// Turns each subquery of a resolved level, its left operand's first, into a join.
// A top-level AND term of WHERE, an inner ON or HAVING that is [NOT] EXISTS, IN,
// NOT IN, = ANY or <> ALL becomes a SEMI or ANTI join: a keyed one of WHERE whose x
// is a column is a join slot numbered from first_slot, the others leave a marker term.
// Anywhere else a subquery becomes a column: a SINGLE join's value, a MARK join's
// mark, or a CASE over min, max and counts for an ordering ANY or ALL.
// grouped: the level has an aggregate, so its select list, ORDER BY and HAVING work
// on group rows outside aggregate arguments. ids learn what each join reads.
[[nodiscard]] LevelSubqueries RewriteSubqueries(SelectStatement& stmt, ScanColumns& ids, bool grouped, int first_slot, uint32_t& next_id, const PlanSubqueryQuery& plan);

// The join node for join over left and right: hashed when x is a column of left,
// else a loop. Estimates of -1 are unknown.
[[nodiscard]] std::unique_ptr<PlanNode> MakeSubqueryJoinNode(std::unique_ptr<PlanNode> left, std::unique_ptr<PlanNode> right, SubqueryJoin& join, double est_left, double est_right);

// Puts join j above left, after the joins its condition reads. Each join goes in once.
[[nodiscard]] std::unique_ptr<PlanNode> AttachSubqueryJoin(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, size_t j);

// For a FROM that reads nothing: every join over its rows not yet placed would meet
// no row, so none runs. Marks them placed; returns the columns they'd give, NULL.
[[nodiscard]] std::vector<Column> SkipRowLevelJoins(LevelSubqueries& subs);

// Filters left by terms: first by those reading no subquery, then, above the joins the
// rest read, by the rest. A filter join's marker is the join, so it filters nothing more.
[[nodiscard]] std::unique_ptr<PlanNode> FilterWithSubqueries(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, std::vector<std::unique_ptr<Expression>> terms);

}  // namespace shilmandb
