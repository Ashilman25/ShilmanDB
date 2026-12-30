#pragma once
#include "parser/ast.hpp"
#include "planner/plan_node.hpp"
#include "planner/scan_columns.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace shilmandb {

// The domain join's buffer: the name its Materialize and readers share. No name a
// query writes can hold the stars, so it never meets a WITH query's.
inline constexpr const char* kDomainName = "*domain*";

// How a correlated subquery's own level reads the query around it, when it does so
// only through top-level AND terms of its WHERE and inner ONs (the pulled terms).
// PLAIN: no aggregate; GROUPED: a GROUP BY; AGGREGATED: aggregates over one group.
enum class CorrelatedShape { PLAIN, GROUPED, AGGREGATED };

// What a correlated subquery's level hands its join: the pulled terms over the extra
// outputs it gives for the columns they read. Asked with a shape, filled as it plans.
struct PulledTerms {
    CorrelatedShape shape{CorrelatedShape::PLAIN};
    std::vector<std::unique_ptr<Expression>> keys;      // outer column = inner output, one each side
    std::vector<std::unique_ptr<Expression>> residual;  // the other pulled terms
    std::vector<uint32_t> inner_ids;                    // the inner columns they read, now outputs from first_output on
    size_t first_output{0};
    
    // AGGREGATED: the select item and HAVING over the outputs after the keys, one per
    // aggregate (a placeholder id each until the plan's outputs are known).
    std::unique_ptr<Expression> value;
    std::unique_ptr<Expression> having;
    std::vector<uint32_t> placeholders;
    std::vector<bool> counts;  // per aggregate: a count, 0 when no group matched

    // Correlated any other way: the subquery's level joins the distinct outer values
    // (the domain) in as a FROM item, and the keys are outer column = domain column.
    bool domain{false};
    std::vector<TypeId> key_types;  // a domain join's keys' types, one per key
    bool exists{false};        // asked for by EXISTS: only whether it has a row matters
    bool splits_by_key{false};  // as in Correlation. Its level alone knows its keys' types, so it turns domain on itself
    double domain_rows{1.0};   // how many outer values, as the asking level estimates them
    uint32_t buffer_id{0};     // the buffer the asking level's rows go into, set by the subquery's level
};

// One subquery of a query level as the join that computes it: the subquery is
// the right child, the rows reading it the left.
struct SubqueryJoin {
    std::unique_ptr<PlanNode> plan;            // the subquery's rows
    JoinType type{JoinType::SINGLE};           // SEMI, ANTI, MARK or SINGLE
    std::unique_ptr<Expression> on;            // x = s over a pair; null when it has none
    std::unique_ptr<Expression> mark_null_on;  // a MARK join's NULL condition; set only by a correlated IN (later), null for now
    bool null_aware{false};                    // IN's and NOT IN's NULL rules: a NULL on either side may decide
    bool group_level{false};                   // works on the group rows, above the aggregate
    bool reads_window{false};                  // its condition reads a window call's value: it goes above the window nodes
    uint32_t result{0};                        // what the level reads: the value, the mark, or a filter's marker
    double rows{0.0};                          // the subquery's row estimate
    int slot{-1};                              // a keyed SEMI or ANTI from WHERE: its slot in the join search
    bool attached{false};
    bool derived{false};                       // a correlated aggregate's table grouped by its keys: INNER once a WHERE term is strict on it
    uint32_t domain{0};                        // a domain join's buffer; 0 for any other join
    size_t domain_keys{0};                     // a domain join's keys, the first terms of on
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
// With pulled, the subquery is correlated: its level pulls its correlated terms out into it.
using PlanSubqueryQuery = std::function<SubqueryPlan(const SubqueryExpr& subquery, bool exists, PulledTerms* pulled)>;

// True when the subquery reads a column from outside its own query.
[[nodiscard]] bool IsCorrelated(const SubqueryExpr& subquery);

// What planning a correlated subquery needs: its shape, or why it can't be planned yet.
struct Correlation {
    bool correlated{false};
    CorrelatedShape shape{CorrelatedShape::PLAIN};
    std::string refusal;  // empty when it plans
    int refusal_order{0};  // of a level's refused subqueries, the first with the least is named
    bool domain{false};    // planned through the domain join
    // By equalities, but its rows are grouped, picked or partitioned by the keys' inner
    // columns: a key where one outer value equals several of those needs the domain join too.
    bool splits_by_key{false};
};

// Reads a resolved subquery: correlated by equalities, through the domain join, or
// refused. EXISTS is read as planned, its select list and a positive LIMIT dropped.
[[nodiscard]] Correlation CorrelationOf(const SubqueryExpr& subquery);

// True when expr, sitting at a subquery's own level, reads the level around it.
[[nodiscard]] bool ReadsOuter(const Expression& expr);

// True when join j's ON may give up its terms reading out: an inner or CROSS join with
// no RIGHT or FULL join written after it, which would pad the rows that ON filters.
[[nodiscard]] bool PullsFromOn(const SelectStatement& select, size_t j);

// True for `inner column = outer column`, either way round, at a subquery's own level.
[[nodiscard]] bool IsCorrelationKey(const Expression& term);

// l = r OR (l IS NULL AND r IS NULL), and OR (l <> l AND r <> r) when type can hold a
// NaN: a domain value meets itself, NULL and NaN included, as a NULL-safe key does.
[[nodiscard]] std::unique_ptr<Expression> NullSafeEqual(std::unique_ptr<Expression> left, std::unique_ptr<Expression> right, TypeId type);

// Marks every outer column in a pulled term as the asking level's own.
void BringOut(Expression& term);

// Points a pulled level's extra outputs and aggregate placeholders at the plan's
// output columns, once its outputs are known.
void FinishPull(PulledTerms& pulled, const Schema& outputs);

// Calls visit on each subquery in expr at its own level: inside left operands, never
// inside a subquery's query.
void ForEachSubquery(const Expression* expr, const std::function<void(const SubqueryExpr&)>& visit);

// Drops what EXISTS never reads: the select list, GROUP BY, WINDOW, DISTINCT, ORDER BY and a
// positive LIMIT, unless an aggregate, HAVING or OFFSET decides the rows. Postgres still runs
// the window calls among them; I don't, since their values can't change the answer.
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
// A domain join puts left's rows into its buffer and joins back to them there.
// est_left: the rows left is estimated to hand up, -1 when unknown.
[[nodiscard]] std::unique_ptr<PlanNode> AttachSubqueryJoin(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, size_t j, double est_left = -1.0);

// For a FROM that reads nothing: every join over its rows not yet placed would meet
// no row, so none runs. Marks them placed; returns the columns they'd give, NULL.
[[nodiscard]] std::vector<Column> SkipRowLevelJoins(LevelSubqueries& subs);

// Filters left by terms: first by those reading no subquery, then, above the joins the
// rest read, by the rest. A filter join's marker is the join, so it filters nothing more.
[[nodiscard]] std::unique_ptr<PlanNode> FilterWithSubqueries(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, std::vector<std::unique_ptr<Expression>> terms, double est_left = -1.0);

}  // namespace shilmandb
