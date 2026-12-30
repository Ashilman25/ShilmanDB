#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include <cstdint>
#include <utility>
#include <vector>
#include <memory>
#include <string>
#include <optional>

namespace shilmandb {


enum class PlanNodeType {
    SEQ_SCAN, INDEX_SCAN, FILTER, HASH_JOIN, NESTED_LOOP_JOIN,
    SORT, AGGREGATE, PROJECTION, LIMIT, DISTINCT_ON, VALUES,
    MATERIALIZE, CTE_SCAN, SET_OP, WINDOW
};

struct PlanNode {
    PlanNodeType type;
    Schema output_schema;
    std::vector<std::unique_ptr<PlanNode>> children;

    virtual ~PlanNode() = default;

protected:
    PlanNode(PlanNodeType t, Schema schema) : type(t), output_schema(std::move(schema)) {}
};

struct SeqScanPlanNode : PlanNode {
    std::string table_name;
    std::optional<std::vector<uint32_t>> read_columns;       // columnar only; nullopt reads every column
    std::vector<std::unique_ptr<Expression>> skip_conjuncts;  // columnar only; lets a scan skip row groups
    SeqScanPlanNode(Schema schema, std::string tbl) : PlanNode(PlanNodeType::SEQ_SCAN, std::move(schema)), table_name(std::move(tbl)) {}
};

struct IndexScanPlanNode : PlanNode {
    std::string table_name;
    std::string index_name;
    std::optional<Value> low_key;
    std::optional<Value> high_key;
    std::optional<std::vector<uint32_t>> read_columns;  // columnar only; nullopt reads every column

    IndexScanPlanNode(Schema schema, std::string tbl, std::string idx) : PlanNode(PlanNodeType::INDEX_SCAN, std::move(schema)), table_name(std::move(tbl)), index_name(std::move(idx)) {}
};

struct FilterPlanNode : PlanNode {
    std::unique_ptr<Expression> predicate;
    FilterPlanNode(Schema schema, std::unique_ptr<Expression> pred) : PlanNode(PlanNodeType::FILTER, std::move(schema)), predicate(std::move(pred)) {}
};

struct HashJoinPlanNode : PlanNode {
    std::unique_ptr<Expression> join_predicate;
    // LEFT keeps every left row, RIGHT every right row, FULL both; the other side pads with NULLs.
    // SEMI hands up each left row some pair passes, ANTI each one none passes, once,
    // with the left side's columns only: its schema is the left child's, while its
    // predicate reads the left's columns, then the right's, as a pair's.
    JoinType join_type{JoinType::INNER};
    bool null_aware{false};       // ANTI for NOT IN: an empty right side keeps every row, a NULL key on it none, and a NULL left key is dropped
    // MARK hands up each left row once with a nullable INTEGER mark after the left's columns:
    // 1 when a pair passes, else NULL when a pair passes this (over a pair, may be null), else 0.
    // With null_aware, NULL also when the right side has rows and the left key or one of its keys is NULL.
    // SINGLE is LEFT with at most one passing pair per left row; a second raises 21000.
    std::unique_ptr<Expression> mark_null_predicate;
    bool null_safe_key{false};    // the key meets NULL with NULL and NaN with NaN, as group keys do
    double est_left_rows{-1.0};   // the planner's row estimate for children[0]; -1 when unknown
    double est_right_rows{-1.0};  // the same for children[1]
    bool tie_builds_left{false};  // on an exact estimate tie, the left side reads fewer base-table rows
    // The executor builds from whichever child turns out smaller, output is always left columns, then right
    HashJoinPlanNode(Schema schema, std::unique_ptr<Expression> pred) : PlanNode(PlanNodeType::HASH_JOIN, std::move(schema)), join_predicate(std::move(pred)) {}
};

struct NestedLoopJoinPlanNode : PlanNode {
    std::unique_ptr<Expression> predicate;
    // LEFT keeps every left row, padding the right with NULLs; SEMI and ANTI as on the hash join
    JoinType join_type{JoinType::INNER};
    bool null_aware{false};       // ANTI for NOT IN: a left row stays only when every pair is FALSE, never NULL
    // MARK and SINGLE as on the hash join; null_aware MARK gives NULL when a pair is NULL and none is TRUE
    std::unique_ptr<Expression> mark_null_predicate;
    bool null_safe_key{false};    // the executor refuses it: the loop has no keys
    double est_left_rows{-1.0};   // the planner's row estimate for children[0]; -1 when unknown
    double est_right_rows{-1.0};  // the same for children[1]
    NestedLoopJoinPlanNode(Schema schema, std::unique_ptr<Expression> pred) : PlanNode(PlanNodeType::NESTED_LOOP_JOIN, std::move(schema)), predicate(std::move(pred)) {}
};

struct SortPlanNode : PlanNode {
    std::vector<OrderByItem> order_by;
    SortPlanNode(Schema schema, std::vector<OrderByItem> ob) : PlanNode(PlanNodeType::SORT, std::move(schema)), order_by(std::move(ob)) {}
};

struct AggregatePlanNode : PlanNode {
    std::vector<std::unique_ptr<Expression>> group_by_exprs;
    std::vector<std::unique_ptr<Expression>> aggregate_exprs;
    std::vector<Aggregate::Func> aggregate_funcs;

    AggregatePlanNode(Schema schema) : PlanNode(PlanNodeType::AGGREGATE, std::move(schema)) {}
};

struct ProjectionPlanNode : PlanNode {
    std::vector<std::unique_ptr<Expression>> expressions;
    ProjectionPlanNode(Schema schema, std::vector<std::unique_ptr<Expression>> exprs) : PlanNode(PlanNodeType::PROJECTION, std::move(schema)), expressions(std::move(exprs)) {}
};

// The rows after the first `offset`, at most `limit` of them; every one when no_limit.
struct LimitPlanNode : PlanNode {
    int64_t limit;
    int64_t offset{0};     // rows skipped before the first one kept
    bool no_limit{false};  // LIMIT ALL with an OFFSET; limit is then the largest int64_t
    LimitPlanNode(Schema schema, int64_t lim) : PlanNode(PlanNodeType::LIMIT, std::move(schema)), limit(lim) {}
};

// The first row of each run of equal keys; a child sort makes the runs.
struct DistinctOnPlanNode : PlanNode {
    std::vector<std::unique_ptr<Expression>> on_exprs;  // the keys, over the sort's output; NULLs are equal
    DistinctOnPlanNode(Schema schema, std::vector<std::unique_ptr<Expression>> keys) : PlanNode(PlanNodeType::DISTINCT_ON, std::move(schema)), on_exprs(std::move(keys)) {}
};

// Rows of constants, one expression per column; it reads no table.
// A SELECT with no FROM is one row with no columns. A FROM whose WHERE
// folds to false is no rows, with the FROM's columns.
struct ValuesPlanNode : PlanNode {
    std::vector<std::vector<std::unique_ptr<Expression>>> rows;
    explicit ValuesPlanNode(Schema schema) : PlanNode(PlanNodeType::VALUES, std::move(schema)) {}
};

// Runs its first child, the definition, once into a buffer, then hands up
// its second child's rows. CteScan leaves in the second child read the buffer.
struct MaterializePlanNode : PlanNode {
    std::string name;  // what its readers name; an inner Materialize of the same name hides it
    uint32_t buffer_id{0};
    MaterializePlanNode(Schema schema, std::string n) : PlanNode(PlanNodeType::MATERIALIZE, std::move(schema)), name(std::move(n)) {}
};

// Reads the nearest Materialize above with its name, and its buffer id if set.
// Its columns are that Materialize's definition's, in order.
struct CteScanPlanNode : PlanNode {
    std::string name;
    uint32_t buffer_id{0};  // 0 reads the nearest Materialize of its name
    CteScanPlanNode(Schema schema, std::string n) : PlanNode(PlanNodeType::CTE_SCAN, std::move(schema)), name(std::move(n)) {}
};

// left UNION / INTERSECT / EXCEPT [ALL] right, over its two children's rows
struct SetOpPlanNode : PlanNode {
    SetOpKind kind;
    bool all;  // ALL keeps duplicates
    SetOpPlanNode(Schema schema, SetOpKind k, bool keep_all) : PlanNode(PlanNodeType::SET_OP, std::move(schema)), kind(k), all(keep_all) {}
};

// Window calls over one sort: rows cut by partition_by, each partition in order_by's order.
// Hands up its child's columns, then one per call in order, each followed by its default flag's when it has one.
struct WindowPlanNode : PlanNode {
    struct Call {
        WindowFunc func{WindowFunc::ROW_NUMBER};
        Aggregate::Func aggregate{Aggregate::Func::COUNT};  // AGGREGATE only
        std::vector<std::unique_ptr<Expression>> args;      // never a default: that's worked out above the node
        size_t order_keys{0};       // the leading sort keys that are this call's own ORDER BY: its ties
        bool flags_default{false};  // lag, lead: an INTEGER after the value, 1 where the default stands in for it
    };
    std::vector<std::unique_ptr<Expression>> partition_by;
    std::vector<OrderByItem> order_by;
    std::vector<Call> calls;
    explicit WindowPlanNode(Schema schema) : PlanNode(PlanNodeType::WINDOW, std::move(schema)) {}
};

} //namespace shilmandb