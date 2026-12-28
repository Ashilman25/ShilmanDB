#pragma once
#include "catalog/catalog.hpp"
#include "parser/ast.hpp"
#include "planner/cost_model.hpp"
#include "planner/join_graph.hpp"
#include "planner/name_resolver.hpp"
#include "planner/plan_node.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace shilmandb {

#ifdef SHILMANDB_HAS_LIBTORCH
class LearnedJoinOptimizer;
#endif

struct PulledTerms;

// Who picked the join order. LEARNED_REJECTED means the model ran but its order wasn't used.
// WRITTEN: a query keeping an outer join over more than six tables keeps its written order.
enum class JoinOrderSource { SINGLE_TABLE, CLASSICAL, LEARNED, LEARNED_REJECTED, FORCED, WRITTEN };

[[nodiscard]] constexpr auto ToString(JoinOrderSource s) -> const char* {
    switch (s) {
        case JoinOrderSource::SINGLE_TABLE:     return "single_table";
        case JoinOrderSource::CLASSICAL:        return "classical";
        case JoinOrderSource::LEARNED:          return "learned";
        case JoinOrderSource::LEARNED_REJECTED: return "learned_rejected";
        case JoinOrderSource::FORCED:           return "forced";
        case JoinOrderSource::WRITTEN:          return "written";
    }
    return "unknown";
}

// How the last Plan() call ordered its joins. Table slots are indexes into `tables`.
struct JoinOrderInfo {
    std::vector<std::string> tables;    // table name per slot: FROM tables, then JOIN tables, as written
    std::vector<double> est_scan_rows;  // rows each table's own WHERE filters are expected to keep, one per slot
    std::vector<TableEdge> edges;       // tables tied by a two-table ON or WHERE term, or by a LEFT join's ON - each pair is (low, high), sorted, no duplicates
    std::vector<int> order;
    JoinOrderSource source{JoinOrderSource::SINGLE_TABLE};
    std::vector<int> model_order;       // what the model proposed; empty if it didn't run or failed first
    std::vector<double> est_step_rows;  // cost formula's row estimate after each step of `order`
    double est_cost{0.0};               // est_step_rows added up
};

struct CteDef;

// The WITH queries a query level can see: the first `visible` of its own
// WITH list, then its enclosing levels'. Empty for a query with none.
struct CteScope {
    const CteScope* parent{nullptr};
    std::vector<CteDef>* defs{nullptr};
    size_t visible{0};

    // The visible WITH query of this name, the innermost first; null for none.
    [[nodiscard]] CteDef* Find(const std::string& name) const;

    // True when a WITH query of this name is declared but not visible yet.
    [[nodiscard]] bool IsFuture(const std::string& name) const;
};

class Planner {
public:
    explicit Planner(Catalog* catalog);

#ifdef SHILMANDB_HAS_LIBTORCH
    Planner(Catalog* catalog, LearnedJoinOptimizer* learned_optimizer);
#endif

    // Plans one SELECT: PlanQuery over a query whose body it is.
    [[nodiscard]] auto Plan(SelectStatement stmt) -> std::unique_ptr<PlanNode>;

    // Plans a whole query and binds it. A FROM item may be a query or
    // a VALUES list, planned as its slot's subtree. Only the outermost query
    // fills the join report.
    [[nodiscard]] auto PlanQuery(QueryStatement query, const CteScope& ctes) -> std::unique_ptr<PlanNode>;

    // Join tables in exactly this order instead of picking one. Plan() throws if the order
    // doesn't list every table once or would need a cross product.
    // With an outer join it must keep the outer joins' rules instead; a cross product is allowed.
    void SetForcedJoinOrder(std::vector<int> order) { forced_order_ = std::move(order); }

    // What scans cost when choosing between a table scan and an index (default: cached reads).
    void SetScanCosts(const ScanCosts& costs) { scan_costs_ = costs; }

    // For the parallel executor: columnar tables' scans get these prices.
    // nullopt = the ScanCosts formulas.
    // Negative values exist only to force a plan (tests and timing runs).
    void SetColumnarScanCosts(std::optional<ColumnarScanCosts> costs) { columnar_scan_costs_ = costs; }

    [[nodiscard]] auto GetJoinOrderInfo() const -> const JoinOrderInfo& { return join_info_; }

    // The last plan's outermost join edges: what its search, estimates and model read.
    [[nodiscard]] auto GetJoinEdges() const -> const JoinEdgeList& { return join_edges_; }

    // The last plan's outermost outer-join order rules: what its search and forced orders keep.
    [[nodiscard]] auto GetOrderRules() const -> const OrderRules& { return order_rules_; }

    // Raw pointers into the last plan, so they're only valid while that plan lives.
    // Step k is the node whose output is the join result after k + 1 tables.
    [[nodiscard]] auto GetStepNodes() const -> const std::vector<const PlanNode*>& { return step_nodes_; }
    // One per FROM slot: its scan or subtree root, or the filter on top of it.
    [[nodiscard]] auto GetScanNodes() const -> const std::vector<const PlanNode*>& { return scan_nodes_; }

private:
    // A query level's plan, not yet bound, and the rows it should hand up.
    struct Planned {
        std::unique_ptr<PlanNode> root;
        double rows{0.0};
        std::unique_ptr<QueryStatement> resolved;  // names only: the query as resolved, handed back
    };

    // A query level's body, with ORDER BY and paging over VALUES or set operations.
    // outer: enclosing levels' items, known to names but out of reach.
    // report: this level fills the join report.
    [[nodiscard]] auto PlanBody(QueryStatement query, const CteScope& ctes, const std::vector<ScopeItem>& outer, bool report) -> Planned;

    // ORDER BY and paging over a set operation or VALUES list, as SELECT * over its rows.
    // Names only, they go back into query once resolved.
    [[nodiscard]] auto PlanRows(QueryStatement& query, const CteScope& ctes, const std::vector<ScopeItem>& outer) -> Planned;

    // One SELECT; each FROM slot is a table's scan or a planned subtree.
    [[nodiscard]] auto PlanSelect(SelectStatement stmt, const CteScope& ctes, const std::vector<ScopeItem>& outer, bool report) -> Planned;

    // left UNION / INTERSECT / EXCEPT [ALL] right: each branch its own query level,
    // each column unified to one type, named as the left branch names it.
    [[nodiscard]] auto PlanSetOp(SetOp set_op, const CteScope& ctes, const std::vector<ScopeItem>& outer) -> Planned;

    // A VALUES list: rows of constants, one type per column.
    [[nodiscard]] auto PlanValues(std::vector<std::vector<std::unique_ptr<Expression>>> rows, const CteScope& ctes, const std::vector<ScopeItem>& outer) -> Planned;

    // A query with a WITH list: each WITH query resolved in order, then the body,
    // under one Materialize per WITH query computed once.
    [[nodiscard]] auto PlanWith(QueryStatement query, const CteScope& ctes, const std::vector<ScopeItem>& outer, bool report) -> Planned;

    // A FROM item naming a WITH query: its buffer's reader, or its query in place.
    [[nodiscard]] auto PlanCteReference(CteDef& def) -> Planned;

    // A WITH query's own query, planned in its own scope. With resolve_only,
    // values it would compute at plan time raise nothing.
    [[nodiscard]] auto PlanCteQuery(const CteDef& def, bool resolve_only) -> Planned;

    // Resolves the names in a subquery's query, given what the level it sits in shows it
    // and that level's own enclosing levels, and says what it outputs.
    [[nodiscard]] auto ResolveSubquery(SubqueryExpr& subquery, const std::vector<ScopeItem>& level, const CteScope& ctes, const EnclosingLevels& enclosing) -> SubqueryOutput;

    // A SELECT whose names alone were wanted: its outputs typed over every column its
    // names could reach, and the statement as resolved.
    [[nodiscard]] auto NamesOnly(SelectStatement stmt, const std::vector<ScopeItem>& scope, const EnclosingLevels& enclosing) -> Planned;

    // A copy of expr with each scalar subquery a column of its output's type, added to
    // columns: a names-only pass types an output over them as the plan would.
    [[nodiscard]] auto TypedCopy(const Expression* expr, std::vector<Column>& columns) -> std::unique_ptr<Expression>;

    // Lists on every scan the columns its plan reads (read_columns).
    void AssignReadColumns(PlanNode* root) const;

    Catalog* catalog_;
    ScanCosts scan_costs_{};
    std::optional<ColumnarScanCosts> columnar_scan_costs_;

#ifdef SHILMANDB_HAS_LIBTORCH
    LearnedJoinOptimizer* learned_optimizer_{nullptr};
#endif

    std::optional<std::vector<int>> forced_order_;
    JoinOrderInfo join_info_;
    JoinEdgeList join_edges_;
    OrderRules order_rules_;
    std::vector<const PlanNode*> step_nodes_;
    std::vector<const PlanNode*> scan_nodes_;
    uint32_t next_id_{1};  // the next Column::id; one counter for every level of a plan
    int resolving_{0};     // above 0 while planning a WITH query only to check its names
    int names_only_{0};    // above 0 while resolving a subquery's names: each level stops once they resolve
    EnclosingLevels enclosing_;  // the query levels around the one being planned, innermost first
    bool rows_wrapper_{false};   // the next SELECT only orders or pages a set operation or VALUES list
    // Type names, by column id, that buffer readers and folded FROMs take from their sources.
    std::unordered_map<uint32_t, std::string> source_type_names_;
    // Each subquery of a level being planned, as written, until the level plans it.
    std::unordered_map<const SubqueryExpr*, std::unique_ptr<QueryStatement>> written_subqueries_;
    // What each subquery a level resolved outputs, for a names-only pass to type it by.
    std::unordered_map<const SubqueryExpr*, SubqueryOutput> subquery_outputs_;
    // What each subquery of a level being planned saw of that level, for a correlated one to see again.
    std::unordered_map<const SubqueryExpr*, std::vector<ScopeItem>> subquery_levels_;
    // A correlated subquery's terms reading out: the next SELECT planned pulls them here.
    PulledTerms* pull_{nullptr};
};

}  // namespace shilmandb
