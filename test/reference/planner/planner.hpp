#pragma once
#include "catalog/catalog.hpp"
#include "parser/ast.hpp"
#include "planner/cost_model.hpp"
#include "planner/plan_node.hpp"
#include "planner/planner.hpp"
#include <memory>
#include <optional>
#include <vector>

namespace shilmandb::reference {

// The planner tuple mode used, frozen: one SELECT over tables, inner joins, COUNT as
// INTEGER, scans priced by ScanCosts, no model. It refuses every shape the frozen
// executor can't run. It shares the AST, plan nodes, catalog and stats types, and
// src/types/ (Value, CommonType), with the database's planner; the rest is its own.
class Planner {
public:
    explicit Planner(Catalog* catalog);

    // Plans one SELECT and binds it.
    [[nodiscard]] auto Plan(SelectStatement stmt) -> std::unique_ptr<PlanNode>;

    // Join tables in exactly this order instead of picking one. Plan() throws if the order
    // doesn't list every table once or would need a cross product.
    void SetForcedJoinOrder(std::vector<int> order) { forced_order_ = std::move(order); }

    // What scans cost when choosing between a table scan and an index (default: cached reads).
    void SetScanCosts(const ScanCosts& costs) { scan_costs_ = costs; }

    [[nodiscard]] auto GetJoinOrderInfo() const -> const JoinOrderInfo& { return join_info_; }

    // Raw pointers into the last plan, so they're only valid while that plan lives.
    // Step k is the node whose output is the join result after k + 1 tables.
    [[nodiscard]] auto GetStepNodes() const -> const std::vector<const PlanNode*>& { return step_nodes_; }
    // One per FROM slot: its scan, or the filter on top of it.
    [[nodiscard]] auto GetScanNodes() const -> const std::vector<const PlanNode*>& { return scan_nodes_; }

private:
    // The SELECT's plan, not yet bound.
    [[nodiscard]] auto PlanSelect(SelectStatement stmt) -> std::unique_ptr<PlanNode>;

    // Lists on every scan the columns its plan reads (read_columns).
    void AssignReadColumns(PlanNode* root) const;

    Catalog* catalog_;
    ScanCosts scan_costs_{};
    std::optional<std::vector<int>> forced_order_;
    JoinOrderInfo join_info_;
    std::vector<const PlanNode*> step_nodes_;
    std::vector<const PlanNode*> scan_nodes_;
};

}  // namespace shilmandb::reference
