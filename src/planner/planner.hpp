#pragma once
#include "catalog/catalog.hpp"
#include "parser/ast.hpp"
#include "planner/cost_model.hpp"
#include "planner/join_graph.hpp"
#include "planner/plan_node.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shilmandb {

#ifdef SHILMANDB_HAS_LIBTORCH
class LearnedJoinOptimizer;
#endif

// Who picked the join order. LEARNED_REJECTED means the model ran but its order wasn't used.
// WRITTEN: a LEFT join keeps the order the query is written in.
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
    std::vector<TableEdge> edges;       // tables tied by an ON condition or a two-table WHERE predicate - each pair is (low, high), sorted, no duplicates
    std::vector<int> order;
    JoinOrderSource source{JoinOrderSource::SINGLE_TABLE};
    std::vector<int> model_order;       // what the model proposed; empty if it didn't run or failed first
    std::vector<double> est_step_rows;  // cost formula's row estimate after each step of `order`
    double est_cost{0.0};               // est_step_rows added up
};

class Planner {
public:
    explicit Planner(Catalog* catalog);

#ifdef SHILMANDB_HAS_LIBTORCH
    Planner(Catalog* catalog, LearnedJoinOptimizer* learned_optimizer);
#endif

    [[nodiscard]] auto Plan(SelectStatement stmt) -> std::unique_ptr<PlanNode>;

    // Join tables in exactly this order instead of picking one. Plan() throws if the order
    // doesn't list every table once or would need a cross product.
    // With a LEFT join it must be the written order.
    void SetForcedJoinOrder(std::vector<int> order) { forced_order_ = std::move(order); }

    // What scans cost when choosing between a table scan and an index (default: cached reads).
    void SetScanCosts(const ScanCosts& costs) { scan_costs_ = costs; }

    // For the parallel executor: columnar tables' scans get these prices.
    // nullopt = the ScanCosts formulas.
    // Negative values exist only to force a plan (tests and timing runs).
    void SetColumnarScanCosts(std::optional<ColumnarScanCosts> costs) { columnar_scan_costs_ = costs; }

    // For the parallel executor: two-table WHERE equalities also count as joins when pricing orders.
    void SetParallelPlanning(bool on) { parallel_planning_ = on; }

    [[nodiscard]] auto GetJoinOrderInfo() const -> const JoinOrderInfo& { return join_info_; }

    // Raw pointers into the last plan, so they're only valid while that plan lives.
    // Step k is the node whose output is the join result after k + 1 tables.
    [[nodiscard]] auto GetStepNodes() const -> const std::vector<const PlanNode*>& { return step_nodes_; }
    // One per table slot: the table's scan, or the filter sitting on top of it.
    [[nodiscard]] auto GetScanNodes() const -> const std::vector<const PlanNode*>& { return scan_nodes_; }

private:
    // Lists on every scan the columns its plan reads (read_columns).
    void AssignReadColumns(PlanNode* root) const;

    Catalog* catalog_;
    ScanCosts scan_costs_{};
    std::optional<ColumnarScanCosts> columnar_scan_costs_;
    bool parallel_planning_{false};

#ifdef SHILMANDB_HAS_LIBTORCH
    LearnedJoinOptimizer* learned_optimizer_{nullptr};
#endif

    std::optional<std::vector<int>> forced_order_;
    JoinOrderInfo join_info_;
    std::vector<const PlanNode*> step_nodes_;
    std::vector<const PlanNode*> scan_nodes_;
};

}  // namespace shilmandb
