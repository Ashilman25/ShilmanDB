#include "reference/reference.hpp"

#include "executor/executor_context.hpp"
#include "parser/parser.hpp"
#include "reference/executor_factory.hpp"
#include "reference/planner/planner.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace shilmandb::reference {

namespace {

[[nodiscard]] double ToMs(std::chrono::nanoseconds ns) {
    return std::chrono::duration<double, std::milli>(ns).count();
}

[[nodiscard]] OperatorStats StatsFor(const OperatorStatsMap& op_stats, const PlanNode* node) {
    auto it = op_stats.find(node);
    return it != op_stats.end() ? it->second : OperatorStats{};
}

[[nodiscard]] std::string ScanTable(const PlanNode* node) {
    switch (node->type) {
        case PlanNodeType::SEQ_SCAN: return static_cast<const SeqScanPlanNode*>(node)->table_name;
        case PlanNodeType::INDEX_SCAN: return static_cast<const IndexScanPlanNode*>(node)->table_name;
        default: return "";
    }
}

// The table a join adds: the scan at the bottom of its right side.
[[nodiscard]] std::string JoinedTable(const PlanNode* join) {
    if (join->children.size() < 2) return "";
    const PlanNode* node = join->children[1].get();
    while (!node->children.empty()) node = node->children[0].get();
    return ScanTable(node);
}

[[nodiscard]] std::string OperatorName(const PlanNode* node) {
    switch (node->type) {
        case PlanNodeType::SEQ_SCAN: return "SeqScan " + ScanTable(node);
        case PlanNodeType::INDEX_SCAN: return "IndexScan " + ScanTable(node);
        case PlanNodeType::FILTER: return "Filter";
        case PlanNodeType::HASH_JOIN: return "HashJoin +" + JoinedTable(node);
        case PlanNodeType::NESTED_LOOP_JOIN: return "NestedLoopJoin +" + JoinedTable(node);
        case PlanNodeType::SORT: return "Sort";
        case PlanNodeType::AGGREGATE: return "Aggregate";
        case PlanNodeType::PROJECTION: return "Projection";
        case PlanNodeType::LIMIT: return "Limit";
    }
    return "Unknown";
}

// Root first, then each child's whole subtree in order.
void CollectOperators(const PlanNode* node, int depth, const OperatorStatsMap& op_stats, std::vector<OperatorProfile>& out) {
    const auto stats = StatsFor(op_stats, node);
    const double total_ms = ToMs(stats.time);

    double children_ms = 0.0;
    for (const auto& child : node->children) {
        children_ms += ToMs(StatsFor(op_stats, child.get()).time);
    }

    // Clock reads inside the children can push their sum a hair past ours.
    out.push_back({OperatorName(node), depth, stats.rows, total_ms, std::max(0.0, total_ms - children_ms)});

    for (const auto& child : node->children) {
        CollectOperators(child.get(), depth + 1, op_stats, out);
    }
}

void FillAnalyzeProfile(const Planner& planner, const PlanNode* root, const OperatorStatsMap& op_stats, QueryProfile& profile) {
    for (const auto* step : planner.GetStepNodes()) {
        profile.step_rows.push_back(StatsFor(op_stats, step).rows);
    }

    const auto& scans = planner.GetScanNodes();
    for (int slot : profile.join.order) {
        profile.scan_rows.push_back(StatsFor(op_stats, scans[slot]).rows);
    }

    CollectOperators(root, 0, op_stats, profile.operators);
}

// The frozen planner, with the database's scan costs and no learned model.
[[nodiscard]] Planner MakePlanner(const Database& db, const Options& options) {
    Planner planner(db.GetCatalog());
    if (options.forced_join_order) {
        planner.SetForcedJoinOrder(*options.forced_join_order);
    }
    planner.SetScanCosts(db.GetScanCosts());
    return planner;
}

}  // namespace

PlannedQuery Plan(const Database& db, const std::string& sql, const Options& options) {
    Parser parser(sql);
    auto stmt = parser.Parse();

    auto planner = MakePlanner(db, options);
    PlannedQuery out;
    out.plan = planner.Plan(std::move(*stmt));
    out.join = planner.GetJoinOrderInfo();
    out.steps = planner.GetStepNodes();
    return out;
}

QueryResult RunQuery(Database& db, const std::string& sql, const Options& options) {
    Parser parser(sql);
    auto stmt = parser.Parse();

    auto planner = MakePlanner(db, options);
    auto plan = planner.Plan(std::move(*stmt));

    // Declared before the executor so the profilers' pointers into it outlive them.
    OperatorStatsMap op_stats;
    ExecutorContext ctx{db.GetBufferPoolManager(), db.GetCatalog(), options.analyze ? &op_stats : nullptr};
    auto executor = ExecutorFactory::CreateExecutor(plan.get(), &ctx);

    executor->Init();
    std::vector<Tuple> tuples;
    Tuple tuple;
    try {
        while (executor->Next(&tuple)) {
            tuples.push_back(std::move(tuple));
        }
    } catch (...) {
        executor->Close();
        throw;
    }
    executor->Close();

    // Stats are final after Close,
    // and the planner's node pointers are good while the plan lives.
    QueryProfile profile;
    profile.join = planner.GetJoinOrderInfo();
    if (options.analyze) {
        FillAnalyzeProfile(planner, plan.get(), op_stats, profile);
    }

    return QueryResult{std::move(plan->output_schema), std::move(tuples), std::move(profile)};
}

}  // namespace shilmandb::reference
