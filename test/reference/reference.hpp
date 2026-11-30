#pragma once
#include "engine/database.hpp"
#include "planner/plan_node.hpp"
#include "planner/planner.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

// The parallel executor's reference in tests: a frozen copy of the old tuple
// executor that plans and answers as tuple mode did. It reads columnar tables
// only. No new SQL feature goes in;
// a test that needs one checks it another way.
namespace shilmandb::reference {

// What a test may set on a reference run.
struct Options {
    std::optional<std::vector<int>> forced_join_order;  // plan the joins in exactly this order
    bool analyze{false};                                // count rows and time every operator
};

// A plan, the planner's join decision for it, and each join step's node.
struct PlannedQuery {
    std::unique_ptr<PlanNode> plan;
    JoinOrderInfo join;
    std::vector<const PlanNode*> steps;  // point into plan
};

// Plans sql as tuple mode did: a bare planner, no model, parallel planning off.
[[nodiscard]] PlannedQuery Plan(const Database& db, const std::string& sql, const Options& options = {});

// Plans and runs sql. COUNT columns are INTEGER, as tuple mode typed them.
[[nodiscard]] QueryResult RunQuery(Database& db, const std::string& sql, const Options& options = {});

}  // namespace shilmandb::reference
