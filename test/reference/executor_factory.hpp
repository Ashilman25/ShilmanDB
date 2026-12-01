#pragma once

#include "executor/executor_context.hpp"
#include "planner/plan_node.hpp"
#include "reference/executor.hpp"
#include <memory>

namespace shilmandb::reference {

class ExecutorFactory {
public:
    // Builds the executor tree for plan; every executor is profiled when ctx->op_stats is set.
    [[nodiscard]] static std::unique_ptr<Executor> CreateExecutor(const PlanNode* plan, ExecutorContext* ctx);
};

}  // namespace shilmandb::reference
