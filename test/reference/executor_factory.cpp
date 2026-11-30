#include "reference/executor_factory.hpp"
#include "reference/columnar_scan_executor.hpp"
#include "reference/index_scan_executor.hpp"
#include "reference/filter_executor.hpp"
#include "reference/hash_join_executor.hpp"
#include "reference/nested_loop_join_executor.hpp"
#include "reference/sort_executor.hpp"
#include "reference/aggregate_executor.hpp"
#include "reference/projection_executor.hpp"
#include "reference/limit_executor.hpp"
#include "reference/profiling_executor.hpp"
#include "common/exception.hpp"

namespace shilmandb::reference {

namespace {

// Builds the executor for one plan node. Children go back through
// ExecutorFactory::CreateExecutor so they get profiled too.
[[nodiscard]] std::unique_ptr<Executor> BuildExecutor(const PlanNode* plan, ExecutorContext* ctx) {
    switch (plan->type) {
        case PlanNodeType::SEQ_SCAN:
            return std::make_unique<ColumnarScanExecutor>(plan, ctx);

        case PlanNodeType::INDEX_SCAN:
            return std::make_unique<IndexScanExecutor>(plan, ctx);

        case PlanNodeType::FILTER: {
            auto child = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            return std::make_unique<FilterExecutor>(plan, ctx, std::move(child));
        }

        case PlanNodeType::HASH_JOIN: {
            auto left  = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            auto right = ExecutorFactory::CreateExecutor(plan->children[1].get(), ctx);
            return std::make_unique<HashJoinExecutor>(plan, ctx, std::move(left), std::move(right));
        }

        case PlanNodeType::NESTED_LOOP_JOIN: {
            auto left  = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            auto right = ExecutorFactory::CreateExecutor(plan->children[1].get(), ctx);
            return std::make_unique<NestedLoopJoinExecutor>(plan, ctx, std::move(left), std::move(right));
        }

        case PlanNodeType::SORT: {
            auto child = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            return std::make_unique<SortExecutor>(plan, ctx, std::move(child));
        }

        case PlanNodeType::AGGREGATE: {
            auto child = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            return std::make_unique<AggregateExecutor>(plan, ctx, std::move(child));
        }

        case PlanNodeType::PROJECTION: {
            auto child = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            return std::make_unique<ProjectionExecutor>(plan, ctx, std::move(child));
        }

        case PlanNodeType::LIMIT: {
            auto child = ExecutorFactory::CreateExecutor(plan->children[0].get(), ctx);
            return std::make_unique<LimitExecutor>(plan, ctx, std::move(child));
        }

        default:
            throw DatabaseException("Unknown plan node type");
    }
}

}  // namespace

std::unique_ptr<Executor> ExecutorFactory::CreateExecutor(const PlanNode* plan, ExecutorContext* ctx) {
    if (ctx->op_stats == nullptr) return BuildExecutor(plan, ctx);
    return std::make_unique<ProfilingExecutor>(plan, ctx, BuildExecutor(plan, ctx));
}

}  // namespace shilmandb::reference
