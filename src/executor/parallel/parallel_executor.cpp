#include "executor/parallel/parallel_executor.hpp"
#include "common/exception.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/temp_file.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>

namespace shilmandb::parallel {

namespace {

// Turns each node's own time into its subtree's total, children first; returns it.
std::chrono::nanoseconds AddSubtreeTimes(const PlanNode& node, OperatorStatsMap& stats) {
    std::chrono::nanoseconds children{0};
    for (const auto& child : node.children) children += AddSubtreeTimes(*child, stats);
    OperatorStats& own = stats[&node];
    own.time += children;
    return own.time;
}

// Removes the temp directories the query's spills made when it goes.
class MadeDirectoriesCleanup {
public:
    explicit MadeDirectoriesCleanup(SpillCounters* spill) : spill_(spill) {}
    ~MadeDirectoriesCleanup() {
        if (spill_ != nullptr) RemoveMadeDirectories(*spill_);
    }
    MadeDirectoriesCleanup(const MadeDirectoriesCleanup&) = delete;
    MadeDirectoriesCleanup& operator=(const MadeDirectoriesCleanup&) = delete;

private:
    SpillCounters* spill_;
};

}  // namespace

// Compiles, then runs. With analyze on, the own times become totals at the end,
// each operator's time including everything below it.
std::vector<Tuple> RunParallelQuery(const PlanNode& root, QueryContext& ctx) {
    // Declared first, so it runs after the plan and its spill files are gone
    const MadeDirectoriesCleanup cleanup(ctx.spill);
    PhysicalPlan plan = CompilePlan(root, ctx);
    std::vector<Tuple> tuples = RunPhysicalPlan(plan, ctx);
    if (ctx.op_stats != nullptr) (void)AddSubtreeTimes(root, *ctx.op_stats);
    return tuples;
}

// Running in turn is enough once every dependency comes earlier and finalizes its sink,
// and a sink fed by several pipelines is finalized by its last one alone.
std::vector<Tuple> RunPhysicalPlan(PhysicalPlan& plan, QueryContext& ctx) {
    const auto& pipelines = plan.pipelines;
    for (size_t i = 0; i < pipelines.size(); ++i) {
        for (size_t d : pipelines[i].depends_on) {
            if (d >= i) {
                throw DatabaseException(sqlstate::kInternalError, "the parallel executor's pipeline " + std::to_string(i) + " depends on pipeline " + std::to_string(d) + ", which doesn't run before it");
            }
            if (!pipelines[d].finalizes_sink) {
                throw DatabaseException(sqlstate::kInternalError, "the parallel executor's pipeline " + std::to_string(i) + " depends on pipeline " + std::to_string(d) + ", which doesn't finalize its sink");
            }
        }
    }
    
    for (size_t i = 0; i < pipelines.size(); ++i) {
        const auto later = std::find_if(pipelines.begin() + static_cast<std::ptrdiff_t>(i) + 1, pipelines.end(), [&](const Pipeline& p) { return p.sink == pipelines[i].sink; });
        if (pipelines[i].finalizes_sink && later != pipelines.end()) {
            throw DatabaseException(sqlstate::kInternalError, "the parallel executor's pipeline " + std::to_string(i) + " finalizes a sink that pipeline " + std::to_string(later - pipelines.begin()) + " still feeds");
        }
        if (!pipelines[i].finalizes_sink && later == pipelines.end()) {
            throw DatabaseException(sqlstate::kInternalError, "the parallel executor's pipeline " + std::to_string(i) + " feeds a sink no later pipeline finalizes");
        }
    }
    for (Pipeline& p : plan.pipelines) RunPipeline(p, ctx);
    return plan.result->TakeTuples();
}

// hardware_concurrency may report 0 when it can't tell.
unsigned ResolveThreads(unsigned requested) {
    const unsigned threads = requested != 0 ? requested : std::max(1u, std::thread::hardware_concurrency());
    return std::min(threads, kMaxThreads);
}

}  // namespace shilmandb::parallel
