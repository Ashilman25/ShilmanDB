#pragma once
#include "catalog/schema.hpp"
#include "executor/executor_context.hpp"
#include "planner/plan_node.hpp"
#include "types/tuple.hpp"

// A frozen copy of the old tuple executor, kept only as the parallel executor's
// reference in tests. It plans and answers as tuple mode did; nothing new goes in.
namespace shilmandb::reference {

// One operator, pulled a row at a time.
class Executor {
public:
    Executor(const PlanNode* plan, ExecutorContext* ctx) : plan_(plan), ctx_(ctx) {}
    virtual ~Executor() = default;

    virtual void Init() = 0;
    virtual bool Next(Tuple* tuple) = 0;
    virtual void Close() = 0;

    const Schema& GetOutputSchema() const { return plan_->output_schema; }

protected:
    const PlanNode* plan_;
    ExecutorContext* ctx_;
};

}  // namespace shilmandb::reference
