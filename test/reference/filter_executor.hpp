#pragma once
#include "reference/executor.hpp"
#include <memory>

namespace shilmandb::reference {

class FilterExecutor : public Executor {
public:
    FilterExecutor(const PlanNode* plan, ExecutorContext* ctx, std::unique_ptr<Executor> child) : Executor(plan, ctx), child_(std::move(child)) {}

    void Init() override;
    bool Next(Tuple* tuple) override;
    void Close() override;

private:
    std::unique_ptr<Executor> child_;
};

}  // namespace shilmandb::reference
