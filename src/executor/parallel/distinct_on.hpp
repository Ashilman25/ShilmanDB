#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/pipeline.hpp"
#include <memory>
#include <vector>

namespace shilmandb::parallel {

// Keeps the first row of each run of equal keys in a sort's one morsel.
// The last key carries across batches. Keys equal as the sort compares them:
// NULL equals NULL, 0 equals -0, and NaNs equal only when their bits do.
class DistinctOnOperator : public Operator {
public:
    explicit DistinctOnOperator(std::vector<std::unique_ptr<CompiledExpr>> keys);

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override;
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override;

private:
    std::vector<std::unique_ptr<CompiledExpr>> keys_;
};

}  // namespace shilmandb::parallel
