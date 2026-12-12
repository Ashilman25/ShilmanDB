#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/vector.hpp"
#include <memory>
#include <vector>

namespace shilmandb::parallel {

// Emits each active input row as many times as its integer count says;
// a count that is NULL or below 1 drops the row. The output holds
// the input's first types.size() slots, of those types, in order.
class RepeatOperator : public Operator {
public:
    // Throws DatabaseException when count isn't an integer.
    RepeatOperator(std::unique_ptr<CompiledExpr> count, std::vector<VType> types);

    [[nodiscard]] std::unique_ptr<LocalState> MakeLocal() const override;

    // HAVE_MORE_OUTPUT until every copy of every input row has gone out.
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override;

private:
    std::unique_ptr<CompiledExpr> count_;
    std::vector<VType> types_;
};

}  // namespace shilmandb::parallel
