#pragma once
#include "executor/parallel/expression.hpp"
#include "executor/parallel/pipeline.hpp"
#include "executor/parallel/vector.hpp"
#include <cstdint>
#include <memory>
#include <utility>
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

// Puts some slots' NULL arrays out of use, once every row that was NULL there is gone.
// Readers of a column that can't be NULL expect none.
class NoNullsLeftOperator : public Operator {
public:
    explicit NoNullsLeftOperator(std::vector<uint32_t> slots) : slots_(std::move(slots)) {}

    // Hands the batch on by swapping. Debug checks that no active row is NULL in the slots.
    OpResult Execute(Batch& in, Batch& out, LocalState* local) const override;

private:
    std::vector<uint32_t> slots_;
};

}  // namespace shilmandb::parallel
