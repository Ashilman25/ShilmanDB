#pragma once
#include "executor/parallel/batch.hpp"
#include "executor/parallel/vector.hpp"
#include "parser/ast.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace shilmandb::parallel {

// Where each input column sits in a batch. slot_of_column[c] == -1: not present.
struct InputLayout {
    std::vector<int> slot_of_column;      // indexed by the plan schema's column index (bound_index)
    std::vector<VType> slot_types;        // indexed by slot
    std::vector<uint8_t> slot_precision;
    std::vector<uint8_t> slot_nullable;   // indexed by slot: 1 = may hold NULLs; a missing entry means not
};

// Per-worker temporaries (vectors, selections, lookup tables), reused across calls.
// Each thread keeps its own; compiled expressions hold no per-call state.
struct EvalScratch {
private:
    friend struct ScratchAccess;
    std::vector<std::unique_ptr<Vector>> vectors_[4];  // free vectors by storage: 64-bit, 128-bit, double, string
    std::vector<std::unique_ptr<Selection>> selections_;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> tables_;
};

// A bound expression compiled into typed kernels over a batch's vectors.
// Immutable once built, so several workers may evaluate one at the same time.
class CompiledExpr {
public:
    // Throws DatabaseException for AGGREGATE, STAR, an unbound column, a column not in
    // the layout, and anything that would fail on every row.
    [[nodiscard]] static std::unique_ptr<CompiledExpr> Compile(const Expression& expr, const InputLayout& in);

    // The AND of several expressions as one tree, left first; nullptr for none.
    // Each part throws as Compile would.
    [[nodiscard]] static std::unique_ptr<CompiledExpr> CompileAnd(const std::vector<const Expression*>& parts, const InputLayout& in);

    virtual ~CompiledExpr() = default;

    // The type of every value this expression writes.
    [[nodiscard]] virtual VType Type() const = 0;

    // Writes a value for every row in `rows` into out at the same physical index.
    // Strings come out plain, pointing into the batch or this tree's constants.
    // NULL rows get out's NULL flags and a placeholder value; when MayBeNull() is
    // false, or no row is NULL, out's NULL array is put out of use.
    virtual void Evaluate(const Batch& in, const Selection& rows, Vector& out, EvalScratch& scratch) const = 0;

    // Narrows sel to the rows where this expression is true (a non-zero INTEGER, not NULL).
    virtual void Select(const Batch& in, Selection& sel, EvalScratch& scratch) const = 0;

    // Narrows sel to the rows where this expression is false: not true and not NULL.
    virtual void SelectFalse(const Batch& in, Selection& sel, EvalScratch& scratch) const = 0;

    // True when some row's value may be NULL.
    [[nodiscard]] virtual bool MayBeNull() const = 0;

    // A bare column's own batch vector, read in place; nullptr for computed expressions.
    [[nodiscard]] virtual const Vector* Direct(const Batch&) const { return nullptr; }

    // The slot a bare column reads; none for computed expressions.
    [[nodiscard]] virtual std::optional<uint32_t> Slot() const { return std::nullopt; }
};

// One column of several layouts, read in one form as CASE types results.
struct CommonColumn {
    std::vector<std::unique_ptr<CompiledExpr>> reads;  // one per layout, each giving `type`
    VType type;
    uint8_t precision{0};  // an integer type's or exact DECIMAL's digits, else 0
};

// Column `column` of each layout, converted to one form of `result`:
// integers widen, exact decimals take the largest scale and width, and a
// double makes doubles. A text column under another result holds only
// NULLs: an untyped NULL its query left.
[[nodiscard]] CommonColumn CompileCommonColumn(uint32_t column, const std::vector<const InputLayout*>& layouts, TypeId result);

// expr's values for in's active rows: a bare column's own batch vector, read in place
// (strings may stay coded), else expr evaluated into out.
[[nodiscard]] const Vector& ValuesFor(const CompiledExpr& expr, const Batch& in, Vector& out, EvalScratch& scratch);

// Adds the columns (plan schema indexes) an expression reads to out, kept sorted and unique.
void CollectColumns(const Expression& expr, std::vector<uint32_t>& out);

// Appends the parts of an AND tree, left first.
void SplitAnd(const Expression& expr, std::vector<const Expression*>& out);

}  // namespace shilmandb::parallel
