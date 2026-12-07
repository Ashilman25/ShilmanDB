#pragma once
#include "parser/ast.hpp"
#include <cstdint>
#include <optional>

namespace shilmandb {

// A query's LIMIT and OFFSET as row counts.
struct RowCounts {
    std::optional<int64_t> limit;  // empty for no limit: none written, ALL or NULL
    int64_t offset{0};
};

// Folds LIMIT and OFFSET to constants as Postgres does: OFFSET's value, LIMIT's,
// then their signs. NULL is no limit or no offset;
// a decimal rounds half away from zero.
// Both must be resolved, typed and free of columns already.
[[nodiscard]] RowCounts FoldRowCounts(const Expression* limit, const Expression* offset);

}  // namespace shilmandb
