#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include "planner/plan_node.hpp"
#include <cstdint>
#include <memory>
#include <vector>

namespace shilmandb {

// The window calls of one query level, each distinct one once, and the column each gives.
struct LevelWindows {
    std::vector<std::unique_ptr<WindowCall>> calls;  // a default left out: it's worked out above
    std::vector<Column> columns;                     // one per call
    std::vector<Column> flags;                       // one per call: its default flag's, with id 0 when it has none
};

// Replaces each window call in expr with a reference to its column. A lag or lead with
// a default becomes CASE WHEN flag = 1 THEN default ELSE value END, so a default is
// computed only where it's used. input: what the windows' rows hold.
void ExtractWindows(std::unique_ptr<Expression>& expr, LevelWindows& windows, const Schema& input, uint32_t& next_id);

// Partitions every window call of stmt's select list, sort keys and DISTINCT ON by columns
// too, so each sees the rows of one outer row only.
void PartitionAlsoBy(SelectStatement& stmt, const std::vector<const ColumnRef*>& columns);

// Stacks the nodes computing windows above input, in the order the calls were written.
// Calls with the same partitions share one when one's ORDER BY starts the other's.
[[nodiscard]] std::unique_ptr<PlanNode> AttachWindows(std::unique_ptr<PlanNode> input, LevelWindows windows);

}  // namespace shilmandb
