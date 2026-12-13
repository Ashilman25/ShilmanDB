#pragma once
#include <cstdint>
#include <vector>

#include "planner/plan_node.hpp"

namespace shilmandb::reference {

// A column an operator reads that comes from a scan which doesn't list it.
struct UnlistedRead {
    const PlanNode* reader;  // the node whose expression reads the column
    uint32_t index;          // the column's position in the row that node reads
    const PlanNode* scan;    // the scan the column comes from
    uint32_t scan_column;    // the column's index in that scan's table
};

// Every read of a scan column missing from that scan's read_columns.
[[nodiscard]] std::vector<UnlistedRead> FindUnlistedReads(const PlanNode& root);

}  // namespace shilmandb::reference
