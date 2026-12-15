#pragma once
#include "planner/join_graph.hpp"
#include <vector>

namespace shilmandb::reference {

// True if every table after the first shares an edge with a table already placed.
[[nodiscard]] auto IsConnectedOrder(const std::vector<int>& order, const std::vector<TableEdge>& edges) -> bool;

}  // namespace shilmandb::reference
