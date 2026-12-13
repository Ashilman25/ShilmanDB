#include "planner/join_graph.hpp"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <numeric>

namespace shilmandb {

void AddEquiPair(JoinEdgeList& list, int slot_x, const std::string& col_x, int slot_y, const std::string& col_y) {
    assert(slot_x != slot_y && "an equality joins two different slots");
    if (slot_x > slot_y) {
        AddEquiPair(list, slot_y, col_y, slot_x, col_x);
        return;
    }
    auto it = std::find_if(list.equi.begin(), list.equi.end(), [&](const EquiEdge& e) { return e.slot_a == slot_x && e.slot_b == slot_y; });
    if (it == list.equi.end()) {
        list.equi.push_back(EquiEdge{slot_x, slot_y, {}});
        it = std::prev(list.equi.end());
    }
    // An equality written twice still counts once in the estimate.
    const std::pair<std::string, std::string> pair(col_x, col_y);
    if (std::find(it->column_pairs.begin(), it->column_pairs.end(), pair) != it->column_pairs.end()) return;
    it->column_pairs.push_back(pair);
}

void AddConnection(JoinEdgeList& list, int slot_x, int slot_y) {
    assert(slot_x != slot_y && "a connection ties two different slots");
    list.connections.emplace_back(std::min(slot_x, slot_y), std::max(slot_x, slot_y));
}

void SortConnections(JoinEdgeList& list) {
    auto& edges = list.connections;
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

auto IsConnectedOrder(const std::vector<int>& order, const std::vector<TableEdge>& edges) -> bool {
    // The placed tables are just the front of the order, so we search that instead of
    // building a lookup table. Odd slot values (negative, too large) can't go out of bounds.
    for (size_t k = 1; k < order.size(); ++k) {
        const auto placed_end = order.begin() + static_cast<std::ptrdiff_t>(k);
        const auto is_placed = [&](int slot) { return std::find(order.begin(), placed_end, slot) != placed_end; };

        const int next = order[k];
        const bool tied = std::any_of(edges.begin(), edges.end(), [&](const TableEdge& e) {
            return (e.first == next && is_placed(e.second)) || (e.second == next && is_placed(e.first));
        });
        if (!tied) return false;
    }
    return true;
}

auto ConnectedOrders(int num_tables, const std::vector<TableEdge>& edges) -> std::vector<std::vector<int>> {
    if (num_tables <= 0) return {};

    std::vector<int> order(static_cast<size_t>(num_tables));
    std::iota(order.begin(), order.end(), 0);

    std::vector<std::vector<int>> connected;
    do {
        if (IsConnectedOrder(order, edges)) connected.push_back(order);
    } while (std::next_permutation(order.begin(), order.end()));
    return connected;
}

}  // namespace shilmandb
