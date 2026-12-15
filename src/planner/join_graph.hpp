#pragma once
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {

// Two table slots tied by a join predicate. Direction doesn't matter.
using TableEdge = std::pair<int, int>;

// Column equalities between two slots, slot_a < slot_b; names feed the distinct-count lookup.
struct EquiEdge {
    int slot_a;
    int slot_b;
    std::vector<std::pair<std::string, std::string>> column_pairs;  // (column of slot_a, column of slot_b)
};

// Every join a query level writes, read once by column id.
struct JoinEdgeList {
    std::vector<EquiEdge> equi;          // two-slot column equalities: their selectivity counts
    std::vector<TableEdge> connections;  // every two-slot conjunct, (low, high), sorted and unique
};

// Adds col_x = col_y between two different slots, low slot first.
// Every pair between the same two slots shares one edge; a repeated pair is skipped.
void AddEquiPair(JoinEdgeList& list, int slot_x, const std::string& col_x, int slot_y, const std::string& col_y);

// Adds a connection between two different slots, as (low, high).
void AddConnection(JoinEdgeList& list, int slot_x, int slot_y);

// Sorts the connections and drops repeats.
void SortConnections(JoinEdgeList& list);

// True if every table after the first shares an edge with a table already placed
[[nodiscard]] auto IsConnectedOrder(const std::vector<int>& order, const std::vector<TableEdge>& edges) -> bool;

// Every connected order of tables 0..num_tables-1 in alphabetical order.
[[nodiscard]] auto ConnectedOrders(int num_tables, const std::vector<TableEdge>& edges) -> std::vector<std::vector<int>>;

}  // namespace shilmandb
