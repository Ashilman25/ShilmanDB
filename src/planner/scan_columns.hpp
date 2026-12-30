#pragma once
#include "parser/ast.hpp"
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace shilmandb {

// What CollectTableIndices adds for anything read from outside the level:
// an enclosing query's column, a subquery's result or a window call's.
constexpr int kOutsideLevel = -1;

// A slot a term reads, as an index. Terms placed among the joins read their own level only,
// so kOutsideLevel here means one that should have been rewritten first.
[[nodiscard]] size_t SlotIndex(int slot);

// Where each FROM item's column ids point: their slot and their column in its table.
struct ScanColumns {
    std::vector<int> slot{-1};       // by id; -1 for id 0, other levels' columns and ones the planner made
    std::vector<uint32_t> column{0};  // by id: the column's index in its slot

    // Notes that column id is column c of slot s.
    void Add(uint32_t id, int s, uint32_t c) {
        if (id >= slot.size()) {
            slot.resize(id + 1, -1);
            column.resize(id + 1, 0);
        }
        slot[id] = s;
        column[id] = c;
    }

    // The slot a resolved column reads from, or -1.
    [[nodiscard]] int SlotOf(const ColumnRef& col) const {
        return col.column_id < slot.size() ? slot[col.column_id] : -1;
    }

    // A FULL join's merged column: the left and right columns it reads, by id.
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> merged;

    // A subquery's column (its value, its mark, a filter's marker): the columns
    // its join reads from the level, by id. Its join sits where those are.
    std::unordered_map<uint32_t, std::vector<uint32_t>> via;

    // Adds the slots column id reads: its own, a merged column's two sides', or
    // what a subquery's join reads.
    void AddSlots(uint32_t id, std::unordered_set<int>& out) const {
        if (id < slot.size() && slot[id] >= 0) {
            out.insert(slot[id]);
            return;
        }
        const auto found = merged.find(id);
        if (found != merged.end()) {
            AddSlots(found->second.first, out);
            AddSlots(found->second.second, out);
            return;
        }
        const auto through = via.find(id);
        if (through == via.end()) return;
        for (const uint32_t read : through->second) AddSlots(read, out);
    }
};

// Adds the slot of every column in expr, CASE branches included. An enclosing query's
// column, a subquery and a window call add kOutsideLevel, so none is ever column-free;
// what a subquery or a window call reads of this level adds its slots too.
void CollectTableIndices(const Expression* expr, const ScanColumns& ids, std::unordered_set<int>& indices);

}  // namespace shilmandb
