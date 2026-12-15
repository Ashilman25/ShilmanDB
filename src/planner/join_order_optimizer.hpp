#pragma once
#include "catalog/table_stats.hpp"
#include "parser/ast.hpp"
#include "planner/join_graph.hpp"
#include <vector>

namespace shilmandb {

class JoinOrderOptimizer {
public:

    // Only orders connected through the list's connections compete, so no needless cross product.
    // If no order is connected, or there are no connections, every order competes.
    [[nodiscard]] static auto FindBestOrder(const std::vector<TableStats>& stats, const JoinEdgeList& edges) -> std::vector<int>;
    [[nodiscard]] static auto EstimateCost(const std::vector<int>& order, const std::vector<TableStats>& stats, const JoinEdgeList& edges) -> double;

    // Estimated row count after each table joins in. Element 0 is the first table's row count,
    // and EstimateCost is these values added up in order.
    // keeps_left[slot]: a LEFT or FULL join adds that slot, so its step never loses rows;
    // keeps_right[slot]: a RIGHT or FULL join adds it, so the step keeps every row of it.
    [[nodiscard]] static auto EstimateStepRows(const std::vector<int>& order, const std::vector<TableStats>& stats, const JoinEdgeList& edges, const std::vector<bool>& keeps_left = {},
                                               const std::vector<bool>& keeps_right = {}) -> std::vector<double>;

    // The learned model's 48 inputs: per table its size, per slot pair its equi edge.
    [[nodiscard]] static auto BuildFeatureVector(const std::vector<TableStats>& stats, const JoinEdgeList& edges) -> std::vector<float>;

    // Hand-built ON clauses' column equalities, each table found by its written qualifier.
    [[nodiscard]] static auto EdgesFromClauses(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins) -> JoinEdgeList;

    // The same over JoinClauses, through EdgesFromClauses (the training data and older tests).
    // edges: the connections the search keeps to; none searches every order.
    [[nodiscard]] static auto FindBestOrder(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats, const std::vector<TableEdge>& edges = {}) -> std::vector<int>;
    [[nodiscard]] static auto EstimateCost(const std::vector<int>& order, const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats) -> double;
    [[nodiscard]] static auto EstimateStepRows(const std::vector<int>& order, const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats, const std::vector<bool>& keeps_left = {}) -> std::vector<double>;
    [[nodiscard]] static auto BuildFeatureVector(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats) -> std::vector<float>;
};

}  // namespace shilmandb
