#pragma once
#include "catalog/table_stats.hpp"
#include "parser/ast.hpp"
#include "planner/join_graph.hpp"
#include <vector>

namespace shilmandb {

class JoinOrderOptimizer {
public:

    // Only orders that keep the rules compete, and of those only ones connected through
    // the list's connections, so no needless cross product. If none is connected, or there
    // are no connections, every valid order competes. step_types: as in EstimateStepRows.
    [[nodiscard]] static auto FindBestOrder(const std::vector<TableStats>& stats, const JoinEdgeList& edges, const OrderRules& rules = {}, const std::vector<JoinType>& step_types = {}) -> std::vector<int>;
    [[nodiscard]] static auto EstimateCost(const std::vector<int>& order, const std::vector<TableStats>& stats, const JoinEdgeList& edges, const std::vector<JoinType>& step_types = {}) -> double;

    // Estimated row count after each table joins in. Element 0 is the first table's row count,
    // and EstimateCost is these values added up in order.
    // step_types[slot]: the join adding that slot. A LEFT step keeps at least its left rows,
    // a RIGHT step the new slot's, a FULL step both; missing or INNER is a plain join.
    [[nodiscard]] static auto EstimateStepRows(const std::vector<int>& order, const std::vector<TableStats>& stats, const JoinEdgeList& edges, const std::vector<JoinType>& step_types = {}) -> std::vector<double>;

    // The learned model's 48 inputs: per table its size, per slot pair its equi edge.
    [[nodiscard]] static auto BuildFeatureVector(const std::vector<TableStats>& stats, const JoinEdgeList& edges) -> std::vector<float>;

    // Hand-built ON clauses' column equalities, each table found by its written qualifier.
    [[nodiscard]] static auto EdgesFromClauses(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins) -> JoinEdgeList;

    // The same over JoinClauses, through EdgesFromClauses (the training data and older tests).
    // edges: the connections the search keeps to; none searches every order.
    [[nodiscard]] static auto FindBestOrder(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats, const std::vector<TableEdge>& edges = {}) -> std::vector<int>;
    [[nodiscard]] static auto EstimateCost(const std::vector<int>& order, const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats) -> double;
    [[nodiscard]] static auto EstimateStepRows(const std::vector<int>& order, const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats, const std::vector<JoinType>& step_types = {}) -> std::vector<double>;
    [[nodiscard]] static auto BuildFeatureVector(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats) -> std::vector<float>;
};

}  // namespace shilmandb
