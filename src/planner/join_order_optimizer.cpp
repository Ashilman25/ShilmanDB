#include "planner/join_order_optimizer.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace shilmandb {

namespace {

// The slot a qualifier names: the one with that range name (alias, else table name),
// else the first whose alias or table name it is.
auto ResolveTableIndex(const std::optional<std::string>& col_table_name, const std::vector<TableRef>& tables) -> int {
    if (!col_table_name.has_value()) return -1;
    const auto& name = col_table_name.value();

    for (int i = 0; i < static_cast<int>(tables.size()); ++i) {
        if (tables[i].alias.value_or(tables[i].table_name) == name) return i;
    }
    for (int i = 0; i < static_cast<int>(tables.size()); ++i) {
        if (tables[i].alias.has_value() && tables[i].alias.value() == name) return i;
        if (tables[i].table_name == name) return i;
    }
    return -1;
}

// Adds each qualified `column = column` across two tables in expr's AND chain.
void ExtractEquiJoinPairs(const Expression* expr, const std::vector<TableRef>& tables, JoinEdgeList& list) {
    if (!expr) return;

    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (!bin) return;

    if (bin->op == BinaryOp::Op::AND) {
        ExtractEquiJoinPairs(bin->left.get(), tables, list);
        ExtractEquiJoinPairs(bin->right.get(), tables, list);
        return;
    }

    if (bin->op != BinaryOp::Op::EQ) return;

    const auto* left_col = dynamic_cast<const ColumnRef*>(bin->left.get());
    const auto* right_col = dynamic_cast<const ColumnRef*>(bin->right.get());
    if (!left_col || !right_col) return;

    const int left_idx = ResolveTableIndex(left_col->table_name, tables);
    const int right_idx = ResolveTableIndex(right_col->table_name, tables);
    if (left_idx < 0 || right_idx < 0 || left_idx == right_idx) return;

    AddEquiPair(list, left_idx, left_col->column_name, right_idx, right_col->column_name);
    AddConnection(list, left_idx, right_idx);
}


auto LookupDistinct(const TableStats& stats, const std::string& col_name) -> uint64_t {
    auto it = stats.distinct_counts.find(col_name);
    return (it != stats.distinct_counts.end()) ? it->second : stats.row_count;
}


// Walks the join order, calling on_step with the estimated rows after each table joins.
// step_types[slot]: the join adding that slot, which may keep rows a plain join would lose.
template <typename OnStep>
void WalkSteps(const std::vector<int>& order, const std::vector<EquiEdge>& edges, const std::vector<TableStats>& stats, const std::vector<JoinType>& step_types, OnStep&& on_step) {
    if (order.empty()) return;

    double intermediate = static_cast<double>(stats[order[0]].row_count);
    on_step(intermediate);

    std::unordered_set<int> joined;
    joined.insert(order[0]);

    for (size_t k = 1; k < order.size(); ++k) {
        const int new_table = order[k];
        const double new_rows = static_cast<double>(stats[new_table].row_count);
        const JoinType type = static_cast<size_t>(new_table) < step_types.size() ? step_types[new_table] : JoinType::INNER;

        // A subquery's SEMI join keeps at most the rows so far: a share of them as large as
        // the subquery's distinct keys are against theirs. ANTI keeps the rest.
        if (type == JoinType::SEMI || type == JoinType::ANTI) {
            double share = 1.0;
            for (const auto& edge : edges) {
                const bool new_is_a = edge.slot_a == new_table;
                const int other = new_is_a ? edge.slot_b : edge.slot_a;
                if ((!new_is_a && edge.slot_b != new_table) || joined.find(other) == joined.end()) continue;
                for (const auto& [col_a, col_b] : edge.column_pairs) {
                    const auto inner = LookupDistinct(stats[new_table], new_is_a ? col_a : col_b);
                    const auto outer = LookupDistinct(stats[other], new_is_a ? col_b : col_a);
                    if (outer > 0) share = std::min(share, static_cast<double>(inner) / static_cast<double>(outer));
                }
            }
            const double kept = intermediate * share;
            intermediate = type == JoinType::SEMI ? kept : intermediate - kept;
            on_step(intermediate);
            joined.insert(new_table);
            continue;
        }

        double selectivity = 1.0;
        bool has_join = false;

        for (const auto& edge : edges) {
            bool a_in_joined = joined.find(edge.slot_a) != joined.end();
            bool b_in_joined = joined.find(edge.slot_b) != joined.end();

            bool a_is_new = (edge.slot_a == new_table);
            bool b_is_new = (edge.slot_b == new_table);

            if ((a_in_joined && b_is_new) || (b_in_joined && a_is_new)) {
                has_join = true;
                for (const auto& [col_a, col_b] : edge.column_pairs) {
                    auto v_a = LookupDistinct(stats[edge.slot_a], col_a);
                    auto v_b = LookupDistinct(stats[edge.slot_b], col_b);
                    auto max_v = std::max(v_a, v_b);

                    if (max_v > 0) {
                        selectivity *= 1.0 / static_cast<double>(max_v);
                    }
                }
            }
        }

        const double joined_rows = has_join ? intermediate * new_rows * selectivity : intermediate * new_rows;
        // A kept side never shrinks: LEFT keeps the rows so far, RIGHT the new slot's, FULL both.
        double rows = joined_rows;
        if (type == JoinType::LEFT || type == JoinType::FULL) rows = std::max(rows, intermediate);
        if (type == JoinType::RIGHT || type == JoinType::FULL) rows = std::max(rows, new_rows);
        intermediate = rows;

        on_step(intermediate);
        joined.insert(new_table);
    }
}


// Cost is the sum of every step's row count. Runs once per permutation, so it adds up in place
// instead of building a vector.
auto EstimateCostInternal(const std::vector<int>& order, const std::vector<EquiEdge>& edges, const std::vector<TableStats>& stats, const std::vector<JoinType>& step_types) -> double {
    double total_cost = 0.0;
    WalkSteps(order, edges, stats, step_types, [&total_cost](double rows) { total_cost += rows; });
    return total_cost;
}

}  // anonymous namespace


auto JoinOrderOptimizer::FindBestOrder(const std::vector<TableStats>& stats, const JoinEdgeList& edges, const OrderRules& rules, const std::vector<JoinType>& step_types) -> std::vector<int> {
    const auto n = static_cast<int>(stats.size());

    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    if (n <= 1 || n > 6) return perm;

    // Try connected valid orders first; if none exists, try every valid order
    for (const bool connected_only : {true, false}) {
        if (connected_only && edges.connections.empty()) continue;

        double best_cost = std::numeric_limits<double>::max();
        std::vector<int> best_order;

        do {
            if (connected_only && !IsConnectedOrder(perm, edges.connections)) continue;
            if (!IsValidOrder(perm, rules)) continue;

            double cost = EstimateCostInternal(perm, edges.equi, stats, step_types);
            if (cost < best_cost) {
                best_cost = cost;
                best_order = perm;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));

        if (!best_order.empty()) return best_order;
    }

    return perm;
}

auto JoinOrderOptimizer::EstimateCost(const std::vector<int>& order, const std::vector<TableStats>& stats, const JoinEdgeList& edges, const std::vector<JoinType>& step_types) -> double {
    return EstimateCostInternal(order, edges.equi, stats, step_types);
}

auto JoinOrderOptimizer::EstimateStepRows(const std::vector<int>& order, const std::vector<TableStats>& stats, const JoinEdgeList& edges, const std::vector<JoinType>& step_types) -> std::vector<double> {
    std::vector<double> steps;
    steps.reserve(order.size());
    WalkSteps(order, edges.equi, stats, step_types, [&steps](double rows) { steps.push_back(rows); });
    return steps;
}

auto JoinOrderOptimizer::BuildFeatureVector(const std::vector<TableStats>& stats, const JoinEdgeList& edges) -> std::vector<float> {
    constexpr int kMaxTables = 6;
    constexpr int kTableFeatures = 3;
    constexpr int kPairFeatures = 2;
    constexpr int kNumPairs = 15;  // C(6, 2)
    constexpr int kTotalFeatures = kMaxTables * kTableFeatures + kNumPairs * kPairFeatures;

    std::vector<float> features(kTotalFeatures, 0.0f);
    const int n = std::min(static_cast<int>(stats.size()), kMaxTables);

    for (int i = 0; i < n; ++i) {
        features[i * kTableFeatures + 0] = static_cast<float>(std::log(static_cast<double>(stats[i].row_count) + 1.0));

        double avg_distinct = 0.0;
        if (!stats[i].distinct_counts.empty()) {
            double sum = 0.0;
            for (const auto& [col, cnt] : stats[i].distinct_counts) {
                sum += static_cast<double>(cnt);
            }

            avg_distinct = sum / static_cast<double>(stats[i].distinct_counts.size());
        }
        features[i * kTableFeatures + 1] = static_cast<float>(std::log(avg_distinct + 1.0));
        features[i * kTableFeatures + 2] = 1.0f;
    }


    int p = 0;

    for (int i = 0; i < kMaxTables; ++i) {
        for (int j = i + 1; j < kMaxTables; ++j) {
            const int offset = kMaxTables * kTableFeatures + p * kPairFeatures;

            for (const auto& edge : edges.equi) {
                if ((edge.slot_a == i && edge.slot_b == j) || (edge.slot_a == j && edge.slot_b == i)) {

                    features[offset] = 1.0f;

                    if (!edge.column_pairs.empty() && i < n && j < n) {
                        const auto& [col_a, col_b] = edge.column_pairs[0];

                        auto v_a = LookupDistinct(stats[edge.slot_a], col_a);
                        auto v_b = LookupDistinct(stats[edge.slot_b], col_b);

                        auto max_v = std::max(v_a, v_b);
                        auto min_v = std::min(v_a, v_b);
                        if (max_v > 0) {
                            features[offset + 1] = static_cast<float>(static_cast<double>(min_v) / static_cast<double>(max_v));
                        }
                    }
                    break;
                }
            }
            ++p;
        }
    }

    return features;
}

auto JoinOrderOptimizer::EdgesFromClauses(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins) -> JoinEdgeList {
    JoinEdgeList list;
    for (const auto& join : joins) ExtractEquiJoinPairs(join.on_condition.get(), tables, list);
    SortConnections(list);
    return list;
}

auto JoinOrderOptimizer::FindBestOrder(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats, const std::vector<TableEdge>& edges) -> std::vector<int> {
    JoinEdgeList list = EdgesFromClauses(tables, joins);
    list.connections = edges;
    return FindBestOrder(stats, list);
}

auto JoinOrderOptimizer::EstimateCost(const std::vector<int>& order, const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats) -> double {
    return EstimateCost(order, stats, EdgesFromClauses(tables, joins));
}

auto JoinOrderOptimizer::EstimateStepRows(const std::vector<int>& order, const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats, const std::vector<JoinType>& step_types) -> std::vector<double> {
    return EstimateStepRows(order, stats, EdgesFromClauses(tables, joins), step_types);
}

auto JoinOrderOptimizer::BuildFeatureVector(const std::vector<TableRef>& tables, const std::vector<JoinClause>& joins, const std::vector<TableStats>& stats) -> std::vector<float> {
    return BuildFeatureVector(stats, EdgesFromClauses(tables, joins));
}

}  // namespace shilmandb
