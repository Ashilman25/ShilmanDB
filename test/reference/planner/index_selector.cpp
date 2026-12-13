#include "reference/planner/index_selector.hpp"
#include "reference/planner/cost_model.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <limits>
#include <optional>

namespace shilmandb::reference {

namespace {

// Returns (column_ref, literal, effective_op) after literal-swap normalization.
// operator is mirrored: LT<->GT, LTE<->GTE, EQ<->EQ, NEQ<->NEQ.
struct NormalizedCompare {
    const ColumnRef* col{nullptr};
    const Literal* lit{nullptr};
    BinaryOp::Op op{};
};

BinaryOp::Op MirrorComparison(BinaryOp::Op op) {
    switch (op) {
        case BinaryOp::Op::LT:
            return BinaryOp::Op::GT;
        case BinaryOp::Op::GT:
            return BinaryOp::Op::LT;
        case BinaryOp::Op::LTE:
            return BinaryOp::Op::GTE;
        case BinaryOp::Op::GTE:
            return BinaryOp::Op::LTE;
        default:
            return op;
    }
}

NormalizedCompare NormalizeCompare(const BinaryOp* bin) {
    NormalizedCompare out;
    if (!bin) return out;

    const auto* lc = dynamic_cast<const ColumnRef*>(bin->left.get());
    const auto* rc = dynamic_cast<const ColumnRef*>(bin->right.get());
    const auto* ll = dynamic_cast<const Literal*>(bin->left.get());
    const auto* rl = dynamic_cast<const Literal*>(bin->right.get());

    if (lc && rl) {
        out.col = lc;
        out.lit = rl;
        out.op  = bin->op;
    } else if (rc && ll) {
        out.col = rc;
        out.lit = ll;
        out.op  = MirrorComparison(bin->op);
    }
    return out;
}

// One index some predicate uses: its bounds, and the predicates it fully answers.
struct IndexCandidate {
    IndexInfo* index{nullptr};
    std::optional<Value> low;
    std::optional<Value> high;
    std::vector<size_t> consumed;
    std::vector<const Expression*> matched;
};

// Every index of the table a predicate uses, in catalog order.
std::vector<IndexCandidate> MatchIndexes(const std::string& table_name, const Schema& schema, const std::vector<const Expression*>& predicates, Catalog* catalog) {
    std::vector<IndexCandidate> out;
    for (auto* idx_info : catalog->GetTableIndexes(table_name)) {
        const TypeId key_type = schema.GetColumn(idx_info->col_idx).type;
        IndexCandidate c;
        c.index = idx_info;
        for (size_t i = 0; i < predicates.size(); ++i) {
            const ConjunctMatch m = IndexSelector::MatchSingleConjunct(predicates[i], idx_info->column_name);
            if (!m.referenced_column) continue;
            c.matched.push_back(predicates[i]);

            // Convert bounds to the key's type once (a date string becomes a DATE).
            if (m.contributes_low) {
                const Value bound = m.low_value.WidenTo(key_type);
                if (!c.low.has_value() || bound > *c.low) c.low = bound;
            }
            if (m.contributes_high) {
                const Value bound = m.high_value.WidenTo(key_type);
                if (!c.high.has_value() || bound < *c.high) c.high = bound;
            }
            if (m.fully_consumed) c.consumed.push_back(i);
        }
        if (!c.matched.empty()) out.push_back(std::move(c));
    }
    return out;
}

TableInfo& TableOrThrow(Catalog* catalog, const std::string& table_name) {
    auto* table_info = catalog->GetTable(table_name);
    if (!table_info) {
        throw DatabaseException(sqlstate::kUndefinedTable, "IndexSelector: table not found: " + table_name);
    }
    return *table_info;
}

}  // namespace

ConjunctMatch IndexSelector::MatchSingleConjunct(const Expression* expr, const std::string& indexed_column) {
    ConjunctMatch m;
    const auto* bin = dynamic_cast<const BinaryOp*>(expr);
    if (!bin) return m;

    const NormalizedCompare n = NormalizeCompare(bin);
    if (!n.col) return m;
    if (n.col->column_name != indexed_column) return m;
    // A NULL literal is never a key: Value() is also the index's open end.
    if (n.lit->value.IsNull()) return m;

    switch (n.op) {
        case BinaryOp::Op::EQ:
            m.referenced_column = true;
            m.contributes_low = true;
            m.contributes_high = true;
            m.low_value = n.lit->value;
            m.high_value = n.lit->value;
            m.fully_consumed = true;
            return m;
        case BinaryOp::Op::GTE:
            m.referenced_column = true;
            m.contributes_low = true;
            m.low_value = n.lit->value;
            m.fully_consumed = true;
            return m;
        case BinaryOp::Op::LTE:
            m.referenced_column = true;
            m.contributes_high = true;
            m.high_value = n.lit->value;
            m.fully_consumed = true;
            return m;
        case BinaryOp::Op::GT:
            m.referenced_column = true;
            m.contributes_low  = true;
            m.low_value = n.lit->value;
            m.fully_consumed = false;  // strict > stays in residual
            return m;
        case BinaryOp::Op::LT:
            m.referenced_column = true;
            m.contributes_high = true;
            m.high_value = n.lit->value;
            m.fully_consumed = false;  // strict < stays in residual
            return m;
        default:
            // NEQ, AND, OR, arithmetic
            return m;
    }
}

std::unique_ptr<PlanNode> IndexSelector::SelectScanStrategy(const std::string& table_name, const Schema& table_schema, std::vector<std::unique_ptr<Expression>>& predicates,
                                                            std::vector<std::unique_ptr<Expression>>& residual_out, Catalog* catalog, const ScanCosts& costs) {
    const TableInfo& table = TableOrThrow(catalog, table_name);
    std::vector<const Expression*> preds;
    preds.reserve(predicates.size());
    for (const auto& p : predicates) preds.push_back(p.get());

    const double seq_cost = CostModel::SeqScanCost(table.stats, table_schema, costs);

    // The cheapest index; the first one wins a tie.
    std::optional<IndexCandidate> best;
    double best_cost = std::numeric_limits<double>::infinity();
    for (auto& candidate : MatchIndexes(table_name, table_schema, preds, catalog)) {
        const TypeId key_type = table_schema.GetColumn(candidate.index->col_idx).type;
        const double sel = CostModel::EstimateSelectivity(candidate.matched, table.stats, candidate.index->column_name);
        const double idx_cost = CostModel::IndexScanCost(table.stats.row_count, sel, key_type, costs);
        if (idx_cost < best_cost) {
            best_cost = idx_cost;
            best = std::move(candidate);
        }
    }

    if (best && best_cost < seq_cost) {
        auto scan = std::make_unique<IndexScanPlanNode>(table_schema, table_name, best->index->index_name);
        scan->low_key  = best->low;
        scan->high_key = best->high;

        const auto& consumed = best->consumed;
        for (size_t i = 0; i < predicates.size(); ++i) {
            const bool is_consumed = std::find(consumed.begin(), consumed.end(), i) != consumed.end();
            if (is_consumed) {
                predicates[i].reset();  // destroy
            } else {
                residual_out.push_back(std::move(predicates[i]));
            }
        }
        predicates.clear();
        return scan;
    }

    for (auto& p : predicates) residual_out.push_back(std::move(p));
    predicates.clear();
    return std::make_unique<SeqScanPlanNode>(table_schema, table_name);
}

}  // namespace shilmandb::reference
