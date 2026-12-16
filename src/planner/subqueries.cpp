#include "planner/subqueries.hpp"

#include "common/exception.hpp"
#include "planner/name_resolver.hpp"
#include "planner/nullability.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace shilmandb {

namespace {

using Kind = SubqueryExpr::Kind;
using Op = BinaryOp::Op;

std::unique_ptr<Expression> Ref(const std::string& name, uint32_t id) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = name;
    ref->column_id = id;
    return ref;
}

std::unique_ptr<Expression> Binary(Op op, std::unique_ptr<Expression> left, std::unique_ptr<Expression> right) {
    auto bin = std::make_unique<BinaryOp>();
    bin->op = op;
    bin->left = std::move(left);
    bin->right = std::move(right);
    return bin;
}

std::unique_ptr<Expression> Int(int32_t v) {
    auto lit = std::make_unique<Literal>();
    lit->value = Value(v);
    return lit;
}

std::unique_ptr<Expression> Null() { return std::make_unique<Literal>(); }

std::unique_ptr<Expression> Not(std::unique_ptr<Expression> operand) {
    auto un = std::make_unique<UnaryOp>();
    un->op = UnaryOp::Op::NOT;
    un->operand = std::move(operand);
    return un;
}

std::unique_ptr<Expression> IsNull(std::unique_ptr<Expression> operand) {
    auto test = std::make_unique<NullTest>();
    test->operand = std::move(operand);
    return test;
}

// The AND-separated terms of expr, in order.
void Split(std::unique_ptr<Expression> expr, std::vector<std::unique_ptr<Expression>>& out) {
    if (!expr) return;
    if (expr->type == ExprType::BINARY_OP && static_cast<BinaryOp&>(*expr).op == Op::AND) {
        auto& bin = static_cast<BinaryOp&>(*expr);
        Split(std::move(bin.left), out);
        Split(std::move(bin.right), out);
        return;
    }
    out.push_back(std::move(expr));
}

// The terms joined by AND; null for none.
std::unique_ptr<Expression> Combine(std::vector<std::unique_ptr<Expression>> terms) {
    std::unique_ptr<Expression> out;
    for (auto& term : terms) out = out ? Binary(Op::AND, std::move(out), std::move(term)) : std::move(term);
    return out;
}

// The ids of the columns expr reads at its own level.
std::vector<uint32_t> ColumnIds(const Expression* expr) {
    std::vector<uint32_t> out;
    if (expr == nullptr) return out;
    ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t depth) {
        if (depth == 0 && col.outer_level == 0 && col.column_id != 0) out.push_back(col.column_id);
    });
    return out;
}

bool HoldsId(const Schema& schema, uint32_t id) {
    const auto& columns = schema.GetColumns();
    return id != 0 && std::any_of(columns.begin(), columns.end(), [id](const Column& c) { return c.id == id; });
}

std::unique_ptr<PlanNode> Filtered(std::unique_ptr<PlanNode> input, std::vector<std::unique_ptr<Expression>> terms) {
    if (terms.empty()) return input;
    auto filter = std::make_unique<FilterPlanNode>(input->output_schema, Combine(std::move(terms)));
    filter->children.push_back(std::move(input));
    return filter;
}

// Puts every join expr reads above left, in the order they were made.
std::unique_ptr<PlanNode> AttachReads(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, const Expression* expr) {
    std::vector<size_t> reads;
    for (const uint32_t id : ColumnIds(expr)) {
        const auto found = subs.join_of.find(id);
        if (found != subs.join_of.end()) reads.push_back(found->second);
    }
    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    for (const size_t j : reads) left = AttachSubqueryJoin(std::move(left), subs, j);
    return left;
}

// Makes each subquery of a level a join, as RewriteSubqueries says.
class Rewriter {
public:
    Rewriter(ScanColumns& ids, int first_slot, uint32_t& next_id, const PlanSubqueryQuery& plan, LevelSubqueries& out)
        : ids_(ids), next_slot_(first_slot), next_id_(next_id), plan_(plan), out_(out) {}

    // A value anywhere: each subquery becomes the column its join gives.
    // An aggregate's argument works on the FROM's rows.
    void Value(std::unique_ptr<Expression>& expr, bool group_level) {
        if (!expr) return;
        switch (expr->type) {
            case ExprType::SUBQUERY: {
                auto& sub = static_cast<SubqueryExpr&>(*expr);
                Value(sub.lhs, group_level);
                expr = AsValue(sub, group_level);
                return;
            }
            case ExprType::AGGREGATE:
                Value(static_cast<Aggregate&>(*expr).arg, false);
                return;
            case ExprType::BINARY_OP: {
                auto& bin = static_cast<BinaryOp&>(*expr);
                Value(bin.left, group_level);
                Value(bin.right, group_level);
                return;
            }
            case ExprType::UNARY_OP:
                Value(static_cast<UnaryOp&>(*expr).operand, group_level);
                return;
            case ExprType::IS_NULL:
                Value(static_cast<NullTest&>(*expr).operand, group_level);
                return;
            case ExprType::CASE: {
                auto& ce = static_cast<CaseExpression&>(*expr);
                for (auto& [cond, result] : ce.when_clauses) {
                    Value(cond, group_level);
                    Value(result, group_level);
                }
                Value(ce.else_clause, group_level);
                return;
            }
            case ExprType::COLUMN_REF:
            case ExprType::LITERAL:
            case ExprType::STAR:
                return;
        }
    }

    // An AND list of WHERE, an inner ON or HAVING: its filters become SEMI or ANTI
    // joins, everything else values. With slots, a keyed one over a column is a slot.
    void Conjuncts(std::unique_ptr<Expression>& expr, bool group_level, bool slots) {
        if (!HoldsSubquery(expr.get())) return;
        std::vector<std::unique_ptr<Expression>> terms;
        Split(std::move(expr), terms);
        std::vector<std::unique_ptr<Expression>> kept;
        for (auto& term : terms) {
            if (!Filter(term, group_level, slots)) Value(term, group_level);
            if (term) kept.push_back(std::move(term));
        }
        expr = Combine(std::move(kept));
    }

private:
    // [NOT] EXISTS, IN, NOT IN, = ANY or <> ALL as a whole term: a SEMI or ANTI join.
    // Returns false for any other term.
    bool Filter(std::unique_ptr<Expression>& term, bool group_level, bool slots) {
        bool negated = false;
        Expression* inner = term.get();
        if (inner->type == ExprType::UNARY_OP && static_cast<UnaryOp*>(inner)->op == UnaryOp::Op::NOT) {
            negated = true;
            inner = static_cast<UnaryOp*>(inner)->operand.get();
        }
        if (inner == nullptr || inner->type != ExprType::SUBQUERY) return false;
        auto& sub = static_cast<SubqueryExpr&>(*inner);
        const bool exists = sub.kind == Kind::EXISTS;
        const bool in = sub.kind == Kind::IN || (sub.kind == Kind::ANY && sub.op == Op::EQ);
        const bool not_in = sub.kind == Kind::ALL && sub.op == Op::NEQ;
        if (!exists && !in && !not_in) return false;

        Value(sub.lhs, group_level);
        SubqueryJoin join;
        join.group_level = group_level;
        const bool keeps = exists ? !negated : in != negated;
        join.type = keeps ? JoinType::SEMI : JoinType::ANTI;
        Plan(sub, exists, join);
        const std::vector<uint32_t> reads = ColumnIds(sub.lhs.get());
        const auto* x = dynamic_cast<const ColumnRef*>(sub.lhs.get());
        const bool slot = slots && x != nullptr && x->outer_level == 0 && ids_.SlotOf(*x) >= 0;
        if (!exists) {
            join.on = KeyOf(std::move(sub.lhs), *join.plan);
            join.null_aware = !keeps;
        }

        // The subquery's term is gone; a slot needs nothing in its place, any other
        // join a marker that lands where its x is.
        if (slot) {
            join.slot = next_slot_++;
            Add(std::move(join), {});
            term = nullptr;
            return true;
        }
        const uint32_t marker = next_id_++;
        join.result = marker;
        out_.markers.insert(marker);
        Add(std::move(join), reads);
        term = Ref(exists ? "exists" : "in", marker);
        return true;
    }

    // A subquery as a value: a scalar, a mark, or the CASE an ordering ANY or ALL reads.
    std::unique_ptr<Expression> AsValue(SubqueryExpr& sub, bool group_level) {
        SubqueryJoin join;
        join.group_level = group_level;
        if (sub.kind == Kind::SCALAR) {
            Plan(sub, false, join);
            const Column value = join.plan->output_schema.GetColumn(0);
            join.type = JoinType::SINGLE;
            join.result = value.id;
            Add(std::move(join), {});
            return Ref(value.name, value.id);
        }
        if (sub.kind == Kind::EXISTS) {
            Plan(sub, true, join);
            join.type = JoinType::MARK;
            join.result = next_id_++;
            const uint32_t mark = join.result;
            Add(std::move(join), {});
            return Ref("exists", mark);
        }
        const bool in = sub.kind == Kind::IN || (sub.kind == Kind::ANY && sub.op == Op::EQ);
        const bool not_in = sub.kind == Kind::ALL && sub.op == Op::NEQ;
        if (!in && !not_in) return Quantified(sub, group_level);

        // x <> ALL (S) is NOT (x IN (S)).
        Plan(sub, false, join);
        const std::vector<uint32_t> reads = ColumnIds(sub.lhs.get());
        join.type = JoinType::MARK;
        join.null_aware = true;
        join.on = KeyOf(std::move(sub.lhs), *join.plan);
        join.result = next_id_++;
        const uint32_t mark = join.result;
        Add(std::move(join), reads);
        auto ref = Ref("in", mark);
        return not_in ? Not(std::move(ref)) : std::move(ref);
    }

    // x op ANY / ALL (S) for an ordering op, = ALL and <> ANY, with Postgres's NULL rules,
    // read from one row of S's min, max, count(*) and count(s):
    //   CASE WHEN cnt = 0 THEN <ANY: 0, ALL: 1> WHEN x IS NULL THEN NULL
    //        WHEN <decides> THEN <decided> WHEN cnt > cnt_s THEN NULL ELSE <the other> END
    std::unique_ptr<Expression> Quantified(SubqueryExpr& sub, bool group_level) {
        SubqueryJoin join;
        join.group_level = group_level;
        join.type = JoinType::SINGLE;
        Plan(sub, false, join);
        const Column s = join.plan->output_schema.GetColumn(0);

        std::vector<Column> columns;
        columns.emplace_back("min_" + s.name, s.type, true);
        columns.emplace_back("max_" + s.name, s.type, true);
        columns.emplace_back("count_star", TypeId::BIGINT, false);
        columns.emplace_back("count_" + s.name, TypeId::BIGINT, false);
        for (Column& c : columns) c.id = next_id_++;
        auto agg = std::make_unique<AggregatePlanNode>(Schema(columns));
        agg->aggregate_funcs = {Aggregate::Func::MIN, Aggregate::Func::MAX, Aggregate::Func::COUNT, Aggregate::Func::COUNT};
        agg->aggregate_exprs.push_back(Ref(s.name, s.id));
        agg->aggregate_exprs.push_back(Ref(s.name, s.id));
        agg->aggregate_exprs.push_back(nullptr);
        agg->aggregate_exprs.push_back(Ref(s.name, s.id));
        agg->children.push_back(std::move(join.plan));
        join.plan = std::move(agg);
        join.rows = 1.0;
        join.result = columns[0].id;
        const size_t index = Add(std::move(join), {});
        for (size_t c = 1; c < columns.size(); ++c) {
            out_.join_of[columns[c].id] = index;
            ids_.via[columns[c].id] = {};
        }

        const auto col = [&](size_t c) { return Ref(columns[c].name, columns[c].id); };
        const auto x = [&] { return sub.lhs->Clone(); };
        const bool any = sub.kind == Kind::ANY;
        std::unique_ptr<Expression> decides;
        switch (sub.op) {
            case Op::EQ:   // = ALL: false once some s differs
            case Op::NEQ:  // <> ANY: true once some s differs
                decides = Binary(Op::OR, Binary(Op::NEQ, col(0), x()), Binary(Op::NEQ, col(1), x()));
                break;
            case Op::GT: decides = any ? Binary(Op::GT, x(), col(0)) : Binary(Op::LTE, x(), col(1)); break;
            case Op::GTE: decides = any ? Binary(Op::GTE, x(), col(0)) : Binary(Op::LT, x(), col(1)); break;
            case Op::LT: decides = any ? Binary(Op::LT, x(), col(1)) : Binary(Op::GTE, x(), col(0)); break;
            case Op::LTE: decides = any ? Binary(Op::LTE, x(), col(1)) : Binary(Op::GT, x(), col(0)); break;
            default: throw DatabaseException(sqlstate::kInternalError, "an ANY or ALL subquery has no comparison");
        }

        auto out = std::make_unique<CaseExpression>();
        out->when_clauses.emplace_back(Binary(Op::EQ, col(2), Int(0)), Int(any ? 0 : 1));
        out->when_clauses.emplace_back(IsNull(x()), Null());
        out->when_clauses.emplace_back(std::move(decides), Int(any ? 1 : 0));
        out->when_clauses.emplace_back(Binary(Op::GT, col(2), col(3)), Null());
        out->else_clause = Int(any ? 0 : 1);
        return out;
    }

    // The subquery's plan; EXISTS reads at most one row.
    void Plan(const SubqueryExpr& sub, bool exists, SubqueryJoin& join) {
        SubqueryPlan planned = plan_(sub, exists);
        join.rows = planned.rows;
        join.plan = std::move(planned.root);
        if (!exists) return;
        auto limit = std::make_unique<LimitPlanNode>(join.plan->output_schema, 1);
        limit->children.push_back(std::move(join.plan));
        join.plan = std::move(limit);
        join.rows = std::min(join.rows, 1.0);
    }

    // x = s, s the subquery's first output.
    static std::unique_ptr<Expression> KeyOf(std::unique_ptr<Expression> x, const PlanNode& plan) {
        const Column& s = plan.output_schema.GetColumn(0);
        return Binary(Op::EQ, std::move(x), Ref(s.name, s.id));
    }

    // Keeps join; its result column lands where the columns in reads are.
    size_t Add(SubqueryJoin join, std::vector<uint32_t> reads) {
        const size_t index = out_.joins.size();
        if (join.result != 0) {
            out_.join_of[join.result] = index;
            ids_.via[join.result] = std::move(reads);
        }
        out_.joins.push_back(std::move(join));
        return index;
    }

    ScanColumns& ids_;
    int next_slot_;
    uint32_t& next_id_;
    const PlanSubqueryQuery& plan_;
    LevelSubqueries& out_;
};

}  // namespace

bool LevelSubqueries::Reads(const Expression* expr) const {
    if (expr == nullptr || join_of.empty()) return false;
    const std::vector<uint32_t> ids = ColumnIds(expr);
    return std::any_of(ids.begin(), ids.end(), [&](uint32_t id) { return join_of.find(id) != join_of.end(); });
}

bool IsCorrelated(const SubqueryExpr& subquery) {
    bool correlated = false;
    ForEachColumnRef(subquery, [&](const ColumnRef& col, uint32_t depth) { correlated = correlated || (depth > 0 && col.outer_level >= depth); });
    return correlated;
}

void ForEachSubquery(const Expression* expr, const std::function<void(const SubqueryExpr&)>& visit) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::SUBQUERY: {
            const auto& sub = static_cast<const SubqueryExpr&>(*expr);
            visit(sub);
            ForEachSubquery(sub.lhs.get(), visit);
            return;
        }
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(*expr);
            ForEachSubquery(bin.left.get(), visit);
            ForEachSubquery(bin.right.get(), visit);
            return;
        }
        case ExprType::UNARY_OP:
            ForEachSubquery(static_cast<const UnaryOp&>(*expr).operand.get(), visit);
            return;
        case ExprType::IS_NULL:
            ForEachSubquery(static_cast<const NullTest&>(*expr).operand.get(), visit);
            return;
        case ExprType::AGGREGATE:
            ForEachSubquery(static_cast<const Aggregate&>(*expr).arg.get(), visit);
            return;
        case ExprType::CASE: {
            const auto& ce = static_cast<const CaseExpression&>(*expr);
            for (const auto& [cond, result] : ce.when_clauses) {
                ForEachSubquery(cond.get(), visit);
                ForEachSubquery(result.get(), visit);
            }
            ForEachSubquery(ce.else_clause.get(), visit);
            return;
        }
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

void SimplifyExistsQuery(QueryStatement& query) {
    if (!query.order_by.empty() || query.limit || query.offset || query.body->kind != QueryBody::Kind::SELECT) return;
    SelectStatement& select = *query.body->select;
    const bool aggregates = select.having != nullptr || std::any_of(select.select_list.begin(), select.select_list.end(), [](const SelectItem& item) { return HasAggregate(item.expr.get()); }) ||
                            std::any_of(select.order_by.begin(), select.order_by.end(), [](const OrderByItem& item) { return HasAggregate(item.expr.get()); });
    if (aggregates || select.offset) return;
    if (select.limit) {
        const auto* lit = dynamic_cast<const Literal*>(select.limit.get());
        const bool positive = lit != nullptr && lit->IsWrittenInteger() && (lit->value.type_ == TypeId::INTEGER ? lit->value.integer_ > 0 : lit->value.bigint_ > 0);
        if (!positive) return;
    }
    select.select_list.clear();
    select.select_list.emplace_back();
    select.select_list.back().expr = Int(1);
    select.group_by.clear();
    select.distinct = false;
    select.distinct_on.clear();
    select.order_by.clear();
    select.limit.reset();
    select.fetch = false;
}

LevelSubqueries RewriteSubqueries(SelectStatement& stmt, ScanColumns& ids, bool grouped, int first_slot, uint32_t& next_id, const PlanSubqueryQuery& plan) {
    LevelSubqueries out;
    Rewriter rewriter(ids, first_slot, next_id, plan, out);
    // In the order Postgres plans them: the select list and its sort keys, the FROM's
    // conditions, then HAVING. A sort key naming an output computes nothing of its own.
    for (SelectItem& item : stmt.select_list) rewriter.Value(item.expr, grouped);
    for (OrderByItem& item : stmt.order_by) {
        if (!item.output) rewriter.Value(item.expr, grouped);
    }
    for (size_t i = 0; i < stmt.distinct_on.size(); ++i) {
        if (i >= stmt.distinct_on_output.size() || !stmt.distinct_on_output[i]) rewriter.Value(stmt.distinct_on[i], grouped);
    }
    for (JoinClause& join : stmt.joins) {
        if (join.join_type == JoinType::INNER || join.join_type == JoinType::CROSS) rewriter.Conjuncts(join.on_condition, false, false);
    }
    rewriter.Conjuncts(stmt.where_clause, false, true);
    rewriter.Conjuncts(stmt.having, true, false);
    return out;
}

std::unique_ptr<PlanNode> MakeSubqueryJoinNode(std::unique_ptr<PlanNode> left, std::unique_ptr<PlanNode> right, SubqueryJoin& join, double est_left, double est_right) {
    const Schema left_schema = left->output_schema;
    const Schema& right_schema = right->output_schema;
    // x = s is a key when x is a column the left side hands up.
    const auto* eq = join.on ? dynamic_cast<const BinaryOp*>(join.on.get()) : nullptr;
    const auto* x = eq != nullptr ? dynamic_cast<const ColumnRef*>(eq->left.get()) : nullptr;
    const bool keyed = eq != nullptr && eq->op == Op::EQ && x != nullptr && HoldsId(left_schema, x->column_id);
    const bool nulls = eq != nullptr && (MayBeNull(*eq->left, left_schema) || MayBeNull(*eq->right, right_schema));

    std::unique_ptr<PlanNode> node;
    const auto hash = [&](Schema schema) {
        auto h = std::make_unique<HashJoinPlanNode>(std::move(schema), std::move(join.on));
        h->join_type = join.type;
        h->null_aware = join.null_aware && nulls;
        h->est_left_rows = est_left;
        h->est_right_rows = est_right;
        return h;
    };
    const auto loop = [&](Schema schema, std::unique_ptr<Expression> predicate) {
        auto l = std::make_unique<NestedLoopJoinPlanNode>(std::move(schema), std::move(predicate));
        l->join_type = join.type;
        l->est_left_rows = est_left;
        l->est_right_rows = est_right;
        return l;
    };

    switch (join.type) {
        case JoinType::SEMI:
        case JoinType::ANTI: {
            if (keyed) {
                node = hash(left_schema);
                break;
            }
            // A NOT IN loop keeps a row only when x = s is false for every s.
            std::unique_ptr<Expression> predicate = std::move(join.on);
            if (predicate && join.type == JoinType::ANTI && join.null_aware) {
                auto x_null = IsNull(eq->left->Clone());
                auto s_null = IsNull(eq->right->Clone());
                predicate = Binary(Op::OR, Binary(Op::OR, std::move(predicate), std::move(x_null)), std::move(s_null));
            }
            node = loop(left_schema, std::move(predicate));
            break;
        }
        case JoinType::MARK: {
            std::vector<Column> columns = left_schema.GetColumns();
            columns.emplace_back("mark", TypeId::INTEGER, true);
            columns.back().id = join.result;
            if (keyed) {
                node = hash(Schema(std::move(columns)));
            } else {
                auto l = loop(Schema(std::move(columns)), std::move(join.on));
                l->null_aware = join.null_aware;
                node = std::move(l);
            }
            break;
        }
        case JoinType::SINGLE: {
            // LEFT semantics: no row of the subquery reads as NULLs.
            std::vector<Column> columns = left_schema.GetColumns();
            for (Column c : right_schema.GetColumns()) {
                c.nullable = true;
                columns.push_back(std::move(c));
            }
            node = loop(Schema(std::move(columns)), nullptr);
            break;
        }
        default:
            throw DatabaseException(sqlstate::kInternalError, std::string("a subquery can't be a ") + JoinTypeName(join.type) + " join");
    }
    node->children.push_back(std::move(left));
    node->children.push_back(std::move(right));
    return node;
}

std::unique_ptr<PlanNode> AttachSubqueryJoin(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, size_t j) {
    SubqueryJoin& join = subs.joins[j];
    if (join.attached) return left;
    join.attached = true;
    if (join.on) left = AttachReads(std::move(left), subs, join.on.get());
    return MakeSubqueryJoinNode(std::move(left), std::move(join.plan), join, -1.0, join.rows);
}

std::vector<Column> SkipRowLevelJoins(LevelSubqueries& subs) {
    std::vector<Column> out;
    for (SubqueryJoin& join : subs.joins) {
        if (join.attached || join.group_level) continue;
        join.attached = true;
        if (join.type == JoinType::SINGLE) {
            for (Column c : join.plan->output_schema.GetColumns()) {
                c.nullable = true;
                out.push_back(std::move(c));
            }
        } else if (join.type == JoinType::MARK) {
            out.emplace_back("mark", TypeId::INTEGER, true);
            out.back().id = join.result;
        }
        join.plan.reset();
    }
    return out;
}

std::unique_ptr<PlanNode> FilterWithSubqueries(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, std::vector<std::unique_ptr<Expression>> terms) {
    std::vector<std::unique_ptr<Expression>> plain;
    std::vector<std::unique_ptr<Expression>> reading;
    for (auto& term : terms) (subs.Reads(term.get()) ? reading : plain).push_back(std::move(term));
    left = Filtered(std::move(left), std::move(plain));

    std::vector<std::unique_ptr<Expression>> rest;
    for (auto& term : reading) {
        left = AttachReads(std::move(left), subs, term.get());
        const auto* ref = dynamic_cast<const ColumnRef*>(term.get());
        if (ref == nullptr || subs.markers.find(ref->column_id) == subs.markers.end()) rest.push_back(std::move(term));
    }
    return Filtered(std::move(left), std::move(rest));
}

}  // namespace shilmandb
