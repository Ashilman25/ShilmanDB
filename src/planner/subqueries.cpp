#include "planner/subqueries.hpp"

#include "common/exception.hpp"
#include "planner/name_resolver.hpp"
#include "planner/nullability.hpp"
#include "planner/outer_joins.hpp"

#include <algorithm>
#include <cassert>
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

// CASE WHEN c IS NULL THEN 0 ELSE c END: a count no group matched reads 0.
std::unique_ptr<Expression> ZeroWhenNull(std::unique_ptr<Expression> count) {
    auto out = std::make_unique<CaseExpression>();
    out->when_clauses.emplace_back(IsNull(count->Clone()), Int(0));
    out->else_clause = std::move(count);
    return out;
}

// A domain join's keys: the first is its NULL-safe hash key, the others meet NULL with
// NULL and NaN with NaN, as that key does.
void NullSafeKeys(std::vector<std::unique_ptr<Expression>>& keys, const std::vector<TypeId>& types) {
    if (types.size() != keys.size()) throw DatabaseException(sqlstate::kInternalError, "a domain join's keys and their types differ in number");
    for (size_t i = 1; i < keys.size(); ++i) {
        auto& eq = static_cast<BinaryOp&>(*keys[i]);
        keys[i] = NullSafeEqual(std::move(eq.left), std::move(eq.right), types[i]);
    }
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

// The AND-separated terms of expr, in order, left in place.
void Terms(const Expression* expr, std::vector<const Expression*>& out) {
    if (expr == nullptr) return;
    if (expr->type == ExprType::BINARY_OP && static_cast<const BinaryOp*>(expr)->op == Op::AND) {
        const auto* bin = static_cast<const BinaryOp*>(expr);
        Terms(bin->left.get(), out);
        Terms(bin->right.get(), out);
        return;
    }
    out.push_back(expr);
}

// True when expr holds an OR or a CASE anywhere.
bool HoldsOrOrCase(const Expression* expr) {
    if (expr == nullptr) return false;
    switch (expr->type) {
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return bin->op == Op::OR || HoldsOrOrCase(bin->left.get()) || HoldsOrOrCase(bin->right.get());
        }
        case ExprType::UNARY_OP:
            return HoldsOrOrCase(static_cast<const UnaryOp*>(expr)->operand.get());
        case ExprType::IS_NULL:
            return HoldsOrOrCase(static_cast<const NullTest*>(expr)->operand.get());
        case ExprType::AGGREGATE:
            return HoldsOrOrCase(static_cast<const Aggregate*>(expr)->arg.get());
        case ExprType::CASE:
            return true;
        case ExprType::SUBQUERY:
            return HoldsOrOrCase(static_cast<const SubqueryExpr*>(expr)->lhs.get());
        case ExprType::WINDOW:
            return AnyWindowPart(static_cast<const WindowCall&>(*expr), HoldsOrOrCase);
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return false;
    }
    return false;
}

// Points each column whose id `to` maps at the mapped id.
void Repoint(Expression* expr, const std::unordered_map<uint32_t, uint32_t>& to) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            auto* col = static_cast<ColumnRef*>(expr);
            const auto found = to.find(col->column_id);
            if (found != to.end()) col->column_id = found->second;
            return;
        }
        case ExprType::BINARY_OP: {
            auto* bin = static_cast<BinaryOp*>(expr);
            Repoint(bin->left.get(), to);
            Repoint(bin->right.get(), to);
            return;
        }
        case ExprType::UNARY_OP:
            Repoint(static_cast<UnaryOp*>(expr)->operand.get(), to);
            return;
        case ExprType::IS_NULL:
            Repoint(static_cast<NullTest*>(expr)->operand.get(), to);
            return;
        case ExprType::AGGREGATE:
            Repoint(static_cast<Aggregate*>(expr)->arg.get(), to);
            return;
        case ExprType::CASE: {
            auto* ce = static_cast<CaseExpression*>(expr);
            for (auto& [cond, result] : ce->when_clauses) {
                Repoint(cond.get(), to);
                Repoint(result.get(), to);
            }
            Repoint(ce->else_clause.get(), to);
            return;
        }
        case ExprType::SUBQUERY:
            Repoint(static_cast<SubqueryExpr*>(expr)->lhs.get(), to);
            return;
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { Repoint(part.get(), to); });
            return;
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

// Puts each placeholder column of expr back as the output it stands for: a count reads 0 for NULL.
void FillPlaceholders(std::unique_ptr<Expression>& expr, const std::unordered_map<uint32_t, std::pair<Column, bool>>& outputs) {
    if (!expr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF: {
            const auto found = outputs.find(static_cast<const ColumnRef&>(*expr).column_id);
            if (found == outputs.end()) return;
            const Column& out = found->second.first;
            expr = found->second.second ? ZeroWhenNull(Ref(out.name, out.id)) : Ref(out.name, out.id);
            return;
        }
        case ExprType::BINARY_OP: {
            auto& bin = static_cast<BinaryOp&>(*expr);
            FillPlaceholders(bin.left, outputs);
            FillPlaceholders(bin.right, outputs);
            return;
        }
        case ExprType::UNARY_OP:
            FillPlaceholders(static_cast<UnaryOp&>(*expr).operand, outputs);
            return;
        case ExprType::IS_NULL:
            FillPlaceholders(static_cast<NullTest&>(*expr).operand, outputs);
            return;
        case ExprType::CASE: {
            auto& ce = static_cast<CaseExpression&>(*expr);
            for (auto& [cond, result] : ce.when_clauses) {
                FillPlaceholders(cond, outputs);
                FillPlaceholders(result, outputs);
            }
            FillPlaceholders(ce.else_clause, outputs);
            return;
        }
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { FillPlaceholders(part, outputs); });
            return;
        case ExprType::AGGREGATE:
        case ExprType::SUBQUERY:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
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
std::unique_ptr<PlanNode> AttachReads(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, const Expression* expr, double est_left) {
    std::vector<size_t> reads;
    for (const uint32_t id : ColumnIds(expr)) {
        const auto found = subs.join_of.find(id);
        if (found != subs.join_of.end()) reads.push_back(found->second);
    }

    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    for (const size_t j : reads) left = AttachSubqueryJoin(std::move(left), subs, j, est_left);
    return left;
}

// The outer column a domain key reads: `outer = value`, or that inside its NULL-safe OR.
uint32_t DomainKeyColumn(const Expression& term) {
    const Expression* eq = &term;
    const auto* bin = dynamic_cast<const BinaryOp*>(eq);
    if (bin != nullptr && bin->op == Op::OR) bin = dynamic_cast<const BinaryOp*>(bin->left.get());
    const auto* col = bin != nullptr && bin->op == Op::EQ ? dynamic_cast<const ColumnRef*>(bin->left.get()) : nullptr;
    if (col == nullptr) throw DatabaseException(sqlstate::kInternalError, "a domain join's key isn't a column");
    return col->column_id;
}

// Every reader of buffer `id` under node.
void BufferReaders(PlanNode& node, uint32_t id, std::vector<CteScanPlanNode*>& out) {
    if (node.type == PlanNodeType::CTE_SCAN && static_cast<CteScanPlanNode&>(node).buffer_id == id) out.push_back(static_cast<CteScanPlanNode*>(&node));
    for (auto& child : node.children) BufferReaders(*child, id, out);
}

// left is F: whatever rows the term's placement put the join over, a slot's scan, a join
// step or the level's last filter. That is right only because a term reading a slot an
// outer join pads is placed above that join, so F holds the padded rows too.
// left's rows go into the domain buffer once. The subquery's plan read the buffer for
// the distinct outer values before its rows were known: each such reader now takes
// every column of left, its own outer-value columns where the keys' outer columns sit.
// Another reader hands the rows back, and joins the subquery's answer on those columns.
std::unique_ptr<PlanNode> AttachDomainJoin(std::unique_ptr<PlanNode> left, SubqueryJoin& join, double est_left) {
    const Schema rows = left->output_schema;
    std::vector<std::unique_ptr<Expression>> terms;
    Split(std::move(join.on), terms);
    std::vector<uint32_t> at;  // where each key's outer column sits in rows

    for (size_t k = 0; k < join.domain_keys; ++k) {
        const uint32_t id = DomainKeyColumn(*terms.at(k));
        uint32_t c = 0;
        while (c < rows.GetColumnCount() && rows.GetColumn(c).id != id) ++c;
        if (c == rows.GetColumnCount()) throw DatabaseException(sqlstate::kInternalError, "a domain join's outer column isn't in the rows it reads");
        if (std::find(at.begin(), at.end(), c) != at.end()) throw DatabaseException(sqlstate::kInternalError, "a domain join reads one column for two keys");
        at.push_back(c);
    }

    join.on = Combine(std::move(terms));

    std::vector<CteScanPlanNode*> readers;
    BufferReaders(*join.plan, join.domain, readers);
    for (CteScanPlanNode* reader : readers) {
        std::vector<Column> columns = rows.GetColumns();
        for (size_t k = 0; k < at.size(); ++k) {
            columns[at[k]] = reader->output_schema.GetColumn(static_cast<uint32_t>(k));
            columns[at[k]].nullable = true;
        }
        reader->output_schema = Schema(std::move(columns));
    }

#ifndef NDEBUG
    // The outer rows keep F's ids, so none may also be one of the subquery's outputs.
    for (const Column& c : join.plan->output_schema.GetColumns()) assert(!HoldsId(rows, c.id) && "a domain join's outer rows share an id with the subquery's outputs");
#endif
    auto outer = std::make_unique<CteScanPlanNode>(rows, kDomainName);
    outer->buffer_id = join.domain;
    auto back = MakeSubqueryJoinNode(std::move(outer), std::move(join.plan), join, est_left, join.rows);
    auto buffer = std::make_unique<MaterializePlanNode>(back->output_schema, kDomainName);
    buffer->buffer_id = join.domain;
    buffer->children.push_back(std::move(left));
    buffer->children.push_back(std::move(back));
    return buffer;
}

// Makes each subquery of a level a join, as RewriteSubqueries says.
class Rewriter {
public:
    Rewriter(ScanColumns& ids, int first_slot, uint32_t& next_id, const PlanSubqueryQuery& plan, LevelSubqueries& out) : ids_(ids), next_slot_(first_slot), next_id_(next_id), plan_(plan), out_(out) {}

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
            case ExprType::WINDOW:
                // A window works on the rows its level's outputs do, groups when there are any.
                ForEachWindowPart(static_cast<WindowCall&>(*expr), [&](auto& part) { Value(part, group_level); });
                return;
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
            const size_t first = out_.joins.size();
            if (!Filter(term, group_level, slots)) {
                Value(term, group_level);
                if (slots) JoinInnerWhereStrict(*term, first);
            }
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
        // One group per outer row through the domain: its answer is a value, filtered as one.
        const Correlation correlation = CorrelationOf(sub);
        if (correlation.domain && correlation.shape == CorrelatedShape::AGGREGATED) return false;

        Value(sub.lhs, group_level);
        SubqueryJoin join;
        join.group_level = group_level;
        const bool keeps = exists ? !negated : in != negated;
        join.type = keeps ? JoinType::SEMI : JoinType::ANTI;
        PulledTerms pulled;
        if (PlanCorrelated(sub, exists, join, pulled)) return CorrelatedFilter(term, sub, std::move(join), std::move(pulled), slots);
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
        const Correlation correlation = CorrelationOf(sub);
        if (correlation.domain && correlation.shape == CorrelatedShape::AGGREGATED) return OneGroupValue(sub, group_level);
        SubqueryJoin join;
        join.group_level = group_level;
        const bool quantified = (sub.kind == Kind::ANY && sub.op != Op::EQ) || (sub.kind == Kind::ALL && sub.op != Op::NEQ);
        if (!quantified) {
            PulledTerms pulled;
            if (PlanCorrelated(sub, sub.kind == Kind::EXISTS, join, pulled)) return CorrelatedValue(sub, std::move(join), std::move(pulled));
        }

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
        PulledTerms pulled;
        const bool correlated = PlanCorrelated(sub, false, join, pulled);
        if (!correlated) Plan(sub, false, join);
        const Column s = join.plan->output_schema.GetColumn(0);

        // Correlated, the aggregate is grouped by the keys' inner columns, which come first.
        std::vector<Column> columns;
        std::vector<std::unique_ptr<Expression>> keys;
        std::vector<std::unique_ptr<Expression>> on;
        for (auto& key : pulled.keys) {
            auto& eq = static_cast<BinaryOp&>(*key);
            const auto& inner = static_cast<const ColumnRef&>(*eq.right);
            const Column& source = OutputColumn(*join.plan, inner.column_id);
            columns.push_back(source);
            columns.back().id = next_id_++;
            keys.push_back(Ref(source.name, source.id));
            eq.right = Ref(columns.back().name, columns.back().id);
            on.push_back(std::move(key));
        }

        if (pulled.domain) NullSafeKeys(on, pulled.key_types);
        const size_t key_count = columns.size();
        columns.emplace_back("min_" + s.name, s.type, true);
        columns.emplace_back("max_" + s.name, s.type, true);
        columns.emplace_back("count_star", TypeId::BIGINT, false);
        columns.emplace_back("count_" + s.name, TypeId::BIGINT, false);

        for (size_t c = key_count; c < columns.size(); ++c) columns[c].id = next_id_++;
        auto agg = std::make_unique<AggregatePlanNode>(Schema(columns));
        agg->group_by_exprs = std::move(keys);
        agg->aggregate_funcs = {Aggregate::Func::MIN, Aggregate::Func::MAX, Aggregate::Func::COUNT, Aggregate::Func::COUNT};
        agg->aggregate_exprs.push_back(Ref(s.name, s.id));
        agg->aggregate_exprs.push_back(Ref(s.name, s.id));
        agg->aggregate_exprs.push_back(nullptr);
        agg->aggregate_exprs.push_back(Ref(s.name, s.id));
        agg->children.push_back(std::move(join.plan));

        join.plan = std::move(agg);
        if (!correlated) join.rows = 1.0;
        join.on = Combine(std::move(on));
        const std::vector<uint32_t> reads = OuterReads(join);
        join.result = columns[key_count].id;

        const size_t index = Add(std::move(join), reads);
        for (size_t c = key_count + 1; c < columns.size(); ++c) {
            out_.join_of[columns[c].id] = index;
            ids_.via[columns[c].id] = reads;
        }

        // A key no group matched reads min and max NULL and both counts 0.
        const auto col = [&](size_t c) {
            auto ref = Ref(columns[key_count + c].name, columns[key_count + c].id);
            return correlated && c >= 2 ? ZeroWhenNull(std::move(ref)) : std::move(ref);
        };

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

    // A correlated subquery's plan, its pulled terms over its outputs; false when uncorrelated.
    bool PlanCorrelated(const SubqueryExpr& sub, bool exists, SubqueryJoin& join, PulledTerms& pulled) {
        const Correlation correlation = CorrelationOf(sub);
        if (!correlation.correlated) return false;
        if (!correlation.refusal.empty()) throw DatabaseException(sqlstate::kFeatureNotSupported, correlation.refusal);

        pulled.shape = correlation.shape;
        pulled.domain = correlation.domain;
        pulled.exists = exists;

        SubqueryPlan planned = plan_(sub, exists, &pulled);
        join.rows = planned.rows;
        join.plan = std::move(planned.root);
        FinishPull(pulled, join.plan->output_schema);

        if (pulled.domain) {
            join.domain = pulled.buffer_id;
            join.domain_keys = pulled.keys.size();
        }
        return true;
    }

    // The keys a join takes from its pulled terms; a domain join's made NULL-safe.
    static std::vector<std::unique_ptr<Expression>> TakeKeys(PulledTerms& pulled) {
        std::vector<std::unique_ptr<Expression>> keys = std::move(pulled.keys);
        if (pulled.domain) NullSafeKeys(keys, pulled.key_types);
        return keys;
    }

    // A subquery whose level is one group per outer row, through the domain: its row,
    // when HAVING keeps it, is the aggregates of a table grouped by the outer values,
    // joined on them, counts reading 0 where no group matched. Each kind reads that row:
    //   scalar: CASE WHEN having THEN value END; EXISTS: having; x op ANY / ALL / IN:
    //   CASE WHEN having THEN x op value ELSE <ANY: 0, ALL: 1> END.
    std::unique_ptr<Expression> OneGroupValue(SubqueryExpr& sub, bool group_level) {
        SubqueryJoin join;
        join.group_level = group_level;
        join.type = JoinType::SINGLE;
        join.derived = true;

        PulledTerms pulled;
        PlanCorrelated(sub, sub.kind == Kind::EXISTS, join, pulled);
        join.on = Combine(TakeKeys(pulled));
        const std::vector<uint32_t> reads = OuterReads(join);
        const Schema& outputs = join.plan->output_schema;
        const size_t first = pulled.inner_ids.size();
        
        if (first == outputs.GetColumnCount()) {
            // No aggregate: the value reads nothing of the join.
            join.result = next_id_++;
            Add(std::move(join), reads);
        } else {
            join.result = outputs.GetColumn(static_cast<uint32_t>(first)).id;
            const size_t index = Add(std::move(join), reads);
            for (size_t c = first + 1; c < outputs.GetColumnCount(); ++c) {
                const uint32_t id = out_.joins[index].plan->output_schema.GetColumn(static_cast<uint32_t>(c)).id;
                out_.join_of[id] = index;
                ids_.via[id] = reads;
            }
        }

        std::unique_ptr<Expression> value = std::move(pulled.value);
        std::unique_ptr<Expression> having = std::move(pulled.having);
        const auto guarded = [&](std::unique_ptr<Expression> then, std::unique_ptr<Expression> otherwise) {
            if (!having) return then;
            auto out = std::make_unique<CaseExpression>();
            out->when_clauses.emplace_back(std::move(having), std::move(then));
            out->else_clause = std::move(otherwise);
            return std::unique_ptr<Expression>(std::move(out));
        };

        switch (sub.kind) {
            case Kind::SCALAR:
                return guarded(std::move(value), nullptr);
            case Kind::EXISTS:
                return guarded(Int(1), Int(0));
            case Kind::IN:
                return guarded(Binary(Op::EQ, std::move(sub.lhs), std::move(value)), Int(0));
            case Kind::ANY:
                return guarded(Binary(sub.op, std::move(sub.lhs), std::move(value)), Int(0));
            case Kind::ALL:
                return guarded(Binary(sub.op, std::move(sub.lhs), std::move(value)), Int(1));
        }
        throw DatabaseException(sqlstate::kInternalError, "a subquery has no kind");
    }

    // [NOT] EXISTS, [NOT] IN as a whole term, correlated: a SEMI or ANTI join on the
    // keys, its other pulled terms (and x = s) after them.
    bool CorrelatedFilter(std::unique_ptr<Expression>& term, SubqueryExpr& sub, SubqueryJoin join, PulledTerms pulled, bool slots) {
        const bool exists = sub.kind == Kind::EXISTS;
        // Every key's outer column, and x, a FROM slot's column: a slot of the search.
        // A domain join sits outside the search.
        bool slot = slots && !pulled.domain;
        for (const auto& key : pulled.keys) {
            const auto& outer = static_cast<const ColumnRef&>(*static_cast<const BinaryOp&>(*key).left);
            slot = slot && ids_.SlotOf(outer) >= 0;
        }
        std::vector<std::unique_ptr<Expression>> on = TakeKeys(pulled);
        if (!exists) {
            const auto* x = dynamic_cast<const ColumnRef*>(sub.lhs.get());
            slot = slot && x != nullptr && x->outer_level == 0 && ids_.SlotOf(*x) >= 0;
            auto key = KeyOf(std::move(sub.lhs), *join.plan);
            if (join.type == JoinType::SEMI) {
                on.push_back(std::move(key));
            } else {
                // NOT IN keeps a row only when x = s is false for every s of its group.
                auto& eq = static_cast<BinaryOp&>(*key);
                auto x_null = IsNull(eq.left->Clone());
                auto s_null = IsNull(eq.right->Clone());
                pulled.residual.push_back(Binary(Op::OR, Binary(Op::OR, std::move(key), std::move(x_null)), std::move(s_null)));
            }
        }

        for (auto& rest : pulled.residual) on.push_back(std::move(rest));
        join.on = Combine(std::move(on));
        const std::vector<uint32_t> reads = OuterReads(join);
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

    // A correlated subquery as a value: a SINGLE join on the keys for a scalar (over a
    // table grouped by the keys when it aggregates), a MARK for EXISTS and IN.
    std::unique_ptr<Expression> CorrelatedValue(SubqueryExpr& sub, SubqueryJoin join, PulledTerms pulled) {
        std::vector<std::unique_ptr<Expression>> on = TakeKeys(pulled);
        if (sub.kind == Kind::SCALAR) {
            join.type = JoinType::SINGLE;
            if (pulled.shape == CorrelatedShape::AGGREGATED) {
                // CASE WHEN having THEN value END, over the aggregates after the keys.
                join.derived = true;
                join.on = Combine(std::move(on));
                const std::vector<uint32_t> reads = OuterReads(join);
                const Schema& outputs = join.plan->output_schema;
                const size_t first = pulled.inner_ids.size();
                std::unique_ptr<Expression> value = std::move(pulled.value);

                if (pulled.having) {
                    auto guarded = std::make_unique<CaseExpression>();
                    guarded->when_clauses.emplace_back(std::move(pulled.having), std::move(value));
                    value = std::move(guarded);
                }

                if (first == outputs.GetColumnCount()) {
                    // HAVING with no aggregate: the value reads nothing of the join.
                    join.result = next_id_++;
                    Add(std::move(join), reads);
                    return value;
                }

                join.result = outputs.GetColumn(static_cast<uint32_t>(first)).id;
                const size_t index = Add(std::move(join), reads);
                for (size_t c = first + 1; c < outputs.GetColumnCount(); ++c) {
                    const uint32_t id = out_.joins[index].plan->output_schema.GetColumn(static_cast<uint32_t>(c)).id;
                    out_.join_of[id] = index;
                    ids_.via[id] = reads;
                }
                return value;
            }

            for (auto& rest : pulled.residual) on.push_back(std::move(rest));
            join.on = Combine(std::move(on));
            const Column value = join.plan->output_schema.GetColumn(0);
            join.result = value.id;
            const std::vector<uint32_t> reads = OuterReads(join);
            Add(std::move(join), reads);
            return Ref(value.name, value.id);
        }

        join.type = JoinType::MARK;
        join.result = next_id_++;
        const uint32_t mark = join.result;
        if (sub.kind == Kind::EXISTS) {
            for (auto& rest : pulled.residual) on.push_back(std::move(rest));
            join.on = Combine(std::move(on));
            const std::vector<uint32_t> reads = OuterReads(join);
            Add(std::move(join), reads);
            return Ref("exists", mark);
        }

        // x IN (S) over a key's group: TRUE on a match; NULL when a pair of the group
        // has x or s NULL; else FALSE. x <> ALL (S) is NOT (x IN (S)).
        const bool not_in = sub.kind == Kind::ALL;
        // A domain join's first key is its hash key: every pair already meets it.
        std::vector<std::unique_ptr<Expression>> maybe;
        for (size_t i = pulled.domain ? 1 : 0; i < on.size(); ++i) maybe.push_back(on[i]->Clone());
        for (const auto& rest : pulled.residual) maybe.push_back(rest->Clone());

        auto key = KeyOf(std::move(sub.lhs), *join.plan);
        const auto& eq = static_cast<const BinaryOp&>(*key);
        maybe.push_back(Binary(Op::OR, IsNull(eq.left->Clone()), IsNull(eq.right->Clone())));
        on.push_back(std::move(key));

        for (auto& rest : pulled.residual) on.push_back(std::move(rest));
        join.on = Combine(std::move(on));
        join.mark_null_on = Combine(std::move(maybe));

        const std::vector<uint32_t> reads = OuterReads(join);
        Add(std::move(join), reads);
        auto ref = Ref("in", mark);
        return not_in ? Not(std::move(ref)) : std::move(ref);
    }

    // A WHERE term strict on a correlated aggregate's table drops every row its keys
    // didn't match, so that join is inner, as an outer join under such a term is.
    void JoinInnerWhereStrict(const Expression& term, size_t first) {
        for (size_t j = first; j < out_.joins.size(); ++j) {
            SubqueryJoin& join = out_.joins[j];
            if (!join.derived) continue;
            const Schema& outputs = join.plan->output_schema;
            const InSide in_side = [&](const ColumnRef& col) { return HoldsId(outputs, col.column_id); };
            if (IsStrictFor(term, in_side)) join.type = JoinType::INNER;
        }
    }

    // The level's columns join's conditions read: where its result is placed.
    static std::vector<uint32_t> OuterReads(const SubqueryJoin& join) {
        std::vector<uint32_t> out;
        for (const uint32_t id : ColumnIds(join.on.get())) {
            if (!HoldsId(join.plan->output_schema, id) && std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
        }
        return out;
    }

    // The plan's output column with this id.
    static const Column& OutputColumn(const PlanNode& plan, uint32_t id) {
        for (const Column& c : plan.output_schema.GetColumns()) {
            if (c.id == id) return c;
        }
        throw DatabaseException(sqlstate::kInternalError, "a correlated subquery's key isn't among its outputs");
    }

    // The subquery's plan; EXISTS reads at most one row.
    void Plan(const SubqueryExpr& sub, bool exists, SubqueryJoin& join) {
        SubqueryPlan planned = plan_(sub, exists, nullptr);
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

    // True when join's condition holds a window call, or reads the column of a join whose does.
    bool ReadsWindow(const SubqueryJoin& join) const {
        for (const Expression* on : {join.on.get(), join.mark_null_on.get()}) {
            if (HoldsWindow(on)) return true;
            for (const uint32_t id : ColumnIds(on)) {
                const auto found = out_.join_of.find(id);
                if (found != out_.join_of.end() && out_.joins[found->second].reads_window) return true;
            }
        }
        return false;
    }

    // Keeps join; its result column lands where the columns in reads are.
    size_t Add(SubqueryJoin join, std::vector<uint32_t> reads) {
        const size_t index = out_.joins.size();
        join.reads_window = ReadsWindow(join);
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

bool ReadsOuter(const Expression& expr) {
    bool outer = false;
    ForEachColumnRef(expr, [&](const ColumnRef& col, uint32_t depth) { outer = outer || col.outer_level > depth; });
    return outer;
}

bool PullsFromOn(const SelectStatement& select, size_t j) {
    const auto& joins = select.joins;
    if (joins[j].join_type != JoinType::INNER && joins[j].join_type != JoinType::CROSS) return false;
    return std::none_of(joins.begin() + static_cast<std::ptrdiff_t>(j) + 1, joins.end(), [](const JoinClause& later) { return later.join_type == JoinType::RIGHT || later.join_type == JoinType::FULL; });
}

bool IsCorrelationKey(const Expression& term) {
    if (term.type != ExprType::BINARY_OP) return false;
    const auto& bin = static_cast<const BinaryOp&>(term);
    const auto* a = dynamic_cast<const ColumnRef*>(bin.left.get());
    const auto* b = dynamic_cast<const ColumnRef*>(bin.right.get());
    return bin.op == Op::EQ && a != nullptr && b != nullptr && (a->outer_level == 0) != (b->outer_level == 0) && a->outer_level <= 1 && b->outer_level <= 1;
}

std::unique_ptr<Expression> NullSafeEqual(std::unique_ptr<Expression> left, std::unique_ptr<Expression> right, TypeId type) {
    auto same = Binary(Op::AND, IsNull(left->Clone()), IsNull(right->Clone()));
    // Only a double holds NaN, and x <> x is true for NaN alone.
    if (type == TypeId::DECIMAL) {
        auto nan = Binary(Op::AND, Binary(Op::NEQ, left->Clone(), left->Clone()), Binary(Op::NEQ, right->Clone(), right->Clone()));
        same = Binary(Op::OR, std::move(same), std::move(nan));
    }
    // The equality stays the OR's left, where a domain key's column is looked for.
    return Binary(Op::OR, Binary(Op::EQ, std::move(left), std::move(right)), std::move(same));
}

void BringOut(Expression& term) {
    switch (term.type) {
        case ExprType::COLUMN_REF:
            static_cast<ColumnRef&>(term).outer_level = 0;
            return;
        case ExprType::BINARY_OP: {
            auto& bin = static_cast<BinaryOp&>(term);
            BringOut(*bin.left);
            BringOut(*bin.right);
            return;
        }
        case ExprType::UNARY_OP:
            BringOut(*static_cast<UnaryOp&>(term).operand);
            return;
        case ExprType::IS_NULL:
            BringOut(*static_cast<NullTest&>(term).operand);
            return;
        case ExprType::AGGREGATE: {
            auto& agg = static_cast<Aggregate&>(term);
            if (agg.arg) BringOut(*agg.arg);
            return;
        }
        case ExprType::CASE:
        case ExprType::SUBQUERY:
            throw DatabaseException(sqlstate::kInternalError, "a pulled correlated term holds a CASE or a subquery");
        case ExprType::WINDOW:
            // Terms come from WHERE and ON, where no window may stand.
            throw DatabaseException(sqlstate::kInternalError, "a pulled correlated term holds a window call");
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

void FinishPull(PulledTerms& pulled, const Schema& outputs) {
    std::unordered_map<uint32_t, uint32_t> to;
    for (size_t i = 0; i < pulled.inner_ids.size(); ++i) to[pulled.inner_ids[i]] = outputs.GetColumn(static_cast<uint32_t>(pulled.first_output + i)).id;
    for (auto& key : pulled.keys) Repoint(key.get(), to);
    for (auto& rest : pulled.residual) Repoint(rest.get(), to);

    // The aggregates come right after the keys' columns.
    std::unordered_map<uint32_t, std::pair<Column, bool>> placeholders;
    const size_t first = pulled.first_output + pulled.inner_ids.size();
    for (size_t i = 0; i < pulled.placeholders.size(); ++i) placeholders.emplace(pulled.placeholders[i], std::make_pair(outputs.GetColumn(static_cast<uint32_t>(first + i)), static_cast<bool>(pulled.counts[i])));
    FillPlaceholders(pulled.value, placeholders);
    FillPlaceholders(pulled.having, placeholders);
}

Correlation CorrelationOf(const SubqueryExpr& subquery) {
    Correlation out;
    if (!IsCorrelated(subquery)) return out;
    // EXISTS reads its query as planned: no select list, no positive LIMIT.
    SubqueryExpr simplified;
    const QueryStatement* query = subquery.query.get();
    if (subquery.kind == Kind::EXISTS) {
        simplified.query = query->Clone();
        SimplifyExistsQuery(*simplified.query);
        if (!IsCorrelated(simplified)) return out;
        query = simplified.query.get();
    }
    out.correlated = true;

    const auto refuse = [&](const std::string& what) {
        out.refusal = "a correlated subquery with " + what + " isn't supported yet";
        return out;
    };

    const auto waits = [&] {
        out.refusal = "a subquery in an expression isn't supported yet";
        out.refusal_order = 1;
        return out;
    };

    const auto domain = [&] {
        out.domain = true;
        return out;
    };

    const auto paging = [&](const Expression* limit, bool fetch, const Expression* offset) -> const char* {
        if (limit != nullptr && !fetch) return "LIMIT";
        if (offset != nullptr) return "OFFSET";
        if (limit != nullptr) return "FETCH";
        return nullptr;
    };

    if (const char* what = paging(query->limit.get(), query->fetch, query->offset.get())) return refuse(what);
    const QueryBody& body = *query->body;
    if (body.kind == QueryBody::Kind::SELECT) {
        const SelectStatement& select = *body.select;
        if (const char* what = paging(select.limit.get(), select.fetch, select.offset.get())) return refuse(what);
        if (!select.distinct_on.empty()) return refuse("DISTINCT ON");
    }

    if (body.kind == QueryBody::Kind::SET_OP) return refuse(SetOpName(body.set_op.kind));
    // A VALUES list has no FROM for the domain to join.
    if (body.kind != QueryBody::Kind::SELECT || !query->order_by.empty()) return waits();
    const SelectStatement& select = *body.select;

    out.shape = !select.group_by.empty() ? CorrelatedShape::GROUPED : IsGrouped(select) ? CorrelatedShape::AGGREGATED : CorrelatedShape::PLAIN;
    // One group's value and HAVING are worked out in the asking level, which can't plan a subquery inside them.
    if (out.shape == CorrelatedShape::AGGREGATED) {
        bool nested = HoldsSubquery(select.having.get());
        for (const SelectItem& item : select.select_list) nested = nested || HoldsSubquery(item.expr.get());
        if (nested) return waits();
    }
    // A window among one group's outputs would see every outer row's group. One in its ORDER BY
    // sorts a single row, and EXISTS reads no output, so those change nothing.
    const bool windows = std::any_of(select.select_list.begin(), select.select_list.end(), [](const SelectItem& item) { return HoldsWindow(item.expr.get()); });
    if (out.shape == CorrelatedShape::AGGREGATED && windows && subquery.kind != Kind::EXISTS) {
        out.refusal = "a window function in a correlated one-group subquery isn't supported yet";
        out.refusal_order = 2;
        return out;
    }
    if (!query->with.empty()) return domain();

    // By equalities: only top-level AND terms of WHERE and inner ONs read out, with no
    // OR, CASE or subquery in them, and at least one is a key. Any other way, the domain join.
    std::vector<const Expression*> pulled;
    const auto pull = [&](const Expression* expr) {
        std::vector<const Expression*> terms;
        Terms(expr, terms);
        for (const Expression* term : terms) {
            if (ReadsOuter(*term)) pulled.push_back(term);
        }
    };

    pull(select.where_clause.get());
    for (size_t j = 0; j < select.joins.size(); ++j) {
        const auto& on = select.joins[j].on_condition;
        if (PullsFromOn(select, j)) {
            pull(on.get());
        } else if (on && ReadsOuter(*on)) {
            return domain();
        }
    }

    // An outer column in a WINDOW definition no call uses doesn't count: nothing computes it.
    const auto reads = [](const Expression* expr) { return expr != nullptr && ReadsOuter(*expr); };
    bool elsewhere = reads(select.having.get());
    for (const SelectItem& item : select.select_list) elsewhere = elsewhere || reads(item.expr.get());
    for (const auto& key : select.group_by) elsewhere = elsewhere || reads(key.get());
    for (const OrderByItem& item : select.order_by) elsewhere = elsewhere || reads(item.expr.get()) || HasAggregate(item.expr.get());
    if (elsewhere) return domain();

    bool keyed = false;
    bool residual = false;
    for (const Expression* term : pulled) {
        if (HoldsSubquery(term) || HoldsOrOrCase(term)) return domain();
        (IsCorrelationKey(*term) ? keyed : residual) = true;
    }
    if (!keyed) return domain();
    // A residual filters above the level, after its windows; below them only the domain join can.
    if (residual && windows) return domain();

    // Its kind decides what a residual or an aggregate allows.
    const bool scalar = subquery.kind == Kind::SCALAR;
    const bool quantified = (subquery.kind == Kind::ANY && subquery.op != Op::EQ) || (subquery.kind == Kind::ALL && subquery.op != Op::NEQ);
    switch (out.shape) {
        case CorrelatedShape::PLAIN:
            // A residual reads columns DISTINCT would group by; an ANY or ALL aggregates over its rows.
            if (residual && ((scalar && select.distinct) || quantified)) return domain();
            break;
        case CorrelatedShape::GROUPED:
            if (residual) return domain();
            break;
        case CorrelatedShape::AGGREGATED:
            // One group per outer row, empty or not: only a scalar's value reads it as a table grouped by the keys.
            if (!scalar || residual) return domain();
            break;
    }
    return out;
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
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { ForEachSubquery(part.get(), visit); });
            return;
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

void SimplifyExistsQuery(QueryStatement& query) {
    if (!query.order_by.empty() || query.limit || query.offset || query.body->kind != QueryBody::Kind::SELECT) return;
    SelectStatement& select = *query.body->select;
    bool aggregates = select.having != nullptr || std::any_of(select.select_list.begin(), select.select_list.end(), [](const SelectItem& item) { return HasAggregate(item.expr.get()); }) || std::any_of(select.order_by.begin(), select.order_by.end(), [](const OrderByItem& item) { return HasAggregate(item.expr.get()); });
    // An aggregate in the WINDOW clause groups the query too, used or not.
    for (const NamedWindow& window : select.windows) {
        ForEachWindowKey(window.def, [&](const auto& key) { aggregates = aggregates || HasAggregate(key.get()); });
    }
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
    select.windows.clear();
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
    // The first `left column = right column` term is the hash key, so it goes first:
    // x = s when x is a column the left side hands up, else a correlation key.
    bool keyed = false;
    if (join.on) {
        std::vector<std::unique_ptr<Expression>> terms;
        Split(std::move(join.on), terms);
        for (size_t i = 0; i < terms.size() && !keyed; ++i) {
            const auto* bin = dynamic_cast<const BinaryOp*>(terms[i].get());
            const auto* a = bin != nullptr && bin->op == Op::EQ ? dynamic_cast<const ColumnRef*>(bin->left.get()) : nullptr;
            const auto* b = a != nullptr ? dynamic_cast<const ColumnRef*>(bin->right.get()) : nullptr;
            if (b == nullptr) continue;
            keyed = (HoldsId(left_schema, a->column_id) && HoldsId(right_schema, b->column_id)) || (HoldsId(right_schema, a->column_id) && HoldsId(left_schema, b->column_id));
            if (keyed) std::rotate(terms.begin(), terms.begin() + static_cast<std::ptrdiff_t>(i), terms.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        }
        join.on = Combine(std::move(terms));
    }

    const auto* eq = join.on ? dynamic_cast<const BinaryOp*>(join.on.get()) : nullptr;
    if (eq != nullptr && eq->op != Op::EQ) eq = nullptr;
    const bool nulls = eq != nullptr && (MayBeNull(*eq->left, left_schema) || MayBeNull(*eq->right, right_schema));

    std::unique_ptr<PlanNode> node;
    const auto hash = [&](Schema schema) {
        auto h = std::make_unique<HashJoinPlanNode>(std::move(schema), std::move(join.on));
        h->join_type = join.type;
        h->null_aware = join.null_aware && nulls;
        h->null_safe_key = join.domain != 0;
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
                auto h = hash(Schema(std::move(columns)));
                h->mark_null_predicate = std::move(join.mark_null_on);
                node = std::move(h);
            } else {
                auto l = loop(Schema(std::move(columns)), std::move(join.on));
                l->null_aware = join.null_aware;
                l->mark_null_predicate = std::move(join.mark_null_on);
                node = std::move(l);
            }
            break;
        }
        case JoinType::SINGLE:
        case JoinType::INNER: {
            // SINGLE has LEFT semantics: no row of the subquery reads as NULLs.
            std::vector<Column> columns = left_schema.GetColumns();
            for (Column c : right_schema.GetColumns()) {
                c.nullable = c.nullable || join.type == JoinType::SINGLE;
                columns.push_back(std::move(c));
            }
            if (keyed) {
                node = hash(Schema(std::move(columns)));
            } else {
                node = loop(Schema(std::move(columns)), std::move(join.on));
            }
            break;
        }
        default:
            throw DatabaseException(sqlstate::kInternalError, std::string("a subquery can't be a ") + JoinTypeName(join.type) + " join");
    }
    node->children.push_back(std::move(left));
    node->children.push_back(std::move(right));
    return node;
}

std::unique_ptr<PlanNode> AttachSubqueryJoin(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, size_t j, double est_left) {
    SubqueryJoin& join = subs.joins[j];
    if (join.attached) return left;
    join.attached = true;
    if (join.on) left = AttachReads(std::move(left), subs, join.on.get(), est_left);
    if (join.domain != 0) return AttachDomainJoin(std::move(left), join, est_left);
    // A grouped table's join may build either side, so it takes the rows reaching it.
    return MakeSubqueryJoinNode(std::move(left), std::move(join.plan), join, join.derived ? est_left : -1.0, join.rows);
}

std::vector<Column> SkipRowLevelJoins(LevelSubqueries& subs) {
    std::vector<Column> out;
    for (SubqueryJoin& join : subs.joins) {
        if (join.attached || join.group_level) continue;
        join.attached = true;
        if (join.type == JoinType::SINGLE || join.type == JoinType::INNER) {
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

std::unique_ptr<PlanNode> FilterWithSubqueries(std::unique_ptr<PlanNode> left, LevelSubqueries& subs, std::vector<std::unique_ptr<Expression>> terms, double est_left) {
    std::vector<std::unique_ptr<Expression>> plain;
    std::vector<std::unique_ptr<Expression>> reading;
    for (auto& term : terms) (subs.Reads(term.get()) ? reading : plain).push_back(std::move(term));
    left = Filtered(std::move(left), std::move(plain));

    std::vector<std::unique_ptr<Expression>> rest;
    for (auto& term : reading) {
        left = AttachReads(std::move(left), subs, term.get(), est_left);
        const auto* ref = dynamic_cast<const ColumnRef*>(term.get());
        if (ref == nullptr || subs.markers.find(ref->column_id) == subs.markers.end()) rest.push_back(std::move(term));
    }
    return Filtered(std::move(left), std::move(rest));
}

}  // namespace shilmandb
