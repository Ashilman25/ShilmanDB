#include "parser/ast.hpp"

namespace shilmandb {

namespace {

// A copy of an expression, or null for none
std::unique_ptr<Expression> CloneOf(const std::unique_ptr<Expression>& expr) {
    return expr ? expr->Clone() : nullptr;
}

// A copy of each expression in a list
std::vector<std::unique_ptr<Expression>> CloneAll(const std::vector<std::unique_ptr<Expression>>& exprs) {
    std::vector<std::unique_ptr<Expression>> out;
    out.reserve(exprs.size());
    for (const auto& expr : exprs) out.push_back(CloneOf(expr));
    return out;
}

// A copy of each ORDER BY item, its matched output included
std::vector<OrderByItem> CloneOrderBy(const std::vector<OrderByItem>& items) {
    std::vector<OrderByItem> out;
    out.reserve(items.size());
    for (const auto& item : items) out.push_back({CloneOf(item.expr), item.ascending, item.nulls_first, item.output});
    return out;
}

// A frame edge with its own copy of the offset
FrameEdge CloneEdge(const FrameEdge& edge) {
    return {edge.kind, CloneOf(edge.offset)};
}

using RefVisitor = std::function<void(const ColumnRef&, uint32_t depth)>;

void VisitRefs(const Expression* expr, const RefVisitor& visit, uint32_t depth);

// Every expression a query level holds, and each level inside it, a set operation's branches at its depth.
void VisitQueryRefs(const QueryStatement& query, const RefVisitor& visit, uint32_t depth) {
    for (const auto& cte : query.with) {
        if (cte.query) VisitQueryRefs(*cte.query, visit, depth + 1);
    }

    const auto item = [&](const TableRef& ref) {
        if (ref.query) VisitQueryRefs(*ref.query, visit, depth + 1);
    };

    const auto order = [&](const std::vector<OrderByItem>& items) {
        for (const auto& o : items) VisitRefs(o.expr.get(), visit, depth);
    };

    if (query.body) {
        const QueryBody& body = *query.body;
        switch (body.kind) {
            case QueryBody::Kind::SELECT: {
                const SelectStatement& s = *body.select;
                for (const auto& e : s.distinct_on) VisitRefs(e.get(), visit, depth);
                for (const auto& i : s.select_list) VisitRefs(i.expr.get(), visit, depth);
                for (const auto& ref : s.from_clause) item(ref);
                for (const auto& join : s.joins) {
                    item(join.right_table);
                    VisitRefs(join.on_condition.get(), visit, depth);
                }
                VisitRefs(s.where_clause.get(), visit, depth);
                for (const auto& e : s.group_by) VisitRefs(e.get(), visit, depth);
                VisitRefs(s.having.get(), visit, depth);
                for (const auto& window : s.windows) {
                    ForEachWindowKey(window.def, [&](const auto& key) { VisitRefs(key.get(), visit, depth); });
                }
                order(s.order_by);
                VisitRefs(s.limit.get(), visit, depth);
                VisitRefs(s.offset.get(), visit, depth);
                break;
            }
            case QueryBody::Kind::VALUES:
                for (const auto& row : body.values) {
                    for (const auto& cell : row) VisitRefs(cell.get(), visit, depth);
                }
                break;
            case QueryBody::Kind::SET_OP:
                if (body.set_op.left) VisitQueryRefs(*body.set_op.left, visit, depth);
                if (body.set_op.right) VisitQueryRefs(*body.set_op.right, visit, depth);
                break;
        }
    }
    
    order(query.order_by);
    VisitRefs(query.limit.get(), visit, depth);
    VisitRefs(query.offset.get(), visit, depth);
}

void VisitRefs(const Expression* expr, const RefVisitor& visit, uint32_t depth) {
    if (expr == nullptr) return;
    switch (expr->type) {
        case ExprType::COLUMN_REF:
            visit(static_cast<const ColumnRef&>(*expr), depth);
            return;
        case ExprType::BINARY_OP: {
            const auto& bin = static_cast<const BinaryOp&>(*expr);
            VisitRefs(bin.left.get(), visit, depth);
            VisitRefs(bin.right.get(), visit, depth);
            return;
        }
        case ExprType::UNARY_OP:
            VisitRefs(static_cast<const UnaryOp&>(*expr).operand.get(), visit, depth);
            return;
        case ExprType::IS_NULL:
            VisitRefs(static_cast<const NullTest&>(*expr).operand.get(), visit, depth);
            return;
        case ExprType::AGGREGATE:
            VisitRefs(static_cast<const Aggregate&>(*expr).arg.get(), visit, depth);
            return;
        case ExprType::CASE: {
            const auto& c = static_cast<const CaseExpression&>(*expr);
            for (const auto& [cond, result] : c.when_clauses) {
                VisitRefs(cond.get(), visit, depth);
                VisitRefs(result.get(), visit, depth);
            }
            VisitRefs(c.else_clause.get(), visit, depth);
            return;
        }
        case ExprType::SUBQUERY: {
            const auto& sub = static_cast<const SubqueryExpr&>(*expr);
            VisitRefs(sub.lhs.get(), visit, depth);
            if (sub.query) VisitQueryRefs(*sub.query, visit, depth + 1);
            return;
        }
        case ExprType::WINDOW:
            ForEachWindowPart(static_cast<const WindowCall&>(*expr), [&](const auto& part) { VisitRefs(part.get(), visit, depth); });
            return;
        case ExprType::LITERAL:
        case ExprType::STAR:
            return;
    }
}

}  // namespace

void ForEachColumnRef(const Expression& expr, const std::function<void(const ColumnRef&, uint32_t depth)>& visit) {
    VisitRefs(&expr, visit, 0);
}

std::unique_ptr<Expression> ReferTo(const std::string& name, uint32_t id) {
    auto ref = std::make_unique<ColumnRef>();
    ref->column_name = name;
    ref->column_id = id;
    return ref;
}

bool HoldsSubquery(const Expression* expr) {
    if (expr == nullptr) return false;
    switch (expr->type) {
        case ExprType::SUBQUERY:
            return true;
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return HoldsSubquery(bin->left.get()) || HoldsSubquery(bin->right.get());
        }
        case ExprType::UNARY_OP:
            return HoldsSubquery(static_cast<const UnaryOp*>(expr)->operand.get());
        case ExprType::IS_NULL:
            return HoldsSubquery(static_cast<const NullTest*>(expr)->operand.get());
        case ExprType::AGGREGATE:
            return HoldsSubquery(static_cast<const Aggregate*>(expr)->arg.get());
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (HoldsSubquery(cond.get()) || HoldsSubquery(result.get())) return true;
            }
            return HoldsSubquery(ce->else_clause.get());
        }
        case ExprType::WINDOW:
            return AnyWindowPart(static_cast<const WindowCall&>(*expr), HoldsSubquery);
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return false;
    }
    return false;
}

bool HoldsWindow(const Expression* expr) {
    if (expr == nullptr) return false;
    switch (expr->type) {
        case ExprType::WINDOW:
            return true;
        case ExprType::BINARY_OP: {
            const auto* bin = static_cast<const BinaryOp*>(expr);
            return HoldsWindow(bin->left.get()) || HoldsWindow(bin->right.get());
        }
        case ExprType::UNARY_OP:
            return HoldsWindow(static_cast<const UnaryOp*>(expr)->operand.get());
        case ExprType::IS_NULL:
            return HoldsWindow(static_cast<const NullTest*>(expr)->operand.get());
        case ExprType::AGGREGATE:
            return HoldsWindow(static_cast<const Aggregate*>(expr)->arg.get());
        case ExprType::CASE: {
            const auto* ce = static_cast<const CaseExpression*>(expr);
            for (const auto& [cond, result] : ce->when_clauses) {
                if (HoldsWindow(cond.get()) || HoldsWindow(result.get())) return true;
            }
            return HoldsWindow(ce->else_clause.get());
        }
        case ExprType::SUBQUERY:
            return HoldsWindow(static_cast<const SubqueryExpr*>(expr)->lhs.get());
        case ExprType::COLUMN_REF:
        case ExprType::LITERAL:
        case ExprType::STAR:
            return false;
    }
    return false;
}

const char* SetOpName(SetOpKind kind) {
    switch (kind) {
        case SetOpKind::UNION: return "UNION";
        case SetOpKind::INTERSECT: return "INTERSECT";
        case SetOpKind::EXCEPT: return "EXCEPT";
    }
    return "UNION";
}

const char* WindowFuncName(WindowFunc func) {
    switch (func) {
        case WindowFunc::ROW_NUMBER: return "row_number";
        case WindowFunc::RANK: return "rank";
        case WindowFunc::DENSE_RANK: return "dense_rank";
        case WindowFunc::PERCENT_RANK: return "percent_rank";
        case WindowFunc::CUME_DIST: return "cume_dist";
        case WindowFunc::NTILE: return "ntile";
        case WindowFunc::LAG: return "lag";
        case WindowFunc::LEAD: return "lead";
        case WindowFunc::FIRST_VALUE: return "first_value";
        case WindowFunc::LAST_VALUE: return "last_value";
        case WindowFunc::NTH_VALUE: return "nth_value";
        case WindowFunc::AGGREGATE: return "aggregate";
    }
    return "aggregate";
}

const char* JoinTypeName(JoinType type) {
    switch (type) {
        case JoinType::INNER: return "INNER";
        case JoinType::LEFT: return "LEFT";
        case JoinType::RIGHT: return "RIGHT";
        case JoinType::FULL: return "FULL";
        case JoinType::CROSS: return "CROSS";
        case JoinType::SEMI: return "SEMI";
        case JoinType::ANTI: return "ANTI";
        case JoinType::MARK: return "MARK";
        case JoinType::SINGLE: return "SINGLE";
    }
    return "INNER";
}

// The keys, the frame and its offsets are all copied
WindowDef WindowDef::Clone() const {
    WindowDef c;
    c.base = base;
    c.partition_by = CloneAll(partition_by);
    c.order_by = CloneOrderBy(order_by);
    c.frame = {frame.mode, CloneEdge(frame.start), CloneEdge(frame.end), frame.written};
    return c;
}

std::unique_ptr<Expression> WindowCall::Clone() const {
    auto c = std::make_unique<WindowCall>();
    c->func = func;
    c->aggregate = aggregate;
    c->args = CloneAll(args);
    c->star = star;
    c->distinct = distinct;
    c->has_over = has_over;
    c->window = window;
    c->def = def.Clone();
    c->line = line;
    c->column = column;
    return c;
}

// Every field, so a copy plans exactly as the original would
std::unique_ptr<SelectStatement> SelectStatement::Clone() const {
    auto c = std::make_unique<SelectStatement>();
    c->distinct = distinct;
    c->distinct_on = CloneAll(distinct_on);
    c->distinct_on_output = distinct_on_output;

    for (const auto& item : select_list) c->select_list.push_back({CloneOf(item.expr), item.alias});
    c->from_clause = from_clause;  // a TableRef copies its query deeply
    for (const auto& join : joins) {
        c->joins.push_back({join.join_type, join.right_table, CloneOf(join.on_condition), join.using_columns, join.natural, join.line, join.column});
    }

    c->where_clause = CloneOf(where_clause);
    c->group_by = CloneAll(group_by);
    c->group_by_output = group_by_output;

    c->having = CloneOf(having);
    for (const auto& window : windows) c->windows.push_back({window.name, window.def.Clone()});
    c->window_groups = window_groups;
    c->order_by = CloneOrderBy(order_by);
    c->limit = CloneOf(limit);

    c->fetch = fetch;
    c->offset = CloneOf(offset);
    c->order_by_outputs_only = order_by_outputs_only;
    return c;
}

std::unique_ptr<QueryBody> QueryBody::Clone() const {
    auto c = std::make_unique<QueryBody>();
    c->kind = kind;

    if (select) c->select = select->Clone();
    for (const auto& row : values) c->values.push_back(CloneAll(row));

    c->set_op.kind = set_op.kind;
    c->set_op.all = set_op.all;

    if (set_op.left) c->set_op.left = set_op.left->Clone();
    if (set_op.right) c->set_op.right = set_op.right->Clone();
    return c;
}

// The query and the left operand are copied whole, positions too
std::unique_ptr<Expression> SubqueryExpr::Clone() const {
    auto c = std::make_unique<SubqueryExpr>();
    c->kind = kind;
    c->op = op;
    c->lhs = CloneOf(lhs);
    c->query = query;
    c->line = line;
    c->column = column;
    return c;
}

std::unique_ptr<QueryStatement> QueryStatement::Clone() const {
    auto c = std::make_unique<QueryStatement>();
    for (const auto& cte : with) {
        c->with.push_back({cte.name, cte.columns, cte.materialized, cte.query ? cte.query->Clone() : nullptr});
    }

    if (body) c->body = body->Clone();
    c->order_by = CloneOrderBy(order_by);
    c->limit = CloneOf(limit);
    c->fetch = fetch;
    c->offset = CloneOf(offset);
    return c;
}

}  // namespace shilmandb
