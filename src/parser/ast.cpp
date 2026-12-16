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

}  // namespace

const char* SetOpName(SetOpKind kind) {
    switch (kind) {
        case SetOpKind::UNION: return "UNION";
        case SetOpKind::INTERSECT: return "INTERSECT";
        case SetOpKind::EXCEPT: return "EXCEPT";
    }
    return "UNION";
}

const char* JoinTypeName(JoinType type) {
    switch (type) {
        case JoinType::INNER: return "INNER";
        case JoinType::LEFT: return "LEFT";
        case JoinType::RIGHT: return "RIGHT";
        case JoinType::FULL: return "FULL";
        case JoinType::CROSS: return "CROSS";
    }
    return "INNER";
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
