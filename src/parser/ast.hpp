#pragma once
#include "types/value.hpp"
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <utility>

namespace shilmandb {

enum class ExprType {
    COLUMN_REF, LITERAL, BINARY_OP, UNARY_OP, AGGREGATE, STAR, CASE, IS_NULL
};

struct Expression {
    ExprType type;
    virtual ~Expression() = default;

    [[nodiscard]] virtual std::unique_ptr<Expression> Clone() const = 0;

protected:
    explicit Expression(ExprType t) : type(t) {}
};

struct ColumnRef : Expression {
    std::optional<std::string> table_name;
    std::string column_name;
    std::optional<uint32_t> bound_index;  // position in the schema this ref is read from; empty if unbound
    uint32_t column_id{0};                // the plan column it reads (Column::id); 0 when not resolved
    ColumnRef() : Expression(ExprType::COLUMN_REF) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<ColumnRef>();
        c->table_name = table_name;
        c->column_name = column_name;
        c->column_id = column_id;
        return c;
    }
};

struct Literal : Expression {
    Value value;
    std::optional<std::string> text;  // as written, for a decimal or for TRUE / FALSE
    Literal() : Expression(ExprType::LITERAL) {}

    // An INTEGER or BIGINT literal written as a number, not TRUE or FALSE
    [[nodiscard]] bool IsWrittenInteger() const {
        return !text && (value.type_ == TypeId::INTEGER || value.type_ == TypeId::BIGINT);
    }

    // TRUE or FALSE, held as INTEGER 1 or 0
    [[nodiscard]] bool IsTrueOrFalse() const { return text == "true" || text == "false"; }

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<Literal>();
        c->value = value;
        c->text = text;
        return c;
    }
};

struct BinaryOp : Expression {
    enum class Op {EQ, NEQ, LT, GT, LTE, GTE, AND, OR, ADD, SUB, MUL, DIV, LIKE};
    Op op;

    std::unique_ptr<Expression> left;
    std::unique_ptr<Expression> right;
    BinaryOp() : Expression(ExprType::BINARY_OP) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<BinaryOp>();
        c->op = op;
        c->left = left ? left->Clone() : nullptr;
        c->right = right ? right->Clone() : nullptr;
        return c;
    }
};

struct UnaryOp : Expression {
    enum class Op {NOT, NEGATE};
    Op op;
    
    std::unique_ptr<Expression> operand;
    UnaryOp() : Expression(ExprType::UNARY_OP) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<UnaryOp>();
        c->op = op;
        c->operand = operand ? operand->Clone() : nullptr;
        return c;
    }
};

// operand IS NULL, or operand IS NOT NULL when negated
struct NullTest : Expression {
    std::unique_ptr<Expression> operand;
    bool negated{false};
    NullTest() : Expression(ExprType::IS_NULL) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<NullTest>();
        c->operand = operand ? operand->Clone() : nullptr;
        c->negated = negated;
        return c;
    }
};

struct Aggregate : Expression {
    // SUM_COUNTS only the planner writes: it adds partial counts, a BIGINT, 0 over no rows.
    enum class Func {COUNT, SUM, AVG, MIN, MAX, SUM_COUNTS};
    Func func;

    std::unique_ptr<Expression> arg; //nullptr for COUNT(*)
    bool distinct{false};            // agg(DISTINCT x): over the distinct values only
    Aggregate() : Expression(ExprType::AGGREGATE) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<Aggregate>();
        c->func = func;
        c->arg = arg ? arg->Clone() : nullptr;
        c->distinct = distinct;
        return c;
    }
};


struct StarExpr : Expression {
    std::optional<std::string> table;  // t.* names one FROM item; empty for *
    StarExpr() : Expression(ExprType::STAR) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<StarExpr>();
        c->table = table;
        return c;
    }
};

struct CaseExpression : Expression {
    CaseExpression() : Expression(ExprType::CASE) {}

    // Each pair is (condition, result)
    std::vector<std::pair<std::unique_ptr<Expression>, std::unique_ptr<Expression>>> when_clauses;
    std::unique_ptr<Expression> else_clause;  // nullptr -> zero-default

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<CaseExpression>();
        for (const auto& [cond, result] : when_clauses) {
            c->when_clauses.emplace_back(cond->Clone(), result->Clone());
        }
        if (else_clause) c->else_clause = else_clause->Clone();
        return c;
    }
};


//statement components

struct SelectItem {
    std::unique_ptr<Expression> expr;
    std::optional<std::string> alias;
};

struct TableRef {
    std::string table_name;
    std::optional<std::string> alias;
};

enum class JoinType { INNER, LEFT };

struct JoinClause {
    JoinType join_type{JoinType::INNER};
    TableRef right_table;
    std::unique_ptr<Expression> on_condition;
};

struct OrderByItem {
    std::unique_ptr<Expression> expr;
    bool ascending{true}; //true = asc, false = desc
    std::optional<bool> nulls_first;  // NULLS FIRST / LAST as written; empty takes the default
    std::optional<size_t> output;  // set by name resolution when the item names a select output
};


struct SelectStatement {
    bool distinct{false};  // SELECT DISTINCT; DISTINCT ON fills distinct_on instead
    std::vector<std::unique_ptr<Expression>> distinct_on;
    std::vector<std::optional<size_t>> distinct_on_output;  // set by name resolution: the output each DISTINCT ON key names
    std::vector<SelectItem> select_list;
    std::vector<TableRef> from_clause;  // empty for a SELECT with no FROM
    std::vector<JoinClause> joins;
    std::unique_ptr<Expression> where_clause;
    std::vector<std::unique_ptr<Expression>> group_by;
    std::vector<std::optional<size_t>> group_by_output;  // set by name resolution: the output a position or alias names
    std::unique_ptr<Expression> having;
    std::vector<OrderByItem> order_by;
    std::unique_ptr<Expression> limit;   // null for none; LIMIT ALL is a NULL literal
    bool fetch{false};                   // the limit was written FETCH FIRST n ROWS ONLY
    std::unique_ptr<Expression> offset;  // null for none
};


} //namespace shilmandb