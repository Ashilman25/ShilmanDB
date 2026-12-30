#pragma once
#include "types/value.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <utility>

namespace shilmandb {

enum class ExprType {
    COLUMN_REF, LITERAL, BINARY_OP, UNARY_OP, AGGREGATE, STAR, CASE, IS_NULL, SUBQUERY, WINDOW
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
    uint32_t outer_level{0};              // query levels out the column lives; 0 is this level
    ColumnRef() : Expression(ExprType::COLUMN_REF) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override {
        auto c = std::make_unique<ColumnRef>();
        c->table_name = table_name;
        c->column_name = column_name;
        c->column_id = column_id;
        c->outer_level = outer_level;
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

struct QueryStatement;

// Owns a T and copies it deeply with T::Clone(), so what holds one stays copyable
template <typename T>
class ClonePtr {
public:
    ClonePtr() = default;
    ClonePtr(std::unique_ptr<T> ptr) : ptr_(std::move(ptr)) {}  // implicit, like unique_ptr to shared_ptr
    ClonePtr(const ClonePtr& other) : ptr_(other.ptr_ ? other.ptr_->Clone() : nullptr) {}
    ClonePtr(ClonePtr&&) noexcept = default;

    ClonePtr& operator=(const ClonePtr& other) {
        if (this != &other) ptr_ = other.ptr_ ? other.ptr_->Clone() : nullptr;
        return *this;
    }
    ClonePtr& operator=(ClonePtr&&) noexcept = default;

    [[nodiscard]] T* get() const { return ptr_.get(); }
    T& operator*() const { return *ptr_; }
    T* operator->() const { return ptr_.get(); }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    std::unique_ptr<T> ptr_;
};

// A FROM item: a table, a bracketed query, or a bracketed VALUES list
enum class TableRefKind { BASE, DERIVED, VALUES };

struct TableRef {
    std::string table_name;                   // a table's name; empty for a query or VALUES list
    std::optional<std::string> alias;
    TableRefKind kind{TableRefKind::BASE};
    ClonePtr<QueryStatement> query{};           // a query's or VALUES list's statement
    std::vector<std::string> column_aliases{};  // AS x (a, b): new names for its first columns
};

// CROSS comes only from the parser; the planner reads it as INNER with no ON.
// SEMI, ANTI, MARK and SINGLE are the planner's own, for subqueries; no SQL writes them.
enum class JoinType { INNER, LEFT, RIGHT, FULL, CROSS, SEMI, ANTI, MARK, SINGLE };

// The word a join type is written with: INNER, LEFT, RIGHT, FULL or CROSS;
// the planner's own are SEMI, ANTI, MARK and SINGLE.
[[nodiscard]] const char* JoinTypeName(JoinType type);

struct JoinClause {
    JoinType join_type{JoinType::INNER};
    TableRef right_table;
    std::unique_ptr<Expression> on_condition;  // null for CROSS, USING and NATURAL
    std::vector<std::string> using_columns{};  // USING (a, b), as written
    bool natural{false};
    int line{0};    // the join's first keyword, for refusals raised later
    int column{0};
};

struct OrderByItem {
    std::unique_ptr<Expression> expr;
    bool ascending{true}; //true = asc, false = desc
    std::optional<bool> nulls_first;  // NULLS FIRST / LAST as written; empty takes the default
    std::optional<size_t> output;  // set by name resolution when the item names a select output
};

// A window function, or AGGREGATE for an aggregate computed over a window
enum class WindowFunc { ROW_NUMBER, RANK, DENSE_RANK, PERCENT_RANK, CUME_DIST, NTILE, LAG, LEAD, FIRST_VALUE, LAST_VALUE, NTH_VALUE, AGGREGATE };

// The name a window function is written with, in lower case; "aggregate" for AGGREGATE
[[nodiscard]] const char* WindowFuncName(WindowFunc func);

enum class FrameMode { ROWS, RANGE, GROUPS };
enum class FrameEdgeKind { UNBOUNDED_PRECEDING, PRECEDING, CURRENT_ROW, FOLLOWING, UNBOUNDED_FOLLOWING };

struct FrameEdge {
    FrameEdgeKind kind{FrameEdgeKind::CURRENT_ROW};
    std::unique_ptr<Expression> offset;  // PRECEDING and FOLLOWING only
};

// The rows a call reads around its row; as it stands here when none is written
struct WindowFrame {
    FrameMode mode{FrameMode::RANGE};
    FrameEdge start{FrameEdgeKind::UNBOUNDED_PRECEDING, nullptr};
    FrameEdge end{FrameEdgeKind::CURRENT_ROW, nullptr};
    bool written{false};
};

// What the brackets of OVER (...) or WINDOW w AS (...) hold
struct WindowDef {
    std::optional<std::string> base;  // OVER (w ...): the window it copies; empty once resolved
    std::vector<std::unique_ptr<Expression>> partition_by;
    std::vector<OrderByItem> order_by;
    WindowFrame frame;

    [[nodiscard]] WindowDef Clone() const;
};

// f(args) OVER w, or f(args) OVER (...)
struct WindowCall : Expression {
    WindowFunc func{WindowFunc::ROW_NUMBER};
    Aggregate::Func aggregate{Aggregate::Func::COUNT};  // AGGREGATE only
    std::vector<std::unique_ptr<Expression>> args;      // empty for count(*) and f(*)
    bool star{false};
    bool distinct{false};
    bool has_over{false};               // false for a window function written with no OVER, an error once names resolve
    std::optional<std::string> window;  // OVER w; empty once resolved
    WindowDef def;
    int line{0};                        // the function's name
    int column{0};
    WindowCall() : Expression(ExprType::WINDOW) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override;
};

// WINDOW name AS (...)
struct NamedWindow {
    std::string name;
    WindowDef def;
};

// Calls visit on each expression pointer a definition holds: its sort keys, its partition
// keys, then its frame's offsets, the order Postgres reads them in
template <typename Def, typename Visit>
void ForEachWindowKey(Def& def, const Visit& visit) {
    for (auto& item : def.order_by) visit(item.expr);
    for (auto& key : def.partition_by) visit(key);
    if (def.frame.start.offset) visit(def.frame.start.offset);
    if (def.frame.end.offset) visit(def.frame.end.offset);
}

// The same for a whole call: its arguments first, then what its definition holds
template <typename Call, typename Visit>
void ForEachWindowPart(Call& call, const Visit& visit) {
    for (auto& arg : call.args) visit(arg);
    ForEachWindowKey(call.def, visit);
}

// True when test holds for any part of the call
template <typename Test>
[[nodiscard]] bool AnyWindowPart(const WindowCall& call, const Test& test) {
    bool any = false;
    ForEachWindowPart(call, [&](const std::unique_ptr<Expression>& part) { any = any || test(part.get()); });
    return any;
}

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
    std::vector<NamedWindow> windows;    // the WINDOW clause; once names resolve, only the ones no call uses, completed
    bool window_groups{false};           // an unused window's definition holds an aggregate
    std::vector<OrderByItem> order_by;
    std::unique_ptr<Expression> limit;   // null for none; LIMIT ALL is a NULL literal
    bool fetch{false};                   // the limit was written FETCH FIRST n ROWS ONLY
    std::unique_ptr<Expression> offset;  // null for none
    bool order_by_outputs_only{false};   // the planner's: ORDER BY over a set operation names outputs only

    // A deep copy, name resolution's marks included
    [[nodiscard]] std::unique_ptr<SelectStatement> Clone() const;
};


// WITH name [(columns)] AS [[NOT] MATERIALIZED] (query)
struct CommonTableExpr {
    std::string name;
    std::vector<std::string> columns;      // empty when no column list is written
    std::optional<bool> materialized;      // MATERIALIZED, NOT MATERIALIZED, or neither
    std::unique_ptr<QueryStatement> query;
};

enum class SetOpKind { UNION, INTERSECT, EXCEPT };

// The keyword a set operation is written with: UNION, INTERSECT or EXCEPT.
[[nodiscard]] const char* SetOpName(SetOpKind kind);

// left UNION / INTERSECT / EXCEPT [ALL] right
struct SetOp {
    SetOpKind kind{SetOpKind::UNION};
    bool all{false};  // ALL keeps duplicates; DISTINCT, or nothing, removes them
    std::unique_ptr<QueryStatement> left;
    std::unique_ptr<QueryStatement> right;
};

// What a query computes: one SELECT, a VALUES list or a set operation
struct QueryBody {
    enum class Kind { SELECT, VALUES, SET_OP };
    Kind kind{Kind::SELECT};

    std::unique_ptr<SelectStatement> select;                       // SELECT
    std::vector<std::vector<std::unique_ptr<Expression>>> values;  // VALUES: one list per row
    SetOp set_op;                                                  // SET_OP

    [[nodiscard]] std::unique_ptr<QueryBody> Clone() const;
};

// A whole query: WITH, its body, then ORDER BY and paging over the whole.
// A SELECT body holds its own ORDER BY and paging; then these stay empty.
struct QueryStatement {
    std::vector<CommonTableExpr> with;
    std::unique_ptr<QueryBody> body;
    std::vector<OrderByItem> order_by;
    std::unique_ptr<Expression> limit;   // null for none; LIMIT ALL is a NULL literal
    bool fetch{false};                   // the limit was written FETCH FIRST n ROWS ONLY
    std::unique_ptr<Expression> offset;  // null for none

    // A deep copy: every query it holds, at any depth, is copied too
    [[nodiscard]] std::unique_ptr<QueryStatement> Clone() const;
};

// A query in an expression: (query), EXISTS (query), lhs IN (query), lhs op ANY / ALL (query).
// NOT IN and NOT EXISTS are a NOT over it; SOME is ANY.
struct SubqueryExpr : Expression {
    enum class Kind { SCALAR, EXISTS, IN, ANY, ALL };
    Kind kind{Kind::SCALAR};
    BinaryOp::Op op{BinaryOp::Op::EQ};  // ANY / ALL comparison; IN is = ANY
    std::unique_ptr<Expression> lhs;    // IN, ANY, ALL
    ClonePtr<QueryStatement> query;
    int line{0};                        // the opening bracket
    int column{0};
    SubqueryExpr() : Expression(ExprType::SUBQUERY) {}

    [[nodiscard]] std::unique_ptr<Expression> Clone() const override;
};

// Calls visit on every column reference in expr, those in its subqueries' queries
// included, with how many query levels inside expr each one sits (0: expr's own).
// A FROM item's query and a WITH query are a level deeper; a set operation's branches aren't.
void ForEachColumnRef(const Expression& expr, const std::function<void(const ColumnRef&, uint32_t depth)>& visit);

// A reference to a column the planner made, by its name and id.
[[nodiscard]] std::unique_ptr<Expression> ReferTo(const std::string& name, uint32_t id);

// True when a subquery sits anywhere in expr, a subquery's left operand included.
[[nodiscard]] bool HoldsSubquery(const Expression* expr);

// True when a window call sits in expr at its own level: one inside a subquery's
// query is that query's, one in a subquery's left operand counts.
[[nodiscard]] bool HoldsWindow(const Expression* expr);


} //namespace shilmandb