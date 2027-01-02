#include "parser/parser.hpp"
#include "parser/parse_exception.hpp"
#include "types/value.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>

namespace shilmandb {


Parser::Parser(const std::string& sql) : lexer_(sql), current_token_{TokenType::INVALID, "", 0, 0} {}

void Parser::Advance() {
    current_token_ = lexer_.NextToken();
}

void Parser::Expect(TokenType type) {
    if (current_token_.type != type) {
        throw ParseException(sqlstate::kSyntaxError,
            "Expected token type " + std::to_string(static_cast<int>(type)) +
            " but got " + std::to_string(static_cast<int>(current_token_.type)) +
            " ('" + current_token_.value + "')",
            current_token_.line, current_token_.column);
    }
    Advance();
}

bool Parser::Match(TokenType type) {
    if (current_token_.type == type) {
        Advance();
        return true;
    }
    return false;
}

// True when the current token can be a name: an identifier or a non-reserved keyword
bool Parser::AtName() const {
    return current_token_.type == TokenType::IDENTIFIER || IsNonReservedKeyword(current_token_.type);
}

// Takes a name as written, or fails as Expect(IDENTIFIER) does
std::string Parser::ExpectName() {
    if (!AtName()) Expect(TokenType::IDENTIFIER);
    std::string name = current_token_.word;
    Advance();
    return name;
}

// Takes any word as written, keywords too, as a column after a qualifier's dot
std::string Parser::ExpectLabel() {
    if (current_token_.word.empty()) Expect(TokenType::IDENTIFIER);
    std::string label = current_token_.word;
    Advance();
    return label;
}

// The token after AS: a name as written, or any other token's text.
// WINDOW comes out as written too, as it did before it was a keyword
std::string Parser::TakeAlias() {
    const bool as_written = AtName() || current_token_.type == TokenType::WINDOW;
    std::string alias = as_written ? current_token_.word : current_token_.value;
    Advance();
    return alias;
}

// A syntax error at the current token
void Parser::FailAtCurrent() const {
    throw ParseException(sqlstate::kSyntaxError, "Unexpected token '" + current_token_.value + "'", current_token_.line, current_token_.column);
}

// A number token, as a signed FETCH count needs
static bool IsNumber(TokenType type) {
    return type == TokenType::INTEGER_LITERAL || type == TokenType::FLOAT_LITERAL;
}

// UNION, INTERSECT or EXCEPT
static bool IsSetOperation(TokenType type) {
    return type == TokenType::UNION || type == TokenType::INTERSECT || type == TokenType::EXCEPT;
}

// A query in brackets where an expression goes, which the reference's planner can't plan
[[noreturn]] static void RefuseSubquery(const Token& open) {
    throw ParseException(sqlstate::kFeatureNotSupported, "a subquery in an expression isn't supported yet", open.line, open.column);
}

// Refuses subqueries with a clause's text while it lives, then puts back what was there
class SubqueryRefusal {
public:
    SubqueryRefusal(const char*& slot, const char* text) : slot_(slot), saved_(slot) { slot_ = text; }
    ~SubqueryRefusal() { slot_ = saved_; }
    SubqueryRefusal(const SubqueryRefusal&) = delete;
    SubqueryRefusal& operator=(const SubqueryRefusal&) = delete;

private:
    const char*& slot_;
    const char* saved_;
};

// ANY, SOME or ALL after a comparison or LIKE
static bool IsQuantifier(TokenType type) {
    return type == TokenType::ANY || type == TokenType::SOME || type == TokenType::ALL;
}

// True at a query's first word: SELECT, WITH, or VALUES before its first row
bool Parser::AtQueryStart() {
    const TokenType type = current_token_.type;
    return type == TokenType::SELECT || type == TokenType::WITH || (type == TokenType::VALUES && lexer_.PeekToken().type == TokenType::LPAREN);
}

// After an opening bracket in FROM: true when it holds a join, not a query,
// and closes. Reads ahead on a copy of the lexer.
bool Parser::AtBracketedJoin() {
    if (current_token_.type == TokenType::SELECT || current_token_.type == TokenType::WITH) return false;
    try {
        Lexer ahead = lexer_;
        Token token = current_token_;
        size_t depth = 1;
        while (token.type == TokenType::LPAREN) {
            token = ahead.NextToken();
            ++depth;
        }
        if (token.type == TokenType::SELECT || token.type == TokenType::WITH) return false;
        if (token.type == TokenType::VALUES) {
            token = ahead.NextToken();
            if (token.type == TokenType::LPAREN) return false;
        }

        bool join = false;
        for (; token.type != TokenType::END_OF_INPUT; token = ahead.NextToken()) {
            join = join || token.type == TokenType::JOIN || token.type == TokenType::CROSS || token.type == TokenType::NATURAL;
            if (token.type == TokenType::LPAREN) ++depth;
            if (token.type == TokenType::RPAREN && --depth == 0) return join;
        }
    } catch (const ParseException&) {
        // A word that can't be read: the parse proper reports it where it is
    }
    return false;
}

// After an opening bracket where an expression goes: true when the brackets hold a
// whole query. A bracketed query only starts one when a set operation, ORDER BY or
// paging follows it; else it's a value, as in ((SELECT 1) + 1). Reads ahead on a copy.
bool Parser::AtSubqueryStart() {
    if (AtQueryStart()) return true;
    if (current_token_.type != TokenType::LPAREN) return false;
    try {
        Lexer ahead = lexer_;
        Token token = current_token_;
        size_t depth = 0;
        while (token.type == TokenType::LPAREN) {
            token = ahead.NextToken();
            ++depth;
        }
        const bool values = token.type == TokenType::VALUES && Lexer(ahead).NextToken().type == TokenType::LPAREN;
        if (token.type != TokenType::SELECT && token.type != TokenType::WITH && !values) return false;

        // Past the end of that first bracketed query
        for (; depth > 0; token = ahead.NextToken()) {
            if (token.type == TokenType::END_OF_INPUT) return false;
            if (token.type == TokenType::LPAREN) ++depth;
            if (token.type == TokenType::RPAREN) --depth;
        }
        
        switch (token.type) {
            case TokenType::UNION:
            case TokenType::INTERSECT:
            case TokenType::EXCEPT:
            case TokenType::ORDER:
            case TokenType::LIMIT:
            case TokenType::OFFSET:
            case TokenType::FETCH:
                return true;
            default:
                return false;
        }
    } catch (const ParseException&) {
        // A word that can't be read: the parse proper reports it where it is
    }
    return false;
}

// The query inside a subquery's brackets, the opening one already taken.
// Refused where the clause being read takes none.
std::unique_ptr<SubqueryExpr> Parser::ParseSubquery(SubqueryExpr::Kind kind, const Token& open) {
    if (no_subquery_ != nullptr) throw ParseException(sqlstate::kFeatureNotSupported, no_subquery_, open.line, open.column);
    if (!first_subquery_) first_subquery_ = open;

    auto sub = std::make_unique<SubqueryExpr>();
    sub->kind = kind;
    sub->line = static_cast<int>(open.line);
    sub->column = static_cast<int>(open.column);
    sub->query = ParseQueryExpr();
    Expect(TokenType::RPAREN);
    ends_in_not_ = false;  // the bracket closes the operand
    return sub;
}

// Postgres's syntax error, naming the word as written
[[noreturn]] static void SyntaxErrorNear(const Token& token) {
    const std::string text = token.word.empty() ? token.value : token.word;
    throw ParseException(sqlstate::kSyntaxError, "syntax error at or near \"" + text + "\"", token.line, token.column);
}

// The same, where the text may also have run out
[[noreturn]] static void SyntaxErrorAt(const Token& token) {
    if (token.type == TokenType::END_OF_INPUT) throw ParseException(sqlstate::kSyntaxError, "syntax error at end of input", token.line, token.column);
    SyntaxErrorNear(token);
}

// True when a is written before b
static bool IsBefore(const Token& a, const Token& b) {
    return a.line != b.line ? a.line < b.line : a.column < b.column;
}

// A join the reference's planner can't plan, named by its first word written
static std::string NewJoinShape(const JoinClause& join) {
    if (join.natural) return "NATURAL JOIN";
    if (join.join_type == JoinType::RIGHT || join.join_type == JoinType::FULL || join.join_type == JoinType::CROSS) {
        return std::string(JoinTypeName(join.join_type)) + " JOIN";
    }
    if (!join.using_columns.empty()) return "USING";
    return "";
}

static void RefuseNewJoins(const QueryStatement& query);

// Refuses the first such join in written order, at its first keyword
static void RefuseNewJoins(const SelectStatement& select) {
    for (const TableRef& ref : select.from_clause) {
        if (ref.query) RefuseNewJoins(*ref.query);
    }
    for (const JoinClause& join : select.joins) {
        const std::string shape = NewJoinShape(join);
        if (!shape.empty()) {
            throw ParseException(sqlstate::kFeatureNotSupported, shape + " isn't supported yet", static_cast<size_t>(join.line), static_cast<size_t>(join.column));
        }
        if (join.right_table.query) RefuseNewJoins(*join.right_table.query);
    }
}

static void RefuseNewJoins(const QueryStatement& query) {
    for (const CommonTableExpr& cte : query.with) RefuseNewJoins(*cte.query);
    const QueryBody& body = *query.body;
    if (body.kind == QueryBody::Kind::SELECT) RefuseNewJoins(*body.select);
    if (body.kind == QueryBody::Kind::SET_OP) {
        RefuseNewJoins(*body.set_op.left);
        RefuseNewJoins(*body.set_op.right);
    }
}


// WITH first, then the body's kind
std::unique_ptr<SelectStatement> SingleSelect(std::unique_ptr<QueryStatement> query) {
    const auto refuse = [](const std::string& shape) {
        throw DatabaseException(sqlstate::kFeatureNotSupported, shape + " isn't supported yet");
    };
    if (!query->with.empty()) refuse("WITH");

    // A set operation is named by its outermost operator
    QueryBody& body = *query->body;
    if (body.kind == QueryBody::Kind::SET_OP) refuse(SetOpName(body.set_op.kind));
    if (body.kind == QueryBody::Kind::VALUES) refuse("VALUES");

    // RIGHT, FULL, CROSS, USING and NATURAL joins stay out of the reference
    RefuseNewJoins(*body.select);
    return std::move(body.select);
}

// The reference's planner plans no subquery in an expression and no window:
// the first one written is refused
std::unique_ptr<SelectStatement> Parser::Parse() {
    auto query = ParseQuery();
    if (first_window_ && (!first_subquery_ || IsBefore(*first_window_, *first_subquery_))) {
        throw ParseException(sqlstate::kFeatureNotSupported, "window functions aren't supported yet", first_window_->line, first_window_->column);
    }
    if (first_subquery_) RefuseSubquery(*first_subquery_);
    return SingleSelect(std::move(query));
}

std::unique_ptr<QueryStatement> Parser::ParseQuery() {
    Advance();
    auto query = ParseQueryExpr();

    if (current_token_.type != TokenType::END_OF_INPUT) {
        Expect(TokenType::SEMICOLON);
    }
    return query;
}

// [WITH ...] then set operations over SELECTs, VALUES lists and bracketed
// queries, then ORDER BY and paging over the whole
std::unique_ptr<QueryStatement> Parser::ParseQueryExpr() {
    const Token with_at = current_token_;
    std::vector<CommonTableExpr> with;
    if (current_token_.type == TokenType::WITH) with = ParseWith();

    auto query = ParseSetOperations();
    QueryTail tail = ParseTail();

    // A branch with its own ORDER BY or paging needs brackets
    if (IsSetOperation(current_token_.type)) FailAtCurrent();

    AttachTail(*query, std::move(tail), std::move(with), with_at);
    return query;
}

// WITH name [(columns)] AS [[NOT] MATERIALIZED] (query), ...
std::vector<CommonTableExpr> Parser::ParseWith() {
    const Token with = current_token_;
    Expect(TokenType::WITH);

    // RECURSIVE is a keyword here unless it names the first query,
    // as in WITH recursive AS (...)
    if (current_token_.type == TokenType::RECURSIVE) {
        const TokenType next = lexer_.PeekToken().type;
        if (next != TokenType::AS && next != TokenType::LPAREN) {
            throw ParseException(sqlstate::kFeatureNotSupported, "WITH RECURSIVE isn't supported yet", with.line, with.column);
        }
    }

    std::vector<CommonTableExpr> ctes;
    do {
        CommonTableExpr cte;
        cte.name = ExpectName();
        if (Match(TokenType::LPAREN)) {
            do {
                cte.columns.push_back(ExpectName());
            } while (Match(TokenType::COMMA));
            Expect(TokenType::RPAREN);
        }

        Expect(TokenType::AS);
        if (Match(TokenType::MATERIALIZED)) {
            cte.materialized = true;
        } else if (Match(TokenType::NOT)) {
            Expect(TokenType::MATERIALIZED);
            cte.materialized = false;
        }

        Expect(TokenType::LPAREN);
        cte.query = ParseQueryExpr();
        Expect(TokenType::RPAREN);
        ctes.push_back(std::move(cte));
    } while (Match(TokenType::COMMA));

    return ctes;
}

// One set operation of two queries; ALL keeps duplicates, DISTINCT is the default
static std::unique_ptr<QueryStatement> MakeSetOp(SetOpKind kind, bool all, std::unique_ptr<QueryStatement> left, std::unique_ptr<QueryStatement> right) {
    auto query = std::make_unique<QueryStatement>();
    query->body = std::make_unique<QueryBody>();
    query->body->kind = QueryBody::Kind::SET_OP;
    query->body->set_op.kind = kind;
    query->body->set_op.all = all;
    query->body->set_op.left = std::move(left);
    query->body->set_op.right = std::move(right);
    return query;
}

// ALL or DISTINCT after a set operation; true for ALL, which keeps duplicates
bool Parser::MatchSetQuantifier() {
    if (Match(TokenType::ALL)) return true;
    (void)Match(TokenType::DISTINCT);
    return false;
}

// UNION and EXCEPT, left to right, over INTERSECT's tighter groups
std::unique_ptr<QueryStatement> Parser::ParseSetOperations() {
    auto left = ParseIntersections();

    while (current_token_.type == TokenType::UNION || current_token_.type == TokenType::EXCEPT) {
        const SetOpKind kind = current_token_.type == TokenType::UNION ? SetOpKind::UNION : SetOpKind::EXCEPT;
        Advance();
        const bool all = MatchSetQuantifier();
        auto right = ParseIntersections();
        left = MakeSetOp(kind, all, std::move(left), std::move(right));
    }

    return left;
}

// INTERSECT binds tighter than UNION and EXCEPT; it runs left to right too
std::unique_ptr<QueryStatement> Parser::ParseIntersections() {
    auto left = ParseQueryTerm();

    while (Match(TokenType::INTERSECT)) {
        const bool all = MatchSetQuantifier();
        auto right = ParseQueryTerm();
        left = MakeSetOp(SetOpKind::INTERSECT, all, std::move(left), std::move(right));
    }

    return left;
}

// A SELECT up to HAVING, a VALUES list, or a whole query in brackets
std::unique_ptr<QueryStatement> Parser::ParseQueryTerm() {
    if (Match(TokenType::LPAREN)) {
        auto query = ParseQueryExpr();
        Expect(TokenType::RPAREN);
        return query;
    }

    auto query = std::make_unique<QueryStatement>();
    query->body = std::make_unique<QueryBody>();
    if (current_token_.type == TokenType::VALUES) {
        query->body->kind = QueryBody::Kind::VALUES;
        query->body->values = ParseValues();
    } else {
        query->body->select = ParseSelectCore();
    }
    return query;
}

// VALUES (expr, ...), ... with one list per row. Rows of different lengths
// parse; whoever plans them checks, as Postgres does after reading each row
std::vector<std::vector<std::unique_ptr<Expression>>> Parser::ParseValues() {
    Expect(TokenType::VALUES);

    std::vector<std::vector<std::unique_ptr<Expression>>> rows;
    do {
        Expect(TokenType::LPAREN);
        std::vector<std::unique_ptr<Expression>> row;
        do {
            row.push_back(ParseExpression());
        } while (Match(TokenType::COMMA));
        Expect(TokenType::RPAREN);
        rows.push_back(std::move(row));
    } while (Match(TokenType::COMMA));

    return rows;
}

// ORDER BY, then LIMIT, OFFSET and FETCH in any order
Parser::QueryTail Parser::ParseTail() {
    QueryTail tail;
    if (current_token_.type == TokenType::ORDER) {
        tail.order_at = current_token_;
        tail.order_by = ParseOrderBy();
    }
    ParsePaging(tail);
    return tail;
}

// Puts ORDER BY, paging and WITH on a query; one SELECT takes the first two.
// A second clause of one kind is a syntax error, as in Postgres
void Parser::AttachTail(QueryStatement& query, QueryTail tail, std::vector<CommonTableExpr> with, const Token& with_at) {
    const auto twice = [](const std::string& clause, const Token& at) {
        throw ParseException(sqlstate::kSyntaxError, "multiple " + clause + " clauses not allowed", at.line, at.column);
    };

    // Postgres's order: ORDER BY, OFFSET, LIMIT, then WITH
    const auto attach = [&](auto& holder) {
        if (!tail.order_by.empty()) {
            if (!holder.order_by.empty()) twice("ORDER BY", tail.order_at);
            holder.order_by = std::move(tail.order_by);
        }
        if (tail.offset) {
            if (holder.offset) twice("OFFSET", tail.offset_at);
            holder.offset = std::move(tail.offset);
        }
        if (tail.limit) {
            if (holder.limit) twice("LIMIT", tail.limit_at);
            holder.limit = std::move(tail.limit);
            holder.fetch = tail.fetch;
        }
    };
    if (query.body->kind == QueryBody::Kind::SELECT) {
        attach(*query.body->select);
    } else {
        attach(query);
    }

    if (!with.empty()) {
        if (!query.with.empty()) twice("WITH", with_at);
        query.with = std::move(with);
    }
}


// SELECT [DISTINCT ...] list [FROM ...] [WHERE] [GROUP BY] [HAVING] [WINDOW];
// ORDER BY and paging belong to the query around it
std::unique_ptr<SelectStatement> Parser::ParseSelectCore() {
    Expect(TokenType::SELECT);

    auto stmt = std::make_unique<SelectStatement>();
    if (Match(TokenType::DISTINCT)) {
        if (Match(TokenType::ON)) {
            Expect(TokenType::LPAREN);
            do {
                stmt->distinct_on.push_back(ParseExpression());
            } while (Match(TokenType::COMMA));
            Expect(TokenType::RPAREN);
        } else {
            stmt->distinct = true;
        }
    } else {
        (void)Match(TokenType::ALL);  // ALL is the default
    }
    stmt->select_list = ParseSelectList();

    // FROM is optional, as in SELECT 1
    if (Match(TokenType::FROM)) {
        stmt->from_clause = ParseFromClause();
        stmt->joins = ParseJoins();
    }

    if (current_token_.type == TokenType::WHERE) {
        stmt->where_clause = ParseWhereClause();
    }
    if (current_token_.type == TokenType::GROUP) {
        stmt->group_by = ParseGroupBy();
    }
    if (current_token_.type == TokenType::HAVING) {
        stmt->having = ParseHaving();
    }
    if (current_token_.type == TokenType::WINDOW) {
        stmt->windows = ParseWindowClause();
    }

    return stmt;
}

//comma separated expressions
std::vector<SelectItem> Parser::ParseSelectList() {
    std::vector<SelectItem> items;

    do {
        SelectItem item;

        if (current_token_.type == TokenType::STAR) {
            item.expr = std::make_unique<StarExpr>();
            Advance();
        } else {
            item.expr = ParseExpression();
        }

        if (Match(TokenType::AS)) {
            item.alias = TakeAlias();
        } else if (current_token_.type == TokenType::OVER) {
            SyntaxErrorNear(current_token_);  // an alias only after AS, as in Postgres
        } else if (AtName()) {
            item.alias = ExpectName();
        }

        items.push_back(std::move(item));
    } while (Match(TokenType::COMMA));

    return items;
}

//comma separate table refs
std::vector<TableRef> Parser::ParseFromClause() {
    std::vector<TableRef> tables;

    do {
        tables.push_back(ParseTableRef());
    } while (Match(TokenType::COMMA));

    return tables;
}

// A bracketed VALUES list with no WITH, ORDER BY or paging of its own
static bool IsValuesList(const QueryStatement& query) {
    return query.with.empty() && query.body->kind == QueryBody::Kind::VALUES && query.order_by.empty() && !query.limit && !query.offset;
}

// A table, or a bracketed query or VALUES list, then an alias,
// and after the alias maybe column names: AS x (a, b)
TableRef Parser::ParseTableRef() {
    if (current_token_.type == TokenType::LATERAL) {
        throw ParseException(sqlstate::kFeatureNotSupported, "LATERAL isn't supported yet", current_token_.line, current_token_.column);
    }

    TableRef ref;
    const Token open = current_token_;
    const bool bracketed = Match(TokenType::LPAREN);
    if (bracketed) {
        // Postgres also takes a join in brackets here; I don't yet
        if (AtBracketedJoin()) {
            throw ParseException(sqlstate::kFeatureNotSupported, "joins in brackets aren't supported yet", open.line, open.column);
        }
        ref.query = ParseQueryExpr();
        Expect(TokenType::RPAREN);
        ref.kind = IsValuesList(*ref.query) ? TableRefKind::VALUES : TableRefKind::DERIVED;
    } else {
        ref.table_name = ExpectName();
    }

    if (Match(TokenType::AS)) {
        ref.alias = TakeAlias();
    } else if (AtName()) {
        ref.alias = ExpectName();
    }

    if (ref.alias && Match(TokenType::LPAREN)) {
        do {
            ref.column_aliases.push_back(ExpectName());
        } while (Match(TokenType::COMMA));
        Expect(TokenType::RPAREN);
    }
    return ref;
}


// The words a join can start with.
static bool StartsJoin(TokenType type) {
    return type == TokenType::JOIN || type == TokenType::INNER || type == TokenType::LEFT || type == TokenType::RIGHT || type == TokenType::FULL || type == TokenType::CROSS || type == TokenType::NATURAL;
}

// [NATURAL] [INNER | LEFT | RIGHT | FULL [OUTER]] JOIN item ON expr | USING (names),
// or CROSS JOIN item. NATURAL and CROSS joins take neither ON nor USING.
std::vector<JoinClause> Parser::ParseJoins() {
    std::vector<JoinClause> joins;

    while (StartsJoin(current_token_.type)) {
        JoinClause join;
        join.line = static_cast<int>(current_token_.line);
        join.column = static_cast<int>(current_token_.column);

        if (Match(TokenType::CROSS)) {
            join.join_type = JoinType::CROSS;
        } else {
            join.natural = Match(TokenType::NATURAL);
            if (current_token_.type == TokenType::CROSS) SyntaxErrorNear(current_token_);
            switch (current_token_.type) {
                case TokenType::INNER:
                    Advance();
                    break;
                case TokenType::LEFT:
                case TokenType::RIGHT:
                case TokenType::FULL:
                    join.join_type = current_token_.type == TokenType::LEFT ? JoinType::LEFT : current_token_.type == TokenType::RIGHT ? JoinType::RIGHT : JoinType::FULL;
                    Advance();
                    (void)Match(TokenType::OUTER);
                    break;
                default:
                    break;
            }
        }

        Expect(TokenType::JOIN);
        join.right_table = ParseTableRef();

        if (join.natural || join.join_type == JoinType::CROSS) {
            if (current_token_.type == TokenType::ON || current_token_.type == TokenType::USING) SyntaxErrorNear(current_token_);
        } else if (Match(TokenType::USING)) {
            Expect(TokenType::LPAREN);
            do {
                join.using_columns.push_back(ExpectName());
                if (current_token_.type == TokenType::DOT) SyntaxErrorNear(current_token_);
            } while (Match(TokenType::COMMA));
            Expect(TokenType::RPAREN);

            // USING (k) AS j names the join, which I don't handle yet
            if (current_token_.type == TokenType::AS) {
                throw ParseException(sqlstate::kFeatureNotSupported, "a join alias isn't supported yet", current_token_.line, current_token_.column);
            }
        } else {
            Expect(TokenType::ON);
            const bool outer = join.join_type != JoinType::INNER;
            SubqueryRefusal refusal(no_subquery_, outer ? "a subquery in an outer join's ON isn't supported yet" : no_subquery_);
            join.on_condition = ParseExpression();
        }
        joins.push_back(std::move(join));
    }

    return joins;
}


std::unique_ptr<Expression> Parser::ParseWhereClause() {
    Expect(TokenType::WHERE);
    return ParseExpression();
}


std::unique_ptr<Expression> Parser::ParseExpression(std::unique_ptr<Expression> first) {
    auto left = ParseAndExpr(std::move(first));

    while (current_token_.type == TokenType::OR) {
        Advance();

        auto right = ParseAndExpr();
        auto node = std::make_unique<BinaryOp>();

        node->op = BinaryOp::Op::OR;
        node->left = std::move(left);
        node->right = std::move(right);
        left = std::move(node);
    }

    return left;
}

std::unique_ptr<Expression> Parser::ParseAndExpr(std::unique_ptr<Expression> first) {
    auto left = ParseNot(std::move(first));

    while (current_token_.type == TokenType::AND) {
        Advance();

        auto right = ParseNot();
        auto node = std::make_unique<BinaryOp>();

        node->op = BinaryOp::Op::AND;
        node->left = std::move(left);
        node->right = std::move(right);
        left = std::move(node);
    }

    return left;
}

// NOT binds looser than IS NULL and comparisons,
// so NOT a = 1 is NOT (a = 1)
std::unique_ptr<Expression> Parser::ParseNot(std::unique_ptr<Expression> first) {
    if (first || current_token_.type != TokenType::NOT) return ParseIsNull(std::move(first));
    Advance();

    auto node = std::make_unique<UnaryOp>();
    node->op = UnaryOp::Op::NOT;
    node->operand = ParseNot();
    return node;
}

// A comparison followed by IS [NOT] NULL tests, each of which may be compared again
std::unique_ptr<Expression> Parser::ParseIsNull(std::unique_ptr<Expression> first) {
    auto expr = ParseComparison(std::move(first));

    while (Match(TokenType::IS)) {
        auto node = std::make_unique<NullTest>();
        node->negated = Match(TokenType::NOT);
        Expect(TokenType::NULL_LITERAL);
        node->operand = std::move(expr);
        ends_in_not_ = false;  // IS NULL closes its operand
        expr = ParseComparisonTail(std::move(node));
    }

    return expr;
}

// Comparisons like <, >, =, <=, >=, <>
std::unique_ptr<Expression> Parser::ParseComparison(std::unique_ptr<Expression> first) {
    return ParseComparisonTail(ParseAddSub(std::move(first)));
}

// The comparison operator a token spells, if any
static std::optional<BinaryOp::Op> ComparisonOp(TokenType type) {
    switch (type) {
        case TokenType::EQUALS:
            return BinaryOp::Op::EQ;
        case TokenType::NOT_EQUALS:
            return BinaryOp::Op::NEQ;
        case TokenType::LESS_THAN:
            return BinaryOp::Op::LT;
        case TokenType::GREATER_THAN:
            return BinaryOp::Op::GT;
        case TokenType::LESS_EQUAL:
            return BinaryOp::Op::LTE;
        case TokenType::GREATER_EQUAL:
            return BinaryOp::Op::GTE;
        default:
            return std::nullopt;
    }
}

// One comparison after an operand; BETWEEN, IN and LIKE bind tighter, as in Postgres.
// a LIKE 'x' = b is (a LIKE 'x') = b; comparisons don't chain
std::unique_ptr<Expression> Parser::ParseComparisonTail(std::unique_ptr<Expression> left) {
    left = ParseBetweenInLikeTail(std::move(left));

    const auto op = ComparisonOp(current_token_.type);
    if (!op) return left;
    Advance();

    std::unique_ptr<Expression> node;
    if (IsQuantifier(current_token_.type)) {
        node = ParseQuantified(std::move(left), *op);
    } else {
        auto bin = std::make_unique<BinaryOp>();
        bin->op = *op;
        bin->left = std::move(left);
        bin->right = ParseBetweenInLikeTail(ParseAddSub());
        node = std::move(bin);
    }

    if (ComparisonOp(current_token_.type)) FailAtCurrent();
    return node;
}

// lhs op ANY | SOME | ALL (query). A bracketed value there would be an array, which I don't have
std::unique_ptr<Expression> Parser::ParseQuantified(std::unique_ptr<Expression> lhs, BinaryOp::Op op) {
    const Token word = current_token_;
    const bool all = word.type == TokenType::ALL;
    Advance();

    const Token open = current_token_;
    Expect(TokenType::LPAREN);
    std::unique_ptr<SubqueryExpr> sub;
    if (AtSubqueryStart()) {
        sub = ParseSubquery(SubqueryExpr::Kind::ANY, open);
    } else {
        // ((query)) is still the query, as in Postgres
        auto value = ParseExpression();
        Expect(TokenType::RPAREN);
        const bool scalar = value->type == ExprType::SUBQUERY && static_cast<const SubqueryExpr&>(*value).kind == SubqueryExpr::Kind::SCALAR;
        if (!scalar) {
            throw ParseException(sqlstate::kFeatureNotSupported, std::string(all ? "ALL" : "ANY") + " over an array isn't supported yet", word.line, word.column);
        }
        sub.reset(static_cast<SubqueryExpr*>(value.release()));
    }

    sub->kind = all ? SubqueryExpr::Kind::ALL : SubqueryExpr::Kind::ANY;
    sub->op = op;
    sub->lhs = std::move(lhs);
    return sub;
}

// The [NOT] BETWEEN, IN or LIKE that may follow an operand.
// One never follows another without parentheses (Postgres takes one after an IN list)
std::unique_ptr<Expression> Parser::ParseBetweenInLikeTail(std::unique_ptr<Expression> lhs) {
    if (ends_in_not_) return lhs;

    bool negated = false;
    if (current_token_.type == TokenType::NOT) {
        const TokenType next = lexer_.PeekToken().type;
        if (next != TokenType::BETWEEN && next != TokenType::IN && next != TokenType::LIKE) return lhs;
        Advance();  // consume NOT; the peeked keyword becomes current
        negated = true;
    }

    switch (current_token_.type) {
        case TokenType::BETWEEN:
            Advance();
            return ParseBetweenTail(std::move(lhs), negated);
        case TokenType::IN:
            Advance();
            return ParseInTail(std::move(lhs), negated);
        case TokenType::LIKE:
            Advance();
            return ParseLikeTail(std::move(lhs), negated);
        default:
            return lhs;
    }
}

//parse +, -
std::unique_ptr<Expression> Parser::ParseAddSub(std::unique_ptr<Expression> first) {
    auto left = ParseMulDiv(std::move(first));

    while (current_token_.type == TokenType::PLUS || current_token_.type == TokenType::MINUS) {
        auto op = (current_token_.type == TokenType::PLUS) ? BinaryOp::Op::ADD : BinaryOp::Op::SUB;
        Advance();

        auto right = ParseMulDiv();
        auto node = std::make_unique<BinaryOp>();

        node->op = op;
        node->left = std::move(left);
        node->right = std::move(right);
        left = std::move(node);
    }

    return left;
}

//parse *, /
std::unique_ptr<Expression> Parser::ParseMulDiv(std::unique_ptr<Expression> first) {
    auto left = first ? std::move(first) : ParseUnary();

    while (current_token_.type == TokenType::STAR || current_token_.type == TokenType::SLASH) {
        auto op = (current_token_.type == TokenType::STAR) ? BinaryOp::Op::MUL : BinaryOp::Op::DIV;
        Advance();

        auto right = ParseUnary();
        auto node = std::make_unique<BinaryOp>();

        node->op = op;
        node->left = std::move(left);
        node->right = std::move(right);
        left = std::move(node);
    }

    return left;
}

//parse unary minus, and a NOT after an operator, as in a = NOT b
std::unique_ptr<Expression> Parser::ParseUnary() {
    if (current_token_.type == TokenType::NOT) {
        Advance();

        auto node = std::make_unique<UnaryOp>();
        node->op = UnaryOp::Op::NOT;
        node->operand = ParseNot();
        ends_in_not_ = true;
        return node;
    }

    if (current_token_.type == TokenType::MINUS) {
        Advance();

        auto operand = ParseUnary();
        auto node = std::make_unique<UnaryOp>();

        node->op = UnaryOp::Op::NEGATE;
        node->operand = std::move(operand);
        return node;
    }

    auto primary = ParsePrimary();
    ends_in_not_ = false;
    return primary;
}


static bool IsAggregateFunc(TokenType type) {
    return type == TokenType::COUNT || type == TokenType::SUM || type == TokenType::AVG   || type == TokenType::MIN || type == TokenType::MAX;
}

static Aggregate::Func ToAggregateFunc(TokenType type) {
    switch (type) {
        case TokenType::COUNT: 
            return Aggregate::Func::COUNT;
        case TokenType::SUM:   
            return Aggregate::Func::SUM;
        case TokenType::AVG:   
            return Aggregate::Func::AVG;
        case TokenType::MIN:   
            return Aggregate::Func::MIN;
        case TokenType::MAX:   
            return Aggregate::Func::MAX;
        default: 
            throw DatabaseException(sqlstate::kInternalError, "Not an aggregate function");
    }
}

static std::string Lowered(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text;
}

// The window function with this name in any case, if there's one
static std::optional<WindowFunc> ToWindowFunc(const std::string& name) {
    const std::string lower = Lowered(name);
    for (const WindowFunc func : {WindowFunc::ROW_NUMBER, WindowFunc::RANK, WindowFunc::DENSE_RANK, WindowFunc::PERCENT_RANK, WindowFunc::CUME_DIST, WindowFunc::NTILE, WindowFunc::LAG, WindowFunc::LEAD, WindowFunc::FIRST_VALUE, WindowFunc::LAST_VALUE, WindowFunc::NTH_VALUE}) {
        if (lower == WindowFuncName(func)) return func;
    }
    return std::nullopt;
}

// ROWS, RANGE or GROUPS, which start a frame
static bool StartsFrame(TokenType type) {
    return type == TokenType::ROWS || type == TokenType::RANGE || type == TokenType::GROUPS;
}

// Remembers the first window written: an aggregate's is known only at its OVER,
// after any window or subquery in its argument
void Parser::NoteWindow(const Token& at) {
    if (!first_window_ || IsBefore(at, *first_window_)) first_window_ = at;
}

// A call placed at its function's name, with nothing read into it yet
std::unique_ptr<WindowCall> Parser::StartWindowCall(WindowFunc func, const Token& name) {
    auto call = std::make_unique<WindowCall>();
    call->func = func;
    call->line = static_cast<int>(name.line);
    call->column = static_cast<int>(name.column);
    return call;
}

// Inside an aggregate's brackets: true when OVER follows the closing one.
// Reads ahead on a copy of the lexer, so only a list no plain aggregate takes asks
bool Parser::AtWindowedCall() {
    try {
        Lexer ahead = lexer_;
        size_t depth = 1;
        for (Token token = current_token_; token.type != TokenType::END_OF_INPUT; token = ahead.NextToken()) {
            if (token.type == TokenType::LPAREN) ++depth;
            if (token.type == TokenType::RPAREN && --depth == 0) return ahead.NextToken().type == TokenType::OVER;
        }
    } catch (const ParseException&) {
        // A word that can't be read: the parse proper reports it where it is
    }
    return false;
}

// A window function's brackets, then its OVER if there's one. Which arguments
// it takes, and that OVER must be there, are checked once names resolve
std::unique_ptr<Expression> Parser::ParseWindowFunction(WindowFunc func, const Token& name) {
    NoteWindow(name);
    auto call = StartWindowCall(func, name);
    Expect(TokenType::LPAREN);
    
    if (Match(TokenType::STAR)) {
        call->star = true;
    } else if (current_token_.type != TokenType::RPAREN) {
        call->distinct = Match(TokenType::DISTINCT);
        if (!call->distinct) (void)Match(TokenType::ALL);
        do {
            call->args.push_back(ParseExpression());
        } while (Match(TokenType::COMMA));
    }
    Expect(TokenType::RPAREN);

    if (current_token_.type == TokenType::OVER) ParseOver(*call);
    return call;
}

// COUNT, SUM, AVG, MIN or MAX, a window call when OVER follows. Over a window it may list
// nothing, several arguments or a star, refused once names resolve; else it fails here
std::unique_ptr<Expression> Parser::ParseAggregate() {
    const Token name = current_token_;
    const Aggregate::Func func = ToAggregateFunc(name.type);
    auto call = StartWindowCall(WindowFunc::AGGREGATE, name);
    call->aggregate = func;
    Advance();
    Expect(TokenType::LPAREN);

    if (current_token_.type == TokenType::STAR) {
        // As in Postgres: SUM(*) asks for a SUM with no argument
        if (func != Aggregate::Func::COUNT && !AtWindowedCall()) {
            throw ParseException(sqlstate::kUndefinedFunction, "function " + Lowered(name.value) + "() does not exist", name.line, name.column);
        }
        Advance();
        call->star = true;
    } else if (current_token_.type != TokenType::RPAREN || !AtWindowedCall()) {
        call->distinct = Match(TokenType::DISTINCT);
        if (!call->distinct) (void)Match(TokenType::ALL);  // agg(ALL x) is agg(x)
        call->args.push_back(ParseExpression());
        const bool several = current_token_.type == TokenType::COMMA && AtWindowedCall();
        while (several && Match(TokenType::COMMA)) call->args.push_back(ParseExpression());
    }
    Expect(TokenType::RPAREN);

    if (current_token_.type == TokenType::OVER) {
        NoteWindow(name);
        ParseOver(*call);
        return call;
    }
    auto node = std::make_unique<Aggregate>();
    node->func = func;
    node->distinct = call->distinct;
    if (!call->args.empty()) node->arg = std::move(call->args.front());
    return node;
}

// OVER w, or OVER (...). A window's name reads the same in any case, as Postgres folds it
void Parser::ParseOver(WindowCall& call) {
    Expect(TokenType::OVER);
    call.has_over = true;
    if (AtName()) {
        call.window = Lowered(ExpectName());
    } else {
        call.def = ParseWindowDef();
    }
}

// ([w] [PARTITION BY ...] [ORDER BY ...]), as OVER and the WINDOW clause take it
WindowDef Parser::ParseWindowDef() {
    if (!Match(TokenType::LPAREN)) SyntaxErrorAt(current_token_);

    // In here PARTITION and a frame's words start a clause, so none names a window
    WindowDef def;
    if (AtName() && current_token_.type != TokenType::PARTITION && !StartsFrame(current_token_.type)) def.base = Lowered(ExpectName());

    if (Match(TokenType::PARTITION)) {
        if (!Match(TokenType::BY)) SyntaxErrorAt(current_token_);
        do {
            def.partition_by.push_back(ParseExpression());
        } while (Match(TokenType::COMMA));
    }
    if (current_token_.type == TokenType::ORDER) def.order_by = ParseOrderBy();

    if (StartsFrame(current_token_.type)) {
        const Token frame = current_token_;
        Advance();
        // Alone the word is no frame, as in OVER (rows)
        const TokenType next = current_token_.type;
        if (next == TokenType::RPAREN || next == TokenType::ORDER || next == TokenType::END_OF_INPUT) SyntaxErrorAt(current_token_);
        throw ParseException(sqlstate::kFeatureNotSupported, "a window frame isn't supported yet", frame.line, frame.column);
    }
    if (!Match(TokenType::RPAREN)) SyntaxErrorAt(current_token_);
    return def;
}

// WINDOW w AS (...), ...
std::vector<NamedWindow> Parser::ParseWindowClause() {
    NoteWindow(current_token_);
    Expect(TokenType::WINDOW);

    std::vector<NamedWindow> windows;
    do {
        NamedWindow window;
        window.name = Lowered(ExpectName());
        Expect(TokenType::AS);
        window.def = ParseWindowDef();
        windows.push_back(std::move(window));
    } while (Match(TokenType::COMMA));
    return windows;
}

//parse literals, parens, aggs, col refs, DATE
std::unique_ptr<Expression> Parser::ParsePrimary() {
    //int literal
    if (current_token_.type == TokenType::INTEGER_LITERAL) {
        auto node = std::make_unique<Literal>();

        try {
            node->value = Value(static_cast<int32_t>(std::stoi(current_token_.value)));
        } catch (const std::out_of_range&) {
            throw ParseException(sqlstate::kNumericValueOutOfRange, "Integer literal out of range: " + current_token_.value, current_token_.line, current_token_.column);
        }

        Advance();
        return node;
    }

    // Float literal
    if (current_token_.type == TokenType::FLOAT_LITERAL) {
        auto node = std::make_unique<Literal>();

        try {
            node->value = Value(std::stod(current_token_.value));
        } catch (const std::out_of_range&) {
            throw ParseException(sqlstate::kNumericValueOutOfRange, "Float literal out of range: " + current_token_.value, current_token_.line, current_token_.column);
        }
        node->text = current_token_.value;
        
        Advance();
        return node;
    }

    // NULL: a Literal holding Value(), with no written text
    if (current_token_.type == TokenType::NULL_LITERAL) {
        Advance();
        return std::make_unique<Literal>();
    }

    // TRUE and FALSE: INTEGER 1 and 0, as predicates give them, marked by their text
    if (current_token_.type == TokenType::TRUE_LITERAL || current_token_.type == TokenType::FALSE_LITERAL) {
        const bool truth = current_token_.type == TokenType::TRUE_LITERAL;
        auto node = std::make_unique<Literal>();
        node->value = Value(static_cast<int32_t>(truth ? 1 : 0));
        node->text = truth ? "true" : "false";
        Advance();
        return node;
    }

    // String literal
    if (current_token_.type == TokenType::STRING_LITERAL) {
        auto node = std::make_unique<Literal>();
        node->value = Value(current_token_.value);
        Advance();
        return node;
    }

    // DATE 'YYYY-MM-DD' -> date literal -> string literal
    if (current_token_.type == TokenType::DATE_LITERAL) {
        Advance();

        if (current_token_.type != TokenType::STRING_LITERAL) {
            throw ParseException(sqlstate::kSyntaxError, "Expected date string after DATE keyword", current_token_.line, current_token_.column);
        }

        auto node = std::make_unique<Literal>();
        node->value = Value::FromString(TypeId::DATE, current_token_.value);
        Advance();
        return node;
    }

    // stuff in paranthetsis: a subquery, or an expression
    if (current_token_.type == TokenType::LPAREN) {
        const Token open = current_token_;
        Advance();
        if (AtSubqueryStart()) return ParseSubquery(SubqueryExpr::Kind::SCALAR, open);
        auto expr = ParseExpression();
        if (current_token_.type == TokenType::COMMA) {
            throw ParseException(sqlstate::kFeatureNotSupported, "a row constructor isn't supported yet", open.line, open.column);
        }
        Expect(TokenType::RPAREN);
        return expr;
    }

    // EXISTS (query); a bare exists is a name, as in Postgres
    if (current_token_.type == TokenType::EXISTS && lexer_.PeekToken().type == TokenType::LPAREN) {
        Advance();
        const Token open = current_token_;
        Advance();
        if (!AtQueryStart() && current_token_.type != TokenType::LPAREN) SyntaxErrorNear(current_token_);
        return ParseSubquery(SubqueryExpr::Kind::EXISTS, open);
    }

    // CASE WHEN <cond> THEN <result> [WHEN <cond> THEN <result> ...]
    // [ELSE <result>] END
    if (current_token_.type == TokenType::CASE) {
        Advance();  // consume CASE
        auto case_expr = std::make_unique<CaseExpression>();

        while (current_token_.type == TokenType::WHEN) {
            Advance();  // consume WHEN
            auto condition = ParseExpression();
            Expect(TokenType::THEN);
            auto result = ParseExpression();
            case_expr->when_clauses.emplace_back(
                std::move(condition), std::move(result));
        }

        if (case_expr->when_clauses.empty()) {
            throw ParseException(sqlstate::kSyntaxError,
                "CASE expression requires at least one WHEN clause",
                current_token_.line, current_token_.column);
        }

        if (Match(TokenType::ELSE)) {
            case_expr->else_clause = ParseExpression();
        }

        Expect(TokenType::END);
        return case_expr;
    }

    if (IsAggregateFunc(current_token_.type)) return ParseAggregate();

    // col ref, identifier or table.column, or a window function's name before a bracket
    if (AtName()) {
        const Token word = current_token_;
        std::string name = ExpectName();
        if (current_token_.type == TokenType::LPAREN) {
            if (const auto func = ToWindowFunc(name)) return ParseWindowFunction(*func, word);
        }

        if (current_token_.type == TokenType::DOT) {
            Advance();

            // t.* lists one FROM item's columns
            if (current_token_.type == TokenType::STAR) {
                Advance();
                auto star = std::make_unique<StarExpr>();
                star->table = name;
                return star;
            }

            auto node = std::make_unique<ColumnRef>();
            node->table_name = name;
            node->column_name = ExpectLabel();
            return node;
        }

        auto node = std::make_unique<ColumnRef>();
        node->column_name = name;
        return node;
    }

    // A bare star stands only as a whole select item or in COUNT(*)
    FailAtCurrent();
}

//parse group by expressions
std::vector<std::unique_ptr<Expression>> Parser::ParseGroupBy() {
    Expect(TokenType::GROUP);
    Expect(TokenType::BY);

    SubqueryRefusal refusal(no_subquery_, "a subquery in GROUP BY isn't supported yet");
    std::vector<std::unique_ptr<Expression>> exprs;
    do {
        exprs.push_back(ParseExpression());
    } while (Match(TokenType::COMMA));

    return exprs;
}

//parse having clause
std::unique_ptr<Expression> Parser::ParseHaving() {
    Expect(TokenType::HAVING);
    return ParseExpression();
}

//parse order by express
std::vector<OrderByItem> Parser::ParseOrderBy() {
    Expect(TokenType::ORDER);
    Expect(TokenType::BY);

    std::vector<OrderByItem> items;

    do {
        OrderByItem item;
        item.expr = ParseExpression();
        item.ascending = true;

        if (current_token_.type == TokenType::ASC) {
            Advance();
        } else if (current_token_.type == TokenType::DESC) {
            item.ascending = false;
            Advance();
        }

        if (Match(TokenType::NULLS)) {
            if (Match(TokenType::FIRST)) {
                item.nulls_first = true;
            } else if (Match(TokenType::LAST)) {
                item.nulls_first = false;
            } else {
                FailAtCurrent();
            }
        }

        items.push_back(std::move(item));
    } while (Match(TokenType::COMMA));

    return items;
}

// LIMIT, OFFSET and FETCH: at most one limit and one offset, in either order
void Parser::ParsePaging(QueryTail& tail) {
    while (true) {
        switch (current_token_.type) {
            case TokenType::LIMIT:
            case TokenType::FETCH: {
                if (tail.limit) FailAtCurrent();
                tail.limit_at = current_token_;
                tail.fetch = current_token_.type == TokenType::FETCH;
                SubqueryRefusal refusal(no_subquery_, tail.fetch ? "a subquery in FETCH isn't supported yet" : "a subquery in LIMIT isn't supported yet");
                tail.limit = tail.fetch ? ParseFetch() : ParseLimit();
                break;
            }
            case TokenType::OFFSET: {
                if (tail.offset) FailAtCurrent();
                tail.offset_at = current_token_;
                SubqueryRefusal refusal(no_subquery_, "a subquery in OFFSET isn't supported yet");
                tail.offset = ParseOffset();
                break;
            }
            default:
                return;
        }
    }
}

// LIMIT n or ALL, which is a NULL literal. A leading integer, signed or not,
// is read as 64 bits, so LIMIT takes any count it took before
std::unique_ptr<Expression> Parser::ParseLimit() {
    Expect(TokenType::LIMIT);
    if (Match(TokenType::ALL)) return std::make_unique<Literal>();
    const bool count_first = current_token_.type == TokenType::INTEGER_LITERAL || (current_token_.type == TokenType::MINUS && lexer_.PeekToken().type == TokenType::INTEGER_LITERAL);
    if (!count_first) return ParseExpression();
    return ParseExpression(ParseFetchValue());
}

// OFFSET n [ROW | ROWS]. As in Postgres,
// only a lone value comes before ROW or ROWS
std::unique_ptr<Expression> Parser::ParseOffset() {
    Expect(TokenType::OFFSET);
    const bool lone_start = current_token_.type != TokenType::NOT && (current_token_.type != TokenType::MINUS || IsNumber(lexer_.PeekToken().type));
    if (!lone_start) return ParseExpression();

    auto value = ParseFetchValue();
    if (MatchRowOrRows()) return value;

    value = ParseExpression(std::move(value));
    if (current_token_.type == TokenType::ROW || current_token_.type == TokenType::ROWS) FailAtCurrent();
    return value;
}

// FETCH {FIRST | NEXT} [n] {ROW | ROWS} ONLY,
// with one row when n is left out
std::unique_ptr<Expression> Parser::ParseFetch() {
    Expect(TokenType::FETCH);
    if (!Match(TokenType::FIRST) && !Match(TokenType::NEXT)) FailAtCurrent();

    std::unique_ptr<Expression> count;
    const TokenType next = lexer_.PeekToken().type;
    const bool at_rows = current_token_.type == TokenType::ROW || current_token_.type == TokenType::ROWS;
    if (at_rows && next != TokenType::ROW && next != TokenType::ROWS) {
        auto one = std::make_unique<Literal>();
        one->value = Value(int32_t{1});
        count = std::move(one);
    } else {
        count = ParseFetchValue();
    }
    if (!MatchRowOrRows()) FailAtCurrent();

    if (current_token_.type == TokenType::WITH) {
        const Token with = current_token_;
        Advance();
        Expect(TokenType::TIES);
        throw ParseException(sqlstate::kFeatureNotSupported, "WITH TIES isn't supported yet", with.line, with.column);
    }
    Expect(TokenType::ONLY);
    return count;
}

// A FETCH count, or a value before ROW or ROWS: a primary or signed number.
// Its integer is read as 64 bits, as a LIMIT's is
std::unique_ptr<Expression> Parser::ParseFetchValue() {
    const auto primary = [this] { return current_token_.type == TokenType::INTEGER_LITERAL ? ParseCountInteger() : ParsePrimary(); };
    std::unique_ptr<Expression> value;
    if (Match(TokenType::MINUS)) {
        if (!IsNumber(current_token_.type)) FailAtCurrent();
        auto negate = std::make_unique<UnaryOp>();
        negate->op = UnaryOp::Op::NEGATE;
        negate->operand = primary();
        value = std::move(negate);
    } else {
        value = primary();
    }
    ends_in_not_ = false;
    return value;
}

// An integer as a row count: INTEGER in 32 bits, else BIGINT. Past 64 bits
// it's a decimal of its digits, which the planner refuses, as Postgres does
std::unique_ptr<Expression> Parser::ParseCountInteger() {
    auto literal = std::make_unique<Literal>();
    const std::string& digits = current_token_.value;
    try {
        const int64_t count = std::stoll(digits);
        literal->value = count <= std::numeric_limits<int32_t>::max() ? Value(static_cast<int32_t>(count)) : Value(count);
    } catch (const std::out_of_range&) {
        literal->value = Value(std::strtod(digits.c_str(), nullptr));
        literal->text = digits;
    }
    Advance();
    return literal;
}

// Takes ROW or ROWS, which mean the same
bool Parser::MatchRowOrRows() {
    return Match(TokenType::ROW) || Match(TokenType::ROWS);
}

// Desugar `lhs BETWEEN low AND high` into `(lhs >= low) AND (lhs <= high)`.
// `low` / `high` are parsed via ParseAddSub so the BETWEEN's required AND
// is not greedily swallowed when the surrounding expression is an AND chain.
std::unique_ptr<Expression> Parser::ParseBetweenTail(std::unique_ptr<Expression> lhs, bool negated) {
    auto low = ParseAddSub();
    Expect(TokenType::AND);
    auto high = ParseAddSub();

    auto gte = std::make_unique<BinaryOp>();
    gte->op = BinaryOp::Op::GTE;
    gte->left = lhs->Clone();
    gte->right = std::move(low);

    auto lte = std::make_unique<BinaryOp>();
    lte->op = BinaryOp::Op::LTE;
    lte->left = std::move(lhs);
    lte->right = std::move(high);

    auto and_node = std::make_unique<BinaryOp>();
    and_node->op = BinaryOp::Op::AND;
    and_node->left = std::move(gte);
    and_node->right = std::move(lte);

    if (negated) {
        auto not_node = std::make_unique<UnaryOp>();
        not_node->op = UnaryOp::Op::NOT;
        not_node->operand = std::move(and_node);
        return not_node;
    }
    return and_node;
}

// lhs [NOT] IN (query), or lhs [NOT] IN (values) as a chain of comparisons
std::unique_ptr<Expression> Parser::ParseInTail(std::unique_ptr<Expression> lhs, bool negated) {
    // NOT IN is a NOT over IN
    const auto in_query = [&](std::unique_ptr<SubqueryExpr> sub) -> std::unique_ptr<Expression> {
        sub->kind = SubqueryExpr::Kind::IN;
        sub->op = BinaryOp::Op::EQ;
        sub->lhs = std::move(lhs);
        if (!negated) return sub;
        auto not_node = std::make_unique<UnaryOp>();
        not_node->op = UnaryOp::Op::NOT;
        not_node->operand = std::move(sub);
        return not_node;
    };

    const Token open = current_token_;
    Expect(TokenType::LPAREN);
    if (AtSubqueryStart()) return in_query(ParseSubquery(SubqueryExpr::Kind::IN, open));

    std::vector<std::unique_ptr<Expression>> values;
    values.push_back(ParseAddSub());
    while (Match(TokenType::COMMA)) {
        values.push_back(ParseAddSub());
    }
    Expect(TokenType::RPAREN);

    // A lone bracketed query is the IN's query, as in Postgres: a IN ((SELECT ...))
    if (values.size() == 1 && values.front()->type == ExprType::SUBQUERY) {
        auto* sub = static_cast<SubqueryExpr*>(values.front().get());
        if (sub->kind == SubqueryExpr::Kind::SCALAR) {
            (void)values.front().release();
            return in_query(std::unique_ptr<SubqueryExpr>(sub));
        }
    }

    const BinaryOp::Op leaf = negated ? BinaryOp::Op::NEQ : BinaryOp::Op::EQ;
    const BinaryOp::Op glue = negated ? BinaryOp::Op::AND : BinaryOp::Op::OR;

    // Right-associative chain: leaf(lhs, v_last) glue (leaf(lhs, ...) glue (...))
    auto result = std::make_unique<BinaryOp>();
    result->op = leaf;
    result->left = lhs->Clone();
    result->right = std::move(values.back());
    values.pop_back();

    while (!values.empty()) {
        auto next = std::make_unique<BinaryOp>();
        next->op = leaf;
        next->left = lhs->Clone();
        next->right = std::move(values.back());
        values.pop_back();

        auto combined = std::make_unique<BinaryOp>();
        combined->op = glue;
        combined->left = std::move(next);
        combined->right = std::move(result);
        result = std::move(combined);
    }
    // `lhs` is cloned once per IN value; the original is never moved and is
    // destroyed via RAII when this function returns.
    return result;
}

std::unique_ptr<Expression> Parser::ParseLikeTail(std::unique_ptr<Expression> lhs, bool negated) {
    if (IsQuantifier(current_token_.type)) {
        throw ParseException(sqlstate::kFeatureNotSupported, "LIKE ANY isn't supported yet", current_token_.line, current_token_.column);
    }
    auto pattern = ParseAddSub();

    auto like = std::make_unique<BinaryOp>();
    like->op = BinaryOp::Op::LIKE;
    like->left = std::move(lhs);
    like->right = std::move(pattern);

    if (negated) {
        auto not_node = std::make_unique<UnaryOp>();
        not_node->op = UnaryOp::Op::NOT;
        not_node->operand = std::move(like);
        return not_node;
    }
    return like;
}

}  // namespace shilmandb
