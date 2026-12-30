#pragma once
#include "parser/lexer.hpp"
#include "parser/ast.hpp"
#include "parser/token.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shilmandb {

// The one SELECT a query is, when it has no WITH. WITH, set operations
// and VALUES are refused (0A000), since one SELECT can't hold them
[[nodiscard]] std::unique_ptr<SelectStatement> SingleSelect(std::unique_ptr<QueryStatement> query);

class Parser {
public:
    explicit Parser(const std::string& sql);

    // One SELECT, bracketed or not; other queries are refused as SingleSelect refuses them
    [[nodiscard]] std::unique_ptr<SelectStatement> Parse();
    // Any query: WITH, set operations, VALUES, and subqueries in FROM
    [[nodiscard]] std::unique_ptr<QueryStatement> ParseQuery();

private:
    // ORDER BY and paging written after a query, with each clause's keyword for errors
    struct QueryTail {
        std::vector<OrderByItem> order_by;
        std::unique_ptr<Expression> limit;
        bool fetch{false};
        std::unique_ptr<Expression> offset;
        Token order_at{};
        Token limit_at{};
        Token offset_at{};
    };

    Lexer lexer_;
    Token current_token_;
    // The operand just parsed ends in a NOT, which took the rest of its comparison
    bool ends_in_not_{false};
    // While set, a subquery is refused with this text (paging, GROUP BY, an outer join's ON)
    const char* no_subquery_{nullptr};
    // The first subquery's opening bracket, which Parse() refuses
    std::optional<Token> first_subquery_;
    // The first window call's name or WINDOW clause, which Parse() refuses too
    std::optional<Token> first_window_;

    void Advance();
    void Expect(TokenType type);
    [[nodiscard]] bool Match(TokenType type);
    [[nodiscard]] bool AtName() const;
    [[nodiscard]] std::string ExpectName();
    [[nodiscard]] std::string ExpectLabel();
    [[nodiscard]] std::string TakeAlias();
    [[noreturn]] void FailAtCurrent() const;
    [[nodiscard]] bool AtQueryStart();
    [[nodiscard]] bool AtBracketedJoin();
    [[nodiscard]] bool AtSubqueryStart();
    [[nodiscard]] std::unique_ptr<SubqueryExpr> ParseSubquery(SubqueryExpr::Kind kind, const Token& open);
    [[nodiscard]] std::unique_ptr<Expression> ParseQuantified(std::unique_ptr<Expression> lhs, BinaryOp::Op op);

    [[nodiscard]] std::unique_ptr<QueryStatement> ParseQueryExpr();
    [[nodiscard]] std::vector<CommonTableExpr> ParseWith();
    [[nodiscard]] std::unique_ptr<QueryStatement> ParseSetOperations();
    [[nodiscard]] std::unique_ptr<QueryStatement> ParseIntersections();
    [[nodiscard]] bool MatchSetQuantifier();
    [[nodiscard]] std::unique_ptr<QueryStatement> ParseQueryTerm();
    [[nodiscard]] std::vector<std::vector<std::unique_ptr<Expression>>> ParseValues();
    [[nodiscard]] QueryTail ParseTail();
    static void AttachTail(QueryStatement& query, QueryTail tail, std::vector<CommonTableExpr> with, const Token& with_at);

    [[nodiscard]] std::unique_ptr<SelectStatement> ParseSelectCore();
    [[nodiscard]] std::vector<SelectItem> ParseSelectList();
    [[nodiscard]] std::vector<TableRef> ParseFromClause();
    [[nodiscard]] TableRef ParseTableRef();
    [[nodiscard]] std::vector<JoinClause> ParseJoins();

    [[nodiscard]] std::unique_ptr<Expression> ParseWhereClause();
    // Each level below can resume from an operand already parsed, passed as first
    [[nodiscard]] std::unique_ptr<Expression> ParseExpression(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseAndExpr(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseNot(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseIsNull(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseComparison(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseComparisonTail(std::unique_ptr<Expression> left);
    [[nodiscard]] std::unique_ptr<Expression> ParseBetweenInLikeTail(std::unique_ptr<Expression> lhs);
    [[nodiscard]] std::unique_ptr<Expression> ParseBetweenTail(std::unique_ptr<Expression> lhs, bool negated);
    [[nodiscard]] std::unique_ptr<Expression> ParseInTail(std::unique_ptr<Expression> lhs, bool negated);
    [[nodiscard]] std::unique_ptr<Expression> ParseLikeTail(std::unique_ptr<Expression> lhs, bool negated);

    [[nodiscard]] std::unique_ptr<Expression> ParseAddSub(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseMulDiv(std::unique_ptr<Expression> first = nullptr);
    [[nodiscard]] std::unique_ptr<Expression> ParseUnary();
    [[nodiscard]] std::unique_ptr<Expression> ParsePrimary();

    void NoteWindow(const Token& at);
    [[nodiscard]] static std::unique_ptr<WindowCall> StartWindowCall(WindowFunc func, const Token& name);
    [[nodiscard]] std::unique_ptr<Expression> ParseWindowFunction(WindowFunc func, const Token& name);
    [[nodiscard]] std::unique_ptr<Expression> ParseAggregate();
    [[nodiscard]] bool AtWindowedCall();
    void ParseOver(WindowCall& call);
    [[nodiscard]] WindowDef ParseWindowDef();
    [[nodiscard]] std::vector<NamedWindow> ParseWindowClause();
    
    [[nodiscard]] std::vector<std::unique_ptr<Expression>> ParseGroupBy();
    [[nodiscard]] std::unique_ptr<Expression> ParseHaving();
    [[nodiscard]] std::vector<OrderByItem> ParseOrderBy();
    void ParsePaging(QueryTail& tail);
    [[nodiscard]] std::unique_ptr<Expression> ParseLimit();
    [[nodiscard]] std::unique_ptr<Expression> ParseOffset();
    [[nodiscard]] std::unique_ptr<Expression> ParseFetch();
    [[nodiscard]] std::unique_ptr<Expression> ParseFetchValue();
    [[nodiscard]] std::unique_ptr<Expression> ParseCountInteger();
    [[nodiscard]] bool MatchRowOrRows();
};

}  // namespace shilmandb
