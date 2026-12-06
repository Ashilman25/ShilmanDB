#pragma once
#include "parser/lexer.hpp"
#include "parser/ast.hpp"
#include "parser/token.hpp"
#include <memory>
#include <string>

namespace shilmandb {

class Parser {
public:
    explicit Parser(const std::string& sql);

    [[nodiscard]] std::unique_ptr<SelectStatement> Parse();

private:
    Lexer lexer_;
    Token current_token_;
    // The operand just parsed ends in a NOT, which took the rest of its comparison
    bool ends_in_not_{false};

    void Advance();
    void Expect(TokenType type);
    [[nodiscard]] bool Match(TokenType type);
    [[nodiscard]] bool AtName() const;
    [[nodiscard]] std::string ExpectName();
    [[nodiscard]] std::string ExpectLabel();
    [[nodiscard]] std::string TakeAlias();
    [[noreturn]] void FailAtCurrent() const;

    [[nodiscard]] std::unique_ptr<SelectStatement> ParseSelect();
    [[nodiscard]] std::vector<SelectItem> ParseSelectList();
    [[nodiscard]] std::vector<TableRef> ParseFromClause();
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
    
    [[nodiscard]] std::vector<std::unique_ptr<Expression>> ParseGroupBy();
    [[nodiscard]] std::unique_ptr<Expression> ParseHaving();
    [[nodiscard]] std::vector<OrderByItem> ParseOrderBy();
    void ParsePaging(SelectStatement& stmt);
    [[nodiscard]] std::unique_ptr<Expression> ParseLimit();
    [[nodiscard]] std::unique_ptr<Expression> ParseOffset();
    [[nodiscard]] std::unique_ptr<Expression> ParseFetch();
    [[nodiscard]] std::unique_ptr<Expression> ParseFetchValue();
    [[nodiscard]] std::unique_ptr<Expression> ParseCountInteger();
    [[nodiscard]] bool MatchRowOrRows();
};

}  // namespace shilmandb
