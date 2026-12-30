#pragma once
#include <string>
#include <cstddef>

namespace shilmandb {


enum class TokenType {
    // Keywords
    SELECT, FROM, WHERE, JOIN, INNER, LEFT, ON, AND, OR, NOT,
    GROUP, BY, ORDER, ASC, DESC, LIMIT, AS, HAVING, BETWEEN, IN, LIKE,
    COUNT, SUM, AVG, MIN, MAX,
    CASE, WHEN, THEN, ELSE, END,

    // Literals
    INTEGER_LITERAL, FLOAT_LITERAL, STRING_LITERAL, DATE_LITERAL,

    // Identifiers
    IDENTIFIER,

    // Operators
    EQUALS, NOT_EQUALS, LESS_THAN, GREATER_THAN, LESS_EQUAL, GREATER_EQUAL,
    PLUS, MINUS, STAR, SLASH,

    // Punctuation
    COMMA, DOT, LPAREN, RPAREN, SEMICOLON,

    // Special
    END_OF_INPUT, INVALID,

    // Later keywords, kept last so parse errors keep their token numbers
    NULL_LITERAL, IS, OUTER, RIGHT, FULL,
    DISTINCT, OFFSET, FETCH, FIRST, NEXT, ROW, ROWS, ONLY, ALL, TIES, NULLS, LAST,
    TRUE_LITERAL, FALSE_LITERAL,
    WITH, RECURSIVE, MATERIALIZED, UNION, INTERSECT, EXCEPT, VALUES,
    CROSS, NATURAL, USING, LATERAL,
    EXISTS, ANY, SOME,
    OVER, WINDOW, PARTITION, RANGE, GROUPS, UNBOUNDED, PRECEDING, FOLLOWING, CURRENT, EXCLUDE
};

// Keywords that still work as names: columns, tables and aliases
constexpr bool IsNonReservedKeyword(TokenType type) {
    switch (type) {
        case TokenType::FIRST:
        case TokenType::LAST:
        case TokenType::NEXT:
        case TokenType::ROW:
        case TokenType::ROWS:
        case TokenType::ONLY:
        case TokenType::TIES:
        case TokenType::NULLS:
        case TokenType::RECURSIVE:
        case TokenType::MATERIALIZED:
        case TokenType::VALUES:
        case TokenType::EXISTS:
        case TokenType::OVER:
        case TokenType::PARTITION:
        case TokenType::RANGE:
        case TokenType::GROUPS:
        case TokenType::UNBOUNDED:
        case TokenType::PRECEDING:
        case TokenType::FOLLOWING:
        case TokenType::CURRENT:
        case TokenType::EXCLUDE:
            return true;
        default:
            return false;
    }
}

struct Token {
    TokenType type;
    std::string value;
    size_t line;
    size_t column;
    std::string word{};  // an identifier or keyword as written, so a keyword can be a name
};


} //namespace shilmandb