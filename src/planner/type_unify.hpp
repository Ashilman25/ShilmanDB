#pragma once
#include "parser/ast.hpp"
#include "types/types.hpp"
#include <string>
#include <vector>

namespace shilmandb {

// One value feeding a column typed across rows or branches, such as a VALUES cell.
struct ColumnInput {
    Expression* expr;       // a string or NULL literal here waits for the column's type
    TypeId type;            // its resolved type; INVALID when only NULL literals decide it
    std::string type_name;  // Postgres's name for that type, for the 42804 text
};

// True for a string or NULL literal: Postgres types it from its column.
[[nodiscard]] bool IsUnknownLiteral(const Expression& expr);

// Postgres's name for a type in its messages; a VARCHAR value is text.
[[nodiscard]] std::string PostgresTypeName(TypeId type);

// The column's type as Postgres picks it: unknown literals take the others' type,
// VARCHAR when all are; numbers widen; kinds that differ are 42804 in `context`.
// Then each string literal among them is read as that type (22007, 22008, 22P02, 22003).
[[nodiscard]] TypeId UnifyColumn(std::vector<ColumnInput>& inputs, const std::string& context);

// Reads a string literal as `type`, which Postgres calls type_name, with the errors above;
// as "boolean" it becomes TRUE or FALSE. A NULL, and anything else, stays as it is.
void ReadUnknownLiteral(Expression& expr, TypeId type, const std::string& type_name);

}  // namespace shilmandb
