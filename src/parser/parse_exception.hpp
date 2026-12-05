#pragma once
#include <string>

#include "common/exception.hpp"

namespace shilmandb {


// A parse error at a line and column; 42601 unless given another code.
class ParseException : public DatabaseException {

public:

    ParseException(const std::string& message, size_t line, size_t column) : ParseException(sqlstate::kSyntaxError, message, line, column) {}

    ParseException(SqlState state, const std::string& message, size_t line, size_t column) : DatabaseException(state, "Parse error at line " + std::to_string(line) + ", column " + std::to_string(column) + ": " + message), line_(line), column_(column) {}

    size_t GetLine() const {return line_;}
    size_t GetColumn() const {return column_;}

private:
    size_t line_;
    size_t column_;

};



}
