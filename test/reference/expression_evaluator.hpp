#pragma once
#include "catalog/schema.hpp"
#include "parser/ast.hpp"
#include "types/tuple.hpp"
#include "types/value.hpp"
#include <cassert>
#include <string>

namespace shilmandb::reference {

inline bool IsTruthy(const Value& v) {
    return v.type_ == TypeId::INTEGER && v.integer_ != 0;
}

inline Value MakeBool(bool b) {
    return Value(static_cast<int32_t>(b ? 1 : 0));
}

// LIKE: `_` is one byte, `%` any run, no escape.
inline bool MatchLike(const std::string& str, const std::string& pattern) {
    size_t si = 0, pi = 0;
    size_t star_p = std::string::npos, match_s = 0;

    while (si < str.size()) {
        if (pi < pattern.size() &&
            (pattern[pi] == '_' || pattern[pi] == str[si])) {
            ++si; ++pi;
        } else if (pi < pattern.size() && pattern[pi] == '%') {
            star_p = pi++;
            match_s = si;
        } else if (star_p != std::string::npos) {
            pi = star_p + 1;
            si = ++match_s;
        } else {
            return false;
        }
    }
    while (pi < pattern.size() && pattern[pi] == '%') ++pi;
    return pi == pattern.size();
}

// Evaluates expr over one row. AGGREGATE and STAR throw.
Value EvaluateExpression(const Expression* expr, const Tuple& tuple, const Schema& schema);

inline auto CombineTuples(const Tuple& left, const Schema& left_schema, const Tuple& right, const Schema& right_schema, const Schema& output_schema) -> Tuple {
    assert(output_schema.GetColumnCount() == left_schema.GetColumnCount() + right_schema.GetColumnCount() && "join output schema must be the left columns then the right columns");
    assert(output_schema.GetFixedLength() == left_schema.GetFixedLength() + right_schema.GetFixedLength() && "join output schema must be the left columns then the right columns");
    (void)output_schema;

    // Copies the two rows' bytes; no column is decoded.
    return Tuple::Concat(left, left_schema, right, right_schema);
}

}  // namespace shilmandb::reference
