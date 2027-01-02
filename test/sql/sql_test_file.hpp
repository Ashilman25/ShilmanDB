#pragma once
// The SQL harness: .test files of queries with Postgres 17's recorded rows or error codes,
// over the small tables in test/sql/fixtures/ or, when a file says so, the ones in
// test/sql/doubles/ or SF=0.01's TPC-H tables (the benchmark's 7, or all 8 with partsupp).
// bench/sql_check/record_postgres.py records them, and test/sql/README.md describes the format.
// Rows compare under the NULL oracle's rule (test/integration/null_oracle.hpp); errors compare by SQLSTATE.

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/null_oracle.hpp"
#include "types/tuple.hpp"
#include "types/value.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace shilmandb::test {

// The tables a file's cases run over, as its "tables <name>" line names them.
inline const std::string kFixtureTables = "fixtures";  // test/sql/fixtures/, when a file names none
inline const std::string kDoubleTables = "doubles";    // test/sql/doubles/: NaNs, infinities, both zeros
inline const std::string kTpchTables = "tpch_sf0.01";  // TPC-H's tables from bench/tpch_data/sf0.01/
inline const std::string kTpchAllTables = "tpch_sf0.01_all";  // the same 7 and partsupp

// One block of a .test file. A query case has rows; an error case has
// the code Postgres refused it with. A differs case pins what ShilmanDB does instead.
struct SqlCase {
    std::string file, label, sql;
    bool ordered{false};
    std::optional<std::string> error_state;
    std::optional<std::string> differs;          // "<step> <outcome>: <reason>"
    std::optional<std::string> differs_outcome;  // what the mark pins: a SQLSTATE, or "answers"
    std::vector<std::vector<std::optional<std::string>>> rows;
    int line{0};
    std::optional<uint32_t> columns;  // a query case's column count, from "---- <n>"
};

// What running a case gave: its rows, or an error with its code.
struct SqlOutcome {
    bool failed{false};
    std::string state;  // the error's SQLSTATE; empty when it carried none
    std::string message;
    std::vector<std::vector<Value>> rows;
    uint32_t columns{0};  // the result's column count
};

namespace sql_file_detail {

inline const std::string kSeparator = "----";  // then a space and the column count
inline const std::string kEmptyRow = "\\E";  // a row of one empty string

// True when text starts with prefix.
[[nodiscard]] inline bool StartsWith(const std::string& text, const std::string& prefix) {
    return text.compare(0, prefix.size(), prefix) == 0;
}

// Text that isn't empty and has no space at either end.
[[nodiscard]] inline bool GoodLabel(const std::string& text) {
    return !text.empty() && std::isspace(static_cast<unsigned char>(text.front())) == 0 &&
           std::isspace(static_cast<unsigned char>(text.back())) == 0;
}

// Five digits or capital letters, as a SQLSTATE is written.
[[nodiscard]] inline bool IsSqlState(const std::string& text) {
    return text.size() == 5 && std::all_of(text.begin(), text.end(), [](char ch) { return (ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z'); });
}

// Reads "query o|u [label]" or "error <code> [label]" into c; false when it's neither.
[[nodiscard]] inline bool ReadHeader(const std::string& line, SqlCase& c) {
    std::string rest;
    if (StartsWith(line, "query ") && line.size() >= 7 && (line[6] == 'o' || line[6] == 'u')) {
        c.ordered = line[6] == 'o';
        rest = line.substr(7);
    } else if (StartsWith(line, "error ") && line.size() >= 11) {
        const std::string code = line.substr(6, 5);
        if (!IsSqlState(code)) return false;
        c.error_state = code;
        rest = line.substr(11);
    } else {
        return false;
    }
    if (rest.empty()) return true;
    if (rest[0] != ' ' || !GoodLabel(rest.substr(1))) return false;
    c.label = rest.substr(1);
    return true;
}

// Reads "differs <step> <outcome>: <reason>" into c; false when the line is malformed.
// The outcome is the SQLSTATE ShilmanDB refuses with today, or "answers".
[[nodiscard]] inline bool ReadDiffers(const std::string& line, SqlCase& c) {
    const std::string rest = line.substr(std::string("differs ").size());
    const size_t space = rest.find(' ');
    const size_t colon = rest.find(": ");
    if (space == std::string::npos || space == 0 || colon == std::string::npos || colon < space) return false;
    if (!GoodLabel(rest.substr(colon + 2))) return false;
    for (size_t i = 0; i < space; ++i) {
        const char ch = rest[i];
        if (!(std::isalnum(static_cast<unsigned char>(ch)) != 0 || ch == '.' || ch == '-')) return false;
    }
    const std::string outcome = rest.substr(space + 1, colon - space - 1);
    if (outcome != "answers" && !IsSqlState(outcome)) return false;
    c.differs = rest;
    c.differs_outcome = outcome;
    return true;
}

// Reads "---- <n>" into c, n with no leading zero; false when malformed.
[[nodiscard]] inline bool ReadColumnCount(const std::string& line, SqlCase& c) {
    const std::string digits = line.substr(std::min(line.size(), kSeparator.size() + 1));
    if (!StartsWith(line, kSeparator + " ") || digits.empty() || digits.size() > 9) return false;
    if (digits.size() > 1 && digits[0] == '0') return false;
    for (const char ch : digits) {
        if (ch < '0' || ch > '9') return false;
    }
    c.columns = static_cast<uint32_t>(std::stoul(digits));
    return true;
}

// One row line's cells: \N is NULL, \E is one empty string.
[[nodiscard]] inline std::vector<std::optional<std::string>> ReadRow(const std::string& line, const std::string& where) {
    if (line == kEmptyRow) return {std::string()};
    std::vector<std::optional<std::string>> row;
    for (const std::string& cell : SplitOracleFields(line)) {
        if (cell == kOracleNull) {
            row.emplace_back(std::nullopt);
        } else if (cell.find('\\') != std::string::npos) {
            throw std::runtime_error(where + ": cell '" + cell + "' holds a backslash");
        } else {
            row.emplace_back(cell);
        }
    }
    return row;
}

// One block's lines (header first, first is its line number) into a case.
[[nodiscard]] inline SqlCase ReadBlock(const std::string& path, const std::vector<std::string>& lines, size_t begin, size_t end) {
    SqlCase c;
    c.file = path;
    c.line = static_cast<int>(begin + 1);
    const std::string where = path + ":" + std::to_string(begin + 1);
    if (!ReadHeader(lines[begin], c)) {
        throw std::runtime_error(where + ": a block starts with 'query o|u [label]' or 'error <SQLSTATE> [label]', not '" + lines[begin] + "'");
    }
    size_t i = begin + 1;
    if (i < end && StartsWith(lines[i], "differs")) {
        if (!StartsWith(lines[i], "differs ") || !ReadDiffers(lines[i], c)) {
            throw std::runtime_error(where + ": a differs line reads 'differs <step> <SQLSTATE or answers>: <reason>'");
        }
        if (c.error_state && c.differs_outcome == c.error_state) {
            throw std::runtime_error(where + ": the differs mark pins " + *c.error_state + ", the code Postgres refuses it with");
        }
        ++i;
    }
    std::string sql;
    for (; i < end && !StartsWith(lines[i], kSeparator); ++i) {
        if (StartsWith(lines[i], "#") || StartsWith(lines[i], "differs")) {
            throw std::runtime_error(where + ": a comment or differs line inside the block's SQL");
        }
        sql += (sql.empty() ? "" : "\n") + lines[i];
    }
    if (sql.empty()) throw std::runtime_error(where + ": the block has no SQL");
    c.sql = sql;

    const bool recorded = i < end;
    if (c.error_state && recorded) throw std::runtime_error(where + ": an error block has no rows");
    if (!c.error_state && !recorded) {
        throw std::runtime_error(where + ": not recorded yet; run bench/sql_check/record_postgres.py " + path);
    }
    if (!recorded) return c;
    if (!ReadColumnCount(lines[i], c)) {
        throw std::runtime_error(where + ": the rows start with '---- <column count>', not '" + lines[i] + "'");
    }
    for (++i; i < end; ++i) {
        c.rows.push_back(ReadRow(lines[i], path + ":" + std::to_string(i + 1)));
        if (c.rows.back().size() != *c.columns) {
            throw std::runtime_error(where + ": a row's cell count isn't the block's " + std::to_string(*c.columns) + " columns");
        }
    }
    return c;
}

// The case's place in its file, for messages.
[[nodiscard]] inline std::string Where(const SqlCase& c) {
    return c.file + ":" + std::to_string(c.line) + (c.label.empty() ? "" : " (" + c.label + ")");
}

}  // namespace sql_file_detail

// Every case in a .test file, in order; throws on what the recorder never writes.
// tables, when given, gets the tables the file names (the fixtures when it names none).
[[nodiscard]] inline std::vector<SqlCase> ReadSqlTestFile(const std::string& path, std::string* tables = nullptr) {
    const std::vector<std::string> lines = ReadOracleLines(path);
    if (!lines.empty() && lines.back().empty()) throw std::runtime_error(path + ": the file ends with a blank line");
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].find('\r') != std::string::npos) throw std::runtime_error(path + ":" + std::to_string(i + 1) + ": a carriage return");
    }
    std::vector<SqlCase> cases;
    std::optional<std::string> named;
    for (size_t i = 0; i < lines.size();) {
        const std::string& line = lines[i];
        if (line.empty() || line == "#" || sql_file_detail::StartsWith(line, "# ")) {
            ++i;
            continue;
        }
        if (sql_file_detail::StartsWith(line, "tables")) {
            const std::string where = path + ":" + std::to_string(i + 1);
            const std::string name = line.substr(std::min(line.size(), std::string("tables ").size()));
            if (!sql_file_detail::StartsWith(line, "tables ") || (name != kFixtureTables && name != kDoubleTables && name != kTpchTables && name != kTpchAllTables)) {
                throw std::runtime_error(where + ": a tables line reads 'tables " + kFixtureTables + "', 'tables " + kDoubleTables + "', 'tables " + kTpchTables + "' or 'tables " +
                                         kTpchAllTables + "'");
            }
            if (named) throw std::runtime_error(where + ": a file has at most one tables line");
            if (!cases.empty()) throw std::runtime_error(where + ": the tables line goes before the first block");
            named = name;
            ++i;
            continue;
        }
        size_t end = i;
        while (end < lines.size() && !lines[end].empty()) ++end;
        cases.push_back(sql_file_detail::ReadBlock(path, lines, i, end));
        i = end + 1;
    }
    if (tables != nullptr) *tables = named.value_or(kFixtureTables);
    return cases;
}

// Loads the fixture tables in dir (schemas.txt and <table>.tbl, \N for NULL).
inline void LoadSqlFixtures(Database& db, const std::string& dir) { LoadOracleTables(db, dir); }

// A result's rows as values; Value() is NULL.
[[nodiscard]] inline SqlOutcome SqlAnswer(const QueryResult& result) {
    SqlOutcome out;
    const uint32_t cols = result.schema.GetColumnCount();
    out.columns = cols;
    out.rows.reserve(result.tuples.size());
    for (const Tuple& tuple : result.tuples) {
        std::vector<Value>& row = out.rows.emplace_back();
        row.reserve(cols);
        for (uint32_t i = 0; i < cols; ++i) row.push_back(tuple.GetValue(result.schema, i));
    }
    return out;
}

// A failure; an engine error carries its SQLSTATE, anything else none.
[[nodiscard]] inline SqlOutcome SqlFailure(const std::exception& e) {
    SqlOutcome out;
    out.failed = true;
    out.message = e.what();
    if (const auto* engine = dynamic_cast<const DatabaseException*>(&e)) out.state = std::string(engine->State().Code());
    return out;
}

// How an outcome differs from Postgres's, or "" when it matches; ignores a differs mark.
[[nodiscard]] inline std::string CompareSqlOutcome(const SqlCase& c, const SqlOutcome& got) {
    const std::string where = sql_file_detail::Where(c);
    const std::string failure = got.failed ? (got.state.empty() ? "an error with no SQLSTATE" : got.state) + " (" + got.message + ")" : "";
    if (c.error_state) {
        if (!got.failed) {
            return where + ": answered " + std::to_string(got.rows.size()) + " rows; Postgres refused it with " + *c.error_state;
        }
        if (got.state == *c.error_state) return "";
        return where + ": failed with " + failure + "; Postgres refused it with " + *c.error_state;
    }
    if (got.failed) return where + ": failed with " + failure + "; Postgres answered " + std::to_string(c.rows.size()) + " rows";
    if (!c.columns) return where + ": the case has no column count; record it";
    if (got.columns != *c.columns) {
        return where + ": " + std::to_string(got.columns) + " columns; Postgres's answer has " + std::to_string(*c.columns);
    }

    std::vector<std::vector<std::string>> want;
    want.reserve(c.rows.size());
    for (const auto& row : c.rows) {
        std::vector<std::string>& fields = want.emplace_back();
        for (const auto& cell : row) fields.push_back(cell ? *cell : kOracleNull);
    }
    return CompareOracleFields(where, c.ordered, got.rows, want);
}

// "" when the case passes: it matches Postgres, or, marked differs, ShilmanDB does
// exactly what the mark pins and still doesn't match.
[[nodiscard]] inline std::string JudgeSqlOutcome(const SqlCase& c, const SqlOutcome& got) {
    const std::string mismatch = CompareSqlOutcome(c, got);
    if (!c.differs) return mismatch;
    const std::string where = sql_file_detail::Where(c);
    if (!c.differs_outcome) return where + ": the differs mark pins no outcome";
    const std::string& pinned = *c.differs_outcome;
    const bool as_pinned = pinned == "answers" ? !got.failed : got.failed && got.state == pinned;
    if (!as_pinned) {
        const std::string now = !got.failed ? "now answers" : got.state.empty() ? "now fails with no SQLSTATE" : "now refuses with " + got.state;
        return where + ": " + now + "; the mark pins " + pinned + (got.failed ? " (" + got.message + ")" : "");
    }
    if (mismatch.empty()) return where + ": marked 'differs " + *c.differs + "', but it now matches Postgres; remove the mark";
    return "";
}

// Runs a case and judges it; "" when it passes.
[[nodiscard]] inline std::string CheckSqlCase(Database& db, const SqlCase& c, const QueryOptions& options) {
    SqlOutcome got;
    try {
        got = SqlAnswer(db.ExecuteSQL(c.sql, options));
    } catch (const std::exception& e) {
        got = SqlFailure(e);
    }
    return JudgeSqlOutcome(c, got);
}

}  // namespace shilmandb::test
