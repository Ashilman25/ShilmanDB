#pragma once
// The NULL oracle: small tables with NULLs, queries over them and Postgres 17's answers,
// committed under test/integration/data/null_oracle/ by bench/null_check/record_postgres.py.
// Reads the cases, loads the tables, and checks a result under the oracle's answer rule:
// NULL equals only NULL; text, dates and integers below 2^53 exactly; other numbers
// within half a unit of the answer's last decimal place or 1e-12 relative, the larger;
// rows in order only when the query orders.

#include "catalog/schema.hpp"
#include "engine/database.hpp"
#include "types/column_type.hpp"
#include "types/tuple.hpp"
#include "types/value.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace shilmandb::test {

// One query of the oracle; error means Postgres refused it, so ShilmanDB must too.
struct OracleCase {
    std::string id;
    std::string sql;
    bool ordered;
    bool error;
};

// One table's columns, from schemas.txt.
struct OracleTable {
    std::string name;
    std::vector<Column> columns;
};

// How a NULL cell is written in the .tbl and answer files.
inline const std::string kOracleNull = "\\N";

// Splits a line on '|', keeping empty fields.
[[nodiscard]] inline std::vector<std::string> SplitOracleFields(const std::string& line) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t bar = line.find('|', start);
        fields.push_back(line.substr(start, bar == std::string::npos ? std::string::npos : bar - start));
        if (bar == std::string::npos) return fields;
        start = bar + 1;
    }
}

// A file's lines; throws when it's unreadable or its last line has no newline.
[[nodiscard]] inline std::vector<std::string> ReadOracleLines(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("can't read " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    if (!text.empty() && text.back() != '\n') throw std::runtime_error(path + ": the last line has no newline");
    std::vector<std::string> lines;
    for (size_t start = 0; start < text.size();) {
        const size_t end = text.find('\n', start);
        lines.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return lines;
}

// Every case in queries.txt (id|flags|sql), in file order; throws on a malformed line.
[[nodiscard]] inline std::vector<OracleCase> ReadOracleCases(const std::string& dir) {
    std::vector<OracleCase> cases;
    for (const std::string& line : ReadOracleLines(dir + "/queries.txt")) {
        const size_t a = line.find('|');
        const size_t b = a == std::string::npos ? std::string::npos : line.find('|', a + 1);
        const std::string flags = b == std::string::npos ? "" : line.substr(a + 1, b - a - 1);
        if (flags != "o" && flags != "u" && flags != "oe" && flags != "ue") {
            throw std::runtime_error("queries.txt: malformed line: " + line);
        }
        cases.push_back(OracleCase{line.substr(0, a), line.substr(b + 1), flags[0] == 'o', flags.size() == 2});
    }
    return cases;
}

// A storage type from its schemas.txt spelling, like "NUMERIC(10,2)"; throws on others.
[[nodiscard]] inline ColumnType ParseOracleType(const std::string& text) {
    if (text == "INTEGER") return ColumnType::Integer();
    if (text == "BIGINT") return ColumnType::BigInt();
    if (text == "DOUBLE") return ColumnType::Double();
    if (text == "DATE") return ColumnType::Date();
    int a = 0;
    int b = 0;
    if (std::sscanf(text.c_str(), "NUMERIC(%d,%d)", &a, &b) == 2) return ColumnType::Numeric(a, b);
    if (std::sscanf(text.c_str(), "VARCHAR(%d)", &a) == 1 && a > 0) return ColumnType::Varchar(static_cast<uint32_t>(a));
    throw std::runtime_error("schemas.txt: unknown type " + text);
}

// The tables in schemas.txt (table|column|TYPE|nullable), in file order.
[[nodiscard]] inline std::vector<OracleTable> ReadOracleSchemas(const std::string& dir) {
    std::vector<OracleTable> tables;
    for (const std::string& line : ReadOracleLines(dir + "/schemas.txt")) {
        const std::vector<std::string> f = SplitOracleFields(line);
        if (f.size() != 4 || (f[3] != "0" && f[3] != "1")) throw std::runtime_error("schemas.txt: malformed line: " + line);
        if (tables.empty() || tables.back().name != f[0]) tables.push_back(OracleTable{f[0], {}});
        tables.back().columns.emplace_back(f[1], ParseOracleType(f[2]), f[3] == "1");
    }
    return tables;
}

// Loads every oracle table into db as a columnar table, reading \N as NULL.
inline void LoadOracleTables(Database& db, const std::string& dir) {
    LoadOptions options;
    options.threads = 1;
    options.null_text = kOracleNull;
    for (const OracleTable& t : ReadOracleSchemas(dir)) {
        db.LoadTable(t.name, Schema(t.columns), dir + "/" + t.name + ".tbl", options);
    }
}

[[nodiscard]] inline std::string CompareOracleRows(const OracleCase& c, const std::vector<std::vector<Value>>& got,
                                                   const std::string& dir);
[[nodiscard]] inline std::string CompareOracleFields(const std::string& id, bool ordered, const std::vector<std::vector<Value>>& got,
                                                     const std::vector<std::vector<std::string>>& want);

// How a result differs from the case's answer, or "" when they agree.
// Cells come from GetValue.
[[nodiscard]] inline std::string CompareOracle(const OracleCase& c, const QueryResult& got, const std::string& dir) {
    const uint32_t cols = got.schema.GetColumnCount();
    std::vector<std::vector<Value>> rows;
    rows.reserve(got.tuples.size());
    for (const Tuple& tuple : got.tuples) {
        std::vector<Value>& row = rows.emplace_back();
        row.reserve(cols);
        for (uint32_t i = 0; i < cols; ++i) row.push_back(tuple.GetValue(got.schema, i));
    }
    return CompareOracleRows(c, rows, dir);
}

namespace oracle_detail {

// How a column compares: integers and text exactly, numbers by the tolerance.
enum class Kind { kInteger, kNumber, kText };

// One cell of either side: exact cells as text, numbers also as a double.
struct Cell {
    bool null{false};
    std::string text;
    double number{0.0};
};

// Strict decimal integer text, like "-42".
[[nodiscard]] inline bool ParseInteger(const std::string& text, int64_t* out) {
    if (text.empty() || std::isspace(static_cast<unsigned char>(text[0])) != 0) return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    if (errno == ERANGE || end != text.c_str() + text.size()) return false;
    *out = v;
    return true;
}

// Strict number text, like "1.5000000000000000" or "1e+20".
[[nodiscard]] inline bool ParseNumber(const std::string& text, double* out) {
    if (text.empty() || std::isspace(static_cast<unsigned char>(text[0])) != 0) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size()) return false;
    *out = v;
    return true;
}

// Half a unit of the answer's last decimal place ("15.50" gives 0.005), else 0.
[[nodiscard]] inline double HalfUnit(const std::string& text) {
    if (text.find_first_of("eE") != std::string::npos) return 0.0;
    const size_t dot = text.find('.');
    if (dot == std::string::npos || dot + 1 == text.size()) return 0.0;
    return 0.5 * std::pow(10.0, -static_cast<double>(text.size() - dot - 1));
}

// A result column's kind from its type.
[[nodiscard]] inline Kind KindOf(TypeId type) {
    if (type == TypeId::INTEGER || type == TypeId::BIGINT) return Kind::kInteger;
    return type == TypeId::DECIMAL ? Kind::kNumber : Kind::kText;
}

// A result value as a cell; Value() is NULL.
[[nodiscard]] inline Cell GotCell(const Value& v) {
    Cell cell;
    switch (v.type_) {
        case TypeId::INVALID: cell.null = true; break;
        case TypeId::INTEGER: cell.text = std::to_string(v.integer_); break;
        case TypeId::BIGINT: cell.text = std::to_string(v.bigint_); break;
        case TypeId::DECIMAL: {
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.17g", v.decimal_);
            cell.text = buf;
            cell.number = v.decimal_;
            break;
        }
        case TypeId::DATE: cell.text = v.ToString(); break;
        case TypeId::VARCHAR: cell.text = v.varchar_; break;
    }
    return cell;
}

// An answer cell read as kind: "" when it reads, else why not.
[[nodiscard]] inline std::string WantCell(Kind kind, const std::string& text, Cell* out) {
    if (text == kOracleNull) {
        out->null = true;
        return "";
    }
    if (kind == Kind::kInteger) {
        int64_t v = 0;
        if (!ParseInteger(text, &v)) return "'" + text + "' isn't an integer";
        out->text = std::to_string(v);
        return "";
    }
    if (kind == Kind::kNumber && !ParseNumber(text, &out->number)) return "'" + text + "' isn't a number";
    out->text = text;
    return "";
}

// -1, 0 or 1; every NaN is one number above infinity, as Postgres has it.
[[nodiscard]] inline int NumberOrder(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return static_cast<int>(std::isnan(a)) - static_cast<int>(std::isnan(b));
    return static_cast<int>(a > b) - static_cast<int>(a < b);
}

// True when a result cell agrees with the answer's cell. An integer answer below 2^53
// compares exactly; other numbers within half a unit or 1e-12 relative, the larger.
// An infinity or a NaN agrees with itself alone.
[[nodiscard]] inline bool Agree(Kind kind, const Cell& got, const Cell& want) {
    if (got.null || want.null) return got.null && want.null;
    if (kind != Kind::kNumber) return got.text == want.text;
    if (!std::isfinite(got.number) || !std::isfinite(want.number)) return NumberOrder(got.number, want.number) == 0;
    const bool integer = want.text.find_first_of(".eE") == std::string::npos;
    if (integer && std::abs(want.number) < 9007199254740992.0) return got.number == want.number;
    const double diff = std::abs(got.number - want.number);
    return diff <= std::max(HalfUnit(want.text), 1e-12 * std::max(1.0, std::abs(want.number)));
}

// A row's cells as text, for messages.
[[nodiscard]] inline std::string Show(const std::vector<Cell>& row) {
    std::string out;
    for (size_t i = 0; i < row.size(); ++i) out += (i ? " | " : "") + (row[i].null ? kOracleNull : row[i].text);
    return out;
}

}  // namespace oracle_detail

// How rows differ from the case's answer, or "" when they agree; Value() is NULL.
[[nodiscard]] inline std::string CompareOracleRows(const OracleCase& c, const std::vector<std::vector<Value>>& got,
                                                   const std::string& dir) {
    if (c.error) return c.id + ": Postgres refused this case, so it must fail, not answer";
    std::vector<std::string> lines;
    try {
        lines = ReadOracleLines(dir + "/expected/" + c.id + ".csv");
    } catch (const std::exception& e) {
        return c.id + ": " + e.what();
    }
    std::vector<std::vector<std::string>> want;
    want.reserve(lines.size());
    for (const std::string& line : lines) want.push_back(SplitOracleFields(line));
    return CompareOracleFields(c.id, c.ordered, got, want);
}

// How rows differ from answer rows of fields (\N for NULL), or "" when they agree.
// A column's kind comes from its first non-NULL value; an all-NULL column is text.
[[nodiscard]] inline std::string CompareOracleFields(const std::string& id, bool ordered, const std::vector<std::vector<Value>>& got,
                                                     const std::vector<std::vector<std::string>>& want) {
    using oracle_detail::Cell;
    using oracle_detail::Kind;
    if (got.size() != want.size()) {
        return id + ": " + std::to_string(got.size()) + " rows, the answer has " + std::to_string(want.size());
    }
    if (got.empty()) return "";

    const size_t cols = got[0].size();
    std::vector<Kind> kinds(cols, Kind::kText);
    for (size_t col = 0; col < cols; ++col) {
        for (const auto& row : got) {
            if (row.size() == cols && !row[col].IsNull()) {
                kinds[col] = oracle_detail::KindOf(row[col].type_);
                break;
            }
        }
    }

    using Row = std::vector<Cell>;
    std::vector<Row> x(got.size());
    std::vector<Row> y(want.size());
    for (size_t r = 0; r < got.size(); ++r) {
        if (got[r].size() != cols) return id + ": result row " + std::to_string(r) + " has another column count";
        const std::vector<std::string>& fields = want[r];
        if (fields.size() != cols) {
            return id + ": answer row " + std::to_string(r) + " has " + std::to_string(fields.size()) + " cells, the result " +
                   std::to_string(cols);
        }
        for (size_t col = 0; col < cols; ++col) {
            x[r].push_back(oracle_detail::GotCell(got[r][col]));
            Cell cell;
            const std::string bad = oracle_detail::WantCell(kinds[col], fields[col], &cell);
            if (!bad.empty()) return id + ": answer row " + std::to_string(r) + " column " + std::to_string(col) + ": " + bad;
            y[r].push_back(std::move(cell));
        }
    }

    // Unordered rows sort by exact cells first, so numbers only break ties; NULL sorts last.
    if (!ordered) {
        const auto before = [&](const Row& a, const Row& b) {
            for (size_t col = 0; col < cols; ++col) {
                if (kinds[col] == Kind::kNumber) continue;
                if (a[col].null != b[col].null) return b[col].null;
                if (a[col].text != b[col].text) return a[col].text < b[col].text;
            }
            for (size_t col = 0; col < cols; ++col) {
                if (kinds[col] != Kind::kNumber) continue;
                if (a[col].null != b[col].null) return b[col].null;
                if (const int c = oracle_detail::NumberOrder(a[col].number, b[col].number); c != 0) return c < 0;
            }
            return false;
        };
        std::sort(x.begin(), x.end(), before);
        std::sort(y.begin(), y.end(), before);
    }

    for (size_t r = 0; r < x.size(); ++r) {
        for (size_t col = 0; col < cols; ++col) {
            if (oracle_detail::Agree(kinds[col], x[r][col], y[r][col])) continue;
            const std::string& got_text = x[r][col].null ? kOracleNull : x[r][col].text;
            const std::string& want_text = y[r][col].null ? kOracleNull : y[r][col].text;
            return id + ": " + (ordered ? "row " : "sorted row ") + std::to_string(r) + " column " + std::to_string(col) +
                   ": got " + got_text + ", expected " + want_text + " (got " + oracle_detail::Show(x[r]) + "; expected " +
                   oracle_detail::Show(y[r]) + ")";
        }
    }
    return "";
}

}  // namespace shilmandb::test
