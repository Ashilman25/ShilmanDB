#pragma once
// SQLite's answers to TPC-H's queries at SF=0.01 (the benchmark's 8 and the nine with
// subqueries), committed under test/integration/data/, and the rule a parallel result is checked by.
// Shared by every test that checks TPC-H answers.

#include "engine/database.hpp"
#include "planner/plan_dump.hpp"
#include "tpch/tpch_workload.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef TPCH_SQLITE_ANSWERS_DIR
#error "TPCH_SQLITE_ANSWERS_DIR must name the answer directory; test/CMakeLists.txt sets it"
#endif

namespace shilmandb::test {

// A CSV file: its header row, then its data rows.
struct CsvTable {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;
};

// Parses RFC 4180 text into out: "" when it parses, else what's wrong.
// Quoted fields may hold commas, line breaks and doubled quotes; blank lines are skipped.
[[nodiscard]] inline std::string ParseCsv(const std::string& text, CsvTable* out) {
    std::vector<std::vector<std::string>> records;
    std::vector<std::string> record;
    std::string field;
    bool in_quotes = false;
    bool was_quoted = false;  // the current field was quoted and has closed
    const auto end_field = [&] {
        record.push_back(std::move(field));
        field.clear();
        was_quoted = false;
    };
    const auto end_record = [&] {
        if (record.empty() && field.empty() && !was_quoted) return;
        end_field();
        records.push_back(std::move(record));
        record.clear();
    };
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_quotes) {
            if (c != '"') {
                field += c;
            } else if (i + 1 < text.size() && text[i + 1] == '"') {
                field += '"';
                ++i;
            } else {
                in_quotes = false;
                was_quoted = true;
            }
            continue;
        }
        if (c == ',') {
            end_field();
        } else if (c == '\r' || c == '\n') {
            if (c == '\r' && i + 1 < text.size() && text[i + 1] == '\n') ++i;
            end_record();
        } else if (was_quoted) {
            return "text after a closing quote in record " + std::to_string(records.size() + 1);
        } else if (c == '"') {
            if (!field.empty()) return "a quote inside an unquoted field in record " + std::to_string(records.size() + 1);
            in_quotes = true;
        } else {
            field += c;
        }
    }
    if (in_quotes) return "a quoted field never closes";
    end_record();

    if (records.empty()) return "no header row";
    out->header = std::move(records[0]);
    out->rows.assign(std::make_move_iterator(records.begin() + 1), std::make_move_iterator(records.end()));
    for (size_t r = 0; r < out->rows.size(); ++r) {
        if (out->rows[r].size() != out->header.size()) {
            return "row " + std::to_string(r) + " has " + std::to_string(out->rows[r].size()) + " fields, the header " +
                   std::to_string(out->header.size());
        }
    }
    return "";
}

// Reads and parses a CSV file: "" on success, else the path and the problem.
[[nodiscard]] inline std::string ReadCsvFile(const std::string& path, CsvTable* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "can't read the answer file " + path;
    std::ostringstream text;
    text << in.rdbuf();
    const std::string error = ParseCsv(text.str(), out);
    return error.empty() ? "" : path + ": " + error;
}

// The committed SQLite answer file for a TPC-H query tag ("Q1").
[[nodiscard]] inline std::string SqliteAnswerPath(const std::string& tag, const std::string& dir = TPCH_SQLITE_ANSWERS_DIR) {
    return dir + "/" + tag + ".csv";
}

// Reads SQLite's answer to a TPC-H query: "" when it worked, else why not.
[[nodiscard]] inline std::string ReadSqliteAnswer(const std::string& tag, CsvTable* out, const std::string& dir = TPCH_SQLITE_ANSWERS_DIR) {
    return ReadCsvFile(SqliteAnswerPath(tag, dir), out);
}

// What the parallel executor returns for one TPC-H query: its column types,
// and the DECIMAL columns that are doubles. Every other DECIMAL is money.
struct TpchColumns {
    std::vector<TypeId> types;
    std::vector<uint32_t> doubles;
};

// The columns of TPC-H query tag, or nothing for another tag.
[[nodiscard]] inline std::optional<TpchColumns> FindTpchColumns(const std::string& tag) {
    constexpr TypeId kInt = TypeId::INTEGER;
    constexpr TypeId kBig = TypeId::BIGINT;
    constexpr TypeId kDec = TypeId::DECIMAL;
    constexpr TypeId kText = TypeId::VARCHAR;
    constexpr TypeId kDate = TypeId::DATE;
    if (tag == "Q1") return TpchColumns{{kText, kText, kDec, kDec, kDec, kBig}, {}};
    if (tag == "Q3") return TpchColumns{{kBig, kDec, kDate, kInt}, {}};
    if (tag == "Q5") return TpchColumns{{kText, kDec}, {}};
    if (tag == "Q6") return TpchColumns{{kDec}, {}};
    if (tag == "Q10") return TpchColumns{{kBig, kText, kDec, kDec, kText, kText, kText, kText}, {}};
    if (tag == "Q12") return TpchColumns{{kText, kDec, kDec}, {}};
    if (tag == "Q14") return TpchColumns{{kDec}, {0}};  // a ratio, not money
    if (tag == "Q19") return TpchColumns{{kDec}, {}};
    if (tag == "Q13_inner") return TpchColumns{{kBig, kBig}, {}};  // Q13's inner LEFT join, outside the 8
    if (tag == "Q13") return TpchColumns{{kBig, kBig}, {}};        // Q13 itself, outside the 8 too
    // The nine with subqueries (tpch::SubqueryQueries()).
    if (tag == "Q2") return TpchColumns{{kDec, kText, kText, kBig, kText, kText, kText, kText}, {}};
    if (tag == "Q4") return TpchColumns{{kText, kBig}, {}};
    if (tag == "Q11") return TpchColumns{{kBig, kDec}, {}};
    if (tag == "Q15") return TpchColumns{{kBig, kText, kText, kText, kDec}, {}};
    if (tag == "Q16") return TpchColumns{{kText, kText, kInt, kBig}, {}};
    if (tag == "Q17") return TpchColumns{{kDec}, {0}};  // a sum divided by 7.0, not money
    if (tag == "Q18") return TpchColumns{{kText, kBig, kBig, kDate, kDec, kDec}, {}};
    if (tag == "Q20") return TpchColumns{{kText, kText}, {}};
    if (tag == "Q21") return TpchColumns{{kText, kBig}, {}};
    return std::nullopt;
}

// The TPC-H query with this tag: the benchmark's 8, then the nine with subqueries.
[[nodiscard]] inline std::optional<tpch::Query> FindTpchQuery(const std::string& tag) {
    if (auto query = tpch::FindQuery(tag)) return query;
    for (auto& query : tpch::SubqueryQueries()) {
        if (query.tag == tag) return std::move(query);
    }
    return std::nullopt;
}

// "" when got's column types are exactly types, else the first difference.
[[nodiscard]] inline std::string ColumnTypeDifference(const QueryResult& got, const std::vector<TypeId>& types) {
    if (got.schema.GetColumnCount() != types.size()) {
        return std::to_string(got.schema.GetColumnCount()) + " columns, expected " + std::to_string(types.size());
    }
    for (uint32_t c = 0; c < types.size(); ++c) {
        const TypeId type = got.schema.GetColumn(c).type;
        if (type != types[c]) return "column " + std::to_string(c) + " is " + TypeName(type) + ", expected " + TypeName(types[c]);
    }
    return "";
}

// How a cell compares: integers by value, text and dates byte for byte,
// money to the cent, doubles within 1e-6 relative.
enum class AnswerKind { kInteger, kText, kDate, kMoney, kDouble };

// Money agrees when it's within half a cent either way.
inline constexpr double kMoneyTolerance = 0.005;

// tpch::SameResult's relative tolerance for doubles.
inline constexpr double kDoubleTolerance = 1e-6;

// How an answer file writes a NULL cell.
inline const std::string kAnswerNull = "\\N";

// One cell: exact cells as text, numbers as a double and as shown.
// NULL equals only NULL.
struct AnswerCell {
    std::string text;
    double number{0.0};
    bool null{false};
};

// Strict decimal integer text, like "-42": no spaces, nothing after it.
[[nodiscard]] inline bool ParseAnswerInteger(const std::string& text, int64_t* out) {
    if (text.empty() || std::isspace(static_cast<unsigned char>(text[0])) != 0) return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    if (errno == ERANGE || end != text.c_str() + text.size()) return false;
    *out = v;
    return true;
}

// Strict number text, like "378211.32519999996": no spaces, nothing after it.
[[nodiscard]] inline bool ParseAnswerNumber(const std::string& text, double* out) {
    if (text.empty() || std::isspace(static_cast<unsigned char>(text[0])) != 0) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size()) return false;
    *out = v;
    return true;
}

// True when two cells of this kind agree under the answer rule.
[[nodiscard]] inline bool CellsAgree(AnswerKind kind, const AnswerCell& a, const AnswerCell& b) {
    if (a.null || b.null) return a.null && b.null;
    switch (kind) {
        case AnswerKind::kMoney:
            return std::abs(a.number - b.number) <= kMoneyTolerance;
        case AnswerKind::kDouble:
            return std::abs(a.number - b.number) <= kDoubleTolerance * std::max({1.0, std::abs(a.number), std::abs(b.number)});
        default:
            return a.text == b.text;
    }
}

// How got differs from want's rows under the answer rule, or "" when they agree.
// Kinds come from got's schema; doubles lists the DECIMAL columns that aren't money.
// Rows compare in order when ordered, else as multisets. Header names aren't compared.
[[nodiscard]] inline std::string AnswerDifference(const QueryResult& got, const CsvTable& want, const std::vector<uint32_t>& doubles,
                                                  bool ordered) {
    const uint32_t cols = got.schema.GetColumnCount();
    if (want.header.size() != cols) {
        return std::to_string(cols) + " columns, the answer has " + std::to_string(want.header.size());
    }
    if (got.tuples.size() != want.rows.size()) {
        return std::to_string(got.tuples.size()) + " rows, the answer has " + std::to_string(want.rows.size());
    }

    std::vector<AnswerKind> kinds(cols);
    for (uint32_t c = 0; c < cols; ++c) {
        switch (got.schema.GetColumn(c).type) {
            case TypeId::INTEGER:
            case TypeId::BIGINT: kinds[c] = AnswerKind::kInteger; break;
            case TypeId::VARCHAR: kinds[c] = AnswerKind::kText; break;
            case TypeId::DATE: kinds[c] = AnswerKind::kDate; break;
            case TypeId::DECIMAL: {
                const bool is_double = std::find(doubles.begin(), doubles.end(), c) != doubles.end();
                kinds[c] = is_double ? AnswerKind::kDouble : AnswerKind::kMoney;
                break;
            }
            default: return "column " + std::to_string(c) + " has a type the rule doesn't cover";
        }
    }
    const auto numeric = [&](uint32_t c) { return kinds[c] == AnswerKind::kMoney || kinds[c] == AnswerKind::kDouble; };

    // Both sides as cells: the result's values, and the answer's text parsed by kind.
    using Row = std::vector<AnswerCell>;
    std::vector<Row> x(got.tuples.size(), Row(cols));
    std::vector<Row> y(want.rows.size(), Row(cols));
    for (size_t r = 0; r < got.tuples.size(); ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const Value v = got.tuples[r].GetValue(got.schema, c);
            AnswerCell& cell = x[r][c];
            // A NULL cell agrees only with an answer of \N, never with its placeholder.
            if (got.tuples[r].IsNull(c)) {
                cell.null = true;
                cell.text = kAnswerNull;
            } else if (numeric(c)) {
                char buf[40];
                std::snprintf(buf, sizeof(buf), "%.17g", v.decimal_);
                cell = {buf, v.decimal_};
            } else if (kinds[c] == AnswerKind::kInteger) {
                cell.text = std::to_string(v.type_ == TypeId::BIGINT ? v.bigint_ : int64_t{v.integer_});
            } else {
                cell.text = kinds[c] == AnswerKind::kDate ? v.ToString() : v.varchar_;
            }
        }
        for (uint32_t c = 0; c < cols; ++c) {
            const std::string& text = want.rows[r][c];
            AnswerCell& cell = y[r][c];
            const std::string where = "answer row " + std::to_string(r) + " column " + std::to_string(c);
            if (text == kAnswerNull) {
                cell.null = true;
                cell.text = text;
            } else if (numeric(c)) {
                if (!ParseAnswerNumber(text, &cell.number)) return where + ": '" + text + "' isn't a number";
                cell.text = text;
            } else if (kinds[c] == AnswerKind::kInteger) {
                int64_t v = 0;
                if (!ParseAnswerInteger(text, &v)) return where + ": '" + text + "' isn't an integer";
                cell.text = std::to_string(v);
            } else {
                cell.text = text;
            }
        }
    }

    // Unordered rows sort by their exact cells first, so numbers only break ties.
    // NULL sorts last.
    if (!ordered) {
        const auto before = [&](const Row& a, const Row& b) {
            for (uint32_t c = 0; c < cols; ++c) {
                if (a[c].null != b[c].null) return b[c].null;
                if (!numeric(c) && a[c].text != b[c].text) return a[c].text < b[c].text;
            }
            for (uint32_t c = 0; c < cols; ++c) {
                if (numeric(c) && !a[c].null && a[c].number != b[c].number) return a[c].number < b[c].number;
            }
            return false;
        };
        std::sort(x.begin(), x.end(), before);
        std::sort(y.begin(), y.end(), before);
    }

    const auto shown = [&](const Row& row) {
        std::string out;
        for (uint32_t c = 0; c < cols; ++c) out += (c ? " | " : "") + row[c].text;
        return out;
    };
    for (size_t r = 0; r < x.size(); ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            if (CellsAgree(kinds[c], x[r][c], y[r][c])) continue;
            return std::string(ordered ? "row " : "sorted row ") + std::to_string(r) + " column " + std::to_string(c) + ": got " +
                   x[r][c].text + ", expected " + y[r][c].text + " (got " + shown(x[r]) + "; expected " + shown(y[r]) + ")";
        }
    }
    return "";
}

// How a parallel result differs from SQLite's committed answer to TPC-H query tag, or "".
// A missing answer file, another tag or another column type is a difference too.
[[nodiscard]] inline std::string SqliteAnswerDifference(const std::string& tag, const QueryResult& got,
                                                        const std::string& dir = TPCH_SQLITE_ANSWERS_DIR) {
    const auto query = FindTpchQuery(tag);
    const auto columns = FindTpchColumns(tag);
    if (!query || !columns) return "no TPC-H query " + tag;
    CsvTable want;
    const std::string read = ReadSqliteAnswer(tag, &want, dir);
    if (!read.empty()) return read;
    const std::string types = ColumnTypeDifference(got, columns->types);
    if (!types.empty()) return types;
    return AnswerDifference(got, want, columns->doubles, query->sql.find("ORDER BY") != std::string::npos);
}

}  // namespace shilmandb::test
