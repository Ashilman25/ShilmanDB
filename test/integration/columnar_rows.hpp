#pragma once
// Small columnar tables from rows written in a test, loaded through a temp .tbl file,
// and rows read back without an executor: from a .tbl file, or through an index.

#include "catalog/catalog.hpp"
#include "catalog/schema.hpp"
#include "engine/database.hpp"
#include "index/btree_index.hpp"
#include "storage/columnar/column_vector.hpp"
#include "storage/columnar/columnar_table.hpp"
#include "storage/columnar/field_parser.hpp"
#include "types/tuple.hpp"
#include "types/value.hpp"

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace shilmandb::test {

// A value as a .tbl field: decimals keep every digit, so they load back exactly.
// Exact for DOUBLE columns only: NUMERIC rounds to its scale and refuses exponents like 1e+20.
inline std::string TblField(const Value& v) {
    if (v.type_ != TypeId::DECIMAL) return v.ToString();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.17g", v.decimal_);
    return buf;
}

// Loads rows into a new columnar table; an empty list makes an empty table.
inline void LoadColumnarRows(Database& db, const std::string& name, const Schema& schema,
                             const std::vector<std::vector<Value>>& rows) {
    const std::string path = (std::filesystem::temp_directory_path() /
                              ("shilmandb_rows_" + name + "_" + std::to_string(::getpid()) + ".tbl"))
                                 .string();
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        for (const auto& row : rows) {
            for (size_t c = 0; c < row.size(); ++c) out << (c > 0 ? "|" : "") << TblField(row[c]);
            out << '\n';
        }
        if (!out) throw std::runtime_error("could not write " + path);
    }
    LoadOptions options;
    options.storage = StorageKind::COLUMNAR;
    options.threads = 1;
    try {
        db.LoadTable(name, schema, path, options);
    } catch (...) {
        std::filesystem::remove(path);
        throw;
    }
    std::filesystem::remove(path);
}

// An empty columnar table with blank stats, for planning tests that set them by hand.
// The planner then sees what a table CreateTable registered shows: page count 0, no counts.
inline TableInfo* EmptyColumnarTable(Database& db, const std::string& name, const Schema& schema) {
    LoadColumnarRows(db, name, schema, {});
    TableInfo* info = db.GetCatalog()->GetTable(name);
    if (info != nullptr) info->stats = TableStats{};
    return info;
}

// Loads rows of plain integers into a new columnar table.
inline void LoadColumnarInts(Database& db, const std::string& name, const Schema& schema,
                             const std::vector<std::vector<int32_t>>& rows) {
    std::vector<std::vector<Value>> values;
    values.reserve(rows.size());
    for (const auto& row : rows) {
        std::vector<Value>& out = values.emplace_back();
        for (int32_t v : row) out.emplace_back(v);
    }
    LoadColumnarRows(db, name, schema, values);
}

// A .tbl file's rows, each field parsed with Value::FromString as the row store loaded it.
inline QueryResult TblRows(const std::string& path, const Schema& schema) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("can't read " + path);
    QueryResult out;
    out.schema = schema;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::vector<Value> values;
        values.reserve(schema.GetColumnCount());
        std::istringstream fields(line);
        std::string field;
        while (values.size() < schema.GetColumnCount() && std::getline(fields, field, '|')) {
            values.push_back(Value::FromString(schema.GetColumn(static_cast<uint32_t>(values.size())).type, field));
        }
        if (values.size() == schema.GetColumnCount()) out.tuples.emplace_back(values, schema);
    }
    return out;
}

// A columnar table's rows in index order, each fetched by position from storage.
// Only keys from low to high when given.
inline QueryResult IndexRows(Database& db, const std::string& table, const std::string& index,
                             const std::optional<Value>& low = std::nullopt,
                             const std::optional<Value>& high = std::nullopt) {
    const TableInfo* info = db.GetCatalog()->GetTable(table);
    const IndexInfo* index_info = db.GetCatalog()->GetIndex(index);
    if (info == nullptr || info->columnar == nullptr || index_info == nullptr) {
        throw std::runtime_error("no columnar table " + table + " with index " + index);
    }
    const ColumnarTable& columnar = *info->columnar;
    QueryResult out;
    out.schema = info->schema;
    for (auto it = low ? index_info->index->Begin(*low) : index_info->index->Begin(); !it.IsEnd(); ++it) {
        const auto [key, rid] = *it;
        if (high && *high < key) break;
        std::vector<Value> values;
        for (uint32_t c = 0; c < info->schema.GetColumnCount(); ++c) {
            ColumnVector one(columnar.Meta().columns[c].type);
            columnar.ReadValue(FromRid(rid), c, one);
            values.push_back(ToExecutorValue(one, 0));
        }
        out.tuples.emplace_back(values, info->schema);
    }
    return out;
}

}  // namespace shilmandb::test
