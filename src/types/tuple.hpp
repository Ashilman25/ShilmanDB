#pragma once
#include "types/value.hpp"
#include "catalog/schema.hpp"
#include <vector>
#include <cstdint>

namespace shilmandb {

class Tuple {
public:
    Tuple() = default;
    // A NULL value (Value()) is flagged; its bytes hold a zero or an empty string.
    Tuple(std::vector<Value> values, const Schema& schema);

    // Joins two rows into one: the left row's columns, then the right row's
    static Tuple Concat(const Tuple& left, const Schema& left_schema, const Tuple& right, const Schema& right_schema);

    // Value() for a NULL cell.
    Value GetValue(const Schema& schema, uint32_t col_idx) const;

    // True when the cell is NULL.
    [[nodiscard]] bool IsNull(uint32_t col_idx) const;

    // The bytes only; NULL flags aren't written, and a read row has none.
    void SerializeTo(char* storage) const;
    void DeserializeFrom(const char* storage, uint32_t length, const Schema& schema);

    uint32_t GetLength() const;
    const char* GetData() const;
    bool IsEmpty() const;

private:
    // The constructor's cell writing when some cell is NULL.
    void WriteCellsWithNulls(const std::vector<Value>& values, const Schema& schema);

    std::vector<char> data_;
    std::vector<uint8_t> nulls_;  // empty when no cell is NULL, else one flag per column
};

}  // namespace shilmandb
