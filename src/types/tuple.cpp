#include "types/tuple.hpp"
#include "common/exception.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>

namespace shilmandb {

Tuple::Tuple(std::vector<Value> values, const Schema& schema) {
    if (values.size() != schema.GetColumnCount()) {
        throw DatabaseException("Value count (" + std::to_string(values.size()) + ") does not match schema column count (" + std::to_string(schema.GetColumnCount()) + ")");
    }

    // Flags only when some cell is NULL, so a row with none carries nothing extra.
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        if (!values[i].IsNull()) continue;
        if (nulls_.empty()) nulls_.assign(schema.GetColumnCount(), 0);
        nulls_[i] = 1;
    }
    if (!nulls_.empty()) {
        WriteCellsWithNulls(values, schema);
        return;
    }

    // total size = fixed prefix + variable region
    uint32_t total_size = schema.GetFixedLength();
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        if (schema.GetColumn(i).type == TypeId::VARCHAR) {
            total_size += 2 + static_cast<uint32_t>(values[i].varchar_.size());
        }
    }

    data_.resize(total_size);

    //fixed length prefix
    uint32_t var_offset = schema.GetFixedLength();
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        const auto& col = schema.GetColumn(i);
        uint32_t offset = schema.GetOffset(i);

        switch (col.type) {
            case TypeId::INTEGER:
                std::memcpy(data_.data() + offset, &values[i].integer_, 4);
                break;
            case TypeId::BIGINT:
                std::memcpy(data_.data() + offset, &values[i].bigint_, 8);
                break;
            case TypeId::DECIMAL:
                std::memcpy(data_.data() + offset, &values[i].decimal_, 8);
                break;
            case TypeId::DATE:
                std::memcpy(data_.data() + offset, &values[i].date_, 4);
                break;
            case TypeId::VARCHAR: {
                std::memcpy(data_.data() + offset, &var_offset, 4);
                var_offset += 2 + static_cast<uint32_t>(values[i].varchar_.size());
                break;
            }
            default:
                throw DatabaseException("Unsupported type in Tuple constructor");
        }
    }

    uint32_t write_pos = schema.GetFixedLength();
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        if (schema.GetColumn(i).type == TypeId::VARCHAR) {
            if (values[i].varchar_.size() > std::numeric_limits<uint16_t>::max()) {
                throw DatabaseException("VARCHAR exceeds maximum length of 65535 bytes");
            }

            auto len = static_cast<uint16_t>(values[i].varchar_.size());
            std::memcpy(data_.data() + write_pos, &len, 2);
            write_pos += 2;
            
            if (len > 0) {
                std::memcpy(data_.data() + write_pos, values[i].varchar_.data(), len);
                write_pos += len;
            }
        }
    }
}

// Writes cells when some are NULL; a NULL gets zero bytes or an empty string.
void Tuple::WriteCellsWithNulls(const std::vector<Value>& values, const Schema& schema) {
    // A NULL string is stored empty, whatever its Value holds.
    const auto text_size = [&](uint32_t i) { return IsNull(i) ? size_t{0} : values[i].varchar_.size(); };

    // total size = fixed prefix + variable region
    uint32_t total_size = schema.GetFixedLength();
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        if (schema.GetColumn(i).type == TypeId::VARCHAR) {
            total_size += 2 + static_cast<uint32_t>(text_size(i));
        }
    }

    data_.resize(total_size);

    // fixed length prefix; a NULL cell gets zero bytes
    uint32_t var_offset = schema.GetFixedLength();
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        const auto& col = schema.GetColumn(i);
        uint32_t offset = schema.GetOffset(i);
        const bool is_null = IsNull(i);

        switch (col.type) {
            case TypeId::INTEGER: {
                const int32_t v = is_null ? 0 : values[i].integer_;
                std::memcpy(data_.data() + offset, &v, 4);
                break;
            }
            case TypeId::BIGINT: {
                const int64_t v = is_null ? 0 : values[i].bigint_;
                std::memcpy(data_.data() + offset, &v, 8);
                break;
            }
            case TypeId::DECIMAL: {
                const double v = is_null ? 0.0 : values[i].decimal_;
                std::memcpy(data_.data() + offset, &v, 8);
                break;
            }
            case TypeId::DATE: {
                const int32_t v = is_null ? 0 : values[i].date_;
                std::memcpy(data_.data() + offset, &v, 4);
                break;
            }
            case TypeId::VARCHAR: {
                std::memcpy(data_.data() + offset, &var_offset, 4);
                var_offset += 2 + static_cast<uint32_t>(text_size(i));
                break;
            }
            default:
                throw DatabaseException("Unsupported type in Tuple constructor");
        }
    }

    uint32_t write_pos = schema.GetFixedLength();
    for (uint32_t i = 0; i < schema.GetColumnCount(); ++i) {
        if (schema.GetColumn(i).type == TypeId::VARCHAR) {
            if (text_size(i) > std::numeric_limits<uint16_t>::max()) {
                throw DatabaseException("VARCHAR exceeds maximum length of 65535 bytes");
            }

            auto len = static_cast<uint16_t>(text_size(i));
            std::memcpy(data_.data() + write_pos, &len, 2);
            write_pos += 2;
            
            if (len > 0) {
                std::memcpy(data_.data() + write_pos, values[i].varchar_.data(), len);
                write_pos += len;
            }
        }
    }
}

Tuple Tuple::Concat(const Tuple& left, const Schema& left_schema, const Tuple& right, const Schema& right_schema) {
    const uint32_t left_len = left.GetLength();
    const uint32_t right_len = right.GetLength();
    const uint32_t left_fixed = left_schema.GetFixedLength();
    const uint32_t right_fixed = right_schema.GetFixedLength();
    if (left_len < left_fixed || right_len < right_fixed) {
        throw DatabaseException("Concat: row is shorter than its schema's fixed part");
    }

    // New layout: left fixed, right fixed, left strings, right strings.
    Tuple out;
    out.data_.resize(static_cast<size_t>(left_len) + right_len);
    char* dst = out.data_.data();
    const char* l = left.data_.data();
    const char* r = right.data_.data();

    dst = std::copy_n(l, left_fixed, dst);
    dst = std::copy_n(r, right_fixed, dst);
    dst = std::copy_n(l + left_fixed, left_len - left_fixed, dst);
    std::copy_n(r + right_fixed, right_len - right_fixed, dst);

    // Each string moved, so shift the offsets that point to them.
    auto shift = [&](uint32_t slot, uint32_t by) {
        uint32_t offset;
        std::memcpy(&offset, out.data_.data() + slot, 4);
        offset += by;
        std::memcpy(out.data_.data() + slot, &offset, 4);
    };
    for (uint32_t slot : left_schema.GetVarcharOffsets()) {
        shift(slot, right_fixed);
    }
    for (uint32_t slot : right_schema.GetVarcharOffsets()) {
        shift(left_fixed + slot, left_len);
    }

    // NULL flags: the left's, then the right's; none when neither side has any.
    if (!left.nulls_.empty() || !right.nulls_.empty()) {
        const uint32_t left_columns = left_schema.GetColumnCount();
        assert(left.nulls_.empty() || left.nulls_.size() == left_columns);
        assert(right.nulls_.empty() || right.nulls_.size() == right_schema.GetColumnCount());
        out.nulls_.assign(left_columns + right_schema.GetColumnCount(), 0);
        std::copy(left.nulls_.begin(), left.nulls_.end(), out.nulls_.begin());
        std::copy(right.nulls_.begin(), right.nulls_.end(), out.nulls_.begin() + left_columns);
    }
    return out;
}

// One flag per column, or none at all when the row has no NULL.
bool Tuple::IsNull(uint32_t col_idx) const {
    assert((nulls_.empty() || col_idx < nulls_.size()) && "column past the row's end");
    return !nulls_.empty() && nulls_[col_idx] != 0;
}

Value Tuple::GetValue(const Schema& schema, uint32_t col_idx) const {
    if (IsNull(col_idx)) return Value();
    const auto& col = schema.GetColumn(col_idx);
    uint32_t offset = schema.GetOffset(col_idx);

    switch (col.type) {
        case TypeId::INTEGER: {
            int32_t val;
            std::memcpy(&val, data_.data() + offset, 4);
            return Value(val);
        }
        case TypeId::BIGINT: {
            int64_t val;
            std::memcpy(&val, data_.data() + offset, 8);
            return Value(val);
        }
        case TypeId::DECIMAL: {
            double val;
            std::memcpy(&val, data_.data() + offset, 8);
            return Value(val);
        }
        case TypeId::DATE: {
            int32_t val;
            std::memcpy(&val, data_.data() + offset, 4);
            return Value::MakeDate(val);
        }
        case TypeId::VARCHAR: {
            uint32_t var_offset;
            std::memcpy(&var_offset, data_.data() + offset, 4);
            uint16_t len;
            std::memcpy(&len, data_.data() + var_offset, 2);
            std::string str(data_.data() + var_offset + 2, len);
            return Value(str);
        }
        default:
            throw DatabaseException("Unsupported type in Tuple::GetValue");
    }
}

void Tuple::SerializeTo(char* storage) const {
    std::memcpy(storage, data_.data(), data_.size());
}

void Tuple::DeserializeFrom(const char* storage, uint32_t length, const Schema& /*schema*/) {
    data_.resize(length);
    std::memcpy(data_.data(), storage, length);
    nulls_.clear();
}

uint32_t Tuple::GetLength() const {
    return static_cast<uint32_t>(data_.size());
}

const char* Tuple::GetData() const {
    return data_.data();
}

bool Tuple::IsEmpty() const {
    return data_.empty();
}

}  // namespace shilmandb
