#pragma once
#include <stdexcept>
#include <string>

#include "common/sql_state.hpp"


namespace shilmandb {


// Every engine error, with the Postgres SQLSTATE that names its kind.
class DatabaseException : public std::runtime_error {
    public:
        // No code given means an internal error.
        explicit DatabaseException(const std::string& message) : DatabaseException(sqlstate::kInternalError, message) {}
        DatabaseException(SqlState state, const std::string& message) : std::runtime_error(message), state_(state) {}

        [[nodiscard]] const SqlState& State() const { return state_; }

    private:
        SqlState state_;
};

class IOException : public DatabaseException {
    public:
        explicit IOException(const std::string& message) : DatabaseException(sqlstate::kIoError, message) {}
        IOException(SqlState state, const std::string& message) : DatabaseException(state, message) {}
};

class OutOfMemoryException : public DatabaseException {
    public:
        explicit OutOfMemoryException(const std::string& message) : DatabaseException(sqlstate::kOutOfMemory, message) {}
        OutOfMemoryException(SqlState state, const std::string& message) : DatabaseException(state, message) {}
};


} //namespace shilmandb
