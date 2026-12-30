#pragma once
#include <string_view>

namespace shilmandb {

// A Postgres SQLSTATE: five characters naming the kind of error.
class SqlState {
public:
    constexpr explicit SqlState(const char (&code)[6]) : code_{code[0], code[1], code[2], code[3], code[4]} {}

    [[nodiscard]] constexpr std::string_view Code() const { return std::string_view(code_, 5); }

    friend constexpr bool operator==(SqlState a, SqlState b) {
        for (int i = 0; i < 5; ++i) {
            if (a.code_[i] != b.code_[i]) return false;
        }
        return true;
    }
    friend constexpr bool operator!=(SqlState a, SqlState b) { return !(a == b); }

private:
    char code_[5];
};

// The codes the engine raises, named as in Postgres's errcodes.
namespace sqlstate {

inline constexpr SqlState kInternalError{"XX000"};
inline constexpr SqlState kSyntaxError{"42601"};
inline constexpr SqlState kUndefinedColumn{"42703"};
inline constexpr SqlState kAmbiguousColumn{"42702"};
inline constexpr SqlState kUndefinedTable{"42P01"};
inline constexpr SqlState kDuplicateAlias{"42712"};
inline constexpr SqlState kDuplicateColumn{"42701"};
inline constexpr SqlState kInvalidColumnReference{"42P10"};
inline constexpr SqlState kGroupingError{"42803"};
inline constexpr SqlState kDatatypeMismatch{"42804"};
inline constexpr SqlState kUndefinedFunction{"42883"};
inline constexpr SqlState kFeatureNotSupported{"0A000"};
inline constexpr SqlState kDivisionByZero{"22012"};
inline constexpr SqlState kNumericValueOutOfRange{"22003"};
inline constexpr SqlState kInvalidTextRepresentation{"22P02"};
inline constexpr SqlState kInvalidDatetimeFormat{"22007"};
inline constexpr SqlState kDatetimeFieldOverflow{"22008"};
inline constexpr SqlState kInvalidRowCountInLimit{"2201W"};
inline constexpr SqlState kInvalidRowCountInResultOffset{"2201X"};
inline constexpr SqlState kInvalidParameterValue{"22023"};
inline constexpr SqlState kInsufficientResources{"53000"};
inline constexpr SqlState kOutOfMemory{"53200"};
inline constexpr SqlState kDiskFull{"53100"};
inline constexpr SqlState kProgramLimitExceeded{"54000"};
inline constexpr SqlState kIoError{"58030"};
inline constexpr SqlState kDataCorrupted{"XX001"};
inline constexpr SqlState kObjectNotInPrerequisiteState{"55000"};
inline constexpr SqlState kCardinalityViolation{"21000"};
inline constexpr SqlState kWindowingError{"42P20"};
inline constexpr SqlState kUndefinedObject{"42704"};
inline constexpr SqlState kWrongObjectType{"42809"};
inline constexpr SqlState kAmbiguousFunction{"42725"};
inline constexpr SqlState kInvalidNtileArgument{"22014"};
inline constexpr SqlState kInvalidNthValueArgument{"22016"};

}  // namespace sqlstate

}  // namespace shilmandb
