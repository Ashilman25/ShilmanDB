#include <gtest/gtest.h>

#include <unistd.h>

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "common/exception.hpp"
#include "common/sql_state.hpp"
#include "engine/database.hpp"
#include "executor/parallel/temp_file.hpp"
#include "parser/parse_exception.hpp"
#include "parser/parser.hpp"

namespace shilmandb {
namespace {

namespace fs = std::filesystem;

constexpr uint32_t kRows = 140000;  // three row groups, so 18 threads use the pool

// Turns temp-file write failures on at the first open; both off when it ends.
class FailSpillWrites {
public:
    FailSpillWrites() {
        parallel::TempFile::SetOpenHookForTest([](const std::string&) { parallel::TempFile::FailWritesForTest(ENOSPC); });
    }
    ~FailSpillWrites() {
        parallel::TempFile::SetOpenHookForTest(nullptr);
        parallel::TempFile::FailWritesForTest(0);
    }
    FailSpillWrites(const FailSpillWrites&) = delete;
    FailSpillWrites& operator=(const FailSpillWrites&) = delete;
};

class SqlStateTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string pid = std::to_string(::getpid());
        db_file_ = (fs::temp_directory_path() / ("shilmandb_sqlstate_test_" + pid + ".db")).string();
        temp_dir_ = (fs::temp_directory_path() / ("shilmandb_sqlstate_spill_" + pid)).string();
        tbl_file_ = (fs::temp_directory_path() / ("shilmandb_sqlstate_rows_" + pid + ".tbl")).string();
        RemoveFiles();
        db_ = std::make_unique<Database>(db_file_, 512);
        db_->SetTempDirectory(temp_dir_);
    }

    void TearDown() override {
        db_.reset();
        RemoveFiles();
    }

    void RemoveFiles() {
        std::error_code ec;
        fs::remove(db_file_, ec);
        fs::remove(tbl_file_, ec);
        fs::remove_all(temp_dir_, ec);
    }

    // Loads d(a, b) with b = a % 7, so every row group holds zeros in b.
    void LoadDivisors() {
        {
            std::ofstream out(tbl_file_, std::ios::trunc);
            for (uint32_t a = 0; a < kRows; ++a) out << a << '|' << a % 7 << '\n';
        }
        db_->LoadTable("d", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER)}), tbl_file_);
    }

    // Loads n(m) with three values of 38 nines, so any two pass 38 digits.
    void LoadWideNumbers() {
        {
            std::ofstream out(tbl_file_, std::ios::trunc);
            for (int i = 0; i < 3; ++i) out << std::string(38, '9') << '\n';
        }
        db_->LoadTable("n", Schema({Column("m", ColumnType::Numeric(38, 0))}), tbl_file_);
    }

    // Loads dd(d, c): two dates beside short strings.
    void LoadDates() {
        {
            std::ofstream out(tbl_file_, std::ios::trunc);
            out << "2024-01-01|x\n2024-03-05|y\n";
        }
        db_->LoadTable("dd", Schema({Column("d", ColumnType::Date()), Column("c", ColumnType::Varchar(16))}), tbl_file_);
    }

    // The code and text of what the query threw; fails the test if it answered.
    std::pair<std::string, std::string> ErrorOf(const std::string& sql, const QueryOptions& options = {}) {
        try {
            (void)db_->ExecuteSQL(sql, options);
        } catch (const DatabaseException& e) {
            return {std::string(e.State().Code()), e.what()};
        }
        ADD_FAILURE() << sql << " answered";
        return {};
    }

    std::string db_file_;
    std::string temp_dir_;
    std::string tbl_file_;
    std::unique_ptr<Database> db_;
};

TEST_F(SqlStateTest, DefaultIsInternalError) {
    const DatabaseException plain("something broke");
    EXPECT_EQ(plain.State(), sqlstate::kInternalError);
    EXPECT_EQ(plain.State().Code(), "XX000");
    EXPECT_STREQ(plain.what(), "something broke");

    const DatabaseException coded(sqlstate::kDivisionByZero, "Division by zero");
    EXPECT_EQ(coded.State().Code(), "22012");
    EXPECT_NE(coded.State(), sqlstate::kInternalError);
    EXPECT_STREQ(coded.what(), "Division by zero");

    EXPECT_EQ(IOException("disk").State().Code(), "58030");
    EXPECT_EQ(OutOfMemoryException("memory").State().Code(), "53200");
    EXPECT_EQ(IOException(sqlstate::kDiskFull, "full").State().Code(), "53100");
    EXPECT_EQ(OutOfMemoryException(sqlstate::kInternalError, "x").State().Code(), "XX000");

    // Every constant is five characters.
    for (const SqlState s : {sqlstate::kSyntaxError, sqlstate::kUndefinedTable, sqlstate::kDataCorrupted,
                             sqlstate::kInvalidRowCountInResultOffset, sqlstate::kObjectNotInPrerequisiteState}) {
        EXPECT_EQ(s.Code().size(), 5u);
    }
}

TEST_F(SqlStateTest, ParseErrorsAreSyntaxErrors) {
    try {
        Parser parser("SELEC 1");
        (void)parser.Parse();
        FAIL() << "parsed";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State().Code(), "42601");
        const auto* parse = dynamic_cast<const ParseException*>(&e);
        ASSERT_NE(parse, nullptr);
        EXPECT_EQ(parse->GetLine(), 1u);
        EXPECT_EQ(parse->GetColumn(), 1u);
        EXPECT_EQ(std::string(e.what()).rfind("Parse error at line 1, column 1: ", 0), 0u) << e.what();
    }

    // Through the database too.
    EXPECT_EQ(ErrorOf("SELECT a FROM").first, "42601");
}

TEST_F(SqlStateTest, RightJoinIsFeatureNotSupported) {
    for (const char* sql : {"SELECT * FROM a RIGHT JOIN b ON a.k = b.k", "SELECT * FROM a FULL OUTER JOIN b ON a.k = b.k"}) {
        try {
            Parser parser(sql);
            (void)parser.Parse();
            ADD_FAILURE() << sql << " parsed";
        } catch (const ParseException& e) {
            EXPECT_EQ(e.State().Code(), "0A000") << sql;
            EXPECT_NE(std::string(e.what()).find("JOIN isn't supported yet"), std::string::npos) << e.what();
        }
    }
}

TEST_F(SqlStateTest, UnknownTableIsUndefinedTable) {
    const auto [code, text] = ErrorOf("SELECT a FROM nope");
    EXPECT_EQ(code, "42P01");
    EXPECT_EQ(text, "Table not found: nope");
}

TEST_F(SqlStateTest, MalformedDateIsInvalidDatetimeFormat) {
    LoadDates();
    // A DATE literal is read by the parser; a bare string facing a DATE by the compiler.
    for (const char* text : {"abc", "2024", "2024-", "2024-01", "not-a-date"}) {
        const std::string want = std::string("invalid date: '") + text + "'";
        for (const std::string& sql : {"SELECT d FROM dd WHERE d < DATE '" + std::string(text) + "'",
                                       "SELECT d FROM dd WHERE d < '" + std::string(text) + "'"}) {
            const auto [code, message] = ErrorOf(sql);
            EXPECT_EQ(code, "22007") << sql;
            EXPECT_EQ(message, want) << sql;
        }
    }

    // A month out of range is a field overflow instead.
    const auto [code, message] = ErrorOf("SELECT d FROM dd WHERE d < DATE '2024-13-01'");
    EXPECT_EQ(code, "22008");
    EXPECT_EQ(message, "invalid date: '2024-13-01'");

    // A well-formed date still answers.
    EXPECT_EQ(db_->ExecuteSQL("SELECT d FROM dd WHERE d < '2024-02-01'").tuples.size(), 1u);
}

TEST_F(SqlStateTest, DateAgainstAColumnIsUndefinedFunction) {
    LoadDates();
    const auto [code, message] = ErrorOf("SELECT d FROM dd WHERE d < c");
    EXPECT_EQ(code, "42883");
    EXPECT_EQ(message, "a DATE can only be compared with a constant string");
}

TEST_F(SqlStateTest, DivisionByZeroThroughThePool) {
    LoadDivisors();
    QueryOptions options;
    options.threads = 18;

    // The same scan answers on several morsels, so the failing one runs on the pool.
    const QueryResult ok = db_->ExecuteSQL("SELECT COUNT(*) FROM d WHERE b > 0", options);
    ASSERT_EQ(ok.tuples.size(), 1u);
    EXPECT_GE(db_->LastParallelStats().morsels, 3u);

    // Any worker may throw first; the calling thread's error also goes through Call and rethrow_exception.
    const auto [code, text] = ErrorOf("SELECT a FROM d WHERE 10 / b > 1", options);
    EXPECT_EQ(code, "22012");
    EXPECT_EQ(text, "Division by zero");
}

TEST_F(SqlStateTest, NumericOverflowInASum) {
    LoadWideNumbers();
    // One row group runs on one worker at any thread count, so one thread suffices.
    QueryOptions options;
    options.threads = 1;
    const auto [code, text] = ErrorOf("SELECT SUM(m) FROM n", options);
    EXPECT_EQ(code, "22003");
    EXPECT_EQ(text, "NUMERIC result is too wide");
}

TEST_F(SqlStateTest, TempSpaceIsDiskFull) {
    LoadDivisors();
    const FailSpillWrites failing;
    for (const unsigned threads : {1u, 18u}) {
        QueryOptions options;
        options.threads = threads;
        options.spill_everything = true;
        const auto [code, text] = ErrorOf("SELECT a, b FROM d ORDER BY b, a", options);
        EXPECT_EQ(code, "53100") << threads << " threads";
        EXPECT_EQ(text.rfind("out of temp space in " + temp_dir_ + " while spilling: ", 0), 0u) << text;
    }
}

TEST_F(SqlStateTest, MemoryLimitTooSmall) {
    LoadDivisors();
    QueryOptions options;
    options.threads = 2;
    options.memory_limit = 1;
    const auto [code, text] = ErrorOf("SELECT a FROM d", options);
    EXPECT_EQ(code, "53200");
    EXPECT_EQ(text, "memory limit 1 is too small for 2 threads (needs at least 16777216)");
}

}  // namespace
}  // namespace shilmandb
