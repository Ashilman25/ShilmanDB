#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "integration/null_oracle.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifndef NULL_ORACLE_DIR
#error "NULL_ORACLE_DIR must name the oracle directory; test/CMakeLists.txt sets it"
#endif

// The parallel executor against Postgres 17's recorded answers over small tables with NULLs.
namespace shilmandb::test {
namespace {

const std::string kOracleDir = NULL_ORACLE_DIR;
// Tables are one row group each, so scans run one worker even at 18 threads;
// only the spilled pass's merges and join spill phases reach several workers.
constexpr unsigned kThreadCounts[] = {1, 18};
constexpr int kShownFailures = 25;

// Forces the side every hash join builds while alive; by estimate again afterwards.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

// True when the case's SQL has a LEFT join.
bool HasLeftJoin(const OracleCase& c) { return c.sql.find(" LEFT ") != std::string::npos; }

// The oracle's tables, loaded once for the suite.
class ParallelNullOracleTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;
    static std::vector<OracleCase> cases_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_null_oracle_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 1024);
        db_->SetTempDirectory(file_ + "_spill");
        LoadOracleTables(*db_, kOracleDir);
        cases_ = ReadOracleCases(kOracleDir);
    }

    static void TearDownTestSuite() {
        const std::string temp_dir = db_->GetTempDirectory();
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(temp_dir);
    }

    // What one pass over the cases gave.
    struct Pass {
        int failures{0};
        int answered{0};  // cases that answered and agreed
        int refused{0};   // cases Postgres refused that failed here too
        int spilled{0};   // cases that wrote spill files
    };

    // Runs every case on this many threads, showing the first few disagreements.
    // A case Postgres refused must fail here too; its error text isn't compared.
    // With only_left, just the cases with a LEFT join run.
    static Pass RunEveryCase(unsigned threads, bool spill_everything, bool only_left = false) {
        Pass pass;
        for (const OracleCase& c : cases_) {
            if (only_left && !HasLeftJoin(c)) continue;
            QueryOptions options;
            options.threads = threads;
            options.spill_everything = spill_everything;
            std::string why;
            try {
                const QueryResult got = db_->ExecuteSQL(c.sql, options);
                why = CompareOracle(c, got, kOracleDir);
                if (why.empty()) ++pass.answered;
                if (db_->LastParallelStats().spill_files > 0) ++pass.spilled;
            } catch (const std::exception& e) {
                if (c.error) ++pass.refused;
                if (!c.error) why = c.id + " threw: " + e.what();
            }
            if (why.empty()) continue;
            if (++pass.failures <= kShownFailures) {
                ADD_FAILURE() << threads << " threads" << (spill_everything ? ", spilled" : "") << ", build side "
                              << parallel::HashJoinBuildSideForTest() << ": " << why << "\n  " << c.sql;
            }
        }
        return pass;
    }
};

std::unique_ptr<Database> ParallelNullOracleTest::db_;
std::string ParallelNullOracleTest::file_;
std::vector<OracleCase> ParallelNullOracleTest::cases_;

TEST_F(ParallelNullOracleTest, EveryCaseMatchesPostgres) {
    ASSERT_GE(cases_.size(), 500u);
    size_t refused = 0;
    for (const OracleCase& c : cases_) refused += c.error ? 1 : 0;
    for (unsigned threads : kThreadCounts) {
        const Pass pass = RunEveryCase(threads, false);
        EXPECT_EQ(pass.failures, 0) << threads << " threads";
        EXPECT_EQ(static_cast<size_t>(pass.answered), cases_.size() - refused) << threads << " threads";
        EXPECT_EQ(static_cast<size_t>(pass.refused), refused) << threads << " threads";
        EXPECT_EQ(pass.spilled, 0) << threads << " threads";
        RecordProperty("answered_" + std::to_string(threads), pass.answered);
    }
}

TEST_F(ParallelNullOracleTest, EveryCaseMatchesSpilled) {
    for (unsigned threads : kThreadCounts) {
        const Pass pass = RunEveryCase(threads, true);
        EXPECT_EQ(pass.failures, 0) << threads << " threads, spilling everything";
        EXPECT_GT(pass.spilled, 0) << threads << " threads: cases with a breaker spill";
        RecordProperty("spilled_" + std::to_string(threads), pass.spilled);
    }
}

// Every LEFT case again with each hash join building its right side, then its left.
TEST_F(ParallelNullOracleTest, LeftCasesMatchWithEachBuildSide) {
    const auto left = static_cast<size_t>(std::count_if(cases_.begin(), cases_.end(), HasLeftJoin));
    ASSERT_GE(left, 240u) << "the hand-written and generated LEFT cases";
    for (const int side : {0, 1}) {
        const BuildSideScope scope(side);
        for (unsigned threads : kThreadCounts) {
            for (const bool spill : {false, true}) {
                const Pass pass = RunEveryCase(threads, spill, true);
                EXPECT_EQ(pass.failures, 0) << threads << " threads, side " << side << (spill ? ", spilled" : "");
                EXPECT_EQ(static_cast<size_t>(pass.answered), left) << threads << " threads, side " << side;
                if (spill) EXPECT_GT(pass.spilled, 0) << threads << " threads, side " << side << ": LEFT joins spill";
            }
        }
    }
    RecordProperty("left_cases", static_cast<int>(left));
}

}  // namespace
}  // namespace shilmandb::test
