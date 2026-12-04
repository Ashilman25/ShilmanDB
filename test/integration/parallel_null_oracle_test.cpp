#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/temp_file.hpp"
#include "integration/null_oracle.hpp"
#include "parser/parser.hpp"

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

// Caps every spilled hash join load at `most` build rows while alive; no cap afterwards.
class LoadCapScope {
public:
    explicit LoadCapScope(size_t most) { parallel::SetHashJoinLoadRowsForTest(most); }
    ~LoadCapScope() { parallel::SetHashJoinLoadRowsForTest(0); }
    LoadCapScope(const LoadCapScope&) = delete;
    LoadCapScope& operator=(const LoadCapScope&) = delete;
};

// Splits and chunked pieces the hash joins of counted runs reached.
struct Pieces {
    size_t splits{0};
    size_t chunked{0};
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

    // The case on one thread, run as ExecuteSQL runs it but keeping the compiled plan,
    // so its hash joins' splits and chunked pieces add to pieces.
    static QueryResult RunCounting(const OracleCase& c, bool spill_everything, Pieces& pieces, uint64_t& spill_files) {
        const auto plan = db_->MakePlanner(QueryOptions{}).Plan(std::move(*Parser(c.sql).Parse()));
        parallel::MemoryBudget budget(db_->GetDefaultMemoryLimit(), 1);
        parallel::SpillCounters spill;
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
        ctx.budget = &budget;
        ctx.spill = &spill;
        ctx.temp_dir = &db_->GetTempDirectory();
        ctx.spill_everything = spill_everything;
        std::vector<Tuple> tuples;
        try {
            parallel::PhysicalPlan physical = parallel::CompilePlan(*plan, ctx);
            tuples = parallel::RunPhysicalPlan(physical, ctx);
            for (const auto& op : physical.operators) {
                if (const auto info = parallel::InspectHashJoin(*op)) {
                    pieces.splits += info->splits;
                    pieces.chunked += info->chunked_pieces;
                }
            }
        } catch (...) {
            parallel::RemoveMadeDirectories(spill);
            throw;
        }
        parallel::RemoveMadeDirectories(spill);
        spill_files = spill.files.load();
        return QueryResult{plan->output_schema, std::move(tuples), {}};
    }

    // Runs every case on this many threads, showing the first few disagreements.
    // A case Postgres refused must fail here too; its error text isn't compared.
    // With only_left, just the LEFT cases run; with pieces, one-thread runs are counted.
    static Pass RunEveryCase(unsigned threads, bool spill_everything, bool only_left = false, Pieces* pieces = nullptr) {
        Pass pass;
        for (const OracleCase& c : cases_) {
            if (only_left && !HasLeftJoin(c)) continue;
            QueryOptions options;
            options.threads = threads;
            options.spill_everything = spill_everything;
            std::string why;
            try {
                QueryResult got;
                uint64_t spill_files = 0;
                if (pieces != nullptr && threads == 1) {
                    got = RunCounting(c, spill_everything, *pieces, spill_files);
                } else {
                    got = db_->ExecuteSQL(c.sql, options);
                    spill_files = db_->LastParallelStats().spill_files;
                }
                why = CompareOracle(c, got, kOracleDir);
                if (why.empty()) ++pass.answered;
                if (spill_files > 0) ++pass.spilled;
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

// Every LEFT case spilled with each spilled load capped at two build rows, so pieces
// split and load in chunks: with each build side, on 1 and 18 threads.
TEST_F(ParallelNullOracleTest, LeftCasesMatchWithCappedLoads) {
    const auto left = static_cast<size_t>(std::count_if(cases_.begin(), cases_.end(), HasLeftJoin));
    const LoadCapScope cap(2);
    for (const int side : {0, 1}) {
        const BuildSideScope scope(side);
        for (unsigned threads : kThreadCounts) {
            Pieces pieces;
            const Pass pass = RunEveryCase(threads, true, true, &pieces);
            EXPECT_EQ(pass.failures, 0) << threads << " threads, side " << side << ", capped";
            EXPECT_EQ(static_cast<size_t>(pass.answered), left) << threads << " threads, side " << side << ", capped";
            if (threads != 1) continue;
            // The one-thread runs, counted, really split pieces and loaded some in chunks.
            EXPECT_GT(pieces.splits, 0u) << "side " << side;
            EXPECT_GT(pieces.chunked, 0u) << "side " << side;
            RecordProperty("splits_side_" + std::to_string(side), static_cast<int>(pieces.splits));
            RecordProperty("chunked_side_" + std::to_string(side), static_cast<int>(pieces.chunked));
        }
    }
}

}  // namespace
}  // namespace shilmandb::test
