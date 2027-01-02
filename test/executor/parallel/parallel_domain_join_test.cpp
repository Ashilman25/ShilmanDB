#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/materialize.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "sql/sql_test_file.hpp"

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif

// Subqueries correlated other than by top-level equalities: the query's rows go into a
// buffer once, the subquery runs over their distinct outer values, and its answer joins
// back on them with NULL matching NULL.
namespace shilmandb {
namespace {

constexpr unsigned kThreads = 18;
constexpr int kBigRows = 2 * 65536 + 5000;  // three row groups

// A cell as text: NULL, or the value with a whole decimal's ".0" dropped, as Postgres
// prints an integer sum.
std::string Cell(const Tuple& t, const Schema& schema, uint32_t c) {
    if (t.IsNull(c)) return "NULL";
    std::string text = t.GetValue(schema, c).ToString();
    if (text.size() > 2 && text.compare(text.size() - 2, 2, ".0") == 0) text.resize(text.size() - 2);
    return text;
}

// A result's rows as text, sorted.
std::vector<std::string> RowsOf(const QueryResult& r) {
    std::vector<std::string> rows;
    for (const Tuple& t : r.tuples) {
        std::string row;
        for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + Cell(t, r.schema, c);
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

std::vector<std::string> Sorted(std::vector<std::string> rows) {
    std::sort(rows.begin(), rows.end());
    return rows;
}

// Forces the side every hash join builds while alive, then puts the old one back.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) : old_(parallel::HashJoinBuildSideForTest()) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(old_); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;

private:
    int old_;
};

// Caps every spilled hash join load at `most` build rows while alive; no cap afterwards.
class LoadCapScope {
public:
    explicit LoadCapScope(size_t most) { parallel::SetHashJoinLoadRowsForTest(most); }
    ~LoadCapScope() { parallel::SetHashJoinLoadRowsForTest(0); }
    LoadCapScope(const LoadCapScope&) = delete;
    LoadCapScope& operator=(const LoadCapScope&) = delete;
};

// Keeps nothing on the workers' floors while alive.
class KeptCapScope {
public:
    explicit KeptCapScope(size_t bytes) { parallel::SetKeptFloorBytesForTest(bytes); }
    ~KeptCapScope() { parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes); }
    KeptCapScope(const KeptCapScope&) = delete;
    KeptCapScope& operator=(const KeptCapScope&) = delete;
};

// big's rows: k is NULL every 97th row, else id % 50; v = id % 7; g = id % 13.
struct BigRow {
    std::optional<int> k;
    int v;
    int g;
};

std::vector<BigRow> BigRows() {
    std::vector<BigRow> rows;
    rows.reserve(kBigRows);
    for (int id = 0; id < kBigRows; ++id) {
        BigRow row{std::nullopt, id % 7, id % 13};
        if (id % 97 != 0) row.k = id % 50;
        rows.push_back(row);
    }
    return rows;
}

// sm's rows (x, y), NULLs among them.
struct SmallRow {
    std::optional<int> x;
    std::optional<int> y;
};

const std::vector<SmallRow> kSmall = {{1, 100}, {std::nullopt, 5}, {7, std::nullopt}, {60, 3}};

}  // namespace

// The SQL harness's fixtures, a three-row-group table and a small one.
class ParallelDomainJoinTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_domain_join_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(file_ + ".tmp");
        test::LoadSqlFixtures(*db_, std::string(SQL_TEST_DIR) + "/fixtures");

        std::ostringstream big;
        int id = 0;
        for (const BigRow& row : BigRows()) {
            big << id++ << "|" << (row.k ? std::to_string(*row.k) : "\\N") << "|" << row.v << "|" << row.g << "\n";
        }
        Load("big", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER, true), Column("v", TypeId::INTEGER), Column("g", TypeId::INTEGER)}), big.str());

        std::ostringstream small;
        for (const SmallRow& row : kSmall) small << (row.x ? std::to_string(*row.x) : "\\N") << "|" << (row.y ? std::to_string(*row.y) : "\\N") << "\n";
        Load("sm", Schema({Column("x", TypeId::INTEGER, true), Column("y", TypeId::INTEGER, true)}), small.str());

        // d's f holds NaN, both zeros, inf and NULL; i is what its subqueries read.
        Load("d", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER, true), Column("f", TypeId::DECIMAL, true)}),
             "1|1|1.5\n2|2|NaN\n3|3|NaN\n4|\\N|NaN\n5|5|2.0\n6|2|\\N\n7|3|-0.0\n8|4|inf\n9|3|0.0\n");
        Load("i", Schema({Column("k", TypeId::INTEGER, true), Column("f", TypeId::DECIMAL, true)}), "0|0.5\n1|NaN\n2|1.0\n4|\\N\n\\N|3.0\n2|-0.0\n");
    }

    static void TearDownTestSuite() {
        db_.reset();
        std::filesystem::remove(file_);
        std::filesystem::remove_all(file_ + ".tmp");
    }

    // Loads rows written as text, \N for NULL.
    static void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = file_ + "_" + name + ".tbl";
        std::ofstream(path, std::ios::binary) << text;
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    static std::vector<std::string> Rows(const std::string& sql, const QueryOptions& options = {}) { return RowsOf(db_->ExecuteSQL(sql, options)); }

    // The rows at 1 and 18 threads, spilled, and spilled with each build side forced and
    // loads capped; every run must agree. Returns them.
    // buffered: the plan holds a domain buffer, which spilling everything must write out.
    static std::vector<std::string> EveryWay(const std::string& sql, bool buffered = true) {
        QueryOptions one;
        one.threads = 1;
        const std::vector<std::string> rows = Rows(sql, one);
        QueryOptions many;
        many.threads = kThreads;
        EXPECT_EQ(Rows(sql, many), rows) << "18 threads: " << sql;
        QueryOptions spilled = many;
        spilled.spill_everything = true;
        const uint64_t blocks = parallel::MaterializeBlocksSpilledForTest();
        EXPECT_EQ(Rows(sql, spilled), rows) << "spilled: " << sql;
        if (buffered) EXPECT_GT(parallel::MaterializeBlocksSpilledForTest() - blocks, 0u) << "the domain buffer didn't spill: " << sql;
        for (const int side : {0, 1}) {
            const BuildSideScope forced(side);
            const LoadCapScope cap(2);
            EXPECT_EQ(Rows(sql, spilled), rows) << "building side " << side << ", loads capped: " << sql;
        }
        return rows;
    }

    // The rows at 18 threads with only the workers' floors and nothing kept on them;
    // the domain buffer must spill.
    static std::vector<std::string> Squeezed(const std::string& sql) {
        const KeptCapScope cap(0);
        QueryOptions squeezed;
        squeezed.threads = kThreads;
        squeezed.memory_limit = kThreads * parallel::kWorkerMinimumBytes;
        const uint64_t blocks = parallel::MaterializeBlocksSpilledForTest();
        std::vector<std::string> rows = Rows(sql, squeezed);
        EXPECT_GT(parallel::MaterializeBlocksSpilledForTest() - blocks, 0u) << "squeezed, but the buffer didn't spill: " << sql;
        EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << sql;
        return rows;
    }

    // The plan the database would run, as the tests dump it.
    static std::string DumpOf(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        const auto plan = planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        return test::DumpPlan(*plan);
    }

    // The plan's hash joins after a one-thread run, as their probe operators saw them.
    static std::vector<parallel::HashJoinInfo> HashJoinsOf(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        const auto plan = planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        parallel::MemoryBudget budget(size_t{1} << 30, 1);
        parallel::SpillCounters counters;
        const std::string temp_dir = file_ + ".inspect";
        std::vector<parallel::HashJoinInfo> out;
        {
            parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
            ctx.budget = &budget;
            ctx.spill = &counters;
            ctx.temp_dir = &temp_dir;
            parallel::PhysicalPlan physical = parallel::CompilePlan(*plan, ctx);
            (void)parallel::RunPhysicalPlan(physical, ctx);
            for (const auto& op : physical.operators) {
                if (const auto info = parallel::InspectHashJoin(*op)) out.push_back(*info);
            }
        }
        std::filesystem::remove_all(temp_dir);
        return out;
    }

    static std::string ErrorOf(const std::string& sql, unsigned threads) {
        QueryOptions options;
        options.threads = threads;
        try {
            (void)db_->ExecuteSQL(sql, options);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    }

    // A recorded harness case's rows, in the format RowsOf gives.
    static std::vector<std::string> Recorded(const std::string& label) {
        for (const test::SqlCase& c : test::ReadSqlTestFile(std::string(SQL_TEST_DIR) + "/correlated.test")) {
            if (c.label != label) continue;
            std::vector<std::string> rows;
            for (const auto& row : c.rows) {
                std::string text;
                for (size_t i = 0; i < row.size(); ++i) text += (i > 0 ? "|" : "") + row[i].value_or("NULL");
                rows.push_back(std::move(text));
            }
            return Sorted(std::move(rows));
        }
        ADD_FAILURE() << "no harness case " << label;
        return {};
    }

    // The running total of v over every row whose k is at most each row's k, counted by total.
    static std::vector<std::string> RunningTotals() {
        std::map<int, int64_t> by_k;
        for (const BigRow& row : BigRows()) {
            if (row.k) by_k[*row.k] += row.v;
        }
        std::map<int, int64_t> upto;
        int64_t sum = 0;
        for (const auto& [k, v] : by_k) upto[k] = sum += v;
        std::map<std::optional<int64_t>, int64_t> count;
        for (const BigRow& row : BigRows()) ++count[row.k ? std::optional<int64_t>(upto[*row.k]) : std::nullopt];
        std::vector<std::string> rows;
        for (const auto& [s, n] : count) rows.push_back((s ? std::to_string(*s) : "NULL") + "|" + std::to_string(n));
        return Sorted(std::move(rows));
    }

    // How many big rows meet a sm row with x = k OR y = g.
    static std::vector<std::string> UnderOrCount() {
        int64_t n = 0;
        for (const BigRow& row : BigRows()) {
            const bool hit = std::any_of(kSmall.begin(), kSmall.end(), [&](const SmallRow& s) { return (s.x && row.k && *s.x == *row.k) || (s.y && *s.y == row.g); });
            n += hit ? 1 : 0;
        }
        return {std::to_string(n)};
    }

    // Per big row, the sm rows with x < k, or with y NULL when k is NULL; rows counted by that count.
    static std::vector<std::string> NullOuterCounts() {
        std::map<int64_t, int64_t> count;
        for (const BigRow& row : BigRows()) {
            int64_t c = 0;
            for (const SmallRow& s : kSmall) c += ((s.x && row.k && *s.x < *row.k) || (!row.k && !s.y)) ? 1 : 0;
            ++count[c];
        }
        std::vector<std::string> rows;
        for (const auto& [c, n] : count) rows.push_back(std::to_string(c) + "|" + std::to_string(n));
        return Sorted(std::move(rows));
    }
};

std::unique_ptr<Database> ParallelDomainJoinTest::db_;
std::string ParallelDomainJoinTest::file_;

TEST_F(ParallelDomainJoinTest, RunningTotalByInequality) {
    EXPECT_EQ(EveryWay("SELECT a.k, (SELECT sum(b.k) FROM w b WHERE b.k <= a.k) AS s FROM w a"), Sorted({"1|1", "2|5", "2|5", "4|9", "5|14", "NULL|NULL"}));
    EXPECT_EQ(EveryWay("SELECT a.id, (SELECT sum(b.qty) FROM u b WHERE b.id <= a.id) AS s FROM u a"), Recorded("a running total over u"));
    // Three row groups, so several workers fill the buffer and read it.
    EXPECT_EQ(EveryWay("SELECT s, count(*) FROM (SELECT (SELECT sum(b.v) FROM big b WHERE b.k <= a.k) AS s FROM big a) x GROUP BY s"), RunningTotals());
}

TEST_F(ParallelDomainJoinTest, CorrelatedUnderOr) {
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k OR u.name = t.name)"), Sorted({"1", "2", "3", "4", "5", "7", "8", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.k = t.k OR u.name = t.name)"), Sorted({"6", "9"}));
    EXPECT_EQ(EveryWay("SELECT id, EXISTS (SELECT 1 FROM u WHERE u.k = t.k OR u.name = t.name) AS e FROM t"), Recorded("EXISTS through an OR as a value"));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM big a WHERE EXISTS (SELECT 1 FROM sm WHERE sm.x = a.k OR sm.y = a.g)"), UnderOrCount());
}

TEST_F(ParallelDomainJoinTest, CorrelatedOnlyInTheSelectList) {
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT t.name FROM w WHERE w.k = 1) AS n FROM t"), Recorded("an outer column only in the select list"));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT t.k + 1) AS c FROM t"), Recorded("an outer value only in the select list, no FROM"));
    // Two rows for every outer row: 21000, as Postgres raises it.
    for (const unsigned threads : {1u, kThreads}) {
        EXPECT_EQ(ErrorOf("SELECT t.id, (SELECT t.k FROM v) AS c FROM t", threads), "21000 more than one row returned by a subquery used as an expression");
    }
    // EXISTS drops its select list, so this one reads nothing outside.
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE EXISTS (SELECT t.k FROM e)", false), Sorted({"0"}));
    const int64_t sum_v = [] {
        int64_t s = 0;
        for (const BigRow& row : BigRows()) s += row.v + 60;
        return s;
    }();
    EXPECT_EQ(EveryWay("SELECT count(*), sum(c) FROM (SELECT (SELECT a.v + sm.x FROM sm WHERE sm.y = 3) AS c FROM big a) x"), Sorted({std::to_string(kBigRows) + "|" + std::to_string(sum_v)}));
}

TEST_F(ParallelDomainJoinTest, HavingWithNonEqualityCorrelation) {
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k HAVING count(*) > t.id - 3) AS c FROM t"), Recorded("HAVING reading out beside a key"));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE EXISTS (SELECT u.k FROM u GROUP BY u.k HAVING count(*) > t.id / 4)"), Recorded("HAVING reading out in a grouped EXISTS"));
    // The outer query's HAVING reads one: it works on the group rows, above the aggregate.
    EXPECT_EQ(EveryWay("SELECT k, count(*) FROM t GROUP BY k HAVING count(*) >= (SELECT count(*) FROM u WHERE u.k > t.k)"), Sorted({"NULL|2"}));
    EXPECT_EQ(EveryWay("SELECT k, (SELECT count(*) FROM u WHERE u.k < t.k) AS c FROM t GROUP BY k"), Recorded("a group key read by an inequality"));
}

TEST_F(ParallelDomainJoinTest, NullOuterValuesJoinBack) {
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k OR u.name = t.name) AS c FROM t"), Recorded("a count over two outer columns, NULLs among them"));
    EXPECT_EQ(EveryWay("SELECT t.id, w.s, (SELECT count(*) FROM u WHERE u.k < w.k) AS c FROM t LEFT JOIN w ON w.k = t.k"), Recorded("reading a LEFT join's nullable side"));
    // An outer row whose k is NULL finds the domain's NULL row, and counts what that row met.
    EXPECT_EQ(EveryWay("SELECT c, count(*) FROM (SELECT (SELECT count(*) FROM sm WHERE sm.x < a.k OR (a.k IS NULL AND sm.y IS NULL)) AS c FROM big a) x GROUP BY c"), NullOuterCounts());
    // The join back matches NULL with NULL on its hash key.
    const std::string dump = DumpOf("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k OR u.name = t.name) AS c FROM t");
    EXPECT_NE(dump.find("null_safe"), std::string::npos) << dump;
}

TEST_F(ParallelDomainJoinTest, CountBugThroughTheDomain) {
    // A count over no row is 0, NULL outer values included; plus one is 1; avg is NULL.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k < t.k) AS c FROM t"), Recorded("a count by an inequality, NULL outer values give 0"));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) + 1 FROM u WHERE u.k > t.k) AS c FROM t"), Recorded("count plus one by an inequality"));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT avg(u.qty) FROM u WHERE u.k > t.k) AS a FROM t WHERE t.id IN (6, 9, 11)"), Sorted({"11|5", "6|NULL", "9|NULL"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE (SELECT count(*) FROM u WHERE u.k < t.k) = 0"), Sorted({"1", "2", "6", "9"}));
    // With GROUP BY inside, no group is no row: NULL.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k >= t.k AND u.k <= t.k GROUP BY u.k) AS c FROM t"), Recorded("count with GROUP BY inside: no group gives NULL"));
    // HAVING count(*) = 0 inside: 0 where nothing matched, NULL where something did.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k < t.k HAVING count(*) = 0) AS c FROM t"), Recorded("HAVING count = 0 inside: 0 unmatched, NULL matched"));
    // A FROM folded away runs no subquery.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k < t.k) AS c FROM t WHERE false", false), std::vector<std::string>{});
}

TEST_F(ParallelDomainJoinTest, BufferReadTwiceSpilled) {
    // The buffer is read twice, by the outer rows and by the distinct outer values,
    // and with only the floors to share it must be written out and read back.
    const std::string running = "SELECT s, count(*) FROM (SELECT (SELECT sum(b.v) FROM big b WHERE b.k <= a.k) AS s FROM big a) x GROUP BY s";
    EXPECT_EQ(Squeezed(running), RunningTotals());
    EXPECT_EQ(Squeezed("SELECT count(*) FROM big a WHERE EXISTS (SELECT 1 FROM sm WHERE sm.x = a.k OR sm.y = a.g)"), UnderOrCount());
    EXPECT_EQ(Squeezed("SELECT c, count(*) FROM (SELECT (SELECT count(*) FROM sm WHERE sm.x < a.k OR (a.k IS NULL AND sm.y IS NULL)) AS c FROM big a) x GROUP BY c"), NullOuterCounts());
    // The join back squeezed with each side built. A SINGLE join, as in the running
    // total, always builds the subquery's side; this SEMI join builds the one forced.
    const std::string under_or = "SELECT count(*) FROM big a WHERE EXISTS (SELECT 1 FROM sm WHERE sm.x = a.k OR sm.y = a.g)";
    for (const int side : {0, 1}) {
        const BuildSideScope forced(side);
        const std::vector<parallel::HashJoinInfo> joins = HashJoinsOf(under_or);
        ASSERT_EQ(joins.size(), 1u) << DumpOf(under_or);
        EXPECT_EQ(joins[0].build_left, side == 1);
        // The left is every buffered row; the right, the outer values some sm row met.
        if (side == 1) EXPECT_EQ(joins[0].build_rows, static_cast<size_t>(kBigRows));
        if (side == 0) EXPECT_LT(joins[0].build_rows, static_cast<size_t>(kBigRows));
        EXPECT_EQ(Squeezed(under_or), UnderOrCount()) << "build " << side;
    }
}

TEST_F(ParallelDomainJoinTest, EveryDoubleEqualsItself) {
    // The domain's NULL-safe equalities lean on this: x = x for every value, NaN, both
    // zeros and inf included, and x <> x for none. Postgres's answers.
    EXPECT_EQ(EveryWay("SELECT id FROM d WHERE f = f", false), Sorted({"1", "2", "3", "4", "5", "7", "8", "9"}));
    EXPECT_EQ(EveryWay("SELECT id FROM d WHERE f <> f", false), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT id FROM d WHERE NOT (f <> f)", false), Sorted({"1", "2", "3", "4", "5", "7", "8", "9"}));
    EXPECT_EQ(EveryWay("SELECT id, CASE WHEN f <> f THEN 1 WHEN f = f THEN 0 END AS n FROM d", false), Sorted({"1|0", "2|0", "3|0", "4|0", "5|0", "6|NULL", "7|0", "8|0", "9|0"}));
    // In a join's residual too, over the pair.
    EXPECT_EQ(EveryWay("SELECT d.id, i.k FROM d JOIN i ON d.k = i.k AND (d.f = d.f AND d.f >= i.f)", false), Sorted({"2|2", "2|2"}));
    EXPECT_EQ(EveryWay("SELECT d.id, i.k FROM d JOIN i ON d.k = i.k AND (d.f <> d.f OR i.f <> i.f)", false), std::vector<std::string>{});
}

TEST_F(ParallelDomainJoinTest, NaNOuterValuesJoinBack) {
    // f, a second outer column the subquery reads, holds NaN: a NaN row still meets its
    // own domain row, as Postgres runs the subquery for it. Postgres's answers.
    const std::vector<std::pair<std::string, std::vector<std::string>>> cases = {
        {"SELECT d.id, (SELECT count(*) FROM i WHERE i.k < d.k AND d.f IS NOT NULL) AS c FROM d", {"1|1", "2|2", "3|4", "4|0", "5|5", "6|0", "7|4", "8|4", "9|4"}},
        {"SELECT d.id, EXISTS (SELECT 1 FROM i WHERE i.k < d.k AND d.f IS NOT NULL) AS e FROM d", {"1|1", "2|1", "3|1", "4|0", "5|1", "6|0", "7|1", "8|1", "9|1"}},
        {"SELECT d.id FROM d WHERE EXISTS (SELECT 1 FROM i WHERE i.k < d.k AND d.f IS NOT NULL)", {"1", "2", "3", "5", "7", "8", "9"}},
        {"SELECT d.id FROM d WHERE NOT EXISTS (SELECT 1 FROM i WHERE i.k < d.k AND d.f IS NOT NULL)", {"4", "6"}},
        // A RIGHT join inside matches the domain's values with themselves too.
        {"SELECT d.id, (SELECT count(i.k) FROM i RIGHT JOIN i i2 ON i.k = i2.k AND d.f IS NOT NULL) AS c FROM d", {"1|7", "2|7", "3|7", "4|7", "5|7", "6|0", "7|7", "8|7", "9|7"}},
        {"SELECT d.id, (SELECT count(i.k) FROM i RIGHT JOIN i i2 ON i.k = i2.k AND d.k IS NOT NULL AND d.f IS NOT NULL) AS c FROM d", {"1|7", "2|7", "3|7", "4|0", "5|7", "6|0", "7|7", "8|7", "9|7"}},
    };
    for (const auto& [sql, expected] : cases) {
        EXPECT_EQ(EveryWay(sql), Sorted(expected)) << sql;
        EXPECT_EQ(Squeezed(sql), Sorted(expected)) << sql;
    }
}

}  // namespace shilmandb
