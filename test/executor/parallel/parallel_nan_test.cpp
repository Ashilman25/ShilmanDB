#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/database.hpp"
#include "executor/parallel/batch.hpp"
#include "executor/parallel/compiler.hpp"
#include "executor/parallel/distinct_on.hpp"
#include "executor/parallel/expression.hpp"
#include "executor/parallel/hash_join.hpp"
#include "executor/parallel/memory_budget.hpp"
#include "executor/parallel/parallel_executor.hpp"
#include "executor/parallel/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/cost_model.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "storage/columnar/columnar_table.hpp"

// Two doubles compare one way whatever plan compares them: by value, -0 with 0, every NaN
// equal to every other and above infinity, as Postgres has it. test/sql/nan.test holds
// Postgres's own answers; here each road gives the same rows as a rule written by hand.
namespace shilmandb {
namespace {

constexpr unsigned kThreads = 18;
constexpr double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::nan("");

// SQL can't write an infinity or a NaN, but a value past 38 digits is a double, and this
// one squared passes every double.
const std::string kHuge = "1" + std::string(200, '0') + ".0";
const std::string kInfSql = "(" + kHuge + " * " + kHuge + ")";
const std::string kNaNSql = "(" + kInfSql + " - " + kInfSql + ")";

// The values every pair is made of, as the loader reads them and as SQL writes them.
struct Special {
    std::string text;
    std::string sql;
    std::optional<double> value;
};
const std::vector<Special> kSpecials = {
    {"-inf", "-" + kInfSql, -kInf},
    {"-1.5", "-1.5", -1.5},
    {"-0", "-0.0", -0.0},
    {"0", "0.0", 0.0},
    {"1.5", "1.5", 1.5},
    {"inf", kInfSql, kInf},
    {"nan", kNaNSql, kNaN},
    {"-nan", "-" + kNaNSql, -kNaN},
    {"\\N", "NULL", std::nullopt},
};
const std::vector<std::string> kOps = {"=", "<>", "<", "<=", ">", ">="};
const std::vector<std::string> kOpposites = {"<>", "=", ">=", ">", "<=", "<"};
const std::vector<std::string> kFlipped = {"=", "<>", ">", ">=", "<", "<="};

// Where a stands against b: -1, 0 or 1.
int Order(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return static_cast<int>(std::isnan(a)) - static_cast<int>(std::isnan(b));
    return static_cast<int>(a > b) - static_cast<int>(a < b);
}

// True when `a op b` is true; NULL on either side never is.
bool Holds(const std::string& op, const std::optional<double>& a, const std::optional<double>& b) {
    if (!a || !b) return false;
    const int c = Order(*a, *b);
    if (op == "=") return c == 0;
    if (op == "<>") return c != 0;
    if (op == "<") return c < 0;
    if (op == "<=") return c <= 0;
    if (op == ">") return c > 0;
    return c >= 0;
}

std::vector<std::string> Sorted(std::vector<std::string> rows) {
    std::sort(rows.begin(), rows.end());
    return rows;
}

// A result's rows as text, in their order.
std::vector<std::string> OrderedRowsOf(const QueryResult& r) {
    std::vector<std::string> rows;
    for (const Tuple& t : r.tuples) {
        std::string row;
        for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + (t.IsNull(c) ? "NULL" : t.GetValue(r.schema, c).ToString());
        rows.push_back(std::move(row));
    }
    return rows;
}

// The same, sorted.
std::vector<std::string> RowsOf(const QueryResult& r) { return Sorted(OrderedRowsOf(r)); }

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

// big's f: groups 0, 1 and 3 hold numbers alone, 2 a NaN of either sign every 7th row and
// some infinities, 4 nothing but NaNs. Every 11th row of group 1 is NULL.
constexpr uint32_t kGroupRows = 65536;
constexpr uint32_t kBigRows = 4 * kGroupRows + 1000;
std::optional<double> BigF(uint32_t id) {
    const uint32_t group = id / kGroupRows;
    const double number = static_cast<double>((id * 7919u) % 1000u) * 0.5;
    if (group == 4) return id % 2 == 0 ? kNaN : -kNaN;
    if (group == 3) return number + 5000.0;
    if (group == 2 && id % 7 == 0) return id % 2 == 0 ? kNaN : -kNaN;
    if (group == 2 && id % 1000 == 1) return id % 3 == 0 ? kInf : -kInf;
    if (group == 1 && id % 11 == 0) return std::nullopt;
    return number;
}

}  // namespace

class ParallelNaNTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_parallel_nan_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 4096);
        db_->SetTempDirectory(file_ + ".tmp");

        // one: a value a row. pairs: every value beside every other, twice, the second time NOT NULL.
        std::ostringstream one, pairs;
        const size_t n = kSpecials.size();
        for (size_t i = 0; i < n; ++i) {
            one << i << "|1|" << kSpecials[i].text << "\n";
            for (size_t j = 0; j < n; ++j) {
                const auto known = [](const Special& s) { return s.value ? s.text : "0"; };
                pairs << i * n + j << "|" << kSpecials[i].text << "|" << kSpecials[j].text << "|" << known(kSpecials[i]) << "|" << known(kSpecials[j]) << "\n";
            }
        }
        const auto real = [](const std::string& name, bool nullable) { return Column(name, ColumnType::Double(), nullable); };
        Load("one", Schema({Column("id", ColumnType::Integer()), Column("k", ColumnType::Integer()), real("f", true)}), one.str());
        Load("pairs", Schema({Column("id", ColumnType::Integer()), real("a", true), real("b", true), real("c", false), real("d", false)}), pairs.str());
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

    // big, indexed on f; loaded by the tests that read it.
    static void LoadBig() {
        if (db_->GetCatalog()->GetTable("big") != nullptr) return;
        std::string text;
        for (uint32_t id = 0; id < kBigRows; ++id) {
            const std::optional<double> f = BigF(id);
            text += std::to_string(id) + "|" + (!f ? "\\N" : std::isnan(*f) ? (std::signbit(*f) ? "-nan" : "nan") : std::to_string(*f)) + "\n";
        }
        Load("big", Schema({Column("id", ColumnType::Integer()), Column("f", ColumnType::Double(), true)}), text);
        ASSERT_NE(db_->GetCatalog()->CreateIndex("big_f", "big", "f"), nullptr);
        ASSERT_EQ(db_->GetCatalog()->GetTable("big")->columnar->RowGroupCount(), 5u);
    }

    // sql with its long infinities and NaNs as words, for messages.
    static std::string Readable(std::string sql) {
        for (const auto& [text, word] : {std::pair(kNaNSql, "nan"), std::pair(kInfSql, "inf")}) {
            for (size_t at = sql.find(text); at != std::string::npos; at = sql.find(text)) sql.replace(at, text.size(), word);
        }
        return sql;
    }

    static std::vector<std::string> Rows(const std::string& sql, const QueryOptions& options) { return RowsOf(db_->ExecuteSQL(sql, options)); }

    // Checks sql's rows at 1 and 18 threads, spilled, and spilled with each build side
    // forced and loads capped.
    static void ExpectEveryWay(const std::string& sql, const std::vector<std::string>& want) {
        SCOPED_TRACE(Readable(sql));
        const std::vector<std::string> sorted = Sorted(want);
        QueryOptions options;
        options.threads = 1;
        EXPECT_EQ(Rows(sql, options), sorted) << "1 thread";
        options.threads = kThreads;
        EXPECT_EQ(Rows(sql, options), sorted) << "18 threads";
        options.spill_everything = true;
        EXPECT_EQ(Rows(sql, options), sorted) << "spilled";
        for (const int side : {0, 1}) {
            const BuildSideScope forced(side);
            const LoadCapScope cap(2);
            EXPECT_EQ(Rows(sql, options), sorted) << "building side " << side << ", loads capped";
        }
    }

    // The ids of pairs' rows where keep(a, b) says so.
    static std::vector<std::string> PairIds(const std::function<bool(const std::optional<double>&, const std::optional<double>&)>& keep) {
        std::vector<std::string> ids;
        for (size_t i = 0; i < kSpecials.size(); ++i) {
            for (size_t j = 0; j < kSpecials.size(); ++j) {
                if (keep(kSpecials[i].value, kSpecials[j].value)) ids.push_back(std::to_string(i * kSpecials.size() + j));
            }
        }
        return ids;
    }

    static std::unique_ptr<PlanNode> PlanOf(SelectStatement stmt) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.Plan(std::move(stmt));
    }

    // How many rows a plan gives at one thread.
    static size_t CountRows(const PlanNode& plan) {
        parallel::MemoryBudget budget(size_t{1} << 30, 1);
        parallel::SpillCounters counters;
        const std::string temp_dir = file_ + ".inspect";
        parallel::QueryContext ctx{db_->GetBufferPoolManager(), db_->GetCatalog(), 1};
        ctx.budget = &budget;
        ctx.spill = &counters;
        ctx.temp_dir = &temp_dir;
        parallel::PhysicalPlan physical = parallel::CompilePlan(plan, ctx);
        return parallel::RunPhysicalPlan(physical, ctx).size();
    }

    // Puts a NaN where a comparison's right side holds a number written in SQL.
    static void MakeNaN(Expression& comparison, double nan) {
        auto& literal = static_cast<Literal&>(*static_cast<BinaryOp&>(comparison).right);
        literal.value = Value(nan);
        literal.text.reset();
    }

    static std::string DumpOf(const std::string& sql) { return test::DumpPlan(*PlanOf(std::move(*Parser(sql).Parse()))); }
};

std::unique_ptr<Database> ParallelNaNTest::db_;
std::string ParallelNaNTest::file_;

TEST_F(ParallelNaNTest, AColumnWithAColumn) {
    for (size_t o = 0; o < kOps.size(); ++o) {
        const std::string& op = kOps[o];
        const auto want = PairIds([&](const auto& a, const auto& b) { return Holds(op, a, b); });
        ExpectEveryWay("SELECT id FROM pairs WHERE a " + op + " b", want);
        ExpectEveryWay("SELECT id FROM pairs WHERE b " + kFlipped[o] + " a", want);
        ExpectEveryWay("SELECT id FROM pairs WHERE NOT (a " + kOpposites[o] + " b)", want);
        ExpectEveryWay("SELECT id FROM pairs WHERE CASE WHEN a " + op + " b THEN 1 ELSE 0 END = 1", want);
        // The value of the comparison, and one worked out from expressions.
        ExpectEveryWay("SELECT id FROM (SELECT id, a " + op + " b AS yes FROM pairs) q WHERE yes = 1", want);
        ExpectEveryWay("SELECT id FROM pairs WHERE a + 0 " + op + " b + 0", want);

        // The same over columns that hold no NULL, where NULL's place is a 0.
        const auto known = PairIds([&](const auto& a, const auto& b) { return Holds(op, a.value_or(0.0), b.value_or(0.0)); });
        ExpectEveryWay("SELECT id FROM pairs WHERE c " + op + " d", known);
        ExpectEveryWay("SELECT id FROM pairs WHERE NOT (c " + kOpposites[o] + " d)", known);
    }
}

TEST_F(ParallelNaNTest, AColumnWithAValue) {
    for (size_t j = 0; j < kSpecials.size(); ++j) {
        const Special& s = kSpecials[j];
        for (size_t o = 0; o < kOps.size(); ++o) {
            const std::string& op = kOps[o];
            std::vector<std::string> want;
            for (size_t i = 0; i < kSpecials.size(); ++i) {
                if (Holds(op, kSpecials[i].value, s.value)) want.push_back(std::to_string(i));
            }
            ExpectEveryWay("SELECT id FROM one WHERE f " + op + " " + s.sql, want);
            ExpectEveryWay("SELECT id FROM one WHERE " + s.sql + " " + kFlipped[o] + " f", want);
            if (s.value) ExpectEveryWay("SELECT id FROM one WHERE f IS NOT NULL AND NOT (f " + kOpposites[o] + " " + s.sql + ")", want);

            // Both sides values, folded before any row is read.
            for (const Special& left : kSpecials) {
                const std::vector<std::string> folded = Holds(op, left.value, s.value) ? std::vector<std::string>{"0"} : std::vector<std::string>{};
                EXPECT_EQ(Rows("SELECT id FROM one WHERE id = 0 AND " + left.sql + " " + op + " " + s.sql, QueryOptions{}), folded) << left.text << " " << op << " " << s.text;
            }
        }
    }
}

TEST_F(ParallelNaNTest, BetweenAndInLists) {
    std::vector<std::string> in, not_in, between, outside;
    for (size_t i = 0; i < kSpecials.size(); ++i) {
        const std::optional<double>& f = kSpecials[i].value;
        if (!f) continue;
        const bool listed = Order(*f, 1.5) == 0 || Order(*f, 0.0) == 0;
        (listed ? in : not_in).push_back(std::to_string(i));
        const bool inside = Order(*f, -1.5) >= 0 && Order(*f, 1.5) <= 0;
        (inside ? between : outside).push_back(std::to_string(i));
    }
    ExpectEveryWay("SELECT id FROM one WHERE f IN (1.5, 0, 77.25)", in);
    ExpectEveryWay("SELECT id FROM one WHERE f NOT IN (1.5, 0, 77.25)", not_in);
    ExpectEveryWay("SELECT id FROM one WHERE f BETWEEN -1.5 AND 1.5", between);
    ExpectEveryWay("SELECT id FROM one WHERE f NOT BETWEEN -1.5 AND 1.5", outside);
    ExpectEveryWay("SELECT id FROM one WHERE f IN (" + kNaNSql + ", 7)", {"6", "7"});
    ExpectEveryWay("SELECT id FROM one WHERE f NOT IN (" + kNaNSql + ", 7)", {"0", "1", "2", "3", "4", "5"});
    ExpectEveryWay("SELECT id FROM one WHERE f BETWEEN 1.5 AND " + kNaNSql, {"4", "5", "6", "7"});
}

TEST_F(ParallelNaNTest, EveryWayOfJoining) {
    const auto pairs = [](const std::string& op) {
        std::vector<std::string> rows;
        for (size_t i = 0; i < kSpecials.size(); ++i) {
            for (size_t j = 0; j < kSpecials.size(); ++j) {
                if (Holds(op, kSpecials[i].value, kSpecials[j].value)) rows.push_back(std::to_string(i) + "|" + std::to_string(j));
            }
        }
        return rows;
    };
    for (size_t o = 0; o < kOps.size(); ++o) {
        const std::string& op = kOps[o];
        const std::vector<std::string> want = pairs(op);
        const std::string residual = "SELECT x.id, y.id FROM one x JOIN one y ON x.k = y.k AND x.f " + op + " y.f";
        if (op != "=") EXPECT_NE(DumpOf(residual).find("HashJoin"), std::string::npos) << DumpOf(residual);
        ExpectEveryWay(residual, want);

        // An equality over expressions is no hash key, so it's a nested loop too.
        const std::string loop = "SELECT x.id, y.id FROM one x JOIN one y ON x.f + 0 " + op + " y.f + 0";
        EXPECT_NE(DumpOf(loop).find("NestedLoopJoin"), std::string::npos) << DumpOf(loop);
        ExpectEveryWay(loop, want);
        ExpectEveryWay("SELECT x.id, y.id FROM one x, one y WHERE CASE WHEN x.f " + op + " y.f THEN 1 ELSE 0 END = 1", want);
    }

    // The hash key alone, as each join; row 8 is the NULL, which meets nothing.
    const std::vector<std::string> equal = pairs("=");
    const std::string key = "SELECT x.id, y.id FROM one x JOIN one y ON x.f = y.f";
    EXPECT_NE(DumpOf(key).find("HashJoin"), std::string::npos) << DumpOf(key);
    ExpectEveryWay(key, equal);
    std::vector<std::string> padded = equal;
    padded.push_back("8|NULL");
    ExpectEveryWay("SELECT x.id, y.id FROM one x LEFT JOIN one y ON x.f = y.f", padded);
    padded.push_back("NULL|8");
    ExpectEveryWay("SELECT x.id, y.id FROM one x FULL JOIN one y ON x.f = y.f", padded);
    ExpectEveryWay("SELECT id FROM one WHERE f IN (SELECT f FROM one WHERE id IN (4, 7, 8))", {"4", "6", "7"});
    ExpectEveryWay("SELECT id FROM one WHERE f NOT IN (SELECT f FROM one WHERE id IN (4, 7))", {"0", "1", "2", "3", "5"});
    ExpectEveryWay("SELECT id FROM one WHERE NOT EXISTS (SELECT 1 FROM one y WHERE y.f = one.f AND y.id IN (4, 7))", {"0", "1", "2", "3", "5", "8"});
}

// Every bound through the index, through the scan, and by hand.
TEST_F(ParallelNaNTest, AnIndexScanAndAScanThatSkipsAgree) {
    ASSERT_NO_FATAL_FAILURE(LoadBig());
    // Inside a group's numbers, at their ends, between two of them and past them all.
    const std::vector<std::pair<std::string, double>> values = {{"250.5", 250.5}, {"0", 0.0}, {"499.5", 499.5}, {"5000", 5000.0}, {"5499.5", 5499.5}, {"100000", 100000.0}, {"0.25", 0.25}};
    const auto answer = [](const std::function<bool(const std::optional<double>&)>& keep) {
        uint64_t rows = 0, sum = 0;
        for (uint32_t id = 0; id < kBigRows; ++id) {
            if (!keep(BigF(id))) continue;
            ++rows;
            sum += id;
        }
        return std::vector<std::string>{std::to_string(rows) + "|" + (rows == 0 ? "NULL" : std::to_string(sum) + ".0")};
    };
    const auto check = [&](const std::string& term, const std::vector<std::string>& want) {
        const std::string sql = "SELECT count(*), sum(id) FROM big WHERE " + term;
        for (const bool indexed : {false, true}) {
            db_->SetColumnarScanCosts(indexed ? ColumnarScanCosts{0.0, 0.0, -1.0, 0.0} : ColumnarScanCosts{0.0, 0.0, 1.0, 0.0});
            EXPECT_EQ(DumpOf(sql).find("IndexScan") != std::string::npos, indexed) << DumpOf(sql);
            for (const unsigned threads : {1u, kThreads}) {
                QueryOptions options;
                options.threads = threads;
                EXPECT_EQ(Rows(sql, options), want) << sql << (indexed ? ", by the index" : ", by a scan") << ", " << threads << " threads";
            }
        }
        db_->SetColumnarScanCosts(std::nullopt);
    };
    for (const auto& bound : values) {
        for (size_t o = 0; o < kOps.size(); ++o) {
            if (kOps[o] == "<>") continue;  // never an index bound
            const auto want = answer([&](const auto& f) { return Holds(kOps[o], f, bound.second); });
            check("f " + kOps[o] + " " + bound.first, want);
            check(bound.first + " " + kFlipped[o] + " f", want);
        }
    }
    check("f >= 499.5 AND f <= 5000", answer([](const auto& f) { return Holds(">=", f, 499.5) && Holds("<=", f, 5000.0); }));
    check("f BETWEEN 5499.5 AND 6000", answer([](const auto& f) { return Holds(">=", f, 5499.5) && Holds("<=", f, 6000.0); }));
    check("f > 5499.5 AND f >= 7", answer([](const auto& f) { return Holds(">", f, 5499.5); }));

    // Past every number only the groups holding a NaN are read, and they are.
    const auto stmt = Parser("SELECT id FROM big WHERE f > 100000").Parse();
    const ColumnarTable& table = *db_->GetCatalog()->GetTable("big")->columnar;
    std::vector<size_t> read;
    for (size_t g = 0; g < table.RowGroupCount(); ++g) {
        if (CostModel::MayMatch({stmt->where_clause.get()}, table.GroupRanges(g))) read.push_back(g);
    }
    EXPECT_EQ(read, (std::vector<size_t>{2, 4}));
}

// SQL can't write a NaN as a literal, but a literal holding one still bounds an index right.
TEST_F(ParallelNaNTest, ANaNLiteralBoundsAnIndex) {
    ASSERT_NO_FATAL_FAILURE(LoadBig());
    for (const std::string op : {"=", "<", "<=", ">", ">="}) {
        size_t want = 0;
        for (uint32_t id = 0; id < kBigRows; ++id) want += Holds(op, BigF(id), kNaN) ? 1 : 0;
        for (const double nan : {kNaN, -kNaN}) {
            for (const bool indexed : {false, true}) {
                db_->SetColumnarScanCosts(indexed ? ColumnarScanCosts{0.0, 0.0, -1.0, 0.0} : ColumnarScanCosts{0.0, 0.0, 1.0, 0.0});
                auto stmt = Parser("SELECT id FROM big WHERE f " + op + " 1.5").Parse();
                MakeNaN(*stmt->where_clause, nan);
                const auto plan = PlanOf(std::move(*stmt));
                db_->SetColumnarScanCosts(std::nullopt);
                EXPECT_EQ(test::DumpPlan(*plan).find("IndexScan") != std::string::npos, indexed) << test::DumpPlan(*plan);
                EXPECT_EQ(CountRows(*plan), want) << op << (indexed ? ", by the index" : ", by a scan");
            }
        }
    }
}

// f IN (NaN, 1.5) is one probe of a list for numbers; a NaN in it has to be found all the same.
TEST_F(ParallelNaNTest, ANaNLiteralInAnInList) {
    auto in = Parser("SELECT id FROM one WHERE f IN (7, 1.5)").Parse();
    MakeNaN(*static_cast<BinaryOp&>(*in->where_clause).left, -kNaN);
    EXPECT_EQ(CountRows(*PlanOf(std::move(*in))), 3u);
    auto not_in = Parser("SELECT id FROM one WHERE f NOT IN (7, 1.5)").Parse();
    MakeNaN(*static_cast<BinaryOp&>(*not_in->where_clause).left, kNaN);
    EXPECT_EQ(CountRows(*PlanOf(std::move(*not_in))), 5u);
}

// big's NaNs, of both signs in turn, are five batches of one key: id alone orders them, a page
// can start and end among them, and DISTINCT ON keeps one, within a batch and past its edge.
TEST_F(ParallelNaNTest, SortKeysAndDistinctOnTieEveryNaN) {
    ASSERT_NO_FATAL_FAILURE(LoadBig());
    // The NaNs, the NULLs and a few numbers, out of four row groups.
    const std::string from = " FROM big WHERE f > 5490 OR f IS NULL ORDER BY ";
    // Their ids by f, then id, written by hand.
    const auto sorted = [](bool descending, bool nulls_first, bool id_descending) {
        std::vector<std::pair<std::optional<double>, uint32_t>> rows;
        for (uint32_t id = 0; id < kBigRows; ++id) {
            const std::optional<double> f = BigF(id);
            if (!f || Holds(">", f, 5490.0)) rows.emplace_back(f, id);
        }
        std::sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) {
            if (a.first.has_value() != b.first.has_value()) return a.first.has_value() != nulls_first;
            const int c = a.first ? Order(*a.first, *b.first) : 0;
            if (c != 0) return descending ? c > 0 : c < 0;
            return id_descending ? a.second > b.second : a.second < b.second;
        });
        return rows;
    };
    const auto check = [](const std::string& sql, const std::vector<std::string>& want) {
        SCOPED_TRACE(sql);
        for (const bool spill : {false, true}) {
            for (const unsigned threads : {1u, kThreads}) {
                QueryOptions options;
                options.threads = threads;
                options.spill_everything = spill;
                const std::vector<std::string> got = OrderedRowsOf(db_->ExecuteSQL(sql, options));
                EXPECT_TRUE(got == want) << threads << " threads" << (spill ? ", spilled" : "") << ": " << got.size() << " rows, expected " << want.size();
                if (spill) EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << threads << " threads";
            }
        }
    };
    for (const auto& [order, descending, nulls_first, id_descending] : std::vector<std::tuple<std::string, bool, bool, bool>>{
             {"f, id", false, false, false},
             {"f DESC, id", true, true, false},
             {"f NULLS FIRST, id DESC", false, true, true},
             {"f DESC NULLS LAST, id DESC", true, false, true}}) {
        const auto rows = sorted(descending, nulls_first, id_descending);
        const auto is_nan = [](const auto& row) { return row.first && std::isnan(*row.first); };
        const auto first = static_cast<size_t>(std::find_if(rows.begin(), rows.end(), is_nan) - rows.begin());
        const auto nans = static_cast<size_t>(std::count_if(rows.begin(), rows.end(), is_nan));
        ASSERT_GT(nans, 5u * 2048u);

        // The whole order, then pages: up to a NaN, from one to another, and from one to the end.
        const auto page = [&](size_t from, size_t to) {
            std::vector<std::string> ids;
            for (size_t i = from; i < to; ++i) ids.push_back(std::to_string(rows[i].second));
            return ids;
        };
        const std::string sql = "SELECT id" + from + order;
        check(sql, page(0, rows.size()));
        check(sql + " LIMIT " + std::to_string(first + 3000), page(0, first + 3000));
        check(sql + " LIMIT 5000 OFFSET " + std::to_string(first + 101), page(first + 101, first + 5101));
        check(sql + " OFFSET " + std::to_string(first + 2049), page(first + 2049, rows.size()));

        // A row for each f, and one for each pair of f and a quotient of id.
        std::vector<std::string> one, two;
        for (size_t i = 0; i < rows.size(); ++i) {
            const bool same = i > 0 && rows[i].first.has_value() == rows[i - 1].first.has_value() && (!rows[i].first || Order(*rows[i].first, *rows[i - 1].first) == 0);
            const std::string id = std::to_string(rows[i].second);
            if (!same) one.push_back(id);
            if (!same || rows[i].second / 1000 != rows[i - 1].second / 1000) two.push_back(id);
        }
        check("SELECT DISTINCT ON (f) id" + from + order, one);
        const size_t comma = order.rfind(", ");
        const std::string quotient = ", id / 1000" + std::string(id_descending ? " DESC" : "");
        check("SELECT DISTINCT ON (f, id / 1000) id" + from + order.substr(0, comma) + quotient + order.substr(comma), two);
    }
}

// NaNs of any bits are one DISTINCT ON key, within a batch and from one batch to the next.
TEST_F(ParallelNaNTest, DistinctOnTakesNaNsOfAnyBits) {
    const auto nan = [](uint64_t bits) {
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(d));
        return d;
    };
    const double a = nan(0x7FF8000000000000ULL), b = nan(0xFFF8000000000000ULL), c = nan(0x7FF8000000000003ULL);
    const parallel::VType real{parallel::Kind::DOUBLE, 0, false, TypeId::DECIMAL};
    parallel::InputLayout layout;
    layout.slot_of_column = {0, 1};
    layout.slot_types = {real, parallel::VType{}};
    layout.slot_precision = {0, 0};
    layout.slot_nullable = {1, 0};
    std::vector<std::unique_ptr<parallel::CompiledExpr>> keys;
    for (const size_t slot : {size_t{0}, size_t{1}}) {
        ColumnRef ref;
        ref.column_name = "c" + std::to_string(slot);
        ref.bound_index = slot;
        keys.push_back(parallel::CompiledExpr::Compile(ref, layout));
    }
    const parallel::DistinctOnOperator distinct(std::move(keys));
    const auto local = distinct.MakeLocal();

    // Each batch's rows as (f, k), and the places it should keep.
    using Rows = std::vector<std::pair<std::optional<double>, int64_t>>;
    const std::vector<std::pair<Rows, std::vector<uint16_t>>> batches = {
        {{{1.5, 1}, {kInf, 1}, {a, 1}, {b, 1}, {c, 1}}, {0, 1, 2}},
        {{{b, 1}, {a, 1}, {c, 2}, {a, 2}}, {2}},
        {{{c, 2}}, {}},
        {{{b, 2}, {b, 3}, {std::nullopt, 3}}, {1, 2}},
        {{{std::nullopt, 3}, {a, 3}}, {1}},
    };
    for (size_t n = 0; n < batches.size(); ++n) {
        const auto& [rows, want] = batches[n];
        parallel::Batch in, out;
        parallel::ShapeBatch(in, layout.slot_types);
        in.Reset(static_cast<uint32_t>(rows.size()));
        uint8_t* nulls = in.slots[0].MutableNulls();
        for (size_t i = 0; i < rows.size(); ++i) {
            nulls[i] = rows[i].first ? 0 : 1;
            in.slots[0].F64()[i] = rows[i].first.value_or(c);
            in.slots[1].I64()[i] = rows[i].second;
        }
        ASSERT_EQ(distinct.Execute(in, out, local.get()), parallel::OpResult::NEED_INPUT);
        std::vector<uint16_t> kept;
        for (uint32_t i = 0; i < out.Active(); ++i) kept.push_back(out.sel[i]);
        EXPECT_EQ(kept, want) << "batch " << n;
    }
}

// The answers a group, a DISTINCT, a set operation and a window give agree with a join's key.
TEST_F(ParallelNaNTest, GroupsMeetWhatTheKeysMeet) {
    ExpectEveryWay("SELECT count(*), min(id) FROM one GROUP BY f", {"1|0", "1|1", "2|2", "1|4", "1|5", "2|6", "1|8"});
    ExpectEveryWay("SELECT count(DISTINCT f) FROM one", {"6"});
    ExpectEveryWay("SELECT count(*) FROM (SELECT DISTINCT f FROM one) q", {"7"});
    ExpectEveryWay("SELECT count(*) FROM (SELECT f FROM one WHERE id = 6 INTERSECT SELECT f FROM one WHERE id = 7) q", {"1"});
    ExpectEveryWay("SELECT count(*) FROM (SELECT f FROM one EXCEPT SELECT f FROM one WHERE id >= 5) q", {"4"});
    ExpectEveryWay("SELECT id FROM (SELECT id, rank() OVER (ORDER BY f) AS r FROM one) q WHERE r = 7", {"6", "7"});
    // Each group's key joined back meets every row that made it.
    ExpectEveryWay("SELECT one.id, q.n FROM one JOIN (SELECT f, count(*) AS n FROM one GROUP BY f) q ON one.f = q.f", {"0|1", "1|1", "2|2", "3|2", "4|1", "5|1", "6|2", "7|2"});
}

}  // namespace shilmandb
