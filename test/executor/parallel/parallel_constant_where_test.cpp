#include <gtest/gtest.h>

#include "buffer/buffer_pool_manager.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// SELECT without FROM, and a WHERE that folds to false or NULL: the FROM becomes
// rows of constants, so nothing is scanned and no page is read.
namespace shilmandb {
namespace {

constexpr size_t kRows = 65536 + 1000;  // two row groups
constexpr unsigned kThreads = 18;

// One way to run a query.
struct RunConfig {
    std::string name;
    QueryOptions options;
};

// One thread, 18 threads, and 18 threads with every breaker spilling everything.
std::vector<RunConfig> Configs() {
    QueryOptions one;
    one.threads = 1;
    QueryOptions many;
    many.threads = kThreads;
    QueryOptions spilled = many;
    spilled.spill_everything = true;
    return {{"one thread", one}, {"18 threads", many}, {"18 threads, spilled", spilled}};
}

// A result's rows in order, cells joined by '|', NULL as NULL.
std::vector<std::string> RowsIn(const QueryResult& result) {
    std::vector<std::string> rows;
    for (const Tuple& tuple : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            row += (c > 0 ? "|" : "") + (tuple.IsNull(c) ? std::string("NULL") : tuple.GetValue(result.schema, c).ToString());
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

// What fn throws: its SQLSTATE, a space, then its text; or "no error".
std::string StateOf(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

// Just the SQLSTATE fn throws, or "no error".
std::string CodeOf(const std::function<void()>& fn) {
    const std::string state = StateOf(fn);
    return state == "no error" ? state : state.substr(0, 5);
}

// True when a node of this type sits anywhere in the plan.
bool Has(const PlanNode& node, PlanNodeType type) {
    if (node.type == type) return true;
    return std::any_of(node.children.begin(), node.children.end(), [type](const auto& child) { return Has(*child, type); });
}

// The first node of this type, depth first, or null.
const PlanNode* Find(const PlanNode& root, PlanNodeType type) {
    if (root.type == type) return &root;
    for (const auto& child : root.children) {
        if (const PlanNode* found = Find(*child, type)) return found;
    }
    return nullptr;
}

class ParallelConstantWhereTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string pid = std::to_string(::getpid());
        db_file_ = (std::filesystem::temp_directory_path() / ("shilmandb_constant_where_" + pid + ".db")).string();
        std::filesystem::remove(db_file_);
        db_ = std::make_unique<Database>(db_file_, 512);

        std::vector<std::string> t_rows;
        for (size_t r = 0; r < kRows; ++r) t_rows.push_back(std::to_string(r) + "|" + std::to_string(r % 7) + "|name" + std::to_string(r % 13) + "|");
        Load("t", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER), Column("c", TypeId::VARCHAR)}), t_rows);
        Load("u", Schema({Column("a", TypeId::INTEGER), Column("c", TypeId::VARCHAR, true)}), {"1|x|", "2|\\N|", "3|z|"});
        Load("v", Schema({Column("k", TypeId::INTEGER), Column("s", TypeId::VARCHAR)}), {"1|p|", "2|q|"});
        Load("e", Schema({Column("a", TypeId::INTEGER)}), {});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(db_file_);
    }

    // Loads .tbl lines into a new columnar table.
    void Load(const std::string& name, const Schema& schema, const std::vector<std::string>& lines) {
        const std::string path = db_file_ + "." + name + ".tbl";
        {
            std::ofstream out(path, std::ios::trunc);
            for (const auto& line : lines) out << line << '\n';
        }
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    // The database's plan for sql, and its planner's join report.
    std::pair<std::unique_ptr<PlanNode>, JoinOrderInfo> PlanOf(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        auto plan = planner.Plan(std::move(*Parser(sql).Parse()));
        return {std::move(plan), planner.GetJoinOrderInfo()};
    }

    // Pages the buffer pool handed out so far: hits and misses.
    uint64_t Fetches() const { return db_->GetBufferPoolManager()->GetHitCount() + db_->GetBufferPoolManager()->GetMissCount(); }

    std::string db_file_;
    std::unique_ptr<Database> db_;
};

TEST_F(ParallelConstantWhereTest, SelectWithoutFromAnswers) {
    const std::vector<std::pair<std::string, std::vector<std::string>>> cases = {
        {"SELECT 1", {"1"}},
        {"SELECT 1 + 2 AS x, 'a' AS y, NULL AS z, 2.50 AS w", {"3|a|NULL|2.5"}},
        {"SELECT 'abc'", {"abc"}},
        {"SELECT DATE '2024-02-29' AS d", {"2024-02-29"}},
        {"SELECT count(*)", {"1"}},
        {"SELECT count(*), sum(1), max(2) WHERE false", {"0|NULL|NULL"}},
        {"SELECT 1 WHERE false", {}},
        {"SELECT 1 WHERE 1 = 0", {}},
        {"SELECT 1 WHERE NULL", {}},
        {"SELECT 1 WHERE 1 IN (2, NULL)", {}},
        {"SELECT 1 WHERE true", {"1"}},
        {"SELECT 1 WHERE NOT false", {"1"}},
        {"SELECT 1 WHERE 'a' LIKE 'a'", {"1"}},  // not folded: a filter over the one row
        {"SELECT 1 WHERE 'a' LIKE 'b'", {}},
        {"SELECT true, false", {"1|0"}},
        {"SELECT 1 AS x ORDER BY x", {"1"}},
        {"SELECT 1 AS x, 2 AS y ORDER BY y DESC", {"1|2"}},
        {"SELECT DISTINCT 1, 2", {"1|2"}},
        {"SELECT 1 GROUP BY 1", {"1"}},
        {"SELECT 1 HAVING 1 = 0", {}},
        {"SELECT 1 LIMIT 0", {}},
        {"SELECT 1 OFFSET 1", {}},
        {"SELECT count(DISTINCT 1)", {"1"}},
    };
    for (const auto& config : Configs()) {
        for (const auto& [sql, want] : cases) {
            EXPECT_EQ(RowsIn(db_->ExecuteSQL(sql, config.options)), want) << sql << " (" << config.name << ")";
        }
    }
}

TEST_F(ParallelConstantWhereTest, SelectWithoutFromErrors) {
    EXPECT_EQ(StateOf([&] { (void)db_->ExecuteSQL("SELECT a"); }), "42703 column \"a\" does not exist");
    EXPECT_EQ(StateOf([&] { (void)db_->ExecuteSQL("SELECT t.a"); }), "42P01 missing FROM-clause entry for table \"t\"");
    EXPECT_EQ(StateOf([&] { (void)db_->ExecuteSQL("SELECT *"); }), "42601 SELECT * with no tables specified is not valid");
    EXPECT_EQ(StateOf([&] { (void)db_->ExecuteSQL("SELECT *, 1"); }), "42601 SELECT * with no tables specified is not valid");
    EXPECT_EQ(CodeOf([&] { (void)db_->ExecuteSQL("SELECT 1 / 0"); }), "22012");
    EXPECT_EQ(CodeOf([&] { (void)db_->ExecuteSQL("SELECT 1 WHERE 1 / 0 = 1"); }), "22012");
}

// One row with no columns serves as the FROM; the report names no table.
TEST_F(ParallelConstantWhereTest, SelectWithoutFromPlansOneRow) {
    const auto [plan, info] = PlanOf("SELECT 1 + 2 AS x");
    ASSERT_EQ(plan->type, PlanNodeType::PROJECTION);
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::VALUES);
    const auto& values = static_cast<const ValuesPlanNode&>(*plan->children[0]);
    EXPECT_EQ(values.rows.size(), 1u);
    EXPECT_EQ(values.output_schema.GetColumnCount(), 0u);
    EXPECT_TRUE(values.children.empty());
    EXPECT_EQ(test::DumpPlan(*plan), "Projection\n| schema: x INTEGER\n| exprs: (INTEGER:1 + INTEGER:2)\n  Values\n  | schema: \n  | rows: 1\n");

    EXPECT_TRUE(info.tables.empty());
    EXPECT_TRUE(info.order.empty());
    EXPECT_TRUE(info.est_scan_rows.empty());
    EXPECT_TRUE(info.est_step_rows.empty());
    EXPECT_TRUE(info.edges.empty());
    EXPECT_EQ(info.source, JoinOrderSource::SINGLE_TABLE);

    QueryOptions options;
    options.analyze = true;
    const QueryResult result = db_->ExecuteSQL("SELECT 1 + 2 AS x", options);
    EXPECT_TRUE(result.profile.step_rows.empty());
    EXPECT_TRUE(result.profile.scan_rows.empty());
    ASSERT_EQ(result.profile.operators.size(), 2u);
    EXPECT_EQ(result.profile.operators[0].name, "Projection");
    EXPECT_EQ(result.profile.operators[1].name, "Values");
    EXPECT_EQ(result.profile.operators[1].rows, 1u);
    EXPECT_EQ(db_->ExplainJoinOrder("SELECT 1").tables.size(), 0u);
}

// A WHERE that folds to false or NULL builds no scan: no morsel, no page.
// Each case has a twin with no FROM, planned the same above its rows.
TEST_F(ParallelConstantWhereTest, FoldedWhereReadsNothing) {
    struct Case {
        std::string sql;
        std::string twin;
        std::vector<std::string> want;
        std::vector<std::string> tables;
    };
    const std::vector<Case> cases = {
        {"SELECT count(*) FROM t WHERE false", "SELECT count(*) WHERE false", {"0"}, {"t"}},
        {"SELECT count(*) FROM t WHERE 1 = 0", "SELECT count(*) WHERE false", {"0"}, {"t"}},
        {"SELECT count(*) FROM t WHERE NULL", "SELECT count(*) WHERE false", {"0"}, {"t"}},
        {"SELECT count(*) FROM t WHERE 1 IN (2, NULL)", "SELECT count(*) WHERE false", {"0"}, {"t"}},
        {"SELECT count(*) FROM t WHERE a > 5 AND false", "SELECT count(*) WHERE false", {"0"}, {"t"}},
        {"SELECT a, c FROM t WHERE false", "SELECT 1 WHERE false", {}, {"t"}},
        {"SELECT count(*), sum(t.b) FROM t, u WHERE t.a = u.a AND NULL", "SELECT count(*), sum(1) WHERE false", {"0|NULL"}, {"t", "u"}},
        {"SELECT count(*) FROM t JOIN u ON t.a = u.a JOIN v ON v.k = u.a WHERE 1 = 0", "SELECT count(*) WHERE false", {"0"}, {"t", "u", "v"}},
        {"SELECT count(*) FROM t LEFT JOIN u ON t.a = u.a WHERE false", "SELECT count(*) WHERE false", {"0"}, {"t", "u"}},
        {"SELECT count(*) FROM t JOIN u ON false", "SELECT count(*) WHERE false", {"0"}, {"t", "u"}},
        {"SELECT count(*) FROM t JOIN u ON t.a = u.a AND 1 = 0", "SELECT count(*) WHERE false", {"0"}, {"t", "u"}},
        {"SELECT count(*) FROM t, u JOIN v ON NULL", "SELECT count(*) WHERE false", {"0"}, {"t", "u", "v"}},
        {"SELECT b, count(*) FROM t WHERE false GROUP BY b", "SELECT 1, count(*) WHERE false GROUP BY 1", {}, {"t"}},
        {"SELECT count(*) FROM t WHERE false HAVING count(*) = 0", "SELECT count(*) WHERE false HAVING count(*) = 0", {"0"}, {"t"}},
    };
    for (const auto& config : Configs()) {
        for (const auto& c : cases) {
            (void)db_->ExecuteSQL(c.twin, config.options);
            const uint64_t twin_morsels = db_->LastParallelStats().morsels;
            const uint64_t before = Fetches();
            EXPECT_EQ(RowsIn(db_->ExecuteSQL(c.sql, config.options)), c.want) << c.sql << " (" << config.name << ")";
            EXPECT_EQ(Fetches(), before) << c.sql << " read a page (" << config.name << ")";
            EXPECT_EQ(db_->LastParallelStats().morsels, twin_morsels) << c.sql << " ran a scan morsel (" << config.name << ")";
        }
    }

    for (const auto& c : cases) {
        const auto [plan, info] = PlanOf(c.sql);
        EXPECT_TRUE(Has(*plan, PlanNodeType::VALUES)) << c.sql;
        EXPECT_FALSE(Has(*plan, PlanNodeType::SEQ_SCAN) || Has(*plan, PlanNodeType::INDEX_SCAN)) << c.sql;
        EXPECT_FALSE(Has(*plan, PlanNodeType::HASH_JOIN) || Has(*plan, PlanNodeType::NESTED_LOOP_JOIN)) << c.sql;
        const auto* values = static_cast<const ValuesPlanNode*>(Find(*plan, PlanNodeType::VALUES));
        EXPECT_TRUE(values->rows.empty()) << c.sql;

        // The report: the tables as written, each expected to keep nothing, and no order.
        EXPECT_EQ(info.tables, c.tables) << c.sql;
        EXPECT_EQ(info.est_scan_rows, std::vector<double>(c.tables.size(), 0.0)) << c.sql;
        EXPECT_TRUE(info.order.empty()) << c.sql;
        EXPECT_TRUE(info.est_step_rows.empty()) << c.sql;
        EXPECT_EQ(db_->ExplainJoinOrder(c.sql).tables, c.tables) << c.sql;

        QueryOptions options;
        options.analyze = true;
        const QueryResult analyzed = db_->ExecuteSQL(c.sql, options);
        EXPECT_TRUE(analyzed.profile.step_rows.empty()) << c.sql;
        EXPECT_TRUE(analyzed.profile.scan_rows.empty()) << c.sql;
        EXPECT_TRUE(std::any_of(analyzed.profile.operators.begin(), analyzed.profile.operators.end(), [](const OperatorProfile& op) { return op.name == "Values"; })) << c.sql;
    }
}

// The rows of constants carry the FROM's columns, so what reads them still binds,
// and a term reading columns stays above them as a filter.
TEST_F(ParallelConstantWhereTest, FoldedFromKeepsItsColumns) {
    const auto [plan, info] = PlanOf("SELECT c FROM t WHERE a > 5 AND false");
    EXPECT_EQ(test::DumpPlan(*plan),
              "Projection\n| schema: c VARCHAR\n| exprs: c@2\n"
              "  Filter\n  | schema: a INTEGER, b INTEGER, c VARCHAR\n  | predicate: (a@0 > INTEGER:5)\n"
              "    Values\n    | schema: a INTEGER, b INTEGER, c VARCHAR\n    | rows: 0\n");

    // A LEFT join's right columns may be NULL there too.
    const auto [left, left_info] = PlanOf("SELECT u.c FROM t LEFT JOIN u ON t.a = u.a WHERE NULL");
    const auto* values = static_cast<const ValuesPlanNode*>(Find(*left, PlanNodeType::VALUES));
    ASSERT_NE(values, nullptr);
    ASSERT_EQ(values->output_schema.GetColumnCount(), 5u);
    EXPECT_FALSE(values->output_schema.GetColumn(0).nullable);
    EXPECT_TRUE(values->output_schema.GetColumn(3).nullable);
    EXPECT_TRUE(values->output_schema.GetColumn(4).nullable);
}

// A term that folds to true is dropped: the plan is the one without it.
TEST_F(ParallelConstantWhereTest, TrueTermsAreDropped) {
    const std::string plain = test::DumpPlan(*PlanOf("SELECT a FROM t WHERE a < 5").first);
    for (const std::string sql : {"SELECT a FROM t WHERE true AND a < 5", "SELECT a FROM t WHERE a < 5 AND 1 = 1",
                                  "SELECT a FROM t WHERE NOT false AND a < 5 AND 1 IN (1, NULL)"}) {
        EXPECT_EQ(test::DumpPlan(*PlanOf(sql).first), plain) << sql;
        EXPECT_EQ(RowsIn(db_->ExecuteSQL(sql + " ORDER BY a")), (std::vector<std::string>{"0", "1", "2", "3", "4"})) << sql;
    }
    const std::string joined = test::DumpPlan(*PlanOf("SELECT t.a FROM t JOIN u ON t.a = u.a").first);
    EXPECT_EQ(test::DumpPlan(*PlanOf("SELECT t.a FROM t JOIN u ON t.a = u.a AND 2 > 1").first), joined);
}

// A fold that throws raises Postgres's code at plan time, even over an empty table,
// after the errors Postgres finds first; AND stops at a false, as in Postgres.
TEST_F(ParallelConstantWhereTest, FoldErrorsAtPlanTime) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"SELECT a FROM e WHERE 1 / 0 = 1", "22012"},
        {"SELECT a FROM e WHERE 2147483647 + 1 > 0", "22003"},
        {"SELECT count(*) FROM e JOIN u ON 1 / 0 = 1", "22012"},
        {"SELECT count(*) FROM e LEFT JOIN u ON 1 / 0 = 1", "22012"},
        {"SELECT count(*) FROM t JOIN u ON false WHERE 1 / 0 = 1", "22012"},
        {"SELECT count(*) FROM t WHERE 1 / 0 = 1 AND false", "22012"},
        {"SELECT count(*) FROM t WHERE NULL AND 1 / 0 = 1", "22012"},
        {"SELECT a, count(*) FROM t WHERE 1 / 0 = 1", "42803"},
        {"SELECT count(*) FROM t WHERE false AND 1 / 0 = 1", "no error"},
        {"SELECT count(*) FROM t WHERE true OR 1 / 0 = 1", "no error"},
        {"SELECT 1 WHERE CASE WHEN false THEN 1 / 0 = 1 ELSE true END", "no error"},
    };
    for (const auto& c : cases) {
        const std::string& sql = c.first;
        EXPECT_EQ(CodeOf([&] { (void)db_->ExplainJoinOrder(sql); }), c.second) << sql;
        EXPECT_EQ(CodeOf([&] { (void)db_->ExecuteSQL(sql); }), c.second) << sql;
    }
    EXPECT_EQ(StateOf([&] { (void)db_->ExecuteSQL("SELECT a FROM e WHERE 1 / 0 = 1"); }), "22012 division by zero");
    EXPECT_EQ(StateOf([&] { (void)db_->ExecuteSQL("SELECT a FROM e WHERE 2147483647 + 1 > 0"); }), "22003 integer out of range");
}

// A LEFT join's own ON never empties the FROM: a false ON pads each row.
TEST_F(ParallelConstantWhereTest, LeftJoinOnFalsePadsEveryRow) {
    const std::string all = std::to_string(kRows);
    for (const std::string on : {"false", "NULL", "1 = 0", "t.a = u.a AND false", "false AND t.a = u.a"}) {
        const std::string sql = "SELECT count(*), count(u.a), count(t.a) FROM t LEFT JOIN u ON " + on;
        for (const auto& config : Configs()) {
            EXPECT_EQ(RowsIn(db_->ExecuteSQL(sql, config.options)), (std::vector<std::string>{all + "|0|" + all})) << sql << " (" << config.name << ")";
        }
        const auto [plan, info] = PlanOf(sql);
        EXPECT_TRUE(Has(*plan, PlanNodeType::SEQ_SCAN)) << sql;
        EXPECT_FALSE(Has(*plan, PlanNodeType::VALUES)) << sql;
        EXPECT_EQ(info.order, (std::vector<int>{0, 1})) << sql;
    }
    EXPECT_EQ(RowsIn(db_->ExecuteSQL("SELECT t.a, u.c FROM t LEFT JOIN u ON false WHERE t.a < 3 ORDER BY t.a")),
              (std::vector<std::string>{"0|NULL", "1|NULL", "2|NULL"}));
    EXPECT_EQ(RowsIn(db_->ExecuteSQL("SELECT count(*) FROM t LEFT JOIN u ON true")), (std::vector<std::string>{std::to_string(kRows * 3)}));
}

// Without parallel planning nothing new is built: no FROM is refused after names
// resolve, and a constant WHERE term stays the filter it was.
TEST_F(ParallelConstantWhereTest, BarePlannerKeepsItsShapes) {
    const auto bare_state = [&](const std::string& sql) {
        Planner bare(db_->GetCatalog());
        return StateOf([&] { (void)bare.Plan(std::move(*Parser(sql).Parse())); });
    };
    for (const std::string sql : {"SELECT 1", "SELECT count(*)", "SELECT 1 WHERE false", "SELECT DISTINCT 1"}) {
        EXPECT_EQ(bare_state(sql), "0A000 SELECT without FROM isn't supported yet") << sql;
    }
    EXPECT_EQ(bare_state("SELECT a"), "42703 column \"a\" does not exist");
    EXPECT_EQ(bare_state("SELECT a FROM e WHERE 1 / 0 = 1"), "no error");

    Planner bare(db_->GetCatalog());
    const auto plan = bare.Plan(std::move(*Parser("SELECT a FROM t WHERE 1 = 0").Parse()));
    EXPECT_FALSE(Has(*plan, PlanNodeType::VALUES));
    ASSERT_EQ(plan->children[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode&>(*plan->children[0]).predicate.get()), "(INTEGER:1 = INTEGER:0)");
    EXPECT_EQ(plan->children[0]->children[0]->type, PlanNodeType::SEQ_SCAN);
}

}  // namespace
}  // namespace shilmandb
