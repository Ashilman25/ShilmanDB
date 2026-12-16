#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "common/sql_state.hpp"
#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "parser/parser.hpp"
#include "planner/join_graph.hpp"
#include "planner/join_order_optimizer.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "sql/sql_test_file.hpp"

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif

// Uncorrelated subqueries planned as joins: semi and anti joins for filters in WHERE,
// mark and single joins for values, each placed where what it reads exists.
namespace shilmandb {
namespace {

// A result's rows as text, NULL cells as NULL, sorted.
std::vector<std::string> RowsOf(const QueryResult& r) {
    std::vector<std::string> rows;
    for (const Tuple& t : r.tuples) {
        std::string row;
        for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + (t.IsNull(c) ? std::string("NULL") : t.GetValue(r.schema, c).ToString());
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

// The lines of a plan dump that start a node, with how deep each sits.
struct DumpLine {
    int depth;
    std::string text;
};

std::vector<DumpLine> NodeLines(const std::string& dump) {
    std::vector<DumpLine> out;
    std::istringstream in(dump);
    std::string line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(' ');
        if (first == std::string::npos || line[first] == '|') continue;
        out.push_back(DumpLine{static_cast<int>(first / 2), line.substr(first)});
    }
    return out;
}

// The index of the first node line starting with prefix; -1 for none.
int FindNode(const std::vector<DumpLine>& lines, const std::string& prefix) {
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].text.rfind(prefix, 0) == 0) return static_cast<int>(i);
    }
    return -1;
}

// How many times needle appears in text.
size_t Count(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

}  // namespace

// The SQL harness's fixtures, the probes' small tables and TPC-H-shaped ones.
class SubqueryPlanTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_subquery_plan_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 1024);
        test::LoadSqlFixtures(*db_, std::string(SQL_TEST_DIR) + "/fixtures");

        const auto ints = [](std::initializer_list<const char*> names) {
            std::vector<Column> columns;
            for (const char* name : names) columns.emplace_back(name, TypeId::INTEGER, true);
            return Schema(std::move(columns));
        };
        Load("one", ints({"x"}), "1\n");
        Load("n1", ints({"x"}), "1\n\\N\n");
        Load("n2", ints({"x"}), "\\N\n");
        Load("ez", ints({"x"}), "");
        Load("s12", ints({"y"}), "1\n2\n");
        Load("s12n", ints({"y"}), "1\n2\n\\N\n");
        Load("xs", ints({"x"}), "0\n1\n2\n3\n\\N\n");

        Load("customer", Schema({Column("c_custkey", TypeId::INTEGER), Column("c_name", ColumnType::Varchar(10))}), "1|c1\n2|c2\n3|c3\n");
        Load("orders", Schema({Column("o_orderkey", TypeId::INTEGER), Column("o_custkey", TypeId::INTEGER), Column("o_orderdate", TypeId::DATE)}),
             "10|1|2024-01-01\n11|1|2024-02-01\n12|2|2024-03-01\n13|3|2024-04-01\n");
        Load("lineitem", Schema({Column("l_orderkey", TypeId::INTEGER), Column("l_quantity", TypeId::INTEGER)}), "10|20\n10|15\n11|5\n12|40\n13|10\n13|25\n");
        Load("partsupp", Schema({Column("ps_partkey", TypeId::INTEGER), Column("ps_suppkey", TypeId::INTEGER)}), "1|1\n1|2\n2|3\n3|1\n4|4\n");
        Load("supplier", Schema({Column("s_suppkey", TypeId::INTEGER), Column("s_comment", ColumnType::Varchar(40))}),
             "1|fine\n2|Customer Complaints\n3|fine\n4|more Customer Complaints here\n");
    }

    static void TearDownTestSuite() {
        db_.reset();
        std::filesystem::remove(file_);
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

    // The query's rows, sorted.
    static std::vector<std::string> Rows(const std::string& sql, const QueryOptions& options = {}) { return RowsOf(db_->ExecuteSQL(sql, options)); }

    // The rows at 1 and 18 threads, spilled, and spilled with each build side forced and
    // loads capped; every run must agree. Returns them.
    static std::vector<std::string> EveryWay(const std::string& sql) {
        QueryOptions one;
        one.threads = 1;
        const std::vector<std::string> rows = Rows(sql, one);
        QueryOptions many;
        many.threads = 18;
        EXPECT_EQ(Rows(sql, many), rows) << "18 threads: " << sql;
        QueryOptions spilled = many;
        spilled.spill_everything = true;
        EXPECT_EQ(Rows(sql, spilled), rows) << "spilled: " << sql;
        for (const int side : {0, 1}) {
            const BuildSideScope forced(side);
            const LoadCapScope cap(2);
            EXPECT_EQ(Rows(sql, spilled), rows) << "building side " << side << ", loads capped: " << sql;
        }
        return rows;
    }

    // A plan from the database's planner, as the tests dump it.
    struct Planned {
        std::string dump;
        JoinOrderInfo info;
        OrderRules rules;
    };

    static Planned PlanFor(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        const auto plan = planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        return Planned{test::DumpPlan(*plan), planner.GetJoinOrderInfo(), planner.GetOrderRules()};
    }

    // What running sql throws: its SQLSTATE and text, or "no error".
    static std::string ErrorOf(const std::string& sql) {
        try {
            (void)db_->ExecuteSQL(sql);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    }
};

std::unique_ptr<Database> SubqueryPlanTest::db_;
std::string SubqueryPlanTest::file_;

TEST_F(SubqueryPlanTest, UncorrelatedScalarIsASingleNestedLoop) {
    const Planned planned = PlanFor("SELECT id, (SELECT max(x) FROM one) AS s FROM t");
    EXPECT_NE(planned.dump.find("NestedLoopJoin SINGLE"), std::string::npos) << planned.dump;
    EXPECT_EQ(EveryWay("SELECT id, (SELECT max(x) FROM one) AS s FROM t WHERE id < 4"), Sorted({"1|1", "2|1", "3|1"}));

    // No row is NULL, two rows raise 21000, but only once an outer row reaches the join.
    EXPECT_EQ(EveryWay("SELECT (SELECT x FROM ez) AS s"), Sorted({"NULL"}));
    EXPECT_EQ(EveryWay("SELECT 1 + (SELECT x FROM ez) AS s"), Sorted({"NULL"}));
    EXPECT_EQ(ErrorOf("SELECT (SELECT x FROM n1) AS s"), "21000 more than one row returned by a subquery used as an expression");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k = (SELECT k FROM u) ORDER BY id"), "21000 more than one row returned by a subquery used as an expression");
    EXPECT_EQ(EveryWay("SELECT k FROM e WHERE k = (SELECT k FROM u)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE id > 100 AND k = (SELECT k FROM u)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k = (SELECT max(k) FROM u)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k = (SELECT min(k) + 1 FROM u)"), Sorted({"11", "3", "4"}));

    // A correlated subquery keeps waiting.
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k)"), "0A000 a subquery in an expression isn't supported yet");
}

TEST_F(SubqueryPlanTest, ScalarSitsInsideItsOnlySlot) {
    // t.m > (...) reads t alone: the single join sits on t's scan, below the join with u.
    const std::string sql = "SELECT t.id FROM t JOIN u ON t.k = u.k WHERE t.m > (SELECT avg(price) FROM u)";
    const Planned planned = PlanFor(sql);
    const auto lines = NodeLines(planned.dump);
    const int join = FindNode(lines, "HashJoin");
    const int single = FindNode(lines, "NestedLoopJoin SINGLE");
    ASSERT_GE(join, 0) << planned.dump;
    ASSERT_GT(single, join) << planned.dump;
    EXPECT_GT(lines[static_cast<size_t>(single)].depth, lines[static_cast<size_t>(join)].depth) << planned.dump;
    // The filter reading the value sits right above it, and t's scan right below.
    EXPECT_EQ(lines[static_cast<size_t>(single) - 1].text, "Filter") << planned.dump;
    EXPECT_EQ(lines[static_cast<size_t>(single) + 1].text, "SeqScan t") << planned.dump;
    EXPECT_EQ(EveryWay(sql), Sorted({"8"}));

    // A term reading two slots waits above their join; one reading none above every join.
    const Planned two = PlanFor("SELECT t.id FROM t JOIN u ON t.k = u.k WHERE t.m + u.price > (SELECT max(price) FROM u)");
    const auto two_lines = NodeLines(two.dump);
    EXPECT_LT(FindNode(two_lines, "NestedLoopJoin SINGLE"), FindNode(two_lines, "HashJoin")) << two.dump;
    EXPECT_EQ(EveryWay("SELECT t.id FROM t JOIN u ON t.k = u.k WHERE t.m + u.price > (SELECT max(price) FROM u)"), Sorted({"10", "8"}));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t JOIN u ON t.k = u.k WHERE (SELECT max(x) FROM one) = 1 AND t.id < 3"), Sorted({"1", "1", "2", "2"}));
}

TEST_F(SubqueryPlanTest, HavingScalarSitsAboveTheAggregate) {
    // TPC-H Q11's shape: the value compares with an aggregate, so its join sits above it.
    const std::string sql = "SELECT k, count(*) FROM t GROUP BY k HAVING sum(m) > (SELECT sum(price) * 0.1 FROM u)";
    const Planned planned = PlanFor(sql);
    const auto lines = NodeLines(planned.dump);
    const int single = FindNode(lines, "NestedLoopJoin SINGLE");
    ASSERT_GE(single, 1) << planned.dump;
    EXPECT_EQ(lines[static_cast<size_t>(single) - 1].text, "Filter") << planned.dump;
    EXPECT_EQ(lines[static_cast<size_t>(single) + 1].text, "Aggregate") << planned.dump;
    EXPECT_EQ(EveryWay(sql), Sorted({"2|3", "4|2"}));
    EXPECT_EQ(EveryWay("SELECT k, count(*) FROM t GROUP BY k HAVING count(*) > (SELECT count(*) FROM w WHERE k = 4)"), Sorted({"1|2", "2|3", "3|2", "4|2", "NULL|2"}));
    // In a grouped select list outside an aggregate too; inside one, below it.
    EXPECT_EQ(EveryWay("SELECT k, (SELECT max(x) FROM one) AS s FROM t WHERE k < 3 GROUP BY k"), Sorted({"1|1", "2|1"}));
    EXPECT_EQ(EveryWay("SELECT sum((SELECT max(x) FROM one)) = 12 FROM t"), Sorted({"1"}));
}

TEST_F(SubqueryPlanTest, InIsASemiHashJoin) {
    // TPC-H Q18's shape: the IN is a slot of the join search, after orders, which its key reads.
    const std::string sql =
        "SELECT c_name, o_orderkey, count(*) FROM customer, orders, lineitem "
        "WHERE o_orderkey IN (SELECT l_orderkey FROM lineitem GROUP BY l_orderkey HAVING sum(l_quantity) > 30) "
        "AND c_custkey = o_custkey AND o_orderkey = l_orderkey GROUP BY c_name, o_orderkey";
    const Planned planned = PlanFor(sql);
    EXPECT_NE(planned.dump.find("HashJoin SEMI"), std::string::npos) << planned.dump;
    ASSERT_EQ(planned.info.tables.size(), 4u);
    EXPECT_EQ(planned.info.tables[3], "subquery");
    EXPECT_EQ(planned.info.source, JoinOrderSource::CLASSICAL);
    ASSERT_EQ(planned.rules.special.size(), 1u);
    EXPECT_EQ(planned.rules.special[0].slot, 3);
    EXPECT_EQ(planned.rules.special[0].needs, std::vector<int>{1});
    EXPECT_TRUE(IsValidOrder(planned.info.order, planned.rules));
    EXPECT_EQ(EveryWay(sql), Sorted({"c1|10|2", "c2|12|1", "c3|13|2"}));

    // Each outer row once, however many inner rows match.
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE k IN (SELECT k FROM v)"), Sorted({"9"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k = ANY (SELECT k FROM u WHERE qty > 5)"), Sorted({"10", "11", "12", "3", "4", "5", "7", "8"}));
    // An x that isn't a column loops instead.
    const Planned looped = PlanFor("SELECT id FROM t WHERE k + 1 IN (SELECT k FROM u)");
    EXPECT_NE(looped.dump.find("NestedLoopJoin SEMI"), std::string::npos) << looped.dump;
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k + 1 IN (SELECT k FROM u WHERE k > 4)"), Sorted({"10", "8", "12"}));
}

TEST_F(SubqueryPlanTest, SemiAndAntiEstimates) {
    // 1,000 outer rows over 100 distinct keys; a subquery of 30 rows: a SEMI join keeps
    // 30 / 100 of them, an ANTI join the rest.
    TableStats outer;
    outer.row_count = 1000;
    outer.distinct_counts["k"] = 100;
    TableStats inner;
    inner.row_count = 30;
    JoinEdgeList edges;
    AddEquiPair(edges, 0, "k", 1, "s");
    AddConnection(edges, 0, 1);
    EXPECT_EQ(JoinOrderOptimizer::EstimateStepRows({0, 1}, {outer, inner}, edges, {JoinType::INNER, JoinType::SEMI}), (std::vector<double>{1000.0, 300.0}));
    EXPECT_EQ(JoinOrderOptimizer::EstimateStepRows({0, 1}, {outer, inner}, edges, {JoinType::INNER, JoinType::ANTI}), (std::vector<double>{1000.0, 700.0}));
    // More inner keys than outer ones keep every row.
    inner.row_count = 500;
    EXPECT_EQ(JoinOrderOptimizer::EstimateStepRows({0, 1}, {outer, inner}, edges, {JoinType::INNER, JoinType::SEMI}), (std::vector<double>{1000.0, 1000.0}));
    EXPECT_EQ(JoinOrderOptimizer::EstimateStepRows({0, 1}, {outer, inner}, edges, {JoinType::INNER, JoinType::ANTI}), (std::vector<double>{1000.0, 0.0}));
}

TEST_F(SubqueryPlanTest, SubquerySlotKeepsItsRules) {
    // Past six slots the written order stays, the subquery's slot last.
    const Planned seven = PlanFor("SELECT count(*) FROM t a, t b, t c, t d, t f, t g WHERE a.id = b.id AND b.id = c.id AND c.id = d.id AND d.id = f.id AND f.id = g.id AND a.k IN (SELECT k FROM w)");
    EXPECT_EQ(seven.info.source, JoinOrderSource::WRITTEN);
    EXPECT_EQ(seven.info.order, (std::vector<int>{0, 1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(seven.info.tables.back(), "subquery");

    // A forced order must join it after the slot its key reads.
    const std::string sql = "SELECT t.id FROM t, u WHERE t.id = u.id AND u.k IN (SELECT k FROM w)";
    QueryOptions forced;
    forced.forced_join_order = std::vector<int>{1, 2, 0};
    EXPECT_EQ(RowsOf(db_->ExecuteSQL(sql, forced)), Sorted({"1", "10", "2", "3", "5", "7"}));
    forced.forced_join_order = std::vector<int>{0, 2, 1};
    try {
        (void)db_->ExecuteSQL(sql, forced);
        ADD_FAILURE() << "a forced order joining the subquery before its key's slot ran";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State(), sqlstate::kInvalidParameterValue);
    }
}

TEST_F(SubqueryPlanTest, NotInIsNullAwareUnlessNeitherSideNullable) {
    // TPC-H Q16's shape: neither side can be NULL, so a plain anti join.
    const std::string q16 = "SELECT ps_partkey, ps_suppkey FROM partsupp WHERE ps_suppkey NOT IN (SELECT s_suppkey FROM supplier WHERE s_comment LIKE '%Customer%Complaints%')";
    const Planned plain = PlanFor(q16);
    EXPECT_NE(plain.dump.find("HashJoin ANTI\n"), std::string::npos) << plain.dump;
    EXPECT_EQ(plain.dump.find("null_aware"), std::string::npos) << plain.dump;
    EXPECT_EQ(EveryWay(q16), Sorted({"1|1", "2|3", "3|1"}));

    // A NULL on either side needs the null-aware anti join.
    const Planned aware = PlanFor("SELECT id FROM t WHERE k NOT IN (SELECT k FROM v)");
    EXPECT_NE(aware.dump.find("HashJoin ANTI null_aware"), std::string::npos) << aware.dump;
    // A NULL in S keeps no row; S without one keeps rows with a non-NULL x and no match;
    // an empty S keeps every row, a NULL x included.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k NOT IN (SELECT k FROM v)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k NOT IN (SELECT k FROM v WHERE k IS NOT NULL)"), Sorted({"10"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k NOT IN (SELECT k FROM e)"), Sorted({"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k <> ALL (SELECT k FROM w WHERE k IS NOT NULL)"), Sorted({"5", "7"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k <> ALL (SELECT k FROM w)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE x NOT IN (SELECT y FROM s12)"), Sorted({"0", "3"}));
    // NOT over IN is NOT IN; an x that isn't a column loops with Postgres's NULL rules.
    EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE NOT (x IN (SELECT y FROM s12))"), Sorted({"0", "3"}));
    EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE x + 0 NOT IN (SELECT y FROM s12)"), Sorted({"0", "3"}));
    EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE x + 0 NOT IN (SELECT y FROM s12n)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE x + 0 NOT IN (SELECT x FROM ez)"), Sorted({"0", "1", "2", "3", "NULL"}));

    // As values: TRUE, FALSE or NULL, as Postgres gives them.
    EXPECT_EQ(EveryWay("SELECT x, x IN (SELECT x FROM n1), x NOT IN (SELECT x FROM n1), x <> ALL (SELECT x FROM n1) FROM xs"),
              Sorted({"0|NULL|NULL|NULL", "1|1|0|0", "2|NULL|NULL|NULL", "3|NULL|NULL|NULL", "NULL|NULL|NULL|NULL"}));
    EXPECT_EQ(EveryWay("SELECT x, x IN (SELECT x FROM ez), x NOT IN (SELECT x FROM ez) FROM xs"), Sorted({"0|0|1", "1|0|1", "2|0|1", "3|0|1", "NULL|0|1"}));
    EXPECT_EQ(EveryWay("SELECT x, x IN (SELECT x FROM n2), x NOT IN (SELECT x FROM n2) FROM xs"),
              Sorted({"0|NULL|NULL", "1|NULL|NULL", "2|NULL|NULL", "3|NULL|NULL", "NULL|NULL|NULL"}));
}

TEST_F(SubqueryPlanTest, ExistsDropsItsSelectList) {
    const std::string sql = "SELECT count(*) FROM t WHERE EXISTS (SELECT 1 / (x - x) FROM one)";
    const Planned planned = PlanFor(sql);
    EXPECT_NE(planned.dump.find("NestedLoopJoin SEMI"), std::string::npos) << planned.dump;
    EXPECT_NE(planned.dump.find("Limit"), std::string::npos) << planned.dump;
    EXPECT_EQ(planned.dump.find(" / "), std::string::npos) << planned.dump;
    EXPECT_EQ(EveryWay(sql), Sorted({"12"}));
    EXPECT_EQ(EveryWay("SELECT EXISTS (SELECT 1 / 0) AS e"), Sorted({"1"}));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM ez)"), Sorted({"0"}));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE NOT EXISTS (SELECT 1 FROM ez)"), Sorted({"12"}));
    EXPECT_NE(PlanFor("SELECT count(*) FROM t WHERE NOT EXISTS (SELECT 1 FROM ez)").dump.find("NestedLoopJoin ANTI"), std::string::npos);
    // An aggregate always gives a row; GROUP BY with HAVING may give none.
    EXPECT_EQ(EveryWay("SELECT EXISTS (SELECT count(*) FROM ez) AS e"), Sorted({"1"}));
    EXPECT_EQ(EveryWay("SELECT EXISTS (SELECT k FROM u GROUP BY k HAVING count(*) > 2) AS e"), Sorted({"0"}));
    EXPECT_EQ(EveryWay("SELECT EXISTS (SELECT k FROM u GROUP BY k HAVING count(*) > 1) AS e"), Sorted({"1"}));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u LIMIT 0)"), Sorted({"0"}));
    // Under OR, NOT or CASE it is a mark.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE id = 1 OR EXISTS (SELECT 1 FROM ez)"), Sorted({"1"}));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE id = 1 OR NOT EXISTS (SELECT 1 FROM ez)"), Sorted({"12"}));
}

TEST_F(SubqueryPlanTest, AnyAllThroughMinMaxCounts) {
    // Postgres's answers for x in 0, 1, 2, 3, NULL: x op ANY / ALL over {1, 2}, {1, 2, NULL}
    // and nothing, t / f / N.
    struct Case {
        const char* op;
        const char* any_12;
        const char* all_12;
        const char* any_12n;
        const char* all_12n;
    };
    const std::vector<Case> cases = {
        {"=", "fttfN", "ffffN", "NttNN", "ffffN"},
        {"<>", "ttttN", "tfftN", "ttttN", "NffNN"},
        {"<", "ttffN", "tfffN", "ttNNN", "NfffN"},
        {"<=", "tttfN", "ttffN", "tttNN", "NNffN"},
        {">", "ffttN", "ffftN", "NNttN", "fffNN"},
        {">=", "ftttN", "ffttN", "NtttN", "ffNNN"},
    };
    const auto cell = [](char c) { return c == 't' ? std::string("1") : c == 'f' ? std::string("0") : std::string("NULL"); };
    const char* xs[] = {"0", "1", "2", "3", "NULL"};
    for (const Case& c : cases) {
        const std::string op = c.op;
        const std::string sql = "SELECT x, x " + op + " ANY (SELECT y FROM s12), x " + op + " ALL (SELECT y FROM s12), x " + op + " ANY (SELECT y FROM s12n), x " + op +
                                " ALL (SELECT y FROM s12n), x " + op + " ANY (SELECT x FROM ez), x " + op + " ALL (SELECT x FROM ez) FROM xs";
        std::vector<std::string> expected;
        for (size_t i = 0; i < 5; ++i) {
            expected.push_back(std::string(xs[i]) + "|" + cell(c.any_12[i]) + "|" + cell(c.all_12[i]) + "|" + cell(c.any_12n[i]) + "|" + cell(c.all_12n[i]) + "|0|1");
        }
        EXPECT_EQ(EveryWay(sql), Sorted(expected)) << sql;

        // As WHERE terms: the rows the value is true for; under NOT, false for.
        for (const auto& [quant, values] : {std::make_pair(std::string("ANY"), c.any_12n), std::make_pair(std::string("ALL"), c.all_12n)}) {
            std::vector<std::string> kept;
            std::vector<std::string> dropped;
            for (size_t i = 0; i < 5; ++i) {
                if (values[i] == 't') kept.push_back(xs[i]);
                if (values[i] == 'f') dropped.push_back(xs[i]);
            }
            const std::string term = "x " + op + " " + quant + " (SELECT y FROM s12n)";
            EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE " + term), Sorted(kept)) << term;
            EXPECT_EQ(EveryWay("SELECT x FROM xs WHERE NOT (" + term + ")"), Sorted(dropped)) << term;
        }
    }
    // An ordering ALL over nothing is true even for a NULL x.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE m > ALL (SELECT price FROM u WHERE k = 99)"), Sorted({"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}));
    const Planned planned = PlanFor("SELECT x FROM xs WHERE x > ALL (SELECT y FROM s12)");
    EXPECT_NE(planned.dump.find("NestedLoopJoin SINGLE"), std::string::npos) << planned.dump;
    EXPECT_NE(planned.dump.find("MIN"), std::string::npos) << planned.dump;
    EXPECT_NE(planned.dump.find("MAX"), std::string::npos) << planned.dump;
}

TEST_F(SubqueryPlanTest, MarkInTheSelectList) {
    const Planned in_list = PlanFor("SELECT id, k IN (SELECT k FROM w) FROM t");
    EXPECT_NE(in_list.dump.find("HashJoin MARK null_aware"), std::string::npos) << in_list.dump;
    EXPECT_EQ(EveryWay("SELECT id, k IN (SELECT k FROM w) FROM t"),
              Sorted({"1|1", "2|1", "3|1", "4|1", "5|NULL", "6|NULL", "7|NULL", "8|1", "9|NULL", "10|1", "11|1", "12|1"}));

    const Planned exists = PlanFor("SELECT id, EXISTS (SELECT 1 FROM w WHERE s = 'x') AS e FROM t");
    EXPECT_NE(exists.dump.find("NestedLoopJoin MARK"), std::string::npos) << exists.dump;
    EXPECT_EQ(EveryWay("SELECT id, EXISTS (SELECT 1 FROM w WHERE s = 'x') AS e FROM t WHERE id < 3"), Sorted({"1|1", "2|1"}));
    EXPECT_EQ(EveryWay("SELECT id, NOT EXISTS (SELECT 1 FROM w WHERE s = 'zz') AS e FROM t WHERE id < 3"), Sorted({"1|1", "2|1"}));

    // Under CASE, and in ORDER BY.
    EXPECT_EQ(EveryWay("SELECT id, CASE WHEN k IN (SELECT k FROM u) THEN 'y' ELSE 'n' END AS c FROM t"),
              Sorted({"1|y", "2|y", "3|y", "4|y", "5|y", "6|n", "7|y", "8|y", "9|n", "10|y", "11|y", "12|y"}));
    QueryOptions one;
    one.threads = 1;
    const QueryResult ordered = db_->ExecuteSQL("SELECT id FROM t WHERE id < 6 ORDER BY k IN (SELECT k FROM w WHERE k <> 1), id", one);
    std::vector<std::string> ids;
    for (const Tuple& row : ordered.tuples) ids.push_back(row.GetValue(ordered.schema, 0).ToString());
    EXPECT_EQ(ids, (std::vector<std::string>{"1", "2", "5", "3", "4"}));
}

TEST_F(SubqueryPlanTest, DistinctOnAnAggregateStillGroups) {
    // No subquery here: an aggregate only in DISTINCT ON groups the level, as before.
    EXPECT_EQ(EveryWay("SELECT DISTINCT ON (count(*)) 1 FROM t"), Sorted({"1"}));
    EXPECT_EQ(EveryWay("SELECT DISTINCT ON (sum(k)) 7 FROM t WHERE k > 1"), Sorted({"7"}));
}

TEST_F(SubqueryPlanTest, NamesOnlyTypesAScalarByItsQuery) {
    // A set operation inside a subquery unifies a scalar subquery's branch by its output's type.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE d IN (SELECT (SELECT d FROM t WHERE id = 2) UNION SELECT ship FROM u WHERE id = 7)"), Sorted({"2", "7"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE name IN (SELECT (SELECT name FROM u WHERE id = 1) UNION SELECT 'fig')"), Sorted({"1", "11", "7"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE m IN (SELECT (SELECT max(price) FROM u WHERE price < 2) + 1 UNION SELECT 9.99)"), Sorted({"8"}));
}

TEST_F(SubqueryPlanTest, Q15ReadsTheBufferTwice) {
    // TPC-H Q15's shape: a WITH query read in FROM and again in a scalar subquery is one buffer.
    const std::string sql = "WITH rev AS (SELECT grp, sum(amt) AS total FROM p GROUP BY grp) SELECT grp FROM rev WHERE total = (SELECT max(total) FROM rev)";
    const Planned planned = PlanFor(sql);
    EXPECT_EQ(Count(planned.dump, "Materialize"), 1u) << planned.dump;
    EXPECT_EQ(Count(planned.dump, "CteScan"), 2u) << planned.dump;
    EXPECT_EQ(EveryWay(sql), Sorted({"4"}));
}

}  // namespace shilmandb
