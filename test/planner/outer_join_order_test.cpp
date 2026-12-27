#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "common/sql_state.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/join_graph.hpp"
#include "planner/outer_joins.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "tpch/tpch_workload.hpp"

// How outer joins are simplified by strict terms above them, and which join
// orders the search may pick around the ones that stay.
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

// The WHERE of `SELECT 1 FROM t WHERE <expr>`, unresolved: columns keep their qualifiers.
std::unique_ptr<Expression> Parse(const std::string& expr) {
    auto stmt = Parser("SELECT 1 FROM t WHERE " + expr).Parse();
    return std::move(stmt->where_clause);
}

// The probes' tables a, b, c (NULL keys on both sides), small tables for the
// search's choices, and g0 to g5 for the seeded queries.
class OuterJoinOrderTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_outer_join_order_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 1024);
        const auto ints = [](std::initializer_list<const char*> names) {
            std::vector<Column> columns;
            for (const char* name : names) columns.emplace_back(name, TypeId::INTEGER, true);
            return Schema(std::move(columns));
        };
        Load("a", ints({"k", "x"}), "1|10\n2|20\n\\N|30\n3|\\N\n");
        Load("b", ints({"k", "y"}), "1|100\n1|101\n2|200\n\\N|300\n4|400\n");
        Load("c", ints({"k", "z"}), "1|1\n4|4\n5|5\n\\N|9\n");

        // sa: 10 keys; sb: 5 of them; sc: 1,000 rows over the same 10 keys.
        std::string sa, sb, sc;
        for (int i = 1; i <= 10; ++i) sa += std::to_string(i) + "|" + std::to_string(i % 3) + "\n";
        for (int i = 1; i <= 5; ++i) sb += std::to_string(i) + "|" + std::to_string(i % 2) + "\n";
        for (int i = 0; i < 1000; ++i) sc += std::to_string(i % 10 + 1) + "|" + std::to_string(i % 7) + "\n";
        Load("sa", ints({"k", "x"}), sa);
        Load("sb", ints({"k", "x"}), sb);
        Load("sc", ints({"k", "x"}), sc);

        std::mt19937 rng(20261215);
        for (int t = 0; t < 6; ++t) {
            std::string text;
            const int rows = 3 + static_cast<int>(rng() % 8);
            for (int r = 0; r < rows; ++r) {
                const unsigned key = rng() % 6;
                const unsigned val = rng() % 11;
                text += (key == 5 ? std::string("\\N") : std::to_string(key + 1)) + "|" + (val == 10 ? std::string("\\N") : std::to_string(val)) + "\n";
            }
            Load("g" + std::to_string(t), ints({"k", "x"}), text);
        }

        Load("customer", Schema({Column("c_custkey", TypeId::INTEGER)}), "1\n2\n3\n");
        Load("orders", Schema({Column("o_orderkey", TypeId::INTEGER), Column("o_custkey", TypeId::INTEGER), Column("o_comment", ColumnType::Varchar(40))}),
             "1|1|fine\n2|1|special requests here\n3|2|fine\n");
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

    // A plan from the database's planner, with its join record and order rules.
    struct Planned {
        std::string plan;
        JoinOrderInfo info;
        OrderRules rules;
    };

    static Planned PlanFor(const std::string& sql, const QueryOptions& options = {}) {
        Planner planner = db_->MakePlanner(options);
        const auto plan = planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        return Planned{test::DumpPlan(*plan), planner.GetJoinOrderInfo(), planner.GetOrderRules()};
    }

    // True when the plan has a join of this type ("LEFT", "RIGHT" or "FULL").
    static bool HasJoin(const std::string& plan, const std::string& type) {
        return plan.find("HashJoin " + type) != std::string::npos || plan.find("NestedLoopJoin " + type) != std::string::npos;
    }

    static bool HasOuterJoin(const std::string& plan) { return HasJoin(plan, "LEFT") || HasJoin(plan, "RIGHT") || HasJoin(plan, "FULL"); }

    static QueryOptions Forced(std::vector<int> order) {
        QueryOptions options;
        options.forced_join_order = std::move(order);
        return options;
    }
};

std::unique_ptr<Database> OuterJoinOrderTest::db_;
std::string OuterJoinOrderTest::file_;

// Picks columns of table b, by their written qualifier.
const InSide kB = [](const ColumnRef& col) { return col.table_name == std::string("b"); };

TEST(OuterJoinStrictnessTest, StrictnessFollowsTheTable) {
    // {expression, NullWhenNull, IsStrictFor}, one row of the table at a time.
    struct Case {
        const char* expr;
        bool null_when_null;
        bool strict;
    };
    const std::vector<Case> cases = {
        {"b.y", true, true},                                  // a picked column
        {"a.x", false, false},                                // another column
        {"b.y + a.x", true, true},                            // arithmetic: either operand
        {"a.x - b.y", true, true},
        {"b.y * 2", true, true},
        {"2 / b.y", true, true},
        {"-b.y", true, true},                                 // NEGATE
        {"-a.x", false, false},
        {"b.y = 1", true, true},                              // comparisons
        {"a.x <> b.y", true, true},
        {"b.y < 1", true, true},
        {"b.y > 1", true, true},
        {"b.y <= 1", true, true},
        {"b.y >= 1", true, true},
        {"a.x = 1", false, false},
        {"b.s LIKE 'x%'", true, true},                       // LIKE
        {"b.y BETWEEN 1 AND 5", false, true},                // an AND of two comparisons
        {"b.y IN (1, 2)", false, true},                      // an OR of comparisons
        {"b.y > 1 AND a.x IS NULL", false, true},            // AND: either side strict
        {"a.x IS NULL AND a.x > 1", false, false},
        {"b.y > 1 OR b.y < 0", false, true},                 // OR: every branch strict
        {"b.y > 1 OR a.x = 2", false, false},
        {"b.y > 1 OR b.y IS NULL", false, false},
        {"NOT (b.y > 1)", false, true},                      // NOT x: NullWhenNull(x)
        {"NOT (b.y > 1 OR a.x = 2)", false, false},
        {"NOT (b.y > 1 AND a.x = 2)", false, false},         // a padded row gives NOT (NULL AND FALSE), true
        {"NOT (b.y > 1 AND b.y < 5)", false, false},         // strict in fact; I read NOT over AND as never strict
        {"NOT (b.y IS NULL)", false, false},
        {"b.y IS NULL", false, false},                       // IS NULL: never strict
        {"b.y IS NOT NULL", false, true},                    // IS NOT NULL: strict when its operand is NULL with b
        {"a.x IS NOT NULL", false, false},
        {"(b.y + a.x) IS NOT NULL", false, true},
        {"CASE WHEN b.y > 1 THEN 1 ELSE 0 END", false, false},  // CASE
        {"CASE WHEN b.y > 1 THEN 1 ELSE 0 END = 1", false, false},
        {"1", false, false},                                  // literals
        {"1 = 1", false, false},
        {"NULL", false, false},
    };
    for (const Case& c : cases) {
        const auto expr = Parse(c.expr);
        ASSERT_NE(expr, nullptr) << c.expr;
        EXPECT_EQ(NullWhenNull(*expr, kB), c.null_when_null) << c.expr;
        EXPECT_EQ(IsStrictFor(*expr, kB), c.strict) << c.expr;
    }
}

TEST(OuterJoinOrderRulesTest, IsValidOrderReadsEveryRule) {
    OrderRules rules;
    rules.special.push_back(SpecialJoin{2, {0}});
    EXPECT_TRUE(IsValidOrder({0, 1, 2}, rules));
    EXPECT_TRUE(IsValidOrder({0, 2, 1}, rules));
    EXPECT_TRUE(IsValidOrder({1, 0, 2}, rules));
    EXPECT_FALSE(IsValidOrder({2, 0, 1}, rules));
    EXPECT_FALSE(IsValidOrder({1, 2, 0}, rules));

    rules.after.emplace_back(2, 1);
    EXPECT_TRUE(IsValidOrder({0, 2, 1}, rules));
    EXPECT_FALSE(IsValidOrder({0, 1, 2}, rules));

    OrderRules barrier;
    barrier.barriers = {2};
    EXPECT_TRUE(IsValidOrder({0, 1, 2, 3}, barrier));
    EXPECT_TRUE(IsValidOrder({1, 0, 2, 3}, barrier));
    EXPECT_FALSE(IsValidOrder({0, 2, 1, 3}, barrier));
    EXPECT_FALSE(IsValidOrder({0, 3, 2, 1}, barrier));

    // FROM items before the chain join after every barrier.
    barrier.chain_start = 1;
    EXPECT_TRUE(IsValidOrder({1, 2, 0, 3}, barrier));
    EXPECT_TRUE(IsValidOrder({1, 2, 3, 0}, barrier));
    EXPECT_FALSE(IsValidOrder({0, 1, 2, 3}, barrier));

    EXPECT_TRUE(IsValidOrder({1, 0}, OrderRules{}));
}

TEST_F(OuterJoinOrderTest, StrictWhereMakesLeftInner) {
    const std::string sql = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE b.y > 100";
    const Planned p = PlanFor(sql);
    EXPECT_FALSE(HasOuterJoin(p.plan)) << p.plan;
    EXPECT_TRUE(p.rules.special.empty());
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|101", "20|200"}));
}

TEST_F(OuterJoinOrderTest, IsNotNullMakesOuterJoinsInner) {
    const std::string sql = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE b.y IS NOT NULL";
    const Planned p = PlanFor(sql);
    EXPECT_FALSE(HasOuterJoin(p.plan)) << p.plan;
    EXPECT_TRUE(p.rules.special.empty());
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|100", "10|101", "20|200"}));

    // On both sides of a FULL join with no key: an inner join, so it runs.
    const std::string full = "SELECT count(*) FROM a FULL JOIN b ON true WHERE a.k IS NOT NULL AND b.k IS NOT NULL";
    EXPECT_FALSE(HasOuterJoin(PlanFor(full).plan));
    EXPECT_EQ(Rows(full), (std::vector<std::string>{"12"}));
}

TEST_F(OuterJoinOrderTest, IsNullKeepsLeft) {
    const std::string sql = "SELECT a.k, a.x FROM a LEFT JOIN b ON a.k = b.k WHERE b.k IS NULL";
    const Planned p = PlanFor(sql);
    EXPECT_TRUE(HasJoin(p.plan, "LEFT")) << p.plan;
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"3|NULL", "NULL|30"}));
}

TEST_F(OuterJoinOrderTest, OrNeedsEveryBranchStrict) {
    // One branch keeps a padded row, so the join stays LEFT.
    const std::string one = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE b.y > 100 OR a.x = 30";
    EXPECT_TRUE(HasJoin(PlanFor(one).plan, "LEFT"));
    EXPECT_EQ(Rows(one), (std::vector<std::string>{"10|101", "20|200", "30|NULL"}));

    const std::string null_branch = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE b.y > 100 OR b.y IS NULL";
    EXPECT_TRUE(HasJoin(PlanFor(null_branch).plan, "LEFT"));
    EXPECT_EQ(Rows(null_branch), (std::vector<std::string>{"10|101", "20|200", "30|NULL", "NULL|NULL"}));

    // Every branch strict: an inner join.
    const std::string every = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE b.y > 100 OR b.y < 50";
    EXPECT_FALSE(HasOuterJoin(PlanFor(every).plan));
    EXPECT_EQ(Rows(every), (std::vector<std::string>{"10|101", "20|200"}));
}

TEST_F(OuterJoinOrderTest, CaseIsNeverStrict) {
    const std::string kept = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE CASE WHEN b.y IS NULL THEN 1 ELSE 0 END = 1";
    EXPECT_TRUE(HasJoin(PlanFor(kept).plan, "LEFT"));
    EXPECT_EQ(Rows(kept), (std::vector<std::string>{"30|NULL", "NULL|NULL"}));

    // A CASE that happens to drop every padded row still isn't read as strict.
    const std::string dropped = "SELECT a.x, b.y FROM a LEFT JOIN b ON a.k = b.k WHERE CASE WHEN b.y > 100 THEN 1 ELSE 0 END = 1";
    EXPECT_TRUE(HasJoin(PlanFor(dropped).plan, "LEFT"));
    EXPECT_EQ(Rows(dropped), (std::vector<std::string>{"10|101", "20|200"}));
}

TEST_F(OuterJoinOrderTest, FullBecomesLeftRightOrInner) {
    // Strict on the left side: the right side's lone rows go, so a LEFT join.
    const std::string left = "SELECT a.x, b.y FROM a FULL JOIN b ON a.k = b.k WHERE a.x > 10";
    Planned p = PlanFor(left);
    EXPECT_TRUE(HasJoin(p.plan, "LEFT")) << p.plan;
    EXPECT_FALSE(HasJoin(p.plan, "FULL")) << p.plan;
    EXPECT_EQ(Rows(left), (std::vector<std::string>{"20|200", "30|NULL"}));

    // Strict on the right side: a RIGHT join, which over one item is b LEFT-joined to a.
    const std::string right = "SELECT a.x, b.y FROM a FULL JOIN b ON a.k = b.k WHERE b.y > 100";
    p = PlanFor(right);
    EXPECT_TRUE(HasJoin(p.plan, "LEFT")) << p.plan;
    EXPECT_FALSE(HasJoin(p.plan, "FULL")) << p.plan;
    EXPECT_EQ(p.info.order, (std::vector<int>{1, 0}));
    EXPECT_EQ(Rows(right), (std::vector<std::string>{"10|101", "20|200", "NULL|300", "NULL|400"}));

    // Strict on both: an inner join.
    const std::string both = "SELECT a.x, b.y FROM a FULL JOIN b ON a.k = b.k WHERE a.x > 10 AND b.y > 100";
    p = PlanFor(both);
    EXPECT_FALSE(HasOuterJoin(p.plan)) << p.plan;
    EXPECT_EQ(Rows(both), (std::vector<std::string>{"20|200"}));
}

TEST_F(OuterJoinOrderTest, CascadeThroughASimplifiedOn) {
    // c.z = 1 makes c's join inner; its ON b.k = c.k then makes b's inner too.
    const std::string sql = "SELECT a.x, b.y, c.z FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON b.k = c.k WHERE c.z = 1";
    const Planned p = PlanFor(sql);
    EXPECT_FALSE(HasOuterJoin(p.plan)) << p.plan;
    EXPECT_TRUE(p.rules.special.empty());
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|100|1", "10|101|1"}));

    // Without the WHERE both stay.
    EXPECT_EQ(PlanFor("SELECT a.x FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON b.k = c.k").rules.special.size(), 2u);
}

TEST_F(OuterJoinOrderTest, InnerSlotsMoveAroundALeftJoin) {
    // sa x sc is 1,000 rows and sa LEFT sb 10, so the LEFT join goes first.
    const std::string sql = "SELECT count(*), count(sb.x) FROM sa JOIN sc ON sa.k = sc.k LEFT JOIN sb ON sa.k = sb.k";
    const Planned p = PlanFor(sql);
    EXPECT_EQ(p.info.source, JoinOrderSource::CLASSICAL);
    EXPECT_EQ(p.info.order, (std::vector<int>{0, 2, 1}));
    EXPECT_TRUE(IsValidOrder(p.info.order, p.rules));
    ASSERT_EQ(p.rules.special.size(), 1u);
    EXPECT_EQ(p.rules.special[0].slot, 2);
    EXPECT_EQ(p.rules.special[0].needs, (std::vector<int>{0}));
    EXPECT_EQ(Rows(sql), Rows(sql, Forced({0, 1, 2})));
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"1000|500"}));
}

TEST_F(OuterJoinOrderTest, NonStrictTermPinsItsSlotAfter) {
    // sb is small, so the search would put it before sc; its ON reads sc in a term
    // that isn't strict, so sb waits until sc is in.
    const std::string sql = "SELECT count(*) FROM sa LEFT JOIN sc ON sa.k = sc.k JOIN sb ON sa.k = sb.k AND (sc.x = sb.x OR sc.x IS NULL)";
    const Planned p = PlanFor(sql);
    EXPECT_TRUE(HasJoin(p.plan, "LEFT")) << p.plan;
    EXPECT_EQ(p.rules.after, (std::vector<std::pair<int, int>>{{1, 2}}));
    EXPECT_EQ(p.info.order, (std::vector<int>{0, 1, 2}));
    EXPECT_FALSE(IsValidOrder({0, 2, 1}, p.rules));
    EXPECT_EQ(Rows(sql), Rows(sql, Forced({0, 1, 2})));
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"70"}));

    // Without the term the small table joins before sc.
    const Planned free = PlanFor("SELECT count(*) FROM sa LEFT JOIN sc ON sa.k = sc.k JOIN sb ON sa.k = sb.k");
    EXPECT_TRUE(free.rules.after.empty());
    const auto& order = free.info.order;
    EXPECT_LT(std::find(order.begin(), order.end(), 2), std::find(order.begin(), order.end(), 1));
    EXPECT_TRUE(IsValidOrder(order, free.rules));
}

TEST_F(OuterJoinOrderTest, FullIsABarrier) {
    const std::string sql = "SELECT a.x, b.y, c.z FROM a JOIN c ON a.k = c.k FULL JOIN b ON a.k = b.k";
    const Planned p = PlanFor(sql);
    EXPECT_TRUE(HasJoin(p.plan, "FULL")) << p.plan;
    EXPECT_EQ(p.rules.barriers, (std::vector<int>{2}));
    EXPECT_EQ(p.info.order[2], 2);
    EXPECT_FALSE(IsValidOrder({0, 2, 1}, p.rules));
    EXPECT_FALSE(IsValidOrder({2, 0, 1}, p.rules));
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|100|1", "10|101|1", "NULL|200|NULL", "NULL|300|NULL", "NULL|400|NULL"}));

    // A FROM item before the chain joins after it: x x (a FULL b).
    const std::string comma = "SELECT count(*) FROM c, a FULL JOIN b ON a.k = b.k";
    const Planned q = PlanFor(comma);
    EXPECT_EQ(q.rules.barriers, (std::vector<int>{2}));
    EXPECT_EQ(q.rules.chain_start, 1);
    EXPECT_EQ(q.info.order, (std::vector<int>{1, 2, 0}));
    EXPECT_EQ(Rows(comma), (std::vector<std::string>{"28"}));
}

TEST_F(OuterJoinOrderTest, MultiSlotRightIsABarrier) {
    const std::string sql = "SELECT a.x, b.y, c.z FROM a JOIN c ON a.k = c.k RIGHT JOIN b ON a.k = b.k";
    const Planned p = PlanFor(sql);
    EXPECT_TRUE(HasJoin(p.plan, "RIGHT")) << p.plan;
    EXPECT_EQ(p.rules.barriers, (std::vector<int>{2}));
    EXPECT_EQ(p.info.order[2], 2);
    EXPECT_TRUE(IsValidOrder({1, 0, 2}, p.rules));
    EXPECT_FALSE(IsValidOrder({0, 2, 1}, p.rules));
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"10|100|1", "10|101|1", "NULL|200|NULL", "NULL|300|NULL", "NULL|400|NULL"}));
}

TEST_F(OuterJoinOrderTest, ChainedLeftJoinsKeepTheirOrder) {
    // c's ON reads b: c after b, b after a.
    const Planned chained = PlanFor("SELECT a.x FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON b.k = c.k");
    EXPECT_EQ(chained.info.order, (std::vector<int>{0, 1, 2}));
    EXPECT_FALSE(IsValidOrder({0, 2, 1}, chained.rules));

    // Two LEFT joins on a alone commute.
    const std::string sql = "SELECT a.x, b.y, c.z FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON a.k = c.k";
    const Planned both = PlanFor(sql);
    EXPECT_TRUE(IsValidOrder({0, 2, 1}, both.rules));
    EXPECT_FALSE(IsValidOrder({1, 0, 2}, both.rules));
    const std::vector<std::string> want = {"10|100|1", "10|101|1", "20|200|NULL", "30|NULL|NULL", "NULL|NULL|NULL"};
    EXPECT_EQ(Rows(sql), want);
    EXPECT_EQ(Rows(sql, Forced({0, 2, 1})), want);
}

TEST_F(OuterJoinOrderTest, ForcedInvalidOrderIs22023) {
    const std::vector<std::pair<std::string, std::vector<int>>> cases = {
        {"SELECT a.x FROM a LEFT JOIN b ON a.k = b.k", {1, 0}},
        {"SELECT a.x FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON b.k = c.k", {0, 2, 1}},
        {"SELECT a.x FROM a JOIN c ON a.k = c.k FULL JOIN b ON a.k = b.k", {0, 2, 1}},
        {"SELECT a.x FROM a JOIN c ON a.k = c.k RIGHT JOIN b ON a.k = b.k", {2, 0, 1}},
        {"SELECT a.x FROM a RIGHT JOIN b ON a.k = b.k", {0, 1}},
        {"SELECT count(*) FROM sa LEFT JOIN sc ON sa.k = sc.k JOIN sb ON sa.k = sb.k AND (sc.x = sb.x OR sc.x IS NULL)", {0, 2, 1}},
    };
    for (const auto& [sql, order] : cases) {
        try {
            (void)db_->ExecuteSQL(sql, Forced(order));
            ADD_FAILURE() << sql << " ran";
        } catch (const DatabaseException& e) {
            EXPECT_EQ(e.State(), sqlstate::kInvalidParameterValue) << sql;
            EXPECT_STREQ(e.what(), "forced join order breaks the query's outer joins") << sql;
        }
    }

    // A valid order other than the written one runs, forced.
    const std::string sql = "SELECT a.x, c.z FROM a LEFT JOIN b ON a.k = b.k LEFT JOIN c ON a.k = c.k";
    EXPECT_EQ(PlanFor(sql, Forced({0, 2, 1})).info.source, JoinOrderSource::FORCED);
    EXPECT_EQ(Rows(sql, Forced({0, 2, 1})), Rows(sql));
}

TEST_F(OuterJoinOrderTest, SourceIsClassical) {
    for (const std::string sql : {"SELECT a.x FROM a LEFT JOIN b ON a.k = b.k", "SELECT a.x FROM a RIGHT JOIN b ON a.k = b.k",
                                  "SELECT a.x FROM a FULL JOIN b ON a.k = b.k", "SELECT a.x FROM a JOIN b ON a.k = b.k RIGHT JOIN c ON b.k = c.k"}) {
        const JoinOrderInfo info = db_->ExplainJoinOrder(sql);
        EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL) << sql;
        EXPECT_TRUE(info.model_order.empty()) << sql;
    }
}

TEST_F(OuterJoinOrderTest, AboveSixSlotsKeepsWrittenOrder) {
    const std::string sql =
        "SELECT count(*) FROM a RIGHT JOIN b ON a.k = b.k LEFT JOIN c ON b.k = c.k LEFT JOIN g0 ON b.k = g0.k "
        "LEFT JOIN g1 ON b.k = g1.k LEFT JOIN g2 ON b.k = g2.k LEFT JOIN g3 ON b.k = g3.k";
    const Planned p = PlanFor(sql);
    EXPECT_EQ(p.info.source, JoinOrderSource::WRITTEN);
    EXPECT_EQ(p.info.order, (std::vector<int>{1, 0, 2, 3, 4, 5, 6}));
    EXPECT_TRUE(IsValidOrder(p.info.order, p.rules));
    EXPECT_EQ(Rows(sql), Rows(sql, Forced({1, 0, 2, 3, 4, 5, 6})));
}

TEST_F(OuterJoinOrderTest, Q13StaysLeft) {
    const std::string sql =
        "SELECT c_count, count(*) AS custdist FROM (SELECT c_custkey, count(o_orderkey) FROM customer LEFT OUTER JOIN orders "
        "ON c_custkey = o_custkey AND o_comment NOT LIKE '%special%requests%' GROUP BY c_custkey) AS c_orders (c_custkey, c_count) "
        "GROUP BY c_count ORDER BY custdist DESC, c_count DESC";
    const Planned p = PlanFor(sql);
    EXPECT_TRUE(HasJoin(p.plan, "LEFT")) << p.plan;
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"0|1", "1|2"}));
}

TEST_F(OuterJoinOrderTest, EveryChosenOrderIsValid) {
    std::mt19937 rng(9);
    const auto pick = [&](size_t n) { return static_cast<size_t>(rng() % n); };
    const std::vector<std::string> types = {"JOIN", "LEFT JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"};
    size_t outer_left = 0;
    size_t reordered = 0;
    constexpr size_t kQueries = 200;
    for (size_t q = 0; q < kQueries; ++q) {
        const size_t n = 3 + q % 4;
        const auto g = [](size_t i) { return "g" + std::to_string(i); };
        std::string select;
        for (size_t i = 0; i < n; ++i) select += (i ? ", " : "") + g(i) + ".k AS k" + std::to_string(i) + ", " + g(i) + ".x AS x" + std::to_string(i);
        std::string sql = "SELECT " + select + " FROM g0";
        for (size_t i = 1; i < n; ++i) {
            const std::string other = g(pick(i));
            sql += " " + types[pick(types.size())] + " " + g(i) + " ON " + other + ".k = " + g(i) + ".k";
            switch (pick(4)) {
                case 0: sql += " AND " + g(i) + ".x > 3"; break;
                case 1: sql += " AND " + other + ".x < 6"; break;
                case 2: sql += " AND (" + g(i) + ".x IS NULL OR " + other + ".x > 2)"; break;
                default: break;
            }
        }
        std::vector<std::string> where;
        for (size_t t = pick(3); t > 0; --t) {
            const std::string r = g(pick(n));
            const std::string s = g(pick(n));
            switch (pick(6)) {
                case 0: where.push_back(r + ".x > 2"); break;
                case 1: where.push_back(r + ".x IS NULL"); break;
                case 2: where.push_back("(" + r + ".x > 5 OR " + s + ".x < 3)"); break;
                case 3: where.push_back("CASE WHEN " + r + ".x IS NULL THEN 1 ELSE " + r + ".x END > 2"); break;
                case 4: where.push_back("(" + r + ".k = " + s + ".k OR " + r + ".k IS NULL)"); break;
                default: where.push_back(r + ".k = " + s + ".x"); break;
            }
        }
        for (size_t i = 0; i < where.size(); ++i) sql += (i ? " AND " : " WHERE ") + where[i];

        const Planned p = PlanFor(sql);
        EXPECT_TRUE(IsValidOrder(p.info.order, p.rules)) << sql;
        if (HasOuterJoin(p.plan)) ++outer_left;

        // The written order: a RIGHT join of the first item puts the second first.
        std::vector<int> written(n);
        for (size_t i = 0; i < n; ++i) written[i] = static_cast<int>(i);
        if (!IsValidOrder(written, p.rules)) std::swap(written[0], written[1]);
        ASSERT_TRUE(IsValidOrder(written, p.rules)) << sql;
        if (p.info.order != written) ++reordered;
        EXPECT_EQ(Rows(sql), Rows(sql, Forced(written))) << sql;
    }
    std::cout << kQueries << " queries: " << outer_left << " keep an outer join, " << reordered << " run in another order than written\n";
    // Most keep an outer join, and many of those run in another order.
    EXPECT_GT(outer_left, kQueries / 2);
    EXPECT_GT(reordered, kQueries / 4);
}

TEST_F(OuterJoinOrderTest, InnerOnOrFactorsLikeWhere) {
    // Q19 written with JOIN ... ON plans exactly as its WHERE form.
    const auto q19 = tpch::FindQuery("Q19");
    ASSERT_TRUE(q19.has_value());
    const std::string where_form = q19->sql;
    std::string on_form = where_form;
    const std::string from = "FROM lineitem, part WHERE";
    const size_t at = on_form.find(from);
    ASSERT_NE(at, std::string::npos);
    on_form.replace(at, from.size(), "FROM lineitem JOIN part ON");

    // Both tables empty: the plans' shapes are what's compared.
    const std::string q19_file = file_ + "_q19";
    std::filesystem::remove(q19_file);
    {
        Database db(q19_file, 256);
        for (const auto& [name, schema] : {std::make_pair("lineitem", tpch::LineitemSchema()), std::make_pair("part", tpch::PartSchema())}) {
            const std::string path = q19_file + "_" + name + ".tbl";
            std::ofstream(path, std::ios::binary).flush();
            db.LoadTable(name, schema, path);
            std::filesystem::remove(path);
        }
        const auto plan_of = [&](const std::string& sql) {
            Planner planner = db.MakePlanner(QueryOptions{});
            return test::DumpPlan(*planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{}));
        };
        EXPECT_EQ(plan_of(on_form), plan_of(where_form));
    }
    std::filesystem::remove(q19_file);
}

#ifdef SHILMANDB_HAS_LIBTORCH
TEST_F(OuterJoinOrderTest, LearnedModelNotAskedWithOuterJoins) {
    db_.reset();
    db_ = std::make_unique<Database>(file_, 1024, EvictionPolicyKind::LRU, "", JOIN_MODEL_PATH);

    // An outer join left after simplifying: classical search, no model.
    for (const std::string sql : {"SELECT a.x FROM a JOIN c ON a.k = c.k LEFT JOIN b ON a.k = b.k",
                                  "SELECT a.x FROM a JOIN c ON a.k = c.k FULL JOIN b ON a.k = b.k"}) {
        const JoinOrderInfo info = db_->ExplainJoinOrder(sql);
        EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL) << sql;
        EXPECT_TRUE(info.model_order.empty()) << sql;
    }

    // Every outer join simplified away: the model is asked, as for inner joins.
    const JoinOrderInfo inner = db_->ExplainJoinOrder("SELECT a.x FROM a JOIN c ON a.k = c.k LEFT JOIN b ON a.k = b.k WHERE b.y > 1");
    EXPECT_FALSE(inner.model_order.empty());
    EXPECT_TRUE(inner.source == JoinOrderSource::LEARNED || inner.source == JoinOrderSource::LEARNED_REJECTED);
}

TEST_F(OuterJoinOrderTest, LearnedModelNotAskedWithSubquerySlots) {
    // Q17's shape: a correlated average, joined back as a grouped table.
    const std::string q17 = "SELECT sum(b.y) FROM b, a WHERE a.k = b.k AND a.x > 5 AND b.y < (SELECT avg(b2.y) FROM b b2 WHERE b2.k = a.k)";
    QueryOptions no_model;
    no_model.use_learned_join = false;
    const std::vector<std::string> without = RowsOf(db_->ExecuteSQL(q17, no_model));
    EXPECT_EQ(without, (std::vector<std::string>{"100.0"}));

    db_.reset();
    db_ = std::make_unique<Database>(file_, 1024, EvictionPolicyKind::LRU, "", JOIN_MODEL_PATH);

    // An IN slot of the join search: classical search over its rules, no model. The
    // same query without it does ask the model.
    const std::string slot = "SELECT a.x FROM a JOIN c ON a.k = c.k WHERE a.k IN (SELECT b.k FROM b)";
    const JoinOrderInfo info = db_->ExplainJoinOrder(slot);
    EXPECT_EQ(info.tables, (std::vector<std::string>{"a", "c", "subquery"}));
    EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL);
    EXPECT_TRUE(info.model_order.empty());
    EXPECT_FALSE(db_->ExplainJoinOrder("SELECT a.x FROM a JOIN c ON a.k = c.k").model_order.empty());
    EXPECT_EQ(RowsOf(db_->ExecuteSQL(slot)), (std::vector<std::string>{"10"}));

    EXPECT_EQ(RowsOf(db_->ExecuteSQL(q17)), without);
}
#endif

}  // namespace
}  // namespace shilmandb
