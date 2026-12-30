#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/exception.hpp"
#include "common/sql_state.hpp"
#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "sql/sql_test_file.hpp"

#ifndef SQL_TEST_DIR
#error "SQL_TEST_DIR must name test/sql; test/CMakeLists.txt sets it"
#endif

// Window calls planned: which share a sort, what each column is, and where the joins
// their subqueries make sit. Expected rows are Postgres 17's, but where rows that tie
// are told apart or something isn't computed, which it does its own way.
namespace shilmandb {
namespace {

// A cell as Postgres would print it: a whole sum without this build's ".0".
std::string CellText(const Tuple& row, const Schema& schema, uint32_t c) {
    if (row.IsNull(c)) return "NULL";
    const std::string text = row.GetValue(schema, c).ToString();
    return text.size() > 2 && text.compare(text.size() - 2, 2, ".0") == 0 ? text.substr(0, text.size() - 2) : text;
}

// Every node of a plan, root first.
std::vector<const PlanNode*> Nodes(const PlanNode& root) {
    std::vector<const PlanNode*> out{&root};
    for (const auto& child : root.children) {
        for (const PlanNode* node : Nodes(*child)) out.push_back(node);
    }
    return out;
}

// The window nodes, the one computed last first.
std::vector<const WindowPlanNode*> Windows(const PlanNode& root) {
    std::vector<const WindowPlanNode*> out;
    for (const PlanNode* node : Nodes(root)) {
        if (node->type == PlanNodeType::WINDOW) out.push_back(static_cast<const WindowPlanNode*>(node));
    }
    return out;
}

// The columns a node added to its child's, one per call and flag.
std::vector<Column> Added(const WindowPlanNode& window) {
    const auto& columns = window.output_schema.GetColumns();
    return {columns.begin() + window.children[0]->output_schema.GetColumnCount(), columns.end()};
}

// Calls visit on every column reference a node's expressions hold, with the schema they read.
void ForEachRead(const PlanNode& node, const std::function<void(const ColumnRef&, const Schema&)>& visit) {
    const auto see = [&](const std::unique_ptr<Expression>& expr, const Schema& schema) {
        if (expr) ForEachColumnRef(*expr, [&](const ColumnRef& col, uint32_t) { visit(col, schema); });
    };
    const auto pair = [&] {
        std::vector<Column> columns = node.children[0]->output_schema.GetColumns();
        for (const Column& c : node.children[1]->output_schema.GetColumns()) columns.push_back(c);
        return Schema(std::move(columns));
    };
    switch (node.type) {
        case PlanNodeType::WINDOW: {
            const auto& window = static_cast<const WindowPlanNode&>(node);
            const Schema& in = node.children[0]->output_schema;
            for (const auto& key : window.partition_by) see(key, in);
            for (const auto& item : window.order_by) see(item.expr, in);
            for (const auto& call : window.calls) {
                for (const auto& arg : call.args) see(arg, in);
            }
            break;
        }
        case PlanNodeType::PROJECTION:
            for (const auto& expr : static_cast<const ProjectionPlanNode&>(node).expressions) see(expr, node.children[0]->output_schema);
            break;
        case PlanNodeType::FILTER:
            see(static_cast<const FilterPlanNode&>(node).predicate, node.children[0]->output_schema);
            break;
        case PlanNodeType::SORT:
            for (const auto& item : static_cast<const SortPlanNode&>(node).order_by) see(item.expr, node.children[0]->output_schema);
            break;
        case PlanNodeType::AGGREGATE:
            for (const auto& key : static_cast<const AggregatePlanNode&>(node).group_by_exprs) see(key, node.children[0]->output_schema);
            for (const auto& arg : static_cast<const AggregatePlanNode&>(node).aggregate_exprs) see(arg, node.children[0]->output_schema);
            break;
        case PlanNodeType::HASH_JOIN:
            see(static_cast<const HashJoinPlanNode&>(node).join_predicate, pair());
            see(static_cast<const HashJoinPlanNode&>(node).mark_null_predicate, pair());
            break;
        case PlanNodeType::NESTED_LOOP_JOIN:
            see(static_cast<const NestedLoopJoinPlanNode&>(node).predicate, pair());
            see(static_cast<const NestedLoopJoinPlanNode&>(node).mark_null_predicate, pair());
            break;
        default:
            break;
    }
}

// Forces the side every hash join builds, its loads capped at 2 rows, while alive.
class ForcedBuildSide {
public:
    explicit ForcedBuildSide(int side) : old_(parallel::HashJoinBuildSideForTest()) {
        parallel::SetHashJoinBuildSideForTest(side);
        parallel::SetHashJoinLoadRowsForTest(2);
    }
    ~ForcedBuildSide() {
        parallel::SetHashJoinLoadRowsForTest(0);
        parallel::SetHashJoinBuildSideForTest(old_);
    }
    ForcedBuildSide(const ForcedBuildSide&) = delete;
    ForcedBuildSide& operator=(const ForcedBuildSide&) = delete;

private:
    int old_;
};

}  // namespace

// The harness's fixtures, and g: partitions of 6, 3, 1 and a NULL one of 3, with ties
// and NULLs in o and a NULL in v. gz is g with no rows, one a single 1.
class WindowPlanTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_window_plan_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_, 1024);
        test::LoadSqlFixtures(*db_, std::string(SQL_TEST_DIR) + "/fixtures");
        const Schema g({Column("id", TypeId::INTEGER), Column("p", TypeId::INTEGER, true), Column("o", TypeId::INTEGER, true), Column("v", TypeId::INTEGER, true)});
        Load("g", g, "1|1|10|5\n2|1|10|7\n3|1|20|\\N\n4|1|30|2\n5|1|\\N|9\n6|2|10|1\n7|2|20|4\n8|2|20|6\n9|3|10|8\n10|\\N|10|3\n11|\\N|20|5\n12|\\N|\\N|6\n13|1|\\N|4\n");
        Load("gz", g, "");
        Load("one", Schema({Column("x", TypeId::INTEGER, true)}), "1\n");
        std::string big;
        for (int i = 0; i < 20; ++i) big += "999999999999999999\n";
        Load("big", Schema({Column("m", ColumnType::Numeric(18, 0))}), big);
        // Keys that meet across types: 2^53 and 2^53 + 1 are one double. Zeros of both signs, NaN, NULL.
        const Schema keys({Column("id", TypeId::INTEGER), Column("b", TypeId::BIGINT, true), Column("f", ColumnType::Double(), true), Column("n", ColumnType::Numeric(18, 1), true), Column("v", TypeId::INTEGER)});
        Load("outer_keys", keys, "1|9007199254740992|9007199254740992|9007199254740992.0|0\n2|0|-0.0|0.0|0\n3|0|0|0.0|0\n4|\\N|NaN|\\N|0\n5|\\N|\\N|\\N|0\n6|1|1.5|1.5|0\n");
        Load("inner_keys", keys, "1|9007199254740992|9007199254740992|9007199254740992.0|5\n2|9007199254740993|9007199254740992|9007199254740993.0|3\n3|0|0|0.0|7\n4|0|-0.0|0.0|2\n5|\\N|NaN|\\N|1\n6|1|1.5|1.5|9\n7|1|1.5|1.0|8\n8|\\N|\\N|\\N|4\n");
        // Two rows that tie on k and come in opposite orders by a and by b.
        Load("tied", Schema({Column("k", TypeId::INTEGER), Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER)}), "1|1|2\n1|2|1\n");
    }

    static void TearDownTestSuite() {
        db_.reset();
        std::filesystem::remove(file_);
    }

    static void Load(const std::string& name, const Schema& schema, const std::string& text) {
        const std::string path = file_ + "_" + name + ".tbl";
        std::ofstream(path, std::ios::binary) << text;
        LoadOptions options;
        options.null_text = "\\N";
        db_->LoadTable(name, schema, path, options);
        std::filesystem::remove(path);
    }

    static std::unique_ptr<PlanNode> PlanOf(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
    }

    // The rows in the order they came, cells split by '|'; the same at 1 and 18 threads and spilled.
    static std::vector<std::string> Rows(const std::string& sql) {
        std::vector<std::string> first;
        for (int way = 0; way < 3; ++way) {
            QueryOptions options;
            options.threads = way == 0 ? 1 : 18;
            options.spill_everything = way == 2;
            const QueryResult r = db_->ExecuteSQL(sql, options);
            std::vector<std::string> rows;
            for (const Tuple& t : r.tuples) {
                std::string row;
                for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + CellText(t, r.schema, c);
                rows.push_back(std::move(row));
            }
            if (way == 0) first = rows;
            EXPECT_EQ(rows, first) << "way " << way << ": " << sql;
        }
        return first;
    }

    // One column of every row, in one line.
    static std::string Line(const std::string& sql) {
        std::string out;
        for (const std::string& row : Rows(sql)) out += (out.empty() ? "" : " ") + row;
        return out;
    }

    // One column of every row, in one line; the same whichever side the joins build, spilled.
    static std::string EveryWay(const std::string& sql) {
        const std::string rows = Line(sql);
        for (const int side : {0, 1}) {
            const ForcedBuildSide forced(side);
            EXPECT_EQ(Line(sql), rows) << "building side " << side << ": " << sql;
        }
        return rows;
    }

    static std::string ErrorOf(const std::string& sql) {
        try {
            (void)db_->ExecuteSQL(sql);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    }

    static std::string Ungrouped(const std::string& column) {
        return "42803 column \"" + column + "\" must appear in the GROUP BY clause or be used in an aggregate function";
    }
};

std::unique_ptr<Database> WindowPlanTest::db_;
std::string WindowPlanTest::file_;

// ---- Which calls share a sort ----

TEST_F(WindowPlanTest, OneNodePerSort) {
    // The same partitions in any order, and sorts that start one another.
    const std::string shared =
        "SELECT rank() OVER (PARTITION BY p, o ORDER BY v) AS r, sum(v) OVER (PARTITION BY o, p) AS s, lag(v) OVER (PARTITION BY p, o ORDER BY v, id) AS l FROM g";
    const auto plan = PlanOf(shared);
    const auto windows = Windows(*plan);
    ASSERT_EQ(windows.size(), 1u) << test::DumpPlan(*plan);
    ASSERT_EQ(windows[0]->partition_by.size(), 2u);
    EXPECT_EQ(test::SortKeysText(windows[0]->order_by), "v@3 ASC, id@0 ASC");
    ASSERT_EQ(windows[0]->calls.size(), 3u);
    EXPECT_EQ(windows[0]->calls[0].func, WindowFunc::RANK);
    EXPECT_EQ(windows[0]->calls[0].order_keys, 1u);
    EXPECT_EQ(windows[0]->calls[1].order_keys, 0u);
    EXPECT_EQ(windows[0]->calls[2].order_keys, 2u);
    EXPECT_NE(test::DumpPlan(*plan).find("Window partition=[p@1, o@2] order=[v@3 ASC, id@0 ASC] calls=[rank() by 1, SUM(v@3) by 0, lag(v@3)]"), std::string::npos) << test::DumpPlan(*plan);

    // Each call that fits neither starts a node of its own, on top of those written before it.
    const auto split = PlanOf("SELECT rank() OVER (PARTITION BY p ORDER BY o), rank() OVER (PARTITION BY p ORDER BY o DESC), sum(v) OVER (PARTITION BY o), dense_rank() OVER (PARTITION BY p ORDER BY o, id) FROM g");
    const auto nodes = Windows(*split);
    ASSERT_EQ(nodes.size(), 3u) << test::DumpPlan(*split);
    EXPECT_EQ(nodes[2]->calls.size(), 2u);
    EXPECT_EQ(test::SortKeysText(nodes[2]->order_by), "o@2 ASC, id@0 ASC");
    EXPECT_EQ(test::SortKeysText(nodes[1]->order_by), "o@2 DESC");
    EXPECT_EQ(nodes[0]->calls[0].func, WindowFunc::AGGREGATE);
    EXPECT_EQ(nodes[0]->children[0].get(), nodes[1]);
    EXPECT_EQ(nodes[1]->children[0].get(), nodes[2]);

    // Where NULLs go splits a sort only when it differs from what the direction gives.
    EXPECT_EQ(Windows(*PlanOf("SELECT rank() OVER (ORDER BY o), dense_rank() OVER (ORDER BY o ASC NULLS LAST) FROM g")).size(), 1u);
    EXPECT_EQ(Windows(*PlanOf("SELECT rank() OVER (ORDER BY o), dense_rank() OVER (ORDER BY o NULLS FIRST) FROM g")).size(), 2u);
    EXPECT_EQ(Windows(*PlanOf("SELECT rank() OVER (ORDER BY o), dense_rank() OVER (ORDER BY o DESC NULLS LAST) FROM g")).size(), 2u);
    EXPECT_EQ(Windows(*PlanOf("SELECT rank() OVER (PARTITION BY p), sum(v) OVER (PARTITION BY p, o) FROM g")).size(), 2u);

    EXPECT_EQ(Rows("SELECT id, rank() OVER (PARTITION BY p ORDER BY o) AS a, sum(id) OVER (PARTITION BY p) AS b, row_number() OVER (PARTITION BY p ORDER BY o, id) AS c, "
                   "rank() OVER (PARTITION BY p ORDER BY o DESC) AS d FROM g WHERE p < 3 ORDER BY id"),
              (std::vector<std::string>{"1|1|28|1|5", "2|1|28|2|5", "3|3|28|3|4", "4|4|28|4|3", "5|5|28|5|1", "6|1|21|1|3", "7|2|21|2|1", "8|2|21|3|1", "13|5|28|6|1"}));
}

TEST_F(WindowPlanTest, EqualCallsShareAColumn) {
    // Named, written out, inside an expression and as a sort key, it's one call.
    const std::string sql = "SELECT id, sum(v) OVER (ORDER BY id) AS a, 1 + sum(v) OVER w AS b FROM g WINDOW w AS (ORDER BY id) ORDER BY sum(v) OVER (ORDER BY id) DESC, id";
    const auto plan = PlanOf(sql);
    const auto windows = Windows(*plan);
    ASSERT_EQ(windows.size(), 1u);
    EXPECT_EQ(windows[0]->calls.size(), 1u) << test::DumpPlan(*plan);
    EXPECT_EQ(Rows("SELECT id, sum(v) OVER (ORDER BY id) AS a, 1 + sum(v) OVER w AS b FROM g WHERE id < 4 WINDOW w AS (ORDER BY id) ORDER BY sum(v) OVER (ORDER BY id) DESC, id"),
              (std::vector<std::string>{"2|12|13", "3|12|13", "1|5|6"}));

    // A default is worked out above, so it doesn't make another call.
    const auto lags = PlanOf("SELECT lag(v) OVER (ORDER BY id), lag(v, 1) OVER (ORDER BY id), lag(v, 1, 0) OVER (ORDER BY id), lag(v, 1, id) OVER (ORDER BY id) FROM g");
    ASSERT_EQ(Windows(*lags).size(), 1u);
    const auto& calls = Windows(*lags)[0]->calls;
    ASSERT_EQ(calls.size(), 2u) << test::DumpPlan(*lags);
    EXPECT_FALSE(calls[0].flags_default);
    EXPECT_TRUE(calls[1].flags_default);
    EXPECT_EQ(calls[1].args.size(), 2u);
    EXPECT_EQ(Added(*Windows(*lags)[0]).size(), 3u);

    // Another argument, function or key is another call.
    EXPECT_EQ(Windows(*PlanOf("SELECT sum(v) OVER (), sum(o) OVER (), min(v) OVER (), count(v) OVER (), count(*) OVER () FROM g"))[0]->calls.size(), 5u);
}

// ---- Columns ----

TEST_F(WindowPlanTest, FreshIds) {
    // Two joined tables with columns of the same names, two windows, defaults, a hidden sort key.
    for (const std::string sql : {
             "SELECT x.v, y.v, sum(x.v) OVER (PARTITION BY y.p ORDER BY x.o), sum(y.v) OVER (PARTITION BY x.p ORDER BY y.o), lag(x.v, 1, y.v) OVER (ORDER BY x.id, y.id) "
             "FROM g x JOIN g y ON x.id = y.p ORDER BY rank() OVER (ORDER BY y.id DESC), x.id",
             "SELECT p, sum(v), sum(sum(v)) OVER (ORDER BY p), rank() OVER (ORDER BY count(*) DESC, max(o + 1)) IN (SELECT v FROM g) FROM g GROUP BY p"}) {
        const auto plan = PlanOf(sql);
        ASSERT_GE(Windows(*plan).size(), 2u);
        // What each window adds is in no node below it, and no node holds an id twice.
        for (const WindowPlanNode* window : Windows(*plan)) {
            std::unordered_set<uint32_t> below;
            for (const PlanNode* node : Nodes(*window->children[0])) {
                for (const Column& c : node->output_schema.GetColumns()) below.insert(c.id);
            }
            for (const Column& c : Added(*window)) {
                EXPECT_NE(c.id, 0u) << sql;
                EXPECT_EQ(below.count(c.id), 0u) << c.name << " of " << sql;
            }
        }
        for (const PlanNode* node : Nodes(*plan)) {
            std::unordered_set<uint32_t> ids;
            for (const Column& c : node->output_schema.GetColumns()) EXPECT_TRUE(ids.insert(c.id).second) << c.name << " of " << sql;
            // Every reference names its column by id, and one column of its input has it.
            ForEachRead(*node, [&](const ColumnRef& col, const Schema& schema) {
                EXPECT_NE(col.column_id, 0u) << col.column_name << " of " << sql;
                const auto& columns = schema.GetColumns();
                EXPECT_EQ(std::count_if(columns.begin(), columns.end(), [&](const Column& c) { return c.id == col.column_id; }), 1) << col.column_name << " of " << sql;
            });
        }
    }
    // The sums differ, so a reference that went by its name would show.
    EXPECT_EQ(Rows("SELECT x.id, y.id, sum(x.v) OVER (PARTITION BY y.p) AS a, sum(y.v) OVER (PARTITION BY y.p) AS b FROM g x JOIN g y ON x.id = y.p WHERE y.id > 5 ORDER BY 2"),
              (std::vector<std::string>{"2|6|21|11", "2|7|21|11", "2|8|21|11", "3|9|NULL|8", "1|13|5|4"}));
}

TEST_F(WindowPlanTest, Nullability) {
    // n over a column that can't be NULL, then over one that can.
    const auto nullable = [&](const std::string& call, const std::string& from = "g") {
        const auto plan = PlanOf("SELECT " + call + " FROM " + from);
        return Added(*Windows(*plan).at(0)).at(0).nullable;
    };
    for (const std::string call : {"row_number() OVER ()", "rank() OVER (ORDER BY o)", "dense_rank() OVER (ORDER BY o)", "percent_rank() OVER (ORDER BY o)", "cume_dist() OVER (ORDER BY o)",
                                   "count(*) OVER ()", "count(v) OVER (ORDER BY o)"}) {
        EXPECT_FALSE(nullable(call)) << call;
        EXPECT_FALSE(nullable(call, "gz")) << call;
    }
    for (const std::string f : {"sum", "avg", "min", "max", "first_value", "last_value", "ntile"}) {
        EXPECT_FALSE(nullable(f + "(id) OVER (ORDER BY o)")) << f;
        EXPECT_FALSE(nullable(f + "(id + 1) OVER ()")) << f;
        EXPECT_TRUE(nullable(f + "(v) OVER (ORDER BY o)")) << f;
        EXPECT_TRUE(nullable(f + "(CASE WHEN id > 1 THEN id END) OVER ()")) << f;
        // A LEFT join's right side may be NULL though its column can't be.
        EXPECT_TRUE(nullable(f + "(y.id) OVER ()", "g x LEFT JOIN g y ON x.id = y.p")) << f;
        EXPECT_FALSE(nullable(f + "(x.id) OVER ()", "g x LEFT JOIN g y ON x.id = y.p")) << f;
    }
    for (const std::string call : {"lag(id) OVER (ORDER BY id)", "lead(id, 0) OVER ()", "lag(id, 1, 0) OVER (ORDER BY id)", "nth_value(id, 1) OVER ()"}) EXPECT_TRUE(nullable(call)) << call;

    // What reads a column typed not nullable believes it: a count would drop its argument.
    EXPECT_EQ(Rows("SELECT count(*), count(l), count(r), count(s), count(n), count(f) FROM (SELECT lag(id) OVER (ORDER BY id) AS l, row_number() OVER () AS r, sum(v) OVER (ORDER BY id) AS s, "
                   "ntile(v) OVER (ORDER BY id) AS n, first_value(v) OVER (ORDER BY id) AS f FROM g WHERE id > 2 AND id < 5) q"),
              std::vector<std::string>{"2|1|2|1|1|0"});
    EXPECT_EQ(Rows("SELECT count(*), count(s), count(f), count(m) FROM (SELECT sum(y.id) OVER (PARTITION BY x.id) AS s, first_value(y.id) OVER (PARTITION BY x.id) AS f, "
                   "max(y.id) OVER (PARTITION BY x.id) AS m FROM g x LEFT JOIN g y ON y.p = x.id AND y.id > 7) q"),
              std::vector<std::string>{"13|3|3|3"});
}

TEST_F(WindowPlanTest, ScansListWindowColumns) {
    const auto read = [&](const std::string& sql) {
        const auto plan = PlanOf(sql);
        for (const PlanNode* node : Nodes(*plan)) {
            if (node->type == PlanNodeType::SEQ_SCAN) return test::ReadColumnsText(static_cast<const SeqScanPlanNode*>(node)->read_columns);
        }
        return std::string("no scan");
    };
    EXPECT_EQ(read("SELECT sum(v) OVER (PARTITION BY p ORDER BY o) FROM g"), "[1, 2, 3]");
    EXPECT_EQ(read("SELECT rank() OVER (ORDER BY o) FROM g"), "[2]");
    EXPECT_EQ(read("SELECT rank() OVER (PARTITION BY p) FROM g"), "[1]");
    EXPECT_EQ(read("SELECT lag(id, 1, v) OVER () FROM g"), "[0, 3]");
    EXPECT_EQ(read("SELECT nth_value(id, v) OVER () FROM g"), "[0, 3]");
    EXPECT_EQ(read("SELECT id FROM g ORDER BY rank() OVER (ORDER BY v)"), "[0, 3]");
    // A window that needs no column, and a definition no call uses.
    EXPECT_EQ(read("SELECT count(*) OVER () FROM g"), "[]");
    EXPECT_EQ(read("SELECT id FROM g WINDOW w AS (PARTITION BY p ORDER BY o)"), "[0]");
    EXPECT_EQ(Rows("SELECT count(*) OVER () AS n FROM g WHERE id < 3"), (std::vector<std::string>{"2", "2"}));
    EXPECT_EQ(Rows("SELECT count(*) OVER () AS n FROM one"), std::vector<std::string>{"1"});
    EXPECT_EQ(Rows("SELECT count(*) OVER () AS n FROM gz"), std::vector<std::string>{});
    EXPECT_EQ(Rows("SELECT row_number() OVER () AS r"), std::vector<std::string>{"1"});
    EXPECT_EQ(Rows("SELECT row_number() OVER () AS r WHERE 1 = 0"), std::vector<std::string>{});
}

TEST_F(WindowPlanTest, OnlyColumnsReadAboveGoUp) {
    // Ties go by the columns handed up. Nothing reads a, so b alone numbers the two rows.
    EXPECT_EQ(Rows("SELECT b, row_number() OVER (ORDER BY k) AS r FROM (SELECT * FROM tied) q ORDER BY b"), (std::vector<std::string>{"1|1", "2|2"}));
    EXPECT_EQ(Rows("SELECT a, row_number() OVER (ORDER BY k) AS r FROM (SELECT * FROM tied) q ORDER BY a"), (std::vector<std::string>{"1|1", "2|2"}));
    EXPECT_EQ(Rows("SELECT b, r FROM (SELECT a, b, row_number() OVER (ORDER BY k) AS r FROM tied) q ORDER BY b"), (std::vector<std::string>{"1|1", "2|2"}));

    // A call nothing reads isn't computed: this ntile would fail, and this key too.
    EXPECT_EQ(Rows("SELECT count(*), max(r) FROM (SELECT ntile(id - 1) OVER (ORDER BY id) AS n, rank() OVER (ORDER BY id) AS r FROM g) q"), std::vector<std::string>{"13|13"});
    EXPECT_EQ(Rows("SELECT count(*), max(id) FROM (SELECT id, rank() OVER (ORDER BY 1 / (id - 1)) AS r FROM g) q"), std::vector<std::string>{"13|13"});
    EXPECT_EQ(ErrorOf("SELECT max(n) FROM (SELECT ntile(id - 1) OVER (ORDER BY id) AS n FROM g) q"), "22014 argument of ntile must be greater than zero");
}

// ---- Groups ----

TEST_F(WindowPlanTest, WindowsReadTheGroups) {
    // A key, an expression key and aggregates, in an argument and in both kinds of key.
    EXPECT_EQ(Rows("SELECT p, sum(v) AS s, sum(sum(v)) OVER (ORDER BY p) AS running, rank() OVER (ORDER BY count(*) DESC) AS r FROM g GROUP BY p ORDER BY p"),
              (std::vector<std::string>{"1|27|27|1", "2|11|38|2", "3|8|46|4", "NULL|14|60|2"}));
    EXPECT_EQ(Rows("SELECT p + 1 AS k, sum(count(*)) OVER (PARTITION BY p + 1) AS s, max(p + 1) OVER (ORDER BY p + 1 DESC NULLS LAST) AS m FROM g GROUP BY p + 1 ORDER BY 1"),
              (std::vector<std::string>{"2|6|4", "3|3|4", "4|1|4", "NULL|3|4"}));
    EXPECT_EQ(Rows("SELECT p FROM g GROUP BY p ORDER BY sum(count(*)) OVER (ORDER BY p) DESC"), (std::vector<std::string>{"NULL", "3", "2", "1"}));
    // One group with no GROUP BY, over no rows too.
    EXPECT_EQ(Rows("SELECT count(*) AS n, sum(count(*)) OVER () AS s, row_number() OVER () AS r FROM g"), std::vector<std::string>{"13|13|1"});
    EXPECT_EQ(Rows("SELECT count(*) AS n, sum(count(*)) OVER () AS s, sum(sum(v)) OVER () AS v FROM gz"), std::vector<std::string>{"0|0|NULL"});
    // The window's call alone groups nothing.
    EXPECT_EQ(Rows("SELECT id, sum(v) OVER () AS s FROM g WHERE id < 3 ORDER BY id"), (std::vector<std::string>{"1|12", "2|12"}));
    EXPECT_EQ(Rows("SELECT p, sum(count(DISTINCT o)) OVER (ORDER BY p) AS s FROM g GROUP BY p ORDER BY p"), (std::vector<std::string>{"1|3", "2|5", "3|6", "NULL|8"}));
}

TEST_F(WindowPlanTest, WhichUngroupedColumnIsNamed) {
    EXPECT_EQ(ErrorOf("SELECT p, rank() OVER (ORDER BY id) FROM g GROUP BY p"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT p, count(*) OVER (PARTITION BY o) FROM g GROUP BY p"), Ungrouped("g.o"));
    EXPECT_EQ(ErrorOf("SELECT p, sum(v) OVER () FROM g GROUP BY p"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT p, lag(p, 1, v) OVER () FROM g GROUP BY p"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT sum(v), rank() OVER (ORDER BY id) FROM g"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT p, rank() OVER w FROM g GROUP BY p WINDOW w AS (ORDER BY id)"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT p + 1, count(*) OVER (PARTITION BY p) FROM g GROUP BY p + 1"), Ungrouped("g.p"));
    EXPECT_EQ(ErrorOf("SELECT p, sum((SELECT max(x) FROM one WHERE x = g.id)) OVER () FROM g GROUP BY p"), "42803 subquery uses ungrouped column \"g.id\" from outer query");

    // The outputs and sort keys first, a call's arguments with them, then the WINDOW clause,
    // then the keys written after OVER, then HAVING.
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY id), v FROM g GROUP BY p"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY id), sum(v) OVER () FROM g GROUP BY p"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY id) FROM g GROUP BY p ORDER BY v"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT p FROM g GROUP BY p ORDER BY rank() OVER (ORDER BY id), v"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT p FROM g GROUP BY p WINDOW w AS (ORDER BY id) ORDER BY v"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY id) FROM g GROUP BY p WINDOW w AS (ORDER BY v)"), Ungrouped("g.v"));
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (PARTITION BY v ORDER BY id) FROM g GROUP BY p"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY id) FROM g GROUP BY p HAVING v > 1"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT p FROM g GROUP BY p HAVING v > 1 WINDOW w AS (ORDER BY id)"), Ungrouped("g.id"));
}

TEST_F(WindowPlanTest, UnusedDefinitions) {
    // Checked, and an aggregate in one groups the query, but never computed.
    EXPECT_EQ(ErrorOf("SELECT p FROM g GROUP BY p WINDOW w AS (ORDER BY id)"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT id FROM g WINDOW w AS (ORDER BY count(*))"), Ungrouped("g.id"));
    EXPECT_EQ(ErrorOf("SELECT p FROM g GROUP BY p WINDOW w AS (ORDER BY (SELECT max(x) FROM one WHERE x = g.id))"), "42803 subquery uses ungrouped column \"g.id\" from outer query");
    EXPECT_EQ(Rows("SELECT 1 AS a FROM g WINDOW w AS (ORDER BY count(*))"), std::vector<std::string>{"1"});
    EXPECT_EQ(Rows("SELECT p FROM g GROUP BY p WINDOW w AS (PARTITION BY p, sum(v) ORDER BY count(*)) ORDER BY p"), (std::vector<std::string>{"1", "2", "3", "NULL"}));
    EXPECT_EQ(Rows("SELECT id FROM g WHERE id < 3 WINDOW w AS (ORDER BY 1 / 0, (SELECT v FROM g)) ORDER BY id"), (std::vector<std::string>{"1", "2"}));

    // A subquery in one may read a group key, in its query or in its left operand.
    const std::vector<std::string> keys{"1", "2", "3", "4", "5", "NULL"};
    for (const std::string def : {"ORDER BY (SELECT max(u.id) FROM u WHERE u.k = t.k)", "ORDER BY (SELECT max(u.id) FROM u WHERE u.k < t.k)", "PARTITION BY EXISTS (SELECT 1 FROM u WHERE u.k = t.k)",
                                  "ORDER BY k IN (SELECT u.id FROM u WHERE u.k = t.k)", "ORDER BY max(id) IN (SELECT u.id FROM u WHERE u.k = t.k), sum((SELECT max(u.id) FROM u WHERE u.k = t.id))"}) {
        EXPECT_EQ(Rows("SELECT k FROM t GROUP BY k WINDOW w AS (" + def + ") ORDER BY k"), keys) << def;
    }
    EXPECT_EQ(Line("SELECT (SELECT max(u.qty) FROM u WHERE u.k = t.k GROUP BY u.k WINDOW w AS (ORDER BY (SELECT max(v.k) FROM v WHERE v.k = u.k))) AS m FROM t ORDER BY t.id"), "5 5 8 8 9 NULL 9 6 NULL 12 8 6");
    // Any other column there is still ungrouped.
    const std::string inside = "42803 subquery uses ungrouped column \"t.id\" from outer query";
    for (const std::string def : {"ORDER BY (SELECT max(u.id) FROM u WHERE u.k = t.id)", "ORDER BY (SELECT max(u.id) FROM u WHERE u.k < t.id)", "PARTITION BY EXISTS (SELECT 1 FROM u WHERE u.k = t.id)",
                                  "ORDER BY k IN (SELECT u.id FROM u WHERE u.k = t.id)"}) {
        EXPECT_EQ(ErrorOf("SELECT k FROM t GROUP BY k WINDOW w AS (" + def + ")"), inside) << def;
    }
    EXPECT_EQ(ErrorOf("SELECT k FROM t GROUP BY k WINDOW w AS (ORDER BY id IN (SELECT u.id FROM u WHERE u.k = t.k))"), Ungrouped("t.id"));
    EXPECT_EQ(ErrorOf("SELECT k + 1 FROM t GROUP BY k + 1 WINDOW w AS (ORDER BY (SELECT max(u.id) FROM u WHERE u.k = t.k))"), "42803 subquery uses ungrouped column \"t.k\" from outer query");

    // In a correlated subquery, one that reads the query around it, and one that groups.
    EXPECT_EQ(Line("SELECT (SELECT max(u.qty) FROM u WHERE u.k = t.k WINDOW w AS (ORDER BY t.id)) AS m FROM t ORDER BY t.id"), "5 5 8 8 9 NULL 9 6 NULL 12 8 6");
    EXPECT_EQ(Line("SELECT (SELECT u.qty FROM u WHERE u.id = t.id WINDOW w AS (ORDER BY t.k, u.id)) AS q FROM t ORDER BY t.id"), "5 3 8 1 12 0 4 9 2 6 NULL NULL");
    EXPECT_EQ(Line("SELECT (SELECT u.qty FROM u WHERE u.id = 1 WINDOW w AS (ORDER BY t.k)) AS q FROM t WHERE t.id < 4 ORDER BY t.id"), "5 5 5");
    EXPECT_EQ(Line("SELECT (SELECT 5 FROM u WHERE u.k = t.k WINDOW w AS (ORDER BY count(*))) AS q FROM t ORDER BY t.id"), "5 5 5 5 5 5 5 5 5 5 5 5");
    EXPECT_EQ(Line("SELECT (SELECT 5 FROM u WINDOW w AS (ORDER BY t.id, count(*))) AS q FROM t WHERE id < 3 ORDER BY t.id"), "5 5");
    // Reading the outer row there costs nothing: the key alone still makes a plain grouped join.
    EXPECT_EQ(test::DumpPlan(*PlanOf("SELECT (SELECT max(u.qty) FROM u WHERE u.k = t.k WINDOW w AS (ORDER BY t.id)) AS m FROM t")).find("*domain*"), std::string::npos);
    EXPECT_EQ(Line("SELECT (SELECT max(u.qty) FROM u WHERE u.k = t.k GROUP BY u.k WINDOW w AS (PARTITION BY u.k ORDER BY t.id, count(*))) AS m FROM t ORDER BY t.id"), "5 5 8 8 9 NULL 9 6 NULL 12 8 6");
    for (const std::string key : {"u.id", "u.k"}) {
        EXPECT_EQ(ErrorOf("SELECT (SELECT max(u.qty) FROM u WHERE u.k = t.k WINDOW w AS (ORDER BY " + key + ")) FROM t"), Ungrouped(key));
        EXPECT_EQ(ErrorOf("SELECT (SELECT max(u.qty) FROM u WHERE u.k < t.k WINDOW w AS (ORDER BY " + key + ")) FROM t"), Ungrouped(key));
    }
}

// ---- Subqueries ----

TEST_F(WindowPlanTest, WhereSubqueryJoinsSit) {
    // From the root down: the joins and the nodes they're placed against.
    const auto spine = [](const PlanNode& root) {
        std::string out;
        for (const PlanNode* node = &root;; node = node->children[0].get()) {
            if (node->type == PlanNodeType::WINDOW) out += "window ";
            if (node->type == PlanNodeType::AGGREGATE) out += "aggregate ";
            if (node->type == PlanNodeType::NESTED_LOOP_JOIN) out += std::string(JoinTypeName(static_cast<const NestedLoopJoinPlanNode*>(node)->join_type)) + " ";
            if (node->type == PlanNodeType::HASH_JOIN) out += std::string(JoinTypeName(static_cast<const HashJoinPlanNode*>(node)->join_type)) + " ";
            if (node->children.empty()) return out;
        }
    };
    // All three at once: one below the groups, one over them that the window's own key
    // reads, and one whose condition reads the window.
    const std::string all =
        "SELECT p, sum((SELECT max(x) FROM one)) AS s, rank() OVER (ORDER BY count(*), (SELECT max(i.v) FROM g i WHERE i.p = g.p)) IN (SELECT v FROM g WHERE v < 4) AS b FROM g GROUP BY p ORDER BY p";
    EXPECT_EQ(spine(*PlanOf(all)), "MARK window SINGLE aggregate SINGLE ");
    EXPECT_EQ(Rows(all), (std::vector<std::string>{"1|6|0", "2|3|1", "3|1|1", "NULL|3|1"}));

    // With no groups: what a window's argument or key reads is below it, whatever reads it above.
    const std::string plain =
        "SELECT id, sum((SELECT max(x) FROM one)) OVER (ORDER BY id) AS s, rank() OVER (ORDER BY o, (SELECT max(i.id) FROM g i WHERE i.p = g.p)) IN (SELECT v FROM g WHERE v < 7) AS b FROM g ORDER BY id";
    EXPECT_EQ(spine(*PlanOf(plain)), "MARK window window SINGLE SINGLE ");
    EXPECT_EQ(Line("SELECT b FROM (" + plain + ") q ORDER BY id"), "1 1 0 0 0 1 1 1 1 1 0 0 0");

    // A join on another's mark that reads a window goes above it too.
    const std::string marks = "SELECT id, (rank() OVER (ORDER BY o) IN (SELECT v FROM g WHERE v > 5)) IN (SELECT v > 100 FROM g WHERE v > 5) AS b FROM g ORDER BY id";
    EXPECT_EQ(spine(*PlanOf(marks)), "MARK MARK window ");
    EXPECT_EQ(Line("SELECT b FROM (" + marks + ") q ORDER BY id"), "1 1 0 1 1 1 0 0 1 1 0 1 1");

    // An aggregate in the left operand works on rows, a subquery in its argument with it.
    EXPECT_EQ(Line("SELECT rank() OVER (ORDER BY sum((SELECT max(i.v) FROM g i WHERE i.p = x.v))) IN (SELECT 1) AS b FROM g x GROUP BY x.p ORDER BY 1"), "0 0 0 1");
    EXPECT_EQ(Line("SELECT sum((SELECT max(i.v) FROM g i WHERE i.p = x.v)) IN (SELECT 1) AS b FROM g x GROUP BY x.p ORDER BY 1"), "0 0 0 NULL");
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY (SELECT max(i.v) FROM g i WHERE i.p = x.v)) IN (SELECT 1) AS b FROM g x GROUP BY x.p"), "42803 subquery uses ungrouped column \"x.v\" from outer query");

    // An ANY or ALL that compares by order reads the window above, so its own join stays below.
    EXPECT_EQ(spine(*PlanOf("SELECT rank() OVER (ORDER BY o) > ALL (SELECT v FROM g) FROM g")), "window SINGLE ");
    // From ORDER BY, too.
    EXPECT_EQ(spine(*PlanOf("SELECT id FROM g ORDER BY rank() OVER (ORDER BY o) IN (SELECT 1), id")), "MARK window ");
    EXPECT_EQ(Line("SELECT id FROM g ORDER BY rank() OVER (ORDER BY o) IN (SELECT 1), id"), "3 4 5 7 8 11 12 13 1 2 6 9 10");
}

TEST_F(WindowPlanTest, NamesReachedOnlyThroughAWindow) {
    const auto dump = [&](const std::string& sql) { return test::DumpPlan(*PlanOf(sql)); };
    // A WITH query read a second time only by a window's key is computed once.
    EXPECT_NE(dump("WITH q AS (SELECT max(x) AS m FROM one) SELECT (SELECT m FROM q), rank() OVER (ORDER BY (SELECT m FROM q)) FROM g").find("Materialize q"), std::string::npos);
    EXPECT_NE(dump("WITH q AS (SELECT max(x) AS m FROM one) SELECT (SELECT m FROM q), rank() OVER w FROM g WINDOW w AS (ORDER BY (SELECT m FROM q))").find("Materialize q"), std::string::npos);

    // A subquery's output that is a window is typed by its argument, a subquery there included.
    EXPECT_EQ(Line("SELECT id FROM t WHERE d IN (SELECT first_value(d) OVER (ORDER BY id) FROM t) ORDER BY id"), "1");
    EXPECT_EQ(Line("SELECT id FROM t WHERE d IN (SELECT max((SELECT min(d) FROM t)) OVER () FROM t) ORDER BY id"), "6");
    EXPECT_EQ(Line("SELECT id FROM t WHERE d IN (SELECT max((SELECT min(d) FROM t)) OVER () FROM t UNION SELECT d FROM t WHERE id = 1) ORDER BY id"), "1 6");

    // One in a window's key that can't be planned yet is refused for itself.
    EXPECT_EQ(ErrorOf("SELECT rank() OVER (ORDER BY (SELECT u.qty FROM u WHERE u.k = t.k ORDER BY u.id LIMIT 1)) FROM t"), "0A000 a correlated subquery with LIMIT isn't supported yet");
    // The outer column stands only in the window's partition key, and it's the outer row's.
    EXPECT_EQ(Line("SELECT (SELECT sum(u.qty) OVER (PARTITION BY t.id) FROM u WHERE u.id = 3) AS s FROM t WHERE t.id < 4 ORDER BY t.id"), "8 8 8");
}

// ---- Inside correlated subqueries ----

// Each outer row's window sees only the rows that row matches. u has overlapping qty
// under different k, so a window over every outer row's matches numbers them otherwise.
TEST_F(WindowPlanTest, CorrelationJoinsThePartition) {
    const auto where = [&](const std::string& term) { return EveryWay("SELECT t.id FROM t WHERE " + term + " ORDER BY t.id"); };
    const auto each = [&](const std::string& value) { return EveryWay("SELECT " + value + " AS x FROM t ORDER BY t.id"); };
    EXPECT_EQ(where("t.id IN (SELECT row_number() OVER (ORDER BY u.qty, u.id) FROM u WHERE u.k = t.k)"), "1 2");
    EXPECT_EQ(each("1 IN (SELECT row_number() OVER (ORDER BY u.qty, u.id) FROM u WHERE u.k = t.k)"), "1 1 1 1 1 0 1 1 0 1 1 1");
    // A term beside the key, and one that is no key at all, filter before the window.
    EXPECT_EQ(where("t.id IN (SELECT row_number() OVER (ORDER BY u.qty, u.id) FROM u WHERE u.k = t.k AND u.id <> t.id)"), "1 2");
    EXPECT_EQ(each("(SELECT DISTINCT count(*) OVER () FROM u WHERE u.k = t.k AND u.id <> t.id)"), "1 2 1 2 2 NULL 2 1 NULL 1 2 1");
    EXPECT_EQ(where("t.id IN (SELECT row_number() OVER (ORDER BY u.qty, u.id) FROM u WHERE u.qty > t.k)"), "1 2 3 4 5");
    EXPECT_EQ(each("(SELECT DISTINCT count(*) OVER () FROM u WHERE u.qty > t.k)"), "8 8 7 7 6 NULL 6 5 NULL 4 7 5");
    EXPECT_EQ(each("1 IN (SELECT count(*) OVER () FROM u WHERE u.k = t.k AND u.id <> t.id)"), "1 0 1 0 0 0 0 1 0 1 0 1");
    // The window itself reads out, in its order and in its partition.
    EXPECT_EQ(each("1 IN (SELECT row_number() OVER (ORDER BY u.qty + t.k, u.id) FROM u WHERE u.k = t.k)"), "1 1 1 1 1 0 1 1 0 1 1 1");
    EXPECT_EQ(where("t.id + 7 IN (SELECT sum(u.qty) OVER (PARTITION BY t.k ORDER BY u.id) FROM u WHERE u.k = t.k)"), "2 4");
    // A NULL key matches nothing, but it's an outer row of its own where the term lets it in.
    EXPECT_EQ(EveryWay("SELECT t.id IN (SELECT row_number() OVER (ORDER BY u.qty, u.id) FROM u WHERE u.k = t.k) AS x FROM t WHERE t.k IS NULL"), "0 0");
    EXPECT_EQ(each("(SELECT DISTINCT count(*) OVER () FROM u WHERE u.k = t.k OR t.k IS NULL)"), "2 2 2 2 2 10 2 1 10 1 2 1");
    // EXISTS drops the window with its select list.
    EXPECT_EQ(where("EXISTS (SELECT rank() OVER () FROM u WHERE u.k = t.k)"), "1 2 3 4 5 7 8 10 11 12");

    // Over groups, and compared by order.
    EXPECT_EQ(each("(SELECT DISTINCT count(*) OVER () FROM u WHERE u.k = t.k GROUP BY u.name)"), "2 2 2 2 2 NULL 2 1 NULL 1 2 1");
    EXPECT_EQ(each("(SELECT DISTINCT sum(count(*)) OVER () FROM u WHERE u.qty > t.k GROUP BY u.k)"), "8 8 7 7 6 NULL 6 5 NULL 4 7 5");
    EXPECT_EQ(where("t.id > ALL (SELECT rank() OVER (ORDER BY u.qty) FROM u WHERE u.k = t.k)"), "3 4 5 6 7 8 9 10 11 12");

    // Every window of the level, however deep in an expression: a CASE, a default's value, an operand.
    EXPECT_EQ(each("(SELECT DISTINCT CASE WHEN count(*) OVER () > 1 THEN sum(u.qty) OVER () + 100 ELSE -1 END FROM u WHERE u.k = t.k)"), "109 109 111 111 110 NULL 110 -1 NULL -1 111 -1");
    EXPECT_EQ(each("(SELECT lag(u.qty, 1, -1) OVER (ORDER BY u.id) + lead(u.qty, 1, 0) OVER (ORDER BY u.id) FROM u WHERE u.k = t.k AND u.id = t.id)"), "-1 NULL -1 NULL NULL NULL NULL NULL NULL NULL NULL NULL");
    EXPECT_EQ(each("(SELECT DISTINCT max(u.qty) OVER () IN (SELECT w.k + 4 FROM w) FROM u WHERE u.k = t.k)"), "1 1 1 1 1 NULL 1 1 NULL NULL 1 1");
}

// A term that isn't a key, or a window reading out, goes through the domain join; keys
// alone don't, and neither does a window nothing computes.
TEST_F(WindowPlanTest, CorrelatedWindowsPlans) {
    const auto partitions = [&](const std::string& subquery) {
        const auto plan = PlanOf("SELECT t.id IN (" + subquery + ") FROM t");
        std::string out = test::DumpPlan(*plan).find("*domain*") != std::string::npos ? "domain" : "keys";
        for (const WindowPlanNode* window : Windows(*plan)) {
            for (const auto& key : window->partition_by) {
                const auto* col = dynamic_cast<const ColumnRef*>(key.get());
                out += " " + (col != nullptr ? col->column_name : std::string("?"));
                // Bound by id, never by a name another column may have.
                if (col != nullptr) EXPECT_NE(col->column_id, 0u) << subquery;
            }
        }
        return out;
    };
    EXPECT_EQ(partitions("SELECT rank() OVER (ORDER BY u.qty) FROM u WHERE u.k = t.k"), "keys k");
    EXPECT_EQ(partitions("SELECT rank() OVER (PARTITION BY u.name ORDER BY u.qty) FROM u WHERE u.k = t.k AND t.id = u.id"), "keys name k id");
    // A column it partitions by already isn't added again.
    EXPECT_EQ(partitions("SELECT rank() OVER (PARTITION BY u.k ORDER BY u.qty) FROM u WHERE u.k = t.k"), "keys k");
    EXPECT_EQ(partitions("SELECT rank() OVER (ORDER BY u.qty) FROM u WHERE u.k = t.k AND u.id <> t.id"), "domain k id");
    EXPECT_EQ(partitions("SELECT rank() OVER (ORDER BY t.id) FROM u WHERE u.k = t.k"), "domain k id");
    // The same term beside the key, with no window computed.
    EXPECT_EQ(partitions("SELECT u.qty FROM u WHERE u.k = t.k AND u.id <> t.id"), "keys");
    EXPECT_EQ(partitions("SELECT u.qty FROM u WHERE u.k = t.k AND u.id <> t.id WINDOW w AS (ORDER BY u.id, t.id)"), "keys");
    EXPECT_EQ(partitions("SELECT u.qty FROM u WHERE u.k = t.k AND u.id <> t.id ORDER BY rank() OVER (ORDER BY u.id)"), "keys");
    // A window of a query inside is that query's own.
    EXPECT_EQ(partitions("SELECT q.r FROM (SELECT u.k, rank() OVER (ORDER BY u.qty) AS r FROM u) q WHERE q.k = t.k"), "keys");
}

// A key between two types can meet several inner values with one outer value, and a
// window partitioned by the inner column would take that outer row's rows apart.
TEST_F(WindowPlanTest, CorrelatedKeysOfTwoTypes) {
    const auto count = [&](const std::string& key) { return EveryWay("SELECT (SELECT DISTINCT count(*) OVER () FROM inner_keys i WHERE " + key + ") AS c FROM outer_keys o ORDER BY o.id"); };
    EXPECT_EQ(count("i.b = o.f"), "2 2 2 NULL NULL NULL");
    EXPECT_EQ(count("o.f = i.n"), "2 2 2 NULL NULL 1");
    EXPECT_EQ(count("i.f = o.b"), "2 2 2 NULL NULL NULL");
    // A numeric worked out inside a query has a numeric's name and may still be a double.
    EXPECT_EQ(EveryWay("SELECT (SELECT DISTINCT count(*) OVER () FROM inner_keys i WHERE i.n = o.f) AS c FROM (SELECT id, f + 0 AS f FROM outer_keys) o ORDER BY o.id"), "2 2 2 NULL NULL 1");
    // One type: the key's own column is enough, and zeros of both signs are one outer value.
    EXPECT_EQ(count("i.b = o.b"), "1 2 2 NULL NULL 2");
    EXPECT_EQ(count("i.n = o.n"), "1 2 2 NULL NULL 1");
    // A NaN key meets nothing here, as in any join of this build; Postgres has 1 for the fourth.
    EXPECT_EQ(count("i.f = o.f"), "2 2 2 NULL NULL 2");
    // Through the domain a NaN, a NULL and the two zeros are one outer value each.
    EXPECT_EQ(count("i.v > 2 AND (o.f IS NULL OR o.f <> 0)"), "6 NULL NULL 6 6 6");

    const auto domain = [&](const std::string& key) { return test::DumpPlan(*PlanOf("SELECT 2 IN (SELECT count(*) OVER () FROM inner_keys i WHERE " + key + ") FROM outer_keys o")).find("*domain*") != std::string::npos; };
    EXPECT_TRUE(domain("i.b = o.f"));
    EXPECT_TRUE(domain("i.n = o.f"));
    // Whole numbers meet exactly, and a double inside is partitioned as it's compared.
    EXPECT_FALSE(domain("i.id = o.b"));
    EXPECT_FALSE(domain("i.f = o.b"));
    EXPECT_FALSE(domain("i.b = o.b"));
    EXPECT_FALSE(domain("i.f = o.f"));
    EXPECT_FALSE(domain("i.n = o.n"));
    // Without a window such a key plans as it did.
    EXPECT_EQ(test::DumpPlan(*PlanOf("SELECT 2 IN (SELECT i.v FROM inner_keys i WHERE i.b = o.f) FROM outer_keys o")).find("*domain*"), std::string::npos);
}

// One group for each outer row, its value worked out in the query around it, where a
// window would see every outer row's group: refused wherever such a subquery stands.
TEST_F(WindowPlanTest, WindowsOverOneCorrelatedGroup) {
    const std::string refused = "0A000 a window function in a correlated one-group subquery isn't supported yet";
    const std::string sum = "(SELECT sum(sum(u.qty)) OVER () FROM u WHERE u.k = t.k)";
    for (const std::string sql : {
             "SELECT " + sum + " FROM t",
             "SELECT 1 + CASE WHEN t.id > 3 THEN " + sum + " END FROM t",
             "SELECT id FROM t WHERE id < " + sum,
             "SELECT id FROM t WHERE k IN " + sum,
             "SELECT id FROM t WHERE k <= ALL " + sum,
             "SELECT k FROM t GROUP BY k HAVING count(*) < " + sum,
             "SELECT t.id FROM t JOIN w ON w.k = t.k AND t.id < " + sum,
             "SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE t.id < " + sum,
             "SELECT id FROM t ORDER BY " + sum,
             "SELECT sum(" + sum + ") FROM t",
             "SELECT sum(" + sum + ") OVER () FROM t",
             "SELECT rank() OVER (PARTITION BY t.id ORDER BY " + sum + ") FROM t",
             std::string("SELECT (SELECT rank() OVER (ORDER BY sum(u.qty)) FROM u WHERE u.k < t.k) FROM t"),
             std::string("SELECT (SELECT rank() OVER () FROM u WHERE u.k = t.k HAVING true) FROM t"),
             std::string("SELECT (SELECT 1 + CASE WHEN max(u.qty) > 3 THEN rank() OVER () END FROM u WHERE u.k = t.k) FROM t"),
             std::string("SELECT (SELECT rank() OVER () + count(*) FROM u WHERE u.k = t.k ORDER BY rank() OVER ()) FROM t"),
         }) {
        EXPECT_EQ(ErrorOf(sql), refused) << sql;
    }
    // A definition no call uses is no window, whatever it holds.
    EXPECT_EQ(EveryWay("SELECT (SELECT sum(u.qty) FROM u WHERE u.k = t.k WINDOW w AS (ORDER BY count(*), t.id)) AS s FROM t ORDER BY t.id"), "9 9 11 11 10 NULL 10 6 NULL 12 11 6");
    // The refusals there already come first, in one subquery and among several.
    EXPECT_EQ(ErrorOf("SELECT (SELECT sum(sum(u.qty)) OVER () FROM u WHERE u.k = t.k LIMIT 1) FROM t"), "0A000 a correlated subquery with LIMIT isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT (SELECT sum(sum(u.qty)) OVER () + (SELECT 1) FROM u WHERE u.k = t.k) FROM t"), "0A000 a subquery in an expression isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT " + sum + ", (SELECT max(u.qty) + (SELECT 1) FROM u WHERE u.k = t.k) FROM t"), "0A000 a subquery in an expression isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT " + sum + ", (SELECT u.qty FROM u WHERE u.k = t.k LIMIT 1) FROM t"), "0A000 a correlated subquery with LIMIT isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT " + sum + ", (SELECT max(r) FROM (SELECT rank() OVER (ORDER BY u.qty) AS r FROM u WHERE u.k = t.k) s) FROM t"), "0A000 a reference two or more query levels out isn't supported yet");
    // Not correlated, one group is an ordinary query.
    EXPECT_EQ(EveryWay("SELECT (SELECT sum(sum(u.qty)) OVER () FROM u) AS s FROM t WHERE t.id < 3"), "50 50");
}

// A window that only sorts one group's one row, or stands where EXISTS never reads it,
// changes nothing: each query answers as it does without that window.
TEST_F(WindowPlanTest, WindowsOneCorrelatedGroupNeverReads) {
    const std::string sorted = "(SELECT sum(u.qty) FROM u WHERE u.k = t.k ORDER BY rank() OVER (ORDER BY count(*), sum(u.qty)))";
    const std::string kept = "(SELECT sum(u.qty) FROM u WHERE u.k = t.k HAVING count(*) > 1 ORDER BY max(count(*)) OVER ())";
    // A LEFT join under the WHERE first of all: a term it can't place there used to crash.
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE t.id < " + sorted + " ORDER BY t.id"), "1 2 3 3 4 4 5 7 10");
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE t.id < " + kept + " OR w.k IS NULL ORDER BY t.id"), "1 2 3 3 4 4 5 6 7 9");
    EXPECT_EQ(EveryWay("SELECT " + sorted + " AS x FROM t ORDER BY t.id"), "9 9 11 11 10 NULL 10 6 NULL 12 11 6");
    EXPECT_EQ(EveryWay("SELECT " + kept + " AS x FROM t ORDER BY t.id"), "9 9 11 11 10 NULL 10 NULL NULL NULL 11 NULL");
    EXPECT_EQ(EveryWay("SELECT 1 + CASE WHEN t.id > 3 THEN " + sorted + " END AS x FROM t ORDER BY t.id"), "NULL NULL NULL 12 11 NULL 11 7 NULL 13 12 7");
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE id < " + sorted + " ORDER BY id"), "1 2 3 4 5 7 10");
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k + 5 IN " + sorted + " ORDER BY id"), "");
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE k <= ALL " + sorted + " ORDER BY id"), "1 2 3 4 5 7 8 10 11 12");
    EXPECT_EQ(EveryWay("SELECT k FROM t GROUP BY k HAVING count(*) < " + sorted + " ORDER BY k"), "1 2 3 4 5");
    EXPECT_EQ(EveryWay("SELECT t.id FROM t JOIN w ON w.k = t.k AND t.id < " + sorted + " ORDER BY t.id"), "1 2 3 3 4 4 10");
    EXPECT_EQ(EveryWay("SELECT id FROM t ORDER BY " + sorted + ", id"), "8 12 1 2 5 7 3 4 11 10 6 9");
    EXPECT_EQ(EveryWay("SELECT sum(" + sorted + ") AS s FROM t"), "95");
    EXPECT_EQ(EveryWay("SELECT sum(" + sorted + ") OVER (ORDER BY id) AS s FROM t ORDER BY id"), "9 18 29 40 50 50 60 66 66 78 89 95");
    // No key, so its one group comes through the domain join.
    EXPECT_EQ(EveryWay("SELECT (SELECT count(*) FROM u WHERE u.k < t.k ORDER BY row_number() OVER (ORDER BY count(*))) AS x FROM t ORDER BY t.id"), "0 0 2 2 4 0 4 6 0 7 2 6");

    // EXISTS over one group is true, but for what HAVING drops.
    const std::string one = "EXISTS (SELECT sum(sum(u.qty)) OVER () FROM u WHERE u.k = t.k)";
    const std::string some = "EXISTS (SELECT rank() OVER (ORDER BY max(u.qty)) FROM u WHERE u.k = t.k HAVING count(*) > 1)";
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE " + one + " AND w.k IS NULL ORDER BY t.id"), "5 6 7 9");
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE NOT " + some + " ORDER BY t.id"), "6 8 9 10 12");
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE " + some + " OR w.k IS NULL ORDER BY t.id"), "1 2 3 3 4 4 5 6 7 9 11 11");
    EXPECT_EQ(EveryWay("SELECT " + one + " AS x FROM t ORDER BY t.id"), "1 1 1 1 1 1 1 1 1 1 1 1");
    EXPECT_EQ(EveryWay("SELECT " + some + " AS x FROM t ORDER BY t.id"), "1 1 1 1 1 0 1 0 0 0 1 0");
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE " + some + " ORDER BY id"), "1 2 3 4 5 7 11");
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE NOT " + one + " ORDER BY id"), "");
    EXPECT_EQ(EveryWay("SELECT k FROM t GROUP BY k HAVING " + some + " ORDER BY k"), "1 2 3");
    EXPECT_EQ(EveryWay("SELECT t.id FROM t JOIN w ON w.k = t.k AND " + some + " ORDER BY t.id"), "1 2 3 3 4 4 11 11");
    EXPECT_EQ(EveryWay("SELECT id FROM t ORDER BY " + some + ", id"), "6 8 9 10 12 1 2 3 4 5 7 11");
    EXPECT_EQ(EveryWay("SELECT sum(CASE WHEN " + some + " THEN id END) AS s FROM t"), "33");
    EXPECT_EQ(EveryWay("SELECT count(CASE WHEN " + some + " THEN 1 END) OVER (ORDER BY id) AS s FROM t ORDER BY id"), "1 2 3 4 5 5 6 6 6 6 7 7");
    EXPECT_EQ(EveryWay("SELECT EXISTS (SELECT rank() OVER () FROM u WHERE u.k < t.k HAVING count(*) > 2 ORDER BY rank() OVER ()) AS x FROM t ORDER BY t.id"), "0 0 0 0 1 0 1 1 0 1 0 1");

    // Each inside the other.
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE t.id < (SELECT sum(u.qty) FROM u WHERE u.k = t.k AND EXISTS (SELECT sum(count(*)) OVER () FROM v WHERE v.k = u.k HAVING count(*) > 1) ORDER BY rank() OVER ()) ORDER BY t.id"), "1 2 3 3 4 4");
    EXPECT_EQ(EveryWay("SELECT t.id FROM t LEFT JOIN w ON w.k = t.k WHERE EXISTS (SELECT sum(count(*)) OVER () FROM u WHERE u.k = t.k AND u.qty > (SELECT count(*) FROM v WHERE v.k = u.k ORDER BY rank() OVER (ORDER BY count(*))) HAVING count(*) > 1) ORDER BY t.id"), "1 2");
    // What they read is still checked: a column of no group.
    EXPECT_EQ(ErrorOf("SELECT EXISTS (SELECT rank() OVER (ORDER BY u.qty), count(*) FROM u WHERE u.k = t.k) FROM t"), Ungrouped("u.qty"));
}

// ---- With the rest of a query ----

TEST_F(WindowPlanTest, AfterTheWindow) {
    EXPECT_EQ(Rows("SELECT DISTINCT p, count(*) OVER (PARTITION BY p) AS n FROM g ORDER BY p"), (std::vector<std::string>{"1|6", "2|3", "3|1", "NULL|3"}));
    EXPECT_EQ(Line("SELECT DISTINCT lag(p, 1, 0) OVER (ORDER BY id) AS l FROM g ORDER BY lag(p, 1, 0) OVER (ORDER BY id)"), "0 1 2 3 NULL");
    EXPECT_EQ(Rows("SELECT DISTINCT ON (p) p, id, count(*) OVER () AS n FROM g ORDER BY p, id"), (std::vector<std::string>{"1|1|13", "2|6|13", "3|9|13", "NULL|10|13"}));
    EXPECT_EQ(Rows("SELECT DISTINCT ON (rank() OVER (ORDER BY o)) id FROM g ORDER BY rank() OVER (ORDER BY o), id DESC"), (std::vector<std::string>{"10", "11", "4", "13"}));
    EXPECT_EQ(Rows("SELECT id, count(*) OVER () AS n FROM g ORDER BY id LIMIT 2 OFFSET 1"), (std::vector<std::string>{"2|13", "3|13"}));
    EXPECT_EQ(Line("SELECT id FROM (SELECT id, row_number() OVER (PARTITION BY p ORDER BY v DESC, id) AS rn FROM g) q WHERE rn = 1 ORDER BY id"), "3 8 9 12");
    EXPECT_EQ(Rows("WITH q AS (SELECT id, rank() OVER (ORDER BY id DESC) AS r FROM g WHERE id < 4) SELECT a.id, b.id FROM q a JOIN q b ON a.r = b.id ORDER BY a.id"),
              (std::vector<std::string>{"1|3", "2|2", "3|1"}));
    EXPECT_EQ(Rows("SELECT id, row_number() OVER (ORDER BY id) AS r FROM g WHERE p = 2 UNION ALL SELECT id, row_number() OVER (ORDER BY id DESC) FROM g WHERE p = 2 ORDER BY 1, 2"),
              (std::vector<std::string>{"6|1", "6|3", "7|2", "7|2", "8|1", "8|3"}));
    // A window over a window, and an aggregate over one.
    EXPECT_EQ(Rows("SELECT max(s), count(DISTINCT r) FROM (SELECT sum(r) OVER (ORDER BY id) AS s, r FROM (SELECT id, rank() OVER (ORDER BY o) AS r FROM g) a) b"), std::vector<std::string>{"72|4"});
}

TEST_F(WindowPlanTest, AnUntypedValueTakesItsDefaultsType) {
    // The value is always NULL, so its type is the default's.
    const std::string sql =
        "SELECT id, lag(NULL, 2, k) OVER w AS a, lag(NULL, 2, m) OVER w AS b, lead(NULL, 1, d) OVER w AS c, lag(NULL, 1, name) OVER w AS e, lag(NULL, 1, f) OVER w AS h, lag(NULL, 1, 1.5) OVER w + id AS i "
        "FROM t WHERE id < 5 WINDOW w AS (ORDER BY id) ORDER BY id";
    EXPECT_EQ(Rows(sql), (std::vector<std::string>{"1|1|1.5|NULL|apple|1.5|2.5", "2|1|2.25|NULL|NULL|NULL|NULL", "3|NULL|NULL|NULL|NULL|NULL|NULL", "4|NULL|NULL|2024-03-01|NULL|NULL|NULL"}));
    const Schema outputs = db_->ExecuteSQL(sql).schema;
    const TypeId types[] = {TypeId::INTEGER, TypeId::INTEGER, TypeId::DECIMAL, TypeId::DATE, TypeId::VARCHAR, TypeId::DECIMAL, TypeId::DECIMAL};
    for (uint32_t c = 0; c < outputs.GetColumnCount(); ++c) EXPECT_EQ(outputs.GetColumn(c).type, types[c]) << outputs.GetColumn(c).name;

    // Two defaults of two types over one call, a NULL distance, and what reads the values above.
    EXPECT_EQ(Rows("SELECT sum(a), max(b), count(c) FROM (SELECT lag(NULL, 1, k) OVER (ORDER BY id) AS a, lag(NULL, 1, d) OVER (ORDER BY id) AS b, lag(NULL, NULL, k) OVER (ORDER BY id) AS c FROM t) q"),
              std::vector<std::string>{"1|2024-01-15|0"});
    EXPECT_EQ(Line("SELECT lag(NULL, 1, id) OVER (ORDER BY id) IN (SELECT 1) AS b FROM g WHERE id < 4 ORDER BY id"), "1 NULL NULL");
    EXPECT_EQ(Line("SELECT lag(NULL, 1, count(*)) OVER (ORDER BY k) AS a FROM t GROUP BY k ORDER BY k"), "2 NULL NULL NULL NULL NULL");
    // The extreme of an untyped argument is text.
    EXPECT_EQ(Rows("SELECT lag(max('x')) OVER () AS a, first_value(min(NULL)) OVER () AS b, lag(max('x'), 1, 'y') OVER () AS c FROM g"), std::vector<std::string>{"NULL|NULL|y"});
}

TEST_F(WindowPlanTest, WideSumsAreStillChecked) {
    // The sum has more digits than its argument, so a product of two may not fit; a value
    // taken from the argument has no more than it.
    const std::string too_wide = "22003 NUMERIC result is too wide";
    EXPECT_EQ(ErrorOf("SELECT sum(m) * sum(m) FROM big"), too_wide);
    EXPECT_EQ(ErrorOf("SELECT sum(m) OVER () * sum(m) OVER () AS s FROM big"), too_wide);
    EXPECT_EQ(ErrorOf("SELECT s * s FROM (SELECT sum(m) OVER () AS s FROM big) q"), too_wide);
    EXPECT_EQ(Rows("SELECT max(p - m * m) FROM (SELECT m, lag(m, 0) OVER () * max(m) OVER () AS p FROM big) q"), std::vector<std::string>{"0"});
}

// Postgres's name for a window's type, where a set operation's branches don't match.
TEST_F(WindowPlanTest, TypeNamesInMessages) {
    const auto mismatch = [&](const std::string& call) { return ErrorOf("SELECT " + call + " AS c FROM t UNION SELECT d FROM t"); };
    EXPECT_EQ(mismatch("rank() OVER ()"), "42804 UNION types bigint and date cannot be matched");
    EXPECT_EQ(mismatch("ntile(2) OVER ()"), "42804 UNION types integer and date cannot be matched");
    EXPECT_EQ(mismatch("cume_dist() OVER ()"), "42804 UNION types double precision and date cannot be matched");
    EXPECT_EQ(mismatch("lag(f) OVER ()"), "42804 UNION types double precision and date cannot be matched");
    EXPECT_EQ(mismatch("max(f) OVER ()"), "42804 UNION types double precision and date cannot be matched");
    EXPECT_EQ(mismatch("lag(m) OVER ()"), "42804 UNION types numeric and date cannot be matched");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE d IN (SELECT percent_rank() OVER () FROM t)"), "42883 operator does not exist: date = double precision");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE d IN (SELECT lag(f) OVER () FROM t)"), "42883 operator does not exist: date = double precision");
    EXPECT_EQ(mismatch("first_value(name) OVER ()"), "42804 UNION types character varying and date cannot be matched");
}

}  // namespace shilmandb
