#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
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
#include "executor/parallel/memory_budget.hpp"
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

// bl's rows, three row groups so many workers get morsels: four rows to an order o; s
// its supplier, 1 for an order's first row and 0 for the others, or 7 for the whole
// order when o % 5 == 0; k NULL every 97th row, else id % 50; x NULL every 17th row,
// else id % 40. Many rows meet exactly one other row of their order.
constexpr int kLineRows = 2 * 65536 + 3000;

struct LineRow {
    int o;
    int s;
    bool late;
    std::optional<int> k;
    std::optional<int> x;
};

std::vector<LineRow> LineRows() {
    std::vector<LineRow> rows;
    rows.reserve(kLineRows);
    for (int id = 0; id < kLineRows; ++id) {
        const int o = id / 4;
        LineRow row{o, o % 5 == 0 ? 7 : (id % 4 == 0 ? 1 : 0), id % 6 == 1 || o % 13 == 0, std::nullopt, std::nullopt};
        if (id % 97 != 0) row.k = id % 50;
        if (id % 17 != 0) row.x = id % 40;
        rows.push_back(row);
    }
    return rows;
}

// sk: one row for each k from 0 to 29, y = 10k, NULL for 5 and 7. sd: each k from 0 to
// 19 twice, with y = k % 4 and (k + 2) % 4, then (NULL, 1) and (3, NULL).
struct KeyRow {
    std::optional<int> k;
    std::optional<int> y;
};

std::vector<KeyRow> SkRows() {
    std::vector<KeyRow> rows;
    for (int k = 0; k < 30; ++k) rows.push_back({k, k == 5 || k == 7 ? std::nullopt : std::optional<int>(10 * k)});
    return rows;
}

std::vector<KeyRow> SdRows() {
    std::vector<KeyRow> rows;
    for (int k = 0; k < 20; ++k) {
        rows.push_back({k, k % 4});
        rows.push_back({k, (k + 2) % 4});
    }
    rows.push_back({std::nullopt, 1});
    rows.push_back({3, std::nullopt});
    return rows;
}

std::string Text(const std::optional<int64_t>& v) { return v ? std::to_string(*v) : "NULL"; }

// Rows counted by a value, as "value|count" sorted.
std::vector<std::string> CountedBy(const std::map<std::optional<int64_t>, int64_t>& counts) {
    std::vector<std::string> rows;
    for (const auto& [v, n] : counts) rows.push_back(Text(v) + "|" + std::to_string(n));
    return Sorted(std::move(rows));
}

// The sd rows whose k equals k; none for a NULL k.
std::vector<KeyRow> SdGroup(const std::optional<int>& k) {
    std::vector<KeyRow> out;
    if (!k) return out;
    for (const KeyRow& r : SdRows()) {
        if (r.k && *r.k == *k) out.push_back(r);
    }
    return out;
}

// x IN (group): 1, 0 or NULL by Postgres's rules.
std::optional<int64_t> InGroup(const std::optional<int>& x, const std::vector<KeyRow>& group) {
    if (group.empty()) return 0;
    if (!x) return std::nullopt;
    bool any_null = false;
    for (const KeyRow& r : group) {
        if (!r.y) any_null = true;
        else if (*r.y == *x) return 1;
    }
    return any_null ? std::nullopt : std::optional<int64_t>(0);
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

        // Small tables shaped like TPC-H's, for the correlated queries.
        Load("q_orders", ints({"o_orderkey", "o_flag"}), "1|1\n2|1\n3|0\n4|1\n5|1\n");
        Load("q_line", ints({"l_orderkey", "l_partkey", "l_suppkey", "l_quantity", "l_commit", "l_receipt"}),
             "1|1|1|10|5|6\n1|2|2|20|5|4\n2|1|1|5|5|5\n2|1|3|30|5|9\n3|2|2|1|5|7\n4|3|1|8|5|4\n\\N|1|2|3|5|6\n1|1|3|4|5|8\n");
        Load("q_part", Schema({Column("p_partkey", TypeId::INTEGER), Column("p_brand", ColumnType::Varchar(10))}), "1|B1\n2|B1\n3|B2\n4|B1\n");
        Load("q_ps", ints({"ps_partkey", "ps_suppkey", "ps_availqty", "ps_supplycost"}), "1|1|10|5\n1|3|100|7\n2|2|5|3\n2|1|50|4\n3|1|20|2\n4|2|1|9\n1|2|1|5\n");
        Load("q_supp", ints({"s_suppkey", "s_nationkey"}), "1|1\n2|2\n3|1\n");
        Load("q_nation", ints({"n_nationkey", "n_regionkey"}), "1|1\n2|2\n");
        Load("q_region", Schema({Column("r_regionkey", TypeId::INTEGER), Column("r_name", ColumnType::Varchar(4))}), "1|EU\n2|US\n");

        // Numbers around 2^53, where BIGINT and NUMERIC tell apart what a double can't; zeros of both signs.
        const Schema wide({Column("id", TypeId::INTEGER), Column("bi", TypeId::BIGINT, true), Column("n1", ColumnType::Numeric(18, 1), true), Column("n3", ColumnType::Numeric(20, 3), true),
                           Column("ns", ColumnType::Numeric(4, 1), true), Column("f", ColumnType::Double(), true), Column("v", TypeId::INTEGER), Column("g", TypeId::INTEGER, true)});
        Load("wa", wide,
             "1|9007199254740993|9007199254740992.0|1.500|1.0|9007199254740992|5|\\N\n2|9007199254740993|\\N|9007199254740993.000|2.0|\\N|3|3\n"
             "3|9007199254740994|9007199254740992.0|1.001|3.0|-0.0|-4|2\n4|1|2.0|2.000|0.0|\\N|-5|1\n"
             "5|0|9007199254740992.0|9007199254740993.000|1.0|9007199254740994|8|3\n6|9007199254740992|1.0|0.000|\\N|\\N|8|\\N\n"
             "7|0|3.0|9007199254740993.000|2.0|1|10|3\n8|9007199254740994|2.0|1.001|1.5|1|-2|1\n9|\\N|1.5|1.500|0.0|\\N|-3|\\N\n10|\\N|3.0|0.000|1.5|0|10|1\n"
             "11|9007199254740993|1.5|1.500|3.0|2|11|2\n12|3|9007199254740993.0|9007199254740993.000|3.0|1|4|3\n13|2|3.0|2.000|3.0|3|4|3\n"
             "14|9007199254740992|1.0|0.000|3.0|9007199254740994|-3|2\n15|0|1.0|1.500|1.0|9007199254740992|9|2\n16|1|9007199254740993.0|1.001|3.0|0|11|1\n");
        Load("wb", wide,
             "1|0|9007199254740992.0|1.000|2.0|9007199254740994|6|2\n2|1|1.5|9007199254740992.000|0.0|2|10|3\n"
             "3|0|9007199254740992.0|9007199254740992.000|1.5|3|6|3\n4|9007199254740993|0.0|9007199254740992.000|1.5|\\N|10|1\n"
             "5|9007199254740992|2.0|1.000|\\N|1|7|\\N\n6|\\N|0.0|1.000|1.0|0|7|1\n7|0|\\N|9007199254740993.000|3.0|1.5|12|\\N\n8|3|1.0|1.500|2.0|2|-4|1\n"
             "9|3|3.0|9007199254740992.000|1.5|1|10|\\N\n10|3|9007199254740992.0|1.500|2.0|-0.0|7|2\n11|9007199254740992|3.0|1.500|0.0|1.5|8|3\n"
             "12|9007199254740992|9007199254740992.0|0.000|1.5|3|-1|3\n13|3|9007199254740992.0|1.001|3.0|0|6|1\n14|\\N|3.0|1.001|2.0|3|0|3\n"
             "15|9007199254740992|9007199254740992.0|9007199254740993.000|0.0|9007199254740994|9|1\n16|\\N|1.0|1.500|3.0|1|-1|3\n"
             "17|9007199254740993|9007199254740993.0|1.500|\\N|1.5|6|3\n18|9007199254740994|\\N|1.001|0.0|\\N|3|3\n19|\\N|1.0|2.000|1.0|3|11|3\n"
             "20|9007199254740993|1.5|2.000|3.0|-0.0|7|1\n21|1|1.0|9007199254740993.000|\\N|1.5|9|3\n22|1|1.5|1.001|3.0|1|-2|3\n"
             "23|9007199254740994|9007199254740992.0|9007199254740992.000|1.0|1|5|2\n24|3|0.0|9007199254740992.000|1.5|1|-4|3\n"
             "25|0|9007199254740992.0|1.000|1.0|1|2|3\n26|3|\\N|0.000|0.0|9007199254740992|-5|2\n");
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

    // bl, sk and sd, loaded the first time a test asks, so only those tests pay for bl.
    static void LoadBig() {
        if (db_->GetCatalog()->GetTable("sd") != nullptr) return;
        const auto cell = [](const std::optional<int>& v) { return v ? std::to_string(*v) : std::string("\\N"); };
        std::ostringstream bl;
        int id = 0;
        for (const LineRow& r : LineRows()) bl << id++ << "|" << r.o << "|" << r.s << "|" << (r.late ? 1 : 0) << "|" << cell(r.k) << "|" << cell(r.x) << "\n";
        Load("bl", Schema({Column("id", TypeId::INTEGER), Column("o", TypeId::INTEGER), Column("s", TypeId::INTEGER), Column("late", TypeId::INTEGER), Column("k", TypeId::INTEGER, true),
                           Column("x", TypeId::INTEGER, true)}),
             bl.str());
        const auto keyed = [&](const std::vector<KeyRow>& rows) {
            std::ostringstream text;
            for (const KeyRow& r : rows) text << cell(r.k) << "|" << cell(r.y) << "\n";
            return text.str();
        };
        const Schema ky({Column("k", TypeId::INTEGER, true), Column("y", TypeId::INTEGER, true)});
        Load("sk", ky, keyed(SkRows()));
        Load("sd", ky, keyed(SdRows()));
    }

    // The query's rows, sorted.
    static std::vector<std::string> Rows(const std::string& sql, const QueryOptions& options = {}) { return RowsOf(db_->ExecuteSQL(sql, options)); }

    // The rows at 1 and 18 threads, spilled, and spilled with each build side forced and
    // loads capped at `cap` build rows; every run must agree. Returns them.
    static std::vector<std::string> EveryWay(const std::string& sql, size_t cap = 2) {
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
            const LoadCapScope capped(cap);
            EXPECT_EQ(Rows(sql, spilled), rows) << "building side " << side << ", loads capped: " << sql;
        }
        return rows;
    }

    // EveryWay's checks, and the rows in the order the query gives them.
    static std::vector<std::string> InOrder(const std::string& sql) {
        (void)EveryWay(sql);
        const QueryResult r = db_->ExecuteSQL(sql);
        std::vector<std::string> rows;
        for (const Tuple& t : r.tuples) rows.push_back(t.IsNull(0) ? "NULL" : t.GetValue(r.schema, 0).ToString());
        return rows;
    }

    // The rows at 18 threads with only the workers' floors and nothing kept on them:
    // every breaker must spill, and the answer must not move.
    static std::vector<std::string> Squeezed(const std::string& sql) {
        parallel::SetKeptFloorBytesForTest(0);
        QueryOptions squeezed;
        squeezed.threads = 18;
        squeezed.memory_limit = 18 * parallel::kWorkerMinimumBytes;
        std::vector<std::string> rows;
        try {
            rows = Rows(sql, squeezed);
        } catch (...) {
            parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes);
            throw;
        }
        parallel::SetKeptFloorBytesForTest(parallel::kKeptFloorBytes);
        EXPECT_GT(db_->LastParallelStats().spill_bytes_written, 0u) << "squeezed but nothing spilled: " << sql;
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

    // A correlated VALUES list has no FROM for the domain to join: it keeps waiting.
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (VALUES (t.k))"), "0A000 a subquery in an expression isn't supported yet");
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

// Subqueries correlated by equalities: the keys become a hash join's, the other
// correlated terms its residual, and an aggregate a table grouped by the keys.
namespace {

const std::string k21000 = "21000 more than one row returned by a subquery used as an expression";

}  // namespace

TEST_F(SubqueryPlanTest, CorrelatedExistsIsASemiJoin) {
    const std::string q4 = "SELECT o_orderkey FROM q_orders WHERE o_flag = 1 AND EXISTS (SELECT * FROM q_line WHERE l_orderkey = o_orderkey AND l_commit < l_receipt)";
    const Planned planned = PlanFor(q4);
    EXPECT_NE(planned.dump.find("HashJoin SEMI"), std::string::npos) << planned.dump;
    ASSERT_EQ(planned.info.tables.size(), 2u);
    EXPECT_EQ(planned.info.tables[1], "subquery");
    EXPECT_EQ(planned.info.source, JoinOrderSource::CLASSICAL);
    ASSERT_EQ(planned.rules.special.size(), 1u);
    EXPECT_EQ(planned.rules.special[0].slot, 1);
    EXPECT_EQ(planned.rules.special[0].needs, std::vector<int>{0});
    EXPECT_EQ(EveryWay(q4), Sorted({"1", "2"}));

    // NULL keys never match: NOT EXISTS keeps them (probes 3.1, 3.2, 3.19).
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT * FROM u WHERE u.k = t.k)"), Sorted({"1", "2", "3", "4", "5", "7", "8", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.k = t.k)"), Sorted({"6", "9"}));
    EXPECT_EQ(EveryWay("SELECT k, s FROM v WHERE NOT EXISTS (SELECT 1 FROM w WHERE w.k = v.k)"), Sorted({"3|c", "NULL|d", "NULL|NULL", "NULL|NULL"}));

    // As a value it is a mark on the keys (probes 3.9, 3.11, 3.12), and in an inner ON a term (3.17).
    EXPECT_NE(PlanFor("SELECT id, EXISTS (SELECT 1 FROM w WHERE w.k = t.k) AS e FROM t").dump.find("HashJoin MARK"), std::string::npos);
    EXPECT_EQ(EveryWay("SELECT id, EXISTS (SELECT 1 FROM w WHERE w.k = t.k) AS e FROM t"),
              Sorted({"1|1", "2|1", "3|1", "4|1", "5|0", "6|0", "7|0", "8|1", "9|0", "10|1", "11|1", "12|1"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE t.k IS NULL OR EXISTS (SELECT 1 FROM w WHERE w.k = t.k)"), Sorted({"1", "2", "3", "4", "6", "8", "9", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT id, CASE WHEN EXISTS (SELECT 1 FROM w WHERE w.k = t.k AND w.s = 'x') THEN 'y' ELSE 'n' END AS e FROM t WHERE id < 5"), Sorted({"1|n", "2|n", "3|y", "4|y"}));
    EXPECT_EQ(EveryWay("SELECT t.id, u.id FROM t JOIN u ON u.k = t.k AND EXISTS (SELECT 1 FROM w WHERE w.k = u.k AND w.s = 'x')"), Sorted({"3|2", "3|3", "4|2", "4|3", "11|2", "11|3"}));

    // An outer column only in the select list is dropped with it (probe 3.18).
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE EXISTS (SELECT t.k FROM e)"), Sorted({"0"}));
    // A positive LIMIT goes with it too.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.k = t.k LIMIT 1)"), Sorted({"6", "9"}));
}

TEST_F(SubqueryPlanTest, Q21SemiAndAntiWithResidual) {
    const std::string q21 =
        "SELECT l1.l_orderkey, l1.l_suppkey FROM q_line l1 WHERE l1.l_receipt > l1.l_commit "
        "AND EXISTS (SELECT * FROM q_line l2 WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey) "
        "AND NOT EXISTS (SELECT * FROM q_line l3 WHERE l3.l_orderkey = l1.l_orderkey AND l3.l_suppkey <> l1.l_suppkey AND l3.l_receipt > l3.l_commit)";
    const Planned planned = PlanFor(q21);
    EXPECT_NE(planned.dump.find("HashJoin SEMI"), std::string::npos) << planned.dump;
    EXPECT_NE(planned.dump.find("HashJoin ANTI"), std::string::npos) << planned.dump;
    EXPECT_EQ(Count(planned.dump, "<>"), 2u) << planned.dump;
    EXPECT_EQ(planned.info.tables, (std::vector<std::string>{"q_line", "subquery", "subquery"}));
    EXPECT_EQ(EveryWay(q21), Sorted({"2|3"}));

    // Probe 3.10 over the fixtures.
    EXPECT_EQ(EveryWay("SELECT u1.id FROM u u1 WHERE EXISTS (SELECT 1 FROM u u2 WHERE u2.k = u1.k AND u2.id <> u1.id) "
                       "AND NOT EXISTS (SELECT 1 FROM u u3 WHERE u3.k = u1.k AND u3.id <> u1.id AND u3.qty > u1.qty)"),
              Sorted({"1", "3", "8"}));
}

TEST_F(SubqueryPlanTest, Q17DerivedTableBecomesInner) {
    const std::string q17 = "SELECT sum(l_quantity) FROM q_line, q_part WHERE p_partkey = l_partkey AND p_brand = 'B1' AND l_quantity < (SELECT 0.5 * avg(l_quantity) FROM q_line WHERE l_partkey = p_partkey)";
    const Planned planned = PlanFor(q17);
    // A strict term over the value makes the derived table's join inner.
    EXPECT_EQ(planned.dump.find("SINGLE"), std::string::npos) << planned.dump;
    EXPECT_EQ(Count(planned.dump, "Aggregate"), 2u) << planned.dump;
    EXPECT_EQ(EveryWay(q17), Sorted({"13.0"}));
    EXPECT_EQ(Squeezed(q17), Sorted({"13.0"}));
    EXPECT_EQ(EveryWay("SELECT l_orderkey, l_partkey, l_quantity FROM q_line, q_part WHERE p_partkey = l_partkey AND p_brand = 'B1' AND l_quantity < (SELECT 0.5 * avg(l_quantity) FROM q_line WHERE l_partkey = p_partkey)"),
              Sorted({"NULL|1|3", "1|1|4", "2|1|5", "3|2|1"}));

    // Probe 1.23 over the fixtures.
    EXPECT_EQ(EveryWay("SELECT t.id, t.m FROM t WHERE t.m < (SELECT 0.5 * avg(u.price) FROM u WHERE u.k = t.k)"), Sorted({"1|1.5", "2|2.25", "5|-1.25", "7|0.0", "10|1.5", "12|-0.5"}));
}

TEST_F(SubqueryPlanTest, Q20TwoKeysInsideNestedIn) {
    const std::string q20 =
        "SELECT s_suppkey FROM q_supp WHERE s_suppkey IN (SELECT ps_suppkey FROM q_ps WHERE ps_partkey IN (SELECT p_partkey FROM q_part WHERE p_brand = 'B1') "
        "AND ps_availqty > (SELECT 0.5 * sum(l_quantity) FROM q_line WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey))";
    const Planned planned = PlanFor(q20);
    EXPECT_EQ(planned.dump.find("SINGLE"), std::string::npos) << planned.dump;
    EXPECT_NE(planned.dump.find("HashJoin SEMI"), std::string::npos) << planned.dump;
    EXPECT_EQ(EveryWay(q20), Sorted({"1", "3"}));
    EXPECT_EQ(Squeezed(q20), Sorted({"1", "3"}));
}

TEST_F(SubqueryPlanTest, Q2FourTableJoinInside) {
    const std::string q2 =
        "SELECT p_partkey, s_suppkey FROM q_part, q_supp, q_ps, q_nation, q_region WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey "
        "AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EU' AND ps_supplycost = (SELECT min(ps_supplycost) FROM q_ps, q_supp, q_nation, q_region "
        "WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND s_nationkey = n_nationkey AND n_regionkey = r_regionkey AND r_name = 'EU')";
    const Planned planned = PlanFor(q2);
    EXPECT_EQ(planned.dump.find("SINGLE"), std::string::npos) << planned.dump;
    EXPECT_EQ(Count(planned.dump, "Aggregate"), 1u) << planned.dump;
    EXPECT_EQ(planned.info.tables.size(), 5u);
    EXPECT_EQ(EveryWay(q2), Sorted({"1|1", "2|1", "3|1"}));
}

TEST_F(SubqueryPlanTest, CountBug) {
    // count(*) over no matching rows is 0, NULL keys included; avg is NULL (probes 1.28, 1.29).
    const std::string counts = "SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k) AS c FROM t";
    const std::vector<std::string> expected = Sorted({"1|2", "2|2", "3|2", "4|2", "5|2", "6|0", "7|2", "8|1", "9|0", "10|1", "11|2", "12|1"});
    EXPECT_EQ(EveryWay(counts), expected);
    EXPECT_EQ(Squeezed(counts), expected);
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT avg(qty) FROM u WHERE u.k = t.k) AS a FROM t WHERE t.id IN (1, 6, 9)"), Sorted({"1|4.5", "6|NULL", "9|NULL"}));
    // In WHERE it is not strict, so the join stays outer (1.30); count(*) + 1 is 1 (1.31).
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE (SELECT count(*) FROM u WHERE u.k = t.k) = 0"), Sorted({"6", "9"}));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) + 1 FROM u WHERE u.k = t.k) FROM t WHERE t.id IN (5, 6, 8)"), Sorted({"5|3", "6|1", "8|2"}));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(u.qty) * 10 FROM u WHERE u.k = t.k) FROM t WHERE t.id IN (5, 6)"), Sorted({"5|20", "6|0"}));
    // With GROUP BY inside, no group is no row: NULL (1.32).
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k GROUP BY u.k) FROM t WHERE t.id IN (1, 6, 8)"), Sorted({"1|2", "6|NULL", "8|1"}));
    // HAVING reads the counts the same way: 0 for unmatched keys, NULL for matched ones.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k HAVING count(*) = 0) FROM t WHERE t.id IN (1, 6, 9)"), Sorted({"1|NULL", "6|0", "9|0"}));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE (SELECT count(*) FROM u WHERE u.k = t.k HAVING count(*) > 1) = 2"), Sorted({"1", "2", "3", "4", "5", "7", "11"}));
    // A distinct count, and HAVING with no aggregate at all: one group per outer row either way.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(DISTINCT u.qty) FROM u WHERE u.k = t.k) FROM t WHERE t.id IN (1, 6)"), Sorted({"1|2", "6|0"}));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT 1 FROM u WHERE u.k = t.k HAVING true) FROM t WHERE t.id IN (1, 6)"), Sorted({"1|1", "6|1"}));
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT 1 FROM u WHERE u.k = t.k HAVING 1 = 0) FROM t WHERE t.id IN (1, 6)"), Sorted({"1|NULL", "6|NULL"}));
    // A column outside the aggregates is ungrouped, as Postgres says.
    EXPECT_EQ(ErrorOf("SELECT (SELECT u.qty + count(*) FROM u WHERE u.k = t.k) FROM t"), "42803 column \"u.qty\" must appear in the GROUP BY clause or be used in an aggregate function");
    // Inside an aggregate's argument, row by row (1.40).
    EXPECT_EQ(EveryWay("SELECT sum((SELECT max(qty) FROM u WHERE u.k = t.k)) FROM t"), Sorted({"76.0"}));
}

TEST_F(SubqueryPlanTest, DecorrelatedScalarOverNonUniqueKeyRaises21000) {
    EXPECT_NE(PlanFor("SELECT t.id, (SELECT u.id FROM u WHERE u.k = t.k) FROM t").dump.find("HashJoin SINGLE"), std::string::npos);
    EXPECT_EQ(ErrorOf("SELECT t.id, (SELECT u.id FROM u WHERE u.k = t.k) FROM t"), k21000);
    for (const int threads : {1, 18}) {
        QueryOptions options;
        options.threads = static_cast<unsigned>(threads);
        options.spill_everything = threads == 18;
        try {
            (void)db_->ExecuteSQL("SELECT t.id, (SELECT u.id FROM u WHERE u.k = t.k) FROM t", options);
            ADD_FAILURE() << "no 21000 at " << threads << " threads";
        } catch (const DatabaseException& e) {
            EXPECT_EQ(e.State(), sqlstate::kCardinalityViolation);
        }
    }
    // Only keys with one match reach it, or rows an earlier term drops first (1.25, 1.27).
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT u.id FROM u WHERE u.k = t.k) FROM t WHERE t.k IN (4, 5)"), Sorted({"8|10", "10|5", "12|10"}));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE t.k >= 4 AND (SELECT u.id FROM u WHERE u.k = t.k) > 0"), Sorted({"8", "10", "12"}));
    // A residual picks the one row; NULL keys get NULL.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT u.name FROM u WHERE u.k = t.k AND u.qty > 4) FROM t WHERE t.id IN (1, 3, 6)"), Sorted({"1|apple", "3|cherry", "6|NULL"}));
    EXPECT_EQ(Squeezed("SELECT t.id, (SELECT u.name FROM u WHERE u.k = t.k AND u.qty > 4) FROM t WHERE t.id IN (1, 3, 6)"), Sorted({"1|apple", "3|cherry", "6|NULL"}));
    // With GROUP BY inside, two groups for a key raise too.
    EXPECT_EQ(ErrorOf("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k GROUP BY u.qty) FROM t"), k21000);
}

// A key between two types can meet several inner values with one outer value: BIGINT 2^53
// and 2^53 + 1 are one double. What groups its rows by the key must see them together.
TEST_F(SubqueryPlanTest, KeysBetweenTwoTypes) {
    const auto where = [&](const std::string& term) {
        std::string out;
        for (const std::string& row : InOrder("SELECT o.id FROM wa o WHERE " + term + (term.find(" ORDER BY ") == std::string::npos ? " ORDER BY o.id" : ""))) out += (out.empty() ? "" : " ") + row;
        return out;
    };
    const auto each = [&](const std::string& value) {
        std::string out;
        for (const std::string& row : InOrder("SELECT " + value + " AS x FROM wa o ORDER BY o.id")) out += (out.empty() ? "" : " ") + row;
        return out;
    };
    // A join that turned inner gave the outer row once for each inner group it met.
    EXPECT_EQ(where("o.id < (SELECT sum(x.v) FROM wb x WHERE x.bi = o.f)"), "1 3 5 7 8 10 12 15 16");
    EXPECT_EQ(where("o.id < (SELECT sum(x.v) FROM wb x WHERE x.n3 = o.f)"), "1 7 8 11 12 15");
    EXPECT_EQ(where("o.v >= (SELECT avg(x.v) FROM wb x WHERE x.bi = o.f)"), "5 7 10 13 15 16");
    EXPECT_EQ(EveryWay("SELECT count(*) FROM wa o WHERE o.id < (SELECT sum(x.v) FROM wb x WHERE x.n1 = o.f)"), Sorted({"8"}));
    EXPECT_EQ(EveryWay("SELECT sum(o.v) FROM wa o WHERE o.id < (SELECT sum(x.v) FROM wb x WHERE x.bi = o.f)"), Sorted({"51.0"}));
    // Groups were cut in pieces, each with a count of its own.
    EXPECT_EQ(where("2 IN (SELECT count(*) FROM wb x WHERE x.bi = o.f GROUP BY x.g)"), "3 10 13 16");
    EXPECT_EQ(where("2 NOT IN (SELECT count(*) FROM wb x WHERE x.bi = o.f GROUP BY x.g)"), "1 2 4 5 6 7 8 9 11 12 14 15");
    EXPECT_EQ(where("EXISTS (SELECT x.g FROM wb x WHERE x.bi = o.f GROUP BY x.g HAVING count(*) > 1)"), "1 3 7 8 10 12 13 15 16");
    EXPECT_EQ(where("3 IN (SELECT count(*) FROM wb x WHERE x.bi = o.f)"), "7 8 12");
    // These raised 21000. A count no row matched reads 0, for NULL keys too.
    EXPECT_EQ(each("(SELECT count(*) FROM wb x WHERE x.bi = o.f)"), "7 0 4 0 2 0 3 3 0 4 0 3 6 2 7 4");
    EXPECT_EQ(each("(SELECT sum(x.v) FROM wb x WHERE o.f = x.bi HAVING count(*) > 2)"), "46.0 NULL 26.0 NULL NULL NULL 17.0 17.0 NULL 26.0 NULL 17.0 10.0 NULL 46.0 26.0");
    EXPECT_EQ(each("(SELECT DISTINCT 1 FROM wb x WHERE x.bi = o.f)"), "1 NULL 1 NULL 1 NULL 1 1 NULL 1 NULL 1 1 1 1 1");
    EXPECT_EQ(each("o.id < ANY (SELECT x.v FROM wb x WHERE x.bi = o.f)"), "1 0 1 0 0 0 1 1 0 1 0 0 0 0 0 0");
    EXPECT_EQ(each("o.id > ALL (SELECT x.v FROM wb x WHERE x.bi = o.f)"), "0 1 0 1 0 1 0 0 1 0 1 1 1 1 1 1");
    EXPECT_EQ(where("(SELECT count(*) FROM wb x WHERE x.bi = o.f) = 0"), "2 4 6 9 11");
    EXPECT_EQ(where("(SELECT count(*) FROM wb x WHERE x.bi = o.f) > 0"), "1 3 5 7 8 10 12 13 14 15 16");
    EXPECT_EQ(where("o.bi = (SELECT max(x.bi) FROM wb x WHERE x.bi = o.f)"), "1");
    // Beside an exact key, in an ON, a HAVING, an ORDER BY, above a LEFT join and inside another subquery.
    EXPECT_EQ(each("(SELECT count(*) FROM wb x WHERE x.bi = o.f AND x.g = o.g)"), "0 0 1 0 1 0 3 0 0 0 0 3 1 1 0 0");
    EXPECT_EQ(EveryWay("SELECT o.id FROM wa o JOIN wa q ON o.id = q.id AND o.id < (SELECT sum(x.v) FROM wb x WHERE x.bi = o.f)"), Sorted({"1", "3", "5", "7", "8", "10", "12", "15", "16"}));
    EXPECT_EQ(EveryWay("SELECT o.f IS NULL, count(*) FROM wa o GROUP BY o.f HAVING count(*) < (SELECT count(*) FROM wb x WHERE x.bi = o.f)"), Sorted({"0|3", "0|1", "0|2"}));
    EXPECT_EQ(where("true ORDER BY (SELECT count(*) FROM wb x WHERE x.bi = o.f) DESC, o.f, o.id"), "1 15 13 3 10 16 7 8 12 5 14 11 2 4 6 9");
    EXPECT_EQ(EveryWay("SELECT o.id FROM wa o LEFT JOIN wa q ON q.id = o.v WHERE q.id < (SELECT sum(x.v) FROM wb x WHERE x.bi = q.f) OR q.id IS NULL"), Sorted({"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "14"}));
    EXPECT_EQ(where("EXISTS (SELECT 1 FROM wa y WHERE y.g = o.g AND y.id < (SELECT sum(x.v) FROM wb x WHERE x.bi = y.f))"), "2 3 4 5 7 8 10 11 12 13 14 15 16");
    // Worked out in a query of its own, joined by USING, and read from a WITH query.
    EXPECT_EQ(EveryWay("SELECT o.id, (SELECT count(*) FROM (SELECT bi + 0 AS bi FROM wb) x WHERE x.bi = o.f) FROM (SELECT id, f + 0 AS f FROM wa) o WHERE o.id < 5"), Sorted({"1|7", "2|0", "3|4", "4|0"}));
    EXPECT_EQ(EveryWay("SELECT o.id, (SELECT count(*) FROM (SELECT bi * 1.0 AS k FROM wb) x WHERE x.k = o.f) FROM wa o WHERE o.id < 5"), Sorted({"1|7", "2|0", "3|4", "4|0"}));
    EXPECT_EQ(EveryWay("SELECT o.id, (SELECT count(*) FROM wb y JOIN wb x USING (bi) WHERE bi = o.f) FROM wa o WHERE o.id IN (1, 3, 4, 5)"), Sorted({"1|25", "3|16", "4|0", "5|4"}));
    EXPECT_EQ(EveryWay("WITH m AS MATERIALIZED (SELECT id, f * 1 AS f FROM wa) SELECT o.id, (SELECT count(*) FROM wb x WHERE x.n3 = o.f) FROM m o WHERE o.id < 5"), Sorted({"1|9", "2|0", "3|2", "4|0"}));
}

// Only a key a double can blur, under what groups by it, takes the domain join. Every
// other one stays a join on the key.
TEST_F(SubqueryPlanTest, WhichKeysNeedTheDomain) {
    const auto domain = [&](const std::string& sql) { return PlanFor(sql).dump.find("*domain*") != std::string::npos; };
    struct Pair {
        std::string outer, inner, key;
        bool domain;
    };
    const std::string a = "wa", b = "wb";
    const std::string sums = "(SELECT id, sum(n3) AS n, sum(f) AS r, avg(ns) AS e, max(bi) AS m FROM wa GROUP BY id)";
    const std::string made = "(SELECT id, v, bi + 0 AS bi, n3 * 1 AS n3, ns + 1 AS ns, -f AS f, n1 / 2 AS half FROM wb)";
    const std::vector<Pair> pairs = {
        // Exact both sides, whatever the types: INTEGER, BIGINT and every NUMERIC meet without losing a digit.
        {a, b, "x.bi = o.id", false}, {a, b, "x.id = o.bi", false}, {a, b, "x.bi = o.bi", false}, {a, b, "x.n1 = o.bi", false}, {a, b, "x.bi = o.n3", false}, {a, b, "x.n3 = o.n1", false},
        // A double outside: only what has more than 15 digits can blur.
        {a, b, "x.bi = o.f", true}, {a, b, "x.n1 = o.f", true}, {a, b, "x.n3 = o.f", true}, {a, b, "x.id = o.f", false}, {a, b, "x.ns = o.f", false}, {a, b, "x.f = o.f", false},
        // A double inside is grouped as it is compared.
        {a, b, "x.f = o.bi", false}, {a, b, "x.f = o.n3", false},
        // Worked out inside a query, or only read through one, a DECIMAL may be a double or exact:
        // the planner can't tell, so it counts as either. A whole number still says what it is.
        {sums, b, "x.n3 = o.n", true}, {sums, b, "x.bi = o.n", true}, {sums, b, "x.bi = o.m", false}, {sums, b, "x.bi = o.r", true}, {sums, b, "x.n1 = o.e", true}, {sums, b, "x.ns = o.e", false},
        {a, made, "x.bi = o.f", true}, {a, made, "x.n3 = o.f", true}, {a, made, "x.ns = o.f", true}, {a, made, "x.f = o.bi", false}, {a, made, "x.half = o.n1", false}, {a, made, "x.n3 = o.n1", false},
        {a, "(SELECT * FROM wb)", "x.n3 = o.n3", false}, {a, "(SELECT * FROM wb)", "x.n3 = o.f", true}, {"(SELECT * FROM wa)", b, "x.n3 = o.n3", true},
        {"(SELECT id, bi AS k FROM wa UNION ALL SELECT id, f FROM wa)", b, "x.bi = o.k", true}, {"(SELECT id, bi AS k FROM wa UNION ALL SELECT id, n3 FROM wa)", b, "x.bi = o.k", true},
        {"(SELECT id, CASE WHEN g = 1 THEN bi ELSE f END AS k FROM wa)", b, "x.n3 = o.k", true}, {"(SELECT id, CASE WHEN g = 1 THEN bi ELSE 1.5 END AS k FROM wa)", b, "x.n3 = o.k", true},
        {"(SELECT id, lag(f) OVER (ORDER BY id) AS k FROM wa)", b, "x.bi = o.k", true}, {"(SELECT id, sum(n1) OVER (ORDER BY id) AS k FROM wa)", b, "x.bi = o.k", true},
        {"(VALUES (1, 1.5), (2, 9007199254740992.0)) o(id, k), (SELECT 1 AS one)", b, "x.bi = o.k", true},
        {"(SELECT id, bi + 0.00000000000000000001 * 0.00000000000000000001 AS k FROM wa)", b, "x.bi = o.k", true}, {"(SELECT id, percent_rank() OVER (ORDER BY id) AS k FROM wa)", b, "x.bi = o.k", true},
        {"(SELECT id, k FROM (SELECT id, bi AS k FROM wa) q FULL JOIN (SELECT f AS k FROM wa) r USING (k))", b, "x.bi = o.k", true},
        {"(SELECT id, k FROM (SELECT id, bi AS k FROM wa) q FULL JOIN (SELECT n3 AS k FROM wa) r USING (k))", b, "x.bi = o.k", true},
    };
    for (const Pair& pair : pairs) {
        const std::string outer = pair.outer + (pair.outer.find(" o(") == std::string::npos ? " o" : " z");
        EXPECT_EQ(domain("SELECT o.id, (SELECT sum(x.id) FROM " + pair.inner + " x WHERE " + pair.key + ") FROM " + outer), pair.domain) << pair.key << " over " << outer << " and " << pair.inner;
    }
    // Two WITH queries' columns, read from their buffers.
    const std::string with = "WITH m AS MATERIALIZED (SELECT id, f * 1 AS f, n3 * 1 AS n FROM wa) SELECT (SELECT sum(x.id) FROM wb x WHERE x.bi = ";
    EXPECT_TRUE(domain(with + "o.f) FROM m o"));
    EXPECT_TRUE(domain(with + "o.n) FROM m o"));

    // So does an outer value handed on by a domain join of its own.
    const auto domains = [&](const std::string& column) { return Count(PlanFor("SELECT (SELECT sum(x.id) FROM wb x WHERE x.bi = o.k) FROM (SELECT id, (SELECT wa." + column + ") AS k FROM wa) o").dump, "Materialize *domain*"); };
    EXPECT_EQ(domains("f"), 2u);
    EXPECT_EQ(domains("n3"), 2u);

    // What groups or picks its rows by the key, over one that blurs.
    for (const std::string value : {"(SELECT count(*) FROM wb x WHERE KEY)", "2 IN (SELECT count(*) FROM wb x WHERE KEY GROUP BY x.g)", "EXISTS (SELECT 1 FROM wb x WHERE KEY GROUP BY x.g HAVING count(*) > 1)",
                                    "(SELECT max(x.v) FROM wb x WHERE KEY GROUP BY x.g)", "(SELECT DISTINCT 1 FROM wb x WHERE KEY)", "o.v < ANY (SELECT x.v FROM wb x WHERE KEY)", "o.v <> ANY (SELECT x.v FROM wb x WHERE KEY)",
                                    "o.v >= ALL (SELECT x.v FROM wb x WHERE KEY)", "o.v = ALL (SELECT x.v FROM wb x WHERE KEY)", "(SELECT count(*) FROM wb x WHERE KEY AND x.g = o.g)"}) {
        const auto with_key = [&](const std::string& key) { return "SELECT " + std::string(value).replace(value.find("KEY"), 3, key) + " FROM wa o"; };
        EXPECT_TRUE(domain(with_key("x.bi = o.f"))) << value;
        EXPECT_FALSE(domain(with_key("x.bi = o.id"))) << value;
        EXPECT_FALSE(domain(with_key("x.ns = o.f"))) << value;
    }
    // What only asks whether a row matches, or wants the one row, joins on the key as before.
    for (const std::string value : {"o.v IN (SELECT x.v FROM wb x WHERE x.bi = o.f)", "o.v NOT IN (SELECT x.v FROM wb x WHERE x.bi = o.f)", "o.v = ANY (SELECT x.v FROM wb x WHERE x.bi = o.f)", "o.v <> ALL (SELECT x.v FROM wb x WHERE x.bi = o.f)",
                                    "o.v IN (SELECT DISTINCT x.v FROM wb x WHERE x.bi = o.f)", "EXISTS (SELECT 1 FROM wb x WHERE x.bi = o.f)", "NOT EXISTS (SELECT x.g FROM wb x WHERE x.bi = o.f GROUP BY x.g)", "(SELECT x.v FROM wb x WHERE x.bi = o.f)"}) {
        EXPECT_FALSE(domain("SELECT " + value + " FROM wa o")) << value;
        if (value[0] != '(') EXPECT_FALSE(domain("SELECT o.id FROM wa o WHERE " + value)) << value;
    }
    EXPECT_EQ(ErrorOf("SELECT (SELECT x.v FROM wb x WHERE x.bi = o.f) FROM wa o"), k21000);
}

TEST_F(SubqueryPlanTest, CorrelatedNotInWithNulls) {
    // Probes 2.12 and 2.21.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE name IN (SELECT u.name FROM u WHERE u.k = t.k)"), Sorted({"1", "2", "3", "7", "8"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE name NOT IN (SELECT u.name FROM u WHERE u.k = t.k)"), Sorted({"5", "6", "9", "10", "11", "12"}));
    // A group holding a NULL keeps nothing it doesn't match; an empty group keeps every row, NULL x included.
    EXPECT_EQ(EveryWay("SELECT v.k, v.s FROM v WHERE v.s NOT IN (SELECT w.s FROM w WHERE w.k = v.k)"), Sorted({"3|c", "NULL|NULL", "NULL|NULL", "NULL|d"}));
    EXPECT_EQ(EveryWay("SELECT v.k, v.s FROM v WHERE v.k NOT IN (SELECT w.k FROM w WHERE w.s = v.s)"), Sorted({"3|c", "NULL|NULL", "NULL|NULL", "4|NULL", "NULL|d"}));
    EXPECT_EQ(EveryWay("SELECT v.k, v.s FROM v WHERE v.s <> ALL (SELECT w.s FROM w WHERE w.k = v.k)"), Sorted({"3|c", "NULL|NULL", "NULL|NULL", "NULL|d"}));
    // As values: TRUE, FALSE or NULL by the same rules.
    EXPECT_EQ(EveryWay("SELECT v.k, v.s, v.s IN (SELECT w.s FROM w WHERE w.k = v.k) FROM v"),
              Sorted({"1|a|1", "1|a|1", "2|b|1", "2|b|1", "2|b|1", "3|c|0", "NULL|NULL|0", "NULL|NULL|0", "4|NULL|NULL", "NULL|d|0"}));
    EXPECT_EQ(EveryWay("SELECT v.k, v.s, v.s NOT IN (SELECT w.s FROM w WHERE w.k = v.k) FROM v"),
              Sorted({"1|a|0", "1|a|0", "2|b|0", "2|b|0", "2|b|0", "3|c|1", "NULL|NULL|1", "NULL|NULL|1", "4|NULL|NULL", "NULL|d|1"}));
    EXPECT_EQ(EveryWay("SELECT t.id, t.name IN (SELECT u.name FROM u WHERE u.k = t.k) FROM t WHERE t.id IN (3, 4, 5)"), Sorted({"3|1", "4|NULL", "5|0"}));
}

TEST_F(SubqueryPlanTest, CorrelatedAnyAll) {
    // Probes 4.14, 4.15 and 4.20: the counts of a key with no group read 0.
    EXPECT_EQ(EveryWay("SELECT id, m FROM t WHERE t.m > ALL (SELECT u.price FROM u WHERE u.k = t.k)"), Sorted({"6|4.75", "8|9.99", "9|NULL"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE t.m * 2 < ANY (SELECT u.price FROM u WHERE u.k = t.k)"), Sorted({"1", "2", "3", "5", "7", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT t.id, t.k = ANY (SELECT u.k FROM u WHERE u.id = t.k AND u.qty > 100) AS a, t.k = ALL (SELECT u.k FROM u WHERE u.id = t.k AND u.qty > 100) AS b FROM t WHERE t.id IN (1, 9)"),
              Sorted({"1|0|1", "9|0|1"}));
    EXPECT_EQ(EveryWay("SELECT t.id, t.k < ANY (SELECT u.qty FROM u WHERE u.k = t.k) AS a, t.k >= ALL (SELECT u.qty FROM u WHERE u.k = t.k) AS b FROM t WHERE t.id IN (1, 4, 6, 10)"),
              Sorted({"1|1|0", "4|1|0", "6|0|1", "10|1|0"}));
    // An outer side that is an expression is no key: the domain join (probe 4.20).
    EXPECT_EQ(EveryWay("SELECT t.id, t.k = ANY (SELECT u.k FROM u WHERE u.id = t.id + 100) AS a FROM t WHERE t.id IN (1, 9)"), Sorted({"1|0", "9|0"}));
}

TEST_F(SubqueryPlanTest, CorrelatedPureOuterTerm) {
    // A term reading only the outer row stays a condition of the join, never a constant.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k AND t.id > 5)"), Sorted({"7", "8", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k AND t.k IS NULL)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.k = t.k AND t.k = 1)"), Sorted({"3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}));
    // No key, a CASE or a select list reading out: the domain join, still never a constant.
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t.k = 1)"), Sorted({"1", "2"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k AND CASE WHEN t.k = 1 THEN true END)"), Sorted({"1", "2"}));
    EXPECT_EQ(EveryWay("SELECT id, (SELECT t.k + 1) FROM t"), Sorted({"1|2", "2|2", "3|3", "4|3", "5|4", "6|NULL", "7|4", "8|5", "9|NULL", "10|6", "11|3", "12|5"}));
}

TEST_F(SubqueryPlanTest, CorrelatedRefusals) {
    const auto text = [](const std::string& what) { return "0A000 a correlated subquery with " + what + " isn't supported yet"; };
    EXPECT_EQ(ErrorOf("SELECT t.id, (SELECT u.name FROM u WHERE u.k = t.k ORDER BY u.id DESC LIMIT 1) FROM t"), text("LIMIT"));
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k LIMIT 0)"), text("LIMIT"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT u.k FROM u WHERE u.id = t.id OFFSET 1)"), text("OFFSET"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT u.k FROM u WHERE u.id = t.id FETCH FIRST 1 ROWS ONLY)"), text("FETCH"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT DISTINCT ON (u.k) u.k FROM u WHERE u.id = t.id)"), text("DISTINCT ON"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT u.k FROM u WHERE u.id = t.id UNION SELECT 1)"), text("UNION"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT u.k FROM u WHERE u.id = t.id INTERSECT SELECT 1)"), text("INTERSECT"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT u.k FROM u WHERE u.id = t.id EXCEPT SELECT 1)"), text("EXCEPT"));
    // These come before every other subquery of the level.
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t.k = 1) AND k IN (SELECT u.k FROM u WHERE u.id = t.id LIMIT 1)"), text("LIMIT"));
    // An inner join's ON under a later RIGHT or FULL join filters rows that join pads,
    // so its correlated terms can't leave it: the domain join, which hands the outer
    // values through those joins on both sides.
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE EXISTS (SELECT 1 FROM v JOIN u ON u.k = t.k RIGHT JOIN w ON w.k = v.k)"), Sorted({"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE NOT EXISTS (SELECT 1 FROM v JOIN u ON u.k = t.k RIGHT JOIN w ON w.k = v.k)"), std::vector<std::string>{});
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM v JOIN u ON u.k = t.k FULL JOIN w ON w.k = v.k) FROM t"),
              Sorted({"1|28", "2|28", "3|28", "4|28", "5|28", "6|6", "7|28", "8|15", "9|6", "10|15", "11|28", "12|15"}));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE EXISTS (SELECT 1 FROM v LEFT JOIN u ON u.k = t.k)"), Sorted({"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"}));
    // Under a later LEFT join it can, and an inner join after a FULL one too.
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE EXISTS (SELECT 1 FROM v JOIN u ON u.k = t.k LEFT JOIN w ON w.k = v.k)"), Sorted({"1", "2", "3", "4", "5", "7", "8", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE EXISTS (SELECT 1 FROM v FULL JOIN w ON w.k = v.k JOIN u ON u.k = t.k AND u.k = w.k)"), Sorted({"1", "2", "3", "4", "8", "10", "11", "12"}));
    // A pulled key is strict on its own column, so a keyless FULL join inside turns inner.
    EXPECT_EQ(EveryWay("SELECT t.id FROM t WHERE EXISTS (SELECT 1 FROM v FULL JOIN w ON true WHERE v.k = t.k AND w.k = t.k)"), Sorted({"1", "2", "3", "4", "8", "11", "12"}));
    // Shapes through the domain join: an aggregate under EXISTS, an OR, a residual beside a count.
    EXPECT_EQ(EveryWay("SELECT count(*) FROM t WHERE EXISTS (SELECT count(*) FROM u WHERE u.k = t.k)"), Sorted({"12"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k OR u.name = t.name)"), Sorted({"1", "2", "3", "4", "5", "7", "8", "10", "11", "12"}));
    EXPECT_EQ(EveryWay("SELECT id FROM t WHERE (SELECT count(*) FROM u WHERE u.k = t.k AND u.qty > t.id) > 1"), Sorted({"1", "2"}));
}

// A grouped level inside is checked as it's written, before its keys join its groups and its
// ORDER BY goes: Postgres's text names the first column outside, in its order.
TEST_F(SubqueryPlanTest, UngroupedColumnsAsWritten) {
    const auto level = [](const std::string& column) { return "42803 column \"" + column + "\" must appear in the GROUP BY clause or be used in an aggregate function"; };
    const auto outer = [](const std::string& column) { return "42803 subquery uses ungrouped column \"" + column + "\" from outer query"; };
    const auto in_t = [](const std::string& sub) { return ErrorOf("SELECT t.id, (" + sub + ") FROM t"); };
    // The ORDER BY of one group, by the keys and through the domain, and of groups.
    EXPECT_EQ(in_t("SELECT count(*) FROM u WHERE u.k = t.k ORDER BY u.qty"), level("u.qty"));
    EXPECT_EQ(in_t("SELECT count(*) FROM u WHERE u.k > t.k ORDER BY sum(u.qty), u.price, u.qty"), level("u.price"));
    EXPECT_EQ(in_t("SELECT count(*) FROM u x WHERE x.k = t.k GROUP BY x.name ORDER BY x.qty"), level("x.qty"));
    // A key the WHERE compares is no group key.
    EXPECT_EQ(in_t("SELECT u.k FROM u WHERE u.k = t.k GROUP BY u.name"), level("u.k"));
    EXPECT_EQ(in_t("SELECT count(*) FROM u WHERE u.k = t.k GROUP BY u.name HAVING u.k > 1"), level("u.k"));
    EXPECT_EQ(in_t("SELECT k FROM u a FULL JOIN u b USING (k) WHERE k = t.k GROUP BY a.name"), level("a.k"));
    EXPECT_EQ(in_t("SELECT k FROM u a FULL JOIN u b USING (k) WHERE k = t.k GROUP BY a.k"), level("b.k"));
    EXPECT_EQ(in_t("SELECT count(*) FROM u a FULL JOIN u b USING (k) WHERE k = t.k HAVING k > 1"), level("a.k"));
    // The outputs come first, then the sort keys, a window's keys and HAVING.
    EXPECT_EQ(in_t("SELECT rank() OVER (ORDER BY u.id) FROM u WHERE u.k = t.k GROUP BY u.name HAVING u.price > 1 ORDER BY u.qty"), level("u.qty"));
    EXPECT_EQ(in_t("SELECT rank() OVER (ORDER BY u.id) FROM u WHERE u.k = t.k GROUP BY u.name HAVING u.price > 1"), level("u.id"));
    EXPECT_EQ(in_t("SELECT count(*) FROM u WHERE u.k = t.k HAVING u.price > 1 ORDER BY u.qty"), level("u.qty"));
    // The subquery inside comes before the one around it.
    EXPECT_EQ(in_t("SELECT count(*) FROM u WHERE u.k = t.k AND u.qty > (SELECT count(*) FROM v WHERE v.k = u.k ORDER BY v.s) ORDER BY u.qty"), level("v.s"));
    // A FULL join's merged column is both its sides to a subquery, left first.
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT count(*) FROM p WHERE p.grp = k) FROM t FULL JOIN u USING (k) GROUP BY k"), outer("t.k"));
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT count(*) FROM p WHERE p.grp = k) FROM t FULL JOIN u USING (k) GROUP BY k, t.k"), outer("u.k"));
    EXPECT_EQ(ErrorOf("SELECT count(*), (SELECT count(*) FROM p WHERE p.grp = k) FROM t FULL JOIN u USING (k) FULL JOIN v USING (k) GROUP BY k, t.k, u.k"), outer("v.k"));

    // The merged column needn't be a key: nothing above the groups has it then.
    EXPECT_EQ(in_t("SELECT k FROM u a FULL JOIN u b USING (k) WHERE a.id = t.id GROUP BY a.k"), level("b.k"));
    EXPECT_EQ(in_t("SELECT count(*) FROM u a FULL JOIN u b USING (k) WHERE a.id = t.id GROUP BY a.k HAVING k > 1"), level("b.k"));

    // Types are checked once a query is planned, so their errors come later, with or without a row.
    EXPECT_EQ(in_t("SELECT count(*) FROM u WHERE u.k = t.k AND u.name + 1 = 2 ORDER BY u.qty"), level("u.qty"));
    EXPECT_EQ(in_t("SELECT sum(u.name) FROM u WHERE u.k = t.k ORDER BY u.qty"), level("u.qty"));
    EXPECT_EQ(in_t("SELECT sum(u.name) FROM u WHERE u.k = t.k AND u.id > 100 ORDER BY u.qty"), level("u.qty"));
    // So does what only a row or a plan would show.
    EXPECT_EQ(ErrorOf("SELECT (SELECT u.name FROM u WHERE u.k = t.k), (SELECT count(*) FROM u WHERE u.k = t.k ORDER BY u.qty) FROM t"), level("u.qty"));
    EXPECT_EQ(ErrorOf("SELECT 1 / 0, (SELECT count(*) FROM u WHERE u.k = t.k ORDER BY u.qty) FROM t LIMIT -1"), level("u.qty"));
    EXPECT_THROW((void)db_->ExplainJoinOrder("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k ORDER BY u.qty) FROM t"), DatabaseException);

    // A window no call uses, its key a group key that reads out.
    EXPECT_EQ(EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k GROUP BY u.k + t.id WINDOW w AS (ORDER BY u.k + t.id)) FROM t"),
              EveryWay("SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k GROUP BY u.k + t.id) FROM t"));
    // An ORDER BY over its groups alone changes neither the plan nor the rows.
    const std::string counts = "SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k) AS n FROM t";
    const std::string sorted = "SELECT t.id, (SELECT count(*) FROM u WHERE u.k = t.k ORDER BY sum(u.qty), 1, t.id) AS n FROM t";
    EXPECT_EQ(EveryWay(sorted), EveryWay(counts));
    EXPECT_EQ(PlanFor("SELECT t.id, (SELECT u.k FROM u WHERE u.k = t.k GROUP BY u.k ORDER BY u.k + 1, u.k) FROM t").dump, PlanFor("SELECT t.id, (SELECT u.k FROM u WHERE u.k = t.k GROUP BY u.k) FROM t").dump);
}

// Correlated other than by equalities: the FROM's rows go into a buffer, the join
// back reads it as the outer rows, and the subquery's plan reads it for the distinct
// outer values it joins with, all under one Materialize.
TEST_F(SubqueryPlanTest, DomainJoinShape) {
    const std::string sql = "SELECT t.id, (SELECT count(*) FROM u WHERE u.k < t.k) AS c FROM t";
    const Planned planned = PlanFor(sql);
    const std::vector<DumpLine> lines = NodeLines(planned.dump);
    const int buffer = FindNode(lines, "Materialize *domain*");
    ASSERT_GE(buffer, 0) << planned.dump;
    const int depth = lines[static_cast<size_t>(buffer)].depth;
    // Its first child is the FROM's rows; its second the join back, NULL-safe on the outer values.
    ASSERT_GT(lines.size(), static_cast<size_t>(buffer) + 1);
    EXPECT_EQ(lines[static_cast<size_t>(buffer) + 1].text, "SeqScan t") << planned.dump;
    const int back = FindNode(lines, "HashJoin SINGLE null_safe");
    ASSERT_GT(back, buffer) << planned.dump;
    EXPECT_EQ(lines[static_cast<size_t>(back)].depth, depth + 1) << planned.dump;
    // The outer rows are the buffer's first reader, right below the join back.
    EXPECT_EQ(lines[static_cast<size_t>(back) + 1].text, "CteScan *domain*") << planned.dump;
    EXPECT_EQ(lines[static_cast<size_t>(back) + 1].depth, depth + 2) << planned.dump;
    // The other reads it for the distinct outer values: a keys-only aggregate over it.
    EXPECT_EQ(Count(planned.dump, "CteScan *domain*"), 2u) << planned.dump;
    const int values = FindNode(lines, "Aggregate");
    ASSERT_GT(values, back) << planned.dump;
    EXPECT_EQ(Count(planned.dump, "(u.k@2 < t.k@0)"), 1u) << planned.dump;
    EXPECT_EQ(EveryWay(sql), Sorted({"1|0", "2|0", "3|2", "4|2", "5|4", "6|0", "7|4", "8|6", "9|0", "10|7", "11|2", "12|6"}));

    // EXISTS under an OR is a mark; two such subqueries stack, each over the one below.
    const Planned marked = PlanFor("SELECT id, EXISTS (SELECT 1 FROM u WHERE u.k = t.k OR u.name = t.name) AS e FROM t");
    EXPECT_NE(marked.dump.find("HashJoin MARK null_safe"), std::string::npos) << marked.dump;
    const Planned two = PlanFor("SELECT t.id, (SELECT count(*) FROM u WHERE u.k < t.k) AS a, (SELECT max(u.qty) FROM u WHERE u.k > t.k) AS b FROM t");
    EXPECT_EQ(Count(two.dump, "Materialize *domain*"), 2u) << two.dump;
    EXPECT_EQ(Count(two.dump, "CteScan *domain*"), 4u) << two.dump;
    // Outside the join search: the report names only the FROM's tables.
    EXPECT_EQ(two.info.tables, (std::vector<std::string>{"t"}));
}

TEST_F(SubqueryPlanTest, GroupLevelSubqueryAboveTheAggregate) {
    const std::string sql = "SELECT k, (SELECT count(*) FROM u WHERE u.k = t.k) AS c FROM t GROUP BY k";
    const std::vector<DumpLine> lines = NodeLines(PlanFor(sql).dump);
    const int join = FindNode(lines, "HashJoin SINGLE");
    ASSERT_GE(join, 0) << PlanFor(sql).dump;
    // The outer query's aggregate sits under the join, on its left.
    const int below = FindNode(lines, "Aggregate");
    ASSERT_GT(below, join);
    EXPECT_EQ(lines[static_cast<size_t>(below)].depth, lines[static_cast<size_t>(join)].depth + 1);
    EXPECT_EQ(EveryWay(sql), Sorted({"1|2", "2|2", "3|2", "4|1", "5|1", "NULL|0"}));
    EXPECT_EQ(EveryWay("SELECT k FROM t GROUP BY k HAVING count(*) = (SELECT count(*) FROM u WHERE u.k = t.k)"), Sorted({"1", "3", "5"}));
}

// The same shapes over a table of three row groups, so every join runs on many workers:
// per-worker flags, counts and 21000 across workers, each build side, squeezed.
TEST_F(SubqueryPlanTest, ManyMorselsSemiAndAnti) {
    LoadBig();
    const std::vector<LineRow> rows = LineRows();
    std::map<int, std::vector<const LineRow*>> by_order;
    for (const LineRow& r : rows) by_order[r.o].push_back(&r);

    // Q21's shape: late rows of orders another supplier shares, none of whose others is late.
    int64_t q21 = 0;
    for (const LineRow& r : rows) {
        if (!r.late) continue;
        const auto& order = by_order[r.o];
        const bool other = std::any_of(order.begin(), order.end(), [&](const LineRow* o) { return o->s != r.s; });
        const bool other_late = std::any_of(order.begin(), order.end(), [&](const LineRow* o) { return o->s != r.s && o->late; });
        q21 += other && !other_late ? 1 : 0;
    }
    const std::string q21_sql =
        "SELECT count(*) FROM bl l1 WHERE l1.late = 1 AND EXISTS (SELECT * FROM bl l2 WHERE l2.o = l1.o AND l2.s <> l1.s) "
        "AND NOT EXISTS (SELECT * FROM bl l3 WHERE l3.o = l1.o AND l3.s <> l1.s AND l3.late = 1)";
    const Planned planned = PlanFor(q21_sql);
    EXPECT_NE(planned.dump.find("HashJoin SEMI"), std::string::npos) << planned.dump;
    EXPECT_NE(planned.dump.find("HashJoin ANTI"), std::string::npos) << planned.dump;
    // Loads capped at 300 rows still split, as a spilled piece here holds hundreds of rows;
    // at 2, each order's rows would load as chunks of their own, seconds of temp-file work.
    EXPECT_EQ(EveryWay(q21_sql, 300), Sorted({std::to_string(q21)}));
    EXPECT_EQ(Squeezed(q21_sql), Sorted({std::to_string(q21)}));

    // Q4's shape, the many-morsel side outside: late rows with an sd row of their key above s.
    int64_t exists = 0;
    int64_t late = 0;
    for (const LineRow& r : rows) {
        if (!r.late) continue;
        ++late;
        const auto group = SdGroup(r.k);
        exists += std::any_of(group.begin(), group.end(), [&](const KeyRow& g) { return g.y && *g.y > r.s; }) ? 1 : 0;
    }
    const std::string q4 = "SELECT count(*) FROM bl WHERE late = 1 AND EXISTS (SELECT * FROM sd WHERE sd.k = bl.k AND sd.y > bl.s)";
    const std::string q4_not = "SELECT count(*) FROM bl WHERE late = 1 AND NOT EXISTS (SELECT * FROM sd WHERE sd.k = bl.k AND sd.y > bl.s)";
    EXPECT_EQ(EveryWay(q4), Sorted({std::to_string(exists)}));
    EXPECT_EQ(Squeezed(q4), Sorted({std::to_string(exists)}));
    EXPECT_EQ(EveryWay(q4_not), Sorted({std::to_string(late - exists)}));
    EXPECT_EQ(Squeezed(q4_not), Sorted({std::to_string(late - exists)}));
}

TEST_F(SubqueryPlanTest, ManyMorselsNotInWithNulls) {
    LoadBig();
    const std::vector<LineRow> rows = LineRows();

    // Uncorrelated, NULL x on the many-morsel side: a NULL in S keeps nothing.
    std::vector<int> s_values;
    for (const KeyRow& r : SkRows()) {
        if (r.y) s_values.push_back(*r.y);
    }
    int64_t kept = 0;
    for (const LineRow& r : rows) kept += r.x && std::find(s_values.begin(), s_values.end(), *r.x) == s_values.end() ? 1 : 0;
    EXPECT_EQ(EveryWay("SELECT count(*) FROM bl WHERE x NOT IN (SELECT y FROM sk WHERE y IS NOT NULL)"), Sorted({std::to_string(kept)}));
    EXPECT_EQ(Squeezed("SELECT count(*) FROM bl WHERE x NOT IN (SELECT y FROM sk WHERE y IS NOT NULL)"), Sorted({std::to_string(kept)}));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM bl WHERE x NOT IN (SELECT y FROM sk)"), Sorted({"0"}));
    EXPECT_EQ(Squeezed("SELECT count(*) FROM bl WHERE x NOT IN (SELECT y FROM sk)"), Sorted({"0"}));

    // The many-morsel side as S, its NULLs counted on whichever side builds.
    std::vector<int> big_s;
    for (const LineRow& r : rows) {
        if (r.x && *r.x > 2 && std::find(big_s.begin(), big_s.end(), *r.x) == big_s.end()) big_s.push_back(*r.x);
    }
    int64_t sd_kept = 0;
    for (const KeyRow& r : SdRows()) sd_kept += r.y && std::find(big_s.begin(), big_s.end(), *r.y) == big_s.end() ? 1 : 0;
    EXPECT_EQ(EveryWay("SELECT count(*) FROM sd WHERE sd.y NOT IN (SELECT bl.x FROM bl WHERE bl.x > 2)"), Sorted({std::to_string(sd_kept)}));
    EXPECT_EQ(Squeezed("SELECT count(*) FROM sd WHERE sd.y NOT IN (SELECT bl.x FROM bl WHERE bl.x > 2)"), Sorted({std::to_string(sd_kept)}));
    EXPECT_EQ(EveryWay("SELECT count(*) FROM sd WHERE sd.y NOT IN (SELECT bl.x FROM bl WHERE bl.x > 2 OR bl.x IS NULL)"), Sorted({"0"}));
    EXPECT_EQ(Squeezed("SELECT count(*) FROM sd WHERE sd.y NOT IN (SELECT bl.x FROM bl WHERE bl.x > 2 OR bl.x IS NULL)"), Sorted({"0"}));

    // Correlated, NULLs on both sides: an empty group keeps every row, NULL x included;
    // as a value, TRUE, FALSE or NULL, counted by an aggregate over many workers' marks.
    int64_t not_in = 0;
    std::map<std::optional<int64_t>, int64_t> marks;
    for (const LineRow& r : rows) {
        const std::optional<int64_t> in = InGroup(r.x, SdGroup(r.k));
        not_in += in && *in == 0 ? 1 : 0;
        ++marks[in];
    }
    const std::string correlated = "SELECT count(*) FROM bl WHERE bl.x NOT IN (SELECT sd.y FROM sd WHERE sd.k = bl.k)";
    EXPECT_EQ(EveryWay(correlated), Sorted({std::to_string(not_in)}));
    EXPECT_EQ(Squeezed(correlated), Sorted({std::to_string(not_in)}));
    const std::string valued = "SELECT v, count(*) FROM (SELECT bl.x IN (SELECT sd.y FROM sd WHERE sd.k = bl.k) AS v FROM bl) z GROUP BY v";
    EXPECT_EQ(EveryWay(valued), CountedBy(marks));
    EXPECT_EQ(Squeezed(valued), CountedBy(marks));
}

TEST_F(SubqueryPlanTest, ManyMorselsCountBugAndSingle) {
    LoadBig();
    const std::vector<LineRow> rows = LineRows();

    // The count bug: a key no sd row has, NULL included, counts 0.
    std::map<std::optional<int64_t>, int64_t> counts;
    for (const LineRow& r : rows) ++counts[static_cast<int64_t>(SdGroup(r.k).size())];
    const std::string count_sql = "SELECT c, count(*) FROM (SELECT (SELECT count(*) FROM sd WHERE sd.k = bl.k) AS c FROM bl) z GROUP BY c";
    EXPECT_EQ(EveryWay(count_sql), CountedBy(counts));
    EXPECT_EQ(Squeezed(count_sql), CountedBy(counts));

    // A keyed SINGLE over unique keys: the one y, or NULL.
    std::map<std::optional<int64_t>, int64_t> values;
    for (const LineRow& r : rows) {
        std::optional<int64_t> y;
        for (const KeyRow& s : SkRows()) {
            if (r.k && s.k && *s.k == *r.k && s.y) y = *s.y;
        }
        ++values[y];
    }
    const std::string single = "SELECT y, count(*) FROM (SELECT (SELECT sk.y FROM sk WHERE sk.k = bl.k) AS y FROM bl) z GROUP BY y";
    EXPECT_NE(PlanFor(single).dump.find("HashJoin SINGLE"), std::string::npos) << PlanFor(single).dump;
    EXPECT_EQ(EveryWay(single), CountedBy(values));
    EXPECT_EQ(Squeezed(single), CountedBy(values));

    // Over sd's doubled keys a row's second match raises, whichever worker finds it.
    for (const bool spilled : {false, true}) {
        for (const unsigned threads : {1u, 18u}) {
            QueryOptions options;
            options.threads = threads;
            options.spill_everything = spilled;
            try {
                (void)db_->ExecuteSQL("SELECT count(*) FROM (SELECT (SELECT sd.y FROM sd WHERE sd.k = bl.k) AS y FROM bl) z", options);
                ADD_FAILURE() << "no 21000 at " << threads << " threads, spilled " << spilled;
            } catch (const DatabaseException& e) {
                EXPECT_EQ(e.State(), sqlstate::kCardinalityViolation);
            }
        }
    }
}

}  // namespace shilmandb
