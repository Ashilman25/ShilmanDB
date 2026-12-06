#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {

namespace {

// Loads .tbl lines (fields split by '|', \N for NULL) into a new columnar table.
void LoadLines(Database& db, const std::string& name, const Schema& schema, const std::vector<std::string>& lines) {
    const std::string path = (std::filesystem::temp_directory_path() / ("shilmandb_distinct_agg_plan_" + name + "_" + std::to_string(::getpid()) + ".tbl")).string();
    {
        std::ofstream out(path, std::ios::trunc);
        for (const auto& line : lines) out << line << '\n';
    }
    LoadOptions options;
    options.threads = 1;
    options.null_text = "\\N";
    db.LoadTable(name, schema, path, options);
    std::filesystem::remove(path);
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

// The node types from the root down the first children.
std::vector<PlanNodeType> Spine(const PlanNode* node) {
    std::vector<PlanNodeType> out;
    for (; node != nullptr; node = node->children.empty() ? nullptr : node->children[0].get()) out.push_back(node->type);
    return out;
}

// Every column id the aggregates and projections make; other nodes pass their child's on.
void CollectIds(const PlanNode& node, std::vector<uint32_t>& ids) {
    if (node.type == PlanNodeType::AGGREGATE || node.type == PlanNodeType::PROJECTION) {
        for (const Column& c : node.output_schema.GetColumns()) ids.push_back(c.id);
    }
    for (const auto& child : node.children) CollectIds(*child, ids);
}

const std::string kTwoArguments = "0A000 a second DISTINCT aggregate argument isn't supported yet";
const std::string kPlainAvg = "0A000 AVG without DISTINCT beside a DISTINCT aggregate isn't supported yet";
const std::string kBareRefusal = "0A000 DISTINCT inside an aggregate isn't supported yet";

}  // namespace

// agg(DISTINCT x) as the database's planner builds it: two stacked aggregates.
class ParallelDistinctAggregatePlanTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_distinct_agg_plan_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        LoadLines(*db_, "t",
                  Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER, true), Column("b", TypeId::BIGINT, true),
                          Column("m", ColumnType::Numeric(10, 2), true), Column("s", ColumnType::Varchar(8), true)}),
                  {"1|1|10|1.50|x", "2|1|10|2.25|y", "3|1|20|\\N|x", "4|2|\\N|3.00|\\N", "5|2|\\N|3.00|z", "6|\\N|30|4.75|w", "7|3|30|1.50|w"});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    [[nodiscard]] std::vector<std::string> Rows(const std::string& sql) const { return RowsIn(db_->ExecuteSQL(sql)); }

    [[nodiscard]] std::string ErrorOf(const std::string& sql) const {
        return StateOf([&] { (void)db_->ExecuteSQL(sql); });
    }

    // The database's plan, as ExecuteSQL plans it.
    [[nodiscard]] std::unique_ptr<PlanNode> PlanOf(const std::string& sql) const {
        Planner planner = db_->MakePlanner(QueryOptions{});
        return planner.Plan(std::move(*Parser(sql).Parse()));
    }

    // What a bare planner, the frozen reference's, does with sql.
    [[nodiscard]] std::string BareErrorOf(const std::string& sql) const {
        return StateOf([&] {
            Planner bare(db_->GetCatalog());
            (void)bare.Plan(std::move(*Parser(sql).Parse()));
        });
    }
};

// The inner aggregate groups by the keys and x with partial plain aggregates;
// the outer groups by the keys, re-adds counts and re-aggregates the rest.
TEST_F(ParallelDistinctAggregatePlanTest, TwoStackedAggregates) {
    const std::string sql = "SELECT k, COUNT(DISTINCT b), COUNT(*), SUM(m), MIN(s) FROM t GROUP BY k";
    const std::string want =
        "Projection\n"
        "| schema: k INTEGER, count_b BIGINT, count_star BIGINT, sum_m DECIMAL, min_s VARCHAR\n"
        "| exprs: k@0, count_b@1, count_star@2, sum_m@3, min_s@4\n"
        "  Aggregate\n"
        "  | schema: k INTEGER, count_b BIGINT, count_star BIGINT, sum_m DECIMAL, min_s VARCHAR\n"
        "  | group_by: k@0\n"
        "  | aggregates: COUNT(b@1), SUM_COUNTS(count_star@2), SUM(sum_m@3), MIN(min_s@4)\n"
        "    Aggregate\n"
        "    | schema: k INTEGER, b BIGINT, count_star BIGINT, sum_m DECIMAL, min_s VARCHAR\n"
        "    | group_by: k@1, b@2\n"
        "    | aggregates: COUNT(*), SUM(m@3), MIN(s@4)\n"
        "      SeqScan t\n"
        "      | schema: id INTEGER, k INTEGER, b BIGINT, m DECIMAL, s VARCHAR\n"
        "      | read_columns: [1, 2, 3, 4]\n"
        "      | skip_conjuncts: none\n";
    EXPECT_EQ(test::DumpPlan(*PlanOf(sql)), want);
    EXPECT_EQ(Rows(sql + " ORDER BY k"), (std::vector<std::string>{"1|2|3|3.75|x", "2|0|2|6.0|z", "3|1|1|1.5|w", "NULL|1|1|4.75|w"}));

    // With no GROUP BY the outer aggregate is global.
    const auto global = PlanOf("SELECT COUNT(DISTINCT b), COUNT(*) FROM t");
    EXPECT_EQ(Spine(global.get()),
              (std::vector<PlanNodeType>{PlanNodeType::PROJECTION, PlanNodeType::AGGREGATE, PlanNodeType::AGGREGATE, PlanNodeType::SEQ_SCAN}));
    const auto& outer = static_cast<const AggregatePlanNode&>(*global->children[0]);
    EXPECT_TRUE(outer.group_by_exprs.empty());
    EXPECT_EQ(outer.aggregate_funcs, (std::vector<Aggregate::Func>{Aggregate::Func::COUNT, Aggregate::Func::SUM_COUNTS}));
    const auto& inner = static_cast<const AggregatePlanNode&>(*outer.children[0]);
    ASSERT_EQ(inner.group_by_exprs.size(), 1u);
    EXPECT_EQ(test::ExprText(inner.group_by_exprs[0].get()), "b@2");
    EXPECT_EQ(inner.aggregate_funcs, (std::vector<Aggregate::Func>{Aggregate::Func::COUNT}));

    // A query with no distinct aggregate keeps one aggregate.
    EXPECT_EQ(Spine(PlanOf("SELECT k, COUNT(b), COUNT(*) FROM t GROUP BY k").get()),
              (std::vector<PlanNodeType>{PlanNodeType::PROJECTION, PlanNodeType::AGGREGATE, PlanNodeType::SEQ_SCAN}));
}

// Each output has the type and nullability the same plain aggregate has,
// and the re-added count is a BIGINT that is never NULL.
TEST_F(ParallelDistinctAggregatePlanTest, OutputsTypedAsThePlainAggregates) {
    const std::pair<std::string, std::string> pairs[] = {
        {"SELECT COUNT(DISTINCT b), COUNT(*), COUNT(k), SUM(DISTINCT b), AVG(DISTINCT b), MIN(m), MAX(DISTINCT b), MAX(s) FROM t",
         "SELECT COUNT(b), COUNT(*), COUNT(k), SUM(b), AVG(b), MIN(m), MAX(b), MAX(s) FROM t"},
        {"SELECT id, COUNT(DISTINCT id), SUM(id), MIN(id), MAX(DISTINCT id), COUNT(*) FROM t GROUP BY id",
         "SELECT id, COUNT(id), SUM(id), MIN(id), MAX(id), COUNT(*) FROM t GROUP BY id"},
        {"SELECT k, SUM(DISTINCT m), MIN(b), MAX(id), COUNT(s) FROM t GROUP BY k", "SELECT k, SUM(m), MIN(b), MAX(id), COUNT(s) FROM t GROUP BY k"},
        {"SELECT k / 2, COUNT(DISTINCT b + 1), SUM(DISTINCT b + 1) FROM t GROUP BY k / 2", "SELECT k / 2, COUNT(b + 1), SUM(b + 1) FROM t GROUP BY k / 2"},
    };
    for (const auto& [distinct, plain] : pairs) {
        SCOPED_TRACE(distinct);
        const auto got = PlanOf(distinct);
        const auto want = PlanOf(plain);
        ASSERT_EQ(got->output_schema.GetColumnCount(), want->output_schema.GetColumnCount());
        for (uint32_t c = 0; c < got->output_schema.GetColumnCount(); ++c) {
            EXPECT_EQ(got->output_schema.GetColumn(c).type, want->output_schema.GetColumn(c).type) << "column " << c;
            EXPECT_EQ(got->output_schema.GetColumn(c).nullable, want->output_schema.GetColumn(c).nullable) << "column " << c;
        }
    }

    // The re-added count: BIGINT, never NULL, even globally.
    const auto global = PlanOf("SELECT COUNT(DISTINCT b), COUNT(*) FROM t");
    const Column& readded = global->children[0]->output_schema.GetColumn(1);
    EXPECT_EQ(readded.type, TypeId::BIGINT);
    EXPECT_FALSE(readded.nullable);
    // The inner partial counts aren't nullable either; partial sums of a nullable column are.
    const auto grouped = PlanOf("SELECT k, COUNT(DISTINCT b), COUNT(m), SUM(m) FROM t GROUP BY k");
    const Schema& partial = grouped->children[0]->children[0]->output_schema;
    ASSERT_EQ(partial.GetColumnCount(), 4u);
    EXPECT_FALSE(partial.GetColumn(2).nullable);
    EXPECT_TRUE(partial.GetColumn(3).nullable);
}

// Every column the plan makes has its own id.
TEST_F(ParallelDistinctAggregatePlanTest, EveryColumnHasAFreshId) {
    for (const std::string sql : {"SELECT k, COUNT(DISTINCT b), COUNT(*), SUM(m) FROM t GROUP BY k ORDER BY COUNT(DISTINCT b), MIN(s)",
                                  "SELECT k / 2, SUM(DISTINCT b), MAX(b) FROM t GROUP BY k / 2 HAVING COUNT(DISTINCT b) > 0",
                                  "SELECT COUNT(DISTINCT b), COUNT(b) FROM t"}) {
        SCOPED_TRACE(sql);
        std::vector<uint32_t> ids;
        CollectIds(*PlanOf(sql), ids);
        std::set<uint32_t> unique(ids.begin(), ids.end());
        EXPECT_EQ(unique.size(), ids.size()) << "two columns share an id";
        EXPECT_EQ(unique.count(0), 0u) << "a planner-made column has no id";
    }
}

// COUNT(DISTINCT b) and COUNT(b) are separate outputs, and so are their names' expressions.
TEST_F(ParallelDistinctAggregatePlanTest, DistinctAndPlainStayApart) {
    EXPECT_EQ(Rows("SELECT COUNT(DISTINCT b), COUNT(b), COUNT(*) FROM t"), (std::vector<std::string>{"3|5|7"}));
    EXPECT_EQ(Rows("SELECT COUNT(DISTINCT b + 1), COUNT(b + 1), SUM(DISTINCT b + 1), SUM(b + 1) FROM t"),
              (std::vector<std::string>{"3|5|63.0|105.0"}));
    EXPECT_EQ(Rows("SELECT COUNT(DISTINCT k), SUM(DISTINCT t.k), MAX(DISTINCT k) FROM t"), (std::vector<std::string>{"3|6.0|3"}));
}

// Empty input: COUNT(DISTINCT) and re-added counts give 0, the others NULL.
TEST_F(ParallelDistinctAggregatePlanTest, EmptyInput) {
    EXPECT_EQ(Rows("SELECT COUNT(DISTINCT b), SUM(b), MAX(b) FROM t WHERE false"), (std::vector<std::string>{"0|NULL|NULL"}));
    EXPECT_EQ(Rows("SELECT COUNT(DISTINCT b), COUNT(*), COUNT(m), AVG(DISTINCT b), MIN(s) FROM t WHERE id > 100"),
              (std::vector<std::string>{"0|0|0|NULL|NULL"}));
    EXPECT_TRUE(Rows("SELECT k, COUNT(DISTINCT b), COUNT(*) FROM t WHERE id > 100 GROUP BY k").empty());
    // A group whose every b is NULL counts no b, but its rows still count.
    EXPECT_EQ(Rows("SELECT k, COUNT(DISTINCT b), COUNT(*), SUM(DISTINCT b), MIN(m) FROM t WHERE k = 2 GROUP BY k"),
              (std::vector<std::string>{"2|0|2|NULL|3.0"}));
}

// Two distinct arguments and a plain AVG beside a distinct aggregate are refused,
// after the errors Postgres raises first; a bare planner refuses every distinct aggregate.
TEST_F(ParallelDistinctAggregatePlanTest, RefusedShapes) {
    const std::pair<std::string, std::string> refused[] = {
        {"SELECT COUNT(DISTINCT k), COUNT(DISTINCT b) FROM t", kTwoArguments},
        {"SELECT k, SUM(DISTINCT b) FROM t GROUP BY k HAVING COUNT(DISTINCT m) > 1", kTwoArguments},
        {"SELECT k FROM t GROUP BY k ORDER BY COUNT(DISTINCT b), MAX(DISTINCT b + 0)", kTwoArguments},
        {"SELECT AVG(k), COUNT(DISTINCT k) FROM t", kPlainAvg},
        {"SELECT k, MAX(DISTINCT b) FROM t GROUP BY k HAVING AVG(b) > 1", kPlainAvg},
        {"SELECT k, COUNT(DISTINCT b), COUNT(DISTINCT m) FROM t", "42803 column \"t.k\" must appear in the GROUP BY clause or be used in an aggregate function"},
        {"SELECT AVG(k), COUNT(DISTINCT k), zz FROM t", "42703 column \"zz\" does not exist"},
    };
    for (const auto& c : refused) {
        const std::string& sql = c.first;
        EXPECT_EQ(ErrorOf(sql), c.second) << sql;
        EXPECT_EQ(StateOf([&] { (void)db_->ExplainJoinOrder(sql); }), c.second) << sql;
    }

    // Allowed: AVG(DISTINCT x), and one argument written two ways.
    EXPECT_EQ(ErrorOf("SELECT AVG(DISTINCT b), COUNT(DISTINCT b), SUM(b) FROM t"), "no error");
    EXPECT_EQ(ErrorOf("SELECT COUNT(DISTINCT k), SUM(DISTINCT t.k) FROM t"), "no error");

    for (const std::string sql : {"SELECT COUNT(DISTINCT b) FROM t", "SELECT k, SUM(DISTINCT b) FROM t GROUP BY k",
                                  "SELECT k FROM t GROUP BY k HAVING COUNT(DISTINCT b) > 1", "SELECT COUNT(DISTINCT k), COUNT(DISTINCT b) FROM t"}) {
        EXPECT_EQ(BareErrorOf(sql), kBareRefusal) << sql;
    }
}

// Distinct aggregates in HAVING, ORDER BY and DISTINCT ON keys are rewritten too.
TEST_F(ParallelDistinctAggregatePlanTest, EveryPlaceAnAggregateStands) {
    EXPECT_EQ(Rows("SELECT k FROM t GROUP BY k HAVING COUNT(DISTINCT b) = 1 ORDER BY k"), (std::vector<std::string>{"3", "NULL"}));
    EXPECT_EQ(Rows("SELECT k FROM t GROUP BY k ORDER BY COUNT(DISTINCT b) DESC, k"), (std::vector<std::string>{"1", "3", "NULL", "2"}));
    EXPECT_EQ(Rows("SELECT DISTINCT ON (COUNT(DISTINCT b)) COUNT(DISTINCT b), k FROM t GROUP BY k ORDER BY COUNT(DISTINCT b), k"),
              (std::vector<std::string>{"0|2", "1|3", "2|1"}));
    EXPECT_EQ(BareErrorOf("SELECT DISTINCT ON (COUNT(DISTINCT b)) k FROM t GROUP BY k"), "0A000 DISTINCT ON isn't supported yet");
}

}  // namespace shilmandb
