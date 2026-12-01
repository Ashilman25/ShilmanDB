#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "engine/database.hpp"
#include "executor/parallel/decimal.hpp"
#include "integration/tpch_sqlite_answers.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "tpch/tpch_workload.hpp"

namespace shilmandb {
namespace {

// The SF=0.01 data directory, or "" when it hasn't been generated.
std::string FindDataDir() {
    for (const std::string dir : {"bench/tpch_data/sf0.01/", "../bench/tpch_data/sf0.01/", "../../bench/tpch_data/sf0.01/"}) {
        if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
    }
    return {};
}

// sql's plan as ExecuteSQL makes it in PARALLEL mode.
std::unique_ptr<PlanNode> ParallelPlan(const Database& db, const std::string& sql) {
    Parser parser(sql);
    auto stmt = parser.Parse();
    QueryOptions options;
    options.mode = ExecutionMode::PARALLEL;
    Planner planner = db.MakePlanner(options);
    return planner.Plan(std::move(*stmt));
}

// Every node of a plan, root first.
std::vector<const PlanNode*> Nodes(const PlanNode& root) {
    std::vector<const PlanNode*> nodes;
    std::vector<const PlanNode*> stack{&root};
    while (!stack.empty()) {
        const PlanNode* node = stack.back();
        stack.pop_back();
        nodes.push_back(node);
        for (const auto& child : node->children) stack.push_back(child.get());
    }
    return nodes;
}

// A money field like "901.00" as whole cents.
__int128 Cents(const std::string& text) {
    const size_t dot = text.find('.');
    const std::string whole = text.substr(0, dot);
    std::string frac = dot == std::string::npos ? "" : text.substr(dot + 1);
    frac.resize(2, '0');
    const bool negative = !whole.empty() && whole[0] == '-';
    const __int128 units = static_cast<__int128>(std::stoll(negative ? whole.substr(1) : whole)) * 100 + std::stoll(frac);
    return negative ? -units : units;
}

// With or without the 8 indexes.
enum class Indexes { kNone, kAll };

// Names the setting in test output, so ctest shows /NoIndexes and /WithIndexes.
void PrintTo(Indexes setting, std::ostream* os) {
    *os << (setting == Indexes::kAll ? "WithIndexes" : "NoIndexes");
}

// One fixture per index setting: TPC-H SF=0.01 loaded columnar, once for the suite.
class ParallelTpchTest : public ::testing::TestWithParam<Indexes> {
protected:
    static std::unique_ptr<Database> plain_db_;
    static std::unique_ptr<Database> indexed_db_;
    static std::string plain_file_;
    static std::string indexed_file_;
    static std::string data_dir_;
    Database* db_{nullptr};

    // Temp file names carry the process id, so parallel ctest runs never collide.
    static void SetUpTestSuite() {
        const auto temp = std::filesystem::temp_directory_path();
        const std::string pid = std::to_string(::getpid());
        plain_file_ = (temp / ("shilmandb_parallel_tpch_test_plain_" + pid + ".db")).string();
        indexed_file_ = (temp / ("shilmandb_parallel_tpch_test_indexed_" + pid + ".db")).string();
        data_dir_ = FindDataDir();
    }

    // Closes both databases before their files go.
    static void TearDownTestSuite() {
        plain_db_.reset();
        indexed_db_.reset();
        std::filesystem::remove(plain_file_);
        std::filesystem::remove(indexed_file_);
    }

    // Loads every table columnar, then the 8 indexes when asked, then stats.
    static std::unique_ptr<Database> Load(const std::string& file, bool indexes) {
        std::filesystem::remove(file);
        auto db = std::make_unique<Database>(file, 4096);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        for (const auto& td : tpch::TableDescs()) db->LoadTable(td.name, td.schema, data_dir_ + td.tbl_file, options);
        auto* catalog = db->GetCatalog();
        if (indexes) {
            for (const auto& idx : tpch::IndexDescs()) (void)catalog->CreateIndex(idx.index_name, idx.table_name, idx.column_name);
        }
        for (const auto& td : tpch::TableDescs()) catalog->UpdateTableStats(td.name);
        return db;
    }

    // Loads only this test's setting, the first time a test asks for it.
    void SetUp() override {
        if (data_dir_.empty()) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
        const bool indexed = GetParam() == Indexes::kAll;
        auto& slot = indexed ? indexed_db_ : plain_db_;
        if (!slot) slot = Load(indexed ? indexed_file_ : plain_file_, indexed);
        db_ = slot.get();
    }

    // Runs sql in one mode; the parallel executor on one thread unless asked.
    QueryResult Run(const std::string& sql, ExecutionMode mode, unsigned threads = 1) {
        QueryOptions options;
        options.mode = mode;
        options.threads = threads;
        return db_->ExecuteSQL(sql, options);
    }
};

std::unique_ptr<Database> ParallelTpchTest::plain_db_;
std::unique_ptr<Database> ParallelTpchTest::indexed_db_;
std::string ParallelTpchTest::plain_file_;
std::string ParallelTpchTest::indexed_file_;
std::string ParallelTpchTest::data_dir_;

INSTANTIATE_TEST_SUITE_P(Indexes, ParallelTpchTest, ::testing::Values(Indexes::kNone, Indexes::kAll),
                         [](const ::testing::TestParamInfo<Indexes>& info) {
                             return std::string(info.param == Indexes::kAll ? "WithIndexes" : "NoIndexes");
                         });

TEST_P(ParallelTpchTest, AllQueriesMatchSqlite) {
    int index_scans = 0;
    int count_columns = 0;
    for (const auto& q : tpch::Queries()) {
        SCOPED_TRACE(q.tag);
        test::CsvTable want;
        ASSERT_EQ(test::ReadSqliteAnswer(q.tag, &want), "");
        const auto columns = test::FindTpchColumns(q.tag);
        ASSERT_TRUE(columns.has_value());

        // Rows compare in order, so the order must be fixed.
        const bool ordered = q.sql.find("ORDER BY") != std::string::npos;
        ASSERT_TRUE(ordered || want.rows.size() == 1u) << "an unordered query with several rows";
        ASSERT_FALSE(want.rows.empty());

        // Each COUNT in the plan gives a BIGINT column.
        const auto plan = ParallelPlan(*db_, q.sql);
        bool index_scan = false;
        for (const PlanNode* node : Nodes(*plan)) {
            if (node->type == PlanNodeType::INDEX_SCAN) index_scan = true;
            if (node->type != PlanNodeType::AGGREGATE) continue;
            const auto& funcs = static_cast<const AggregatePlanNode*>(node)->aggregate_funcs;
            const uint32_t first = node->output_schema.GetColumnCount() - static_cast<uint32_t>(funcs.size());
            for (size_t i = 0; i < funcs.size(); ++i) {
                if (funcs[i] != Aggregate::Func::COUNT) continue;
                ++count_columns;
                EXPECT_EQ(node->output_schema.GetColumn(first + static_cast<uint32_t>(i)).type, TypeId::BIGINT) << "count " << i;
            }
        }
        if (index_scan) ++index_scans;

        for (const unsigned threads : {1u, 18u}) {
            SCOPED_TRACE(std::to_string(threads) + " threads");
            const QueryResult got = Run(q.sql, ExecutionMode::PARALLEL, threads);
            EXPECT_EQ(test::ColumnTypeDifference(got, columns->types), "");
            EXPECT_EQ(got.tuples.size(), want.rows.size());
            EXPECT_EQ(test::SqliteAnswerDifference(q.tag, got), "");
        }
    }
    // Only Q1 counts: its count_star.
    EXPECT_EQ(count_columns, 1);
    // With the indexes, some queries (Q10, Q14) read through one.
    if (GetParam() == Indexes::kAll) {
        EXPECT_GT(index_scans, 0);
    } else {
        EXPECT_EQ(index_scans, 0);
    }
}

TEST_P(ParallelTpchTest, ExactWhereTodayIsExact) {
    for (const auto& q : tpch::Queries()) {
        SCOPED_TRACE(q.tag);
        test::CsvTable want;
        ASSERT_EQ(test::ReadSqliteAnswer(q.tag, &want), "");
        const auto columns = test::FindTpchColumns(q.tag);
        ASSERT_TRUE(columns.has_value());
        const QueryResult got = Run(q.sql, ExecutionMode::PARALLEL);
        ASSERT_EQ(got.tuples.size(), want.rows.size());
        ASSERT_EQ(got.schema.GetColumnCount(), want.header.size());
        ASSERT_EQ(got.schema.GetColumnCount(), columns->types.size());
        for (size_t r = 0; r < want.rows.size(); ++r) {
            for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
                const Value x = got.tuples[r].GetValue(got.schema, c);
                const std::string& y = want.rows[r][c];
                // A COUNT is BIGINT here; SQLite writes every integer as plain digits.
                ASSERT_EQ(x.type_, columns->types[c]) << "row " << r << " col " << c;
                int64_t number = 0;
                switch (x.type_) {
                    case TypeId::DECIMAL:
                        break;
                    case TypeId::INTEGER:
                        ASSERT_TRUE(test::ParseAnswerInteger(y, &number)) << "row " << r << " col " << c << ": " << y;
                        EXPECT_EQ(x.integer_, number) << "row " << r << " col " << c;
                        break;
                    case TypeId::BIGINT:
                        ASSERT_TRUE(test::ParseAnswerInteger(y, &number)) << "row " << r << " col " << c << ": " << y;
                        EXPECT_EQ(x.bigint_, number) << "row " << r << " col " << c;
                        break;
                    case TypeId::DATE:
                        EXPECT_EQ(x.ToString(), y) << "row " << r << " col " << c;
                        break;
                    default:
                        EXPECT_EQ(x.varchar_, y) << "row " << r << " col " << c;
                        break;
                }
            }
        }
    }
}

TEST_P(ParallelTpchTest, Q1SumsAreExact) {
    // The exact sums of each (returnflag, linestatus) group, straight from the file.
    struct Sums {
        __int128 quantity{0};
        __int128 price{0};
        __int128 discount{0};
    };
    std::map<std::pair<std::string, std::string>, Sums> sums;
    std::ifstream in(data_dir_ + "lineitem.tbl");
    ASSERT_TRUE(in.good());
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string field;
        while (std::getline(ss, field, '|')) fields.push_back(field);
        ASSERT_GE(fields.size(), 11u);
        if (fields[10] > "1998-09-02") continue;
        Sums& s = sums[{fields[8], fields[9]}];
        s.quantity += Cents(fields[4]);
        s.price += Cents(fields[5]);
        s.discount += Cents(fields[6]);
    }
    ASSERT_EQ(sums.size(), 4u);

    const QueryResult got = Run(tpch::FindQuery("Q1")->sql, ExecutionMode::PARALLEL);
    ASSERT_EQ(got.tuples.size(), 4u);
    size_t r = 0;
    for (const auto& [key, s] : sums) {
        const Tuple& t = got.tuples[r++];
        ASSERT_EQ(t.GetValue(got.schema, 0).varchar_, key.first);
        ASSERT_EQ(t.GetValue(got.schema, 1).varchar_, key.second);
        // Bit for bit: the nearest double to each exact sum.
        EXPECT_EQ(t.GetValue(got.schema, 3).decimal_, parallel::DecimalToDouble(s.price, 2)) << key.first << key.second;
        EXPECT_EQ(t.GetValue(got.schema, 2).decimal_, parallel::DecimalToDouble(s.quantity, 2)) << key.first << key.second;
        EXPECT_EQ(t.GetValue(got.schema, 4).decimal_, parallel::DecimalToDouble(s.discount, 2)) << key.first << key.second;
    }
}

// The answer rule on hand-made results, so a broken comparator shows without TPC-H data.
class SqliteAnswerRuleTest : public ::testing::Test {
protected:
    // One row of the hand-made result: every kind the rule knows.
    struct HandRow {
        std::string flag;
        int64_t n;
        std::string date;
        double money;
        double ratio;
        int32_t k;
    };

    // Column 4 is the double; column 3 is money.
    const std::vector<uint32_t> doubles_{4};

    // The CSV SQLite would write for rows_: CRLF lines, a quoted field, shortest floats.
    const std::string csv_ =
        "flag,n,d,money,ratio,k\r\n"
        "A,7,1995-03-11,378211.32519999996,15.48654581228407,0\r\n"
        "\"B, \"\"quoted\"\"\",-3,1994-01-01,-272.14,0.5,1\r\n";
    const std::vector<HandRow> rows_ = {
        {"A", 7, "1995-03-11", 378211.3252, 15.48654581228407, 0},
        {"B, \"quoted\"", -3, "1994-01-01", -272.14, 0.5, 1},
    };

    // A result holding rows, typed as the parallel executor types them.
    static QueryResult Result(const std::vector<HandRow>& rows) {
        const Schema schema({Column("flag", TypeId::VARCHAR), Column("n", TypeId::BIGINT), Column("d", TypeId::DATE),
                             Column("money", TypeId::DECIMAL), Column("ratio", TypeId::DECIMAL), Column("k", TypeId::INTEGER)});
        std::vector<Tuple> tuples;
        for (const HandRow& r : rows) {
            tuples.emplace_back(std::vector<Value>{Value(r.flag), Value(r.n), Value::FromString(TypeId::DATE, r.date), Value(r.money),
                                                   Value(r.ratio), Value(r.k)},
                                schema);
        }
        return QueryResult{schema, std::move(tuples), {}};
    }

    // csv_ parsed; fails the test if it doesn't parse.
    test::CsvTable Answer() const {
        test::CsvTable table;
        EXPECT_EQ(test::ParseCsv(csv_, &table), "");
        return table;
    }

    // How rows differ from the answer, in order or as multisets.
    std::string Diff(const std::vector<HandRow>& rows, bool ordered = true) const {
        return test::AnswerDifference(Result(rows), Answer(), doubles_, ordered);
    }
};

TEST_F(SqliteAnswerRuleTest, ParsesQuotedFields) {
    const test::CsvTable table = Answer();
    ASSERT_EQ(table.header.size(), 6u);
    ASSERT_EQ(table.rows.size(), 2u);
    EXPECT_EQ(table.rows[0][3], "378211.32519999996");
    EXPECT_EQ(table.rows[1][0], "B, \"quoted\"");

    // LF lines and a line break inside quotes parse too; blank lines are skipped.
    test::CsvTable lf;
    ASSERT_EQ(test::ParseCsv("a,b\n\"x\ny\",2\n\n", &lf), "");
    ASSERT_EQ(lf.rows.size(), 1u);
    EXPECT_EQ(lf.rows[0][0], "x\ny");
    EXPECT_EQ(lf.rows[0][1], "2");

    test::CsvTable bad;
    EXPECT_NE(test::ParseCsv("a,b\n\"open,2\n", &bad), "");
    EXPECT_NE(test::ParseCsv("a,b\n1,2,3\n", &bad), "");
    EXPECT_NE(test::ParseCsv("a,b\n\"x\"y,2\n", &bad), "");
    EXPECT_NE(test::ParseCsv("", &bad), "");
}

TEST_F(SqliteAnswerRuleTest, MatchingRowsPass) {
    EXPECT_EQ(Diff(rows_), "");
    EXPECT_EQ(Diff(rows_, false), "");
}

TEST_F(SqliteAnswerRuleTest, MoneyOffByOneCentFails) {
    auto rows = rows_;
    rows[1].money = -272.15;
    EXPECT_NE(Diff(rows), "");
    rows[1].money = -272.13;
    EXPECT_NE(Diff(rows), "");
    // Under half a cent either way still agrees.
    rows[1].money = -272.144;
    EXPECT_EQ(Diff(rows), "");
    rows[1].money = -272.136;
    EXPECT_EQ(Diff(rows), "");
}

TEST_F(SqliteAnswerRuleTest, DoubleWithinOneMillionthRelative) {
    auto rows = rows_;
    rows[0].ratio = 15.48654581228407 * (1 + 5e-7);
    EXPECT_EQ(Diff(rows), "");
    rows[0].ratio = 15.48654581228407 * (1 + 2e-6);
    EXPECT_NE(Diff(rows), "");
}

TEST_F(SqliteAnswerRuleTest, ExactCellChangedFails) {
    auto flag = rows_;
    flag[0].flag = "a";
    EXPECT_NE(Diff(flag), "");
    auto big = rows_;
    big[1].n = -4;
    EXPECT_NE(Diff(big), "");
    auto date = rows_;
    date[0].date = "1995-03-12";
    EXPECT_NE(Diff(date), "");
    auto integer = rows_;
    integer[1].k = 2;
    EXPECT_NE(Diff(integer), "");
    // Exact cells stay exact as multisets too.
    EXPECT_NE(Diff(flag, false), "");
}

TEST_F(SqliteAnswerRuleTest, SwappedRowsFailOnlyWhenOrdered) {
    const std::vector<HandRow> swapped = {rows_[1], rows_[0]};
    EXPECT_NE(Diff(swapped, true), "");
    EXPECT_EQ(Diff(swapped, false), "");
}

TEST_F(SqliteAnswerRuleTest, WrongRowOrColumnCountFails) {
    EXPECT_NE(Diff({rows_[0]}), "");
    EXPECT_NE(Diff({rows_[0], rows_[1], rows_[1]}, false), "");
    test::CsvTable wide;
    ASSERT_EQ(test::ParseCsv("flag,n,d,money,ratio,k,extra\r\nA,7,1995-03-11,1.0,1.0,0,x\r\nB,-3,1994-01-01,1.0,1.0,1,y\r\n", &wide), "");
    EXPECT_NE(test::AnswerDifference(Result(rows_), wide, doubles_, true), "");
}

TEST_F(SqliteAnswerRuleTest, MissingAnswerFileFails) {
    const std::string dir = (std::filesystem::temp_directory_path() / ("shilmandb_no_answers_" + std::to_string(::getpid()))).string();
    ASSERT_FALSE(std::filesystem::exists(dir));
    test::CsvTable table;
    const std::string read = test::ReadSqliteAnswer("Q1", &table, dir);
    EXPECT_NE(read.find(test::SqliteAnswerPath("Q1", dir)), std::string::npos) << read;
    const std::string diff = test::SqliteAnswerDifference("Q1", Result(rows_), dir);
    EXPECT_NE(diff.find(test::SqliteAnswerPath("Q1", dir)), std::string::npos) << diff;
    // A query with no committed answer fails too.
    EXPECT_NE(test::SqliteAnswerDifference("Q2", Result(rows_)), "");
}

}  // namespace
}  // namespace shilmandb
