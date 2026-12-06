#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "buffer/buffer_pool_manager.hpp"
#include "catalog/catalog.hpp"
#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"
#include "reference/reference.hpp"

namespace shilmandb {
namespace {

constexpr uint32_t kRows = 200000;  // four row groups: three full, one of 3,392 rows
constexpr size_t kGroups = 4;

// One column of every storage type, a to k.
Schema AllTypes() {
    return Schema({Column("a", ColumnType::Integer()), Column("b", ColumnType::Numeric(15, 2)),
                   Column("c", ColumnType::SmallInt()), Column("d", ColumnType::BigInt()),
                   Column("e", ColumnType::Boolean()), Column("f", ColumnType::Double()),
                   Column("g", ColumnType::Date()), Column("h", ColumnType::Timestamp()),
                   Column("i", ColumnType::Varchar(12)), Column("j", ColumnType::Text()),
                   Column("k", ColumnType::Numeric(25, 3))});
}

// Row r of the table: a is r, so each row group holds one stretch.
std::string AllTypesLine(uint32_t r) {
    static const char* const kWords[] = {"alpha", "beta", "", "gamma delta", "épée"};
    const uint32_t money = (r * 7919u) % 1000000u;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%u|%s%u.%02u|%u|%lld|%s|%.2f|%04u-%02u-%02u|%04u-%02u-%02u %02u:%02u:%02u%s|%s|row-%u%s|%s%u000000000000.%03u\n",
                  r, r % 3 == 0 ? "-" : "", money / 100, money % 100, r % 1000,
                  static_cast<long long>(r) * 1000003LL - 50000000000LL, r % 2 ? "t" : "f", r / 4.0 - 1000.5,
                  1992 + r % 7, 1 + r % 12, 1 + r % 28,
                  2000 + r % 20, 1 + r % 12, 1 + r % 28, r % 24, r % 60, (r / 60) % 60,
                  r % 5 == 0 ? ".123456" : "", kWords[r % 5], r, r % 7 == 0 ? " ünï" : "",
                  r % 4 == 1 ? "-" : "", r, r % 1000);
    return buf;
}

// Runs fn and returns what it threw, or "" if it didn't throw.
template <typename Fn>
std::string ErrorOf(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

// Columnar storage on two threads.
LoadOptions Columnar() {
    LoadOptions options;
    options.storage = StorageKind::COLUMNAR;
    options.threads = 2;
    return options;
}

// A result row: its non-decimal cells as text and its decimals as numbers.
struct Row {
    std::vector<std::string> text;
    std::vector<double> decimals;

    bool operator<(const Row& o) const { return text != o.text ? text < o.text : decimals < o.decimals; }
};

// Row i of a result, split into text cells and decimals.
Row RowOf(const QueryResult& r, size_t i) {
    Row row;
    for (uint32_t c = 0; c < r.schema.GetColumnCount(); ++c) {
        const Value v = r.tuples[i].GetValue(r.schema, c);
        if (v.type_ == TypeId::DECIMAL) {
            row.decimals.push_back(v.decimal_);
        } else {
            row.text.push_back(v.ToString());
        }
    }
    return row;
}

// Exact text cells, decimals within SameResult's 1e-6 relative.
bool SameRow(const Row& x, const Row& y) {
    if (x.text != y.text || x.decimals.size() != y.decimals.size()) return false;
    for (size_t d = 0; d < x.decimals.size(); ++d) {
        const double a = x.decimals[d];
        const double b = y.decimals[d];
        if (std::abs(a - b) > 1e-6 * std::max({1.0, std::abs(a), std::abs(b)})) return false;
    }
    return true;
}

// A row as one line of text, for failure messages.
std::string Describe(const Row& row) {
    std::string out;
    for (const auto& t : row.text) out += t + " | ";
    for (double d : row.decimals) out += std::to_string(d) + " | ";
    return out;
}

// Every row of a result, sorted so results compare as multisets.
std::vector<Row> SortedRows(const QueryResult& r) {
    std::vector<Row> rows;
    rows.reserve(r.tuples.size());
    for (size_t i = 0; i < r.tuples.size(); ++i) rows.push_back(RowOf(r, i));
    std::sort(rows.begin(), rows.end());
    return rows;
}

// How got and want first differ as multisets of rows, or "" when they match.
// counts marks want's COUNT columns, which got must have as BIGINT where want has INTEGER.
std::string Difference(const QueryResult& got, const QueryResult& want, const std::vector<bool>& counts = {}) {
    if (got.schema.GetColumnCount() != want.schema.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < got.schema.GetColumnCount(); ++c) {
        const TypeId today = want.schema.GetColumn(c).type;
        const bool count = c < counts.size() && counts[c];
        if (count && today != TypeId::INTEGER) return "column " + std::to_string(c) + " is a COUNT but not INTEGER today";
        if (got.schema.GetColumn(c).type != (count ? TypeId::BIGINT : today)) return "column " + std::to_string(c) + " has another type";
    }
    if (got.tuples.size() != want.tuples.size()) {
        return std::to_string(got.tuples.size()) + " rows, expected " + std::to_string(want.tuples.size());
    }
    const std::vector<Row> x = SortedRows(got);
    const std::vector<Row> y = SortedRows(want);
    for (size_t i = 0; i < x.size(); ++i) {
        if (!SameRow(x[i], y[i])) return "row " + std::to_string(i) + ": got " + Describe(x[i]) + "expected " + Describe(y[i]);
    }
    return "";
}

// a, then the bit patterns of decimals b and f, sorted by a.
std::vector<std::array<uint64_t, 3>> PassThroughBits(const QueryResult& r) {
    std::vector<std::array<uint64_t, 3>> rows;
    rows.reserve(r.tuples.size());
    for (const Tuple& t : r.tuples) {
        std::array<uint64_t, 3> row{};
        row[0] = static_cast<uint64_t>(t.GetValue(r.schema, 0).integer_);
        const double b = t.GetValue(r.schema, 1).decimal_;
        const double f = t.GetValue(r.schema, 2).decimal_;
        std::memcpy(&row[1], &b, sizeof(b));
        std::memcpy(&row[2], &f, sizeof(f));
        rows.push_back(row);
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

class ParallelBasicTest : public ::testing::Test {
protected:
    std::string db_file_;
    std::vector<std::string> tbl_files_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        db_file_ = TempPath(".db");
        std::filesystem::remove(db_file_);

        std::string text;
        text.reserve(static_cast<size_t>(kRows) * 140);
        for (uint32_t r = 0; r < kRows; ++r) text += AllTypesLine(r);

        db_ = std::make_unique<Database>(db_file_);
        db_->LoadTable("t", AllTypes(), WriteTbl("t", text), Columnar());
        ASSERT_EQ(db_->GetCatalog()->GetTable("t")->columnar->RowGroupCount(), kGroups);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(db_file_);
        for (const auto& f : tbl_files_) std::filesystem::remove(f);
    }

    // A temp path unique to this process.
    static std::string TempPath(const std::string& suffix) {
        return (std::filesystem::temp_directory_path() /
                ("shilmandb_parallel_basic_test_" + std::to_string(::getpid()) + suffix)).string();
    }

    // Writes text to a per-test .tbl file and returns its path.
    std::string WriteTbl(const std::string& what, const std::string& text) {
        const std::string path = TempPath("_" + what + ".tbl");
        std::ofstream(path, std::ios::binary) << text;
        tbl_files_.push_back(path);
        return path;
    }

    // Runs sql in the given mode; threads matters only for PARALLEL.
    QueryResult Run(const std::string& sql, ExecutionMode mode, unsigned threads = 1) {
        QueryOptions options;
        options.mode = mode;
        options.threads = threads;
        return db_->ExecuteSQL(sql, options);
    }

    // The plan ExecuteSQL would run for sql in this mode.
    std::unique_ptr<PlanNode> PlanFor(const std::string& sql, ExecutionMode mode) {
        Parser parser(sql);
        auto stmt = parser.Parse();
        QueryOptions options;
        options.mode = mode;
        Planner planner = db_->MakePlanner(options);
        return planner.Plan(std::move(*stmt));
    }

    // Runs sql through the reference.
    QueryResult Reference(const std::string& sql) { return reference::RunQuery(*db_, sql); }

    // sql's COUNT columns in the reference's plan, which parallel plans type BIGINT.
    std::vector<bool> Counts(const std::string& sql) { return test::CountColumns(*reference::Plan(*db_, sql).plan); }

    // Pages of the listed columns of t in row groups [from, to).
    uint64_t PagesOf(const std::vector<uint32_t>& columns, size_t from, size_t to) {
        const auto& meta = db_->GetCatalog()->GetTable("t")->columnar->Meta();
        uint64_t pages = 0;
        for (size_t g = from; g < to; ++g) {
            for (uint32_t c : columns) pages += meta.row_groups[g].chunks[c].page_count;
        }
        return pages;
    }
};

TEST_F(ParallelBasicTest, ScanProjectFilterLimit) {
    const std::string sql = "SELECT a, b * 2 FROM t WHERE c < 100";
    const QueryResult want = Reference(sql);
    ASSERT_EQ(want.tuples.size(), 20000u);
    const QueryResult got = Run(sql, ExecutionMode::PARALLEL);
    EXPECT_EQ(Difference(got, want), "");
    EXPECT_EQ(Difference(Run(sql, ExecutionMode::PARALLEL, 3), want), "");

    // Every storage type passes through to the result as today's scan gives it.
    const std::string all = "SELECT * FROM t WHERE c < 100";
    EXPECT_EQ(Difference(Run(all, ExecutionMode::PARALLEL), Reference(all)), "");

    // A scan that hands up no column still counts its rows.
    const QueryResult constant = Run("SELECT 7 FROM t", ExecutionMode::PARALLEL);
    ASSERT_EQ(constant.tuples.size(), kRows);
    EXPECT_EQ(constant.tuples[0].GetValue(constant.schema, 0).integer_, 7);
    EXPECT_EQ(constant.tuples[kRows - 1].GetValue(constant.schema, 0).integer_, 7);

    // Computed values of each kind.
    const std::string computed = "SELECT a, k + b, f * 2, d - 1, -c, i, j FROM t WHERE c < 100 AND i <> 'beta'";
    EXPECT_EQ(Difference(Run(computed, ExecutionMode::PARALLEL), Reference(computed)), "");

    // A LIMIT gives 7 rows of the full answer, reading only the first group.
    std::map<std::string, Row> full;
    for (size_t i = 0; i < got.tuples.size(); ++i) {
        const Row row = RowOf(got, i);
        full.emplace(row.text[0], row);
    }
    auto* bpm = db_->GetBufferPoolManager();
    bpm->DropAllPages();
    bpm->ResetStats();
    const QueryResult limited = Run(sql + " LIMIT 7", ExecutionMode::PARALLEL);
    ASSERT_EQ(limited.tuples.size(), 7u);
    EXPECT_LE(bpm->GetMissCount(), PagesOf({0, 1, 2}, 0, 1));
    EXPECT_GT(bpm->GetMissCount(), 0u);
    std::vector<std::string> keys;
    for (size_t i = 0; i < limited.tuples.size(); ++i) {
        const Row row = RowOf(limited, i);
        auto it = full.find(row.text[0]);
        ASSERT_NE(it, full.end()) << Describe(row);
        EXPECT_TRUE(SameRow(row, it->second)) << Describe(row);
        keys.push_back(row.text[0]);
    }
    std::sort(keys.begin(), keys.end());
    EXPECT_EQ(std::unique(keys.begin(), keys.end()), keys.end()) << "a row came back twice";

    EXPECT_TRUE(Run(sql + " LIMIT 0", ExecutionMode::PARALLEL).tuples.empty());
}

TEST_F(ParallelBasicTest, SkipsRowGroupsByZoneMap) {
    auto* bpm = db_->GetBufferPoolManager();
    bpm->DropAllPages();
    bpm->ResetStats();
    const QueryResult third = Run("SELECT a FROM t WHERE a >= 131072 AND a < 196608", ExecutionMode::PARALLEL);
    EXPECT_EQ(third.tuples.size(), 65536u);
    EXPECT_EQ(bpm->GetMissCount(), PagesOf({0}, 2, 3));

    // No group may match, so no page is read.
    bpm->DropAllPages();
    bpm->ResetStats();
    EXPECT_TRUE(Run("SELECT a FROM t WHERE a > 200000", ExecutionMode::PARALLEL).tuples.empty());
    EXPECT_EQ(bpm->GetMissCount(), 0u);
}

TEST_F(ParallelBasicTest, PassThroughValuesAreBitIdentical) {
    // NUMERIC(15,2) and DOUBLE leave exactly as today's scan gives them, bit for bit.
    const std::string sql = "SELECT a, b, f FROM t";
    const QueryResult got = Run(sql, ExecutionMode::PARALLEL);
    const QueryResult want = Reference(sql);
    ASSERT_EQ(got.schema.GetColumn(1).type, TypeId::DECIMAL);
    ASSERT_EQ(got.schema.GetColumn(2).type, TypeId::DECIMAL);
    const auto x = PassThroughBits(got);
    const auto y = PassThroughBits(want);
    ASSERT_EQ(x.size(), static_cast<size_t>(kRows));
    ASSERT_EQ(y.size(), static_cast<size_t>(kRows));
    for (size_t i = 0; i < x.size(); ++i) {
        ASSERT_EQ(x[i], y[i]) << "row with a = " << x[i][0];
    }
}

TEST_F(ParallelBasicTest, FilterKeepsNothingInSomeBatches) {
    // a + 0 is no plain column, so no zone map can skip a group.
    auto* bpm = db_->GetBufferPoolManager();
    bpm->DropAllPages();
    bpm->ResetStats();
    const std::string none = "SELECT a, c, i FROM t WHERE a + 0 > 300000";
    const QueryResult empty = Run(none, ExecutionMode::PARALLEL);
    EXPECT_TRUE(empty.tuples.empty());
    EXPECT_GE(bpm->GetMissCount(), PagesOf({0}, 0, kGroups));
    EXPECT_EQ(Difference(empty, Reference(none)), "");

    // Rows that span two groups; every other batch keeps none.
    const std::string some = "SELECT a, c, i FROM t WHERE a + 0 >= 131000 AND a + 0 < 133000";
    const QueryResult got = Run(some, ExecutionMode::PARALLEL);
    EXPECT_EQ(got.tuples.size(), 2000u);
    EXPECT_EQ(Difference(got, Reference(some)), "");
}

// A WHERE term naming no column filters one table too, as it does a join.
TEST_F(ParallelBasicTest, ColumnFreeWhereOnOneTable) {
    for (const unsigned threads : {1u, 3u}) {
        EXPECT_TRUE(Run("SELECT a FROM t WHERE 1 = 0", ExecutionMode::PARALLEL, threads).tuples.empty()) << threads;
        EXPECT_EQ(Run("SELECT a FROM t WHERE 1 = 1", ExecutionMode::PARALLEL, threads).tuples.size(), kRows) << threads;
        EXPECT_TRUE(Run("SELECT a, i FROM t WHERE c < 100 AND 2 < 1", ExecutionMode::PARALLEL, threads).tuples.empty()) << threads;
        EXPECT_EQ(Run("SELECT a, i FROM t WHERE c < 100 AND 1 < 2", ExecutionMode::PARALLEL, threads).tuples.size(), 20000u) << threads;
        EXPECT_TRUE(Run("SELECT 7 FROM t WHERE 1 = 0", ExecutionMode::PARALLEL, threads).tuples.empty()) << threads;

        const QueryResult counted = Run("SELECT COUNT(*) FROM t WHERE 1 = 0", ExecutionMode::PARALLEL, threads);
        ASSERT_EQ(counted.tuples.size(), 1u) << threads;
        EXPECT_EQ(counted.tuples[0].GetValue(counted.schema, 0).bigint_, 0) << threads;
    }

    // A term with columns only inside a CASE filters too.
    const std::string in_case = "SELECT a FROM t WHERE CASE WHEN a < 10 THEN 1 ELSE 0 END = 1";
    EXPECT_EQ(Run(in_case, ExecutionMode::PARALLEL, 3).tuples.size(), 10u);

    // An unknown column is refused by name resolution, with Postgres's text; it's never dropped.
    EXPECT_EQ(ErrorOf([&] { (void)Run("SELECT a FROM t WHERE nosuch = 5", ExecutionMode::PARALLEL); }), "column \"nosuch\" does not exist");

    // The reference plans the same filter.
    for (const std::string& sql : {std::string("SELECT a FROM t WHERE 1 = 0"), std::string("SELECT a, i FROM t WHERE c < 100 AND 1 < 2"), in_case}) {
        EXPECT_EQ(Difference(Run(sql, ExecutionMode::PARALLEL), Reference(sql)), "") << sql;
    }

    // Terms with a NULL literal fold to NULL, so the database's plan reads no table:
    // its FROM is rows of constants, under what still reads a column.
    // The reference's planner keeps them as the filter on top, never dropped.
    struct Kept {
        std::string sql;
        std::string predicate;  // the reference's filter on top
        bool column_filter;     // the database's plan keeps a filter reading a column
    };
    const std::vector<Kept> kept = {
        {"SELECT a FROM t WHERE 1 IN (2, NULL)", "((INTEGER:1 = INTEGER:2) OR (INTEGER:1 = NULL))", false},
        {"SELECT a FROM t WHERE NOT (1 = NULL)", "NOT((INTEGER:1 = NULL))", false},
        {"SELECT a FROM t WHERE c > 1 AND NULL = NULL", "(NULL = NULL)", true},
    };
    for (const auto& k : kept) {
        EXPECT_TRUE(Run(k.sql, ExecutionMode::PARALLEL).tuples.empty()) << k.sql;
        const auto plan = PlanFor(k.sql, ExecutionMode::PARALLEL);
        ASSERT_EQ(plan->type, PlanNodeType::PROJECTION) << k.sql;
        const PlanNode* below = plan->children[0].get();
        if (k.column_filter) {
            ASSERT_EQ(below->type, PlanNodeType::FILTER) << k.sql;
            EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode&>(*below).predicate.get()), "(c@2 > INTEGER:1)") << k.sql;
            below = below->children[0].get();
        }
        ASSERT_EQ(below->type, PlanNodeType::VALUES) << k.sql;
        EXPECT_TRUE(static_cast<const ValuesPlanNode&>(*below).rows.empty()) << k.sql;

        Planner bare(db_->GetCatalog());
        const auto reference = bare.Plan(std::move(*Parser(k.sql).Parse()));
        ASSERT_EQ(reference->children[0]->type, PlanNodeType::FILTER) << k.sql;
        EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode&>(*reference->children[0]).predicate.get()), k.predicate) << k.sql;
    }
}

TEST_F(ParallelBasicTest, IndexScanReadsTheIndexRange) {
    (void)db_->GetCatalog()->CreateIndex("t_a", "t", "a");
    (void)db_->GetCatalog()->CreateIndex("t_g", "t", "g");
    (void)db_->GetCatalog()->CreateIndex("t_d", "t", "d");
    // A negative entry cost makes any usable index win,
    // so every case plans its index scan.
    db_->SetColumnarScanCosts(ColumnarScanCosts{0.0, 0.0, -1.0, 0.0});
    struct Case {
        std::string sql;
        bool low;
        bool high;
        size_t rows;
    };
    // Group 1 holds a = 65536 .. 131071, group 2 starts at 131072.
    const std::vector<Case> cases = {
        {"SELECT a, i FROM t WHERE a >= 199990", true, false, 10},
        {"SELECT a, i FROM t WHERE a <= 9", false, true, 10},
        {"SELECT a, k FROM t WHERE a >= 70000 AND a <= 70020", true, true, 21},
        {"SELECT c, j FROM t WHERE a >= 131060 AND a <= 131080", true, true, 21},  // the key isn't read above
        {"SELECT a FROM t WHERE a = 5", true, true, 1},
        {"SELECT a, b FROM t WHERE a > 199990", true, false, 9},  // the strict bound stays in a filter above
        {"SELECT a FROM t WHERE a >= 10 AND a <= 5", true, true, 0},
        {"SELECT a, g FROM t WHERE g >= '1998-11-01' AND g <= '1998-12-31'", true, true, 4761},  // a DATE key
        {"SELECT a, d FROM t WHERE d >= 150000 AND d <= 2150006", true, true, 3},  // a BIGINT key: a = 50000 .. 50002
        {"SELECT COUNT(*) FROM t WHERE a >= 199990", true, false, 1},  // hands up no column
        {"SELECT COUNT(*) FROM t WHERE d >= 150000 AND d <= 2150006", true, true, 1},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.sql);
        // The reference's plan and the parallel executor's.
        std::vector<std::unique_ptr<PlanNode>> plans;
        plans.push_back(reference::Plan(*db_, c.sql).plan);
        plans.push_back(PlanFor(c.sql, ExecutionMode::PARALLEL));
        for (const auto& plan : plans) {
            const IndexScanPlanNode* scan = nullptr;
            std::vector<const PlanNode*> stack{plan.get()};
            while (!stack.empty()) {
                const PlanNode* node = stack.back();
                stack.pop_back();
                if (node->type == PlanNodeType::INDEX_SCAN) scan = static_cast<const IndexScanPlanNode*>(node);
                for (const auto& child : node->children) stack.push_back(child.get());
            }
            ASSERT_NE(scan, nullptr) << "no index scan planned";
            EXPECT_EQ(scan->low_key.has_value(), c.low);
            EXPECT_EQ(scan->high_key.has_value(), c.high);
        }
        const QueryResult want = Reference(c.sql);
        EXPECT_EQ(want.tuples.size(), c.rows);
        EXPECT_EQ(Difference(Run(c.sql, ExecutionMode::PARALLEL), want, Counts(c.sql)), "");
    }
    // The counts themselves, so both modes can't be wrong the same way.
    const QueryResult count = Run("SELECT COUNT(*) FROM t WHERE d >= 150000 AND d <= 2150006", ExecutionMode::PARALLEL);
    EXPECT_EQ(count.tuples[0].GetValue(count.schema, 0).bigint_, 3);
    const QueryResult tail = Run("SELECT COUNT(*) FROM t WHERE a >= 199990", ExecutionMode::PARALLEL);
    EXPECT_EQ(tail.tuples[0].GetValue(tail.schema, 0).bigint_, 10);
}

TEST_F(ParallelBasicTest, IntendedDifferenceIntegerBigintCaseIsBigint) {
    // A CASE with an INTEGER and a BIGINT result is BIGINT for every row. Today's
    // executor keeps each row's own branch type, so its INTEGER rows come back as
    // garbage; the new mode gives the right values.
    for (const std::string then : {"a", "7"}) {
        SCOPED_TRACE(then);
        const std::string sql = "SELECT a, c, d, CASE WHEN c < 500 THEN " + then + " ELSE d END FROM t WHERE a < 2000";
        const QueryResult got = Run(sql, ExecutionMode::PARALLEL);
        ASSERT_EQ(got.tuples.size(), 2000u);
        ASSERT_EQ(got.schema.GetColumn(3).type, TypeId::BIGINT);
        for (const Tuple& row : got.tuples) {
            const int32_t a = row.GetValue(got.schema, 0).integer_;
            const int64_t want = row.GetValue(got.schema, 1).integer_ < 500 ? (then == "a" ? a : 7) : row.GetValue(got.schema, 2).bigint_;
            ASSERT_EQ(row.GetValue(got.schema, 3).bigint_, want) << "a = " << a;
        }
    }
}

// SELECT * lists columns in FROM order, Postgres's, whatever order the joins run in.
// The reference's cross-product pricing starts with ja and jb; parallel planning counts
// the keys and starts with jb and jc. Before names resolved, * followed each join order.
TEST_F(ParallelBasicTest, SelectStarJoinColumnsInFromOrder) {
    std::string ja;
    std::string jb;
    std::string jc;
    for (int r = 0; r < 10; ++r) ja += "1|ja" + std::to_string(r) + "\n";
    for (int r = 0; r < 1000; ++r) jb += "1|" + std::to_string(r) + "\n";
    for (int r = 0; r < 100; ++r) jc += std::to_string(r * 10) + "|jc" + std::to_string(r) + "\n";
    db_->LoadTable("ja", Schema({Column("ja_k", ColumnType::Integer()), Column("ja_v", ColumnType::Text())}), WriteTbl("ja", ja), Columnar());
    db_->LoadTable("jb", Schema({Column("jb_k", ColumnType::Integer()), Column("jb_s", ColumnType::Integer())}), WriteTbl("jb", jb), Columnar());
    db_->LoadTable("jc", Schema({Column("jc_s", ColumnType::Integer()), Column("jc_v", ColumnType::Text())}), WriteTbl("jc", jc), Columnar());

    const std::string sql = "SELECT * FROM ja, jb, jc WHERE ja_k = jb_k AND jb_s = jc_s";
    const QueryResult want = Reference(sql);
    const QueryResult got = Run(sql, ExecutionMode::PARALLEL);
    ASSERT_EQ(want.tuples.size(), 1000u);

    const auto names = [](const Schema& s) {
        std::vector<std::string> out;
        for (const auto& c : s.GetColumns()) out.push_back(c.name);
        return out;
    };
    const std::vector<std::string> from_order = {"ja_k", "ja_v", "jb_k", "jb_s", "jc_s", "jc_v"};
    EXPECT_EQ(names(got.schema), from_order);
    EXPECT_EQ(names(want.schema), from_order);
    EXPECT_NE(db_->ExplainJoinOrder(sql).order, reference::Plan(*db_, sql).join.order);
    EXPECT_EQ(Difference(got, want), "");
}

TEST_F(ParallelBasicTest, NullsRead) {
    LoadOptions options = Columnar();
    options.null_text = "";
    const Schema schema({Column("x", ColumnType::Integer(), true), Column("y", ColumnType::Integer())});
    db_->LoadTable("n", schema, WriteTbl("n", "1|5\n|6\n3|7\n"), options);

    // x as its cells, NULL as "NULL", in the order the query gives.
    const auto xs = [](const QueryResult& r) {
        std::vector<std::string> out;
        for (const Tuple& t : r.tuples) out.push_back(t.IsNull(0) ? "NULL" : std::to_string(t.GetValue(r.schema, 0).integer_));
        return out;
    };
    for (unsigned threads : {1u, 4u}) {
        SCOPED_TRACE(threads);
        EXPECT_EQ(xs(Run("SELECT x FROM n ORDER BY x", ExecutionMode::PARALLEL, threads)), (std::vector<std::string>{"1", "3", "NULL"}));
        EXPECT_EQ(xs(Run("SELECT x FROM n ORDER BY x DESC", ExecutionMode::PARALLEL, threads)), (std::vector<std::string>{"NULL", "3", "1"}));
        EXPECT_EQ(Run("SELECT x, y FROM n WHERE x > 0", ExecutionMode::PARALLEL, threads).tuples.size(), 2u);
        EXPECT_EQ(Run("SELECT x, y FROM n WHERE NOT (x > 1)", ExecutionMode::PARALLEL, threads).tuples.size(), 1u);
        const QueryResult null_row = Run("SELECT y FROM n WHERE x IS NULL", ExecutionMode::PARALLEL, threads);
        ASSERT_EQ(null_row.tuples.size(), 1u);
        EXPECT_EQ(null_row.tuples[0].GetValue(null_row.schema, 0).integer_, 6);

        const QueryResult agg = Run("SELECT SUM(x), COUNT(x), COUNT(*), MIN(x), MAX(x), AVG(x) FROM n", ExecutionMode::PARALLEL, threads);
        ASSERT_EQ(agg.tuples.size(), 1u);
        const Tuple& a = agg.tuples[0];
        EXPECT_DOUBLE_EQ(a.GetValue(agg.schema, 0).decimal_, 4.0);
        EXPECT_EQ(a.GetValue(agg.schema, 1).bigint_, 2);
        EXPECT_EQ(a.GetValue(agg.schema, 2).bigint_, 3);
        EXPECT_EQ(a.GetValue(agg.schema, 3).integer_, 1);
        EXPECT_EQ(a.GetValue(agg.schema, 4).integer_, 3);
        EXPECT_DOUBLE_EQ(a.GetValue(agg.schema, 5).decimal_, 2.0);
    }
    EXPECT_NO_THROW(db_->GetBufferPoolManager()->DropAllPages());
}

TEST_F(ParallelBasicTest, ErrorLeavesNothingPinned) {
    // a reaches 150000 in the third row group, after two groups ran.
    const std::string sql = "SELECT 10 / (a - 150000) FROM t";
    EXPECT_EQ(ErrorOf([&] { (void)Reference(sql); }), "Division by zero");
    EXPECT_EQ(ErrorOf([&] { (void)Run(sql, ExecutionMode::PARALLEL); }), "Division by zero");

    auto* bpm = db_->GetBufferPoolManager();
    EXPECT_NO_THROW(bpm->DropAllPages());
    const std::string next = "SELECT a FROM t WHERE a < 10";
    EXPECT_EQ(Run(next, ExecutionMode::PARALLEL).tuples.size(), 10u);
    EXPECT_EQ(Reference(next).tuples.size(), 10u);
}

TEST_F(ParallelBasicTest, AnalyzeFillsTheProfile) {
    QueryOptions options;
    options.mode = ExecutionMode::PARALLEL;
    options.threads = 1;
    options.analyze = true;
    const QueryResult r = db_->ExecuteSQL("SELECT a FROM t WHERE a < 10", options);
    EXPECT_EQ(r.tuples.size(), 10u);
    // The filter runs inside the scan, so its own time is zero; the scan
    // reports the rows of the one row group whose min and max allow a match.
    ASSERT_EQ(r.profile.operators.size(), 3u);
    EXPECT_EQ(r.profile.operators[0].name, "Projection");
    EXPECT_EQ(r.profile.operators[1].name, "Filter");
    EXPECT_EQ(r.profile.operators[2].name, "SeqScan t");
    EXPECT_EQ(r.profile.operators[0].rows, 10u);
    EXPECT_EQ(r.profile.operators[1].rows, 10u);
    EXPECT_EQ(r.profile.operators[2].rows, 65536u);
    EXPECT_EQ(r.profile.operators[1].self_ms, 0.0);
    EXPECT_EQ(r.profile.scan_rows, std::vector<uint64_t>{10});
    EXPECT_EQ(r.profile.step_rows, std::vector<uint64_t>{10});
    EXPECT_EQ(r.profile.join.tables, std::vector<std::string>{"t"});
    EXPECT_EQ(r.profile.join.source, JoinOrderSource::SINGLE_TABLE);
}

const std::string kNeverLoaded = "table 'n' was created but never loaded";

// A loaded table k, and a table n that CreateTable registered with no storage.
class ParallelNoStorageTest : public ::testing::Test {
protected:
    std::string base_ = (std::filesystem::temp_directory_path() /
                         ("shilmandb_parallel_no_storage_test_" + std::to_string(::getpid())))
                            .string();
    std::unique_ptr<Database> db_;

    void SetUp() override {
        std::filesystem::remove(base_ + ".db");
        {
            std::ofstream f(base_ + ".tbl", std::ios::binary);
            for (int r = 0; r < 1000; ++r) f << r << "|" << r % 10 << "\n";
        }
        db_ = std::make_unique<Database>(base_ + ".db", 64);
        db_->LoadTable("k", Schema({Column("ka", ColumnType::Integer()), Column("kb", ColumnType::Integer())}), base_ + ".tbl", Columnar());
        ASSERT_NE(db_->GetCatalog()->CreateTable("n", Schema({Column("na", TypeId::INTEGER), Column("nb", TypeId::INTEGER)})), nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(base_ + ".db");
        std::filesystem::remove(base_ + ".tbl");
    }

    // Runs sql on the given threads and returns what it threw, or "".
    std::string ErrorOfRun(const std::string& sql, unsigned threads, bool analyze = false) {
        QueryOptions options;
        options.threads = threads;
        options.analyze = analyze;
        return ErrorOf([&] { (void)db_->ExecuteSQL(sql, options); });
    }

    // Nothing is pinned and the pool's concurrent mode is off.
    void ExpectPoolIdle() {
        auto* bpm = db_->GetBufferPoolManager();
        EXPECT_FALSE(bpm->IsConcurrent());
        EXPECT_NO_THROW(bpm->DropAllPages());
    }

    // The loaded table still answers.
    void ExpectLoadedTableAnswers() {
        QueryOptions options;
        options.threads = 4;
        EXPECT_EQ(db_->ExecuteSQL("SELECT ka FROM k WHERE kb = 3", options).tuples.size(), 100u);
    }
};

TEST_F(ParallelNoStorageTest, EveryReadFailsWithOneError) {
    for (const unsigned threads : {1u, 4u}) {
        SCOPED_TRACE(threads);
        EXPECT_EQ(ErrorOfRun("SELECT na FROM n", threads), kNeverLoaded);
        ExpectPoolIdle();
        EXPECT_EQ(ErrorOfRun("SELECT na, nb FROM n WHERE na > 3", threads, true), kNeverLoaded);
        ExpectPoolIdle();
        // Refused before the loaded side runs, in either join form: no page is read.
        const std::pair<std::string, bool> joins[] = {{"SELECT ka, nb FROM k, n WHERE ka = na", false},
                                                      {"SELECT ka FROM k JOIN n ON ka = na", true}};
        for (const auto& [sql, analyze] : joins) {
            SCOPED_TRACE(sql);
            auto* bpm = db_->GetBufferPoolManager();
            const uint64_t hits = bpm->GetHitCount();
            const uint64_t misses = bpm->GetMissCount();
            EXPECT_EQ(ErrorOfRun(sql, threads, analyze), kNeverLoaded);
            EXPECT_EQ(bpm->GetHitCount(), hits);
            EXPECT_EQ(bpm->GetMissCount(), misses);
            ExpectPoolIdle();
        }
    }
    ExpectLoadedTableAnswers();
}

TEST_F(ParallelNoStorageTest, CreateIndexFailsAndRegistersNothing) {
    auto* catalog = db_->GetCatalog();
    auto* bpm = db_->GetBufferPoolManager();
    const page_id_t pages = db_->GetDiskManager()->GetNumPages();
    const uint64_t misses = bpm->GetMissCount();
    EXPECT_EQ(ErrorOf([&] { (void)catalog->CreateIndex("n_na", "n", "na"); }), kNeverLoaded);
    EXPECT_EQ(catalog->GetIndex("n_na"), nullptr);
    EXPECT_TRUE(catalog->GetTableIndexes("n").empty());
    EXPECT_EQ(db_->GetDiskManager()->GetNumPages(), pages);
    EXPECT_EQ(bpm->GetMissCount(), misses);
    ExpectPoolIdle();
    ExpectLoadedTableAnswers();
}

TEST_F(ParallelNoStorageTest, PlanningWorksAndReadsNoPage) {
    auto* bpm = db_->GetBufferPoolManager();
    const uint64_t hits = bpm->GetHitCount();
    const uint64_t misses = bpm->GetMissCount();

    const JoinOrderInfo alone = db_->ExplainJoinOrder("SELECT na FROM n WHERE na > 3");
    EXPECT_EQ(alone.tables, std::vector<std::string>{"n"});
    const JoinOrderInfo joined = db_->ExplainJoinOrder("SELECT ka, nb FROM k, n WHERE ka = na");
    EXPECT_EQ(joined.tables, (std::vector<std::string>{"k", "n"}));
    EXPECT_EQ(joined.order.size(), 2u);

    EXPECT_EQ(bpm->GetHitCount(), hits);
    EXPECT_EQ(bpm->GetMissCount(), misses);
    ExpectPoolIdle();
}

TEST_F(ParallelNoStorageTest, ReferenceFailsTheSameWay) {
    EXPECT_EQ(ErrorOf([&] { (void)reference::RunQuery(*db_, "SELECT na FROM n"); }), kNeverLoaded);
    EXPECT_EQ(ErrorOf([&] { (void)reference::RunQuery(*db_, "SELECT ka, nb FROM k, n WHERE ka = na"); }), kNeverLoaded);
    ExpectPoolIdle();
    ExpectLoadedTableAnswers();
}

TEST_F(ParallelNoStorageTest, UpdateTableStatsKeepsHandSetStats) {
    TableInfo* info = db_->GetCatalog()->GetTable("n");
    ASSERT_NE(info, nullptr);
    EXPECT_EQ(info->columnar, nullptr);
    info->stats.row_count = 500;
    info->stats.distinct_counts["na"] = 50;
    db_->GetCatalog()->UpdateTableStats("n");
    EXPECT_EQ(info->stats.row_count, 500u);
    EXPECT_EQ(info->stats.distinct_counts, (std::unordered_map<std::string, uint64_t>{{"na", 50}}));
}

}  // namespace
}  // namespace shilmandb
