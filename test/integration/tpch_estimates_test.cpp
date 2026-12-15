#include <gtest/gtest.h>
#include <unistd.h>

#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/plan_node.hpp"
#include "planner/planner.hpp"
#include "tpch/tpch_workload.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {

namespace {

// Walks down through any filters to the scan underneath.
const PlanNode* LeafScan(const PlanNode* node) {
    while (!node->children.empty()) node = node->children[0].get();
    return node;
}

// How far apart two row counts are, as a ratio >= 1. Both are floored at one row.
double QError(double estimated, double actual) {
    estimated = std::max(estimated, 1.0);
    actual = std::max(actual, 1.0);
    return std::max(estimated / actual, actual / estimated);
}

}  // namespace

// Plans and estimates on real TPC-H data (SF=0.01) with every TPC-H index built.
class TpchEstimatesTest : public ::testing::Test {
protected:
    std::string test_file_;
    std::unique_ptr<Database> db_;

    // CTest runs from build/test/, so the data is usually two levels up.
    static std::string FindDataDir() {
        const std::vector<std::string> candidates = {
            "bench/tpch_data/sf0.01/",
            "../bench/tpch_data/sf0.01/",
            "../../bench/tpch_data/sf0.01/",
        };
        for (const auto& dir : candidates) {
            if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
        }
        return {};
    }

    void SetUp() override {
        test_file_ = (std::filesystem::temp_directory_path() /
                      ("shilmandb_tpch_estimates_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(test_file_);

        const auto data_dir = FindDataDir();
        if (data_dir.empty()) {
            GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
        }

        // 32 MB, enough to hold all of SF=0.01.
        constexpr size_t kPoolSize = 4096;
        db_ = std::make_unique<Database>(test_file_, kPoolSize);

        LoadOptions columnar;
        columnar.storage = StorageKind::COLUMNAR;
        for (const auto& td : tpch::TableDescs()) {
            db_->LoadTable(td.name, td.schema, data_dir + td.tbl_file, columnar);
        }
        for (const auto& idx : tpch::IndexDescs()) {
            (void)db_->GetCatalog()->CreateIndex(idx.index_name, idx.table_name, idx.column_name);
        }
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(test_file_);
    }

    // Plans `sql` and returns the leaf scan of every table slot. The plan must outlive them.
    std::vector<const PlanNode*> LeafScans(const std::string& sql, std::unique_ptr<PlanNode>* plan_out,
                                           Planner* planner) {
        Parser parser(sql);
        auto stmt = parser.Parse();
        *plan_out = planner->Plan(std::move(*stmt));
        std::vector<const PlanNode*> leaves;
        for (const auto* scan : planner->GetScanNodes()) leaves.push_back(LeafScan(scan));
        return leaves;
    }

    // The single leaf scan of a one-table query.
    const PlanNode* OnlyScan(const std::string& sql, std::unique_ptr<PlanNode>* plan_out, Planner* planner) {
        const auto leaves = LeafScans(sql, plan_out, planner);
        EXPECT_EQ(leaves.size(), 1u) << sql;
        return leaves.empty() ? nullptr : leaves[0];
    }

    // COUNT(*) in the parallel executor, where COUNT is a BIGINT.
    int64_t CountStar(const std::string& sql) {
        const auto result = db_->ExecuteSQL(sql, kParallel);
        EXPECT_EQ(result.tuples.size(), 1u) << sql;
        return result.tuples.empty() ? -1 : result.tuples[0].GetValue(result.schema, 0).bigint_;
    }

    static constexpr ExecutionMode kParallel = ExecutionMode::PARALLEL;
};

// Which of the 8 queries use an index depends on what a page read costs, for a
// planner priced by ScanCosts alone. Cached reads pick Q10's orders range and Q14's
// lineitem range. From 50 us a page, none: columnar lineitem is a few hundred pages.
// The database's planner prices columnar scans by its own fitted costs,
// so page read costs don't move its two picks.
TEST_F(TpchEstimatesTest, TpchScanChoices) {
    using Choice = std::tuple<std::string, std::string, std::string>;
    const std::set<Choice> both = {{"Q10", "orders", "idx_orders_orderdate"}, {"Q14", "lineitem", "idx_lineitem_shipdate"}};
    struct Case {
        ScanCosts costs;
        std::set<Choice> scan_costs;  // a planner given these costs and no columnar ones
        std::set<Choice> parallel;    // the database's planner
    };
    const std::vector<Case> cases = {
        {ScanCosts{}, both, both},
        {ScanCosts::ForPageRead(50), {}, both},
        {ScanCosts::ForPageRead(100), {}, both},
    };

    // Adds a plan's index scans to chosen; every other leaf must be a seq scan.
    const auto collect = [](const std::string& tag, const std::vector<const PlanNode*>& leaves, std::set<Choice>& chosen) {
        EXPECT_FALSE(leaves.empty()) << tag;
        for (const auto* leaf : leaves) {
            if (leaf->type == PlanNodeType::INDEX_SCAN) {
                const auto* scan = static_cast<const IndexScanPlanNode*>(leaf);
                chosen.insert({tag, scan->table_name, scan->index_name});
            } else {
                EXPECT_EQ(leaf->type, PlanNodeType::SEQ_SCAN) << tag;
            }
        }
    };

    for (const auto& c : cases) {
        std::set<Choice> scan_costs;
        std::set<Choice> parallel;
        db_->SetScanCosts(c.costs);
        for (const auto& query : tpch::Queries()) {
            std::unique_ptr<PlanNode> plan;
            Planner planner(db_->GetCatalog());
            planner.SetScanCosts(c.costs);
            collect(query.tag, LeafScans(query.sql, &plan, &planner), scan_costs);

            std::unique_ptr<PlanNode> parallel_plan;
            Planner parallel_planner = db_->MakePlanner(QueryOptions{kParallel});
            collect(query.tag, LeafScans(query.sql, &parallel_plan, &parallel_planner), parallel);
        }
        db_->SetScanCosts(std::nullopt);
        EXPECT_EQ(scan_costs, c.scan_costs) << "page read " << c.costs.seq_page_us << " us";
        EXPECT_EQ(parallel, c.parallel) << "parallel, page read " << c.costs.seq_page_us << " us";
    }
}

// Q6's one-year range keeps about 15% of lineitem, far too many rows for an index.
TEST_F(TpchEstimatesTest, Q6YearIsAboutFifteenPercentAndScans) {
    const std::string sql =
        "SELECT COUNT(*) FROM lineitem WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01'";

    const auto info = db_->ExplainJoinOrder(sql, QueryOptions{kParallel});
    ASSERT_EQ(info.est_scan_rows.size(), 1u);
    const auto* table = db_->GetCatalog()->GetTable("lineitem");
    ASSERT_NE(table, nullptr);
    const double fraction = info.est_scan_rows[0] / static_cast<double>(table->stats.row_count);
    EXPECT_GE(fraction, 0.13);
    EXPECT_LE(fraction, 0.17);

    std::unique_ptr<PlanNode> plan;
    Planner planner(db_->GetCatalog());
    const auto* leaf = OnlyScan(sql, &plan, &planner);
    ASSERT_NE(leaf, nullptr);
    EXPECT_EQ(leaf->type, PlanNodeType::SEQ_SCAN);

    for (const double read_us : {50.0, 100.0}) {
        std::unique_ptr<PlanNode> slow_plan;
        Planner slow_planner(db_->GetCatalog());
        slow_planner.SetScanCosts(ScanCosts::ForPageRead(read_us));
        const auto* slow_leaf = OnlyScan(sql, &slow_plan, &slow_planner);
        ASSERT_NE(slow_leaf, nullptr);
        EXPECT_EQ(slow_leaf->type, PlanNodeType::SEQ_SCAN) << read_us << " us";
    }
}

// A one-day range keeps a handful of rows, so the index wins. The three spellings
// (half-open, BETWEEN, strict on both sides) must all pick it and count the same rows.
TEST_F(TpchEstimatesTest, OneDayShipdateRangePicksIndex) {
    // The true count comes from a plain scan (no WHERE), not the index it is checking.
    const auto all = db_->ExecuteSQL("SELECT l_shipdate FROM lineitem", kParallel);
    const Value day = Value::FromString(TypeId::DATE, "1995-06-17");
    int64_t expected = 0;
    for (const auto& tuple : all.tuples) {
        if (tuple.GetValue(all.schema, 0) == day) ++expected;
    }
    ASSERT_GT(expected, 0);

    const std::vector<std::string> predicates = {
        "l_shipdate >= '1995-06-17' AND l_shipdate < '1995-06-18'",
        "l_shipdate BETWEEN '1995-06-17' AND '1995-06-17'",
        "l_shipdate > '1995-06-16' AND l_shipdate < '1995-06-18'",
    };
    for (const auto& predicate : predicates) {
        const std::string sql = "SELECT COUNT(*) FROM lineitem WHERE " + predicate;

        std::unique_ptr<PlanNode> plan;
        Planner planner(db_->GetCatalog());
        const auto* leaf = OnlyScan(sql, &plan, &planner);
        ASSERT_NE(leaf, nullptr) << predicate;
        ASSERT_EQ(leaf->type, PlanNodeType::INDEX_SCAN) << predicate;
        const auto* index_scan = static_cast<const IndexScanPlanNode*>(leaf);
        EXPECT_EQ(index_scan->index_name, "idx_lineitem_shipdate") << predicate;
        ASSERT_TRUE(index_scan->low_key.has_value()) << predicate;
        ASSERT_TRUE(index_scan->high_key.has_value()) << predicate;
        EXPECT_EQ(index_scan->low_key->type_, TypeId::DATE) << predicate;
        EXPECT_EQ(index_scan->high_key->type_, TypeId::DATE) << predicate;

        EXPECT_EQ(CountStar(sql), expected) << predicate;
    }
}

// An equality on a nearly unique key reads one row through its index. The keys are
// BIGINT and the literal is an INTEGER, so the index bounds have to be widened.
TEST_F(TpchEstimatesTest, NearUniqueKeyEqualityPicksIndex) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"SELECT c_name FROM customer WHERE c_custkey = 42", "idx_customer_custkey"},
        {"SELECT p_name FROM part WHERE p_partkey = 42", "idx_part_partkey"},
    };
    for (const auto& [sql, index_name] : cases) {
        std::unique_ptr<PlanNode> plan;
        Planner planner(db_->GetCatalog());
        const auto* leaf = OnlyScan(sql, &plan, &planner);
        ASSERT_NE(leaf, nullptr) << sql;
        ASSERT_EQ(leaf->type, PlanNodeType::INDEX_SCAN) << sql;
        EXPECT_EQ(static_cast<const IndexScanPlanNode*>(leaf)->index_name, index_name) << sql;

        EXPECT_EQ(db_->ExecuteSQL(sql, kParallel).tuples.size(), 1u) << sql;
    }
}

// Each table's estimated row count after its own filters is within 2x of what the scan returned.
TEST_F(TpchEstimatesTest, ScanEstimatesWithinTwoXOfActual) {
    constexpr double kMaxQError = 2.0;

    for (const auto& query : tpch::Queries()) {
        QueryOptions options{kParallel};
        options.analyze = true;
        const auto result = db_->ExecuteSQL(query.sql, options);
        const auto& info = result.profile.join;

        ASSERT_EQ(result.profile.scan_rows.size(), info.order.size()) << query.tag;
        double worst = 1.0;
        for (size_t k = 0; k < info.order.size(); ++k) {
            const auto slot = static_cast<size_t>(info.order[k]);
            ASSERT_LT(slot, info.est_scan_rows.size()) << query.tag;
            const double estimated = info.est_scan_rows[slot];
            const double actual = static_cast<double>(result.profile.scan_rows[k]);
            const double q = QError(estimated, actual);
            worst = std::max(worst, q);
            EXPECT_LE(q, kMaxQError) << query.tag << " " << info.tables[slot] << ": estimated " << estimated
                                     << " rows, actual " << actual;
        }
        std::cout << "[ q-error ] " << query.tag << " worst scan q-error " << worst << "\n";
    }
}

// Each one-day range counts the same rows through the index as a plain scan does. A day's
// rows often cross several index leaves, so a range has to start at the first of them.
TEST_F(TpchEstimatesTest, EveryOneDayRangeMatchesScan) {
    struct DateColumn {
        std::string table;
        std::string column;
        std::string first_day;
        std::string last_day;
    };
    const std::vector<DateColumn> columns = {
        {"lineitem", "l_shipdate", "1992-01-02", "1998-12-01"},
        {"orders", "o_orderdate", "1992-01-01", "1998-08-02"},
    };

    for (const auto& [table, column, first_day, last_day] : columns) {
        // A scan with no WHERE never uses the index. Count the rows on each day.
        const auto scan = db_->ExecuteSQL("SELECT " + column + " FROM " + table, kParallel);
        std::map<int32_t, int64_t> rows_per_day;
        for (const auto& tuple : scan.tuples) ++rows_per_day[tuple.GetValue(scan.schema, 0).date_];

        const int32_t first = Value::FromString(TypeId::DATE, first_day).date_;
        const int32_t last = Value::FromString(TypeId::DATE, last_day).date_;
        int32_t wrong_days = 0;
        for (int32_t day = first; day <= last; ++day) {
            const auto found = rows_per_day.find(day);
            const int64_t expected = found == rows_per_day.end() ? 0 : found->second;

            const std::string sql = "SELECT COUNT(*) FROM " + table + " WHERE " + column + " >= '" +
                                    Value::MakeDate(day).ToString() + "' AND " + column + " < '" +
                                    Value::MakeDate(day + 1).ToString() + "'";
            const int64_t actual = CountStar(sql);
            if (actual != expected) {
                ++wrong_days;
                ADD_FAILURE() << column << " on " << Value::MakeDate(day).ToString() << ": the index range counts "
                              << actual << " rows, a scan counts " << expected;
            }
        }
        EXPECT_EQ(wrong_days, 0) << column;
    }
}

}  // namespace shilmandb
