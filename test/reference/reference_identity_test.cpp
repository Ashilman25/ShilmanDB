// The reference against the tuple executor still in src/, which it copies: the
// same plans, rows and errors, bit for bit. It leaves with tuple mode.

#include <gtest/gtest.h>
#include <unistd.h>

#include "catalog/catalog.hpp"
#include "engine/database.hpp"
#include "integration/parallel_random_queries.hpp"
#include "reference/columnar_scan_executor.hpp"
#include "reference/reference.hpp"
#include "tpch/tpch_workload.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace shilmandb::reference {
namespace {

constexpr int kRandomSeeds = 16;  // seeds 1-15 each have a table of two or three row groups
constexpr int kRandomShards = 4;
constexpr int kQueriesPerSeed = 8;
constexpr uint32_t kNullRows = 65536 + 1000;  // two row groups
constexpr size_t kBigValue = 70000;           // past a result cell's 65,535 bytes

// The SF=0.01 data directory, or "" when it hasn't been generated.
std::string FindDataDir() {
    for (const std::string dir : {"bench/tpch_data/sf0.01/", "../bench/tpch_data/sf0.01/", "../../bench/tpch_data/sf0.01/"}) {
        if (std::filesystem::exists(dir + "lineitem.tbl")) return dir;
    }
    return {};
}

// What a query gave: its rows, or the text it threw.
struct Outcome {
    QueryResult result;
    std::string error;
    bool threw{false};
};

// Runs sql through the reference, catching what it throws.
Outcome RunReference(Database& db, const std::string& sql, const Options& options = {}) {
    Outcome out;
    try {
        out.result = RunQuery(db, sql, options);
    } catch (const std::exception& e) {
        out.threw = true;
        out.error = e.what();
    }
    return out;
}

// Runs sql in src's tuple mode, catching what it throws.
Outcome RunTuple(Database& db, const std::string& sql, const QueryOptions& options) {
    Outcome out;
    try {
        out.result = db.ExecuteSQL(sql, options);
    } catch (const std::exception& e) {
        out.threw = true;
        out.error = e.what();
    }
    return out;
}

// Tuple mode's options for a reference run's.
QueryOptions TupleOptions(const Options& options) {
    QueryOptions tuple{ExecutionMode::TUPLE};
    tuple.forced_join_order = options.forced_join_order;
    tuple.analyze = options.analyze;
    return tuple;
}

// How two outcomes differ, or "": the same error text,
// or the same columns and row bytes.
std::string Difference(const Outcome& ref, const Outcome& tuple) {
    if (ref.threw || tuple.threw) {
        if (!tuple.threw) return "the reference threw '" + ref.error + "', tuple mode answered";
        if (!ref.threw) return "tuple mode threw '" + tuple.error + "', the reference answered";
        return ref.error == tuple.error ? "" : "the reference threw '" + ref.error + "', tuple mode threw '" + tuple.error + "'";
    }
    const Schema& a = ref.result.schema;
    const Schema& b = tuple.result.schema;
    if (a.GetColumnCount() != b.GetColumnCount()) return "column counts differ";
    for (uint32_t c = 0; c < a.GetColumnCount(); ++c) {
        const Column& x = a.GetColumn(c);
        const Column& y = b.GetColumn(c);
        if (x.name != y.name || x.type != y.type || x.fixed_length != y.fixed_length || x.nullable != y.nullable || !(x.storage_type == y.storage_type)) {
            return "column " + std::to_string(c) + " differs: " + x.name + " / " + y.name;
        }
    }
    const auto& r = ref.result.tuples;
    const auto& t = tuple.result.tuples;
    if (r.size() != t.size()) return std::to_string(r.size()) + " rows, tuple mode " + std::to_string(t.size());
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i].GetLength() != t[i].GetLength() || std::memcmp(r[i].GetData(), t[i].GetData(), r[i].GetLength()) != 0) {
            return "row " + std::to_string(i) + "'s bytes differ";
        }
    }
    return "";
}

// Every field of two join decisions, doubles compared exactly.
std::string JoinDifference(const JoinOrderInfo& a, const JoinOrderInfo& b) {
    if (a.tables != b.tables) return "tables differ";
    if (a.edges != b.edges) return "edges differ";
    if (a.order != b.order) return "order differs";
    if (a.source != b.source) return "source differs";
    if (a.model_order != b.model_order) return "model_order differs";
    if (a.est_step_rows != b.est_step_rows) return "est_step_rows differ";
    if (a.est_scan_rows != b.est_scan_rows) return "est_scan_rows differ";
    if (a.est_cost != b.est_cost) return "est_cost differs";
    return "";
}

// The analyze profiles' names, depths and rows (times differ run to run).
std::string ProfileDifference(const QueryProfile& a, const QueryProfile& b) {
    if (a.step_rows != b.step_rows) return "step rows differ";
    if (a.scan_rows != b.scan_rows) return "scan rows differ";
    if (a.operators.size() != b.operators.size()) return "operator counts differ";
    for (size_t i = 0; i < a.operators.size(); ++i) {
        const OperatorProfile& x = a.operators[i];
        const OperatorProfile& y = b.operators[i];
        if (x.name != y.name || x.depth != y.depth || x.rows != y.rows) {
            return "operator " + std::to_string(i) + " differs: " + x.name + " rows " + std::to_string(x.rows) + " / " + y.name + " rows " + std::to_string(y.rows);
        }
    }
    return "";
}

// True when a node of this type sits anywhere in the plan.
bool HasNode(const PlanNode& node, PlanNodeType type) {
    if (node.type == type) return true;
    for (const auto& child : node.children) {
        if (HasNode(*child, type)) return true;
    }
    return false;
}

// sql through both, with these options; "" when they match in every way.
// The reference's outcome goes to ref_out when given.
std::string Compare(Database& db, const std::string& sql, const Options& options = {}, Outcome* ref_out = nullptr) {
    const Outcome ref = RunReference(db, sql, options);
    const Outcome tuple = RunTuple(db, sql, TupleOptions(options));
    std::string why = Difference(ref, tuple);
    if (why.empty() && !ref.threw) why = JoinDifference(ref.result.profile.join, tuple.result.profile.join);
    if (why.empty() && !ref.threw) why = ProfileDifference(ref.result.profile, tuple.result.profile);
    if (ref_out != nullptr) *ref_out = ref;
    return why;
}

class ReferenceIdentityTest : public ::testing::Test {
protected:
    std::string base_ = (std::filesystem::temp_directory_path() /
                         ("shilmandb_reference_identity_test_" + std::to_string(::getpid())))
                            .string();
    std::vector<std::string> files_;

    void TearDown() override {
        for (const auto& f : files_) std::filesystem::remove(f);
    }

    // A fresh database file for this test.
    std::string DbFile(const std::string& what) {
        const std::string path = base_ + "_" + what + ".db";
        std::filesystem::remove(path);
        files_.push_back(path);
        return path;
    }

    // Writes text to a .tbl file for this test and returns its path.
    std::string WriteTbl(const std::string& what, const std::string& text) {
        const std::string path = base_ + "_" + what + ".tbl";
        std::ofstream(path, std::ios::binary) << text;
        files_.push_back(path);
        return path;
    }
};

// Without the indexes, then with them;
// each a gtest of its own, so ctest -j spreads them.
class ReferenceIdentityTpchTest : public ReferenceIdentityTest, public ::testing::WithParamInterface<bool> {};

// One shard of the random seeds per gtest.
class ReferenceIdentityRandomTest : public ReferenceIdentityTest, public ::testing::WithParamInterface<int> {};

}  // namespace

INSTANTIATE_TEST_SUITE_P(Indexes, ReferenceIdentityTpchTest, ::testing::Bool());
INSTANTIATE_TEST_SUITE_P(Seeds, ReferenceIdentityRandomTest, ::testing::Range(0, kRandomShards));

TEST_P(ReferenceIdentityTpchTest, QueriesMatchTuple) {
    const std::string dir = FindDataDir();
    if (dir.empty()) GTEST_SKIP() << "TPC-H SF=0.01 data not found. Run bench/tpch/generate_tpch_data.sh first.";
    Database db(DbFile("tpch"), 4096);
    LoadOptions columnar;
    columnar.storage = StorageKind::COLUMNAR;
    tpch::LoadTables(db, dir, columnar);
    const bool indexes = GetParam();
    if (indexes) {
        for (const auto& idx : tpch::IndexDescs()) {
            ASSERT_NE(db.GetCatalog()->CreateIndex(idx.index_name, idx.table_name, idx.column_name), nullptr) << idx.index_name;
        }
    }

    int forced = 0;
    for (const auto& q : tpch::Queries()) {
        const std::string what = q.tag + (indexes ? " with indexes" : " without indexes");
        Outcome ref;
        EXPECT_EQ(Compare(db, q.sql, {}, &ref), "") << what;
        ASSERT_FALSE(ref.threw) << what << ": " << ref.error;
        EXPECT_FALSE(ref.result.tuples.empty()) << what;

        Options analyze;
        analyze.analyze = true;
        EXPECT_EQ(Compare(db, q.sql, analyze), "") << what << ", analyzed";

        // Forced to the order parallel planning picks, as some tests run it.
        const JoinOrderInfo parallel = db.ExplainJoinOrder(q.sql, QueryOptions{ExecutionMode::PARALLEL});
        if (parallel.order.size() < 2) continue;
        Options order;
        order.forced_join_order = parallel.order;
        order.analyze = true;
        EXPECT_EQ(Compare(db, q.sql, order), "") << what << ", forced order";
        ++forced;
    }
    EXPECT_GT(forced, 0);
}

// Shard k runs every kRandomShards-th seed, starting at k + 1.
TEST_P(ReferenceIdentityRandomTest, QueriesMatchTuple) {
    int compared = 0;
    int errors = 0;
    int failures = 0;
    for (int seed = 1 + GetParam(); seed <= kRandomSeeds; seed += kRandomShards) {
        test::Rng rng = test::SeedRng(seed);
        const std::vector<test::TableData> tables = test::SeedTables(rng, seed);
        Database db(DbFile("random"), 4096);
        LoadOptions options;
        options.storage = StorageKind::COLUMNAR;
        options.threads = 4;
        for (const test::TableData& t : tables) {
            const std::string path = WriteTbl(t.name, "");
            test::WriteTable(t, path);
            db.LoadTable(t.name, test::SchemaOf(t), path, options);
        }

        test::QueryGen gen(rng, tables);
        for (int n = 0; n < kQueriesPerSeed; ++n) {
            const std::string sql = gen.Next().Sql();
            const Outcome ref = RunReference(db, sql);
            const Outcome tuple = RunTuple(db, sql, QueryOptions{ExecutionMode::TUPLE});
            ++compared;
            if (ref.threw && tuple.threw) ++errors;
            const std::string why = Difference(ref, tuple);
            if (!why.empty()) {
                ++failures;
                ADD_FAILURE() << "seed " << seed << ", query " << n << ": " << sql << "\n  " << why;
            }
        }
    }
    EXPECT_EQ(failures, 0);
    EXPECT_EQ(compared, kRandomSeeds / kRandomShards * kQueriesPerSeed);
    RecordProperty("compared", compared);
    RecordProperty("errors", errors);
}

// Where the reference's own scans decide when a query throws: NULLs in a group
// its zone map skips or a LIMIT never reaches, rows past 65,535 bytes,
// and index fetches.
TEST_F(ReferenceIdentityTest, ScansThrowWhereTupleModeThrows) {
    Database db(DbFile("edges"), 256);
    LoadOptions columnar;
    columnar.storage = StorageKind::COLUMNAR;

    // y is NULL in every third row of the second group only.
    std::string n_rows;
    for (uint32_t r = 0; r < kNullRows; ++r) {
        const bool null = r >= 65536 && r % 3 == 0;
        n_rows += std::to_string(r) + "|" + (null ? "" : std::to_string(r % 100)) + "|\n";  // the last '|' keeps an empty field
    }
    LoadOptions nulls = columnar;
    nulls.null_text = "";
    db.LoadTable("n", Schema({Column("x", ColumnType::Integer()), Column("y", ColumnType::Integer(), true)}), WriteTbl("n", n_rows), nulls);
    ASSERT_EQ(db.GetCatalog()->GetTable("n")->columnar->RowGroupCount(), 2u);
    ASSERT_NE(db.GetCatalog()->CreateIndex("n_x", "n", "x"), nullptr);

    std::string big_rows;
    for (int r = 0; r < 10; ++r) big_rows += std::to_string(r) + "|" + (r == 3 ? std::string(kBigValue, 'b') : "short") + "\n";
    db.LoadTable("big", Schema({Column("oid", ColumnType::Integer()), Column("os", ColumnType::Text())}), WriteTbl("big", big_rows), columnar);

    db.LoadTable("l", Schema({Column("l_k", ColumnType::Integer()), Column("l_j", ColumnType::Integer()), Column("l_m", ColumnType::Integer())}),
                 WriteTbl("l", "1|5|5\n2|5|6\n3|7|7\n"), columnar);
    db.LoadTable("r", Schema({Column("r_k", ColumnType::Integer()), Column("r_t", ColumnType::Text())}), WriteTbl("r", "1|one\n3|three\n4|four\n"), columnar);

    struct Case {
        std::string sql;
        bool throws;
    };
    const std::vector<Case> cases = {
        {"SELECT x, y FROM n WHERE x < 100", false},                       // the NULL group is skipped by its zone map
        {"SELECT x, y FROM n WHERE x > 66000", true},                      // only the NULL group is read
        {"SELECT x, y FROM n LIMIT 5", false},                             // stops before the NULL group
        {"SELECT x, y FROM n", true},                                      // throws after the first group's rows
        {"SELECT x FROM n WHERE y + 0 > 5", true},                         // no zone map sees y + 0
        {"SELECT COUNT(*) FROM n", false},                                 // reads no column
        {"SELECT COUNT(*), SUM(x), MIN(x), MAX(x) FROM n WHERE x < 0", false},  // every group skipped: zero defaults
        {"SELECT 10 / (x - 66000) FROM n", true},                          // a zero divisor in the second group
        {"SELECT x FROM n WHERE x >= 65530 AND x <= 65540", false},        // an index range that reads no NULL column
        {"SELECT x, y FROM n WHERE x >= 65530 AND x <= 65540", true},      // the index fetch meets a NULL
        {"SELECT oid FROM big", false},                                    // the big value is never read
        {"SELECT oid FROM big WHERE oid = 3", false},
        {"SELECT oid FROM big WHERE os <> 'x'", true},                     // row 3 is built before any filter
        {"SELECT oid, os FROM big WHERE oid <> 3", true},                  // even when the filter would drop it
        {"SELECT l_k, r_t FROM l JOIN r ON l_j = l_m AND l_k = r_k", true},  // no join key the executor can use
        {"SELECT * FROM l, r WHERE l_k = r_k", false},                     // whole rows joined
        {"SELECT l_k, r_k FROM l, r WHERE l_k < r_k ORDER BY l_k, r_k", false},  // a nested-loop join
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.sql);
        const Outcome ref = RunReference(db, c.sql);
        EXPECT_EQ(ref.threw, c.throws) << ref.error;
        EXPECT_EQ(Difference(ref, RunTuple(db, c.sql, QueryOptions{ExecutionMode::TUPLE})), "");
    }

    // The index cases plan an index scan.
    EXPECT_TRUE(HasNode(*Plan(db, "SELECT x, y FROM n WHERE x >= 65530 AND x <= 65540").plan, PlanNodeType::INDEX_SCAN));
    EXPECT_TRUE(HasNode(*Plan(db, "SELECT x FROM n WHERE x >= 65530 AND x <= 65540").plan, PlanNodeType::INDEX_SCAN));
}

TEST_F(ReferenceIdentityTest, RowStoreTableIsRefused) {
    Database db(DbFile("row"), 64);
    std::string text;
    for (int r = 1; r <= 3000; ++r) text += std::to_string(r) + "\n";
    LoadOptions row;
    row.storage = StorageKind::ROW;
    db.LoadTable("rows", Schema({Column("a", TypeId::INTEGER)}), WriteTbl("rows", text), row);
    const Outcome ref = RunReference(db, "SELECT a FROM rows");
    ASSERT_TRUE(ref.threw);
    EXPECT_EQ(ref.error, RowStoreError("rows"));
    EXPECT_EQ(ref.error, "the reference reads only columnar tables: rows");

    // The index scan refuses a row table too.
    ASSERT_NE(db.GetCatalog()->CreateIndex("rows_a", "rows", "a"), nullptr);
    const std::string range = "SELECT a FROM rows WHERE a >= 10 AND a <= 12";
    ASSERT_TRUE(HasNode(*Plan(db, range).plan, PlanNodeType::INDEX_SCAN));
    const Outcome by_index = RunReference(db, range);
    ASSERT_TRUE(by_index.threw);
    EXPECT_EQ(by_index.error, "the reference reads only columnar tables: rows");
}

}  // namespace shilmandb::reference
