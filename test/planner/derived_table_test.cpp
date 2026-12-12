#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "executor/parallel/hash_join.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {

namespace {

// Rows in big: three row groups, so a scan of it runs on several workers.
constexpr int32_t kBigRows = 140000;

// What fn throws: its SQLSTATE, a space, then its text; or "no error".
std::string StateOf(const std::function<void()>& fn) {
    try {
        fn();
    } catch (const DatabaseException& e) {
        return std::string(e.State().Code()) + " " + e.what();
    }
    return "no error";
}

// A result's rows, cells joined by '|', NULL as NULL, sorted.
std::vector<std::string> SortedRows(const QueryResult& result) {
    std::vector<std::string> rows;
    for (const Tuple& tuple : result.tuples) {
        std::string row;
        for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) {
            row += (c > 0 ? "|" : "") + (tuple.IsNull(c) ? std::string("NULL") : tuple.GetValue(result.schema, c).ToString());
        }
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

// The first node of this type, depth first, or null.
const PlanNode* FindType(const PlanNode& root, PlanNodeType type) {
    if (root.type == type) return &root;
    for (const auto& child : root.children) {
        if (const PlanNode* found = FindType(*child, type)) return found;
    }
    return nullptr;
}

// The node whose child is `child`, or null.
const PlanNode* ParentOf(const PlanNode& root, const PlanNode* child) {
    for (const auto& c : root.children) {
        if (c.get() == child) return &root;
        if (const PlanNode* found = ParentOf(*c, child)) return found;
    }
    return nullptr;
}

// Every column id the nodes that make columns give out, in every query level.
void MadeIds(const PlanNode& node, std::vector<uint32_t>& ids) {
    const bool makes = node.type == PlanNodeType::SEQ_SCAN || node.type == PlanNodeType::INDEX_SCAN || node.type == PlanNodeType::PROJECTION ||
                       node.type == PlanNodeType::AGGREGATE || node.type == PlanNodeType::VALUES;
    if (makes) {
        for (const Column& c : node.output_schema.GetColumns()) ids.push_back(c.id);
    }
    for (const auto& child : node.children) MadeIds(*child, ids);
}

// Picks the hash join's build side while it lives: 0 the right, 1 the left.
class BuildSideScope {
public:
    explicit BuildSideScope(int side) { parallel::SetHashJoinBuildSideForTest(side); }
    ~BuildSideScope() { parallel::SetHashJoinBuildSideForTest(-1); }
    BuildSideScope(const BuildSideScope&) = delete;
    BuildSideScope& operator=(const BuildSideScope&) = delete;
};

}  // namespace

// Derived tables and VALUES lists as FROM slots: each is a planned subtree with
// statistics from its estimate, filtered above, never shown to the learned model.
class ParallelDerivedTablePlanTest : public ::testing::Test {
protected:
    static std::unique_ptr<Database> db_;
    static std::string file_;

    // big(id, k = id % 100), small(k 0..59, name),
    // and pairs(a, b = a % 100) with an index on a.
    static void SetUpTestSuite() {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_derived_table_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);

        std::vector<std::vector<int32_t>> big;
        for (int32_t id = 1; id <= kBigRows; ++id) big.push_back({id, id % 100});
        test::LoadColumnarInts(*db_, "big", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER)}), big);

        std::vector<std::vector<Value>> small;
        for (int32_t k = 0; k < 60; ++k) small.push_back({Value(k), Value("n" + std::to_string(k))});
        test::LoadColumnarRows(*db_, "small", Schema({Column("k", TypeId::INTEGER), Column("name", ColumnType::Varchar(8))}), small);

        std::vector<std::vector<int32_t>> pairs;
        for (int32_t a = 1; a <= 70000; ++a) pairs.push_back({a, a % 100});
        test::LoadColumnarInts(*db_, "pairs", Schema({Column("a", TypeId::INTEGER), Column("b", TypeId::INTEGER)}), pairs);
        (void)db_->GetCatalog()->CreateIndex("idx_pairs_a", "pairs", "a");
    }

    static void TearDownTestSuite() {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // The database's plan for sql, with its join report and slot nodes.
    struct Planned {
        std::unique_ptr<PlanNode> plan;
        JoinOrderInfo info;
        std::vector<const PlanNode*> steps;
        std::vector<const PlanNode*> scans;
    };

    static Planned PlanFor(const std::string& sql) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        Planned out;
        out.plan = planner.PlanQuery(std::move(*Parser(sql).ParseQuery()), CteScope{});
        out.info = planner.GetJoinOrderInfo();
        out.steps = planner.GetStepNodes();
        out.scans = planner.GetScanNodes();
        return out;
    }

    static QueryResult Run(const std::string& sql, unsigned threads = 1, bool spill = false) {
        QueryOptions options;
        options.threads = threads;
        options.spill_everything = spill;
        return db_->ExecuteSQL(sql, options);
    }
};

std::unique_ptr<Database> ParallelDerivedTablePlanTest::db_;
std::string ParallelDerivedTablePlanTest::file_;

// A subtree slot's statistics come from its level's estimate: the joins' rows,
// 1 for a global aggregate, at most n under LIMIT n, a VALUES list's rows.
TEST_F(ParallelDerivedTablePlanTest, SubtreeSlotGetsItsEstimate) {
    const auto slot_rows = [](const std::string& from) {
        const Planned p = PlanFor("SELECT * FROM small s JOIN " + from + " ON s.k = x.k");
        EXPECT_EQ(p.info.tables, (std::vector<std::string>{"small", "x"})) << from;
        return p.info.est_scan_rows.at(1);
    };
    constexpr double kBig = kBigRows;
    EXPECT_EQ(slot_rows("(SELECT k, count(*) AS c FROM big GROUP BY k) x"), kBig);  // GROUP BY keeps its input rows
    EXPECT_EQ(slot_rows("(SELECT DISTINCT k FROM big) x"), kBig);
    EXPECT_EQ(slot_rows("(SELECT count(*) AS k FROM big) x"), 1.0);
    EXPECT_EQ(slot_rows("(SELECT k FROM big LIMIT 7) x"), 7.0);
    EXPECT_EQ(slot_rows("(SELECT k FROM big WHERE false) x"), 0.0);
    EXPECT_EQ(slot_rows("(SELECT 1 AS k) x"), 1.0);
    EXPECT_EQ(slot_rows("(VALUES (1), (2), (3)) x (k)"), 3.0);
    const double joined = PlanFor("SELECT b.k FROM big b JOIN small s2 ON b.k = s2.k").info.est_step_rows.back();
    EXPECT_EQ(slot_rows("(SELECT b.k FROM big b JOIN small s2 ON b.k = s2.k) x"), std::round(joined));

    // The slot's own terms narrow it as a table's would.
    const Planned filtered = PlanFor("SELECT * FROM small s JOIN (SELECT k, count(*) AS c FROM big GROUP BY k) x ON s.k = x.k WHERE x.c > 5");
    EXPECT_GT(filtered.info.est_scan_rows.at(1), 0);
    EXPECT_LT(filtered.info.est_scan_rows.at(1), kBig);

    // A slot with no alias is named subquery; one slot alone is a single table.
    const Planned bare = PlanFor("SELECT * FROM (SELECT k FROM small)");
    EXPECT_EQ(bare.info.tables, (std::vector<std::string>{"subquery"}));
    EXPECT_EQ(bare.info.source, JoinOrderSource::SINGLE_TABLE);
    EXPECT_EQ(bare.info.est_scan_rows, (std::vector<double>{60.0}));
}

// A slot's terms sit in a Filter right above its subtree, never pushed into it.
TEST_F(ParallelDerivedTablePlanTest, TermsOnASubtreeSitAboveIt) {
    const std::string sql = "SELECT x.k FROM (SELECT k, id FROM big) x WHERE x.k = 3 AND x.id > 10";
    const Planned p = PlanFor(sql);
    const PlanNode* scan = FindType(*p.plan, PlanNodeType::SEQ_SCAN);
    ASSERT_NE(scan, nullptr);
    EXPECT_TRUE(static_cast<const SeqScanPlanNode*>(scan)->skip_conjuncts.empty());
    const PlanNode* inner = ParentOf(*p.plan, scan);
    ASSERT_NE(inner, nullptr);
    EXPECT_EQ(inner->type, PlanNodeType::PROJECTION);

    // The slot's node is the Filter, whose child is the subtree's root.
    ASSERT_EQ(p.scans.size(), 1u);
    ASSERT_EQ(p.scans[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(p.scans[0]->children[0].get(), inner);
    EXPECT_EQ(test::ExprText(static_cast<const FilterPlanNode*>(p.scans[0])->predicate.get()), "((x.k@0 = INTEGER:3) AND (x.id@1 > INTEGER:10))");
    EXPECT_EQ(Run(sql).tuples.size(), static_cast<size_t>(kBigRows / 100 - 1));

    // In a join the Filter sits between the subtree and the join.
    const Planned joined = PlanFor("SELECT s.name FROM small s JOIN (SELECT k, id FROM big) x ON s.k = x.k WHERE x.id < 5");
    const PlanNode* join = FindType(*joined.plan, PlanNodeType::HASH_JOIN);
    ASSERT_NE(join, nullptr);
    const bool filter_below = std::any_of(join->children.begin(), join->children.end(), [](const auto& c) {
        return c->type == PlanNodeType::FILTER && c->children[0]->type == PlanNodeType::PROJECTION;
    });
    EXPECT_TRUE(filter_below);
    EXPECT_EQ(SortedRows(Run("SELECT s.name FROM small s JOIN (SELECT k, id FROM big) x ON s.k = x.k WHERE x.id < 5")),
              (std::vector<std::string>{"n1", "n2", "n3", "n4"}));
}

// A derived table on either side of a hash join, building or probing,
// at one thread, 18 threads and 18 spilling everything.
TEST_F(ParallelDerivedTablePlanTest, JoinWithDerivedOnEitherSide) {
    std::vector<std::string> grouped;  // small's names, each with its 1,400 big rows
    for (int k = 0; k < 60; ++k) grouped.push_back("n" + std::to_string(k) + "|1400");
    std::sort(grouped.begin(), grouped.end());

    int64_t count = 0;
    int64_t sum = 0;
    for (int64_t id = 1; id <= 100000; ++id) {
        if (id % 100 < 60) {
            ++count;
            sum += id;
        }
    }
    const std::vector<std::string> scanned = {std::to_string(count) + "|" + Value(static_cast<double>(sum)).ToString()};

    struct Case {
        std::string sql;
        std::vector<std::string> want;
    };
    const std::vector<Case> cases = {
        {"SELECT s.name, x.c FROM small s JOIN (SELECT k, count(*) AS c FROM big GROUP BY k) x ON s.k = x.k", grouped},
        {"SELECT count(*), sum(x.id) FROM small s JOIN (SELECT id, k FROM big WHERE id <= 100000) x ON s.k = x.k", scanned},
        {"SELECT s.name, v.k FROM small s JOIN (VALUES (1), (5), (70)) v (k) ON s.k = v.k", {"n1|1", "n5|5"}},
    };
    struct Config {
        unsigned threads;
        bool spill;
    };
    for (const Case& c : cases) {
        for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
            for (int side : {0, 1}) {
                for (const Config config : {Config{1, false}, Config{18, false}, Config{18, true}}) {
                    const BuildSideScope build(side);
                    QueryOptions options;
                    options.threads = config.threads;
                    options.spill_everything = config.spill;
                    options.forced_join_order = order;
                    const auto result = db_->ExecuteSQL(c.sql, options);
                    EXPECT_EQ(SortedRows(result), c.want) << c.sql << " order " << order[0] << order[1] << " build " << side << " threads " << config.threads << (config.spill ? " spilled" : "");
                }
            }
        }
    }

    // An unordered LIMIT in the joined subquery: counted above the join it answers
    // on either side. Streaming through the join into the result, it's refused.
    const std::string refused = "0A000 the parallel executor can't run a LIMIT below a join";
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        for (int side : {0, 1}) {
            for (const Config config : {Config{1, false}, Config{18, false}, Config{18, true}}) {
                const BuildSideScope build(side);
                QueryOptions options;
                options.threads = config.threads;
                options.spill_everything = config.spill;
                options.forced_join_order = order;
                const std::string where = "order " + std::to_string(order[0]) + std::to_string(order[1]) + " build " + std::to_string(side) +
                                          " threads " + std::to_string(config.threads) + (config.spill ? " spilled" : "");
                for (const std::string sql : {"SELECT count(*) FROM big b JOIN (SELECT id FROM big LIMIT 500) x ON b.id = x.id",
                                              "SELECT count(*) FROM big b JOIN (SELECT id FROM big LIMIT 500 OFFSET 70000) x ON b.id = x.id"}) {
                    EXPECT_EQ(SortedRows(db_->ExecuteSQL(sql, options)), (std::vector<std::string>{"500"})) << sql << " " << where;
                }

                // x is the right child in order 0 1, and side 0 builds the right child.
                const bool x_builds = (order[1] == 1) == (side == 0);
                const std::string rows = "SELECT x.id FROM big b JOIN (SELECT id FROM big LIMIT 500) x ON b.id = x.id";
                const std::string outcome = StateOf([&] {
                    const auto result = db_->ExecuteSQL(rows, options);
                    EXPECT_EQ(result.tuples.size(), 500u) << where;
                });
                EXPECT_EQ(outcome, x_builds ? "no error" : refused) << where;
            }
        }
    }

    // The derived side is a join child in both orders.
    for (const std::vector<int>& order : {std::vector<int>{0, 1}, std::vector<int>{1, 0}}) {
        Planner planner = db_->MakePlanner(QueryOptions{});
        planner.SetForcedJoinOrder(order);
        const auto plan = planner.PlanQuery(std::move(*Parser(cases[0].sql).ParseQuery()), CteScope{});
        const PlanNode* join = FindType(*plan, PlanNodeType::HASH_JOIN);
        ASSERT_NE(join, nullptr);
        const size_t derived = order[0] == 1 ? 0 : 1;
        EXPECT_EQ(join->children[derived]->type, PlanNodeType::PROJECTION);
        EXPECT_EQ(join->children[1 - derived]->type, PlanNodeType::SEQ_SCAN);
    }
}

// The learned model only ever saw tables, so a subtree slot means it isn't asked.
#ifdef SHILMANDB_HAS_LIBTORCH
TEST_F(ParallelDerivedTablePlanTest, LearnedModelNotAsked) {
    const std::string file = (std::filesystem::temp_directory_path() / ("shilmandb_derived_learned_" + std::to_string(::getpid()) + ".db")).string();
    std::filesystem::remove(file);
    {
        Database db(file, DEFAULT_BUFFER_POOL_SIZE, EvictionPolicyKind::LRU, "", JOIN_MODEL_PATH);
        test::LoadColumnarInts(db, "a", Schema({Column("a_k", TypeId::INTEGER), Column("a_v", TypeId::INTEGER)}), {{1, 10}, {2, 20}, {3, 30}});
        test::LoadColumnarInts(db, "b", Schema({Column("b_k", TypeId::INTEGER), Column("b_w", TypeId::INTEGER)}), {{1, 100}, {2, 200}});
        test::LoadColumnarInts(db, "c", Schema({Column("c_k", TypeId::INTEGER), Column("c_x", TypeId::INTEGER)}), {{1, 6}});

        // Tables alone ask the model.
        const auto tables = db.ExplainJoinOrder("SELECT * FROM a JOIN b ON a.a_k = b.b_k JOIN c ON b.b_k = c.c_k");
        EXPECT_FALSE(tables.model_order.empty());
        EXPECT_TRUE(tables.source == JoinOrderSource::LEARNED || tables.source == JoinOrderSource::LEARNED_REJECTED);

        for (const std::string sql : {"SELECT * FROM a JOIN (SELECT b_k FROM b) x ON a.a_k = x.b_k JOIN c ON x.b_k = c.c_k",
                                      "SELECT * FROM a JOIN (VALUES (1), (2)) v (k) ON a.a_k = v.k JOIN c ON v.k = c.c_k",
                                      "SELECT * FROM (SELECT b.b_k FROM b JOIN c ON b.b_k = c.c_k) x JOIN a ON x.b_k = a.a_k"}) {
            const auto info = db.ExplainJoinOrder(sql);
            EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL) << sql;
            EXPECT_TRUE(info.model_order.empty()) << sql;
            EXPECT_EQ(db.ExecuteSQL(sql).tuples.size(), 1u) << sql;
        }
    }
    std::filesystem::remove(file);
}
#endif

// Only the outermost level fills the join report; a subtree slot's scan_rows
// is what its subtree hands up. A VALUES statement reports no join.
TEST_F(ParallelDerivedTablePlanTest, ReportsTheOutermostLevelOnly) {
    const std::string sql = "SELECT count(*) FROM small s JOIN (SELECT b.k FROM big b JOIN small s2 ON b.k = s2.k) x ON s.k = x.k";
    const Planned p = PlanFor(sql);
    EXPECT_EQ(p.info.tables, (std::vector<std::string>{"small", "x"}));
    EXPECT_EQ(p.info.order.size(), 2u);
    EXPECT_EQ(p.steps.size(), 2u);
    EXPECT_EQ(p.scans.size(), 2u);

    QueryOptions options;
    options.threads = 1;
    options.analyze = true;
    const auto result = db_->ExecuteSQL(sql, options);
    EXPECT_EQ(result.profile.join.tables, (std::vector<std::string>{"small", "x"}));
    ASSERT_EQ(result.profile.scan_rows.size(), 2u);
    std::vector<uint64_t> scan_rows = result.profile.scan_rows;
    std::sort(scan_rows.begin(), scan_rows.end());
    EXPECT_EQ(scan_rows, (std::vector<uint64_t>{60, 84000}));
    EXPECT_EQ(result.profile.step_rows.size(), 2u);
    EXPECT_EQ(db_->ExplainJoinOrder(sql).tables, p.info.tables);

    for (const std::string values : {"VALUES (1), (2)", "VALUES (2), (1) ORDER BY 1 LIMIT 1"}) {
        const auto info = db_->ExplainJoinOrder(values);
        EXPECT_TRUE(info.tables.empty()) << values;
        EXPECT_TRUE(info.order.empty()) << values;
        EXPECT_EQ(info.source, JoinOrderSource::SINGLE_TABLE) << values;
        const auto rows = db_->ExecuteSQL(values, options);
        EXPECT_TRUE(rows.profile.scan_rows.empty() && rows.profile.step_rows.empty()) << values;
    }
    EXPECT_EQ(SortedRows(db_->ExecuteSQL("VALUES (2), (1) ORDER BY 1 LIMIT 1")), (std::vector<std::string>{"1"}));
}

// Every level's columns come from one counter, so ids never repeat across levels,
// and a self-join of two subqueries over one table binds each side to its own.
TEST_F(ParallelDerivedTablePlanTest, IdsAreUniqueAcrossLevels) {
    const std::string sql = "SELECT x.k, y.name FROM (SELECT k FROM small WHERE k < 3) x JOIN (SELECT k, name FROM small) y ON x.k = y.k";
    const Planned p = PlanFor(sql);
    std::vector<uint32_t> ids;
    MadeIds(*p.plan, ids);
    EXPECT_EQ(std::count(ids.begin(), ids.end(), 0u), 0);
    EXPECT_EQ(std::set<uint32_t>(ids.begin(), ids.end()).size(), ids.size());
    EXPECT_EQ(SortedRows(Run(sql)), (std::vector<std::string>{"0|n0", "1|n1", "2|n2"}));
    EXPECT_EQ(SortedRows(Run("SELECT count(*) FROM (SELECT k FROM small) x JOIN (SELECT k FROM small) y ON x.k = y.k")), (std::vector<std::string>{"60"}));
}

// Column aliases rename a table's columns for names only: its scan's terms keep the
// table's own names, so an index or a row-group skip reads the right column.
TEST_F(ParallelDerivedTablePlanTest, RenamedColumnsUseTheirTableNames) {
    // x.a is pairs.b here, and pairs has an index on its own a.
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(SortedRows(Run("SELECT count(*) FROM pairs AS x (b, a) WHERE x.a = 5", threads)), (std::vector<std::string>{"700"}));
        EXPECT_EQ(SortedRows(Run("SELECT x.b, x.a FROM pairs AS x (b, a) WHERE x.b = 65600", threads)), (std::vector<std::string>{"65600|0"}));
        EXPECT_EQ(SortedRows(Run("SELECT count(*) FROM pairs AS x (b, a) JOIN small s ON x.a = s.k WHERE x.b < 200", threads)),
                  (std::vector<std::string>{"119"}));
    }
}

// VALUES rows past one batch, decimals of different scales and widths, NULLs and strings.
TEST_F(ParallelDerivedTablePlanTest, ValuesRowsWithColumns) {
    std::string many = "SELECT count(*), sum(x), min(x), max(x) FROM (VALUES ";
    for (int i = 1; i <= 5000; ++i) many += (i > 1 ? ", (" : "(") + std::to_string(i) + ")";
    many += ") v (x)";
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(SortedRows(Run(many, threads)), (std::vector<std::string>{"5000|12502500.0|1|5000"}));
    }

    const auto mixed = Run("SELECT x, s FROM (VALUES (1, 'a'), (2.25, NULL), (NULL, 'c'), (-3.5, 'd')) v (x, s)");
    EXPECT_EQ(SortedRows(mixed), (std::vector<std::string>{"-3.5|d", "1.0|a", "2.25|NULL", "NULL|c"}));
    EXPECT_EQ(mixed.schema.GetColumn(0).type, TypeId::DECIMAL);
    EXPECT_EQ(mixed.schema.GetColumn(1).type, TypeId::VARCHAR);

    // A value past 64 bits at the column's scale is held wide, exactly.
    EXPECT_EQ(SortedRows(Run("SELECT x * 2 FROM (VALUES (1), (1234567890123456789.5)) v (x) WHERE x > 2")).size(), 1u);
    EXPECT_EQ(SortedRows(Run("SELECT count(*) FROM (VALUES (1), (1234567890123456789.5)) v (x) WHERE x = 1234567890123456789.5")),
              (std::vector<std::string>{"1"}));

    // Dates read from strings beside a date, and a CASE beside a string.
    EXPECT_EQ(SortedRows(Run("SELECT d FROM (VALUES (DATE '2024-01-31'), ('2024-02-29')) v (d) WHERE d > DATE '2024-02-01'")),
              (std::vector<std::string>{"2024-02-29"}));
    EXPECT_EQ(SortedRows(Run("VALUES ('x'), (CASE WHEN 1 = 1 THEN 'y' END)")), (std::vector<std::string>{"x", "y"}));
}

// The database plans derived tables and VALUES; the bare planner, the frozen
// reference's, still refuses them, and Parse() still refuses a VALUES statement.
TEST_F(ParallelDerivedTablePlanTest, BarePlannerStillRefuses) {
    const auto bare = [](const std::string& sql) {
        return StateOf([&] {
            Planner planner(db_->GetCatalog());
            (void)planner.Plan(std::move(*Parser(sql).Parse()));
        });
    };
    EXPECT_EQ(bare("SELECT * FROM (SELECT k FROM small) x"), "0A000 a subquery in FROM isn't supported yet");
    EXPECT_EQ(bare("SELECT * FROM (VALUES (1)) v"), "0A000 VALUES isn't supported yet");
    EXPECT_EQ(bare("SELECT x.q FROM big x (q) WHERE x.q < 3"), "0A000 column aliases on a table isn't supported yet");
    EXPECT_EQ(bare("SELECT 1 FROM small, big AS x (q) JOIN nope ON true"), "0A000 column aliases on a table isn't supported yet");
    EXPECT_EQ(SortedRows(Run("SELECT x.q FROM big x (q) WHERE x.q < 3")), (std::vector<std::string>{"1", "2"}));
    EXPECT_EQ(StateOf([] { (void)Parser("VALUES (1)").Parse(); }), "0A000 VALUES isn't supported yet");
    EXPECT_EQ(StateOf([] {
                  Planner planner(db_->GetCatalog());
                  (void)planner.PlanQuery(std::move(*Parser("VALUES (1)").ParseQuery()), CteScope{});
              }),
              "0A000 VALUES isn't supported yet");

    // WITH and set operations wait for their own planning, in derived tables too.
    EXPECT_EQ(StateOf([] { (void)Run("SELECT * FROM (WITH c AS (SELECT 1) SELECT * FROM c) x"); }), "0A000 WITH isn't supported yet");
    EXPECT_EQ(StateOf([] { (void)Run("SELECT * FROM (SELECT 1 UNION SELECT 2) x"); }), "0A000 UNION isn't supported yet");
    EXPECT_EQ(StateOf([] { (void)db_->ExplainJoinOrder("SELECT 1 INTERSECT SELECT 2"); }), "0A000 INTERSECT isn't supported yet");

    // Postgres's order across FROM items: a duplicate before a later unknown table.
    for (const auto& run : {std::function<void(const std::string&)>([](const std::string& sql) { (void)Run(sql); }),
                            std::function<void(const std::string&)>([&](const std::string& sql) {
                                Planner planner(db_->GetCatalog());
                                (void)planner.Plan(std::move(*Parser(sql).Parse()));
                            })}) {
        EXPECT_EQ(StateOf([&] { run("SELECT 1 FROM small, small, nope"); }), "42712 table name \"small\" specified more than once");
        EXPECT_EQ(StateOf([&] { run("SELECT 1 FROM nope, small, small"); }), "42P01 Table not found: nope");
    }
}

}  // namespace shilmandb
