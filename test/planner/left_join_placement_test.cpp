#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {

// Where a LEFT join's terms land in the database's plans: its ON stays whole
// (right-only terms filter the right scan), WHERE terms on its right table sit above it.
class LeftJoinPlacementTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() /
                 ("shilmandb_left_join_placement_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        // Join columns, in order: a_k@0 a_v@1 | b_k@2 b_w@3 b_x@4 | c_k@5 c_x@6.
        test::LoadColumnarInts(*db_, "a", Schema({Column("a_k", TypeId::INTEGER), Column("a_v", TypeId::INTEGER)}),
                               {{1, 10}, {2, 20}, {3, 30}});
        test::LoadColumnarInts(*db_, "b",
                               Schema({Column("b_k", TypeId::INTEGER), Column("b_w", TypeId::INTEGER), Column("b_x", TypeId::INTEGER)}),
                               {{1, 100, 5}, {2, 200, 6}});
        test::LoadColumnarInts(*db_, "c", Schema({Column("c_k", TypeId::INTEGER), Column("c_x", TypeId::INTEGER)}), {{1, 6}});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // A plan from the database's planner, with its per-slot scan nodes and join record.
    struct Planned {
        std::unique_ptr<PlanNode> plan;
        std::vector<const PlanNode*> scans;  // per table slot: its scan, or the filter on it
        JoinOrderInfo info;
    };

    Planned PlanFor(const std::string& sql) const {
        Planner planner = db_->MakePlanner(QueryOptions{});
        Planned out;
        out.plan = planner.Plan(std::move(*Parser(sql).Parse()));
        out.scans = planner.GetScanNodes();
        out.info = planner.GetJoinOrderInfo();
        return out;
    }

    // The node whose child is `child`, or null.
    static const PlanNode* ParentOf(const PlanNode& root, const PlanNode* child) {
        for (const auto& c : root.children) {
            if (c.get() == child) return &root;
            if (const PlanNode* found = ParentOf(*c, child)) return found;
        }
        return nullptr;
    }

    // The first node of this type, depth first, or null.
    static const PlanNode* FindType(const PlanNode& root, PlanNodeType type) {
        if (root.type == type) return &root;
        for (const auto& c : root.children) {
            if (const PlanNode* found = FindType(*c, type)) return found;
        }
        return nullptr;
    }

    // A join's type; a node that isn't a join fails the test.
    static JoinType TypeOf(const PlanNode& join) {
        if (join.type == PlanNodeType::HASH_JOIN) return static_cast<const HashJoinPlanNode&>(join).join_type;
        if (join.type == PlanNodeType::NESTED_LOOP_JOIN) return static_cast<const NestedLoopJoinPlanNode&>(join).join_type;
        ADD_FAILURE() << "node type " << static_cast<int>(join.type) << " isn't a join";
        return JoinType::INNER;
    }

    // A filter's or a join's predicate as text.
    static std::string PredicateOf(const PlanNode& node) {
        switch (node.type) {
            case PlanNodeType::FILTER: return test::ExprText(static_cast<const FilterPlanNode&>(node).predicate.get());
            case PlanNodeType::HASH_JOIN: return test::ExprText(static_cast<const HashJoinPlanNode&>(node).join_predicate.get());
            case PlanNodeType::NESTED_LOOP_JOIN: return test::ExprText(static_cast<const NestedLoopJoinPlanNode&>(node).predicate.get());
            default: return "not a filter or join";
        }
    }

    // A table scan's skip copies as text; anything else reads "not a seq scan".
    static std::string SkipsOf(const PlanNode& node) {
        if (node.type != PlanNodeType::SEQ_SCAN) return "not a seq scan";
        return test::ExprListText(static_cast<const SeqScanPlanNode&>(node).skip_conjuncts);
    }

    // Each output column's nullable flag.
    static std::vector<bool> NullableOf(const PlanNode& node) {
        std::vector<bool> out;
        for (const auto& column : node.output_schema.GetColumns()) out.push_back(column.nullable);
        return out;
    }

    // What fn throws as a DatabaseException, or "no error".
    static std::string ErrorOf(const std::function<void()>& fn) {
        try {
            fn();
        } catch (const DatabaseException& e) {
            return e.what();
        }
        return "no error";
    }

    // The query's rows on this many threads, cells joined by '|', NULL as "NULL", sorted;
    // in a forced join order when one is given.
    std::vector<std::string> RowsAt(const std::string& sql, unsigned threads = 1, std::optional<std::vector<int>> order = std::nullopt) const {
        QueryOptions options;
        options.threads = threads;
        options.forced_join_order = std::move(order);
        const QueryResult result = db_->ExecuteSQL(sql, options);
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

    // Two more tables, p and q, that share the column name id.
    void LoadSharedId() const {
        test::LoadColumnarInts(*db_, "p", Schema({Column("id", TypeId::INTEGER), Column("p_v", TypeId::INTEGER)}), {{1, 10}, {2, 20}, {3, 30}});
        test::LoadColumnarInts(*db_, "q",
                               Schema({Column("id", TypeId::INTEGER), Column("q_p", TypeId::INTEGER), Column("q_w", TypeId::INTEGER)}),
                               {{1, 10, 100}, {2, 10, 200}, {3, 30, 300}});
    }
};

TEST_F(LeftJoinPlacementTest, RightOnlyOnTermFiltersTheRightScan) {
    const auto p = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_x > 5");
    const PlanNode* join = ParentOf(*p.plan, p.scans[1]);
    ASSERT_NE(join, nullptr);
    ASSERT_EQ(join->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*join), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*join), "(a.a_k@0 = b.b_k@2)");

    // The right-only term filters b's scan and gives it a skip copy.
    ASSERT_EQ(p.scans[1]->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*p.scans[1]), "(b.b_x@2 > INTEGER:5)");
    EXPECT_EQ(SkipsOf(*p.scans[1]->children[0]), "(b.b_x@? > INTEGER:5)");
    EXPECT_EQ(SkipsOf(*p.scans[0]), "none");

    // Nothing filters above the join, and b's columns may be NULL from it on.
    EXPECT_EQ(ParentOf(*p.plan, join), p.plan.get());
    EXPECT_EQ(NullableOf(*join), (std::vector<bool>{false, false, true, true, true}));
    EXPECT_EQ(NullableOf(*p.plan), (std::vector<bool>{false, false, true, true, true}));
    EXPECT_NE(test::DumpPlan(*p.plan).find("HashJoin LEFT\n"), std::string::npos);

    // An ON with only a right-only term: a loop join with no predicate.
    const auto only = PlanFor("SELECT * FROM a LEFT JOIN b ON b.b_x > 5");
    const PlanNode* loop = ParentOf(*only.plan, only.scans[1]);
    ASSERT_NE(loop, nullptr);
    ASSERT_EQ(loop->type, PlanNodeType::NESTED_LOOP_JOIN);
    EXPECT_EQ(TypeOf(*loop), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*loop), "none");
    EXPECT_EQ(PredicateOf(*only.scans[1]), "(b.b_x@2 > INTEGER:5)");
    EXPECT_NE(test::DumpPlan(*only.plan).find("NestedLoopJoin LEFT\n"), std::string::npos);
}

TEST_F(LeftJoinPlacementTest, LeftOnlyOnTermStaysInTheJoin) {
    // The key goes first wherever it's written; the left-only term stays inside the match.
    for (const std::string sql : {"SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND a.a_v > 20",
                                  "SELECT * FROM a LEFT JOIN b ON a.a_v > 20 AND a.a_k = b.b_k"}) {
        const auto p = PlanFor(sql);
        const PlanNode* join = ParentOf(*p.plan, p.scans[1]);
        ASSERT_NE(join, nullptr) << sql;
        ASSERT_EQ(join->type, PlanNodeType::HASH_JOIN) << sql;
        EXPECT_EQ(TypeOf(*join), JoinType::LEFT) << sql;
        EXPECT_EQ(PredicateOf(*join), "((a.a_k@0 = b.b_k@2) AND (a.a_v@1 > INTEGER:20))") << sql;

        // a's rows are never filtered by its own ON term.
        EXPECT_EQ(p.scans[0]->type, PlanNodeType::SEQ_SCAN) << sql;
        EXPECT_EQ(SkipsOf(*p.scans[0]), "none") << sql;
        EXPECT_EQ(p.scans[1]->type, PlanNodeType::SEQ_SCAN) << sql;
        EXPECT_EQ(ParentOf(*p.plan, join), p.plan.get()) << sql;
    }

    // No key: a loop join holding every term, both-sides and column-free ones included.
    const auto p = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_v < b.b_x AND 1 = 1");
    const PlanNode* loop = ParentOf(*p.plan, p.scans[1]);
    ASSERT_NE(loop, nullptr);
    ASSERT_EQ(loop->type, PlanNodeType::NESTED_LOOP_JOIN);
    EXPECT_EQ(TypeOf(*loop), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*loop), "((a.a_v@1 < b.b_x@4) AND (INTEGER:1 = INTEGER:1))");
    EXPECT_EQ(ParentOf(*p.plan, loop), p.plan.get());
}

TEST_F(LeftJoinPlacementTest, WhereOnTheRightSideSitsAboveTheJoin) {
    // The anti-join: b's term filters above the join; a's still pushes down.
    const auto anti = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE b.b_w IS NULL AND a.a_v > 10");
    // b's LEFT join needs a first, so the search finds one order (once WRITTEN, now searched).
    EXPECT_EQ(anti.info.order, (std::vector<int>{0, 1}));
    EXPECT_EQ(anti.info.source, JoinOrderSource::CLASSICAL);
    ASSERT_EQ(anti.scans[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*anti.scans[0]), "(a.a_v@1 > INTEGER:10)");
    EXPECT_EQ(anti.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*anti.scans[1]), "none");
    const PlanNode* join = ParentOf(*anti.plan, anti.scans[1]);
    ASSERT_NE(join, nullptr);
    EXPECT_EQ(PredicateOf(*join), "(a.a_k@0 = b.b_k@2)");
    const PlanNode* above = ParentOf(*anti.plan, join);
    ASSERT_NE(above, nullptr);
    ASSERT_EQ(above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*above), "(b.b_w@3 IS NULL)");
    EXPECT_EQ(NullableOf(*above), (std::vector<bool>{false, false, true, true, true}));

    // A two-table term reading b sits above the join too. (A term every b-less row fails,
    // such as a.a_v < b.b_x alone, makes the join inner now, so these keep b's NULLs.)
    const auto both = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE a.a_v < b.b_x OR b.b_x IS NULL");
    const PlanNode* both_join = ParentOf(*both.plan, both.scans[1]);
    ASSERT_NE(both_join, nullptr);
    EXPECT_EQ(PredicateOf(*both_join), "(a.a_k@0 = b.b_k@2)");
    const PlanNode* both_above = ParentOf(*both.plan, both_join);
    ASSERT_NE(both_above, nullptr);
    ASSERT_EQ(both_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*both_above), "((a.a_v@1 < b.b_x@4) OR (b.b_x@4 IS NULL))");

    // Through a later LEFT join: never in that join's predicate, a filter above it.
    const auto later = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k LEFT JOIN c ON a.a_k = c.c_k WHERE b.b_x = c.c_x OR c.c_x IS NULL");
    const PlanNode* b_join = ParentOf(*later.plan, later.scans[1]);
    const PlanNode* c_join = ParentOf(*later.plan, later.scans[2]);
    ASSERT_NE(b_join, nullptr);
    ASSERT_NE(c_join, nullptr);
    EXPECT_EQ(ParentOf(*later.plan, b_join), c_join);
    EXPECT_EQ(TypeOf(*c_join), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*c_join), "(a.a_k@0 = c.c_k@5)");
    const PlanNode* c_above = ParentOf(*later.plan, c_join);
    ASSERT_NE(c_above, nullptr);
    ASSERT_EQ(c_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*c_above), "((b.b_x@4 = c.c_x@6) OR (c.c_x@6 IS NULL))");
    EXPECT_EQ(NullableOf(*c_join), (std::vector<bool>{false, false, true, true, true, true, true}));

    // Through a later inner join: c must come after b, that join's step takes the term
    // (a filter right on it, the OR not being a key), and b stays nullable.
    const auto inner = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k JOIN c ON a.a_k = c.c_k WHERE b.b_x = c.c_x OR b.b_x IS NULL");
    EXPECT_EQ(inner.info.order, (std::vector<int>{0, 1, 2}));
    const PlanNode* inner_join = ParentOf(*inner.plan, inner.scans[2]);
    ASSERT_NE(inner_join, nullptr);
    ASSERT_EQ(inner_join->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*inner_join), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*inner_join), "(a.a_k@0 = c.c_k@5)");
    EXPECT_EQ(ParentOf(*inner.plan, ParentOf(*inner.plan, inner.scans[1])), inner_join);
    EXPECT_EQ(NullableOf(*inner_join), (std::vector<bool>{false, false, true, true, true, false, false}));
    const PlanNode* inner_above = ParentOf(*inner.plan, inner_join);
    ASSERT_NE(inner_above, nullptr);
    ASSERT_EQ(inner_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*inner_above), "((b.b_x@4 = c.c_x@6) OR (b.b_x@4 IS NULL))");
}

TEST_F(LeftJoinPlacementTest, LaterJoinsReadingAnEarlierNullableTable) {
    // A later LEFT join keyed on b, which the first LEFT join may leave NULL.
    const std::string keyed = "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k LEFT JOIN c ON b.b_x = c.c_x";
    const auto k = PlanFor(keyed);
    const PlanNode* k_b = ParentOf(*k.plan, k.scans[1]);
    const PlanNode* k_c = ParentOf(*k.plan, k.scans[2]);
    ASSERT_NE(k_b, nullptr);
    ASSERT_NE(k_c, nullptr);
    EXPECT_EQ(ParentOf(*k.plan, k_b), k_c);
    ASSERT_EQ(k_c->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*k_c), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*k_c), "(b.b_x@4 = c.c_x@6)");
    EXPECT_EQ(ParentOf(*k.plan, k_c), k.plan.get());
    EXPECT_EQ(k.scans[1]->type, PlanNodeType::SEQ_SCAN);
    // a 3 finds no b, so its NULL b_x finds no c either.
    EXPECT_EQ(RowsAt(keyed), (std::vector<std::string>{"1|10|1|100|5|NULL|NULL", "2|20|2|200|6|1|6", "3|30|NULL|NULL|NULL|NULL|NULL"}));

    // A later ON term reading only b stays in that match, never on b's scan.
    const std::string on_b = "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k LEFT JOIN c ON a.a_k = c.c_k AND b.b_w < 150";
    const auto o = PlanFor(on_b);
    const PlanNode* o_c = ParentOf(*o.plan, o.scans[2]);
    ASSERT_NE(o_c, nullptr);
    EXPECT_EQ(TypeOf(*o_c), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*o_c), "((a.a_k@0 = c.c_k@5) AND (b.b_w@3 < INTEGER:150))");
    EXPECT_EQ(ParentOf(*o.plan, o_c), o.plan.get());
    EXPECT_EQ(o.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*o.scans[1]), "none");
    EXPECT_EQ(RowsAt(on_b), (std::vector<std::string>{"1|10|1|100|5|1|6", "2|20|2|200|6|NULL|NULL", "3|30|NULL|NULL|NULL|NULL|NULL"}));

    // An inner ON reading only b filters right above b's LEFT join; c joins as a cross
    // product, which the search may now put first. (ON b.b_x = 6 alone makes b's join
    // inner now, so this ON keeps b's NULLs.)
    const std::string inner_on_b = "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k JOIN c ON b.b_x = 6 OR b.b_x IS NULL";
    const auto i = PlanFor(inner_on_b);
    const PlanNode* i_b = ParentOf(*i.plan, i.scans[1]);
    ASSERT_NE(i_b, nullptr);
    EXPECT_EQ(TypeOf(*i_b), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*i_b), "(a.a_k@2 = b.b_k@4)");
    const PlanNode* i_above = ParentOf(*i.plan, i_b);
    ASSERT_NE(i_above, nullptr);
    ASSERT_EQ(i_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(i.info.order, (std::vector<int>{2, 0, 1}));
    EXPECT_EQ(PredicateOf(*i_above), "((b.b_x@6 = INTEGER:6) OR (b.b_x@6 IS NULL))");
    const PlanNode* i_c = FindType(*i.plan, PlanNodeType::NESTED_LOOP_JOIN);
    ASSERT_NE(i_c, nullptr);
    EXPECT_EQ(TypeOf(*i_c), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*i_c), "none");
    EXPECT_EQ(RowsAt(inner_on_b), (std::vector<std::string>{"2|20|2|200|6|1|6", "3|30|NULL|NULL|NULL|1|6"}));
}

TEST_F(LeftJoinPlacementTest, NoSkipCopyOrIndexBoundFromTheNullableSide) {
    ASSERT_NE(db_->GetCatalog()->CreateIndex("b_w_idx", "b", "b_w"), nullptr);
    db_->SetColumnarScanCosts(ColumnarScanCosts{0.0, 0.0, -1.0, 0.0});  // any index wins

    // Inner: the WHERE term becomes b's index bound.
    const auto inner = PlanFor("SELECT * FROM a JOIN b ON a.a_k = b.b_k WHERE b.b_w = 100");
    const PlanNode* inner_index = FindType(*inner.plan, PlanNodeType::INDEX_SCAN);
    ASSERT_NE(inner_index, nullptr);
    EXPECT_EQ(static_cast<const IndexScanPlanNode*>(inner_index)->index_name, "b_w_idx");

    // LEFT, in WHERE: b's plain scan, no skip copy, the term above the join. (WHERE
    // b.b_w = 100 alone makes the join inner now, which bounds the index: below.)
    const std::string where_sql = "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE b.b_w = 100 OR b.b_w IS NULL";
    const auto where = PlanFor(where_sql);
    EXPECT_EQ(FindType(*where.plan, PlanNodeType::INDEX_SCAN), nullptr);
    EXPECT_EQ(where.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*where.scans[1]), "none");
    const PlanNode* where_join = ParentOf(*where.plan, where.scans[1]);
    ASSERT_NE(where_join, nullptr);
    const PlanNode* where_above = ParentOf(*where.plan, where_join);
    ASSERT_NE(where_above, nullptr);
    ASSERT_EQ(where_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*where_above), "((b.b_w@3 = INTEGER:100) OR (b.b_w@3 IS NULL))");
    // a 2's b row fails the filter; a 3's padded row has a NULL b_w.
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(RowsAt(where_sql, threads), (std::vector<std::string>{"1|10|1|100|5", "3|30|NULL|NULL|NULL"})) << threads << " threads";
    }

    // A strict WHERE term makes the join inner, so it bounds b's index as an inner join's would.
    const std::string strict_sql = "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE b.b_w = 100";
    const auto strict = PlanFor(strict_sql);
    ASSERT_EQ(strict.scans[1]->type, PlanNodeType::INDEX_SCAN);
    EXPECT_EQ(static_cast<const IndexScanPlanNode*>(strict.scans[1])->index_name, "b_w_idx");
    EXPECT_EQ(test::DumpPlan(*strict.plan).find("LEFT"), std::string::npos);
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(RowsAt(strict_sql, threads), (std::vector<std::string>{"1|10|1|100|5"})) << threads << " threads";
    }

    // LEFT, in ON: the right-only term may bound b's index.
    const std::string on_sql = "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_w = 100";
    const auto on = PlanFor(on_sql);
    ASSERT_EQ(on.scans[1]->type, PlanNodeType::INDEX_SCAN);
    const auto* bound = static_cast<const IndexScanPlanNode*>(on.scans[1]);
    EXPECT_EQ(bound->index_name, "b_w_idx");
    EXPECT_EQ(test::KeyText(bound->low_key), "INTEGER:100");
    EXPECT_EQ(test::KeyText(bound->high_key), "INTEGER:100");
    const PlanNode* on_join = ParentOf(*on.plan, on.scans[1]);
    ASSERT_NE(on_join, nullptr);
    EXPECT_EQ(PredicateOf(*on_join), "(a.a_k@0 = b.b_k@2)");
    EXPECT_EQ(ParentOf(*on.plan, on_join), on.plan.get());
    // The index reads only b 1, so a 2 and a 3 go out padded.
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(RowsAt(on_sql, threads), (std::vector<std::string>{"1|10|1|100|5", "2|20|NULL|NULL|NULL", "3|30|NULL|NULL|NULL"}))
            << threads << " threads";
    }
}

TEST_F(LeftJoinPlacementTest, CaseInAnOnTermStaysInTheMatchUnlessItReadsOnlyTheRightTable) {
    // The CASE reads a's column, so the term decides a match inside the join.
    const std::string sql = "SELECT a.a_k, b.b_w FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_w = CASE WHEN a.a_v > 15 THEN 200 ELSE 999 END";
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(RowsAt(sql, threads), (std::vector<std::string>{"1|NULL", "2|200", "3|NULL"})) << threads << " threads";
    }
    const auto p = PlanFor(sql);
    const PlanNode* join = ParentOf(*p.plan, p.scans[1]);
    ASSERT_NE(join, nullptr);
    ASSERT_EQ(join->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*join), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*join), "((a.a_k@0 = b.b_k@2) AND (b.b_w@3 = CASE WHEN (a.a_v@1 > INTEGER:15) THEN INTEGER:200 ELSE INTEGER:999 END))");
    EXPECT_EQ(p.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*p.scans[1]), "none");

    // A CASE reading only b still filters b's scan.
    const std::string right_sql = "SELECT a.a_k, b.b_w FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_w = CASE WHEN b.b_x > 5 THEN 200 ELSE 0 END";
    const auto right = PlanFor(right_sql);
    ASSERT_EQ(right.scans[1]->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*right.scans[1]), "(b.b_w@1 = CASE WHEN (b.b_x@2 > INTEGER:5) THEN INTEGER:200 ELSE INTEGER:0 END)");
    const PlanNode* right_join = ParentOf(*right.plan, right.scans[1]);
    ASSERT_NE(right_join, nullptr);
    EXPECT_EQ(PredicateOf(*right_join), "(a.a_k@0 = b.b_k@2)");
    for (const unsigned threads : {1u, 18u}) {
        EXPECT_EQ(RowsAt(right_sql, threads), (std::vector<std::string>{"1|NULL", "2|200", "3|NULL"})) << threads << " threads";
    }
}

// Names resolve to their table, so a LEFT query over shared names answers as in Postgres.
// Before, binding ignored qualifiers, so these were refused with 42702.
TEST_F(LeftJoinPlacementTest, SharedColumnNamesInALeftQueryResolve) {
    LoadSharedId();
    // The anti-join: q.id reads q's id, so every p row is kept.
    EXPECT_EQ(RowsAt("SELECT p.id FROM p LEFT JOIN q ON p.id = q.q_p WHERE q.id IS NULL"), (std::vector<std::string>{"1", "2", "3"}));
    // A star lists both tables' columns, p's first.
    EXPECT_EQ(RowsAt("SELECT * FROM p LEFT JOIN q ON p.p_v = q.q_p"),
              (std::vector<std::string>{"1|10|1|10|100", "1|10|2|10|200", "2|20|NULL|NULL|NULL", "3|30|3|30|300"}));
    // In GROUP BY or an aggregate.
    EXPECT_EQ(RowsAt("SELECT COUNT(*) FROM p LEFT JOIN q ON p.p_v = q.q_p GROUP BY q.id"), (std::vector<std::string>{"1", "1", "1", "1"}));
    EXPECT_EQ(RowsAt("SELECT COUNT(q.id) FROM p LEFT JOIN q ON p.p_v = q.q_p"), (std::vector<std::string>{"3"}));
    // A self-join shares every name; each alias reads its own. Each p row meets the
    // next one, so the two p_v columns differ, and the last row finds none.
    EXPECT_EQ(RowsAt("SELECT p.p_v, t2.p_v FROM p LEFT JOIN p AS t2 ON p.id = t2.id - 1"),
              (std::vector<std::string>{"10|20", "20|30", "30|NULL"}));
    // A shared name the query never reads changes nothing.
    EXPECT_EQ(RowsAt("SELECT p.p_v, q.q_w FROM p LEFT JOIN q ON p.p_v = q.q_p"),
              (std::vector<std::string>{"10|100", "10|200", "20|NULL", "30|300"}));

    // A bare shared name is ambiguous, as in Postgres.
    const std::string bare = "SELECT p_v FROM p LEFT JOIN q ON p_v = q_p WHERE id > 1";
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExecuteSQL(bare); }), "column reference \"id\" is ambiguous");
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExplainJoinOrder(bare); }), "column reference \"id\" is ambiguous");

    // A bare ORDER BY name matching an output alias sorts that column.
    const std::string alias = "SELECT p.p_v AS id, q.q_w FROM p LEFT JOIN q ON p.p_v = q.q_p ORDER BY id";
    EXPECT_EQ(RowsAt(alias), (std::vector<std::string>{"10|100", "10|200", "20|NULL", "30|300"}));
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExplainJoinOrder(alias); }), "no error");
    // A column or an aggregate that isn't selected sorts as a hidden key; NULL last ascending.
    const auto in_order = [&](const std::string& sql) {
        const QueryResult result = db_->ExecuteSQL(sql);
        std::vector<std::string> rows;
        for (const Tuple& tuple : result.tuples) {
            std::string row;
            for (uint32_t c = 0; c < result.schema.GetColumnCount(); ++c) row += (c > 0 ? "|" : "") + tuple.GetValue(result.schema, c).ToString();
            rows.push_back(std::move(row));
        }
        return rows;
    };
    EXPECT_EQ(in_order("SELECT p.p_v AS id FROM p LEFT JOIN q ON p.p_v = q.q_p ORDER BY q.id"), (std::vector<std::string>{"10", "10", "30", "20"}));
    EXPECT_EQ(in_order("SELECT p.p_v, COUNT(*) FROM p LEFT JOIN q ON p.p_v = q.q_p GROUP BY p.p_v ORDER BY COUNT(q.id)"),
              (std::vector<std::string>{"20|1", "30|1", "10|2"}));

    // Inner joins read the same way.
    EXPECT_TRUE(RowsAt("SELECT p.id FROM p JOIN q ON p.id = q.q_p WHERE q.id IS NULL").empty());
    EXPECT_EQ(RowsAt("SELECT * FROM p JOIN q ON p.p_v = q.q_p").size(), 3u);
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExplainJoinOrder("SELECT * FROM p JOIN q ON p.id = q.id"); }), "no error");
}

TEST_F(LeftJoinPlacementTest, OrFactoringSkipsTheNullableSide) {
    // One branch keeps b's NULLs, so the LEFT join stays (b.b_x = 6 there would make it inner).
    const std::string where = " WHERE (a.a_v = 10 AND b.b_x = 5) OR (a.a_v = 30 AND b.b_x IS NULL)";

    // Inner: both tables get an implied filter.
    const auto inner = PlanFor("SELECT * FROM a JOIN b ON a.a_k = b.b_k" + where);
    const PlanNode* inner_b = inner.scans[1];
    ASSERT_EQ(inner_b->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*inner_b), "((b.b_x@2 = INTEGER:5) OR (b.b_x@2 IS NULL))");

    // LEFT: a still gets one, b none; the OR itself sits above the join.
    const auto left = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k" + where);
    ASSERT_EQ(left.scans[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*left.scans[0]), "((a.a_v@1 = INTEGER:10) OR (a.a_v@1 = INTEGER:30))");
    EXPECT_EQ(left.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*left.scans[1]), "none");
    const PlanNode* join = ParentOf(*left.plan, left.scans[1]);
    ASSERT_NE(join, nullptr);
    EXPECT_EQ(PredicateOf(*join), "(a.a_k@0 = b.b_k@2)");
    const PlanNode* above = ParentOf(*left.plan, join);
    ASSERT_NE(above, nullptr);
    ASSERT_EQ(above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*above),
              "(((a.a_v@1 = INTEGER:10) AND (b.b_x@4 = INTEGER:5)) OR ((a.a_v@1 = INTEGER:30) AND (b.b_x@4 IS NULL)))");

    // A term every branch shares on b isn't added either.
    const auto shared = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE (b.b_x IS NULL AND a.a_v = 10) OR (b.b_x IS NULL AND a.a_v = 30)");
    ASSERT_EQ(shared.scans[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*shared.scans[0]), "((a.a_v@1 = INTEGER:10) OR (a.a_v@1 = INTEGER:30))");
    EXPECT_EQ(shared.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*shared.scans[1]), "none");
    const PlanNode* shared_above = ParentOf(*shared.plan, ParentOf(*shared.plan, shared.scans[1]));
    ASSERT_NE(shared_above, nullptr);
    ASSERT_EQ(shared_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*shared_above),
              "(((b.b_x@4 IS NULL) AND (a.a_v@1 = INTEGER:10)) OR ((b.b_x@4 IS NULL) AND (a.a_v@1 = INTEGER:30)))");
}

TEST_F(LeftJoinPlacementTest, CommaTablesBeforeALeftJoin) {
    // FROM a, b LEFT JOIN c is (a x b) LEFT JOIN c. It used to run as written (WRITTEN,
    // {0, 1, 2}); now the search may start from b, the smaller table: (b x a) LEFT JOIN c.
    const std::string sql = "SELECT * FROM a, b LEFT JOIN c ON b.b_k = c.c_k WHERE a.a_k = b.b_k";
    const auto p = PlanFor(sql);
    EXPECT_EQ(p.info.order, (std::vector<int>{1, 0, 2}));
    EXPECT_EQ(p.info.source, JoinOrderSource::CLASSICAL);
    const JoinOrderInfo explained = db_->ExplainJoinOrder(sql);
    EXPECT_EQ(explained.order, (std::vector<int>{1, 0, 2}));
    EXPECT_EQ(explained.source, JoinOrderSource::CLASSICAL);

    const PlanNode* ab = ParentOf(*p.plan, p.scans[0]);
    const PlanNode* abc = ParentOf(*p.plan, p.scans[2]);
    ASSERT_NE(ab, nullptr);
    ASSERT_NE(abc, nullptr);
    EXPECT_EQ(ParentOf(*p.plan, p.scans[1]), ab);
    ASSERT_EQ(ab->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*ab), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*ab), "(a.a_k@3 = b.b_k@0)");
    ASSERT_EQ(abc->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*abc), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*abc), "(b.b_k@0 = c.c_k@5)");
    EXPECT_EQ(abc->children[0].get(), ab);
    EXPECT_EQ(NullableOf(*abc), (std::vector<bool>{false, false, false, false, false, true, true}));
    EXPECT_EQ(RowsAt(sql), (std::vector<std::string>{"1|10|1|100|5|1|6", "2|20|2|200|6|NULL|NULL"}));
    EXPECT_EQ(RowsAt(sql, 1, std::vector<int>{0, 1, 2}), RowsAt(sql));

    // No WHERE: (b LEFT JOIN c) first, then the cross product with a, the same rows
    // as (a x b) LEFT JOIN c.
    const std::string cross_sql = "SELECT * FROM a, b LEFT JOIN c ON b.b_k = c.c_k";
    const auto cross = PlanFor(cross_sql);
    EXPECT_EQ(cross.info.order, (std::vector<int>{1, 2, 0}));
    const PlanNode* cross_bc = ParentOf(*cross.plan, cross.scans[2]);
    ASSERT_NE(cross_bc, nullptr);
    EXPECT_EQ(TypeOf(*cross_bc), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*cross_bc), "(b.b_k@0 = c.c_k@3)");
    const PlanNode* cross_a = ParentOf(*cross.plan, cross.scans[0]);
    ASSERT_NE(cross_a, nullptr);
    ASSERT_EQ(cross_a->type, PlanNodeType::NESTED_LOOP_JOIN);
    EXPECT_EQ(TypeOf(*cross_a), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*cross_a), "none");
    EXPECT_EQ(cross_a->children[0].get(), cross_bc);
    EXPECT_EQ(RowsAt(cross_sql).size(), 6u);
    EXPECT_EQ(RowsAt(cross_sql, 1, std::vector<int>{0, 1, 2}), RowsAt(cross_sql));
}

// Name resolution refuses these now, with Postgres's texts; the planner's own
// "column 'c_x' is not bound" stays behind it as a backstop no SQL reaches.
TEST_F(LeftJoinPlacementTest, OnNamingALaterTableIsRefused) {
    const std::string missing = "missing FROM-clause entry for table \"c\"";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_x = c.c_x LEFT JOIN c ON a.a_k = c.c_k", missing},
        {"SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_x = c.c_x JOIN c ON a.a_k = c.c_k", missing},
        {"SELECT * FROM a LEFT JOIN b ON a_k = b_k AND c_x = 6 JOIN c ON a_k = c_k", "column \"c_x\" does not exist"}};
    for (const auto& c : cases) {
        EXPECT_EQ(ErrorOf([&] { (void)db_->ExplainJoinOrder(c.first); }), c.second) << c.first;
        EXPECT_EQ(ErrorOf([&] { (void)db_->ExecuteSQL(c.first); }), c.second) << c.first;
    }
}

// An ON sees only its own join, so a comma item before the JOINs is out of reach,
// as in Postgres. Before, this ran as (a x b) LEFT JOIN c.
TEST_F(LeftJoinPlacementTest, OnNamingACommaItemIsRefused) {
    const std::string sql = "SELECT * FROM a, b LEFT JOIN c ON a.a_k = c.c_k";
    const std::string refused = "invalid reference to FROM-clause entry for table \"a\"";
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExplainJoinOrder(sql); }), refused);
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExecuteSQL(sql); }), refused);
    EXPECT_EQ(ErrorOf([&] { (void)db_->ExecuteSQL("SELECT * FROM a, b LEFT JOIN c ON a_k = c_k"); }), "column \"a_k\" does not exist");
}

#ifdef SHILMANDB_HAS_LIBTORCH
TEST_F(LeftJoinPlacementTest, LearnedModelNotAsked) {
    // The same file, reopened with the join model loaded.
    db_.reset();
    Database db(file_, DEFAULT_BUFFER_POOL_SIZE, EvictionPolicyKind::LRU, "", JOIN_MODEL_PATH);

    // Inner joins ask the model.
    const auto inner = db.ExplainJoinOrder("SELECT * FROM a JOIN b ON a.a_k = b.b_k JOIN c ON b.b_k = c.c_k");
    EXPECT_FALSE(inner.model_order.empty());
    EXPECT_TRUE(inner.source == JoinOrderSource::LEARNED || inner.source == JoinOrderSource::LEARNED_REJECTED);

    // A query keeping a LEFT join: the classical search (it was WRITTEN), never the model.
    const auto info = db.ExplainJoinOrder("SELECT * FROM a JOIN b ON a.a_k = b.b_k LEFT JOIN c ON b.b_k = c.c_k");
    EXPECT_EQ(info.source, JoinOrderSource::CLASSICAL);
    EXPECT_TRUE(info.model_order.empty());

    // c's ON is strict on b, so b's LEFT join is inner and the model is asked.
    const auto simplified = db.ExplainJoinOrder("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k JOIN c ON b.b_k = c.c_k");
    EXPECT_FALSE(simplified.model_order.empty());
    EXPECT_TRUE(simplified.source == JoinOrderSource::LEARNED || simplified.source == JoinOrderSource::LEARNED_REJECTED);
}
#endif

}  // namespace shilmandb
