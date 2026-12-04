#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "integration/columnar_rows.hpp"
#include "parser/parser.hpp"
#include "planner/plan_dump.hpp"
#include "planner/planner.hpp"

#include <unistd.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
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
    EXPECT_EQ(anti.info.order, (std::vector<int>{0, 1}));
    EXPECT_EQ(anti.info.source, JoinOrderSource::WRITTEN);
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

    // A two-table term reading b sits above the join too.
    const auto both = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE a.a_v < b.b_x");
    const PlanNode* both_join = ParentOf(*both.plan, both.scans[1]);
    ASSERT_NE(both_join, nullptr);
    EXPECT_EQ(PredicateOf(*both_join), "(a.a_k@0 = b.b_k@2)");
    const PlanNode* both_above = ParentOf(*both.plan, both_join);
    ASSERT_NE(both_above, nullptr);
    ASSERT_EQ(both_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*both_above), "(a.a_v@1 < b.b_x@4)");

    // Through a later LEFT join: never in that join's predicate, a filter above it.
    const auto later = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k LEFT JOIN c ON a.a_k = c.c_k WHERE b.b_x = c.c_x");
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
    EXPECT_EQ(PredicateOf(*c_above), "(b.b_x@4 = c.c_x@6)");
    EXPECT_EQ(NullableOf(*c_join), (std::vector<bool>{false, false, true, true, true, true, true}));

    // Through a later inner join: that join takes it, as any inner join would, and b stays nullable.
    const auto inner = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k JOIN c ON a.a_k = c.c_k WHERE b.b_x = c.c_x");
    const PlanNode* inner_join = ParentOf(*inner.plan, inner.scans[2]);
    ASSERT_NE(inner_join, nullptr);
    ASSERT_EQ(inner_join->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*inner_join), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*inner_join), "((a.a_k@0 = c.c_k@5) AND (b.b_x@4 = c.c_x@6))");
    EXPECT_EQ(ParentOf(*inner.plan, ParentOf(*inner.plan, inner.scans[1])), inner_join);
    EXPECT_EQ(NullableOf(*inner_join), (std::vector<bool>{false, false, true, true, true, false, false}));
}

TEST_F(LeftJoinPlacementTest, NoSkipCopyOrIndexBoundFromTheNullableSide) {
    ASSERT_NE(db_->GetCatalog()->CreateIndex("b_w_idx", "b", "b_w"), nullptr);
    db_->SetColumnarScanCosts(ColumnarScanCosts{0.0, 0.0, -1.0, 0.0});  // any index wins

    // Inner: the WHERE term becomes b's index bound.
    const auto inner = PlanFor("SELECT * FROM a JOIN b ON a.a_k = b.b_k WHERE b.b_w = 100");
    const PlanNode* inner_index = FindType(*inner.plan, PlanNodeType::INDEX_SCAN);
    ASSERT_NE(inner_index, nullptr);
    EXPECT_EQ(static_cast<const IndexScanPlanNode*>(inner_index)->index_name, "b_w_idx");

    // LEFT, in WHERE: a plain scan of b, no skip copy, the term above the join.
    const auto where = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE b.b_w = 100");
    EXPECT_EQ(FindType(*where.plan, PlanNodeType::INDEX_SCAN), nullptr);
    EXPECT_EQ(where.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*where.scans[1]), "none");
    const PlanNode* where_join = ParentOf(*where.plan, where.scans[1]);
    ASSERT_NE(where_join, nullptr);
    const PlanNode* where_above = ParentOf(*where.plan, where_join);
    ASSERT_NE(where_above, nullptr);
    ASSERT_EQ(where_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*where_above), "(b.b_w@3 = INTEGER:100)");

    // LEFT, in ON: the right-only term may bound b's index.
    const auto on = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_w = 100");
    ASSERT_EQ(on.scans[1]->type, PlanNodeType::INDEX_SCAN);
    const auto* bound = static_cast<const IndexScanPlanNode*>(on.scans[1]);
    EXPECT_EQ(bound->index_name, "b_w_idx");
    EXPECT_EQ(test::KeyText(bound->low_key), "INTEGER:100");
    EXPECT_EQ(test::KeyText(bound->high_key), "INTEGER:100");
    const PlanNode* on_join = ParentOf(*on.plan, on.scans[1]);
    ASSERT_NE(on_join, nullptr);
    EXPECT_EQ(PredicateOf(*on_join), "(a.a_k@0 = b.b_k@2)");
    EXPECT_EQ(ParentOf(*on.plan, on_join), on.plan.get());
}

TEST_F(LeftJoinPlacementTest, OrFactoringSkipsTheNullableSide) {
    const std::string where = " WHERE (a.a_v = 10 AND b.b_x = 5) OR (a.a_v = 30 AND b.b_x = 6)";

    // Inner: both tables get an implied filter.
    const auto inner = PlanFor("SELECT * FROM a JOIN b ON a.a_k = b.b_k" + where);
    const PlanNode* inner_b = inner.scans[1];
    ASSERT_EQ(inner_b->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*inner_b), "((b.b_x@2 = INTEGER:5) OR (b.b_x@2 = INTEGER:6))");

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
              "(((a.a_v@1 = INTEGER:10) AND (b.b_x@4 = INTEGER:5)) OR ((a.a_v@1 = INTEGER:30) AND (b.b_x@4 = INTEGER:6)))");

    // A term every branch shares on b isn't added either.
    const auto shared = PlanFor("SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k WHERE (b.b_x = 5 AND a.a_v = 10) OR (b.b_x = 5 AND a.a_v = 30)");
    ASSERT_EQ(shared.scans[0]->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*shared.scans[0]), "((a.a_v@1 = INTEGER:10) OR (a.a_v@1 = INTEGER:30))");
    EXPECT_EQ(shared.scans[1]->type, PlanNodeType::SEQ_SCAN);
    EXPECT_EQ(SkipsOf(*shared.scans[1]), "none");
    const PlanNode* shared_above = ParentOf(*shared.plan, ParentOf(*shared.plan, shared.scans[1]));
    ASSERT_NE(shared_above, nullptr);
    ASSERT_EQ(shared_above->type, PlanNodeType::FILTER);
    EXPECT_EQ(PredicateOf(*shared_above),
              "(((b.b_x@4 = INTEGER:5) AND (a.a_v@1 = INTEGER:10)) OR ((b.b_x@4 = INTEGER:5) AND (a.a_v@1 = INTEGER:30)))");
}

TEST_F(LeftJoinPlacementTest, CommaTablesBeforeALeftJoin) {
    // FROM a, b LEFT JOIN c runs as (a x b) LEFT JOIN c.
    const std::string sql = "SELECT * FROM a, b LEFT JOIN c ON b.b_k = c.c_k WHERE a.a_k = b.b_k";
    const auto p = PlanFor(sql);
    EXPECT_EQ(p.info.order, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(p.info.source, JoinOrderSource::WRITTEN);
    const JoinOrderInfo explained = db_->ExplainJoinOrder(sql);
    EXPECT_EQ(explained.order, (std::vector<int>{0, 1, 2}));
    EXPECT_EQ(explained.source, JoinOrderSource::WRITTEN);

    const PlanNode* ab = ParentOf(*p.plan, p.scans[1]);
    const PlanNode* abc = ParentOf(*p.plan, p.scans[2]);
    ASSERT_NE(ab, nullptr);
    ASSERT_NE(abc, nullptr);
    ASSERT_EQ(ab->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*ab), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*ab), "(a.a_k@0 = b.b_k@2)");
    ASSERT_EQ(abc->type, PlanNodeType::HASH_JOIN);
    EXPECT_EQ(TypeOf(*abc), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*abc), "(b.b_k@2 = c.c_k@5)");
    EXPECT_EQ(abc->children[0].get(), ab);
    EXPECT_EQ(NullableOf(*abc), (std::vector<bool>{false, false, false, false, false, true, true}));

    // No WHERE: a cross product, then the LEFT join.
    const auto cross = PlanFor("SELECT * FROM a, b LEFT JOIN c ON b.b_k = c.c_k");
    const PlanNode* cross_ab = ParentOf(*cross.plan, cross.scans[1]);
    ASSERT_NE(cross_ab, nullptr);
    ASSERT_EQ(cross_ab->type, PlanNodeType::NESTED_LOOP_JOIN);
    EXPECT_EQ(TypeOf(*cross_ab), JoinType::INNER);
    EXPECT_EQ(PredicateOf(*cross_ab), "none");
    const PlanNode* cross_abc = ParentOf(*cross.plan, cross.scans[2]);
    ASSERT_NE(cross_abc, nullptr);
    EXPECT_EQ(TypeOf(*cross_abc), JoinType::LEFT);
    EXPECT_EQ(PredicateOf(*cross_abc), "(b.b_k@2 = c.c_k@5)");
}

TEST_F(LeftJoinPlacementTest, OnNamingALaterTableIsRefused) {
    const auto error_of = [](const std::function<void()>& fn) -> std::string {
        try {
            fn();
        } catch (const DatabaseException& e) {
            return e.what();
        }
        return "no error";
    };
    for (const std::string sql : {"SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_x = c.c_x LEFT JOIN c ON a.a_k = c.c_k",
                                  "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k AND b.b_x = c.c_x JOIN c ON a.a_k = c.c_k",
                                  "SELECT * FROM a LEFT JOIN b ON a_k = b_k AND c_x = 6 JOIN c ON a_k = c_k"}) {
        EXPECT_EQ(error_of([&] { (void)db_->ExplainJoinOrder(sql); }), "column 'c_x' is not bound") << sql;
        EXPECT_EQ(error_of([&] { (void)db_->ExecuteSQL(sql); }), "column 'c_x' is not bound") << sql;
    }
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

    for (const std::string sql : {"SELECT * FROM a JOIN b ON a.a_k = b.b_k LEFT JOIN c ON b.b_k = c.c_k",
                                  "SELECT * FROM a LEFT JOIN b ON a.a_k = b.b_k JOIN c ON b.b_k = c.c_k"}) {
        const auto info = db.ExplainJoinOrder(sql);
        EXPECT_EQ(info.source, JoinOrderSource::WRITTEN) << sql;
        EXPECT_TRUE(info.model_order.empty()) << sql;
        EXPECT_EQ(info.order, (std::vector<int>{0, 1, 2})) << sql;
    }
}
#endif

}  // namespace shilmandb
