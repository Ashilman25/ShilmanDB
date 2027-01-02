#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/constant_folder.hpp"
#include "planner/name_resolver.hpp"
#include "planner/nullability.hpp"
#include "planner/scan_columns.hpp"

#include <unistd.h>

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace shilmandb {

namespace {

const std::string kInterim = "0A000 a subquery in an expression isn't supported yet";
const std::string kPlans = "plans";
const std::string kTwoLevels = "0A000 a reference two or more query levels out isn't supported yet";
const std::string kOuterAggregate = "0A000 an aggregate of outer columns inside a subquery isn't supported yet";

// Every column reference in expr, its subqueries' included, with how deep each sits.
struct Ref {
    const ColumnRef* ref;
    uint32_t depth;
};

std::vector<Ref> RefsIn(const Expression& expr) {
    std::vector<Ref> out;
    ForEachColumnRef(expr, [&](const ColumnRef& ref, uint32_t depth) { out.push_back({&ref, depth}); });
    return out;
}

}  // namespace

// Names inside a subquery reach the enclosing query levels as Postgres's do,
// with its codes, and a correlated term is never taken for a constant.
// The tables are created but never loaded: every query here stops while it plans.
class CorrelatedNamesTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;
    uint32_t next_id_{1};
    std::vector<std::vector<ScopeItem>> scopes_;  // the last query's levels as each finished: the outermost last

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_correlated_names_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        Catalog& catalog = *db_->GetCatalog();
        // The SQL harness's fixture tables, as Postgres types them.
        ASSERT_NE(catalog.CreateTable("t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER, true), Column("name", ColumnType::Varchar(12), true),
                                                   Column("b", TypeId::BIGINT, true), Column("m", ColumnType::Numeric(10, 2), true), Column("f", ColumnType::Double(), true),
                                                   Column("d", TypeId::DATE, true)})),
                  nullptr);
        ASSERT_NE(catalog.CreateTable("u", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER), Column("name", ColumnType::Varchar(12)),
                                                   Column("qty", TypeId::INTEGER), Column("price", ColumnType::Numeric(8, 2)), Column("ship", TypeId::DATE)})),
                  nullptr);
        ASSERT_NE(catalog.CreateTable("v", Schema({Column("k", TypeId::INTEGER, true), Column("s", ColumnType::Varchar(4), true)})), nullptr);
        ASSERT_NE(catalog.CreateTable("w", Schema({Column("k", TypeId::INTEGER, true), Column("s", ColumnType::Varchar(4), true)})), nullptr);
        ASSERT_NE(catalog.CreateTable("one", Schema({Column("x", TypeId::INTEGER)})), nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // What planning sql throws, through ExecuteSQL and ExplainJoinOrder alike: its
    // SQLSTATE, a space, then its text; or "no error".
    std::string ErrorOf(const std::string& sql) const {
        const auto error = [](const auto& run) {
            try {
                run();
            } catch (const DatabaseException& e) {
                return std::string(e.State().Code()) + " " + e.what();
            }
            return std::string("no error");
        };
        QueryOptions options;
        options.threads = 1;
        const std::string executed = error([&] { (void)db_->ExecuteSQL(sql, options); });
        const std::string explained = error([&] { (void)db_->ExplainJoinOrder(sql); });
        // A query that plans fails only when it reads a table, which holds nothing.
        if (explained == "no error" && (executed == "no error" || executed.rfind("55000 ", 0) == 0)) return kPlans;
        EXPECT_EQ(executed, explained) << sql;
        return executed;
    }

    // A FROM item of a catalog table, its columns given ids as the planner gives them.
    ScopeItem TableItem(const TableRef& ref) {
        const TableInfo* info = db_->GetCatalog()->GetTable(ref.table_name);
        if (info == nullptr) throw DatabaseException(sqlstate::kUndefinedTable, "no table " + ref.table_name);
        std::vector<Column> columns = info->schema.GetColumns();
        for (Column& column : columns) column.id = next_id_++;
        ScopeItem item;
        item.range_name = ref.alias.value_or(ref.table_name);
        item.table_name = ref.table_name;
        item.columns = Schema(std::move(columns));
        return item;
    }

    // Resolves one level of plain tables, each subquery's level inside it with this level innermost.
    void ResolveLevel(SelectStatement& stmt, const std::vector<const std::vector<ScopeItem>*>& enclosing) {
        const MakeScopeItem make = [&](size_t slot, const std::vector<ScopeItem>&) {
            const size_t commas = stmt.from_clause.size();
            return TableItem(slot < commas ? stmt.from_clause[slot] : stmt.joins[slot - commas].right_table);
        };
        const PlanSubquery plan_subquery = [&](SubqueryExpr& sub, const std::vector<ScopeItem>& level) {
            std::vector<const std::vector<ScopeItem>*> inner{&level};
            inner.insert(inner.end(), enclosing.begin(), enclosing.end());
            SelectStatement& select = *sub.query->body->select;
            ResolveLevel(select, inner);
            SubqueryOutput out;
            out.columns = static_cast<uint32_t>(select.select_list.size());
            out.type = TypeId::INTEGER;
            out.type_name = "integer";
            return out;
        };
        scopes_.push_back(ResolveNames(stmt, make, next_id_, {}, enclosing, plan_subquery));
    }

    // sql's outermost SELECT, every name in it resolved.
    std::unique_ptr<QueryStatement> Resolve(const std::string& sql) {
        scopes_.clear();
        auto query = Parser(sql).ParseQuery();
        ResolveLevel(*query->body->select, {});
        return query;
    }

    // The id the scope item at `slot` of the outermost level gives column `name`.
    uint32_t OuterId(size_t slot, const std::string& name) const {
        const Schema& columns = scopes_.back()[slot].columns;
        return columns.GetColumn(columns.GetColumnIndex(name)).id;
    }

    // Where each column of a level's scope comes from, for CollectTableIndices.
    static ScanColumns IdsOf(const std::vector<ScopeItem>& scope) {
        ScanColumns ids;
        for (size_t i = 0; i < scope.size(); ++i) {
            const auto& columns = scope[i].columns.GetColumns();
            for (uint32_t c = 0; c < columns.size(); ++c) ids.Add(columns[c].id, static_cast<int>(i), c);
        }
        return ids;
    }

    // The slots a term reads.
    static std::unordered_set<int> SlotsOf(const Expression* expr, const ScanColumns& ids) {
        std::unordered_set<int> slots;
        CollectTableIndices(expr, ids, slots);
        return slots;
    }

    // The SubqueryExpr a resolved WHERE holds at its top, under any NOT.
    static SubqueryExpr& SubqueryOf(Expression& expr) {
        Expression* e = &expr;
        while (e->type == ExprType::UNARY_OP) e = static_cast<UnaryOp*>(e)->operand.get();
        EXPECT_EQ(e->type, ExprType::SUBQUERY);
        return static_cast<SubqueryExpr&>(*e);
    }
};

TEST_F(CorrelatedNamesTest, InnerNameWins) {
    // name is in both t and u: the subquery's own u.name; t.k reaches out one level.
    auto query = Resolve("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE name = 'kiwi' AND u.k = t.k)");
    SubqueryExpr& sub = SubqueryOf(*query->body->select->where_clause);
    const std::vector<Ref> refs = RefsIn(*sub.query->body->select->where_clause);
    ASSERT_EQ(refs.size(), 3u);
    const Schema& u = scopes_.front()[0].columns;
    EXPECT_EQ(refs[0].ref->column_id, u.GetColumn(u.GetColumnIndex("name")).id);
    EXPECT_EQ(refs[0].ref->outer_level, 0u);
    EXPECT_EQ(refs[1].ref->column_id, u.GetColumn(u.GetColumnIndex("k")).id);
    EXPECT_EQ(refs[1].ref->outer_level, 0u);
    EXPECT_EQ(refs[2].ref->column_id, OuterId(0, "k"));
    EXPECT_EQ(refs[2].ref->outer_level, 1u);

    // A bare k in both scopes binds the subquery's own u.k.
    auto bare = Resolve("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = k)");
    const std::vector<Ref> inner = RefsIn(*SubqueryOf(*bare->body->select->where_clause).query->body->select->where_clause);
    ASSERT_EQ(inner.size(), 2u);
    EXPECT_EQ(inner[1].ref->column_id, inner[0].ref->column_id);
    EXPECT_EQ(inner[1].ref->outer_level, 0u);

    // An inner alias shadowing the outer table's name reads the inner table.
    auto shadow = Resolve("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u t WHERE t.id = 10)");
    const std::vector<Ref> own = RefsIn(*SubqueryOf(*shadow->body->select->where_clause).query->body->select->where_clause);
    ASSERT_EQ(own.size(), 1u);
    EXPECT_EQ(own[0].ref->outer_level, 0u);
    EXPECT_NE(own[0].ref->column_id, OuterId(0, "id"));

    // Through the planner each resolves and plans.
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE name = 'kiwi' AND u.k = t.k)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = k)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u t WHERE t.id = 10)"), kPlans);
    // An enclosing level's ambiguity doesn't matter when the subquery has the name.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM v, w WHERE EXISTS (SELECT 1 FROM u WHERE k = 1)"), kPlans);
}

TEST_F(CorrelatedNamesTest, OuterOnlyNameBindsOuter) {
    auto query = Resolve("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.qty = b)");
    const std::vector<Ref> refs = RefsIn(*SubqueryOf(*query->body->select->where_clause).query->body->select->where_clause);
    ASSERT_EQ(refs.size(), 2u);
    EXPECT_EQ(refs[1].ref->column_id, OuterId(0, "b"));
    EXPECT_EQ(refs[1].ref->outer_level, 1u);
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.qty = b)"), kPlans);

    // Through a join's merged column, a set operation's branch, a VALUES list and a join inside.
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM v JOIN w USING (k) WHERE EXISTS (SELECT 1 FROM u WHERE u.k = k)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM v JOIN w USING (k) WHERE EXISTS (SELECT 1 FROM one WHERE one.x = k)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE k IN (SELECT k FROM u WHERE u.id = t.id UNION SELECT 1)"), "0A000 a correlated subquery with UNION isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE k IN (VALUES (t.k))"), kInterim);
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u x JOIN v ON v.k = t.k)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t WHERE EXISTS (SELECT t.* FROM u)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT (SELECT t.k + 1) FROM t"), kPlans);
    // A WITH query read inside a subquery resolves at its own level.
    EXPECT_EQ(ErrorOf("WITH q AS (SELECT k FROM u WHERE qty > 5) SELECT id FROM t WHERE EXISTS (SELECT 1 FROM q WHERE q.k = t.k)"), kPlans);
}

TEST_F(CorrelatedNamesTest, ShadowedAliasIs42703) {
    // A qualifier naming an item of the subquery's own level never reaches out.
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM u t WHERE t.b = 7)"), "42703 column t.b does not exist");
}

TEST_F(CorrelatedNamesTest, UnknownQualifiedCorrelated) {
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.nope)"), "42703 column t.nope does not exist");
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE nope = 1)"), "42703 column \"nope\" does not exist");
    // A table named under an alias is known but out of reach.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t x WHERE EXISTS (SELECT 1 FROM u WHERE t.k = 1)"), "42P01 invalid reference to FROM-clause entry for table \"t\"");
}

TEST_F(CorrelatedNamesTest, UnknownQualifier) {
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE zz.k = 1)"), "42P01 missing FROM-clause entry for table \"zz\"");
}

TEST_F(CorrelatedNamesTest, AmbiguousInsideOneLevel) {
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM v, w WHERE k = 1)"), "42702 column reference \"k\" is ambiguous");
    // Found only one level out, and ambiguous there.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM v, w WHERE EXISTS (SELECT 1 FROM u WHERE s = 'a')"), "42702 column reference \"s\" is ambiguous");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t, w WHERE EXISTS (SELECT 1 FROM u WHERE s = 'a')"), kPlans);
}

TEST_F(CorrelatedNamesTest, OnSubqueryFollowsOnScope) {
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t JOIN u ON EXISTS (SELECT 1 FROM w WHERE w.k = v.k) JOIN v ON true"), "42P01 missing FROM-clause entry for table \"v\"");
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM w, t JOIN u ON u.k = t.k AND EXISTS (SELECT 1 FROM v WHERE v.k = w.k)"),
              "42P01 invalid reference to FROM-clause entry for table \"w\"");
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t a JOIN u ON EXISTS (SELECT 1 FROM v WHERE v.k = a.k)"), kPlans);
}

TEST_F(CorrelatedNamesTest, TwoLevelsOutRefused) {
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE EXISTS (SELECT 1 FROM v WHERE v.k = t.k))"), kTwoLevels);
    // A derived table is a level of its own, so its enclosing query is two out.
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t WHERE EXISTS (SELECT 1 FROM (SELECT t.k) x)"), kTwoLevels);
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (WITH c AS (SELECT t.k) SELECT 1 FROM c)"), kTwoLevels);
    // One level out from each subquery is fine.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE EXISTS (SELECT 1 FROM v WHERE v.k = u.k))"), kPlans);
    // A derived table still can't see its siblings.
    EXPECT_EQ(ErrorOf("SELECT t.id FROM t, (SELECT count(*) FROM u WHERE u.k = t.k) s"), "42P01 invalid reference to FROM-clause entry for table \"t\"");
}

TEST_F(CorrelatedNamesTest, CorrelatedTermIsNeverFolded) {
    // Inside the subquery, each term reads t, which only a running query knows.
    const std::vector<std::string> inner = {"SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t.k = 1)",
                                            "SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t.k IS NULL)",
                                            "SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE CASE WHEN t.k = 1 THEN 1 ELSE 0 END = 1)",
                                            "SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE CASE WHEN 1 = 1 THEN 1 ELSE t.k END = 1)",
                                            "SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE 1 = 1 OR t.k = 1)"};
    for (const std::string& sql : inner) {
        auto query = Resolve(sql);
        const Expression& term = *SubqueryOf(*query->body->select->where_clause).query->body->select->where_clause;
        EXPECT_FALSE(FoldConstant(term).has_value()) << sql;
        // The whole EXISTS, a term of the outer level, never folds either.
        EXPECT_FALSE(FoldConstant(*query->body->select->where_clause).has_value()) << sql;
        EXPECT_EQ(ErrorOf(sql), kPlans) << sql;
    }

    // (SELECT t.k + 1) has no FROM: its one output reads only t.
    auto scalar = Resolve("SELECT (SELECT t.k + 1) FROM t");
    const Expression& out = *static_cast<SubqueryExpr&>(*scalar->body->select->select_list[0].expr).query->body->select->select_list[0].expr;
    EXPECT_FALSE(FoldConstant(out).has_value());
    EXPECT_FALSE(FoldConstant(*scalar->body->select->select_list[0].expr).has_value());

    // An uncorrelated subquery isn't folded here either: its value comes from running it, as a join.
    auto plain = Resolve("SELECT 1 FROM t WHERE (SELECT 1) = 1");
    EXPECT_FALSE(FoldConstant(*plain->body->select->where_clause).has_value());
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE (SELECT 1) = 1"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE false AND EXISTS (SELECT 1 FROM u WHERE t.k = 1)"), kPlans);
}

TEST_F(CorrelatedNamesTest, CorrelatedTermIsNotColumnFree) {
    auto query = Resolve("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k AND t.k IS NULL AND CASE WHEN t.b = 1 THEN 1 ELSE 0 END = 1)");
    // Inside: every term reads outside its level, the first its own u too.
    const ScanColumns inner_ids = IdsOf(scopes_.front());
    SubqueryExpr& sub = SubqueryOf(*query->body->select->where_clause);
    const auto& and_all = static_cast<const BinaryOp&>(*sub.query->body->select->where_clause);
    const auto& and_first = static_cast<const BinaryOp&>(*and_all.left);
    EXPECT_EQ(SlotsOf(and_first.left.get(), inner_ids), (std::unordered_set<int>{0, kOutsideLevel}));
    EXPECT_EQ(SlotsOf(and_first.right.get(), inner_ids), (std::unordered_set<int>{kOutsideLevel}));
    EXPECT_EQ(SlotsOf(and_all.right.get(), inner_ids), (std::unordered_set<int>{kOutsideLevel}));

    // Outside: the EXISTS reads t through its correlation, and a subquery's value besides.
    const ScanColumns outer_ids = IdsOf(scopes_.back());
    EXPECT_EQ(SlotsOf(query->body->select->where_clause.get(), outer_ids), (std::unordered_set<int>{0, kOutsideLevel}));
    auto plain = Resolve("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u)");
    EXPECT_EQ(SlotsOf(plain->body->select->where_clause.get(), IdsOf(scopes_.back())), (std::unordered_set<int>{kOutsideLevel}));

    // (SELECT t.k + 1) with no FROM.
    auto scalar = Resolve("SELECT (SELECT t.k + 1) FROM t");
    const Expression* out = static_cast<SubqueryExpr&>(*scalar->body->select->select_list[0].expr).query->body->select->select_list[0].expr.get();
    EXPECT_EQ(SlotsOf(out, ScanColumns{}), (std::unordered_set<int>{kOutsideLevel}));
}

// What sits outside the level has no slot, so it never becomes an index.
TEST_F(CorrelatedNamesTest, ASlotOutsideTheLevelIsNoIndex) {
    EXPECT_EQ(SlotIndex(0), 0u);
    EXPECT_EQ(SlotIndex(3), 3u);
    try {
        (void)SlotIndex(kOutsideLevel);
        FAIL() << "a negative slot became an index";
    } catch (const DatabaseException& e) {
        EXPECT_EQ(e.State(), sqlstate::kInternalError);
        EXPECT_STREQ(e.what(), "a term among the joins reads outside its level");
    }
}

TEST_F(CorrelatedNamesTest, CorrelatedColumnTakesTheOuterNullability) {
    auto query = Resolve("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.k AND u.id = t.id)");
    const auto& terms = static_cast<const BinaryOp&>(*SubqueryOf(*query->body->select->where_clause).query->body->select->where_clause);
    const auto& outer_k = static_cast<const BinaryOp&>(*terms.left).right;
    const auto& outer_id = static_cast<const BinaryOp&>(*terms.right).right;
    // Read where the outer column is in the input, it is that column's.
    const Schema outer = scopes_.back()[0].columns;
    EXPECT_TRUE(MayBeNull(*outer_k, outer));
    EXPECT_FALSE(MayBeNull(*outer_id, outer));
    // Where the input doesn't hold it, nothing says it can't be NULL.
    const Schema inner = scopes_.front()[0].columns;
    EXPECT_TRUE(MayBeNull(*outer_k, inner));
    EXPECT_TRUE(MayBeNull(*outer_id, inner));
}

TEST_F(CorrelatedNamesTest, UngroupedOuterColumn) {
    const auto ungrouped = [](const std::string& column) { return "42803 subquery uses ungrouped column \"" + column + "\" from outer query"; };
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT t.id FROM one) FROM t GROUP BY k"), ungrouped("t.id"));
    EXPECT_EQ(ErrorOf("SELECT k FROM t GROUP BY k HAVING (SELECT t.id FROM one) > 0"), ungrouped("t.id"));
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT count(*) FROM u WHERE u.id = t.id) FROM t GROUP BY k"), ungrouped("t.id"));
    EXPECT_EQ(ErrorOf("SELECT x.k, (SELECT x.id) FROM t x GROUP BY x.k"), ungrouped("x.id"));
    EXPECT_EQ(ErrorOf("SELECT k + 1, (SELECT t.k) FROM t GROUP BY k + 1"), ungrouped("t.k"));
    EXPECT_EQ(ErrorOf("SELECT count(*), (SELECT t.id FROM one) FROM t"), ungrouped("t.id"));
    EXPECT_EQ(ErrorOf("SELECT k FROM t GROUP BY k ORDER BY (SELECT t.id)"), ungrouped("t.id"));
    // A name error anywhere in the level comes first.
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT t.id FROM one) FROM t GROUP BY k HAVING nope = 1"), "42703 column \"nope\" does not exist");

    // Group keys, by name, position or alias, and anything at row level, are fine.
    EXPECT_EQ(ErrorOf("SELECT count(*) FROM t GROUP BY k HAVING EXISTS (SELECT 1 FROM u WHERE u.k = t.k)"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT t.k AS kk, (SELECT t.k) FROM t GROUP BY kk"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT k FROM t GROUP BY 1 HAVING (SELECT t.k) > 0 ORDER BY 1"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT count(*) FROM u WHERE u.k = t.k) FROM t GROUP BY k ORDER BY 1"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT k, sum((SELECT t.id)) FROM t GROUP BY k"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE (SELECT t.k) IS NULL GROUP BY k"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT k, (SELECT t.id FROM one) FROM t"), kPlans);
}

TEST_F(CorrelatedNamesTest, OuterAggregateRefused) {
    EXPECT_EQ(ErrorOf("SELECT (SELECT max(t.k) FROM u) AS s FROM t"), kOuterAggregate);
    EXPECT_EQ(ErrorOf("SELECT (SELECT max(t.k) + count(*) FROM u) AS s FROM t"), kOuterAggregate);
    EXPECT_EQ(ErrorOf("SELECT (SELECT count(t.k) FROM u) AS s FROM t"), kOuterAggregate);
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE (SELECT max(t.k) FROM u) > 1"), kOuterAggregate);
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE max(t.k) > 1)"), kOuterAggregate);
    // An aggregate reading the subquery's own columns, or none, is the subquery's.
    EXPECT_EQ(ErrorOf("SELECT t.id, (SELECT max(t.k + u.k) FROM u) AS s FROM t"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT (SELECT count(*) FROM u WHERE u.k = t.k) FROM t"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT (SELECT max(1) FROM u) FROM t"), kPlans);
}

TEST_F(CorrelatedNamesTest, LimitWithOuterColumnIsNotAVariable) {
    // A LIMIT reading its own level is refused as before; one reading an enclosing
    // level's column holds a value the subquery can't change, as in Postgres.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u LIMIT u.k)"), "42P10 argument of LIMIT must not contain variables");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u OFFSET u.k)"), "42P10 argument of OFFSET must not contain variables");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u LIMIT t.name)"), "42804 argument of LIMIT must be type bigint, not type character varying");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u LIMIT t.k)"), "0A000 a correlated subquery with LIMIT isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u LIMIT 1 OFFSET t.k)"), "0A000 a correlated subquery with LIMIT isn't supported yet");
    EXPECT_EQ(ErrorOf("SELECT id FROM t LIMIT id"), "42P10 argument of LIMIT must not contain variables");
    // A subquery in the outer LIMIT is the parser's refusal.
    EXPECT_EQ(ErrorOf("SELECT id FROM t ORDER BY id LIMIT (SELECT t.id)"), "0A000 Parse error at line 1, column 36: a subquery in LIMIT isn't supported yet");
}

TEST_F(CorrelatedNamesTest, ColumnCountErrors) {
    const std::string one_column = "42601 subquery must return only one column";
    const std::string too_many = "42601 subquery has too many columns";
    EXPECT_EQ(ErrorOf("SELECT (SELECT 1, 2) AS s"), one_column);
    EXPECT_EQ(ErrorOf("SELECT (SELECT k, id FROM u LIMIT 1) AS s"), one_column);
    EXPECT_EQ(ErrorOf("SELECT (SELECT * FROM u LIMIT 1) AS s"), one_column);
    EXPECT_EQ(ErrorOf("SELECT (SELECT t.k, 1) FROM t"), one_column);
    EXPECT_EQ(ErrorOf("SELECT 1 = ANY (SELECT 1, 2) AS a"), too_many);
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT k, name FROM u)"), too_many);
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k NOT IN (SELECT k, name FROM u)"), too_many);
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k > ALL (SELECT 1, 2 UNION SELECT 3, 4)"), too_many);
    // One column, or EXISTS of any width, is fine.
    EXPECT_EQ(ErrorOf("SELECT (SELECT * FROM one) AS s"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT EXISTS (SELECT 1, 2) AS e"), kPlans);
    // The subquery's own errors come before its width.
    EXPECT_EQ(ErrorOf("SELECT (SELECT 1, 2 FROM u WHERE zz = 1)"), "42703 column \"zz\" does not exist");
}

TEST_F(CorrelatedNamesTest, TypeMismatchIs42883) {
    const auto mismatch = [](const std::string& ops) { return "42883 operator does not exist: " + ops; };
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE id = ANY (SELECT name FROM u)"), mismatch("integer = character varying"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE k IN (SELECT name FROM u)"), mismatch("integer = character varying"));
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE m IN (SELECT name FROM u)"), mismatch("numeric = character varying"));
    EXPECT_EQ(ErrorOf("SELECT name IN (SELECT k FROM u) FROM t"), mismatch("character varying = integer"));
    EXPECT_EQ(ErrorOf("SELECT d > ALL (SELECT name FROM u) FROM t"), mismatch("date > character varying"));
    EXPECT_EQ(ErrorOf("SELECT k < ANY (SELECT name FROM u) FROM t"), mismatch("integer < character varying"));
    EXPECT_EQ(ErrorOf("SELECT k != ALL (SELECT name FROM u) FROM t"), mismatch("integer <> character varying"));
    EXPECT_EQ(ErrorOf("SELECT k IN (SELECT ship FROM u) FROM t"), mismatch("integer = date"));
    EXPECT_EQ(ErrorOf("SELECT name IN (SELECT count(*) FROM u) FROM t"), mismatch("character varying = bigint"));
    EXPECT_EQ(ErrorOf("SELECT b IN (SELECT 'x') FROM t"), mismatch("bigint = text"));
    EXPECT_EQ(ErrorOf("SELECT 1 IN (SELECT NULL)"), mismatch("integer = text"));
    EXPECT_EQ(ErrorOf("SELECT k IN (SELECT 'a' UNION SELECT 'b') FROM t"), mismatch("integer = text"));
    // A scalar subquery on the left is typed by its output.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE (SELECT name FROM u LIMIT 1) IN (SELECT k FROM v)"), mismatch("character varying = integer"));
    EXPECT_EQ(ErrorOf("SELECT (SELECT max(k) FROM u) IN (SELECT k FROM w)"), kPlans);
    // A full join's merged column is its left column's kind.
    EXPECT_EQ(ErrorOf("SELECT k IN (SELECT name FROM u) FROM v FULL JOIN w USING (k)"), mismatch("integer = character varying"));
    // Its own errors and its width come first.
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE k IN (SELECT 1, 2) AND nope = 1"), "42601 subquery has too many columns");
    // Numbers meet numbers, text text and dates dates.
    EXPECT_EQ(ErrorOf("SELECT f IN (SELECT qty FROM u) FROM t"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT m IN (SELECT f FROM t) FROM t"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT name IN (SELECT s FROM v) FROM t"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT d IN (SELECT ship FROM u) FROM t"), kPlans);
    EXPECT_EQ(ErrorOf("SELECT b = ANY (SELECT price FROM u) FROM t"), kPlans);
}

TEST_F(CorrelatedNamesTest, ErrorsInPostgresOrder) {
    // A subquery's query is read where it sits, before what follows it and before its left operand.
    EXPECT_EQ(ErrorOf("SELECT nope IN (SELECT zz FROM u) FROM t"), "42703 column \"zz\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT (SELECT zz FROM u), nope FROM t"), "42703 column \"zz\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT (SELECT zz FROM u) FROM t WHERE nope = 1"), "42703 column \"zz\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE nope = 1 AND EXISTS (SELECT zz FROM u)"), "42703 column \"nope\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT k IN (SELECT 1 FROM u WHERE nope = 1) FROM t WHERE zz = 1"), "42703 column \"nope\" does not exist");
    EXPECT_EQ(ErrorOf("SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM u WHERE t.nope = 1 AND zz = 2)"), "42703 column t.nope does not exist");
}

}  // namespace shilmandb
