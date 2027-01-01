#include <gtest/gtest.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "parser/parser.hpp"
#include "planner/name_resolver.hpp"
#include "planner/plan_dump.hpp"

#include <unistd.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace shilmandb {

namespace {

// A query and what it throws: its SQLSTATE, a space, then its text.
using ErrorCases = std::vector<std::pair<std::string, std::string>>;

std::string NotAllowedIn(const std::string& place) { return "42P20 window functions are not allowed in " + place; }
std::string NoColumn(const std::string& name) { return "42703 column \"" + name + "\" does not exist"; }
std::string NoWindow(const std::string& name) { return "42704 window \"" + name + "\" does not exist"; }
std::string NoFunction(const std::string& call) { return "42883 function " + call + " does not exist"; }
std::string NeedsOver(const std::string& name) { return "42809 window function " + name + " requires an OVER clause"; }
std::string NeedsGroup(const std::string& name) { return "42809 WITHIN GROUP is required for ordered-set aggregate " + name; }

const std::string kNested = "42P20 window function calls cannot be nested";
const std::string kInAggregate = "42803 aggregate function calls cannot contain window function calls";
const std::string kNestedAggregate = "42803 aggregate function calls cannot be nested";
const std::string kNoDistinct = "0A000 DISTINCT is not implemented for window functions";
const std::string kUntyped = "42804 could not determine polymorphic type because input has type unknown";
const std::string kNotSelected = "42P10 for SELECT DISTINCT, ORDER BY expressions must appear in select list";
const std::string kNotAnInteger = "22P02 invalid input syntax for type integer: \"x\"";

std::string TextOf(const std::unique_ptr<Expression>& expr) { return test::ExprText(expr.get()); }

// A literal that counts itself out when it's freed.
struct FreedMark : Literal {
    explicit FreedMark(int& freed) : freed_(freed) {}
    ~FreedMark() override { ++freed_; }

private:
    int& freed_;
};

}  // namespace

// Window calls get Postgres's names, places and argument types, and of a query's
// errors the one Postgres reports. The tables are created but never loaded.
class WindowNamesTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;
    uint32_t next_id_{1};

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_window_names_test_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        Catalog& catalog = *db_->GetCatalog();
        ASSERT_NE(catalog.CreateTable("g", Schema({Column("id", TypeId::INTEGER), Column("p", TypeId::INTEGER, true), Column("o", TypeId::INTEGER, true), Column("v", TypeId::INTEGER, true)})),
                  nullptr);
        ASSERT_NE(catalog.CreateTable("one", Schema({Column("x", TypeId::INTEGER, true)})), nullptr);
        ASSERT_NE(catalog.CreateTable("t", Schema({Column("id", TypeId::INTEGER), Column("k", TypeId::INTEGER, true), Column("name", ColumnType::Varchar(12), true),
                                                   Column("b", TypeId::BIGINT, true), Column("m", ColumnType::Numeric(10, 2), true), Column("f", ColumnType::Double(), true),
                                                   Column("d", TypeId::DATE, true)})),
                  nullptr);
        ASSERT_NE(catalog.CreateTable("ty", Schema({Column("id", TypeId::INTEGER), Column("tx", ColumnType::Text(), true), Column("bo", ColumnType::Boolean(), true),
                                                    Column("ts", ColumnType::Timestamp(), true), Column("si", ColumnType::SmallInt(), true)})),
                  nullptr);
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // What planning sql throws, or "no error" when it only fails to read an empty table.
    std::string ErrorOf(const std::string& sql) const {
        try {
            (void)db_->ExplainJoinOrder(sql);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    }

    void ExpectErrors(const ErrorCases& cases) const {
        for (const auto& [sql, error] : cases) EXPECT_EQ(ErrorOf(sql), error) << sql;
    }

    // Resolves one level of plain tables, and each subquery's level inside it.
    void ResolveLevel(SelectStatement& stmt, const EnclosingLevels& enclosing) {
        const MakeScopeItem make = [&](size_t slot, const std::vector<ScopeItem>&) {
            const size_t commas = stmt.from_clause.size();
            const TableRef& ref = slot < commas ? stmt.from_clause[slot] : stmt.joins[slot - commas].right_table;
            const TableInfo* info = db_->GetCatalog()->GetTable(ref.table_name);
            if (info == nullptr) throw DatabaseException(sqlstate::kUndefinedTable, "no table " + ref.table_name);
            std::vector<Column> columns = info->schema.GetColumns();
            for (Column& column : columns) column.id = next_id_++;
            ScopeItem item;
            item.range_name = ref.alias.value_or(ref.table_name);
            item.table_name = ref.table_name;
            item.columns = Schema(std::move(columns));
            return item;
        };
        const PlanSubquery plan_subquery = [&](SubqueryExpr& sub, const std::vector<ScopeItem>& level) {
            EnclosingLevels inner{&level};
            inner.insert(inner.end(), enclosing.begin(), enclosing.end());
            ResolveLevel(*sub.query->body->select, inner);
            SubqueryOutput out;
            out.columns = static_cast<uint32_t>(sub.query->body->select->select_list.size());
            out.type = TypeId::INTEGER;
            out.type_name = "integer";
            return out;
        };
        (void)ResolveNames(stmt, make, next_id_, {}, enclosing, plan_subquery);
    }

    // sql's one SELECT, every name in it resolved. Ids start at 1: g's are 1 to 4.
    std::unique_ptr<SelectStatement> Resolve(const std::string& sql) {
        next_id_ = 1;
        auto query = Parser(sql).ParseQuery();
        ResolveLevel(*query->body->select, {});
        return std::move(query->body->select);
    }

    // The window call an expression is; fails the test when it isn't one.
    static const WindowCall& CallOf(const std::unique_ptr<Expression>& expr) {
        static const WindowCall none;
        if (expr == nullptr || expr->type != ExprType::WINDOW) {
            ADD_FAILURE() << "not a window call: " << TextOf(expr);
            return none;
        }
        return static_cast<const WindowCall&>(*expr);
    }

    // Each key of a definition as "<name>#<column id>", its sort keys first; other keys by their text.
    static std::string KeysOf(const WindowDef& def) {
        const auto text = [](const std::unique_ptr<Expression>& expr) {
            if (expr->type != ExprType::COLUMN_REF) return TextOf(expr);
            const auto& col = static_cast<const ColumnRef&>(*expr);
            return col.column_name + "#" + std::to_string(col.column_id);
        };
        std::string out;
        for (const OrderByItem& item : def.order_by) out += (out.empty() ? "" : " ") + text(item.expr) + (item.ascending ? "" : " desc");
        out += " |";
        for (const auto& key : def.partition_by) out += " " + text(key);
        return out;
    }
};

TEST_F(WindowNamesTest, RefusedPlaces) {
    ExpectErrors({
        {"SELECT id FROM g WHERE row_number() OVER () = 1", NotAllowedIn("WHERE")},
        {"SELECT id FROM g WHERE sum(v) OVER () > 1", NotAllowedIn("WHERE")},
        {"SELECT id, row_number() OVER () AS rn FROM g WHERE rn = 1", NoColumn("rn")},
        {"SELECT count(*) FROM g GROUP BY row_number() OVER ()", NotAllowedIn("GROUP BY")},
        {"SELECT row_number() OVER (), count(*) FROM g GROUP BY 1", NotAllowedIn("GROUP BY")},
        {"SELECT row_number() OVER () AS rn, count(*) FROM g GROUP BY rn", NotAllowedIn("GROUP BY")},
        {"SELECT row_number() OVER () FROM g GROUP BY row_number", NotAllowedIn("GROUP BY")},
        {"SELECT p FROM g GROUP BY p HAVING row_number() OVER () = 1", NotAllowedIn("HAVING")},
        {"SELECT 1 FROM g HAVING count(*) OVER () = 1", NotAllowedIn("HAVING")},
        {"SELECT p, rank() OVER (ORDER BY p) AS r FROM g GROUP BY p HAVING r = 1", NoColumn("r")},
        {"SELECT g.id FROM g JOIN one ON row_number() OVER () = one.x", NotAllowedIn("JOIN conditions")},
        {"SELECT g.id FROM g LEFT JOIN one ON rank() OVER () = one.x", NotAllowedIn("JOIN conditions")},
        {"SELECT id FROM g LIMIT row_number() OVER ()", NotAllowedIn("LIMIT")},
        {"SELECT id FROM g OFFSET row_number() OVER ()", NotAllowedIn("OFFSET")},
        {"SELECT id FROM g FETCH FIRST (row_number() OVER ()) ROWS ONLY", NotAllowedIn("LIMIT")},
        {"VALUES (row_number() OVER ())", NotAllowedIn("VALUES")},
        {"SELECT * FROM (VALUES (rank() OVER ())) s", NotAllowedIn("VALUES")},
        {"VALUES (1), (2, rank() OVER ())", NotAllowedIn("VALUES")},
        {"VALUES (1), (2) LIMIT rank() OVER ()", NotAllowedIn("LIMIT")},
        {"SELECT sum(row_number() OVER ()) FROM g", kInAggregate},
        {"SELECT max(1 + sum(v) OVER ()) FROM g", kInAggregate},
        {"SELECT sum(row_number() OVER ()) OVER () FROM g", kNested},
        {"SELECT lag(rank() OVER ()) OVER () FROM g", kNested},
        {"SELECT count(rank() OVER () IN (SELECT 1)) OVER () FROM g", kNested},
        {"SELECT count(*) OVER (PARTITION BY row_number() OVER ()) FROM g", NotAllowedIn("window definitions")},
        {"SELECT count(*) OVER (ORDER BY row_number() OVER ()) FROM g", NotAllowedIn("window definitions")},
        {"SELECT count(*) OVER (ORDER BY sum(rank() OVER ())) FROM g", NotAllowedIn("window definitions")},
        {"SELECT count(*) OVER w FROM g WINDOW w AS (ORDER BY rank() OVER ())", NotAllowedIn("window definitions")},
        {"SELECT id FROM g WINDOW w AS (PARTITION BY 1 + rank() OVER ())", NotAllowedIn("window definitions")},
        // A set operation's own ORDER BY names its outputs only.
        {"SELECT id FROM g UNION SELECT id FROM g ORDER BY row_number() OVER ()", "0A000 invalid UNION/INTERSECT/EXCEPT ORDER BY clause"},
        {"SELECT id FROM g UNION SELECT id FROM g LIMIT rank() OVER ()", NotAllowedIn("LIMIT")},
        {"SELECT id FROM g UNION SELECT id FROM g WHERE rank() OVER () = 1", NotAllowedIn("WHERE")},
    });

    // Everywhere else one stands: outputs, sort keys, DISTINCT ON, and a subquery wherever it is.
    for (const std::string sql : {"SELECT 1 + 2 * row_number() OVER (ORDER BY id) FROM g", "SELECT id FROM g ORDER BY -rank() OVER (ORDER BY id)",
                                  "SELECT DISTINCT ON (rank() OVER (ORDER BY o)) id FROM g ORDER BY rank() OVER (ORDER BY o), id",
                                  "SELECT CASE WHEN rank() OVER () = 1 THEN 1 END FROM g", "SELECT id FROM g WHERE id IN (SELECT row_number() OVER () FROM one)",
                                  "SELECT sum((SELECT rank() OVER () FROM one)) FROM g", "SELECT sum((SELECT rank() OVER () FROM one)) OVER () FROM g",
                                  "SELECT rank() OVER (ORDER BY (SELECT rank() OVER () FROM one)) FROM g", "SELECT sum(sum(v)) OVER (ORDER BY count(*)) FROM g GROUP BY p"}) {
        EXPECT_NO_THROW((void)Resolve(sql)) << sql;
    }
}

TEST_F(WindowNamesTest, NamedWindowRules) {
    const auto partition = [](const std::string& name) { return "42P20 cannot override PARTITION BY clause of window \"" + name + "\""; };
    const std::string order = "42P20 cannot override ORDER BY clause of window \"w\"";
    const std::string twice = "42P20 window \"w\" is already defined";
    ExpectErrors({
        {"SELECT id, row_number() OVER b FROM g WINDOW b AS (a ORDER BY id), a AS (PARTITION BY p)", NoWindow("a")},
        {"SELECT id, row_number() OVER a FROM g WINDOW a AS (a ORDER BY id)", NoWindow("a")},
        {"SELECT id, row_number() OVER w FROM g WINDOW w AS (ORDER BY id), w AS (ORDER BY o)", twice},
        {"SELECT id FROM g WINDOW w AS (), w AS ()", twice},
        {"SELECT id FROM g WINDOW w AS (), W AS ()", twice},
        {"SELECT row_number() OVER nope FROM g", NoWindow("nope")},
        {"SELECT row_number() OVER (nope) FROM g", NoWindow("nope")},
        {"SELECT row_number() OVER (nope ORDER BY id) FROM g", NoWindow("nope")},
        {"SELECT id FROM g WINDOW w AS (nope ORDER BY id)", NoWindow("nope")},
        {"SELECT row_number() OVER (w PARTITION BY p) FROM g WINDOW w AS (ORDER BY id)", partition("w")},
        {"SELECT row_number() OVER (w PARTITION BY p) FROM g WINDOW w AS (PARTITION BY p)", partition("w")},
        {"SELECT row_number() OVER (w PARTITION BY p) FROM g WINDOW w AS ()", partition("w")},
        {"SELECT row_number() OVER (w ORDER BY o) FROM g WINDOW w AS (ORDER BY id)", order},
        {"SELECT row_number() OVER (w PARTITION BY p ORDER BY o) FROM g WINDOW w AS (ORDER BY id)", partition("w")},
        {"SELECT id FROM g WINDOW w AS (ORDER BY id), x AS (w ORDER BY o)", order},
        // An ORDER BY copied from further back can't be overridden either.
        {"SELECT id FROM g WINDOW a AS (ORDER BY id), w AS (a), x AS (w ORDER BY o)", order},
        {"SELECT id FROM g WINDOW w AS (ORDER BY nope)", NoColumn("nope")},
        {"SELECT sum(v) OVER (id) FROM g", NoWindow("id")},
        {"SELECT (SELECT row_number() OVER w FROM one) FROM g WINDOW w AS (ORDER BY id)", NoWindow("w")},
        {"SELECT row_number() OVER w FROM one UNION ALL SELECT 5 FROM one WINDOW w AS ()", NoWindow("w")},
    });

    // A window with a written frame is used by its name alone, never copied.
    for (const std::string sql : {"SELECT sum(v) OVER (w) FROM g WINDOW w AS (ORDER BY id)", "SELECT 1 FROM g WINDOW w AS (), x AS (w)"}) {
        auto query = Parser(sql).ParseQuery();
        query->body->select->windows[0].def.frame.written = true;
        try {
            ResolveLevel(*query->body->select, {});
            ADD_FAILURE() << sql;
        } catch (const DatabaseException& e) {
            EXPECT_EQ(e.State(), sqlstate::kWindowingError);
            EXPECT_STREQ(e.what(), "cannot copy window \"w\" because it has a frame clause");
        }
    }
}

TEST_F(WindowNamesTest, NamedWindowsResolve) {
    // The first output's keys once resolved, its sort keys before the bar, with g's ids.
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"SELECT sum(v) OVER w FROM g WINDOW w AS (ORDER BY id)", "id#1 |"},
        {"SELECT sum(v) OVER (w) FROM g WINDOW w AS (ORDER BY id)", "id#1 |"},
        {"SELECT row_number() OVER (w ORDER BY id DESC) FROM g WINDOW w AS (PARTITION BY p)", "id#1 desc | p#2"},
        {"SELECT row_number() OVER c FROM g WINDOW a AS (PARTITION BY p), b AS (a ORDER BY id), c AS (b)", "id#1 | p#2"},
        {"SELECT row_number() OVER (c) FROM g WINDOW a AS (PARTITION BY p), b AS (a ORDER BY id), c AS (b)", "id#1 | p#2"},
        {"SELECT row_number() OVER W FROM g WINDOW w AS ()", " |"},
        {"SELECT row_number() OVER (w ORDER BY id DESC) FROM g WINDOW w AS ()", "id#1 desc |"},
        {"SELECT sum(v) OVER id FROM g WINDOW id AS (ORDER BY id)", "id#1 |"},
        {"SELECT sum(v) OVER g FROM g WINDOW g AS (ORDER BY id)", "id#1 |"},
        {"SELECT sum(v) OVER rows FROM g WINDOW rows AS (ORDER BY id)", "id#1 |"},
        {"SELECT 1 + sum(v) OVER w FROM g WINDOW w AS (PARTITION BY g.p, o + 1 ORDER BY 1)", "INTEGER:1 | p#2 (o@? + INTEGER:1)"},
    };
    for (const auto& [sql, keys] : cases) {
        const auto stmt = Resolve(sql);
        const Expression* expr = stmt->select_list[0].expr.get();
        const auto& call = expr->type == ExprType::BINARY_OP ? CallOf(static_cast<const BinaryOp&>(*expr).right) : CallOf(stmt->select_list[0].expr);
        EXPECT_EQ(KeysOf(call.def), keys) << sql;
        EXPECT_TRUE(call.has_over) << sql;
        EXPECT_FALSE(call.window) << sql;
        EXPECT_FALSE(call.def.base) << sql;
        // Every definition here is one the call uses, some through another.
        EXPECT_TRUE(stmt->windows.empty()) << sql;
        EXPECT_FALSE(stmt->window_groups) << sql;
    }

    // Each call reads the window it names.
    const auto names = Resolve("SELECT sum(v) OVER a, rank() OVER b FROM g WINDOW a AS (ORDER BY id), b AS (ORDER BY o)");
    EXPECT_EQ(KeysOf(CallOf(names->select_list[0].expr).def), "id#1 |");
    EXPECT_EQ(KeysOf(CallOf(names->select_list[1].expr).def), "o#3 |");

    // Two calls sharing a name hold a copy each, and a sort key's call is completed too.
    const auto two = Resolve("SELECT rank() OVER w, lag(v) OVER w FROM g WINDOW w AS (PARTITION BY p ORDER BY o) ORDER BY row_number() OVER w");
    const WindowCall& rank = CallOf(two->select_list[0].expr);
    const WindowCall& lag = CallOf(two->select_list[1].expr);
    EXPECT_EQ(KeysOf(rank.def), "o#3 | p#2");
    EXPECT_EQ(KeysOf(lag.def), "o#3 | p#2");
    EXPECT_EQ(KeysOf(CallOf(two->order_by[0].expr).def), "o#3 | p#2");
    EXPECT_NE(rank.def.order_by[0].expr.get(), lag.def.order_by[0].expr.get());
    EXPECT_TRUE(two->windows.empty());

    // A subquery in a shared definition is resolved in each copy.
    const auto sub = Resolve("SELECT rank() OVER w, sum(v) OVER (w) FROM g WINDOW w AS (ORDER BY (SELECT x FROM one WHERE one.x = g.o))");
    for (const SelectItem& item : sub->select_list) {
        const auto& key = static_cast<const SubqueryExpr&>(*CallOf(item.expr).def.order_by.at(0).expr);
        int outer = 0;
        ForEachColumnRef(key, [&](const ColumnRef& ref, uint32_t) {
            EXPECT_NE(ref.column_id, 0u);
            if (ref.outer_level == 1) outer += static_cast<int>(ref.column_id);
        });
        EXPECT_EQ(outer, 3);
    }
}

TEST_F(WindowNamesTest, UnusedDefinitionsStay) {
    // What no call reaches is left, completed and resolved; what one reaches is gone.
    const auto stmt = Resolve("SELECT rank() OVER b FROM g WINDOW a AS (PARTITION BY p), b AS (a ORDER BY id), c AS (a ORDER BY v), d AS (c)");
    ASSERT_EQ(stmt->windows.size(), 2u);
    EXPECT_EQ(stmt->windows[0].name, "c");
    EXPECT_EQ(KeysOf(stmt->windows[0].def), "v#4 | p#2");
    EXPECT_EQ(stmt->windows[1].name, "d");
    EXPECT_EQ(KeysOf(stmt->windows[1].def), "v#4 | p#2");
    for (const NamedWindow& window : stmt->windows) EXPECT_FALSE(window.def.base);
    EXPECT_FALSE(stmt->window_groups);

    // Only an unused one's aggregate is left to group the query: a used one's is in its call.
    EXPECT_TRUE(Resolve("SELECT 1 AS c FROM g WINDOW w AS (ORDER BY count(*))")->window_groups);
    EXPECT_TRUE(Resolve("SELECT 1 AS c FROM g WINDOW w AS (PARTITION BY p, 1 + max(v)), x AS (w)")->window_groups);
    const auto used = Resolve("SELECT rank() OVER w FROM g WINDOW w AS (ORDER BY count(*))");
    EXPECT_FALSE(used->window_groups);
    EXPECT_TRUE(HasAggregate(used->select_list[0].expr.get()));
    EXPECT_FALSE(HasAggregate(Resolve("SELECT sum(v) OVER (ORDER BY id) FROM g")->select_list[0].expr.get()));
}

TEST_F(WindowNamesTest, NoResolvedSubqueryDiesBeforeItsLevel) {
    // The resolver knows a subquery's type by its address, so while it works on a level none
    // it resolved may be freed: another expression could take the address, and the type.
    // a is used only through b, so no call and no definition left over keeps a's keys.
    int freed = 0;  // outlives the query: its marks write here when it's freed
    auto query = Parser("SELECT rank() OVER b, rank() OVER d FROM g WINDOW a AS (PARTITION BY (SELECT 1)), b AS (a), c AS (PARTITION BY (SELECT 2)), d AS (c), e AS (ORDER BY (SELECT 3))").ParseQuery();
    int resolved = 0;
    const MakeScopeItem make = [&](size_t, const std::vector<ScopeItem>&) {
        ScopeItem item;
        item.range_name = "g";
        return item;
    };
    const PlanSubquery plan_subquery = [&](SubqueryExpr& sub, const std::vector<ScopeItem>&) {
        EXPECT_EQ(freed, 0) << "after " << resolved << " subqueries";
        ++resolved;
        sub.query->limit = std::make_unique<FreedMark>(freed);
        SubqueryOutput out;
        out.columns = 1;
        out.type = TypeId::INTEGER;
        out.type_name = "integer";
        return out;
    };
    (void)ResolveNames(*query->body->select, make, next_id_, {}, {}, plan_subquery);
    EXPECT_EQ(resolved, 5);  // a's and c's, once for the definition and once for its call, and e's
}

TEST_F(WindowNamesTest, QueriesWithNoWindowKeepTheirTypes) {
    const auto mismatch = [](const std::string& ops) { return "42883 operator does not exist: " + ops; };
    const std::string merged = " FROM t FULL JOIN (SELECT b AS id FROM t) s USING (id)";
    // A mixed CASE goes by its first number and a FULL join's merged column by the left's.
    EXPECT_EQ(ErrorOf("SELECT id FROM t WHERE (d + CASE WHEN k = 1 THEN k ELSE b END) IN (SELECT d FROM t)"), "no error");
    EXPECT_EQ(ErrorOf("SELECT (id + DATE '2020-01-01') IN (SELECT d FROM t)" + merged), "no error");
    // An operator over untyped values alone answers.
    for (const std::string plain : {"SELECT -NULL", "SELECT NULL + NULL", "SELECT 1 WHERE (NULL + NULL) IN (SELECT 1)", "SELECT id FROM g LIMIT -NULL"}) EXPECT_EQ(ErrorOf(plain), "no error") << plain;
    ExpectErrors({
        {"SELECT CASE WHEN k = 1 THEN k ELSE b END IN (SELECT name FROM t) FROM t", mismatch("integer = character varying")},
        {"SELECT CASE WHEN k = 1 THEN 1 ELSE 2.5 END IN (SELECT d FROM t) FROM t", mismatch("integer = date")},
        {"SELECT CASE WHEN k = 1 THEN NULL ELSE m END IN (SELECT d FROM t) FROM t", mismatch("numeric = date")},
        {"SELECT d * CASE WHEN k = 1 THEN k ELSE b END IN (SELECT d FROM t) FROM t", mismatch("date * integer")},
        {"SELECT id IN (SELECT name FROM t)" + merged, mismatch("integer = character varying")},
        {"SELECT id FROM t LIMIT CASE WHEN true THEN 1 ELSE 2.5 END + DATE '2020-01-01' * 2", mismatch("date * integer")},
    });

    // A window's arguments, and an operand holding a window, go by the wider one, as Postgres types them.
    ExpectErrors({
        {"SELECT ntile(CASE WHEN v = 1 THEN 1 ELSE 2.5 END) OVER () FROM g", NoFunction("ntile(numeric)")},
        {"SELECT ntile(id) OVER ()" + merged, NoFunction("ntile(bigint)")},
        {"SELECT lag(d + CASE WHEN k = 1 THEN k ELSE b END) OVER () FROM t", mismatch("date + bigint")},
        {"SELECT lag(id) OVER () IN (SELECT d FROM t)" + merged, mismatch("bigint = date")},
        {"SELECT CASE WHEN k = 1 THEN rank() OVER () ELSE 2.5 END IN (SELECT d FROM t) FROM t", mismatch("numeric = date")},
    });
    // Beside a window, a plain operand keeps the plain rule.
    ExpectErrors({{"SELECT rank() OVER (), CASE WHEN k = 1 THEN 1 ELSE 2.5 END IN (SELECT d FROM t) FROM t", mismatch("integer = date")}});
}

TEST_F(WindowNamesTest, WhichErrorComesFirst) {
    // One call: its arguments, that such a function takes them, its OVER, its DISTINCT,
    // the windows in it, where it stands, then its window's name.
    ExpectErrors({
        {"SELECT id FROM g WHERE rank() OVER (ORDER BY nope) = 1", NotAllowedIn("WHERE")},
        {"SELECT id FROM g WHERE sum(nope) OVER () = 1", NoColumn("nope")},
        {"SELECT id FROM g WHERE rank() OVER nope = 1", NotAllowedIn("WHERE")},
        {"SELECT id FROM g WHERE row_number(1) OVER () = 1", NoFunction("row_number(integer)")},
        {"SELECT id FROM g WHERE count(DISTINCT v) OVER () = 1", kNoDistinct},
        {"SELECT id FROM g WHERE rank() = 1", NeedsOver("rank")},
        {"SELECT id FROM g WHERE ntile('x') OVER () = 1", kNotAnInteger},
        {"SELECT id FROM g WHERE lag('x') OVER () = 1", kUntyped},
        {"SELECT id FROM g WHERE lag(nope) = 1", NoColumn("nope")},
        {"SELECT ntile(DISTINCT 2) FROM g", NeedsOver("ntile")},
        {"SELECT ntile('x') FROM g", NeedsOver("ntile")},
        {"SELECT row_number(1) FROM g", NoFunction("row_number(integer)")},
        {"SELECT row_number(DISTINCT 1) OVER () FROM g", NoFunction("row_number(integer)")},
        {"SELECT lag(DISTINCT 'x') OVER () FROM g", kUntyped},
        {"SELECT ntile(DISTINCT 'x') OVER () FROM g", kNotAnInteger},
        {"SELECT sum(DISTINCT rank() OVER ()) OVER () FROM g", kNoDistinct},
        {"SELECT count(DISTINCT v) OVER nope FROM g", kNoDistinct},
        {"SELECT ntile(rank() OVER ()) OVER () FROM g", NoFunction("ntile(bigint)")},
        {"SELECT lag(rank() OVER (), 1.5) OVER () FROM g", NoFunction("lag(bigint, numeric)")},
        {"SELECT lag(rank() OVER ()) FROM g", NeedsOver("lag")},
        {"SELECT sum(rank()) OVER () FROM g", NeedsOver("rank")},
        {"SELECT sum(rank() OVER ()) OVER nope FROM g", kNested},
        {"SELECT sum(rank() OVER nope) OVER () FROM g", NoWindow("nope")},
        {"SELECT sum(rank() OVER (ORDER BY nope1)) OVER (ORDER BY nope2) FROM g", kNested},
        {"SELECT id FROM g WHERE sum(rank() OVER ()) OVER () = 1", NotAllowedIn("WHERE")},
        {"SELECT lag('x') OVER nope FROM g", kUntyped},
        {"SELECT sum(nope1) OVER nope2 FROM g", NoColumn("nope1")},
        {"SELECT sum(name) OVER nope FROM t", NoFunction("sum(character varying)")},
    });

    // Keys wait for every other clause, sort keys come before partition keys, and
    // the WINDOW clause's definitions before those written after OVER.
    ExpectErrors({
        {"SELECT sum(nope1) OVER (ORDER BY nope2) FROM g", NoColumn("nope1")},
        {"SELECT sum(v) OVER (PARTITION BY nope1 ORDER BY nope2) FROM g", NoColumn("nope2")},
        {"SELECT sum(v) OVER (ORDER BY nope1) FROM g ORDER BY nope2", NoColumn("nope2")},
        {"SELECT sum(v) OVER (ORDER BY nope1) FROM g WHERE nope2 = 1", NoColumn("nope2")},
        {"SELECT nope1 FROM g WINDOW w AS (ORDER BY nope2)", NoColumn("nope1")},
        {"SELECT id FROM g WINDOW w AS (ORDER BY nope1) LIMIT nope2", NoColumn("nope2")},
        {"SELECT rank() OVER (ORDER BY nope1) FROM g WINDOW w AS (ORDER BY nope2)", NoColumn("nope2")},
        {"SELECT rank() OVER (ORDER BY nope1), rank() OVER w FROM g WINDOW w AS (PARTITION BY nope2)", NoColumn("nope2")},
        {"SELECT rank() OVER (w) FROM g WINDOW w AS (ORDER BY nope)", NoColumn("nope")},
        {"SELECT DISTINCT p FROM g WINDOW w AS (ORDER BY nope) ORDER BY id", kNotSelected},
        {"SELECT DISTINCT ON (rank() OVER (ORDER BY nope)) id FROM g LIMIT zz", NoColumn("zz")},
    });

    // OVER w names its window at once, OVER (w) only at the keys' turn.
    ExpectErrors({
        {"SELECT rank() OVER nope, zz FROM g", NoWindow("nope")},
        {"SELECT rank() OVER (nope), zz FROM g", NoColumn("zz")},
        {"SELECT rank() OVER (ORDER BY nope1), rank() OVER nope2 FROM g", NoWindow("nope2")},
        {"SELECT rank() OVER (ORDER BY nope1), rank() OVER (nope2) FROM g", NoColumn("nope1")},
        {"SELECT rank() OVER (nope2), rank() OVER (ORDER BY nope1) FROM g", NoWindow("nope2")},
        {"SELECT rank() OVER nope FROM g WHERE zz = 1", NoWindow("nope")},
        {"SELECT rank() OVER (nope ORDER BY zz) FROM g", NoWindow("nope")},
        {"SELECT id FROM g ORDER BY rank() OVER nope LIMIT zz", NoWindow("nope")},
        {"SELECT id FROM g ORDER BY rank() OVER (nope) LIMIT zz", NoColumn("zz")},
        {"SELECT rank() OVER nope FROM g WINDOW w AS (ORDER BY zz)", NoWindow("nope")},
        {"SELECT rank() OVER nope FROM g WINDOW w AS (), w AS ()", NoWindow("nope")},
        {"SELECT DISTINCT p FROM g ORDER BY rank() OVER nope", NoWindow("nope")},
        {"SELECT DISTINCT p FROM g ORDER BY rank() OVER (nope)", kNotSelected},
        {"SELECT id FROM g UNION SELECT id FROM g ORDER BY rank() OVER nope", NoWindow("nope")},
        {"SELECT id FROM g UNION SELECT id FROM g ORDER BY rank() OVER (ORDER BY nope)", "0A000 invalid UNION/INTERSECT/EXCEPT ORDER BY clause"},
        {"SELECT id FROM g UNION SELECT id FROM g ORDER BY rank()", NeedsOver("rank")},
    });

    // One definition: a name taken, the window it copies, its keys, then what it may not add.
    ExpectErrors({
        {"SELECT id FROM g WINDOW w AS (ORDER BY nope1), w AS ()", NoColumn("nope1")},
        {"SELECT id FROM g WINDOW w AS (), w AS (nope ORDER BY zz)", "42P20 window \"w\" is already defined"},
        {"SELECT id FROM g WINDOW w AS (nope ORDER BY zz)", NoWindow("nope")},
        {"SELECT id FROM g WINDOW a AS (ORDER BY id), b AS (a PARTITION BY zz)", NoColumn("zz")},
        {"SELECT id FROM g WINDOW a AS (ORDER BY id), b AS (a PARTITION BY p ORDER BY zz)", NoColumn("zz")},
        {"SELECT id FROM g WINDOW a AS (ORDER BY id), b AS (a ORDER BY rank() OVER ())", NotAllowedIn("window definitions")},
        {"SELECT id FROM g WINDOW a AS (ORDER BY rank() OVER (), zz)", NotAllowedIn("window definitions")},
        {"SELECT id FROM g WINDOW a AS (PARTITION BY rank() OVER () ORDER BY zz)", NoColumn("zz")},
        {"SELECT rank() OVER (w PARTITION BY p), rank() OVER (ORDER BY nope) FROM g WINDOW w AS ()", "42P20 cannot override PARTITION BY clause of window \"w\""},
        {"SELECT rank() OVER (ORDER BY nope), rank() OVER (w PARTITION BY p) FROM g WINDOW w AS ()", NoColumn("nope")},
        {"SELECT rank() OVER (w PARTITION BY p) FROM g WINDOW w AS () LIMIT nope", NoColumn("nope")},
    });

    // Two bad calls: the first written of a clause, and the clauses in their order.
    ExpectErrors({
        {"SELECT rank(1) OVER (), ntile(1.5) OVER () FROM g", NeedsGroup("rank")},
        {"SELECT ntile(1.5) OVER (), rank(1) OVER () FROM g", NoFunction("ntile(numeric)")},
        {"SELECT rank() OVER (ORDER BY nope), lag() OVER () FROM g", NoFunction("lag()")},
        {"SELECT rank() OVER (ORDER BY nope), id FROM g WHERE rank() OVER () = 1", NotAllowedIn("WHERE")},
        {"SELECT rank() OVER nope FROM g WHERE rank() OVER () = 1", NoWindow("nope")},
        {"SELECT rank() FROM g WHERE rank() OVER () = 1", NeedsOver("rank")},
        {"SELECT 1 FROM g WHERE rank() OVER () = 1 HAVING rank() OVER () = 1", NotAllowedIn("WHERE")},
        {"SELECT 1 FROM g HAVING rank() OVER () = 1 LIMIT rank() OVER ()", NotAllowedIn("HAVING")},
        {"SELECT 1 FROM g GROUP BY rank() OVER () HAVING rank() OVER () = 1", NotAllowedIn("HAVING")},
        {"SELECT 1 FROM g GROUP BY rank() OVER () ORDER BY nope", NoColumn("nope")},
        {"SELECT 1 FROM g GROUP BY rank() OVER () LIMIT nope", NotAllowedIn("GROUP BY")},
        {"SELECT 1 FROM g LIMIT rank() OVER () OFFSET rank() OVER ()", NotAllowedIn("OFFSET")},
        {"SELECT nope FROM g JOIN one ON rank() OVER () = 1", NotAllowedIn("JOIN conditions")},
        {"SELECT id FROM g LIMIT rank() OVER () = 1", NotAllowedIn("LIMIT")},
    });
}

TEST_F(WindowNamesTest, AggregatesAndWindowsTogether) {
    // An aggregate's argument is read whole before what it holds is looked at.
    ExpectErrors({
        {"SELECT sum(sum(v) + rank() OVER ()) FROM g", kInAggregate},
        {"SELECT sum(sum(sum(v)) OVER ()) FROM g", kInAggregate},
        {"SELECT p, sum(sum(v) OVER ()) FROM g GROUP BY p", kInAggregate},
        {"SELECT sum(sum(v) OVER (ORDER BY nope)) FROM g", kInAggregate},
        {"SELECT max(rank() OVER () + nope) FROM g", NoColumn("nope")},
        {"SELECT sum(sum(v) + nope) FROM g", NoColumn("nope")},
        {"SELECT sum(sum(sum(v))) OVER () FROM g", kNestedAggregate},
        {"SELECT count(*) OVER (ORDER BY sum(sum(v))) FROM g", kNestedAggregate},
        {"SELECT sum(rank()) FROM g", NeedsOver("rank")},
        {"SELECT id FROM g WHERE sum(sum(v) OVER ()) = 1", NotAllowedIn("WHERE")},
        {"SELECT id FROM g WHERE sum(sum(v)) OVER () = 1", "42803 aggregate functions are not allowed in WHERE"},
        {"SELECT id FROM g WHERE rank() OVER (ORDER BY count(*)) = 1", NotAllowedIn("WHERE")},
        {"SELECT p FROM g GROUP BY p HAVING sum(sum(v)) OVER () = 1", NotAllowedIn("HAVING")},
        {"SELECT id FROM g LIMIT sum(count(*)) OVER ()", "42803 aggregate functions are not allowed in LIMIT"},
        {"VALUES (sum(count(*)) OVER ())", "42803 aggregate functions are not allowed in VALUES"},
        {"VALUES (sum(rank() OVER ()))", NotAllowedIn("VALUES")},
        // Grouping by an output: its aggregates come first, but not those in a window's keys.
        {"SELECT rank() OVER () + sum(v) FROM g GROUP BY 1", "42803 aggregate functions are not allowed in GROUP BY"},
        {"SELECT sum(sum(v)) OVER () AS r FROM g GROUP BY r", "42803 aggregate functions are not allowed in GROUP BY"},
        {"SELECT rank() OVER (ORDER BY sum(v)) FROM g GROUP BY 1", NotAllowedIn("GROUP BY")},
        {"SELECT 1 + rank() OVER (PARTITION BY p, count(*)) AS r FROM g GROUP BY r", NotAllowedIn("GROUP BY")},
        {"SELECT rank() OVER (ORDER BY nope) FROM g GROUP BY 1", NotAllowedIn("GROUP BY")},
    });
}

TEST_F(WindowNamesTest, SubqueriesTakeTheirTurn) {
    ExpectErrors({
        {"SELECT nope, (SELECT 1 FROM one WHERE rank() OVER () = 1) FROM g", NoColumn("nope")},
        {"SELECT (SELECT 1 FROM one WHERE rank() OVER () = 1), nope FROM g", NotAllowedIn("WHERE")},
        {"SELECT (SELECT 1 FROM one WHERE rank() OVER () = 1) FROM g WHERE nope = 1", NotAllowedIn("WHERE")},
        {"SELECT id FROM g WHERE rank() OVER () = 1 AND EXISTS (SELECT nope)", NotAllowedIn("WHERE")},
        {"SELECT id FROM g WHERE EXISTS (SELECT nope) AND rank() OVER () = 1", NoColumn("nope")},
        {"SELECT (SELECT rank() OVER (ORDER BY zz) FROM one), nope FROM g", NoColumn("zz")},
        // One in a key waits with the key.
        {"SELECT rank() OVER (ORDER BY (SELECT zz FROM one)), nope FROM g", NoColumn("nope")},
        {"SELECT rank() OVER (ORDER BY (SELECT zz FROM one)) FROM g LIMIT nope", NoColumn("nope")},
        {"SELECT rank() OVER (ORDER BY (SELECT zz FROM one)) FROM g", NoColumn("zz")},
        {"SELECT rank() OVER (ORDER BY (SELECT rank() OVER w FROM one)) FROM g WINDOW w AS ()", NoWindow("w")},
        {"SELECT rank() OVER (ORDER BY (SELECT 1, 2)) FROM g", "42601 subquery must return only one column"},
        // As a subquery's left operand: the query, the operand's place, then its type.
        {"SELECT id FROM g WHERE rank() OVER () IN (SELECT zz FROM one)", NoColumn("zz")},
        {"SELECT id FROM g WHERE rank() OVER () IN (SELECT DATE '2020-01-01')", NotAllowedIn("WHERE")},
    });

    // A window belongs to the query it stands in, even over the outer query's column alone.
    const auto stmt = Resolve("SELECT (SELECT sum(g.v) OVER (PARTITION BY g.p ORDER BY x) FROM one) FROM g");
    const auto& sub = static_cast<const SubqueryExpr&>(*stmt->select_list[0].expr);
    const WindowCall& call = CallOf(sub.query->body->select->select_list[0].expr);
    EXPECT_EQ(static_cast<const ColumnRef&>(*call.args.at(0)).outer_level, 1u);
    EXPECT_EQ(static_cast<const ColumnRef&>(*call.def.partition_by.at(0)).outer_level, 1u);
    EXPECT_EQ(static_cast<const ColumnRef&>(*call.def.order_by.at(0).expr).outer_level, 0u);
    // An aggregate over outer columns alone is still refused in one.
    const std::string outer = "0A000 an aggregate of outer columns inside a subquery isn't supported yet";
    ExpectErrors({{"SELECT (SELECT rank() OVER (ORDER BY max(g.v)) FROM one) AS s FROM g", outer},
                  {"SELECT (SELECT sum(max(g.v)) OVER () FROM one) AS s FROM g", outer},
                  {"SELECT (SELECT rank() OVER (ORDER BY max(g.v)) FROM one WHERE nope = 1) AS s FROM g", NoColumn("nope")}});
}

TEST_F(WindowNamesTest, ArgumentErrors) {
    ExpectErrors({
        {"SELECT row_number() FROM g", NeedsOver("row_number")},
        {"SELECT rank() FROM g", NeedsOver("rank")},
        {"SELECT lag(v) FROM g", NeedsOver("lag")},
        {"SELECT id FROM g WHERE ntile(2) = 1", NeedsOver("ntile")},
        {"SELECT row_number(1) OVER () FROM g", NoFunction("row_number(integer)")},
        {"SELECT row_number(v) OVER () FROM g", NoFunction("row_number(integer)")},
        {"SELECT row_number(name, 1.5, NULL, 'x', d, b, f, true) OVER () FROM t", NoFunction("row_number(character varying, numeric, unknown, unknown, date, bigint, double precision, boolean)")},
        {"SELECT row_number(ts, tx) OVER () FROM ty", NoFunction("row_number(timestamp without time zone, text)")},
        {"SELECT rank(v) OVER (ORDER BY o) FROM g", NeedsGroup("rank")},
        {"SELECT dense_rank(1) OVER (ORDER BY o) FROM g", NeedsGroup("dense_rank")},
        {"SELECT percent_rank(v) OVER (ORDER BY o) FROM g", NeedsGroup("percent_rank")},
        {"SELECT cume_dist(1, 2) OVER (ORDER BY o) FROM g", NeedsGroup("cume_dist")},
        {"SELECT rank(v) FROM g", NeedsGroup("rank")},

        {"SELECT ntile(b) OVER (ORDER BY id) FROM t", NoFunction("ntile(bigint)")},
        {"SELECT ntile(2.0) OVER (ORDER BY id) FROM g", NoFunction("ntile(numeric)")},
        {"SELECT ntile() OVER (ORDER BY id) FROM g", NoFunction("ntile()")},
        {"SELECT ntile(*) OVER (ORDER BY id) FROM g", NoFunction("ntile()")},
        {"SELECT ntile(name) OVER (ORDER BY id) FROM t", NoFunction("ntile(character varying)")},
        {"SELECT ntile(1, 2) OVER () FROM g", NoFunction("ntile(integer, integer)")},
        {"SELECT ntile(v > 1) OVER () FROM g", NoFunction("ntile(boolean)")},
        {"SELECT ntile(count(*)) OVER () FROM g", NoFunction("ntile(bigint)")},

        {"SELECT lag(v, 1, tx) OVER (ORDER BY g.id) FROM g, ty", NoFunction("lag(integer, integer, text)")},
        {"SELECT lag(d, 1, 0) OVER (ORDER BY id) FROM t", NoFunction("lag(date, integer, integer)")},
        {"SELECT lag(tx, 1, 0) OVER (ORDER BY id) FROM ty", NoFunction("lag(text, integer, integer)")},
        {"SELECT lag(name, 1, 0) OVER (ORDER BY id) FROM t", NoFunction("lag(character varying, integer, integer)")},
        {"SELECT lead(v, 1, DATE '2000-01-01') OVER (ORDER BY id) FROM g", NoFunction("lead(integer, integer, date)")},
        {"SELECT lag(bo, 1, 0) OVER () FROM ty", NoFunction("lag(boolean, integer, integer)")},
        {"SELECT lag(v, b) OVER () FROM g, t", NoFunction("lag(integer, bigint)")},
        {"SELECT lag(v, 1.0) OVER (ORDER BY id) FROM g", NoFunction("lag(integer, numeric)")},
        {"SELECT lag(v, tx) OVER (ORDER BY g.id) FROM g, ty", NoFunction("lag(integer, text)")},
        {"SELECT lag(k, b, 0) OVER (ORDER BY id) FROM t", NoFunction("lag(integer, bigint, integer)")},
        {"SELECT lag(v, 'x', d) OVER () FROM g, t", NoFunction("lag(integer, unknown, date)")},
        {"SELECT lag() OVER (ORDER BY id) FROM g", NoFunction("lag()")},
        {"SELECT lead(v, 1, 2, 3) OVER (ORDER BY id) FROM g", NoFunction("lead(integer, integer, integer, integer)")},
        {"SELECT lag(*) OVER (ORDER BY id) FROM g", NoFunction("lag()")},

        {"SELECT nth_value(v, b) OVER () FROM g, t", NoFunction("nth_value(integer, bigint)")},
        {"SELECT nth_value(v, 1.0) OVER (ORDER BY id) FROM g", NoFunction("nth_value(integer, numeric)")},
        {"SELECT nth_value(v) OVER (ORDER BY id) FROM g", NoFunction("nth_value(integer)")},
        {"SELECT first_value(v, 1) OVER (ORDER BY id) FROM g", NoFunction("first_value(integer, integer)")},
        {"SELECT last_value(v, 1) OVER (ORDER BY id) FROM g", NoFunction("last_value(integer, integer)")},
        {"SELECT first_value() OVER (ORDER BY id) FROM g", NoFunction("first_value()")},
        {"SELECT first_value(*) OVER (ORDER BY id) FROM g", NoFunction("first_value()")},

        {"SELECT sum() OVER () FROM g", NoFunction("sum()")},
        {"SELECT count() OVER () FROM g", "42809 count(*) must be used to call a parameterless aggregate function"},
        {"SELECT sum(*) OVER () FROM g", NoFunction("sum()")},
        {"SELECT sum(v, v) OVER () FROM g", NoFunction("sum(integer, integer)")},
        {"SELECT count(DISTINCT v, 1.5) OVER () FROM g", NoFunction("count(integer, numeric)")},
        {"SELECT sum(tx) OVER () FROM ty", NoFunction("sum(text)")},
        {"SELECT sum(d) OVER () FROM t", NoFunction("sum(date)")},
        {"SELECT avg(d) OVER () FROM t", NoFunction("avg(date)")},
        {"SELECT avg(ts) OVER () FROM ty", NoFunction("avg(timestamp without time zone)")},
        {"SELECT min(bo) OVER () FROM ty", NoFunction("min(boolean)")},
        {"SELECT sum(bo) OVER () FROM ty", NoFunction("sum(boolean)")},
        {"SELECT max(v > 1) OVER () FROM g", NoFunction("max(boolean)")},
        {"SELECT sum(name) OVER () FROM t", NoFunction("sum(character varying)")},
        {"SELECT sum(sum(name)) OVER () FROM t", NoFunction("sum(character varying)")},
        {"SELECT sum(name + 1) OVER () FROM t", "42883 operator does not exist: character varying + integer"},
        {"SELECT sum(NULL) OVER () FROM g", "42725 function sum(unknown) is not unique"},
        {"SELECT avg('1') OVER () FROM g", "42725 function avg(unknown) is not unique"},
        {"SELECT lag(id, -NULL) OVER (ORDER BY id) FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, -(-NULL)) OVER (ORDER BY id) FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, -'1') OVER (ORDER BY id) FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, NULL + NULL) OVER (ORDER BY id) FROM g", "42725 operator is not unique: unknown + unknown"},
        {"SELECT lag(id, NULL - (NULL * '2')) OVER (ORDER BY id) FROM g", "42725 operator is not unique: unknown * unknown"},
        {"SELECT nth_value(id, NULL / NULL) OVER () FROM g", "42725 operator is not unique: unknown / unknown"},
        {"SELECT ntile(NULL - '1') OVER () FROM g", "42725 operator is not unique: unknown - unknown"},
        {"SELECT lag(-NULL) OVER () FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(-NULL, 1, id) OVER () FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, 1, NULL + NULL) OVER () FROM g", "42725 operator is not unique: unknown + unknown"},
        {"SELECT sum(-NULL) OVER () FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT count(-NULL) OVER () FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, 1 = -NULL) OVER () FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, -NULL) FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, -NULL) OVER nope FROM g", "42725 operator is not unique: - unknown"},
        {"SELECT lag(id, max(NULL)) OVER (ORDER BY id) FROM g GROUP BY id", NoFunction("lag(integer, text)")},
        {"SELECT ntile(min('2')) OVER () FROM g", NoFunction("ntile(text)")},
        {"SELECT sum(max(NULL)) OVER () FROM g", NoFunction("sum(text)")},
        {"SELECT lag(max('x'), 1, 5) OVER () FROM g", NoFunction("lag(text, integer, integer)")},
        {"SELECT lag(id, sum(NULL)) OVER (ORDER BY id) FROM g GROUP BY id", "42725 function sum(unknown) is not unique"},
        {"SELECT first_value(avg('1')) OVER () FROM g", "42725 function avg(unknown) is not unique"},
        {"SELECT count(DISTINCT v) OVER () FROM g", kNoDistinct},
        {"SELECT sum(DISTINCT v) OVER (ORDER BY id) FROM g", kNoDistinct},
        {"SELECT lag(DISTINCT v) OVER (ORDER BY id) FROM g", kNoDistinct},
    });

    // A CASE is its widest number, a subquery its output, a FROM query's column what it copies.
    ExpectErrors({
        {"SELECT ntile(CASE WHEN v = 1 THEN 1 ELSE 2.5 END) OVER () FROM g", NoFunction("ntile(numeric)")},
        {"SELECT lag(k, CASE WHEN k = 1 THEN 1 ELSE b END) OVER () FROM t", NoFunction("lag(integer, bigint)")},
        {"SELECT ntile(CASE WHEN true THEN '1' END) OVER () FROM g", NoFunction("ntile(text)")},
        {"SELECT ntile(id * 1.0) OVER () FROM g", NoFunction("ntile(numeric)")},
        {"SELECT ntile(f + 1) OVER () FROM t", NoFunction("ntile(double precision)")},
        {"SELECT ntile((SELECT count(*) FROM g)) OVER () FROM g", NoFunction("ntile(bigint)")},
        {"SELECT ntile((SELECT 'x')) OVER () FROM g", NoFunction("ntile(text)")},
        {"SELECT ntile(1 + (SELECT 1.5)) OVER () FROM g", NoFunction("ntile(numeric)")},
        {"SELECT ntile(EXISTS (SELECT 1)) OVER () FROM g", NoFunction("ntile(boolean)")},
        {"SELECT ntile(q.n) OVER () FROM (SELECT avg(v) AS n FROM g) q", NoFunction("ntile(numeric)")},
        {"SELECT ntile(q.n) OVER () FROM (SELECT count(*) AS n FROM g) q", NoFunction("ntile(bigint)")},
        {"SELECT ntile(q.n) OVER () FROM (SELECT m AS n FROM t) q", NoFunction("ntile(numeric)")},
        {"SELECT ntile(q.n) OVER () FROM (SELECT f AS n FROM t) q", NoFunction("ntile(double precision)")},
        {"SELECT ntile(q.n) OVER () FROM (SELECT name AS n FROM t) q", NoFunction("ntile(character varying)")},
        {"SELECT ntile(q.n) OVER () FROM (SELECT 'x' AS n) q", NoFunction("ntile(text)")},
        {"SELECT ntile(id) OVER () FROM g FULL JOIN (SELECT count(*) AS id FROM one) q USING (id)", NoFunction("ntile(bigint)")},
    });

    for (const std::string sql : {"SELECT row_number(*) OVER () FROM g", "SELECT rank(*) OVER (), dense_rank(*) OVER (), percent_rank(*) OVER (), cume_dist(*) OVER () FROM g",
                                  "SELECT count(*) OVER (), count(v) OVER (), count(name) OVER (), count(NULL) OVER () FROM g, t", "SELECT ntile(v / 2) OVER (), ntile(max(v)) OVER () FROM g",
                                  "SELECT ntile(CASE WHEN v = 1 THEN 1 ELSE NULL END) OVER () FROM g", "SELECT ntile((SELECT 1)) OVER (), lag(id, (SELECT x FROM one)) OVER () FROM g",
                                  "SELECT sum(b) OVER (), avg(m) OVER (), sum(f) OVER (), min(d) OVER (), max(name) OVER () FROM t", "SELECT max('x') OVER (), min(NULL) OVER (), max(ts) OVER () FROM ty",
                                  "SELECT lag(k, 1, b) OVER (), lag(b, 1, 0) OVER (), lead(m, 1, f) OVER (), lag(f, 1, 0) OVER () FROM t", "SELECT lag(name, 1, tx) OVER (), lag(bo, 1, false) OVER () FROM t, ty",
                                  "SELECT first_value(1.5) OVER (), last_value(d) OVER (), nth_value(name, 2) OVER () FROM t", "SELECT lag(CASE WHEN true THEN 'x' END) OVER () FROM g",
                                  "SELECT ntile(si) OVER (), lag(id, si) OVER (), nth_value(tx, si) OVER (), sum(si) OVER () FROM ty"}) {
        EXPECT_NO_THROW((void)Resolve(sql)) << sql;
    }
}

TEST_F(WindowNamesTest, UntypedLiteralsAreRead) {
    // Each string becomes the type the function takes there; a NULL stays as it is.
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"ntile('2')", "ntile(INTEGER:2)"},
        {"ntile(NULL)", "ntile(NULL)"},
        {"lag(id, ' 1 ')", "lag(id@?, INTEGER:1)"},
        {"nth_value(id, '2')", "nth_value(id@?, INTEGER:2)"},
        {"lag(k, NULL)", "lag(k@?, NULL)"},
        {"lag(k, 1, '7')", "lag(k@?, INTEGER:1, INTEGER:7)"},
        {"lag('7', 1, k)", "lag(INTEGER:7, INTEGER:1, k@?)"},
        {"lag(b, 1, '7')", "lag(b@?, INTEGER:1, BIGINT:7)"},
        {"lag(d, 1, '2020-01-02')", "lag(d@?, INTEGER:1, DATE:2020-01-02)"},
        {"lag(name, 1, '7')", "lag(name@?, INTEGER:1, VARCHAR:'7')"},
        {"lag('x', 1, 'y')", "lag(VARCHAR:'x', INTEGER:1, VARCHAR:'y')"},
        {"lag(NULL, 1, NULL)", "lag(NULL, INTEGER:1, NULL)"},
        {"max('x')", "MAX(VARCHAR:'x')"},
    };
    for (const auto& [call, text] : cases) EXPECT_EQ(TextOf(Resolve("SELECT " + call + " OVER () FROM t")->select_list[0].expr), text + " OVER ()") << call;
    const auto numeric = Resolve("SELECT lag(m, 1, '1.50') OVER () FROM t");
    const auto& otherwise = static_cast<const Literal&>(*CallOf(numeric->select_list[0].expr).args.at(2));
    EXPECT_EQ(otherwise.value.type_, TypeId::DECIMAL);
    EXPECT_EQ(otherwise.text, std::optional<std::string>("1.50"));
    const auto boolean = Resolve("SELECT lag(bo, 1, ' TRUE') OVER (), lag(k > 1, 1, 'off') OVER (), lag(bo, 1, 'f') OVER (), lag(bo, 1, '1') OVER () FROM t, ty");
    const std::string truths[] = {"true", "false", "false", "true"};
    for (size_t i = 0; i < 4; ++i) EXPECT_EQ(static_cast<const Literal&>(*CallOf(boolean->select_list[i].expr).args.at(2)).text, std::optional<std::string>(truths[i])) << i;

    ExpectErrors({
        {"SELECT lag('x') OVER (ORDER BY id) FROM g", kUntyped},
        {"SELECT lag(NULL) OVER (ORDER BY id) FROM g", kUntyped},
        {"SELECT lag('x', 1) OVER () FROM g", kUntyped},
        {"SELECT lag('x', 'y') OVER () FROM g", kUntyped},
        {"SELECT first_value('x') OVER () FROM one", kUntyped},
        {"SELECT first_value(NULL) OVER () FROM one", kUntyped},
        {"SELECT last_value(NULL) OVER () FROM one", kUntyped},
        {"SELECT nth_value(NULL, 1) OVER () FROM one", kUntyped},
        {"SELECT lag('x', 1.5, 'y') OVER () FROM g", NoFunction("lag(unknown, numeric, unknown)")},
        {"SELECT ntile('x') OVER (ORDER BY id) FROM g", kNotAnInteger},
        {"SELECT lag(v, 'x') OVER () FROM g", kNotAnInteger},
        {"SELECT lag(v, 1, 'x') OVER (ORDER BY id) FROM g", kNotAnInteger},
        {"SELECT lag('x', 1, 5) OVER () FROM g", kNotAnInteger},
        {"SELECT lag(v, 'x', 'y') OVER () FROM g", kNotAnInteger},
        {"SELECT nth_value(v, 'x') OVER () FROM g", kNotAnInteger},
        {"SELECT lag(v, '3000000000') OVER () FROM g", "22003 value \"3000000000\" is out of range for type integer"},
        {"SELECT lag(b, 1, 'x') OVER () FROM t", "22P02 invalid input syntax for type bigint: \"x\""},
        {"SELECT lag(m, 1, 'x') OVER () FROM t", "22P02 invalid input syntax for type numeric: \"x\""},
        {"SELECT lag(f, 1, 'x') OVER () FROM t", "22P02 invalid input syntax for type double precision: \"x\""},
        {"SELECT lag(d, 1, 'x') OVER () FROM t", "22007 invalid input syntax for type date: \"x\""},
        {"SELECT lag(v > 1, 1, 'x') OVER () FROM g", "22P02 invalid input syntax for type boolean: \"x\""},
        {"SELECT lag(v > 1, 1, 'o') OVER () FROM g", "22P02 invalid input syntax for type boolean: \"o\""},
    });
}

TEST_F(WindowNamesTest, TypedAsASubquerysOperand) {
    const auto mismatch = [](const std::string& ops) { return "42883 operator does not exist: " + ops; };
    ExpectErrors({
        {"SELECT lag(v, 1, 0.5) OVER () IN (SELECT DATE '2020-01-01') FROM g", mismatch("numeric = date")},
        {"SELECT -lead(v, 1, 0.5) OVER () IN (SELECT DATE '2020-01-01') FROM g", mismatch("numeric = date")},
        {"SELECT lag(NULL, 1, 5) OVER () IN (SELECT DATE '2020-01-01') FROM g", mismatch("integer = date")},
        {"SELECT lead(k, 1, b) OVER () IN (SELECT DATE '2020-01-01') FROM t", mismatch("bigint = date")},
        {"SELECT lag('x', 1, 'y') OVER () IN (SELECT DATE '2020-01-01') FROM g", mismatch("text = date")},
        {"SELECT max('x') OVER () IN (SELECT DATE '2020-01-01') FROM g", mismatch("text = date")},
        {"SELECT lag(v, 1, (SELECT 0.5)) OVER () IN (SELECT DATE '2020-01-01') FROM g", mismatch("numeric = date")},
        {"SELECT rank() OVER (ORDER BY (SELECT 1)) IN (SELECT DATE '2020-01-01') FROM g", mismatch("bigint = date")},
        {"SELECT first_value(d) OVER () IN (SELECT 1) FROM t", mismatch("date = integer")},
        {"SELECT nth_value(name, 2) OVER (ORDER BY id) IN (SELECT 1) FROM t", mismatch("character varying = integer")},
        {"SELECT rank() OVER () IN (SELECT DATE '2020-01-01') FROM g WHERE nope = 1", mismatch("bigint = date")},
    });

    // Each call types its arguments once, so a long nest is refused at once.
    std::string nest = "v";
    for (int i = 0; i < 40; ++i) nest = "lag(" + nest + ") OVER ()";
    EXPECT_EQ(ErrorOf("SELECT " + nest + " IN (SELECT 1) FROM g"), kNested);
}

TEST_F(WindowNamesTest, KeysAreExpressions) {
    // A number, a string or a NULL is a constant here, never an output's position.
    const auto stmt = Resolve("SELECT rank() OVER (PARTITION BY 2 ORDER BY 1, 99, 'x', NULL) FROM g");
    EXPECT_EQ(KeysOf(CallOf(stmt->select_list[0].expr).def), "INTEGER:1 INTEGER:99 VARCHAR:'x' NULL | INTEGER:2");
    for (const OrderByItem& item : CallOf(stmt->select_list[0].expr).def.order_by) EXPECT_FALSE(item.output);

    ExpectErrors({
        {"SELECT id AS q, rank() OVER (ORDER BY q) FROM g", NoColumn("q")},
        {"SELECT p AS q, rank() OVER (PARTITION BY q) FROM g", NoColumn("q")},
        {"SELECT p AS q, rank() OVER w FROM g WINDOW w AS (ORDER BY q)", NoColumn("q")},
        {"SELECT p + 2 AS k, count(*) OVER (PARTITION BY k) FROM g GROUP BY k", NoColumn("k")},
        {"SELECT id, rank() OVER (ORDER BY id) AS r FROM g ORDER BY -r", NoColumn("r")},
    });
    // An alias that is also a column's name reads the column.
    EXPECT_EQ(KeysOf(CallOf(Resolve("SELECT -id AS v, rank() OVER (ORDER BY v) FROM g")->select_list[1].expr).def), "v#4 |");
}

TEST_F(WindowNamesTest, OutputsAreNamedAsPostgresNamesThem) {
    const auto names = [&](const std::string& list) { return OutputNames(Resolve("SELECT " + list + " FROM g")->select_list); };
    using Names = std::vector<std::string>;
    EXPECT_EQ(names("row_number() OVER (), rank() OVER (), dense_rank() OVER (), percent_rank() OVER (), cume_dist() OVER ()"),
              (Names{"row_number", "rank", "dense_rank", "percent_rank", "cume_dist"}));
    EXPECT_EQ(names("ntile(2) OVER (), lag(v) OVER (), LEAD(v) OVER (), first_value(v) OVER (), last_value(v) OVER (), nth_value(v, 1) OVER ()"),
              (Names{"ntile", "lag", "lead", "first_value", "last_value", "nth_value"}));
    // An aggregate's as with no OVER, numbered as those are.
    EXPECT_EQ(names("sum(v), count(*), max(v + 1), max(v + 2), max(v + 1)"), (Names{"sum_v", "count_star", "max_expr_2", "max_expr_3", "max_expr_2"}));
    EXPECT_EQ(names("sum(v) OVER (), count(*) OVER (), max(v + 1) OVER (), max(v + 2) OVER (), max(v + 1) OVER ()"),
              (Names{"sum_v", "count_star", "max_expr_2", "max_expr_3", "max_expr_2"}));
    // A plain aggregate's number doesn't move for the windows before it.
    EXPECT_EQ(names("sum(sum(v)) OVER (), max(v + 1), 1 + rank() OVER (), rank() OVER () AS r"), (Names{"sum_expr_0", "max_expr_1", "expr", "r"}));

    // ORDER BY and DISTINCT ON find a window function's output by that name, before a column.
    const auto output = [&](const std::string& sql) { return Resolve(sql)->order_by.at(0).output; };
    EXPECT_EQ(output("SELECT id, row_number() OVER (ORDER BY id DESC) FROM g ORDER BY row_number"), std::optional<size_t>(1));
    EXPECT_EQ(output("SELECT id, sum(v) OVER () FROM g ORDER BY sum_v"), std::optional<size_t>(1));
    EXPECT_EQ(output("SELECT row_number() OVER w, row_number() OVER (ORDER BY id) FROM g WINDOW w AS (ORDER BY id) ORDER BY row_number"), std::optional<size_t>(0));
    EXPECT_EQ(Resolve("SELECT DISTINCT ON (rank) id, rank() OVER (ORDER BY id) FROM g ORDER BY rank")->distinct_on_output.at(0), std::optional<size_t>(1));
    ExpectErrors({
        {"SELECT row_number() OVER (ORDER BY id), row_number() OVER (ORDER BY o) FROM g ORDER BY row_number", "42702 ORDER BY \"row_number\" is ambiguous"},
        {"SELECT row_number() OVER () AS r FROM g ORDER BY row_number", NoColumn("row_number")},
        {"SELECT row_number() OVER () + 1 FROM g ORDER BY row_number", NoColumn("row_number")},
        {"SELECT row_number() OVER (), rank() OVER () AS row_number FROM g GROUP BY row_number", "42702 GROUP BY \"row_number\" is ambiguous"},
        {"SELECT 1 FROM g GROUP BY row_number", NoColumn("row_number")},
    });
}

TEST_F(WindowNamesTest, ASortKeyReadsTheOutputThatKeepsItsName) {
    using Names = std::vector<std::string>;
    // OVER w and OVER (w) are two windows to ORDER BY, and one once they're completed; and a
    // key's g.v is v only once it resolves. The numbers in the names mustn't move for that.
    const auto two = Resolve("SELECT max(v + 1) OVER w, max(v + 1) OVER (w), max(v + 2) OVER () FROM g WINDOW w AS (ORDER BY id) ORDER BY max_expr_1");
    EXPECT_TRUE(ExpressionEquals(two->select_list[0].expr.get(), two->select_list[1].expr.get()));
    EXPECT_EQ(OutputNames(two->select_list), (Names{"max_expr_0", "max_expr_1", "max_expr_2"}));
    EXPECT_EQ(two->order_by.at(0).output, std::optional<size_t>(1));

    const std::string shifted = "SELECT rank() OVER (ORDER BY sum(g.v + 1)), sum(v + 1), max(v + 2) FROM g";
    const auto key = Resolve(shifted + " ORDER BY max_expr_2");
    EXPECT_EQ(OutputNames(key->select_list), (Names{"rank", "sum_expr_1", "max_expr_2"}));
    EXPECT_EQ(key->order_by.at(0).output, std::optional<size_t>(2));
    // A name no output ends up with isn't found.
    ExpectErrors({{shifted + " ORDER BY max_expr_1", NoColumn("max_expr_1")}});

    // A written alias stays, and with no window nothing is given one.
    EXPECT_EQ(Resolve("SELECT rank() OVER () AS r, id FROM g ORDER BY r")->select_list[0].alias, std::optional<std::string>("r"));
    EXPECT_FALSE(Resolve("SELECT max(v + 1), id FROM g GROUP BY id ORDER BY max_expr_0")->select_list[0].alias);
}

TEST_F(WindowNamesTest, RepeatedWindowsUnderDistinct) {
    // A sort key that repeats a selected window reads that output, however its window is named.
    for (const std::string sql : {"SELECT DISTINCT rank() OVER (ORDER BY o) FROM g ORDER BY rank() OVER (ORDER BY o)",
                                  "SELECT DISTINCT rank() OVER w FROM g WINDOW w AS (ORDER BY o) ORDER BY rank() OVER (ORDER BY o)",
                                  "SELECT DISTINCT rank() OVER (ORDER BY o) FROM g WINDOW w AS (ORDER BY o) ORDER BY rank() OVER w",
                                  "SELECT DISTINCT rank() OVER w + 1 FROM g WINDOW w AS (ORDER BY o) ORDER BY rank() OVER w + 1",
                                  "SELECT DISTINCT rank() OVER (w ORDER BY o) FROM g WINDOW w AS (PARTITION BY p) ORDER BY rank() OVER (w ORDER BY o)",
                                  "SELECT DISTINCT sum(v) OVER (ORDER BY o) FROM g ORDER BY sum(g.v) OVER (ORDER BY o)",
                                  "SELECT DISTINCT lag(v, '1') OVER (ORDER BY o) FROM g ORDER BY lag(v, 1) OVER (ORDER BY o)"}) {
        const auto stmt = Resolve(sql);
        EXPECT_EQ(stmt->order_by.at(0).output, std::optional<size_t>(0)) << sql;
        EXPECT_TRUE(stmt->windows.empty()) << sql;
    }
    EXPECT_NO_THROW((void)Resolve("SELECT DISTINCT ON (rank() OVER w) id FROM g WINDOW w AS (ORDER BY o) ORDER BY rank() OVER (ORDER BY o), id"));
    // Without DISTINCT it's a sort key of its own.
    EXPECT_FALSE(Resolve("SELECT rank() OVER (ORDER BY o) FROM g ORDER BY rank() OVER (ORDER BY o)")->order_by.at(0).output);

    // Postgres compares the windows as written.
    ExpectErrors({
        {"SELECT DISTINCT p FROM g ORDER BY rank() OVER (ORDER BY p)", kNotSelected},
        {"SELECT DISTINCT rank() OVER (ORDER BY o) FROM g ORDER BY rank() OVER (ORDER BY id)", kNotSelected},
        {"SELECT DISTINCT rank() OVER (ORDER BY o) FROM g ORDER BY rank() OVER (ORDER BY g.o)", kNotSelected},
        {"SELECT DISTINCT rank() OVER (ORDER BY o) FROM g ORDER BY rank() OVER (ORDER BY o NULLS LAST)", kNotSelected},
        {"SELECT DISTINCT rank() OVER (w) FROM g WINDOW w AS (ORDER BY o) ORDER BY rank() OVER w", kNotSelected},
        {"SELECT DISTINCT rank() OVER (w ORDER BY o) FROM g WINDOW w AS (PARTITION BY p) ORDER BY rank() OVER (PARTITION BY p ORDER BY o)", kNotSelected},
        {"SELECT DISTINCT ON (rank() OVER (ORDER BY o)) id FROM g ORDER BY id", "42P10 SELECT DISTINCT ON expressions must match initial ORDER BY expressions"},
        {"SELECT DISTINCT ON (p) p, id FROM g ORDER BY rank() OVER (ORDER BY id)", "42P10 SELECT DISTINCT ON expressions must match initial ORDER BY expressions"},
    });
}

}  // namespace shilmandb
