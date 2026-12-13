#include <gtest/gtest.h>
#include <unistd.h>

#include "common/exception.hpp"
#include "engine/database.hpp"
#include "reference/reference.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

// The frozen reference planner's own boundary: every shape it refuses, each with its
// code and exact text, the errors it raises first, and what it still plans.
namespace shilmandb {
namespace {

class ReferencePlannerRefusalsTest : public ::testing::Test {
protected:
    std::string file_;
    std::unique_ptr<Database> db_;

    void SetUp() override {
        file_ = (std::filesystem::temp_directory_path() / ("shilmandb_reference_refusals_" + std::to_string(::getpid()) + ".db")).string();
        std::filesystem::remove(file_);
        db_ = std::make_unique<Database>(file_);
        // Tables with no storage: planning never reads them.
        const auto create = [&](const std::string& name, const std::vector<std::string>& columns) {
            std::vector<Column> cols;
            for (const auto& c : columns) cols.emplace_back(c, TypeId::INTEGER);
            ASSERT_NE(db_->GetCatalog()->CreateTable(name, Schema(cols)), nullptr) << name;
        };
        create("t", {"a", "b", "id", "k"});
        create("a", {"k"});
        create("b", {"j"});
        create("c", {"m"});
        create("small", {"k"});
        create("big", {"k"});
    }

    void TearDown() override {
        db_.reset();
        std::filesystem::remove(file_);
    }

    // What the reference's planner does with sql: "no error", or the code and text.
    [[nodiscard]] std::string Outcome(const std::string& sql, const reference::Options& options = {}) const {
        try {
            (void)reference::Plan(*db_, sql, options);
        } catch (const DatabaseException& e) {
            return std::string(e.State().Code()) + " " + e.what();
        }
        return "no error";
    }
};

}  // namespace

TEST_F(ReferencePlannerRefusalsTest, EachRefusalKeepsItsCodeAndText) {
    const std::string expression_limit = "0A000 a LIMIT other than a non-negative integer isn't supported yet";
    const std::string distinct_aggregate = "0A000 DISTINCT inside an aggregate isn't supported yet";
    const std::string not_selected = "0A000 ORDER BY a key that isn't selected isn't supported yet";
    const std::string no_from = "0A000 SELECT without FROM isn't supported yet";
    const std::string left_join = "0A000 LEFT JOIN isn't supported yet";
    const std::string subquery = "0A000 a subquery in FROM isn't supported yet";
    const std::string values = "0A000 VALUES isn't supported yet";
    const std::string column_aliases = "0A000 column aliases on a table isn't supported yet";

    const std::pair<std::string, std::string> cases[] = {
        // FROM items, refused before any table is looked up.
        {"SELECT * FROM (SELECT k FROM small) x", subquery},
        {"SELECT * FROM t JOIN (SELECT a FROM t) x ON t.a = x.a", subquery},
        {"SELECT * FROM t, (SELECT a FROM t UNION SELECT b FROM t) x", subquery},
        {"SELECT * FROM (WITH c AS (SELECT a FROM t) SELECT a FROM c) x", subquery},
        {"SELECT * FROM nope, (SELECT 1) x", subquery},
        {"SELECT * FROM (VALUES (1)) v", values},
        {"SELECT * FROM t LEFT JOIN (VALUES (1)) v (k) ON t.a = v.k", values},
        {"SELECT zz FROM t, (VALUES (1)) v", values},
        {"SELECT x.q FROM big x (q) WHERE x.q < 3", column_aliases},
        {"SELECT 1 FROM small, big AS x (q) JOIN nope ON true", column_aliases},

        // LEFT JOIN, refused before any planning.
        {"SELECT * FROM a LEFT JOIN b ON a.k = b.j", left_join},
        {"SELECT k FROM a LEFT OUTER JOIN b ON k = j", left_join},
        {"SELECT k FROM a JOIN b ON k = j LEFT JOIN c ON k = m", left_join},

        // No FROM, once names resolve.
        {"SELECT 1", no_from},
        {"SELECT 1 + 2 AS x WHERE false", no_from},
        {"SELECT COUNT(*)", no_from},
        {"SELECT DISTINCT 1", no_from},
        {"SELECT nope", "42703 column \"nope\" does not exist"},

        // DISTINCT, DISTINCT ON and distinct aggregates.
        {"SELECT DISTINCT id FROM t", "0A000 DISTINCT isn't supported yet"},
        {"SELECT DISTINCT * FROM t ORDER BY id", "0A000 DISTINCT isn't supported yet"},
        {"SELECT DISTINCT id + 1 FROM t ORDER BY id + 1", "0A000 DISTINCT isn't supported yet"},
        {"SELECT DISTINCT id FROM t ORDER BY 1", "0A000 DISTINCT isn't supported yet"},
        {"SELECT DISTINCT ON (k) id, k FROM t ORDER BY k", "0A000 DISTINCT ON isn't supported yet"},
        {"SELECT DISTINCT ON (1) id, k FROM t", "0A000 DISTINCT ON isn't supported yet"},
        {"SELECT DISTINCT ON (COUNT(DISTINCT id)) k FROM t GROUP BY k", "0A000 DISTINCT ON isn't supported yet"},
        {"SELECT COUNT(DISTINCT k) FROM t", distinct_aggregate},
        {"SELECT k, SUM(DISTINCT id) + 1 FROM t GROUP BY k", distinct_aggregate},
        {"SELECT k FROM t GROUP BY k HAVING COUNT(DISTINCT id) > 1", distinct_aggregate},
        {"SELECT k FROM t GROUP BY k ORDER BY MAX(DISTINCT id)", distinct_aggregate},

        // DISTINCT ON keys and DISTINCT's sort keys resolve first.
        {"SELECT DISTINCT ON (zz) id FROM t", "42703 column \"zz\" does not exist"},
        {"SELECT DISTINCT ON (3) id, k FROM t", "42P10 DISTINCT ON position 3 is not in select list"},
        {"SELECT DISTINCT ON (true) id FROM t", "42601 non-integer constant in DISTINCT ON"},
        {"SELECT DISTINCT ON (x) id AS x, k AS x FROM t", "42702 DISTINCT ON \"x\" is ambiguous"},
        {"SELECT DISTINCT ON (k) id, k FROM t ORDER BY id", "42P10 SELECT DISTINCT ON expressions must match initial ORDER BY expressions"},
        {"SELECT DISTINCT k FROM t ORDER BY id", "42P10 for SELECT DISTINCT, ORDER BY expressions must appear in select list"},

        // ORDER BY.
        {"SELECT a FROM t ORDER BY 1", "0A000 ORDER BY position isn't supported yet"},
        {"SELECT a FROM t ORDER BY a NULLS FIRST", "0A000 NULLS FIRST isn't supported yet"},
        {"SELECT a FROM t ORDER BY a DESC NULLS LAST", "0A000 NULLS LAST isn't supported yet"},
        {"SELECT a FROM t ORDER BY b", not_selected},
        {"SELECT b FROM t GROUP BY b ORDER BY COUNT(*)", not_selected},
        {"SELECT a FROM t ORDER BY 2", "42P10 ORDER BY position 2 is not in select list"},
        {"SELECT a FROM t ORDER BY 'x'", "42601 non-integer constant in ORDER BY"},

        // GROUP BY and HAVING.
        {"SELECT b, COUNT(*) FROM t GROUP BY 1", "0A000 GROUP BY position isn't supported yet"},
        {"SELECT b + 1 AS c, COUNT(*) FROM t GROUP BY c", "0A000 GROUP BY an alias isn't supported yet"},
        {"SELECT b + 1, COUNT(*) FROM t GROUP BY b + 1", "0A000 GROUP BY an expression isn't supported yet"},
        {"SELECT b FROM t GROUP BY b HAVING COUNT(*) > 1", "0A000 HAVING with an aggregate isn't supported yet"},
        {"SELECT a, b FROM t GROUP BY a", "42803 column \"t.b\" must appear in the GROUP BY clause or be used in an aggregate function"},

        // Paging: only LIMIT n, while a column or a boolean is refused as Postgres does.
        {"SELECT id FROM t ORDER BY id OFFSET 1", "0A000 OFFSET isn't supported yet"},
        {"SELECT id FROM t ORDER BY id LIMIT 2 OFFSET 0 ROWS", "0A000 OFFSET isn't supported yet"},
        {"SELECT id FROM t ORDER BY id FETCH FIRST 2 ROWS ONLY", "0A000 FETCH isn't supported yet"},
        {"SELECT id FROM t FETCH NEXT ROW ONLY", "0A000 FETCH isn't supported yet"},
        {"SELECT id FROM t LIMIT ALL", "0A000 LIMIT ALL isn't supported yet"},
        {"SELECT id FROM t LIMIT NULL", "0A000 LIMIT ALL isn't supported yet"},
        {"SELECT id FROM t ORDER BY id LIMIT 1 + 1", expression_limit},
        {"SELECT id FROM t LIMIT 1.5", expression_limit},
        {"SELECT id FROM t LIMIT 99999999999999999999", expression_limit},
        {"SELECT id FROM t LIMIT -1", expression_limit},
        {"SELECT id FROM t LIMIT k", "42P10 argument of LIMIT must not contain variables"},
        {"SELECT id FROM t LIMIT true", "42804 argument of LIMIT must be type bigint, not type boolean"},
        {"SELECT id FROM t ORDER BY id LIMIT FALSE", "42804 argument of LIMIT must be type bigint, not type boolean"},

        // Names across FROM items: a duplicate before a later unknown table.
        {"SELECT 1 FROM small, small, nope", "42712 table name \"small\" specified more than once"},
        {"SELECT 1 FROM nope, small, small", "42P01 Table not found: nope"},

        // What it still plans.
        {"SELECT id FROM t LIMIT (2)", "no error"},
        {"SELECT id FROM t LIMIT 3000000000", "no error"},
        {"SELECT b, COUNT(*) FROM t GROUP BY b HAVING b > 1 ORDER BY b, COUNT(*) DESC", "no error"},
        {"SELECT a, b FROM t ORDER BY b + a DESC, a", "no error"},
        {"SELECT a FROM t WHERE 1 / 0 = 1", "no error"},
        {"SELECT id FROM t WHERE k > 15 AND TRUE", "no error"},
    };
    for (const auto& [sql, want] : cases) EXPECT_EQ(Outcome(sql), want) << sql;

    // A forced order doesn't get past the LEFT JOIN refusal.
    reference::Options forced;
    forced.forced_join_order = std::vector<int>{1, 0};
    for (const std::string sql : {"SELECT * FROM a LEFT JOIN b ON a.k = b.j", "SELECT k FROM a JOIN b ON k = j LEFT JOIN c ON k = m"}) {
        EXPECT_EQ(Outcome(sql, forced), left_join) << sql;
    }
}

}  // namespace shilmandb
