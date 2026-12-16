#pragma once

#include "engine/database.hpp"
#include "common/exception.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// The TPC-H tables, indexes and queries every bench tool and test runs.
namespace shilmandb::tpch {

// Schemas

// Money is DECIMAL to the executor and stored as NUMERIC(15,2) when columnar.
// Marks every DECIMAL column that way; in TPC-H those are the 8 money columns.
[[nodiscard]] inline Schema MoneyAsNumeric(std::vector<Column> columns) {
    for (Column& c : columns) {
        if (c.type == TypeId::DECIMAL) c.storage_type = ColumnType::Numeric(15, 2);
    }
    return Schema(std::move(columns));
}

[[nodiscard]] inline Schema LineitemSchema() {
    return MoneyAsNumeric({
        {"l_orderkey", TypeId::BIGINT},
        {"l_partkey", TypeId::BIGINT},
        {"l_suppkey", TypeId::BIGINT},
        {"l_linenumber", TypeId::INTEGER},
        {"l_quantity", TypeId::DECIMAL},
        {"l_extendedprice", TypeId::DECIMAL},
        {"l_discount", TypeId::DECIMAL},
        {"l_tax", TypeId::DECIMAL},
        {"l_returnflag", TypeId::VARCHAR},
        {"l_linestatus", TypeId::VARCHAR},
        {"l_shipdate", TypeId::DATE},
        {"l_commitdate", TypeId::DATE},
        {"l_receiptdate", TypeId::DATE},
        {"l_shipinstruct", TypeId::VARCHAR},
        {"l_shipmode", TypeId::VARCHAR},
        {"l_comment", TypeId::VARCHAR},
    });
}

[[nodiscard]] inline Schema OrdersSchema() {
    return MoneyAsNumeric({
        {"o_orderkey", TypeId::BIGINT},
        {"o_custkey", TypeId::BIGINT},
        {"o_orderstatus", TypeId::VARCHAR},
        {"o_totalprice", TypeId::DECIMAL},
        {"o_orderdate", TypeId::DATE},
        {"o_orderpriority", TypeId::VARCHAR},
        {"o_clerk", TypeId::VARCHAR},
        {"o_shippriority", TypeId::INTEGER},
        {"o_comment", TypeId::VARCHAR},
    });
}

[[nodiscard]] inline Schema CustomerSchema() {
    return MoneyAsNumeric({
        {"c_custkey", TypeId::BIGINT},
        {"c_name", TypeId::VARCHAR},
        {"c_address", TypeId::VARCHAR},
        {"c_nationkey", TypeId::BIGINT},
        {"c_phone", TypeId::VARCHAR},
        {"c_acctbal", TypeId::DECIMAL},
        {"c_mktsegment", TypeId::VARCHAR},
        {"c_comment", TypeId::VARCHAR},
    });
}

[[nodiscard]] inline Schema SupplierSchema() {
    return MoneyAsNumeric({
        {"s_suppkey", TypeId::BIGINT},
        {"s_name", TypeId::VARCHAR},
        {"s_address", TypeId::VARCHAR},
        {"s_nationkey", TypeId::BIGINT},
        {"s_phone", TypeId::VARCHAR},
        {"s_acctbal", TypeId::DECIMAL},
        {"s_comment", TypeId::VARCHAR},
    });
}

[[nodiscard]] inline Schema NationSchema() {
    return Schema({
        {"n_nationkey", TypeId::BIGINT},
        {"n_name", TypeId::VARCHAR},
        {"n_regionkey", TypeId::BIGINT},
        {"n_comment", TypeId::VARCHAR},
    });
}

[[nodiscard]] inline Schema RegionSchema() {
    return Schema({
        {"r_regionkey", TypeId::BIGINT},
        {"r_name", TypeId::VARCHAR},
        {"r_comment", TypeId::VARCHAR},
    });
}

[[nodiscard]] inline Schema PartSchema() {
    return MoneyAsNumeric({
        {"p_partkey", TypeId::BIGINT},
        {"p_name", TypeId::VARCHAR},
        {"p_mfgr", TypeId::VARCHAR},
        {"p_brand", TypeId::VARCHAR},
        {"p_type", TypeId::VARCHAR},
        {"p_size", TypeId::INTEGER},
        {"p_container", TypeId::VARCHAR},
        {"p_retailprice", TypeId::DECIMAL},
        {"p_comment", TypeId::VARCHAR},
    });
}

// partsupp, which only the tests load: the benchmark's 8 queries never read it.
[[nodiscard]] inline Schema PartsuppSchema() {
    return MoneyAsNumeric({
        {"ps_partkey", TypeId::BIGINT},
        {"ps_suppkey", TypeId::BIGINT},
        {"ps_availqty", TypeId::INTEGER},
        {"ps_supplycost", TypeId::DECIMAL},
        {"ps_comment", TypeId::VARCHAR},
    });
}

// Tables

struct TableDesc {
    std::string name;
    Schema schema;
    std::string tbl_file;  // e.g. "lineitem.tbl"
};

// In load order.
[[nodiscard]] inline auto TableDescs() -> std::vector<TableDesc> {
    return {
        {"region", RegionSchema(), "region.tbl"},
        {"nation", NationSchema(), "nation.tbl"},
        {"part", PartSchema(), "part.tbl"},
        {"supplier", SupplierSchema(), "supplier.tbl"},
        {"customer", CustomerSchema(), "customer.tbl"},
        {"orders", OrdersSchema(), "orders.tbl"},
        {"lineitem", LineitemSchema(), "lineitem.tbl"},
    };
}

// The eighth table, kept out of TableDescs() so the benchmark loads exactly what it did.
// Tests that run TPC-H's subquery queries load it beside the 7.
[[nodiscard]] inline auto PartsuppDesc() -> TableDesc {
    return {"partsupp", PartsuppSchema(), "partsupp.tbl"};
}

//  Indexes (table, index_name, column)

struct IndexDesc {
    std::string table_name;
    std::string index_name;
    std::string column_name;
};

[[nodiscard]] inline auto IndexDescs() -> std::vector<IndexDesc> {
    return {
        {"orders", "idx_orders_custkey", "o_custkey"},
        {"lineitem", "idx_lineitem_orderkey", "l_orderkey"},
        {"customer", "idx_customer_custkey", "c_custkey"},
        {"supplier", "idx_supplier_nationkey", "s_nationkey"},
        {"nation", "idx_nation_nationkey", "n_nationkey"},
        {"lineitem", "idx_lineitem_shipdate", "l_shipdate"},
        {"orders", "idx_orders_orderdate", "o_orderdate"},
        {"part", "idx_part_partkey", "p_partkey"},
    };
}

//  Queries 

struct Query {
    std::string name;
    std::string tag;   // short identifier: "Q1", "Q3", etc.
    std::string sql;
    std::string canonical_header;
};

// Canonical headers match bench/tpch/run_sqlite_benchmarks.py QUERY_HEADERS
// (hardcoded rather than using planner-derived schema names for stable cross-engine comparison)
[[nodiscard]] inline auto Queries() -> std::vector<Query> {
    return {
        {"Q1 (Pricing Summary)", "Q1",
         "SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice), "
         "SUM(l_discount), COUNT(*) "
         "FROM lineitem "
         "WHERE l_shipdate <= '1998-09-02' "
         "GROUP BY l_returnflag, l_linestatus "
         "ORDER BY l_returnflag, l_linestatus",
         "l_returnflag,l_linestatus,sum_quantity,sum_extendedprice,sum_discount,count_star"},

        {"Q6 (Revenue Forecast)", "Q6",
         "SELECT SUM(l_extendedprice * l_discount) "
         "FROM lineitem "
         "WHERE l_shipdate >= '1994-01-01' AND l_shipdate < '1995-01-01' "
         "AND l_discount >= 0.05 AND l_discount <= 0.07 AND l_quantity < 24",
         "sum_disc_price"},

        {"Q3 (Shipping Priority)", "Q3",
         "SELECT l_orderkey, SUM(l_extendedprice * (1 - l_discount)), o_orderdate, o_shippriority "
         "FROM customer c "
         "JOIN orders o ON c.c_custkey = o.o_custkey "
         "JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
         "WHERE c.c_mktsegment = 'BUILDING' "
         "AND o.o_orderdate < '1995-03-15' "
         "AND l.l_shipdate > '1995-03-15' "
         "GROUP BY l_orderkey, o_orderdate, o_shippriority "
         "ORDER BY SUM(l_extendedprice * (1 - l_discount)) DESC "
         "LIMIT 10",
         "l_orderkey,sum_disc_price,o_orderdate,o_shippriority"},

        {"Q5 (Local Supplier Volume)", "Q5",
         "SELECT n_name, SUM(l_extendedprice * (1 - l_discount)) "
         "FROM customer c "
         "JOIN orders o ON c.c_custkey = o.o_custkey "
         "JOIN lineitem l ON l.l_orderkey = o.o_orderkey "
         "JOIN supplier s ON l.l_suppkey = s.s_suppkey "
         "JOIN nation n ON s.s_nationkey = n.n_nationkey "
         "WHERE o.o_orderdate >= '1994-01-01' AND o.o_orderdate < '1995-01-01' "
         "GROUP BY n_name "
         "ORDER BY SUM(l_extendedprice * (1 - l_discount)) DESC",
         "n_name,sum_disc_price"},

        {"Q10 (Returned Item Reporting)", "Q10",
         "SELECT c_custkey, c_name, SUM(l_extendedprice * (1 - l_discount)), "
         "c_acctbal, n_name, c_address, c_phone, c_comment "
         "FROM customer, orders, lineitem, nation "
         "WHERE c_custkey = o_custkey AND l_orderkey = o_orderkey "
         "AND o_orderdate >= '1993-10-01' AND o_orderdate < '1994-01-01' "
         "AND l_returnflag = 'R' AND c_nationkey = n_nationkey "
         "GROUP BY c_custkey, c_name, c_acctbal, c_phone, n_name, c_address, c_comment "
         "ORDER BY SUM(l_extendedprice * (1 - l_discount)) DESC "
         "LIMIT 20",
         "c_custkey,c_name,sum_disc_price,c_acctbal,n_name,c_address,c_phone,c_comment"},

        {"Q12 (Shipping Modes and Order Priority)", "Q12",
         "SELECT l_shipmode, "
         "SUM(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END), "
         "SUM(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) "
         "FROM orders, lineitem "
         "WHERE o_orderkey = l_orderkey "
         "AND l_shipmode IN ('MAIL', 'SHIP') "
         "AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate "
         "AND l_receiptdate >= '1994-01-01' AND l_receiptdate < '1995-01-01' "
         "GROUP BY l_shipmode "
         "ORDER BY l_shipmode",
         "l_shipmode,high_line_count,low_line_count"},

        {"Q14 (Promotion Effect)", "Q14",
         "SELECT 100.00 * SUM(CASE WHEN p_type LIKE 'PROMO%' "
         "THEN l_extendedprice * (1 - l_discount) ELSE 0 END) "
         "/ SUM(l_extendedprice * (1 - l_discount)) "
         "FROM lineitem, part "
         "WHERE l_partkey = p_partkey "
         "AND l_shipdate >= '1995-09-01' AND l_shipdate < '1995-10-01'",
         "promo_revenue"},

        {"Q19 (Discounted Revenue)", "Q19",
         "SELECT SUM(l_extendedprice * (1 - l_discount)) "
         "FROM lineitem, part "
         "WHERE p_partkey = l_partkey "
         "AND ((p_brand = 'Brand#12' "
         "AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG') "
         "AND l_quantity >= 1 AND l_quantity <= 11 "
         "AND p_size BETWEEN 1 AND 5 "
         "AND l_shipmode IN ('AIR', 'AIR REG') "
         "AND l_shipinstruct = 'DELIVER IN PERSON') "
         "OR (p_brand = 'Brand#23' "
         "AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK') "
         "AND l_quantity >= 10 AND l_quantity <= 20 "
         "AND p_size BETWEEN 1 AND 10 "
         "AND l_shipmode IN ('AIR', 'AIR REG') "
         "AND l_shipinstruct = 'DELIVER IN PERSON') "
         "OR (p_brand = 'Brand#34' "
         "AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG') "
         "AND l_quantity >= 20 AND l_quantity <= 30 "
         "AND p_size BETWEEN 1 AND 15 "
         "AND l_shipmode IN ('AIR', 'AIR REG') "
         "AND l_shipinstruct = 'DELIVER IN PERSON'))",
         "revenue"},
    };
}

// The query with this tag ("Q5"), or nothing if there isn't one.
[[nodiscard]] inline auto FindQuery(const std::string& tag) -> std::optional<Query> {
    auto queries = Queries();
    auto it = std::find_if(queries.begin(), queries.end(), [&](const Query& q) { return q.tag == tag; });
    if (it == queries.end()) return std::nullopt;
    return std::move(*it);
}

// TPC-H's nine queries with subqueries, in DuckDB's text with TPC-H's qualification
// parameters and dates written DATE 'x'. Tests only: they read partsupp, and the
// benchmark's Queries() and FindQuery() don't list them. test/sql/tpch_subqueries.test
// holds the same texts.
[[nodiscard]] inline auto SubqueryQueries() -> std::vector<Query> {
    return {
        {"Q2 (Minimum Cost Supplier)", "Q2",
         R"(SELECT
    s_acctbal,
    s_name,
    n_name,
    p_partkey,
    p_mfgr,
    s_address,
    s_phone,
    s_comment
FROM
    part,
    supplier,
    partsupp,
    nation,
    region
WHERE
    p_partkey = ps_partkey
    AND s_suppkey = ps_suppkey
    AND p_size = 15
    AND p_type LIKE '%BRASS'
    AND s_nationkey = n_nationkey
    AND n_regionkey = r_regionkey
    AND r_name = 'EUROPE'
    AND ps_supplycost = (
        SELECT
            min(ps_supplycost)
        FROM
            partsupp,
            supplier,
            nation,
            region
        WHERE
            p_partkey = ps_partkey
            AND s_suppkey = ps_suppkey
            AND s_nationkey = n_nationkey
            AND n_regionkey = r_regionkey
            AND r_name = 'EUROPE')
ORDER BY
    s_acctbal DESC,
    n_name,
    s_name,
    p_partkey
LIMIT 100;)",
         "s_acctbal,s_name,n_name,p_partkey,p_mfgr,s_address,s_phone,s_comment"},

        {"Q4 (Order Priority Checking)", "Q4",
         R"(SELECT
    o_orderpriority,
    count(*) AS order_count
FROM
    orders
WHERE
    o_orderdate >= DATE '1993-07-01'
    AND o_orderdate < DATE '1993-10-01'
    AND EXISTS (
        SELECT
            *
        FROM
            lineitem
        WHERE
            l_orderkey = o_orderkey
            AND l_commitdate < l_receiptdate)
GROUP BY
    o_orderpriority
ORDER BY
    o_orderpriority;)",
         "o_orderpriority,order_count"},

        {"Q11 (Important Stock Identification)", "Q11",
         R"(SELECT
    ps_partkey,
    sum(ps_supplycost * ps_availqty) AS value
FROM
    partsupp,
    supplier,
    nation
WHERE
    ps_suppkey = s_suppkey
    AND s_nationkey = n_nationkey
    AND n_name = 'GERMANY'
GROUP BY
    ps_partkey
HAVING
    sum(ps_supplycost * ps_availqty) > (
        SELECT
            sum(ps_supplycost * ps_availqty) * 0.0001000000
        FROM
            partsupp,
            supplier,
            nation
        WHERE
            ps_suppkey = s_suppkey
            AND s_nationkey = n_nationkey
            AND n_name = 'GERMANY')
ORDER BY
    value DESC;)",
         "ps_partkey,value"},

        {"Q15 (Top Supplier)", "Q15",
         R"(WITH revenue AS (
    SELECT
        l_suppkey AS supplier_no,
        sum(l_extendedprice * (1 - l_discount)) AS total_revenue
    FROM
        lineitem
    WHERE
        l_shipdate >= DATE '1996-01-01'
      AND l_shipdate < DATE '1996-04-01'
    GROUP BY
        supplier_no
)
SELECT
    s_suppkey,
    s_name,
    s_address,
    s_phone,
    total_revenue
FROM
    supplier,
    revenue
WHERE
    s_suppkey = supplier_no
    AND total_revenue = (
        SELECT
            max(total_revenue)
        FROM revenue)
ORDER BY
    s_suppkey;)",
         "s_suppkey,s_name,s_address,s_phone,total_revenue"},

        {"Q16 (Parts/Supplier Relationship)", "Q16",
         R"(SELECT
    p_brand,
    p_type,
    p_size,
    count(DISTINCT ps_suppkey) AS supplier_cnt
FROM
    partsupp,
    part
WHERE
    p_partkey = ps_partkey
    AND p_brand <> 'Brand#45'
    AND p_type NOT LIKE 'MEDIUM POLISHED%'
    AND p_size IN (49, 14, 23, 45, 19, 3, 36, 9)
    AND ps_suppkey NOT IN (
        SELECT
            s_suppkey
        FROM
            supplier
        WHERE
            s_comment LIKE '%Customer%Complaints%')
GROUP BY
    p_brand,
    p_type,
    p_size
ORDER BY
    supplier_cnt DESC,
    p_brand,
    p_type,
    p_size;)",
         "p_brand,p_type,p_size,supplier_cnt"},

        {"Q17 (Small-Quantity-Order Revenue)", "Q17",
         R"(SELECT
    sum(l_extendedprice) / 7.0 AS avg_yearly
FROM
    lineitem,
    part
WHERE
    p_partkey = l_partkey
    AND p_brand = 'Brand#23'
    AND p_container = 'MED BOX'
    AND l_quantity < (
        SELECT
            0.2 * avg(l_quantity)
        FROM
            lineitem
        WHERE
            l_partkey = p_partkey);)",
         "avg_yearly"},

        {"Q18 (Large Volume Customer)", "Q18",
         R"(SELECT
    c_name,
    c_custkey,
    o_orderkey,
    o_orderdate,
    o_totalprice,
    sum(l_quantity)
FROM
    customer,
    orders,
    lineitem
WHERE
    o_orderkey IN (
        SELECT
            l_orderkey
        FROM
            lineitem
        GROUP BY
            l_orderkey
        HAVING
            sum(l_quantity) > 300)
    AND c_custkey = o_custkey
    AND o_orderkey = l_orderkey
GROUP BY
    c_name,
    c_custkey,
    o_orderkey,
    o_orderdate,
    o_totalprice
ORDER BY
    o_totalprice DESC,
    o_orderdate
LIMIT 100;)",
         "c_name,c_custkey,o_orderkey,o_orderdate,o_totalprice,sum_quantity"},

        {"Q20 (Potential Part Promotion)", "Q20",
         R"(SELECT
    s_name,
    s_address
FROM
    supplier,
    nation
WHERE
    s_suppkey IN (
        SELECT
            ps_suppkey
        FROM
            partsupp
        WHERE
            ps_partkey IN (
                SELECT
                    p_partkey
                FROM
                    part
                WHERE
                    p_name LIKE 'forest%')
                AND ps_availqty > (
                    SELECT
                        0.5 * sum(l_quantity)
                    FROM
                        lineitem
                    WHERE
                        l_partkey = ps_partkey
                        AND l_suppkey = ps_suppkey
                        AND l_shipdate >= DATE '1994-01-01'
                        AND l_shipdate < DATE '1995-01-01'))
            AND s_nationkey = n_nationkey
            AND n_name = 'CANADA'
        ORDER BY
            s_name;)",
         "s_name,s_address"},

        {"Q21 (Suppliers Who Kept Orders Waiting)", "Q21",
         R"(SELECT
    s_name,
    count(*) AS numwait
FROM
    supplier,
    lineitem l1,
    orders,
    nation
WHERE
    s_suppkey = l1.l_suppkey
    AND o_orderkey = l1.l_orderkey
    AND o_orderstatus = 'F'
    AND l1.l_receiptdate > l1.l_commitdate
    AND EXISTS (
        SELECT
            *
        FROM
            lineitem l2
        WHERE
            l2.l_orderkey = l1.l_orderkey
            AND l2.l_suppkey <> l1.l_suppkey)
    AND NOT EXISTS (
        SELECT
            *
        FROM
            lineitem l3
        WHERE
            l3.l_orderkey = l1.l_orderkey
            AND l3.l_suppkey <> l1.l_suppkey
            AND l3.l_receiptdate > l3.l_commitdate)
    AND s_nationkey = n_nationkey
    AND n_name = 'SAUDI ARABIA'
GROUP BY
    s_name
ORDER BY
    numwait DESC,
    s_name
LIMIT 100;)",
         "s_name,numwait"},
    };
}

//  Loading and comparing

// How one table's load went. Pages: the table's chunk pages.
struct TableLoad {
    std::string name;
    uint64_t rows{0};
    double ms{0.0};
    uint64_t pages{0};
};

// Loads all 7 tables from data_dir (which must end with '/'), printing one line per table.
// The default options load columnar tables.
inline std::vector<TableLoad> LoadTables(Database& db, const std::string& data_dir, const LoadOptions& options = {}) {
    std::vector<TableLoad> loads;
    for (const auto& td : TableDescs()) {
        std::string path = data_dir + td.tbl_file;
        std::cout << "Loading " << td.name << " from " << path << " ... " << std::flush;

        auto start = std::chrono::steady_clock::now();
        try {
            db.LoadTable(td.name, td.schema, path, options);
        } catch (const std::exception& e) {
            throw DatabaseException("Error loading " + td.name + ": " + e.what());
        }
        auto elapsed = std::chrono::steady_clock::now() - start;
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();

        auto* info = db.GetCatalog()->GetTable(td.name);
        std::cout << info->stats.row_count << " rows (" << ms << " ms), " << info->stats.page_count << " pages\n";

        const double exact_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        loads.push_back({td.name, info->stats.row_count, exact_ms, info->stats.page_count});
    }
    return loads;
}

// True when both results have the same rows in the same order
[[nodiscard]] inline auto SameResult(const QueryResult& a, const QueryResult& b, double rel_tol = 1e-6) -> bool {
    if (a.tuples.size() != b.tuples.size()) return false;
    const uint32_t cols = a.schema.GetColumnCount();
    if (cols != b.schema.GetColumnCount()) return false;

    for (size_t r = 0; r < a.tuples.size(); ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const Value x = a.tuples[r].GetValue(a.schema, c);
            const Value y = b.tuples[r].GetValue(b.schema, c);

            const bool same = (x.type_ == TypeId::DECIMAL && y.type_ == TypeId::DECIMAL)
                ? std::abs(x.decimal_ - y.decimal_) <= rel_tol * std::max({1.0, std::abs(x.decimal_), std::abs(y.decimal_)})
                : x.ToString() == y.ToString();
            if (!same) return false;
        }
    }
    return true;
}

}  // namespace shilmandb::tpch
