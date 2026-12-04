from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Union

NULL_TEXT = "\\N"

Cell = Union[int, float, str, None]


@dataclass(frozen=True)
class Column:
    name: str
    type: str  # INTEGER, BIGINT, NUMERIC(p,s), DOUBLE, VARCHAR(n) or DATE
    nullable: bool = True


@dataclass(frozen=True)
class Table:
    name: str
    role: str  # every_type, join_keys, nullable_no_nulls, not_null or empty
    columns: List[Column]
    rows: List[tuple]
    keys: List[str] = field(default_factory=list)  # columns the generator joins on


@dataclass(frozen=True)
class Case:
    id: str
    sql: str
    error: bool = False  # Postgres refuses it, and ShilmanDB must too


def _cols(spec: Sequence[tuple]) -> List[Column]:
    return [Column(*c) for c in spec]


# A NULL in every type; n_z holds only NULLs; n_id is NOT NULL.
NT = Table("nt", "every_type", _cols([
    ("n_id", "INTEGER", False), ("n_k", "INTEGER"), ("n_i", "INTEGER"), ("n_b", "BIGINT"),
    ("n_m", "NUMERIC(10,2)"), ("n_f", "DOUBLE"), ("n_s", "VARCHAR(12)"), ("n_c", "VARCHAR(4)"),
    ("n_d", "DATE"), ("n_z", "INTEGER"),
]), [
    (1, 1, 10, 3000000000, "1.50", 1.5, "apple", "x", "2024-01-15", None),
    (2, 1, None, None, None, None, None, "x", None, None),
    (3, 2, 30, -7, "3.25", -2.25, "cherry", "y", "2024-03-01", None),
    (4, None, 40, 4000000000, "4.00", 0.5, "date", None, "2024-03-01", None),
    (5, None, None, None, None, None, "elder", "z", None, None),
    (6, 3, 60, -2500000000, "6.75", None, None, "y", "2023-12-31", None),
    (7, 2, -40, 0, "-1.25", 1024.5, "", "x", "2024-02-29", None),
    (8, 4, 0, None, "0.00", 0.0, "Apple", None, "2024-06-30", None),
    (9, 1, 10, 12, None, 1.5, "apple", "z", None, None),
    (10, 3, None, 3000000000, "2.50", -0.125, "banana", "y", "2024-01-15", None),
    (11, None, 90, 5, "9999.99", 3.75, "fig", "x", "2025-01-01", None),
    (12, 2, 30, None, "3.25", None, None, None, "2024-03-01", None),
    (13, 4, None, -1, "-0.50", 2.0, "grape", "z", "2024-12-25", None),
    (14, 1, 25, 2147483648, "1.50", -2.25, "a", "x", "2024-01-01", None),
    (15, None, None, None, None, None, None, None, None, None),
    (16, 3, 60, 7, "12.00", 100.25, "kiwi", "y", "2024-07-04", None),
    (17, 2, None, -7, None, -2.25, "lime", None, "2024-03-01", None),
    (18, 5, 15, 100, "0.01", 0.75, "mango", "z", "2024-05-05", None),
    (19, 4, -5, None, "-3.25", None, "a_b", "x", None, None),
    (20, None, 20, 20, "5.00", 8.5, "nut%", "y", "2024-08-08", None),
], keys=["n_k", "n_c", "n_d", "n_b"])

# Join keys with NULLs, some matching nt's and some matching nothing.
JT = Table("jt", "join_keys", _cols([
    ("j_id", "INTEGER", False), ("j_k", "INTEGER"), ("j_c", "VARCHAR(4)"), ("j_d", "DATE"),
    ("j_b", "BIGINT"), ("j_w", "INTEGER"), ("j_t", "VARCHAR(10)"), ("j_m", "NUMERIC(8,3)"),
]), [
    (1, 1, "x", "2024-01-15", 3000000000, 100, "one", "1.250"),
    (2, 1, "y", None, None, 101, None, None),
    (3, 2, "x", "2024-03-01", -7, 200, "two", "-0.500"),
    (4, None, "x", "2024-03-01", 3000000000, 900, "nine", "9.999"),
    (5, 4, None, None, None, 400, "four", "4.000"),
    (6, None, None, None, None, None, None, None),
    (7, 6, "w", "2024-06-30", 12, 600, "six", "0.000"),
    (8, 3, "z", "2024-07-04", None, None, "three", "3.125"),
    (9, 2, None, "2025-01-01", -7, 250, "", None),
    (10, 1, "x", None, 7, None, "uno", "1.000"),
    (11, 4, "y", "2023-12-31", None, 450, None, "-4.500"),
    (12, None, "z", "2024-01-15", 4000000000, 950, "nada", None),
    (13, 3, "y", None, 0, 300, "tres", "0.300"),
    (14, 6, None, "2099-12-31", None, 650, "seis", "6.600"),
], keys=["j_k", "j_c", "j_d", "j_b"])

# Nullable columns that hold no NULL.
FT = Table("ft", "nullable_no_nulls", _cols([
    ("f_id", "INTEGER"), ("f_k", "INTEGER"), ("f_v", "BIGINT"), ("f_m", "NUMERIC(6,1)"),
    ("f_f", "DOUBLE"), ("f_s", "VARCHAR(6)"), ("f_d", "DATE"),
]), [
    (1, 1, 10, "0.5", 0.25, "aa", "2024-01-15"),
    (2, 1, 20, "1.5", 0.5, "bb", "2024-02-01"),
    (3, 2, -30, "2.5", -1.0, "aa", "2024-03-01"),
    (4, 2, 40, "-3.5", 2.75, "cc", "2024-03-01"),
    (5, 3, 5000000000, "10.0", 0.0, "dd", "2024-04-10"),
    (6, 3, 0, "0.0", 16.5, "bb", "2024-05-20"),
    (7, 4, 70, "7.5", -8.25, "ee", "2024-06-30"),
    (8, 5, 80, "99.9", 1.125, "aa", "2024-07-01"),
    (9, 6, -90, "-0.1", 3.5, "ff", "2024-08-15"),
    (10, 1, 100, "1.0", 1.5, "gg", "2024-09-09"),
    (11, 2, 110, "2.0", -0.5, "bb", "2024-10-31"),
    (12, 7, 120, "3.0", 4.0, "hh", "2024-12-01"),
], keys=["f_k"])

# NOT NULL columns, as all of TPC-H's are.
RT = Table("rt", "not_null", _cols([
    ("r_id", "INTEGER", False), ("r_k", "INTEGER", False), ("r_v", "INTEGER", False),
    ("r_b", "BIGINT", False), ("r_m", "NUMERIC(12,3)", False), ("r_f", "DOUBLE", False),
    ("r_s", "VARCHAR(10)", False), ("r_d", "DATE", False),
]), [
    (1, 1, 5, 1000, "1.000", 0.5, "red", "2024-01-01"),
    (2, 2, 15, -2000, "2.500", 1.25, "green", "2024-02-14"),
    (3, 2, 25, 3000000000, "-3.125", -0.75, "blue", "2024-03-01"),
    (4, 3, 35, 4, "0.001", 2.0, "red", "2024-04-01"),
    (5, 4, 45, 5, "4.250", -4.5, "", "2024-05-01"),
    (6, 5, 55, -6, "5.500", 6.25, "violet", "2024-06-01"),
    (7, 1, 65, 7000000000, "6.000", 0.125, "green", "2024-07-01"),
    (8, 3, 75, 8, "-7.750", 8.0, "indigo", "2024-08-01"),
    (9, 4, 85, 9, "8.875", -9.5, "red", "2024-09-01"),
    (10, 6, 95, 10, "10.000", 10.0, "orange", "2024-10-01"),
], keys=["r_k"])

# No rows at all; e_id is NOT NULL, the rest nullable.
ET = Table("et", "empty", _cols([
    ("e_id", "INTEGER", False), ("e_k", "INTEGER"), ("e_v", "INTEGER"), ("e_b", "BIGINT"),
    ("e_m", "NUMERIC(10,2)"), ("e_f", "DOUBLE"), ("e_s", "VARCHAR(8)"), ("e_d", "DATE"),
]), [], keys=["e_k"])

TABLES: List[Table] = [NT, JT, FT, RT, ET]


# One value as a .tbl field: NULL as \N, doubles in their shortest exact form.
def tbl_field(value: Cell) -> str:
    if value is None:
        return NULL_TEXT
    if isinstance(value, float):
        return repr(value)
    return str(value)


# A table's .tbl text: "|" between fields and after the last, one line per row.
def tbl_text(table: Table) -> str:
    return "".join("|".join(tbl_field(v) for v in row) + "|\n" for row in table.rows)


# schemas.txt's lines: table|column|TYPE|nullable, in table and column order.
def schema_lines() -> List[str]:
    return [f"{t.name}|{c.name}|{c.type}|{int(c.nullable)}" for t in TABLES for c in t.columns]


_SQL: List[str] = [
    # A first pass over every rule on these tables (outer-join and HAVING-aggregate cases wait).
    "SELECT 1 = NULL AS o1, NULL = NULL AS o2, 1 <> NULL AS o3, 1 + NULL AS o4, NULL * 0 AS o5 FROM rt WHERE r_id = 1",
    "SELECT (1 = NULL AND 1 = 0) AS o1, (1 = NULL AND 1 = 1) AS o2, (1 = NULL OR 1 = 1) AS o3, "
    "(1 = NULL OR 1 = 0) AS o4, NOT (1 = NULL) AS o5 FROM rt WHERE r_id = 1",
    "SELECT n_id FROM nt WHERE n_i > 20 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_i > 20) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i <> 10 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i IS NOT NULL AND n_s IS NULL ORDER BY n_id",
    "SELECT 1 IN (2, NULL) AS o1, 2 IN (2, NULL) AS o2, 1 NOT IN (2, NULL) AS o3, NULL IN (1, 2) AS o4 FROM rt WHERE r_id = 1",
    "SELECT n_id FROM nt WHERE n_i NOT IN (10, 30) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i BETWEEN 20 AND 60 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_i BETWEEN 20 AND 60) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s LIKE '%' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_s LIKE 'a%') ORDER BY n_id",
    "SELECT n_id AS o1, CASE WHEN n_i > 20 THEN 'big' WHEN n_i <= 20 THEN 'small' END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_i > 20 THEN 'big' ELSE 'other' END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT COUNT(*) AS o1, COUNT(n_i) AS o2, SUM(n_i) AS o3, AVG(n_i) AS o4, MIN(n_i) AS o5, MAX(n_i) AS o6, "
    "MIN(n_s) AS o7, MAX(n_s) AS o8, SUM(n_m) AS o9 FROM nt",
    "SELECT COUNT(*) AS o1, COUNT(e_v) AS o2, SUM(e_v) AS o3, AVG(e_v) AS o4, MIN(e_v) AS o5, MAX(e_v) AS o6 FROM et",
    "SELECT COUNT(*) AS o1, SUM(n_i) AS o2, MIN(n_s) AS o3 FROM nt WHERE n_id > 100",
    "SELECT n_k AS o1, COUNT(*) AS o2, COUNT(n_i) AS o3, SUM(n_i) AS o4 FROM nt GROUP BY n_k ORDER BY o1, o2, o3, o4",
    "SELECT n_k AS o1, COUNT(*) AS o2 FROM nt GROUP BY n_k ORDER BY o1 DESC, o2",
    "SELECT n_id AS o1, n_i AS o2 FROM nt ORDER BY o2, o1",
    "SELECT n_id AS o1, n_i AS o2 FROM nt ORDER BY o2 DESC, o1",
    "SELECT n_id AS o1, j_w AS o2 FROM nt JOIN jt ON n_k = j_k ORDER BY o1, o2",
    "SELECT n_id AS o1, n_i + n_m AS o2, n_i * 2 AS o3, -n_i AS o4 FROM nt ORDER BY o1, o2, o3, o4",
    "SELECT n_id FROM nt WHERE (n_i + 1) IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i > 20 OR n_s = 'apple' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_i > 20 OR n_s = 'elder') ORDER BY n_id",
    "SELECT n_id AS o1, CASE WHEN n_i IS NULL THEN 0 ELSE n_i END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_s AS o1, COUNT(*) AS o2 FROM nt GROUP BY n_s ORDER BY o1, o2",
    "SELECT n_id AS o1, n_s AS o2 FROM nt ORDER BY o2 DESC, o1",
    "SELECT COUNT(*) AS o1 FROM nt JOIN jt ON n_k = j_k",
    "SELECT AVG(n_m) AS o1, SUM(n_m) AS o2, MIN(n_m) AS o3, MAX(n_m) AS o4 FROM nt WHERE n_k = 1",
    "SELECT n_k AS o1, COUNT(*) AS o2 FROM nt WHERE n_k IN (1, NULL) GROUP BY n_k ORDER BY o1, o2",
    "SELECT n_id FROM nt ORDER BY n_id LIMIT 2",
    "SELECT MIN(n_i) AS o1, MAX(n_s) AS o2 FROM nt WHERE n_i IS NULL",

    # Comparisons on every type, with NULLs on either side.
    "SELECT n_id FROM nt WHERE n_b > 2000000000 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_b <= -7 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_m >= 3.25 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_m = 0 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_f < 0.5 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_f = 1.5 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s = '' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s < 'b' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_d < '2024-03-01' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_d = DATE '2024-03-01' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_c <> 'x' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i < n_k * 10 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_m > n_f ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_b = n_i ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_z = 1 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_z = 1) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i = NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_i <> NULL) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s = NULL OR n_k = 1 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_s = NULL AND n_k = 1) ORDER BY n_id",

    # WHERE terms that name no column, on one table.
    "SELECT r_id FROM rt WHERE 1 IN (2, NULL) ORDER BY r_id",
    "SELECT r_id FROM rt WHERE NOT (1 = NULL) ORDER BY r_id",
    "SELECT n_id FROM nt WHERE n_i > 1 AND NULL = NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE 1 = 0 ORDER BY n_id",
    "SELECT COUNT(*) AS o1, SUM(r_v) AS o2 FROM rt WHERE 1 = 0",
    "SELECT r_id FROM rt WHERE 2 IN (2, NULL) ORDER BY r_id",

    # IS [NOT] NULL on every type, and NOT's precedence.
    "SELECT n_id FROM nt WHERE n_b IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_m IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_f IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_d IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_c IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s IS NOT NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_z IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_z IS NOT NULL ORDER BY n_id",
    "SELECT r_id FROM rt WHERE r_s IS NULL ORDER BY r_id",
    "SELECT f_id FROM ft WHERE f_s IS NOT NULL ORDER BY f_id",
    "SELECT n_id FROM nt WHERE NOT n_i IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT n_i = 10 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT n_s LIKE 'a%' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT n_i BETWEEN 0 AND 50 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT n_i IN (10, 30) ORDER BY n_id",
    "SELECT n_id AS o1, n_i IS NULL AS o2, n_s IS NOT NULL AS o3 FROM nt ORDER BY o1, o2, o3",
    "SELECT n_id FROM nt WHERE (n_i > 5) IS NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE (n_i + n_m) IS NOT NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i IS NULL OR n_m IS NULL ORDER BY n_id",

    # AND, OR and NOT over NULLs.
    "SELECT n_id AS o1, n_i > 5 AND n_m > 2 AS o2, n_i > 5 OR n_m > 2 AS o3, NOT (n_i > 5) AS o4 FROM nt ORDER BY o1, o2, o3, o4",
    "SELECT n_id FROM nt WHERE NOT (n_i > 5 AND n_s LIKE '%a%') ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (NOT (n_i > 5)) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE (n_i > 5 OR n_b > 0) AND (n_m < 5 OR n_f > 1) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE NOT (n_k = 1 OR n_c = 'y') ORDER BY n_id",

    # IN lists, with and without NULL.
    "SELECT n_id FROM nt WHERE n_i IN (10, 30, NULL) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i NOT IN (10, NULL) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s IN ('apple', 'fig', '') ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_c NOT IN ('x', 'y') ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_d IN ('2024-03-01', '2024-01-15', NULL) ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_m IN (1.50, 3.25) ORDER BY n_id",
    "SELECT n_id AS o1, n_k IN (1, 2) AS o2, n_k NOT IN (1, NULL) AS o3 FROM nt ORDER BY o1, o2, o3",
    "SELECT n_id FROM nt WHERE n_b IN (-7, 20, 0) ORDER BY n_id",

    # BETWEEN, with a NULL bound too.
    "SELECT n_id FROM nt WHERE n_d BETWEEN '2024-01-01' AND '2024-03-31' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_m NOT BETWEEN 0 AND 5 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i BETWEEN NULL AND 50 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_i NOT BETWEEN NULL AND 50 ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s BETWEEN 'a' AND 'c' ORDER BY n_id",

    # LIKE on plain and dictionary-coded strings.
    "SELECT n_id FROM nt WHERE n_s LIKE 'a%' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s NOT LIKE '%e%' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s LIKE '_' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_c LIKE 'x%' ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s LIKE '' ORDER BY n_id",
    "SELECT n_id AS o1, n_s LIKE '%a%' AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id FROM nt WHERE n_s LIKE NULL ORDER BY n_id",
    "SELECT n_id FROM nt WHERE n_s LIKE 'a_b' ORDER BY n_id",

    # CASE: no ELSE, NULL branches, NULL conditions, every result type.
    "SELECT n_id AS o1, CASE WHEN n_i > 50 THEN NULL ELSE n_i END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_k = 1 THEN n_s ELSE 'other' END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_m > 2 THEN n_m WHEN n_f > 1 THEN n_f END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN NULL = NULL THEN 1 ELSE 0 END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_i > 0 THEN 1 ELSE NULL END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_d < '2024-03-01' THEN n_d END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_c = 'x' THEN 1 WHEN n_c = 'y' THEN 2 END AS o2 FROM nt ORDER BY o1, o2",
    "SELECT n_id AS o1, CASE WHEN n_i IS NULL THEN n_b ELSE n_i END AS o2 FROM nt ORDER BY o1, o2",

    # Arithmetic, with NULL operands and NULL literals.
    "SELECT n_id AS o1, n_i + NULL AS o2, NULL - n_m AS o3, n_f * NULL AS o4 FROM nt ORDER BY o1, o2, o3, o4",
    "SELECT n_id AS o1, n_b + n_i AS o2, n_b * 2 AS o3, n_m * n_m AS o4, n_f + n_m AS o5 FROM nt ORDER BY o1, o2, o3, o4, o5",
    "SELECT n_id AS o1, n_z + 1 AS o2, -n_z AS o3 FROM nt ORDER BY o1, o2, o3",
    "SELECT n_id FROM nt WHERE n_i + n_k > 20 ORDER BY n_id",
    "SELECT n_id AS o1, (n_i - 1) * (n_k + 2) AS o2, -(n_f) AS o3 FROM nt ORDER BY o1, o2, o3",

    # Aggregates: every type, all-NULL input, empty input, NOT NULL columns, groups.
    "SELECT COUNT(n_b) AS o1, SUM(n_b) AS o2, AVG(n_b) AS o3, MIN(n_b) AS o4, MAX(n_b) AS o5 FROM nt",
    "SELECT COUNT(n_m) AS o1, SUM(n_m) AS o2, AVG(n_m) AS o3, MIN(n_m) AS o4, MAX(n_m) AS o5 FROM nt",
    "SELECT COUNT(n_f) AS o1, SUM(n_f) AS o2, AVG(n_f) AS o3, MIN(n_f) AS o4, MAX(n_f) AS o5 FROM nt",
    "SELECT COUNT(n_d) AS o1, MIN(n_d) AS o2, MAX(n_d) AS o3, COUNT(n_c) AS o4, MIN(n_c) AS o5, MAX(n_c) AS o6 FROM nt",
    "SELECT COUNT(n_z) AS o1, SUM(n_z) AS o2, AVG(n_z) AS o3, MIN(n_z) AS o4, MAX(n_z) AS o5 FROM nt",
    "SELECT COUNT(*) AS o1, COUNT(e_k) AS o2, SUM(e_m) AS o3, AVG(e_f) AS o4, MIN(e_s) AS o5, MAX(e_d) AS o6, "
    "SUM(e_b) AS o7, MIN(e_id) AS o8 FROM et",
    "SELECT SUM(r_v) AS o1, AVG(r_m) AS o2, MIN(r_s) AS o3, MAX(r_d) AS o4, COUNT(r_f) AS o5 FROM rt WHERE r_id > 100",
    "SELECT COUNT(f_s) AS o1, SUM(f_v) AS o2, AVG(f_m) AS o3, MIN(f_d) AS o4, MAX(f_f) AS o5 FROM ft",
    "SELECT n_c AS o1, COUNT(*) AS o2, COUNT(n_i) AS o3, SUM(n_m) AS o4, MIN(n_s) AS o5, MAX(n_d) AS o6 FROM nt "
    "GROUP BY n_c ORDER BY o1, o2, o3, o4, o5, o6",
    "SELECT n_d AS o1, COUNT(*) AS o2, SUM(n_i) AS o3 FROM nt GROUP BY n_d ORDER BY o1, o2, o3",
    "SELECT n_k AS o1, n_c AS o2, COUNT(*) AS o3, AVG(n_f) AS o4 FROM nt GROUP BY n_k, n_c ORDER BY o1, o2, o3, o4",
    "SELECT n_k AS o1, SUM(n_z) AS o2, COUNT(n_z) AS o3, MAX(n_z) AS o4 FROM nt GROUP BY n_k ORDER BY o1, o2, o3, o4",
    "SELECT e_k AS o1, COUNT(*) AS o2 FROM et GROUP BY e_k ORDER BY o1, o2",
    "SELECT n_k AS o1, SUM(n_i + n_k) AS o2, MIN(n_i - 100) AS o3, AVG(n_f + 1) AS o4 FROM nt GROUP BY n_k ORDER BY o1, o2, o3, o4",
    "SELECT SUM(n_i) + 1 AS o1, COUNT(n_i) * 2 AS o2, MAX(n_i) - MIN(n_i) AS o3, SUM(n_z) + 1 AS o4 FROM nt",
    "SELECT n_k AS o1, SUM(CASE WHEN n_i > 0 THEN n_i END) AS o2, COUNT(CASE WHEN n_s LIKE 'a%' THEN 1 END) AS o3 "
    "FROM nt GROUP BY n_k ORDER BY o1, o2, o3",
    "SELECT n_b AS o1, COUNT(*) AS o2 FROM nt GROUP BY n_b ORDER BY o1, o2",
    "SELECT n_m AS o1, COUNT(*) AS o2 FROM nt GROUP BY n_m ORDER BY o1 DESC, o2",
    "SELECT n_f AS o1, COUNT(*) AS o2 FROM nt GROUP BY n_f ORDER BY o1, o2",
    "SELECT n_z AS o1, COUNT(*) AS o2, SUM(n_i) AS o3 FROM nt GROUP BY n_z ORDER BY o1, o2, o3",
    "SELECT n_k AS o1, COUNT(*) AS o2 FROM nt WHERE n_i IS NULL GROUP BY n_k ORDER BY o1, o2",
    "SELECT n_k AS o1, COUNT(*) AS o2 FROM nt GROUP BY n_k HAVING n_k IS NOT NULL ORDER BY o1, o2",

    # Inner joins on nullable keys of every kind, with residuals and aggregates.
    "SELECT n_id AS o1, j_id AS o2 FROM nt JOIN jt ON n_c = j_c ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt JOIN jt ON n_d = j_d ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt JOIN jt ON n_b = j_b ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt, jt WHERE n_k = j_k AND n_c = j_c ORDER BY o1, o2",
    "SELECT n_id AS o1, j_w AS o2 FROM nt JOIN jt ON n_k = j_k AND n_i < j_w ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2, j_t AS o3 FROM nt JOIN jt ON n_k = j_k WHERE j_t IS NULL ORDER BY o1, o2, o3",
    "SELECT n_k AS o1, COUNT(*) AS o2, COUNT(j_w) AS o3, SUM(j_m) AS o4, MAX(j_t) AS o5 FROM nt JOIN jt ON n_k = j_k "
    "GROUP BY n_k ORDER BY o1, o2, o3, o4, o5",
    "SELECT n_id AS o1, j_id AS o2, f_id AS o3 FROM nt JOIN jt ON n_k = j_k JOIN ft ON j_k = f_k "
    "WHERE n_i IS NOT NULL ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, r_id AS o2 FROM nt JOIN rt ON n_k = r_k ORDER BY o1, o2",
    "SELECT COUNT(*) AS o1, SUM(e_v) AS o2, MIN(n_s) AS o3 FROM nt JOIN et ON n_k = e_k",
    "SELECT n_id AS o1, r_id AS o2 FROM nt JOIN rt ON n_i > r_v ORDER BY o1, o2",
    "SELECT n_id AS o1, r_id AS o2 FROM nt JOIN rt ON n_k = r_k OR n_i IS NULL ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt JOIN jt ON n_k = j_k WHERE NOT (n_i > j_w) ORDER BY o1, o2",
    "SELECT n_k AS o1, j_c AS o2, COUNT(*) AS o3 FROM nt JOIN jt ON n_k = j_k GROUP BY n_k, j_c ORDER BY o1, o2, o3",

    # Sort order: NULLs last ascending and first descending, on every type.
    "SELECT n_id AS o1, n_d AS o2 FROM nt ORDER BY o2, o1",
    "SELECT n_id AS o1, n_m AS o2 FROM nt ORDER BY o2 DESC, o1",
    "SELECT n_id AS o1, n_f AS o2 FROM nt ORDER BY o2, o1",
    "SELECT n_k AS o1, n_c AS o2, n_id AS o3 FROM nt ORDER BY o1 DESC, o2, o3",
    "SELECT n_id AS o1, n_i AS o2 FROM nt ORDER BY o2, o1 LIMIT 5",
    "SELECT n_id AS o1, n_i AS o2 FROM nt ORDER BY o2 DESC, o1 LIMIT 3",
    "SELECT n_id AS o1, n_i + n_k AS o2 FROM nt ORDER BY o2 DESC, o1",
    "SELECT n_id AS o1, n_z AS o2 FROM nt ORDER BY o2, o1",

    # NULL alone, SELECT *, and unordered results holding NULLs.
    "SELECT NULL AS o1 FROM rt",
    "SELECT r_id AS o1, NULL AS o2 FROM rt WHERE r_k = 2 ORDER BY o1, o2",
    "SELECT * FROM nt WHERE n_k = 2",
    "SELECT * FROM et",
    "SELECT n_i AS o1 FROM nt WHERE n_k = 1",
    "SELECT COUNT(*) AS o1 FROM nt WHERE n_s IS NULL AND n_c IS NOT NULL",
]

# Both engines refuse these: an unknown column, and a date with month 13.
_ERRORS: List[str] = [
    "SELECT n_nope FROM nt",
    "SELECT n_id FROM nt WHERE n_d = '2024-13-01'",
]

# After the refused ones, so earlier ids stay: BETWEEN with a NULL high bound.
_MORE: List[str] = [
    "SELECT n_id AS o1, n_i AS o2 FROM nt WHERE n_i BETWEEN 0 AND NULL ORDER BY o1, o2",
    "SELECT n_id AS o1, n_i AS o2 FROM nt WHERE n_i NOT BETWEEN 0 AND NULL ORDER BY o1, o2",
    "SELECT r_id AS o1, r_v AS o2 FROM rt WHERE r_v NOT BETWEEN 10 AND NULL ORDER BY o1, o2",
]

# LEFT joins: padding, NULL keys on either side, ON terms of every kind, and nesting.
# An ON names only its table and those before it, back to the last comma.
_LEFT: List[str] = [
    # ON terms on one side or both, and WHERE terms above the join.
    "SELECT n_id AS o1, j_id AS o2, j_w AS o3 FROM nt LEFT JOIN jt ON n_k = j_k ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND j_w > 150 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND n_i > 20 ORDER BY o1, o2",
    "SELECT n_id AS o1, n_k AS o2 FROM nt LEFT JOIN jt ON n_k = j_k WHERE j_id IS NULL ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k WHERE j_w IS NULL ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k WHERE n_i > 30 OR j_w > 300 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k WHERE j_w >= 200 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k WHERE n_i > 20 ORDER BY o1, o2",
    "SELECT r_id AS o1, n_id AS o2, j_id AS o3 FROM rt, nt LEFT JOIN jt ON n_k = j_k AND n_c = j_c WHERE r_k = n_k ORDER BY o1, o2, o3",
    "SELECT r_id AS o1, n_id AS o2, j_t AS o3 FROM rt, nt LEFT JOIN jt ON n_d = j_d WHERE r_id = 4 ORDER BY o1, o2, o3",

    # NULL keys, empty sides, residuals that are FALSE or NULL, and a LIMIT.
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_c = j_c ORDER BY o1, o2",
    "SELECT j_id AS o1, n_id AS o2 FROM jt LEFT JOIN nt ON j_k = n_k ORDER BY o1, o2",
    "SELECT n_id AS o1, e_id AS o2, e_v AS o3 FROM nt LEFT JOIN et ON n_k = e_k ORDER BY o1, o2, o3",
    "SELECT COUNT(*) AS o1, COUNT(e_id) AS o2, SUM(e_v) AS o3, MAX(e_s) AS o4 FROM nt LEFT JOIN et ON n_k = e_k",
    "SELECT e_id AS o1, n_id AS o2 FROM et LEFT JOIN nt ON e_k = n_k ORDER BY o1, o2",
    "SELECT COUNT(*) AS o1, COUNT(j_id) AS o2, SUM(j_w) AS o3 FROM nt LEFT JOIN jt ON n_k = j_k WHERE n_id > 100",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND n_i < j_w - 150 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND 1 = 0 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND NULL = 1 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND j_t = NULL ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k ORDER BY o1 DESC, o2 LIMIT 7",

    # Inner joins before and after, and two LEFT joins.
    "SELECT n_id AS o1, r_id AS o2, j_id AS o3 FROM nt JOIN rt ON n_k = r_k LEFT JOIN jt ON r_k = j_k ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, j_id AS o2, f_id AS o3 FROM nt LEFT JOIN jt ON n_k = j_k JOIN ft ON n_k = f_k ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, j_id AS o2, f_id AS o3 FROM nt LEFT JOIN jt ON n_k = j_k JOIN ft ON j_k = f_k ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, j_id AS o2, f_id AS o3 FROM nt LEFT JOIN jt ON n_k = j_k LEFT JOIN ft ON j_k = f_k ORDER BY o1, o2, o3",
    "SELECT n_k AS o1, COUNT(*) AS o2, COUNT(j_id) AS o3, COUNT(r_id) AS o4 FROM nt LEFT JOIN jt ON n_k = j_k "
    "LEFT JOIN rt ON j_k = r_k AND r_v > 50 GROUP BY n_k ORDER BY o1, o2, o3, o4",

    # Aggregates, groups and sorts over padded columns.
    "SELECT n_id AS o1, COUNT(*) AS o2, COUNT(j_id) AS o3, COUNT(j_t) AS o4 FROM nt LEFT JOIN jt ON n_k = j_k "
    "GROUP BY n_id ORDER BY o1, o2, o3, o4",
    "SELECT n_k AS o1, SUM(j_w) AS o2, MIN(j_t) AS o3, MAX(j_d) AS o4, AVG(j_m) AS o5 FROM nt LEFT JOIN jt ON n_k = j_k "
    "GROUP BY n_k ORDER BY o1, o2, o3, o4, o5",
    "SELECT COUNT(*) AS o1, COUNT(r_id) AS o2, SUM(r_v) AS o3, MIN(r_s) AS o4, MAX(r_d) AS o5, AVG(r_f) AS o6 "
    "FROM nt LEFT JOIN rt ON n_k = r_k",
    "SELECT j_c AS o1, COUNT(*) AS o2, SUM(n_i) AS o3 FROM nt LEFT JOIN jt ON n_k = j_k GROUP BY j_c ORDER BY o1, o2, o3",
    "SELECT r_s AS o1, COUNT(*) AS o2 FROM nt LEFT JOIN rt ON n_k = r_k GROUP BY r_s ORDER BY o1, o2",
    "SELECT n_k AS o1, j_k AS o2, COUNT(*) AS o3 FROM nt LEFT JOIN jt ON n_k = j_k GROUP BY n_k, j_k HAVING j_k IS NULL "
    "ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, j_w AS o2 FROM nt LEFT JOIN jt ON n_k = j_k ORDER BY o2, o1",
    "SELECT n_id AS o1, j_t AS o2 FROM nt LEFT JOIN jt ON n_k = j_k ORDER BY o2 DESC, o1",

    # Nested loops: no column equality, an ON reading only the right table, a column-free ON.
    "SELECT n_id AS o1, r_id AS o2 FROM nt LEFT JOIN rt ON n_i > r_v ORDER BY o1, o2",
    "SELECT n_id AS o1, r_id AS o2 FROM nt LEFT JOIN rt ON n_i < r_v AND n_k <> r_k ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON j_w BETWEEN 100 AND 150 ORDER BY o1, o2",
    "SELECT n_id AS o1, e_id AS o2 FROM nt LEFT JOIN et ON e_v > 0 ORDER BY o1, o2",
    "SELECT n_id AS o1, r_id AS o2 FROM nt LEFT JOIN rt ON 1 = 0 ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_k = j_k OR n_i IS NULL ORDER BY o1, o2",

    # LEFT OUTER spelled out, keys of other types, a NOT NULL left side, padded values.
    "SELECT f_id AS o1, j_id AS o2 FROM ft LEFT OUTER JOIN jt ON f_k = j_k AND f_s IS NOT NULL ORDER BY o1, o2",
    "SELECT n_id AS o1, j_id AS o2, j_b AS o3 FROM nt LEFT JOIN jt ON n_b = j_b ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, j_id AS o2 FROM nt LEFT JOIN jt ON n_d = j_d ORDER BY o1, o2",
    "SELECT r_id AS o1, n_id AS o2, n_s AS o3 FROM rt LEFT JOIN nt ON r_k = n_k AND n_s LIKE 'a%' ORDER BY o1, o2, o3",
    "SELECT n_id AS o1, r_v + 1 AS o2, r_v IS NULL AS o3, j_w > 100 AS o4 FROM nt LEFT JOIN rt ON n_k = r_k "
    "LEFT JOIN jt ON r_k = j_k ORDER BY o1, o2, o3, o4",
    "SELECT * FROM jt LEFT JOIN et ON j_k = e_k WHERE j_id < 4",
    "SELECT n_i AS o1, j_w AS o2 FROM nt LEFT JOIN jt ON n_k = j_k AND n_i < j_w",
]

# The first set of cases, h001 to h174.
FIRST_CASES: List[Case] = (
    [Case(f"h{i:03d}", sql) for i, sql in enumerate(_SQL, start=1)]
    + [Case(f"h{len(_SQL) + i:03d}", sql, error=True) for i, sql in enumerate(_ERRORS, start=1)]
    + [Case(f"h{len(_SQL) + len(_ERRORS) + i:03d}", sql) for i, sql in enumerate(_MORE, start=1)]
)

# The LEFT cases, numbered on from the first set.
LEFT_CASES: List[Case] = [Case(f"h{len(FIRST_CASES) + i:03d}", sql) for i, sql in enumerate(_LEFT, start=1)]

CASES: List[Case] = FIRST_CASES + LEFT_CASES
