"""Tests for bench/null_check/cases.py: the oracle's tables and hand-written cases."""
from __future__ import annotations

import datetime
import importlib.util
import re
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent


# Load a module by path under an nc_ name, clear of other bench tests.
def _load(module_name: str, file_name: str):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, KIT / file_name)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


cases = _load("nc_cases", "cases.py")

TYPE_FAMILIES = ("INTEGER", "BIGINT", "NUMERIC", "DOUBLE", "VARCHAR", "DATE")


def _family(type_name: str) -> str:
    return type_name.split("(")[0]


def _table(role: str):
    found = [t for t in cases.TABLES if t.role == role]
    assert len(found) == 1, f"want one table with role {role}, found {len(found)}"
    return found[0]


def _column_values(table, index: int):
    return [row[index] for row in table.rows]


def test_tables_hold_nulls_in_every_type():
    assert len(cases.TABLES) == 5
    every = _table("every_type")
    nulls_by_family = {f: False for f in TYPE_FAMILIES}
    for i, col in enumerate(every.columns):
        if any(v is None for v in _column_values(every, i)):
            assert col.nullable, f"{col.name} holds a NULL but isn't nullable"
            nulls_by_family[_family(col.type)] = True
    assert all(nulls_by_family.values()), nulls_by_family

    keys = _table("join_keys")
    assert keys.keys, "the join-key table names its key columns"
    for key in keys.keys:
        i = [c.name for c in keys.columns].index(key)
        assert any(v is None for v in _column_values(keys, i)), f"{key} has no NULL"

    plain = _table("nullable_no_nulls")
    assert plain.rows and all(c.nullable for c in plain.columns)
    assert all(v is not None for row in plain.rows for v in row)

    strict = _table("not_null")
    assert strict.rows and not any(c.nullable for c in strict.columns)
    assert all(v is not None for row in strict.rows for v in row)

    empty = _table("empty")
    assert empty.rows == [] and empty.columns


def test_column_names_are_unique_across_tables():
    names = [c.name for t in cases.TABLES for c in t.columns]
    assert len(names) == len(set(names))
    assert len({t.name for t in cases.TABLES}) == len(cases.TABLES)


def test_values_fit_their_types():
    for table in cases.TABLES:
        assert len(table.rows) <= 40, table.name
        for row in table.rows:
            assert len(row) == len(table.columns), table.name
            for col, v in zip(table.columns, row):
                where = f"{table.name}.{col.name} = {v!r}"
                if v is None:
                    assert col.nullable, where
                    continue
                family = _family(col.type)
                if family == "INTEGER":
                    assert type(v) is int and -2**31 <= v < 2**31, where
                elif family == "BIGINT":
                    assert type(v) is int and -2**63 <= v < 2**63, where
                elif family == "NUMERIC":
                    precision, scale = map(int, re.fullmatch(r"NUMERIC\((\d+),(\d+)\)", col.type).groups())
                    assert isinstance(v, str), where
                    d = Decimal(v)
                    assert -d.as_tuple().exponent == scale, where
                    assert len(d.as_tuple().digits) <= precision, where
                elif family == "DOUBLE":
                    assert type(v) is float, where
                elif family == "DATE":
                    assert datetime.date.fromisoformat(v).isoformat() == v, where
                else:
                    width = int(re.fullmatch(r"VARCHAR\((\d+)\)", col.type).group(1))
                    assert isinstance(v, str) and len(v) <= width and v.isascii(), where
                    assert not any(ch in v for ch in "|\n\r\\'") and v != "\\N", where


def test_tbl_text_writes_nulls_empty_strings_and_a_trailing_bar():
    every = _table("every_type")
    lines = cases.tbl_text(every).splitlines()
    assert len(lines) == len(every.rows)
    for line, row in zip(lines, every.rows):
        assert line.endswith("|")
        fields = line[:-1].split("|")
        assert len(fields) == len(row)
        for field, v in zip(fields, row):
            assert (field == "\\N") == (v is None)
            if v == "":
                assert field == ""
    assert cases.tbl_text(_table("empty")) == ""


def test_schema_lines_name_every_column():
    lines = cases.schema_lines()
    assert len(lines) == sum(len(t.columns) for t in cases.TABLES)
    for line in lines:
        table, column, type_name, nullable = line.split("|")
        assert _family(type_name) in TYPE_FAMILIES and nullable in ("0", "1")


# The select list's items, split at commas outside brackets and quotes.
def _select_items(sql: str):
    head = sql[len("SELECT "):sql.index(" FROM ")]
    items, depth, quoted, start = [], 0, False, 0
    for i, ch in enumerate(head):
        if ch == "'":
            quoted = not quoted
        elif not quoted and ch == "(":
            depth += 1
        elif not quoted and ch == ")":
            depth -= 1
        elif not quoted and depth == 0 and ch == ",":
            items.append(head[start:i].strip())
            start = i + 1
    items.append(head[start:].strip())
    return items


# An output's name: its alias, else the bare column.
def _output_name(item: str) -> str:
    return item.rsplit(" AS ", 1)[1] if " AS " in item else item


def test_ordered_hand_cases_order_by_exactly_their_outputs():
    ordered = 0
    for c in cases.CASES:
        if c.error or " ORDER BY " not in c.sql:
            continue
        ordered += 1
        order = c.sql.split(" ORDER BY ", 1)[1].split(" LIMIT ")[0]
        keys = {re.sub(r" (ASC|DESC)$", "", item.strip()) for item in order.split(", ")}
        outputs = {_output_name(item) for item in _select_items(c.sql)}
        assert keys == outputs, f"{c.id}: orders by {sorted(keys)}, outputs {sorted(outputs)}"
    assert ordered >= 100
    assert _select_items("SELECT a AS o1, b IN (1, 2) AS o2, 'x, y' AS o3 FROM t") == ["a AS o1", "b IN (1, 2) AS o2", "'x, y' AS o3"]


OWNER = {c.name: t.name for t in cases.TABLES for c in t.columns}
JOIN = re.compile(r" (LEFT OUTER JOIN|LEFT JOIN|JOIN) (\w+) ON ")


# Join rules sql breaks ([] for none): LEFT only in LEFT [OUTER] JOIN <table> ON,
# OUTER only after LEFT, no RIGHT or FULL, and an ON names only its table
# and earlier ones back to the last comma, the way Postgres binds it.
def join_problems(sql: str) -> list:
    problems = []
    bare = re.sub(r"'[^']*'", "''", sql)
    if re.search(r"\b(RIGHT|FULL)\b", bare):
        problems.append("RIGHT or FULL")
    for m in re.finditer(r"\bOUTER\b", bare):
        if not bare[:m.start()].endswith("LEFT "):
            problems.append("OUTER outside LEFT OUTER JOIN")
    for m in re.finditer(r"\bLEFT\b", bare):
        if not re.match(r"LEFT (OUTER )?JOIN \w+ ON ", bare[m.start():]):
            problems.append("LEFT outside LEFT [OUTER] JOIN <table> ON")

    source = re.split(r" WHERE | GROUP BY | ORDER BY | LIMIT ", bare.split(" FROM ", 1)[1])[0]
    parts = JOIN.split(source)
    chain = [parts[0].split(", ")[-1]]
    for _, table, on in zip(parts[1::3], parts[2::3], parts[3::3]):
        named = {OWNER[n] for n in re.findall(r"\b[a-z]_[a-z]+\b", on) if n in OWNER}
        outside = named - set(chain) - {table}
        if outside:
            problems.append(f"ON {on!r} names {sorted(outside)}, outside its join")
        chain.append(table)
    return problems


def test_join_problems_catch_each_form():
    assert join_problems("SELECT n_id FROM nt LEFT JOIN jt ON n_k = j_k AND n_s LIKE 'a_b'") == []
    assert join_problems("SELECT n_id FROM nt LEFT OUTER JOIN jt ON n_k = j_k JOIN ft ON n_k = f_k") == []
    assert join_problems("SELECT n_id FROM rt, nt LEFT JOIN jt ON n_k = j_k WHERE r_k = n_k") == []
    assert join_problems("SELECT n_id FROM nt LEFT JOIN jt ON j_w > 1") == []
    assert join_problems("SELECT n_id FROM nt RIGHT JOIN jt ON n_k = j_k")
    assert join_problems("SELECT n_id FROM nt FULL OUTER JOIN jt ON n_k = j_k")
    assert join_problems("SELECT n_id FROM nt OUTER JOIN jt ON n_k = j_k")
    assert join_problems("SELECT n_id FROM nt LEFT jt ON n_k = j_k")
    assert join_problems("SELECT n_id FROM rt, nt LEFT JOIN jt ON r_k = j_k")
    assert join_problems("SELECT n_id FROM nt LEFT JOIN jt ON n_k = f_k JOIN ft ON n_k = f_k")
    assert join_problems("SELECT n_id FROM nt WHERE n_s = 'LEFT'") == []


def test_hand_cases_stay_in_the_subset():
    ids = [c.id for c in cases.CASES]
    assert len(ids) == len(set(ids)) and len(ids) >= 100
    assert all(re.fullmatch(r"h\d{3}", i) for i in ids)
    assert ids == [f"h{i:03d}" for i in range(1, len(ids) + 1)]
    for c in cases.CASES:
        sql = c.sql
        assert sql.startswith("SELECT ") and " FROM " in sql, c.id
        for banned in ("/", "--", ";", "|", "DISTINCT", "COALESCE", "NULLIF"):
            assert banned not in sql, f"{c.id}: {banned!r}"
        assert not join_problems(sql), f"{c.id}: {join_problems(sql)}"
        if " HAVING " in sql:
            having = sql.split(" HAVING ")[1].split(" ORDER BY ")[0]
            assert not re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", having), c.id
        if " LIMIT " in sql:
            assert " ORDER BY " in sql, c.id


def test_left_cases_follow_the_first_set():
    assert cases.CASES == cases.FIRST_CASES + cases.LEFT_CASES
    assert [c.id for c in cases.FIRST_CASES][-1] == "h174"
    assert len(cases.LEFT_CASES) >= 40
    assert not any(" LEFT " in c.sql for c in cases.FIRST_CASES)
    assert all(" LEFT " in c.sql and not c.error for c in cases.LEFT_CASES)

    text = "\n".join(c.sql for c in cases.LEFT_CASES)
    for pattern in (r"LEFT OUTER JOIN", r"LEFT JOIN \w+ ON \w+ = \w+ LEFT JOIN", r"JOIN \w+ ON \w+ = \w+ LEFT JOIN",
                    r"LEFT JOIN \w+ ON \w+ = \w+ JOIN", r"FROM \w+, \w+ LEFT JOIN", r"LEFT JOIN et ", r"FROM et LEFT JOIN",
                    r" AND 1 = 0", r"ON 1 = 0", r" IS NULL ORDER BY", r"COUNT\(j_id\)", r" LIMIT ", r"GROUP BY j_c"):
        assert re.search(pattern, text), pattern
