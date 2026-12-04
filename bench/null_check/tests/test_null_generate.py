"""Tests for bench/null_check/generate.py: the seeded query generator."""
from __future__ import annotations

import datetime
import importlib.util
import itertools
import re
import sys
from pathlib import Path
from typing import List, Optional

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
gen = _load("nc_generate", "generate.py")

# Words that may stand before "(" without being a function call.
NOT_FUNCTIONS = {"COUNT", "SUM", "AVG", "MIN", "MAX", "IN", "AND", "OR", "NOT", "WHEN", "THEN", "ELSE",
                 "WHERE", "ON", "SELECT", "BETWEEN"}
OWNER = {c.name: t.name for t in cases.TABLES for c in t.columns}
TYPE = {c.name: c.type.split("(")[0] for t in cases.TABLES for c in t.columns}
COMPARE = r"(?:<>|<=|>=|=|<|>)"


def _outputs(sql: str):
    return re.findall(r" AS (o\d+)", sql.split(" FROM ")[0])


def _clause(sql: str, start: str, ends):
    if start not in sql:
        return ""
    rest = sql.split(start, 1)[1]
    for end in ends:
        rest = rest.split(end, 1)[0]
    return rest


# True when text is a real date, like 2024-02-29.
def _is_date(text: str) -> bool:
    try:
        datetime.date.fromisoformat(text)
    except ValueError:
        return False
    return True


# A CASE result's kind: string, number or date; null for NULL, None when unknown.
def _result_kind(result: str) -> Optional[str]:
    if result == "NULL":
        return "null"
    if re.fullmatch(r"'[^']*'", result):
        return "string"
    if re.fullmatch(r"-?\d+(\.\d+)?", result):
        return "number"
    kind = TYPE.get(result)
    if kind is None:
        return None
    return {"VARCHAR": "string", "DATE": "date"}.get(kind, "number")


# Quoted literals compared with, listed against or bounding a DATE column.
def _date_column_literals(sql: str) -> List[str]:
    found = []
    for col, literal in re.findall(rf"\b(\w+)\s*{COMPARE}\s*(?:DATE\s+)?'([^']*)'", sql):
        if TYPE.get(col) == "DATE":
            found.append(literal)
    for literal, col in re.findall(rf"'([^']*)'\s*{COMPARE}\s*(\w+)\b", sql):
        if TYPE.get(col) == "DATE":
            found.append(literal)
    for col, items in re.findall(r"\b(\w+)\s+(?:NOT\s+)?IN\s*\(([^)]*)\)", sql):
        if TYPE.get(col) == "DATE":
            found += re.findall(r"'([^']*)'", items)
    bound = r"('[^']*'|[^\s)]+)"
    for col, low, high in re.findall(rf"\b(\w+)\s+(?:NOT\s+)?BETWEEN\s+(?:DATE\s+)?{bound}\s+AND\s+(?:DATE\s+)?{bound}", sql):
        if TYPE.get(col) == "DATE":
            found += [b[1:-1] for b in (low, high) if b.startswith("'")]
    return found


# Forms the engine refuses or reads differently from Postgres; [] when sql has none.
def _shape_problems(sql: str) -> List[str]:
    problems = []
    if sql.count("SELECT ") != 1:
        problems.append("more than one SELECT")
    for name in re.findall(r"(\w+)\s+(?:NOT\s+)?LIKE\b", sql):
        if TYPE.get(name) != "VARCHAR":
            problems.append(f"LIKE on {name}, not a VARCHAR column")
    for body in re.findall(r"\bCASE\s+(.*?)\s+END\b", sql):
        kinds = set()
        for result in re.findall(r"\b(?:THEN|ELSE)\s+(.+?)(?=\s+WHEN\s|\s+ELSE\s|$)", body):
            kind = _result_kind(result)
            if kind is None:
                problems.append(f"CASE result {result!r} of unknown kind")
            elif kind != "null":
                kinds.add(kind)
        if len(kinds) > 1:
            problems.append(f"CASE mixes {sorted(kinds)}")
    literals = re.findall(r"'(\d{4}-[^']*)'", sql) + _date_column_literals(sql)
    problems += [f"bad date '{text}'" for text in literals if not _is_date(text)]
    for on in re.findall(r" ON (.*?)(?= JOIN | WHERE | GROUP BY | ORDER BY |$)", sql):
        if "CASE" in on:
            problems.append(f"CASE in ON {on!r}")
    return problems


def test_shape_checks_catch_each_problem():
    assert _shape_problems("SELECT n_id FROM nt WHERE n_s LIKE 'a%' AND n_d < '2024-03-01'") == []
    assert _shape_problems("SELECT n_id FROM nt WHERE n_id IN (SELECT j_id FROM jt)")
    assert _shape_problems("SELECT n_id FROM nt WHERE n_i LIKE '1%'")
    assert _shape_problems("SELECT n_id FROM nt WHERE NOT n_d LIKE '2024%'")
    assert _shape_problems("SELECT CASE WHEN n_i > 1 THEN n_s ELSE 0 END AS o1 FROM nt")
    assert _shape_problems("SELECT CASE WHEN n_i > 1 THEN 'a' ELSE n_i END AS o1 FROM nt")
    assert not _shape_problems("SELECT CASE WHEN n_i > 1 THEN NULL ELSE n_m END AS o1 FROM nt")
    assert _shape_problems("SELECT n_id FROM nt WHERE n_d = '2024-02-30'")
    assert _shape_problems("SELECT n_id FROM nt WHERE n_d IN ('2024-01-01', 'soon')")
    assert _shape_problems("SELECT n_id FROM nt WHERE n_d BETWEEN '2024-01-01' AND 'later'")
    assert _shape_problems("SELECT n_id FROM nt WHERE (n_d BETWEEN 'soon' AND '2024-01-01')")
    assert not _shape_problems("SELECT n_id FROM nt WHERE (n_i = 1 OR n_d NOT BETWEEN '2024-06-30' AND '2023-01-01')")
    assert _shape_problems("SELECT n_id FROM nt WHERE 'x' < n_d")
    assert _shape_problems("SELECT n_id FROM nt WHERE n_s = '2024-13-01'")
    assert _shape_problems("SELECT n_id FROM nt JOIN jt ON n_k = j_k AND CASE WHEN n_i > 1 THEN 1 ELSE 0 END = 1")


def test_hand_cases_pass_the_shape_checks():
    for c in cases.CASES:
        if not c.error:
            assert not _shape_problems(c.sql), f"{c.id}: {_shape_problems(c.sql)}"


def test_generator_is_deterministic():
    first = gen.generate(1)
    second = gen.generate(1)
    assert len(first) == 400
    assert first == second
    assert gen.generate(2) != first
    assert len(set(first)) > 380


def test_generated_sql_stays_in_the_subset():
    for sql in gen.generate(1):
        assert sql.startswith("SELECT ") and " FROM " in sql, sql
        for banned in ("/", "--", ";", "|", "COALESCE", "NULLIF", "DISTINCT", "RIGHT", "FULL", "LEFT",
                       "OUTER", "HAVING", "SELECT *", "\n"):
            assert banned not in sql, f"{banned!r} in {sql}"
        for word in re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", sql):
            assert word.upper() in NOT_FUNCTIONS, f"function {word} in {sql}"
        for literal in re.findall(r"(?<![\w.'])(\d+)(?![\w.'])", sql):
            assert int(literal) < 2**31, sql

        outputs = _outputs(sql)
        assert outputs == [f"o{i + 1}" for i in range(len(outputs))] and outputs, sql
        if " ORDER BY " in sql:
            order = _clause(sql, " ORDER BY ", [" LIMIT "])
            keys = [item.split()[0] for item in order.split(", ")]
            assert sorted(keys) == sorted(outputs), sql
        else:
            assert " LIMIT " not in sql, sql

        where = _clause(sql, " WHERE ", [" GROUP BY ", " ORDER BY "])
        assert "CASE" not in where, sql
        group = _clause(sql, " GROUP BY ", [" ORDER BY "])
        if group:
            assert all(key in OWNER for key in group.split(", ")), sql

        for on in re.findall(r" ON (.*?)(?= JOIN | WHERE | GROUP BY | ORDER BY |$)", sql):
            for term in on.split(" AND "):
                tables = {OWNER[name] for name in re.findall(r"[a-z]_[a-z]+", term) if name in OWNER}
                assert len(tables) == 2, f"ON term {term!r} in {sql}"
        assert not _shape_problems(sql), f"{_shape_problems(sql)} in {sql}"


def test_generator_covers_every_shape():
    queries = gen.generate(1)
    text = "\n".join(queries)

    def count(pattern: str) -> int:
        return len(re.findall(pattern, text))

    wanted = {
        "IS NULL": r" IS NULL", "IS NOT NULL": r" IS NOT NULL", "IN": r" IN \(", "NOT IN": r" NOT IN \(",
        "BETWEEN": r" BETWEEN ", "LIKE": r" LIKE ", "NOT (": r"NOT \(", "AND": r" AND ", "OR": r" OR ",
        "CASE": r"CASE WHEN", "ELSE": r" ELSE ", "+": r" \+ ", "-": r" - ", "*": r" \* ", "NULL literal": r"(?<!IS )(?<!NOT )\bNULL\b",
        "COUNT(*)": r"COUNT\(\*\)", "SUM": r"SUM\(", "AVG": r"AVG\(", "MIN": r"MIN\(", "MAX": r"MAX\(",
        "GROUP BY": r" GROUP BY ", "JOIN": r" JOIN ", "comma join": r"FROM \w+, \w+", "ORDER BY": r" ORDER BY ",
        "DESC": r" DESC", "LIMIT": r" LIMIT ",
    }
    for name, pattern in wanted.items():
        assert count(pattern) >= 5, f"{name}: {count(pattern)}"
    assert sum(" ORDER BY " not in q for q in queries) >= 40
    assert sum(" CASE WHEN " in q and " ELSE " not in q.split("CASE WHEN", 1)[1].split(" END")[0] for q in queries) >= 5
    for table in cases.TABLES:
        assert sum(re.search(rf"\b{table.name}\b", q) is not None for q in queries) >= 10, table.name


# The join rules, from the cases tests.
def _join_problems(sql: str) -> List[str]:
    spec = importlib.util.spec_from_file_location("nc_test_null_cases", HERE / "test_null_cases.py")
    if "nc_test_null_cases" not in sys.modules:
        module = importlib.util.module_from_spec(spec)
        sys.modules["nc_test_null_cases"] = module
        spec.loader.exec_module(module)
    return sys.modules["nc_test_null_cases"].join_problems(sql)


def test_left_generator_is_deterministic():
    first = gen.generate_left(2)
    assert len(first) == 200 and len(set(first)) == 200
    assert first == gen.generate_left(2)
    assert gen.generate_left(3) != first
    assert not set(first) & set(gen.generate(1))
    # The first stream never changes for the LEFT one.
    assert gen.generate(1) == list(itertools.islice(gen.query_stream(1), 400))


def test_left_generated_sql_stays_in_the_subset():
    for sql in gen.generate_left(2):
        assert sql.startswith("SELECT ") and " FROM " in sql and " LEFT " in sql, sql
        for banned in ("/", "--", ";", "|", "COALESCE", "NULLIF", "DISTINCT", "HAVING", "SELECT *", "\n"):
            assert banned not in sql, f"{banned!r} in {sql}"
        assert not _join_problems(sql), f"{_join_problems(sql)} in {sql}"
        for word in re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", sql):
            assert word.upper() in NOT_FUNCTIONS, f"function {word} in {sql}"
        for literal in re.findall(r"(?<![\w.'])(\d+)(?![\w.'])", sql):
            assert int(literal) < 2**31, sql

        outputs = _outputs(sql)
        assert outputs == [f"o{i + 1}" for i in range(len(outputs))] and outputs, sql
        if " ORDER BY " in sql:
            keys = [item.split()[0] for item in _clause(sql, " ORDER BY ", [" LIMIT "]).split(", ")]
            assert sorted(keys) == sorted(outputs), sql
        else:
            assert " LIMIT " not in sql, sql

        assert "CASE" not in _clause(sql, " WHERE ", [" GROUP BY ", " ORDER BY "]), sql
        group = _clause(sql, " GROUP BY ", [" ORDER BY "])
        if group:
            assert all(key in OWNER for key in group.split(", ")), sql
        source = re.split(r" WHERE | GROUP BY | ORDER BY | LIMIT ", sql.split(" FROM ", 1)[1])[0]
        tables = re.split(r" (?:LEFT (?:OUTER )?)?JOIN ", source)[0].split(", ") + re.findall(r"JOIN (\w+) ON ", source)
        assert all(t in {x.name for x in cases.TABLES} for t in tables) and len(tables) == len(set(tables)), f"{tables} in {sql}"
        assert not _shape_problems(sql), f"{_shape_problems(sql)} in {sql}"


def test_left_generator_covers_every_shape():
    queries = gen.generate_left(2)
    text = "\n".join(queries)

    def count(pattern: str) -> int:
        return len(re.findall(pattern, text))

    wanted = {
        "one LEFT join": r"FROM \w+ LEFT (?:OUTER )?JOIN \w+ ON [^\n]*?(?: WHERE | GROUP BY | ORDER BY |\n|$)",
        "two LEFT joins": r"LEFT (?:OUTER )?JOIN [^\n]* LEFT (?:OUTER )?JOIN ",
        "inner join first": r"FROM \w+ JOIN \w+ ON \w+ = \w+ LEFT ",
        "inner join after": r"LEFT (?:OUTER )?JOIN [^\n]*? JOIN (?!\w+ ON \w+ = \w+ LEFT)",
        "comma table in front": r"FROM \w+, \w+ LEFT ",
        "LEFT OUTER": r"LEFT OUTER JOIN", "extra ON term": r" ON \w+ = \w+ AND ", "column-free ON term": r" AND (?:1 = 0|1 = 1|NULL = 1)",
        "nested loop": r"LEFT (?:OUTER )?JOIN \w+ ON \w+ (?:<>|<=|>=|<|>) ",
        "IS NULL in WHERE": r" WHERE [^\n]*IS NULL", "GROUP BY": r" GROUP BY ", "ORDER BY": r" ORDER BY ",
        "LIMIT": r" LIMIT ", "COUNT(col)": r"COUNT\([a-z]_[a-z]+\)", "COUNT(*)": r"COUNT\(\*\)", "SUM": r"SUM\(", "AVG": r"AVG\(",
    }
    for name, pattern in wanted.items():
        assert count(pattern) >= 5, f"{name}: {count(pattern)}"
    assert sum(" ORDER BY " not in q for q in queries) >= 20
    for table in cases.TABLES:
        assert sum(re.search(rf"LEFT (?:OUTER )?JOIN {table.name}\b", q) is not None for q in queries) >= 5, table.name
