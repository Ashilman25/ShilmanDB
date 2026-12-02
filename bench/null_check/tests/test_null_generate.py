"""Tests for bench/null_check/generate.py: the seeded query generator."""
from __future__ import annotations

import importlib.util
import re
import sys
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
gen = _load("nc_generate", "generate.py")

# Words that may stand before "(" without being a function call.
NOT_FUNCTIONS = {"COUNT", "SUM", "AVG", "MIN", "MAX", "IN", "AND", "OR", "NOT", "WHEN", "THEN", "ELSE",
                 "WHERE", "ON", "SELECT", "BETWEEN"}
OWNER = {c.name: t.name for t in cases.TABLES for c in t.columns}


def _outputs(sql: str):
    return re.findall(r" AS (o\d+)", sql.split(" FROM ")[0])


def _clause(sql: str, start: str, ends):
    if start not in sql:
        return ""
    rest = sql.split(start, 1)[1]
    for end in ends:
        rest = rest.split(end, 1)[0]
    return rest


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
