"""Tests for bench/sql_check/generate.py: seeded .test files for the SQL harness."""
from __future__ import annotations

import importlib.util
import random
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KIT = HERE.parent


# Load a module by path under an sc_ name, clear of other bench tests.
def _load(module_name: str, file_name: str):
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, KIT / file_name)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


sf = _load("sc_sql_file", "sql_file.py")
gen = _load("sc_generate", "generate.py")

# Shapes no generator may write yet: each arrives with the work that builds it.
NOT_YET = re.compile(r"\b(DISTINCT|OFFSET|UNION|INTERSECT|EXCEPT|WITH|VALUES|HAVING|FETCH|RIGHT|FULL|LEFT)\b|\(\s*SELECT\b",
                     re.IGNORECASE)


def test_generator_is_deterministic():
    one = sf.render(gen.generate("names", seed=7, count=60))
    assert one == sf.render(gen.generate("names", seed=7, count=60))
    assert one != sf.render(gen.generate("names", seed=8, count=60))
    # A longer run starts with the same blocks.
    longer = sf.cases_of(gen.generate("names", seed=7, count=80))
    assert [c.sql for c in longer[:60]] == [c.sql for c in sf.cases_of(gen.generate("names", seed=7, count=60))]


def test_generator_stays_inside_the_shapes_built_so_far():
    cases = sf.cases_of(gen.generate("names", seed=1, count=400))
    assert len(cases) == 400
    assert len({c.sql for c in cases}) == 400  # no repeats
    for case in cases:
        assert not NOT_YET.search(case.sql), case.sql
        assert case.rows is None and case.differs is None  # the recorder fills rows
        if case.kind == "query" and case.ordered:
            assert " ORDER BY " in case.sql


def test_every_kind_appears():
    cases = sf.cases_of(gen.generate("names", seed=1, count=200))
    kinds = {c.state if c.kind == "error" else "query" for c in cases}
    assert kinds == {"query", "42702", "42703", "42P01", "42712"}
    assert sum(c.kind == "query" for c in cases) >= 80
    assert any(" JOIN " in c.sql for c in cases) and any(", " in c.sql.split(" FROM ")[1] for c in cases)
    assert any("SELECT *" in c.sql for c in cases)
    # Self-joins: one table under two aliases.
    assert any(re.search(r"FROM (\w+) (?:AS )?\w+(?:,| (?:INNER )?JOIN) \1 ", c.sql) for c in cases)
    # One item's star, answered and refused.
    stars = [c for c in cases if re.search(r"\w\.\*", c.sql)]
    assert any(c.kind == "query" for c in stars) and len(stars) >= 10
    # Comma items before a JOIN, whose ON sees only its own join.
    mixed = [c for c in cases if re.search(r" FROM \w+(?: (?:AS )?\w+)?, \w+(?: (?:AS )?\w+)? (?:INNER )?JOIN ", c.sql)]
    assert {c.kind for c in mixed} == {"query", "error"}


SCHEMAS = gen.read_schemas(gen.FIXTURES)


def _q(items, select, **kw):
    return gen.Query(items=tuple(gen.FromItem(*i) for i in items), select=tuple(select), **kw)


def _sel(column, qualifier=None):
    return gen.SelectItem(gen.Ref(column, qualifier))


def test_predicted_kinds_follow_the_schemas():
    predict = lambda q: gen.predict(q, SCHEMAS)
    eq = lambda a, b: gen.Pred(a, "=", b)
    # A bare name in two tables, anywhere it is read.
    assert predict(_q([("t",), ("u",)], [_sel("id")])) == "42702"
    assert predict(_q([("t",), ("u",)], [_sel("qty")], where=(eq(gen.Ref("k"), gen.Ref("k", "u")),))) == "42702"
    # Unknown columns, bare or qualified.
    assert predict(_q([("t",)], [_sel("zz")])) == "42703"
    assert predict(_q([("t", "x")], [_sel("qty", "x")])) == "42703"
    # A qualifier naming no table in FROM, or a table hidden by its alias.
    assert predict(_q([("t",)], [_sel("id", "zz")])) == "42P01"
    assert predict(_q([("t", "x")], [_sel("id", "t")])) == "42P01"
    # Two items with one range name, whether table names or aliases.
    assert predict(_q([("t",), ("t",)], [_sel("qty")])) == "42712"
    assert predict(_q([("t", "x"), ("u", "x")], [_sel("id", "x")])) == "42712"
    assert predict(_q([("t",), ("u", "t")], [_sel("id")])) == "42712"
    # Fine: qualified shared names, a self-join under two aliases, a unique bare name, *.
    assert predict(_q([("t",), ("u",)], [_sel("id", "t"), _sel("qty")])) is None
    assert predict(_q([("t", "x"), ("t", "y")], [_sel("k", "x"), _sel("k", "y")])) is None
    assert predict(_q([("t",), ("u",)], [gen.SelectItem(None)])) is None
    # An ON sees only its join so far: k is in t and u, but not yet in v.
    chain = _q([("t",), ("u",), ("v",)], [_sel("qty")], joined=True,
               ons=((eq(gen.Ref("id", "t"), gen.Ref("id", "u")),), (eq(gen.Ref("s"), gen.Ref("name", "u")),)))
    assert predict(chain) is None
    first_on = _q([("t",), ("u",), ("v",)], [_sel("qty")], joined=True,
                  ons=((eq(gen.Ref("k"), gen.Ref("id", "u")),), (eq(gen.Ref("s"), gen.Ref("name", "u")),)))
    assert predict(first_on) == "42702"
    # FROM comes first: a duplicate range name wins over a bad column.
    assert predict(_q([("t",), ("t",)], [_sel("zz")])) == "42712"
    # A later JOIN's table, qualified or by a name only it has.
    later = _q([("t",), ("u",), ("w",)], [_sel("qty")], joined=True,
               ons=((eq(gen.Ref("id", "t"), gen.Ref("k", "w")),), (eq(gen.Ref("s", "w"), gen.Ref("name", "t")),)))
    assert predict(later) == "42P01"
    assert predict(replace(later, ons=((eq(gen.Ref("id", "t"), gen.Ref("s")),), later.ons[1]))) == "42703"
    # Comma items before the JOINs: the ON sees the last one and the joined tables only.
    mixed = _q([("t",), ("u",), ("w",)], [_sel("qty")], joined=True, commas=2,
               ons=((eq(gen.Ref("k", "u"), gen.Ref("k", "w")),),), where=(eq(gen.Ref("id", "t"), gen.Ref("id", "u")),))
    assert predict(mixed) is None
    assert predict(replace(mixed, ons=((eq(gen.Ref("k", "t"), gen.Ref("k", "w")),),))) == "42P01"
    assert predict(replace(mixed, ons=((eq(gen.Ref("b"), gen.Ref("k", "w")),),))) == "42703"
    # k is t's, u's and w's, but t is out of reach: in the ON it's u's and w's, ambiguous.
    assert predict(replace(mixed, ons=((eq(gen.Ref("k"), gen.Ref("k", "w")),),))) == "42702"
    # qty is u's alone in reach, though t can't see it either: it resolves.
    assert predict(replace(mixed, ons=((gen.Pred(gen.Ref("qty"), ">", "1"),),))) is None
    # The ON's error comes before the chain's clash with an earlier comma item.
    clash = _q([("t",), ("u",), ("w", "t")], [_sel("qty")], joined=True, commas=2,
               ons=((eq(gen.Ref("zz", "u"), gen.Ref("k", "t")),),))
    assert predict(clash) == "42703"
    assert predict(replace(clash, ons=((eq(gen.Ref("k", "u"), gen.Ref("k", "t")),),))) == "42712"
    # t.* needs t in FROM.
    assert predict(_q([("t", "x")], [gen.SelectItem(None, star_of="x")])) is None
    assert predict(_q([("t", "x")], [gen.SelectItem(None, star_of="t")])) == "42P01"
    assert gen.render(_q([("t", "x")], [gen.SelectItem(None, star_of="x"), _sel("k", "x")])) == "SELECT x.*, x.k FROM t x"


def test_cli_writes_the_topic_file(tmp_path, capsys):
    out = tmp_path / "names.test"
    assert gen.main(["--topic", "names", "--seed", "3", "--count", "12", "--out", str(out)]) == 0
    items = sf.read(out)
    assert len(sf.cases_of(items)) == 12
    assert items[0] == "# Generated by bench/sql_check/generate.py --topic names --seed 3 --count 12."
    assert sf.render(items) == sf.render(gen.generate("names", seed=3, count=12))
    assert str(out) in capsys.readouterr().out


def test_unknown_topic_is_refused():
    with pytest.raises(SystemExit):
        gen.main(["--topic", "nope", "--seed", "1", "--count", "1"])
    with pytest.raises(KeyError):
        gen.generate("nope", seed=1, count=1)


# A stand-in for random.Random that always takes the first choice and a high draw.
class _FirstChoice:
    def random(self):
        return 0.99

    def choice(self, seq):
        return seq[0]


def test_string_literals_escape_quotes():
    column = gen.Column("s", "VARCHAR(8)", True)
    table = gen.Table("q", (column,), 1, {"s": ("o'brien",)})
    assert gen._literal(_FirstChoice(), table, column) == "'o''brien'"


def test_a_join_with_no_shared_type_falls_back_to_a_filter():
    schemas = {"a": gen.Table("a", (gen.Column("x", "INTEGER", False),), 2, {"x": ("1", "2")}),
               "b": gen.Table("b", (gen.Column("y", "DATE", False),), 1, {"y": ("2024-01-01",)})}
    items = [gen.FromItem("a"), gen.FromItem("b")]
    pred = gen._link(random.Random(0), schemas, items, 1, items)
    assert pred.left.column == "y" and isinstance(pred.right, str)
    assert gen.predict(gen.Query(tuple(items), (gen.SelectItem(None),), True, ((pred,),)), schemas) is None
