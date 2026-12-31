"""Tests for the SQL harness's file format and recorder, without a Postgres server."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parents[1]
SQL_DIR = REPO / "test" / "sql"
FIXTURES = SQL_DIR / "fixtures"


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
rec = _load("sc_record_postgres", "record_postgres.py")

INT4, INT8, NUMERIC, FLOAT8, VARCHAR, DATE, BOOL = 23, 20, 1700, 701, 1043, 1082, 16

SAMPLE = """\
# Every block kind, with comments and blank lines between.
#

query o first label
SELECT id, name FROM t ORDER BY id
---- 2
1|apple
2|\\N
3|

query u
differs x1 0A000: the engine refuses this literal
SELECT name
  FROM t
---- 1
\\E
\\N

# an unrecorded block

query u not recorded
SELECT id FROM t

error 42702 ambiguous
SELECT id FROM t, u

error 22003
differs x1 answers: the engine reads it as a bigint
SELECT 3000000000 FROM u

query o no rows
SELECT id FROM t WHERE id < 0 ORDER BY id
---- 1
"""


def test_file_round_trips():
    items = sf.parse(SAMPLE, "sample.test")
    assert sf.render(items) == SAMPLE
    cases = sf.cases_of(items)
    assert [c.kind for c in cases] == ["query", "query", "query", "error", "error", "query"]
    assert [c.label for c in cases] == ["first label", None, "not recorded", "ambiguous", None, "no rows"]
    assert [c.line for c in cases] == [4, 11, 21, 24, 27, 31]

    first, second, unrecorded, ambiguous, wide, empty = cases
    assert [c.columns for c in cases] == [2, 1, None, None, None, 1]
    assert first.ordered and not second.ordered
    assert first.rows == [["1", "apple"], ["2", None], ["3", ""]]  # \N is NULL, an empty cell is ""
    assert second.rows == [[""], [None]]  # \E is one empty string
    assert second.sql == "SELECT name\n  FROM t"
    assert second.differs == "x1 0A000: the engine refuses this literal"
    assert sf.differs_outcome(second) == "0A000"
    assert unrecorded.rows is None
    assert ambiguous.state == "42702" and ambiguous.rows is None and ambiguous.differs is None
    assert wide.state == "22003" and wide.differs == "x1 answers: the engine reads it as a bigint"
    assert sf.differs_outcome(wide) == "answers" and sf.differs_outcome(first) is None
    assert empty.rows == []

    # Between blocks: comments and blank lines stay where they were.
    assert [i for i in items if isinstance(i, str)] == ["# Every block kind, with comments and blank lines between.", "#", "",
                                                       "# an unrecorded block", ""]

    # Writing what was read gives the same bytes; so does a write after a change.
    second.rows = [[""], [None], ["x"]]
    again = sf.parse(sf.render(items), "again.test")
    assert sf.cases_of(again)[1].rows == [[""], [None], ["x"]]
    assert sf.render(again) == sf.render(items)


def test_files_round_trip_on_disk(tmp_path):
    path = tmp_path / "sample.test"
    path.write_text(SAMPLE)
    sf.write(path, sf.read(path))
    assert path.read_text() == SAMPLE


@pytest.mark.parametrize("text, why", [
    ("query o\nSELECT 1 FROM t\n---- 1\n1\n\n", "ends with a blank line"),
    ("query o\nSELECT 1 FROM t", "no newline"),
    ("query o\r\nSELECT 1 FROM t\r\n", "carriage return"),
    ("query x\nSELECT 1 FROM t\n", "a block starts"),
    ("query o \nSELECT 1 FROM t\n", "a block starts"),
    ("error 4270\nSELECT 1 FROM t\n", "a block starts"),
    ("error 42702\nSELECT 1 FROM t\n---- 0\n", "no rows"),
    ("query u\n---- 1\n1\n", "no SQL"),
    ("query u\ndiffers x1\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>: <reason>"),
    ("query u\ndiffers x1: no outcome\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>"),
    ("query u\ndiffers x1 0a000: a lowercase code\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>"),
    ("query u\ndiffers x1 0A00: four characters\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>"),
    ("query u\ndiffers x1 answer: not the word\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>"),
    ("query u\ndiffers x1  0A000: two spaces\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>"),
    ("query u\ndiffers x1 0A000 no colon\nSELECT 1 FROM t\n", "differs <step> <SQLSTATE or answers>"),
    ("error 22012\ndiffers x1 22012: its own code\nSELECT 1 FROM t\n", "pins 22012, the code Postgres refuses it with"),
    ("query u\nSELECT 1 FROM t\ndiffers x1: late\n", "right after"),
    ("query u\n# a comment\nSELECT 1 FROM t\n", "comment inside a block"),
    ("query u\nSELECT a, b FROM t\n---- 2\n1|2\n3\n", "isn't the block's 2 columns"),
    ("query u\nSELECT a FROM t\n---- 2\n1\n", "isn't the block's 2 columns"),
    ("query u\nSELECT a FROM t\n---- 0\n\\E\n", "isn't the block's 0 columns"),
    ("query u\nSELECT a FROM t\n----\n1\n", "column count"),
    ("query u\nSELECT a FROM t\n---- 01\n1\n", "column count"),
    ("query u\nSELECT a FROM t\n----x\n1\n", "column count"),
    ("query u\nSELECT a, b FROM t\n---- 2\n1|\\E\n", "backslash"),
    ("SELECT 1 FROM t\n", "a block starts"),
    ("tables nope\n\nquery u\nSELECT 1 FROM t\n", "a tables line reads"),
    ("tables\n\nquery u\nSELECT 1 FROM t\n", "a tables line reads"),
    ("tables  tpch_sf0.01\n\nquery u\nSELECT 1 FROM t\n", "a tables line reads"),
    ("tables tpch_sf0.01 \n\nquery u\nSELECT 1 FROM t\n", "a tables line reads"),
    ("tables tpch_sf0.01\ntables fixtures\n\nquery u\nSELECT 1 FROM t\n", "one tables line"),
    ("query u\nSELECT 1 FROM t\n\ntables tpch_sf0.01\n", "before the first block"),
])
def test_reader_refuses_what_the_writer_never_writes(text, why):
    with pytest.raises(sf.FormatError, match=why):
        sf.parse(text, "bad.test")


def _query(sql="SELECT a FROM t", **kw):
    return sf.Case("query", sql, **kw)


@pytest.mark.parametrize("items, why", [
    ([_query(rows=[[]], columns=0)], "no columns"),
    ([_query(rows=[["1"]], columns=2)], "isn't the block's 2 columns"),
    ([_query(rows=[["1"]])], "column count"),
    ([sf.Case("error", "SELECT a FROM t", state="42703", rows=[["1"]], columns=1)], "column count"),
    ([_query("SELECT a\n\nFROM t")], "SQL line"),
    ([_query("SELECT a\n# FROM t")], "SQL line"),
    ([_query("differs x1: not a mark\nSELECT a FROM t")], "SQL line"),
    ([_query("SELECT a FROM t\n---- 1")], "SQL line"),
    ([_query(label=" padded")], "starts"),
    ([sf.Case("error", "SELECT a FROM t", state="4270")], "starts"),
    ([_query(differs="no reason")], "differs line"),
    ([_query(differs="x1: no outcome")], "differs line"),
    ([sf.Case("error", "SELECT a FROM t", state="22012", differs="x1 22012: its own code")], "pins 22012"),
    (["not a comment", _query()], "a block starts"),
    ([_query(), ""], "ends with a blank line"),
    ([sf.Case("error", "SELECT a FROM t", state="42703", ordered=True)], "read back"),
    ([_query(), "tables tpch_sf0.01"], "before the first block"),
])
def test_writer_refuses_what_the_reader_cant_read_back(items, why):
    with pytest.raises(sf.FormatError, match=why):
        sf.render(items)


def test_writer_takes_rows_as_tuples():
    assert sf.render([_query(rows=[("1",)], columns=1)]) == "query u\nSELECT a FROM t\n---- 1\n1\n"


# A stand-in for Postgres: answers[sql] is (OIDs, rows); refusals[sql] is a SQLSTATE.
def _fake_run(answers, refusals=None):
    refusals = refusals or {}

    def run(sql):
        if sql in refusals:
            raise rec.nc.Refused("refused on purpose", refusals[sql])
        return answers[sql]

    return run


def test_recorder_fills_rows_and_checks_codes():
    text = ("# fixtures\n\nquery u\nSELECT k, name FROM t\n\nquery o old rows go\nSELECT f FROM t ORDER BY f\n---- 1\nstale\n\n"
            "error 42703\ndiffers x2 answers: today it binds by bare name\nSELECT zz FROM t\n")
    items = sf.parse(text, "x.test")
    run = _fake_run({
        "SELECT k, name FROM t": ([INT4, VARCHAR], [["2", None], ["1", "b"], [None, ""]]),
        "SELECT f FROM t ORDER BY f": ([FLOAT8], [["0.1"], ["1.5"]]),
    }, {"SELECT zz FROM t": "42703"})
    out = rec.record_items(run, items, "x.test")

    cases = sf.cases_of(out)
    assert cases[0].rows == [["1", "b"], ["2", None], [None, ""]]  # unordered rows are sorted
    assert cases[1].rows == [["0.10000000000000001"], ["1.5000000000000000"]]  # doubles in 17 digits
    assert cases[2].rows is None and cases[2].differs == "x2 answers: today it binds by bare name"
    assert [c.columns for c in cases] == [2, 1, None]
    assert sf.render(out) == ("# fixtures\n\nquery u\nSELECT k, name FROM t\n---- 2\n1|b\n2|\\N\n\\N|\n\n"
                              "query o old rows go\nSELECT f FROM t ORDER BY f\n---- 1\n0.10000000000000001\n1.5000000000000000\n\n"
                              "error 42703\ndiffers x2 answers: today it binds by bare name\nSELECT zz FROM t\n")
    assert sf.cases_of(items)[1].rows == [["stale"]]  # the input is left alone


def test_recorder_keeps_marks_as_written():
    text = "query o\ndiffers 12c 0A000: ORDER BY a position is refused\nSELECT id FROM t ORDER BY 1\n---- 1\nold\n"
    run = _fake_run({"SELECT id FROM t ORDER BY 1": ([INT4], [["1"], ["2"]])})
    out = rec.record_items(run, sf.parse(text, "m.test"), "m.test")
    assert sf.render(out) == "query o\ndiffers 12c 0A000: ORDER BY a position is refused\nSELECT id FROM t ORDER BY 1\n---- 1\n1\n2\n"


def test_recorder_refuses_a_flipped_block():
    answered = {"SELECT id FROM t": ([INT4], [["1"]])}
    # Postgres answers what the author marked as an error.
    items = sf.parse("query u\nSELECT id FROM t\n\nerror 42702 should fail\nSELECT id FROM t\n", "f.test")
    with pytest.raises(rec.Stop, match=r"f\.test:4 \(should fail\): Postgres answered"):
        rec.record_items(_fake_run(answered), items, "f.test")

    # Postgres refuses what the author marked as a query.
    items = sf.parse("query u meant to answer\nSELECT zz FROM t\n", "f.test")
    with pytest.raises(rec.Stop, match=r"f\.test:1 \(meant to answer\): Postgres refused it with 42703"):
        rec.record_items(_fake_run({}, {"SELECT zz FROM t": "42703"}), items, "f.test")

    # Postgres refuses with another code than the block names.
    items = sf.parse("error 42702\nSELECT zz FROM t\n", "f.test")
    with pytest.raises(rec.Stop, match=r"f\.test:1: Postgres refused it with 42703 \(refused on purpose\), the block says 42702"):
        rec.record_items(_fake_run({}, {"SELECT zz FROM t": "42703"}), items, "f.test")


def test_recorder_wants_order_by_for_ordered_blocks():
    items = sf.parse("query o\nSELECT id FROM t\n", "o.test")
    with pytest.raises(rec.Stop, match="ORDER BY"):
        rec.record_items(_fake_run({"SELECT id FROM t": ([INT4], [["1"]])}), items, "o.test")


@pytest.mark.parametrize("sql", [
    "SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 2) x",
    "WITH c AS (SELECT a FROM t ORDER BY a) SELECT a FROM c",
    "(SELECT k FROM v ORDER BY k LIMIT 2) UNION ALL (SELECT k FROM w ORDER BY k)",
    "SELECT name FROM t WHERE name <> 'x ORDER BY y'",
    "SELECT name FROM t WHERE name = 'it''s (ORDER BY name'",
])
def test_recorder_wants_an_outermost_order_by_for_ordered_blocks(sql):
    # An ORDER BY inside brackets or a string orders nothing the block compares.
    items = sf.parse(f"query o\n{sql}\n", "n.test")
    with pytest.raises(rec.Stop, match="ORDER BY"):
        rec.record_items(_fake_run({sql: ([INT4], [["1"]])}), items, "n.test")


@pytest.mark.parametrize("sql", [
    "SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 2) x ORDER BY a",
    "WITH c AS (SELECT a FROM t) SELECT a FROM c order\nby a",
    "(SELECT k FROM v) UNION ALL (SELECT k FROM w) ORDER BY 1",
    "SELECT name FROM t WHERE name <> ')' ORDER BY name",
    "((SELECT a FROM t ORDER BY a));",
    "(SELECT a FROM t WHERE a IN (1, 2)) ORDER BY a",
])
def test_recorder_takes_an_order_by_on_the_whole_query(sql):
    items = sf.parse(f"query o\n{sql}\n", "n.test")
    out = rec.record_items(_fake_run({sql: ([INT4], [["1"]])}), items, "n.test")
    assert sf.cases_of(out)[0].rows == [["1"]]


# A stand-in for nc.scratch_runner: every database answers through _fake_run.
def _fake_scratch(answers, refusals=None):
    from contextlib import contextmanager

    run = _fake_run({rec.NO_HASH_AGGREGATES: ([], []), **answers}, refusals)

    @contextmanager
    def scratch(port, name, tables):
        yield run

    return scratch


def test_check_lists_each_changed_block(tmp_path, monkeypatch):
    a = tmp_path / "a.test"
    a.write_text("query u one\nSELECT id FROM t\n---- 1\n1\n\nquery u two\nSELECT k FROM t\n---- 1\n5\n\nerror 42703\nSELECT zz FROM t\n")
    b = tmp_path / "sub" / "b.test"
    b.parent.mkdir()
    b.write_text("query u\nSELECT id FROM u\n---- 1\n7\n\nquery u no rows\nSELECT k FROM e\n---- 0\n")
    monkeypatch.setattr(rec.nc, "scratch_runner", _fake_scratch(
        {"SELECT id FROM t": ([INT4], [["1"]]), "SELECT k FROM t": ([INT4], [["6"]]),
         "SELECT id FROM u": ([INT4], [["7"]]), "SELECT k FROM e": ([INT4], [])}, {"SELECT zz FROM t": "42703"}))
    recorded = rec.record(5434, [a, b])
    # A changed row, and a changed column count with no rows on either side.
    assert rec.differences(recorded) == [f"differs: {a}:6 (two)", f"differs: {b}:6 (no rows)"]

    # Recording writes the new rows; then nothing differs.
    for path, items in recorded:
        sf.write(path, items)
    assert rec.differences(rec.record(5434, [a, b])) == []


def test_fixtures_follow_the_rules():
    tables = rec.read_fixtures(FIXTURES)
    by_name = {t.name: t for t in tables}
    assert len(tables) == 6
    for table in tables:
        assert len(table.rows) <= 40, table.name  # one row group
        for row in table.rows:
            assert len(row) == len(table.columns), table.name
            for value, column in zip(row, table.columns):
                assert value is not None or column.nullable, f"{table.name}.{column.name} is NOT NULL"

    # Every engine type: INTEGER, BIGINT, DECIMAL (NUMERIC and DOUBLE), VARCHAR, DATE.
    types = {c.type.split("(")[0] for t in tables for c in t.columns}
    assert types == {"INTEGER", "BIGINT", "NUMERIC", "DOUBLE", "VARCHAR", "DATE"}

    # Two tables share id, k and name.
    names = {t.name: {c.name for c in t.columns} for t in tables}
    assert {"id", "k", "name"} <= names["t"] & names["u"]

    # One holds a NULL in every nullable column, of every type.
    t = by_name["t"]
    nullable = [i for i, c in enumerate(t.columns) if c.nullable]
    assert {t.columns[i].type.split("(")[0] for i in nullable} == types
    assert all(any(row[i] is None for row in t.rows) for i in nullable)

    # One has duplicate rows (NULL rows among them), one is empty.
    v = by_name["v"]
    assert len(set(v.rows)) < len(v.rows)
    assert sum(row == (None, None) for row in v.rows) >= 2
    assert by_name["e"].rows == []

    # The .tbl text the loader sends Postgres is the committed file, byte for byte.
    for table in tables:
        assert rec.nc.cases.tbl_text(table) == (FIXTURES / f"{table.name}.tbl").read_text(), table.name


def test_committed_files_are_recorded():
    files = rec.default_files()
    assert files, "no .test files under test/sql"
    for path in files:
        text = path.read_text()
        items = sf.parse(text, str(path))
        assert sf.render(items) == text, path
        for case in sf.cases_of(items):
            assert case.kind == "error" or case.rows is not None, f"{path}:{case.line} isn't recorded"


def test_missing_psycopg_says_how_to_start_the_server(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "psycopg", None)  # import psycopg raises ImportError
    assert rec.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert rec.nc.START_COMMAND in out
    assert "psycopg" in out


def test_recorder_refuses_rows_of_no_columns():
    # Postgres answers SELECT FROM t with rows of no columns; a file can't hold them.
    items = sf.parse("query u no columns\nSELECT FROM t\n", "z.test")
    with pytest.raises(rec.Stop, match=r"z\.test:1 \(no columns\): Postgres answered 2 rows of no columns"):
        rec.record_items(_fake_run({"SELECT FROM t": ([], [[], []])}), items, "z.test")
    # No columns and no rows is fine.
    out = rec.record_items(_fake_run({"SELECT FROM t": ([], [])}), items, "z.test")
    assert sf.render(out) == "query u no columns\nSELECT FROM t\n---- 0\n"


# Two recorded files, the second one that can't be written.
def _one_bad_file(tmp_path):
    a, b = tmp_path / "a.test", tmp_path / "b.test"
    a.write_text("query u\nSELECT id FROM t\n")
    b.write_text("query u\nSELECT k FROM t\n")
    good = [sf.Case("query", "SELECT id FROM t", rows=[["1"]], columns=1)]
    bad = [sf.Case("query", "SELECT k FROM t", rows=[[]], columns=0)]
    return a, b, [(a, good), (b, bad)]


def test_writing_renders_every_file_first(tmp_path):
    a, b, recorded = _one_bad_file(tmp_path)
    with pytest.raises(sf.FormatError):
        rec.write_files(recorded)
    assert a.read_text() == "query u\nSELECT id FROM t\n"  # nothing written
    rec.write_files(recorded[:1])
    assert a.read_text() == "query u\nSELECT id FROM t\n---- 1\n1\n"


def test_main_stops_without_writing_or_a_traceback(tmp_path, monkeypatch, capsys):
    a, b, recorded = _one_bad_file(tmp_path)
    monkeypatch.setattr(rec.nc, "server_problems", lambda port: [])
    monkeypatch.setattr(rec, "record", lambda port, files: recorded)
    for argv in ([str(a), str(b)], ["--check", str(a), str(b)]):
        assert rec.main(argv) == 1
        assert capsys.readouterr().out.startswith("Stopped: ")
        assert a.read_text() == "query u\nSELECT id FROM t\n"


def test_reversed_fixtures_reverse_every_table():
    tables = rec.read_fixtures(FIXTURES)
    flipped = rec.reversed_fixtures(tables)
    assert [t.name for t in flipped] == [t.name for t in tables]
    for table, back in zip(tables, flipped):
        assert back.columns == table.columns
        assert back.rows == list(reversed(table.rows)), table.name
    assert tables[0].rows != flipped[0].rows  # the originals are untouched


def test_recorder_stops_when_reversed_rows_reorder_an_ordered_block():
    items = sf.parse("query o ties\nSELECT id, k FROM t ORDER BY k\n", "r.test")
    run = _fake_run({"SELECT id, k FROM t ORDER BY k": ([INT4, INT4], [["1", "1"], ["2", "1"]])})
    flipped = _fake_run({"SELECT id, k FROM t ORDER BY k": ([INT4, INT4], [["2", "1"], ["1", "1"]])})
    with pytest.raises(rec.Stop, match=r"r\.test:1 \(ties\): the answer changes when the tables' rows come in reverse order, so its ORDER BY isn't a total order"):
        rec.record_items(run, items, "r.test", flipped)
    # The same rows both ways record as usual.
    out = rec.record_items(run, items, "r.test", run)
    assert sf.cases_of(out)[0].rows == [["1", "1"], ["2", "1"]]


def test_recorder_stops_when_a_limit_picks_other_rows():
    sql = "SELECT id FROM t LIMIT 2"
    items = sf.parse(f"query u\n{sql}\n", "l.test")
    run = _fake_run({sql: ([INT4], [["1"], ["2"]])})
    with pytest.raises(rec.Stop, match=r"l\.test:1: the answer changes .* so its LIMIT or OFFSET picks rows the query doesn't fix"):
        rec.record_items(run, items, "l.test", _fake_run({sql: ([INT4], [["12"], ["11"]])}))
    # An unordered block compares as a multiset: the same rows in another order pass.
    out = rec.record_items(run, items, "l.test", _fake_run({sql: ([INT4], [["2"], ["1"]])}))
    assert sf.cases_of(out)[0].rows == [["1"], ["2"]]


def test_recorder_reruns_only_blocks_whose_rows_depend_on_storage_order():
    text = ("query u\nSELECT k FROM t\n\nerror 42703\nSELECT zz FROM t\n\nquery u paged\nSELECT k FROM t OFFSET 1\n\n"
            "query o\nSELECT k FROM t ORDER BY k\n")
    items = sf.parse(text, "s.test")
    answers = {"SELECT k FROM t": ([INT4], [["1"]]), "SELECT k FROM t OFFSET 1": ([INT4], [["2"]]), "SELECT k FROM t ORDER BY k": ([INT4], [["1"]])}
    asked = []

    def flipped(sql):
        asked.append(sql)
        return answers[sql]

    rec.record_items(_fake_run(answers, {"SELECT zz FROM t": "42703"}), items, "s.test", flipped)
    assert asked == ["SELECT k FROM t OFFSET 1", "SELECT k FROM t ORDER BY k"]
    assert [rec.order_sensitive(c) for c in sf.cases_of(items)] == [False, False, True, True]


def test_recorder_reruns_distinct_on_blocks_and_stops_when_they_keep_other_rows():
    sql = "SELECT DISTINCT ON (k) k, id FROM t"
    items = sf.parse(f"query u\n{sql}\n\nquery u\nSELECT DISTINCT k FROM t\n", "d.test")
    assert [rec.order_sensitive(c) for c in sf.cases_of(items)] == [True, False]
    run = _fake_run({sql: ([INT4, INT4], [["1", "1"]]), "SELECT DISTINCT k FROM t": ([INT4], [["1"]])})
    with pytest.raises(rec.Stop, match=r"d\.test:1: the answer changes .* so its DISTINCT ON keeps rows the query doesn't fix"):
        rec.record_items(run, items, "d.test", _fake_run({sql: ([INT4, INT4], [["1", "2"]])}))
    # Lower case and a line break between the words count too.
    assert rec.order_sensitive(sf.cases_of(sf.parse("query u\nselect distinct\non (k) k from t\n", "e.test"))[0])


TIED = r"the answer changes when the tables' rows come in reverse order, so its window's order leaves ties that decide the answer"


def test_recorder_stops_when_a_windows_ties_decide_the_answer():
    # Rows 1 and 2 tie on k, so which is numbered first is the storage order's choice.
    tied = ([INT4, INT8], [["1", "1"], ["2", "2"]])
    other = ([INT4, INT8], [["1", "2"], ["2", "1"]])
    blocks = [("u", "SELECT id, row_number() OVER (ORDER BY k) FROM t"), ("o", "SELECT id, row_number() OVER (ORDER BY k) FROM t ORDER BY id"),
              ("u", "select id, rank() over w from t window w as (order by k)"), ("o", "SELECT id, lag(id)\nOVER w AS r FROM t WINDOW w AS (ORDER BY k) ORDER BY id LIMIT 2")]
    for order, sql in blocks:
        items = sf.parse(f"query {order} ties\n{sql}\n", "w.test")
        with pytest.raises(rec.Stop, match=rf"w\.test:1 \(ties\): {TIED}"):
            rec.record_items(_fake_run({sql: tied}), items, "w.test", _fake_run({sql: other}))


def test_recorder_takes_a_window_whose_answer_has_no_ties():
    sql = "SELECT id, row_number() OVER (ORDER BY id) FROM t"
    rows = ([INT4, INT8], [["1", "1"], ["2", "2"]])
    items = sf.parse(f"query u\n{sql}\n", "w.test")
    assert rec.order_sensitive(sf.cases_of(items)[0])
    # Reversed tables may hand the same rows up in another order.
    out = rec.record_items(_fake_run({sql: rows}), items, "w.test", _fake_run({sql: ([INT4, INT8], [["2", "2"], ["1", "1"]])}))
    assert sf.cases_of(out)[0].rows == [["1", "1"], ["2", "2"]]

    # An ordered block whose rows only trade places blames its own ORDER BY.
    sql = "SELECT id, rank() OVER (ORDER BY id) FROM t ORDER BY k"
    items = sf.parse(f"query o\n{sql}\n", "w.test")
    with pytest.raises(rec.Stop, match="so its ORDER BY isn't a total order"):
        rec.record_items(_fake_run({sql: rows}), items, "w.test", _fake_run({sql: ([INT4, INT8], [["2", "2"], ["1", "1"]])}))


# Rows of one key, their ids 1, 2 and 3 in storage order: nth_value(id, 2) is the middle one's.
def _middle_of(tables) -> tuple:
    ids = [r[0] for t in tables if t.name == "t" for r in t.rows]
    return [INT4], [[ids[1]]] * 3


def test_a_tie_that_reads_the_same_both_ways_stops_on_a_shuffled_table():
    sql = "SELECT nth_value(id, 2) OVER (PARTITION BY k ORDER BY k) FROM t"
    items = sf.parse(f"query u middle\n{sql}\n", "w.test")
    tables = [rec.nc.cases.Table("t", "fixture", [], [("1", "7"), ("2", "7"), ("3", "7")])]
    run = _fake_run({sql: _middle_of(tables)})
    reversed_run = _fake_run({sql: _middle_of(rec.reversed_fixtures(tables))})
    # Backwards the middle row is still the second, so the reversed tables alone let it through.
    rec.record_items(run, items, "w.test", reversed_run)
    shuffled = [_fake_run({sql: _middle_of(rec.shuffled_fixtures(tables, n))}) for n in range(1, rec.SHUFFLES + 1)]
    with pytest.raises(rec.Stop, match=r"w\.test:1 \(middle\): the answer changes when the tables' rows come in a random order, so its window's order leaves ties"):
        rec.record_items(run, items, "w.test", reversed_run, shuffled)


def test_shuffled_tables_keep_their_rows_and_repeat():
    tables = rec.read_fixtures()
    for n in range(1, rec.SHUFFLES + 1):
        shuffled = rec.shuffled_fixtures(tables, n)
        assert [sorted(map(str, t.rows)) for t in shuffled] == [sorted(map(str, t.rows)) for t in tables]
        assert [t.rows for t in shuffled] == [t.rows for t in rec.shuffled_fixtures(tables, n)]
        assert any(a.rows != b.rows and a.rows != list(reversed(b.rows)) for a, b in zip(shuffled, tables))


def test_an_outer_order_that_isnt_total_stops_when_its_outputs_break_the_ties():
    # The window hands its rows on by id, so rows that tie on k keep that order in every table.
    sql = "SELECT k, rank() OVER (ORDER BY id) FROM t ORDER BY k"
    items = sf.parse(f"query o\n{sql}\n", "w.test")
    rows = ([INT4, INT8], [["7", "1"], ["7", "2"]])
    rising, falling = f"{sql}, 1, 2", f"{sql}, 1 DESC, 2 DESC"
    same = _fake_run({sql: rows})
    with pytest.raises(rec.Stop, match=r"w\.test:1: the answer changes when its outputs break its ORDER BY's ties, so its ORDER BY isn't a total order"):
        rec.record_items(_fake_run({sql: rows, rising: rows, falling: ([INT4, INT8], [["7", "2"], ["7", "1"]])}), items, "w.test", same, [same])

    # With no ties both answers are the block's own, and rows alike in every output may trade places.
    out = rec.record_items(_fake_run({sql: rows, rising: rows, falling: rows}), items, "w.test", same, [same])
    assert sf.cases_of(out)[0].rows == [["7", "1"], ["7", "2"]]


RANKED = "SELECT k, rank() OVER (ORDER BY id) FROM t"


# Answers sql one way, and other once a query's outputs are added to its keys, falling.
def _tied(sql: str, answer, other):
    return lambda asked: answer if asked == sql or not asked.rstrip().endswith(("2 DESC", "2 DESC LIMIT 1")) else other


@pytest.mark.parametrize("kind, sql, why", [
    ("o", f"({RANKED} ORDER BY k)", "its ORDER BY isn't a total order"),
    ("o", f"(({RANKED} ORDER BY k));", "its ORDER BY isn't a total order"),
    ("u", f"{RANKED} ORDER BY k LIMIT 1", "its LIMIT or OFFSET picks rows the query doesn't fix"),
    ("u", f"({RANKED} LIMIT 1)", "its LIMIT or OFFSET picks rows the query doesn't fix"),
    ("u", f"SELECT DISTINCT ON (k){RANKED[6:]} ORDER BY k", "its DISTINCT ON keeps rows the query doesn't fix"),
    ("u", f"SELECT DISTINCT ON (k){RANKED[6:]}", "its DISTINCT ON keeps rows the query doesn't fix"),
])
def test_every_tie_at_the_top_that_decides_the_answer_stops(kind, sql, why):
    rows = ([INT4, INT8], [["7", "1"]])
    run = _tied(sql, rows, ([INT4, INT8], [["7", "2"]]))
    same = lambda _: rows
    items = sf.parse(f"query {kind}\n{sql}\n", "w.test")
    with pytest.raises(rec.Stop, match=rf"w\.test:1: the answer changes when its outputs break its ORDER BY's ties, so {why}"):
        rec.record_items(run, items, "w.test", same, [same])
    # The same answer both ways: nothing was tied.
    assert sf.cases_of(rec.record_items(same, items, "w.test", same, [same]))[0].rows == [["7", "1"]]


def test_a_blocks_outputs_go_after_its_own_sort_keys():
    window = "SELECT id, rank() OVER (ORDER BY k) AS r FROM t"
    assert rec.tie_broken(f"{window} ORDER BY id", 2, False) == f"{window} ORDER BY id, 1, 2"
    assert rec.tie_broken(f"{window} ORDER BY r DESC\nLIMIT 2 OFFSET 1;", 2, True) == f"{window} ORDER BY r DESC, 1 DESC, 2 DESC LIMIT 2 OFFSET 1"
    assert rec.tie_broken(f"{window} WINDOW w AS (ORDER BY id) ORDER BY CASE WHEN id = 1 THEN ' LIMIT ' END;", 1, False).endswith("' LIMIT ' END, 1")
    # Brackets around the whole query come off; those of a set operation's branches stay.
    assert rec.tie_broken(f"(({window} ORDER BY id) );", 2, False) == f"{window} ORDER BY id, 1, 2"
    assert rec.tie_broken(f"({window}) UNION ALL ({window}) ORDER BY 1", 2, True) == f"({window}) UNION ALL ({window}) ORDER BY 1, 1 DESC, 2 DESC"
    # Paging with no order gets one, so LIMIT 0 and a LIMIT over everything give the same both ways.
    assert rec.tie_broken(f"{window} LIMIT 0", 2, False) == f"{window} ORDER BY 1, 2 LIMIT 0"
    # DISTINCT ON's own list goes first, as Postgres wants its keys.
    assert rec.tie_broken(f"SELECT DISTINCT ON (k, (id + 1)) k, {window[7:]}", 3, False) == f"SELECT DISTINCT ON (k, (id + 1)) k, {window[7:]} ORDER BY k, (id + 1), 1, 2, 3"
    assert rec.tie_broken(f"SELECT DISTINCT ON (k) {window[7:]} ORDER BY k, id LIMIT 3", 2, True) == f"SELECT DISTINCT ON (k) {window[7:]} ORDER BY k, id, k, 1 DESC, 2 DESC LIMIT 3"


def test_a_comment_hides_neither_a_tie_nor_the_keys_that_break_it():
    # The keys go after the query's own, never into a comment behind them.
    assert rec.tie_broken(f"{RANKED} ORDER BY k -- id", 2, False) == f"{RANKED} ORDER BY k, 1, 2"
    assert " ".join(rec.tie_broken(f"{RANKED} ORDER BY k -- by key\nLIMIT 1 -- one", 2, True).split()) == f"{RANKED} ORDER BY k, 1 DESC, 2 DESC LIMIT 1"
    assert " ".join(rec.tie_broken(f"({RANKED} -- ORDER BY k\n) -- LIMIT 2", 2, False).split()) == f"{RANKED} ORDER BY 1, 2"
    # A -- inside a string is text, and a quote in a comment opens no string.
    assert rec.tie_broken(f"{RANKED} WHERE name <> '-- LIMIT 1' ORDER BY k", 1, False) == f"{RANKED} WHERE name <> '-- LIMIT 1' ORDER BY k, 1"
    assert " ".join(rec.tie_broken(f"{RANKED} -- it's by k\nORDER BY k -- can't tie", 1, False).split()) == f"{RANKED} ORDER BY k, 1"
    assert rec.has_window("SELECT id -- don't\n, rank() OVER () FROM t -- it's one")
    assert not rec.has_window("SELECT id FROM t -- OVER here")

    rows = ([INT4, INT8], [["7", "1"]])
    same = lambda _: rows
    # Only the run with the outputs added answers another way, so they must reach Postgres.
    for sql in (f"{RANKED} ORDER BY k -- id", f"{RANKED} -- first by k's order\nORDER BY k -- isn't total"):
        items = sf.parse(f"query o\n{sql}\n", "w.test")
        run = lambda asked: ([INT4, INT8], [["7", "2"]]) if rec.without_comments(asked).endswith("2 DESC") else rows
        with pytest.raises(rec.Stop, match="so its ORDER BY isn't a total order"):
            rec.record_items(run, items, "w.test", same, [same])
    # An ORDER BY that's only in a comment orders nothing.
    with pytest.raises(rec.Stop, match="a 'query o' block needs an ORDER BY"):
        rec.record_items(same, sf.parse(f"query o\n{RANKED} -- ORDER BY k\n", "w.test"), "w.test", same, [same])


def test_a_query_whose_ties_cant_be_broken_stops():
    # Brackets that don't match hide where the outermost level ends.
    with pytest.raises(rec.Stop, match="can't find where its outermost level ends"):
        rec.tie_broken(f"({RANKED} ORDER BY k", 2, False)
    # Postgres refusing the query with the outputs added stops the block too.
    rows = ([INT4, INT8], [["7", "1"]])
    items = sf.parse(f"query o\n{RANKED} ORDER BY k\n", "w.test")
    same = lambda _: rows
    with pytest.raises(rec.Stop, match=r"w\.test:1: with its outputs added to its ORDER BY Postgres gave no answer"):
        rec.record_items(_fake_run({f"{RANKED} ORDER BY k": rows}, {f"{RANKED} ORDER BY k, 1, 2": "42P10"}), items, "w.test", same, [same])


def test_unordered_blocks_with_no_paging_at_the_top_are_left_alone():
    asked = []

    def run(sql):
        asked.append(sql)
        return [INT4, INT8], [["7", "1"]]

    for sql in (RANKED, f"{RANKED} ORDER BY k", f"SELECT * FROM ({RANKED} ORDER BY k LIMIT 1) x", f"{RANKED} WHERE name = ' LIMIT '"):
        asked.clear()
        rec.record_items(run, sf.parse(f"query u\n{sql}\n", "w.test"), "w.test", run, [run])
        assert set(asked) == {sql}, sql


def test_recorder_reruns_blocks_with_a_window_only():
    sensitive = {"SELECT id, count(*) OVER () FROM t": True, "SELECT id FROM t WINDOW w AS (ORDER BY k)": True, "SELECT 'over the moon' FROM t": False,
                 "SELECT id FROM t WHERE name = 'a window'": False, "SELECT overt, windows FROM t": False}
    for sql, expected in sensitive.items():
        assert rec.order_sensitive(sf.cases_of(sf.parse(f"query u\n{sql}\n", "w.test"))[0]) is expected, sql


def test_recorder_stops_when_the_reversed_tables_refuse_a_block():
    sql = "SELECT id FROM t ORDER BY id"
    items = sf.parse(f"query o\n{sql}\n", "x.test")
    with pytest.raises(rec.Stop, match=r"x\.test:1: over the tables in reverse row order Postgres gave no answer"):
        rec.record_items(_fake_run({sql: ([INT4], [["1"]])}), items, "x.test", _fake_run({}, {sql: "XX000"}))


def test_record_loads_a_second_database_in_reverse_row_order(monkeypatch, tmp_path):
    from contextlib import contextmanager

    loaded = {}
    asked = {}

    @contextmanager
    def scratch(port, name, tables):
        loaded[name] = tables
        asked[name] = []
        rows = {t.name: t.rows for t in tables}

        def run(sql):
            asked[name].append(sql)
            return [INT4], [[str(len(rows["t"]))], [rows["t"][0][0]]]

        yield run

    monkeypatch.setattr(rec.nc, "scratch_runner", scratch)
    path = tmp_path / "a.test"
    path.write_text("query o\nSELECT id FROM t ORDER BY id\n")
    # The fake answers with the first row's id, so the reversed tables give another answer.
    with pytest.raises(rec.Stop, match="rows come in reverse order"):
        rec.record(5434, [path])
    plain, flipped = sorted(loaded, key=len)
    assert flipped == plain + "_reversed"
    assert [t.rows for t in loaded[flipped]] == [list(reversed(t.rows)) for t in loaded[plain]]
    # Hash aggregates go off only in the reversed database,
    # so a tie behind GROUP BY can move.
    assert asked[flipped][0] == "SELECT set_config('enable_hashagg', 'off', false)"
    assert not any("enable_hashagg" in sql for sql in asked[plain])

    # A window block brings the shuffled ones, which run it and no other block.
    loaded.clear()
    path.write_text("query u\nSELECT id FROM t LIMIT 1\n\nquery u\nSELECT rank() OVER () FROM t\n")
    monkeypatch.setattr(rec, "check_row_order", lambda *args: None)
    rec.record(5434, [path])
    shuffled = [name for name in loaded if "_shuffled" in name]
    assert len(loaded) == 2 + rec.SHUFFLES and len(shuffled) == rec.SHUFFLES
    assert [t.rows for t in loaded[shuffled[0]]] == [t.rows for t in rec.shuffled_fixtures(loaded[min(loaded, key=len)], 1)]
    assert all(asked[name] == ["SELECT set_config('enable_hashagg', 'off', false)"] for name in shuffled)


TPCH_TABLES = ["region", "nation", "part", "supplier", "customer", "orders", "lineitem"]


def test_a_tables_line_names_the_tables_a_file_runs_over():
    text = "# Over TPC-H.\ntables tpch_sf0.01\n\nquery u\nSELECT 1 FROM customer\n---- 1\n1\n"
    items = sf.parse(text, "q.test")
    assert sf.render(items) == text
    assert sf.tables_of(items) == "tpch_sf0.01"
    assert sf.cases_of(items)[0].line == 4
    # Right before the first block works too, and with none it's the fixtures.
    assert sf.tables_of(sf.parse("tables tpch_sf0.01\nquery u\nSELECT 1 FROM customer\n")) == "tpch_sf0.01"
    assert sf.tables_of(sf.parse("tables fixtures\n\nquery u\nSELECT 1 FROM t\n")) == "fixtures"
    assert sf.tables_of(sf.parse(SAMPLE)) == "fixtures"
    assert sf.TABLE_SETS == ("fixtures", "doubles", "tpch_sf0.01", "tpch_sf0.01_all")
    assert sf.tables_of(sf.parse("tables tpch_sf0.01_all\n\nquery u\nSELECT 1 FROM partsupp\n")) == "tpch_sf0.01_all"


# Two rows per TPC-H table: integers, money, dates and text where the baseline puts them.
def _tiny_tpch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for table in TPCH_TABLES:
        lines = []
        for n in (1, 2):
            values = {"INTEGER": str(n), "DECIMAL(15,2)": f"{n}.50", "DATE": f"199{n}-01-02"}
            fields = [values.get(kind, f"{name} {n}") for name, kind in rec.tpch_common.typed_schema(table)]
            lines.append("|".join(fields) + "|\n")
        (directory / f"{table}.tbl").write_text("".join(lines))


def test_tpch_tables_take_the_postgres_baselines_types(tmp_path):
    _tiny_tpch(tmp_path)
    tables = rec.read_tpch_tables(tmp_path)
    assert [t.name for t in tables] == TPCH_TABLES
    types = {c.name: c.type for t in tables for c in t.columns}
    assert types["c_custkey"] == types["o_custkey"] == types["l_linenumber"] == "INTEGER"
    assert types["o_totalprice"] == types["l_quantity"] == types["c_acctbal"] == "NUMERIC(15,2)"
    assert types["o_orderdate"] == types["l_shipdate"] == types["l_receiptdate"] == "DATE"
    assert types["o_comment"] == types["c_name"] == types["l_returnflag"] == "VARCHAR"
    assert {rec.nc.pg_type(t) for t in types.values()} == {"integer", "numeric(15,2)", "date", "varchar"}
    # NOT NULL everywhere, as the engine's TPC-H schemas are.
    assert not any(c.nullable for t in tables for c in t.columns)
    # Rows stay text, and what COPY gets back is the .tbl file, byte for byte.
    orders = tables[TPCH_TABLES.index("orders")]
    assert orders.rows[0][:5] == ("1", "1", "o_orderstatus 1", "1.50", "1991-01-02")
    for table in tables:
        assert rec.nc.cases.tbl_text(table) == (tmp_path / f"{table.name}.tbl").read_text(), table.name


# partsupp's two rows: integer keys and quantity, money, a comment.
def _tiny_partsupp(directory: Path) -> None:
    (directory / "partsupp.tbl").write_text("1|1|10|1.50|ps one|\n2|1|20|2.50|ps two|\n")


def test_all_tpch_tables_add_partsupp(tmp_path):
    _tiny_tpch(tmp_path)
    _tiny_partsupp(tmp_path)
    seven = rec.read_tpch_tables(tmp_path)
    eight = rec.read_tpch_tables(tmp_path, with_partsupp=True)
    assert [t.name for t in eight] == TPCH_TABLES + ["partsupp"]
    assert [t.name for t in seven] == TPCH_TABLES
    partsupp = eight[-1]
    assert [(c.name, c.type, c.nullable) for c in partsupp.columns] == [
        ("ps_partkey", "INTEGER", False), ("ps_suppkey", "INTEGER", False), ("ps_availqty", "INTEGER", False),
        ("ps_supplycost", "NUMERIC(15,2)", False), ("ps_comment", "VARCHAR", False)]
    assert partsupp.rows == [("1", "1", "10", "1.50", "ps one"), ("2", "1", "20", "2.50", "ps two")]
    # Each set by its name: the 7 stay 7, so files over them never see partsupp.
    monkey_dir = rec.TPCH_DIR
    try:
        rec.TPCH_DIR = tmp_path
        assert [t.name for t in rec.read_tables("tpch_sf0.01")] == TPCH_TABLES
        assert [t.name for t in rec.read_tables("tpch_sf0.01_all")] == TPCH_TABLES + ["partsupp"]
    finally:
        rec.TPCH_DIR = monkey_dir
    assert rec.DATABASE_SUFFIX == {"fixtures": "", "doubles": "_doubles", "tpch_sf0.01": "_tpch", "tpch_sf0.01_all": "_tpch_all"}
    # Without partsupp's file the 7 still read, and all 8 stop on it.
    _tiny_tpch(tmp_path / "seven")
    assert len(rec.read_tpch_tables(tmp_path / "seven")) == 7
    with pytest.raises(rec.Stop, match=r"partsupp\.tbl isn't there"):
        rec.read_tpch_tables(tmp_path / "seven", with_partsupp=True)


def test_tpch_tables_stop_without_the_data(tmp_path):
    with pytest.raises(rec.Stop, match=r"region\.tbl.*bash bench/tpch/generate_tpch_data\.sh"):
        rec.read_tpch_tables(tmp_path)


@pytest.mark.parametrize("row, why", [
    ("1|ASIA|", "2 fields"),
    ("1|AS\\IA|a comment|", "backslash"),
])
def test_tpch_tables_refuse_rows_copy_would_misread(tmp_path, row, why):
    _tiny_tpch(tmp_path)
    (tmp_path / "region.tbl").write_text(row + "\n")
    with pytest.raises(rec.Stop, match=why):
        rec.read_tpch_tables(tmp_path)


def test_record_runs_each_file_over_its_own_tables(monkeypatch, tmp_path):
    from contextlib import contextmanager

    loaded = {}
    asked = {}

    @contextmanager
    def scratch(port, name, tables):
        loaded[name] = tables
        asked[name] = []

        def run(sql):
            asked[name].append(sql)
            return [INT4], [[str(len(tables))]]

        yield run

    monkeypatch.setattr(rec.nc, "scratch_runner", scratch)
    _tiny_tpch(tmp_path / "tpch")
    monkeypatch.setattr(rec, "TPCH_DIR", tmp_path / "tpch")
    fixtures_file, tpch_file = tmp_path / "a.test", tmp_path / "q13.test"
    fixtures_file.write_text("query o\nSELECT k FROM t ORDER BY k\n")
    tpch_file.write_text("tables tpch_sf0.01\n\nquery o\nSELECT c_custkey FROM customer ORDER BY 1\n")

    recorded = rec.record(5434, [tpch_file, fixtures_file])
    # In the order given, each over its own tables: 7 TPC-H tables, 6 fixtures.
    assert [path for path, _ in recorded] == [tpch_file, fixtures_file]
    assert [sf.cases_of(items)[0].rows for _, items in recorded] == [[["7"]], [["6"]]]
    pid = os.getpid()
    plain, flipped, tpch, tpch_flipped = (f"sql_check_{pid}", f"sql_check_{pid}_reversed", f"sql_check_{pid}_tpch", f"sql_check_{pid}_tpch_reversed")
    assert set(loaded) == {plain, flipped, tpch, tpch_flipped}
    assert [t.name for t in loaded[tpch]] == TPCH_TABLES
    assert [t.name for t in loaded[plain]] == [t.name for t in rec.read_fixtures(FIXTURES)]
    # The reversed check reverses the TPC-H tables' rows too, with hash aggregates off.
    assert [t.rows for t in loaded[tpch_flipped]] == [list(reversed(t.rows)) for t in loaded[tpch]]
    assert asked[tpch] == [rec.TPCH_STATEMENT_TIMEOUT, "SELECT c_custkey FROM customer ORDER BY 1"]
    assert asked[tpch_flipped] == [rec.TPCH_STATEMENT_TIMEOUT, rec.NO_HASH_AGGREGATES, "SELECT c_custkey FROM customer ORDER BY 1"]
    assert asked[plain] == ["SELECT k FROM t ORDER BY k"]

    # Files over the fixtures alone load no TPC-H table, and need no TPC-H data.
    loaded.clear()
    monkeypatch.setattr(rec, "TPCH_DIR", tmp_path / "none")
    rec.record(5434, [fixtures_file])
    assert set(loaded) == {plain, flipped}


def test_tpch_files_get_a_longer_statement_timeout(monkeypatch, tmp_path):
    from contextlib import contextmanager

    asked = {}

    @contextmanager
    def scratch(port, name, tables):
        asked[name] = []

        def run(sql):
            asked[name].append(sql)
            return [INT4], [["1"]]

        yield run

    monkeypatch.setattr(rec.nc, "scratch_runner", scratch)
    _tiny_tpch(tmp_path / "tpch")
    _tiny_partsupp(tmp_path / "tpch")
    monkeypatch.setattr(rec, "TPCH_DIR", tmp_path / "tpch")
    files = {"fixtures": "", "tpch_sf0.01": "tables tpch_sf0.01\n\n", "tpch_sf0.01_all": "tables tpch_sf0.01_all\n\n"}
    paths = []
    for name, header in files.items():
        paths.append(tmp_path / f"{name}.test")
        paths[-1].write_text(f"{header}query o\nSELECT 1 ORDER BY 1\n")
    rec.record(5434, paths)

    # Two minutes a statement, set before any block in both of a TPC-H set's databases;
    # the fixtures keep the shared 20 s.
    assert "'statement_timeout', '120s'" in rec.TPCH_STATEMENT_TIMEOUT
    assert set(rec.SESSION_SETTINGS) == set(sf.TABLE_SETS)
    pid = os.getpid()
    for suffix in ("_tpch", "_tpch_all"):
        assert asked[f"sql_check_{pid}{suffix}"][0] == rec.TPCH_STATEMENT_TIMEOUT
        assert asked[f"sql_check_{pid}{suffix}_reversed"][:2] == [rec.TPCH_STATEMENT_TIMEOUT, rec.NO_HASH_AGGREGATES]
    for name in (f"sql_check_{pid}", f"sql_check_{pid}_reversed"):
        assert not any("statement_timeout" in sql for sql in asked[name])
    # The reversed check still reruns the ordered block in every set.
    assert all(asked[name][-1] == "SELECT 1 ORDER BY 1" for name in asked)
    assert len(asked) == 6
