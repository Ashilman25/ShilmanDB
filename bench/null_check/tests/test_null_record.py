"""Tests for bench/null_check/record_postgres.py, without a Postgres server."""
from __future__ import annotations

import importlib.util
import itertools
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parents[1]
DATA = REPO / "test" / "integration" / "data" / "null_oracle"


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
rec = _load("nc_record_postgres", "record_postgres.py")

INT4, BOOL, FLOAT8, NUMERIC, DATE, TEXT = 23, 16, 701, 1700, 1082, 25


def test_csv_round_trips_nulls_and_empty_strings():
    rows = [["1", None, ""], ["", "", None], [None, None, None]]
    text = rec.answer_text(rows)
    assert text == "1|\\N|\n||\\N\n\\N|\\N|\\N\n"
    assert rec.read_answer(text) == rows
    assert rec.answer_text([[""]]) == "\n"
    assert rec.read_answer("\n") == [[""]]
    assert rec.answer_text([]) == ""
    assert rec.read_answer("") == []
    assert rec.read_answer("\\N\n") == [[None]]
    with pytest.raises(ValueError):
        rec.read_answer("1|2")  # no final newline


def test_cells_follow_the_answer_formats():
    assert rec.format_cell(None, INT4) is None
    assert rec.format_cell("t", BOOL) == "1"
    assert rec.format_cell("f", BOOL) == "0"
    assert rec.format_cell("-7", INT4) == "-7"
    assert rec.format_cell("15.50", NUMERIC) == "15.50"
    assert rec.format_cell("35.0000000000000000", NUMERIC) == "35.0000000000000000"
    assert rec.format_cell("2024-02-29", DATE) == "2024-02-29"
    assert rec.format_cell("", TEXT) == ""
    # Doubles carry 17 significant digits, so only the relative rule can pass them.
    assert rec.format_cell("1.5", FLOAT8) == "1.5000000000000000"
    assert rec.format_cell("0.1", FLOAT8) == "0.10000000000000001"
    assert float(rec.format_cell("1e+20", FLOAT8)) == 1e20
    with pytest.raises(ValueError):
        rec.format_cell("a|b", TEXT)
    with pytest.raises(ValueError):
        rec.format_cell("x", 600)  # a type the oracle doesn't know


def test_answer_rows_sort_only_when_unordered():
    raw = [["2", None], ["1", "b"], ["1", None]]
    assert rec.answer_rows(raw, [INT4, TEXT], ordered=True) == [["2", None], ["1", "b"], ["1", None]]
    assert rec.answer_rows(raw, [INT4, TEXT], ordered=False) == sorted([["2", None], ["1", "b"], ["1", None]],
                                                                      key=lambda r: rec.answer_text([r]))


def test_query_lines_carry_flags():
    assert rec.flags_for("SELECT a FROM t ORDER BY a", False) == "o"
    assert rec.flags_for("SELECT a FROM t", False) == "u"
    assert rec.flags_for("SELECT a FROM t", True) == "ue"
    assert rec.query_line("h001", "o", "SELECT a FROM t ORDER BY a") == "h001|o|SELECT a FROM t ORDER BY a"


# A stand-in for Postgres: refuses the SQL in refuse, answers one row elsewhere.
def _fake_run(refuse):
    def run(sql):
        if sql in refuse:
            raise rec.Refused("refused on purpose")
        return [INT4], [["1"]]
    return run


def test_collect_drops_refused_generated_queries():
    stream = list(itertools.islice(gen.query_stream(1), 410))
    left = list(itertools.islice(gen.left_query_stream(2), 60))
    refuse = {stream[3], stream[10], left[5]}
    dropped = []
    answers = rec.collect(_fake_run(refuse | {c.sql for c in cases.CASES if c.error}), seed=1, count=400, dropped=dropped,
                          left_seed=2, left_count=50)
    assert dropped == [stream[3], stream[10], left[5]]
    generated = [a for a in answers if a.id.startswith("g")]
    assert [a.id for a in generated] == [f"g{i:03d}" for i in range(1, 451)]
    assert [a.sql for a in generated[:400]] == [s for s in stream[:402] if s not in refuse]
    assert [a.sql for a in generated[400:]] == [s for s in left[:51] if s not in refuse]
    assert all("e" not in a.flags and a.rows is not None for a in generated)

    hand = [a for a in answers if a.id.startswith("h")]
    assert [a.id for a in hand] == [c.id for c in cases.CASES]
    for answer, case in zip(hand, cases.CASES):
        assert ("e" in answer.flags) == case.error
        assert (answer.rows is None) == case.error

    # The first set, then the LEFT set, so the files only grow.
    first, second = len(cases.FIRST_CASES), len(cases.LEFT_CASES)
    assert [a.id for a in answers[:first]] == [c.id for c in cases.FIRST_CASES]
    assert answers[first].id == "g001" and answers[first + 399].id == "g400"
    assert [a.id for a in answers[first + 400:first + 400 + second]] == [c.id for c in cases.LEFT_CASES]
    assert answers[first + 400 + second].id == "g401"


def test_collect_stops_after_a_run_of_refusals():
    stream = list(itertools.islice(gen.query_stream(1), 500))
    errors = {c.sql for c in cases.CASES if c.error}
    run_of = rec.MAX_STRAIGHT_REFUSALS
    with pytest.raises(RuntimeError, match="in a row"):
        rec.collect(_fake_run(errors | set(stream[5:5 + run_of])), seed=1, count=400, left_count=5)

    # One short of the limit goes on, and an answer starts the count again.
    one_short = set(stream[5:5 + run_of - 1]) | set(stream[5 + run_of:5 + 2 * run_of - 1])
    dropped = []
    answers = rec.collect(_fake_run(errors | one_short), seed=1, count=400, dropped=dropped, left_count=5)
    assert len(dropped) == 2 * (run_of - 1)
    assert sum(a.id.startswith("g") for a in answers) == 405

    # The LEFT stream stops the same way.
    left = list(itertools.islice(gen.left_query_stream(2), 100))
    with pytest.raises(RuntimeError, match="in a row"):
        rec.collect(_fake_run(errors | set(left[2:2 + run_of])), seed=1, count=5, left_count=50)


# A stand-in for psycopg: its error classes, as the recorder catches them.
def _fake_psycopg():
    class Error(Exception):
        pass

    class OperationalError(Error):
        pass

    class QueryCanceled(OperationalError):
        pass

    return types.SimpleNamespace(Error=Error, OperationalError=OperationalError, errors=types.SimpleNamespace(QueryCanceled=QueryCanceled))


# A connection whose every execute raises error.
class _FailingConnection:
    def __init__(self, error):
        self.error = error

    def execute(self, sql):
        raise self.error


def test_lost_connections_and_timeouts_are_not_refusals(monkeypatch):
    fake = _fake_psycopg()
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    with pytest.raises(fake.OperationalError):
        rec._runner(_FailingConnection(fake.OperationalError("server closed the connection")))("SELECT 1")
    with pytest.raises(fake.errors.QueryCanceled):
        rec._runner(_FailingConnection(fake.errors.QueryCanceled("statement timeout")))("SELECT 1")
    with pytest.raises(rec.Refused, match="no such column"):
        rec._runner(_FailingConnection(fake.Error("no such column\nLINE 1")))("SELECT 1")


def test_missing_psycopg_says_how_to_start_the_server(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "psycopg", None)  # import psycopg raises ImportError
    assert rec.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert rec.START_COMMAND in out
    assert "psycopg" in out


def test_collect_stops_on_an_unexpected_hand_written_answer():
    ok = cases.CASES[0]
    with pytest.raises(RuntimeError, match=ok.id):
        rec.collect(_fake_run({ok.sql}), seed=1, count=5, left_count=5)
    if any(c.error for c in cases.CASES):
        with pytest.raises(RuntimeError, match="answered"):
            rec.collect(_fake_run(set()), seed=1, count=5, left_count=5)

    # A LEFT case is held to the same rule.
    left_case = cases.LEFT_CASES[0]
    errors = {c.sql for c in cases.CASES if c.error}
    with pytest.raises(RuntimeError, match=left_case.id):
        rec.collect(_fake_run(errors | {left_case.sql}), seed=1, count=5, left_count=5)


def test_written_oracle_diffs_against_itself(tmp_path):
    answers = rec.collect(_fake_run({c.sql for c in cases.CASES if c.error}), seed=1, count=20, left_count=20)
    a, b = tmp_path / "a", tmp_path / "b"
    rec.write_oracle(a, answers)
    rec.write_oracle(b, answers)
    assert rec.diff_dirs(a, b) == []
    assert (a / "queries.txt").read_text().count("\n") == len(answers)
    assert sorted(p.stem for p in (a / "expected").iterdir()) == sorted(x.id for x in answers if x.rows is not None)

    (b / "queries.txt").write_text("changed\n")
    (b / "expected" / "g001.csv").unlink()
    (b / "expected" / "extra.csv").write_text("")
    assert len(rec.diff_dirs(a, b)) == 3


def test_committed_files_match_the_kit():
    assert (DATA / "schemas.txt").read_text() == "".join(line + "\n" for line in cases.schema_lines())
    for table in cases.TABLES:
        assert (DATA / f"{table.name}.tbl").read_text() == cases.tbl_text(table), table.name

    lines = (DATA / "queries.txt").read_text().splitlines()
    hand = [line for line in lines if line.startswith("h")]
    assert hand == [rec.query_line(c.id, rec.flags_for(c.sql, c.error), c.sql) for c in cases.CASES]

    # The first cases, g001-g400 from the first stream, the LEFT cases, then g401-g600 from the LEFT stream.
    first, second = len(cases.FIRST_CASES), len(cases.LEFT_CASES)
    ids = [line.split("|", 1)[0] for line in lines]
    assert ids == ([c.id for c in cases.FIRST_CASES] + [f"g{i:03d}" for i in range(1, 401)] + [c.id for c in cases.LEFT_CASES]
                   + [f"g{i:03d}" for i in range(401, 601)])
    generated = [line.split("|", 2) for line in lines if line.startswith("g")]
    for part, stream in ((generated[:400], itertools.islice(gen.query_stream(1), 1000)),
                         (generated[400:], itertools.islice(gen.left_query_stream(2), 1000))):
        for _, flags, sql in part:
            assert flags == rec.flags_for(sql, False)
            assert any(s == sql for s in stream), f"not from the generator: {sql}"
    assert first + second + 600 == len(lines)

    answered = {line.split("|", 1)[0] for line in lines if "e" not in line.split("|", 2)[1]}
    assert {p.stem for p in (DATA / "expected").iterdir()} == answered
