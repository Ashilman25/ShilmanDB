"""Tests for bench/tpch/record_tpch_answers.py: SQLite's answers to TPC-H's subquery queries."""
from __future__ import annotations

import csv
import importlib.util
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TPCH_DIR = HERE.parent
sys.path.insert(0, str(HERE))

from tpch_tiny_tables import write_tiny_tbl_files  # noqa: E402


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rta = _load("record_tpch_answers", TPCH_DIR / "record_tpch_answers.py")

NINE = ["Q2", "Q4", "Q11", "Q15", "Q16", "Q17", "Q18", "Q20", "Q21"]


# The 7 tiny tables plus two partsupp rows, as dbgen writes them.
def _tiny_eight(folder: Path) -> Path:
    write_tiny_tbl_files(folder)
    (folder / "partsupp.tbl").write_text("1|1|10|1.50|a comment|\n2|1|20|2.50|another|\n")
    return folder


def test_dates_rewritten_for_sqlite():
    sql = "SELECT 1 FROM orders WHERE o_orderdate >= DATE '1993-07-01'\n    AND o_orderdate < DATE '1993-10-01';"
    assert rta.for_sqlite(sql) == "SELECT 1 FROM orders WHERE o_orderdate >= '1993-07-01'\n    AND o_orderdate < '1993-10-01'"
    # Text that only looks like a date literal stays, and so does a query with none.
    assert rta.for_sqlite("SELECT 'DATE' FROM t") == "SELECT 'DATE' FROM t"
    assert rta.for_sqlite("SELECT updated FROM t;") == "SELECT updated FROM t"


def test_loads_all_eight_tables(tmp_path):
    folder = _tiny_eight(tmp_path / "data")
    with closing(sqlite3.connect(":memory:")) as conn:
        _check_eight(rta.load_tables(conn, folder), conn)


def _check_eight(counts, conn) -> None:
    assert list(counts) == ["region", "nation", "part", "supplier", "customer", "orders", "lineitem", "partsupp"]
    assert all(n == 2 for n in counts.values())
    # partsupp takes the runner's types: integer keys, money as REAL.
    assert conn.execute("SELECT typeof(ps_partkey), typeof(ps_availqty), typeof(ps_supplycost), typeof(ps_comment) FROM partsupp LIMIT 1").fetchone() == (
        "integer", "integer", "real", "text")
    assert conn.execute("SELECT sum(ps_supplycost * ps_availqty) FROM partsupp").fetchone() == (65.0,)


def test_loads_stop_without_partsupp(tmp_path):
    folder = write_tiny_tbl_files(tmp_path / "data")
    with closing(sqlite3.connect(":memory:")) as conn, pytest.raises(SystemExit, match="partsupp.tbl"):
        rta.load_tables(conn, folder)


def test_reads_the_nine_from_the_harness_file():
    queries = rta.read_queries()
    assert list(queries) == NINE
    assert "DATE '1993-07-01'" in queries["Q4"]
    assert queries["Q15"].startswith("WITH revenue AS (")
    assert all("CAST(" not in sql for sql in queries.values())


def test_like_is_case_sensitive_as_in_postgres():
    with closing(sqlite3.connect(":memory:")) as conn:
        rta.prepare(conn)
        assert conn.execute("SELECT 'Brass' LIKE '%BRASS', 'BRASS' LIKE '%BRASS'").fetchone() == (0, 1)


def test_writes_answers_in_the_tests_form(tmp_path):
    folder = _tiny_eight(tmp_path / "data")
    out = tmp_path / "answers"
    queries = {
        "Q2": "SELECT ps_partkey, ps_supplycost, NULL AS missing FROM partsupp WHERE ps_partkey >= 1 ORDER BY ps_partkey;",
        "Q4": "SELECT count(*) AS n FROM orders WHERE o_orderdate >= DATE '1995-02-01'",
    }
    written = rta.record(folder, out, queries)
    assert written == {"Q2": 2, "Q4": 1}
    text = (out / "Q2.csv").read_text()
    assert "\r" not in text
    rows = list(csv.reader(text.splitlines()))
    assert rows == [["ps_partkey", "ps_supplycost", "missing"], ["1", "1.5", "\\N"], ["2", "2.5", "\\N"]]
    # The date literal became text SQLite compares: one tiny order is in February 1995.
    assert list(csv.reader((out / "Q4.csv").read_text().splitlines())) == [["n"], ["1"]]


def test_cli_records_every_query(tmp_path, monkeypatch, capsys):
    folder = _tiny_eight(tmp_path / "data")
    out = tmp_path / "answers"
    monkeypatch.setattr(rta, "read_queries", lambda path=rta.HARNESS_FILE: {"Q17": "SELECT count(*) FROM partsupp"})
    assert rta.main(["--data-dir", str(folder), "--out", str(out)]) == 0
    assert (out / "Q17.csv").read_text() == "count(*)\n2\n"
    assert "Q17.csv: 1 rows" in capsys.readouterr().out
