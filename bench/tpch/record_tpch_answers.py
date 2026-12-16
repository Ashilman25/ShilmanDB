#!/usr/bin/env python3
#Records SQLite's answers to TPC-H's subquery queries for the C++ tests

from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Dict, Optional, Sequence

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HARNESS_FILE = REPO / "test" / "sql" / "tpch_subqueries.test"  # the nine texts live here, once
ANSWER_DIR = REPO / "test" / "integration" / "data" / "tpch_sqlite_sf0.01"
NULL_TEXT = "\\N"  # how tpch_sqlite_answers.hpp reads a NULL cell
DATE_LITERAL = re.compile(r"\bDATE '(\d{4}-\d{2}-\d{2})'")

# partsupp, which the benchmark never loads: SQLite's types as the runner gives the other 7.
PARTSUPP_SCHEMA = [
    ("ps_partkey", "INTEGER"),
    ("ps_suppkey", "INTEGER"),
    ("ps_availqty", "INTEGER"),
    ("ps_supplycost", "REAL"),
    ("ps_comment", "TEXT"),
]


# Loads a module by path under a fixed name; scripts and tests share it.
def _load(key: str, path: Path):
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


common = _load("baseline_common", HERE / "baseline_common.py")
sql_file = _load("sc_sql_file", REPO / "bench" / "sql_check" / "sql_file.py")


# Every table these queries read, in load order, with SQLite's column types.
def schemas() -> Dict[str, list]:
    out = {name: common.TABLE_SCHEMAS[name] for name in common.TABLE_LOAD_ORDER}
    out["partsupp"] = PARTSUPP_SCHEMA
    return out


# The query texts by label (Q2 ... Q21), as the harness file holds them.
def read_queries(path: Path = HARNESS_FILE) -> Dict[str, str]:
    return {case.label: case.sql for case in sql_file.cases_of(sql_file.read(path))}


# A query as SQLite takes it: DATE 'x' is the text 'x', and no closing semicolon.
def for_sqlite(sql: str) -> str:
    return DATE_LITERAL.sub(r"'\1'", sql).strip().rstrip(";").rstrip()


# LIKE matches case as Postgres's does.
def prepare(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA case_sensitive_like = ON")


# Loads the 8 tables from directory into conn; returns each table's row count.
def load_tables(conn: sqlite3.Connection, directory: Path) -> Dict[str, int]:
    counts = {}
    for name, schema in schemas().items():
        path = Path(directory) / f"{name}.tbl"
        if not path.exists():
            raise SystemExit(f"{path} isn't there; make TPC-H's SF=0.01 data with: bash bench/tpch/generate_tpch_data.sh")

        conn.execute(f"CREATE TABLE {name} (" + ", ".join(f"{c} {t}" for c, t in schema) + ")")
        cast = {"INTEGER": int, "REAL": float, "TEXT": str}
        rows = []
        for line in common.stripped_lines(path):
            fields = line.split("|")
            if len(fields) != len(schema):
                raise SystemExit(f"{path}: a row has {len(fields)} fields, the table {len(schema)} columns")
            rows.append([cast[t](v) for (_, t), v in zip(schema, fields)])

        conn.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' for _ in schema)})", rows)
        counts[name] = len(rows)
    conn.commit()
    return counts


# One cell as the answer files write it.
def _cell(value) -> str:
    if value is None:
        return NULL_TEXT
    return repr(value) if isinstance(value, float) else str(value)


# Runs each query over the tables in data_dir and writes out/<tag>.csv; returns the row counts.
def record(data_dir: Path, out: Path, queries: Dict[str, str]) -> Dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    with closing(sqlite3.connect(":memory:")) as conn:
        prepare(conn)
        load_tables(conn, data_dir)
        
        for tag, sql in queries.items():
            cursor = conn.execute(for_sqlite(sql))
            header = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
            
            with open(out / f"{tag}.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(header)
                writer.writerows([_cell(v) for v in row] for row in rows)
            written[tag] = len(rows)
            
    return written


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record SQLite's answers to TPC-H's subquery queries at SF=0.01.")
    parser.add_argument("--data-dir", type=Path, required=True, help="the SF=0.01 .tbl files, partsupp.tbl included")
    parser.add_argument("--out", type=Path, default=ANSWER_DIR, help=f"where Q<n>.csv go (default: {ANSWER_DIR.relative_to(REPO)})")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    written = record(args.data_dir, args.out, read_queries())
    for tag, rows in written.items():
        print(f"{args.out / (tag + '.csv')}: {rows} rows")
    print(f"sqlite3 {sqlite3.sqlite_version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
