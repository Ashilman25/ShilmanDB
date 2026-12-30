#!/usr/bin/env python3
#Records the SQL harness's .test files from Postgres 17, or checks them

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SQL_DIR = REPO / "test" / "sql"
FIXTURES = SQL_DIR / "fixtures"
TPCH_DIR = REPO / "bench" / "tpch_data" / "sf0.01"  # for files whose tables line names tpch_sf0.01 or tpch_sf0.01_all
ORDER_BY = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
PAGING = re.compile(r"\b(LIMIT|OFFSET|FETCH)\b", re.IGNORECASE)
DISTINCT_ON = re.compile(r"\bDISTINCT\s+ON\b", re.IGNORECASE)
WINDOW = re.compile(r"\b(OVER|WINDOW)\b", re.IGNORECASE)
STRING = re.compile(r"'(?:[^']|'')*'")
# Hash aggregates off in the reversed database, so a tie behind GROUP BY can move.
NO_HASH_AGGREGATES = "SELECT set_config('enable_hashagg', 'off', false)"
# TPC-H's Q20 runs a correlated sum over lineitem per partsupp row, and with no
# indexes Postgres takes about 22 s on it at SF=0.01, past the 20 s default.
# So files over TPC-H's tables get two minutes a statement, in both databases.
TPCH_STATEMENT_TIMEOUT = "SELECT set_config('statement_timeout', '120s', false)"

Run = Callable[[str], Tuple[List[int], List[List[Optional[str]]]]]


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


sql_file = _load("sc_sql_file", HERE / "sql_file.py")
nc = _load("nc_record_postgres", REPO / "bench" / "null_check" / "record_postgres.py")
tpch_common = _load("baseline_common", REPO / "bench" / "tpch" / "baseline_common.py")

# The Postgres baseline's TPC-H types, as schemas.txt spells them.
TPCH_TYPES = {"INTEGER": "INTEGER", "DECIMAL(15,2)": "NUMERIC(15,2)", "DATE": "DATE", "VARCHAR": "VARCHAR"}
# partsupp, which the benchmark never loads, in the same types: integer keys, money as NUMERIC(15,2).
PARTSUPP_COLUMNS = [("ps_partkey", "INTEGER"), ("ps_suppkey", "INTEGER"), ("ps_availqty", "INTEGER"),
                    ("ps_supplycost", "NUMERIC(15,2)"), ("ps_comment", "VARCHAR")]
# Each table set's scratch database names start sql_check_<pid> and end with this.
DATABASE_SUFFIX = {"fixtures": "", "tpch_sf0.01": "_tpch", "tpch_sf0.01_all": "_tpch_all"}
# Settings each table set's two databases get before any block runs.
SESSION_SETTINGS = {"fixtures": [], "tpch_sf0.01": [TPCH_STATEMENT_TIMEOUT], "tpch_sf0.01_all": [TPCH_STATEMENT_TIMEOUT]}


class Stop(Exception):
    """Postgres disagrees with what a block says it is."""


# A path as messages show it: from the repo root when it's inside.
def shown(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _where(name: str, case) -> str:
    return f"{name}:{case.line}" + (f" ({case.label})" if case.label else "")


# The fixture tables as null_check tables: schemas.txt's columns, .tbl rows of text.
def read_fixtures(directory: Path = FIXTURES) -> List:
    tables = []
    for line in (Path(directory) / "schemas.txt").read_text(encoding="utf-8").splitlines():
        table, column, type_name, nullable = line.split("|")
        if not tables or tables[-1][0] != table:
            tables.append((table, []))
        tables[-1][1].append(nc.cases.Column(column, type_name, nullable == "1"))

    out = []
    for name, columns in tables:
        rows = []
        for row in (Path(directory) / f"{name}.tbl").read_text(encoding="utf-8").splitlines():
            fields = row.split("|")
            if fields[-1] != "":
                raise ValueError(f"{name}.tbl: a row doesn't end with '|': {row!r}")
            rows.append(tuple(None if f == nc.NULL_TEXT else f for f in fields[:-1]))
        out.append(nc.cases.Table(name, "fixture", columns, rows))
    return out


# TPC-H's tables in directory as null_check tables: the Postgres baseline's
# types, NOT NULL as the engine's schemas are, and every .tbl row as text.
# The benchmark's 7, then partsupp when asked.
def read_tpch_tables(directory: Path, with_partsupp: bool = False) -> List:
    typed = {name: [(column, TPCH_TYPES[kind]) for column, kind in tpch_common.typed_schema(name)] for name in tpch_common.TABLE_LOAD_ORDER}
    if with_partsupp:
        typed["partsupp"] = PARTSUPP_COLUMNS

    out = []
    for name, schema in typed.items():
        path = Path(directory) / f"{name}.tbl"
        if not path.exists():
            raise Stop(f"{shown(path)} isn't there; make TPC-H's SF=0.01 data with: bash bench/tpch/generate_tpch_data.sh")

        columns = [nc.cases.Column(column, kind, False) for column, kind in schema]
        rows = []
        for number, line in enumerate(tpch_common.stripped_lines(path), 1):
            fields = tuple(line.split("|"))
            if len(fields) != len(columns):
                raise Stop(f"{shown(path)}: row {number} has {len(fields)} fields, the table {len(columns)} columns")
            if any("\\" in field for field in fields):
                raise Stop(f"{shown(path)}: row {number} holds a backslash, which COPY would read as an escape")

            rows.append(fields)
        out.append(nc.cases.Table(name, "tpch", columns, rows))
    return out


# The tables a set names, as null_check tables.
def read_tables(name: str) -> List:
    if name in ("tpch_sf0.01", "tpch_sf0.01_all"):
        return read_tpch_tables(TPCH_DIR, with_partsupp=name == "tpch_sf0.01_all")
    return read_fixtures()


# The fixtures with every table's rows in reverse order.
def reversed_fixtures(tables: Sequence) -> List:
    return [replace(t, rows=list(reversed(t.rows))) for t in tables]


# The index of the bracket that closes the one at text[start].
def _closing(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return i
    return -1


# The query's outermost level: strings blanked, brackets around the whole query
# taken off, and everything inside other brackets blanked.
def outermost(sql: str) -> str:
    text = STRING.sub(" ", sql).strip().rstrip(";").strip()
    while text.startswith("(") and _closing(text, 0) == len(text) - 1:
        text = text[1:-1].strip()

    out, depth = [], 0
    for c in text:
        if c == "(":
            depth += 1
        out.append(c if depth == 0 else " ")
        if c == ")" and depth > 0:
            depth -= 1
    return "".join(out)


# True when a query calls a window function or names a window, outside its strings.
def has_window(sql: str) -> bool:
    return bool(WINDOW.search(STRING.sub(" ", sql)))


# True when a block's rows could depend on the order rows are stored in.
def order_sensitive(case) -> bool:
    return case.kind == "query" and (case.ordered or bool(PAGING.search(case.sql)) or bool(DISTINCT_ON.search(case.sql)) or has_window(case.sql))


# Stops when the block answers differently over the reversed tables: its order isn't total.
def check_reversed(reversed_run: Run, item, oids: Sequence[int], rows, where: str) -> None:
    try:
        reversed_oids, raw = reversed_run(item.sql)
        reversed_rows = nc.answer_rows(raw, reversed_oids, item.ordered)
    except (nc.Refused, ValueError) as e:
        raise Stop(f"{where}: over the tables in reverse row order Postgres gave no answer ({e})") from e
    
    if list(reversed_oids) != list(oids) or reversed_rows != rows:
        if has_window(item.sql) and Counter(map(tuple, reversed_rows)) != Counter(map(tuple, rows)):
            why = "its window's order leaves ties that decide the answer"
        elif item.ordered:
            why = "its ORDER BY isn't a total order"
        elif PAGING.search(item.sql):
            why = "its LIMIT or OFFSET picks rows the query doesn't fix"
        else:
            why = "its DISTINCT ON keeps rows the query doesn't fix"
        raise Stop(f"{where}: the answer changes when the tables' rows come in reverse order, so {why}")


# The items with each query block's rows from Postgres; error blocks are checked only.
# With reversed_run, order-sensitive blocks must answer the same over the reversed tables.
def record_items(run: Run, items: Sequence, name: str, reversed_run: Optional[Run] = None) -> List:
    out = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
            continue
        
        where = _where(name, item)
        if item.kind == "query" and item.ordered and not ORDER_BY.search(outermost(item.sql)):
            raise Stop(f"{where}: a 'query o' block needs an ORDER BY, or Postgres's row order is arbitrary")
        try:
            oids, raw = run(item.sql)
        except nc.Refused as e:
            if item.kind == "query":
                raise Stop(f"{where}: Postgres refused it with {e.sqlstate} ({e}); mark it 'error {e.sqlstate}' if that's meant") from e
            if e.sqlstate != item.state:
                raise Stop(f"{where}: Postgres refused it with {e.sqlstate} ({e}), the block says {item.state}") from e
            out.append(item)
            continue
        
        if item.kind == "error":
            raise Stop(f"{where}: Postgres answered it ({len(raw)} rows), but the block says error {item.state}")
        if not oids and raw:
            raise Stop(f"{where}: Postgres answered {len(raw)} rows of no columns, which a .test file can't hold")
        
        try:
            rows = nc.answer_rows(raw, oids, item.ordered)
        except ValueError as e:
            raise Stop(f"{where}: {e}") from e
        if reversed_run is not None and order_sensitive(item):
            check_reversed(reversed_run, item, oids, rows, where)
        out.append(replace(item, rows=rows, columns=len(oids)))
    return out


# Writes every file, rendering them all first, so a refusal writes nothing.
def write_files(recorded: Sequence[Tuple[Path, List]]) -> None:
    texts = [(path, sql_file.render(items)) for path, items in recorded]
    for path, text in texts:
        path.write_text(text, encoding="utf-8")


# One line per block whose rows or column count would change, via temp copies.
def differences(recorded: Sequence[Tuple[Path, List]]) -> List[str]:
    out: List[str] = []
    with tempfile.TemporaryDirectory(prefix=f"sql_check_{os.getpid()}_") as tmp:
        for i, (path, items) in enumerate(recorded):
            copy = Path(tmp) / f"{i}.test"
            sql_file.write(copy, items)
            if copy.read_bytes() == path.read_bytes():
                continue
            
            old = sql_file.cases_of(sql_file.read(path))
            new = sql_file.cases_of(items)
            changed = [f"differs: {_where(shown(path), b)}" for a, b in zip(old, new) if (a.rows, a.columns) != (b.rows, b.columns)]
            out += changed or [f"differs: {shown(path)}"]
    return out


# Every .test file under test/sql, in path order.
def default_files() -> List[Path]:
    return sorted(SQL_DIR.rglob("*.test"))


# Records every file over the tables it names: each set loaded into a scratch database,
# and in reverse row order into a second one.
def record(port: int, files: Sequence[Path]) -> List[Tuple[Path, List]]:
    read = [(Path(f), sql_file.read(f)) for f in files]
    recorded = {}
    for name in dict.fromkeys(sql_file.tables_of(items) for _, items in read):
        tables = read_tables(name)
        database = f"sql_check_{os.getpid()}{DATABASE_SUFFIX[name]}"
        with nc.scratch_runner(port, database, tables) as run, nc.scratch_runner(port, f"{database}_reversed", reversed_fixtures(tables)) as reversed_run:
            for setting in SESSION_SETTINGS[name]:
                run(setting)
                reversed_run(setting)
            reversed_run(NO_HASH_AGGREGATES)
            for i, (path, items) in enumerate(read):
                if sql_file.tables_of(items) == name:
                    recorded[i] = record_items(run, items, shown(path), reversed_run)

    return [(path, recorded[i]) for i, (path, _) in enumerate(read)]


def _summary(recorded: Sequence[Tuple[Path, List]]) -> str:
    cases = [c for _, items in recorded for c in sql_file.cases_of(items)]
    queries = sum(c.kind == "query" for c in cases)
    return f"{len(recorded)} files: {queries} query blocks recorded, {len(cases) - queries} error blocks checked"


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record the SQL harness's .test files from Postgres 17, or check them.", epilog=f"Needs the baseline server running: {nc.START_COMMAND}")
    parser.add_argument("files", nargs="*", type=Path, help="the .test files (default: every test/sql/**/*.test)")
    parser.add_argument("--check", action="store_true", help="record into temp copies and list the blocks that would change")
    parser.add_argument("--port", type=int, default=nc.PG_PORT, help=f"the server's port (default: {nc.PG_PORT})")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.port == nc.VECTOR_CHECK_PORT:
        print(f"Error: port {nc.VECTOR_CHECK_PORT} is the vector-search server; the harness records on {nc.PG_PORT}.")
        return 1
    files = args.files or default_files()
    if not files:
        print(f"No .test files under {shown(SQL_DIR)}.")
        return 1

    problems = nc.server_problems(args.port)
    for line in problems:
        print(line)
    if problems:
        return 1

    try:
        recorded = record(args.port, files)
        if not args.check:
            write_files(recorded)
        found = differences(recorded) if args.check else []
    except (Stop, sql_file.FormatError) as e:
        print(f"Stopped: {e}")
        return 1
    
    print(_summary(recorded))
    if not args.check:
        for path, _ in recorded:
            print(f"wrote {shown(path)}")
        return 0

    for line in found:
        print(line)
    print(f"{len(found)} differences")
    return 0 if not found else 1


if __name__ == "__main__":
    sys.exit(main())
