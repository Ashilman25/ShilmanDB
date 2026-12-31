#!/usr/bin/env python3
#Records the SQL harness's .test files from Postgres 17, or checks them

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
import random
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
DOUBLES = SQL_DIR / "doubles"  # for files whose tables line names doubles
TPCH_DIR = REPO / "bench" / "tpch_data" / "sf0.01"  # for files whose tables line names tpch_sf0.01 or tpch_sf0.01_all
ORDER_BY = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
PAGING = re.compile(r"\b(LIMIT|OFFSET|FETCH)\b", re.IGNORECASE)
DISTINCT_ON = re.compile(r"\bDISTINCT\s+ON\b", re.IGNORECASE)
WINDOW = re.compile(r"\b(OVER|WINDOW)\b", re.IGNORECASE)
STRING = re.compile(r"'(?:[^']|'')*'")
# Whichever starts first: a -- inside a string is no comment, and a quote in a comment opens nothing.
STRING_OR_COMMENT = re.compile(STRING.pattern + r"|--[^\n]*")
# How many times window blocks also run over the tables in a random row order. Three tied
# rows read the same backwards in the middle, so the reversed run alone misses such a tie.
SHUFFLES = 3
# Hash aggregates off in the reversed and shuffled databases, so a tie behind GROUP BY can move.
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
DATABASE_SUFFIX = {"fixtures": "", "doubles": "_doubles", "tpch_sf0.01": "_tpch", "tpch_sf0.01_all": "_tpch_all"}
# Settings each table set's two databases get before any block runs.
SESSION_SETTINGS = {"fixtures": [], "doubles": [], "tpch_sf0.01": [TPCH_STATEMENT_TIMEOUT], "tpch_sf0.01_all": [TPCH_STATEMENT_TIMEOUT]}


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
    return read_fixtures(DOUBLES if name == "doubles" else FIXTURES)


# The fixtures with every table's rows in reverse order.
def reversed_fixtures(tables: Sequence) -> List:
    return [replace(t, rows=list(reversed(t.rows))) for t in tables]


# The fixtures with every table's rows in the n-th random order, the same one each time.
def shuffled_fixtures(tables: Sequence, n: int) -> List:
    return [replace(t, rows=random.Random(f"{t.name} {n}").sample(list(t.rows), len(t.rows))) for t in tables]


# The index of the bracket that closes the one at text[start].
def _closing(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return i
    return -1


# The query with every comment blanked, each other character in place.
def without_comments(sql: str) -> str:
    return STRING_OR_COMMENT.sub(lambda m: m.group() if m.group()[0] == "'" else " " * len(m.group()), sql)


# A query without its comments and the brackets and semicolons around the whole of it, and its
# outermost level: the same text with its strings and everything inside brackets blanked, each
# character in place.
def outer_level(sql: str) -> Tuple[str, str]:
    sql = without_comments(sql)

    def trim(text: str, blanked: str) -> Tuple[str, str]:
        kept = blanked.rstrip().rstrip(";").rstrip()
        start = len(kept) - len(kept.lstrip())
        return text[start:len(kept)], kept[start:]

    text, blanked = trim(sql, STRING.sub(lambda m: "'" + " " * (len(m.group()) - 2) + "'", sql))
    while blanked.startswith("(") and _closing(blanked, 0) == len(blanked) - 1:
        text, blanked = trim(text[1:-1], blanked[1:-1])

    out, depth = [], 0
    for c in blanked:
        depth += c == "("
        out.append(c if depth == 0 else " ")
        depth -= c == ")"
    if depth != 0:
        raise Stop(f"can't find where its outermost level ends: {sql}")
    return text, "".join(out)


# True when a query calls a window function or names a window, outside its strings and comments.
def has_window(sql: str) -> bool:
    return bool(WINDOW.search(STRING.sub(" ", without_comments(sql))))


# True when a block's rows could depend on the order rows are stored in.
def order_sensitive(case) -> bool:
    return case.kind == "query" and (case.ordered or bool(PAGING.search(case.sql)) or bool(DISTINCT_ON.search(case.sql)) or has_window(case.sql))


# True when the order of a query's rows decides its answer: the block compares it, or its
# outermost level pages its rows or keeps one of each DISTINCT ON key.
def order_decides(case) -> bool:
    level = outer_level(case.sql)[1]
    return case.ordered or bool(PAGING.search(level)) or bool(DISTINCT_ON.search(level))


# A query with every output added to its outermost ORDER BY as the last keys, rising or falling.
# One without an ORDER BY gets one; DISTINCT ON's own list goes first, as Postgres wants it.
def tie_broken(sql: str, columns: int, falling: bool) -> str:
    text, level = outer_level(sql)
    keys = [f"{i}{' DESC' if falling else ''}" for i in range(1, columns + 1)]
    distinct_on = DISTINCT_ON.search(level)
    if distinct_on:
        start = text.index("(", distinct_on.end())
        end = start + _closing(STRING.sub(lambda m: " " * len(m.group()), text)[start:], 0)
        keys.insert(0, text[start + 1:end])

    orders = list(ORDER_BY.finditer(level))
    paging = PAGING.search(level, orders[-1].end() if orders else 0)
    end = paging.start() if paging else len(text)
    return f"{text[:end].rstrip()}{',' if orders else ' ORDER BY'} {', '.join(keys)} {text[end:]}".rstrip()


# What a block whose order leaves ties lets them decide.
def _untotal(item) -> str:
    if item.ordered:
        return "its ORDER BY isn't a total order"
    if PAGING.search(item.sql):
        return "its LIMIT or OFFSET picks rows the query doesn't fix"
    return "its DISTINCT ON keeps rows the query doesn't fix"


# Stops when the block answers differently over the tables in another row order: its order isn't total.
def check_row_order(other_run: Run, item, oids: Sequence[int], rows, where: str, order: str = "in reverse order", tables: str = "in reverse row order") -> None:
    try:
        other_oids, raw = other_run(item.sql)
        other_rows = nc.answer_rows(raw, other_oids, item.ordered)
    except (nc.Refused, ValueError) as e:
        raise Stop(f"{where}: over the tables {tables} Postgres gave no answer ({e})") from e
    
    if list(other_oids) != list(oids) or other_rows != rows:
        if has_window(item.sql) and Counter(map(tuple, other_rows)) != Counter(map(tuple, rows)):
            why = "its window's order leaves ties that decide the answer"
        else:
            why = _untotal(item)
        raise Stop(f"{where}: the answer changes when the tables' rows come {order}, so {why}")


# Stops when a window block's answer changes once its outputs break its order's ties. A window
# hands its rows on sorted, so no other row order of the tables shows such a tie.
def check_total_order(run: Run, item, rows, columns: int, where: str) -> None:
    for falling in (False, True):
        try:
            oids, raw = run(tie_broken(item.sql, columns, falling))
            broken = nc.answer_rows(raw, oids, item.ordered)
        except (nc.Refused, ValueError) as e:
            raise Stop(f"{where}: with its outputs added to its ORDER BY Postgres gave no answer ({e})") from e
        if broken != rows:
            why = _untotal(item)
            raise Stop(f"{where}: the answer changes when its outputs break its ORDER BY's ties, so {why}")


# The items with each query block's rows; error blocks are checked only. Order-sensitive blocks
# must answer the same through reversed_run, window blocks through shuffled_runs too.
def record_items(run: Run, items: Sequence, name: str, reversed_run: Optional[Run] = None, shuffled_runs: Sequence[Run] = ()) -> List:
    out = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
            continue
        
        where = _where(name, item)
        if item.kind == "query" and item.ordered and not ORDER_BY.search(outer_level(item.sql)[1]):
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
            check_row_order(reversed_run, item, oids, rows, where)
        if shuffled_runs and has_window(item.sql):
            for shuffled_run in shuffled_runs:
                check_row_order(shuffled_run, item, oids, rows, where, "in a random order", "in a random row order")
            if order_decides(item):
                check_total_order(run, item, rows, len(oids), where)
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


# Records every file over the tables it names: each set loaded into a scratch database, in
# reverse row order into a second one, and shuffled into others when a block has a window.
def record(port: int, files: Sequence[Path]) -> List[Tuple[Path, List]]:
    read = [(Path(f), sql_file.read(f)) for f in files]
    recorded = {}
    for name in dict.fromkeys(sql_file.tables_of(items) for _, items in read):
        tables = read_tables(name)
        mine = [(i, path, items) for i, (path, items) in enumerate(read) if sql_file.tables_of(items) == name]
        shuffles = SHUFFLES if any(c.kind == "query" and has_window(c.sql) for _, _, items in mine for c in sql_file.cases_of(items)) else 0
        database = f"sql_check_{os.getpid()}{DATABASE_SUFFIX[name]}"
        with contextlib.ExitStack() as stack:
            run = stack.enter_context(nc.scratch_runner(port, database, tables))
            others = [stack.enter_context(nc.scratch_runner(port, f"{database}_reversed", reversed_fixtures(tables)))]
            others += [stack.enter_context(nc.scratch_runner(port, f"{database}_shuffled{n}", shuffled_fixtures(tables, n))) for n in range(1, shuffles + 1)]
            for setting in SESSION_SETTINGS[name]:
                for each in (run, *others):
                    each(setting)
            for other in others:
                other(NO_HASH_AGGREGATES)
            for i, path, items in mine:
                recorded[i] = record_items(run, items, shown(path), others[0], others[1:])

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
