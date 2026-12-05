#!/usr/bin/env python3
from __future__ import annotations

import argparse
import filecmp
import importlib.util
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_DIR = REPO / "test" / "integration" / "data" / "null_oracle"
PG_HOST = "/tmp"
PG_PORT = 5434
VECTOR_CHECK_PORT = 5433
START_COMMAND = "bash bench/tpch/pg_baseline_server.sh start"
NULL_TEXT = "\\N"
MAX_STRAIGHT_REFUSALS = 25  # this many refused generated queries in a row stops the run


# Loads a sibling module by path as nc_<name>, so scripts and tests share one copy.
def _load_sibling(name: str):
    key = f"nc_{name}"
    if key in sys.modules:
        return sys.modules[key]
    
    spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


cases = _load_sibling("cases")
generate = _load_sibling("generate")

# Result types the oracle knows, by OID: how each is written.
BOOL_OID = 16
FLOAT_OIDS = (700, 701)
PLAIN_OIDS = (20, 21, 23, 25, 705, 1042, 1043, 1082, 1700)  # integers, text, unknown, date, numeric
KNOWN_OIDS = (BOOL_OID,) + FLOAT_OIDS + PLAIN_OIDS


class Refused(Exception):
    """Postgres refused a query; sqlstate is its error code when known."""

    def __init__(self, message: str, sqlstate: Optional[str] = None):
        super().__init__(message)
        self.sqlstate = sqlstate


@dataclass(frozen=True)
class Answer:
    id: str
    flags: str
    sql: str
    rows: Optional[List[List[Optional[str]]]]  # None when Postgres refused it


# One cell as the answer files write it; None stays None (NULL).
def format_cell(text: Optional[str], oid: int) -> Optional[str]:
    if oid not in KNOWN_OIDS:
        raise ValueError(f"result type OID {oid} isn't one the oracle writes")
    if text is None:
        return None
    if oid == BOOL_OID:
        return {"t": "1", "f": "0"}[text]
    if oid in FLOAT_OIDS:
        return "%#.17g" % float(text)
    if any(ch in text for ch in "|\n\r\\"):
        raise ValueError(f"cell {text!r} holds a character the answer files can't")
    return text


# Rows of raw Postgres text formatted; sorted when the query doesn't order them.
def answer_rows(raw: Sequence[Sequence[Optional[str]]], oids: Sequence[int], ordered: bool) -> List[List[Optional[str]]]:
    rows = [[format_cell(v, oid) for v, oid in zip(row, oids)] for row in raw]
    if not ordered:
        rows.sort(key=lambda r: answer_text([r]))
    return rows


# An answer file's text: one row per line, "|" between cells, \N for NULL.
def answer_text(rows: Sequence[Sequence[Optional[str]]]) -> str:
    return "".join("|".join(NULL_TEXT if v is None else v for v in row) + "\n" for row in rows)


# Reads answer_text back; every line must end with a newline.
def read_answer(text: str) -> List[List[Optional[str]]]:
    if text and not text.endswith("\n"):
        raise ValueError("an answer file's last line has no newline")
    return [[None if v == NULL_TEXT else v for v in line.split("|")] for line in text.split("\n")[:-1]]


# o when the query orders its rows, else u; then e when Postgres refused it.
def flags_for(sql: str, error: bool) -> str:
    return ("o" if " ORDER BY " in sql else "u") + ("e" if error else "")


def query_line(case_id: str, flags: str, sql: str) -> str:
    return f"{case_id}|{flags}|{sql}"


# The hand-written cases of one set, as answers; a refusal must match the case's mark.
def _hand_answers(run: Callable[[str], Tuple[List[int], List[List[Optional[str]]]]], hand: Sequence) -> List[Answer]:
    answers: List[Answer] = []
    for case in hand:
        flags = flags_for(case.sql, case.error)
        try:
            oids, raw = run(case.sql)
        except Refused as e:
            if not case.error:
                raise RuntimeError(f"Postgres refused {case.id} ({case.sql}): {e}") from e
            answers.append(Answer(case.id, flags, case.sql, None))
            continue

        if case.error:
            raise RuntimeError(f"Postgres answered {case.id}, which is marked as an error: {case.sql}")
        answers.append(Answer(case.id, flags, case.sql, answer_rows(raw, oids, "o" in flags)))
    return answers


# The first count queries of stream Postgres answers, from g<first>; refused SQL goes to dropped.
def _generated_answers(run: Callable[[str], Tuple[List[int], List[List[Optional[str]]]]], stream: Iterator[str], count: int, first: int, dropped: Optional[List[str]]) -> List[Answer]:
    answers: List[Answer] = []
    straight = 0  # refusals in a row
    while len(answers) < count:
        sql = next(stream)
        try:
            oids, raw = run(sql)
        except Refused as e:
            if dropped is not None:
                dropped.append(sql)
            straight += 1
            if straight >= MAX_STRAIGHT_REFUSALS:
                raise RuntimeError(f"Postgres refused {straight} generated queries in a row, the last {sql!r}: {e}") from e
            continue

        straight = 0
        flags = flags_for(sql, False)
        answers.append(Answer(f"g{first + len(answers):03d}", flags, sql, answer_rows(raw, oids, "o" in flags)))
    return answers


# Every answer, ordered so the files only grow: first cases, count from seed's stream,
# LEFT cases, left_count from left_seed's. run(sql) gives (OIDs, rows) or raises Refused.
def collect(run: Callable[[str], Tuple[List[int], List[List[Optional[str]]]]], seed: int = 1, count: int = 400, dropped: Optional[List[str]] = None, left_seed: int = 2, left_count: int = 200) -> List[Answer]:
    answers = _hand_answers(run, cases.FIRST_CASES)
    answers += _generated_answers(run, generate.query_stream(seed), count, 1, dropped)
    answers += _hand_answers(run, cases.LEFT_CASES)
    answers += _generated_answers(run, generate.left_query_stream(left_seed), left_count, count + 1, dropped)
    return answers


# Writes the whole oracle into out_dir, replacing any old answer files.
def write_oracle(out_dir: Path, answers: Sequence[Answer]) -> None:
    out_dir = Path(out_dir)
    expected = out_dir / "expected"
    if expected.exists():
        shutil.rmtree(expected)
        
    expected.mkdir(parents=True)
    (out_dir / "schemas.txt").write_text("".join(line + "\n" for line in cases.schema_lines()), encoding="utf-8")
    for table in cases.TABLES:
        (out_dir / f"{table.name}.tbl").write_text(cases.tbl_text(table), encoding="utf-8")
        
    (out_dir / "queries.txt").write_text("".join(query_line(a.id, a.flags, a.sql) + "\n" for a in answers), encoding="utf-8")
    for a in answers:
        if a.rows is not None:
            (expected / f"{a.id}.csv").write_text(answer_text(a.rows), encoding="utf-8")


def _files(root: Path) -> List[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


# One line per file that differs, is missing from got, or is extra in got.
def diff_dirs(want: Path, got: Path) -> List[str]:
    want, got = Path(want), Path(got)
    want_files, got_files = _files(want), _files(got)
    out = [f"missing: {f}" for f in want_files if f not in got_files]
    out += [f"extra: {f}" for f in got_files if f not in want_files]
    out += [f"differs: {f}" for f in want_files if f in got_files and not filecmp.cmp(want / f, got / f, shallow=False)]
    return out


# Postgres

PG_TYPES = {"INTEGER": "integer", "BIGINT": "bigint", "DOUBLE": "double precision", "DATE": "date"}


# The Postgres type for a schemas.txt type.
def pg_type(type_name: str) -> str:
    if type_name.startswith("NUMERIC("):
        return "numeric" + type_name[len("NUMERIC"):]
    if type_name.startswith("VARCHAR("):
        return "varchar" + type_name[len("VARCHAR"):]
    return PG_TYPES[type_name]


def _connect(dbname: str, port: int):
    import psycopg
    return psycopg.connect(host=PG_HOST, port=port, dbname=dbname, autocommit=True, connect_timeout=5)


# A scratch database with byte-order text, dropped on the way out.
@contextmanager
def scratch_database(port: int, name: Optional[str] = None) -> Iterator[str]:
    name = name or f"null_oracle_{os.getpid()}"
    admin = _connect("postgres", port)
    try:
        admin.execute(f"DROP DATABASE IF EXISTS {name}")
        admin.execute(f"CREATE DATABASE {name} TEMPLATE template0 ENCODING 'UTF8' LC_COLLATE 'C' LC_CTYPE 'C'")
        try:
            yield name
        finally:
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
    finally:
        admin.close()


# Creates and fills each table (the oracle's own unless tables are given).
def _load_tables(conn, tables: Optional[Sequence] = None) -> None:
    for table in cases.TABLES if tables is None else tables:
        cols = ", ".join(f"{c.name} {pg_type(c.type)}{'' if c.nullable else ' NOT NULL'}" for c in table.columns)
        conn.execute(f"CREATE TABLE {table.name} ({cols})")
        with conn.cursor() as cur, cur.copy(f"COPY {table.name} FROM STDIN (DELIMITER '|', NULL '\\N')") as copy:
            for line in cases.tbl_text(table).splitlines():
                copy.write(line[:-1] + "\n")  # COPY wants no trailing "|"
                
        loaded = conn.execute(f"SELECT COUNT(*) FROM {table.name}").fetchone()[0]
        if loaded != len(table.rows):
            raise RuntimeError(f"{table.name}: loaded {loaded} rows, the table has {len(table.rows)}")


# Every result comes back as Postgres's own text, so nothing is rounded on the way.
def _text_loaders(conn) -> None:
    from psycopg.adapt import Loader

    class TextLoader(Loader):
        def load(self, data):
            return bytes(data).decode("utf-8")

    for oid in KNOWN_OIDS:
        conn.adapters.register_loader(oid, TextLoader)


# A run(sql) for collect, on one connection to the scratch database.
def _runner(conn) -> Callable[[str], Tuple[List[int], List[List[Optional[str]]]]]:
    import psycopg

    def run(sql: str):
        try:
            cur = conn.execute(sql)
            raw = cur.fetchall()
        except (psycopg.OperationalError, psycopg.errors.QueryCanceled):
            raise  # a lost connection or a timeout isn't a refusal
        except psycopg.Error as e:
            raise Refused(str(e).strip().splitlines()[0], getattr(e, "sqlstate", None)) from e
        return [d.type_code for d in cur.description], [list(r) for r in raw]

    return run


# The session's settings, then the tables (the oracle's own unless given) and text loaders.
def _prepare(conn, tables: Optional[Sequence] = None) -> None:
    for setting in ("SET extra_float_digits = 3", "SET DateStyle = 'ISO, MDY'", "SET statement_timeout = '20s'", "SET client_encoding = 'UTF8'"):
        conn.execute(setting)
    _load_tables(conn, tables)
    _text_loaders(conn)


# A run(sql) on a fresh scratch database holding the tables; closed and dropped after.
@contextmanager
def scratch_runner(port: int, name: Optional[str] = None,
                   tables: Optional[Sequence] = None) -> Iterator[Callable[[str], Tuple[List[int], List[List[Optional[str]]]]]]:
    with scratch_database(port, name) as database:
        conn = _connect(database, port)
        try:
            _prepare(conn, tables)
            yield _runner(conn)
        finally:
            conn.close()


# Loads the tables into a scratch database and collects every answer.
def record(port: int, dropped: List[str]) -> List[Answer]:
    with scratch_runner(port) as run:
        return collect(run, dropped=dropped)


# Why the server can't be used, as lines to print; [] when it answers.
def server_problems(port: int) -> List[str]:
    try:
        import psycopg
    except ImportError as e:
        return [f"No Postgres on port {port}. Start it with: {START_COMMAND}",
                f"  (psycopg won't import, so run this from .venv: {e})"]
    try:
        _connect("postgres", port).close()
    except psycopg.OperationalError as e:
        return [f"No Postgres on port {port}. Start it with: {START_COMMAND}", f"  ({str(e).strip().splitlines()[0]})"]
    return []


def _summary(answers: Sequence[Answer], dropped: Sequence[str]) -> str:
    hand = [a for a in answers if a.id.startswith("h")]
    refused = sum(a.rows is None for a in hand)
    generated = len(answers) - len(hand)
    return (f"{len(hand)} hand-written cases ({refused} refused on purpose), {generated} generated queries ({len(dropped)} refused and dropped)")


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record the NULL oracle's answers from Postgres 17, or check them.", epilog=f"Needs the baseline server running: {START_COMMAND}")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="write the oracle into this folder")
    mode.add_argument("--check", action="store_true", help=f"record into a temp folder and diff it against {DEFAULT_DIR.relative_to(REPO)}")
    parser.add_argument("--port", type=int, default=PG_PORT, help=f"the server's port (default: {PG_PORT})")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.port == VECTOR_CHECK_PORT:
        print(f"Error: port {VECTOR_CHECK_PORT} is the vector-search server; the oracle records on {PG_PORT}.")
        return 1
    
    problems = server_problems(args.port)
    for line in problems:
        print(line)
    if problems:
        return 1

    dropped: List[str] = []
    answers = record(args.port, dropped)
    print(_summary(answers, dropped))
    if args.out is not None:
        write_oracle(args.out, answers)
        print(f"wrote {args.out}")
        return 0

    with tempfile.TemporaryDirectory(prefix="null_oracle_check_") as tmp:
        write_oracle(Path(tmp), answers)
        differences = diff_dirs(DEFAULT_DIR, Path(tmp))
        
    for line in differences:
        print(line)
    print(f"{len(differences)} differences")
    return 0 if not differences else 1


if __name__ == "__main__":
    sys.exit(main())
