#!/usr/bin/env python3
"""Writes a seeded .test file for the SQL harness, one topic at a time.

    generate.py --topic names --seed 1 --count 200 [--out PATH]

The default output is test/sql/generated/<topic>.test. Each block's kind (query, or
error with its SQLSTATE) is predicted from the fixtures' schemas; the recorder proves
the prediction, since it stops on any block Postgres disagrees with. Topics write only
shapes the engine parses today, so a topic grows with the engine.
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIXTURES = REPO / "test" / "sql" / "fixtures"
OUT_DIR = REPO / "test" / "sql" / "generated"


# Loads a sibling module by path as sc_<name>, so scripts and tests share one copy.
def _load_sibling(name: str):
    key = f"sc_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


sql_file = _load_sibling("sql_file")
fixtures = _load_sibling("record_postgres")  # the one reader of test/sql/fixtures/


@dataclass(frozen=True)
class Column:
    name: str
    type: str  # as schemas.txt spells it, like NUMERIC(10,2)
    nullable: bool

    @property
    def base(self) -> str:
        return self.type.split("(")[0]


@dataclass(frozen=True)
class Table:
    name: str
    columns: Tuple[Column, ...]
    row_count: int
    values: Dict[str, Tuple[str, ...]] = field(default_factory=dict, compare=False)  # each column's distinct values

    def has(self, column: str) -> bool:
        return any(c.name == column for c in self.columns)


# The fixture tables by name, in schemas.txt's order, with their rows' distinct values.
def read_schemas(directory: Path = FIXTURES) -> Dict[str, Table]:
    tables = {}
    for table in fixtures.read_fixtures(directory):
        cols = tuple(Column(c.name, c.type, c.nullable) for c in table.columns)
        values = {c.name: tuple(sorted({r[i] for r in table.rows if r[i] is not None})) for i, c in enumerate(cols)}
        tables[table.name] = Table(table.name, cols, len(table.rows), values)
    return tables


# The query model the names topic builds, renders and predicts from.

@dataclass(frozen=True)
class FromItem:
    table: str
    alias: Optional[str] = None

    @property
    def range_name(self) -> str:
        return self.alias or self.table


@dataclass(frozen=True)
class Ref:
    column: str
    qualifier: Optional[str] = None

    def sql(self) -> str:
        return f"{self.qualifier}.{self.column}" if self.qualifier else self.column


@dataclass(frozen=True)
class Pred:
    left: Ref
    op: str
    right: Union[Ref, str]  # a str is a literal's SQL

    def sql(self) -> str:
        right = self.right.sql() if isinstance(self.right, Ref) else self.right
        return f"{self.left.sql()} {self.op} {right}"

    def refs(self) -> List[Ref]:
        return [self.left] + ([self.right] if isinstance(self.right, Ref) else [])


@dataclass(frozen=True)
class SelectItem:
    ref: Optional[Ref]  # None is *, or t.* with star_of
    alias: Optional[str] = None
    star_of: Optional[str] = None  # the range name a t.* lists

    def sql(self) -> str:
        if self.ref is None:
            return f"{self.star_of}.*" if self.star_of else "*"
        return self.ref.sql() + (f" AS {self.alias}" if self.alias else "")


@dataclass(frozen=True)
class Query:
    items: Tuple[FromItem, ...]
    select: Tuple[SelectItem, ...]
    joined: bool = False  # JOIN ... ON chains onto the last comma item; else a comma list
    ons: Tuple[Tuple[Pred, ...], ...] = ()  # one per JOIN, for items[commas:]
    where: Tuple[Pred, ...] = ()
    order: Tuple[Ref, ...] = ()
    inner: bool = False  # writes INNER JOIN
    as_alias: bool = False  # writes FROM t AS x
    commas: int = 1  # with joined: the comma items before the JOINs

    # The comma items: all of them in a comma list, else those before the JOINs.
    @property
    def comma_count(self) -> int:
        return self.commas if self.joined else len(self.items)

    # What join j's ON sees: the last comma item and the tables joined so far.
    def on_scope(self, j: int) -> List[int]:
        return list(range(self.comma_count - 1, self.comma_count + j + 1))


def render(q: Query) -> str:
    def item(it: FromItem) -> str:
        return it.table + (f" {'AS ' if q.as_alias else ''}{it.alias}" if it.alias else "")

    select = ", ".join(s.sql() for s in q.select)
    source = ", ".join(item(it) for it in q.items[:q.comma_count])
    if q.joined:
        source += "".join(
            f" {'INNER ' if q.inner else ''}JOIN {item(it)} ON " + " AND ".join(p.sql() for p in on)
            for it, on in zip(q.items[q.comma_count:], q.ons))
    sql = f"SELECT {select} FROM {source}"
    if q.where:
        sql += " WHERE " + " AND ".join(p.sql() for p in q.where)
    if q.order:
        sql += " ORDER BY " + ", ".join(r.sql() for r in q.order)
    return sql


# Postgres's code for a reference over these FROM items, or None when it resolves.
def _ref_fault(ref: Ref, scope: Sequence[FromItem], schemas: Dict[str, Table]) -> Optional[str]:
    if ref.qualifier is not None:
        found = [it for it in scope if it.range_name == ref.qualifier]
        if not found:
            return "42P01"  # missing FROM-clause entry, or a table hidden by its alias
        return None if schemas[found[0].table].has(ref.column) else "42703"
    owners = [it for it in scope if schemas[it.table].has(ref.column)]
    if not owners:
        return "42703"
    return "42702" if len(owners) > 1 else None


# Postgres's first error for q, or None. Order: comma items, the JOIN chain (each table,
# then its ON over the chain so far), the chain against earlier items, SELECT, WHERE, ORDER BY.
def predict(q: Query, schemas: Dict[str, Table]) -> Optional[str]:
    def clashes(it: FromItem, among: Sequence[FromItem]) -> bool:
        return any(s.range_name == it.range_name for s in among)

    commas = q.comma_count
    before: List[FromItem] = []
    for it in q.items[:commas - 1]:
        if it.table not in schemas:
            return "42P01"
        if clashes(it, before):
            return "42712"
        before.append(it)
    chain = [q.items[commas - 1]]
    if chain[0].table not in schemas:
        return "42P01"
    for it, on in zip(q.items[commas:], q.ons):
        if it.table not in schemas:
            return "42P01"
        if clashes(it, chain):
            return "42712"
        chain.append(it)
        for pred in on:
            for ref in pred.refs():
                fault = _ref_fault(ref, chain, schemas)
                if fault:
                    return fault
    if any(clashes(it, before) for it in chain):
        return "42712"

    for s in q.select:
        if s.ref is None:
            if s.star_of is not None and all(it.range_name != s.star_of for it in q.items):
                return "42P01"
            continue
        fault = _ref_fault(s.ref, q.items, schemas)
        if fault:
            return fault
    for ref in [r for p in q.where for r in p.refs()] + list(q.order):
        fault = _ref_fault(ref, q.items, schemas)
        if fault:
            return fault
    return None


# The names topic: qualified and aliased columns, self-joins and * over the fixtures.

UNKNOWN = ("zz", "nope")  # no column, table or alias has these names
ALIASES = ("x", "y", "z")
OPS = ("=", "<>", "<", ">", "<=", ">=")
LITERALS = {
    "INTEGER": ("0", "1", "2", "3", "5", "8"),
    "BIGINT": ("0", "7", "12", "42", "100"),
    "NUMERIC": ("0.99", "1.50", "3.00", "5.00", "10.00"),
    "DOUBLE": ("0.0", "0.5", "1.5", "2.25"),
    "VARCHAR": ("'apple'", "'b'", "'cherry'", "'fig'", "'m'"),
    "DATE": ("DATE '2024-01-15'", "DATE '2024-03-01'", "DATE '2024-06-30'"),
}
BIG_TABLE_ROWS = 20  # a bigger table joins only on its first column, so answers stay short
INT32 = (-2**31, 2**31 - 1)  # wider integer literals are another topic's


# A literal of the column's type, mostly one of its values, so filters match.
def _literal(rng: random.Random, table: Table, column: Column) -> str:
    def usable(v: str) -> bool:
        return column.base not in ("INTEGER", "BIGINT") or INT32[0] <= int(v) <= INT32[1]

    own = [v for v in table.values.get(column.name, ()) if usable(v)]
    if not own or rng.random() < 0.3:
        return rng.choice(LITERALS[column.base])
    value = rng.choice(own)
    if column.base == "VARCHAR":
        return "'" + value.replace("'", "''") + "'"
    return f"DATE '{value}'" if column.base == "DATE" else value


# A reference to a column of it; sometimes bare, when unique in scope.
def _ref(rng: random.Random, schemas: Dict[str, Table], it: FromItem, column: str, scope: Sequence[FromItem]) -> Ref:
    unique = sum(schemas[s.table].has(column) for s in scope) == 1
    return Ref(column) if unique and rng.random() < 0.4 else Ref(column, it.range_name)


# An equality joining item new to an earlier one, from item first on, on columns
# of one type; a filter on the new item when no columns share a type.
def _link(rng: random.Random, schemas: Dict[str, Table], items: Sequence[FromItem], new: int, scope: Sequence[FromItem],
          first: int = 0) -> Pred:
    def joinable(it: FromItem) -> Tuple[Column, ...]:
        table = schemas[it.table]
        return table.columns[:1] if table.row_count > BIG_TABLE_ROWS else table.columns

    pairs = [(j, a, b) for j in range(first, new) for a in joinable(items[j]) for b in joinable(items[new]) if a.base == b.base]
    if not pairs:
        return _filter(rng, schemas, items[new], scope)
    preferred = [p for p in pairs if p[1].name == p[2].name]
    j, a, b = rng.choice(preferred if preferred and rng.random() < 0.6 else pairs)
    return Pred(_ref(rng, schemas, items[j], a.name, scope), "=", _ref(rng, schemas, items[new], b.name, scope))


# A comparison of one column of it with a literal of its type.
def _filter(rng: random.Random, schemas: Dict[str, Table], it: FromItem, scope: Sequence[FromItem]) -> Pred:
    column = rng.choice(schemas[it.table].columns)
    return Pred(_ref(rng, schemas, it, column.name, scope), rng.choice(OPS), _literal(rng, schemas[it.table], column))


# FROM items for one of the shapes: one table, a self-join, two tables or three.
def _items(rng: random.Random, schemas: Dict[str, Table]) -> List[FromItem]:
    # An empty table comes up a third as often as the others.
    pool = [n for n in schemas for _ in range(3 if schemas[n].row_count else 1)]
    small = [n for n in pool if schemas[n].row_count <= BIG_TABLE_ROWS]

    def distinct(choices: List[str], n: int) -> List[str]:
        picked: List[str] = []
        while len(picked) < n:
            name = rng.choice(choices)
            if name not in picked:
                picked.append(name)
        return picked

    shape = rng.random()
    if shape < 0.3:
        tables = [rng.choice(pool)]
    elif shape < 0.45:
        tables = [rng.choice(pool)] * 2
    elif shape < 0.8:
        tables = distinct(pool, 2)
    else:
        tables = distinct(small, 3)
    aliased = [len(set(tables)) < len(tables) or rng.random() < 0.5 for _ in tables]
    aliases = iter(ALIASES)
    return [FromItem(t, next(aliases) if a else None) for t, a in zip(tables, aliased)]


# A clean query: joins linked, a few filters, columns, * or t.*, maybe sorted.
# Three tables joined may start as two comma items, the JOIN chaining onto the second.
def _clean_query(rng: random.Random, schemas: Dict[str, Table]) -> Query:
    items = _items(rng, schemas)
    joined = len(items) > 1 and rng.random() < 0.5
    commas = 2 if joined and len(items) == 3 and rng.random() < 0.4 else 1
    if not joined:
        commas = len(items)
    ons: List[Tuple[Pred, ...]] = []
    where: List[Pred] = []
    for i in range(1, len(items)):
        if i >= commas:
            scope = items[commas - 1:i + 1]
            on = [_link(rng, schemas, items, i, scope, first=commas - 1)]
            if rng.random() < 0.2:
                on.append(_filter(rng, schemas, items[i], scope))
            ons.append(tuple(on))
        else:
            where.append(_link(rng, schemas, items, i, items))
    for _ in range(rng.choice((0, 0, 1, 1, 2))):
        where.append(_filter(rng, schemas, rng.choice(items), items))

    def query(select: Tuple[SelectItem, ...], order: Tuple[Ref, ...]) -> Query:
        return Query(tuple(items), select, joined, tuple(ons), tuple(where), order, rng.random() < 0.3, rng.random() < 0.3,
                     commas if joined else 1)

    if rng.random() < 0.12:
        return query((SelectItem(None),), ())
    starred: List[FromItem] = []
    if rng.random() < 0.12:
        starred = [rng.choice(items)]
    picks = [(it, rng.choice(schemas[it.table].columns).name) for it in (rng.choice(items) for _ in range(rng.randint(0 if starred else 1, 3)))]
    select = tuple(SelectItem(None, star_of=it.range_name) for it in starred)
    select += tuple(SelectItem(_ref(rng, schemas, it, col, items), f"c{n}" if rng.random() < 0.25 else None)
                    for n, (it, col) in enumerate(picks, start=1))
    order: Tuple[Ref, ...] = ()
    if rng.random() < 0.4:
        # Every selected column, so ties are equal rows.
        listed = [(it, c.name) for it in starred for c in schemas[it.table].columns] + picks
        order = tuple(dict.fromkeys(Ref(col, it.range_name) for it, col in listed))
    return query(select, order)


# The places a reference can go wrong: (where, scope), where says which reference.
def _spots(q: Query) -> List[Tuple[Tuple, Sequence[FromItem]]]:
    spots = [(("select", i), q.items) for i, s in enumerate(q.select) if s.ref is not None]
    spots += [(("where", i), q.items) for i in range(len(q.where))]
    if q.joined:
        spots += [(("on", j, k), [q.items[i] for i in q.on_scope(j)]) for j, on in enumerate(q.ons) for k in range(len(on))]
    return spots


# q with the reference at spot replaced by ref.
def _put(q: Query, spot: Tuple, ref: Ref) -> Query:
    if spot[0] == "select":
        select = list(q.select)
        select[spot[1]] = replace(select[spot[1]], ref=ref)
        return replace(q, select=tuple(select))
    if spot[0] == "where":
        where = list(q.where)
        where[spot[1]] = replace(where[spot[1]], left=ref)
        return replace(q, where=tuple(where))
    ons = [list(on) for on in q.ons]
    ons[spot[1]][spot[2]] = replace(ons[spot[1]][spot[2]], left=ref)
    return replace(q, ons=tuple(tuple(on) for on in ons))


# q with one ON term replaced by pred.
def _put_on(q: Query, j: int, k: int, pred: Pred) -> Query:
    ons = [list(on) for on in q.ons]
    ons[j][k] = pred
    return replace(q, ons=tuple(tuple(on) for on in ons))


# q with an ON term naming a later JOIN's table or an earlier comma item, which it can't
# see; or a bare name one seen item shares with an unseen one, which reads the seen one.
def _out_of_reach(rng: random.Random, schemas: Dict[str, Table], q: Query) -> Optional[Query]:
    if not q.joined:
        return None
    spots = []
    for j, on in enumerate(q.ons):
        seen = q.on_scope(j)
        hidden = [i for i in range(len(q.items)) if i not in seen]
        spots += [(j, k, seen, hidden) for k in range(len(on)) if hidden]
    if not spots:
        return None
    j, k, seen, hidden = rng.choice(spots)
    visible = [q.items[i] for i in seen]
    away = q.items[rng.choice(hidden)]

    def owners(name: str, among: Sequence[FromItem]) -> int:
        return sum(schemas[it.table].has(name) for it in among)

    names = sorted({c.name for c in schemas[away.table].columns})
    only_away = [n for n in names if owners(n, visible) == 0]
    shared_once = [n for n in names if owners(n, visible) == 1]
    roll = rng.random()
    if roll < 0.4 or (not only_away and not shared_once):
        return _put(q, ("on", j, k), Ref(rng.choice(names), away.range_name))
    if roll < 0.7 and only_away or not shared_once:
        return _put(q, ("on", j, k), Ref(rng.choice(only_away)))
    name = rng.choice(shared_once)
    owner = next(it for it in visible if schemas[it.table].has(name))
    column = next(c for c in schemas[owner.table].columns if c.name == name)
    return _put_on(q, j, k, Pred(Ref(name), rng.choice(OPS), _literal(rng, schemas[owner.table], column)))


# q with one fault of this kind, or None when its shape can't take it.
def _fault(rng: random.Random, schemas: Dict[str, Table], q: Query, kind: str) -> Optional[Query]:
    if kind == "reach":
        return _out_of_reach(rng, schemas, q)
    if kind == "42712":
        if len(q.items) < 2:
            return None
        k = rng.randrange(1, len(q.items))
        earlier = q.items[rng.randrange(k)]
        later = q.items[k]
        # The later item takes the earlier one's range name; table names drop their alias.
        alias = None if later.table == earlier.range_name else earlier.range_name
        items = list(q.items)
        items[k] = FromItem(later.table, alias)
        return replace(q, items=tuple(items))

    spots = _spots(q)
    if not spots:
        return None
    spot, scope = rng.choice(spots)
    if kind == "42702":
        shared = sorted({c.name for it in scope for c in schemas[it.table].columns
                         if sum(schemas[s.table].has(c.name) for s in scope) > 1})
        return _put(q, spot, Ref(rng.choice(shared))) if shared else None
    if kind == "42703":
        it = rng.choice(list(scope))
        missing = sorted({c.name for t in schemas.values() for c in t.columns} - {c.name for c in schemas[it.table].columns})
        choice = rng.random()
        if choice < 0.35:
            return _put(q, spot, Ref(rng.choice(UNKNOWN)))
        if choice < 0.6 or not missing:
            return _put(q, spot, Ref(rng.choice(UNKNOWN), it.range_name))
        return _put(q, spot, Ref(rng.choice(missing), it.range_name))
    # 42P01: a qualifier naming nothing in FROM, or a table hidden behind its alias.
    hidden = [it for it in scope if it.alias and all(s.range_name != it.table for s in q.items)]
    column = rng.choice(schemas[scope[0].table].columns).name
    if hidden and rng.random() < 0.5:
        it = rng.choice(hidden)
        return _put(q, spot, Ref(rng.choice(schemas[it.table].columns).name, it.table))
    return _put(q, spot, Ref(column, rng.choice(UNKNOWN)))


# One names block: a clean query, maybe given one fault, with its predicted kind.
def names_case(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[Query, "sql_file.Case"]:
    q = _clean_query(rng, schemas)
    kind = rng.choices(["", "42702", "42703", "42P01", "42712", "reach"], weights=[50, 13, 13, 14, 10, 12])[0]
    if kind:
        q = _fault(rng, schemas, q, kind) or q
    state = predict(q, schemas)
    if state:
        return q, sql_file.Case("error", render(q), state=state)
    return q, sql_file.Case("query", render(q), ordered=bool(q.order))


# Each topic gives one (query, unrecorded case) per call from its generator.
TOPICS: Dict[str, Callable[[random.Random, Dict[str, Table]], Tuple[Query, "sql_file.Case"]]] = {
    "names": names_case,
}


# A topic's file as items: a header, then count blocks labelled g001 on, no repeats.
def generate(topic: str, seed: int, count: int, schemas: Optional[Dict[str, Table]] = None) -> List:
    make = TOPICS[topic]
    schemas = schemas or read_schemas()
    rng = random.Random(seed)
    items: List = [f"# Generated by bench/sql_check/generate.py --topic {topic} --seed {seed} --count {count}.",
                   "# Don't edit it by hand: change the generator, write the file again, then record it.",
                   ""]
    seen = set()
    draws = 0
    while len(seen) < count:
        draws += 1
        if draws > 100 * count + 100:
            raise RuntimeError(f"the {topic} topic keeps repeating itself; it can't write {count} different blocks")
        _, case = make(rng, schemas)
        if case.sql in seen:
            continue
        seen.add(case.sql)
        items.append(replace(case, label=f"g{len(seen):03d}"))
    return items


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a seeded .test file for the SQL harness.",
                                     epilog="Then record it: .venv/bin/python bench/sql_check/record_postgres.py <file>")
    parser.add_argument("--topic", required=True, choices=sorted(TOPICS), help="what the queries exercise")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True, help="how many blocks")
    parser.add_argument("--out", type=Path, help="where to write (default: test/sql/generated/<topic>.test)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out = args.out or OUT_DIR / f"{args.topic}.test"
    out.parent.mkdir(parents=True, exist_ok=True)
    items = generate(args.topic, args.seed, args.count)
    sql_file.write(out, items)
    kinds: Dict[str, int] = {}
    for case in sql_file.cases_of(items):
        key = case.state if case.kind == "error" else "query"
        kinds[key] = kinds.get(key, 0) + 1
    print(f"wrote {out}: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
