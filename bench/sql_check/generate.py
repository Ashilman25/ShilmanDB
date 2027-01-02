#!/usr/bin/env python3
#Writes a seeded .test file for the SQL harness, one topic at a time.

from __future__ import annotations

import argparse
import importlib.util
import random
import re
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
            for it, on in zip(q.items[q.comma_count:], q.ons)
        )
        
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
def _link(rng: random.Random, schemas: Dict[str, Table], items: Sequence[FromItem], new: int, scope: Sequence[FromItem], first: int = 0) -> Pred:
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
        return Query(tuple(items), select, joined, tuple(ons), tuple(where), order, rng.random() < 0.3, rng.random() < 0.3, commas if joined else 1)

    if rng.random() < 0.12:
        return query((SelectItem(None),), ())
    starred: List[FromItem] = []
    if rng.random() < 0.12:
        starred = [rng.choice(items)]
        
    picks = [(it, rng.choice(schemas[it.table].columns).name) for it in (rng.choice(items) for _ in range(rng.randint(0 if starred else 1, 3)))]
    select = tuple(SelectItem(None, star_of=it.range_name) for it in starred)
    select += tuple(SelectItem(_ref(rng, schemas, it, col, items), f"c{n}" if rng.random() < 0.25 else None) for n, (it, col) in enumerate(picks, start=1))
    order: Tuple[Ref, ...] = ()
    
    if rng.random() < 0.4:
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
        alias = None if later.table == earlier.range_name else earlier.range_name
        items = list(q.items)
        items[k] = FromItem(later.table, alias)
        return replace(q, items=tuple(items))

    spots = _spots(q)
    if not spots:
        return None
    spot, scope = rng.choice(spots)
    if kind == "42702":
        shared = sorted({c.name for it in scope for c in schemas[it.table].columns if sum(schemas[s.table].has(c.name) for s in scope) > 1})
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


# The shapes topic: ORDER BY, GROUP BY, HAVING, DISTINCT, DISTINCT ON, paging, distinct
# aggregates, SELECT without FROM and constant WHERE terms, one table or a join at a time.
# Every ordered block sorts by all its outputs, so its rows come in one order.

KEYED = ("t", "u", "p")  # tables whose id is unique: a DISTINCT ON can keep the smallest
NUMBERS = ("INTEGER", "BIGINT", "NUMERIC")  # exact sums; DOUBLE sums stay out of keys and HAVING

# Constants as Postgres and ShilmanDB both type them; NULL is never summed, sorted only in one row.
CONSTANTS = ("1", "2 + 3", "7 / 2", "-4", "2.50", "0.1 + 0.2", "'abc'", "DATE '2024-03-01'", "true", "false", "1 = 1", "CASE WHEN 1 < 2 THEN 'yes' ELSE 'no' END", "NULL")

# Terms that read no column, each with how it folds.
FALSE_TERMS = ("false", "1 = 0", "NULL", "1 IN (2, NULL)", "NOT true", "2 < 1", "'a' > 'b'", "(1 = NULL) IS NOT NULL", "1 NOT IN (2, NULL)", "(false AND 1 / 0 = 1)", "(NULL AND false)")
TRUE_TERMS = ("true", "1 = 1", "NOT false", "(NULL OR true)", "1 NOT IN (2, 3)", "0.1 + 0.2 = 0.3", "NULL IS NULL", "2 BETWEEN 1 AND 3", "CASE WHEN 1 = 1 THEN true ELSE false END", "(true OR 1 / 0 = 1)", "DATE '2024-01-01' < DATE '2024-02-01'")
SIMPLE_TERMS = ("false", "1 = 0", "NULL", "true", "1 = 1", "NOT false")  # for a LEFT join's ON


@dataclass(frozen=True)
class Out:
    sql: str  # the select item's expression
    alias: Optional[str] = None
    plain: Optional[str] = None  # the column's name when the item is one bare column

    def item(self) -> str:
        return self.sql + (f" AS {self.alias}" if self.alias else "")


@dataclass(frozen=True)
class ShapeQuery:
    sql: str
    ordered: bool
    state: Optional[str] = None  # Postgres's code, when it refuses


def _columns(table: Table, bases: Sequence[str] = ()) -> List[Column]:
    return [c for c in table.columns if not bases or c.base in bases]


# An expression over one column, of the column's own kind, or the column itself.
def _expr(rng: random.Random, column: Column, name: str) -> str:
    base = column.base
    if base in ("INTEGER", "BIGINT"):
        forms = (name, name, f"{name} + 1", f"{name} * 2", f"{name} / 2", f"-{name}", f"{name} - 3")
    elif base == "NUMERIC":
        forms = (name, name, f"{name} * 2", f"{name} + 1", f"-{name}")
    elif base == "DOUBLE":
        forms = (name, name, f"{name} * 2")
    elif base == "VARCHAR":
        forms = (name, name, f"CASE WHEN {name} < 'm' THEN 'early' ELSE 'late' END")
    else:
        forms = (name,)
    return rng.choice(forms)


# An output for one column: the column, or an expression over it; maybe aliased.
def _out(rng: random.Random, column: Column, alias: str, qualifier: Optional[str] = None) -> Out:
    name = f"{qualifier}.{column.name}" if qualifier else column.name
    sql = _expr(rng, column, name)
    return Out(sql, alias if rng.random() < 0.3 else None, column.name if sql == name and not qualifier else None)


# One sort key's direction and NULL order, maybe written out.
def _direction(rng: random.Random) -> str:
    out = rng.choice(("", "", " ASC", " DESC", " DESC"))
    roll = rng.random()
    if roll < 0.2:
        out += " NULLS FIRST"
    elif roll < 0.35:
        out += " NULLS LAST"
    return out


# How a sort key names output i: its position, its alias or its bare column.
def _name_of(rng: random.Random, outs: Sequence[Out], i: int) -> str:
    names = [str(i + 1)]
    if outs[i].alias:
        names.append(outs[i].alias)
    elif outs[i].plain and sum(o.plain == outs[i].plain or o.alias == outs[i].plain for o in outs) == 1:
        names.append(outs[i].plain)
    return rng.choice(names)


# ORDER BY: the leading keys given, then every output not yet named, by position.
def _order_by(outs: Sequence[Out], lead: Sequence[Tuple[str, Optional[int]]]) -> str:
    named = {i for _, i in lead if i is not None}
    keys = [sql for sql, _ in lead] + [str(i + 1) for i in range(len(outs)) if i not in named]
    return " ORDER BY " + ", ".join(keys)


# A paging clause, about a third of the time.
def _paging(rng: random.Random) -> str:
    if rng.random() > 0.35:
        return ""
    n = rng.choice((0, 1, 2, 3, 5))
    m = rng.choice((0, 1, 2, 4, 9, 40))
    return rng.choice((f" LIMIT {n}", f" LIMIT {n} OFFSET {m}", f" OFFSET {m}", f" OFFSET {m} ROWS FETCH FIRST {n} ROWS ONLY", f" FETCH NEXT {n} ROWS ONLY", f" LIMIT ALL OFFSET {m}", f" OFFSET {m} LIMIT {n}"))


# A WHERE clause: nothing, a filter on one column, or that and a constant term.
def _where(rng: random.Random, table: Table) -> str:
    terms = []
    if rng.random() < 0.4:
        column = rng.choice(table.columns)
        terms.append(f"{column.name} {rng.choice(OPS)} {_literal(rng, table, column)}")
        
    if rng.random() < 0.15:
        terms.insert(rng.randrange(len(terms) + 1), rng.choice(FALSE_TERMS + TRUE_TERMS))
    return " WHERE " + " AND ".join(terms) if terms else ""


# A table for one query; the empty one comes up now and then.
def _table(rng: random.Random, schemas: Dict[str, Table], names: Sequence[str] = ()) -> Table:
    pool = list(names or schemas)
    return schemas[rng.choice([n for n in pool for _ in range(4 if schemas[n].row_count else 1)])]


# ORDER BY positions, aliases, bare columns, hidden keys, NULLS FIRST / LAST; maybe paged.
def _ordered_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    table = _table(rng, schemas)
    outs = [_out(rng, rng.choice(table.columns), f"c{n}") for n in range(1, rng.randint(1, 3) + 1)]
    lead: List[Tuple[str, Optional[int]]] = []
    for _ in range(rng.randint(1, 2)):
        if rng.random() < 0.3:
            column = rng.choice(table.columns)  # a key that isn't selected, sorted on, then dropped
            lead.append((_expr(rng, column, column.name) + _direction(rng), None))
        else:
            i = rng.randrange(len(outs))
            lead.append((_name_of(rng, outs, i) + _direction(rng), i))
            
    sql = f"SELECT {', '.join(o.item() for o in outs)} FROM {table.name}{_where(rng, table)}{_order_by(outs, lead)}{_paging(rng)}"
    return ShapeQuery(sql, True)


# Aggregates of a table's columns: never AVG in a sort or HAVING, whose doubles may tie differently.
def _aggregates(rng: random.Random, table: Table, count: int, qualifier: Optional[str] = None) -> List[str]:
    q = f"{qualifier}." if qualifier else ""
    picks = []
    for _ in range(count):
        column = rng.choice(table.columns)
        kinds = ["count(*)", f"count({q}{column.name})", f"min({q}{column.name})", f"max({q}{column.name})"]
        if column.base in NUMBERS:
            kinds += [f"sum({q}{column.name})", f"sum({q}{column.name})"]
        picks.append(rng.choice(kinds))
        
    return picks


# A HAVING over aggregates, or none.
def _having(rng: random.Random, table: Table) -> str:
    if rng.random() > 0.35:
        return ""
    
    numbers = _columns(table, ("INTEGER", "BIGINT"))
    column = rng.choice(numbers) if numbers else None
    forms = [f"count(*) > {rng.choice((1, 2, 3))}", "count(*) >= 1"]
    if column is not None:
        forms += [f"sum({column.name}) > {rng.choice((0, 5, 20))}", f"max({column.name}) >= {rng.choice((1, 3, 8))}", f"min({column.name}) IS NOT NULL", f"count({column.name}) < count(*)"]
    return " HAVING " + " AND ".join(rng.sample(forms, rng.choice((1, 1, 2))))


# GROUP BY columns, expressions, positions and aliases, with HAVING and sorted aggregates.
def _grouped_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    table = _table(rng, schemas)
    key_columns = rng.sample([c for c in table.columns if c.base != "DOUBLE"], rng.choice((1, 1, 2)))
    keys = [_out(rng, c, f"g{n}") for n, c in enumerate(key_columns, start=1)]
    aggs = [Out(a, f"a{n}" if rng.random() < 0.3 else None) for n, a in enumerate(_aggregates(rng, table, rng.randint(1, 2)), start=1)]
    hidden_key = len(keys) > 1 and rng.random() < 0.2  # one key grouped on but not selected
    outs = (keys[:-1] if hidden_key else keys) + aggs
    if rng.random() < 0.15:
        outs = aggs + outs[:len(outs) - len(aggs)]  # aggregates first: positions still name keys

    # A key by its expression, or by the position or alias of its output.
    def group_name(k: int) -> str:
        i = next((j for j, o in enumerate(outs) if o is keys[k]), None)
        if i is None:
            return keys[k].sql
        
        forms = [keys[k].sql, str(i + 1)]
        if keys[k].alias:
            forms.append(keys[k].alias)
        return rng.choice(forms)

    lead: List[Tuple[str, Optional[int]]] = []
    if rng.random() < 0.6:
        i = rng.randrange(len(outs))
        lead.append((_name_of(rng, outs, i) + _direction(rng), i))
    if rng.random() < 0.3:
        lead.append((rng.choice(_aggregates(rng, table, 1)) + _direction(rng), None))  # an aggregate sorted on, maybe hidden
    sql = (f"SELECT {', '.join(o.item() for o in outs)} FROM {table.name}{_where(rng, table)} GROUP BY {', '.join(group_name(k) for k in range(len(keys)))}{_having(rng, table)}{_order_by(outs, lead)}{_paging(rng)}")
    return ShapeQuery(sql, True)


# SELECT DISTINCT over columns and expressions, sorted by outputs; maybe paged.
def _distinct_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    table = _table(rng, schemas)
    outs = [_out(rng, rng.choice(table.columns), f"c{n}") for n in range(1, rng.randint(1, 3) + 1)]
    lead = []
    if rng.random() < 0.6:
        i = rng.randrange(len(outs))
        lead.append((_name_of(rng, outs, i) + _direction(rng), i))
        
    sql = f"SELECT DISTINCT {', '.join(o.item() for o in outs)} FROM {table.name}{_where(rng, table)}{_order_by(outs, lead)}{_paging(rng)}"
    return ShapeQuery(sql, True)


# DISTINCT ON keys, sorted first, then the smallest id or every other output picks the row kept.
def _distinct_on_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    table = _table(rng, schemas)
    columns = rng.sample(table.columns, min(len(table.columns), rng.randint(2, 3)))
    outs = [_out(rng, c, f"c{n}") for n, c in enumerate(columns, start=1)]
    key_count = rng.choice((1, 1, 2)) if len(outs) > 2 else 1
    on, lead = [], []
    for i in range(key_count):
        name = rng.choice([str(i + 1), outs[i].sql] + ([outs[i].alias] if outs[i].alias else []))
        on.append(name)
        lead.append((name + _direction(rng), i))
        
    if table.name in KEYED and rng.random() < 0.5:
        lead.append(("id" + rng.choice(("", " DESC")), None))  # a hidden key: the row kept is fixed
        
    sql = (f"SELECT DISTINCT ON ({', '.join(on)}) {', '.join(o.item() for o in outs)} FROM {table.name}{_where(rng, table)}{_order_by(outs, lead)}{_paging(rng)}")
    return ShapeQuery(sql, True)


# agg(DISTINCT x) over one x a level, beside plain COUNT, SUM, MIN and MAX; global or grouped.
def _distinct_aggregate_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    table = _table(rng, schemas)
    x = rng.choice(table.columns)
    funcs = ["count", "min", "max"] + (["sum", "avg"] if x.base in NUMBERS else [])
    
    aggs = [f"{f}(DISTINCT {x.name})" for f in rng.sample(funcs, rng.choice((1, 1, 2)))]
    aggs += _aggregates(rng, table, rng.choice((0, 1, 2)))
    rng.shuffle(aggs)
    having = f" HAVING count(DISTINCT {x.name}) > {rng.choice((0, 1, 2))}" if rng.random() < 0.25 else ""
    if rng.random() < 0.35:
        return ShapeQuery(f"SELECT {', '.join(aggs)} FROM {table.name}{_where(rng, table)}{having}", False)
    
    key = rng.choice([c for c in table.columns if c.base != "DOUBLE" and c.name != x.name])
    outs = [Out(key.name, plain=key.name)] + [Out(a) for a in aggs]
    lead = [("1" + _direction(rng), 0)] if rng.random() < 0.5 else []
    sql = f"SELECT {', '.join(o.item() for o in outs)} FROM {table.name}{_where(rng, table)} GROUP BY {key.name}{having}{_order_by(outs, lead)}{_paging(rng)}"
    return ShapeQuery(sql, True)


# SELECT without FROM: constants or aggregates of constants, maybe filtered, sorted or paged.
def _no_from_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    where = f" WHERE {rng.choice(FALSE_TERMS + TRUE_TERMS)}" if rng.random() < 0.4 else ""
    if rng.random() < 0.3:
        aggs = rng.sample(("count(*)", "sum(2)", "min(3)", "max(4)", "count(DISTINCT 1)", "sum(1.50)", "count(5)"), rng.choice((1, 2)))
        having = " HAVING count(*) > 0" if rng.random() < 0.2 else ""
        return ShapeQuery(f"SELECT {', '.join(aggs)}{where}{having}", False)
        
    outs = [Out(c, f"x{n}" if rng.random() < 0.4 else None) for n, c in enumerate(rng.sample(CONSTANTS, rng.randint(1, 3)), start=1)]
    distinct = "DISTINCT " if rng.random() < 0.15 else ""
    group = " GROUP BY " + ", ".join(str(i + 1) for i in range(len(outs))) if not distinct and rng.random() < 0.15 else ""
    tail = ""
    ordered = rng.random() < 0.4
    if ordered:
        tail = _order_by(outs, []) + _paging(rng)
    return ShapeQuery(f"SELECT {distinct}{', '.join(o.item() for o in outs)}{where}{group}{tail}", ordered)


# Constant terms in WHERE, in an inner ON or in a LEFT join's ON, over one, two or three tables.
def _constant_where_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    term = rng.choice(FALSE_TERMS + TRUE_TERMS)
    shape = rng.random()
    if shape < 0.4:
        table = _table(rng, schemas)
        source, qualifier, tables = table.name, None, [table]
        place = "where"
        
    elif shape < 0.8:
        a, b = rng.sample(["t", "u", "p"], 2)
        tables = [schemas[a], schemas[b]]
        place = rng.choice(("where", "where", "on", "left"))
        on = f"{a}.id = {b}.id"
        if place == "on":
            on += f" AND {term}"
        elif place == "left":
            term = rng.choice(SIMPLE_TERMS)
            on += f" AND {term}"
        source = f"{a} {'LEFT ' if place == 'left' else ''}JOIN {b} ON {on}"
        qualifier = a
        
    else:
        tables = [schemas["t"], schemas["u"], schemas["v"]]
        source = "t JOIN u ON t.id = u.id JOIN v ON v.k = u.k" if rng.random() < 0.5 else "t, u, v"
        qualifier = "t"
        place = "where"
        
    where_terms = [] if place != "where" else [term]
    if source == "t, u, v":
        where_terms = ["t.id = u.id", "v.k = t.k"] + where_terms
    where = " WHERE " + " AND ".join(where_terms) if where_terms else ""

    first = tables[0]
    if rng.random() < 0.5:
        q = qualifier or first.name
        aggs = _aggregates(rng, first, rng.randint(1, 2), qualifier=q if len(tables) > 1 else None)
        return ShapeQuery(f"SELECT {', '.join(aggs)} FROM {source}{where}", False)
    
    columns = rng.sample(first.columns, min(2, len(first.columns)))
    outs = [Out(f"{qualifier}.{c.name}" if len(tables) > 1 else c.name) for c in columns]
    if len(tables) > 1 and rng.random() < 0.5:
        other = tables[1]
        column = rng.choice(other.columns)
        outs.append(Out(f"{other.name}.{column.name}"))
    return ShapeQuery(f"SELECT {', '.join(o.item() for o in outs)} FROM {source}{where}{_order_by(outs, [])}{_paging(rng)}", True)


# One refusal Postgres gives in this order, in an otherwise good query.
def _refused_case(rng: random.Random, schemas: Dict[str, Table]) -> ShapeQuery:
    table = _table(rng, schemas, ("t", "u", "p", "v", "e"))
    column = rng.choice(table.columns)
    other = rng.choice([c for c in table.columns if c.name != column.name])
    kind = rng.choice(("22012", "22012", "42P10", "42P10g", "2201W", "2201X", "42803", "42P10d"))
    if kind == "22012":
        tail = rng.choice(("", f" AND {column.name} IS NOT NULL"))
        return ShapeQuery(f"SELECT {column.name} FROM {table.name} WHERE 1 / 0 = 1{tail} ORDER BY 1", False, "22012")
    if kind == "42P10":
        return ShapeQuery(f"SELECT {column.name}, {other.name} FROM {table.name} ORDER BY {rng.choice((3, 4, 0))}", False, "42P10")
    if kind == "42P10g":
        return ShapeQuery(f"SELECT {column.name}, count(*) FROM {table.name} GROUP BY {rng.choice((3, 0))}", False, "42P10")
    if kind == "42P10d":
        return ShapeQuery(f"SELECT DISTINCT {column.name} FROM {table.name} ORDER BY {other.name}", False, "42P10")
    if kind == "2201W":
        return ShapeQuery(f"SELECT {column.name} FROM {table.name} ORDER BY 1 LIMIT -{rng.choice((1, 3))}", False, "2201W")
    if kind == "2201X":
        return ShapeQuery(f"SELECT {column.name} FROM {table.name} ORDER BY 1 OFFSET -{rng.choice((1, 2))}", False, "2201X")
    return ShapeQuery(f"SELECT {column.name}, count(*) FROM {table.name}", False, "42803")


SHAPES: Tuple[Tuple[Callable[[random.Random, Dict[str, Table]], ShapeQuery], int], ...] = (
    (_ordered_case, 18), (_grouped_case, 18), (_distinct_case, 10), (_distinct_on_case, 10),
    (_distinct_aggregate_case, 12), (_no_from_case, 10), (_constant_where_case, 14), (_refused_case, 8),
)


# One shapes block: a query of one shape, ordered when it sorts, or a refusal.
def shapes_case(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[ShapeQuery, "sql_file.Case"]:
    make = rng.choices([s for s, _ in SHAPES], weights=[w for _, w in SHAPES])[0]
    q = make(rng, schemas)
    if q.state:
        return q, sql_file.Case("error", q.sql, state=q.state)
    return q, sql_file.Case("query", q.sql, ordered=q.ordered)


# The queries topic: derived tables, WITH, set operations and VALUES, alone and nested.
# A set operation's columns meet only their own kind, never a number of
# another scale, so equal values print alike. Every ordered block sorts by
# every output, by position.

KINDS = {"INTEGER": "int", "BIGINT": "int", "NUMERIC": "num", "DOUBLE": "dbl", "VARCHAR": "str", "DATE": "date"}
SET_OPS = ("UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL")
# Literals a VALUES row may hold, by kind; numbers keep the tables' two decimals.
VALUE_LITERALS = {
    "int": ("1", "2", "3", "5", "8", "NULL"),
    "str": ("'apple'", "'b'", "'kiwi'", "'fig'", "NULL"),
    "date": ("DATE '2024-03-01'", "DATE '2024-07-04'", "DATE '2024-01-15'", "NULL"),
    "num": ("1.50", "3.00", "9.99", "0.99", "NULL"),
}
JOINABLE = ("int", "str", "date")  # kinds a derived column joins a table on


@dataclass(frozen=True)
class QueriesQuery:
    sql: str
    ordered: bool
    outputs: int  # the top level's columns, which an ordered block sorts by
    state: Optional[str] = None  # Postgres's code, when it refuses


# A column's kind: int, num, dbl, str or date.
def _kind(column: Column) -> str:
    return KINDS[column.base]


# The tables holding a column of every kind asked, in schemas.txt's order.
def _tables_with(schemas: Dict[str, Table], kinds: Sequence[str]) -> List[Table]:
    return [t for t in schemas.values() if all(any(_kind(c) == k for c in t.columns) for k in kinds)]


# Kinds for a set operation's columns: one or two, doubles rarely.
def _kinds(rng: random.Random) -> List[str]:
    pool = ["int", "int", "int", "str", "str", "date", "num", "dbl"]
    first = rng.choice(pool)
    if rng.random() < 0.5:
        return [first]
    return [first, rng.choice([k for k in pool if k != "dbl" or first != "dbl"])]


# ORDER BY every position, in some order, each with a direction.
def _positions(rng: random.Random, outputs: int) -> str:
    keys = list(range(1, outputs + 1))
    rng.shuffle(keys)
    return " ORDER BY " + ", ".join(f"{k}{_direction(rng)}" for k in keys)


# A VALUES list of these kinds; each column holds a value, never only NULL.
def _values(rng: random.Random, kinds: Sequence[str]) -> str:
    rows = []
    for _ in range(rng.randint(1, 3)):
        rows.append([rng.choice(VALUE_LITERALS[k]) for k in kinds])

    for c, k in enumerate(kinds):
        if all(row[c] == "NULL" for row in rows):
            rows[0][c] = VALUE_LITERALS[k][0]

    return "VALUES " + ", ".join("(" + ", ".join(row) + ")" for row in rows)


# One branch giving columns of these kinds: a table's columns, maybe filtered or DISTINCT,
# sometimes bracketed with its own total ORDER BY and LIMIT; or a VALUES list.
# names: aliases for the columns, which a VALUES list can't take.
def _branch(rng: random.Random, schemas: Dict[str, Table], kinds: Sequence[str], names: Sequence[str] = ()) -> str:
    return _branch_from(rng, schemas, kinds, names)[0]


# _branch, and the table it read (None for VALUES). With table given, it reads that
# table's columns again, filtered when filtered is set, so an INTERSECT or EXCEPT meets
# rows of its own instead of a stranger's.
def _branch_from(rng: random.Random, schemas: Dict[str, Table], kinds: Sequence[str], names: Sequence[str] = (), table: Optional[Table] = None, filtered: bool = False) -> Tuple[str, Optional[Table]]:
    if table is None and not names and all(k in VALUE_LITERALS for k in kinds) and rng.random() < 0.15:
        return _values(rng, kinds), None

    # The empty table comes up an eighth as often as the others.
    if table is None:
        table = rng.choice([t for t in _tables_with(schemas, kinds) for _ in range(8 if t.row_count else 1)])
    columns = [rng.choice([c for c in table.columns if _kind(c) == k]) for k in kinds]
    items = [c.name + (f" AS {names[i]}" if names else "") for i, c in enumerate(columns)]
    sql = f"SELECT {'DISTINCT ' if rng.random() < 0.15 else ''}{', '.join(items)} FROM {table.name}"
    
    if filtered or rng.random() < 0.4:
        column = rng.choice(table.columns)
        sql += f" WHERE {column.name} {rng.choice(OPS)} {_literal(rng, table, column)}"

    if rng.random() < 0.12:
        sql = f"({sql}{_positions(rng, len(kinds))} LIMIT {rng.choice((1, 2, 3, 5))})"
    return sql, table


# Two or three branches joined by set operations; the last two bracketed sometimes.
# A branch after INTERSECT or EXCEPT mostly reads the first branch's table, filtered after
# EXCEPT, so fewer answers come out empty.
def _set_op(rng: random.Random, schemas: Dict[str, Table], kinds: Sequence[str], names: Sequence[str] = ()) -> str:
    first, table = _branch_from(rng, schemas, kinds, names)
    ops = [rng.choice(SET_OPS) for _ in range(rng.choice((1, 1, 2)))]
    branches = [first]
    for op in ops:
        own = table is not None and not op.startswith("UNION") and rng.random() < 0.6
        branches.append(_branch_from(rng, schemas, kinds, table=table if own else None, filtered=own and op.startswith("EXCEPT"))[0])
        
    if len(branches) == 3 and rng.random() < 0.3:
        return f"{branches[0]} {ops[0]} ({branches[1]} {ops[1]} {branches[2]})"

    sql = branches[0]
    for op, branch in zip(ops, branches[1:]):
        sql += f" {op} {branch}"
    return sql


# A paging clause for the queries topic: a third of the time, never LIMIT 0 and
# never an offset past the short answers these queries give.
def _rows_paging(rng: random.Random) -> str:
    if rng.random() > 0.35:
        return ""
    n = rng.choice((1, 2, 3, 5))
    m = rng.choice((0, 1, 2))
    return rng.choice((f" LIMIT {n}", f" LIMIT {n} OFFSET {m}", f" OFFSET {m}", f" OFFSET {m} ROWS FETCH FIRST {n} ROWS ONLY", f" FETCH NEXT {n} ROWS ONLY", f" LIMIT ALL OFFSET {m}", f" OFFSET {m} LIMIT {n}"))


# A set operation at the top, ordered and maybe paged, or not.
def _set_op_case(rng: random.Random, schemas: Dict[str, Table]) -> QueriesQuery:
    kinds = _kinds(rng)
    sql = _set_op(rng, schemas, kinds)
    if rng.random() < 0.3:
        return QueriesQuery(sql, False, len(kinds))
    return QueriesQuery(sql + _positions(rng, len(kinds)) + _rows_paging(rng), True, len(kinds))


# A query whose columns are named c1, c2: a set operation, one table's
# SELECT, or a VALUES list aliased where used. Returns its SQL and
# whether it needs those aliases.
def _named(rng: random.Random, schemas: Dict[str, Table], kinds: Sequence[str]) -> Tuple[str, bool]:
    names = [f"c{i}" for i in range(1, len(kinds) + 1)]
    roll = rng.random()
    if roll < 0.6:
        return _set_op(rng, schemas, kinds, names), False
    if roll < 0.8 or not all(k in VALUE_LITERALS for k in kinds):
        return _branch(rng, schemas, kinds, names).strip("()"), False

    return _values(rng, kinds), True


# A table column of this kind to join a derived column to, or None; never the empty table.
def _join_column(rng: random.Random, schemas: Dict[str, Table], kind: str) -> Optional[Tuple[Table, Column]]:
    pairs = [(t, c) for t in schemas.values() if 0 < t.row_count <= BIG_TABLE_ROWS for c in t.columns if _kind(c) == kind]
    return rng.choice(pairs) if pairs else None


# The outer query over x, a derived table or WITH query of columns
# c1, c2: its columns, filtered or joined, grouped, DISTINCT, or counted.
def _outer(rng: random.Random, schemas: Dict[str, Table], kinds: Sequence[str], source: str, x: str) -> QueriesQuery:
    cols = [f"{x}.c{i}" for i in range(1, len(kinds) + 1)]
    roll = rng.random()
    if roll < 0.15:
        return QueriesQuery(f"SELECT count(*), count({cols[0]}) FROM {source}", False, 2)
    if roll < 0.3:
        return QueriesQuery(f"SELECT {cols[0]}, count(*) FROM {source} GROUP BY {cols[0]}{_positions(rng, 2)}", True, 2)
    if roll < 0.4:
        return QueriesQuery(f"SELECT DISTINCT {', '.join(cols)} FROM {source}{_positions(rng, len(cols))}{_rows_paging(rng)}", True, len(cols))

    joined = _join_column(rng, schemas, kinds[0]) if kinds[0] in JOINABLE and roll < 0.55 else None
    if joined:
        table, column = joined
        how = rng.choice(("JOIN", "JOIN", "LEFT JOIN"))
        return QueriesQuery(f"SELECT {cols[0]}, {table.name}.{column.name} FROM {source} {how} {table.name} ON {cols[0]} = {table.name}.{column.name}{_positions(rng, 2)}", True, 2)

    where = ""
    if rng.random() < 0.4:
        values = VALUE_LITERALS.get(kinds[0])
        if values:
            where = f" WHERE {cols[0]} {rng.choice(('<>', '<', '>', '<=', '>='))} {rng.choice(values[:-1])}"

    return QueriesQuery(f"SELECT {', '.join(cols)} FROM {source}{where}{_positions(rng, len(cols))}{_rows_paging(rng)}", True, len(cols))


# A derived table: a set operation, a SELECT or a VALUES list in FROM.
def _derived_case(rng: random.Random, schemas: Dict[str, Table]) -> QueriesQuery:
    kinds = _kinds(rng)
    inner, aliased = _named(rng, schemas, kinds)
    names = ", ".join(f"c{i}" for i in range(1, len(kinds) + 1))
    source = f"({inner}) x" + (f" ({names})" if aliased else "")
    return _outer(rng, schemas, kinds, source, "x")


# A WITH query read once, twice (joined to itself or in a set operation),
# or by a second WITH query; maybe MATERIALIZED or NOT MATERIALIZED.
def _with_case(rng: random.Random, schemas: Dict[str, Table]) -> QueriesQuery:
    kinds = _kinds(rng)
    inner, aliased = _named(rng, schemas, kinds)
    names = ", ".join(f"c{i}" for i in range(1, len(kinds) + 1))
    head = f"WITH c{' (' + names + ')' if aliased else ''} AS {rng.choice(('', '', 'MATERIALIZED ', 'NOT MATERIALIZED '))}({inner})"
    roll = rng.random()

    if roll < 0.25:
        op = rng.choice(SET_OPS)
        q = f"{head} SELECT c1 FROM c {op} SELECT c1 FROM c"
        values = VALUE_LITERALS.get(kinds[0])
        if values and rng.random() < 0.6:
            q += f" WHERE c1 {rng.choice(OPS)} {rng.choice(values[:-1])}"
        return QueriesQuery(q + _positions(rng, 1), True, 1)

    if roll < 0.4 and kinds[0] in JOINABLE:
        how = rng.choice(("JOIN", "LEFT JOIN"))
        return QueriesQuery(f"{head} SELECT a.c1, b.c1 FROM (SELECT DISTINCT c1 FROM c) a {how} (SELECT DISTINCT c1 FROM c) b ON a.c1 = b.c1{_positions(rng, 2)}", True, 2)
    if roll < 0.55:
        values = VALUE_LITERALS.get(kinds[0])
        where = f" WHERE c1 {rng.choice(OPS)} {rng.choice(values[:-1])}" if values else ""
        return QueriesQuery(f"{head}, d AS (SELECT c1 FROM c{where}) SELECT c1 FROM d{_positions(rng, 1)}", True, 1)
    q = _outer(rng, schemas, kinds, "c", "c")
    return replace(q, sql=f"{head} {q.sql}")


# VALUES alone: maybe ordered and paged, filtered in FROM, or in a set operation.
def _values_case(rng: random.Random, schemas: Dict[str, Table]) -> QueriesQuery:
    kinds = [k for k in _kinds(rng) if k in VALUE_LITERALS] or ["int"]
    roll = rng.random()
    if roll < 0.35:
        sql = _values(rng, kinds)
        if rng.random() < 0.5:
            return QueriesQuery(sql, False, len(kinds))
        return QueriesQuery(sql + _positions(rng, len(kinds)) + _rows_paging(rng), True, len(kinds))

    # A filter on the first column that keeps rows: <> or a range, against one of its own values.
    if roll < 0.65:
        names = ", ".join(f"a{i}" for i in range(1, len(kinds) + 1))
        rows = _values(rng, kinds)
        own = [v for v in VALUE_LITERALS[kinds[0]][:-1] if f"({v}" in rows]
        bound = rng.choice(own or VALUE_LITERALS[kinds[0]][:-1])
        return QueriesQuery(f"SELECT * FROM ({rows}) v ({names}) WHERE a1 {rng.choice(('<>', '<=', '>='))} {bound}{_positions(rng, len(kinds))}", True, len(kinds))

    sql = f"{_values(rng, kinds)} {rng.choice(SET_OPS)} {_branch(rng, schemas, kinds)}"
    return QueriesQuery(sql + _positions(rng, len(kinds)), True, len(kinds))


# One refusal of a set operation, in an otherwise good query.
def _queries_refused_case(rng: random.Random, schemas: Dict[str, Table]) -> QueriesQuery:
    kind = rng.choice(("42601", "42804", "22P02", "0A000", "42703"))
    op = rng.choice(SET_OPS)
    if kind == "42601":
        return QueriesQuery(f"{_branch(rng, schemas, ['int', 'str'])} {op} {_branch(rng, schemas, ['int'])}", False, 0, "42601")
    if kind == "42804":
        return QueriesQuery(f"{_branch(rng, schemas, ['int'])} {op} {_branch(rng, schemas, ['str'])}", False, 0, "42804")
    if kind == "22P02":
        return QueriesQuery(f"{_branch(rng, schemas, ['int'])} {op} SELECT '{rng.choice(('x', 'one', '1.5'))}'", False, 0, "22P02")
    if kind == "0A000":
        return QueriesQuery(f"{_set_op(rng, schemas, ['int'], ['c1'])} ORDER BY c1 + 1", False, 0, "0A000")
    return QueriesQuery(f"{_branch(rng, schemas, ['int'], ['c1'])} {op} {_branch(rng, schemas, ['int'], ['c9'])} ORDER BY c9", False, 0, "42703")


QUERIES: Tuple[Tuple[Callable[[random.Random, Dict[str, Table]], QueriesQuery], int], ...] = (
    (_set_op_case, 34), (_derived_case, 24), (_with_case, 20), (_values_case, 12), (_queries_refused_case, 10),
)


# One queries block: a query, ordered when it sorts, or a refusal.
def queries_case(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[QueriesQuery, "sql_file.Case"]:
    make = rng.choices([s for s, _ in QUERIES], weights=[w for _, w in QUERIES])[0]
    q = make(rng, schemas)
    if q.state:
        return q, sql_file.Case("error", q.sql, state=q.state)
    return q, sql_file.Case("query", q.sql, ordered=q.ordered)


# The subqueries topic: EXISTS, IN, NOT IN, scalar, ANY and ALL subqueries, uncorrelated
# and correlated, in WHERE (alone, under NOT and OR, above a LEFT join), an inner join's ON,
# the select list and HAVING, over the fixtures, which hold NULLs. The outer item is o, the
# subquery's item i, a subquery inside it j. A scalar subquery gives one row at most (an
# aggregate, or a unique key), so none raises 21000 by chance; refusals are their own
# blocks. Every ordered block sorts by every output, by position.

SUB_KINDS = {"INTEGER": "int", "BIGINT": "int", "NUMERIC": "num", "VARCHAR": "str", "DATE": "date"}  # no DOUBLE
UNIQUE_IDS = ("t", "u", "p", "e")  # tables whose id is unique
# The empty table is rare: an empty outer item, or an empty subquery under IN or EXISTS, answers no row.
OUTER_WEIGHTS = {"t": 16, "u": 12, "v": 12, "w": 8, "p": 4, "e": 1}
INNER_WEIGHTS = {"t": 12, "u": 12, "v": 12, "w": 12, "p": 8, "e": 1}
QUANTIFIED = ("ANY", "SOME", "ALL")
SUB_OPS = ("=", "<>", "<", ">", "<=", ">=", "<>", "<=", ">=")  # comparing with a subquery's value keeps rows more often than =


@dataclass(frozen=True)
class SubQuery:
    sql: str
    ordered: bool
    outputs: int  # the top level's columns, which an ordered block sorts by
    state: Optional[str] = None  # Postgres's code, when it refuses


# The columns of a table a subquery query may read: every kind but DOUBLE.
def _sub_columns(table: Table, kind: Optional[str] = None) -> List[Column]:
    return [c for c in table.columns if c.base in SUB_KINDS and (kind is None or SUB_KINDS[c.base] == kind)]


# A table by weight, among those holding a column of the kind asked.
def _weighted(rng: random.Random, schemas: Dict[str, Table], weights: Dict[str, int], kind: Optional[str] = None) -> Table:
    names = [n for n, w in weights.items() for _ in range(w) if n in schemas and _sub_columns(schemas[n], kind)]
    return schemas[rng.choice(names)]


# A filter on one column of an item: a comparison with a literal, or IS [NOT] NULL on a
# column that holds NULLs (on any other, IS NULL keeps no row).
def _sub_filter(rng: random.Random, table: Table, name: str) -> str:
    column = rng.choice(_sub_columns(table))
    if column.nullable and rng.random() < 0.3:
        return f"{name}.{column.name} IS {rng.choice(('', 'NOT ', 'NOT '))}NULL"
    return f"{name}.{column.name} {rng.choice(SUB_OPS)} {_literal(rng, table, column)}"


# Columns of a and b of this kind whose values meet, as the outer_joins topic's links
# do; any two of the kind when none meet.
def _meeting(rng: random.Random, a: Table, b: Table, kind: str) -> Tuple[str, str]:
    pairs = [(x.name, y.name) for x in _sub_columns(a, kind) for y in _sub_columns(b, kind) if any((a.name, x.name) in g and (b.name, y.name) in g for g in LINK_GROUPS)]
    if pairs and rng.random() < 0.8:
        return rng.choice(pairs)
    return rng.choice(_sub_columns(a, kind)).name, rng.choice(_sub_columns(b, kind)).name


# The correlation between the subquery's item i and the outer item, as WHERE terms:
# an equality (maybe with a residual or a second key), an inequality, an expression key,
# an equality under OR, or a term reading only the outer row.
def _correlation(rng: random.Random, inner: Table, outer: Table, outer_name: str) -> List[str]:
    kinds = [k for k in ("int", "str", "date", "num") if _sub_columns(inner, k) and _sub_columns(outer, k)]
    kind = rng.choice([k for k in kinds for _ in range(4 if k == "int" else 1)])
    ic, oc = _meeting(rng, inner, outer, kind)
    roll = rng.random()
    
    if roll < 0.45:
        terms = [f"i.{ic} = {outer_name}.{oc}"]
        if rng.random() < 0.4:
            terms.append(_sub_filter(rng, inner, "i"))
        elif rng.random() < 0.2:
            pairs = [(a, b) for a in _sub_columns(inner) for b in _sub_columns(outer) if SUB_KINDS[a.base] == SUB_KINDS[b.base] and a.name != ic]
            if pairs:
                a, b = rng.choice(pairs)
                terms.append(f"i.{a.name} = {outer_name}.{b.name}")
        return terms
    
    if roll < 0.6:
        return [f"i.{ic} {rng.choice(('<>', '<', '>', '<=', '>='))} {outer_name}.{oc}"]
    if roll < 0.7 and kind == "int":
        return [f"i.{ic} = {outer_name}.{oc} + 1"]
    if roll < 0.82:
        return [f"(i.{ic} = {outer_name}.{oc} OR {_sub_filter(rng, inner, 'i')})"]
    
    column = rng.choice(_sub_columns(outer))
    if column.nullable and rng.random() < 0.4:
        own = f"{outer_name}.{column.name} IS {rng.choice(('', 'NOT '))}NULL"
    else:
        own = f"{outer_name}.{column.name} {rng.choice(OPS)} {_literal(rng, outer, column)}"
    return [own] + ([_sub_filter(rng, inner, "i")] if rng.random() < 0.5 else [])


# A subquery inside the subquery, over j: uncorrelated, or reading i alone (never the outer item).
def _nested(rng: random.Random, schemas: Dict[str, Table], inner: Table) -> str:
    kinds = [k for k in ("int", "str", "date") if _sub_columns(inner, k)]
    kind = rng.choice(kinds)
    column = rng.choice(_sub_columns(inner, kind)).name
    table = _weighted(rng, schemas, INNER_WEIGHTS, kind)
    other = rng.choice(_sub_columns(table, kind)).name
    roll = rng.random()
    
    if roll < 0.35:
        return f"i.{column} IN (SELECT j.{other} FROM {table.name} j)"
    if roll < 0.6:
        return f"EXISTS (SELECT 1 FROM {table.name} j WHERE j.{other} = i.{column})"
    if roll < 0.8:
        return f"NOT EXISTS (SELECT 1 FROM {table.name} j WHERE j.{other} = i.{column})"
    return f"i.{column} <= (SELECT max(j.{other}) FROM {table.name} j)"


# The WHERE of a subquery's query: its correlation (when correlated), maybe a filter and a nested subquery.
def _sub_where(rng: random.Random, schemas: Dict[str, Table], inner: Table, outer: Optional[Tuple[Table, str]]) -> List[str]:
    terms = _correlation(rng, inner, outer[0], outer[1]) if outer else []
    if not outer and rng.random() < 0.5:
        terms.append(_sub_filter(rng, inner, "i"))
        
    if rng.random() < 0.12:
        terms.append(_nested(rng, schemas, inner))
    return terms


# WHERE and the terms ANDed, or nothing.
def _where_sql(terms: Sequence[str]) -> str:
    return " WHERE " + " AND ".join(terms) if terms else ""


# A subquery giving rows of one column of this kind, for IN, ANY and ALL.
def _list_subquery(rng: random.Random, schemas: Dict[str, Table], kind: str, outer: Optional[Tuple[Table, str]]) -> str:
    inner = _weighted(rng, schemas, INNER_WEIGHTS, kind)
    column = rng.choice(_sub_columns(inner, kind)).name
    distinct = "DISTINCT " if rng.random() < 0.15 else ""
    return f"(SELECT {distinct}i.{column} FROM {inner.name} i{_where_sql(_sub_where(rng, schemas, inner, outer))})"


# A subquery for EXISTS: its select list is 1, *, or a column.
def _exists_subquery(rng: random.Random, schemas: Dict[str, Table], outer: Optional[Tuple[Table, str]]) -> str:
    inner = _weighted(rng, schemas, INNER_WEIGHTS)
    select = rng.choice(("1", "1", "*", f"i.{rng.choice(_sub_columns(inner)).name}"))
    return f"(SELECT {select} FROM {inner.name} i{_where_sql(_sub_where(rng, schemas, inner, outer))})"


# A scalar subquery of this kind, one row at most: an aggregate (maybe grouped by
# its correlated column), or a column picked by a unique id.
def _scalar_subquery(rng: random.Random, schemas: Dict[str, Table], kind: str, outer: Optional[Tuple[Table, str]]) -> str:
    if kind == "int" and rng.random() < 0.45:
        inner = _weighted(rng, schemas, INNER_WEIGHTS)
        where = _sub_where(rng, schemas, inner, outer)
        grouped = ""
        key = re.match(r"i\.(\w+) = \w+\.\w+$", where[0]) if outer and where else None
        
        if key and rng.random() < 0.8:
            grouped = f" GROUP BY i.{key.group(1)}"
        return f"(SELECT count(*) FROM {inner.name} i{_where_sql(where)}{grouped})"

    if rng.random() < 0.25:
        keyed = [n for n in UNIQUE_IDS if _sub_columns(schemas[n], kind)]
        inner = schemas[rng.choice(keyed)]
        column = rng.choice(_sub_columns(inner, kind)).name
        if outer:
            ids = _sub_columns(outer[0], "int")
            return f"(SELECT i.{column} FROM {inner.name} i WHERE i.id = {outer[1]}.{rng.choice(ids).name})"
        
        return f"(SELECT i.{column} FROM {inner.name} i WHERE i.id = {rng.choice(('1', '3', '7', '12'))})"

    inner = _weighted(rng, schemas, INNER_WEIGHTS, kind)
    column = rng.choice(_sub_columns(inner, kind)).name
    func = rng.choice(("max", "min", "sum") if kind in ("int", "num") else ("max", "min"))
    return f"(SELECT {func}(i.{column}) FROM {inner.name} i{_where_sql(_sub_where(rng, schemas, inner, outer))})"


# A column of the outer item of a kind its subqueries can meet.
def _outer_column(rng: random.Random, outer: Table, kinds: Sequence[str] = ("int", "int", "int", "str", "date", "num")) -> Column:
    usable = [k for k in kinds if _sub_columns(outer, k)]
    return rng.choice(_sub_columns(outer, rng.choice(usable)))


# A truth value holding a subquery: [NOT] EXISTS, [NOT] IN, a quantified comparison,
# or a comparison with a scalar subquery. Correlated to the outer item, or not.
def _sub_predicate(rng: random.Random, schemas: Dict[str, Table], outer: Table, name: str) -> str:
    correlated = (outer, name) if rng.random() < 0.6 else None
    roll = rng.random()
    if roll < 0.28:
        # Uncorrelated, NOT EXISTS keeps no row unless its subquery is empty, so it's rarer.
        negated = rng.random() < (0.5 if correlated else 0.1)
        return f"{'NOT ' if negated else ''}EXISTS {_exists_subquery(rng, schemas, correlated)}"
    
    column = _outer_column(rng, outer)
    kind = SUB_KINDS[column.base]
    x = f"{name}.{column.name}"
    
    if kind == "int" and rng.random() < 0.15:
        x = f"{x} + 1"
    if roll < 0.6:
        return f"{x} {rng.choice(('IN', 'NOT IN'))} {_list_subquery(rng, schemas, kind, correlated)}"
    if roll < 0.8:
        return f"{x} {rng.choice(SUB_OPS)} {rng.choice(QUANTIFIED)} {_list_subquery(rng, schemas, kind, correlated)}"
    return f"{x} {rng.choice(SUB_OPS)} {_scalar_subquery(rng, schemas, kind, correlated)}"


# A WHERE built round a subquery predicate: alone, beside a filter, under NOT or OR.
def _sub_where_clause(rng: random.Random, schemas: Dict[str, Table], outer: Table, name: str) -> str:
    pred = _sub_predicate(rng, schemas, outer, name)
    roll = rng.random()
    
    if roll < 0.45:
        return f" WHERE {pred}"
    if roll < 0.7:
        return f" WHERE {_sub_filter(rng, outer, name)} AND {pred}"
    if roll < 0.82:
        return f" WHERE NOT ({pred})"
    return f" WHERE {pred} OR {_sub_filter(rng, outer, name)}"


# ORDER BY every output by position, or no order a fifth of the time.
def _sub_order(rng: random.Random, outputs: int) -> Tuple[str, bool]:
    if rng.random() < 0.2:
        return "", False
    return _positions(rng, outputs), True


# The outer item's columns as outputs, qualified.
def _outer_outputs(rng: random.Random, outer: Table, name: str) -> List[str]:
    columns = _sub_columns(outer)
    picked = rng.sample(columns, min(len(columns), rng.randint(1, 3)))
    return [f"{name}.{c.name}" for c in picked]


# The outer item: its table, its range name (o or the table's own) and how FROM writes it.
def _outer_item(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[Table, str, str]:
    table = _weighted(rng, schemas, OUTER_WEIGHTS)
    name = "o" if rng.random() < 0.7 else table.name
    return table, name, table.name + (" o" if name == "o" else "")


# A subquery in WHERE over one table.
def _sub_where_case(rng: random.Random, schemas: Dict[str, Table]) -> SubQuery:
    outer, name, item = _outer_item(rng, schemas)
    outs = _outer_outputs(rng, outer, name)
    order, ordered = _sub_order(rng, len(outs))
    return SubQuery(f"SELECT {', '.join(outs)} FROM {item}{_sub_where_clause(rng, schemas, outer, name)}{order}", ordered, len(outs))


# A subquery's value as an output: EXISTS, IN, a quantified comparison, a scalar.
def _sub_value_case(rng: random.Random, schemas: Dict[str, Table]) -> SubQuery:
    outer, name, item = _outer_item(rng, schemas)
    outs = _outer_outputs(rng, outer, name)
    correlated = (outer, name) if rng.random() < 0.7 else None
    roll = rng.random()
    
    if roll < 0.25:
        value = f"EXISTS {_exists_subquery(rng, schemas, correlated)}"
    elif roll < 0.6:
        column = _outer_column(rng, outer)
        kind = SUB_KINDS[column.base]
        value = _scalar_subquery(rng, schemas, kind, correlated)
        if kind == "int" and rng.random() < 0.45:
            value += " + 1"
    else:
        column = _outer_column(rng, outer)
        kind = SUB_KINDS[column.base]
        how = rng.choice(("IN", "NOT IN", f"{rng.choice(OPS)} {rng.choice(QUANTIFIED)}"))
        value = f"{name}.{column.name} {how} {_list_subquery(rng, schemas, kind, correlated)}"
        
    outs.insert(rng.randrange(len(outs) + 1), value)
    where = f" WHERE {_sub_filter(rng, outer, name)}" if rng.random() < 0.3 else ""
    order, ordered = _sub_order(rng, len(outs))
    return SubQuery(f"SELECT {', '.join(outs)} FROM {item}{where}{order}", ordered, len(outs))


# Grouped outer query: HAVING or a group-level output reads a subquery, by the group key only.
def _sub_grouped_case(rng: random.Random, schemas: Dict[str, Table]) -> SubQuery:
    outer, name, item = _outer_item(rng, schemas)
    key = _outer_column(rng, outer, ("int", "int", "str", "date"))
    kind = SUB_KINDS[key.base]
    
    g = f"{name}.{key.name}"
    inner = _weighted(rng, schemas, INNER_WEIGHTS, kind)
    ic = rng.choice(_sub_columns(inner, kind)).name
    corr = f" WHERE i.{ic} = {g}" if rng.random() < 0.85 else ""  # uncorrelated, a HAVING compares with one constant
    roll = rng.random()
    
    if roll < 0.35:
        having = f" HAVING count(*) {rng.choice(SUB_OPS)} (SELECT count(*) FROM {inner.name} i{corr})"
        return SubQuery(f"SELECT {g}, count(*) FROM {item} GROUP BY {g}{having}{_positions(rng, 2)}", True, 2)
    if roll < 0.55:
        having = f" HAVING {rng.choice(('', 'NOT '))}EXISTS (SELECT 1 FROM {inner.name} i{corr})"
        return SubQuery(f"SELECT {g}, count(*) FROM {item} GROUP BY {g}{having}{_positions(rng, 2)}", True, 2)
    if roll < 0.75:
        having = f" HAVING {g} {rng.choice(('IN', 'NOT IN'))} (SELECT i.{ic} FROM {inner.name} i)"
        return SubQuery(f"SELECT {g}, count(*) FROM {item} GROUP BY {g}{having}{_positions(rng, 2)}", True, 2)
    value = f"(SELECT count(*) FROM {inner.name} i{corr})"
    return SubQuery(f"SELECT {g}, count(*), {value} FROM {item} GROUP BY {g}{_positions(rng, 3)}", True, 3)


# Two tables joined: the subquery in the inner join's ON, or in WHERE above a LEFT join
# reading the side it pads.
def _sub_join_case(rng: random.Random, schemas: Dict[str, Table]) -> SubQuery:
    outer, name, item = _outer_item(rng, schemas)
    other = _weighted(rng, schemas, OUTER_WEIGHTS, "int")
    
    a, b = _meeting(rng, outer, other, "int")
    outs = _outer_outputs(rng, outer, name)[:2] + [f"x.{rng.choice(_sub_columns(other)).name}"]
    order, ordered = _sub_order(rng, len(outs))
    
    if rng.random() < 0.5:
        pred = _sub_predicate(rng, schemas, outer, name)
        return SubQuery(f"SELECT {', '.join(outs)} FROM {item} JOIN {other.name} x ON {name}.{a} = x.{b} AND {pred}{order}", ordered, len(outs))
    
    pred = _sub_predicate(rng, schemas, other, "x")
    if rng.random() < 0.3:
        pred = f"({pred} OR x.{b} IS NULL)"
    return SubQuery(f"SELECT {', '.join(outs)} FROM {item} LEFT JOIN {other.name} x ON {name}.{a} = x.{b} WHERE {pred}{order}", ordered, len(outs))


# One refusal both engines give: a scalar or IN list too wide, operands of two kinds,
# two rows for a scalar, an ungrouped outer column.
def _sub_refused_case(rng: random.Random, schemas: Dict[str, Table]) -> SubQuery:
    kind = rng.choice(("42601", "42883", "21000", "42803"))
    outer, name, item = _outer_item(rng, {n: schemas[n] for n in ("t", "u", "p")})
    k = rng.choice(_sub_columns(outer, "int")).name
    if kind == "42601":
        if rng.random() < 0.5:
            return SubQuery(f"SELECT {name}.{k} FROM {item} WHERE {name}.{k} = (SELECT i.k, i.s FROM v i)", False, 0, "42601")
        return SubQuery(f"SELECT {name}.{k} FROM {item} WHERE {name}.{k} IN (SELECT i.k, i.s FROM {rng.choice(('v', 'w'))} i)", False, 0, "42601")
    
    if kind == "42883":
        return SubQuery(f"SELECT {name}.{k} FROM {item} WHERE {name}.{k} {rng.choice(('IN', '= ANY', '< ALL'))} (SELECT i.s FROM {rng.choice(('v', 'w'))} i)", False, 0, "42883")
    if kind == "21000":
        if rng.random() < 0.5:
            return SubQuery(f"SELECT {name}.id, (SELECT i.k FROM {rng.choice(('v', 'w'))} i) FROM {item}", False, 0, "21000")
        key = "grp" if outer.has("grp") else "k"  # each holds 1 or 2, which v holds twice
        return SubQuery(f"SELECT {name}.id, (SELECT i.s FROM v i WHERE i.k = {name}.{key}) FROM {item}", False, 0, "21000")
    
    group = rng.choice([c for c in _sub_columns(outer, "int") if c.name != "id"]).name
    return SubQuery(f"SELECT {name}.{group}, (SELECT count(*) FROM u i WHERE i.id = {name}.id) FROM {item} GROUP BY {name}.{group}", False, 0, "42803")


SUBQUERY_SHAPES: Tuple[Tuple[Callable[[random.Random, Dict[str, Table]], SubQuery], int], ...] = (
    (_sub_where_case, 40), (_sub_value_case, 25), (_sub_grouped_case, 10), (_sub_join_case, 15), (_sub_refused_case, 8),
)


# One subqueries block: a query, ordered when it sorts, or a refusal.
def subqueries_case(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[SubQuery, "sql_file.Case"]:
    make = rng.choices([s for s, _ in SUBQUERY_SHAPES], weights=[w for _, w in SUBQUERY_SHAPES])[0]
    q = make(rng, schemas)
    if q.state:
        return q, sql_file.Case("error", q.sql, state=q.state)
    return q, sql_file.Case("query", q.sql, ordered=q.ordered)



# The outer_joins topic: chains of 3 to 6 items over the fixtures, x1 to x6, joined by
# inner, LEFT, RIGHT, FULL and CROSS joins, ON or USING, after one or two comma items,
# with WHERE terms of mixed strictness: IS [NOT] NULL, comparisons, OR, NOT over AND and
# over OR. Every join but CROSS has a column equality across its sides, so RIGHT and FULL
# joins always have a key; every item past the first is tied to an earlier one, so answers
# stay short. Every ordered block sorts by every output, by position.

OJ_WEIGHTS = {"t": 16, "u": 16, "v": 12, "w": 12, "p": 4, "e": 1}  # the empty table pads every row it joins
JOIN_WORDS = {
    "INNER": ("JOIN", "JOIN", "INNER JOIN"),
    "LEFT": ("LEFT JOIN", "LEFT JOIN", "LEFT OUTER JOIN"),
    "RIGHT": ("RIGHT JOIN", "RIGHT JOIN", "RIGHT OUTER JOIN"),
    "FULL": ("FULL JOIN", "FULL JOIN", "FULL OUTER JOIN"),
}
JOIN_TYPE_WEIGHTS = (("INNER", 3), ("LEFT", 4), ("RIGHT", 2), ("FULL", 2), ("CROSS", 1))
UNIQUE_COLUMNS = {("t", "id"), ("u", "id"), ("p", "id"), ("e", "id")}
# Columns whose values meet: small integers, the fruit names, the short codes.
LINK_GROUPS = (
    {("t", "id"), ("t", "k"), ("u", "id"), ("u", "k"), ("u", "qty"), ("v", "k"), ("w", "k"), ("p", "id"), ("p", "grp"), ("e", "k"), ("e", "id")},
    {("t", "name"), ("u", "name")},
    {("v", "s"), ("w", "s"), ("e", "s")},
)
RANGE_OPS = ("<>", "<", ">", "<=", ">=", "<>", "<=", ">=")  # a WHERE comparison keeps rows more often than =
USING_NAMES = ("id", "k", "name", "s")  # shared names whose values meet


@dataclass(frozen=True)
class OuterJoinQuery:
    sql: str
    ordered: bool
    outputs: int  # the top level's columns, which an ordered block sorts by
    state: Optional[str] = None  # never set: every block answers


# An equality tying item new to one of the items before it, among those in reach:
# its columns of one kind, the new side unique when it can be, so rows don't multiply.
def _oj_link(rng: random.Random, tables: Sequence[Table], reach: Sequence[int], new: int) -> str:
    def meet(a: Column, b: Column, x: Table, y: Table) -> bool:
        return any((x.name, a.name) in g and (y.name, b.name) in g for g in LINK_GROUPS)

    pairs = []
    for j in reach:
        for a in _sub_columns(tables[j]):
            for b in _sub_columns(tables[new]):
                if meet(a, b, tables[j], tables[new]):
                    if (tables[new].name, b.name) in UNIQUE_COLUMNS or tables[new].name in ("v", "w"):
                        pairs.append((j, a, b))
                        
    j, a, b = rng.choice(pairs)
    return f"x{j + 1}.{a.name} = x{new + 1}.{b.name}"


# A WHERE term over the items: its strictness on each side varies. IS [NOT] NULL reads
# only a column that can be NULL: one that holds NULLs, or any column of an item an
# outer join can pad (on any other, IS NULL keeps no row).
def _oj_term(rng: random.Random, tables: Sequence[Table], padded: Sequence[int]) -> str:
    def column(i: int) -> Tuple[str, Column]:
        c = rng.choice(_sub_columns(tables[i]))
        return f"x{i + 1}.{c.name}", c

    def compare(i: int) -> str:
        name, c = column(i)
        return f"{name} {rng.choice(RANGE_OPS)} {_literal(rng, tables[i], c)}"

    # An arm under NOT ... OR must be false for the row to stay, so it's mostly false.
    def rare(i: int) -> str:
        name, c = column(i)
        return f"{name} {rng.choice(('=', '<', '>'))} {_literal(rng, tables[i], c)}"

    def nullable(i: int) -> List[Column]:
        return [c for c in _sub_columns(tables[i]) if i in padded or c.nullable]

    def null_column(i: int) -> str:
        return f"x{i + 1}.{rng.choice(nullable(i)).name}"

    # Two different items, so a term's arms can sit on a preserved side and a padded one.
    # An IS [NOT] NULL arm prefers a padded item.
    can_null = [n for n in range(len(tables)) if nullable(n)]
    roll = rng.random()
    if roll < 0.3 and can_null:
        i = rng.choice([n for n in can_null if n in padded] or can_null)
        return f"{null_column(i)} IS {'NOT ' if roll >= 0.09 else ''}NULL"

    i = rng.randrange(len(tables))
    j = rng.choice([n for n in range(len(tables)) if n != i])
    if roll < 0.42:
        return compare(i)
    if roll < 0.54:
        return f"({compare(i)} OR {compare(j)})"
    if roll < 0.64:
        return f"NOT ({compare(i)} AND {compare(j)})"
    j_null = [n for n in can_null if n != i]
    if roll < 0.72 and j_null:
        return f"NOT ({rare(i)} OR {null_column(rng.choice(j_null))} IS NULL)"
    
    # Not strict on i's item (true when it's padded), strict on j's.
    i_null = [n for n in can_null if n in padded] or can_null
    if roll < 0.82 and i_null:
        i = rng.choice(i_null)
        j = rng.choice([n for n in range(len(tables)) if n != i])
        return f"NOT ({null_column(i)} IS NOT NULL OR {rare(j)})"
    if roll < 0.9 or not i_null:
        return f"NOT ({rare(i)} OR {rare(j)})"
    i = rng.choice(i_null)
    j = rng.choice([n for n in range(len(tables)) if n != i])
    return f"({null_column(i)} IS NULL OR {compare(j)})"


# One outer_joins block: a chain, its WHERE, its outputs, ordered three times in four.
def outer_joins_case(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[OuterJoinQuery, "sql_file.Case"]:
    count = rng.choice((3, 3, 4, 4, 5, 6))
    pool = [n for n, w in OJ_WEIGHTS.items() for _ in range(w)]
    commas = 2 if rng.random() < 0.3 else 1
    
    # The empty table is never a comma item, and only a LEFT or FULL join brings it in.
    tables = [schemas[rng.choice([n for n in pool if n != "e" or i >= commas])] for i in range(count)]
    chain_start = commas - 1

    # The chain: each join's type, then ON a key (maybe with more) or USING a column
    # the chain so far holds once.
    names: Dict[str, int] = {c.name: 1 for c in tables[chain_start].columns}
    joins = []
    where: List[str] = []
    padded: List[int] = []  # items an outer join can pad
    for new in range(commas, count):
        kind = rng.choices([k for k, _ in JOIN_TYPE_WEIGHTS], weights=[w for _, w in JOIN_TYPE_WEIGHTS])[0]
        if tables[new].row_count == 0:
            kind = rng.choice(("LEFT", "FULL"))
            
        item = f"{tables[new].name} x{new + 1}"
        reach = list(range(chain_start, new))
        if kind in ("LEFT", "FULL"):
            padded.append(new)
        if kind in ("RIGHT", "FULL"):
            padded += [i for i in reach if i not in padded]
        if kind == "CROSS":
            joins.append(f" CROSS JOIN {item}")
            where.append(_oj_link(rng, tables, list(range(new)), new))
            
        else:
            # USING a column unique on the new side when it can be, as a link is, so rows don't multiply.
            shared = [c.name for c in tables[new].columns if names.get(c.name) == 1 and c.name in USING_NAMES and any(c.name == d.name and c.type == d.type for i in reach for d in tables[i].columns) and ((tables[new].name, c.name) in UNIQUE_COLUMNS or tables[new].name in ("v", "w"))]
            if shared and rng.random() < 0.3:
                using = rng.choice(shared)
                joins.append(f" {rng.choice(JOIN_WORDS[kind])} {item} USING ({using})")
                for c in tables[new].columns:
                    if c.name != using:
                        names[c.name] = names.get(c.name, 0) + 1
                continue
            
            on = [_oj_link(rng, tables, reach, new)]
            if kind == "FULL" and rng.random() < 0.2:
                on.append(_oj_link(rng, tables, reach, new))
            elif kind != "FULL" and rng.random() < 0.2:
                side = rng.choice((new, rng.choice(reach)))
                c = rng.choice(_sub_columns(tables[side]))
                on.append(f"x{side + 1}.{c.name} {rng.choice(RANGE_OPS)} {_literal(rng, tables[side], c)}")
            joins.append(f" {rng.choice(JOIN_WORDS[kind])} {item} ON " + " AND ".join(on))
            
        for c in tables[new].columns:
            names[c.name] = names.get(c.name, 0) + 1

    # A comma item before the chain is tied to it in WHERE; then 0 to 3 more terms.
    if commas == 2:
        where.insert(0, _oj_link(rng, tables, [rng.randrange(1, count)], 0))
    where += [_oj_term(rng, tables, padded) for _ in range(rng.choice((0, 1, 1, 1, 1, 2)))]

    # Outputs: 2 to 4 qualified columns of different items.
    picked = rng.sample(range(count), min(count, rng.randint(2, 4)))
    outs = [f"x{i + 1}.{rng.choice(_sub_columns(tables[i])).name}" for i in sorted(picked)]
    source = ", ".join(f"{tables[i].name} x{i + 1}" for i in range(commas)) + "".join(joins)
    sql = f"SELECT {', '.join(outs)} FROM {source}" + (" WHERE " + " AND ".join(where) if where else "")
    q = OuterJoinQuery(sql + _positions(rng, len(outs)), True, len(outs)) if rng.random() < 0.75 else OuterJoinQuery(sql, False, len(outs))
    return q, sql_file.Case("query", q.sql, ordered=q.ordered)


# The windows topic: one or two window calls over a keyed fixture table, a join of two or a
# grouped query, some filtered on in a derived table, some inside a correlated subquery.
# A window whose function ties could change also sorts by each item's unique id; the others
# keep their ties about half the time. Every ordered block sorts by every output, by position.

RANKS = ("rank", "dense_rank", "percent_rank", "cume_dist")  # what ties don't change
PLACES = ("row_number", "ntile")
VALUES_AT = ("lag", "lead", "first_value", "last_value", "nth_value")
WINDOW_FUNCS = RANKS + PLACES + VALUES_AT + ("count", "sum", "avg", "min", "max")
WINDOW_WEIGHTS = {"t": 14, "u": 10, "p": 8, "e": 1}  # tables whose id is unique
POSITIVE = {"t": "k", "u": "k", "p": "grp"}  # a bucket count or distance: over 0, t's NULL twice
WINDOW_DEFAULTS = {"int": ("0", "-1", "99"), "num": ("0.5", "-1"), "dbl": ("0.5", "-1"), "str": ("'none'",), "date": ("DATE '2024-01-01'",)}


@dataclass(frozen=True)
class WindowItem:
    name: str  # how a column of it is qualified; empty for a bare one
    table: Table

    def column(self, column: str) -> str:
        return f"{self.name}.{column}" if self.name else column


@dataclass(frozen=True)
class WindowQuery:
    sql: str
    ordered: bool
    outputs: int  # the top level's columns, which an ordered block sorts by


# A column of one of the items, with its SQL; of the kinds asked, or any.
def _window_column(rng: random.Random, items: Sequence[WindowItem], kinds: Sequence[str] = ()) -> Tuple[str, str]:
    found = [(item.column(c.name), _kind(c)) for item in items for c in item.table.columns if not kinds or _kind(c) in kinds]
    return rng.choice(found)


# A call's function and arguments, and whether rows tied in its window could change it.
def _window_call(rng: random.Random, items: Sequence[WindowItem], func: str) -> Tuple[str, bool]:
    if func in RANKS or func == "row_number":
        return f"{func}()", func not in RANKS
    
    positive = [item.column(POSITIVE[item.table.name]) for item in items if item.table.name in POSITIVE]
    count = str(rng.choice((1, 2, 3, 4)))
    if positive and rng.random() < 0.2:
        count = rng.choice(positive)
        
    if func == "ntile":
        return f"ntile({count})", True
    
    if func in VALUES_AT:
        value, kind = _window_column(rng, items)
        if func in ("first_value", "last_value"):
            return f"{func}({value})", True
        if func == "nth_value":
            return f"nth_value({value}, {count})", True
        
        roll = rng.random()
        if roll < 0.35:
            return f"{func}({value})", True
        return f"{func}({value}, {count}" + (f", {rng.choice(WINDOW_DEFAULTS[kind])})" if roll < 0.75 else ")"), True

    if func == "count" and rng.random() < 0.5:
        return "count(*)", False
    
    value, kind = _window_column(rng, items, ("int", "num", "dbl") if func in ("sum", "avg") else ())
    if kind == "int" and rng.random() < 0.2:
        value += rng.choice((" + 1", " * 2"))
    return f"{func}({value})", kind == "dbl" and func in ("sum", "avg")  # doubles add up in the window's order


# A window: up to two partition keys, up to two sort keys, and each item's id when ties matter.
def _window_def(rng: random.Random, items: Sequence[WindowItem], ties_matter: bool) -> Tuple[str, str]:
    keys = [_window_column(rng, items)[0] for _ in range(rng.choice((0, 1, 1, 1, 2)))]
    partition = "PARTITION BY " + ", ".join(dict.fromkeys(keys)) if keys else ""
    sorts = [_window_column(rng, items)[0] for _ in range(rng.choice((0, 1, 1, 1, 2) if ties_matter else (0, 1, 1, 1, 1, 2)))]
    
    if ties_matter or (sorts and rng.random() < 0.4):
        sorts += [item.column("id") for item in items]
    order = "ORDER BY " + ", ".join(f"{key}{_direction(rng)}" for key in dict.fromkeys(sorts)) if sorts else ""
    return partition, order


# One or two calls as select items, and the WINDOW clause they need: a window of their own, a
# named one, or one that adds an order to a named partition.
def _window_calls(rng: random.Random, items: Sequence[WindowItem], funcs: Sequence[str] = WINDOW_FUNCS) -> Tuple[List[str], str]:
    made = [_window_call(rng, items, rng.choice(funcs)) for _ in range(rng.choice((1, 1, 2)))]
    partition, order = _window_def(rng, items, any(ties for _, ties in made))
    body = " ".join(part for part in (partition, order) if part)
    roll = rng.random()
    
    if len(made) == 2 and roll < 0.5:
        own = " ".join(part for part in _window_def(rng, items, made[1][1]) if part)
        return [f"{made[0][0]} OVER ({body})", f"{made[1][0]} OVER ({own})"], ""
    if roll < 0.75:
        return [f"{call} OVER ({body})" for call, _ in made], ""
    if partition and order and roll < 0.88:
        return [f"{call} OVER (w {order})" for call, _ in made], f" WINDOW w AS ({partition})"
    return [f"{call} OVER w" for call, _ in made], f" WINDOW w AS ({body})"


# The items' columns shown beside the calls: ids first, then one more now and then.
def _window_shown(rng: random.Random, items: Sequence[WindowItem]) -> List[str]:
    shown = [item.column("id") for item in items]
    if rng.random() < 0.5:
        shown.append(_window_column(rng, items)[0])
    return list(dict.fromkeys(shown))


def _window_table(rng: random.Random, schemas: Dict[str, Table]) -> Table:
    return schemas[rng.choice([n for n, w in WINDOW_WEIGHTS.items() for _ in range(w)])]


# A filter below the windows, a third of the time.
def _window_where(rng: random.Random, item: WindowItem) -> str:
    if rng.random() > 0.33:
        return ""
    column = rng.choice(_sub_columns(item.table))
    return f" WHERE {item.column(column.name)} {rng.choice(('<>', '<=', '>=', '>'))} {_literal(rng, item.table, column)}"


# ORDER BY every position, or none a fifth of the time.
def _window_query(rng: random.Random, sql: str, outputs: int) -> WindowQuery:
    order, ordered = _sub_order(rng, outputs)
    return WindowQuery(sql + order, ordered, outputs)


# Calls over one table; now and then read inside an expression.
def _window_plain_case(rng: random.Random, schemas: Dict[str, Table]) -> WindowQuery:
    item = WindowItem("", _window_table(rng, schemas))
    calls, clause = _window_calls(rng, [item])
    if rng.random() < 0.15:
        calls[0] = f"CASE WHEN {calls[0]} IS NULL THEN 'gap' ELSE 'value' END"
        
    outs = _window_shown(rng, [item]) + calls
    return _window_query(rng, f"SELECT {', '.join(outs)} FROM {item.table.name}{_window_where(rng, item)}{clause}", len(outs))


# Calls over two keyed tables, joined on columns whose values meet; a LEFT join pads with NULLs.
def _window_join_case(rng: random.Random, schemas: Dict[str, Table]) -> WindowQuery:
    a, b = WindowItem("a", _window_table(rng, schemas)), WindowItem("b", schemas[rng.choice(("t", "u"))])
    x, _ = _meeting(rng, a.table, b.table, "int")
    
    calls, clause = _window_calls(rng, [a, b])
    outs = _window_shown(rng, [a, b]) + calls
    
    join = rng.choice(("JOIN", "LEFT JOIN"))
    sql = f"SELECT {', '.join(outs)} FROM {a.table.name} a {join} {b.table.name} b ON a.{x} = b.{rng.choice(('id', 'k'))}{_window_where(rng, a)}{clause}"
    return _window_query(rng, sql, len(outs))


# Calls over groups, their windows reading the key and the aggregates; the key breaks ties.
def _window_grouped_case(rng: random.Random, schemas: Dict[str, Table]) -> WindowQuery:
    table = _window_table(rng, schemas)
    key = rng.choice([c for c in _sub_columns(table) if c.name != "id"]).name
    number = rng.choice(_sub_columns(table, "int")).name
    measure = rng.choice(("count(*)", f"sum({number})", f"max({number})", f"count({number})"))
    
    call = rng.choice((
        "rank()", "dense_rank()", "row_number()", "ntile(2)", "percent_rank()", "cume_dist()", f"sum({measure})", f"max({measure})", f"min({measure})", f"count({key})",
        f"lag({measure})", f"lead({measure}, 1)", f"first_value({key})", f"last_value({measure})", f"nth_value({key}, 2)",
    ))
    
    order = f"ORDER BY {rng.choice((measure, 'count(*)', key))}{_direction(rng)}, {key}{_direction(rng)}"
    window = rng.choice((order, order, order, f"PARTITION BY count(*) {order}"))
    where = _window_where(rng, WindowItem("", table))
    return _window_query(rng, f"SELECT {key}, {measure}, {call} OVER ({window}) FROM {table.name}{where} GROUP BY {key}", 3)


# A derived table's rows kept by a window's value: the first few of each partition.
def _window_top_case(rng: random.Random, schemas: Dict[str, Table]) -> WindowQuery:
    item = WindowItem("", _window_table(rng, schemas))
    shown = _window_shown(rng, [item])
    call, ties = _window_call(rng, [item], rng.choice(RANKS[:2] + ("row_number", "row_number", "count", "ntile", "lag", "percent_rank")))
    if call.startswith("ntile"):
        call = f"ntile({rng.choice((2, 3, 4))})"
        
    body = " ".join(part for part in _window_def(rng, [item], ties) if part)
    keep = "x.c IS NOT NULL" if call.startswith("lag") else "x.c < 0.6" if call.startswith("percent") else rng.choice(("x.c <= 2", "x.c <= 3", "x.c = 1", "x.c > 1"))
    sql = f"SELECT {', '.join(f'x.{name}' for name in shown)}, x.c FROM (SELECT {', '.join(shown)}, {call} OVER ({body}) AS c FROM {item.table.name}{_window_where(rng, item)}) x WHERE {keep}"
    return _window_query(rng, sql, len(shown) + 1)


# A window inside a subquery correlated to the outer item o: each outer row's window holds
# only the rows that row matches. IN, a quantified comparison, or one value a DISTINCT leaves.
def _window_correlated_case(rng: random.Random, schemas: Dict[str, Table]) -> WindowQuery:
    outer = schemas[rng.choice(("t", "t", "u", "p"))]
    inner = WindowItem("i", schemas[rng.choice(("t", "u", "u", "p"))])
    where = _where_sql(_correlation(rng, inner.table, outer, "o"))
    roll = rng.random()
    
    if roll < 0.35:
        call = rng.choice(("count(*)", f"count({_window_column(rng, [inner])[0]})", f"sum({_window_column(rng, [inner], ('int', 'num'))[0]})", f"min({_window_column(rng, [inner])[0]})", f"max({_window_column(rng, [inner])[0]})", f"avg({_window_column(rng, [inner], ('int',))[0]})"))
        term = f"(SELECT DISTINCT {call} OVER () FROM {inner.table.name} i{where})"
    else:
        call, ties = _window_call(rng, [inner], rng.choice(("rank", "dense_rank", "row_number", "row_number", "ntile", "count")))
        if rng.random() < 0.25:
            call, ties = f"{rng.choice(VALUES_AT[:4])}(i.{_meeting(rng, inner.table, outer, 'int')[0]})", True
            
        body = " ".join(part for part in _window_def(rng, [inner], ties) if part)
        column = _outer_column(rng, outer, ("int",)).name
        how = rng.choice(("IN", "IN", "NOT IN", f"{rng.choice(SUB_OPS)} {rng.choice(QUANTIFIED)}"))
        term = f"o.{column} {how} (SELECT {call} OVER ({body}) FROM {inner.table.name} i{where})"
        
        if rng.random() < 0.4:
            shown = _window_shown(rng, [WindowItem("o", outer)])
            return _window_query(rng, f"SELECT {', '.join(shown)} FROM {outer.name} o WHERE {term}", len(shown))
    return _window_query(rng, f"SELECT o.id, {term} FROM {outer.name} o", 2)


WINDOW_SHAPES: Tuple[Tuple[Callable[[random.Random, Dict[str, Table]], WindowQuery], int], ...] = (
    (_window_plain_case, 34), (_window_join_case, 14), (_window_grouped_case, 14), (_window_top_case, 18), (_window_correlated_case, 20),
)


# One windows block: a query, ordered when it sorts.
def windows_case(rng: random.Random, schemas: Dict[str, Table]) -> Tuple[WindowQuery, "sql_file.Case"]:
    make = rng.choices([s for s, _ in WINDOW_SHAPES], weights=[w for _, w in WINDOW_SHAPES])[0]
    q = make(rng, schemas)
    return q, sql_file.Case("query", q.sql, ordered=q.ordered)


# Each topic gives one (query, unrecorded case) per call from its generator.
TOPICS: Dict[str, Callable[[random.Random, Dict[str, Table]], Tuple[object, "sql_file.Case"]]] = {
    "names": names_case,
    "shapes": shapes_case,
    "queries": queries_case,
    "subqueries": subqueries_case,
    "outer_joins": outer_joins_case,
    "windows": windows_case,
}


# A topic's file as items: a header, then count blocks labelled g001 on, no repeats.
def generate(topic: str, seed: int, count: int, schemas: Optional[Dict[str, Table]] = None) -> List:
    make = TOPICS[topic]
    schemas = schemas or read_schemas()
    rng = random.Random(seed)
    items: List = [
        f"# Generated by bench/sql_check/generate.py --topic {topic} --seed {seed} --count {count}.",
        "# Don't edit it by hand: change the generator, write the file again, then record it.",
        ""
    ]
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
    parser = argparse.ArgumentParser(description="Write a seeded .test file for the SQL harness.", epilog="Then record it: .venv/bin/python bench/sql_check/record_postgres.py <file>")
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
