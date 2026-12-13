#!/usr/bin/env python3
#Writes a seeded .test file for the SQL harness, one topic at a time.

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
    if not names and all(k in VALUE_LITERALS for k in kinds) and rng.random() < 0.15:
        return _values(rng, kinds)

    # The empty table comes up a quarter as often as the others.
    table = rng.choice([t for t in _tables_with(schemas, kinds) for _ in range(4 if t.row_count else 1)])
    columns = [rng.choice([c for c in table.columns if _kind(c) == k]) for k in kinds]
    items = [c.name + (f" AS {names[i]}" if names else "") for i, c in enumerate(columns)]
    sql = f"SELECT {'DISTINCT ' if rng.random() < 0.15 else ''}{', '.join(items)} FROM {table.name}"
    if rng.random() < 0.4:
        column = rng.choice(table.columns)
        sql += f" WHERE {column.name} {rng.choice(OPS)} {_literal(rng, table, column)}"

    if rng.random() < 0.12:
        sql = f"({sql}{_positions(rng, len(kinds))} LIMIT {rng.choice((1, 2, 3, 5))})"
    return sql


# Two or three branches joined by set operations; the last two bracketed sometimes.
def _set_op(rng: random.Random, schemas: Dict[str, Table], kinds: Sequence[str], names: Sequence[str] = ()) -> str:
    branches = [_branch(rng, schemas, kinds, names)] + [_branch(rng, schemas, kinds) for _ in range(rng.choice((1, 1, 2)))]
    ops = [rng.choice(SET_OPS) for _ in branches[1:]]
    if len(branches) == 3 and rng.random() < 0.3:
        return f"{branches[0]} {ops[0]} ({branches[1]} {ops[1]} {branches[2]})"

    sql = branches[0]
    for op, branch in zip(ops, branches[1:]):
        sql += f" {op} {branch}"
    return sql


# A set operation at the top, ordered and maybe paged, or not.
def _set_op_case(rng: random.Random, schemas: Dict[str, Table]) -> QueriesQuery:
    kinds = _kinds(rng)
    sql = _set_op(rng, schemas, kinds)
    if rng.random() < 0.3:
        return QueriesQuery(sql, False, len(kinds))
    return QueriesQuery(sql + _positions(rng, len(kinds)) + _paging(rng), True, len(kinds))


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


# A table column of this kind to join a derived column to, or None.
def _join_column(rng: random.Random, schemas: Dict[str, Table], kind: str) -> Optional[Tuple[Table, Column]]:
    pairs = [(t, c) for t in schemas.values() if t.row_count <= BIG_TABLE_ROWS for c in t.columns if _kind(c) == kind]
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
        return QueriesQuery(f"SELECT DISTINCT {', '.join(cols)} FROM {source}{_positions(rng, len(cols))}{_paging(rng)}", True, len(cols))

    joined = _join_column(rng, schemas, kinds[0]) if kinds[0] in JOINABLE and roll < 0.55 else None
    if joined:
        table, column = joined
        how = rng.choice(("JOIN", "JOIN", "LEFT JOIN"))
        return QueriesQuery(f"SELECT {cols[0]}, {table.name}.{column.name} FROM {source} {how} {table.name} ON {cols[0]} = {table.name}.{column.name}{_positions(rng, 2)}", True, 2)

    where = ""
    if rng.random() < 0.4:
        values = VALUE_LITERALS.get(kinds[0])
        if values:
            where = f" WHERE {cols[0]} {rng.choice(OPS)} {rng.choice(values[:-1])}"

    return QueriesQuery(f"SELECT {', '.join(cols)} FROM {source}{where}{_positions(rng, len(cols))}{_paging(rng)}", True, len(cols))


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
        return QueriesQuery(sql + _positions(rng, len(kinds)) + _paging(rng), True, len(kinds))

    if roll < 0.65:
        names = ", ".join(f"a{i}" for i in range(1, len(kinds) + 1))
        values = VALUE_LITERALS[kinds[0]]
        return QueriesQuery(f"SELECT * FROM ({_values(rng, kinds)}) v ({names}) WHERE a1 {rng.choice(OPS)} {rng.choice(values[:-1])}{_positions(rng, len(kinds))}", True, len(kinds))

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


# Each topic gives one (query, unrecorded case) per call from its generator.
TOPICS: Dict[str, Callable[[random.Random, Dict[str, Table]], Tuple[object, "sql_file.Case"]]] = {
    "names": names_case,
    "shapes": shapes_case,
    "queries": queries_case,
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
