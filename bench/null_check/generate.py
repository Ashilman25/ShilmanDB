from __future__ import annotations

import importlib.util
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

HERE = Path(__file__).resolve().parent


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

KINDS = {"INTEGER": "int", "BIGINT": "big", "NUMERIC": "num", "DOUBLE": "dbl", "VARCHAR": "str", "DATE": "date"}
NUMBERS = ("int", "big", "num", "dbl")
INT32_MAX = 2**31 - 1
OPS = ("=", "<>", "<", ">", "<=", ">=")
LIKE_PATTERNS = ("%", "a%", "%a%", "_", "%e", "a_b", "", "%an%", "x%", "_%", "%%", "y")
EXTRA_LITERALS = {
    "big": ["0", "20", "2000000000", "-2000000000"],
    "num": ["0", "2.5", "-1", "100.00", "0.5"],
    "dbl": ["0.5", "-1.0", "2", "1000.0"],
    "str": ["''", "'a'", "'m'", "'zz'", "'apple'"],
    "date": ["'2024-01-01'", "'2024-06-15'", "'2023-01-01'", "'2025-12-31'"],
}


@dataclass(frozen=True)
class Col:
    name: str
    kind: str
    literals: Tuple[str, ...]  # the column's own values, written as literals


@dataclass(frozen=True)
class Expr:
    sql: str
    kind: str
    big: bool = False  # holds a BIGINT column, so it never multiplies another such


# A value as a literal of its column's kind; None when it can't be one.
def _literal(value, kind: str) -> Optional[str]:
    if kind in ("int", "big"):
        return str(value) if abs(value) <= INT32_MAX else None
    if kind == "dbl":
        return repr(value)
    if kind in ("str", "date"):
        return f"'{value}'"
    return value  # NUMERIC values are kept as their text


# A table's columns with their kinds and their own values as literals.
def _table_cols(table) -> List[Col]:
    out = []
    for i, c in enumerate(table.columns):
        kind = KINDS[c.type.split("(")[0]]
        seen: List[str] = []
        for row in table.rows:
            lit = None if row[i] is None else _literal(row[i], kind)
            if lit is not None and lit not in seen:
                seen.append(lit)
                
        out.append(Col(c.name, kind, tuple(seen)))
    return out


TABLE_COLS = {t.name: _table_cols(t) for t in cases.TABLES}
KEYS = {t.name: list(t.keys) for t in cases.TABLES}
SINGLE_WEIGHTS = [("nt", 50), ("jt", 22), ("ft", 12), ("rt", 11), ("et", 5)]


# "number" for any number kind, so numbers compare with each other; else the kind.
def _family(kind: str) -> str:
    return "number" if kind in NUMBERS else kind


# The column with this name, from any table.
def _col(name: str) -> Col:
    return next(c for cols in TABLE_COLS.values() for c in cols if c.name == name)


# Every (table, key, table, key) whose keys have the same kind.
def _join_pairs() -> List[Tuple[str, str, str, str]]:
    pairs = []
    names = [t.name for t in cases.TABLES]
    for a in names:
        for b in names:
            if a == b:
                continue
            
            for ka in KEYS[a]:
                for kb in KEYS[b]:
                    if _col(ka).kind == _col(kb).kind:
                        pairs.append((a, ka, b, kb))
    return pairs


JOIN_PAIRS = _join_pairs()


# The empty table joins rarely, as every such join is empty; nt with jt most.
def _pair_weight(a: str, b: str) -> int:
    if "et" in (a, b):
        return 1
    return 6 if {a, b} == {"nt", "jt"} else 4


WEIGHTED_PAIRS = [(p, _pair_weight(p[0], p[2])) for p in JOIN_PAIRS]


# Builds one query at a time from its own seeded random stream.
class _Gen:
    # A fresh stream for seed.
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    # True with probability p.
    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    # One of items, each as likely.
    def pick(self, items):
        return self.rng.choice(items)

    # One of (item, weight) pairs, by weight.
    def weighted(self, items):
        total = sum(w for _, w in items)
        r = self.rng.randrange(total)
        for item, w in items:
            if r < w:
                return item
            r -= w
        raise AssertionError("unreachable")

    # A literal for col: mostly one of its own values, else one of its kind.
    def literal(self, col: Col) -> str:
        if col.literals and self.chance(0.8):
            return self.pick(col.literals)
        if col.kind == "int":
            return str(self.rng.randint(-50, 100))
        
        lit = self.pick(EXTRA_LITERALS[col.kind])
        if col.kind == "date" and self.chance(0.2):
            return "DATE " + lit
        return lit

    # A small integer, or now and then a decimal.
    def number_literal(self) -> Expr:
        if self.chance(0.7):
            return Expr(str(self.rng.randint(1, 10)), "int")
        return Expr(self.pick(["0.5", "1.25", "2.5", "0.01"]), "num")

    # predicates

    # A condition: a leaf, or AND, OR or NOT over smaller ones while depth lasts.
    def predicate(self, cols: List[Col], depth: int) -> str:
        if depth > 0 and self.chance(0.4):
            how = self.weighted([("AND", 4), ("OR", 3), ("NOT", 3)])
            if how == "NOT":
                return f"NOT ({self.predicate(cols, depth - 1)})"
            return f"({self.predicate(cols, depth - 1)} {how} {self.predicate(cols, depth - 1)})"
        return self.leaf(cols)

    # One test on the columns: a comparison, IS NULL, IN, BETWEEN, LIKE and so on.
    def leaf(self, cols: List[Col]) -> str:
        col = self.pick(cols)
        strings = [c for c in cols if c.kind == "str"]
        numbers = [c for c in cols if c.kind in NUMBERS]
        how = self.weighted([("cmp", 28), ("cmp_col", 10), ("is_null", 16), ("in", 12), ("between", 8), ("like", 9), ("null_cmp", 2), ("arith_cmp", 8), ("expr_is_null", 4)])
        if how == "like" and strings:
            c = self.pick(strings)
            neg = "NOT " if self.chance(0.3) else ""
            return f"{c.name} {neg}LIKE '{self.pick(LIKE_PATTERNS)}'"
            
        if how in ("arith_cmp", "expr_is_null") and numbers:
            e = self.arithmetic(numbers, 1)
            if how == "expr_is_null":
                return f"({e.sql}) IS {'NOT ' if self.chance(0.4) else ''}NULL"
            return f"{e.sql} {self.pick(OPS[1:])} {self.number_literal().sql}"  # "=" on a sum rarely holds
        
        if how == "cmp_col":
            same = [c for c in cols if c.name != col.name and _family(c.kind) == _family(col.kind)]
            if same:
                return f"{col.name} {self.pick(OPS)} {self.pick(same).name}"
            
        if how == "is_null":
            return f"{col.name} IS {'NOT ' if self.chance(0.4) else ''}NULL"
        
        if how == "in":
            items = [self.literal(col) for _ in range(self.rng.randint(1, 3))]
            if self.chance(0.3):
                items.insert(self.rng.randrange(len(items) + 1), "NULL")
            neg = "NOT " if self.chance(0.35) else ""
            return f"{col.name} {neg}IN ({', '.join(items)})"
            
        if how == "between":
            low = "NULL" if self.chance(0.08) else self.literal(col)
            high = self.literal(col)
            neg = "NOT " if self.chance(0.3) else ""
            return f"{col.name} {neg}BETWEEN {low} AND {high}"
            
        if how == "null_cmp":
            return f"{col.name} {self.pick(OPS)} NULL"
        return f"{col.name} {self.pick(OPS)} {self.literal(col)}"

    #  values 

    # Two number operands joined by +, - or *; two BIGINTs never multiply.
    def arithmetic(self, numbers: List[Col], depth: int) -> Expr:
        left = self.number_operand(numbers, depth)
        right = self.number_operand(numbers, 0) if self.chance(0.5) else self.number_literal()
        op = self.pick(["+", "-", "*"])
        if op == "*" and left.big and right.big:
            op = "+"
            
        kinds = (left.kind, right.kind)
        kind = next((k for k in ("dbl", "num", "big") if k in kinds), "int")
        return Expr(f"{left.sql} {op} {right.sql}", kind, left.big or right.big)

    # A number column, or while depth lasts a bracketed sum or product.
    def number_operand(self, numbers: List[Col], depth: int) -> Expr:
        if depth > 0 and self.chance(0.3):
            inner = self.arithmetic(numbers, depth - 1)
            return Expr(f"({inner.sql})", inner.kind, inner.big)
        c = self.pick(numbers)
        return Expr(c.name, c.kind, c.kind == "big")

    # One select-list value: a column, arithmetic, a CASE, a condition or a NULL sum.
    def value(self, cols: List[Col]) -> Expr:
        numbers = [c for c in cols if c.kind in NUMBERS]
        how = self.weighted([("col", 40), ("arith", 18), ("case", 16), ("pred", 10), ("neg", 5), ("null_arith", 5)])
        if how == "arith" and numbers:
            return self.arithmetic(numbers, 1)
        if how == "case":
            return self.case(cols, numbers)
        if how == "pred":
            return Expr(f"({self.predicate(cols, 1)})", "int")
        
        if how == "neg" and numbers:
            c = self.pick(numbers)
            return Expr(f"(-{c.name})", c.kind, c.kind == "big")
        
        if how == "null_arith" and numbers:
            c = self.pick(numbers)
            return Expr(f"{c.name} {self.pick(['+', '-', '*'])} NULL", c.kind, c.kind == "big")
        c = self.pick(cols)
        return Expr(c.name, c.kind, c.kind == "big")

    # A CASE of all-string or all-number results, maybe with no ELSE or a NULL.
    def case(self, cols: List[Col], numbers: List[Col]) -> Expr:
        strings = [c for c in cols if c.kind == "str"]
        use_strings = bool(strings) and (not numbers or self.chance(0.4))
        pool = strings if use_strings else numbers

        def branch() -> str:
            if self.chance(0.45):
                return self.pick(pool).name
            if use_strings:
                return self.pick(EXTRA_LITERALS["str"])
            return self.number_literal().sql

        results = [branch() for _ in range(self.rng.choice([1, 1, 2]))]
        has_else = self.chance(0.5)
        if has_else:
            results.append(branch())
        if len(results) > 1 and self.chance(0.2):
            results[self.rng.randrange(len(results))] = "NULL"
            
        whens = results[:-1] if has_else else results
        parts = [f"WHEN {self.predicate(cols, 1)} THEN {r}" for r in whens]
        tail = f" ELSE {results[-1]}" if has_else else ""
        kind = "str" if use_strings else "num"
        return Expr(f"CASE {' '.join(parts)}{tail} END", kind)

    # aggregates 

    # One aggregate call, sometimes over a CASE or inside arithmetic.
    def aggregate(self, cols: List[Col]) -> Expr:
        numbers = [c for c in cols if c.kind in NUMBERS]
        how = self.weighted([("count_star", 14), ("count", 14), ("sum", 18), ("avg", 14), ("min", 14), ("max", 14), ("sum_case", 6), ("count_case", 4), ("wrapped", 10)])
        if how in ("sum", "avg") and numbers:
            arg = self.number_operand(numbers, 0) if self.chance(0.7) else self.arithmetic(numbers, 0)
            return Expr(f"{how.upper()}({arg.sql})", "num")
        
        if how == "sum_case" and numbers:
            return Expr(f"SUM(CASE WHEN {self.predicate(cols, 1)} THEN {self.pick(numbers).name} END)", "num")
        if how == "count_case":
            return Expr(f"COUNT(CASE WHEN {self.predicate(cols, 1)} THEN 1 END)", "int")
        if how in ("min", "max"):
            c = self.pick(cols)
            return Expr(f"{how.upper()}({c.name})", c.kind)
        
        if how == "wrapped" and numbers:
            c = self.pick(numbers)
            form = self.pick(["SUM({c}) + 1", "COUNT({c}) * 2", "MAX({c}) - MIN({c})", "COUNT(*) - COUNT({c})"])
            return Expr(form.format(c=c.name), "num")
        
        if how == "count":
            return Expr(f"COUNT({self.pick(cols).name})", "int")
        return Expr("COUNT(*)", "int")

    # queries 

    # ORDER BY every output in a shuffled order, maybe with a LIMIT; "" when unordered.
    def order_tail(self, outputs: int, ordered: bool) -> str:
        if not ordered:
            return ""
        aliases = [f"o{i + 1}" for i in range(outputs)]
        self.rng.shuffle(aliases)
        items = [a + (" DESC" if self.chance(0.4) else "") for a in aliases]
        tail = " ORDER BY " + ", ".join(items)
        
        if self.chance(0.2):
            tail += f" LIMIT {self.rng.randint(1, 8)}"
        return tail

    # The expressions named o1, o2, ... in order.
    @staticmethod
    def select_list(exprs: List[str]) -> str:
        return ", ".join(f"{e} AS o{i + 1}" for i, e in enumerate(exprs))

    # Two tables joined on same-kind keys, maybe a third, and a comma join's WHERE terms.
    def from_join(self) -> Tuple[str, List[Col], List[str]]:
        a, ka, b, kb = self.weighted(WEIGHTED_PAIRS)
        cols = TABLE_COLS[a] + TABLE_COLS[b]
        where_terms: List[str] = []
        if self.chance(0.25):
            source = f"{a}, {b}"
            where_terms.append(f"{ka} = {kb}")
        else:
            on = f"{ka} = {kb}"
            if self.chance(0.3):
                on += " AND " + self.cross_term(TABLE_COLS[a], TABLE_COLS[b])
            source = f"{a} JOIN {b} ON {on}"
            
        if self.chance(0.15):
            third = [p for p in JOIN_PAIRS if p[0] == b and p[2] not in (a, b)]
            if third:
                _, kb2, c, kc = self.pick(third)
                cols = cols + TABLE_COLS[c]
                source += f" JOIN {c} ON {kb2} = {kc}"
        return source, cols, where_terms

    # A comparison naming one column from each side.
    def cross_term(self, left: List[Col], right: List[Col]) -> str:
        pairs = [(x, y) for x in left for y in right if _family(x.kind) == _family(y.kind)]
        x, y = self.pick(pairs)
        return f"{x.name} {self.pick(OPS)} {y.name}"

    # A WHERE of the given terms, plus a random condition with probability p.
    def where(self, terms: List[str], cols: List[Col], p: float) -> str:
        terms = list(terms)
        if self.chance(p):
            terms.append(self.predicate(cols, 2))
        return " WHERE " + " AND ".join(terms) if terms else ""

    # One query: a filter, a global or grouped aggregate, or a join of either.
    def query(self) -> str:
        shape = self.weighted([("filter", 33), ("global", 14), ("grouped", 19), ("join", 21), ("join_agg", 13)])
        if shape in ("filter", "global", "grouped"):
            table = self.weighted(SINGLE_WEIGHTS)
            source, cols, terms = table, TABLE_COLS[table], []
        else:
            source, cols, terms = self.from_join()

        if shape in ("filter", "join"):
            exprs = [self.value(cols).sql for _ in range(self.rng.randint(1, 3))]
            where = self.where(terms, cols, 0.85 if shape == "filter" else 0.6)
            return f"SELECT {self.select_list(exprs)} FROM {source}{where}{self.order_tail(len(exprs), self.chance(0.7))}"

        grouped = shape == "grouped" or (shape == "join_agg" and self.chance(0.5))
        keys = []
        if grouped:
            keys = [self.pick(cols).name]
            if self.chance(0.3):
                second = self.pick(cols).name
                if second not in keys:
                    keys.append(second)
                    
        aggs = [self.aggregate(cols).sql for _ in range(self.rng.randint(1, 3))]
        exprs = keys + aggs
        where = self.where(terms, cols, 0.5)
        group = f" GROUP BY {', '.join(keys)}" if keys else ""
        tail = self.order_tail(len(exprs), grouped and self.chance(0.8))
        return f"SELECT {self.select_list(exprs)} FROM {source}{where}{group}{tail}"

    # LEFT joins

    # A key pair from one of keyed to a table outside used, by the pairs' weights.
    def pair_from(self, keyed: List[str], used: List[str]) -> Tuple[str, str, str, str]:
        return self.weighted([(p, w) for p, w in WEIGHTED_PAIRS if p[0] in keyed and p[2] not in used])

    # An extra ON term: both sides, the left side only, the right side only, or no column.
    def on_term(self, left: List[Col], right: List[Col]) -> str:
        how = self.weighted([("both", 4), ("left", 3), ("right", 3), ("none", 1)])
        if how == "both":
            return self.cross_term(left, right)
        if how == "left":
            return self.leaf(left)
        if how == "right":
            return self.leaf(right)
        return self.pick(["1 = 0", "1 = 1", "NULL = 1"])

    # "LEFT JOIN", now and then spelled with OUTER.
    def left_words(self) -> str:
        return "LEFT OUTER JOIN" if self.chance(0.15) else "LEFT JOIN"

    # "ON key = key", maybe with one more term.
    def left_on(self, key: str, left: List[Col], right: List[Col]) -> str:
        return key + (" AND " + self.on_term(left, right) if self.chance(0.4) else "")

    # One or two LEFT joins, inner joins around them, or a comma table in front.
    # Gives the source, every column, the columns a LEFT join may pad, and WHERE terms.
    def from_left(self) -> Tuple[str, List[Col], List[Col], List[str]]:
        shape = self.weighted([("left", 30), ("loop", 8), ("inner_left", 14), ("left_inner", 14), ("left_left", 20), ("comma", 14)])
        a, ka, b, kb = self.weighted(WEIGHTED_PAIRS)
        ab = TABLE_COLS[a] + TABLE_COLS[b]
        if shape == "inner_left":
            _, kx, c, kc = self.pair_from([a, b], [a, b])
            on = self.left_on(f"{kx} = {kc}", ab, TABLE_COLS[c])
            source = f"{a} JOIN {b} ON {ka} = {kb} {self.left_words()} {c} ON {on}"
            return source, ab + TABLE_COLS[c], list(TABLE_COLS[c]), []

        key = self.cross_term(TABLE_COLS[a], TABLE_COLS[b]) if shape == "loop" else f"{ka} = {kb}"
        source = f"{a} {self.left_words()} {b} ON {self.left_on(key, TABLE_COLS[a], TABLE_COLS[b])}"
        cols, padded, terms = ab, list(TABLE_COLS[b]), []
        if shape in ("left_inner", "left_left"):
            keyed = [b] if shape == "left_left" and self.chance(0.6) else [a, b]
            _, kx, c, kc = self.pair_from(keyed, [a, b])
            join = "JOIN" if shape == "left_inner" else self.left_words()
            source += f" {join} {c} ON {kx} = {kc}"
            cols = cols + TABLE_COLS[c]
            if shape == "left_left":
                padded = padded + TABLE_COLS[c]
                
        elif shape == "comma":
            z, kz, _, kw = self.weighted([(p, w) for p, w in WEIGHTED_PAIRS if p[2] == a and p[0] not in (a, b)])
            source = f"{z}, {source}"
            cols = TABLE_COLS[z] + cols
            if self.chance(0.7):
                terms.append(f"{kz} = {kw}")
                
        return source, cols, padded, terms

    # A WHERE of the terms, maybe with one more: an anti-join (padded IS NULL),
    # a condition on the padded columns, or one on every column.
    def left_where(self, terms: List[str], cols: List[Col], padded: List[Col], p: float) -> str:
        terms = list(terms)
        if self.chance(p):
            how = self.weighted([("anti", 2), ("padded", 4), ("any", 4)])
            if how == "anti":
                terms.append(f"{self.pick(padded).name} IS {'NOT ' if self.chance(0.3) else ''}NULL")
            else:
                terms.append(self.predicate(padded if how == "padded" else cols, 2))
                
        return " WHERE " + " AND ".join(terms) if terms else ""

    # One query over LEFT joins: plain rows, a global aggregate or groups.
    def left_query(self) -> str:
        source, cols, padded, terms = self.from_left()
        shape = self.weighted([("filter", 45), ("global", 20), ("grouped", 35)])
        if shape == "filter":
            exprs = [self.value(cols).sql for _ in range(self.rng.randint(1, 3))]
            if self.chance(0.3):
                exprs.append(self.pick(padded).name)
                
            where = self.left_where(terms, cols, padded, 0.6)
            return f"SELECT {self.select_list(exprs)} FROM {source}{where}{self.order_tail(len(exprs), self.chance(0.7))}"

        grouped = shape == "grouped"
        keys = []
        if grouped:
            keys = [self.pick(padded if self.chance(0.4) else cols).name]
            if self.chance(0.3):
                second = self.pick(cols).name
                if second not in keys:
                    keys.append(second)

        aggs = [self.aggregate(cols).sql for _ in range(self.rng.randint(1, 3))]
        if self.chance(0.5):
            aggs.append(f"COUNT({self.pick(padded).name})")
            
        exprs = keys + aggs
        where = self.left_where(terms, cols, padded, 0.4)
        group = f" GROUP BY {', '.join(keys)}" if keys else ""
        tail = self.order_tail(len(exprs), grouped and self.chance(0.8))
        return f"SELECT {self.select_list(exprs)} FROM {source}{where}{group}{tail}"


# Queries forever, each new one once; the same seed gives the same stream.
def query_stream(seed: int) -> Iterator[str]:
    g = _Gen(seed)
    seen = set()
    while True:
        sql = g.query()
        if sql not in seen:
            seen.add(sql)
            yield sql


# The first count queries of seed's stream.
def generate(seed: int = 1, count: int = 400) -> List[str]:
    stream = query_stream(seed)
    return [next(stream) for _ in range(count)]


# LEFT join queries forever, each new one once, from their own seeded stream.
def left_query_stream(seed: int) -> Iterator[str]:
    g = _Gen(seed)
    seen = set()
    while True:
        sql = g.left_query()
        if sql not in seen:
            seen.add(sql)
            yield sql


# The first count queries of seed's LEFT stream.
def generate_left(seed: int = 2, count: int = 200) -> List[str]:
    stream = left_query_stream(seed)
    return [next(stream) for _ in range(count)]


if __name__ == "__main__":
    for line in generate(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
        print(line)
