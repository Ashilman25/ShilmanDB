from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Sequence, Union

NULL_TEXT = "\\N"
EMPTY_ROW = "\\E"  # a row of one empty string
SEPARATOR = "----"  # then a space and the column count

QUERY_HEADER = re.compile(r"query ([ou])(?: (\S(?:.*\S)?))?")
ERROR_HEADER = re.compile(r"error ([0-9A-Z]{5})(?: (\S(?:.*\S)?))?")
DIFFERS_LINE = re.compile(r"differs ([0-9A-Za-z.-]+ ([0-9A-Z]{5}|answers): \S(?:.*\S)?)")  # step, outcome, reason
SEPARATOR_LINE = re.compile(r"---- (0|[1-9][0-9]*)")
TABLES_LINE = re.compile(r"tables (\S+)")
# The tables a file's blocks run over: test/sql/fixtures/ (when a file names none),
# test/sql/doubles/ (NaNs, infinities and both zeros), SF=0.01's 7 TPC-H tables the
# benchmark loads, or all 8 with partsupp.
TABLE_SETS = ("fixtures", "doubles", "tpch_sf0.01", "tpch_sf0.01_all")

Row = List[Optional[str]]


class FormatError(ValueError):
    """A .test file the reader refuses."""


@dataclass
class Case:
    kind: str  # "query" or "error"
    sql: str  # its lines joined with "\n"
    ordered: bool = False  # query blocks only
    state: Optional[str] = None  # error blocks only: the SQLSTATE Postgres gives
    label: Optional[str] = None
    differs: Optional[str] = None  # "<step> <outcome>: <reason>"; the outcome is a SQLSTATE or "answers"
    rows: Optional[List[Row]] = None  # query blocks only; None until recorded
    columns: Optional[int] = None  # the answer's column count, recorded with the rows
    line: int = field(default=0, compare=False)  # the block's first line, 1-based


Item = Union[Case, str]  # a str is a comment or blank line between blocks


# A row as its line: \N for NULL, \E for one empty string.
def row_line(row: Sequence[Optional[str]]) -> str:
    if len(row) == 1 and row[0] == "":
        return EMPTY_ROW
    return "|".join(NULL_TEXT if v is None else v for v in row)


# A row line read back; refuses cells the writer can't have written.
def read_row(line: str, where: str) -> Row:
    if line == EMPTY_ROW:
        return [""]
    row: Row = []
    
    for cell in line.split("|"):
        if cell == NULL_TEXT:
            row.append(None)
        elif "\\" in cell:
            raise FormatError(f"{where}: cell {cell!r} holds a backslash")
        else:
            row.append(cell)
    return row


# The block's lines, minus the blank that ends it; refuses what can't read back.
def block_lines(case: Case) -> List[str]:
    if case.kind == "query":
        lines = ["query " + ("o" if case.ordered else "u") + (f" {case.label}" if case.label else "")]
    else:
        lines = [f"error {case.state}" + (f" {case.label}" if case.label else "")]
        
    if not (QUERY_HEADER if case.kind == "query" else ERROR_HEADER).fullmatch(lines[0]):
        raise FormatError(f"can't write a block that starts {lines[0]!r}")
    if case.differs is not None:
        lines.append(f"differs {case.differs}")
        if not DIFFERS_LINE.fullmatch(lines[-1]):
            raise FormatError(f"can't write the differs line {lines[-1]!r}")
        
    for line in case.sql.split("\n"):
        if line == "" or line.startswith(("#", "differs", SEPARATOR)):
            raise FormatError(f"can't write the SQL line {line!r}: it would end or change the block")
        lines.append(line)
        
    if case.rows is not None:
        if case.kind != "query" or case.columns is None:
            raise FormatError("only a query block with a column count has rows")
        if case.columns == 0 and case.rows:
            raise FormatError("a row of no columns would be a blank line")
        if any(len(r) != case.columns for r in case.rows):
            raise FormatError(f"a row's cell count isn't the block's {case.columns} columns")
        lines.append(f"{SEPARATOR} {case.columns}")
        lines += [row_line(r) for r in case.rows]
    return lines


# Whether two items are the same once rows are lists.
def _same(a: Item, b: Item) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    rows = None if a.rows is None else [list(r) for r in a.rows]
    return replace(a, rows=rows) == b


# A whole file's text from its items.
def render(items: Sequence[Item]) -> str:
    out: List[str] = []
    for i, item in enumerate(items):
        if isinstance(item, str):
            out.append(item + "\n")
            continue
        out += [line + "\n" for line in block_lines(item)]
        if i + 1 < len(items):
            out.append("\n")  # the blank line that ends the block
            
    text = "".join(out)
    back = parse(text, "<written>")
    if len(back) != len(items) or not all(_same(a, b) for a, b in zip(items, back)):
        raise FormatError("these items wouldn't read back as written")
    return text


# A header line as a case with no SQL yet; None when it isn't one.
def _header(line: str, number: int) -> Optional[Case]:
    m = QUERY_HEADER.fullmatch(line)
    if m:
        return Case("query", "", ordered=m.group(1) == "o", label=m.group(2), line=number)
    
    m = ERROR_HEADER.fullmatch(line)
    if m:
        return Case("error", "", state=m.group(1), label=m.group(2), line=number)
    return None


# One block's lines (header first) into a case.
def _block(lines: List[str], first: int, name: str) -> Case:
    where = f"{name}:{first}"
    case = _header(lines[0], first)
    if case is None:
        raise FormatError(f"{where}: a block starts with 'query o|u [label]' or 'error <SQLSTATE> [label]', not {lines[0]!r}")
    
    body = lines[1:]
    if body and body[0].startswith("differs"):
        m = DIFFERS_LINE.fullmatch(body[0])
        if not m:
            raise FormatError(f"{where}: a differs line reads 'differs <step> <SQLSTATE or answers>: <reason>', not {body[0]!r}")
        if case.kind == "error" and m.group(2) == case.state:
            raise FormatError(f"{where}: the differs mark pins {case.state}, the code Postgres refuses it with")
        case.differs = m.group(1)
        body = body[1:]

    cut = next((i for i, line in enumerate(body) if line.startswith(SEPARATOR)), len(body))
    sql = body[:cut]
    if not sql:
        raise FormatError(f"{where}: the block has no SQL")
    
    for line in sql:
        if line.startswith("#"):
            raise FormatError(f"{where}: a comment inside a block; comments go between blocks")
        if line.startswith("differs"):
            raise FormatError(f"{where}: a differs line goes right after the block's first line")
    case.sql = "\n".join(sql)

    if cut < len(body):
        if case.kind == "error":
            raise FormatError(f"{where}: an error block has no rows")
        m = SEPARATOR_LINE.fullmatch(body[cut])
        if not m:
            raise FormatError(f"{where}: the rows start with '---- <column count>', not {body[cut]!r}")
        
        case.columns = int(m.group(1))
        start = first + 1 + (case.differs is not None) + cut + 1  # the first row's line
        case.rows = [read_row(line, f"{name}:{start + i}") for i, line in enumerate(body[cut + 1:])]
        if any(len(r) != case.columns for r in case.rows):
            raise FormatError(f"{where}: a row's cell count isn't the block's {case.columns} columns")
    return case


# Refuses a tables line that's malformed, a second one, or one after a block.
def _check_tables_line(line: str, where: str, items: Sequence[Item]) -> None:
    m = TABLES_LINE.fullmatch(line)
    if not m or m.group(1) not in TABLE_SETS:
        raise FormatError(f"{where}: a tables line reads " + " or ".join(f"'tables {t}'" for t in TABLE_SETS) + f", not {line!r}")
    if any(isinstance(i, str) and TABLES_LINE.fullmatch(i) for i in items):
        raise FormatError(f"{where}: a file has at most one tables line")
    if any(isinstance(i, Case) for i in items):
        raise FormatError(f"{where}: the tables line goes before the first block")


# A file's items from its text; name prefixes error messages.
def parse(text: str, name: str = "<text>") -> List[Item]:
    if "\r" in text:
        raise FormatError(f"{name}: a carriage return; lines end with a plain newline")
    if text and not text.endswith("\n"):
        raise FormatError(f"{name}: the last line has no newline")
    
    lines = text.split("\n")[:-1]
    if lines and lines[-1] == "":
        raise FormatError(f"{name}:{len(lines)}: the file ends with a blank line")

    items: List[Item] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line == "" or line == "#" or line.startswith("# "):
            items.append(line)
            i += 1
            continue
        if line.startswith("tables"):
            _check_tables_line(line, f"{name}:{i + 1}", items)
            items.append(line)  # kept as written, like a comment
            i += 1
            continue
        end = i
        
        while end < len(lines) and lines[end] != "":
            end += 1
        items.append(_block(lines[i:end], i + 1, name))
        i = end + 1  # past the blank line that ends the block
    return items


def read(path: Union[str, Path]) -> List[Item]:
    path = Path(path)
    return parse(path.read_text(encoding="utf-8"), str(path))


def write(path: Union[str, Path], items: Sequence[Item]) -> None:
    Path(path).write_text(render(items), encoding="utf-8")


# What a case's differs mark pins: the SQLSTATE ShilmanDB refuses with, "answers", or None.
def differs_outcome(case: Case) -> Optional[str]:
    m = DIFFERS_LINE.fullmatch(f"differs {case.differs}") if case.differs is not None else None
    return m.group(2) if m else None


# Only the blocks of a file's items.
def cases_of(items: Sequence[Item]) -> List[Case]:
    return [item for item in items if isinstance(item, Case)]


# The tables a file's blocks run over, as its tables line names them.
def tables_of(items: Sequence[Item]) -> str:
    for item in items:
        m = TABLES_LINE.fullmatch(item) if isinstance(item, str) else None
        if m:
            return m.group(1)
    return TABLE_SETS[0]
