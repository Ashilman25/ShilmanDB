"""Every query-path throw in the engine names its Postgres SQLSTATE.

What is scanned:
- every .cpp and .hpp under src/parser/, src/planner/ and src/executor/parallel/;
- the whole of src/types/value.cpp and src/engine/database.cpp. Every throw in value.cpp can be
  reached from a query (the parser's DATE literals, the planner's literal casts and comparisons),
  and database.cpp holds ExecuteSQL; its two open-time throws are tagged as well, so the rule is
  one per file and never drifts when code moves inside them.

The rule: a throw of DatabaseException, ParseException, IOException or OutOfMemoryException names
its code as its first argument, a sqlstate:: constant or a caught exception's State(). A bare
`throw;` keeps the caught exception's code. A std:: exception carries no code, so it is refused
unless ALLOWED_STD lists it with the reason it never reaches a caller as it is; an entry whose
throw has left its file fails, so the list can't go stale. Any other thrown type is refused too.
An exception made without a throw is held to the same rule: make_exception_ptr's argument is
checked as a thrown one, and throw_with_nested is refused (it wraps what it's given in a type that
carries no code). Comments and string literals are blanked first, and a throw runs to its `;` over
as many lines as it takes.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[3]
SCANNED_DIRS = ("src/parser", "src/planner", "src/executor/parallel")
SCANNED_FILES = ("src/types/value.cpp", "src/engine/database.cpp")
CODED = {"DatabaseException", "ParseException", "IOException", "OutOfMemoryException"}

# (file, std type) -> why it never reaches a caller without a code.
ALLOWED_STD = {
    ("src/executor/parallel/worker_pool.cpp", "std::system_error"):
        "the pool's start error; Database::ExecuteSQL rethrows it as a DatabaseException with 53000",
}

THROW = re.compile(r"\bthrow\b")
MAKE_POINTER = re.compile(r"\bmake_exception_ptr\s*\(")
THROW_NESTED = re.compile(r"\bthrow_with_nested\s*\(")
THROWN_TYPE = re.compile(r"^((?:\w+::)*\w+)\s*[({]")
CODE_ARGUMENT = re.compile(r"^(?:(?:shilmandb::)?sqlstate::k[A-Z]\w*|\w+(?:\.|->)State\(\))$")
HEADER_CONSTANT = re.compile(r'inline constexpr SqlState (k\w+)\{"([^"]*)"\};')


# The source with comments as spaces and literals emptied; line breaks stay put.
def blank_comments_and_strings(text: str) -> str:
    out: List[str] = []
    i, n = 0, len(text)
    while i < n:
        c, nxt = text[i], text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            end = text.find("\n", i)
            end = n if end < 0 else end
            out.append(" " * (end - i))
            i = end
        elif c == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            out.append(re.sub(r"[^\n]", " ", text[i:end]))
            i = end
        elif c == "R" and nxt == '"' and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            paren = text.find("(", i + 2)
            close = text.find(")" + text[i + 2:paren] + '"', paren)
            end = n if paren < 0 or close < 0 else close + len(text[i + 2:paren]) + 2
            out.append('""' + "\n" * text.count("\n", i, end))
            i = end
        elif c == "'" and _is_digit_separator(text, i):
            out.append(c)
            i += 1
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(c + c)
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


# A quote inside a number, as in 1'000'000.
def _is_digit_separator(text: str, i: int) -> bool:
    j = i
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] == "_"):
        j -= 1
    return j < i and text[j].isdigit() and i + 1 < len(text) and text[i + 1].isalnum()


# Each throw's expression, up to its ';' outside brackets, with its line number.
def throw_expressions(code: str) -> Iterator[Tuple[int, str]]:
    for m in THROW.finditer(code):
        depth, j = 0, m.end()
        while j < len(code):
            ch = code[j]
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                if depth == 0:
                    break  # a throw inside a bracket, as in cond ? x : throw e
                depth -= 1
            elif ch == ";" and depth == 0:
                break
            j += 1
        yield code.count("\n", 0, m.start()) + 1, " ".join(code[m.end():j].split())


# The first top-level argument of "(a, f(b, c), d)": "a".
def first_argument(call: str) -> str:
    depth = 0
    for j, ch in enumerate(call):
        if ch in "([{":
            depth += 1
            if depth == 1:
                start = j + 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return call[start:j].strip()
        elif ch == "," and depth == 1:
            return call[start:j].strip()
    return ""


# What's wrong with one thrown expression in file, or None when it names a code.
def problem(file: str, expr: str) -> Optional[str]:
    if expr == "":
        return None  # a rethrow keeps the caught exception's code
    m = THROWN_TYPE.match(expr)
    if not m:
        return f"can't read the thrown type in `throw {expr}`"
    name = m.group(1)
    if name.startswith("std::"):
        if (file, name) in ALLOWED_STD:
            return None
        return f"{name} carries no SQLSTATE: `throw {expr}`"
    short = name.split("::")[-1]
    if short not in CODED:
        return f"{name} isn't one of the engine's coded exceptions: `throw {expr}`"
    if not CODE_ARGUMENT.match(first_argument(expr[m.end() - 1:])):
        return f"{short} names no SqlState first: `throw {expr}`"
    return None


# Every problem in one source text, as "file:line: what".
def problems_in(file: str, source: str) -> List[str]:
    code = blank_comments_and_strings(source)
    found = []
    for line, expr in throw_expressions(code):
        what = problem(file, expr)
        if what:
            found.append(f"{file}:{line}: {what}")
    for m in MAKE_POINTER.finditer(code):
        line = code.count("\n", 0, m.start()) + 1
        what = problem(file, " ".join(first_argument(code[m.end() - 1:]).split()))
        if what:
            found.append(f"{file}:{line}: make_exception_ptr: {what}")
    for m in THROW_NESTED.finditer(code):
        line = code.count("\n", 0, m.start()) + 1
        found.append(f"{file}:{line}: throw_with_nested's wrapper carries no SQLSTATE")
    return found


# Each allowed std:: throw that its file no longer makes, as "file: type".
def stale_allowances(read_source: Callable[[str], str], allowed: Dict[Tuple[str, str], str] = ALLOWED_STD) -> List[str]:
    stale = []
    for file, name in allowed:
        thrown = {m.group(1) for _, expr in throw_expressions(blank_comments_and_strings(read_source(file)))
                  for m in [THROWN_TYPE.match(expr)] if m}
        if name not in thrown:
            stale.append(f"{file}: {name}")
    return stale


def scanned_files() -> List[Path]:
    files: List[Path] = []
    for d in SCANNED_DIRS:
        files += sorted(p for p in (REPO / d).rglob("*") if p.suffix in (".cpp", ".hpp"))
    return files + [REPO / f for f in SCANNED_FILES]


def test_scanned_paths_exist():
    for d in SCANNED_DIRS:
        assert (REPO / d).is_dir(), d
    for f in SCANNED_FILES:
        assert (REPO / f).is_file(), f
    for (f, _), why in ALLOWED_STD.items():
        assert (REPO / f).is_file(), f"{f} is allowed a std:: throw ({why}) but doesn't exist"


def test_every_allowed_std_throw_is_still_there():
    assert stale_allowances(lambda f: (REPO / f).read_text(encoding="utf-8")) == []


def test_every_query_path_throw_names_a_code():
    found: List[str] = []
    throws = 0
    for path in scanned_files():
        rel = path.relative_to(REPO).as_posix()
        source = path.read_text(encoding="utf-8")
        throws += sum(1 for _ in throw_expressions(blank_comments_and_strings(source)))
        found += problems_in(rel, source)
    assert throws >= 100, f"found only {throws} throws; did a scanned path move?"
    assert not found, "throws with no SQLSTATE:\n" + "\n".join(found)


def test_scanner_catches_untagged_throws():
    assert problems_in("x.cpp", 'throw DatabaseException("Division by zero");')
    assert problems_in("x.cpp", 'throw ParseException("Unexpected token", line, column);')
    assert problems_in("x.cpp", 'throw IOException("disk");')
    assert problems_in("x.cpp", 'throw OutOfMemoryException("memory");')
    assert problems_in("x.cpp", 'throw shilmandb::DatabaseException(msg);')
    assert problems_in("x.cpp", 'throw std::logic_error("Not an aggregate function");')
    assert problems_in("x.cpp", 'throw std::system_error(rc, std::generic_category(), what);')
    assert problems_in("x.cpp", 'throw LineError(line, name, reason);')
    # The code must come first, and a constant's name inside a string doesn't count.
    assert problems_in("x.cpp", 'throw DatabaseException("x", sqlstate::kDivisionByZero);')
    assert problems_in("x.cpp", 'throw DatabaseException("uses sqlstate::kDivisionByZero");')
    assert problems_in("x.cpp", 'throw DatabaseException(kDivisionByZero, "x");')


def test_scanner_catches_exceptions_made_without_a_throw():
    # An exception_ptr made from a std:: exception, or an uncoded one, carries no SQLSTATE.
    assert problems_in("x.cpp", 'error = std::make_exception_ptr(std::runtime_error("x"));')
    assert problems_in("x.cpp", "auto e = make_exception_ptr(\n    std::logic_error(what));")
    assert problems_in("x.cpp", 'push(std::make_exception_ptr(DatabaseException("no code")));')
    # throw_with_nested wraps what it's given in a type that isn't one of the engine's.
    assert problems_in("x.cpp", 'std::throw_with_nested(DatabaseException(sqlstate::kInternalError, "x"));')
    assert problems_in("x.cpp", "throw_with_nested(e);")
    # A coded exception made into an exception_ptr is fine; comments and strings don't count.
    assert problems_in("x.cpp", 'push(std::make_exception_ptr(DatabaseException(sqlstate::kInternalError, "x")));') == []
    assert problems_in("x.cpp", '// std::throw_with_nested(e);\nconst char* s = "std::make_exception_ptr(std::bad_alloc())";') == []
    found = problems_in("x.cpp", "int a;\nerror = std::make_exception_ptr(std::runtime_error(\"x\"));")
    assert len(found) == 1 and found[0].startswith("x.cpp:2: "), found


def test_scanner_reports_a_stale_allowance():
    allowed = {("src/x.cpp", "std::system_error"): "the pool's start error"}
    still = {"src/x.cpp": "if (rc != 0) throw std::system_error(rc, std::generic_category(), what);"}
    assert stale_allowances(still.get, allowed) == []
    gone = {"src/x.cpp": '// throw std::system_error(rc, std::generic_category(), what);\n'
                         'throw DatabaseException(sqlstate::kInternalError, "std::system_error");'}
    assert stale_allowances(gone.get, allowed) == ["src/x.cpp: std::system_error"]


def test_scanner_reads_throws_over_several_lines():
    source = (
        "void f(int n) {\n"
        "    if (n < 0) {\n"
        "        throw DatabaseException(\n"
        '            "negative: " + std::to_string(n) +\n'
        '            " (want at least 0)");\n'
        "    }\n"
        "}\n"
    )
    found = problems_in("src/planner/f.cpp", source)
    assert len(found) == 1
    assert found[0].startswith("src/planner/f.cpp:3: DatabaseException names no SqlState first")
    tagged = source.replace("DatabaseException(\n", "DatabaseException(\n            sqlstate::kInternalError,\n")
    assert problems_in("src/planner/f.cpp", tagged) == []


def test_scanner_passes_tagged_throws_and_rethrows():
    assert problems_in("x.cpp", 'throw DatabaseException(sqlstate::kDivisionByZero, "Division by zero");') == []
    assert problems_in("x.cpp", 'throw ParseException(sqlstate::kSyntaxError, "x", 1, 2);') == []
    assert problems_in("x.cpp", 'throw IOException(e.State(), context + e.what());') == []
    assert problems_in("x.cpp", 'throw DatabaseException(shilmandb::sqlstate::kInternalError, f(a, "b, c"));') == []
    assert problems_in("x.cpp", "try { f(); } catch (...) { cleanup(); throw; }") == []
    assert problems_in("x.cpp", "if (error) std::rethrow_exception(error);") == []
    assert problems_in("x.cpp", 'int x = ok ? 1 : throw DatabaseException(sqlstate::kInternalError, "no");') == []
    assert problems_in("x.cpp", 'int x = ok ? 1 : throw DatabaseException("no");')
    allowed = "if (rc != 0) throw std::system_error(rc, std::generic_category(), what);"
    assert problems_in("src/executor/parallel/worker_pool.cpp", allowed) == []


def test_scanner_skips_comments_strings_and_lookalikes():
    source = (
        '// throw DatabaseException("in a line comment");\n'
        '/* throw DatabaseException("in a block comment");\n'
        '   throw DatabaseException("still in it"); */\n'
        'const char* s = "throw DatabaseException(\\"in a string\\");";\n'
        "char quote = '\"';\n"
        'const char* raw = R"(throw DatabaseException("raw");)";\n'
        "uint64_t big = 1'000'000;\n"
        "ThrowTooWide();\n"
        "std::rethrow_exception(error);\n"
        'throw DatabaseException("the only real one");\n'
    )
    found = problems_in("x.cpp", source)
    assert len(found) == 1, found
    assert found[0].startswith("x.cpp:10: ")


def test_header_codes_are_five_characters_and_distinct():
    header = (REPO / "src/common/sql_state.hpp").read_text(encoding="utf-8")
    constants = HEADER_CONSTANT.findall(header)
    assert len(constants) >= 23
    codes = [code for _, code in constants]
    for name, code in constants:
        assert re.fullmatch(r"[0-9A-Z]{5}", code), f"{name} = {code!r}"
    assert len(set(codes)) == len(codes), "two constants share a code"
    assert dict(constants)["kInternalError"] == "XX000"
    assert dict(constants)["kSyntaxError"] == "42601"
