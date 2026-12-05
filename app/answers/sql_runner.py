from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace

from app.answers.analyst import Event, apply_guard, has_outer_join_words
from app.core import analyst_check
from app.core.datasets import Dataset

ck, sf = analyst_check.ck, analyst_check.sf

# Checks that need a question or a second answer, which typed SQL doesn't have.
NOT_FOR_SQL = ("second_phrasing", "terms")

LEFT_JOIN = re.compile(r"\bLEFT(?:\s+OUTER)?\s+JOIN\b", re.IGNORECASE)
# How the analyst check words the traps the engine has fixed, and its message's start.
TRAPS_PREFIX = "the engine runs this wrong: "
LEFT_TRAP = "LEFT JOIN runs as an inner join"
REPEATED_TRAP = "{} appears twice, and table qualifiers are ignored"
OTHER_TRAPS = ("constant_conjuncts", "few_table_ons", "text_arithmetic")
NOT_LEFT_MESSAGES = {
    False: "the SQL couldn't be read and mentions an outer join other than LEFT JOIN",
    True: "the SQL mentions an outer join other than LEFT JOIN"
}


# True when the SQL has RIGHT, FULL or OUTER before JOIN, outside LEFT OUTER JOIN.
def has_other_outer_join_words(sql: str) -> bool:
    return has_outer_join_words(LEFT_JOIN.sub("JOIN", sql))


# True when the engine traps result names a trap the engine has since fixed.
def _has_fixed_trap(result) -> bool:
    return result.name == "engine_traps" and bool(result.evidence.get("left_join") or result.evidence.get("repeated_tables"))


# The engine traps result without the traps the engine has fixed: LEFT JOIN runs, and
# names resolve to their table, so a table joined twice reads the right columns.
# A pass when those were its only traps, else a refusal for the rest.
# They come first in the message, so they leave as its head.
def _without_fixed_traps(result):
    evidence = dict(result.evidence)
    fixed = []
    if evidence.get("left_join"):
        evidence["left_join_runs"] = True
        fixed.append(LEFT_TRAP)
        
    if evidence.get("repeated_tables"):
        evidence["self_joins_run"] = True
        fixed += [REPEATED_TRAP.format(t) for t in evidence["repeated_tables"]]
        
    if not any(evidence.get(k) for k in OTHER_TRAPS):
        return ck.CheckResult(result.name, "pass", "no engine traps", evidence)

    head = TRAPS_PREFIX + "; ".join(fixed) + "; "
    return replace(result, message=result.message.replace(head, TRAPS_PREFIX, 1), evidence=evidence)


# Typed SQL's guard: LEFT JOIN and self-joins run, so other outer joins and traps refuse.
def apply_sql_guard(checks: list, sql: str, manifest: dict) -> list:
    checks = [_without_fixed_traps(c) if _has_fixed_trap(c) else c for c in checks]
    if not has_other_outer_join_words(sql) or any(c.name == "engine_traps" and c.level == "refuse" for c in checks):
        return checks

    readable = sf.facts(sql, manifest).ok
    guard = ck.CheckResult("engine_traps", "refuse", NOT_LEFT_MESSAGES[readable], {"guard": True, "readable": readable, "not_left": True})
    return [guard if c.name == "engine_traps" else c for c in checks]


# The analyst check's checks on typed SQL and this result, then a guard.
# It passes no claims, question or second answer.
def _checks(sql: str, result: dict, ds: Dataset, guard=apply_sql_guard) -> list:
    record = {
        "primary": {
            "final": "shown", 
            "sql": sql, 
            "result": result, 
            "claims": {}
        }, "rephrase": {}
    }
    return guard(ck.run_checks(record, {"question": ""}, ds.spec, ds.manifest), sql, ds.manifest)


# Engine traps for SQL not yet run, under the analyst's guard, which refuses outer joins:
# for the analyst's second answer, never typed SQL.
def pre_run_traps(sql: str, ds: Dataset):
    return next(c for c in _checks(sql, {}, ds, apply_guard) if c.name == "engine_traps")


# Typed SQL: not_run when the engine would run it wrong (nothing sent), else ran with the engine's evidence.
# A failed run keeps only the engine traps result, since checks of an error reply mean nothing.
def sql_events(sql: str, ds: Dataset, bridge) -> Iterator[Event]:
    traps = next(c for c in _checks(sql, {}, ds) if c.name == "engine_traps")
    if traps.level == "refuse":
        yield Event("not_run", {"sql": sql, "result": None}, [traps])
        return

    result = bridge.query(sql)
    record = {"sql": sql, "result": result}
    if result.get("ok") is not True:
        yield Event("ran", record, [traps])
        return
    yield Event("ran", record, [c for c in _checks(sql, result, ds) if c.name not in NOT_FOR_SQL])
