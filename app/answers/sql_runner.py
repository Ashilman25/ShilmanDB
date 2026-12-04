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
LEFT_TRAP = "LEFT JOIN runs as an inner join"  # how the analyst check names this trap
NOT_LEFT_MESSAGES = {
    False: "the SQL couldn't be read and mentions an outer join other than LEFT JOIN",
    True: "the SQL mentions an outer join other than LEFT JOIN"
}


# True when the SQL has RIGHT, FULL or OUTER before JOIN, outside LEFT OUTER JOIN.
def has_other_outer_join_words(sql: str) -> bool:
    return has_outer_join_words(LEFT_JOIN.sub("JOIN", sql))


# The engine traps result without its LEFT JOIN trap, as the engine runs LEFT joins:
# a pass when that was its only trap, else a refusal for the rest.
def _without_left_trap(result):
    evidence = {**result.evidence, "left_join_runs": True}
    if not any(evidence.get(k) for k in ("repeated_tables", "constant_conjuncts", "few_table_ons", "text_arithmetic")):
        return ck.CheckResult(result.name, "pass", "no engine traps", evidence)
    
    return replace(result, message=result.message.replace(LEFT_TRAP + "; ", ""), evidence=evidence)


# Typed SQL's guard: LEFT JOIN runs, so only other outer joins and other traps refuse.
def apply_sql_guard(checks: list, sql: str, manifest: dict) -> list:
    checks = [_without_left_trap(c) if c.name == "engine_traps" and c.evidence.get("left_join") else c for c in checks]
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
