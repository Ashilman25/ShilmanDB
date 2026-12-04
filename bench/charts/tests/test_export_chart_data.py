"""Unit tests for bench/charts/export_chart_data.py."""
from __future__ import annotations

import csv
import importlib.util
import os
import sys
from pathlib import Path
from typing import Dict, List

import pytest

SPEC_PATH = Path(__file__).resolve().parents[1] / "export_chart_data.py"
spec = importlib.util.spec_from_file_location("export_chart_data", SPEC_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["export_chart_data"] = mod
spec.loader.exec_module(mod)

LAT_HEADER = "sf,query,config,median_latency_ms,rows,hits,misses\n"

REPORT_MD = """# Analyst check

**GO**

## The bars

| Bar | Count | Rate | 95% Wilson | Needs | Holds |
|---|---:|---:|---:|---:|---:|
| catch (bar 1): wrong shown answers warned or refused | 20 of 35 | 0.571 | 0.409-0.720 | at least 0.50 | yes |
| keep, refusals (bar 2): right shown answers refused | 0 of 227 | 0.000 | 0.000-0.017 | at most 0.10 | yes |
| keep, warnings (bar 3): right shown answers warned or refused | 18 of 227 | 0.079 | 0.051-0.122 | at most 0.25 | yes |

### Bar 1 by cause, and without engine_traps

| Wrong shown answers | Caught | Rate | 95% Wilson |
|---|---:|---:|---:|
| cause model | 20 of 35 | 0.571 | 0.409-0.720 |
"""

EVICTION_HEADER = ("sf,workload,config,pool_label,pool,pool_fraction,policy,seeds,misses,"
                   "misses_min,misses_max,vs_lru,vs_belady,best_classical\n")

SUMMARY_HEADER = ("sf,query,num_orders,best_order,best_ms,classical_order,classical_ms,"
                  "classical_over_best,learned_order,learned_ms,learned_over_best\n")


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


# A baseline results folder: baseline PASS, duckdb DRIFT, postgres FAIL, sqlite SKIP.
def make_baseline_dir(root: Path) -> Path:
    d = root / "baseline_sf1"
    d.mkdir(parents=True)
    (d / "latencies.csv").write_text(
        LAT_HEADER
        + "1.0,Q1,baseline,800.0,4,1,1\n"
        + "1.0,Q1,duckdb,40.0,4,,\n"
        + "1.0,Q1,postgres,900.0,4,,\n"
        + "1.0,Q1,sqlite_disk,2000.0,4,,\n"
        + "0.01,Q1,baseline,7.0,4,1,1\n"
    )
    (d / "correctness.csv").write_text(
        "sf,query,config,status\n"
        "1.0,Q1,baseline,PASS\n"
        "1.0,Q1,duckdb,DRIFT\n"
        "1.0,Q1,postgres,FAIL\n"
        "1.0,Q1,sqlite_disk,SKIP\n"
    )
    (d / "reference_checks.csv").write_text(
        "sf,query,config,reference,status,max_abs_diff,max_rel_diff\n"
        "1.0,Q1,baseline,SQLite,PASS,,\n"
        "1.0,Q1,duckdb,SQLite,DRIFT,1e-09,2e-12\n"
        "1.0,Q1,duckdb,DuckDB,DRIFT,3e-09,1e-12\n"
        "1.0,Q1,postgres,SQLite,FAIL,,\n"
    )
    (d / "environment.csv").write_text("key,value\nchip,Apple M5 Max\n")
    return d


def make_results_dir(root: Path) -> Path:
    r = root / "results"
    ev = r / "headroom" / "eviction"
    ev.mkdir(parents=True)
    rows = []
    for sf in ("0.01", "1.0"):
        for wl in ("stream", "mixed", "lookup"):
            for label, frac in (("default", "0.0142"), ("10%", "0.1"), ("25%", "0.25")):
                for pol, misses, vsb in (("lru", 130, 1.3), ("arc", 125, 1.25),
                                         ("arc_visit", 120, 1.2), ("lirs_visit", 115, 1.15),
                                         ("v2", 140, 1.4), ("belady", 100, 1.0)):
                    rows.append(f"{sf},{wl},+index,{label},10,{frac},{pol},3,{misses},"
                                f"{misses},{misses},1,{vsb},lirs_visit\n")
                rows.append(f"{sf},{wl},baseline,{label},10,{frac},lru,3,999,999,999,1,9.9,lru\n")
    (ev / "eviction_headroom.csv").write_text(EVICTION_HEADER + "".join(rows))
    join = r / "headroom" / "join_output_after"
    join.mkdir(parents=True)
    (join / "summary.csv").write_text(
        SUMMARY_HEADER
        + "0.1,Q3,4,a,1,a,1,1.5,a,1,1.5\n"
        + "1.0,Q3,4,a,1,b,1,1.0104,b,1,1.0104\n"
        + "1.0,Q10,8,a,1,b,1,1.01948,c,1,1.03\n"
    )
    an = r / "analyst_check"
    an.mkdir(parents=True)
    (an / "report.md").write_text(REPORT_MD)
    return r


def test_export_baseline_fail_has_no_time(tmp_path: Path) -> None:
    src = make_baseline_dir(tmp_path)
    out = tmp_path / "out"
    mod.export_baseline(src, "1", out)
    rows = {r["config"]: r for r in read_rows(out / "baseline_sf1.csv")}
    assert set(rows) == {"baseline", "duckdb", "postgres", "sqlite_disk"}   # SF=0.01 row dropped
    assert rows["postgres"]["status"] == "FAIL"
    assert rows["postgres"]["median_ms"] == ""
    assert rows["baseline"]["median_ms"] == "800.0"
    assert rows["sqlite_disk"]["status"] == "SKIP"
    assert rows["sqlite_disk"]["median_ms"] == "2000.0"
    assert rows["baseline"]["engine"] == "shilmandb"
    assert rows["sqlite_disk"]["engine"] == "sqlite"
    assert (out / "environment_sf1.csv").read_text() == "key,value\nchip,Apple M5 Max\n"


def test_export_baseline_keeps_drift_diffs(tmp_path: Path) -> None:
    src = make_baseline_dir(tmp_path)
    out = tmp_path / "out"
    mod.export_baseline(src, "1", out)
    rows = {r["config"]: r for r in read_rows(out / "baseline_sf1.csv")}
    duck = rows["duckdb"]
    assert duck["engine"] == "duckdb"
    assert duck["status"] == "DRIFT"
    assert duck["median_ms"] == "40.0"
    assert float(duck["max_abs_diff"]) == 3e-09     # largest over both references
    assert float(duck["max_rel_diff"]) == 2e-12
    assert rows["baseline"]["max_abs_diff"] == ""
    assert list(read_rows(out / "baseline_sf1.csv")[0]) == [
        "query", "engine", "config", "median_ms", "status", "max_abs_diff", "max_rel_diff"]


def test_export_analyst_reads_counts(tmp_path: Path) -> None:
    results = make_results_dir(tmp_path)
    out = tmp_path / "out"
    mod.export_analyst(out, results_dir=results)
    rows = read_rows(out / "analyst_bars.csv")
    assert [(r["count"], r["total"]) for r in rows] == [("20", "35"), ("0", "227"), ("18", "227")]
    assert rows[0]["wilson_low"] == "0.409"
    assert rows[0]["wilson_high"] == "0.720"
    assert rows[0]["rate"] == "0.571"
    assert rows[0]["needs"] == "at least 0.50"
    assert rows[0]["bar"].startswith("catch (bar 1)")


def test_export_eviction_picks_sf1_index_policies(tmp_path: Path) -> None:
    results = make_results_dir(tmp_path)
    out = tmp_path / "out"
    mod.export_eviction(out, results_dir=results)
    rows = read_rows(out / "eviction_misses.csv")
    assert {r["sf"] for r in rows} == {"1.0"}
    assert {r["kind"] for r in rows} == {"index_stream", "index_mixed"}
    assert {r["policy"] for r in rows} == {"lru", "arc_visit", "lirs_visit", "v2", "belady"}
    assert {r["pool_fraction"] for r in rows} == {"0.0142", "0.1", "0.25"}
    assert len(rows) == 2 * 3 * 5


def test_export_ceilings_join_and_eviction(tmp_path: Path) -> None:
    results = make_results_dir(tmp_path)
    out = tmp_path / "out"
    mod.export_ceilings(out, results_dir=results)
    rows = read_rows(out / "ceilings.csv")
    join = [r for r in rows if r["part"] == "join"]
    assert {(r["item"], r["method"]) for r in join} == {
        ("Q3", "classical"), ("Q3", "learned"), ("Q10", "classical"), ("Q10", "learned")}
    assert {r["sf"] for r in join} == {"1.0"}
    ev = [r for r in rows if r["part"] == "eviction"]
    assert {r["sf"] for r in ev} == {"0.01"}
    assert len(ev) == 8
    best = {r["item"]: float(r["ratio"]) for r in ev if r["method"] == "best_classical"}
    assert best == {"stream 10%": 1.15, "stream 25%": 1.15, "mixed 10%": 1.15, "mixed 25%": 1.15}
    v2 = {r["item"]: float(r["ratio"]) for r in ev if r["method"] == "v2"}
    assert set(v2.values()) == {1.4}


def set_tree_mode(root: Path, writable: bool) -> None:
    for dirpath, _, files in os.walk(root):
        mode = 0o755 if writable else 0o555
        os.chmod(dirpath, mode)
        for name in files:
            os.chmod(Path(dirpath) / name, 0o644 if writable else 0o444)


def test_export_never_writes_under_results(tmp_path: Path) -> None:
    results = make_results_dir(tmp_path)
    baseline = make_baseline_dir(results)
    out = tmp_path / "out"
    set_tree_mode(results, writable=False)
    try:
        mod.export_baseline(baseline, "1", out)
        mod.export_eviction(out, results_dir=results)
        mod.export_ceilings(out, results_dir=results)
        mod.export_analyst(out, results_dir=results)
        mod.main(["--results-dir", str(results), "--baseline-dir-sf1", str(baseline),
                  "--out", str(out)])
    finally:
        set_tree_mode(results, writable=True)
    assert sorted(p.name for p in out.iterdir()) == [
        "analyst_bars.csv", "baseline_sf1.csv", "ceilings.csv", "environment_sf1.csv",
        "eviction_misses.csv"]


def test_main_skips_missing_inputs(tmp_path: Path) -> None:
    out = tmp_path / "out"
    mod.main(["--results-dir", str(tmp_path / "nothing"), "--out", str(out)])
    assert not out.exists() or list(out.iterdir()) == []


def test_main_refuses_out_under_results_dir(tmp_path: Path, capsys) -> None:
    results = make_results_dir(tmp_path)
    out = results / "x"
    assert mod.main(["--results-dir", str(results), "--out", str(out)]) != 0
    assert not out.exists()
    assert "under" in capsys.readouterr().err


def test_main_refuses_out_under_repo_results(tmp_path: Path) -> None:
    results = make_results_dir(tmp_path)
    out = mod.RESULTS_DIR / "chart_export_refusal_test"
    assert mod.main(["--results-dir", str(results), "--out", str(out)]) != 0
    assert not out.exists()


# A baseline folder from (config, time, status) cells; status None means no correctness row.
def make_status_dir(root: Path, sf: str, cells, name: str = "baseline") -> Path:
    d = root / name
    d.mkdir(parents=True)
    lat = [LAT_HEADER] + [f"{sf},Q1,{config},{ms},4,,\n" for config, ms, _ in cells]
    (d / "latencies.csv").write_text("".join(lat))
    cor = ["sf,query,config,status\n"] + [f"{sf},Q1,{config},{st}\n" for config, _, st in cells if st is not None]
    (d / "correctness.csv").write_text("".join(cor))
    return d


def test_export_baseline_publishes_only_checked_times(tmp_path: Path) -> None:
    src = make_status_dir(tmp_path, "1.0", [
        ("baseline", "800.0", "PASS"),
        ("+index", "700.0", "DRIFT"),
        ("+vectorized", "600.0", "FAIL"),
        ("duckdb", "40.0", "SKIP"),
        ("postgres", "900.0", None),
        ("+learned", "950.0", "WEIRD"),
        ("sqlite_disk", "2000.0", "SKIP"),
        ("sqlite_memory", "1900.0", "SKIP"),
    ])
    out = tmp_path / "out"
    mod.export_baseline(src, "1", out)
    rows = {r["config"]: r for r in read_rows(out / "baseline_sf1.csv")}
    times = {c: r["median_ms"] for c, r in rows.items()}
    assert times == {
        "baseline": "800.0", "+index": "700.0", "+vectorized": "", "duckdb": "",
        "postgres": "", "+learned": "", "sqlite_disk": "2000.0", "sqlite_memory": "1900.0"}
    assert rows["postgres"]["status"] == ""        # no correctness row: status stays empty
    assert rows["duckdb"]["status"] == "SKIP"
    assert rows["+learned"]["status"] == "WEIRD"


def test_export_baseline_sf10_skip_has_no_time(tmp_path: Path) -> None:
    src = make_status_dir(tmp_path, "10.0", [
        ("duckdb", "400.0", "SKIP"),
        ("postgres", "9000.0", "PASS"),
        ("+index", "8000.0", "DRIFT"),
        ("sqlite_disk", "20000.0", "SKIP"),
        ("sqlite_memory", "19000.0", "SKIP"),
    ])
    out = tmp_path / "out"
    mod.export_baseline(src, "10", out)
    rows = {r["config"]: r for r in read_rows(out / "baseline_sf10.csv")}
    times = {c: r["median_ms"] for c, r in rows.items()}
    # SQLite is not the reference at SF=10, so its SKIP was never checked.
    assert times == {"duckdb": "", "postgres": "9000.0", "+index": "8000.0",
                     "sqlite_disk": "", "sqlite_memory": ""}
    assert rows["sqlite_disk"]["status"] == "SKIP"


def test_publishable_sqlite_skip_only_where_sqlite_is_the_reference() -> None:
    for sf in ("0.01", "0.1", "1", "1.0"):
        assert mod.publishable("sqlite_disk", "SKIP", sf)
    assert not mod.publishable("sqlite_disk", "SKIP", "10")
    assert not mod.publishable("sqlite_memory", "SKIP", "10.0")
    assert mod.publishable("sqlite_disk", "PASS", "10")
    assert not mod.publishable("duckdb", "SKIP", "1")


def test_export_baseline_refuses_missing_correctness(tmp_path: Path, capsys) -> None:
    src = make_baseline_dir(tmp_path)
    (src / "correctness.csv").unlink()
    out = tmp_path / "out"
    with pytest.raises(mod.StaleResultsError):
        mod.export_baseline(src, "1", out)
    assert not out.exists()
    assert mod.main(["--results-dir", str(tmp_path / "nothing"), "--baseline-dir-sf1", str(src),
                     "--out", str(out)]) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert str(src) in err and "correctness.csv" in err


def test_export_baseline_refuses_stale_correctness(tmp_path: Path, capsys) -> None:
    results = make_results_dir(tmp_path)
    src = make_baseline_dir(tmp_path)
    lat = src / "latencies.csv"
    os.utime(src / "correctness.csv", (1_000_000, 1_000_000))
    os.utime(lat, (2_000_000, 2_000_000))
    out = tmp_path / "out"
    with pytest.raises(mod.StaleResultsError):
        mod.export_baseline(src, "1", out)
    assert not out.exists()
    # Refused before any export runs, the others included.
    assert mod.main(["--results-dir", str(results), "--baseline-dir-sf10", str(src),
                     "--out", str(out)]) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert str(src) in err and "older" in err
    assert "cp -p" in err   # a plain cp -R makes a good folder look stale


def test_export_baseline_accepts_newer_correctness(tmp_path: Path) -> None:
    src = make_baseline_dir(tmp_path)
    os.utime(src / "latencies.csv", (1_000_000, 1_000_000))
    os.utime(src / "correctness.csv", (2_000_000, 2_000_000))
    out = tmp_path / "out"
    assert mod.main(["--results-dir", str(tmp_path / "nothing"), "--baseline-dir-sf1", str(src),
                     "--out", str(out)]) == 0
    assert (out / "baseline_sf1.csv").exists()


@pytest.mark.parametrize("flag", ["--baseline-dir-sf1", "--baseline-dir-sf10", "--join-dir"])
def test_main_refuses_out_under_input_dirs(tmp_path: Path, flag: str, capsys) -> None:
    src = make_baseline_dir(tmp_path)
    out = src / "charts"
    assert mod.main(["--results-dir", str(tmp_path / "nothing"), flag, str(src),
                     "--out", str(out)]) == 2
    assert not out.exists()
    assert "under" in capsys.readouterr().err


# The headline chart's inputs: a bar-run folder per scale factor.

HEADLINE_QUERIES = ["Q1", "Q3"]
ANSWER = "a,b\n1,2.50\n"


def write_answers(folder: Path, sf: str, text: str = ANSWER, queries=HEADLINE_QUERIES) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for q in queries:
        (folder / f"{q}_sf{sf}.csv").write_text(text)


# ShilmanDB's medians and answers (P at 10 ms, Q3 20 ms; P1 too, to be left out).
def write_ours(d: Path, sf: str, scale: float = 1.0) -> None:
    lat = [LAT_HEADER]
    for qi, q in enumerate(HEADLINE_QUERIES):
        lat.append(f"{sf},{q},columnar+parallel,{10.0 * (qi + 1) * scale},4,,\n")
        lat.append(f"{sf},{q},columnar+parallel_1thread,{99.0 * scale},4,,\n")
    (d / "latencies.csv").write_text("".join(lat))
    write_answers(d / "shilmandb_results" / "columnar+parallel", sf)


# DuckDB at 4, 5, 9 ms a run (median 5) and Postgres at 300, 400, 500 (median 400), times scale.
def write_refs(d: Path, sf: str, scale: float = 1.0) -> None:
    for engine, runs in (("duckdb", (4.0, 9.0, 5.0)), ("postgres", (300.0, 500.0, 400.0))):
        lines = ["sf,query,config,run,latency_ms\n"]
        for q in HEADLINE_QUERIES:
            lines += [f"{sf},{q},{engine},{i + 1},{ms * scale}\n" for i, ms in enumerate(runs)]
            lines += [f"{sf},{q},{engine}_1thread,1,9999\n"]
        (d / f"{engine}_latencies.csv").write_text("".join(lines))
        write_answers(d / f"{engine}_results" / engine, sf)


def make_headline_dirs(root: Path):
    sf10 = root / "sf10"
    sf10.mkdir(parents=True)
    write_ours(sf10, "10")
    write_refs(sf10, "10")
    (sf10 / "environment.csv").write_text("key,value\ndate,2026-12-04\nchip,Apple M5 Max\n")
    sf100 = root / "sf100"            # ShilmanDB only, no environment record
    sf100.mkdir()
    write_ours(sf100, "100", scale=10.0)
    refs = root / "refs100"
    refs.mkdir()
    write_refs(refs, "100", scale=10.0)
    (refs / "environment.csv").write_text("key,value\ndate,2026-11-28\nchip,Apple M5 Max\n")
    return sf10, sf100, refs


def headline_panels(sf10: Path, sf100: Path, refs: Path):
    return [mod.HeadlinePanel("10", sf10, sf10), mod.HeadlinePanel("100", sf100, refs, date="2026-12-01")]


def by_cell(rows):
    return {(r["sf"], r["query"], r["engine"]): r for r in rows}


def test_export_headline_rows_dates_and_medians(tmp_path: Path) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path)
    path = mod.export_headline(headline_panels(sf10, sf100, refs), tmp_path / "out")
    assert path.name == f"headline_{mod.HEADLINE_TAG}.csv"
    rows = read_rows(path)
    assert list(rows[0].keys()) == mod.HEADLINE_COLUMNS
    assert len(rows) == 2 * 2 * 3                  # 2 sizes x 2 queries x 3 engines
    cells = by_cell(rows)
    assert cells[("10", "Q3", "shilmandb")]["median_ms"] == "20.0"
    assert cells[("10", "Q3", "shilmandb")]["config"] == "columnar+parallel"
    assert cells[("10", "Q1", "duckdb")]["median_ms"] == "5.0"        # median of the runs
    assert cells[("100", "Q1", "postgres")]["median_ms"] == "4000.0"
    assert {r["status"] for r in rows} == {"PASS"}
    assert {r["machine"] for r in rows} == {"Apple M5 Max"}
    assert cells[("10", "Q1", "postgres")]["run_date"] == "2026-12-04"
    assert cells[("100", "Q1", "shilmandb")]["run_date"] == "2026-12-01"
    assert cells[("100", "Q1", "duckdb")]["run_date"] == "2026-11-28"
    assert cells[("100", "Q1", "shilmandb")]["source"].endswith("sf100")
    assert cells[("100", "Q1", "duckdb")]["source"].endswith("refs100")


def test_export_headline_wrong_answer_has_no_time(tmp_path: Path) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path)
    write_answers(sf10 / "shilmandb_results" / "columnar+parallel", "10", "a,b\n1,2.75\n", ["Q3"])
    rows = by_cell(read_rows(mod.export_headline(headline_panels(sf10, sf100, refs), tmp_path / "out")))
    bad = rows[("10", "Q3", "shilmandb")]
    assert (bad["status"], bad["median_ms"]) == ("FAIL", "")
    assert rows[("10", "Q1", "shilmandb")]["status"] == "PASS"
    assert rows[("10", "Q3", "duckdb")]["status"] == "PASS"   # the references still agree


def test_export_headline_drift_is_not_a_pass(tmp_path: Path) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path)
    for engine in ("duckdb", "postgres"):
        write_answers(sf10 / f"{engine}_results" / engine, "10", "a,b\n1,1000000000000.00\n", ["Q1"])
    write_answers(sf10 / "shilmandb_results" / "columnar+parallel", "10", "a,b\n1,1000000000000.02\n", ["Q1"])
    rows = by_cell(read_rows(mod.export_headline(headline_panels(sf10, sf100, refs), tmp_path / "out")))
    assert rows[("10", "Q1", "shilmandb")]["median_ms"] == ""


def test_export_headline_references_that_disagree_have_no_time(tmp_path: Path) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path)
    write_answers(refs / "postgres_results" / "postgres", "100", "a,b\n1,9.00\n", ["Q1"])
    rows = by_cell(read_rows(mod.export_headline(headline_panels(sf10, sf100, refs), tmp_path / "out")))
    for engine in ("duckdb", "postgres", "shilmandb"):
        assert rows[("100", "Q1", engine)]["median_ms"] == "", engine
    assert rows[("100", "Q3", "shilmandb")]["median_ms"] == "200.0"


def test_export_headline_missing_answer_file_is_a_fail(tmp_path: Path) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path)
    (sf10 / "shilmandb_results" / "columnar+parallel" / "Q1_sf10.csv").unlink()
    rows = by_cell(read_rows(mod.export_headline(headline_panels(sf10, sf100, refs), tmp_path / "out")))
    assert rows[("10", "Q1", "shilmandb")]["status"] == "FAIL"


def test_export_headline_needs_a_date(tmp_path: Path) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path)
    with pytest.raises(ValueError, match="date"):
        mod.export_headline([mod.HeadlinePanel("100", sf100, refs)], tmp_path / "out")


def test_main_writes_headline_and_never_under_its_inputs(tmp_path: Path, capsys) -> None:
    sf10, sf100, refs = make_headline_dirs(tmp_path / "in")
    out = tmp_path / "out"
    flags = ["--results-dir", str(tmp_path / "nothing"), "--headline-sf10", str(sf10),
             "--headline-sf100", str(sf100), "--headline-sf100-refs", str(refs),
             "--headline-sf100-date", "2026-12-01"]
    set_tree_mode(tmp_path / "in", writable=False)
    try:
        assert mod.main(flags + ["--out", str(out)]) == 0
    finally:
        set_tree_mode(tmp_path / "in", writable=True)
    assert len(read_rows(out / f"headline_{mod.HEADLINE_TAG}.csv")) == 12
    for inside in (sf10, sf100, refs):
        assert mod.main(flags + ["--out", str(inside / "charts")]) == 2
        assert not (inside / "charts").exists()
    assert "under" in capsys.readouterr().err


def test_main_headline_sf100_needs_its_refs(tmp_path: Path, capsys) -> None:
    sf10, sf100, _ = make_headline_dirs(tmp_path / "in")
    out = tmp_path / "out"
    assert mod.main(["--results-dir", str(tmp_path / "nothing"), "--headline-sf10", str(sf10),
                     "--headline-sf100", str(sf100), "--out", str(out)]) == 2
    assert "--headline-sf100-refs" in capsys.readouterr().err
    assert not out.exists()
