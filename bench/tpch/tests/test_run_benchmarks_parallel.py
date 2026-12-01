"""Tests for run_benchmarks.py's parallel configs, the thread sweep and parallel_stats copies."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pytest

SPEC_PATH = Path(__file__).resolve().parents[1] / "run_benchmarks.py"
spec = importlib.util.spec_from_file_location("run_benchmarks_parallel_under_test", SPEC_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["run_benchmarks_parallel_under_test"] = mod
spec.loader.exec_module(mod)

PARALLEL_FLAGS = ["--create-indexes", "true", "--execution-mode", "parallel", "--storage", "columnar"]
# load_tpch's parallel_stats.csv, with the memory and spill columns.
PARALLEL_STATS = ("query,run,threads,morsels,latch_wait_ms,memory_limit,peak_tracked_bytes,"
                  "spill_bytes_written,spill_bytes_read,spill_files,spill_partitions,spill_ms\n"
                  "Q5,0,18,27,0.000,150994944,150994944,3943119,3943119,95,215,2698.199\n")
# The keys load_tpch's run_info.csv ends with: peak memory and the memory limit.
RUN_INFO_MEMORY = "storage,columnar\nreuse_db,true\npeak_rss_bytes,192888832\nmemory_limit,150994944\n"


# The value after a flag in a command.
def _flag(cmd: List[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


# Which config a load_tpch command runs, read from its flags.
def _config_of(cmd: List[str]) -> str:
    if "--threads" not in cmd:
        return "columnar+parallel"
    return f"columnar+parallel_{_flag(cmd, '--threads')}thread"


# Stands in for load_tpch: writes a run's files, and parallel_stats.csv in parallel mode.
def _fake_load_tpch(commands: List[List[str]]):
    def run(cmd, **kwargs):
        cmd = list(cmd)
        commands.append(cmd)
        results = Path(_flag(cmd, "--results-dir"))
        results.mkdir(parents=True, exist_ok=True)
        (results / "latencies.csv").write_text(
            "query,run,rows,latency_ms,hits,misses,visits,reads,read_ms\n"
            + "".join(f"{q},0,1,1.0,10,1,2,1,0.1\n" for q in mod.QUERIES))
        info = "key,value\nsf,0.01\ndb_pages,7\neviction,lru\n"
        if _flag(cmd, "--execution-mode") == "parallel":
            info += RUN_INFO_MEMORY
            (results / "parallel_stats.csv").write_text(PARALLEL_STATS)
        (results / "run_info.csv").write_text(info)
        return mod.subprocess.CompletedProcess(cmd, 0, "", "")
    return run


# Runs the runner's main with the fake load_tpch and returns every command it ran.
def _run_main(monkeypatch: pytest.MonkeyPatch, out: Path, configs: str, *extra: str) -> List[List[str]]:
    commands: List[List[str]] = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_load_tpch(commands))
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--sf", "0.01", "--configs", configs,
                                      "--skip-correctness", "--output-dir", str(out), *extra])
    assert mod.main() == 0
    return commands


def test_parallel_config_flags() -> None:
    assert mod.PRIMARY_CONFIGS["columnar+parallel"] == PARALLEL_FLAGS
    assert mod.PRIMARY_CONFIGS["columnar+parallel_1thread"] == PARALLEL_FLAGS + ["--threads", "1"]


def test_sweep_names_are_not_configs_on_their_own() -> None:
    with pytest.raises(SystemExit):
        mod.resolve_configs("columnar+parallel_2thread")


def test_parallel_threads_list() -> None:
    assert mod.parallel_threads_list("2,4,6,12") == [2, 4, 6, 12]
    assert mod.parallel_threads_list("4,2,4") == [4, 2]
    assert mod.parallel_threads_list("1,256") == [1, 256]
    for bad in ("0", "257", "2,x", "", "-2"):
        with pytest.raises(argparse.ArgumentTypeError):
            mod.parallel_threads_list(bad)


def test_sweep_config_names() -> None:
    assert mod.sweep_configs([2, 4, 6, 12], []) == [
        "columnar+parallel_2thread", "columnar+parallel_4thread",
        "columnar+parallel_6thread", "columnar+parallel_12thread"]
    # 1 thread is the named config, never a second copy
    assert mod.sweep_configs([1, 2], []) == ["columnar+parallel_1thread", "columnar+parallel_2thread"]
    assert mod.sweep_configs([1, 2], ["columnar+parallel_1thread"]) == ["columnar+parallel_2thread"]


def test_sweep_command_flags(tmp_path: Path) -> None:
    cmd = mod.build_command(
        binary=Path("/bin/fake"), sf="0.01", config_name="columnar+parallel_4thread",
        data_dir=tmp_path, results_dir=tmp_path / "r", db_file=tmp_path / "db",
        pool_size=128, warmup_runs=1, timed_runs=5,
    )
    assert cmd[cmd.index("--no-verify") + 1:] == PARALLEL_FLAGS + ["--threads", "4"]


def test_sweep_runs_after_named_configs_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", "columnar+parallel,columnar+parallel_spill",
                         "--parallel-threads", "6,2,1,2")
    assert [_label_of(c) for c in commands] == [
        "columnar+parallel", "columnar+parallel_spill", "columnar+parallel_6thread",
        "columnar+parallel_2thread", "columnar+parallel_1thread"]


def test_parallel_configs_share_the_indexed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", "columnar+parallel,columnar+parallel_1thread",
                         "--parallel-threads", "2")
    by = {_config_of(c): c for c in commands}
    indexed = _flag(by["columnar+parallel"], "--db-file")
    assert indexed.endswith("tpch_sf0.01_indexed.db")
    assert "--reuse-db" not in by["columnar+parallel"]
    for name in ("columnar+parallel_1thread", "columnar+parallel_2thread"):
        assert _flag(by[name], "--db-file") == indexed
        assert "--reuse-db" in by[name]


def test_parallel_alone_loads_the_indexed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", "columnar+parallel", "--parallel-threads", "2")
    assert ["--reuse-db" in c for c in commands] == [False, True]
    assert _flag(commands[0], "--db-file").endswith("tpch_sf0.01_indexed.db")


def test_parallel_stats_copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    _run_main(monkeypatch, out, "columnar+parallel,columnar+parallel_1thread", "--parallel-threads", "2")
    assert sorted(p.name for p in out.glob("parallel_stats_*.csv")) == [
        "parallel_stats_columnar+parallel_1thread_sf0.01.csv",
        "parallel_stats_columnar+parallel_2thread_sf0.01.csv",
        "parallel_stats_columnar+parallel_sf0.01.csv"]
    assert (out / "parallel_stats_columnar+parallel_sf0.01.csv").read_text() == PARALLEL_STATS


def test_run_info_keeps_the_memory_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    _run_main(monkeypatch, out, "columnar+parallel")
    info = mod.read_run_info(out / "shilmandb_results" / "columnar+parallel" / "run_info_sf0.01.csv")
    assert info["peak_rss_bytes"] == "192888832"
    assert info["memory_limit"] == "150994944"
    assert info["eviction"] == "lru"


def test_sweep_rows_in_latencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    _run_main(monkeypatch, out, "columnar+parallel", "--parallel-threads", "2")
    configs = {line.split(",")[2] for line in (out / "latencies.csv").read_text().splitlines()[1:]}
    assert configs == {"columnar+parallel", "columnar+parallel_2thread"}


SF100_POOL, SF100_LIMIT, SPILL_LIMIT = "2097152", "4294967296", "268435456"
QUERY_TABLES = ["region", "nation", "part", "supplier", "customer", "orders", "lineitem"]


# Every value given to a flag in a command.
def _flag_values(cmd: List[str], name: str) -> List[str]:
    return [cmd[i + 1] for i, arg in enumerate(cmd) if arg == name]


# The label a command runs under, read from its temp results folder's name.
def _label_of(cmd: List[str]) -> str:
    name = Path(_flag(cmd, "--results-dir")).name
    m = re.match(rf"shilmandb_(.+)_sf{re.escape(_flag(cmd, '--sf'))}_", name)
    assert m, name
    return m.group(1)


# The fake load_tpch, plus the database file a loading run leaves,
# and the stream files of a workload.
# fails(index, cmd) picks runs that exit 1 and write nothing.
def _fake_loader(commands: List[List[str]], fails: Callable[[int, List[str]], bool] = lambda i, c: False):
    write_files = _fake_load_tpch(commands)

    def run(cmd, **kwargs):
        cmd = list(cmd)
        if fails(len(commands), cmd):
            commands.append(cmd)
            return mod.subprocess.CompletedProcess(cmd, 1, "", "load failed\n")
        done = write_files(cmd, **kwargs)
        if "--reuse-db" not in cmd:
            Path(_flag(cmd, "--db-file")).write_text("loaded")
        if "--workload" in cmd:
            results = Path(_flag(cmd, "--results-dir"))
            for name in ("stream", "stream_queries", "stream_results"):
                (results / f"{name}.csv").write_text("seq\n")
            (results / "stream_totals.csv").write_text(
                "pass,warmup,items,latency_ms,hits,misses,visits,reads,read_ms,query_misses,lookup_misses\n"
                "0,0,4,1.0,10,1,2,1,0.1,1,0\n")
        return done
    return run


# Runs main at one scale factor with the fake loader; returns every load_tpch command.
def _main_at(monkeypatch: pytest.MonkeyPatch, out: Path, sf: str, configs: str, *extra: str,
             fails: Callable[[int, List[str]], bool] = lambda i, c: False) -> List[List[str]]:
    commands: List[List[str]] = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_loader(commands, fails))
    monkeypatch.setattr(mod, "workload_query_rows", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--sf", sf, "--configs", configs,
                                      "--skip-correctness", "--output-dir", str(out), *extra])
    assert mod.main() == 0
    return commands


# main's refusal message for these arguments; nothing may run.
def _refusal(monkeypatch: pytest.MonkeyPatch, out: Path, *argv: str) -> str:
    commands: List[List[str]] = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_loader(commands))
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", *argv, "--skip-correctness", "--output-dir", str(out)])
    with pytest.raises(SystemExit) as err:
        mod.main()
    assert commands == []
    return str(err.value)


# One tiny .tbl per query table under data/sf<sf>/.
def _tiny_data(root: Path, sf: str = "0.01") -> Path:
    folder = root / f"sf{sf}"
    folder.mkdir(parents=True)
    for table in QUERY_TABLES:
        (folder / f"{table}.tbl").write_text("1|a|\n2|b|\n")
    return root


def _read_dicts(path: Path) -> List[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_sf100_is_known_only_when_named() -> None:
    assert mod.KNOWN_SCALE_FACTORS == ["0.01", "0.1", "1.0", "10", "100"]
    assert mod.resolve_sfs(None) == ["0.01", "0.1", "1.0"]
    assert mod.resolve_sfs(["100", "10"]) == ["10", "100"]
    assert mod.POOL_SIZES["100"] == 2097152
    assert mod.MEMORY_LIMITS == {"100": 4 << 30}


def test_new_parallel_configs_are_columnar_and_outside_all() -> None:
    assert mod.PRIMARY_CONFIGS["columnar+parallel_spill"] == PARALLEL_FLAGS + ["--memory-limit", SPILL_LIMIT]
    assert mod.PRIMARY_CONFIGS["columnar+parallel_direct"] == PARALLEL_FLAGS + ["--direct-io"]
    assert mod.PRIMARY_CONFIGS["columnar+parallel_20g"] == PARALLEL_FLAGS + ["--memory-limit", SF100_LIMIT]
    for name in ("columnar+parallel_spill", "columnar+parallel_direct", "columnar+parallel_20g"):
        assert name in mod.KNOWN_CONFIG_NAMES
        assert name not in mod.ALL_CONFIG_NAMES
        assert mod.is_parallel_config(name)
    assert mod.is_parallel_config("columnar+parallel_6thread")
    assert not any(mod.is_parallel_config(n) for n in ("sqlite_disk", "duckdb", "postgres_1worker"))


def test_new_parallel_configs_share_the_indexed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _main_at(monkeypatch, tmp_path / "out", "0.01",
                        "columnar+parallel,columnar+parallel_spill,columnar+parallel_direct,columnar+parallel_20g")
    assert [_label_of(c) for c in commands] == ["columnar+parallel", "columnar+parallel_spill",
                                                "columnar+parallel_direct", "columnar+parallel_20g"]
    assert len({_flag(c, "--db-file") for c in commands}) == 1
    assert ["--reuse-db" in c for c in commands] == [False, True, True, True]


def test_sf100_parallel_configs_get_pool_and_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _main_at(monkeypatch, tmp_path / "out", "100",
                        "columnar+parallel,columnar+parallel_1thread,columnar+parallel_direct",
                        "--parallel-threads", "4")
    assert [_label_of(c) for c in commands] == ["columnar+parallel", "columnar+parallel_1thread",
                                                "columnar+parallel_direct", "columnar+parallel_4thread"]
    for cmd in commands:
        assert _flag_values(cmd, "--pool-size") == [SF100_POOL]
        assert _flag_values(cmd, "--memory-limit") == [SF100_LIMIT]

    # Below 100 a parallel config keeps the database's default limit
    for cmd in _main_at(monkeypatch, tmp_path / "out10", "10", "columnar+parallel", "--parallel-threads", "4"):
        assert "--memory-limit" not in cmd
        assert _flag_values(cmd, "--pool-size") == ["8192"]


def test_sf100_refuses_configs_without_a_memory_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    message = _refusal(monkeypatch, tmp_path / "o1", "--sf", "100", "--configs", "all")
    assert message == "Error: only the parallel configs run at SF=100; refused: sqlite_disk, sqlite_memory"

    message = _refusal(monkeypatch, tmp_path / "o2", "--sf", "10", "--sf", "100", "--configs",
                       "columnar+parallel,sqlite_disk,columnar+parallel_1thread")
    assert message == "Error: only the parallel configs run at SF=100; refused: sqlite_disk"

    for flag in (["--pool-fractions", "0.5"], ["--workloads", "single,stream"]):
        message = _refusal(monkeypatch, tmp_path / "o3", "--sf", "100", "--configs", "columnar+parallel", *flag)
        assert flag[0] in message


def test_spill_config_overrides_the_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for sf in ("0.01", "100"):
        commands = _main_at(monkeypatch, tmp_path / f"out{sf}", sf, "columnar+parallel_spill")
        assert _flag_values(commands[0], "--memory-limit") == [SPILL_LIMIT]
        assert "--cold" not in commands[0]


def test_direct_parallel_config_runs_cold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    cmd = _main_at(monkeypatch, out, "0.01", "columnar+parallel_direct")[0]
    assert cmd.count("--direct-io") == 1 and cmd.count("--cold") == 1
    assert _label_of(cmd) == "columnar+parallel_direct"
    options = mod.parse_label("columnar+parallel_direct")
    assert (options.base, options.direct_io) == ("columnar+parallel", True)
    assert {r["direct_io"] for r in _read_dicts(out / "latencies.csv")} == {"true"}

    # The global --direct-io adds --cold to every single-query run
    commands = _main_at(monkeypatch, tmp_path / "out2", "0.01", "columnar+parallel,columnar+parallel_1thread",
                        "--direct-io", "--parallel-threads", "2")
    assert [_label_of(c) for c in commands] == ["columnar+parallel_direct", "columnar+parallel_1thread_direct",
                                                "columnar+parallel_2thread_direct"]
    assert all(c.count("--direct-io") == 1 and c.count("--cold") == 1 for c in commands)


def test_direct_config_and_flag_together_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    message = _refusal(monkeypatch, tmp_path / "out", "--sf", "0.01", "--configs", "columnar+parallel_direct", "--direct-io")
    assert "columnar+parallel_direct" in message and "--direct-io" in message


def test_workloads_never_get_cold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    commands = _main_at(monkeypatch, out, "0.01", "columnar+parallel_direct,columnar+parallel",
                        "--workloads", "stream")
    assert all("--cold" not in c for c in commands)
    assert ["--direct-io" in c for c in commands] == [True, False]
    # The workload label puts _direct last, so it still reads as direct I/O
    rows = _read_dicts(out / "workloads.csv")
    assert [(r["config"], r["direct_io"]) for r in rows] == [
        ("columnar+parallel_stream_s1_direct", "true"), ("columnar+parallel_stream_s1", "false")]


def test_parallel_20g_overrides_the_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    commands = _main_at(monkeypatch, out, "10", "columnar+parallel,columnar+parallel_20g")
    by = {_label_of(c): c for c in commands}
    assert _flag_values(by["columnar+parallel_20g"], "--pool-size") == [SF100_POOL]
    assert _flag_values(by["columnar+parallel_20g"], "--memory-limit") == [SF100_LIMIT]
    assert _flag_values(by["columnar+parallel"], "--pool-size") == ["8192"]
    pools = {r["config"]: r["pool_size"] for r in _read_dicts(out / "hit_rates.csv")}
    assert pools == {"columnar+parallel": "8192", "columnar+parallel_20g": SF100_POOL}

    cmd = _main_at(monkeypatch, tmp_path / "out100", "100", "columnar+parallel_20g")[0]
    assert _flag_values(cmd, "--pool-size") == [SF100_POOL]
    assert _flag_values(cmd, "--memory-limit") == [SF100_LIMIT]


def test_columnar_dir_reuses_a_marked_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _tiny_data(tmp_path / "data")
    shared = tmp_path / "columnar"
    extra = ("--data-dir", str(data), "--columnar-dir", str(shared))

    first = _main_at(monkeypatch, tmp_path / "o1", "0.01", "columnar+parallel", *extra)
    assert "--reuse-db" not in first[0]
    assert Path(_flag(first[0], "--db-file")) == shared / "tpch_sf0.01_indexed.db"
    marker = shared / "tpch_sf0.01_indexed.loaded"
    assert json.loads(marker.read_text()) == {"exit_status": 0, "row_counts": {t: 2 for t in QUERY_TABLES}}

    # The folder outlives the call, so the next call reuses the file
    second = _main_at(monkeypatch, tmp_path / "o2", "0.01", "columnar+parallel,columnar+parallel_1thread", *extra)
    assert ["--reuse-db" in c for c in second] == [True, True]

    # Changed data makes the marker stale: the file is loaded again, then reused
    with (data / "sf0.01" / "region.tbl").open("a") as f:
        f.write("3|c|\n")
    third = _main_at(monkeypatch, tmp_path / "o3", "0.01", "columnar+parallel,columnar+parallel_1thread", *extra)
    assert ["--reuse-db" in c for c in third] == [False, True]
    assert json.loads(marker.read_text())["row_counts"]["region"] == 3


def test_columnar_dir_reloads_on_a_bad_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _tiny_data(tmp_path / "data")
    shared = tmp_path / "columnar"
    extra = ("--data-dir", str(data), "--columnar-dir", str(shared))
    _main_at(monkeypatch, tmp_path / "o0", "0.01", "columnar+parallel", *extra)
    marker = shared / "tpch_sf0.01_indexed.loaded"
    good = marker.read_text()

    bad_markers = [json.dumps({"exit_status": 1, "row_counts": {t: 2 for t in QUERY_TABLES}}), "not json", "[]"]
    for i, text in enumerate(bad_markers):
        marker.write_text(text)
        cmd = _main_at(monkeypatch, tmp_path / f"o{i + 1}", "0.01", "columnar+parallel", *extra)[0]
        assert "--reuse-db" not in cmd, text
        assert marker.read_text() == good

    # A marker without its file
    (shared / "tpch_sf0.01_indexed.db").unlink()
    cmd = _main_at(monkeypatch, tmp_path / "o9", "0.01", "columnar+parallel", *extra)[0]
    assert "--reuse-db" not in cmd


def test_columnar_dir_failed_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _tiny_data(tmp_path / "data")
    shared = tmp_path / "columnar"
    extra = ("--data-dir", str(data), "--columnar-dir", str(shared))
    _main_at(monkeypatch, tmp_path / "o1", "0.01", "columnar+parallel", *extra)
    marker = shared / "tpch_sf0.01_indexed.loaded"
    good = marker.read_text()

    # A failed reuse leaves the marker as it was
    cmd = _main_at(monkeypatch, tmp_path / "o2", "0.01", "columnar+parallel", *extra, fails=lambda i, c: True)[0]
    assert "--reuse-db" in cmd
    assert marker.read_text() == good

    # A load deletes the marker first; a failed one writes none,
    # so the next run loads again
    (data / "sf0.01" / "nation.tbl").write_text("1|a|\n")
    commands = _main_at(monkeypatch, tmp_path / "o3", "0.01", "columnar+parallel,columnar+parallel_1thread", *extra,
                        fails=lambda i, c: i == 0)
    assert ["--reuse-db" in c for c in commands] == [False, False]
    assert json.loads(marker.read_text())["row_counts"]["nation"] == 1


def test_without_columnar_dir_the_files_stay_temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _main_at(monkeypatch, tmp_path / "out", "0.01", "columnar+parallel,columnar+parallel_1thread")
    assert ["--reuse-db" in c for c in commands] == [False, True]
    assert not Path(_flag(commands[0], "--db-file")).parent.exists()


# A load_tpch stand-in that keeps every timed run, except the counts in short:
# {label: {query: runs kept}}. It prints stdout and stderr and exits with status.
def _fake_runs(commands: List[List[str]], short: Optional[Dict[str, Dict[str, int]]] = None,
               stdout: str = "", stderr: str = "", status: int = 0):
    def run(cmd, **kwargs):
        cmd = [str(c) for c in cmd]
        commands.append(cmd)
        results = Path(_flag(cmd, "--results-dir"))
        kept = (short or {}).get(_label_of(cmd), {})
        runs = int(_flag(cmd, "--runs"))
        lines = ["query,run,rows,latency_ms,hits,misses,visits,reads,read_ms"]
        for q in mod.QUERIES:
            lines += [f"{q},{r},1,{10 + r}.0,10,1,2,1,0.1" for r in range(kept.get(q, runs))]
        (results / "latencies.csv").write_text("\n".join(lines) + "\n")
        (results / "run_info.csv").write_text("key,value\nsf,0.01\neviction,lru\n")
        if "--reuse-db" not in cmd and Path(_flag(cmd, "--db-file")).is_absolute():
            Path(_flag(cmd, "--db-file")).write_text("loaded")
        return mod.subprocess.CompletedProcess(cmd, status, stdout, stderr)
    return run


# Runs main with argv and a stand-in for subprocess.run; returns main's exit code.
def _main_with(monkeypatch: pytest.MonkeyPatch, fake, *argv: str) -> int:
    monkeypatch.setattr(mod.subprocess, "run", fake)
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", *argv])
    return mod.main()


def test_each_load_tpch_call_leaves_its_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    argv = ("--sf", "0.01", "--configs", "columnar+parallel", "--parallel-threads", "2",
            "--skip-correctness", "--output-dir", str(out))
    commands: List[List[str]] = []
    fake = _fake_runs(commands, stdout="  idx_part_partkey on part(p_partkey) ... done (12 ms)\n",
                      stderr="  warmup Q1 failed: boom\n")
    assert _main_with(monkeypatch, fake, *argv) == 0
    log = out / "shilmandb_results" / "columnar+parallel" / "log_sf0.01.txt"
    text = log.read_text()
    assert text.startswith(f"$ {' '.join(commands[0])}\nexit 0\n")
    assert "done (12 ms)" in text and "warmup Q1 failed: boom" in text
    assert "exit 0" in (out / "shilmandb_results" / "columnar+parallel_2thread" / "log_sf0.01.txt").read_text()

    # A failed call leaves its log too, replacing the earlier one for this label
    fake = _fake_runs(commands, stdout="Loaded 7 tables\n", stderr="Error: could not open the database\n", status=1)
    assert _main_with(monkeypatch, fake, *argv) == 0
    text = log.read_text()
    assert "exit 1" in text and "Error: could not open the database" in text and "Loaded 7 tables" in text
    assert "done (12 ms)" not in text


def test_a_timed_out_call_leaves_its_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(cmd, **kwargs):
        raise mod.subprocess.TimeoutExpired(cmd, 5, output=b"Loaded 7 tables\n", stderr=b"still going\n")
    out = tmp_path / "out"
    assert _main_with(monkeypatch, fake, "--sf", "0.01", "--configs", "columnar+parallel", "--timeout", "5",
                      "--skip-correctness", "--output-dir", str(out)) == 0
    text = (out / "shilmandb_results" / "columnar+parallel" / "log_sf0.01.txt").read_text()
    assert "timed out after 5s" in text and "Loaded 7 tables" in text and "still going" in text


FAILED_RUN = "    run 1: FAILED (12 ms) - out of temp space in /tmp/x while spilling: No space left on device"


def test_a_query_short_of_its_runs_is_warned_and_summarized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "out"
    fake = _fake_runs([], short={"columnar+parallel_spill": {"Q5": 3, "Q19": 0}}, stderr=FAILED_RUN + "\n")
    assert _main_with(monkeypatch, fake, "--sf", "0.01", "--configs", "columnar+parallel,columnar+parallel_spill",
                      "--skip-correctness", "--output-dir", str(out)) == 0
    captured = capsys.readouterr()
    lines = captured.err.rstrip("\n").splitlines()
    # Warned once when the call ends, with its stderr;
    # P kept every run, so its stderr isn't shown
    assert lines.count("  ! columnar+parallel_spill @ SF=0.01 Q5: 3 of 5 timed runs succeeded") == 1
    assert lines.count("  ! columnar+parallel_spill @ SF=0.01 Q19: 0 of 5 timed runs succeeded") == 1
    assert lines.count(f"    {FAILED_RUN}") == 1
    assert "columnar+parallel @" not in captured.err
    # Again at the very end
    assert lines[-3:] == ["! 2 queries kept fewer timed runs than --runs 5:",
                          "  columnar+parallel_spill @ SF=0.01 Q5: 3 of 5 timed runs",
                          "  columnar+parallel_spill @ SF=0.01 Q19: 0 of 5 timed runs"]
    # latencies.csv keeps its columns; the median is over the runs that succeeded
    rows = _read_dicts(out / "latencies.csv")
    assert list(rows[0]) == mod.LATENCIES_HEADER
    q5 = next(r for r in rows if r["config"] == "columnar+parallel_spill" and r["query"] == "Q5")
    assert q5["median_latency_ms"] == "11.0000"


def test_complete_runs_print_no_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture) -> None:
    fake = _fake_runs([], stderr="  warmup Q1 failed: boom\n")
    assert _main_with(monkeypatch, fake, "--sf", "0.01", "--configs", "columnar+parallel,columnar+parallel_spill",
                      "--skip-correctness", "--output-dir", str(tmp_path / "out")) == 0
    assert capsys.readouterr().err == ""


def test_a_failed_call_is_in_the_closing_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                capsys: pytest.CaptureFixture) -> None:
    fake = _fake_runs([], stderr="Error: could not open the database\n", status=1)
    assert _main_with(monkeypatch, fake, "--sf", "0.01", "--configs", "columnar+parallel",
                      "--skip-correctness", "--output-dir", str(tmp_path / "out")) == 0
    lines = capsys.readouterr().err.rstrip("\n").splitlines()
    assert "    Error: could not open the database" in lines
    assert lines[-2:] == ["! 1 ShilmanDB call failed:", "  columnar+parallel @ SF=0.01: load_tpch exited 1, no times kept"]


def test_relative_folders_are_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _tiny_data(tmp_path / "data")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    compares: List[List[str]] = []
    monkeypatch.setattr(mod, "compare_output", lambda cmd: compares.append(cmd) or ("", ""))
    argv = ("--sf", "0.01", "--configs", "columnar+parallel", "--data-dir", str(data),
            "--columnar-dir", "cols", "--output-dir", "out")

    # load_tpch runs from the repo root, so a relative path would point it somewhere else
    first: List[List[str]] = []
    assert _main_with(monkeypatch, _fake_runs(first), *argv) == 0
    assert Path(_flag(first[0], "--db-file")) == elsewhere / "cols" / "tpch_sf0.01_indexed.db"
    assert (elsewhere / "cols" / "tpch_sf0.01_indexed.loaded").exists()
    for flag in ("--shilmandb-dir", "--reference-dir"):
        assert Path(_flag(compares[0], flag)).is_relative_to(elsewhere / "out")

    # The marker sits beside the file, so the next call reuses the file
    second: List[List[str]] = []
    assert _main_with(monkeypatch, _fake_runs(second), *argv) == 0
    assert "--reuse-db" in second[0]


# The SF=100 bar run's argument list, word for word.
SF100_BAR_ARGV = ["--sf", "100",
           "--configs", "columnar+parallel,columnar+parallel_1thread,columnar+parallel_spill,"
                        "columnar+parallel_direct,duckdb_20g",
           "--parallel-threads", "2,4,6,12", "--columnar-dir", "bench/tpch_data/sf100_db",
           "--duckdb", "--postgres", "--skip-sqlite", "--skip-correctness",
           "--output-dir", "bench/results/out_of_core_sf100"]


def test_sf100_bar_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    # Relative folders land under tmp_path, never in the repo
    monkeypatch.chdir(tmp_path)
    data = _tiny_data(tmp_path / "data", "100")
    monkeypatch.setattr(mod, "DEFAULT_DATA_DIR", data)
    monkeypatch.setattr(mod, "command_output", lambda cmd: "stub")
    # The SF=100 load left the indexed file and its marker
    kept = tmp_path / "bench" / "tpch_data" / "sf100_db"
    kept.mkdir(parents=True)
    (kept / "tpch_sf100_indexed.db").write_text("loaded")
    (kept / "tpch_sf100_indexed.loaded").write_text(
        json.dumps({"exit_status": 0, "row_counts": {t: 2 for t in QUERY_TABLES}}))

    calls: List[List[str]] = []
    load_tpch = _fake_runs(calls)

    def fake(cmd, **kwargs):
        cmd = [str(c) for c in cmd]
        engine = next((e for e in ("duckdb", "postgres") if cmd[1].endswith(f"run_{e}_benchmarks.py")), None)
        if engine is None:
            return load_tpch(cmd, **kwargs)
        calls.append(cmd)
        out, configs = Path(_flag(cmd, "--output-dir")), _flag(cmd, "--configs").split(",")
        rows = [f"100,{q},{c},{r},{r + 5.0}" for c in configs for q in mod.QUERIES for r in (1, 2, 3, 4, 5)]
        (out / f"{engine}_latencies.csv").write_text("sf,query,config,run,latency_ms\n" + "\n".join(rows) + "\n")
        (out / f"{engine}_info.csv").write_text("key,value\n")
        return mod.subprocess.CompletedProcess(cmd, 0)

    assert _main_with(monkeypatch, fake, *SF100_BAR_ARGV) == 0
    assert capsys.readouterr().err == ""

    ours, engines = calls[:8], calls[8:]
    assert [_label_of(c) for c in ours] == [
        "columnar+parallel", "columnar+parallel_1thread", "columnar+parallel_spill", "columnar+parallel_direct",
        "columnar+parallel_2thread", "columnar+parallel_4thread", "columnar+parallel_6thread", "columnar+parallel_12thread"]
    for cmd in ours:
        assert "--reuse-db" in cmd
        assert Path(_flag(cmd, "--db-file")) == kept / "tpch_sf100_indexed.db"
        assert _flag_values(cmd, "--pool-size") == [SF100_POOL]
        assert _flag_values(cmd, "--memory-limit") == [SPILL_LIMIT if "spill" in _label_of(cmd) else SF100_LIMIT]
        direct = _label_of(cmd) == "columnar+parallel_direct"
        assert (cmd.count("--direct-io"), cmd.count("--cold")) == ((1, 1) if direct else (0, 0))
        assert (_flag(cmd, "--warmup"), _flag(cmd, "--runs")) == ("1", "5")
    assert [_flag_values(c, "--threads") for c in ours] == [[], ["1"], [], [], ["2"], ["4"], ["6"], ["12"]]

    # DuckDB after ShilmanDB, Postgres last, each told its configs
    assert [c[1].rsplit("/", 1)[-1] for c in engines] == ["run_duckdb_benchmarks.py", "run_postgres_benchmarks.py"]
    assert [_flag(c, "--configs") for c in engines] == ["duckdb,duckdb_1thread,duckdb_20g", "postgres,postgres_1worker"]
    assert all(_flag(c, "--sf") == "100" for c in engines)
    results = tmp_path / "bench" / "results" / "out_of_core_sf100"
    assert all(Path(_flag(c, "--output-dir")) == results for c in engines)
    configs = {r["config"] for r in _read_dicts(results / "latencies.csv")}
    assert {"columnar+parallel_direct", "columnar+parallel_12thread", "duckdb_20g", "postgres_1worker"} <= configs


RETIRED = ["baseline", "+index", "+learned", "+vectorized", "columnar", "columnar+index", "columnar+vectorized"]
P1 = "columnar+parallel_1thread"


# The exact refusal for a retired config name.
def _retired_text(name: str) -> str:
    return (f"Error: {name} is retired: the row store and the tuple and vectorized executors are gone; "
            "use columnar+parallel or columnar+parallel_1thread")


def test_all_is_the_parallel_configs_and_sqlite() -> None:
    expected = ["columnar+parallel", P1, "sqlite_disk", "sqlite_memory"]
    assert mod.ALL_CONFIG_NAMES == expected
    assert mod.resolve_configs("all") == expected
    for name in ("columnar+parallel_spill", "columnar+parallel_direct", "columnar+parallel_20g"):
        assert name in mod.KNOWN_CONFIG_NAMES and name not in mod.ALL_CONFIG_NAMES


@pytest.mark.parametrize("name", RETIRED)
def test_a_retired_config_is_refused(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    assert name not in mod.PRIMARY_CONFIGS and name not in mod.KNOWN_CONFIG_NAMES
    assert _refusal(monkeypatch, out, "--sf", "0.01", "--configs", name) == _retired_text(name)
    assert not out.exists()


def test_the_first_retired_name_is_the_one_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    message = _refusal(monkeypatch, out, "--sf", "0.01", "--configs", "columnar+parallel,+vectorized,baseline")
    assert message == _retired_text("+vectorized")
    assert not out.exists()


def test_v1_eviction_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Its own text at any scale factor, SF=100's parallel-only rule included
    for sf in ("0.01", "100"):
        out = tmp_path / f"out{sf}"
        message = _refusal(monkeypatch, out, "--sf", sf, "--configs", "columnar+parallel", "--v1-eviction")
        assert message == ("Error: --v1-eviction is retired with the +learned config; "
                           "run load_tpch with --use-learned-eviction --eviction-model-version v1")
        assert not out.exists()
    assert not hasattr(mod, "run_v1_eviction_sweep")


def test_the_v1_eviction_flag_says_retired(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--help"])
    with pytest.raises(SystemExit):
        mod.parse_args()
    text = " ".join(capsys.readouterr().out.split())
    assert "--v1-eviction Retired with the +learned config; refused" in text
    # No help line offers a retired config
    for word in ("baseline", "+index", "vectorized"):
        assert word not in text
    assert text.count("+learned") == 1


@pytest.mark.parametrize("workload", ["single", "stream", "lookup", "mixed"])
def test_fraction_runs_use_one_thread(workload: str) -> None:
    assert mod.fraction_config(workload) == P1
    runs = mod.planned_runs(["0.01"], [], [workload], [0], [0.25])
    assert runs == [mod.RunSpec("0.01", P1, workload, 130, 0, 0.25)]


def test_fractions_are_of_the_columnar_table_pages() -> None:
    assert mod.COLUMNAR_TABLE_PAGES == {"0.01": 521, "0.1": 5028, "1.0": 50655, "10": 517407}
    assert mod.columnar_pool_for_fraction("0.01", 0.25) == 130        # 130.25
    assert mod.columnar_pool_for_fraction("1.0", 0.1) == 5066         # 5,065.5 rounds to even
    assert mod.columnar_pool_for_fraction("10", 0.01) == 5174         # 5,174.07
    assert mod.columnar_pool_for_fraction("0.01", 0.001) == mod.MIN_POOL_PAGES
    with pytest.raises(ValueError, match="COLUMNAR_TABLE_PAGES has no entry for SF=100"):
        mod.columnar_pool_for_fraction("100", 0.25)
    # The row store's numbers stay for the eviction studies
    assert mod.DB_PAGES == {"0.01": 1448, "0.1": 14417, "1.0": 144032, "10": 1439816}
    assert mod.pool_for_fraction("0.01", 0.25) == 362
    # Without a fraction in the label, the pool is a share of the table pages
    assert mod.pool_fraction_text(P1, "0.01", 128) == "0.2457"         # 128 / 521
    assert mod.pool_fraction_text(f"{P1}_frac0.25", "0.01", 130) == "0.2500"


def test_fraction_runs_alone_get_the_shared_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    commands = _main_at(monkeypatch, out, "0.01", "sqlite_disk", "--pool-fractions", "0.25",
                        "--eviction-policies", "lru,clock", "--skip-sqlite")
    assert [_label_of(c) for c in commands] == [f"{P1}_frac0.25", f"{P1}_clock_frac0.25"]
    assert all(c[c.index("--no-verify") + 1:][:7] == PARALLEL_FLAGS + ["--threads"] for c in commands)
    assert all(_flag(c, "--threads") == "1" and _flag_values(c, "--pool-size") == ["130"] for c in commands)
    assert _flag(commands[0], "--db-file").endswith("tpch_sf0.01_indexed.db")
    assert ["--reuse-db" in c for c in commands] == [False, True]
    rows = {r["config"]: r for r in _read_dicts(out / "hit_rates.csv")}
    assert rows[f"{P1}_clock_frac0.25"]["pool_size"] == "130"
    assert rows[f"{P1}_clock_frac0.25"]["pool_fraction"] == "0.2500"
    assert rows[f"{P1}_clock_frac0.25"]["improvement_over_lru"] == "0.0000"
    assert rows[f"{P1}_frac0.25"]["improvement_over_lru"] == ""


def test_fraction_workload_runs_use_one_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _main_at(monkeypatch, tmp_path / "out", "0.01", "none", "--pool-fractions", "0.25",
                        "--workloads", "stream,lookup,mixed")
    assert [_label_of(c) for c in commands] == [
        f"{P1}_stream_s1_frac0.25", f"{P1}_lookup_s1_frac0.25", f"{P1}_mixed_s1_frac0.25"]
    assert all(_flag(c, "--threads") == "1" and _flag(c, "--create-indexes") == "true" for c in commands)
    assert ["--reuse-db" in c for c in commands] == [False, True, True]


def test_the_pool_sweep_runs_one_thread_on_the_shared_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    commands = _main_at(monkeypatch, out, "0.01", "none", "--pool-sweep")
    labels = [f"{P1}_pool{ps}" for ps in mod.POOL_SWEEP_SIZES]
    assert [_label_of(c) for c in commands] == labels
    for cmd, ps in zip(commands, mod.POOL_SWEEP_SIZES):
        assert _flag(cmd, "--sf") == mod.POOL_SWEEP_SF == "0.1"
        assert _flag_values(cmd, "--pool-size") == [str(ps)]
        assert cmd[cmd.index("--no-verify") + 1:][:8] == PARALLEL_FLAGS + ["--threads", "1"]
    assert len({_flag(c, "--db-file") for c in commands}) == 1
    assert _flag(commands[0], "--db-file").endswith("tpch_sf0.1_indexed.db")
    assert ["--reuse-db" in c for c in commands] == [False, True, True, True, True]
    pools = {r["config"]: r["pool_size"] for r in _read_dicts(out / "hit_rates.csv")}
    assert pools == {label: str(ps) for label, ps in zip(labels, mod.POOL_SWEEP_SIZES)}


def test_the_pool_sweep_shares_the_file_with_runs_at_its_scale_factor(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _main_at(monkeypatch, tmp_path / "out", "0.1", "columnar+parallel", "--pool-sweep")
    assert [_label_of(c) for c in commands][:2] == ["columnar+parallel", f"{P1}_pool128"]
    assert len({_flag(c, "--db-file") for c in commands}) == 1
    assert ["--reuse-db" in c for c in commands] == [False] + [True] * len(mod.POOL_SWEEP_SIZES)


def test_improvement_over_lru_is_against_the_same_configs_lru_row(tmp_path: Path) -> None:
    def stats(cfg: str, misses: int) -> "mod.QueryStats":
        return mod.QueryStats(sf="0.01", config=cfg, query="Q1", median_latency_ms=1.0, rows=1,
                              median_hits=100, median_misses=misses, median_visits=100)

    misses = {P1: 40, f"{P1}_clock": 30, f"{P1}_frac0.25": 50, f"{P1}_arc_frac0.25": 45,
              "columnar+parallel": 10, "columnar+parallel_lirs": 20, "columnar+parallel_spill_lirs": 5,
              f"{P1}_pool128": 60}
    records = {("0.01", cfg, "Q1"): stats(cfg, m) for cfg, m in misses.items()}
    out = tmp_path / "hit_rates.csv"
    mod.write_hit_rates_csv(out, records, {("0.01", cfg): 128 for cfg in misses})
    got = {r["config"]: r["improvement_over_lru"] for r in _read_dicts(out)}
    assert got == {
        P1: "", f"{P1}_clock": "0.1000",                       # against columnar+parallel_1thread
        f"{P1}_frac0.25": "", f"{P1}_arc_frac0.25": "0.0500",  # against its fraction's LRU row
        "columnar+parallel": "", "columnar+parallel_lirs": "-0.1000",
        "columnar+parallel_spill_lirs": "",                    # no LRU row for that config
        f"{P1}_pool128": "",
    }


# A load_times.csv whose TOTAL row has this many pages.
def _load_times(path: Path, pages: int) -> Path:
    path.write_text("table,storage,threads,rows,ms,pages\n"
                    f"region,columnar,4,5,1.000,1\nTOTAL,columnar,4,5,1.000,{pages}\n")
    return path


def test_table_pages_check_on_a_fresh_load(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    mod.warn_on_table_pages_mismatch(_load_times(tmp_path / "a.csv", 521), "0.01")
    assert capsys.readouterr().err == ""
    mod.warn_on_table_pages_mismatch(_load_times(tmp_path / "b.csv", 522), "0.01")
    err = capsys.readouterr().err
    assert "522 table pages" in err and "COLUMNAR_TABLE_PAGES[0.01]=521" in err
    # A reused file writes no load_times.csv, and SF=100 has no entry
    mod.warn_on_table_pages_mismatch(tmp_path / "missing.csv", "0.01")
    mod.warn_on_table_pages_mismatch(_load_times(tmp_path / "c.csv", 7), "100")
    assert capsys.readouterr().err == ""
    assert not hasattr(mod, "warn_on_db_pages_mismatch") and not hasattr(mod, "HEADER_PAGES")


def test_runs_check_their_table_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture) -> None:
    # A loading run reports 9 table pages; a reusing run writes no load_times.csv
    def fake(cmd, **kwargs):
        done = _fake_loader([])(cmd, **kwargs)
        if "--reuse-db" not in cmd:
            _load_times(Path(_flag(list(cmd), "--results-dir")) / "load_times.csv", 9)
        return done

    monkeypatch.setattr(mod.subprocess, "run", fake)
    monkeypatch.setattr(mod, "workload_query_rows", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--sf", "0.01", "--configs", "columnar+parallel," + P1,
                                      "--workloads", "single,stream", "--runs", "1", "--skip-correctness",
                                      "--output-dir", str(tmp_path / "out")])
    assert mod.main() == 0
    # Only the run that loaded the file is checked
    err = capsys.readouterr().err
    assert err.count("9 table pages") == 1
    assert "load_times.csv has 9 table pages but COLUMNAR_TABLE_PAGES[0.01]=521" in err
