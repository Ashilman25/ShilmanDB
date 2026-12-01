"""Tests for run_benchmarks.py's shared columnar file and its load_times copies."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Callable, List

import pytest

SPEC_PATH = Path(__file__).resolve().parents[1] / "run_benchmarks.py"
spec = importlib.util.spec_from_file_location("run_benchmarks_columnar_under_test", SPEC_PATH)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["run_benchmarks_columnar_under_test"] = mod
spec.loader.exec_module(mod)

P, P1 = "columnar+parallel", "columnar+parallel_1thread"
LOAD_TIMES = "table,storage,threads,rows,ms,pages\nregion,columnar,4,5,1.000,1\nTOTAL,columnar,4,5,1.000,1\n"


# The value after a flag in a command.
def _flag(cmd: List[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


# Which config a load_tpch command runs, read from its flags.
def _config_of(cmd: List[str]) -> str:
    return f"columnar+parallel_{_flag(cmd, '--threads')}thread" if "--threads" in cmd else P


# Stands in for load_tpch: writes a run's files, and load_times.csv unless it reused.
def _fake_load_tpch(commands: List[List[str]], fails: Callable[[int, List[str]], bool] = lambda i, c: False):
    def run(cmd, **kwargs):
        cmd = list(cmd)
        index = len(commands)
        commands.append(cmd)
        if fails(index, cmd):
            return mod.subprocess.CompletedProcess(cmd, 1, "", "load failed\n")
        results = Path(_flag(cmd, "--results-dir"))
        results.mkdir(parents=True, exist_ok=True)
        (results / "latencies.csv").write_text(
            "query,run,rows,latency_ms,hits,misses,visits,reads,read_ms\n"
            + "".join(f"{q},0,1,1.0,10,1,2,1,0.1\n" for q in mod.QUERIES))
        (results / "run_info.csv").write_text("key,value\nsf,0.01\ndb_pages,7\neviction,lru\n")
        if "--workload" in cmd:
            (results / "stream.csv").write_text("pass\n")
            (results / "stream_queries.csv").write_text("seq\n")
            (results / "stream_results.csv").write_text("seq\n")
            (results / "stream_totals.csv").write_text(
                "pass,warmup,items,latency_ms,hits,misses,visits,reads,read_ms,query_misses,lookup_misses\n"
                "0,0,4,1.0,10,1,2,1,0.1,1,0\n")
        if "--reuse-db" not in cmd:
            (results / "load_times.csv").write_text(LOAD_TIMES)
        return mod.subprocess.CompletedProcess(cmd, 0, "", "")
    return run


# Runs the runner's main with the fake load_tpch and returns every command it ran.
def _run_main(monkeypatch: pytest.MonkeyPatch, out: Path, configs: str, *extra: str,
              fails: Callable[[int, List[str]], bool] = lambda i, c: False) -> List[List[str]]:
    commands: List[List[str]] = []
    monkeypatch.setattr(mod.subprocess, "run", _fake_load_tpch(commands, fails))
    monkeypatch.setattr(mod, "workload_query_rows", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--sf", "0.01", "--configs", configs,
                                      "--skip-correctness", "--output-dir", str(out), *extra])
    assert mod.main() == 0
    return commands


def test_unknown_config_error_lists_the_parallel_names() -> None:
    with pytest.raises(SystemExit) as err:
        mod.resolve_configs(f"{P},nonsense")
    assert "unknown config: 'nonsense'" in str(err.value)
    assert "columnar+parallel_spill" in str(err.value)


def test_one_thread_command_is_exact(tmp_path: Path) -> None:
    cmd = mod.build_command(
        binary=Path("/bin/fake"), sf="0.01", config_name=P1,
        data_dir=tmp_path, results_dir=tmp_path / "r", db_file=tmp_path / "db",
        pool_size=128, warmup_runs=1, timed_runs=5,
    )
    assert cmd == ["/bin/fake", "--sf", "0.01", "--db-file", str(tmp_path / "db"),
                   "--data-dir", str(tmp_path / "sf0.01"), "--pool-size", "128", "--warmup", "1",
                   "--runs", "5", "--results-dir", str(tmp_path / "r"), "--no-verify",
                   "--create-indexes", "true", "--execution-mode", "parallel", "--storage", "columnar",
                   "--threads", "1"]


def test_reuse_flag_goes_after_config_flags(tmp_path: Path) -> None:
    cmd = mod.build_command(
        binary=Path("/bin/fake"), sf="0.01", config_name=P,
        data_dir=tmp_path, results_dir=tmp_path, db_file=tmp_path / "db",
        pool_size=128, warmup_runs=1, timed_runs=5, reuse_db=True, extra_flags=["--direct-io"],
    )
    assert cmd[-4:] == ["--storage", "columnar", "--reuse-db", "--direct-io"]


def test_failed_load_is_not_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", f"{P},{P1}", fails=lambda i, c: i == 0)
    assert len(commands) == 2
    assert "--reuse-db" not in commands[1]
    assert _flag(commands[1], "--db-file") == _flag(commands[0], "--db-file")


def test_reuse_across_workloads_and_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", P,
                         "--workloads", "single,stream", "--eviction-policies", "lru,clock")
    assert len(commands) == 4
    assert ["--reuse-db" in c for c in commands] == [False, True, True, True]
    assert len({_flag(c, "--db-file") for c in commands}) == 1


def test_each_scale_factor_has_its_own_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", P, "--sf", "0.1")
    assert [_flag(c, "--sf") for c in commands] == ["0.01", "0.1"]
    assert ["--reuse-db" in c for c in commands] == [False, False]
    assert _flag(commands[0], "--db-file") != _flag(commands[1], "--db-file")


def test_shared_files_are_removed_at_the_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands = _run_main(monkeypatch, tmp_path / "out", f"{P},{P1}")
    assert [_config_of(c) for c in commands] == [P, P1]
    for cmd in commands:
        assert not Path(_flag(cmd, "--db-file")).parent.exists()


def test_shared_files_are_removed_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands: List[List[str]] = []
    fake = _fake_load_tpch(commands)

    def run_then_crash(cmd, **kwargs):
        fake(cmd, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(mod.subprocess, "run", run_then_crash)
    monkeypatch.setattr(sys, "argv", ["run_benchmarks.py", "--sf", "0.01", "--configs", P,
                                      "--skip-correctness", "--output-dir", str(tmp_path / "out")])
    with pytest.raises(KeyboardInterrupt):
        mod.main()
    assert not Path(_flag(commands[0], "--db-file")).parent.exists()


def test_load_times_copied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    _run_main(monkeypatch, out, f"{P},{P1}", "--miss-penalty-us", "0,100")
    # Only the first run loaded the file; the reused runs wrote no load_times.csv
    assert sorted(p.name for p in out.glob("load_times_*.csv")) == ["load_times_columnar+parallel_sf0.01.csv"]
    assert (out / "load_times_columnar+parallel_sf0.01.csv").read_text() == LOAD_TIMES


def test_load_times_copied_for_workloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "out"
    _run_main(monkeypatch, out, P, "--workloads", "stream")
    assert sorted(p.name for p in out.glob("load_times_*.csv")) == ["load_times_columnar+parallel_stream_s1_sf0.01.csv"]
