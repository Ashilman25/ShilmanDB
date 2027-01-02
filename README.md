# ShilmanDB

[![CI](https://github.com/Ashilman25/ShilmanDB/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashilman25/ShilmanDB/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

A from-scratch C++17 analytics database engine, in progress, measured against SQLite, DuckDB and Postgres on TPC-H.

Numbers on this page are marked by how we know them: *measured* (we ran it), *from docs* (copied from a spec, such as TPC-H's) or *inferred* (worked out from other numbers).

## Status

**Today** ShilmanDB is one engine: every table is stored column by column in one database file (14a), and every query runs in a parallel executor that spreads it over every core (14b) and keeps it inside a memory limit (14c). Since 14d these are the only paths: the original row store and its two older executors (one row at a time, and a vectorized one) are removed, and the answers to its TPC-H queries are byte-identical to before, from SF=0.01 to SF=100 (*measured*). It runs 18 of the 22 TPC-H queries (*measured*). Its benchmark uses 8 of them, and it has been measured on one Mac at SF=1 against SQLite, DuckDB and Postgres, and at SF=10 and SF=100 against DuckDB and Postgres. Every layer is written here, from page I/O up: a buffer pool, B+tree indexes, a hand-written SQL parser, a cost-based planner and the executor. The executor keeps each column as a typed vector from the scan to the result. Its joins, aggregates, sorts and window functions share a memory limit per query; past it they spill: they write part of their work to temporary files on disk and read it back later, so the query is slower but gives the same answer. It answers its 8 TPC-H queries at SF=100, whose 80.9 GB database file is bigger than this Mac's 64 GiB of memory. Since 8b it handles NULLs by the SQL standard and runs `LEFT JOIN`, and its TPC-H answers and speed didn't change (*measured*).

**What it is becoming (in progress; only a first slice of the app is built so far):**

- A columnar, parallel engine (built: 14a to 14d).
- One engine with two ways in: an app with a SQL runner and an AI analyst whose answers the database checks, and the Postgres protocol, so Postgres tools can connect to it.
- Running on your own data, from CSV files and from your own Postgres.

**The production bar** it is aimed at: no size limit (data bigger than memory still works), faster than Postgres on the same machine at SF=10 and SF=100, all 22 TPC-H queries, crash safety, and many users at once. A **scale ladder** measures it: SF=10, then SF=100 (114.6 GB of text, *measured*, more than this Mac's 64 GiB of memory, *measured*), then SF=1000 on a Linux server.

The bar and the ladder are goals, not stops. A step that misses them still finishes, and the gap is reported as it is. As I put it when I set them: *"if it doesnt hit the production bar that wont be a stop just get the best we can but yes the production bars are the goals"*.

The speed goal past Postgres is DuckDB's class. DuckDB is a team's years of work, so that is the hardest bar this project has set. Step 7's engine was far from it. Today's engine takes 1.707-2.780× DuckDB's time on these 8 TPC-H queries at SF=10, on this Mac (2026-12-04). At SF=100 it takes 0.857-2.296× DuckDB's times from an earlier run (*inferred*, across days), and is faster than DuckDB on one of them, Q19 (next section).

## Where it stands

The 8 queries are ShilmanDB's versions of TPC-H Q1, Q3, Q5, Q6, Q10, Q12, Q14 and Q19, close to the official texts but not word for word. Every run here is on one Apple M5 Max: 1 warmup and 5 timed runs, median, query time only (not the load). A ratio is ShilmanDB's time ÷ the other engine's, so above 1 means ShilmanDB is slower. Times and ratios in this section are *measured* unless marked *inferred*.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/headline-8b-dark.png">
  <img src="docs/images/headline-8b-light.png" alt="Today's engine (8b): median time for each of the 8 TPC-H queries on a log scale, one dot each for ShilmanDB, DuckDB and Postgres, at SF=10 (all three run 2026-12-04) and SF=100 (ShilmanDB 2026-12-01, DuckDB and Postgres 2026-11-28). DuckDB is fastest on every query but one, ShilmanDB close behind (2.185 times DuckDB's time at SF=10 and 1.658 times at SF=100, geometric means), and Postgres far slower than both; at SF=100 ShilmanDB is faster than DuckDB on Q19.">
</picture>

**Today** (after 8b, NULLs and `LEFT JOIN`; SF=10 run on 2026-12-04 on 8b's final code): P is `columnar+parallel`, every query on 18 threads, with 8 indexes; P1 is the same on one thread. `postgres` has the same 8 indexes, memory settings for a 64 GB machine and parallel workers on; `duckdb` runs its defaults, all cores, no indexes. At SF=10 DuckDB and Postgres ran the same day, and ShilmanDB had step 7's buffer pool (8,192 pages). SF=100 is 14d's run (2026-12-01; 8b changed no TPC-H answer, and its per-query timings stayed within 1.05 of before), with a 16 GiB buffer pool and a 4 GiB memory limit; only ShilmanDB ran, so its first three ratios use DuckDB's and Postgres's times from 14c's run on 2026-11-28, on the same data and machine: they compare two days, so they are *inferred*. Each speedup is one engine's own (DuckDB's at SF=100 from 2026-11-28).

| Ratio | SF=10, range | SF=10, geometric mean | SF=100, range | SF=100, geometric mean |
|---|---:|---:|---:|---:|
| P ÷ `postgres` | 0.020-0.111 | 0.039 | 0.0038-0.0195 | 0.0100 |
| P ÷ `duckdb` | 1.707-2.780 | 2.185 | 0.857-2.296 | 1.658 |
| speed per core: P1 ÷ `duckdb_1thread` | 0.955-2.973 | 1.876 | 0.662-2.540 | 1.567 |
| ShilmanDB's speedup, 1 to 18 threads (P1 ÷ P) | 3.642-12.366 | 7.278 | 4.108-13.120 | 8.256 |
| DuckDB's speedup, 1 to 18 threads | 6.868-11.050 | 8.478 | 7.897-9.972 | 8.737 |

- **Postgres:** faster on all 8 queries at both sizes: 9.0-50.6× faster at SF=10, and 51-264× at SF=100 (*inferred*).
- **DuckDB:** inside the 10× goal on every query at both sizes, and faster than DuckDB on Q19 at SF=100 (186.1 against 217.2 ms, *inferred*). Most of the gap left is speed per core. At SF=10 ShilmanDB also gains less from its cores than DuckDB on 5 of 8 queries, most of all on Q6, Q14 and Q19, the queries that wait most for the buffer pool's one lock (*inferred*).
- **Answers:** at SF=10 every config's answers match same-day DuckDB and Postgres (56 of 56 against each), with no DRIFT, and P's answer files are byte-identical to those of the run after 8b's first part (2026-12-03). At SF=100 every answer matches DuckDB's and Postgres's from 2026-11-28. From SF=0.01 to SF=100 the answer files are byte-identical to the engine's before 14d's switch.
- **What 8b cost:** nothing in speed on these queries, none of which has a NULL or a `LEFT JOIN`. Timed in pairs against the code before each of 8b's two parts, every query stayed within 1.05 (geometric means 0.993 and 0.997 at SF=10).
- **SF=100 memory:** under 21 GiB, the 16 GiB buffer pool included, on an 80.9 GB database file; nothing spilled under the 4 GiB limit.

The 8b run's full table and its commands: [docs/benchmarks.md](docs/benchmarks.md#8b-nulls-and-left-join); every 14d table, the spill runs and the SF=100 commands: [docs/benchmarks.md](docs/benchmarks.md#14d-one-engine).

**Step 7's baseline** (2026-11-14, configs removed in 14d). The table below is history: it measured the row store under the row-at-a-time executor (`baseline`, `+index`) and the vectorized executor (`+vectorized`), all three removed in 14d. It stays as the starting point later steps are compared with; its chart is in [docs/benchmarks.md](docs/benchmarks.md#results-at-sf1).

Step 7's headline compared ShilmanDB's headline config then, `+vectorized` (8 indexes; fastest on 6 of 8 queries at SF=1 and 7 of 8 at SF=10), with `postgres` and `duckdb`:

| `+vectorized` ÷ | SF=1, range | SF=1, geometric mean | SF=10, range | SF=10, geometric mean |
|---|---:|---:|---:|---:|
| `postgres` | 2.29-14.5 | 4.15 | 2.20-23.6 † | 3.75 † |
| `duckdb` | 24.1-385 | 99.1 | 66.4-1,836 † | 233 † |
| `sqlite_disk` | 0.30-0.98 | 0.50 | did not run | |
| `sqlite_memory` | 0.34-1.37 | 0.73 | did not run | |

† Includes Q1 at SF=10, a DRIFT result (below).

In plain words, for step 7's baseline (the row-at-a-time and vectorized executors, measured 2026-11-14):

- **SQLite:** at SF=1 `+vectorized` was faster than SQLite on disk on all 8 queries, and faster than SQLite in memory on 5 of 8.
- **Postgres:** `+vectorized` was slower on every query, at both sizes. Single process against single process (`postgres_1worker`), it was faster only on Q1 at both sizes and on Q12 at SF=10. The parallel executor (14b, below) is faster than `postgres` on every query.
- **DuckDB:** `+vectorized` was about 99× slower at SF=1 and 233× at SF=10 (geometric means). Even DuckDB on one thread was 7.59-104× faster at SF=1.
- **Q19** was `+vectorized`'s worst query against both: it joined `lineitem` and `part`, then tested a three-branch `OR` on every joined row.
- **SF=10:** all three ShilmanDB configs ran, and every answer was checked against DuckDB and Postgres. † Q1 was a *DRIFT* result: its sums were off by up to 0.25 (2.24e-13 relative) because those executors added decimals as doubles. Every other answer matched.

**14b** (the parallel executor on columnar tables, `columnar+parallel`, 18 threads, with the same 8 indexes as `+vectorized`; `duckdb` still has none; run on 2026-11-21 with SQLite, DuckDB and Postgres run again the same day; *measured*):

| `columnar+parallel` ÷ | SF=1, range | SF=1, geometric mean | SF=10, range | SF=10, geometric mean |
|---|---:|---:|---:|---:|
| `postgres` | 0.053-0.294 | 0.091 | 0.029-0.228 | 0.056 |
| `duckdb` | 1.39-3.52 | 2.02 | 2.74-4.85 | 3.53 |
| `sqlite_disk` | 0.0011-0.029 | 0.011 | did not run | |

- **Postgres:** the parallel executor was faster on all 8 queries at both sizes; at SF=10 4.4-34× faster. Q14 was the closest.
- **DuckDB:** at SF=10 it took 2.74-4.85× DuckDB's time, inside the 10× goal set for this step on every query. Each ratio splits into speed per core (one thread against `duckdb_1thread`) and how much each engine gains from its cores. On Q1, Q3 and Q5 ShilmanDB gained more from its cores than DuckDB (7.94-11.65× from 1 to 18 threads, against 6.89-10.67×), so the gap there was speed per core (3.39-3.71× `duckdb_1thread`). On Q6, Q12, Q14 and Q19 scaling was a large part of it: ShilmanDB gained 1.88-5.14×, DuckDB 7.87-9.95×.
- **Answers:** every answer matched SQLite at SF=1 and DuckDB and Postgres at SF=10, with no DRIFT: the parallel executor adds decimals exactly, so Q1's DRIFT was gone. The answers were the same at every thread count.

Every 14b table, the thread sweep and the commands: [docs/benchmarks.md](docs/benchmarks.md#14b-the-parallel-executor).

**14c** (the same executor with 14c's memory limit and speed work, `columnar+parallel`, 18 threads, at `263ce32`; SF=10 run again on 2026-11-27 with step 7's buffer pool, as in 14b, and SF=100 on 2026-11-28 with a 16 GiB buffer pool and a 4 GiB memory limit; DuckDB and Postgres in the same runs; *measured*):

| `columnar+parallel` ÷ | SF=10, range | SF=10, geometric mean | SF=100, range | SF=100, geometric mean |
|---|---:|---:|---:|---:|
| `postgres` | 0.021-0.115 | 0.040 | 0.0038-0.0216 | 0.010 |
| `duckdb` | 1.99-2.63 | 2.36 | 0.86-2.34 | 1.69 |

- **SF=100:** the database file with its indexes is 80.9 GB, bigger than this Mac's 64 GiB of memory. The parallel executor was faster than `postgres` on all 8 queries (46-262× faster) and within DuckDB's 10× goal on all 8, and Q19 was faster than DuckDB (187.8 against 217.2 ms). From 1 to 18 threads both engines got about the same speedup (8.72× and 8.74×, geometric means), so the gap left was speed per core (1.68× `duckdb_1thread`). It used under 21 GiB of memory, the 16 GiB buffer pool included, and nothing spilled under the 4 GiB limit.
- **SF=10, run again:** 1.99-2.63× DuckDB's time, against 14b's 2.74-4.85×. 14c's speed work took the parallel executor to 0.487-0.847 of 14b's times (*inferred*: different days), mostly by scaling better across threads.
- **Spilling:** with the limit cut to 256 MiB at SF=100, five queries spilled 1.2-36.3 GB each to disk and took 1.94-41.8× as long in one timed run each (Q5 69.0 s against 1.65 s); every answer was byte-identical to the unspilled run's.
- **Answers:** every answer matched DuckDB and Postgres at both sizes, with no DRIFT, and was the same at every thread count.

Every 14c table, the cold-read and spill runs, the load times and the commands: [docs/benchmarks.md](docs/benchmarks.md#14c-out-of-core).

**Why the gap to DuckDB** (*inferred* from how the engines are built, not profiled): DuckDB stores columns, compressed, and reads only the columns a query uses; its loops use the CPU's vector instructions; and it uses every core. Step 7's ShilmanDB read whole rows, on one thread, through a buffer pool. The steps that closed most of it:

- **14a (done, 2026-11-17):** a columnar file format, with exact decimal storage. It loads TPC-H SF=10 in 4.2 s and every answer still matched (*measured*), but queries weren't faster under the original executors, which rebuild rows from the columns (*inferred*); the speed came from 14b.
- **14b (built and measured, 2026-11-21):** a parallel vectorized executor for columnar tables, target SF=10. At SF=10 it beat Postgres on all 8 queries and took 2.74-4.85× DuckDB's time (*measured*, above).
- **14c (built and measured, 2026-11-22 to 2026-11-29):** out-of-core execution, target SF=100: a memory limit per query, with joins, aggregates and sorts that spill to disk past it. At SF=100 it beat Postgres on all 8 queries and took 0.86-2.34× DuckDB's time, in under 21 GiB of memory (*measured*, above).
- **14d (built and measured, 2026-11-30 to 2026-12-01):** the switch-over. The columnar core became the only engine, the row store and the two older executors were removed, and every answer stayed byte-identical. At SF=10 it beat Postgres on all 8 queries and took 1.889-2.801× DuckDB's time (*measured*).
- **8b (built and measured, 2026-12-02 to 2026-12-04):** NULLs by the SQL standard and `LEFT JOIN`, with TPC-H's answers and speed unchanged. At SF=10 it beats Postgres on all 8 queries and takes 1.707-2.780× DuckDB's time (*measured*, above).

What is left is mostly speed per core (P1 takes 1.876× `duckdb_1thread`'s time at SF=10, geometric mean, *measured*) and, past 6-8 threads, the buffer pool's one lock: at SF=10 with step 7's small pool, waiting for it takes 7.4-45.7% of the worker threads' time at 18 threads (*measured* waits; the cause *inferred*).

**Main limits today:**

- `LEFT`, `RIGHT` and `FULL JOIN`, `CROSS JOIN`, `USING` and `NATURAL JOIN` work, and outer joins are reordered where the standard rules allow, but a `FULL` join (or a `RIGHT` join of more than one table) needs an equality between its two sides, and joins in brackets and `LATERAL` are refused. Column names resolve to their table as in Postgres (`t.c` reads table `t`; an ambiguous or unknown name is refused), and errors carry Postgres's error codes (SQLSTATE). NULLs follow the SQL standard (aggregates over no rows give NULL, `COUNT` gives 0).
- No functions (`extract`, `substring`, casts) and no `WITH RECURSIVE`. Subqueries inside expressions (`EXISTS`, `IN (SELECT ...)`, `NOT IN`, `ANY` / `ALL`, a subquery as a value, correlated or not) run as joins, never once per row, but a correlated subquery with `LIMIT` or `DISTINCT ON` inside is refused. Window functions (`rank() OVER (PARTITION BY ... ORDER BY ...)`, running totals, `lag` and the rest) work over the default frame, on every core and past the memory limit; a frame written out (`ROWS`, `RANGE`, `GROUPS`) is refused so far. Subqueries in `FROM`, `WITH` (a query used twice is computed once), `UNION`, `INTERSECT` and `EXCEPT` (with `ALL`), `VALUES` lists, `DISTINCT`, `DISTINCT ON`, `OFFSET`, `HAVING` over aggregates, `COUNT(DISTINCT x)` (one distinct argument per query level), sorting and grouping by position, alias or expression, and `SELECT` without `FROM` work as in Postgres. 18 of the 22 TPC-H queries run in their own text (*measured*, with date literals written `DATE '...'`; the other four need `extract` or `substring`).
- A query's result is collected in memory, outside the memory limit.
- A tight memory limit is correct but slow where queries spill: at SF=100 with 256 MiB, Q5 took 31.0 s against 1.68 s, writing 28.2-35.5 GB to disk per run (*measured*).
- Indexes are built one insert at a time: 33.6 min at SF=100, against 47.9 s for the load (*measured*).

Every table at SF=1, SF=10 and SF=100, every config of all four engines, the indexes and settings each engine got, the answer check and how to rerun it all: [docs/benchmarks.md](docs/benchmarks.md).

## Roadmap

Three tracks, in plain words. Step labels (such as 14a) are the names the code history uses.

- **Docs** (done, release `v0.1.0`): this README, the baseline above, CI and the GitHub page.
- **App:** a first slice of the app is built: a SQL runner and the AI analyst on the built-in data (6e-1, [below](#the-app)). Later the app on your own CSV and Postgres data (6e-2), a second measured check of the analyst (6d-2), and packaging as GitHub Releases and a Homebrew tap (6e-3).
- **Engine:** first the columnar core, now built: the file format (14a), the parallel vectorized executor (14b), out-of-core execution (14c), and the switch-over that made it the only engine once TPC-H answers matched on it (14d). NULLs and `LEFT JOIN` are built too (8b). Next Postgres's SQL and all 22 TPC-H queries (step 12), a speed pass on all 22 against DuckDB (14e), writes and keys (8c), importing from Postgres and CSV (10a), the Postgres wire server (9a-9d), crash safety and many users (8d, 13a-13b), and Linux, Docker and SF=1000 (10d).

Every engine step keeps TPC-H answers matching the reference and measures its speed changes. From 14b on, each one also reports its ratios to DuckDB and Postgres.

## Research results

ShilmanDB has two learned components, a join order model and an eviction policy for the buffer pool. Measured against strong classical answers, both lost or tied. Numbers in this section are *measured* unless marked otherwise; details, dates and charts are in [docs/research.md](docs/research.md).

- **The learned join optimizer ties the classical one at best.** On Q5 it once picked an order 1.8× faster than the classical planner's, but that was luck: it found that order only when the query already started with `customer` and `orders`, the way TPC-H writes it. After the classical cost formula learned to see filters, the classical planner picks that order itself. Over every connected join order of the six join queries at SF=1.0, both planners land at 1.00-1.02× of the fastest.
- **Learned eviction V2 saves no misses on TPC-H** and makes queries 3.5-6.9× slower at SF=0.01. Each eviction decision takes 16.6-17.4 µs at a 128-frame pool (about as long as 30 page reads from the file cache, *inferred*), and about 17-183 µs across pools of 128 to 2,048 frames (*from docs*).
- **The best classical eviction policy** misses 1.07-1.50× what Belady (the best possible, which needs to know the future) would, on the four pool-size and workload cells that matter at SF=1.0. That is the room a learned policy would have to win in.
- **Both learned components stay in the code, off by default.** They build only with LibTorch (`-DSHILMANDB_ENABLE_ML=ON`) and run only when asked for. The results above were measured on the row store, before 14d. On today's columnar engine the learned join takes 1.028× the classical planner's time at SF=1 (a tie) and V2 eviction 15.3× LRU's time at SF=0.1 (geometric means), with the same answers (*measured* 2026-11-30).

**The AI-analyst check: GO.** A local model (`gemma4-26b`, run on the Mac through MLX) turns plain-English questions into SQL, and ShilmanDB runs it. The check then tested each answer, by asking the question a second way and with evidence only the database has (such as the rows each step of the plan kept), and warned or refused when something looked wrong. The app now shows these checks beside each answer ([below](#the-app)). On 300 test questions, written by separate AI writers that never saw the checks, with the bars fixed before any model answered a test question:

- 20 of 35 silent wrong answers were warned (0.571; the bar was at least 0.50).
- 0 of 227 right answers were refused, and 18 of 227 were warned (0.079).

Said honestly, the GO is mostly "ask twice": the check that asks the question a second way and compares the answers makes 15 of the 20 catches. Without it, the other checks catch 9 of 35, which would fail the catch bar. The engine's own checks (engine traps, empty input, fan-out, grain) catch 5 of 35 on their own, but only 2 that the second phrasing and the terms check both missed. The margin is thin: at 17 of 35 the bar fails.

## The app

A first slice of the app runs on the Mac today: a SQL runner and the AI analyst on the built-in data (TPC-H at SF=0.1 and a set of product reviews). One local Python process holds the engine and the model and serves a page on `127.0.0.1` only, so nothing goes to the internet. The screen is laid out like a database tool: the tables and their columns on the left, a tab per table with its rows, and a Query tab where you ask in plain English or type SQL. Typed SQL is checked for the engine's known traps before it runs. A question goes through the same model and checks as the test above, and the verdict lands beside the answer.

The test's rates belong to the setup that was tested: that model, those files and the engine as it was then. The app shows them only while all of that still matches. A question re-asked with a different reading of a term says it isn't part of the test, and SQL you type or edit shows no rates at all. The columnar core has changed the engine since that test, so the rates are hidden until the test is rerun on it.

A prompt cache keeps the model's state after the long start every prompt shares. A replay of the 300 test questions with the cache gave the same output on all 300, so the cache could be turned on: the median wait for the first answer went from 2.51 to 1.50-1.62 s, and for the verdict from 5.29 to 3.32-3.52 s, over two replays (*measured*). The cache is on only while that replay's proof matches the cache code, the analyst check's tested files, the model settings, the model's libraries and the engine; after a change to any of them it stays off until the replay runs again. The engine has changed since the replay, so the cache is off for now.

```bash
cmake --build build --target analyst_bridge   # the engine bridge, from the Release build below
.venv-ai/bin/python -m app                      # prints a link and opens the browser
```

It needs the analyst check's dataset files, a `.venv-ai` with MLX and the model in the Hugging Face cache, and about 16 GB of free memory (*inferred* from the model's peak). `--no-model` runs the SQL runner alone. The flags, the files and how to rebuild the page are in [app/README.md](app/README.md).

## How it's built

SQL string → lexer → parser (AST) → planner (physical plan) → parallel executor (pipelines that worker threads run) → buffer pool → disk manager → file on disk.

| Layer | Directory | What it does |
|---|---|---|
| Storage | `src/storage/` | 8 KB page I/O; the columnar file format (`columnar/`), where every table lives since 14d (the row store's heap files were removed) |
| Buffer | `src/buffer/` | buffer pool with pin counts; LRU (default), CLOCK, LRU-2, ARC, LIRS and the learned policies |
| Index | `src/index/` | B+tree with point lookups and range scans |
| Catalog | `src/catalog/` | schemas, indexes and per-column statistics |
| Parser | `src/parser/` | hand-written lexer and recursive-descent parser |
| Planner | `src/planner/` | join order search, filtered row estimates, scan costs |
| Executor | `src/executor/` | the parallel vectorized executor (`parallel/`), the only executor since 14d, which spills to disk past its memory limit; beside it, one header of shared operator stats |
| Engine | `src/engine/` | the `Database` class: `ExecuteSQL()`, `LoadTable()` |

More in [docs/architecture.md](docs/architecture.md).

## Build, test, run one query

You need macOS on Apple Silicon (the main target), CMake 3.24 or newer, Ninja, a C++17 compiler, git, and Python 3.12 or newer for the Python tests (the pinned `scipy` needs it; I use 3.14). The first configure downloads googletest, and the data step clones TPC-H's `dbgen`, so both need the network.

**Debug build and the C++ tests.** Generate the small TPC-H data before running `ctest`: the tests that check TPC-H answers skip without it.

```bash
# Debug: asserts on, no ML, no bench tools
cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug -DSHILMANDB_BUILD_BENCH=OFF
cmake --build build-debug

# TPC-H data at SF=0.01, into bench/tpch_data/sf0.01/ (builds dbgen in /tmp/tpch-dbgen the first time)
bash bench/tpch/generate_tpch_data.sh 0.01

# Run ctest from inside the build folder
cd build-debug && ctest -j 12 --output-on-failure && cd ..
```

On a fresh copy of the repo at 14b, 1438 of the 1439 Debug tests passed and 1 skipped (*measured* 2026-11-20): `EvictionSimTest.V2ExportedWeightsMatchTorch`, which needs the exported V2 weights file, not checked in. 14c added tests (1612 in my working copy with the SF=0.01 and SF=0.1 data generated, *measured* 2026-11-27; 8 tests are listed only when the SF=0.1 data is there), and 14d removed the tests of the code it deleted (1432 in my working copy, *measured* 2026-12-01); not recounted on a fresh copy since. The `SqliteComparisonTest` tests check each of the 8 queries' answers at SF=0.01 against fixed expected results.

**Release build with the bench tools.** Use this one for any timing.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHILMANDB_BUILD_BENCH=ON
cmake --build build

# -E once skipped 4 tests of assert() (Release compiles it out); 14d removed them, so it matches nothing now and CI still passes it
cd build && ctest -j 12 --output-on-failure -E NextBeforeInitAsserts && cd ..
```

On a fresh copy at release `v0.1.0`, 925 of the 926 passed and the same `V2ExportedWeightsMatchTorch` test skipped (*measured* then; not recounted on a fresh copy since 14a, 14b and 14c added tests and 14d removed some).

**Run the TPC-H queries.** `load_tpch` loads the data into a database file and builds the 8 indexes. Then it runs the 8 queries: one untimed warmup pass, then 5 timed runs of each. It has no flag for a single query; the query texts are in [bench/tpch/tpch_workload.hpp](bench/tpch/tpch_workload.hpp). Each run starts from a fresh database file, unless `--reuse-db` opens the one a run left. Every table is columnar and every query runs in the parallel executor.

```bash
./build/bench/load_tpch --sf 0.01 --db-file /tmp/shilmandb_sf0.01.db --data-dir bench/tpch_data/sf0.01/
```

It takes under a second at SF=0.01 (*measured*). For each run it prints the time, row count and buffer pool counts, and it ends with `=== 8/8 TPC-H queries passed ===`, which means every query ran without an error. It does not check answers; the tests above and the benchmark runner do.

Options: `--warmup 0 --runs 1` runs each query once. `--threads 1` runs each query on one thread (the default is one per core). `--memory-limit 256M` sets each query's memory limit (the default is a quarter of memory). `--eviction-policy lirs` (also `clock`, `lru2`, `arc`) picks another eviction policy. `--results-dir <folder>` writes each query's result and timings as CSV files. `./build/bench/load_tpch --help` lists every flag with its default.

**The Python tests** (the bench tools and their analysis scripts) run in a virtual environment at `.venv/`. Tests that need something not in `requirements.txt` (Postgres, LibTorch, a trained model) skip.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest bench -q -W error
```

On a fresh copy at release `v0.1.0` with only `requirements.txt` installed: 1,376 passed and 23 skipped, in 42 seconds (*measured* then; not recounted on a fresh copy since). Run it after the Release build: some tests drive the `build/bench/` tools and skip without them.

The full benchmark against SQLite, DuckDB and Postgres is in [docs/benchmarks.md](docs/benchmarks.md#how-to-reproduce).

## Training the learned models

The learned flags (`--use-learned-join`, `--use-learned-eviction`) need trained models. They are not checked in or attached to releases, because a TorchScript model only loads with the LibTorch version it was saved with. Train them yourself:

**1. Build with LibTorch.** The setup script downloads LibTorch 2.11.0 for macOS ARM into `third_party/libtorch/`. The ML build also needs `libomp`.

```bash
bash scripts/setup_libtorch.sh
brew install libomp
sudo mkdir -p /opt/llvm-openmp/lib
sudo ln -sf /opt/homebrew/opt/libomp/lib/libomp.dylib /opt/llvm-openmp/lib/libomp.dylib

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHILMANDB_ENABLE_ML=ON -DSHILMANDB_BUILD_BENCH=ON
cmake --build build

# PyTorch in the venv must match LibTorch's version
.venv/bin/pip install torch==2.11.0
```

**2. The join order model** (`ml/join_optimizer/`). The data step runs `build/bench/generate_join_training_data` on every `bench/tpch_data/sf*/` folder that has data.

```bash
bash bench/tpch/generate_tpch_data.sh 0.01 0.1 1.0
.venv/bin/python ml/join_optimizer/generate_training_data.py --perturbations 80
.venv/bin/python ml/join_optimizer/train_join_model.py --model-variant wide --lr 1e-3 --batch-size 64 \
    --epochs 300 --lr-schedule cosine --patience 50
.venv/bin/python ml/join_optimizer/export_model.py      # writes ml/join_optimizer/models/join_order_model.pt
.venv/bin/python ml/join_optimizer/evaluate_join_model.py
```

**3. Eviction V2** (`ml/eviction_policy/`), trained on synthetic page-access traces:

```bash
.venv/bin/python ml/eviction_policy/generate_multiscale_traces.py
.venv/bin/python ml/eviction_policy/generate_feature_training_data.py
.venv/bin/python ml/eviction_policy/train_eviction_model_v2.py
.venv/bin/python ml/eviction_policy/export_model_v2.py   # writes ml/eviction_policy/models/eviction_model_v2.pt
.venv/bin/python ml/eviction_policy/evaluate_eviction_model_v2.py
```

**4. Run with them:**

```bash
./build/bench/load_tpch --sf 0.01 --db-file /tmp/shilmandb_sf0.01.db --data-dir bench/tpch_data/sf0.01/ \
    --use-learned-join --join-model-path ml/join_optimizer/models/join_order_model.pt \
    --use-learned-eviction --eviction-model-path ml/eviction_policy/models/eviction_model_v2.pt
```

## Contributing and history

- [CONTRIBUTING.md](CONTRIBUTING.md): conventions, how to measure a speed change, and the checks every change must pass.
- [CHANGELOG.md](CHANGELOG.md): what changed, by pull request.
- [docs/benchmarks.md](docs/benchmarks.md), [docs/research.md](docs/research.md), [docs/architecture.md](docs/architecture.md): the detail behind this page.

## License

Apache-2.0. See [LICENSE](LICENSE).
