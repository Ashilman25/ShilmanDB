# Benchmarks

This page has ShilmanDB's query times against SQLite, DuckDB and Postgres, all running the same 8 TPC-H queries on one Mac. It covers how they were run, every time at SF=1, SF=10 and (since 14c) SF=100, and how to run them again.

Since 14d (2026-12-01) ShilmanDB is one engine: every table is columnar and every query runs in the parallel executor. The row store and the two older executors (one row at a time, and a vectorized one) are removed, and every answer is byte-identical to before. Since 8b (merged 2026-12-04) it handles NULLs and runs `LEFT JOIN`, with the same TPC-H answers. "8b: NULLs and LEFT JOIN" has today's numbers at SF=10, with DuckDB and Postgres run the same day; "14d: one engine" has the latest SF=100 run.

The older sections are history, kept as measured. Step 7's sections ("Results at SF=1" to "Where the gap comes from") measured the engine as of 2026-11-14, a single-threaded row store, in configs 14d removed; they are the starting point later work is compared with. "14b: the parallel executor" (2026-11-21) added a second executor for columnar tables, measured at SF=1 and SF=10, and "14c: out of core" (2026-11-27 to 2026-11-29) gave it a memory limit and spilling to disk, measured at SF=10 and SF=100, each with DuckDB and Postgres run again the same day. The engine's design is in [architecture.md](architecture.md).

Numbers are marked by how we know them: *measured* (we ran it), *from docs* (copied from a spec or project notes) or *inferred* (worked out from other numbers). Every time and ratio in the result tables is *measured* unless the table says otherwise (a ratio across two days is *inferred*): a time is the median of the measured runs, and a ratio divides two of those medians.

## Summary

**Today** (8b, 2026-12-04 at SF=10; 14d's run, 2026-12-01, at SF=100; P = `columnar+parallel`, 18 threads, with 8 indexes):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/headline-8b-dark.png">
  <img src="images/headline-8b-light.png" alt="Today's engine (8b): median time for each of the 8 TPC-H queries on a log scale, one dot each for ShilmanDB, DuckDB and Postgres, at SF=10 (all three run 2026-12-04) and SF=100 (ShilmanDB 2026-12-01, DuckDB and Postgres 2026-11-28). DuckDB is fastest on every query but one, ShilmanDB close behind (2.185 times DuckDB's time at SF=10 and 1.658 times at SF=100, geometric means), and Postgres far slower than both; at SF=100 ShilmanDB is faster than DuckDB on Q19.">
</picture>

- **SF=10, with DuckDB and Postgres run the same day:** P is faster than `postgres` on all 8 queries (0.020-0.111 of its time, geometric mean 0.039) and takes 1.707-2.780× `duckdb`'s time (2.185), inside the 10× goal on every query. Every answer PASS against both, with no DRIFT. *measured* ([8b: NULLs and LEFT JOIN](#8b-nulls-and-left-join))
- **SF=100, ShilmanDB only** (14d's run; the 80.9 GB file on a 64 GiB machine): against DuckDB's and Postgres's times from 14c's run on 2026-11-28, P is faster than `postgres` on all 8 queries (0.0038-0.0195, geometric mean 0.0100) and takes 0.857-2.296× `duckdb` (1.658), faster than DuckDB on Q19 (*inferred*: references from another day). It used under 21 GiB of memory, the 16 GiB buffer pool included, and every answer PASS against those references with no DRIFT. Times and memory *measured*. 8b changed no TPC-H answer, and its timings stayed within 1.05 of the code before it, so this run still stands for today's engine (*inferred*). ([14d at SF=100](#14d-at-sf100))
- **Under a 256 MiB limit at SF=100** (14d's run): five queries spill 0.76-35.48 GB per run and take 1.800-18.410× P's time (Q5 31.0 s against 1.68 s), with answers byte-identical to P's. *measured*

**History:**

- **14d (2026-12-01), one engine:** at SF=10, with DuckDB and Postgres run the same day, P was faster than `postgres` on all 8 queries (0.024-0.128 of its time, geometric mean 0.042) and took 1.889-2.801× `duckdb`'s time (2.334). Every answer file was byte-identical to the engine's answers before the switch, from SF=0.01 to SF=100, and SF=1 took about 0.94 of the time of the code just before the switch in an A/B run the same day both ways round (0.948, and 1.067 the other way). *measured* ([14d: one engine](#14d-one-engine))
- **Step 7's baseline (2026-11-14, configs removed in 14d), against SQLite (SF=1):** `+vectorized` beat SQLite on disk on all 8 queries (ratio 0.30-0.98). It beat SQLite in memory on 5 of 8 and was slower on Q3, Q5 and Q6 (1.17-1.37). *measured*
- **Step 7, against Postgres:** `+vectorized` was slower than `postgres` (memory settings tuned for this machine, parallel workers on) on all 8 queries: 2.29-14.5× at SF=1 and 2.20-23.6× at SF=10. Step 7's engine didn't meet the goal of being faster than Postgres; the parallel executor does (14b to 14d, below). Against `postgres_1worker` (one process, like ShilmanDB then), it was faster on Q1 at both sizes (0.92, 0.88) and on Q12 at SF=10 (0.85). *measured*
- **Step 7, against DuckDB:** `+vectorized` was 24.1-385× slower than `duckdb` at SF=1 and 66.4-1,836× slower at SF=10. Even against `duckdb_1thread` it was 7.59-104× slower at SF=1 and 7.68-208× slower at SF=10. *measured*
- **Step 7 at SF=10:** all three ShilmanDB configs ran at SF=10. Every answer was checked. Q1's sums came out up to 0.25 off because those executors added decimals as doubles, so Q1 is a DRIFT result in all three configs (below). *measured*
- **14b (2026-11-21):** the parallel executor on columnar tables, at SF=10 with DuckDB and Postgres run the same day, was faster than `postgres` on all 8 queries (0.029-0.228 of its time) and 2.74-4.85× `duckdb` (geometric mean 3.53), with every answer PASS and no DRIFT. *measured* ([14b: the parallel executor](#14b-the-parallel-executor))
- **14c (2026-11-27 to 2026-11-29):** the same executor with a per-query memory limit, at SF=100 (an 80.9 GB file on a 64 GiB machine) with DuckDB and Postgres run the same day, was faster than `postgres` on all 8 queries (0.0038-0.0216 of its time) and 0.86-2.34× `duckdb` (geometric mean 1.69; faster than DuckDB on Q19), in under 21 GiB of memory, with every answer PASS and no DRIFT. At SF=10 it was 1.99-2.63× `duckdb` (2.36). Under a 256 MiB limit five queries spilled 1.2-36.3 GB each to disk and took 1.94-41.8× as long (one timed run each), with answers byte-identical to the unspilled ones. *measured* ([14c: out of core](#14c-out-of-core))

**How to read a ratio:** ShilmanDB's time ÷ the other engine's time. Above 1 means ShilmanDB is slower; below 1 means it is faster.

## Method

### Machine and versions

| | |
|---|---|
| Machine | Apple M5 Max, 64 GiB of memory |
| OS | macOS 26.5.2 |
| Compiler | AppleClang 17.0.0, Release build |
| SQLite | 3.53.4 (Python's `sqlite3`) |
| DuckDB | 2.0.0 (Python package; it used 18 threads by default here) |
| Postgres | 17.11 (Homebrew), reached through `psycopg` 3.3.8 over a local Unix socket |
| Date, commit | 2026-11-14, `f92b7e0` |

All *measured*, recorded by the runner in [docs/data/environment_sf1.csv](data/environment_sf1.csv) and [environment_sf10.csv](data/environment_sf10.csv). The thread count is from DuckDB's own settings at run time. The date and commit are step 7's; each later section gives its own. 14d's SF=10 run (2026-12-01, `b2b2aa7`) recorded the same machine, OS, compiler and versions in its `environment.csv`.

### Engines and configs

| Engine | Config | What it is | Indexes |
|---|---|---|---|
| ShilmanDB | `columnar+parallel` (P) | the parallel executor on the columnar file, every core (18 threads here) | 8 |
| ShilmanDB | `columnar+parallel_1thread` (P1) | the same on one thread | 8 |
| ShilmanDB | `columnar+parallel_<N>thread` | the same on N threads (the sweep: 2, 4, 6, 12) | 8 |
| ShilmanDB | `columnar+parallel_spill` (PS) | 18 threads with a 256 MiB memory limit | 8 |
| ShilmanDB, until 14d | `baseline` | tuple-at-a-time, LRU buffer pool (step 7) | none |
| ShilmanDB, until 14d | `+index` | `baseline` plus indexes (step 7) | 8 |
| ShilmanDB, until 14d | `+vectorized` | `+index`, run in vectorized mode (step 7) | 8 |
| SQLite | `sqlite_disk`, `sqlite_memory` | a database file on disk, and one in memory | 6 |
| DuckDB | `duckdb` | defaults, all cores | none |
| DuckDB | `duckdb_1thread` | `SET threads = 1` | none |
| Postgres | `postgres` | the settings below, parallel workers on | 8, then `VACUUM (ANALYZE)` |
| Postgres | `postgres_1worker` | `SET max_parallel_workers_per_gather = 0` | 8, then `VACUUM (ANALYZE)` |

**Configs removed in 14d:** until 14d ShilmanDB also had a row store and two older executors. Step 7's configs (`baseline`, `+index`, `+vectorized`) ran on them, as did `+learned` and 14a's columnar configs under the older executors (`columnar`, `columnar+index`, `columnar+vectorized`, 14b's control). 14d removed that code, and the runner refuses all seven names. Today's ShilmanDB configs are P, P1, PS and the thread sweep above; the 14c section adds `columnar+parallel_20g` and `columnar+parallel_direct`, which still run.

DuckDB and Postgres keep their data in a file on disk, like `sqlite_disk`. ShilmanDB keeps its tables and indexes in one database file. Its buffer pool is 2,048 pages (16 MiB) at SF=1 and 8,192 pages (64 MiB) at SF=10 (SF=100's is in the 14c and 14d sections). In step 7 the row store's tables took 144,032 and 1,439,816 pages of 8 KB; today's columnar tables take 50,655 and 517,407 (*measured*). Either way most of its page reads come from the operating system's file cache (*inferred*).

**Which config is the headline:** since 14b, `columnar+parallel` against `postgres`, with `duckdb` beside it; in step 7 it was `+vectorized`. `postgres` is Postgres as a DBA would set it up on this machine, and the "faster than Postgres" goal is judged against it. The 1-thread and 1-worker configs compare speed per core: in step 7 they compared engine against engine with the single-threaded ShilmanDB of then.

### Indexes: each engine as its own users would run it

- **ShilmanDB** builds 8 B+tree indexes (every config since 14b, and step 7's `+index` and `+vectorized`): `orders(o_custkey)`, `lineitem(l_orderkey)`, `customer(c_custkey)`, `supplier(s_nationkey)`, `nation(n_nationkey)`, `lineitem(l_shipdate)`, `orders(o_orderdate)` and `part(p_partkey)`.
- **Postgres** gets the same 8, then `VACUUM (ANALYZE)`. A DBA runs that after a bulk load. It also gathers statistics and lets Postgres use index-only scans.
- **DuckDB** gets none. Its indexes serve point lookups and constraints, and its scans skip data with per-block min/max values instead.
- **SQLite** keeps the 6 indexes it has always had in this project (the 8 above without the two date indexes). That way its times can be compared with earlier SQLite numbers.

With indexes, ShilmanDB reads Q14's `lineitem` rows through the `l_shipdate` index, and Q10's `orders` rows through the `o_orderdate` index (*from docs*: the planner's scan-cost tests). That is most likely why Q14 was about 4× faster in step 7's `+index` than in its `baseline` (*inferred*).

### Postgres settings

| Setting | Value | Why |
|---|---|---|
| `shared_buffers` | 16GB | memory a DBA gives Postgres on a 64 GB machine |
| `effective_cache_size` | 48GB | same |
| `work_mem` | 256MB | same |
| `maintenance_work_mem` | 2GB | same (index builds, `VACUUM`) |
| `max_parallel_workers_per_gather` | 2 | Postgres 17's default |
| `max_parallel_workers` | 8 | Postgres 17's default |
| `max_worker_processes` | 8 | Postgres 17's default |
| `jit` | on | Postgres 17's default |

The values are *measured*: the runner reads each one with `SHOW`, refuses to run if any differs, and records them. That the last four are Postgres 17's defaults is *from docs* (the Postgres 17 manual). The server runs on its own port, 5434, with its own data folder.

### Column types

The 7 tables have the columns in [bench/tpch/tpch_workload.hpp](../bench/tpch/tpch_workload.hpp). DuckDB and Postgres declare decimal columns as `DECIMAL(15,2)`, which Postgres stores as `NUMERIC(15,2)`. That is the TPC-H spec's type and what a user would declare. The other columns are `INTEGER`, `VARCHAR` and, for the four date columns, `DATE`. SQLite stores decimals as doubles, so its sums can differ from DuckDB's and Postgres's exact ones in the last digits. ShilmanDB did too until its columnar tables (14a) stored money as exact `NUMERIC(15,2)` and the parallel executor (14b) added it exactly; results still leave the engine as doubles.

### Query texts

The 8 queries are ShilmanDB's versions of TPC-H Q1, Q3, Q5, Q6, Q10, Q12, Q14 and Q19, written in the SQL ShilmanDB runs today. They are close to the official texts but not the same word for word (for example, Q1 has 4 aggregates instead of 8). The texts are in [bench/tpch/run_sqlite_benchmarks.py](../bench/tpch/run_sqlite_benchmarks.py).

**No query needed a change for DuckDB or Postgres.** Both ran the same texts as SQLite; the per-engine override table in [bench/tpch/baseline_common.py](../bench/tpch/baseline_common.py) (`QUERY_OVERRIDES`) is empty for both.

### Timing

- Release build. Each query runs once untimed (warmup), then 5 timed runs; the table shows the median.
- Only the query is timed, never the load. For ShilmanDB that is `ExecuteSQL` (parse, plan, run) inside `load_tpch`. For SQLite, DuckDB and Postgres it is the client's clock around running the query and fetching every row.
- One engine and one query at a time, never two at once.
- The data is TPC-H's own generator (`dbgen`) output: SF=1 is about 6 million `lineitem` rows, SF=10 about 60 million (*from docs*, the TPC-H spec).

### Answers: PASS, DRIFT, FAIL

Every answer is checked against a reference before its time is published. The check sorts both answers' rows and compares them value by value:

- **PASS:** same rows, and every number within 0.01.
- **DRIFT:** the only differences are decimal numbers, each more than 0.01 off but at most **1e-10 relative**. The row count and every integer, text and date value match.
- **FAIL:** anything else. A FAIL time is never published.

**Why 1e-10:** a DRIFT must never hide a lost or doubled row. The smallest amount one TPC-H row adds to these sums is about $810 (`extendedprice × (1 - discount)`, *from docs*, the TPC-H spec). Q1's biggest sum at SF=10 is about 1.1e12, and 1e-10 of that is about $111. So one row more or less is still a FAIL.

**References:**
- **Up to SF=1, SQLite** is the reference for every other engine. In step 7 all 56 checks at SF=1 (7 configs × 8 queries) PASS. *measured*
- **At SF=10, SQLite doesn't run.** DuckDB and Postgres are checked against each other, and every ShilmanDB config is checked against both. A cell shows the worse of its results. *measured*
- **At SF=100 (since 14c)**, the same, with `--no-drift`: a DRIFT counts as a FAIL. 14d's SF=100 run, which ran ShilmanDB only, is checked against DuckDB's and Postgres's answers from 14c's run (same data; answers don't change across days).

## Results at SF=1

Step 7's baseline (2026-11-14). It measured `baseline`, `+index` and `+vectorized`, configs 14d removed with the row store and the older executors; the numbers stay as history. Today's are in "14d: one engine".

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/latency-dark.png">
  <img src="images/latency-light.png" alt="Step 7's baseline (2026-11-14): median query time for the 8 TPC-H queries on a log scale, at SF=1 and SF=10. DuckDB is fastest on every query, then Postgres; ShilmanDB and SQLite are slowest, with ShilmanDB mostly ahead of SQLite on disk at SF=1.">
</picture>

**Times** (median ms):

| Query | `baseline` | `+index` | `+vectorized` | `sqlite_disk` | `sqlite_memory` | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 810.3 | 836.1 | 650.9 | 2,000.5 | 1,907.5 | 4.1 | 40.1 | 283.9 | 706.0 |
| Q3 | 673.2 | 678.9 | 474.4 | 671.7 | 406.8 | 5.9 | 19.9 | 110.1 | 348.9 |
| Q5 | 986.6 | 991.8 | 849.4 | 868.3 | 696.8 | 8.4 | 34.7 | 191.6 | 434.2 |
| Q6 | 495.1 | 509.6 | 298.6 | 316.5 | 217.5 | 1.6 | 11.4 | 95.3 | 120.8 |
| Q10 | 737.9 | 675.5 | 497.0 | 1,523.0 | 1,005.1 | 13.5 | 37.8 | 102.9 | 357.9 |
| Q12 | 716.1 | 724.2 | 497.7 | 732.4 | 575.4 | 4.4 | 22.0 | 168.4 | 480.3 |
| Q14 | 506.1 | 117.7 | 117.9 | 396.7 | 249.6 | 4.9 | 15.5 | 37.7 | 43.7 |
| Q19 | 2,016.8 | 1,999.4 | 2,054.1 | 6,814.9 | 3,396.5 | 5.3 | 19.8 | 141.8 | 367.8 |
| **Sum** | 6,942.1 | 6,533.2 | 5,440.1 | 13,324.1 | 8,455.1 | 48.2 | 201.1 | 1,131.7 | 2,859.7 |

**The headline, `+vectorized` ÷ each other config** (above 1 = ShilmanDB slower):

| Query | ÷ `postgres` | ÷ `duckdb` | ÷ `postgres_1worker` | ÷ `duckdb_1thread` | ÷ `sqlite_disk` | ÷ `sqlite_memory` |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 2.29 | 158 | 0.92 | 16.3 | 0.33 | 0.34 |
| Q3 | 4.31 | 79.9 | 1.36 | 23.8 | 0.71 | 1.17 |
| Q5 | 4.43 | 101 | 1.96 | 24.5 | 0.98 | 1.22 |
| Q6 | 3.13 | 189 | 2.47 | 26.1 | 0.94 | 1.37 |
| Q10 | 4.83 | 36.9 | 1.39 | 13.1 | 0.33 | 0.49 |
| Q12 | 2.96 | 113 | 1.04 | 22.6 | 0.68 | 0.87 |
| Q14 | 3.13 | 24.1 | 2.70 | 7.59 | 0.30 | 0.47 |
| Q19 | 14.5 | 385 | 5.59 | 104 | 0.30 | 0.60 |
| Geometric mean | 4.15 | 99.1 | 1.84 | 22.2 | 0.50 | 0.73 |

**Every ShilmanDB config ÷ SQLite on disk, DuckDB and Postgres:**

| Query | `baseline` ÷ `sqlite_disk` | `+index` ÷ `sqlite_disk` | `+vectorized` ÷ `sqlite_disk` | `baseline` ÷ `duckdb` | `+index` ÷ `duckdb` | `+vectorized` ÷ `duckdb` | `baseline` ÷ `postgres` | `+index` ÷ `postgres` | `+vectorized` ÷ `postgres` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 0.41 | 0.42 | 0.33 | 196 | 203 | 158 | 2.85 | 2.95 | 2.29 |
| Q3 | 1.00 | 1.01 | 0.71 | 113 | 114 | 79.9 | 6.12 | 6.17 | 4.31 |
| Q5 | 1.14 | 1.14 | 0.98 | 117 | 118 | 101 | 5.15 | 5.18 | 4.43 |
| Q6 | 1.56 | 1.61 | 0.94 | 313 | 322 | 189 | 5.19 | 5.35 | 3.13 |
| Q10 | 0.48 | 0.44 | 0.33 | 54.9 | 50.2 | 36.9 | 7.17 | 6.56 | 4.83 |
| Q12 | 0.98 | 0.99 | 0.68 | 163 | 165 | 113 | 4.25 | 4.30 | 2.96 |
| Q14 | 1.28 | 0.30 | 0.30 | 104 | 24.1 | 24.1 | 13.4 | 3.12 | 3.13 |
| Q19 | 0.30 | 0.29 | 0.30 | 378 | 375 | 385 | 14.2 | 14.1 | 14.5 |
| Geometric mean | 0.77 | 0.64 | 0.50 | 152 | 126 | 99.1 | 6.37 | 5.30 | 4.15 |

Every cell at SF=1 is PASS against SQLite. SQLite's own times are the reference's, so the check doesn't grade them.

## Results at SF=10

Step 7's baseline (2026-11-14), in configs 14d removed; history, as measured.

SQLite didn't run at SF=10: its job as the reference ends at SF=1, and its runs there would take long for no decision.

**Times** (median ms; † = DRIFT, see below):

| Query | `baseline` | `+index` | `+vectorized` | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 8,213.8 † | 8,517.8 † | 6,300.5 † | 34.2 | 393.0 | 2,857.4 | 7,153.6 |
| Q3 | 7,535.8 | 7,814.8 | 5,379.7 | 29.8 | 209.5 | 1,799.2 | 4,352.4 |
| Q5 | 11,455.7 | 11,584.0 | 10,061.0 | 45.1 | 406.4 | 2,584.9 | 6,433.4 |
| Q6 | 5,047.7 | 5,271.7 | 3,060.3 | 10.4 | 112.8 | 1,127.4 | 1,312.3 |
| Q10 | 8,865.6 | 8,476.1 | 6,424.1 | 42.4 | 315.4 | 1,983.7 | 4,026.3 |
| Q12 | 7,322.8 | 7,652.2 | 5,139.7 | 23.4 | 208.6 | 2,246.4 | 6,067.1 |
| Q14 | 5,289.8 | 1,498.4 | 1,447.8 | 21.8 | 188.4 | 449.1 | 669.4 |
| Q19 | 32,699.8 | 33,187.0 | 33,966.3 | 18.5 | 163.2 | 1,438.0 | 3,927.8 |
| **Sum** | 86,430.9 | 84,001.9 | 71,779.4 | 225.8 | 1,997.3 | 14,486.2 | 33,942.3 |

**The headline, `+vectorized` ÷ each other config:**

| Query | ÷ `postgres` | ÷ `duckdb` | ÷ `postgres_1worker` | ÷ `duckdb_1thread` |
|---|---:|---:|---:|---:|
| Q1 | 2.20 | 184 | 0.88 | 16.0 |
| Q3 | 2.99 | 180 | 1.24 | 25.7 |
| Q5 | 3.89 | 223 | 1.56 | 24.8 |
| Q6 | 2.71 | 295 | 2.33 | 27.1 |
| Q10 | 3.24 | 151 | 1.60 | 20.4 |
| Q12 | 2.29 | 219 | 0.85 | 24.6 |
| Q14 | 3.22 | 66.4 | 2.16 | 7.68 |
| Q19 | 23.6 | 1,836 | 8.65 | 208 |
| Geometric mean | 3.75 | 233 | 1.78 | 26.2 |

**Every ShilmanDB config ÷ DuckDB and Postgres:**

| Query | `baseline` ÷ `duckdb` | `+index` ÷ `duckdb` | `+vectorized` ÷ `duckdb` | `baseline` ÷ `postgres` | `+index` ÷ `postgres` | `+vectorized` ÷ `postgres` |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 240 | 249 | 184 | 2.87 | 2.98 | 2.20 |
| Q3 | 253 | 262 | 180 | 4.19 | 4.34 | 2.99 |
| Q5 | 254 | 257 | 223 | 4.43 | 4.48 | 3.89 |
| Q6 | 486 | 508 | 295 | 4.48 | 4.68 | 2.71 |
| Q10 | 209 | 200 | 151 | 4.47 | 4.27 | 3.24 |
| Q12 | 312 | 326 | 219 | 3.26 | 3.41 | 2.29 |
| Q14 | 242 | 68.7 | 66.4 | 11.8 | 3.34 | 3.22 |
| Q19 | 1,768 | 1,794 | 1,836 | 22.7 | 23.1 | 23.6 |
| Geometric mean | 347 | 301 | 233 | 5.57 | 4.85 | 3.75 |

### The DRIFT cells

There are 3, all at SF=10, all Q1: `baseline`, `+index` and `+vectorized`. Each drifts against both DuckDB and Postgres by the same amount: **largest absolute difference 0.25, largest relative difference 2.24e-13**. *measured*

The biggest one is the `sum_extendedprice` of group `N`/`O`: ShilmanDB gives 1,114,302,286,902.13, and DuckDB and Postgres give 1,114,302,286,901.88. Two other Q1 sums are off by smaller amounts. The group keys, quantities, discounts and row counts all match.

The cause was how step 7's ShilmanDB added decimals. It added them as doubles, while DuckDB and Postgres add them exactly. A double keeps about 16 significant digits (*from docs*, the IEEE 754 standard), so a sum near 1e12, built from 29,144,351 rows (*measured*, from the result file), drifts by up to 25 cents along the way. The answer is still right to 12 significant digits. The fix had two parts: exact decimal storage in 14a (the columnar file format), and exact decimal arithmetic in the operators, so `SUM` and `AVG` stay exact (planned for 12a, SQL types; 14b's parallel executor made the sums exact, and Q1's DRIFT has been gone since). Every other cell at SF=10 is PASS, and DuckDB and Postgres PASS against each other on all 8 queries.

### What happened to ShilmanDB at SF=10

ShilmanDB was to run at SF=10 only if a first test run finished in about an hour. That test run was the `baseline` config alone, under `/usr/bin/time -l`: one load, then 8 queries × 6 runs.

| | |
|---|---|
| Wall time | 712.5 s (about 12 minutes) *measured* |
| Peak memory (resident set) | 8,502,951,936 bytes (7.9 GiB) on a 64 GiB machine *measured* |
| Tables | 1,439,816 pages of 8 KB (about 11.8 GB), through an 8,192-page pool *measured* |
| Load and other non-query time | at most about 195 s *inferred*: 712.5 s minus 6 runs × 86.2 s (the sum of that run's 8 medians). This also covers the Python runner, process start, the statistics pass and writing results, and it assumes the warmup run took the median time |

It passed, so all three configs ran at SF=10, and all three are in the tables above. Peak memory is far above the 64 MiB pool, and where the rest goes was never profiled. Two candidates, both *inferred* from the code: the statistics pass at the end of each table load, which keeps a set of every distinct value of every column (at SF=10 that covers 60 million `lineitem` rows, including the nearly unique `l_comment` text), and the hash joins, which carry every column of both inputs.

Going from SF=1 to SF=10, ShilmanDB's times grew 9.7-12.9× on 7 queries and 16.2-16.6× on Q19 (*measured*, from the two tables). DuckDB's default config grew only 3.2-8.3×: at SF=1 its times are a few milliseconds, so fixed costs weigh more there (*inferred*).

## Vectorized against tuple-at-a-time

Step 7's two executors, both removed in 14d; history, as measured.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/vectorized-dark.png">
  <img src="images/vectorized-light.png" alt="Step 7's baseline (2026-11-14): bars of +vectorized time divided by +index time per query, at SF=1 and SF=10. Six queries sit between 0.58 and 0.87; Q14 is about 1.0 and Q19 just above 1.0.">
</picture>

`+vectorized` ÷ `+index` (below 1 = vectorized is faster), *measured*:

| | Q1 | Q3 | Q5 | Q6 | Q10 | Q12 | Q14 | Q19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SF=1 | 0.78 | 0.70 | 0.86 | 0.59 | 0.74 | 0.69 | 1.00 | 1.03 |
| SF=10 | 0.74 | 0.69 | 0.87 | 0.58 | 0.76 | 0.67 | 0.97 | 1.02 |

The vectorized path ran scans, filters, projections and aggregates a batch of rows at a time. Index scans, joins, sorts and limits still ran one row at a time. Q14 reads `lineitem` through an index scan in both configs (*from docs*, the planner's scan-cost tests), which most likely explains why it gains nothing (*inferred*). Q19 most likely gains nothing because its time is in the join (*inferred*). The other six gain 13-42%.

## Where the gap comes from

This is step 7's gap, for configs 14d removed; history. Today's gap is in "14d: one engine".

These reasons are *inferred*, from how the engines are built. They were not profiled here.

- **Against DuckDB:** DuckDB stores columns, compressed, and reads only the columns a query uses. It runs tight loops that use the CPU's vector instructions, and it uses every core. Step 7's ShilmanDB read whole rows, on one thread, through a buffer pool. Cores are not the whole story: `duckdb_1thread` is still 7.59-104× faster than `+vectorized` at SF=1 (*measured*).
- **Against Postgres:** Postgres's parallel workers make 6 of the 8 queries 2.27-3.48× faster, and Q6 and Q14 1.27× and 1.16× (*measured*, `postgres_1worker` ÷ `postgres` at SF=1). Single process against single process, `+vectorized` takes 0.92-5.59× Postgres's time at SF=1.
- **Q19** is ShilmanDB's worst query against both engines. It joins `lineitem` and `part`, then checks a three-branch `OR` on every joined row. Its time also grows fastest with scale (16× from SF=1 to SF=10).

The steps meant to close the gap:
- **14a:** a columnar file format, with exact decimal storage.
- **14b:** a parallel vectorized executor, target SF=10 (built and measured: at SF=10 faster than `postgres` and 2.74-4.85× `duckdb` on all 8 queries; see the 14b section below).
- **14c:** out-of-core execution, target SF=100 (built and measured: at SF=100 faster than `postgres` and 0.86-2.34× `duckdb` on all 8 queries; see the 14c section below).
- **14d:** the switch-over, the columnar core as the only engine (built and measured: at SF=10 faster than `postgres` and 1.889-2.801× `duckdb` on all 8 queries; see the 14d section below).

## 14b: the parallel executor

14b adds a second executor to ShilmanDB, for columnar tables (the format 14a added). It keeps each column as a typed vector from the scan to the result, compiles filters into loops over those vectors, decodes a column only for the rows earlier filters kept, adds decimals exactly in 128-bit integers, and splits each table into row groups of 65,536 rows that worker threads take one at a time. The older executors stayed as they were, until 14d removed them.

### What is run

| Engine | Config | What it is | Indexes |
|---|---|---|---|
| ShilmanDB | `columnar+parallel` | the parallel executor on columnar tables, every core (18 threads here) | 8 |
| ShilmanDB | `columnar+parallel_1thread` | the same on one thread | 8 |
| ShilmanDB | `columnar+parallel_<N>thread` | the same on N threads (the sweep: 2, 4, 6, 12) | 8 |
| ShilmanDB, until 14d | `columnar+vectorized` | 14a's columnar tables under the vectorized executor, the control | 8 |

The buffer pool is step 7's: 2,048 pages at SF=1 and 8,192 at SF=10. DuckDB and Postgres run the same day as ShilmanDB, with the configs and settings above. The bar for 14b, at SF=10: faster than `postgres` on 7 of the 8 queries, and at most 10× `duckdb` per query as the goal. Each ratio to DuckDB is split into two factors that multiply back to it: speed per core (`columnar+parallel_1thread` ÷ `duckdb_1thread`) and the two engines' 1-to-18-thread speedups. `bench/tpch/report_bar.py` computes the table from a run's CSVs.

The parallel configs must PASS against every reference with no DRIFT. They add decimals exactly, so a DRIFT would mean inexact arithmetic.

### 14b at SF=1

Run on 2026-11-21 at `3aa1045`, every config in one run with SQLite, DuckDB and Postgres (`bench/results/parallel_sf1/`). Median ms of 5 timed runs after 1 warmup; `sqlite_disk` is the median of its 5 disk runs. P = `columnar+parallel` (18 threads), P1 = `columnar+parallel_1thread`. Every time and ratio is *measured*.

| Query | P | P1 | `columnar+vectorized` | `+vectorized` | `sqlite_disk` | `duckdb` | `postgres` | P ÷ `duckdb` | P ÷ `postgres` | P ÷ `columnar+vectorized` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 14.87 | 148.74 | 623.0 | 642.6 | 2,032.3 | 4.77 | 269.7 | 3.12 | 0.055 | 0.024 |
| Q3 | 11.53 | 59.64 | 878.8 | 485.5 | 706.9 | 6.35 | 107.8 | 1.81 | 0.107 | 0.013 |
| Q5 | 14.56 | 114.61 | 1,537.4 | 879.0 | 879.1 | 8.99 | 194.0 | 1.62 | 0.075 | 0.0095 |
| Q6 | 6.05 | 23.70 | 265.1 | 298.5 | 311.6 | 1.72 | 95.6 | 3.52 | 0.063 | 0.023 |
| Q10 | 20.15 | 70.61 | 693.6 | 519.3 | 1,557.0 | 14.26 | 105.6 | 1.41 | 0.191 | 0.029 |
| Q12 | 9.00 | 39.05 | 649.9 | 503.1 | 725.6 | 4.76 | 171.3 | 1.89 | 0.053 | 0.014 |
| Q14 | 11.68 | 17.44 | 272.2 | 122.7 | 398.4 | 5.04 | 39.7 | 2.32 | 0.294 | 0.043 |
| Q19 | 8.20 | 23.69 | 3,354.3 | 2,402.3 | 7,783.8 | 5.90 | 145.3 | 1.39 | 0.056 | 0.0024 |

- **Answers:** 104 PASS and 8 SKIP against SQLite: 13 configs × 8 queries (9 ShilmanDB configs with the thread sweep, `duckdb`, `duckdb_1thread`, `postgres`, `postgres_1worker`); the 8 SKIP are the `sqlite_disk` reference itself. No DRIFT, no FAIL. The answer files are byte-identical at 1, 2, 4, 6, 12 and 18 threads (`cmp`).
- **Against DuckDB and Postgres:** 1.39-3.52× `duckdb` (geometric mean 2.02) and 0.053-0.294 of `postgres` (0.091). Speed per core is 1.11-3.66 (`columnar+parallel_1thread` ÷ `duckdb_1thread`); 1 to 18 threads makes ShilmanDB 1.49-10.00× faster and DuckDB 2.75-8.53×.
- **Against SQLite and the older ShilmanDB configs:** P takes 0.0011-0.029 of `sqlite_disk`'s time, 0.0034-0.095 of `+vectorized`'s and 0.0024-0.043 of `columnar+vectorized`'s (23-409× faster).
- **A slower day:** this run's `baseline` and `+vectorized` took 0.99-1.07× the times in step 7's "Results at SF=1" above (`+vectorized` Q19 1.17×), and `duckdb` 1.03-1.16× (ratios *inferred*, across days). The bar compares engines from the same run, so its ratios don't carry that drift.

### 14b at SF=10

Run on 2026-11-21 at `3aa1045` (`bench/results/parallel_sf10/`), with `duckdb`, `duckdb_1thread`, `postgres` and `postgres_1worker` in the same run. Median ms of 5 timed runs after 1 warmup; the pool is 8,192 pages. The table is `bench/tpch/report_bar.py`'s `bar_sf10.csv`, rounded. Every time and ratio is *measured*.

| Query | P | P1 | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` | P ÷ `postgres` | P ÷ `duckdb` | speed per core | ShilmanDB speedup | DuckDB speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 128.1 | 1,492.4 | 37.7 | 401.9 | 4,407.2 | 8,511.9 | 0.029 | 3.40 | 3.71 | 11.65 | 10.67 |
| Q3 | 93.8 | 744.8 | 31.9 | 219.6 | 2,008.0 | 5,026.9 | 0.047 | 2.94 | 3.39 | 7.94 | 6.89 |
| Q5 | 144.3 | 1,503.1 | 52.6 | 437.9 | 2,805.9 | 7,476.5 | 0.051 | 2.74 | 3.43 | 10.41 | 8.32 |
| Q6 | 56.8 | 245.3 | 11.7 | 116.4 | 1,246.2 | 3,259.3 | 0.046 | 4.85 | 2.11 | 4.32 | 9.95 |
| Q10 | 157.3 | 905.9 | 46.0 | 331.3 | 2,016.0 | 4,466.2 | 0.078 | 3.42 | 2.73 | 5.76 | 7.20 |
| Q12 | 78.0 | 400.8 | 25.3 | 217.4 | 2,295.1 | 6,067.0 | 0.034 | 3.08 | 1.84 | 5.14 | 8.59 |
| Q14 | 109.0 | 204.9 | 23.5 | 200.2 | 478.4 | 726.1 | 0.228 | 4.64 | 1.02 | 1.88 | 8.53 |
| Q19 | 78.7 | 248.0 | 21.2 | 167.0 | 1,469.0 | 3,863.4 | 0.054 | 3.71 | 1.48 | 3.15 | 7.87 |

- **Faster than `postgres` on all 8 queries** (the bar asked for 7 of 8): 0.029-0.228 of its time (geometric mean 0.056), so 4.4-34× faster. The closest is Q14. Against `postgres_1worker` it's 0.013-0.150. On one thread, ShilmanDB is faster than `postgres` with its parallel workers on all 8 (0.17-0.54).
- **At most 10× `duckdb` on all 8 queries** (the goal): 2.74-4.85× (geometric mean 3.53). Step 7's `+vectorized` was 66.4-1,836× at SF=10 (above).
- **How to read a row:** the ratio to DuckDB is speed per core × (DuckDB's speedup ÷ ShilmanDB's). On Q6: 245.3 ÷ 116.4 = 2.11 per core, and DuckDB gains 9.95× from its cores against ShilmanDB's 4.32×, a factor of 2.30, so 2.11 × 2.30 = 4.85. On Q1, Q3 and Q5 ShilmanDB gains more from its cores than DuckDB (7.94-11.65× against 6.89-10.67×), so the gap there is speed per core (3.39-3.71); Q10 is mostly speed per core too (2.73). On Q6, Q12, Q14 and Q19 scaling is a large part: ShilmanDB gains 1.88-5.14× from 18 threads, DuckDB 7.87-9.95× (most of the gap on Q14 and Q19, about half on Q6 and Q12).
- **What holds the scaling back** (*inferred*): the buffer pool has one lock, the main limit on scaling past 6-8 threads. At 18 threads waiting for it takes 7.4-37.3% of the worker threads' time (Q19 37.3%, Q6 25.3%, Q12 19.0% the highest; *measured*); Q14 also finds its index entries on one thread before the workers start. Q14 and Q19 are fastest at 6 threads (89.1 and 68.6 ms).
- **Answers:** the 6 parallel configs (1, 2, 4, 6, 12 and 18 threads) PASS 48 of 48 against DuckDB and 48 of 48 against Postgres, with no DRIFT. Step 7's Q1 DRIFT is gone, because the parallel executor adds decimals exactly. `columnar+vectorized`, which still added them as doubles, kept Q1's DRIFT (max abs 0.25, max rel 2.24e-13), as in step 7. The parallel answer files are byte-identical at every thread count (`cmp`).
- **Against the older executor:** P takes 0.0017-0.033 of `columnar+vectorized`'s time in the same run (31-582× faster).
- **A slower day:** this run's `duckdb` took 1.07-1.17× its step 7 times at SF=10 and `postgres` 1.02-1.54× (ratios *inferred*, across days). Both sides of each bar ratio ran the same day.

### Reproducing the 14b runs

As run on 2026-11-21, after the build and data steps in "How to reproduce" below. The SF=10 run reads no SQLite and writes no `correctness.csv`; `compare_results.py` prints its answer checks. `baseline`, `+vectorized` and `columnar+vectorized` were removed in 14d and the runner refuses them before anything runs, so today drop them from `--configs` (SF=1: `--configs columnar+parallel,columnar+parallel_1thread,sqlite_disk`; SF=10: `--configs columnar+parallel,columnar+parallel_1thread`), or run the 14d commands below.

```bash
bash bench/tpch/pg_baseline_server.sh start

# SF=1: every config with SQLite, DuckDB and Postgres, then the bar table (bar_sf1.0.csv)
.venv/bin/python bench/tpch/run_benchmarks.py --sf 1.0 \
    --configs baseline,+vectorized,columnar+vectorized,columnar+parallel,columnar+parallel_1thread,sqlite_disk \
    --parallel-threads 2,4,6,12 --duckdb --postgres --output-dir bench/results/parallel_sf1
.venv/bin/python bench/tpch/report_bar.py --results-dir bench/results/parallel_sf1 --sf 1.0

# SF=10: the columnar configs with DuckDB and Postgres, the answers against each, then the bar table (bar_sf10.csv)
.venv/bin/python bench/tpch/run_benchmarks.py --sf 10 \
    --configs columnar+vectorized,columnar+parallel,columnar+parallel_1thread \
    --parallel-threads 2,4,6,12 --duckdb --postgres --skip-sqlite --skip-correctness \
    --output-dir bench/results/parallel_sf10
.venv/bin/python scripts/compare_results.py --sf 10 \
    --shilmandb-dir bench/results/parallel_sf10/shilmandb_results \
    --reference-dir bench/results/parallel_sf10/duckdb_results --reference-config duckdb --reference-name DuckDB
.venv/bin/python scripts/compare_results.py --sf 10 \
    --shilmandb-dir bench/results/parallel_sf10/shilmandb_results \
    --reference-dir bench/results/parallel_sf10/postgres_results --reference-config postgres --reference-name Postgres
.venv/bin/python bench/tpch/report_bar.py --results-dir bench/results/parallel_sf10 --sf 10

bash bench/tpch/pg_baseline_server.sh stop
```

## 14c: out of core

14c lets the parallel executor answer queries whose working data doesn't fit in the memory it is given. Each parallel query gets a memory limit for what its hash joins, aggregates and sorts hold (by default a quarter of the machine's memory, 16 GiB here); the buffer pool and the query's result are outside it. Each worker thread has 8 MiB of the limit held back for it alone, and the rest is shared. When an operator would go past the limit, it spills: it writes part of its work to temporary files on disk and reads it back later, so the query is slower but gives the same answer. That is what SF=100 asks of this Mac: ShilmanDB's indexed SF=100 file is 80.9 GB, bigger than the machine's 64 GiB of memory. 14c also counts `COUNT` in 64 bits in parallel plans, stores single values up to 1 GiB, and made the parallel executor faster: neighbouring pages that miss the buffer pool are read in one call, a reader pins more pages at once, a thread spins briefly before it waits for the buffer pool's lock, and an index scan walks its key range on every thread.

### What is run

| Engine | Config | What it is | Sizes |
|---|---|---|---|
| ShilmanDB | `columnar+parallel` | the parallel executor on the indexed columnar file, every core (18 threads) | SF=10, SF=100 |
| ShilmanDB | `columnar+parallel_1thread` | the same on one thread | SF=10, SF=100 |
| ShilmanDB | `columnar+parallel_<N>thread` | the same on N threads (the sweep: 2, 4, 6, 12) | SF=10, SF=100 |
| ShilmanDB | `columnar+parallel_20g` | 18 threads with SF=100's settings, a 16 GiB pool and a 4 GiB limit; at SF=10 the pool holds the whole file | SF=10 |
| ShilmanDB | `columnar+parallel_direct` | 18 threads, every timed run cold: the pool is emptied and the file dropped from the OS file cache first, so pages come from the drive | SF=100 |
| ShilmanDB | `columnar+parallel_spill` | 18 threads with a 256 MiB limit: 8 MiB for each thread plus 112 MiB to share | SF=100 |
| DuckDB | `duckdb`, `duckdb_1thread` | as in step 7 (at SF=100 DuckDB's default memory limit is 51.1 GiB here) | SF=10, SF=100 |
| DuckDB | `duckdb_20g` | `duckdb` with `SET memory_limit = '20GiB'`: ShilmanDB's 16 GiB pool plus its 4 GiB limit | SF=100 |
| Postgres | `postgres`, `postgres_1worker` | as in step 7 | SF=10, SF=100 |

Every ShilmanDB config has the 8 indexes; DuckDB has none, Postgres the same 8. At SF=10 the pool is step 7's 8,192 pages (64 MiB) and the limit is the default 16 GiB, so the numbers compare directly with 14b's. At SF=100 every ShilmanDB config except `columnar+parallel_spill` gets a 2,097,152-page (16 GiB) pool and a 4 GiB limit. Versions, the Postgres settings and the timing are as in "Method" above (each run's `environment.csv`); each size's DuckDB and Postgres ran in the same run as ShilmanDB. All of it ran on 14c's code at `263ce32`.

The bar is 14b's, now held at SF=100: faster than `postgres` on 7 of the 8 queries, and at most 10× `duckdb` per query as the goal, with the ratio split into speed per core and the two engines' 1-to-18-thread speedups as in 14b. Every parallel config must PASS against both references with no DRIFT; at SF=100 the check runs with `--no-drift`, which counts a DRIFT as a FAIL.

### 14c at SF=10

Run on 2026-11-27 (`bench/results/out_of_core_sf10/`), with `duckdb`, `duckdb_1thread`, `postgres` and `postgres_1worker` in the same run. Median ms of 5 timed runs after 1 warmup; the pool is 8,192 pages. The table is `bench/tpch/report_bar.py`'s `bar_sf10.csv`, rounded. P = `columnar+parallel` (18 threads), P1 = `columnar+parallel_1thread`. Every time and ratio is *measured*.

| Query | P | P1 | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` | P ÷ `postgres` | P ÷ `duckdb` | speed per core | ShilmanDB speedup | DuckDB speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 94.0 | 1,142.4 | 35.7 | 404.7 | 2,831.0 | 7,026.0 | 0.033 | 2.63 | 2.82 | 12.16 | 11.34 |
| Q3 | 72.8 | 650.6 | 31.9 | 216.4 | 1,764.9 | 4,752.6 | 0.041 | 2.28 | 3.01 | 8.94 | 6.77 |
| Q5 | 122.2 | 1,299.7 | 47.0 | 427.0 | 2,546.1 | 7,033.4 | 0.048 | 2.60 | 3.04 | 10.64 | 9.09 |
| Q6 | 30.1 | 229.7 | 11.4 | 115.5 | 1,149.7 | 1,340.6 | 0.026 | 2.63 | 1.99 | 7.64 | 10.11 |
| Q10 | 102.1 | 774.7 | 42.8 | 328.8 | 1,910.6 | 4,170.5 | 0.053 | 2.39 | 2.36 | 7.59 | 7.68 |
| Q12 | 47.3 | 382.5 | 23.8 | 216.6 | 2,220.2 | 5,929.1 | 0.021 | 1.99 | 1.77 | 8.09 | 9.10 |
| Q14 | 53.1 | 186.6 | 22.8 | 196.4 | 462.6 | 733.6 | 0.115 | 2.33 | 0.95 | 3.51 | 8.63 |
| Q19 | 42.6 | 233.5 | 20.2 | 167.8 | 1,445.4 | 3,753.1 | 0.029 | 2.11 | 1.39 | 5.48 | 8.31 |

**Against 14b, and with the big pool** (P and P1 from the table above; 14b's from "14b at SF=10"; `columnar+parallel_20g` from the same run as P):

| Query | P | 14b's P | P ÷ 14b's P | P1 | 14b's P1 | P1 ÷ 14b's P1 | `columnar+parallel_20g` | `_20g` ÷ P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 94.0 | 128.1 | 0.733 | 1,142.4 | 1,492.4 | 0.766 | 86.0 | 0.915 |
| Q3 | 72.8 | 93.8 | 0.776 | 650.6 | 744.8 | 0.873 | 60.7 | 0.833 |
| Q5 | 122.2 | 144.3 | 0.847 | 1,299.7 | 1,503.1 | 0.865 | 111.4 | 0.911 |
| Q6 | 30.1 | 56.8 | 0.529 | 229.7 | 245.3 | 0.936 | 18.6 | 0.620 |
| Q10 | 102.1 | 157.3 | 0.649 | 774.7 | 905.9 | 0.855 | 82.5 | 0.808 |
| Q12 | 47.3 | 78.0 | 0.606 | 382.5 | 400.8 | 0.954 | 30.2 | 0.638 |
| Q14 | 53.1 | 109.0 | 0.487 | 186.6 | 204.9 | 0.911 | 31.8 | 0.598 |
| Q19 | 42.6 | 78.7 | 0.541 | 233.5 | 248.0 | 0.942 | 18.6 | 0.437 |

The ratios to 14b compare two days, so they are *inferred*; the times and `_20g` ÷ P are *measured*.

- **Faster than `postgres` on all 8 queries:** 0.021-0.115 of its time (geometric mean 0.040), so 8.7-47× faster, against 14b's 0.029-0.228. Against `postgres_1worker` it's 0.008-0.072. On one thread ShilmanDB is faster than `postgres` on all 8 (0.16-0.51).
- **At most 10× `duckdb` on all 8 queries:** 1.99-2.63× (geometric mean 2.36), against 14b's 2.74-4.85× (3.53). Speed per core is 0.95-3.04 (2.03), and Q14 is now faster per core than DuckDB; its whole gap is scaling (3.51× against DuckDB's 8.63×).
- **Against 14b** (*inferred*, across days): P takes 0.487-0.847 of 14b's time (geometric mean 0.635; Q14 0.487, Q6 0.529, Q19 0.541), P1 0.766-0.954 (0.886). ShilmanDB's 1-to-18-thread speedup grew from 1.88-11.65× (geometric mean 5.41) to 3.51-12.16× (7.54), so most of the gain is in scaling, where 14c's speed work aimed: buffer-pool misses and the pool's lock. This run's `duckdb` took 0.893-1.002 of its times on 14b's day and `postgres` 0.642-0.984.
- **The sweep:** Q14 is fastest at 6 threads (48.7 ms against 53.1 at 18) and Q19 at 12 (41.9 against 42.6); the other six at 18. In 14b Q14 and Q19 were both fastest at 6.
- **The buffer pool's lock** (*measured*): at 18 threads, waiting for it takes 6.1-40.1% of the worker threads' time (Q19 40.1%, Q14 35.2%, Q12 24.5%, Q6 24.0%, Q10 12.6%, Q3 10.0%, Q1 7.4%, Q5 6.1%; the median summed wait ÷ (P × 18), the brief spin included), against 14b's 7.4-37.3%. The summed wait is 125-337 ms on every query, so it is the biggest share on the fastest ones.
- **`columnar+parallel_20g`:** 18.6-111.4 ms, 0.437-0.915 of P (geometric mean 0.701), with a peak resident set of 18,147,622,912 bytes, the whole 16 GiB pool included. So at step 7's small pool, misses and the lock still cost P up to 2.3× (Q19; *inferred*).
- **Nothing spilled:** the most any query's joins, aggregates and sorts held was 352,321,536 bytes (Q10), 192 MiB beyond the 18 × 8 MiB held back for the threads, far under the 16 GiB limit.
- **Answers:** the 7 parallel configs (1, 2, 4, 6, 12 and 18 threads, and `columnar+parallel_20g`) PASS 56 of 56 against DuckDB and 56 of 56 against Postgres, with no DRIFT, and every answer file is byte-identical to P's (`cmp`).

### 14c at SF=100

Run on 2026-11-28 (`bench/results/out_of_core_sf100/`), with `duckdb`, `duckdb_1thread`, `duckdb_20g`, `postgres` and `postgres_1worker` in the same run, on the data and database files loaded the day before ("Load times" below). TPC-H SF=100 is 600,037,902 `lineitem` rows; ShilmanDB's file with its 8 indexes is 9,873,520 pages (80.9 GB), bigger than the 64 GiB of memory. Median ms of 5 timed runs after 1 warmup; every ShilmanDB config has a 16 GiB pool and a 4 GiB limit. The table is `report_bar.py`'s `bar_sf100.csv`, rounded. Every time and ratio is *measured*.

| Query | P | P1 | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` | P ÷ `postgres` | P ÷ `duckdb` | speed per core | ShilmanDB speedup | DuckDB speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 843.6 | 10,806.3 | 407.4 | 4,062.3 | 39,083.3 | 127,155.8 | 0.0216 | 2.07 | 2.66 | 12.81 | 9.97 |
| Q3 | 867.9 | 8,430.7 | 371.7 | 3,307.2 | 45,965.5 | 73,717.6 | 0.0189 | 2.34 | 2.55 | 9.71 | 8.90 |
| Q5 | 1,649.4 | 16,815.3 | 733.0 | 6,760.7 | 87,135.4 | 91,641.3 | 0.0189 | 2.25 | 2.49 | 10.19 | 9.22 |
| Q6 | 180.8 | 1,649.6 | 133.1 | 1,156.0 | 22,769.5 | 98,103.1 | 0.0079 | 1.36 | 1.43 | 9.12 | 8.69 |
| Q10 | 1,029.5 | 8,355.3 | 484.3 | 3,824.2 | 71,126.9 | 66,283.5 | 0.0145 | 2.13 | 2.18 | 8.12 | 7.90 |
| Q12 | 388.2 | 3,987.4 | 261.6 | 2,223.7 | 50,264.6 | 81,015.1 | 0.0077 | 1.48 | 1.79 | 10.27 | 8.50 |
| Q14 | 354.8 | 1,527.0 | 218.5 | 1,928.2 | 82,835.1 | 175,136.9 | 0.0043 | 1.62 | 0.79 | 4.30 | 8.83 |
| Q19 | 187.8 | 1,511.4 | 217.2 | 1,750.9 | 49,148.5 | 94,638.6 | 0.0038 | 0.86 | 0.86 | 8.05 | 8.06 |

**Cold reads, `duckdb_20g`, memory and the lock** (same run; PD = `columnar+parallel_direct`; "held beyond the floors" is the most P's joins, aggregates and sorts held beyond the 18 × 8 MiB held back for the threads; the lock's share as at SF=10):

| Query | PD | PD ÷ P | `duckdb_20g` | P ÷ `duckdb_20g` | P: held beyond the floors (MiB) | P: lock's share at 18 threads |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 3,566.7 | 4.23 | 350.3 | 2.41 | 4 | 4.4% |
| Q3 | 4,068.8 | 4.69 | 332.2 | 2.61 | 780 | 3.7% |
| Q5 | 5,598.3 | 3.39 | 669.6 | 2.46 | 1,232 | 2.7% |
| Q6 | 2,537.5 | 14.03 | 111.8 | 1.62 | 4 | 6.6% |
| Q10 | 5,704.4 | 5.54 | 433.5 | 2.37 | 2,620 | 3.9% |
| Q12 | 3,323.5 | 8.56 | 236.3 | 1.64 | 180 | 5.0% |
| Q14 | 3,752.6 | 10.58 | 200.8 | 1.77 | 400 | 16.2% |
| Q19 | 3,671.3 | 19.55 | 190.6 | 0.99 | 8 | 14.1% |

- **Faster than `postgres` on all 8 queries** (the bar asked for 7 of 8): 0.0038-0.0216 of its time (geometric mean 0.010), so 46-262× faster. Against `postgres_1worker` it's 0.0018-0.0180 (0.005). On one thread ShilmanDB is faster than `postgres` on all 8 (0.018-0.276).
- **At most 10× `duckdb` on all 8 queries** (the goal): 0.86-2.34× (geometric mean 1.69), and **Q19 is faster than DuckDB** (187.8 against 217.2 ms). Speed per core is 0.79-2.66 (1.68; Q14 and Q19 faster per core than DuckDB). From 1 to 18 threads ShilmanDB gains 4.30-12.81× (8.72) and DuckDB 7.90-9.97× (8.74).
- **How to read a row:** on Q5, one thread takes 16,815.3 ms against `duckdb_1thread`'s 6,760.7, so speed per core is 2.49. From 1 to 18 threads ShilmanDB gets 10.19× faster and DuckDB 9.22×, a factor of 9.22 ÷ 10.19 = 0.905, so P ÷ `duckdb` = 2.49 × 0.905 = 2.25. At SF=100 the two engines gain about the same from their cores, so what is left of the gap is speed per core.
- **The sweep:** 18 threads is fastest on all 8 queries. At SF=100 every query has enough row groups to keep 18 threads busy (`lineitem` alone is about 9,156 of them, *inferred* from 65,536 rows each).
- **Cold reads from the drive** (`columnar+parallel_direct`): 92.4 µs per page read on average, so the pages came from the drive, not the OS file cache. It takes 2,537.5-5,704.4 ms, 3.39-19.55× P (geometric mean 7.43); the queries with the least work per page read lose the most (Q19 19.55, Q6 14.03, Q14 10.58; the cause *inferred*).
- **`duckdb_20g`:** P ÷ `duckdb_20g` is 0.99-2.61 (geometric mean 1.90), Q19 again under 1. `duckdb_20g` was faster than default `duckdb` on all 8 queries (0.840-0.919 of its time); the cause wasn't measured.
- **Memory:** the peak resident set is 21,322,235,904 bytes for P and at most 22,310,486,016 (the 2-thread run) across P, P1, the sweep and PD, all under 21 GiB, with the whole 16 GiB pool counted from the start. The 4 GiB limit spilled nothing in any config; the most P held beyond the floors was 2,620 MiB (Q10).
- **The buffer pool's lock:** 2.7-16.2% of the worker threads' time at 18 threads, well under SF=10's at the small pool. With a pool that holds what the queries read, there are few misses to wait behind (*inferred*).
- **From SF=10 to SF=100** (*inferred*: the two runs above, different days and, for ShilmanDB, different pools): for 10× the data P took 4.41-13.50× longer (geometric mean 8.24), `duckdb` 9.60-15.61× (11.52) and `postgres` 13.81-179.07× (32.52; Q14 179×). Part of ShilmanDB's smaller growth is its bigger pool at SF=100 (`columnar+parallel_20g` was 0.437-0.915 of P at SF=10).
- **Answers:** P, P1, the sweep and PD PASS 56 of 56 against DuckDB and 56 of 56 against Postgres with `--no-drift`, and every answer file is byte-identical to P's (`cmp`). `report_bar.py` also checks `duckdb` and `duckdb_20g` against Postgres before it writes its table, and that check passed.

### The spill run

`columnar+parallel_spill` at SF=100, run on 2026-11-29 on its own (`bench/results/out_of_core_sf100_spill/`): a 256 MiB limit, so the 18 threads' 8 MiB each plus 112 MiB to share, on the same file and 16 GiB pool. It had 1 warmup and 1 timed run, so each PS time is one run, not a median. P is from the SF=100 table above. PS = `columnar+parallel_spill`; GB here is 10^9 bytes. Every number is *measured*.

| Query | P | PS | PS ÷ P | spilled, written (GB) | spilled, read (GB) | temp files |
|---|---:|---:|---:|---:|---:|---:|
| Q1 | 843.6 | 878.0 | 1.04 | 0 | 0 | 0 |
| Q3 | 867.9 | 7,454.8 | 8.59 | 16.19 | 16.19 | 106 |
| Q5 | 1,649.4 | 68,952.3 | 41.8 | 36.27 | 36.27 | 247 |
| Q6 | 180.8 | 189.8 | 1.05 | 0 | 0 | 0 |
| Q10 | 1,029.5 | 17,435.5 | 16.9 | 14.27 | 14.65 | 260 |
| Q12 | 388.2 | 989.2 | 2.55 | 2.30 | 2.30 | 36 |
| Q14 | 354.8 | 689.9 | 1.94 | 1.22 | 1.22 | 92 |
| Q19 | 187.8 | 209.0 | 1.11 | 0 | 0 | 0 |

- **Right and byte-identical:** 8 of 8 PASS against DuckDB and against Postgres with `--no-drift`, and every answer file is byte-identical to P's (`cmp`).
- **Slower where it spills:** Q3, Q5, Q10, Q12 and Q14 spilled 1.2-36.3 GB each and took 1.94-41.8× P's time (Q5 69.0 s against 1.65 s). Q1, Q6 and Q19 kept what they hold inside the shared 112 MiB, spilled nothing and took 1.04-1.11×. Geometric mean of PS ÷ P: 3.72.
- **The extra time is spilling:** no PS query missed the buffer pool (the warmup had filled it), so none of the extra time is drive reads of the table. Q5's time writing and reading temp files, summed over its 18 threads, is 1,096,770 ms, about 61 s per thread of its 69 s (*inferred*).
- **Q10 read 376,498,441 bytes more than it wrote,** so some spilled blocks were read twice. Two paths do that (*from the code*): a hash join piece loaded in chunks (at the deepest split level, with no room to spare, or for one key too big) reads its probe rows again for each chunk, and an aggregate merge that runs out of room partway reads its partition again to split it. Which one Q10 took wasn't measured.
- **Memory and time:** the peak resident set was 19,845,038,080 bytes, and the whole call (the row-count check, then a warmup and a timed run of all 8) took 4 min 49 s.
- **The weak spot:** with 112 MiB to share here, spilling cost 1.04-41.8× (one timed run each). With almost none (every thread at its 8 MiB and nothing to share) it is still correct but far slower: at SF=1 with exactly 18 × 8 MiB, Q5 took 16,573 ms against 11.3 ms unspilled (*measured* 2026-11-27, `bench/results/out_of_core_sf1/`). Why the shared room matters more than the share of the data that fits is *inferred*: it is handed out in 4 MiB pieces to whichever thread asks, and a thread whose work has filled its own 8 MiB needs pieces to keep its spill buffers (each writer's 64 buffers of 64 KiB, 4 MiB) and its state. 112 MiB is 28 pieces for 18 threads. With nothing to share no thread gets one, so the aggregate writes its table out again on every batch it can't grow for, and the join's writers flush tiny blocks. This slow path was fixed afterwards (merged as PR #45 on 2026-11-30), by writing spills in whole blocks and keeping small finished work in memory: at SF=1 with exactly 18 × 8 MiB, 7 of 8 queries now take about their unspilled time and Q10 2.5-2.7× (it still spills 58 MB), at SF=10 with 16 MiB to share Q5 runs in 0.68 s instead of 161.6 s, and with 32 or 64 MiB to share SF=10 is about as fast as before the change or faster (*measured*, `bench/results/tight_budget/`). With 112 MiB to share at SF=100, the 8 queries took 62.1 s instead of 96.8 s, every answer the same, though Q3 was about 12% slower in one run (*measured*, `bench/results/tight_budget_sf100_fix/`). 14d's run, with a median of 5, put Q3 at 1.258× this spill run's time, so the slowdown is real and still open ("The 256 MiB run at SF=100" below).

### Reproducing the 14c runs

As run from 2026-11-27 to 2026-11-29, after the build and data steps in "How to reproduce" below; `caffeinate -i` keeps the Mac awake. Each run writes to its own folder: the runner rewrites `latencies.csv` on every call, so the spill run gets a folder apart from the bar's. The SF=100 data needs about 107 GiB free plus one chunk while it is generated (the `.tbl` files measured 106.8 GiB), and the `.tbl` files and the three engines' databases together about 350 GB (*inferred* before the run). ShilmanDB's SF=100 load call took 36 min 17 s here, most of it the index build, and the spill call 4 min 49 s (*measured*).

```bash
bash bench/tpch/pg_baseline_server.sh start

# SF=10: the parallel configs with DuckDB and Postgres, the answers against each, then the bar table (bar_sf10.csv)
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 10 \
  --configs columnar+parallel,columnar+parallel_1thread,columnar+parallel_20g \
  --parallel-threads 2,4,6,12 --duckdb --postgres --skip-sqlite --skip-correctness \
  --output-dir bench/results/out_of_core_sf10
for ref in duckdb:DuckDB postgres:Postgres; do
  .venv/bin/python scripts/compare_results.py --sf 10 \
    --shilmandb-dir bench/results/out_of_core_sf10/shilmandb_results \
    --reference-dir bench/results/out_of_core_sf10/${ref%%:*}_results \
    --reference-config ${ref%%:*} --reference-name ${ref##*:}
done
.venv/bin/python bench/tpch/report_bar.py --results-dir bench/results/out_of_core_sf10 --sf 10

bash bench/tpch/pg_baseline_server.sh stop

# SF=100 data: 16 dbgen chunks in parallel, joined in order, row counts checked
caffeinate -i bash bench/tpch/generate_tpch_data.sh 100

# SF=100 loads: ShilmanDB's columnar file and its 8 indexes (kept in --columnar-dir for the runs below), DuckDB, Postgres
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 100 \
  --configs columnar+parallel --columnar-dir bench/tpch_data/sf100_db \
  --runs 1 --warmup 0 --skip-sqlite --skip-correctness --output-dir bench/results/out_of_core_sf100_load
caffeinate -i .venv/bin/python bench/tpch/run_duckdb_benchmarks.py --sf 100 --configs duckdb \
  --runs 1 --warmup 0 --output-dir bench/results/out_of_core_sf100_load
bash bench/tpch/pg_baseline_server.sh start
caffeinate -i .venv/bin/python bench/tpch/run_postgres_benchmarks.py --sf 100 --configs postgres \
  --runs 1 --warmup 0 --output-dir bench/results/out_of_core_sf100_load
bash bench/tpch/pg_baseline_server.sh stop   # restarted below with its shared buffers empty

# SF=100, the bar: every config but the spill run, the answers with no DRIFT allowed, then bar_sf100.csv and bar_sf100_memory.csv
bash bench/tpch/pg_baseline_server.sh start
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 100 \
  --configs columnar+parallel,columnar+parallel_1thread,columnar+parallel_direct,duckdb_20g \
  --parallel-threads 2,4,6,12 --columnar-dir bench/tpch_data/sf100_db \
  --duckdb --postgres --skip-sqlite --skip-correctness \
  --output-dir bench/results/out_of_core_sf100
for ref in duckdb:DuckDB postgres:Postgres; do
  .venv/bin/python scripts/compare_results.py --sf 100 --no-drift \
    --shilmandb-dir bench/results/out_of_core_sf100/shilmandb_results \
    --reference-dir bench/results/out_of_core_sf100/${ref%%:*}_results \
    --reference-config ${ref%%:*} --reference-name ${ref##*:}
done
.venv/bin/python bench/tpch/report_bar.py --results-dir bench/results/out_of_core_sf100 --sf 100
bash bench/tpch/pg_baseline_server.sh stop

# SF=100, the spill run (256 MiB), 1 warmup + 1 run, checked against the bar run's references and P's answers
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 100 \
  --configs columnar+parallel_spill --columnar-dir bench/tpch_data/sf100_db \
  --skip-sqlite --skip-correctness --warmup 1 --runs 1 \
  --output-dir bench/results/out_of_core_sf100_spill
for ref in duckdb:DuckDB postgres:Postgres; do
  .venv/bin/python scripts/compare_results.py --sf 100 --no-drift \
    --shilmandb-dir bench/results/out_of_core_sf100_spill/shilmandb_results \
    --reference-dir bench/results/out_of_core_sf100/${ref%%:*}_results \
    --reference-config ${ref%%:*} --reference-name ${ref##*:}
done
for q in Q1 Q3 Q5 Q6 Q10 Q12 Q14 Q19; do
  cmp bench/results/out_of_core_sf100/shilmandb_results/columnar+parallel/${q}_sf100.csv \
      bench/results/out_of_core_sf100_spill/shilmandb_results/columnar+parallel_spill/${q}_sf100.csv && echo "$q same"
done
```

The `columnar+parallel_direct` run's `us_per_read` (in its `run_info_sf100.csv`) says whether its reads reached the drive: tens of µs means the drive, 1-3 µs the OS file cache. `report_bar.py --sf 100` leaves the direct-I/O columns empty, with a note, when it is under 10 µs. If a file-format change ever makes the kept files stale, delete the `.loaded` markers in `bench/tpch_data/sf100_db/` so the runner loads again.

## 8b: NULLs and LEFT JOIN

8b taught the engine NULLs by the SQL standard (three-valued logic, `IS NULL`, aggregates over no rows giving NULL) in its first part, and `LEFT JOIN` in its second; both merged on 2026-12-04. None of the 8 TPC-H queries reads a NULL or has a `LEFT JOIN`, and their columns are declared NOT NULL, so they run the same code as before, and this run checks that nothing moved. The answers to the new SQL are checked against Postgres's answers committed in the repo (`test/integration/data/null_oracle/`), not here.

### What is run

The same configs as 14d at SF=10 ("14d: one engine" below): P, P1, PS and the thread sweep (2, 4, 6, 12) on a fresh indexed file, step 7's pool (8,192 pages) and the default 16 GiB limit, with `duckdb`, `duckdb_1thread`, `postgres` and `postgres_1worker` in the same run, on 8b's final code on 2026-12-04 (`bench/results/left_join_sf10/`). Median ms of 5 timed runs after 1 warmup. The table is `bench/tpch/report_bar.py`'s `bar_sf10.csv`, rounded. Every time and ratio is *measured*. SF=100 didn't run again; its latest run is 14d's ("14d at SF=100" below).

| Query | P | P1 | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` | P ÷ `postgres` | P ÷ `duckdb` | speed per core | ShilmanDB speedup | DuckDB speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 87.4 | 1,080.4 | 36.6 | 403.9 | 2,644.4 | 7,010.4 | 0.033 | 2.390 | 2.675 | 12.37 | 11.05 |
| Q3 | 66.5 | 597.9 | 31.7 | 217.7 | 1,770.6 | 4,819.8 | 0.038 | 2.099 | 2.747 | 8.99 | 6.87 |
| Q5 | 121.2 | 1,264.1 | 52.0 | 425.1 | 2,571.9 | 6,974.1 | 0.047 | 2.331 | 2.973 | 10.43 | 8.17 |
| Q6 | 33.2 | 202.8 | 11.9 | 115.9 | 1,152.7 | 1,361.8 | 0.029 | 2.780 | 1.750 | 6.11 | 9.71 |
| Q10 | 101.1 | 733.1 | 44.4 | 330.8 | 1,931.1 | 4,204.7 | 0.052 | 2.276 | 2.216 | 7.25 | 7.44 |
| Q12 | 44.2 | 346.8 | 25.9 | 216.6 | 2,234.0 | 5,908.2 | 0.020 | 1.707 | 1.601 | 7.85 | 8.37 |
| Q14 | 51.9 | 189.0 | 23.1 | 197.9 | 465.5 | 678.6 | 0.111 | 2.246 | 0.955 | 3.64 | 8.56 |
| Q19 | 37.3 | 199.9 | 20.4 | 169.2 | 1,432.8 | 3,729.3 | 0.026 | 1.830 | 1.181 | 5.36 | 8.30 |

- **Faster than `postgres` on all 8 queries:** 0.020-0.111 of its time (geometric mean 0.039), so 9.0-50.6× faster; the closest is Q14. Against `postgres_1worker` it's 0.0075-0.0765 (0.0178). On one thread ShilmanDB is faster than `postgres` on all 8 (0.140-0.491).
- **At most 10× `duckdb` on all 8 queries:** 1.707-2.780× (geometric mean 2.185). Speed per core is 0.955-2.973 (1.876), and Q14 is again faster per core than DuckDB. From 1 to 18 threads ShilmanDB gains 3.642-12.366× (7.278) and DuckDB 6.868-11.050× (8.478).
- **Answers:** the 7 ShilmanDB configs PASS 56 of 56 against DuckDB and 56 of 56 against Postgres, with no DRIFT. P's answer files are byte-identical to those of the run after 8b's first part (2026-12-03, `bench/results/null_values_sf10/`), and the other six configs' to P's (48 of 48).
- **What 8b cost:** nothing measurable. Each part was timed in pairs against the code before it, the two binaries back to back with the order flipping, on one file: every query stayed within 1.05, with geometric means of 0.997 for the first part and 0.993 for the second at SF=10 (*measured*). Against the run after the first part (2026-12-03) this run's P takes 0.937 of its time (geometric mean) and P1 0.917, but `duckdb` itself took 0.906 of its time that day, so the machine was faster, not the code (*inferred*, across days).
- **The sweep:** 18 threads is fastest on 6 queries; Q6 is fastest at 12 (30.6 ms against 33.2 at 18) and Q14 at 6 (49.0 against 51.9).
- **The spill config:** PS spills only Q10, 304,206,039-319,875,105 bytes per run, and takes 2.253× P there; the other seven take 0.928-1.125× P and spill nothing.
- **The buffer pool's lock** (*measured*): at 18 threads, waiting for it takes 7.4-45.7% of the worker threads' time (Q19 45.7%, Q6 35.9%, Q14 34.8%, Q12 28.7%; the median summed wait ÷ (P × 18)).
- **The load:** P's call loaded 78,586,082 rows in 4.3 s (18 loader threads), then built the 8 indexes in 167.6 s. P's peak resident set was 1,020,559,360 bytes with the load; the others 553,943,040-1,043,021,824.

### Reproducing the 8b run

As run on 2026-12-04, after the build and data steps in "How to reproduce" below; `caffeinate -i` keeps the Mac awake.

```bash
bash bench/tpch/pg_baseline_server.sh start
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 10 \
  --configs columnar+parallel,columnar+parallel_1thread,columnar+parallel_spill \
  --parallel-threads 2,4,6,12 --duckdb --postgres --skip-sqlite --skip-correctness \
  --output-dir bench/results/left_join_sf10
for ref in duckdb:DuckDB postgres:Postgres; do
  .venv/bin/python scripts/compare_results.py --sf 10 \
    --shilmandb-dir bench/results/left_join_sf10/shilmandb_results \
    --reference-dir bench/results/left_join_sf10/${ref%%:*}_results \
    --reference-config ${ref%%:*} --reference-name ${ref##*:}
done
.venv/bin/python bench/tpch/report_bar.py --results-dir bench/results/left_join_sf10 --sf 10
bash bench/tpch/pg_baseline_server.sh stop

# The headline chart: P, duckdb and postgres from this run and 14d's SF=100 run (checked again against both references)
.venv/bin/python bench/charts/export_chart_data.py \
    --headline-sf10 bench/results/left_join_sf10 \
    --headline-sf100 bench/results/columnar_switch_sf100 \
    --headline-sf100-refs bench/results/out_of_core_sf100 --headline-sf100-date 2026-12-01
.venv/bin/python bench/charts/make_charts.py
```

## 14d: one engine

14d makes the columnar core the only engine: every table is stored in the columnar file and every query runs in the parallel executor. The row store and the row-at-a-time and vectorized executors are removed with their configs (a frozen copy of the row-at-a-time executor stays under `test/reference/`, used only by tests as a second answer), and one speed change came with it: dictionary codes and bit-packed integers are unpacked eight at a time. 14d came in two parts, the tight-budget fix (merged on 2026-11-30, in "The spill run" above) and then the switch itself, which this section measures; "before the switch" below means the code with the fix and without the switch.

### What is run

| Engine | Config | What it is | Sizes |
|---|---|---|---|
| ShilmanDB | `columnar+parallel` (P) | the parallel executor on the indexed columnar file, every core (18 threads) | SF=10, SF=100 |
| ShilmanDB | `columnar+parallel_1thread` (P1) | the same on one thread | SF=10, SF=100 |
| ShilmanDB | `columnar+parallel_<N>thread` | the same on N threads (the sweep: 2, 4, 6, 12) | SF=10 |
| ShilmanDB | `columnar+parallel_spill` (PS) | 18 threads with a 256 MiB limit: 8 MiB for each thread plus 112 MiB to share | SF=10, SF=100 |
| DuckDB | `duckdb`, `duckdb_1thread` | as in step 7 | SF=10 |
| Postgres | `postgres`, `postgres_1worker` | as in step 7 | SF=10 |

Every config ran on 14d's code at `b2b2aa7` on 2026-12-01: 1 warmup and 5 timed runs, median, PS included (14c's spill run had one timed run). At SF=10 the pool is step 7's 8,192 pages, as in 14b and 14c, and the limit is the default 16 GiB, as in 14c; DuckDB and Postgres ran in the same run. At SF=100 only ShilmanDB ran, on the indexed file 14c's load kept, with a 16 GiB pool and a 4 GiB limit for P and P1; 14d changes no file format, so the file was reused, not loaded again. The bar is 14b's, at both sizes. Every config must PASS against both references with no DRIFT, and since the switch was meant to change no answer, the answer files are also compared byte for byte (`cmp`) with the answers from before it.

### Answers

- **SF=0.01 to SF=1** (*measured*, `bench/results/columnar_switch_sf{0.01,0.1,1}/`): P, P1, PS and the sweep PASS 8 of 8 each against same-day SQLite at SF=0.01 and 0.1 and against step 7's SQLite answers at SF=1, with no DRIFT. All 168 answer files (7 configs × 8 queries × 3 sizes) are byte-identical to the answers from before the switch.
- **SF=10:** the 7 ShilmanDB configs PASS 56 of 56 against DuckDB and 56 of 56 against Postgres, with no DRIFT. P's answer files are byte-identical to 14c's P (8 of 8), and the other six configs' to P's (48 of 48).
- **SF=100:** P, P1 and PS PASS 24 of 24 against 14c's DuckDB answers and 24 of 24 against its Postgres answers, with `--no-drift`. P's answer files are byte-identical to 14c's P (8 of 8), and P1's and PS's to P's (16 of 16).

### What the switch cost at SF=1

An A/B on the same day (*measured*: SF=1, the indexed columnar file, pool 2,048, 3 alternated rounds of 1 warmup + 5 runs of each binary; `bench/results/columnar_switch_sf1/`): today's binary ÷ the binary from before the switch is 0.948 (Q3 0.916 to Q1 0.964), and the other way round 1.067 (1.019-1.120). Whichever binary runs second is a little slower, so the A/B runs both ways: the two orders fit the second side running about 0.6% slower and today taking about 0.94 of the time from before (*inferred* from the two ratios). The gain is the switch's one speed change (*inferred* from the code: the removals don't change the parallel executor's work). A dictionary code or a bit-packed integer is stored in a few bits, packed back to back; eight of them always start on a byte boundary, so they are now unpacked eight at a time, each with one 8-byte load, a shift and a mask. At SF=1 P takes 3.390-14.779 ms, and going from 1 to 18 threads makes it 5.871× faster (geometric mean, *measured*).

### 14d at SF=10

Run on 2026-12-01 (`bench/results/columnar_switch_sf10/`), with `duckdb`, `duckdb_1thread`, `postgres` and `postgres_1worker` in the same run, on a fresh indexed file loaded in P's call. Median ms of 5 timed runs after 1 warmup; the pool is 8,192 pages. The table is `bench/tpch/report_bar.py`'s `bar_sf10.csv`, rounded. Every time and ratio is *measured*.

| Query | P | P1 | `duckdb` | `duckdb_1thread` | `postgres` | `postgres_1worker` | P ÷ `postgres` | P ÷ `duckdb` | speed per core | ShilmanDB speedup | DuckDB speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 103.8 | 1,061.5 | 37.0 | 406.4 | 2,543.7 | 6,976.5 | 0.041 | 2.801 | 2.612 | 10.23 | 10.97 |
| Q3 | 67.4 | 576.3 | 31.1 | 217.2 | 1,781.0 | 4,550.8 | 0.038 | 2.167 | 2.654 | 8.54 | 6.98 |
| Q5 | 120.1 | 1,253.5 | 48.4 | 428.6 | 2,604.1 | 6,757.0 | 0.046 | 2.484 | 2.924 | 10.44 | 8.86 |
| Q6 | 29.8 | 196.8 | 12.0 | 115.4 | 1,135.8 | 1,328.4 | 0.026 | 2.485 | 1.706 | 6.60 | 9.61 |
| Q10 | 99.9 | 715.4 | 46.8 | 330.8 | 1,940.6 | 4,230.8 | 0.052 | 2.137 | 2.163 | 7.16 | 7.07 |
| Q12 | 52.8 | 340.1 | 28.0 | 215.8 | 2,209.4 | 5,870.1 | 0.024 | 1.889 | 1.576 | 6.44 | 7.71 |
| Q14 | 65.2 | 185.5 | 24.6 | 199.1 | 509.8 | 708.0 | 0.128 | 2.654 | 0.932 | 2.85 | 8.10 |
| Q19 | 50.3 | 194.6 | 22.9 | 168.7 | 1,488.8 | 3,803.8 | 0.034 | 2.194 | 1.154 | 3.87 | 7.35 |

**Against 14c, the spill config, the lock and the sweep** (P and P1 from the table above; 14c's from "14c at SF=10"; PS from the same run as P; the lock's share as in 14c):

| Query | P | 14c's P | P ÷ 14c's P | P1 ÷ 14c's P1 | PS | PS ÷ P | lock's share at 18 threads | fastest thread count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 103.8 | 94.0 | 1.104 | 0.929 | 86.8 | 0.836 | 15.6% | 18 |
| Q3 | 67.4 | 72.8 | 0.926 | 0.886 | 65.3 | 0.968 | 11.5% | 18 |
| Q5 | 120.1 | 122.2 | 0.983 | 0.964 | 126.4 | 1.052 | 6.7% | 18 |
| Q6 | 29.8 | 30.1 | 0.992 | 0.857 | 31.0 | 1.039 | 31.9% | 18 |
| Q10 | 99.9 | 102.1 | 0.979 | 0.923 | 194.6 | 1.947 | 14.3% | 18 |
| Q12 | 52.8 | 47.3 | 1.118 | 0.889 | 46.0 | 0.871 | 35.7% | 12 |
| Q14 | 65.2 | 53.1 | 1.228 | 0.994 | 52.9 | 0.811 | 32.0% | 6 |
| Q19 | 50.3 | 42.6 | 1.182 | 0.833 | 41.9 | 0.832 | 51.2% | 12 |

The ratios to 14c compare two days, so they are *inferred*; the rest is *measured*.

- **Faster than `postgres` on all 8 queries:** 0.024-0.128 of its time (geometric mean 0.042), so 7.8-41.8× faster; the closest is Q14. Against `postgres_1worker` it's 0.0090-0.0921 (0.020). On one thread ShilmanDB is faster than `postgres` on all 8 (0.131-0.481).
- **At most 10× `duckdb` on all 8 queries:** 1.889-2.801× (geometric mean 2.334), against 14c's 1.99-2.63× (2.36), each against its own same-day DuckDB. Speed per core is 0.932-2.924 (1.832), and Q14 is again faster per core than DuckDB. From 1 to 18 threads ShilmanDB gains 2.845-10.438× (6.465) and DuckDB 6.976-10.972× (8.237).
- **Against 14c's run** (*inferred*, across days): P takes 0.926-1.228 of 14c's time (geometric mean 1.059) and P1 0.833-0.994 (0.908). This run's `duckdb` took 1.070 of its times on 14c's day (0.975-1.175) and `postgres` 1.006 (0.898-1.102).
- **Why P is slower than 14c's on four queries** (*inferred*): Q1, Q12, Q14 and Q19 take 1.104-1.228 of 14c's P, while P1 is faster than 14c's on every query. The same binary, run earlier the same day at the same settings on 14c's SF=10 file, took 0.958-1.002 of 14c's times on those four (Q1 92.2, Q12 46.4, Q14 53.2, Q19 40.8 ms). In this run P's waits for the buffer pool's lock were higher and more spread across its 5 runs (summed over threads, Q1 240.5-601.9 ms a run against 201.1-231.5 in the earlier run, Q19 435.1-505.2 against 302.4-353.0), and PS, which does the same work without spilling on those four, took 0.811-0.871 of P's time in the same session. So the machine was busier during P's call, which ran right after the fresh load and the 2.7-minute index build; the code isn't slower. The bar holds either way.
- **The sweep:** 18 threads is fastest on 5 queries. Q12 and Q19 are fastest at 12 (48.9 and 38.3 ms against 52.8 and 50.3 at 18) and Q14 at 6 (48.5 against 65.2). In 14c's run Q14 was fastest at 6, Q19 at 12 and the other six at 18.
- **The spill config:** PS spills only Q10, 305,985,227-322,841,372 bytes per run (about 0.31 GB), and takes 1.947× P there. The other seven take 0.811-1.052× P (geometric mean 0.911) and spill nothing.
- **The buffer pool's lock** (*measured*): at 18 threads, waiting for it takes 6.7-51.2% of the worker threads' time (Q19 51.2%, Q12 35.7%, Q14 32.0%, Q6 31.9%, Q1 15.6%, Q10 14.3%, Q3 11.5%, Q5 6.7%; the median summed wait ÷ (P × 18), the brief spin included), against 14c's 6.1-40.1%.
- **Memory:** the peak resident set is 969,162,752 bytes for P (its call also loaded the file and built the indexes), 554,450,944 for P1, 1,042,399,232 for PS and 629,014,528-759,119,872 across the sweep.
- **The load:** P's call loaded 78,586,082 rows into 517,407 pages in 4.2 s (4,221 ms, 18 loader threads), then built the 8 indexes in 160.4 s.

### 14d at SF=100

Run on 2026-12-01 (`bench/results/columnar_switch_sf100/`), ShilmanDB only, on the indexed file 14c's load kept (9,873,520 pages, 80.9 GB). Median ms of 5 timed runs after 1 warmup; a 16 GiB pool, a 4 GiB limit for P and P1 and 256 MiB for PS. DuckDB and Postgres didn't run: P ÷ `duckdb`, P ÷ `postgres` and speed per core use their times from 14c's run on 2026-11-28 ("14c at SF=100" above), on the same data and machine. Those ratios and the ones against 14c's P and P1 compare two days, so they are *inferred*. The times and ShilmanDB's speedup are *measured*, and DuckDB's speedup is its own from 2026-11-28.

| Query | P | P1 | PS | P ÷ 14c's P | P1 ÷ 14c's P1 | P ÷ `duckdb` | P ÷ `postgres` | speed per core | ShilmanDB speedup | DuckDB speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 761.7 | 9,993.8 | 885.6 | 0.903 | 0.925 | 1.870 | 0.0195 | 2.460 | 13.12 | 9.97 |
| Q3 | 829.4 | 7,909.0 | 9,377.6 | 0.956 | 0.938 | 2.231 | 0.0180 | 2.391 | 9.54 | 8.90 |
| Q5 | 1,683.3 | 17,170.9 | 30,990.7 | 1.021 | 1.021 | 2.296 | 0.0193 | 2.540 | 10.20 | 9.22 |
| Q6 | 154.7 | 1,366.0 | 186.0 | 0.855 | 0.828 | 1.162 | 0.0068 | 1.182 | 8.83 | 8.69 |
| Q10 | 1,005.7 | 8,232.8 | 6,466.0 | 0.977 | 0.985 | 2.077 | 0.0141 | 2.153 | 8.19 | 7.90 |
| Q12 | 416.4 | 3,808.2 | 1,097.7 | 1.073 | 0.955 | 1.592 | 0.0083 | 1.713 | 9.15 | 8.50 |
| Q14 | 396.4 | 1,628.6 | 713.4 | 1.117 | 1.067 | 1.815 | 0.0048 | 0.845 | 4.11 | 8.83 |
| Q19 | 186.1 | 1,158.3 | 177.8 | 0.991 | 0.766 | 0.857 | 0.0038 | 0.662 | 6.22 | 8.06 |

- **Faster than `postgres` on all 8 queries** (*inferred*): 0.0038-0.0195 of its 2026-11-28 times (geometric mean 0.0100), so 51-264× faster; 14c's own run had 0.0038-0.0216 (0.010). On one thread ShilmanDB is faster than `postgres` on all 8 (0.020-0.256).
- **At most 10× `duckdb` on all 8 queries** (*inferred*): 0.857-2.296× (geometric mean 1.658), and **Q19 is faster than DuckDB** (186.1 against 217.2 ms); 14c's own run had 0.865-2.335 (1.687). Speed per core is 0.662-2.540 (1.567; Q14 and Q19 faster per core than DuckDB). From 1 to 18 threads ShilmanDB gains 4.108-13.120× (8.256) and DuckDB 7.897-9.972× (8.737).
- **Against 14c's run** (*inferred*): P takes 0.855-1.117 of 14c's P (geometric mean 0.983) and P1 0.766-1.067 (0.931). Summed over the 8 queries, P takes 5,433.7 ms against 5,502.1 and P1 51,267.5 against 53,083.1. P1's biggest gains are on Q19 (0.766) and Q6 (0.828), the two queries the unpacking change sped up most when it was measured at SF=10 (*inferred*).
- **Memory:** the peak resident set is 21,389,459,456 bytes for P, 21,382,217,728 for P1 and 19,897,483,264 for PS, all under 21 GiB (22,548,578,304 bytes) with the whole 16 GiB pool counted from the start. P and P1 spilled nothing under the 4 GiB limit.
- **The buffer pool's lock:** 1.6-25.7% of the worker threads' time at 18 threads (Q19 25.7%, Q14 16.2%), against 14c's 2.7-16.2%.

### The 256 MiB run at SF=100

PS (18 threads with 8 MiB each plus 112 MiB to share) in the same SF=100 run, so each PS time is now a median of 5. The two earlier runs at this limit had one timed run each: 14c's spill run (2026-11-29, "The spill run" above) and the tight-budget fix's run (2026-11-30, `bench/results/tight_budget_sf100_fix/`). GB here is 10^9 bytes. The times, PS ÷ P and the bytes are *measured*; the ratios to the earlier runs compare days and are *inferred*.

| Query | P | PS | PS ÷ P | spilled per run (GB) | the fix's run | PS ÷ the fix's run | 14c's spill run | PS ÷ 14c's |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 761.7 | 885.6 | 1.163 | 0 | 889.1 | 0.996 | 878.0 | 1.009 |
| Q3 | 829.4 | 9,377.6 | 11.307 | 14.78-15.50 | 8,361.1 | 1.122 | 7,454.8 | 1.258 |
| Q5 | 1,683.3 | 30,990.7 | 18.410 | 28.24-35.48 | 44,783.6 | 0.692 | 68,952.3 | 0.449 |
| Q6 | 154.7 | 186.0 | 1.203 | 0 | 189.9 | 0.980 | 189.8 | 0.980 |
| Q10 | 1,005.7 | 6,466.0 | 6.430 | 12.11-13.72 | 6,311.1 | 1.025 | 17,435.5 | 0.371 |
| Q12 | 416.4 | 1,097.7 | 2.636 | 2.30 | 911.7 | 1.204 | 989.2 | 1.110 |
| Q14 | 396.4 | 713.4 | 1.800 | 0.76-0.77 | 496.2 | 1.438 | 689.9 | 1.034 |
| Q19 | 186.1 | 177.8 | 0.955 | 0 | 193.3 | 0.920 | 209.0 | 0.851 |

- **Right and byte-identical:** 8 of 8 PASS against 14c's DuckDB and Postgres answers with `--no-drift`, and every answer file is byte-identical to P's (`cmp`).
- **Slower where it spills:** Q3, Q5, Q10, Q12 and Q14 spill 0.76-35.48 GB per run and take 1.800-18.410× P's time (Q5 31.0 s against 1.68 s). Q1, Q6 and Q19 spill nothing and take 0.955-1.203×. Geometric mean of PS ÷ P: 3.098. The 8 queries sum to 49,894.8 ms, against 62,136.0 in the fix's run and 96,798.5 in 14c's (one run each).
- **Against the two earlier runs** (*inferred*): PS takes 0.692-1.438 of the fix's single runs (geometric mean 1.027) and 0.371-1.258 of 14c's (0.819). Q12 and Q14 wrote about the same bytes as in the fix's run, so their slower medians are run-to-run spread in the time spent writing and reading temp files: Q14's, summed over its threads, was 1,084-39,941 ms across its 5 runs.
- **Q3 is slower than in 14c's run, a known gap still open:** 9,377.6 ms, 1.258× 14c's spill run (7,454.8 ms) and 1.122× the fix's run (8,361.1 ms), both single runs; this run is the first median of 5 at this limit. Q3 writes less than in 14c's run (14.78-15.50 GB per run against 16.19) but spends more time writing and reading temp files (101,894-145,691 ms per run summed over its threads, against 80,666). The slowdown first showed in the fix's SF=100 runs: 9,082.7 ms (1.218× 14c's spill run) in its first run, before a correction to how spill blocks are written (`bench/results/tight_budget_sf100/`), and 1.122× after it. The switch changes no spill code, so it most likely came with the fix (*inferred*). Why isn't known yet. One untested idea (*inferred*): Q3's aggregate has about 1.2 million groups at SF=100, and an aggregate that has spilled keeps its writer and its spare memory across batches, which may leave the other threads' join writers short of room.

### Reproducing the 14d runs

As run on 2026-12-01, after the build and data steps in "How to reproduce" below; `caffeinate -i` keeps the Mac awake. The SF=10 call loads a fresh indexed file in P's call. The SF=100 call needs the file and the DuckDB and Postgres answers from 14c's runs ("Reproducing the 14c runs" above): the runner reuses the file in `bench/tpch_data/sf100_db/` while its `.loaded` marker matches the data, so it doesn't load again, and Postgres stays stopped.

```bash
bash bench/tpch/pg_baseline_server.sh start

# SF=10: P, P1, PS and the sweep with DuckDB and Postgres, the answers against each, then the bar table (bar_sf10.csv)
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 10 \
  --configs columnar+parallel,columnar+parallel_1thread,columnar+parallel_spill \
  --parallel-threads 2,4,6,12 --duckdb --postgres --skip-sqlite --skip-correctness \
  --output-dir bench/results/columnar_switch_sf10
for ref in duckdb:DuckDB postgres:Postgres; do
  .venv/bin/python scripts/compare_results.py --sf 10 \
    --shilmandb-dir bench/results/columnar_switch_sf10/shilmandb_results \
    --reference-dir bench/results/columnar_switch_sf10/${ref%%:*}_results \
    --reference-config ${ref%%:*} --reference-name ${ref##*:}
done
.venv/bin/python bench/tpch/report_bar.py --results-dir bench/results/columnar_switch_sf10 --sf 10

bash bench/tpch/pg_baseline_server.sh stop

# SF=100: P, P1 and PS on the kept file, checked against 14c's answers with no DRIFT allowed, P byte for byte against 14c's P
caffeinate -i .venv/bin/python bench/tpch/run_benchmarks.py --sf 100 \
  --configs columnar+parallel,columnar+parallel_1thread,columnar+parallel_spill \
  --columnar-dir bench/tpch_data/sf100_db --skip-sqlite --skip-correctness \
  --output-dir bench/results/columnar_switch_sf100
for ref in duckdb:DuckDB postgres:Postgres; do
  .venv/bin/python scripts/compare_results.py --sf 100 --no-drift \
    --shilmandb-dir bench/results/columnar_switch_sf100/shilmandb_results \
    --reference-dir bench/results/out_of_core_sf100/${ref%%:*}_results \
    --reference-config ${ref%%:*} --reference-name ${ref##*:}
done
for q in Q1 Q3 Q5 Q6 Q10 Q12 Q14 Q19; do
  cmp bench/results/out_of_core_sf100/shilmandb_results/columnar+parallel/${q}_sf100.csv \
      bench/results/columnar_switch_sf100/shilmandb_results/columnar+parallel/${q}_sf100.csv && echo "$q same"
done
grep peak_rss_bytes bench/results/columnar_switch_sf100/shilmandb_results/*/run_info_sf100.csv
```

## Load times

| Engine | SF=1 | SF=10 | SF=100 | What it covers |
|---|---:|---:|---:|---|
| DuckDB | 2.5 s | 10.9 s | 72.7 s | reading the `.tbl` files into a database file |
| Postgres | 15.7 s | 159.5 s | 1,720.6 s (28.7 min) | `COPY`, the 8 indexes, then `VACUUM (ANALYZE)` |
| ShilmanDB, row store (step 7) | not recorded | at most about 195 s *inferred* | did not run | the load and everything else outside the timed queries (above) |
| ShilmanDB, row store, 1 thread (since 14a) | 16.8 s | not planned | not planned | the 7 tables loaded into the row store, before indexes |
| ShilmanDB, columnar, all cores (14a) | 0.6 s | 4.2 s | 47.9 s | the 7 tables loaded in parallel into the columnar file, with their statistics, before indexes |
| ShilmanDB, columnar, 1 thread (14a) | 3.3 s | not planned | not planned | the same on one loader thread |
| ShilmanDB, the 8 indexes on the columnar file (14c) | 13.4 s | 158.3 s | 2,014.8 s (33.6 min) | building the 8 B+tree indexes after the columnar load, one insert at a time |
| SQLite, on disk (since 14a) | 19.2 s | did not run | did not run | Python reads the `.tbl` files and inserts the rows, then builds the 6 indexes |
| SQLite, in memory (since 14a) | 18.1 s | did not run | did not run | the same, in memory |

DuckDB and Postgres are *measured* by their runners on 2026-11-14 (2.475, 10.894, 15.731 and 159.456 s). Step 7's runner didn't record ShilmanDB's or SQLite's load time. Since 14a (the columnar file format) `run_benchmarks.py` records ShilmanDB's load time per table and in total, for both storages. The rows marked "(14a)" or "(since 14a)" are *measured* on 2026-11-17, on the `columnar-format` branch at `96f4625`, by 14a's SF=1 and SF=10 runs: the row store and the all-cores columnar load at SF=1 from `run_benchmarks.py` (`baseline` 16,825 ms, `columnar` 588 ms, 18 loader threads); the 1-thread columnar load from `load_tpch --storage columnar --load-threads 1 --create-indexes false` (3,277 ms); SF=10 from the `columnar` config (4,185 ms); SQLite from `run_sqlite_benchmarks.py`'s printed load lines in the same SF=1 run (19,247 ms on disk, 18,138 ms in memory). The SF=100 column and the index row are *measured* by 14c's runs at `263ce32`. At SF=100, on 2026-11-27 (`bench/results/out_of_core_sf100_load/`): ShilmanDB's columnar load with 18 loader threads (47,887 ms for 786,037,932 rows, `lineitem` 36.2 s, in `load_times_columnar+parallel_sf100.csv`) and its index build (`index_build_ms` 2,014,772 in `run_info_sf100.csv`), then DuckDB (72.654 s) and Postgres (1,720.564 s), each from its runner. The index build at SF=1 (13,410 ms) and SF=10 (158,279 ms) is from 14c's runs on 2026-11-27 (`bench/results/out_of_core_sf1/` and `out_of_core_sf10/`); that SF=10 run's columnar load took 4.4 s (4,388 ms), against 14a's 4.2 s. 14d's SF=10 run (2026-12-01, `bench/results/columnar_switch_sf10/`) loaded in 4.2 s (4,221 ms) and built the indexes in 160.4 s (160,371 ms). From SF=10 to SF=100 ShilmanDB's load grew 10.9×, its index build 12.7×, DuckDB's load 6.7× and Postgres's 10.8× (*inferred*: runs on different days). ShilmanDB, DuckDB and Postgres load the same 7 tables; none of them loads `partsupp`, which the 8 queries don't read. Load times are recorded, not compared: no engine was tuned for loading, and the loads cover different work (Postgres and SQLite build indexes, ShilmanDB's columnar load and DuckDB don't). The two row-store rows are history: 14d removed the row store.

## How to reproduce

You need the Release build with the bench tools, the `.venv` with `requirements.txt` plus `psycopg`, and Postgres 17 (Homebrew's `postgresql@17`; set `PG_BIN` if it lives elsewhere). The commands below are step 7's, as run. In step 7 the SF=10 runs took a long time: the ShilmanDB part alone was about 12 minutes per config (*inferred* from the `baseline` test run's 712.5 s).

**Since 14d** the runner refuses `baseline`, `+index` and `+vectorized` before anything runs, so steps 5 and 6 stop there. For today's engine run step 5 with `--configs columnar+parallel,columnar+parallel_1thread,sqlite_disk,sqlite_memory` (what `--configs all` means now), and at SF=10 the 14d commands above. The last command, `make_charts.py`, still redraws step 7's charts from the CSVs already in `docs/data/`.

```bash
# 1. Build (Release, bench tools on; ML not needed)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSHILMANDB_BUILD_BENCH=ON
cmake --build build

# 2. Python packages
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt "psycopg[binary]==3.3.8"

# 3. TPC-H data at SF=1 and SF=10 (into bench/tpch_data/sf1.0/ and sf10/)
bash bench/tpch/generate_tpch_data.sh 1.0 10

# 4. The baseline Postgres server (port 5434, its own data folder)
bash bench/tpch/pg_baseline_server.sh init
bash bench/tpch/pg_baseline_server.sh start

# 5. SF=1: ShilmanDB, SQLite, DuckDB and Postgres
.venv/bin/python bench/tpch/run_benchmarks.py --sf 1.0 \
    --configs baseline,+index,+vectorized,sqlite_disk,sqlite_memory \
    --duckdb --postgres --output-dir bench/results/baseline_sf1

# 6. SF=10: ShilmanDB, DuckDB and Postgres (no SQLite)
.venv/bin/python bench/tpch/run_benchmarks.py --sf 10 \
    --configs baseline,+index,+vectorized --skip-sqlite \
    --duckdb --postgres --output-dir bench/results/baseline_sf10

bash bench/tpch/pg_baseline_server.sh stop

# 7. Tables and charts: results -> docs/data/*.csv -> docs/images/*.png
#    (the headline chart's flags are in "Reproducing the 8b run" above)
.venv/bin/python bench/charts/export_chart_data.py \
    --baseline-dir-sf1 bench/results/baseline_sf1 \
    --baseline-dir-sf10 bench/results/baseline_sf10
.venv/bin/python bench/charts/make_charts.py
```

Each run writes `latencies.csv`, `correctness.csv` (one PASS / DRIFT / FAIL per cell), `reference_checks.csv` (every check against every reference) and `environment.csv` into its output folder. The runner exits with code 3 if DuckDB or Postgres fails. [bench/charts/export_chart_data.py](../bench/charts/export_chart_data.py) copies only checked times into [docs/data/baseline_sf1.csv](data/baseline_sf1.csv) and [baseline_sf10.csv](data/baseline_sf10.csv). The headline chart's [docs/data/headline_8b.csv](data/headline_8b.csv) keeps a time only where P's answer matches both DuckDB's and Postgres's with no DRIFT, and the two references agree. [bench/charts/make_charts.py](../bench/charts/make_charts.py) reads only `docs/data/`, so the charts can be redrawn from a fresh clone without running anything.
