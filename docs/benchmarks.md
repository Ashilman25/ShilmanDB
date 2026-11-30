# Benchmarks

This page has ShilmanDB's query times against SQLite, DuckDB and Postgres. All four ran the same 8 TPC-H queries on one Mac on 2026-11-14. It covers how they were run, every time at SF=1, SF=10 and (since 14c) SF=100, and how to run them again.

The ShilmanDB measured here is the engine as of 2026-11-14: a single-threaded row store. These numbers are the starting point that later work on the engine is compared with. Two later sections add later runs, each with DuckDB and Postgres run again the same day: "14b: the parallel executor" (2026-11-21), a second executor for columnar tables, measured at SF=1 and SF=10; and "14c: out of core" (2026-11-27 to 2026-11-29), the same executor with a memory limit and spilling to disk, measured at SF=10 and SF=100. The engine's design is in [architecture.md](architecture.md).

Numbers are marked by how we know them: *measured* (we ran it), *from docs* (copied from a spec or project notes) or *inferred* (worked out from other numbers). Every time and ratio in the result tables is *measured*: a time is the median of the measured runs, and a ratio divides two of those medians.

## Summary

- **Against SQLite (SF=1):** `+vectorized` beats SQLite on disk on all 8 queries (ratio 0.30-0.98). It beats SQLite in memory on 5 of 8 and is slower on Q3, Q5 and Q6 (1.17-1.37). *measured*
- **Against Postgres:** `+vectorized` is slower than `postgres` (memory settings tuned for this machine, parallel workers on) on all 8 queries: 2.29-14.5× at SF=1 and 2.20-23.6× at SF=10. Step 7's engine didn't meet the goal of being faster than Postgres; the parallel executor does (14b at SF=10, 14c at SF=100, below). Against `postgres_1worker` (one process, like ShilmanDB), it is faster on Q1 at both sizes (0.92, 0.88) and on Q12 at SF=10 (0.85). *measured*
- **Against DuckDB:** `+vectorized` is 24.1-385× slower than `duckdb` at SF=1 and 66.4-1,836× slower at SF=10. Even against `duckdb_1thread` it is 7.59-104× slower at SF=1 and 7.68-208× slower at SF=10. *measured*
- **SF=10:** all three ShilmanDB configs ran at SF=10. Every answer was checked. Q1's sums come out up to 0.25 off because ShilmanDB adds decimals as doubles, so Q1 is a DRIFT result in all three configs (below). *measured*
- **Since 14b (2026-11-21):** the parallel executor on columnar tables, at SF=10 with DuckDB and Postgres run the same day, is faster than `postgres` on all 8 queries (0.029-0.228 of its time) and 2.74-4.85× `duckdb` (geometric mean 3.53), with every answer PASS and no DRIFT. *measured* ([14b: the parallel executor](#14b-the-parallel-executor))
- **Since 14c (2026-11-27 to 2026-11-29):** the same executor with a per-query memory limit, at SF=100 (an 80.9 GB file on a 64 GiB machine) with DuckDB and Postgres run the same day, is faster than `postgres` on all 8 queries (0.0038-0.0216 of its time) and 0.86-2.34× `duckdb` (geometric mean 1.69; faster than DuckDB on Q19), in under 21 GiB of memory, with every answer PASS and no DRIFT. At SF=10 it is now 1.99-2.63× `duckdb` (2.36). Under a 256 MiB limit five queries spill 1.2-36.3 GB each to disk and take 1.94-41.8× as long (one timed run each), with answers byte-identical to the unspilled ones. *measured* ([14c: out of core](#14c-out-of-core))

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

All *measured*, recorded by the runner in [docs/data/environment_sf1.csv](data/environment_sf1.csv) and [environment_sf10.csv](data/environment_sf10.csv). The thread count is from DuckDB's own settings at run time.

### Engines and configs

| Engine | Config | What it is | Indexes |
|---|---|---|---|
| ShilmanDB | `baseline` | tuple-at-a-time, LRU buffer pool | none |
| ShilmanDB | `+index` | `baseline` plus indexes | 8 |
| ShilmanDB | `+vectorized` | `+index`, run in vectorized mode | 8 |
| SQLite | `sqlite_disk`, `sqlite_memory` | a database file on disk, and one in memory | 6 |
| DuckDB | `duckdb` | defaults, all cores | none |
| DuckDB | `duckdb_1thread` | `SET threads = 1` | none |
| Postgres | `postgres` | the settings below, parallel workers on | 8, then `VACUUM (ANALYZE)` |
| Postgres | `postgres_1worker` | `SET max_parallel_workers_per_gather = 0` | 8, then `VACUUM (ANALYZE)` |

DuckDB and Postgres keep their data in a file on disk, like `sqlite_disk`. ShilmanDB's buffer pool is 2,048 pages (16 MiB) at SF=1 and 8,192 pages (64 MiB) at SF=10. The tables take 144,032 and 1,439,816 pages of 8 KB, so most of its page reads come from the operating system's file cache (*inferred*).

**Which config is the headline:** `+vectorized` against `postgres`, with `duckdb` beside it. `postgres` is Postgres as a DBA would set it up on this machine, and the "faster than Postgres" goal is judged against it. The 1-thread and 1-worker configs compare engine against engine with today's single-threaded ShilmanDB.

### Indexes: each engine as its own users would run it

- **ShilmanDB `+index` and `+vectorized`** build 8 B+tree indexes: `orders(o_custkey)`, `lineitem(l_orderkey)`, `customer(c_custkey)`, `supplier(s_nationkey)`, `nation(n_nationkey)`, `lineitem(l_shipdate)`, `orders(o_orderdate)` and `part(p_partkey)`.
- **Postgres** gets the same 8, then `VACUUM (ANALYZE)`. A DBA runs that after a bulk load. It also gathers statistics and lets Postgres use index-only scans.
- **DuckDB** gets none. Its indexes serve point lookups and constraints, and its scans skip data with per-block min/max values instead.
- **SQLite** keeps the 6 indexes it has always had in this project (the 8 above without the two date indexes). That way its times can be compared with earlier SQLite numbers.

With indexes, ShilmanDB reads Q14's `lineitem` rows through the `l_shipdate` index, and Q10's `orders` rows through the `o_orderdate` index (*from docs*: the planner's scan-cost tests). That is most likely why Q14 is about 4× faster in `+index` than in `baseline` (*inferred*).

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

The 7 tables have the columns in [bench/tpch/tpch_workload.hpp](../bench/tpch/tpch_workload.hpp). DuckDB and Postgres declare decimal columns as `DECIMAL(15,2)`, which Postgres stores as `NUMERIC(15,2)`. That is the TPC-H spec's type and what a user would declare. The other columns are `INTEGER`, `VARCHAR` and, for the four date columns, `DATE`. ShilmanDB and SQLite store decimals as doubles, so their sums can differ from DuckDB's and Postgres's exact ones in the last digits.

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
- **Up to SF=1, SQLite** is the reference for every other engine. All 56 checks at SF=1 (7 configs × 8 queries) PASS. *measured*
- **At SF=10, SQLite doesn't run.** DuckDB and Postgres are checked against each other, and every ShilmanDB config is checked against both. A cell shows the worse of its results. *measured*

## Results at SF=1

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/latency-dark.png">
  <img src="images/latency-light.png" alt="Median query time for the 8 TPC-H queries on a log scale, at SF=1 and SF=10. DuckDB is fastest on every query, then Postgres; ShilmanDB and SQLite are slowest, with ShilmanDB mostly ahead of SQLite on disk at SF=1.">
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

The cause is how ShilmanDB adds decimals. It adds them as doubles, while DuckDB and Postgres add them exactly. A double keeps about 16 significant digits (*from docs*, the IEEE 754 standard), so a sum near 1e12, built from 29,144,351 rows (*measured*, from the result file), drifts by up to 25 cents along the way. The answer is still right to 12 significant digits. The fix has two parts: exact decimal storage in 14a (the columnar file format), and exact decimal arithmetic in the operators, so `SUM` and `AVG` stay exact (12a, SQL types). Every other cell at SF=10 is PASS, and DuckDB and Postgres PASS against each other on all 8 queries.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/vectorized-dark.png">
  <img src="images/vectorized-light.png" alt="Bars of +vectorized time divided by +index time per query, at SF=1 and SF=10. Six queries sit between 0.58 and 0.87; Q14 is about 1.0 and Q19 just above 1.0.">
</picture>

`+vectorized` ÷ `+index` (below 1 = vectorized is faster), *measured*:

| | Q1 | Q3 | Q5 | Q6 | Q10 | Q12 | Q14 | Q19 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SF=1 | 0.78 | 0.70 | 0.86 | 0.59 | 0.74 | 0.69 | 1.00 | 1.03 |
| SF=10 | 0.74 | 0.69 | 0.87 | 0.58 | 0.76 | 0.67 | 0.97 | 1.02 |

The vectorized path runs scans, filters, projections and aggregates a batch of rows at a time. Index scans, joins, sorts and limits still run one row at a time. Q14 reads `lineitem` through an index scan in both configs (*from docs*, the planner's scan-cost tests), which most likely explains why it gains nothing (*inferred*). Q19 most likely gains nothing because its time is in the join (*inferred*). The other six gain 13-42%.

## Where the gap comes from

These reasons are *inferred*, from how the engines are built. They were not profiled here.

- **Against DuckDB:** DuckDB stores columns, compressed, and reads only the columns a query uses. It runs tight loops that use the CPU's vector instructions, and it uses every core. Step 7's ShilmanDB read whole rows, on one thread, through a buffer pool. Cores are not the whole story: `duckdb_1thread` is still 7.59-104× faster than `+vectorized` at SF=1 (*measured*).
- **Against Postgres:** Postgres's parallel workers make 6 of the 8 queries 2.27-3.48× faster, and Q6 and Q14 1.27× and 1.16× (*measured*, `postgres_1worker` ÷ `postgres` at SF=1). Single process against single process, `+vectorized` takes 0.92-5.59× Postgres's time at SF=1.
- **Q19** is ShilmanDB's worst query against both engines. It joins `lineitem` and `part`, then checks a three-branch `OR` on every joined row. Its time also grows fastest with scale (16× from SF=1 to SF=10).

The steps meant to close the gap:
- **14a:** a columnar file format, with exact decimal storage.
- **14b:** a parallel vectorized executor, target SF=10 (built and measured: at SF=10 faster than `postgres` and 2.74-4.85× `duckdb` on all 8 queries; see the 14b section below).
- **14c:** out-of-core execution, target SF=100 (built and measured: at SF=100 faster than `postgres` and 0.86-2.34× `duckdb` on all 8 queries; see the 14c section below).

## 14b: the parallel executor

14b adds a second executor to ShilmanDB, for columnar tables (the format 14a added). It keeps each column as a typed vector from the scan to the result, compiles filters into loops over those vectors, decodes a column only for the rows earlier filters kept, adds decimals exactly in 128-bit integers, and splits each table into row groups of 65,536 rows that worker threads take one at a time. Today's executors stay as they are.

### What is run

| Engine | Config | What it is | Indexes |
|---|---|---|---|
| ShilmanDB | `columnar+parallel` | the parallel executor on columnar tables, every core (18 threads here) | 8 |
| ShilmanDB | `columnar+parallel_1thread` | the same on one thread | 8 |
| ShilmanDB | `columnar+parallel_<N>thread` | the same on N threads (the sweep: 2, 4, 6, 12) | 8 |
| ShilmanDB | `columnar+vectorized` | 14a's columnar tables under the vectorized executor, the control | 8 |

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
- **Answers:** the 6 parallel configs (1, 2, 4, 6, 12 and 18 threads) PASS 48 of 48 against DuckDB and 48 of 48 against Postgres, with no DRIFT. Step 7's Q1 DRIFT is gone, because the parallel executor adds decimals exactly. `columnar+vectorized`, which still adds them as doubles, keeps Q1's DRIFT (max abs 0.25, max rel 2.24e-13), as in step 7. The parallel answer files are byte-identical at every thread count (`cmp`).
- **Against the older executor:** P takes 0.0017-0.033 of `columnar+vectorized`'s time in the same run (31-582× faster).
- **A slower day:** this run's `duckdb` took 1.07-1.17× its step 7 times at SF=10 and `postgres` 1.02-1.54× (ratios *inferred*, across days). Both sides of each bar ratio ran the same day.

### Reproducing the 14b runs

As run on 2026-11-21, after the build and data steps in "How to reproduce" below. The SF=10 run reads no SQLite and writes no `correctness.csv`; `compare_results.py` prints its answer checks.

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
- **The weak spot:** with 112 MiB to share here, spilling cost 1.04-41.8× (one timed run each). With almost none (every thread at its 8 MiB and nothing to share) it is still correct but far slower: at SF=1 with exactly 18 × 8 MiB, Q5 took 16,573 ms against 11.3 ms unspilled (*measured* 2026-11-27, `bench/results/out_of_core_sf1/`). Why the shared room matters more than the share of the data that fits is *inferred*: it is handed out in 4 MiB pieces to whichever thread asks, and a thread whose work has filled its own 8 MiB needs pieces to keep its spill buffers (each writer's 64 buffers of 64 KiB, 4 MiB) and its state. 112 MiB is 28 pieces for 18 threads. With nothing to share no thread gets one, so the aggregate writes its table out again on every batch it can't grow for, and the join's writers flush tiny blocks. This slow path was fixed afterwards on the `columnar-switch` branch (2026-11-30), by writing spills in whole blocks and keeping small finished work in memory: at SF=1 with exactly 18 × 8 MiB, 7 of 8 queries now take about their unspilled time and Q10 2.5-2.7× (it still spills 58 MB), at SF=10 with 16 MiB to share Q5 runs in 0.68 s instead of 161.6 s, and with 32 or 64 MiB to share SF=10 is about as fast as before the change or faster (*measured*, `bench/results/tight_budget/`). With 112 MiB to share at SF=100, the 8 queries took 62.1 s instead of 96.8 s, every answer the same, though Q3 is about 12% slower in one run (*measured*, `bench/results/tight_budget_sf100_fix/`).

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

DuckDB and Postgres are *measured* by their runners on 2026-11-14 (2.475, 10.894, 15.731 and 159.456 s). Step 7's runner didn't record ShilmanDB's or SQLite's load time. Since 14a (the columnar file format) `run_benchmarks.py` records ShilmanDB's load time per table and in total, for both storages. The rows marked "(14a)" or "(since 14a)" are *measured* on 2026-11-17, on the `columnar-format` branch at `96f4625`, by 14a's SF=1 and SF=10 runs: the row store and the all-cores columnar load at SF=1 from `run_benchmarks.py` (`baseline` 16,825 ms, `columnar` 588 ms, 18 loader threads); the 1-thread columnar load from `load_tpch --storage columnar --load-threads 1 --create-indexes false` (3,277 ms); SF=10 from the `columnar` config (4,185 ms); SQLite from `run_sqlite_benchmarks.py`'s printed load lines in the same SF=1 run (19,247 ms on disk, 18,138 ms in memory). The SF=100 column and the index row are *measured* by 14c's runs at `263ce32`. At SF=100, on 2026-11-27 (`bench/results/out_of_core_sf100_load/`): ShilmanDB's columnar load with 18 loader threads (47,887 ms for 786,037,932 rows, `lineitem` 36.2 s, in `load_times_columnar+parallel_sf100.csv`) and its index build (`index_build_ms` 2,014,772 in `run_info_sf100.csv`), then DuckDB (72.654 s) and Postgres (1,720.564 s), each from its runner. The index build at SF=1 (13,410 ms) and SF=10 (158,279 ms) is from 14c's runs on 2026-11-27 (`bench/results/out_of_core_sf1/` and `out_of_core_sf10/`); that SF=10 run's columnar load took 4.4 s (4,388 ms), against 14a's 4.2 s. From SF=10 to SF=100 ShilmanDB's load grew 10.9×, its index build 12.7×, DuckDB's load 6.7× and Postgres's 10.8× (*inferred*: runs on different days). ShilmanDB, DuckDB and Postgres load the same 7 tables; none of them loads `partsupp`, which the 8 queries don't read. Load times are recorded, not compared: no engine was tuned for loading, and the loads cover different work (Postgres and SQLite build indexes, ShilmanDB's columnar load and DuckDB don't).

## How to reproduce

You need the Release build with the bench tools, the `.venv` with `requirements.txt` plus `psycopg`, and Postgres 17 (Homebrew's `postgresql@17`; set `PG_BIN` if it lives elsewhere). The SF=10 runs take a long time: the ShilmanDB part alone was about 12 minutes per config here (*inferred* from the `baseline` test run's 712.5 s).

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
.venv/bin/python bench/charts/export_chart_data.py \
    --baseline-dir-sf1 bench/results/baseline_sf1 \
    --baseline-dir-sf10 bench/results/baseline_sf10
.venv/bin/python bench/charts/make_charts.py
```

Each run writes `latencies.csv`, `correctness.csv` (one PASS / DRIFT / FAIL per cell), `reference_checks.csv` (every check against every reference) and `environment.csv` into its output folder. The runner exits with code 3 if DuckDB or Postgres fails. [bench/charts/export_chart_data.py](../bench/charts/export_chart_data.py) copies only checked times into [docs/data/baseline_sf1.csv](data/baseline_sf1.csv) and [baseline_sf10.csv](data/baseline_sf10.csv). [bench/charts/make_charts.py](../bench/charts/make_charts.py) reads only `docs/data/`, so the charts can be redrawn from a fresh clone without running anything.
