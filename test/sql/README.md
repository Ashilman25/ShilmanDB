# The SQL harness

Queries with Postgres 17's answers, recorded from a real server and committed. `ParallelSqlFileTest` runs every `.test` file here against ShilmanDB and checks it gives the same rows, or fails with the same SQLSTATE.

## Files

- `<topic>.test`: hand-written cases, one topic a file (`errors.test`: errors a query can reach). The join files: `using_natural.test` (`JOIN ... USING` and `NATURAL JOIN`: merged columns and their errors), `outer_joins.test` (`RIGHT`, `FULL` and `CROSS` joins, chains, and the keyless joins still refused) and `join_order.test` (outer joins simplified by strict terms and reordered: answers that move under a wrong order). The subquery files (12d's PR 3): `subqueries_scalar.test` (scalar subqueries, 21000), `subqueries_in.test` (`IN`, `NOT IN` and its NULL rules, `= ANY`, `<> ALL`), `exists.test` (`EXISTS` and `NOT EXISTS`), `any_all.test` (`ANY`, `SOME`, `ALL` with each comparison), all uncorrelated, and `correlated.test` (correlated subqueries of every shape: keyed joins, grouped derived tables and the COUNT bug, the domain join, outer joins inside, and the refusals still marked `differs 12e` and `differs 12-later`). The window files: `windows.test` (where a window call may stand, over joins, groups, set operations and subqueries, inside correlated subqueries, and what works on its value after), `window_functions.test` (each function over the default frame: ties, NULLs, keys, defaults and types), `window_names.test` (`OVER w`, copies and the `WINDOW` clause) and `window_errors.test` (every refusal, and the calls Postgres answers and ShilmanDB doesn't yet).
- `nan.test`: how two doubles compare in every kind of query (filters, joins on a key and beside one, subqueries, groups, set operations, windows) and sort, over the tables of doubles (below).
- `generated/<topic>.test`: seeded cases from `bench/sql_check/generate.py`, recorded like any file.
- `tpch_q13.test`: TPC-H Q13 in its own text and its inner query, over SF=0.01's TPC-H tables (below).
- `tpch_subqueries.test`: TPC-H's nine queries with subqueries (Q2, Q4, Q11, Q15, Q16, Q17, Q18, Q20, Q21), labelled by tag, over all 8 TPC-H tables. `tpch::SubqueryQueries()` holds the same texts (a test checks it), and `bench/tpch/record_tpch_answers.py` reads them from here to record SQLite's answers for `ParallelTpchSubqueryTest`.
- `tpch_windows.test`: ten window queries over SF=0.01's 7 TPC-H tables, labelled `w01` to `w11` (`w04` waits for written frames), from many small partitions to one of every row; each adds its rows up into one, so a wrong value anywhere moves the answer.
- `tpch_q17_check.test`: Q17's arithmetic over SF=0.01's 7 tables, with parameters some lines pass (`Brand#44` / `WRAP CAN`, and grouped by container), since with its own parameters no line passes at this scale and Q17 answers one NULL.
- `fixtures/`: the tables every case runs over unless its file names others, in the NULL oracle's formats. `schemas.txt` has one line per column (`<table>|<column>|<TYPE>|<nullable 0/1>`); `<table>.tbl` has one line per row, `|` after every field, `\N` for NULL.
- `doubles/`: two more tables in the same formats, for files that name them (below).

## The fixtures

Six tables, at most 40 rows each, so each is one row group.

| Table | Rows | Columns | What it's for |
|---|---:|---|---|
| `t` | 12 | `id` INTEGER NOT NULL, `k` INTEGER, `name` VARCHAR(12), `b` BIGINT, `m` NUMERIC(10,2), `f` DOUBLE, `d` DATE | every type, with a NULL in every nullable column, an empty string, `apple` twice and `Apple` |
| `u` | 10 | `id`, `k` INTEGER, `name` VARCHAR(12), `qty` INTEGER, `price` NUMERIC(8,2), `ship` DATE, all NOT NULL | shares `id`, `k` and `name` with `t` |
| `v` | 10 | `k` INTEGER, `s` VARCHAR(4) | duplicate rows, two all-NULL rows among them |
| `w` | 6 | `k` INTEGER, `s` VARCHAR(4) | overlaps `v`, for set operations |
| `e` | 0 | `k` INTEGER, `s` VARCHAR(4), `id` INTEGER NOT NULL, `b` BIGINT, `m` NUMERIC(10,2), `f` DOUBLE, `d` DATE | empty |
| `p` | 40 | `id` INTEGER NOT NULL, `grp` INTEGER NOT NULL, `amt` NUMERIC(8,2), `tag` VARCHAR(6), `dt` DATE | the biggest: groups, ties in `amt`, a few NULLs |

## The tables of doubles

A file with the line `tables doubles` before its first block runs over the two tables in `doubles/` instead of the fixtures: `x` (14 rows: `id` INTEGER and `g` DOUBLE, NOT NULL; `f` DOUBLE and `k` INTEGER) and `y` (10 rows, the same and `m` NUMERIC(6,2)). About a third of the doubles are NaNs, of both signs, beside both infinities, both zeros and NULLs, since SQL here can't write a NaN. They aren't among the fixtures because the generated files are drawn from every fixture table, so one more would change them all.

## TPC-H's tables

A file with the line `tables tpch_sf0.01` before its first block runs over TPC-H's 7 tables at SF=0.01 (`region`, `nation`, `part`, `supplier`, `customer`, `orders`, `lineitem`; no `partsupp`) from `bench/tpch_data/sf0.01/` instead of the fixtures; make them with `bash bench/tpch/generate_tpch_data.sh`. Each is one row group too (`lineitem` has 60,175 rows). `tables tpch_sf0.01_all` is the same 7 and `partsupp` (8,000 rows), which the benchmark never loads (`tpch::PartsuppDesc()` sits beside `TableDescs()`, not in it); TPC-H's subquery queries need it.

- **ShilmanDB** loads them through its own loader with `bench/tpch/tpch_workload.hpp`'s schemas, as the TPC-H tests do, each set into its own database. Without the data the file's runs skip (CI has it).
- **Postgres** gets them in their own pair of scratch databases (`sql_check_<pid>_tpch` and `sql_check_<pid>_tpch_reversed`; `..._tpch_all` for the 8) with the Postgres baseline's types (`bench/tpch/baseline_common.py`'s `typed_schema` for the 7: `INTEGER` keys, `NUMERIC(15,2)` money, `DATE` dates, `VARCHAR` text; and `partsupp` alike: `INTEGER` keys and quantity, `NUMERIC(15,2)` cost, `VARCHAR` comment), every column NOT NULL as in ShilmanDB. The recorder stops when the data isn't there, and the reversed-order check reverses every TPC-H table's rows too.

A new table set goes in three places: `TABLE_SETS` in `bench/sql_check/sql_file.py`; `DATABASE_SUFFIX` and `read_tables` in `bench/sql_check/record_postgres.py`; and a constant beside `kFixtureTables` / `kTpchTables` in `sql_test_file.hpp`, named in `ReadSqlTestFile`'s check and loaded by `ParallelSqlFileTest`.

## The format

```
# A comment line. Comments and blank lines go between blocks.

query o optional label
SELECT id, name FROM t WHERE id < 4 ORDER BY id
---- 2
1|apple
2|banana
3|cherry

query u
SELECT name FROM t WHERE id IN (9, 10)
---- 1
\E
\N

error 42702 a bare name in two tables
SELECT id FROM t, u

error 22012 numeric division by zero
differs 12a answers: NUMERIC division by zero gives infinity
SELECT m / 0 FROM t
```

- **`tables <name>`**, before the first block (comments and blank lines may come first), names the tables the file runs over: `fixtures` (the default, also when the line is left out), `doubles`, `tpch_sf0.01` or `tpch_sf0.01_all`. A file has at most one.
- **`query o`** compares rows in order (the SQL needs an `ORDER BY` at its outermost level, not only inside brackets); **`query u`** compares them as a multiset.
- **`error <SQLSTATE>`** means Postgres refuses the query with that code, so ShilmanDB must fail with it too. The message isn't compared.
- **A label** after the flags names the case in messages.
- **A block ends** at a blank line or the end of the file. Its SQL can take several lines.
- **`---- <n>`** gives the answer's column count (the recorder writes it on every `query` block), then the **rows** follow, one a line, cells split by `|`, each row exactly `<n>` cells. `\N` is NULL. A row that is one empty string is `\E`, since a blank line would end the block; an empty cell in a wider row is just empty.
- **Cells** are written as 8b's NULL oracle writes them (`format_cell`): booleans as 1 / 0, doubles with 17 significant digits (`nan`, `inf` and `-inf` as words), `NUMERIC` and dates as Postgres prints them.
- **What's compared:** the column count, on every case (even one with no rows), then the rows under the NULL oracle's rule: NULL equals only NULL; text, dates and integers below 2^53 exactly; other numbers within half a unit of the answer's last decimal place or 1e-12 relative, the larger; an infinity equals only itself, and a NaN any NaN.

### `differs`

A `differs <step> <outcome>: <reason>` line right after the first line marks a case where ShilmanDB still answers or fails differently, on purpose, until the roadmap step named closes the gap (`docs/ToDo/00-roadmap.md`). `<outcome>` pins what ShilmanDB does today: the five-character SQLSTATE it refuses the query with, or the word `answers`. The recorded part (rows or code) is always Postgres's.

The test then checks the case **does exactly what the mark pins and still differs**:

- pinned to a code, ShilmanDB must refuse with that code;
- pinned to `answers`, it must answer, and on a `query` block with rows that don't match Postgres's.

Anything else fails and says what changed, such as `now answers; the mark pins 0A000` or `now refuses with 42703; the mark pins answers`. So a step that lands with a wrong answer can't hide behind an old mark, and once the engine matches Postgres the test fails until the mark is removed. An `error` block's mark can't pin the block's own code (that case doesn't differ), and both readers refuse a mark with no outcome or a malformed one. The recorder keeps marks exactly as written.

## Adding cases

1. Write the block's first line and its SQL. For a query, leave out the `---- <n>` line and the rows.
2. Record it, with the baseline Postgres server on port 5434 (start it only for this):
   ```bash
   bash bench/tpch/pg_baseline_server.sh start
   .venv/bin/python bench/sql_check/record_postgres.py test/sql/<topic>.test
   .venv/bin/python bench/sql_check/record_postgres.py --check
   bash bench/tpch/pg_baseline_server.sh stop
   ```
   The recorder loads `fixtures/` (or a file's named tables) into a scratch database (`sql_check_<pid>`, C collation), fills every query block's column count and rows and checks every error block's code. If Postgres refuses a block marked `query`, answers a block marked `error`, or refuses with another code, it stops and names the block; it never changes a block's kind. It then reruns every ordered, paged or `DISTINCT ON` block, and every block with an `OVER` or a `WINDOW` clause, over the fixtures loaded in reverse row order into a second database (`sql_check_<pid>_reversed`, hash aggregates off), and stops when the answer moves: `Stopped: <file>:<line> (<title>): the answer changes when the tables' rows come in reverse order, so its ORDER BY isn't a total order` (or `so its LIMIT or OFFSET picks rows the query doesn't fix`, `so its DISTINCT ON keeps rows the query doesn't fix` or `so its window's order leaves ties that decide the answer`), or `Stopped: <file>:<line> (<title>): over the tables in reverse row order Postgres gave no answer (<error>)` (the `(<title>)` only when the block has one). **A block with an `OVER` or a `WINDOW` clause** also runs over the fixtures in three random row orders, the same ones every time (`sql_check_<pid>_shuffled1` to `3`; loaded only when a file has such a block), and stops the same way (`the answer changes when the tables' rows come in a random order, so ...`): three tied rows have the same middle row backwards, so the reversed run alone misses `nth_value(id, 2)` over them. A window hands its rows on sorted, so no row order of the tables shows a tie in the outermost `ORDER BY`. So a window block that is `query o`, or pages or has a `DISTINCT ON` at its outermost level, runs twice more over the plain fixtures with every output added to that `ORDER BY` as the last keys, rising then falling, and stops when either answer moves (`the answer changes when its outputs break its ORDER BY's ties, so ...`) or when the query can't be written that way. Brackets around the whole query come off first, one with no `ORDER BY` gets one, and `DISTINCT ON`'s list goes before the outputs, so `LIMIT 0` and a `LIMIT` over every row pass. **What the recorder can't see:** a tie that one window's sort hides from another in the same query (`row_number() OVER (ORDER BY k), rank() OVER (ORDER BY id)`), one that an aggregate over the window hides (`max(r)` over `row_number() OVER (ORDER BY k) * id AS r` can come out the same in every order it tries), and a tied `LIMIT`, `DISTINCT ON` or `ORDER BY` below the outermost level over a window. Give those a total order by hand. A window over tied rows needs a tie-breaker in its `ORDER BY`, or a function its ties don't change (`rank`, a `sum`); which tied row ShilmanDB takes first is checked in C++ tests. With no files it records every `test/sql/**/*.test`. `--check` records into temporary copies and must print `0 differences`.
3. Run the test (below). Where ShilmanDB differs on purpose, add a `differs` line with the step that closes it and the outcome the test reports for it today. **Never edit a recorded answer to match ShilmanDB.**

Seeded files: `.venv/bin/python bench/sql_check/generate.py --topic <name> --seed <n> --count <n>` writes `generated/<name>.test` (`--out` writes elsewhere); then record it as above. The topics are `names` (qualified and aliased names, self-joins), `shapes` (one-query shapes: positions, `DISTINCT`, paging, `HAVING` and the like), `queries` (set operations, derived tables, `WITH` and `VALUES`), `subqueries` (`EXISTS`, `IN`, `NOT IN`, scalar, `ANY` and `ALL` subqueries, uncorrelated and correlated, in `WHERE`, an inner join's `ON`, the select list and `HAVING`), `outer_joins` (chains of 3 to 6 items joined by inner, `LEFT`, `RIGHT`, `FULL` and `CROSS` joins, `ON` or `USING`, after comma items, with `WHERE` terms of mixed strictness) and `windows` (one or two window calls, drawn from all 16 functions, over a table, a join or groups, in a derived table filtered on the window, and inside correlated subqueries). Don't edit a generated file by hand; a `differs` mark is the one line added to one, and the generated files hold none today. `subqueries` and `outer_joins` are weighted toward blocks with rows (since 12d's R55: about a fifth of their blocks expect no row), and only `queries`, `subqueries` and `windows` may nest a `(SELECT`.

## Running

```bash
cmake --build build-debug --target parallel_sql_file_test
cd build-debug && ctest --output-on-failure -R ParallelSqlFileTest
```

There is one test per file and setting: `OneThread`, `EighteenThreads`, `Spilled` (18 threads with every breaker spilling everything), and `BuildLeftCapped` / `BuildRightCapped` (spilled, every hash join building its left or right child, its loads capped at 2 build rows so splits and chunked pieces run), named like `Files/ParallelSqlFileTest.MatchesPostgres/errors_Spilled`. A file that calls a window function has a sixth, `OneRowRanges`: 18 threads, its windows cut into pieces and ranges of one row, and some window of the file must have been cut if any answers. The fixtures are one row group each, so a scan runs on one worker at any thread count; spilling reaches the merges.

**A new or removed `.test` file** is picked up by the next `cmake --build`: `test/CMakeLists.txt` lists the files with `file(GLOB_RECURSE ... CONFIGURE_DEPENDS)`, so the build re-runs CMake on its own and rebuilds the test. **Editing a file** needs no build at all, since the test reads it when it runs, except that a file's first window call adds its `OneRowRanges` test at the test's next build.

The reader and the comparisons are in `sql_test_file.hpp`; `SqlTestFileReaderTest` tests them.
