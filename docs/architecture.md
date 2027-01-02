# ShilmanDB Architecture

ShilmanDB is a relational database engine written from scratch in C++17. This page explains how it is built today: the path a query takes, what each layer does, the columnar storage, the parallel executor, the buffer pool and its eviction policies, the planner, and the two learned components. The code under `src/` is the final word; if this page and the code disagree, the code is right.

Until 14d (2026-12-01) the engine also had a row store and two older executors (one row at a time, and a vectorized one), beside the columnar core. They are gone: every table is columnar and every query runs in the parallel executor. A frozen copy of the old row-at-a-time executor lives under `test/reference/`, used only by tests as a second answer to check against.

Numbers on this page are marked by how we know them: *measured* (we ran it on this engine, an Apple M5 Max), *from docs* (copied from project notes), or *inferred* (worked out from other numbers). Constants that are simply set in the code (page size, batch size, the 1.5× fallback) are not marked.

## Data Flow

A query takes this path through the engine:

```
  "SELECT l_returnflag, SUM(l_extendedprice) FROM lineitem GROUP BY l_returnflag"
      |
      v
  +-------------------+
  |  Lexer + Parser   |  Hand-written lexer and recursive descent parser
  |   (src/parser/)   |  -> QueryStatement (AST)
  +-------------------+
      |
      v
  +-------------------+     +------------------------------------+
  |      Planner      |---->| JoinOrderOptimizer (classical)     |
  |  (src/planner/)   |     | LearnedJoinOptimizer (ML, opt-in)  |
  |                   |---->| IndexSelector + ColumnarScanCosts  |
  +-------------------+     | BindPlan, AssignReadColumns        |
      |                     +------------------------------------+
      |  physical plan tree: scans -> filters -> joins -> aggregate
      |  -> HAVING filter -> windows -> projection -> DISTINCT -> sort
      |  -> DISTINCT ON -> limit / offset
      v
  +---------------------+
  |  Parallel executor  |  CompilePlan cuts the plan into pipelines;
  |  (src/executor/     |  worker threads run each one a row group
  |   parallel/)        |  at a time, in batches of up to 2,048 rows
  +---------------------+
      |  scans read column chunks
      v
  +---------------------+
  |   ColumnarTable     |  Row groups, column chunks, encodings
  | (src/storage/       |
  |  columnar/)         |
  +---------------------+
      |
      v
  +-------------------+     +------------------------------------+
  | BufferPoolManager |---->| EvictionPolicy                     |
  |   (src/buffer/)   |     | LRU (default), CLOCK, LRU-2, ARC,  |
  +-------------------+     | LIRS; learned V1 / V2 (ML, opt-in) |
      |                     +------------------------------------+
      v
  +-------------------+
  |    DiskManager    |  8 KB pages, pread / pwrite on one file
  |  (src/storage/)   |
  +-------------------+
      |
      v
    [file]  two header pages, the catalog, column chunks, B+tree pages
```

Each layer only depends on the layers below it. The `Database` class in `src/engine/` wires them together.

## Layers at a Glance

| Layer | Folder | Main classes | Job |
|---|---|---|---|
| Storage | `src/storage/` | `DiskManager`, `Page`, `ColumnarFile`, `ColumnarTable`, `BulkLoad` | Pages on disk; tables stored column by column in one file with their catalog |
| Buffer | `src/buffer/` | `BufferPoolManager`, `EvictionPolicy` and its seven policies | Keeps pages in memory, picks which page to drop, safe across threads while a query runs |
| Index | `src/index/` | `BTreeIndex`, `BTreeInternalPage`, `BTreeLeafPage` | B+tree for point and range lookups |
| Catalog | `src/catalog/` | `Catalog`, `Schema`, `TableStats` | Tables, indexes, column statistics, saved in the file |
| Types | `src/types/` | `Value`, `Tuple`, `ColumnType` | Values, result rows, storage types |
| Parser | `src/parser/` | `Lexer`, `Parser`, AST nodes | SQL text to a syntax tree |
| Planner | `src/planner/` | `Planner`, `JoinOrderOptimizer`, `CostModel`, `IndexSelector`, `BindPlan` | Syntax tree to a physical plan |
| Executor | `src/executor/parallel/` | `CompilePlan`, `RunPipeline`, `WorkerPool`, sources, operators, sinks, `MemoryBudget` | Runs the plan on worker threads, spilling to disk past a memory limit |
| Engine | `src/engine/` | `Database` | The front door: `ExecuteSQL`, `LoadTable` |

## Storage (`src/storage/`)

**DiskManager** reads and writes fixed 8 KB pages by page id, with `pread` / `pwrite` on one file. New pages are handed out in order. `ReadPages` reads a run of adjacent pages in one `preadv` call. It also has three tools for benchmarking:

- `GetReadStats()`: how many reads succeeded and how long they took (always on).
- `SetReadPenalty(us)`: makes every read last at least this long, to stand in for slower storage.
- `SetDirectIO(true)`: skips the operating system's file cache (macOS `F_NOCACHE`; throws elsewhere).

**Page** is one 8 KB frame in memory with its page id, pin count and dirty flag.

**The B+tree page header.** `slotted_page.*` keeps the 16-byte `PageHeader` every B+tree page starts with (`SlottedPage::Init`, `GetHeader`). It is all that is left of the row store's slotted page, byte for byte as before, so index pages on disk didn't change.

### Columnar storage (`src/storage/columnar/`)

Every table is stored column by column, so a query reads only the columns it uses: TPC-H Q6 reads 4 of `lineitem`'s 16 columns.

- **Row groups and chunks.** A table is cut into row groups of 65,536 rows (`kRowGroupSize`; the last may be short). One column of one row group is a **chunk**: a run of 8 KB pages, each with a 32-byte `ColumnarPageHeader` and a CRC32C checksum, checked once per read from disk.
- **Encodings.** Each chunk is written in the smallest of four encodings (`Encoding`): `CONSTANT` (one value for the whole chunk, no pages), `PLAIN`, `BITPACK` (integers in the fewest bits) and `DICTIONARY` (each distinct string once, then a small code per row). Each can decode one value without reading the ones before it, and packed codes and integers are unpacked eight at a time.
- **Zone maps.** Each chunk keeps its column's min and max (`ChunkMeta`), so a scan skips a row group its filter can't match.
- **Types.** Ten storage types (`ColumnType`: `BOOLEAN`, `SMALLINT`, `INTEGER`, `BIGINT`, `NUMERIC`, `DOUBLE`, `DATE`, `TIMESTAMP`, `VARCHAR`, `TEXT`), with a NULL count per chunk. Queries see the five `TypeId`s (below): `NUMERIC` and `DOUBLE` as `DECIMAL` (exact inside the executor), `TIMESTAMP` as text, `BOOLEAN` as 1 / 0. TPC-H's money columns are `NUMERIC(15,2)`.
- **Big values.** A string over 8,155 bytes (`kMaxValueBytes`) goes on big-value pages after its chunk's data pages, up to 1 GiB (`kMaxBigValueBytes`).

**The file.** One file holds everything: two superblocks (pages 0 and 1), the catalog, the chunks and the B+tree pages.

- `ColumnarFile` opens it. The valid superblock (magic, a format version this build reads, a CRC32C) with the higher generation wins, its catalog pages are checked, and pages past its last commit are cut off. A file this build can't read (another program's, a newer format, a damaged header) is refused with a clear message, and nothing is written.
- The format version is 2 (`kFormatVersion`); a version 1 file still opens and becomes version 2 at its next commit.
- **Commits are atomic.** A load writes its data pages, then the catalog on fresh pages, syncs, then writes the other superblock with the next generation and syncs again. A crash at any point leaves the last committed version.

**ColumnarTable** reads through the buffer pool: `ReadRows` and `ReadCodes` (dictionary codes) fill a batch for one column of one row group, pinning up to 64 pages at once (`kPinBatch`); `ReadValue` reads one value by its row position.

**BulkLoad** (`bulk_loader.hpp`) loads a delimited file (such as TPC-H `.tbl`) in parallel: one reader and up to 256 workers that encode chunks and write them through the disk manager, never the pool. Their work is merged in file order, so the rows, stats and indexes are the same at any thread count. `HyperLogLog` gives each column's distinct count while loading.

## Buffer Pool (`src/buffer/`)

Every layer above storage reaches pages only through the `BufferPoolManager`. The bulk loader is the one exception: it writes new chunks straight through the disk manager.

**BufferPoolManager** holds a fixed number of frames (1,024 by default, 8 MB).

- `FetchPage(page_id)` returns a pinned page, from memory or from disk; `FetchPages` / `UnpinPages` pin and unpin a run of pages in one call.
- `NewPage(&page_id)` allocates and pins a new page.
- `UnpinPage(page_id, is_dirty)` drops a pin. The dirty flag only goes from clean to dirty: unpinning with `false` never clears it.
- `FlushPage`, `FlushAllPages` write dirty pages out.
- `DropAllPages()` writes out dirty pages, empties the pool and resets the policy, like a restart with an empty cache. It throws if any page is still pinned. Benchmarks call it before each workload run so every policy starts cold.

A page with a pin count above zero is never evicted.

### Concurrent mode

A query running on 2 or more workers turns the pool's concurrent mode on while they run (`SetConcurrent`), and off when they finish. With it off, every method runs its plain single-thread body, so a one-thread query pays nothing for it. With it on:

- One mutex (the latch) guards the page table, frames, pins, the policy and the counters. A miss makes its policy calls (`Evict`, `RecordAccess`, `SetEvictable`) in one hold, then reads the page outside the latch, on a frame marked as loading.
- The misses in a run of adjacent pages are read with one `DiskManager::ReadPages` call.
- A waiter tries the latch up to 32 times, yielding between tries, before it blocks; `GetLatchWaitTime()` adds up the workers' waits.

The latch is what still limits scaling past about 6-8 threads: at SF=1 it takes 6.6-33.3% of worker time at 18 threads (*measured*).

### Eviction policies

`EvictionPolicy` is an abstract interface. The buffer pool tells it about accesses (`RecordAccess`), pins and unpins (`SetEvictable`), and asks it for a victim (`Evict`). `Reset()` makes it forget everything.

| Policy | Class | Idea | Notes |
|---|---|---|---|
| LRU (default) | `LRUEvictionPolicy` | Evict the page used longest ago | A list plus a per-frame array, O(1) per call |
| CLOCK | `ClockEvictionPolicy` | A hand sweeps the frames; a page with its bit set gets a second chance | Cheap approximation of LRU |
| LRU-2 | `Lru2EvictionPolicy` | Evict the page whose second-to-last use is oldest | Kept in a `std::map`, so it costs more time per access |
| ARC | `ArcEvictionPolicy` | Balances "seen once" against "seen again" pages, with ghost lists of recently evicted pages | Needs the incoming page id in `Evict(page)` |
| LIRS | `LirsEvictionPolicy` | Keeps pages with short reuse distance; the rest share a small queue (about 1% of the pool) | Needs at least 2 frames |
| Learned V1 | `LearnedEvictionPolicy` | A model over a window of the last 64 page accesses | ML build only, for comparison |
| Learned V2 | `LearnedEvictionPolicyV2` | A model over 4 features per frame | ML build only |

**Picking a policy.** `EvictionPolicyKind` names them (`LRU`, `CLOCK`, `LRU2`, `ARC`, `LIRS`, `LEARNED_V1`, `LEARNED_V2`). `MakeEvictionPolicy(kind, pool_size, model_path)` builds one; a learned kind needs an ML build and a model path, or it throws `DatabaseException`. `ParseEvictionPolicyKind` turns `"lru"`, `"clock"`, `"lru2"`, `"arc"`, `"lirs"`, `"learned-v1"` or `"learned-v2"` into a kind. The benchmark loader exposes this as `load_tpch --eviction-policy`. Every policy also runs under the latch in concurrent mode.

### Access types and the visit window

A reader can fetch the same page many times in a row (the B+tree iterator pins its page on every call; the old row store's scan pinned its page several times for every row). If every one of those fetches counted as a "use", frequency-based policies like LRU-2 and ARC would think every scanned page was hot. So the buffer pool works out an `AccessType` for each fetch and gives it to the classical policies (those whose `UsesAccessTypes()` returns true):

| Type | When | What policies do |
|---|---|---|
| `NEW_USE` | A miss, a new page, or a return to a page after more than `kVisitWindow` (64) page changes | Counts as a real use |
| `TOUCH` | A return to a resident page within 64 page changes | Same visit: refreshes recency but is not a second use |
| `REPEAT` | The same page as the fetch just before | Ignored |

LRU and the learned policies keep the older interface and get every fetch as a plain access.

### Stats: compare misses, not the raw hit rate

The pool counts hits, misses and **visits** (a run of fetches to one page, with the same 64-page-change window). Two numbers are worth comparing:

- **Misses**, from `GetMissCount()`.
- **The page-level hit rate**: `1 - misses / visits`.

**Never compare the fetch-level hit rate** (`hits / (hits + misses)`). On the row store a page got about 160 fetches, and the fetch-level rate came out near 0.994 for every configuration (*measured*), so it hid every difference. A single TPC-H query had no page reuse at all there: its page hit rate was 0.0000 (*measured*). Repeated workloads (the loader's `stream`, `lookup` and `mixed`) are where policies can differ. With more than one worker the page order, and so the misses, change from run to run; a one-thread query repeats them.

Two more benchmarking tools sit in the pool, both off by default: `SetPolicyTiming(true)` wraps the policy in a `TimedEvictionPolicy` that times every call, and `EnableTracing(path)` writes a `timestamp,page_id` line for every fetch (the timestamp is the fetch number) so a trace can be replayed in a simulator.

A miss served from the OS file cache costs about 0.56 µs (*measured*), so on cached data eviction barely moves wall-clock time. To see what eviction is worth on slower storage, run with a read penalty or direct I/O (above).

## Index (`src/index/`)

**BTreeIndex** is a B+tree over one fixed-size key column (INTEGER, BIGINT, DECIMAL or DATE). An entry is a key and a `RID`; for a columnar table the `RID` holds a row position, the row group as the page and the offset as the slot (`ToRid`, `FromRid`).

- `Insert(key, rid)`, `Delete(key, rid)`, `PointLookup(key)` (returns every RID for the key).
- `Begin()` and `Begin(low_key)` start full and range scans. The iterator yields `(key, RID)` pairs and walks the linked leaves, pinning and unpinning the leaf on every call.
- `ForEachEntry(from, fn)` walks entries in key order with one pin per leaf; `SplitKeys(low, high, pieces)` cuts a key range into pieces of about equal leaves, so the parallel index scan can walk them on several threads.
- Duplicate keys can span a leaf split. Reads descend with `LookupLeftmost` (the first separator `>= key`), so a key's first entry is always found; inserts descend with `Lookup`.

`BTreeInternalPage` and `BTreeLeafPage` work on raw page buffers, with binary search inside a page.

## Catalog (`src/catalog/`)

**Catalog** holds tables (`TableInfo`: schema, stats, the table's `ColumnarTable` and its id in the file) and indexes (`IndexInfo`). It is saved in the file: when a `Database` opens a file, `RestoreFromFile` brings back every table and index.

- `LoadColumnarTable` loads a table and commits it. Loading a table that already exists with the same columns replaces it atomically, its indexes rebuilt in the same commit.
- `CreateIndex` builds a B+tree in row order and commits it.
- `CreateTable` registers a table with no storage behind it. It can be planned (`ExplainJoinOrder`), but every read throws `table '<name>' was created but never loaded` (a query whose `WHERE` folds to false reads nothing, so it answers empty), and loading over its name is refused.

**TableStats** is what the planner estimates with. The loader writes it into the file with the table:

- `row_count`
- `page_count`: the table's chunk pages
- `distinct_counts`: per column, from HyperLogLog
- `min_max`: smallest and largest value of each INTEGER, BIGINT, DECIMAL and DATE column

`UpdateTableStats` changes nothing: stats stay as loaded (or as a test set them).

**Schema** lists columns (name, type, nullable flag) and finds a column by name.

## Types (`src/types/`)

**Value** is a tagged union: INTEGER (int32), BIGINT (int64), DECIMAL (double), VARCHAR (string), DATE (int32 days). Arithmetic and comparisons promote by rank, INTEGER → BIGINT → DECIMAL (`CommonType`). `CastTo` only widens (narrowing throws); `WidenTo` widens when it can and otherwise returns the value unchanged.

**Tuple** is the row format of query results: the fixed-size part first, then each string, reached by an offset from the row start. It is built from values with `Tuple(values, schema)`, and `GetValue(schema, i)` decodes one column.

**ColumnType** is a column's storage type in the file (the ten above, with a `NUMERIC`'s precision and scale and a `VARCHAR`'s length).

## Parser (`src/parser/`)

A hand-written lexer and a recursive descent parser turn a `SELECT` into a `SelectStatement`: `DISTINCT` or `DISTINCT ON (...)`, the select list (expressions, aliases, `*` and `t.*`), `FROM` tables (or none, as in `SELECT 1`), joins (`INNER`, `LEFT`, `RIGHT`, `FULL` and `CROSS`, with `ON`, `USING (...)` or `NATURAL`), `WHERE`, `GROUP BY`, `HAVING`, `WINDOW`, `ORDER BY` (with `NULLS FIRST` / `NULLS LAST`), and `LIMIT` / `OFFSET` / `FETCH FIRST n ROWS ONLY`, whose counts are expressions.

As in Postgres, some keywords are reserved and can never be a name (`DISTINCT`, `OFFSET`, `FETCH`, `ALL`, `TRUE`, `FALSE`, `WINDOW`, besides `SELECT`, `FROM` and the like), while others still work as names (`FIRST`, `LAST`, `NEXT`, `ROW`, `ROWS`, `ONLY`, `TIES`, `NULLS`). Comparisons don't chain (`a = b = c` is a syntax error), and a bare `*` stands only as a whole select item or in `COUNT(*)`.

Expressions are `ColumnRef`, `Literal`, `BinaryOp` (comparisons, `AND`/`OR`, arithmetic, `LIKE`), `UnaryOp` (`NOT`, negation), `NullTest` (`IS [NOT] NULL`), `Aggregate` (COUNT, SUM, AVG, MIN, MAX, each also over `DISTINCT x`), `WindowCall` (a window function or an aggregate with `OVER`), `StarExpr` and `CaseExpression`; the `NULL` literal is a `Literal` holding a NULL value, and `TRUE` / `FALSE` are the integers 1 and 0 (until a real boolean type). `NOT` binds below comparisons and `IS NULL`, as in Postgres, so `NOT a = 1` means `NOT (a = 1)`. `BETWEEN`, `IN` and `LIKE` bind tighter than comparisons, also as in Postgres, so `x BETWEEN 1 AND 2 = y` means `(x BETWEEN 1 AND 2) = y`. `BETWEEN` is rewritten to `>= AND <=` and `IN (...)` to a chain of `=` joined by `OR`. The negated forms work too: `NOT BETWEEN` and `NOT LIKE` wrap the same expression in `NOT`, and `NOT IN (...)` becomes a chain of `<>` joined by `AND`. `DATE 'YYYY-MM-DD'` becomes a date literal. Every node has `Clone()`. A syntax error is a `ParseException`, which names the line and column and carries SQLSTATE 42601 (see Engine, below).

`Parser::ParseQuery()` reads a whole query, a `QueryStatement`: an optional `WITH` list (`WITH c AS [[NOT] MATERIALIZED] (...)`), a body, and an outer `ORDER BY` / `LIMIT` / `OFFSET` / `FETCH`. The body is a `SELECT`, a `VALUES` list or a set operation (`UNION`, `INTERSECT` or `EXCEPT`, each with `ALL` or not; `INTERSECT` binds tighter than the other two, which run left to right). A branch in brackets may carry its own `ORDER BY` and `LIMIT`; a bare one can't. A `FROM` item is a table, a query in brackets (a derived table) or a `VALUES` list, each with an optional alias and column aliases (`(SELECT ...) AS x (a, b)`). `WITH`, `UNION`, `INTERSECT` and `EXCEPT` are reserved; `RECURSIVE`, `MATERIALIZED` and `VALUES` still work as names. A `TableRef` holding a query copies it deeply (`ClonePtr`), and every query node has a deep `Clone()`. `Parser::Parse()` still returns a `SelectStatement` for a single `SELECT` and refuses the rest with SQLSTATE 0A000. `WITH RECURSIVE` is refused with 0A000. A subquery where a value goes is a `SubqueryExpr` (a scalar `(SELECT ...)`, `EXISTS (...)`, `x [NOT] IN (...)`, `x op ANY / SOME / ALL (...)`; `NOT EXISTS` and `NOT IN` are `NOT` over it); a subquery in `LIMIT`, `OFFSET`, `FETCH`, `GROUP BY` or an outer join's `ON`, and a row constructor such as `(a, b) IN (...)`, are refused with 0A000. `Parser::Parse()` refuses every subquery, so the test reference's frozen planner never sees one, and it refuses window functions for the same reason.

SQL is read-only: tables come in through `Database::LoadTable`, not `CREATE` or `INSERT`.

## Planner (`src/planner/`)

`Planner::Plan` takes the statement by value and moves its expressions into plan nodes. The plan is built bottom up:

```
scan (SeqScan or IndexScan) per table
  -> Filter (that table's own WHERE conditions)
  -> join tree (hash or nested loop joins, with filters for non-equality join conditions)
  -> Aggregate -> Filter (HAVING) -> Window -> Projection -> Sort -> Limit
```

The one-query shapes fit around that spine:

- **`ORDER BY` and `GROUP BY`** take an output's position (`ORDER BY 2`), an alias or an expression, by Postgres's two rules: `ORDER BY` reads an output name first, `GROUP BY` an input column first. A `GROUP BY` expression becomes a column of the aggregate. A sort key that isn't selected is computed as a hidden column and dropped by a projection above the sort. A column read outside an aggregate and not grouped is refused at planning (42803). `HAVING` may use any aggregate.
- **`DISTINCT`** is a hash aggregate over the outputs with no aggregates, right above the projection. **`DISTINCT ON`** sorts by its keys and then the rest of `ORDER BY`, and a `DistinctOn` node above the sort keeps the first row of each key.
- **Window functions** are computed by `Window` nodes above the grouping and below the projection, so a window reads groups and aggregates and nothing in `WHERE` reads a window. Calls with the same partitions whose `ORDER BY` lists start alike share one node and one sort; the others stack. The default of a `lag` or `lead` is a `CASE` above the node. In a correlated subquery the correlation's columns join every window's `PARTITION BY`, so a window sees one outer row's rows.
- **`LIMIT` and `OFFSET`** are folded to numbers while planning, with Postgres's errors for bad values (a negative `LIMIT` is 2201W); the `Limit` node carries both.
- **`COUNT(DISTINCT x)`** and the other distinct aggregates are two stacked aggregates: the lower one groups by the keys and `x`, the upper one aggregates per key. One distinct argument per query level.
- **A `WHERE` term that reads no column** is worked out while planning: true is dropped, and false or NULL replaces the tables with an empty `Values` node, so nothing is read. `SELECT` with no `FROM` plans a `Values` node with one row.

Queries made of queries plan one query level at a time. `Planner::PlanQuery` plans the `WITH` list, then the body, then the outer `ORDER BY` / `LIMIT`; `PlanBody` plans each level. One column-id counter serves every level, so columns never mix across levels, and only the outermost level fills the join report.

- **A derived table or a `VALUES` item** is a slot of the outer query's join search, like a table: its plan sits where a scan would, its own filters sit right above it, and the search sees only its row estimate (no min / max, no distinct counts). Nothing is pushed into it.
- **`WITH`:** a query used once (and not marked `MATERIALIZED`) is planned in place at its reference, like a derived table. One used twice or more, or marked `MATERIALIZED`, is planned once: the level's root becomes a `Materialize` node with two children (the definition, then the query that reads it), and each reference is a `CteScan` leaf reading its buffer. A query nobody uses has its names checked but is never planned or run.
- **A set operation** is a `SetOp` node over its two branches, each its own query level. The branches must have the same number of columns (42601), and each column gets one type by Postgres's rules (`src/planner/type_unify.*`: integers widen, a string literal is read as the other side's type, a `NULL` takes it, and a mix of kinds is 42804, naming each side's type as Postgres does). An `ORDER BY` over it may name only its outputs.
- **A `VALUES` list** gets columns `column1`, `column2`, ... typed the same way.

There is one planner. `Database::MakePlanner` gives it the columnar scan prices below and the learned join model, if one is loaded. The older planning path, which the test reference still uses, is a frozen copy under `test/reference/planner/`, not part of the engine.

### Name resolution

Before any planning decision, `ResolveNames` (`name_resolver.{hpp,cpp}`) works out which table every column name belongs to, the way Postgres does. The scope is the `FROM` items in order, each with a range name (its alias, else its table name) and its columns.

- `t.c` reads item `t`, and a bare `c` must be in exactly one item in reach. Errors use Postgres's codes and texts: 42702 `column reference "c" is ambiguous`, 42703 `column "c" does not exist`, 42P01 `missing FROM-clause entry for table "t"`, 42712 `table name "t" specified more than once`.
- A join's `ON` sees only its own join so far: the last comma-separated table before the joins and the tables joined up to it. An `ON` that names a later table, or an earlier comma table, by its qualifier is refused with 42P01, as in Postgres; a bare name out of reach is 42703.
- `SELECT *` and `t.*` expand into columns in `FROM` order.
- Every column gets an id (`Column::id`, unique within a plan), and every reference records the id it reads (`ColumnRef::column_id`), the planner's own references included. So `SELECT count(x.a), count(y.a) FROM t x, t y` keeps two different columns even though both are named alike. Binding (below) goes by that id.

### Splitting the WHERE clause

The `WHERE` clause is split at its top-level `AND`s. A condition on one table goes down to that table's scan. A condition on two or more tables waits for the join that brings in its last table. An inner join's `ON` condition that reads fewer than two tables is placed the same way, as if it were written in `WHERE`. For an `OR` of `AND`s, the planner also adds what every branch shares and, for each table, the `OR` of each branch's own conditions on it, below the joins (`FactorOrConjuncts`); the original condition stays where it was. A condition that reads a table an outer join pads (a `LEFT` join's right side, a `RIGHT` join's left side, either side of a `FULL` join) is the exception: it waits in a `Filter` right above that join, and never becomes a scan filter, a zone-map skip, an index bound or an implied `OR` filter, since filtering that table early would drop rows the join should pad. An inner join's `ON` conditions go through the same `OR` rewrite as `WHERE`'s.

### Filtered row counts

`CostModel::EstimateSelectivity` guesses what fraction of a table's rows pass its filters:

- `col = value` keeps one value out of the column's distinct values (`1 / distinct`).
- Range conditions on one column (`<`, `>`, `<=`, `>=`, and so `BETWEEN`) are merged into one interval and priced against the column's min and max from `TableStats`.
- `a OR b` counts as `a + b - a × b`.
- Columns are treated as independent, so their fractions multiply.
- Where the stats can't help, fixed guesses apply: 0.33 for a range with no min/max or a column-vs-column comparison, 0.1 for anything else (including `<>` and `LIKE`), and never below 0.001.

`EstimateFilteredRows` is the table's row count times that fraction. These filtered counts feed both the join order search and the scan choice.

### Join ordering

`JoinOrderOptimizer::FindBestOrder` tries every order of the tables (up to 6 tables, at most 720 orders) and keeps the cheapest. Above 6 tables it keeps the order the query wrote.

- **One list of join links per query level.** The planner reads every inner `ON` condition and every `WHERE` condition once, finding each column's table from name resolution, not from how the column was written. A two-table equality (`a.x = b.y`, or `x = y` with bare names) is a link that also prices the join; any other two-table condition is a link only; a condition over three or more tables is no link. The search, the cost, the row estimates, the forced-order check and the learned model all read this one list.
- **Connected orders only.** Only orders where each new table links to one already joined compete, so the search never picks a cross product the query didn't ask for. If no order is connected, it tries them all. The learned path checks the same links, so a query joined in `WHERE` reaches its 1.5× rule like any other.
- **Outer joins are simplified, then ordered by rules.** A condition above an outer join that can't be true when the padded side is all NULL (`b.x > 5`, `b.x IS NOT NULL`) would drop every padded row anyway, so the join becomes an inner one; a `FULL` join becomes `LEFT`, `RIGHT` or inner by which side such a condition reads (Postgres's `reduce_outer_joins`). What stays outer limits the order: a `LEFT` join can't come before the tables its `ON` reads, an inner table that a condition reads together with the padded table stays after it, and a `FULL` join or a `RIGHT` join of more than one table is a barrier that fixes the tables before it. A `RIGHT` join of one table is planned as a `LEFT` join with its sides swapped. The search tries only the orders these rules allow (`IsValidOrder`), pricing a `LEFT` step at no fewer rows than it had, a `RIGHT` step at no fewer than the new table's and a `FULL` step at both; above 6 tables such a query keeps its written order (`FROM` tables, then each `JOIN`; `JoinOrderInfo::source` says `written`). The learned model isn't asked while an outer join remains. A forced order must follow the rules.
- **The cost** of an order is the estimated row count after each join, added up. Each join multiplies the rows so far by the new table's filtered rows and by `1 / max(distinct values)` for each pair of columns it compares. An equality counts the same here whether it's written in `ON` or `WHERE`, and with or without table names.

### Building each join

At each join, every pending condition that uses the new table, at least one table already joined, and no table not yet joined goes into that join. They are then split:

- **Equality conditions** (`a.x = b.y`) become the `HashJoin` condition.
- **Everything else** goes into a `Filter` right above the hash join.
- If there is no equality condition, the join is a `NestedLoopJoin` with the conditions as its predicate.

Keep this split. Putting a non-equality condition inside the hash join condition once made TPC-H Q19 drastically slower. Each join node also records both inputs' row estimates; the hash join builds its table from the smaller one.

A `LEFT` join is built from its own `ON` only, split at its `AND`s. A condition on its right table alone filters that table's scan; every other condition decides a match inside the join node (`join_type` `LEFT`): a column equality between the two sides is the hash key and the rest is checked per pair, or with no equality the join is a nested loop. None of them goes into a `Filter` above the join, which would drop the padded rows. A `RIGHT` or `FULL` join keeps every `ON` condition in a hash join node and needs a column equality between its two sides (as Postgres does for `FULL`); without one it is refused with 0A000. `JOIN ... USING (k)` and `NATURAL JOIN` become equalities on the shared columns, and the query sees each shared column once: the left's for an inner or `LEFT` join, the right's for `RIGHT`, and for `FULL` a column that takes whichever side isn't NULL. The test reference's planner refuses every outer join, `CROSS JOIN`, `USING` and `NATURAL`.

### Scan choice and scan costs

`IndexSelector` picks a sequential scan or an index scan for each table by comparing costs in microseconds. For a columnar table, over the columns the scan reads:

```
SeqScanCost   = for each filtered column: its pages in the kept row groups × page_us + kept rows × value_us
              + for each other column:    pages touched × page_us + passing rows × value_us
IndexScanCost = tree_height × page_us + matches × index_entry_us
              + for each column:          pages touched × page_us + matches × position_us
```

The kept row groups are those the zone maps can't rule out. Fetching k scattered positions from p pages touches about `p × (1 - (1 - 1/p)^k)` pages (`ExpectedPagesTouched`). The prices are in `ColumnarScanCosts` (`planner/cost_model.hpp`), fitted from forced sequential and index plans timed on one thread at SF=0.1 and SF=1 (*measured*):

| Field | Value | What it is |
|---|---:|---|
| `page_us` | 0.0993 µs | One chunk page through the buffer pool |
| `value_us` | 0.00194 µs | One value decoded and filtered by the scan |
| `index_entry_us` | 0.0373 µs | One B+tree entry walked |
| `position_us` | 0.00290 µs | One row position decoded per read column |

The model is simple on purpose: one price for hits and misses, and positions assumed scattered, so a range on a clustered key is overpriced. The older `ScanCosts` (a page read priced from the OS file cache, direct I/O or the read penalty) reach only the planner's older path and a table with no storage, so a read penalty or direct I/O changes what a miss costs, never a plan. `Database::SetColumnarScanCosts` overrides the prices.

### Column binding and read columns

`BindPlan` runs after every planning decision. It walks the plan and stores each column reference's position (`bound_index`), so the executor reads a column by index, never by name.

- Filter, Aggregate, Projection and Sort bind against their child's output schema. HashJoin and NestedLoopJoin bind against their own (combined) output schema.
- A reference binds to the column whose id it recorded during name resolution, so two columns with the same name in different tables never mix. Only a reference with no id (a plan built by hand in a test) falls back to the first column with that name. An unknown name never gets this far: name resolution refuses it, and the executor's `column '<name>' is not bound` stays as a backstop.
- A literal compared to a bound column (`=`, `<>`, `<`, `>`, `<=`, `>=`) is converted once to the column's type when that is a widening (or a date string to a DATE). A conversion that fails leaves the literal alone, so a bad date still fails at run time.
- A `Clone()` of an expression is unbound.

`AssignReadColumns` then lists on every scan the columns the plan reads (`read_columns`), so a scan decodes nothing else. Each sequential scan also carries copies of its table's conditions (`skip_conjuncts`), which `CostModel::MayMatch` tests against a row group's min and max to skip it; the filter still checks every row it keeps.

### What the planner reports

`JoinOrderInfo` records the last join decision: the tables, the links between them, the order, who chose it (`JoinOrderSource`: `SINGLE_TABLE`, `CLASSICAL`, `LEARNED`, `LEARNED_REJECTED`, `FORCED` or `WRITTEN`, the last for a query of more than 6 tables that keeps an outer join), and the row estimates per table and per join. `Database::ExplainJoinOrder` plans a query without running it and returns this. `QueryOptions::forced_join_order` makes the planner use a given order (it throws if that order would need a cross product, or, with an outer join, if it breaks the outer joins' order rules). A query with no `FROM`, or whose `WHERE` folds to false, plans no join: its report is `SINGLE_TABLE` with no order, and the learned model isn't asked. A set operation or a `VALUES` statement reports the same way. A `FROM` holding a derived table, a `WITH` reference or a `VALUES` list is ordered by the classical search (`CLASSICAL`); the model is asked only when every slot is a table.

## Parallel Executor (`src/executor/parallel/`)

The only executor. It is push-based: a source pushes batches of rows up through a chain of operators into a sink, instead of each operator pulling rows from the one below. `Database::ExecuteSQL` plans the query and hands the plan to `RunParallelQuery`. (`src/executor/` outside `parallel/` holds only `executor_context.hpp`.)

### Pipelines and breakers

`CompilePlan` cuts the plan at its **breakers**, the operators that must see all their input before they give anything back: a hash join's build side, a nested-loop join's right side, an aggregate, a window and a sort. Each piece is a **pipeline**: one `Source`, any number of streaming `Operator`s and one `Sink`. A breaker is the sink of one pipeline, and its finished state is the source of the next. A filter right above a scan is fused into the scan. Pipelines run in dependency order.

A sink can be fed by several pipelines: each feeding pipeline hands its workers' parts to the same sink, and only the last one finalizes it. A `UNION ALL` works this way, its branches feeding whatever sink their parent has (the result, a sort, an aggregate, a join's build side). The **materialize buffer** ends a pipeline whose rows are read later, or must stop early: a `WITH` query used twice (read by every `CteScan`), a `LIMIT` on a join's streaming side, or a set-operation branch's own `LIMIT`. Each worker copies its rows into blocks counted against the memory limit, written to a temp file when the limit says no, and the buffer is freed after its last reader's pipeline.

The query at the top of this page becomes two pipelines: (1) scan `lineitem`, reading only `l_returnflag` and `l_extendedprice`, into the aggregate's sink; (2) the aggregate's groups, through the projection, into the result sink. A join adds a pipeline that scans the build side into a hash table; the probe side's pipeline then probes it as an operator.

### Morsels and workers

A pipeline runs on up to `QueryOptions::threads` workers (0 means one per core: 18 on this Mac; at most 256), never more than it has morsels. A **morsel** is one row group of the scanned table; workers take the next one from a shared counter, so a fast worker takes more. With one worker the pipeline is a plain loop on the calling thread, with no worker pool and no latch. The `WorkerPool` lives in the `Database`, starts on the first query that wants 2 or more threads, and is reused.

Each worker keeps its own state for every operator (its part of a hash table, its aggregate table, its top-n heap). After the last morsel the sink combines the workers' parts in worker order, and sort ties are broken by the remaining output columns, so exact answers are identical at any thread count.

### Vectors and batches

Rows move in **batches** of up to 2,048 (`kBatchSize`). A batch holds one typed **vector** per column: 64-bit integers (dates too), 128-bit integers (wide exact decimals), doubles, or strings (a pointer and length per row, or a chunk's dictionary codes). A filter doesn't copy rows: it narrows the batch's **selection**, an ascending list of the active row numbers, and later operators read through it.

- The expression compiler turns each bound expression into a batch kernel (`CompiledExpr`), so a comparison runs over a whole vector in one loop.
- Exact `NUMERIC` values are scaled integers summed in 128 bits (`decimal.*`), so TPC-H's money sums are exact and the same at every thread count. They leave the executor as `DECIMAL` doubles.
- **Late materialization:** the scan decodes the filtered columns first and the other columns only for the rows that passed. Dictionary-coded strings are filtered once per dictionary entry.
- `Value`s are built only in the result sink, on the calling thread. `COUNT` is `BIGINT`.

### The operators

| Piece | Role | What it does |
|---|---|---|
| Columnar scan (`ScanSource`) | Source | One row group per morsel: skips row groups the zone maps rule out, runs the fused filters, decodes only the columns the plan reads |
| Index scan (`MakeIndexScanSource`) | Source | Walks a B+tree key range (cut into pieces walked on the worker pool), sorts the positions into row-group morsels; rows come out in position order |
| Filter, Projection, Limit | Operator | Narrow the selection, compute output columns, skip the offset's rows and stop after N rows |
| DistinctOn | Operator | Right above a sort's output: keeps a row only when its keys differ from the row before, carrying the last keys across batches |
| Values | Source | The rows of a `Values` node: one row with no columns for `SELECT 1`, none for a `WHERE` folded to false |
| Hash join | Sink (build), then operator (probe) | Builds a hash table from the input with the smaller row estimate, probes with the other; output is left columns then right. An outer join pads each kept row nothing matched with NULLs (`LEFT` keeps the left rows, `RIGHT` the right rows, `FULL` both): kept probe rows per probe batch; kept build rows from a matched flag per build row, in an unmatched phase after the probe (and after any spilled partitions). For subqueries it also runs semi, anti, mark and single joins, which hand up only the left columns (a mark join adds one 1 / 0 / NULL column), and the domain join's NULL-safe keys |
| Nested-loop join | Sink (right side), then operator | Keeps the right side in memory and checks every pair; a `LEFT` join pads each left row nothing matched, also when the right side is empty; semi, anti, mark and single joins for subqueries without a usable key |
| Hash aggregate | Sink, then source | Groups and accumulates COUNT, SUM, AVG, MIN, MAX; also runs `DISTINCT` (groups with no aggregates) |
| Sort, top-n | Sink, then source | Sorts every row, or keeps only the first n (the limit plus the offset) with a heap; each key sorts its NULLs first or last; the source drops the offset's rows |
| Window (`MakeWindow`, `window.*`) | Sink, then source | Hashes rows by the `PARTITION BY` keys into pieces of about 32,768 rows; each worker sorts a piece and walks it once, working out every call. A piece over 131,072 rows is cut into ranges: workers sort and count them, the counts are chained in order, then every range is walked at once. Tied rows go by the other columns, so answers don't depend on threads |
| Materialize buffer (`MaterializeSink`) | Sink, then source | Keeps a pipeline's rows in per-worker blocks (spilled to a temp file under the memory limit) and hands them to each reader, one block per morsel |
| Set operations | Aggregate, filter, `RepeatOperator` | `UNION` is a hash aggregate over every column; `INTERSECT` and `EXCEPT` count each side's copies of a row in the aggregate, then keep rows by the counts, and their `ALL` forms emit each row as many times as its counts say (`RepeatOperator`) |
| Result sink (`ResultSink`) | Sink | Turns batches into the result's `Tuple`s |

### Memory limit and spilling

Each query gets a memory limit for what joins, aggregates, windows and sorts hold, apart from the buffer pool and the result: `QueryOptions::memory_limit`, or the database's default, a quarter of the machine's memory (16 GiB here). A `MemoryBudget` gives each worker an 8 MiB floor and hands out the rest in 4 MiB grants; a limit under threads × 8 MiB is refused before anything runs. When a breaker can't get more memory it **spills**: it writes part of its work to temp files and reads it back later, instead of failing.

- The hash join writes out its largest partitions (64 by hash, split again at deeper levels when one is still too big) and joins each spilled partition after the main pass, its rows re-entering the pipeline at the join.
- The aggregate writes partial groups by partition and merges each partition exactly.
- The sort writes sorted runs and merges them.
- A window writes its rows by partition and takes one at a time. A partition bigger than memory is sorted into one run on disk and walked a few blocks at a time, by one worker, as is a spilled window with no `PARTITION BY`.
- The nested-loop join's right side doesn't spill; past the limit it throws.

Temp files go in `<db file>.tmp` (or wherever `Database::SetTempDirectory` says). Each is unlinked as soon as it is opened, so nothing is left behind even after a crash, and each block carries a CRC32C. A query removes the temp folders its own spill made once it ends. Spilled answers are byte-identical to unspilled ones (tests make every breaker spill and compare). At SF=100 with a 256 MiB limit, Q5 wrote and read back about 29.8 GB and gave the same answer (*measured*).

### Analyze

With `QueryOptions::analyze`, each plan node's rows and time are recorded. A node's time is thread time added up over workers, so it can be larger than the query's wall-clock time. Use it for proportions and row counts, never to time a query.

## Engine (`src/engine/`)

**Database** owns the disk manager, buffer pool, the `ColumnarFile`, the catalog and the worker pool, plus the join model if one is loaded. Every constructor opens the file before anything else touches a page: a new or empty file gets its two superblocks, an existing one must pass the checks above, and its tables and indexes come back.

- `Database(db_file, pool_size)`: LRU eviction, no learned join.
- `Database(db_file, pool_size, EvictionPolicyKind, eviction_model_path, join_model_path)`: any eviction policy, and the join model if `join_model_path` is set (ML build only, else it throws).
- An ML-build constructor takes on/off flags for the learned join and learned eviction, plus `eviction_version` (`"v2"` by default; anything else is V1).
- `ExecuteSQL(sql)` or `ExecuteSQL(sql, QueryOptions)`: parse, plan, run in the parallel executor, and return a `QueryResult` (schema, rows, and a `QueryProfile` with the join decision). A table with no storage is refused before anything runs. `LastParallelStats()` reports the last query's threads, morsels, latch wait, memory and spill counts.
- `ExplainJoinOrder(sql, options)`: parse and plan only.
- `LoadTable(name, schema, file, delimiter)` or `LoadTable(name, schema, file, LoadOptions)`: bulk-loads a delimited file as a columnar table and commits it to the file. Loading the same name again with the same columns replaces the table atomically.
- `SetDefaultMemoryLimit(bytes)` and `SetTempDirectory(dir)`.

**Errors.** Every query error is a `DatabaseException` carrying a Postgres SQLSTATE, the five-character code tools read instead of the message (`State()`; the codes are in `src/common/sql_state.hpp`): 42601 a syntax error, 42703 an unknown column, 42P01 an unknown table, 22012 a division by zero, 0A000 SQL that isn't supported yet, XX000 an internal check. A code raised on a worker thread reaches the caller unchanged. Newer messages, such as name resolution's, use Postgres's wording; older ones keep their text. Storage and catalog errors keep a default code for now (XX000, or 58030 for I/O).

`QueryOptions` holds the mode (`ExecutionMode::PARALLEL`, its only value), a forced join order, `analyze`, `use_learned_join` (true by default; false plans with the classical optimizer even when a model is loaded), `threads`, `memory_limit` and `spill_everything` (for tests). `LoadOptions` holds the storage (`StorageKind::COLUMNAR`, its only value), the delimiter, the loader's threads and an optional text that means NULL.

## Learned Components

ShilmanDB has two learned components. Both are **off by default** and exist only in an ML build (`-DSHILMANDB_ENABLE_ML=ON`, which links LibTorch and defines `SHILMANDB_HAS_LIBTORCH`; all ML code sits behind that macro). Without it the engine builds and passes its tests with no ML at all.

Both models are trained in Python with PyTorch (`ml/join_optimizer/`, `ml/eviction_policy/`), exported to TorchScript, and loaded in C++ through LibTorch. The PyTorch in `.venv/` and the LibTorch in `third_party/` must be the same version (both 2.11.0). The trained `.pt` files are not checked in; the scripts in `ml/` produce them.

**Measured, both lose or tie against the classical answers.** They are kept as research results, not as the recommended setup. Most of their results were measured on the row store; on the columnar core they give the same answers, the learned join takes 0.989-1.114 of the classical plan's time at SF=1 (geometric mean 1.028, a tie), and V2 eviction makes queries 10.0-26.4× slower than LRU at SF=0.1 (15.3) (*measured*).

### Learned join order

`LearnedJoinOptimizer::PredictJoinOrder` runs a small MLP over a 48-number feature vector (6 tables × 3 stats, plus 15 table pairs × 2 stats) from `JoinOrderOptimizer::BuildFeatureVector`. The model was trained on whole-table stats, so it gets those, not the filtered counts.

```
Planner::Plan, with a model loaded
  -> model proposes an order
  -> not connected?            use the classical order
  -> learned cost <= 1.5 x     use the model's order     (source LEARNED)
     classical best cost?
  -> otherwise                 use the classical order   (source LEARNED_REJECTED)
  -> model throws?             use the classical order
```

The classical search always runs too, as the safety check, so a bad prediction can cost at most 1.5× the classical plan's estimated cost. The `Database` owns the model and gives the planner a non-owning pointer per query. A query that keeps an outer join never reaches the model: the classical search orders it under the outer joins' rules. Nor does a `FROM` holding a derived table, a `WITH` reference or a `VALUES` list: the classical search orders it.

### Learned eviction

Both learned policies plug in through the same `EvictionPolicy` interface, so the buffer pool doesn't know which one it has.

- **V1** (`LearnedEvictionPolicy`, for comparison only) keeps the last 64 page accesses and, on eviction, scores every candidate with a page-embedding model.
- **V2** (`LearnedEvictionPolicyV2`, the default learned one) gives each evictable frame 4 features: log time since its last use, log use count, log time since its second-to-last use, and a dirty flag fixed at 0. It evicts the frame the model says will be reused furthest in the future.

Each falls back to a simple choice if inference fails. On the row store V2 spent about 17-183 µs deciding each eviction (pools of 128-2,048 frames), saved no misses on TPC-H, and made queries 3.5-6.9× slower at SF=0.01 (*measured*).

## Current Limits

The main gaps today (all from the code):

- **Outer joins with limits.** `LEFT`, `RIGHT` and `FULL [OUTER] JOIN`, `CROSS JOIN`, `USING` and `NATURAL` work with either build side, spilled or not, and outer joins are reordered under the standard rules, but a `FULL` join or a `RIGHT` join of more than one table needs a column equality between its sides (an `ON true` is refused), joins in brackets, a join alias and `LATERAL` are refused, and the simplification reads conditions cautiously (a later `RIGHT` join's own `ON` isn't used). NULLs themselves follow the SQL standard: queries read them, three-valued logic, aggregates that skip them (NULL over no rows, `COUNT` 0), one NULL group, NULLs last when sorting ascending, and indexes over the non-NULL keys.
- **No NULL statistics.** `IS NULL` and `IS NOT NULL` are priced at flat rates, zone maps don't skip on them, and `IS NULL` scans the table.
- **No functions** (`extract`, `substring`, casts), no `WITH RECURSIVE`, and window functions over the default frame only (`ROWS`, `RANGE` and `GROUPS` are refused, and so is a window in the select list of a correlated subquery that is one group). Subqueries inside expressions run, rewritten into semi, anti, mark and single joins (nothing runs once per row); a correlated subquery with `LIMIT`, `OFFSET`, `FETCH`, `DISTINCT ON` or a set operation inside, a reference two or more query levels out, and a subquery in `LIMIT`, `GROUP BY` or an outer join's `ON` are refused with 0A000, and an `IN` over an expression rather than a column runs as a nested loop, slow on big tables. Subqueries in `FROM`, `WITH`, `UNION` / `INTERSECT` / `EXCEPT` (with `ALL`) and `VALUES` work; a derived table or inlined `WITH` query gets no filter pushdown and a simple row estimate. A few shapes are refused with SQLSTATE 0A000, such as two `DISTINCT` aggregates over different arguments in one query level, a plain `AVG` beside a `DISTINCT` aggregate, and `FETCH ... WITH TIES`.
- **Read-only SQL.** No `CREATE`, `INSERT`, `UPDATE` or `DELETE`; tables are bulk-loaded.
- **One query at a time,** and the buffer pool's single latch limits scaling past about 6-8 threads.
- **No write-ahead log.** Loads and index builds commit atomically, but there is no log for small writes, no file lock (a second process opening the file during a load cuts that load off), and the pages of a replaced table are never reused.
- **A result cell holds at most 65,535 bytes,** though stored values go up to 1 GiB.
