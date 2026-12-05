# ShilmanDB app

A local app for asking questions of ShilmanDB's built-in data. It has two parts: a SQL runner, and an AI analyst that writes the SQL for a question and then checks the answer with evidence only the engine has. The checks are the ones the analyst check in `bench/analyst/` measured, and the app shows that test's rates only while today's setup is the tested one.

Everything runs on this computer. The server listens on `127.0.0.1` only.

## Run it

From the repo root:

```bash
.venv-ai/bin/python -m app
```

| Flag | What it does |
|---|---|
| `--port N` | Serve on port N, or exit with code 2 if it's taken. Without it the app takes the first free port of 20, from 8765 up (*from docs*: `DEFAULT_PORT` and `PORT_TRIES` in `app/__main__.py`). |
| `--no-browser` | Print the link without opening a browser. |
| `--no-model` | Start without the model: the SQL runner only. |
| `--recorded-model PATH` | Answer from a saved run file instead of the model (see "Working on the page"). Can't be used with `--no-model`. |
| `--recorded-pace` | With `--recorded-model`, each reply takes as long as it did when it was recorded. |
| `--no-cache` | Don't use the prompt cache, even when its gate is open. |

At launch the two datasets start loading first (each starts an engine bridge, on its own thread), then the model starts loading on the model worker's thread. Only then does the app print its link (`ShilmanDB app: http://127.0.0.1:<port>/?token=...`) and open it in the browser; with the real model it also prints `Prompt cache: on` or `Prompt cache: off (<reason>)` under the link. That line is printed while the model is still loading, so it shows the gate (below) only; if the model then fails to load or caches nothing, the status bar turns to off and the line doesn't change. The status bar is the one to trust. The token in the link becomes a cookie on the first visit, so open the printed link, not a bare address. The status bar shows each dataset and the model as loading, ready, missing or failed, and the tables, their rows and the SQL runner work as soon as a dataset is ready.

## The screen

The page is laid out as a database tool. Nothing here changes how an answer is checked; it's where things are drawn.

- **Top bar:** the name, "How the checks were tested" (opens a sheet under the link with the test's numbers, one row each; Close or Escape shuts it) and the Dark / Light switch.
- **Sidebar, Tables:** a filter ("Filter tables and columns") over a tree of both databases. Each table shows its row count and opens to its columns and their types; a key column says "key". Click a table to open its rows; click a column to open its table with that column picked. The tree takes the arrow keys and Enter. The tables come from `/api/schema`, which reads each dataset's manifest, spec and `description.md` once and never runs SQL.
- **Sidebar, History:** this session's runs, newest first, each with its kind (SQL, Edited SQL or Ask), its text, its database when it isn't the Query tab's and, when it has one, the word for how it ended (Warning, Refused, Not run). Click one to reopen it in the Query tab.
- **Tabs:** Query first, then up to 8 tables (*from docs*: `MAX_TABLE_TABS` in `app/web/src/state.ts`; a ninth closes the oldest). The arrow keys move between tabs; Delete, the close mark or a middle-click closes a table's tab.
- **A table's tab:** its name, database and size, **Query this table** (runs `SELECT * FROM <table> LIMIT 100` in the Query tab; off, with the reason beside it, while a run is under way or the database isn't ready), and its first 1,000 rows in the grid, 200 at a time (*from docs*: `PREVIEW_ROWS` in `app/server/server.py`, `PREVIEW_PAGE` in `app/web/src/tabletab.ts`), from `/api/preview` (straight through the dataset's bridge, never a job, so it isn't in History). The **Columns** inspector on the right shows each column's type, key or reference, description and listed values: the same notes the analyst is given. Click a column's header to pick it there.
- **The Query tab:** the Ask / SQL switch, the database, and Run or Ask (Stop while running; Cmd+Enter). The SQL editor is a plain text box with line numbers and its keywords, strings and numbers colored; as you type a name it offers the database's tables and columns (Up / Down, Tab or Enter to take one, Escape to close), and the line under it drags (or takes the arrow keys) to set its height. The answer fills the results grid under the editor, with a Table / Chart switch when bars apply (each bar with its value, the axis labeled at 0 and its top); a single value shows once, as a large figure (a NULL shows in the grid as `NULL`). The header shows a question and the meta lines; typed SQL isn't repeated there. The **Checks** inspector on the right holds the verdict, the checks, the terms, the SQL and the tested line; a run that failed, wasn't run, was refused, couldn't be answered or was stopped leads with the same words as its banner. Empty, it lists example questions (Ask) or a first query per table (SQL); with `--no-model` it's always the SQL list.
- **The grid** (tables and results alike): row numbers and the header stay put while it scrolls; each header shows the column's type under its name. Click a cell, or move with the arrow keys, to pick it; Cmd+C copies its value (a number without its thousands separators), and the status bar shows its column and value.
- **Status bar:** each dataset's engine, the model and, with the real model, the prompt cache on the left; on the right, the picked cell or the shown result's rows and time.

Under 1100px wide the inspector moves under the grid; under 760px the sidebar moves above the tabs and the page scrolls as a whole.

Press Ctrl-C to quit. The server, the workers and the bridges close in that order; from the first step on, a table preview is refused ("The app is quitting."). A query still running doesn't hold the quit until it returns: the workers get up to 5 s in all to finish their current step (*from docs*: `SHUTDOWN_S` in `app/server/jobs.py`), then each busy bridge gets up to 10 s to exit before it's killed (*from docs*: `CLOSE_WAIT_S` in `bench/analyst/bridge_client.py`). So a quit with one query running takes at most about 15 s (*inferred* from the two limits). A second Ctrl-C ends the app at once, without those waits, and can leave a bridge's `analyst_bridge_*.db` file in the temp folder.

## What it needs

- **The engine bridge**, `build/bench/analyst_bridge`. If it's missing the page says so (Engine missing in the status bar) and shows the build command under the input:
  ```bash
  cmake --build build --target analyst_bridge
  ```
  (`build/` is the Release + bench build in `CLAUDE.md`.)
- **The analyst check's dataset files** under `bench/results/analyst_check/`: each dataset's `tables.tsv`, `.tbl` files, `description.md` and `manifest.json`, plus `subset_rules.md`. They're gitignored. A missing dataset shows as Data missing, with what to run under the input. The full steps are in the analyst check's handbook, `docs/playbooks/ai-analyst-check-playbook.md`, which is a local file that isn't in the repo. In a clone, run the three commands below, in order. (The analyst check's driver, `run_analyst_check.py`, refuses these steps once its `freeze.json` exists, and its default steps add a fourth, `key`, that the app doesn't need.)
  ```bash
  .venv/bin/python bench/analyst/prepare_datasets.py
  .venv/bin/python bench/analyst/describe_datasets.py
  .venv/bin/python bench/analyst/probe_subset.py   # subset_rules.md
  ```
- **`.venv-ai`** with mlx 0.32.4 and mlx_lm 0.32.2 (*measured* 2026-11-14). Nothing is installed by the app.
- **The model** in the Hugging Face cache (`~/.cache/huggingface/hub`): `mlx-community/gemma-4-26b-a4b-it-4bit` at the revision `bench/analyst/model_mlx.py` pins. It loads offline, so it never downloads.
- **Memory:** about 16 GB free (*inferred* from the peaks). The model peaked at 15.7 GB (*measured* 2026-11-14), and the replay smoke peaked at 15.6 GB RSS (*measured* 2026-11-15), on a 64 GB Mac (*from docs*: `CLAUDE.md`). With `--no-model` or `--recorded-model` the app needs little more than the bridges.

The model loads in about 3.2 s (*measured* 2026-11-14), or 5.0 s with both prompt caches filled (*measured* 2026-11-15).

## Two venvs

- **Run in `.venv-ai`** (Python 3.13.7 with MLX, *measured* 2026-11-14). Only the model needs it, so `--no-model` and `--recorded-model` also run in `.venv`.
- **Test in `.venv`:**
  ```bash
  .venv/bin/python -m pytest app -q -W error
  ```
  No test loads MLX. The end-to-end tests (`app/tests/test_app_end_to_end.py`) use the real bridge and skip when it isn't built.

The page is TypeScript in `app/web/src/`, compiled to `app/web/static/js/`. The compiled files are committed, so running and testing need no Node. To rebuild after an edit:

```bash
npm ci --prefix app/web
npm run --prefix app/web build
```

## The tested line and the measured lock

`app/core/measured.json` records what the analyst check tested: the sha1 of every file the answers depend on (the check's code and dataset files, plus the pipeline, bridge client and bridge source the app runs), the sha1 of the engine's `src/` tree, the model settings, and the rates. The rates come from `docs/research.md`; the app reads them from the file and never retypes them (*from docs*: `rates` in `app/core/measured.json`, e.g. `test_questions` = 300).

At launch the app checks all of this once. The lock breaks, and the status says why, when:

| Reason the status shows | What happened |
|---|---|
| `<file> is missing` / `<file> changed` | A locked file is gone or differs from the tested one. |
| `the model settings changed` | The model's entry in `model_mlx.py` isn't the tested one. |
| `the engine changed since the test` | Anything under `src/` changed. |
| `this machine's MLX no longer reproduces the test's answers` | A full cached replay on this exact mlx and mlx_lm reran a differing question uncached, and the plain model differed too. |
| `answers come from a recorded run of <model>` | `--recorded-model` with a run file whose records name a model other than the tested `gemma4-26b`. A recorded run of `gemma4-26b` keeps the tested line. |
| `measured.json is missing or can't be read` | No record to check against. |

While the lock holds, each answer carries a line with the test's rates, and the page has a "How the checks were tested" panel. While it's broken, the rates hide: the line says the setup differs from the tested one and why, and the panel gets no rates. The analyst still answers and still runs every check. Only the claim about how often the checks catch mistakes goes away.

## The prompt cache and the replay

Every analyst prompt for a dataset starts with the same long text: the dataset's description, the rules and the examples, before the question. The cache keeps the model's state after that shared start, one per dataset (4,096 tokens for TPC-H, 2,048 for the reviews, *measured* 2026-11-15). It's filled in pieces of the same size, on the same boundaries, as mlx_lm's own generation would fill them (*from docs*: `CHUNK` = 2,048 in `app/model/prompt_cache.py`), and each question gets a fresh copy, so the model does the same arithmetic either way. That's the argument; the replay is the proof.

**The gate.** The cache is used only with the real model, only without `--no-cache`, and only when `bench/results/app/cache_proof.json` matches this setup. Only that file, written by a full cached replay, feeds the gate (and the lock's MLX reason); `uncached_check.json` is information only. With the real model, the status bar shows `Prompt cache on`, or `Prompt cache off: <reason>` in plain text; `/api/status` has it in every mode. The launch line is printed while the model is still loading, so it usually misses `the model didn't load` and `no dataset's prompt start was cached` below; the status bar shows them. The proof holds a sha1 of the two cache files' bytes, so any change to `app/model/model_cache.py` or `app/model/prompt_cache.py`, even an import line, closes the gate until the replay is rerun. The reasons (300 is `rates.test_questions` in `measured.json`, *from docs*):

| Reason | Meaning |
|---|---|
| `the model is off` | Started with `--no-model`. |
| `answers come from a recorded run` | Started with `--recorded-model`. |
| `cache turned off with --no-cache` | The flag. |
| `measured.json is missing or can't be read` | No record to check the proof against. |
| `the replay hasn't been run` | No proof file. |
| `the replay found differences` | A replayed answer differed. |
| `the replay didn't cover all 300 test questions` | A partial proof. |
| `a model library changed since the replay` | The installed mlx, mlx-lm, mlx-metal, transformers, tokenizers or jinja2 differs from the proof's (*from docs*: `MODEL_LIBRARIES` in `app/core/measured.py`). |
| `the app's cache code changed since the replay` | Any byte of `app/model/model_cache.py` or `app/model/prompt_cache.py` changed. |
| `a tested file changed since the replay` | A locked file or the model settings changed. |
| `the engine changed since the replay` | `src/` changed. |
| `the model didn't load` | The gate is open, but the model failed to load. |
| `no dataset's prompt start was cached` | The gate is open, but no dataset loaded, so nothing was cached. |
| `the replay matched 300 of 300` | On. |

**The replay** reruns the analyst check's 300 saved test answers (*from docs*: `measured.json`) with the cached model and compares what the model wrote, reply by reply (never times or engine replies). Run it in `.venv-ai`:

```bash
.venv-ai/bin/python -m app.replay_check
```

| Flag | What it does |
|---|---|
| `--limit N` | Replay only the first N questions per dataset. Needs `--out`, so a partial run can't replace the full proof. |
| `--out DIR` | Where the proof goes (default `bench/results/app/`). |
| `--uncached-only` | Run the plain model with no cache and write `uncached_check.json` instead. |

Exit codes (*from docs*: `app/replay_check.py`): 0 every question identical, 1 one differs, 2 it can't start (it lists why: a freeze that doesn't verify, a missing test run, questions or dataset file, or `--limit` without `--out`) or something it vouches for changed during the pass, 130 stopped by Ctrl-C (nothing written). It hashes what the proof vouches for (the library versions, the cache code, the locked files and `src/`) before the pass, writes those hashes into the proof, and checks them and the freeze again after the pass. If anything changed it writes nothing and prints one line naming it, for example `Not writing the proof: app/model/prompt_cache.py changed during the replay.` When a cached answer differs it reruns that question uncached, so the proof says whether the cache or MLX itself is to blame. It prints a timing table: the replay, the saved run on the same questions, and the saved run on all of them.

| Run | Result |
|---|---|
| Replay smoke, `--limit 2` | identical 4 of 4 in 16.1 s (*measured* 2026-11-15) |
| Full replay, estimate | about 11-15 min (*inferred* 2026-11-15 from the 4-question smoke) |
| Full replay, as run | identical 300 of 300, no differences (*measured* 2026-11-15); about 23 min (*inferred* from file times, so the estimate was low); first answer median 1.50 s, p90 2.13 s; verdict median 3.32 s, p90 5.21 s (*measured*, the proof's `timings`) |
| Full replay, rerun after the files moved into folders | identical 300 of 300, no differences (*measured* 2026-11-16); first answer median 1.62 s, p90 2.25 s; verdict median 3.52 s, p90 5.29 s (*measured*, the proof's `timings`) |

**Timings on TPC-H through the app** (*measured* 2026-11-15):

| | First answer | Verdict |
|---|---:|---:|
| Cache off | 2.2-2.5 s | 4.6-5.5 s |
| Cache on (forced by a scratch proof) | 1.4-1.7 s | 3.0-3.7 s |

Both gave the same verdicts. For scale, the analyst check's saved run on all 300 test questions: first answer 2.51 s median, 3.63 s p90; verdict 5.29 s median, 7.64 s p90 (*measured* 2026-11-14).

## Working on the page

The recorded model answers from a saved run file, so the page can be worked on without MLX or the memory it needs:

```bash
.venv/bin/python -m app --recorded-model bench/results/analyst_check/runs/dev_gemma4-26b.jsonl
```

It finds each reply by the prompt's sha1, so only the run's own questions get answers (the examples on the page come from the same dev questions). `runs/test_gemma4-26b.jsonl` works too. Add `--recorded-pace` to see the stages at real speed. Edit `app/web/src/`, rebuild with `npm run --prefix app/web build`, and reload the page.

## Files

Where things are:

- `core/`: the analyst check's modules, paths and datasets, the engine (bridges, model, lock, cache gate), the schema, and the tested record.
- `model/`: the prompt cache and the recorded model.
- `answers/`: the analyst's two answers and typed SQL.
- `server/`: the HTTP server and its job queue (they use the same views), the result and check views, the copy rules and the example questions.
- `web/`: the page: TypeScript in `src/`, what the server sends in `static/`.

`__main__.py` and `replay_check.py` stay at the top, so the commands are `python -m app` and `python -m app.replay_check`.

| File | What it holds |
|---|---|
| `__main__.py` | The command: flags, port, startup and shutdown. |
| `replay_check.py` | The replay and its proof. |
| `core/analyst_check.py` | Loads the analyst check's modules from `bench/analyst/`. |
| `core/datasets.py` | Paths, loading a dataset, and the hint for missing files. |
| `core/engine.py` | The bridges, the model, the lock and the cache gate. |
| `core/schema.py` | Each dataset's tables and columns for the sidebar and the Columns inspector, read from its manifest, spec and `description.md`. |
| `core/measured.py` / `core/measured.json` | The lock and the cache gate, and the tested record. |
| `model/model_cache.py` / `model/prompt_cache.py` | The prompt cache. Only `model_cache.py` imports MLX. |
| `model/recorded_model.py` | Replies from a saved run. |
| `answers/analyst.py` | The analyst check's pipeline split into a first and a second answer. |
| `answers/sql_runner.py` | Typed SQL: the engine-trap check, then the run. |
| `server/server.py` | The HTTP server: token cookie, Host and Origin checks, the JSON API (with the schema and a table's preview rows), the long poll. |
| `server/jobs.py` | The two workers (model and SQL) and each job's snapshot. |
| `server/views.py` | Results ready to draw: rows, chart, plan, meta line, error text. |
| `server/check_views.py` | Check rows, verdicts, terms, the tested line and panel. |
| `server/copy_rules.py` | The characters no shown text may hold, and the em dash fix for model text. |
| `server/examples.json` | Example questions on the page. |
| `web/src/` | The page's TypeScript. |
| `web/static/` | What the server sends: `index.html`, `app.css`, the compiled `js/`. |
| `web/package.json` / `web/tsconfig.json` | The pinned TypeScript and the build into `static/js/`. |
| `tests/` | The tests, with a two-table TPC-H fixture and a two-question run file. |

`bench/results/app/` (gitignored) is the app's output: `bridge_<dataset>.log` (the bridges' stderr), `cache_proof.json`, `uncached_check.json`, and `replay_bridge_<dataset>.log`.

## Gotchas

- **A rebuilt dataset description must match the tested one byte for byte.** `description.md`, `manifest.json` and `subset_rules.md` are locked, so any difference breaks the lock and the rates hide.
- **When the columnar core changes `src/`, the rates hide** until the analyst check's test is rerun on the new engine and `measured.json` is updated. That's on purpose: the rates were measured on today's engine.
- **A `--limit` replay needs `--out`.** Without it the replay refuses (exit 2) and writes nothing, so a quick check can't replace the full proof.
- **Rebuild `analyst_bridge` after switching branches** (`cmake --build build --target analyst_bridge`). The lock fingerprints `src/`, not the binary, so a bridge built from another branch's engine would keep the tested rates showing.
- **Edit nothing the proof vouches for while the replay runs.** A change to the cache code, a locked file, `src/` or a model library during the pass means no proof is written.
- **Stop on a running query takes effect when it returns.** The engine can't cancel, so the query finishes and its result is dropped ("Stopped. The query finished, but the result was dropped.").
- **The model must load and answer on one thread** (MLX's generation stream is per thread). The model worker does both, so don't call the model from anywhere else.
- **The token cookie is named for the port,** so two launches on two ports don't clash.
- **The engine reports a name it can't resolve as a plan error** (`Plan error: column "nope" does not exist`, Postgres's wording), since names resolve while the query is planned; a failure while it runs, such as a division by zero, is a run error.
