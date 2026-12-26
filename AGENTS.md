# shackleton

Persistent polars table store backed by Parquet or Arrow IPC: partitioned writes, sorted merge, lazy reads, schema evolution, thread- and process-safe. The storage layer the rest of the ecosystem builds on (datazimmer's `Table` wraps a `TableRepo`). Single runtime dependency: polars.

## Where to look

The whole library is one module.

- `shackleton/core.py` — everything:
  - `TableRepo` — the store. Public surface: writes (`extend`, `replace_records`, `replace_all`, `replace_partition`, `purge`, `purge_partition`, `rehash`), reads (`get_full_lf/df`, `get_partition_lf/df`, `paths`/`lfs`/`dfs`/`n_files`), batch writers, `map_partitions`, `compact`.
  - `HashPartitioner` — hashes a column into N zero-padded buckets via polars' `Expr.hash`; the computed key column is stripped before files are written.
  - `HashDriftError` — raised by `_verify_buckets` when sampled stored rows no longer hash to the bucket they live in.
  - `NullIdError` — raised by `_for_each_partition` when a written batch has nulls in an `id_col` column.
  - `RecordWriter` / `DfBatchWriter` — context-manager batchers that flush to a repo via `extend` (default) or `replace_records`. A `RecordWriter` with a `schema` builds each batch with it (column by column, since `pl.DataFrame(rows, schema=)` casts or nulls a value that does not fit and drops a key outside the schema; `add_to_batch` raises `UnknownKeyError` for such a record); without one, polars infers each batch's dtypes.
  - `_dir_lock` — combined in-process `threading.Lock` + `fcntl.flock` on a `.lock` sidecar, so concurrent writers in separate processes also serialise.
- `shackleton/__init__.py` — re-exports the public types, the `TableShack = TableRepo` backward-compat alias, and `__version__`.
- `bench.py` — single-core throughput harness behind PERF.md (`uv run bench.py`); PERF.md names its scenario-size constants.
- `shackleton/tests/test_core.py` — the suite (the only tests).

## Architecture in one sentence

Every row write (`extend`, `replace_records`, `replace_partition`) goes through `_for_each_partition` — which rejects null ids, then groups rows into hive directories by column value or `HashPartitioner` bucket, passing a frame of one partition through whole (no gathered copy, sorted flags kept) — and dispatches to a per-directory handler (`_extend_dir` / `_replace_dir` / `_replace_partition_dir`) guarded by `_dir_lock`; `purge`, `purge_partition` and `compact` walk the partition directories directly; reads glob `*.parquet`/`*.arrow` files into one lazy frame (`_concat_lf`): a single multi-file scan when every file has the same schema, read from each file as the frame is built, else a `pl.concat(..., how="diagonal")` of per-file scans, so mismatched columns (schema evolution) and predicate pushdown both fall out of polars for free.

## Merge semantics (the heart of it)

`id_col` is one column or several (`id_cols` is always the list); merges key on all of them. Every merge is order-exact: `merge_sorted(maintain_order=True)` puts stored rows before incoming ones on equal keys, and the incoming batch is sorted stably. polars' lazy default engine is streaming, which reorders ties unless asked not to — the tests `test_replace_records_over_duplicate_ids` and `test_dedup_cols_old_wins_within_id_col_runs` fail without it. The streaming `merge_sorted` also misorders null keys on a single key column, so id columns must not be null: `_for_each_partition` raises `NullIdError` on a batch with one, which keeps nulls off the incoming side of every merge.

Both ordered merges go through `_merge_sorted`, which gives each side the diagonal union's schema first (`merge_sorted` itself matches columns by position), so an `id_col` merge evolves the schema exactly as the diagonal concat path does.

- **`extend`** → `_merge_extend`: with `id_col`, an ordered merge to stay sorted; otherwise diagonal concat. `dedup_cols` then drops duplicates (`keep="first"` + `maintain_order` when sorted, so the stored row wins; else `keep="any"`).
- **`replace_records`** (upsert) → `_merge_replace`: the ordered merge, then a filter keeping the last row of each run of equal keys — the rows are sorted, so that equals `unique(keep="last")` without the hash table. Requires `id_col`.
- **`max_records > 0`** → `_append_parts`: tops up the last file to the cap, then writes `file-<zero-padded-index>` parts, unsorted. So only single-file partitions are flagged `set_sorted`, on a single-file read or the diagonal fallback, and `replace_records` sorts the parts before merging; it and `compact` read-merge the whole partition and rewrite.
- **Writes** go through `_write`: a temp sibling then `os.replace`, so a file is never half-written. With `max_records` unset, a merge with stored data arrives as a LazyFrame and is sunk (streamed); the `max_records > 0` paths (`_append_parts`, `replace_records`, `compact`) collect first. Eager frames use `write_*`, which is faster for many small partition files.

## Conventions

- Python per `requires-python`, type hints everywhere; `uv` for envs, `ruff` for format. polars is the only runtime dependency — keep it that way.
- Dataclasses for the store and writers; behaviour lives in small private `_`-prefixed methods, public methods stay thin.
- Tests construct real repos under `tmp_path`; the one patch is `pl.Expr.hash` in `test_hash_drift_raises_until_rehash`, standing in for a polars upgrade.

## Known sharp edges

- **Process locking is posix-only** (`fcntl`). The in-process lock keys on the directory string, so two spellings of one path (relative, symlinked) share only the file lock. Readers take no lock, `purge` takes none, and `replace_partition` is a purge then an extend.
- **`extend` into a stored file and `replace_records` cost scale with the partition**, not the batch — both read-merge-rewrite it. An append-heavy store partitions so each partition stays small or is written once.
- **A column stored with dtype `Null`** (first written from an all-null batch) makes every later write with a typed value for it fail, on all three write paths: the diagonal concat upcasts a `Null` column only when it comes second, and the stored side comes first. The reverse, a `Null` column in the batch, merges fine. A `RecordWriter` with a `schema` never writes one.
- **`HashPartitioner` reads need the computed key**: pass `repo.partition_cols.key` → zero-padded bucket string to `get_partition_*`, not the original column.
- **`HashPartitioner` hashing is not version-stable** across polars releases. Each repo instance checks up to `HASH_CHECK_DIRS` bucket dirs × `HASH_CHECK_ROWS` rows before its first bucket-addressed operation and raises `HashDriftError`; full reads skip the check since they are layout-agnostic. `rehash()` rebuilds the store in `<root>.rehash` and swaps it in, in memory and with no concurrent writers.
- **Multi-file rewrites are not atomic as a set**: `replace_records` / `compact` with `max_records > 0` unlink the old parts before writing the new ones; each file is atomic, the partition is not.
- **A lazy frame over several files is tied to their columns as it was built**: a write that adds, drops or retypes a column of one of them before the collect fails it (polars' `ColumnNotFoundError` when a file lacks a column the frame expects, `SchemaError` when one holds a column outside the frame or of another dtype), and building it opens every file's footer.
- **`dedup_cols` is incompatible with `max_records > 0`** (raises in `__post_init__`).
- `get_full_lf()` over an empty store returns an empty `pl.LazyFrame()` with no schema — callers that need typed columns must handle the empty case.

## Running

```bash
uv run pytest            # the whole suite (seconds)
uv run bench.py          # reproduce the PERF.md throughput table
```
