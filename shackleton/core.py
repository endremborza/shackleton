import contextlib
import fcntl
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, TypeVar

import polars as pl

T = TypeVar("T")

FILE_NAME = "data"
HASH_CHECK_DIRS = 8
HASH_CHECK_ROWS = 64


class HashDriftError(Exception):
    """Stored rows sit in buckets the installed polars no longer hashes them to."""


class NullIdError(ValueError):
    """A written batch has nulls in an ``id_col`` column."""


class UnknownKeyError(ValueError):
    """A record has a key its ``RecordWriter``'s schema does not name."""


RecordSchema = Mapping[str, pl.DataType | type[pl.DataType]]

_PATH_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_LOCK = threading.Lock()


def _get_lock(key: str) -> threading.Lock:
    with _LOCKS_LOCK:
        if key not in _PATH_LOCKS:
            _PATH_LOCKS[key] = threading.Lock()
        return _PATH_LOCKS[key]


@contextlib.contextmanager
def _dir_lock(path_str: str):
    """Combined thread + process lock for a directory.

    Acquires an in-process threading.Lock first, then an fcntl.LOCK_EX on a
    ``.lock`` sidecar file so that concurrent writers in separate processes are
    also serialised.
    """
    with _get_lock(path_str):
        lock_path = Path(path_str) / ".lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield


@dataclass
class HashPartitioner:
    """Partition rows by hashing a column into `num_groups` zero-padded buckets.

    Uses polars' ``Series.hash`` for vectorised, GIL-free partitioning. That hash
    is not stable across polars versions while bucket assignment is persisted on
    disk, so ``TableRepo`` samples stored rows before its first bucket-addressed
    operation and raises ``HashDriftError`` if they no longer hash to their bucket;
    ``TableRepo.rehash`` rewrites the layout.
    The computed column (``key``) is stripped before writing to files.
    """

    col: str
    num_groups: int = 128

    @property
    def key(self) -> str:
        return f"__pqr-hash-{self.col}-{self.num_groups}__"

    def add_to_df(self, df: pl.DataFrame) -> pl.DataFrame:
        width = len(str(self.num_groups - 1))
        return df.with_columns(
            (pl.col(self.col).cast(pl.String).hash() % self.num_groups)
            .cast(pl.String)
            .str.zfill(width)
            .alias(self.key)
        )


@dataclass
class TableRepo:
    """Persistent tabular store backed by Parquet or Arrow IPC files.

    Writes are partitioned by column(s) or hash bucket, with optional per-file
    record limits. Writers are serialised per directory, across threads and
    processes, by a ``threading`` lock and an ``fcntl`` lock on its ``.lock``
    file, and every file lands by an atomic rename; readers take no lock.

    Args:
        root_path: Root directory for all data files.
        id_col: Column, or columns in sort order, identifying a row. Required
            for ``replace_records``; enables sorted merge on ``extend`` when
            ``max_records == 0`` (no effect on the per-file append path). On
            equal keys, stored rows precede incoming ones and a batch keeps
            its own order: ``replace_records`` keeps the batch's last row.
            Must not be null: writes raise ``NullIdError``.
        dedup_cols: Columns forming a composite dedup key. When set, ``extend``
            drops duplicates after merging with existing data, keeping the
            stored row when ``id_col`` is set. Only effective when
            ``max_records == 0``; raises ``ValueError`` otherwise.
        partition_cols: Column name(s) to partition by, or a
            ``HashPartitioner`` for hash-based bucketing. Partition values
            are encoded as hive-style directories (``col=val/``).
        max_records: Maximum rows per file. ``0`` means one file per
            partition (unlimited rows). When ``> 0``, files are named
            ``file-<zero-padded-index><ext>``.
        ipc: Use Arrow IPC format instead of Parquet.
        compression: Compression codec passed to the writer
            (e.g. ``"zstd"``, ``"gzip"``). ``None`` uses the writer default.
        compression_level: Compression level for Parquet writers. ``None`` uses
            the codec default. Ignored for Arrow IPC.
    """

    root_path: Path
    id_col: str | list[str] | None = None
    dedup_cols: list[str] | None = None
    partition_cols: list[str] | HashPartitioner = field(default_factory=list)
    max_records: int = 0
    ipc: bool = False
    compression: str | None = None
    compression_level: int | None = None
    _buckets_verified: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.dedup_cols and self.max_records:
            raise ValueError("dedup_cols is not supported with max_records > 0")

    @cached_property
    def extension(self) -> str:
        return ".arrow" if self.ipc else ".parquet"

    @cached_property
    def id_cols(self) -> list[str]:
        """``id_col`` as a list; empty when unset."""
        if self.id_col is None:
            return []
        return [self.id_col] if isinstance(self.id_col, str) else list(self.id_col)

    # --- write ---

    def extend(self, df: pl.DataFrame) -> None:
        """Append rows to the store."""
        self._for_each_partition(df, self._extend_dir)

    def replace_records(self, df: pl.DataFrame) -> None:
        """Update rows with matching ``id_col``; append the rest.

        Requires ``id_col`` to be set. For multi-file partitions
        (``max_records > 0``) performs a full read-merge-rewrite.
        """
        assert self.id_cols, "replace_records requires id_col"
        self._for_each_partition(df, self._replace_dir)

    def replace_all(self, df: pl.DataFrame) -> None:
        """Purge and rewrite entirely with ``df``."""
        self.purge()
        self.extend(df)

    def purge_partition(self, partition_values: dict[str, Any]) -> None:
        """Delete all files in the matching partition(s)."""
        for d in {p.parent for p in self._partition_paths(partition_values)}:
            self._purge_dir(d)

    def replace_partition(self, df: pl.DataFrame) -> None:
        """Overwrite the partition(s) covered by ``df``, deleting existing files first.

        ``df`` must contain the partition column(s).
        """
        if not self._part_keys:
            raise ValueError("replace_partition requires partition_cols to be set")
        self._for_each_partition(df, self._replace_partition_dir)

    def purge(self) -> None:
        """Delete all data files."""
        for p in self.paths:
            p.unlink()

    def rehash(self) -> None:
        """Move every row of a ``HashPartitioner`` store into the bucket the
        installed polars hashes it to — the fix for ``HashDriftError``.

        Builds the new layout in a sibling ``<root>.rehash`` directory and swaps
        it in. Holds the whole store in memory; assumes no concurrent writers.
        """
        if self._hasher is None:
            raise ValueError("rehash requires a HashPartitioner")
        staging = self.root_path.with_name(self.root_path.name + ".rehash")
        if staging.exists():
            raise FileExistsError(f"{staging} left by an interrupted rehash")
        df = self.get_full_df()
        if df.is_empty():
            return
        replace(self, root_path=staging).extend(df)
        shutil.rmtree(self.root_path)
        staging.rename(self.root_path)
        self._buckets_verified = True

    # --- read ---

    def get_full_lf(self) -> pl.LazyFrame:
        """Lazy frame over all data in the store."""
        return self._concat_lf(self.paths)

    def get_full_df(self) -> pl.DataFrame:
        """Collect all data into a single DataFrame."""
        return self.get_full_lf().collect()

    def get_partition_lf(self, partitions: dict[str, Any]) -> pl.LazyFrame:
        """Lazy frame over partitions matching ``partitions`` dict.

        Keys absent from ``partitions`` are treated as wildcards.
        For ``HashPartitioner`` repos, use ``repo.partition_cols.key``
        as the dict key with the zero-padded bucket string as the value.
        """
        return self._concat_lf(self._partition_paths(partitions))

    def get_partition_df(self, partitions: dict[str, Any]) -> pl.DataFrame:
        """Collect partitions matching ``partitions`` dict into a DataFrame."""
        return self.get_partition_lf(partitions).collect()

    # --- iteration ---

    @property
    def paths(self) -> list[Path]:
        """All data file paths in the store, sorted so reads are deterministic."""
        return sorted(self.root_path.glob("**/*" + self.extension))

    @property
    def n_files(self) -> int:
        """Number of data files currently stored."""
        return len(list(self.paths))

    @property
    def lfs(self) -> Iterable[pl.LazyFrame]:
        """Lazy frame per data file."""
        return map(self._lazy_read, self.paths)

    @property
    def dfs(self) -> Iterable[pl.DataFrame]:
        """Collected DataFrame per data file."""
        return map(pl.LazyFrame.collect, self.lfs)

    # --- batch writers ---

    def get_extending_record_writer(
        self,
        batch_size: int = 1_000_000,
        schema: RecordSchema | None = None,
    ) -> "RecordWriter":
        """Writer that batches dicts and flushes via ``extend``."""
        return RecordWriter(self, batch_size, schema=schema)

    def get_replacing_record_writer(
        self,
        batch_size: int = 1_000_000,
        schema: RecordSchema | None = None,
    ) -> "RecordWriter":
        """Writer that batches dicts and flushes via ``replace_records``."""
        return RecordWriter(self, batch_size, TableRepo.replace_records, schema)

    def get_extending_df_writer(self, batch_size: int = 1_000_000) -> "DfBatchWriter":
        """Writer that batches DataFrames and flushes via ``extend``."""
        return DfBatchWriter(self, batch_size)

    def get_replacing_df_writer(self, batch_size: int = 1_000_000) -> "DfBatchWriter":
        """Writer that batches DataFrames and flushes via ``replace_records``."""
        return DfBatchWriter(self, batch_size, TableRepo.replace_records)

    # --- partition-level operations ---

    def map_partitions(
        self,
        fn: Callable[[pl.DataFrame], T],
        *,
        workers: int | None = None,
    ) -> list[T]:
        """Apply ``fn`` to each partition's collected DataFrame; return results.

        All files within a partition directory are combined before ``fn`` is
        called, so ``fn`` always receives a single DataFrame per partition.

        Args:
            fn: Function applied to each partition's collected DataFrame.
            workers: Thread-pool size. ``None`` = sequential. ``0`` uses
                ``os.cpu_count()`` threads; positive int fixes the pool size.
        """
        dirs = self._partition_dirs
        if not dirs:
            return []

        def _apply(d: Path) -> T:
            files = sorted(d.glob("*" + self.extension))
            return fn(self._concat_lf(files).collect())

        if workers is None:
            return [_apply(d) for d in dirs]

        n = workers if workers > 0 else None
        with ThreadPoolExecutor(max_workers=n) as pool:
            return list(pool.map(_apply, dirs))

    def compact(self, target_rows: int = 500_000) -> None:
        """Merge small files within each partition into ``target_rows``-sized files.

        Partitions with a single file are skipped. Useful after many small
        extends when ``max_records`` has caused file count to grow unboundedly.
        """
        for d in self._partition_dirs:
            with _dir_lock(str(d)):
                files = sorted(d.glob("*" + self.extension))
                if len(files) <= 1:
                    continue
                df = self._concat_lf(files).collect()
                for f in files:
                    f.unlink()
                for idx, offset in enumerate(range(0, max(len(df), 1), target_rows)):
                    self._write(
                        df.slice(offset, target_rows),
                        d / f"file-{idx:020d}{self.extension}",
                    )

    # --- internals ---

    def _concat_lf(self, paths: Iterable[Path]) -> pl.LazyFrame:
        """One lazy frame over ``paths``. Files sharing one schema are a single
        multi-file scan, whose I/O polars bounds; a concat of per-file scans runs
        every file's reader at once. Files whose columns differ are concatenated
        diagonally, giving the union of their columns. The schemas are read as
        the frame is built, so a file whose columns change before it is
        collected fails the collect."""
        paths = list(paths)
        if not paths:
            return pl.LazyFrame()
        if len(paths) == 1:
            return self._lazy_read(paths[0])
        schemas = (self._scan(path).collect_schema() for path in paths)
        first = next(schemas)
        if all(schema == first for schema in schemas):
            return self._scan(paths)
        return pl.concat(map(self._lazy_read, paths), how="diagonal")

    def _scan(self, source: Path | list[Path]) -> pl.LazyFrame:
        if self.ipc:
            return pl.scan_ipc(source)
        return pl.scan_parquet(source, hive_partitioning=False)

    def _lazy_read(self, path: Path) -> pl.LazyFrame:
        lf = self._scan(path)
        # only single-file partitions stay sorted; the append path does not sort
        return (
            lf.set_sorted(self.id_cols) if self.id_cols and not self.max_records else lf
        )

    def _write(self, data: pl.DataFrame | pl.LazyFrame, path: Path) -> None:
        """Write atomically; a LazyFrame (a merge with stored data) is streamed."""
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = path.with_name(path.name + ".tmp")
        kw: dict = {}
        if self.compression:
            kw["compression"] = self.compression
        if not self.ipc and self.compression_level is not None:
            kw["compression_level"] = self.compression_level
        if isinstance(data, pl.LazyFrame):
            (data.sink_ipc if self.ipc else data.sink_parquet)(staged, **kw)
        else:
            (data.write_ipc if self.ipc else data.write_parquet)(staged, **kw)
        os.replace(staged, path)

    def _sort(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        return lf.sort(self.id_cols, maintain_order=True)

    def _merge_sorted(self, old: pl.LazyFrame, new: pl.LazyFrame) -> pl.LazyFrame:
        """``old`` and the sorted ``new`` merged on ``id_cols``. ``merge_sorted``
        matches columns by position, so each side first takes the diagonal union's
        schema, the one the diagonal concat path writes."""
        new = self._sort(new)
        return pl.concat([old, new.clear()], how="diagonal").merge_sorted(
            pl.concat([old.clear(), new], how="diagonal"),
            key=self.id_cols,
            maintain_order=True,
        )

    def _merge_extend(self, new: pl.LazyFrame, old: pl.LazyFrame) -> pl.LazyFrame:
        if self.id_cols:
            out = self._merge_sorted(old, new)
        else:
            out = pl.concat([old, new], how="diagonal")
        if self.dedup_cols:
            # an ordered merge puts stored rows before incoming ones on equal keys,
            # so keep="first" keeps the stored row and maintain_order the sort
            out = out.unique(
                subset=self.dedup_cols,
                keep="first" if self.id_cols else "any",
                maintain_order=bool(self.id_cols),
            )
        return out

    def _merge_replace(
        self, new: pl.LazyFrame, old: pl.LazyFrame | None
    ) -> pl.LazyFrame:
        merged = self._sort(new) if old is None else self._merge_sorted(old, new)
        # sorted, so a key's rows are adjacent: keep the last row of each run
        last_of_run = pl.any_horizontal(
            pl.col(c).ne_missing(pl.col(c).shift(-1)) for c in self.id_cols
        )
        return merged.filter(last_of_run)

    def _for_each_partition(self, df: pl.DataFrame, handler: Callable) -> None:
        # polars' streaming merge_sorted misorders null keys on a single key column
        if null_ids := [c for c in self.id_cols if df[c].null_count()]:
            raise NullIdError(f"{self.root_path}: nulls in id column(s) {null_ids}")
        keys = self._part_keys
        if not keys:
            handler(df, self.root_path)
            return

        hasher = self._hasher
        if hasher is not None:
            self._verify_buckets(hasher)
            df = hasher.add_to_df(df)

        # a frame of one partition goes through whole: group_by would gather a copy
        # and drop its sorted flags, so the write would sort it again
        single = df.select(pl.struct(keys).n_unique()).item() == 1
        groups = [(df.select(keys).row(0), df)] if single else df.group_by(keys)
        for group_vals, group_df in groups:
            hive_parts = [f"{k}={v}" for k, v in zip(keys, group_vals)]
            part_dir = Path(self.root_path, *hive_parts)
            if hasher is not None:
                group_df = group_df.drop(keys)
            handler(group_df, part_dir)

    def _verify_buckets(self, hasher: HashPartitioner) -> None:
        if self._buckets_verified:
            return
        for d in self._partition_dirs[:HASH_CHECK_DIRS]:
            bucket = d.name.split("=", 1)[1]
            sample = (
                self._lazy_read(next(d.glob("*" + self.extension)))
                .select(hasher.col)
                .head(HASH_CHECK_ROWS)
                .collect()
            )
            if (hasher.add_to_df(sample)[hasher.key] != bucket).any():
                raise HashDriftError(
                    f"{self.root_path}: rows of bucket {bucket} hash elsewhere under "
                    f"polars {pl.__version__}; rewrite with TableRepo.rehash()"
                )
        self._buckets_verified = True

    def _extend_dir(self, df: pl.DataFrame, root: Path) -> None:
        with _dir_lock(str(root)):
            if self.max_records > 0:
                existing = sorted(root.glob("*" + self.extension))
                self._append_parts(df, root, existing)
            else:
                path = self._single_path(root)
                if not path.exists():
                    out = df
                    if self.dedup_cols:
                        out = out.unique(subset=self.dedup_cols, maintain_order=False)
                    if self.id_cols:
                        out = out.sort(self.id_cols, maintain_order=True)
                    self._write(out, path)
                else:
                    self._write(
                        self._merge_extend(df.lazy(), self._lazy_read(path)), path
                    )

    def _purge_dir(self, root: Path) -> None:
        with _dir_lock(str(root)):
            for p in root.glob("*" + self.extension):
                p.unlink()

    def _replace_partition_dir(self, df: pl.DataFrame, root: Path) -> None:
        self._purge_dir(root)
        self._extend_dir(df, root)

    def _replace_dir(self, df: pl.DataFrame, root: Path) -> None:
        with _dir_lock(str(root)):
            existing = sorted(root.glob("*" + self.extension))
            old = None
            if existing:
                old = self._concat_lf(existing)
                if self.max_records > 0:
                    old = self._sort(old)
            out = self._merge_replace(df.lazy(), old)
            if self.max_records > 0:
                out = out.collect()
                for p in existing:
                    p.unlink()
                self._append_parts(out, root, [])
            else:
                self._write(out, self._single_path(root))

    def _append_parts(self, df: pl.DataFrame, root: Path, existing: list[Path]) -> None:
        if existing:
            last = existing[-1]
            old = self._lazy_read(last).collect()
            spare = self.max_records - len(old)
            if spare > 0:
                merged = pl.concat([old, df.slice(0, spare)], how="diagonal")
                self._write(merged, last)
                df = df.slice(spare)
        while len(df) > 0:
            new_path = root / f"file-{len(existing):020d}{self.extension}"
            self._write(df.slice(0, self.max_records), new_path)
            df = df.slice(self.max_records)
            existing.append(new_path)

    def _partition_paths(self, partitions: dict[str, Any]) -> Iterable[Path]:
        keys = self._part_keys
        if not keys:
            return []
        if self._hasher is not None:
            self._verify_buckets(self._hasher)
        g = "/".join(f"{c}={partitions.get(c, '*')}" for c in keys)
        return self.root_path.glob(f"{g}/*{self.extension}")

    def _single_path(self, root: Path) -> Path:
        return (root / FILE_NAME).with_suffix(self.extension)

    @property
    def _partition_dirs(self) -> list[Path]:
        seen: set[Path] = set()
        result = []
        for p in self.paths:
            d = p.parent
            if d not in seen:
                seen.add(d)
                result.append(d)
        return result

    @cached_property
    def _hasher(self) -> HashPartitioner | None:
        pc = self.partition_cols
        return pc if isinstance(pc, HashPartitioner) else None

    @cached_property
    def _part_keys(self) -> list[str]:
        if not self.partition_cols:
            return []
        if self._hasher is not None:
            return [self._hasher.key]
        return list(self.partition_cols)


@dataclass
class RecordWriter:
    """Accumulates dict records and flushes to a ``TableRepo`` in batches.

    Use as a context manager to guarantee the final partial batch is flushed.

    Args:
        trepo: Target repository.
        batch_size: Flush when this many records have been accumulated.
        writer_fn: ``TableRepo`` method to call on flush. Defaults to ``extend``.
        schema: Column dtypes each batch is built with, a key a record lacks
            as null; a record with a key outside it raises ``UnknownKeyError``
            as it is added, and a value that does not fit its dtype fails the
            flush. Without it, dtypes are inferred from each batch's first rows.
    """

    trepo: TableRepo
    batch_size: int = 1_000_000
    writer_fn: Callable | None = None
    schema: RecordSchema | None = None

    def __post_init__(self):
        if self.writer_fn is None:
            self.writer_fn = TableRepo.extend
        self._batch: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def add_to_batch(self, record: dict) -> None:
        if self.schema is not None and not record.keys() <= self.schema.keys():
            unknown = sorted(map(str, record.keys() - self.schema.keys()))
            raise UnknownKeyError(f"keys outside the schema: {unknown}")
        self._batch.append(record)
        if len(self._batch) >= self.batch_size:
            self._flush()

    def close(self) -> None:
        if self._batch:
            self._flush()

    def _flush(self) -> None:
        self.writer_fn(self.trepo, self._frame())
        self._batch = []

    def _frame(self) -> pl.DataFrame:
        if self.schema is None:
            return pl.DataFrame(self._batch)
        # by column: built from rows, a value that does not fit is cast or nulled
        columns = {key: [r.get(key) for r in self._batch] for key in self.schema}
        return pl.DataFrame(columns, schema=self.schema)


@dataclass
class DfBatchWriter:
    """Accumulates DataFrames and flushes to a ``TableRepo`` in batches.

    Record count is tracked by row count across accumulated DataFrames.

    Args:
        trepo: Target repository.
        batch_size: Flush when total accumulated rows reach this threshold.
        writer_fn: ``TableRepo`` method to call on flush. Defaults to ``extend``.
    """

    trepo: TableRepo
    batch_size: int = 1_000_000
    writer_fn: Callable | None = None

    def __post_init__(self):
        if self.writer_fn is None:
            self.writer_fn = TableRepo.extend
        self._batch: list[pl.DataFrame] = []
        self._count: int = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def add_to_batch(self, df: pl.DataFrame) -> None:
        self._batch.append(df)
        self._count += len(df)
        if self._count >= self.batch_size:
            self._flush()

    def close(self) -> None:
        if self._batch:
            self._flush()

    def _flush(self) -> None:
        self.writer_fn(self.trepo, pl.concat(self._batch, how="diagonal"))
        self._batch = []
        self._count = 0
