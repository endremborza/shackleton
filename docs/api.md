# shackleton

Polars-based persistent tabular store backed by Parquet or Arrow IPC files.

## `DfBatchWriter`
Accumulates DataFrames and flushes to a ``TableRepo`` in batches.

    Record count is tracked by row count across accumulated DataFrames.

    Args:
        trepo: Target repository.
        batch_size: Flush when total accumulated rows reach this threshold.
        writer_fn: ``TableRepo`` method to call on flush. Defaults to ``extend``.

### `add_to_batch(self, df: polars.dataframe.frame.DataFrame) -> None`

### `close(self) -> None`

## `HashDriftError`
Stored rows sit in buckets the installed polars no longer hashes them to.

## `HashPartitioner`
Partition rows by hashing a column into `num_groups` zero-padded buckets.

    Uses polars' ``Series.hash`` for vectorised, GIL-free partitioning. That hash
    is not stable across polars versions while bucket assignment is persisted on
    disk, so ``TableRepo`` samples stored rows before its first bucket-addressed
    operation and raises ``HashDriftError`` if they no longer hash to their bucket;
    ``TableRepo.rehash`` rewrites the layout.
    The computed column (``key``) is stripped before writing to files.

### `add_to_df(self, df: polars.dataframe.frame.DataFrame) -> polars.dataframe.frame.DataFrame`

## `NullIdError`
A written batch has nulls in an ``id_col`` column.

## `RecordWriter`
Accumulates dict records and flushes to a ``TableRepo`` in batches.

    Use as a context manager to guarantee the final partial batch is flushed.

    Args:
        trepo: Target repository.
        batch_size: Flush when this many records have been accumulated.
        writer_fn: ``TableRepo`` method to call on flush. Defaults to ``extend``.
        schema: Column dtypes each batch is built with, a key a record lacks
            as null; a record with a key outside it raises ``UnknownKeyError``
            as it is added, and a value that does not fit its dtype fails the
            flush. Without it, dtypes are inferred from each batch's first rows.

### `add_to_batch(self, record: dict) -> None`

### `close(self) -> None`

## `TableRepo`
Persistent tabular store backed by Parquet or Arrow IPC files.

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

### `compact(self, target_rows: int = 500000) -> None`
Merge small files within each partition into ``target_rows``-sized files.

        Partitions with a single file are skipped. Useful after many small
        extends when ``max_records`` has caused file count to grow unboundedly.

### `extend(self, df: polars.dataframe.frame.DataFrame) -> None`
Append rows to the store.

### `get_extending_df_writer(self, batch_size: int = 1000000) -> 'DfBatchWriter'`
Writer that batches DataFrames and flushes via ``extend``.

### `get_extending_record_writer(self, batch_size: int = 1000000, schema: Optional[Mapping[str, polars.datatypes.classes.DataType | type[polars.datatypes.classes.DataType]]] = None) -> 'RecordWriter'`
Writer that batches dicts and flushes via ``extend``.

### `get_full_df(self) -> polars.dataframe.frame.DataFrame`
Collect all data into a single DataFrame.

### `get_full_lf(self) -> polars.lazyframe.frame.LazyFrame`
Lazy frame over all data in the store.

### `get_partition_df(self, partitions: dict[str, typing.Any]) -> polars.dataframe.frame.DataFrame`
Collect partitions matching ``partitions`` dict into a DataFrame.

### `get_partition_lf(self, partitions: dict[str, typing.Any]) -> polars.lazyframe.frame.LazyFrame`
Lazy frame over partitions matching ``partitions`` dict.

        Keys absent from ``partitions`` are treated as wildcards.
        For ``HashPartitioner`` repos, use ``repo.partition_cols.key``
        as the dict key with the zero-padded bucket string as the value.

### `get_replacing_df_writer(self, batch_size: int = 1000000) -> 'DfBatchWriter'`
Writer that batches DataFrames and flushes via ``replace_records``.

### `get_replacing_record_writer(self, batch_size: int = 1000000, schema: Optional[Mapping[str, polars.datatypes.classes.DataType | type[polars.datatypes.classes.DataType]]] = None) -> 'RecordWriter'`
Writer that batches dicts and flushes via ``replace_records``.

### `map_partitions(self, fn: Callable[[polars.dataframe.frame.DataFrame], ~T], *, workers: int | None = None) -> list[~T]`
Apply ``fn`` to each partition's collected DataFrame; return results.

        All files within a partition directory are combined before ``fn`` is
        called, so ``fn`` always receives a single DataFrame per partition.

        Args:
            fn: Function applied to each partition's collected DataFrame.
            workers: Thread-pool size. ``None`` = sequential. ``0`` uses
                ``os.cpu_count()`` threads; positive int fixes the pool size.

### `purge(self) -> None`
Delete all data files.

### `purge_partition(self, partition_values: dict[str, typing.Any]) -> None`
Delete all files in the matching partition(s).

### `rehash(self) -> None`
Move every row of a ``HashPartitioner`` store into the bucket the
        installed polars hashes it to — the fix for ``HashDriftError``.

        Builds the new layout in a sibling ``<root>.rehash`` directory and swaps
        it in. Holds the whole store in memory; assumes no concurrent writers.

### `replace_all(self, df: polars.dataframe.frame.DataFrame) -> None`
Purge and rewrite entirely with ``df``.

### `replace_partition(self, df: polars.dataframe.frame.DataFrame) -> None`
Overwrite the partition(s) covered by ``df``, deleting existing files first.

        ``df`` must contain the partition column(s).

### `replace_records(self, df: polars.dataframe.frame.DataFrame) -> None`
Update rows with matching ``id_col``; append the rest.

        Requires ``id_col`` to be set. For multi-file partitions
        (``max_records > 0``) performs a full read-merge-rewrite.

## `TableShack`
Persistent tabular store backed by Parquet or Arrow IPC files.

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

### `compact(self, target_rows: int = 500000) -> None`
Merge small files within each partition into ``target_rows``-sized files.

        Partitions with a single file are skipped. Useful after many small
        extends when ``max_records`` has caused file count to grow unboundedly.

### `extend(self, df: polars.dataframe.frame.DataFrame) -> None`
Append rows to the store.

### `get_extending_df_writer(self, batch_size: int = 1000000) -> 'DfBatchWriter'`
Writer that batches DataFrames and flushes via ``extend``.

### `get_extending_record_writer(self, batch_size: int = 1000000, schema: Optional[Mapping[str, polars.datatypes.classes.DataType | type[polars.datatypes.classes.DataType]]] = None) -> 'RecordWriter'`
Writer that batches dicts and flushes via ``extend``.

### `get_full_df(self) -> polars.dataframe.frame.DataFrame`
Collect all data into a single DataFrame.

### `get_full_lf(self) -> polars.lazyframe.frame.LazyFrame`
Lazy frame over all data in the store.

### `get_partition_df(self, partitions: dict[str, typing.Any]) -> polars.dataframe.frame.DataFrame`
Collect partitions matching ``partitions`` dict into a DataFrame.

### `get_partition_lf(self, partitions: dict[str, typing.Any]) -> polars.lazyframe.frame.LazyFrame`
Lazy frame over partitions matching ``partitions`` dict.

        Keys absent from ``partitions`` are treated as wildcards.
        For ``HashPartitioner`` repos, use ``repo.partition_cols.key``
        as the dict key with the zero-padded bucket string as the value.

### `get_replacing_df_writer(self, batch_size: int = 1000000) -> 'DfBatchWriter'`
Writer that batches DataFrames and flushes via ``replace_records``.

### `get_replacing_record_writer(self, batch_size: int = 1000000, schema: Optional[Mapping[str, polars.datatypes.classes.DataType | type[polars.datatypes.classes.DataType]]] = None) -> 'RecordWriter'`
Writer that batches dicts and flushes via ``replace_records``.

### `map_partitions(self, fn: Callable[[polars.dataframe.frame.DataFrame], ~T], *, workers: int | None = None) -> list[~T]`
Apply ``fn`` to each partition's collected DataFrame; return results.

        All files within a partition directory are combined before ``fn`` is
        called, so ``fn`` always receives a single DataFrame per partition.

        Args:
            fn: Function applied to each partition's collected DataFrame.
            workers: Thread-pool size. ``None`` = sequential. ``0`` uses
                ``os.cpu_count()`` threads; positive int fixes the pool size.

### `purge(self) -> None`
Delete all data files.

### `purge_partition(self, partition_values: dict[str, typing.Any]) -> None`
Delete all files in the matching partition(s).

### `rehash(self) -> None`
Move every row of a ``HashPartitioner`` store into the bucket the
        installed polars hashes it to — the fix for ``HashDriftError``.

        Builds the new layout in a sibling ``<root>.rehash`` directory and swaps
        it in. Holds the whole store in memory; assumes no concurrent writers.

### `replace_all(self, df: polars.dataframe.frame.DataFrame) -> None`
Purge and rewrite entirely with ``df``.

### `replace_partition(self, df: polars.dataframe.frame.DataFrame) -> None`
Overwrite the partition(s) covered by ``df``, deleting existing files first.

        ``df`` must contain the partition column(s).

### `replace_records(self, df: polars.dataframe.frame.DataFrame) -> None`
Update rows with matching ``id_col``; append the rest.

        Requires ``id_col`` to be set. For multi-file partitions
        (``max_records > 0``) performs a full read-merge-rewrite.

## `UnknownKeyError`
A record has a key its ``RecordWriter``'s schema does not name.
