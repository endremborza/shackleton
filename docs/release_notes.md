## v2.2.0

- Record writers take an optional `schema`: `RecordWriter`, `get_extending_record_writer` and `get_replacing_record_writer` build every batch with it, column by column, so an all-null first batch no longer stores a `Null` column that breaks later typed writes. A key a record lacks is null.
- With a `schema`, `add_to_batch` raises the new `UnknownKeyError` (exported) as a record with a key outside it is added, and the rest of the batch still flushes. A value that does not fit its dtype raises at the flush with polars' error instead of being cast or nulled. An int in a float column still fits.
- Reads over files that share one schema are now a single multi-file scan, which polars bounds for I/O. Files whose columns differ still read as the union of their columns.
- A lazy frame over several files is tied to their columns as it was built: a schema-evolving write (one that adds, drops or retypes a column) before the collect fails it with `ColumnNotFoundError` or `SchemaError`.
- The docs now say writers are serialised across threads and processes, and readers take no lock. `replace_partition` is no longer described as atomic: it is a purge followed by an extend.

---

## v2.1.0

- `id_col` merges now match columns by name instead of position, so a batch whose columns arrive reordered, or that adds or drops columns, merges correctly instead of merging wrong or failing.
- Writing a null value into an `id_col` column now raises the new exported `NullIdError` instead of silently misordering the merge.
- A batch that lands entirely in one partition is no longer re-sorted on write, fixing a case where it lost its already-sorted order.

---

## v2.0.1

- Fixed composite-key merges to be order-exact: stored rows now reliably come before incoming ones on equal keys, where polars' streaming engine could previously reorder ties.
- Fixed `replace_records` to work against a partition with no stored data yet.
- Writes are now atomic: data is staged to a temp file and moved into place with `os.replace`, so a crash mid-merge can no longer leave a partially-written file.
- Fixed partitions to be flagged sorted on read only when they are a single file, since appended parts are unsorted and were previously mis-flagged.

---

## v2.0.0

- **Breaking:** requires polars ≥2; existing `HashPartitioner` stores built under older polars versions will raise `HashDriftError` on their next bucket-addressed operation until migrated.
- Detects hash bucket drift before writes, `get_partition_*` and `purge_partition`, and adds `TableRepo.rehash()` to rebuild a store under the installed polars' hashing; full reads are unaffected and skip the check.
- `id_col` now accepts a list of columns for composite-key merges and dedup.
- Merges are now order-exact: on equal keys stored rows precede incoming ones, so `extend` with `dedup_cols` keeps the stored row and `replace_records` keeps the batch's last row instead of an arbitrary one.
- Writes are now staged to a temp file and atomically renamed into place, and merges with existing data stream instead of collecting fully in memory.
- `paths` are now returned sorted, so reads are deterministic.

---

## v1.2.0

deduped

---

## v1.1.0

realign, simplify
