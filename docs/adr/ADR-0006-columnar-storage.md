# ADR-0006: Columnar event storage with pyarrow/Parquet only (OD-13)

Status: Accepted (owner, 23 December).

## Decision

Event-level storage (P24.09.01) and dataset versions use Parquet through `pyarrow`, which is already a base dependency (`pyarrow>=14.0`; 27.0.0 installed; used by `DatasetVersions`, `marketdata` and `fundamentals/pitstore.py`). DuckDB stays an optional extra of the fundamentals lab (`fundamentals-extras`) and is not promoted; Polars is not added. No new required dependency.

## Constraints that follow

Partitioning, row-group size and compression are explicit, recorded in the dataset manifest and part of the content hash only through the logical content, not the file bytes (two writers of the same logical data must produce the same `dataset_hash`; the file hash is recorded separately as `file_sha256`, as `DatasetVersions` does today). Schema version in every file footer (P24.11.01). Reading never needs more than pyarrow.

## Open assumption

Parquet files are not byte-reproducible across pyarrow versions; therefore identity is the logical-content hash, and the file hash is an integrity check for one file, not an identity.
