# ADR-0002: Parallel immutable raw store; `MarketStore` stays the operational view (OD-02)

Status: Accepted in principle (owner, 23 December).

## Context

`MarketStore.upsert_bars` overwrites a revised bar with `UPDATE bars SET ... WHERE provider=? AND asset_class=? AND symbol=? AND timespan=? AND multiplier=? AND adjusted=? AND ts=?` (`src/marketdata/storage.py`, line 137), so a provider revision destroys the earlier value and a point-in-time reconstruction of prices is impossible. `data/raw` is committed and immutable by convention only (`data/README.md`: "refuses to overwrite without --force").

## Decision

1. First implementation: a NEW append-only, content-addressed raw store in `dataplatform` (ADR-0008). Objects are stored byte-for-byte as received (P24.02.01); each object has a SHA-256, a manifest record and a revision chain; nothing is updated or deleted; `verify` recomputes every hash.
2. Revisions are appended with the temporal contract of ADR-0001: a revised value is a new revision of the same `(source, instrument, field, valid_time)` with its own `publication_time`, `receipt_time`, `ingestion_time`; `as_of(known_at)` returns the latest revision with `available_time <= known_at` (as the bitemporal store does today).
3. `MarketStore` is NOT modified in Wave 1. It remains the operational view; a bridge (P24.03.02) can project raw-store revisions into it.
4. A later `MarketStore` schema migration (append revisions instead of `UPDATE`) requires: fixture-based migration tests on a built fixture database (none ships), backward-compatible readers, and independent verification.

## Alternatives rejected

Changing `upsert_bars` first (OD-02 option a): irreversible on existing user databases, unverifiable without a fixture, and the owner chose option b first.

## Consequences

Two stores hold bars during the migration; the raw store is the source of truth for revisions, `MarketStore` the source for the current UI. The licence gate (ADR-0005) applies to the raw store because it holds provider bytes; storage rights must be `granted` before an object is written (unknown = denied; synthetic and authorised fixtures only, OD-03).

## Required tests

Append-only (UPDATE/DELETE refused, as the bitemporal triggers do); idempotent re-ingestion of identical bytes returns the same object id; corrupt a stored byte and `verify` names the object; revision chain order; as-of retrieval over a three-revision fixture; crash-resume (kill test) leaves no partial object visible; no network access in any test.

## Reconciliation with the merged implementation (tip dbe4533)

`src/dataplatform/rawstore.py` (P24.02.01, Implemented, unverified) already provides the write-once, content-addressed object store (`objects/<aa>/<sha256>`, mode 0444, exclusive link) and the immutable fetch record with redacted parameters, an `audit()` and a gated `export_bundle`. It carries the OD-01 timestamps as separate optional facts. Not yet provided, and therefore the remaining Wave 1 scope of this ADR: append-only revision chains keyed by dataset and valid time (P24.02.02), immutable dataset manifests with checksums (P24.05.01), as-of retrieval over revisions (P24.05.02), and wiring of any downloader into the store (no adapter writes to it today; each adapter needs its own decision and a retention review). The module-level CAS is a minimal one inside `dataplatform` because layer 2 cannot import `ops.store.ArtifactStore` (layer 5). `MarketStore` is untouched.
