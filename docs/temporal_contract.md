# Canonical temporal contract (ADR-0001, OD-01)

Status: **Implemented — unverified** (no independent verification). Module `src/dataplatform/temporal.py` (layer 2, pure data, imports only `utils.timeparse`); bridge adapters `src/research/temporal_bridge.py` (layer 6). Tests: `tests/test_dataplatform_temporal.py` (42), `tests/test_research_temporal_bridge.py` (9). Nothing here reads real data, contacts a provider or changes the engine, `BitemporalStore` or `MarketStore`.

## 1. The fields

| field | meaning | typical source today |
|---|---|---|
| `event_time` | when the thing happened | engine `timestamp`; MBO `ts_event` (P27.1.01, not built) |
| `valid_time` / `valid_end` | instant, or half-open `[valid_time, valid_end)`, the value describes | bitemporal `valid_time`; raw store `valid_time` |
| `publication_time` | when the SOURCE made it public | raw store `publication_time` |
| `receipt_time` | when THIS platform received the bytes | raw store `retrieved_at` |
| `known_time` | when the platform (store) first knew it | bitemporal `known_time` |
| `available_time` | when a decision maker may use it: usable at `t` iff `available_time <= t` | engine `available_at`; raw store `available_at` |
| `revision_time`, `revision_id` | when a revision was issued; its ordinal or label | raw store `revision` (label only); bitemporal `revision` counter |
| `ingestion_time` | when the platform WROTE it | raw store `ingestion_time` |
| `latency_policy` | text; if present, `known_time <= available_time` is enforced | set by adapters that assume `available = known` |

Rules: every timestamp is timezone-aware UTC; a naive input is refused (`normalise_utc(naive="refuse")`, the default); a missing field stays `None` and no constructor, factory, `replace`, adapter or view fills it from another; a datum without `available_time` is never visible (fail closed). Numbers, "now"-like words and texts without a year are refused by `utils.timeparse`, which `normalise_utc` reuses.

## 2. Ordering invariants (`INVARIANTS`, profile `STRICT`)

`event <= publication`; `publication <= receipt`; `publication <= available`; `receipt <= known`; `receipt <= ingestion`; `known <= available` only with a declared `latency_policy`; `publication <= revision_time`; `valid_time < valid_end` and an interval needs a start. Non-strict. An invariant that names an absent field is not checked. A violation is a `TemporalError` (a `ValueError`); nothing is repaired. The raw store uses the `RAWSTORE` profile (below).

## 3. Views

* `as_of(records, t, key=)`: per key, the record with greatest `(available_time, revision_time, position)` among those with `available_time <= t`. A delayed publication is invisible between event and availability; a revision is visible only from its availability; a later vintage never changes an earlier `t`. Invalid records are refused, not skipped.
* `replay_views(records)`: records in receipt order, view maintained incrementally (pending heap + running maximum), at every step equal to the batch view of `as_of`; under STRICT with a latency policy a record received after `t` cannot be available at `t`, so the view over all records equals the view over the received prefix (property-tested).
* `check_revision_chain(chain)`: ids present and distinct, `revision_time` and `available_time` non-decreasing.

## 4. Raw store (unchanged behaviour)

`RawStore._temporal` now builds a `TemporalRecord` and validates it with `RAWSTORE`: only `publication <= receipt`, `publication <= available_at`, `receipt <= ingestion`, in that order, with the exact messages used before; stored field names (`available_at`, `revision`, `retrieved_at`) and the millisecond `Z` text are unchanged; a naive time is still read as UTC (`naive="utc"`, the legacy rule). The existing `tests/test_dataplatform_*` suites pass unchanged (130 non-browser tests).

**Open point.** The raw store's `known_time` is source-side knowability ("when a user of the source could know it") and may precede our receipt; the contract's `known_time` is platform knowledge and must not (`receipt <= known`). The two meanings share a name. They are not merged: the store keeps its profile, STRICT is for records built by adapters. A later schema change should rename the store field or add `platform_known_time`; this needs an owner decision (it changes stored records).

## 5. Bridge adapters (read-only; `src/research/temporal_bridge.py`)

* Engine frame (`marketdata.schema.normalise_events`): `timestamp -> event_time`, `available_at -> available_time` (required), `revision -> revision_id`. `vendor_timestamp` is not mapped (publication or receipt is unknown). Naive engine clocks are read as UTC, as the engine does. An engine `Event` of kind `market` yields its `available_time` from `ts_ns`; other kinds are refused. `to_engine_event_row` refuses a record with fields the frame cannot hold.
* `BitemporalStore` rows: `valid_time`, `known_time`, `revision -> revision_id`; `available_time = known_time` as a recorded assumption (`latency_policy`); `event_time = valid_time` only with `point_observation=True`. `bitemporal_records(store, ...)` reads `all_revisions`; `as_of(records, t)` then equals `BitemporalStore.as_of` at every tested grid time (value, `known_time`, revision). `to_bitemporal_row` refuses publication/receipt/ingestion/revision times and `available != known`.
* The store has no receipt time: replaying its rows is refused unless the caller states a receipt time explicitly.

## 6. Limitations

* No catalogue or manifest uses the contract yet; P24.08.01's "model trained with latest-vintage data is labelled revised-data" and P24.02.02's MarketStore bar revisions are NOT done (MarketStore is out of scope by OD-02).
* The store rounds `known_time` up to the millisecond; the contract-vs-store parity test uses a 12-hour grid and ms-aligned stamps.
* `event <= publication` is strict; forward-dated releases (expected values) need a separate record type (ADR open assumption).
* `latency_policy` is free text, not a machine-checked policy.
* Property tests use a bounded deterministic hypothesis profile (60 examples, `derandomize=True`); they sample, they do not prove.
* No empirical claim: all fixtures are synthetic.
