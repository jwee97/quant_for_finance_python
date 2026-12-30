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

* No catalogue or manifest uses the contract yet; P24.08.01's "model trained with latest-vintage data is labelled revised-data" is done for the experiment manifest (section 9); P24.02.02's MarketStore bar revisions are NOT done (MarketStore is out of scope by OD-02).
* The store rounds `known_time` up to the millisecond; the contract-vs-store parity test uses a 12-hour grid and ms-aligned stamps.
* `event <= publication` is strict; forward-dated releases (expected values) need a separate record type (ADR open assumption).
* `latency_policy` is free text, not a machine-checked policy.
* Property tests use a bounded deterministic hypothesis profile (60 examples, `derandomize=True`); they sample, they do not prove.
* No empirical claim: all fixtures are synthetic.

## 7. Schema version 2 (owner directive Part B items 4-7; implemented, unverified)

Modules: `src/dataplatform/temporal_v2.py` (records, estimates, timezone policy, migration), `src/dataplatform/latency.py` (structured latency policy). Tests: `tests/test_phase2_temporal_v2.py`, `tests/test_phase2_latency_policy.py`, `tests/test_time_parse_sweep_temporal_v2.py`. v1 (`temporal.py`) is unchanged; no stored record is rewritten.

**Fields** (all optional, tz-aware UTC nanoseconds): `event_time`, `valid_time` / `valid_end`, `source_published_at`, `source_known_at`, `received_at`, `ingested_at`, `available_at`, `revision_time`, `decision_time`; `revision_id`; `estimates`; `latency_policy`. A missing field stays missing. A field may instead be carried with an `Estimate(field, method, basis, note)`: `status(field)` is then `estimated`, never `observed`. `received_at` and `ingested_at` can NEVER be estimated: a receipt time is observed or absent.

**Migration of v1 names.** `publication_time -> source_published_at`, `receipt_time -> received_at`, `ingestion_time -> ingested_at`, `available_time -> available_at`. v1 `known_time` is ambiguous (raw store: source-side knowability; bitemporal adapters: platform availability assumed equal) and is split by an explicit statement `known_time_as` in `{source_known_at, available_at}`; a reader refuses to guess. A v1 text `latency_policy` becomes a `legacy_unstructured` policy; availability taken from a v1 `known_time` is an `Estimate`. `read_record` reads any stored version (no `schema_version` = v1; 2 = v2; anything else is refused), is idempotent and never writes.

**Two record types.** `TemporalRecordV2` (observed historical) carries the invariants `event <= source_known`, `event <= published`, `source_known <= available`, `published <= available`, `published <= received`, `source_known <= received`, `received <= ingested`, `published <= revision_time`, `available <= decision_time`, and the interval rule. It does NOT require `received <= available` (a backfill is received after the fact). `ScheduledRecord` (`scheduled_announcement`, `forecast`, `future_effective`) has no `event_time`; its own constraints are in its docstring (e.g. `effective_time` may precede or follow publication, and the item is *in force* only when available and effective).

**Naive timestamps.** `to_utc_ns` refuses a naive time with a clear error. A legacy provider declares a `TimezonePolicy(name, IANA zone, ambiguous, nonexistent)`; the defaults reject a DST-fold (ambiguous) and a DST-gap (non-existent) local time; `earlier`/`later` and `shift_forward`/`shift_backward` are explicit choices. Instants outside the nanosecond range (years 1677-2262) are refused, never wrapped. `instant_key` is the injective canonical text of an instant. `revisions.py` still reads naive times as UTC (legacy behaviour, unchanged); a strict research boundary should call `to_utc_ns` first (not yet wired: see KNOWN_LIMITATIONS).

**Latency policy.** `LatencyPolicy(policy_id, version, basis observed|assumed, source, timestamp_fields, DelayRule(fixed | business_day_lag | calendar_days_after), data_type, assumptions, uncertainty, fallback)`; `derive`/`apply` give an availability labelled `observed` (only when the policy is `observed` and every base field is observed) or `estimated`; missing timing fails CLOSED in a formal build (`gate_build(mode="formal")` raises) and is warned and labelled `timing_missing` in an exploratory one; nothing is invented. `adapt_legacy_text` is the documented legacy adapter; its policy can never satisfy a formal claim. The provider registry rows have no latency field (only `pit_capability`), so nothing there changed.

## 8. Fix round (after independent verification; Implemented, unverified)

* Gap rule. `nonexistent="shift_forward"` is the first valid instant AFTER the gap (the UTC second at which the gap ends, found from the zone's own offsets, so a whole skipped day such as Pacific/Apia 2011-12-30 and a 30-minute gap such as Lord Howe are handled); `shift_backward` is ONE NANOSECOND before that instant. Neither depends on the resolution of the input (text, microsecond or nanosecond). pandas' own `nonexistent=` shifting is not used (it shifts by one input unit and, for Lord Howe, lands on 03:00 instead of 02:30).
* `strict_append` requires no `received_at` but never invents one: without it the fetch record holds the fixed placeholder `1970-01-01T00:00:00.000Z` and `params.receipt_recorded = false` (the revision body and chain hashes are those of a normal append; the verified `RevisionStore` is untouched). The placeholder is not a receipt time.
* `DelayRule.apply` refuses a missing, naive or non-instant base; results outside the nanosecond range are `LatencyError`; `AvailabilityResult` validates its types; `gate_build` requires the attached structured policy to reproduce the record's `available_at` and agree with its observed label.
* `DatasetVersions` manifests carry `schema_version` (1); manifests written before are version 0 (no key), are read and verified as before, and are never rewritten; unknown or future versions fail verification (`manifest_schema_version`). Version ids, content hashes and `experiment_manifest` ids do not depend on the field.


## 9. Round 4: store-derived vintage, raw-record schemas, exact cache hits (Implemented, unverified)

* **Vintage from the store (P24.08.01).** `research.temporal_bridge.read_revisions(store, mode, ...)` performs the read and returns a `VintageReceipt` whose vintage (`point_in_time`, `as_of`, `first_release`, `latest_vintage`) is what the READ was, not what the caller typed (`point_in_time`/`as_of` need `known_at`; `latest_vintage` refuses one). `run_manifest.build_manifest(vintage_receipts=...)` takes the vintages from the receipts (`vintage_provenance.source = "store_receipt"`), a caller-typed mapping is `declared`, and an omitted one is `unstated` (label `vintage-unspecified`). A model trained on `latest_vintage` data carries the `revised-data` label. A formal or promotion manifest REFUSES both `revised-data` and `vintage-unspecified`. A receipt is an unsealed in-process value (a hand-built one is possible, though `vintage.from_receipts` refuses anything that is not a `VintageReceipt`).
* **Execution identity v3.** `identity_v2.execution_identity_v3` hashes the exec-v2 parts plus the per-input vintage under the new scheme `exec-v3:`; the exec-v2 value of the same parts is unchanged. The manifest records it as `vintage_provenance.execution_identity_v3`; the cache accepts exec-v2 and exec-v3 keys.
* **Raw fetch records.** `rawstore.migrate_record` reads a record through a migration registry (`MIGRATIONS`): schema 0 (no `schema` field) migrates to 1 as a view (the file is never rewritten), schema 1 is current, a future, non-integer, negative or unmigratable version is `RawStoreSchemaError` (audit kind `record_schema`).
* **Cache hits are exact.** Payloads are stored with a tagged encoding (tuples, dicts with non-text keys, bytes, numpy scalars and arrays) and refused when they cannot round-trip; plain JSON payload hashes are unchanged, `{1: 'a'}` and `{'1': 'a'}` no longer share a hash. For the formal tier the consumed-holdout ledger is mandatory on `put` and `get`.
* **Sealed verdicts and the verdict walk.** `judge()` fails closed for a policy-gated node (even when the caller omits `policy_id`): formal needs `judge_benchmarked`. Every `run_formal` verdict is sealed with the durable lab integrity key (`ml.deep.integrity`); with no durable key a formal verdict is refused. A formal or promotion manifest verifies every `run_formal` seal. `experiment.nodes.judge_spec` walks a validated spec in dependency order through `judge_benchmarked`; there is still no component executor, so it is the path a future executor must obtain its per-node permission from.
* **Contract adapter.** `to_experiment_manifest_contract` refuses a zone-less `created` through the shared strict gate.
* **Not done:** Date and Decimal columns in dataset-v3 (still refused with `TypeError`, fail closed); the seal is only as strong as the integrity key file (anyone who can read it can forge one).


## 10. Round 6: explicit tier of gated nodes, transitive untiered lineage, trivial seal keys (Implemented, unverified)

* **Gated node, no tier.** A policy-gated claim-bearing node (a trainer covered by the benchmark registry) judged with `requested_tier=None` is no longer `run_unclaimed`. It receives the explicit EXPLORATORY status (the verdict reason says so): unvalidated, tainted by its own node id, unsealed; the operator floor (`QUANT_BENCHMARK_GATE=enforce`) refuses it, so under the floor a tier is effectively required. Formal still needs `judge_benchmarked` and a verified benchmark record.
* **Transitive untiered lineage.** A claim-bearing node without a gate that runs with no tier stays `unclaimed` but its label carries the data flag `untiered_lineage`. Neutral and mathematical nodes inherit the flag through the normal data-flag union, so a formal request at any depth below such a node is refused by `judge()`, and `build_manifest` refuses a formal or promotion run over any node carrying it. A legacy label with role `claim_bearing_artifact` and `claim_bearing = False` is treated the same.
* **Trivial seal keys.** A verdict seal key that is a single repeated byte or a repeated unit of at most 8 bytes (`'z'*32`, `'ab'*32` as hex, `'abcd'*16`) is refused even at 32 bytes or more: a byte floor is not entropy. There is no switch: legacy tests that used `'ab'*32` were retired (tests/retired_temporal5.txt) and their unedited bodies re-run under a varied key (tests/test_phase2_temporal_v5_rerun_key.py).


## 11. Round 7: stored-report ceiling, verdict/label agreement, policy of the named architecture, key entropy (Implemented, unverified)

* **Stored claim ceiling in `judge()`.** `data.ml_experiment_report` (STORED_CLAIM_CEILING = exploratory) now gets a verdict capped at exploratory exactly as `derive_output` labels it: a formal request is refused under the operator floor and `run_exploratory` otherwise; no tier also means exploratory. A stored model result never obtains a sealed `run_formal`.
* **Verdict and label must agree.** `build_manifest` refuses any verdict whose `run_*` tier differs from the tier of its label.
* **Policy of the named architecture.** `judge_benchmarked` refuses a gated node whose `config['model']` is covered by another policy and is not listed by the node's own policy (`chronos`, `mdn` under `forecast.ml_neural`). `plan_roles` plans a policy-gated node with no tier as exploratory, matching `judge()`.
* **Key entropy estimate.** `_trivial_key` also refuses keys with fewer than 8 distinct byte values, a constant byte step (`bytes(range(1, 33))`) or that deflate shrinks below 75 percent of their length (9-byte repeats, BOM plus `ab`*32, repeated words). This is defence in depth, not a proof of strength; random 32-byte keys pass (200 tried).
