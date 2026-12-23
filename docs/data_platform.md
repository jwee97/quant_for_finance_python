# Research data infrastructure (Phase II section 24, first wave)

Status: **Implemented — unverified** (no independent verification yet). Rows: P24.01.01, P24.01.02, P24.01.03, P24.02.01, P24.06.01. Package: `src/dataplatform` (layer 2) with the bridge `src/research/dataplatform_bridge.py` (layer 6, OD-24 option c). Nothing here fetches data, stores real vendor data in the repository, or runs a live probe by default (OD-03). No new dependency (OD-12).

## 1. Provider registry (P24.01.01) — `src/dataplatform/registry.py`

One module, one row per (provider, dataset): provider id, asset classes, dataset kind, authentication mode (`none` / `key` / `user-agent`), the NAME of the credential variable, documented rate limit (text plus a `rate_limit_documented` flag: "not documented in this repository" where nothing is), `pit_capability` (`first_release` / `as_filed` / `latest_only` / `none` / `not_applicable` / `unknown`), `adapter_modules` (a tuple: Massive and the Yahoo futures path span two modules), `status`, origin class, licence record, recorded fixtures. It replaces no existing structure (the four earlier provider notions remain; `marketdata/capability_registry.py` is reused as evidence input) and adds the single table they lacked. `GET /api/dataplatform/registry` returns it; reading makes no network request (tests install a socket guard).

Completeness is tested against the filesystem: `registry.ADAPTER_SCAN` lists where adapter modules live; a module found there with neither a row nor a reason in `NOT_ADAPTERS` fails `tests/test_dataplatform_registry.py`, and a row naming a missing module fails too. Rows with no adapter (`ecb`, `treasury_fiscaldata`) have status `no_adapter` and capability `unsupported`.

**Origin class** (`historical` / `live_observation` / `user_provided` / `synthetic`) is a property of the row. The raw store takes it from the registry, never from the caller; `require_origin` refuses a synthetic row where historical is required; a self-generated licence can only sit on a synthetic row.

## 2. Licence and rights registry (P24.01.02, owner decision OD-09)

Each row carries a `Licence`: terms URL, date the terms were read, redistribution, commercial use, **access, storage, research, derived outputs, retention** (each `yes` / `no` / `unknown`), `attribution_required`, attribution text, storage restriction, `verified` (True only when the provider's own terms were read), `basis` (`provider_terms` / `self_generated` / `user_responsibility`) and a note. Values are taken from `docs/phase_ii/part_a/data_sources_s24.md` (investigation of 2026-12-22): this module decides no licence question and is not legal advice.

Rules enforced at construction: a licence whose terms were not read can grant **no** right; a verified provider licence names its URL and read date; a record is never empty. **Unknown is denied**: `licence_gate(operation, provider, dataset)` is the one function every export, bundle or publish path must call (`RawStore.export_bundle` does); it returns the row only for an explicit verified `yes`. Datasets whose redistribution is not confirmed are **quarantined** (`quarantined()`): refused by the gate for publication and external export, still usable locally as before (existing retention and research uses are reviewed separately, as the owner decided; the gate is not applied to local storage in `RawStore.put`). Public accessibility never implies a permission (tests: SEC and FRED are freely reachable and still denied). The three providers of `docs/free_data.md` are encoded: Finzdata (raw-form restriction, redistribution `no`, not verified), FRED (third-party series, permission needed, mandatory attribution text), Yahoo (Yahoo owns output; developer-API terms only were read, so `verified` is False).

Of 33 rows, 7 have verified terms, 3 confirm redistribution (ECB with attribution, Treasury FiscalData, the simulated provider), and 30 are quarantined.

## 3. Capability evidence (P24.01.03)

The six-status vocabulary of `marketdata/capability_registry.py` is reused. `capability_evidence(row, as_of)` derives one status per row:

* `verified_live` needs a **dated dataset-level probe** (from `config/provider_probes.json` or a dated `verified_live` row of the existing exchange matrix). A probe older than 30 days at the injected `as_of` is downgraded to `verified_recorded` (fixture exists, parses, and a test imports the adapter), else `mock_tested`, else `not_tested`, and the row says so. A probe dated after `as_of` is refused. A number or a wall-clock word as `as_of` is refused.
* `verified_recorded` needs every recorded fixture to exist, be non-empty and parse (JSON or gzip JSON); a deleted or corrupt fixture removes it (tested).
* `mock_tested` means a test imports the adapter module (evidence from imports, not a proof that the test is meaningful).
* Reachability records (the HTTP answers of the 2026-12-22 sandbox survey) never make a row `verified_live`. A refusal (HTTP 403 / 451 / 429, unreachable host) is reported as `observed_block` with date and code and is **not** turned into `unsupported`.
* **There is no live probe code that runs by default** (OD-03). `record_probe` only appends a dated record to the probe file; nothing in the repository performs the request.

## 4. Raw store (P24.02.01) — `src/dataplatform/rawstore.py`

`RawStore(root).put(body, provider=, dataset=, endpoint=, retrieved_at=, params=, http_status=, temporal=)`: bytes stored as received under `objects/<aa>/<sha256>` (mode 0444, created with an exclusive link: write-once), and one immutable fetch record `fetches/<fetch_id>.json` carrying provider, dataset, origin (from the registry), endpoint and parameters **with secrets redacted** (`utils.providers.redact`, the row's configured credential, credential-named parameters and URL user info), `retrieved_at` through `utils.timeparse`, HTTP status, hash, size, licence reference (with the quarantine flag) and a hash of the record itself. Identical bytes are idempotent; `get` re-hashes and refuses a mismatch; there is no update or delete method (tested by name and by attempting to replace); `audit()` / `python -m src.dataplatform audit ROOT` finds a changed object, a changed record, a missing object, a stray or temporary file, an unknown provider (exit 1).

**Time (OD-01).** Separate optional facts, never merged: `event_time`, `valid_time`, `publication_time`, `known_time`, `available_at`, `revision`, `ingestion_time`; the receipt time is `retrieved_at`. Impossible orders are refused (received before published, available before published, ingested before received). Tests: delayed publication, revision as a new record, time zones normalised to UTC, replay in receipt order.

**Bridge.** `research.dataplatform_bridge.research_provenance(record)` builds the existing `research.contracts.Provenance` (source class from origin, `content_hash` = body SHA-256, `available_through` = receipt time, lineage = fetch id); `asset_provenance(record)` builds the existing `assets.provenance` block (`synthetic` stays `synthetic`). No third provenance type.

MarketStore is untouched (OD-02). Columnar storage is not used in this wave (OD-13: pyarrow allowed, no DuckDB/Polars).

## 5. Data quality (P24.06.01) — `src/dataplatform/quality.py`

`assess(frame, name, as_of=, ...)` returns, for 25 checks in six dimensions (completeness, validity, uniqueness, timeliness, consistency, plausibility), `n_checked`, `n_flagged`, examples and a severity; a check that cannot run is **not applicable with the reason**, never a pass. The report is a dimension x check matrix; `composite_score` is `None`. Nothing is deleted or repaired (the repair path stays `data.health.CorrectionLog`). It reuses `data.health` calendars, gap runs and fingerprint and `instruments.calendars` holidays, and `tests/test_dataplatform_quality.py` verifies that everything `data.health.check_series` flags on each planted defect is also flagged here. Deterministic (no clock read). `research.datalayer.quality_score` keeps its score and now carries `"label": "uncalibrated heuristic"` in its payload; the label is tested on the API payload, the data-layer page text and the new card. `POST /api/dataplatform/quality` and `GET /api/dataplatform/quality?dataset=` serve it; the Data health page shows two new cards.

## 5b. Dataset and artifact identity (ADR-0003, OD-05 principle) — `src/dataplatform/identity.py`

Pure functions (layer 2; numpy, pandas, standard library only). They define two of the four separate identities; `spec_hash` and `execution_fingerprint` stay in the experiment layer and `framework.ExperimentManager.spec_hash` / the `runs` table are NOT touched (owner approval of the complete proposal, `PHASE_II_WAVE1_READINESS.md` section 2, is pending).

* `dataset_hash(inputs)` returns `dataset-v2:<64 hex>`: the canonical contents and schema of every input (frames over every row and column and every index level, `None` = absent, JSON-able values such as release lags and labels), addressed by role name. A name, a shape or date bounds are never an input. `bundle_dataset_hash(bundle)` maps a `MarketBundle` (duck typed) to the roles prices, returns, investable, high, low, volume, macro, marks, macro_meta, asset_class, group, assets; the bundle name is ignored. `dataset_manifest` returns the per-input parts so a cache miss can be explained.
* `schema_hash` (`schema-v1:`) covers names and canonical dtypes only. `frame_hash(frame, column_order="declared"|"sorted")`: declared column order is part of the identity (downstream code is positional); the sorted form is the permutation-invariant one.
* `artifact_hash(bytes | Path)` returns `artifact-v1:<sha256>` (plain SHA-256, reproducible with `sha256sum`); `artifact_frame_hash(frame)` hashes a table by its canonical form; `verify_artifact` / `read_verified` raise `ArtifactMismatch` (one flipped byte, a truncation) and the read is refused.
* Canonical rules, all pinned by tests: sorted compact ASCII JSON, NaN/inf refused, `-0.0` -> `0.0`, one NaN bit pattern plus an explicit missing mask (NaN is never zero, missing text is never `""`), exact 8-byte integers (no float64 round trip above 2**53), float32 and float64 differ, nullable and plain integers agree, datetimes as UTC nanoseconds whatever the pandas storage unit (pandas 3 defaults to microseconds), aware datetimes normalised to the UTC instant, naive and aware are different dtypes, text length-prefixed UTF-8 without Unicode normalisation, anything else raises `TypeError` (no `default=str`). Scheme strings are versioned; a rule change must create a new scheme.
* `python scripts/dataplatform_identity_demo.py` regenerates the section 2.3 observations: six edits that leave the current data key unchanged all change `dataset_hash`, and a rename-only edit changes the current key but not `dataset_hash`.

Deliberate differences from the prototype `ml.provenance.frame_hash` (layer 5, not imported, not edited): `-0.0` is normalised, integers above 2**53 stay exact, a missing-value mask and a length prefix for text are added, storage units are canonicalised. Hash values therefore differ from the prototype's; the equivalence classes agree on the overlapping cases (tested).

## 6. Limitations (also in KNOWN_LIMITATIONS.md)

* Licence entries are an engineering record of 2026-12-22, not legal advice; 26 of 33 rows are NOT VERIFIED and quarantined.
* The registry's `pit_capability` values for providers whose terms or payloads were not examined are conservative (`none`); no provider was probed for first-release timestamps.
* `mock_tested` is inferred from test imports of the adapter module; `verified_live` rests on probe records produced elsewhere (the existing exchange matrix; no new live probe was made).
* The raw store is tamper-evident, not tamper-proof; response bodies are kept unredacted (a provider echoing a key would persist it); headers other than content type are not kept; no compression; no partitioning or manifest-level dataset versions (later rows P24.05, P24.11).
* The store is not wired into any downloader yet: no existing adapter writes to it (wiring needs a decision per adapter and the licence review of retention).
* The quality framework flags; it does not decide. Thresholds (jump 40 %, stale run 5, robust z 10) are the platform's defaults, not calibrated. Holiday checks need a named calendar (US, TARGET, GBLO).
* Identity (5b): hashes prove the recorded inputs are the ones read, not that they were right; the bundle's underlying `MarketData` object is not an input (the frames are); object columns hold text only (fail closed otherwise); the Unicode normal form of text is not normalised; a naive datetime is accepted in a frame (platform convention naive UTC) but refused as a scalar; nothing consumes these hashes yet (no ExperimentManager change).
* Layering: `dataplatform` is layer 2 and outside the module-level import cycle, but it imports `marketdata` and `instruments` lazily, which places it in the existing (very large) deferred-import cycle.
