# PHASE_II_WAVE1_READINESS

Status: PLANNING DOCUMENT FOR OWNER REVIEW. Nothing in `src`, no test of `src`, no dependency, no benchmark policy, no tracker row and none of `MASTER_SPEC.md`, `CLAUDE.md` or `tracking/requirements.csv` was changed to produce it. It answers items 1 and 4 to 12 of the owner's required return list of 23 December (items 2 and 3, the stable baseline and the updated tracker counts, belong to other work). It marks nothing Verified and settles nothing that the owner already settled.

Blocks between `<!-- BEGIN GENERATED:name -->` and `<!-- END GENERATED:name -->` are produced by `scripts/phase2_readiness.py` from the Phase II tracker, the architecture checker and the reference register; `python scripts/phase2_readiness.py --check` (and `tests/test_phase2_readiness.py`) fail when one is stale. Everything else is hand-written and is the responsibility of its author.

Conventions. UNVERIFIED means that this work did not read the primary source. ASSUMPTION marks a design choice that is not derived from a source and needs confirmation. "Observed" means a command was run in this worktree on 23 December 2026 (Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5).

Contents: 1 summary; 2 OD-05 (item 1); 3 P0 and P1 identifiers (item 4); 4 dependency graph (item 5); 5 Wave 1 assignments (item 6); 6 ADRs and LAYERS (item 7); 7 dependency plan (item 8); 8 benchmark-policy proposals (item 9); 9 data-rights registry (item 10); 10 reference register (item 11); 11 blockers and limitations (item 12).

## 1. Summary of findings that change the plan

1. **The OD-05 problem is worse than the open item says.** For a bundle that has no underlying `MarketData`, the data key hashes only the last 250 price rows; editing an old price, every volume value, a macro value, a release lag, a tradability flag or an asset-class label leaves the key unchanged (observed, section 2.3). A stored run is then reused on different data. The reuse test also ignores the code revision, the dependency versions and the policy version.
2. **A layer-2 package must not import `marketdata`.** `marketdata` reaches the existing module-level import cycle through `derivatives`; any package that imports it and is imported by a cycle member joins the cycle (simulated, section 6). The merged `dataplatform` package respects this: its module-level imports are `utils` and `data`, and it imports `marketdata` only lazily.
3. **Undeclared dependencies.** `hypothesis` is imported unconditionally by four test modules and `networkx` by `src/fundamentals/lab/graph.py`; neither is declared in `pyproject.toml` or any requirements file. CI runs Python 3.10, 3.11 and 3.12, but numpy 2.5.x and scipy 1.18 need Python 3.12 or later and `hypothesis` 6.177 needs 3.11 or later, so an exact pin needs interpreter markers (section 7).
4. **No current row justifies `linearmodels` or `ruptures`.** `PyWavelets` has a concrete use (P29.7.03/.04, as an independent reference for a native implementation); `CVXPY` has no row that requires it today (section 7).
5. **A row text conflicts with OD-09.** P24.14.01 allows "export of a flagged dataset with an explicit override logged"; the owner decided that unknown is denied. The owner decision wins; the row text needs an amendment (section 9, 11).
6. **Policy resolution is by architecture name only** (`policy_for(kind)`). New families that reuse names such as `lstm` or `chronos` would silently resolve to the first policy that lists them; new architectures must be namespaced (section 8).
7. **Reference verification.** 100 register entries: 66 bibliographically verified (matched against Crossref, arXiv or W3C records), 23 implemented (the repository has code; the row is Implemented, unverified), 8 identified only (not bibliographic works) and 3 UNVERIFIED REFERENCE. No reference was read in full, so no entry is a methodological review, numerical reproduction or replication (section 10).
8. **The first data-platform wave is already merged (unverified).** `src/dataplatform` (provider registry with licence gate, immutable raw store, quality framework) and `src/experiment` exist at the tip, so Wave 1 is the remainder of Section 24 plus independent verification of the merged rows, not a fresh build. The Section 5 round-10 verdict leaves S05.1.03, S05.1.05 and S05.1.07 Failed verification, which is an entry condition for the catalogue and point-in-time work (section 5.1).

## 2. OD-05: the complete proposal (return item 1)

### 2.1 What is reconstructed and from what

The owner's record is truncated after "Execution finger". The original proposal is the open-items row OD-05 (source A-D4): question "`ExperimentManager.spec_hash` and the data key are not content hashes; moving to content-addressed inputs changes stored run identifiers", options "(a) versioned `spec_hash` (v1 kept for stored runs, v2 for new); (b) migrate stored runs", recommendation (a), impact "P25.07.05, P25.03.01 cannot keep cache keys backward compatible". It is supported by `docs/phase_ii/part_a/audit_s25.md` (row 8 and the closing point D4), `roadmap_a.md` (design decision D4: "compatibility rule for `framework.ExperimentManager.spec_hash` when data identity becomes a content hash") and `PHASE_II_ARCHITECTURE.md` section 4. The owner's own sentence gives the principle: content-addressed identity; dataset identity from canonical contents and schema, not name, shape and date boundaries; separate dataset hashes, specification hashes, execution fingerprints and artifact hashes. Everything below that is not in those sources is the design of this document and is marked ASSUMPTION where it is a choice.

### 2.2 The current definition (`src/framework/experiments.py`, `src/framework/data.py`)

* `spec_hash(spec, data_key)`: `body` is `spec.to_dict()` without `notes`, with `evaluation.n_trials` removed; `payload = json.dumps({"spec": body, "data": data_key}, sort_keys=True, default=str)`; the result is the first 16 hex characters (64 bits) of its SHA-256.
* `data_key = f"{bundle.name}|{bundle.prices.shape}|{first date}|{last date}|{bundle.as_market().data_version}"`.
* `data_version` is, when the bundle wraps a `MarketData`, that object's string (`"unversioned"` by default; the platform loader sets the hash of the per-file hashes of the downloaded raw files); otherwise `f"{name}-{shape}-{digest}"` with `digest = pd.util.hash_pandas_object(prices.tail(250).fillna(0.0), index=True).sum()`.
* Reuse (`run`, `sweep`): a stored run is returned when `spec_hash` and `config.fingerprint("gen5")` (a hash of the configuration files) both equal the stored values. Code revision (`git_commit` is stored, not compared), dependency versions and policy version are not compared. `n_trials(group)` counts distinct `spec_hash` values in the group. `run_id` is `<UTC timestamp>-<first 8 hex of spec_hash>` (`-2`, `-3` on collision).

### 2.3 Why it is not a content hash (observed)

<!-- BEGIN GENERATED:identity_demo -->
| Edit of a 400 x 3 synthetic bundle | Current data key unchanged (stale reuse possible) | Content hash unchanged |
|---|---|---|
| one price changed in row 10 of 400 (outside the last 250 rows) | yes | no |
| every volume value changed | yes | no |
| one macro value changed (restated) | yes | no |
| macro release lag changed 1 -> 5 days | yes | no |
| one investable flag changed | yes | no |
| asset class label changed | yes | no |
| bundle renamed only (contents identical) | no | yes |
<!-- END GENERATED:identity_demo -->

The second column is the weakness: six edits that change the inputs a model reads leave the current key unchanged; the last edit changes only a label and needlessly changes the key. The third column uses `ml.provenance.input_manifest`, which already hashes the full history of every input, as the prototype of the proposed dataset hash. Further causes by reading the code: for a `MarketData`-backed bundle the version string describes the downloaded files, not the cleaned, selected and adjusted bundle the model read; the 16-hex truncation leaves 64 bits; `hash_pandas_object` is not guaranteed stable across pandas versions; the sum of 64-bit hashes is order-insensitive for rows.

### 2.4 The four hashes

| Hash | Identifies | Inputs | Computed in | Algorithm |
|---|---|---|---|---|
| `dataset_hash` | the contents and schema of the inputs a run read | every frame the bundle carries (prices, returns, investable, high, low, volume, macro, marks), `macro_meta`, `asset_class`, `group`, asset list; the column names, dtypes and index levels (schema) | new `dataplatform.identity` (layer 2) | `dataset-v2:` + SHA-256 of the canonical form below. Name and creation time are NOT inputs (a rename must not change it). |
| `spec_hash` | the strategy specification only | `spec.to_dict()` without `notes` and `evaluation.n_trials` (as today) | `framework` (v2 function next to v1) | `canonical_hash(body, "experiment-spec")`, full 64 hex characters; contains NO data information. |
| `execution_fingerprint` | one execution, the cache key | `spec_hash`, `dataset_hash` of every input, `config.fingerprint("gen5")`, code revision, dependency versions, seeds, research tier, benchmark-policy `VERSION` | `framework` (flat run) and `experiment.identity.execution_fingerprint` (DAG node; already merged) | `canonical_hash` over the named parts (the DAG function is the model; the run version adds the dataset hashes and the config fingerprint as parts). Every part is stored with the fingerprint so a miss can be explained. |
| `artifact_hash` | the content of a produced artifact | the bytes of the file, or the canonical frame form of a table | `dataplatform.identity` | SHA-256; recomputed on every read; a mismatch refuses the read. |

The four are never merged into one hash and never reused as each other's input except as listed (the fingerprint consumes the other three; an artifact hash of an upstream node is an input hash of the downstream fingerprint). Domain prefixes keep a dataset hash from colliding with a spec hash of the same text.

### 2.5 Canonical serialisation rules

1. JSON with sorted keys, separators `,` and `:`, `ensure_ascii`, `allow_nan=False`, a domain-and-version prefix line (the merged `experiment.config.canonical_json` / `canonical_hash` do exactly this and are reused).
2. Integers as integers; floats as the shortest round-trip repr; `-0.0` is written `0.0` (ASSUMPTION); NaN is refused in JSON and, in a frame, has one bit pattern (as `ml.provenance` already does).
3. Timestamps: ISO 8601 UTC with nanoseconds; a naive timestamp is refused in an identity input (never read as local time).
4. Frames: hashed column by column in declared column order (order is part of the schema; ASSUMPTION, because downstream code is positional), index levels first; numbers as float64 little-endian bytes after recording the original dtype in the schema part; booleans as bytes; datetimes as UTC nanoseconds; text as length-prefixed UTF-8 (the existing join with `\x1f` has no prefix; the prefix is the v2 rule; no Unicode normalisation is applied, ASSUMPTION).
5. Mappings: sorted by key; sets: sorted lists; tuples and lists as lists.
6. Version tags are part of every hash string so a rule change creates a new family instead of silently changing old values. The canonical-form version of `experiment.config` (`CANONICAL_VERSION`) is included.
7. Hash values must not depend on the pandas or numpy version: golden vectors for fixed small frames are stored in the tests and compared on every interpreter in CI.

### 2.6 The versioned `spec_hash` compatibility rule

* v1 (the current function, unchanged) is never recomputed for a stored run and never rewritten. It keeps being written into the existing `spec_hash` column for every new run, so `leaderboard`, `compare`, `run_id`, `meta.json`, the dashboard and `n_trials` keep working unchanged.
* v2 values live in new nullable columns (`identity_version`, `spec_hash_v2`, `dataset_hash`, `execution_fingerprint`, `artifact_hashes`). A row with `identity_version` null or 1 is a v1 row.
* The reuse decision, once switched on, requires equal `execution_fingerprint` and is made only among v2 rows. A v1 row is never served as a cache hit to a v2 request, because its data identity cannot prove the same inputs (consequence: the first re-run of an old specification re-executes once; the old row stays visible).
* `n_trials` must never fall. After the switch it counts distinct `(spec_hash, dataset_hash or null)` pairs of the group, so a v1 run and a v2 run of the same experiment count twice (over-counting makes the deflated Sharpe more severe, never less; ASSUMPTION that the owner accepts this direction).

### 2.7 What changes in stored identifiers

| Item | Today | After stage 0 (additive) | After stage 1 (reuse by v2) |
|---|---|---|---|
| `runs.spec_hash` | v1, 16 hex | unchanged, v1 | unchanged, v1 |
| `run_id` | timestamp + 8 hex of v1 | unchanged | unchanged (ASSUMPTION: nothing parses the suffix; `grep` found no parser) |
| new columns | none | written (dual write), not read | read by the reuse and trial-count paths |
| reuse key | `(spec_hash, config fingerprint)` | unchanged | `execution_fingerprint` among v2 rows |
| `meta.json` | `spec_hash`, `data_key` | adds the four hashes and their parts | same |
| stored v1 rows | as written | untouched | untouched, flagged `legacy identity` in queries |

### 2.8 Migration and rollback

Stage 0 is `ALTER TABLE runs ADD COLUMN` (nullable) executed by the existing `executescript` DDL path guarded by a column-exists check, plus dual write in `record`. Nothing is read; behaviour is identical; tests of the existing suite must pass unchanged. Stage 1 is a configuration switch `framework.experiment_db.identity_version` (default 1 until the owner and an independent verifier approve 2). Rollback is setting it back to 1: the new columns stay, nothing is rewritten, v1 behaviour is exactly the present one. There is no data migration of stored runs (option b is rejected: the contents behind a v1 run are unknown, so no honest v2 identifier can be computed for it). The DDL change to a live `data/experiments.db` is the only irreversible-looking step; adding a nullable column is backward compatible for readers that name their columns (all queries in `framework/experiments.py` do, except `INSERT INTO runs VALUES (?,...)` with 26 positional values, which must be changed to named columns in stage 0).

### 2.9 Mutation tests proving that a stale cache can never be reused

Each test runs a flat experiment twice and asserts a second execution (a miss) after exactly one mutation, using a synthetic bundle and a temporary database:
M1 one old price; M2 a volume, high or low value; M3 a macro value; M4 a macro release lag; M5 an investable flag; M6 asset-class or group labels; M7 column order; M8 float32 instead of float64; M9 timezone or timestamp of one index value; M10 one string value in an object column; M11 code revision (the source-tree hash); M12 a dependency version (monkeypatched); M13 seed; M14 configuration fingerprint; M15 research tier; M16 policy `VERSION`; M17 a v1 row with an equal v1 hash must not serve a v2 request; M18 renaming the bundle only must NOT cause a miss for the dataset hash (negative control for over-invalidation); M19 flip one byte of a stored artifact and the read is refused. Characterisation tests, written first and expected to FAIL under v1 for M1 to M6, document the present defect. Property tests (hypothesis, ADR section 7): hash invariance under copy, re-index to equal content, pickling; sensitivity to any single-element change; golden vectors. Mutation controls: a meta-test removes one part from the fingerprint function in turn and requires at least one of M11 to M16 to fail each time, and removes each canonicalisation rule in turn with the same requirement. No test may read the network or a protected holdout.

### 2.10 Assumptions and open points

A1 `-0.0` is normalised; A2 column order is significant; A3 `run_id` is unchanged and unparsed; A4 over-counting trials is acceptable; A5 the dependency-version set is numpy, scipy, pandas, statsmodels, scikit-learn, arch, hmmlearn, pyarrow plus torch when the specification names a neural kind (to confirm; the report `reports/engineering_dependencies.json` lists the installed set); A6 the code revision is the `ml.provenance.source_tree_hash` of `src` and `config` plus the commit when available (a comment-only edit invalidates caches: conservative); A7 `dataplatform.identity` reimplements the frame hash because layer 2 cannot import `ml.provenance` (layer 5); a golden-vector test ties the two on the overlapping cases and any intended difference changes the version tag. Other notions called `spec_hash` in the repository (`ml/null_controls.py`, `ml/drift.py`, `ml/risk_models.py`, `research/extract.py`) are out of scope and unchanged.


## 3. Exact P0 and P1 requirement identifiers (return item 4)

Counts and tables are generated from `tracking/phase_ii_requirements.csv` (the Phase II tracker, a separate denominator from the original 474 rows). Status values are those of the tip; none is Verified, and none can become Verified without an independent verification pass.

<!-- BEGIN GENERATED:counts -->
| Priority | Rows | Not started | Existing — unverified | Existing — verified | In progress | Implemented — unverified | Verified | Blocked | Failed verification |
|---|---|---|---|---|---|---|---|---|---|
| P0 | 15 | 8 | 0 | 0 | 2 | 0 | 5 | 0 | 0 |
| P1 | 79 | 48 | 0 | 0 | 8 | 6 | 17 | 0 | 0 |
| **P0+P1** | 94 | 56 | 0 | 0 | 10 | 6 | 22 | 0 | 0 |

All counted Phase II rows by priority: P0 15, P1 79, P2 106, P3 70 (total 270). The CSV has 287 rows; 17 are consolidation work items or pointers to original rows and are not counted.
<!-- END GENERATED:counts -->

<!-- BEGIN GENERATED:p01_tables -->
**Section 24. Research Data Infrastructure** (13 rows: P0 0, P1 13)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P24.01.01 | P1 | Verified | WS-D1 | none | One machine-readable provider registry (single module, one row per provider x… |
| P24.01.02 | P1 | Implemented — unverified | WS-D1 | P24.01.01 | Each registry row carries a licence record: terms URL, date the terms were re… |
| P24.02.01 | P1 | Implemented — unverified | WS-D1 | P24.01.01 | Raw provider responses are stored byte-for-byte as received in an append-only… |
| P24.02.02 | P1 | In progress | WS-D1 | P24.02.01, P24.08.01 | A value revision from a provider never overwrites a stored observation: Marke… |
| P24.03.01 | P1 | Not started | WS-D1 | P24.02.01 | A single canonical normalisation entry point maps any provider payload (bars,… |
| P24.04.01 | P1 | Verified | WS-D2 | P24.01.01 | A cross-asset instrument master with stable internal ids, identifier history… |
| P24.05.01 | P1 | In progress | WS-D1 | P24.02.01 | A persistent dataset catalogue lists every committed dataset version with nam… |
| P24.05.02 | P1 | Not started | WS-D1 | P24.05.01 | The ML pipeline and the Alpha/Fundamentals labs persist the datasets they tra… |
| P24.08.01 | P1 | Verified | WS-D1 | none | Every series that can be revised is stored with first-release and later-vinta… |
| P24.10.01 | P1 | Not started | WS-D1 | P24.02.01, P24.05.01 | Incremental ingestion for every registered provider: a watermark per (provide… |
| P24.12.01 | P1 | Not started | WS-D1 | P24.05.01 | Dataset lineage is a graph (derived-from edges across datasets, code hash and… |
| P24.13.01 | P1 | Not started | WS-D1 | P24.05.02, P24.08.01, P24.04.02 | A point-in-time dataset builder assembles a research panel (prices, fundament… |
| P24.14.01 | P1 | In progress | WS-D1 | P24.01.02 | A data-use gate checks the licence record before a dataset is exported, bundl… |

**Section 25. Unified Experiment Orchestration** (10 rows: P0 0, P1 10)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P25.01.01 | P1 | Verified | WS-O1 | none | A typed experiment DAG specification: nodes (id, kind, component, config, dec… |
| P25.01.02 | P1 | In progress | WS-O1 | P25.01.01 | Dependency resolution produces a deterministic topological schedule with expl… |
| P25.01.03 | P1 | In progress | WS-O1 | P25.01.01 | Typed component contracts: every node declares input and output types drawn f… |
| P25.02.01 | P1 | Implemented — unverified | WS-O1 | P25.01.01 | Strict configuration validation for DAG specs and node configs: unknown keys… |
| P25.02.03 | P1 | Verified | WS-O2 | P25.01.03, P24.05.02 | One run manifest unifies what is now three formats: dataset versions (Dataset… |
| P25.03.02 | P1 | Verified | WS-O2 | P25.03.01, P25.07.01 | The cache key includes the research tier (library/exploratory/formal/promotio… |
| P25.05.01 | P1 | Not started | WS-O3 | P25.01.01, P25.04.01 | A sweep node expands a declared grid, random or low-discrepancy design into c… |
| P25.05.02 | P1 | Not started | WS-O3 | P25.07.01 | Selection inside a sweep uses only validation segments; the evaluation segmen… |
| P25.06.01 | P1 | Implemented — unverified | WS-O3 | P25.01.04 | Every node that trains or evaluates an architecture covered by the benchmark… |
| P25.06.02 | P1 | Verified | WS-O3 | P25.06.01, P25.01.03 | Exploratory taint propagates: any artifact derived from an exploratory (unval… |

**Section 26. End-to-End Empirical Research** (13 rows: P0 0, P1 13)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P26.00.01 | P1 | Not started | WS-E0 | P25.02.03 | A programme protocol template (machine-readable and rendered): hypothesis, es… |
| P26.00.02 | P1 | Not started | WS-E0 | P24.14.02 | Every programme result carries an evidence class: ANALYTICAL, SIMULATED (para… |
| P26.00.03 | P1 | Not started | WS-E0 | P25.05.01 | A programme-level multiplicity ledger counts every hypothesis, specification,… |
| P26.01.01 | P1 | Not started | WS-E01 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Dynamic residual network alpha': hypothesis (R… |
| P26.02.01 | P1 | Not started | WS-E02 | P26.00.01, P26.00.04 | Frozen protocol for programme 'High-dimensional covariance estimation for por… |
| P26.03.01 | P1 | Not started | WS-E03 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Bayesian regime-conditioned allocation': hypot… |
| P26.04.01 | P1 | Not started | WS-E04 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Distributional forecasting and portfolio const… |
| P26.05.01 | P1 | Not started | WS-E05 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Fundamental alpha discovery': hypothesis (Syst… |
| P26.06.01 | P1 | Not started | WS-E06 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Hawkes and order-flow forecasting': hypothesis… |
| P26.07.01 | P1 | Not started | WS-E07 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Volatility surface modelling and hedging': hyp… |
| P26.08.01 | P1 | Not started | WS-E08 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Sequential evidence and alpha deterioration':… |
| P26.09.01 | P1 | Not started | WS-E09 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Liquidity contagion and systemic risk': hypoth… |
| P26.10.01 | P1 | Not started | WS-E10 | P26.00.01, P26.00.04 | Frozen protocol for programme 'Cross-market model transfer': hypothesis (A fo… |

**Section 27. Advanced Market Microstructure** (18 rows: P0 7, P1 11)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P27.1.01 | P0 | Not started | WS-MS-A data model | none | Define a canonical market-by-order (MBO) message schema (ts_event, ts_recv, a… |
| P27.1.02 | P0 | Not started | WS-MS-A data model | P27.1.01 | Define a market-by-price (MBP, aggregated depth) update schema with depth lev… |
| P27.1.03 | P0 | Not started | WS-MS-A data model | P27.1.01 | Add a data-granularity gate: every microstructure dataset carries granularity… |
| P27.1.04 | P1 | Not started | WS-MS-A data model | P27.1.01, P27.1.03, P24.09.01 | Provide a file-based loader interface for user-supplied MBO/MBP/trade/quote f… |
| P27.1.06 | P0 | Not started | WS-MS-B reconstruction | P27.1.01 | Exchange event sequencing: deterministic ordering by (venue, sequence, ts_eve… |
| P27.1.07 | P0 | Not started | WS-MS-B reconstruction | P27.1.01, P27.1.06, P27.1.08 | Order-book reconstruction from an MBO log by replaying messages through the e… |
| P27.1.08 | P0 | Not started | WS-MS-B reconstruction | P27.1.01 | Make the existing simulators (ZIFlow/ExecutionSimulator and lob.simulate_lob)… |
| P27.1.09 | P1 | Not started | WS-MS-B reconstruction | P27.1.02, P27.1.07 | MBP-only reconstruction and consistency: derive top-of-book and depth from MB… |
| P27.2.02 | P1 | Not started | WS-MS-C queue and fill | P27.1.08 | Closed-form conditional probabilities for the Cont-Stoikov-Talreja Markov boo… |
| P27.2.03 | P1 | Not started | WS-MS-C queue and fill | P27.1.07, P27.2.02 | Limit-order fill-probability model as a survival problem with right-censoring… |
| P27.3.01 | P1 | Not started | WS-MS-D estimators | P27.1.11 | Independent verification, API and UI exposure of trade classification (tick r… |
| P27.3.02 | P1 | Not started | WS-MS-D estimators | P27.1.08 | Independent verification, API and UI exposure of best-level order-flow imbala… |
| P27.3.04 | P1 | Not started | WS-MS-D estimators | P27.1.08 | Micro-price (Stoikov) estimator: Markov-chain estimation over a discretised (… |
| P27.5.01 | P1 | Not started | WS-MS-F book models | P27.1.08 | Cont-Stoikov-Talreja model estimation: arrival, cancellation and market-order… |
| P27.8.01 | P1 | Not started | WS-MS-I integration | P27.1.08 | Microstructure workspace extension: new API routes and UI panels (reconstruct… |
| P27.8.02 | P1 | Not started | WS-MS-I integration | none | Register task-specific entries in the central benchmark policy registry for p… |
| P27.8.03 | P0 | Not started | WS-MS-I integration | P27.1.07 | Temporal-leakage test harness for event-level calculations: scramble all even… |
| P27.8.04 | P1 | Not started | WS-MS-I integration | P27.1.03 | Data-sufficiency statement per capability: a machine-readable table of which… |

**Section 28. Advanced Statistical Learning** (9 rows: P0 1, P1 8)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P28.3.08 | P1 | In progress | WS-SL-C hd-inference | P28.3.03 | Single multiple-testing front door: one result type unifying p_adjust (Bonfer… |
| P28.4.01 | P1 | Implemented — unverified | WS-SL-D comparison | P28.5.01 | Model confidence set (Hansen-Lunde-Nason) with T_R and T_max statistics and b… |
| P28.4.03 | P1 | Verified | WS-SL-D comparison | none | Independent verification of Diebold-Mariano and Clark-West tests, with Harvey… |
| P28.5.02 | P1 | Verified | WS-SL-E bootstrap | P28.5.01 | Independent verification of dependent-bootstrap coverage: mean/variance/Sharp… |
| P28.6.01 | P1 | Not started | WS-SL-F online | none | Online convex optimisation toolkit: projected online gradient descent, expone… |
| P28.6.02 | P1 | Not started | WS-SL-F online | P28.6.01 | Verify and consolidate expert aggregation (Hedge / exponentially weighted ave… |
| P28.8.01 | P1 | In progress | WS-SL-H integration | none | Assumption-and-guarantee registry for every Phase II statistical method: cond… |
| P28.8.03 | P1 | Verified | WS-SL-H integration | none | Shared simulation harness for size/power/coverage studies of Phase II procedu… |
| P28.8.04 | P0 | Verified | WS-SL-H integration | P28.3.03 | Leakage test for any selection pipeline in S28 (knockoffs, lasso selection, b… |

**Section 29. Advanced Time-Series Modelling** (12 rows: P0 3, P1 9)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P29.1.01 | P0 | Verified | WS-TS-A interface | none | Common time-series forecasting protocol layered on the existing forecast.base… |
| P29.1.02 | P0 | In progress | WS-TS-A interface | P29.1.01, P28.4.01 | Fair benchmark protocol for time-series forecasting: identical rolling origin… |
| P29.1.03 | P1 | Verified | WS-TS-A interface | P29.1.02 | Forecast-comparison report across model classes using pre-declared inference:… |
| P29.2.01 | P1 | Not started | WS-TS-B classical | P29.1.01 | Expose the existing econometrics library (ARIMA, state-space/Kalman, VAR/VECM… |
| P29.2.02 | P1 | Implemented — unverified | WS-TS-B classical | none | Independent verification of ARIMA / state-space / Kalman: exact likelihood vs… |
| P29.2.03 | P1 | Verified | WS-TS-B classical | none | Independent verification of VAR / VECM / Johansen / impulse responses / FEVD… |
| P29.2.04 | P1 | Verified | WS-TS-B classical | none | Independent verification of the GARCH family (GARCH, GJR, EGARCH; Normal/Stud… |
| P29.3.02 | P1 | Verified | WS-TS-C hd-var | P29.2.03 | Independent verification of the existing Minnesota BVAR (dummy-observation im… |
| P29.4.01 | P1 | In progress | WS-TS-D factor-mixed | none | Independent verification of the two-step dynamic factor model (PCA + Kalman,… |
| P29.7.04 | P1 | Not started | WS-TS-G spectral-wavelet | P29.7.03, P29.1.02 | Causal multiscale features and forecasting: only one-sided (a trous / causal… |
| P29.10.01 | P1 | Not started | WS-TS-J integration | P29.1.02, P29.2.01 | Extend the Forecast workspace (forecast.js, forecast_api.py) to select Phase… |
| P29.10.02 | P0 | Verified | WS-TS-J integration | P29.1.01 | Causality (scramble-future) test applied uniformly to every time-series model… |

**Section 30. Additional Mathematical Models** (6 rows: P0 1, P1 5)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P30.2.01 | P1 | Not started | WS-C2 | none | Connect src/control (Merton HJB, transaction-cost DP, Pontryagin, LQR, Almgre… |
| P30.3.01 | P1 | Not started | WS-C4 | none | Unify the five existing American-exercise solvers (binomial, Longstaff-Schwar… |
| P30.6.02 | P1 | Not started | WS-C1 | P30.6.01 | Add the Hull-White (extended Vasicek) one-factor model fitted to an input dis… |
| P30.10.01 | P1 | Not started | WS-C4 | none | Add rare-event diagnostics for the existing importance-sampling and cross-ent… |
| P30.12.01 | P0 | Not started | WS-C0 | none | Require a model dossier for every new Section 30 model (mathematical formulat… |
| P30.12.02 | P1 | Not started | WS-C0 | P30.12.01 | Every new reference cited by a Section 30 or 31 requirement is added to src/r… |

**Section 31. Mathematical Visualisation** (13 rows: P0 3, P1 10)

| Id | Pri | Status | Workstream | depends_on | Requirement (abridged) |
|---|---|---|---|---|---|
| P31.1.01 | P0 | Verified | WS-C5 | none | Define one machine-readable visualisation specification (a 'viz block'): type… |
| P31.1.02 | P0 | In progress | WS-C5 | P31.1.01 | Render the origin badge on every chart card and fail closed: a block lacking… |
| P31.1.03 | P0 | Verified | WS-C5 | P31.1.01 | Provide a 'genuine calculation' proof for every displayed number: each viz bl… |
| P31.1.04 | P1 | Verified | WS-C5 | P31.1.01 | Make exports carry provenance: SVG gets title/desc metadata, PNG a caption st… |
| P31.1.05 | P1 | Verified | WS-C5 | P31.1.01 | Guarantee Chart/Table parity and accessibility for every new chart type: a Ta… |
| P31.1.06 | P1 | Verified | WS-C5 | P31.1.01, P31.1.03 | Add server-driven interactive parameter controls (sliders with validated rang… |
| P31.1.07 | P1 | Not started | WS-C5 | P31.1.01 | Integrate the framework into the existing workspaces rather than a new page:… |
| P31.2.01 | P1 | Not started | WS-C6 | P31.1.01, P31.1.06 | Parameter-sensitivity visualisation: server-side one-at-a-time sweeps and two… |
| P31.3.01 | P1 | Not started | WS-C6 | P31.1.01 | Stochastic sample-path visualisation: a fan of simulated paths with a quantil… |
| P31.4.01 | P1 | Not started | WS-C6 | P31.1.01 | Probability-distribution visualisation: density/histogram with the fitted or… |
| P31.5.01 | P1 | Not started | WS-C6 | P31.1.01 | Convergence diagnostics: log-log error-versus-step-size / sample-size plots w… |
| P31.6.01 | P1 | Not started | WS-C6 | P31.1.01 | Uncertainty visualisation: every interval or band is typed (confidence, credi… |
| P31.13.01 | P1 | Not started | WS-C6 | P31.1.01, P31.1.03, P30.2.01 | Mathematical Research Lab demonstrates every new Section 30 model through the… |
<!-- END GENERATED:p01_tables -->

## 4. Dependency graph and critical path (return item 5)

The graph, the levels and the chains below are computed from the `depends_on` column by `scripts/phase2_readiness.py` (which reuses `graph()` and `critical_path()` of `scripts/phase2_consolidate.py`). Nothing in this section is copied by hand; a change of the CSV makes `--check` fail until the block is regenerated.

<!-- BEGIN GENERATED:graph -->
The graph has one node per row of `tracking/phase_ii_requirements.csv` (287 rows) and one edge per `depends_on` entry; it is acyclic. 94 rows are P0 or P1.

**P0/P1-restricted graph** (edges between P0/P1 rows only; level = longest chain from a P0/P1 row without a P0/P1 prerequisite):

| Level | Rows | P0/P1 row ids |
|---|---|---|
| 1 | 29 | P24.01.01 P24.08.01 P25.01.01 P25.03.02 P25.05.02 P25.06.01 P26.00.02 P27.1.01 P27.3.01 P27.8.02 P28.3.08 P28.4.01 P28.4.03 P28.5.02 P28.6.01 P28.8.01 P28.8.03 P28.8.04 P29.1.01 P29.2.02 P29.2.03 P29.2.04 P29.4.01 P30.2.01 P30.3.01 P30.6.02 P30.10.01 P30.12.01 P31.1.01 |
| 2 | 26 | P24.01.02 P24.02.01 P24.04.01 P25.01.02 P25.01.03 P25.02.01 P25.05.01 P27.1.02 P27.1.03 P27.1.06 P27.1.08 P28.6.02 P29.1.02 P29.2.01 P29.3.02 P29.10.02 P30.12.02 P31.1.02 P31.1.03 P31.1.04 P31.1.05 P31.1.07 P31.3.01 P31.4.01 P31.5.01 P31.6.01 |
| 3 | 19 | P24.02.02 P24.03.01 P24.05.01 P24.14.01 P25.06.02 P26.00.03 P27.1.04 P27.1.07 P27.2.02 P27.3.02 P27.3.04 P27.5.01 P27.8.01 P27.8.04 P29.1.03 P29.7.04 P29.10.01 P31.1.06 P31.13.01 |
| 4 | 7 | P24.05.02 P24.10.01 P24.12.01 P27.1.09 P27.2.03 P27.8.03 P31.2.01 |
| 5 | 2 | P24.13.01 P25.02.03 |
| 6 | 1 | P26.00.01 |
| 7 | 10 | P26.01.01 P26.02.01 P26.03.01 P26.04.01 P26.05.01 P26.06.01 P26.07.01 P26.08.01 P26.09.01 P26.10.01 |

* Longest chain inside the P0/P1 subgraph (7 rows): `P24.01.01 -> P24.02.01 -> P24.05.01 -> P24.05.02 -> P25.02.03 -> P26.00.01 -> P26.01.01`.
* Longest chain in the FULL graph that ends at a P0/P1 row (7 rows; it passes through P2/P3 rows where the dependency requires it): `P24.01.01 -> P24.02.01 -> P24.05.01 -> P24.05.02 -> P25.02.03 -> P25.03.01 -> P25.03.02`.
* Longest chain in the full graph overall (10 rows): `P24.01.01 -> P24.02.01 -> P24.05.01 -> P24.05.02 -> P25.02.03 -> P25.03.01 -> P25.04.03 -> P25.04.04 -> P25.07.02 -> P26.00.05`.
* Rows that are NOT P0/P1 but are transitive prerequisites of some P0/P1 row (14): P24.04.02 P24.09.01 P24.14.02 P25.01.04 P25.02.02 P25.03.01 P25.04.01 P25.07.01 P26.00.04 P27.1.11 P28.3.03 P28.5.01 P29.7.03 P30.6.01. They cannot be skipped if their dependants are to be built.
* P0/P1 rows without any prerequisite (can start first): P24.01.01 P24.08.01 P25.01.01 P27.1.01 P27.8.02 P28.4.03 P28.6.01 P28.8.01 P28.8.03 P29.1.01 P29.2.02 P29.2.03 P29.2.04 P29.4.01 P30.2.01 P30.3.01 P30.10.01 P30.12.01 P31.1.01.

Restricted graph (arrows point from prerequisite to dependant; P0 rows are shaded):

```mermaid
flowchart LR
  subgraph S24["Section 24"]
    nP24_01_01["P24.01.01 P1"]
    nP24_01_02["P24.01.02 P1"]
    nP24_02_01["P24.02.01 P1"]
    nP24_02_02["P24.02.02 P1"]
    nP24_03_01["P24.03.01 P1"]
    nP24_04_01["P24.04.01 P1"]
    nP24_05_01["P24.05.01 P1"]
    nP24_05_02["P24.05.02 P1"]
    nP24_08_01["P24.08.01 P1"]
    nP24_10_01["P24.10.01 P1"]
    nP24_12_01["P24.12.01 P1"]
    nP24_13_01["P24.13.01 P1"]
    nP24_14_01["P24.14.01 P1"]
  end
  subgraph S25["Section 25"]
    nP25_01_01["P25.01.01 P1"]
    nP25_01_02["P25.01.02 P1"]
    nP25_01_03["P25.01.03 P1"]
    nP25_02_01["P25.02.01 P1"]
    nP25_02_03["P25.02.03 P1"]
    nP25_03_02["P25.03.02 P1"]
    nP25_05_01["P25.05.01 P1"]
    nP25_05_02["P25.05.02 P1"]
    nP25_06_01["P25.06.01 P1"]
    nP25_06_02["P25.06.02 P1"]
  end
  subgraph S26["Section 26"]
    nP26_00_01["P26.00.01 P1"]
    nP26_00_02["P26.00.02 P1"]
    nP26_00_03["P26.00.03 P1"]
    nP26_01_01["P26.01.01 P1"]
    nP26_02_01["P26.02.01 P1"]
    nP26_03_01["P26.03.01 P1"]
    nP26_04_01["P26.04.01 P1"]
    nP26_05_01["P26.05.01 P1"]
    nP26_06_01["P26.06.01 P1"]
    nP26_07_01["P26.07.01 P1"]
    nP26_08_01["P26.08.01 P1"]
    nP26_09_01["P26.09.01 P1"]
    nP26_10_01["P26.10.01 P1"]
  end
  subgraph S27["Section 27"]
    nP27_1_01["P27.1.01 P0"]
    nP27_1_02["P27.1.02 P0"]
    nP27_1_03["P27.1.03 P0"]
    nP27_1_04["P27.1.04 P1"]
    nP27_1_06["P27.1.06 P0"]
    nP27_1_07["P27.1.07 P0"]
    nP27_1_08["P27.1.08 P0"]
    nP27_1_09["P27.1.09 P1"]
    nP27_2_02["P27.2.02 P1"]
    nP27_2_03["P27.2.03 P1"]
    nP27_3_01["P27.3.01 P1"]
    nP27_3_02["P27.3.02 P1"]
    nP27_3_04["P27.3.04 P1"]
    nP27_5_01["P27.5.01 P1"]
    nP27_8_01["P27.8.01 P1"]
    nP27_8_02["P27.8.02 P1"]
    nP27_8_03["P27.8.03 P0"]
    nP27_8_04["P27.8.04 P1"]
  end
  subgraph S28["Section 28"]
    nP28_3_08["P28.3.08 P1"]
    nP28_4_01["P28.4.01 P1"]
    nP28_4_03["P28.4.03 P1"]
    nP28_5_02["P28.5.02 P1"]
    nP28_6_01["P28.6.01 P1"]
    nP28_6_02["P28.6.02 P1"]
    nP28_8_01["P28.8.01 P1"]
    nP28_8_03["P28.8.03 P1"]
    nP28_8_04["P28.8.04 P0"]
  end
  subgraph S29["Section 29"]
    nP29_1_01["P29.1.01 P0"]
    nP29_1_02["P29.1.02 P0"]
    nP29_1_03["P29.1.03 P1"]
    nP29_2_01["P29.2.01 P1"]
    nP29_2_02["P29.2.02 P1"]
    nP29_2_03["P29.2.03 P1"]
    nP29_2_04["P29.2.04 P1"]
    nP29_3_02["P29.3.02 P1"]
    nP29_4_01["P29.4.01 P1"]
    nP29_7_04["P29.7.04 P1"]
    nP29_10_01["P29.10.01 P1"]
    nP29_10_02["P29.10.02 P0"]
  end
  subgraph S30["Section 30"]
    nP30_2_01["P30.2.01 P1"]
    nP30_3_01["P30.3.01 P1"]
    nP30_6_02["P30.6.02 P1"]
    nP30_10_01["P30.10.01 P1"]
    nP30_12_01["P30.12.01 P0"]
    nP30_12_02["P30.12.02 P1"]
  end
  subgraph S31["Section 31"]
    nP31_1_01["P31.1.01 P0"]
    nP31_1_02["P31.1.02 P0"]
    nP31_1_03["P31.1.03 P0"]
    nP31_1_04["P31.1.04 P1"]
    nP31_1_05["P31.1.05 P1"]
    nP31_1_06["P31.1.06 P1"]
    nP31_1_07["P31.1.07 P1"]
    nP31_2_01["P31.2.01 P1"]
    nP31_3_01["P31.3.01 P1"]
    nP31_4_01["P31.4.01 P1"]
    nP31_5_01["P31.5.01 P1"]
    nP31_6_01["P31.6.01 P1"]
    nP31_13_01["P31.13.01 P1"]
  end
  nP24_01_01 --> nP24_01_02
  nP24_01_01 --> nP24_02_01
  nP24_02_01 --> nP24_02_02
  nP24_08_01 --> nP24_02_02
  nP24_02_01 --> nP24_03_01
  nP24_01_01 --> nP24_04_01
  nP24_02_01 --> nP24_05_01
  nP24_05_01 --> nP24_05_02
  nP24_02_01 --> nP24_10_01
  nP24_05_01 --> nP24_10_01
  nP24_05_01 --> nP24_12_01
  nP24_05_02 --> nP24_13_01
  nP24_08_01 --> nP24_13_01
  nP24_01_02 --> nP24_14_01
  nP25_01_01 --> nP25_01_02
  nP25_01_01 --> nP25_01_03
  nP25_01_01 --> nP25_02_01
  nP25_01_03 --> nP25_02_03
  nP24_05_02 --> nP25_02_03
  nP25_01_01 --> nP25_05_01
  nP25_06_01 --> nP25_06_02
  nP25_01_03 --> nP25_06_02
  nP25_02_03 --> nP26_00_01
  nP25_05_01 --> nP26_00_03
  nP26_00_01 --> nP26_01_01
  nP26_00_01 --> nP26_02_01
  nP26_00_01 --> nP26_03_01
  nP26_00_01 --> nP26_04_01
  nP26_00_01 --> nP26_05_01
  nP26_00_01 --> nP26_06_01
  nP26_00_01 --> nP26_07_01
  nP26_00_01 --> nP26_08_01
  nP26_00_01 --> nP26_09_01
  nP26_00_01 --> nP26_10_01
  nP27_1_01 --> nP27_1_02
  nP27_1_01 --> nP27_1_03
  nP27_1_01 --> nP27_1_04
  nP27_1_03 --> nP27_1_04
  nP27_1_01 --> nP27_1_06
  nP27_1_01 --> nP27_1_07
  nP27_1_06 --> nP27_1_07
  nP27_1_08 --> nP27_1_07
  nP27_1_01 --> nP27_1_08
  nP27_1_02 --> nP27_1_09
  nP27_1_07 --> nP27_1_09
  nP27_1_08 --> nP27_2_02
  nP27_1_07 --> nP27_2_03
  nP27_2_02 --> nP27_2_03
  nP27_1_08 --> nP27_3_02
  nP27_1_08 --> nP27_3_04
  nP27_1_08 --> nP27_5_01
  nP27_1_08 --> nP27_8_01
  nP27_1_07 --> nP27_8_03
  nP27_1_03 --> nP27_8_04
  nP28_6_01 --> nP28_6_02
  nP29_1_01 --> nP29_1_02
  nP28_4_01 --> nP29_1_02
  nP29_1_02 --> nP29_1_03
  nP29_1_01 --> nP29_2_01
  nP29_2_03 --> nP29_3_02
  nP29_1_02 --> nP29_7_04
  nP29_1_02 --> nP29_10_01
  nP29_2_01 --> nP29_10_01
  nP29_1_01 --> nP29_10_02
  nP30_12_01 --> nP30_12_02
  nP31_1_01 --> nP31_1_02
  nP31_1_01 --> nP31_1_03
  nP31_1_01 --> nP31_1_04
  nP31_1_01 --> nP31_1_05
  nP31_1_01 --> nP31_1_06
  nP31_1_03 --> nP31_1_06
  nP31_1_01 --> nP31_1_07
  nP31_1_01 --> nP31_2_01
  nP31_1_06 --> nP31_2_01
  nP31_1_01 --> nP31_3_01
  nP31_1_01 --> nP31_4_01
  nP31_1_01 --> nP31_5_01
  nP31_1_01 --> nP31_6_01
  nP31_1_01 --> nP31_13_01
  nP31_1_03 --> nP31_13_01
  nP30_2_01 --> nP31_13_01
  classDef p0 fill:#f9d6d5,stroke:#a33;
  class nP27_1_01,nP27_1_02,nP27_1_03,nP27_1_06,nP27_1_07,nP27_1_08,nP27_8_03,nP28_8_04,nP29_1_01,nP29_1_02,nP29_10_02,nP30_12_01,nP31_1_01,nP31_1_02,nP31_1_03 p0;
```
<!-- END GENERATED:graph -->

Reading of the critical path. The longest P0/P1 chain starts in the data platform (P24.01.01, P24.02.01, P24.05.01, P24.05.02), passes the orchestration layer (P25.02.03) and ends in the Programme 4 protocol (P26.00.01 and then its studies). Two consequences follow. First, every programme study depends on the dataset catalogue and versioned persistence (P24.05.*), so the dataset-identity work of section 2 and the catalogue are on the critical path of everything in Wave 4, not a side task. Second, P24.01.01 and P24.02.01 are already implemented but unverified; the time they save is only real once an independent verifier accepts them, so scheduling the independent verification of those rows early shortens the critical path more than any new implementation does.

## 5. Wave 1 implementation assignments (return item 6)

### 5.1 Entry conditions and what already exists

Entry conditions, all outside this document's authority to waive:

1. The baseline integrity gate in the owner record (regenerate and record the environment report, finish the original integrity fixers, re-verify affected rows, rebaseline the staleness guards, run the baseline on a stable merged tree). The Section 5 round-10 verdict leaves S05.1.03, S05.1.05 and S05.1.07 at Failed verification (57 strict pins). Wave 1 work that sits on the original data layer (the dataset catalogue and the point-in-time builder in particular) must not claim more than the original rows it depends on.
2. Owner approval of the OD-05 proposal (section 2) before `ExperimentManager.spec_hash` or any stored run identifier changes. The new-hash modules in `dataplatform` and `experiment` do not touch it and can proceed.
3. Owner confirmation of the operation mapping of each existing export path (section 9.4) before any existing route is gated; until then the gate runs in shadow mode (it records what it would refuse and refuses nothing that is refused today).

Already merged at the tip and Implemented, unverified: P24.01.01 (provider registry), P24.01.02 (licence record), P24.01.03 (capability evidence), P24.02.01 (immutable raw store), P24.06.01 (quality framework), P25.01.01 and P25.02.01 (experiment DAG specification and configuration validation); P25.01.02 and P25.01.03 are In progress. The first deliverable of Wave 1 is therefore the independent verification of these rows, not new code. The work below is the remainder, ordered by dependency (the P24 ids and their depends_on come from the CSV, not from this prose).

### 5.2 Sub-waves and parallelism

| Sub-wave | Rows | Depends on | Can run in parallel with |
|---|---|---|---|
| 1a | P24.08.01 (vintages, `BitemporalStore` extension), P24.04.01 (instrument master, WS-D2), canonical temporal contract type (ADR-0001, no row id of its own; it is the shared type of P24.08.01, P24.02.02 and P24.05.01) | P24.01.01 (merged) | each other, and the verification of the merged rows |
| 1b | P24.02.02 (append-only revisions), P24.03.01 (canonical normalisation entry point) | P24.02.01 (merged), P24.08.01 | 1a items not yet finished (P24.03.01 needs only P24.02.01) |
| 1c | P24.05.01 (dataset catalogue), P24.14.01 (data-use gate) | P24.02.01, P24.01.02 (both merged) | 1b |
| 1d | P24.05.02 (persist training datasets, cite version ids), P24.10.01 (incremental ingestion), P24.12.01 (lineage graph) and the P2 rows P24.11.01 (schema versions), P24.04.02 | P24.05.01 | each other |
| 1e | P24.13.01 (point-in-time dataset builder) | P24.05.02, P24.08.01, P24.04.02 | nothing else in Wave 1 |

WS-D4 (event-level storage, P24.09.*) is not in Wave 1: it depends on the Wave 5 event schema (P27.1.01) and its real-data row is Blocked. The OD-05 change of `ExperimentManager` (P25.07.05, WS-O4) is a Wave 2 item gated on owner approval of section 2.

### 5.3 Assignments

Each assignment lists rows, files to create or touch, tests, acceptance evidence, parallelism and non-goals. Files named as "serialised" are touched by more than one assignment and are edited by one agent at a time. All work is additive; no stored format of a verified original component changes without the migration and regression evidence OD-01 requires.

**T. Temporal contract (ADR-0001; supports P24.08.01, P24.02.02, P24.05.01).**
Files to create: `src/dataplatform/temporal.py` (frozen dataclass of the eight timestamps, with ordering invariants and a UTC-only normaliser reusing `utils.timeparse`), `tests/test_dataplatform_temporal.py`, `docs/temporal_contract.md`. Files to touch: `src/dataplatform/rawstore.py` (use the shared type instead of its private checker; behaviour unchanged, proven by the existing `tests/test_dataplatform_rawstore.py` passing unmodified), `src/research/dataplatform_bridge.py` (adapter functions for the engine event model, `Event.ts_ns` and `available_at`, and for `BitemporalStore` valid and known time).
Tests: ordering invariants (a table of every allowed and refused order), delayed publication (value published after the event is invisible at a decision time between them), revision (a revision is visible only from its own known time), time zones (naive input refused, aware input normalised, daylight-saving boundaries), historical replay (replaying receipt order reproduces the as-of view at every cut), and adapter round trips against `BitemporalStore.as_of`.
Acceptance evidence: command and pass counts of the above, plus a regression run of the existing raw-store, bitemporal and engine event tests with no change.
Non-goals: no change to `engine` event ordering; no refactor of `BitemporalStore`; no conflation of event time and publication time in any adapter, and no default that fills a missing timestamp from another.

**S. Immutable revision storage and as-of retrieval (P24.02.02, P24.08.01; ADR-0002).**
Files to create: `src/dataplatform/revisions.py` (append-only revision chain keyed by dataset, series key and valid time; as-of resolution by known time), `tests/test_dataplatform_revisions.py`. Files to touch: `src/research/datalayer.py` only through a documented adapter (a read view, not an edit) if the adapter needs it; `src/marketdata/storage.py` is NOT edited in Wave 1: the row P24.02.02 asks for MarketStore bar revisions to be appended, and the owner decision OD-02 makes a MarketStore schema change a later step that needs fixture-based migration tests, backward compatibility and independent verification. Wave 1 therefore delivers the revision chain in the parallel store and a documented, tested bridge that records every `upsert_bars` overwrite as a revision record (capture, not replacement), and proposes the MarketStore migration for owner approval. ASSUMPTION: this satisfies the first part of P24.02.02 ("never overwrites a stored observation") for the parallel store only and not for MarketStore itself; the row therefore cannot be completed in Wave 1 and its status text must say so.
Tests: a revision never changes an earlier record (hash of earlier records unchanged), as-of at each known time returns the right vintage, the first release stays queryable, concurrent appends are serialised, a corrupt or deleted record is detected by `audit()`, and an `upsert_bars` overwrite is captured with both values.
Non-goals: no MarketStore schema migration; no real vintage data (P24.08.02 stays Blocked); no downloader wiring.

**I. Dataset identity (ADR-0003; supports P24.05.01, P25.07.05).**
Files to create: `src/dataplatform/identity.py` (canonical serialisation, `dataset_hash`, `artifact_hash`; pure functions; reuses `experiment.config.canonical_json` semantics by specification, not by import, because `experiment` is layer 6), `tests/test_dataplatform_identity.py`. The mutation tests M1 to M19 of section 2.9 that concern only dataset and artifact hashes belong here; the ones that concern `ExperimentManager` belong to the Wave 2 assignment.
Acceptance evidence: every mutation in the generated demonstration (section 2.3) changes `dataset_hash` where it should and the rename-only edit does not; a property test (hypothesis, once OD-11 is installed; a fixed-seed fallback until then) that equal contents give equal hashes under column permutation of the canonical form and unequal contents never collide on the generated cases.
Non-goals: `ExperimentManager.spec_hash` and the `runs` table are NOT touched (owner approval of section 2 first); `src/ml/provenance.py` is not edited, only specified as the prototype.

**R. Rights and provider registry completion (P24.01.02, P24.14.01; ADR-0005).**
Files to touch: `src/dataplatform/registry.py` (add reviewer and clause reference to each licence record, backward compatible), new `src/dataplatform/gate.py` (path-to-operation mapping, shadow mode and enforce mode, scan helper), `tests/test_dataplatform_gate.py`; `docs/data_platform.md`. The webapp slot lines in `src/webapp/api.py` (marked `slot:`) are touched only to add a read-only `/api/dataplatform/gate` report if the existing dataplatform API does not already carry it.
Tests: unknown is denied for every operation and every row; a row whose terms were not read grants nothing; the scan test lists every writer and export path of section 9.4 and fails on a new unrouted one; shadow mode never changes a response; quarantine blocks bundles that include a quarantined dataset.
Non-goals: no provider is activated; no terms text is paraphrased into a grant without the terms having been read; the P24.14.01 "override logged" clause is not implemented (conflicts with OD-09; the row text needs an owner-approved amendment).

**C. Catalogue, lineage and schema versions (P24.05.01, P24.05.02, P24.12.01, P24.11.01).**
Files to create: `src/dataplatform/catalogue.py` (immutable manifests with checksums, schema version, licence flag, quality summary), `src/dataplatform/lineage.py` (multi-parent PROV-style graph with code hash and parameters), schema-version registry in `src/dataplatform/schema.py`, their tests. Files to touch (serialised, edited once): `src/research/datalayer.py::DatasetVersions` (an adapter that writes manifests into the catalogue; the existing single-parent chain keeps working), `src/ml/experiments.py` and the Alpha and Fundamentals pipeline entry points only to cite the version id (P24.05.02), which is where the original-row dependency on S05.1.* applies.
Tests: CP-05 (every lineage fact reconstructible from the lineage store alone), manifest tamper detection, forward and backward schema migration on fixtures, the ML manifest cites a catalogue version id, and old manifests without one still load.
Non-goals: no persisted dataset of real vendor data; no MarketStore migration; no DuckDB or Polars.

**D2. Instrument master (P24.04.01, P24.04.02, WS-D2).**
Files to create: `src/instruments/master.py` (layer 2; stable internal ids, identifier history with validity intervals, issuer link; reuses `fundamentals/security_master` logic by a documented adapter, not by import, because `fundamentals` is in the cycle) and tests. Acceptance: a ticker rename and a CUSIP change keep one internal id; as-of resolution returns the id valid at a date; synthetic fixtures only; OpenFIGI is NOT called (its terms are recorded as read, but activation needs the owner).
Non-goals: no external identifier lookup; no migration of `security_master`.

**D3. Quality and reconciliation (P24.06.02, P24.07.01, P2).** Not in the P0/P1 scope; listed so that the quality framework (merged) is wired to the catalogue once P24.05.01 exists. No new assignment in Wave 1 beyond the quality summary field of the catalogue manifest.

**D4. Event-level storage (P24.09.*).** Deferred to Wave 5; no Wave 1 work.

**V. Verification of the merged rows (P24.01.01, .02, .03, P24.02.01, P24.06.01, P25.01.01, P25.02.01).** An independent verifier (not the implementer) writes `tests/test_verify_dataplatform_*.py` and a `verify_*.json` update applied by the lead with `--allow-verified`. Mutation controls: remove a registry row, corrupt a stored object, delete a fixture, flip a licence flag; each must be detected. This is the only assignment that can change a status to Verified, and only on its own evidence.

### 5.4 Serialised edits and slot discipline

| Shared file | Why serialised | Owner of the edit in Wave 1 |
|---|---|---|
| `scripts/check_architecture.py` (`LAYERS`) | one line per new package | the lead, after owner approval of ADR-0007 (the `rates` diff is in section 6) |
| `src/webapp/api.py`, `server.py` (`slot:` lines) | registration of routers | R, once |
| `src/research/datalayer.py` | `DatasetVersions` manifest adapter | C, once; S and T add read-only adapters in new files |
| `src/framework/experiments.py` (`spec_hash`, `runs` table) | OD-05 stored identifiers | nobody in Wave 1 (Wave 2, after approval) |
| `src/marketdata/storage.py` | MarketStore schema | nobody in Wave 1 (OD-02) |
| `tracking/updates/*.json` | tracker updates | each implementer writes its own file; the lead applies; nobody uses `--allow-verified` except the verifier |

## 6. Architecture decision records and proposed LAYERS changes (return item 7)

The records are in `docs/adr/` (index `docs/adr/README.md`). Each states the owner decision it implements, the decision, rejected alternatives, consequences, required tests and the gate before implementation. They are proposals in the sense that the owner approved the direction, not the exact text.

| ADR | Subject | Owner decision | Implementation state at the tip |
|---|---|---|---|
| ADR-0001 | Canonical temporal contract and bridge adapters | OD-01 | raw-store side merged; shared type and engine adapter remain |
| ADR-0002 | Parallel immutable raw store; MarketStore stays operational | OD-02 | object store merged; revisions, manifests, as-of remain |
| ADR-0003 | Dataset, spec, execution and artifact identity | OD-05 | not started; `experiment` identity merged; `spec_hash` v2 awaits approval |
| ADR-0004 | Native in-repo orchestration | OD-06 | `src/experiment` merged (layer 6); determinism limited to tested backends |
| ADR-0005 | Dataset-level rights registry; unknown is denied | OD-09 | registry and gate merged; reviewer field, path routing, scan test remain |
| ADR-0006 | Columnar storage: pyarrow and Parquet only | OD-13 | pyarrow already a base dependency; no DuckDB or Polars |
| ADR-0007 | Layer-3 `rates` package reusing Vasicek and CIR | OD-15 | not started; needs the LAYERS entry |
| ADR-0008 | Layer-2 Protocols implemented by higher-layer packages; package placement | OD-24 | `dataplatform: 2` and `experiment: 6` merged |

**Layering result.** `experiment: 6` and `dataplatform: 2` are already in `LAYERS`. The block below re-derives, from the import graph, whether each package joins the existing module-level cycle, and prints the exact diff still needed (`rates`). `dataplatform` imports `marketdata` and `instruments` lazily inside functions; that keeps the module-level cycle unchanged, as the simulation shows, and the negative control shows what a module-level `marketdata` import would do.

<!-- BEGIN GENERATED:layers -->
Baseline (current tree, `python scripts/check_architecture.py`): 2161 cross-package imports; module-level import cycle(s): `[['alphalab', 'derivatives', 'distributional', 'equity', 'forecast', 'fundamentals', 'ml', 'models', 'portfolio', 'signals']]`.

Packages that can reach that cycle by module-level imports (30): __main__, algo, alphalab, assets, cli, derivatives, distributional, engine, equity, execution_sim, experiment, finml, forecast, framework, fundamentals, marketdata, mathlib, microstructure, ml, mllab, models, portfolio, research, risk, signals, strategies, swaps, systemic, universelab, webapp. A new package P joins the cycle only if it can reach the cycle AND the cycle can reach it; every package at a higher layer may legally import P, so the cycle reaches P as soon as one cycle member does. The safe rule is therefore: **a new package may import at module level only packages outside this set.**

Layer 0-3 packages outside the set (the permitted import targets): books, cashflow, causal, control, data, dataplatform, distributed, econometrics, features, instruments, ledger, network, numerics, probability, references, rl, scenarios, signalbook, stats, store, utils.

Simulation, worst case (every package at the same or a higher layer, except the allowlisted packages themselves, imports the new package at module level; the new package imports exactly its allowlist). Result must equal the baseline cycle and must add no upward import. Rule that goes with it: a package on an allowlist never imports the new package back:

| Package | Layer | Module-level import allowlist | Simulated importers | Allowlist members that reach the cycle | Cycle | Upward imports of its own |
|---|---|---|---|---|---|---|
| dataplatform | 2 | utils, data | 46 | none | unchanged | 0 |
| rates | 3 | utils, references, numerics, probability, stats, econometrics, control | 40 | none | unchanged | 0 |

Negative controls (the simulation must detect a package that WOULD join the cycle):

| Variant | Result | Upward imports of its own |
|---|---|---|
| dataplatform that also imported `marketdata` at module level (it imports it lazily) | joins the cycle: backtest, benchmarks, books, dataplatform, features, instruments, ledger, marketdata, ops, riskengine, validation | 0 |
| rates that also imports `derivatives` (a cycle member) | joins the cycle: backtest, benchmarks, books, ops, rates, riskengine, validation | 0 |

Exact proposed `LAYERS` diff (not applied). `experiment: 6` and `dataplatform: 2` are already merged into `LAYERS`, so only `rates` remains to be added; the `dataplatform` row above is an after-the-fact check of the merged package against the same rule:

```diff
--- a/scripts/check_architecture.py
+++ b/scripts/check_architecture.py
@@ -57 +57 @@
-    "microstructure": 3, "scenarios": 3, "network": 3, "mathlib": 3, "systemic": 3, "books": 3, "algo": 3,
+    "microstructure": 3, "scenarios": 3, "network": 3, "mathlib": 3, "systemic": 3, "books": 3, "algo": 3, "rates": 3,
```
<!-- END GENERATED:layers -->

The rule that falls out, and that `tests/test_phase2_readiness.py` pins, is: a new package may import at module level only packages that cannot reach the existing cycle; packages on its allowlist never import it back; lazy imports are allowed but are reported as part of the (much larger, already baselined) deferred-import cycle. Regression tests proposed with the `rates` entry: `tests/test_architecture.py` pattern for `experiment` (asserts the layer, asserts the package is outside the module-level cycle, asserts it imports only downward, asserts only higher layers import it).

## 7. Dependency compatibility and installation plan (return item 8)

Method. Nothing was installed into the project environment. Index metadata came from the PyPI JSON API, and installability was tested by `pip install --dry-run --only-binary=:all:` with `--python-version`, `--platform manylinux2014_x86_64` and a target directory, in a throwaway virtual environment in the session scratchpad (`pip` resolves and reports the wheels it would install; it installs nothing). Constraints were the versions the project environment has today. Observed environment: Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, pyarrow 27.0.0, statsmodels 0.15.0. The repository declares `requires-python >=3.10`, and continuous integration and the Docker image use 3.10, 3.11 and 3.12 (Docker 3.11); numpy 2.5 and scipy 1.18 require Python 3.12 or newer, so on 3.10 and 3.11 the resolver picks older numpy and scipy (numpy 2.4.6 and scipy 1.17.1 on 3.11). A dependency plan must therefore name versions per interpreter.

| Package | Decision | Role | Latest wheel-installable version by interpreter (3.10 / 3.11 / 3.12 / 3.13) | Licence | Dry-run on 3.13 with current numpy and scipy |
|---|---|---|---|---|---|
| hypothesis | OD-11 approved, pinned, test-only | property tests | 6.168.5 / 6.177.3 / 6.177.3 / 6.177.3 (installed here: 6.177.1) | MPL-2.0 (to be re-checked at pin time) | resolves |
| PyWavelets | OD-12 approved in principle, optional | independent reference for native DWT and MODWT (P29.7.04; P29.7.03 is Blocked) | 1.8.0 / 1.9.0 / 1.10.0 / 1.10.0 (1.10 needs 3.12 or newer) | MIT and BSD-3-Clause | resolves |
| CVXPY | OD-12 approved in principle, optional | independent numerical reference only; no row requires it | 1.7.5 / 1.10.0 / 1.10.0 / 1.10.0; pulls osqp, clarabel, scs, highspy, qdldl, sparsediffpy (sparsediffpy needs 3.11 or newer) | Apache-2.0 (solvers MIT or Apache-2.0; `ecos` is GPLv3 and only an extra, never to be installed) | resolves |
| linearmodels | OD-12: needs specific justification | panel econometrics | 7.1 (statsmodels 0.14.6 or newer, formulaic, pyhdfe, narwhals) | NCSA | resolves |
| ruptures | OD-12: needs specific justification | change-point detection | 1.1.10 (below 3.14) | BSD-2-Clause | resolves |
| pyarrow | OD-13 approved | Parquet and Arrow tables | 25.0.1 / 27.0.0 on the interpreters tested | Apache-2.0 | already installed and declared |
| networkx | UNDECLARED today | imported by `src/fundamentals/lab/graph.py`; the OD-06 DAG uses it | installed 3.7 | BSD-3-Clause | present, not declared |

Licence strings are the PyPI metadata fields as read on the day of the survey; they are not legal advice, and the compatibility of GPL-licensed extras (`ecos`) is the reason none of the optional extras may use `[all]` style installs.

**Specific justifications requested by OD-12.**

* linearmodels: no Phase II row needs it. The only candidate is the Fama-MacBeth style cross-sectional regression in P26.05.01, which the repository can implement natively (cross-sectional OLS per date plus a time-series standard error with a Newey-West correction, both already in `stats`), and a panel fixed-effects estimator is not named by any P0/P1 row. Recommendation: not requested now; reconsider if a panel-econometrics row is added, and then use it as an independent reference only.
* ruptures: no row needs it; online change-point detection (BOCPD) already exists natively in the repository, and no Phase II row names offline PELT or binary segmentation. Recommendation: not requested.
* PyWavelets: justified as an independent reference. P29.7.04 (P1) requires verification of wavelet and multiresolution tools; comparing a native implementation with a mature one is the only independent numerical check available without reading papers line by line. It is used only through `pytest.importorskip`, so tests skip, not fail, where it is absent.
* CVXPY: no row requires it (P28.3.04 is explicitly solver-free; P30.11.01 mentions a limitation of the native active-set quadratic programme). Recommendation: approve in principle, do not add to any file until a row names a specific comparison; then add as an optional extra used only through `pytest.importorskip`.

**Proposed declarations (not applied).**

1. Test-only: add to the existing `dev` extra of `pyproject.toml`: `hypothesis==6.177.1; python_version >= "3.11"` and `hypothesis==6.168.5; python_version < "3.11"`. The first pin is the version observed in this environment; ASSUMPTION: 6.177.1 is installable on 3.11 and 3.12 (a pure Python wheel; the dry run tested the newest release on each interpreter, not that exact version). Four test modules currently import hypothesis unconditionally (`tests/test_experiment_dag.py`, `test_targets_eval.py`, `test_sequential_online_e_bh.py`, `test_experiment_config.py`); until the pin lands those tests fail on a clean install, which is a present defect rather than a Phase II risk.
2. Optional: a new `reference` extra, `PyWavelets>=1.8,<2` and (later) `cvxpy>=1.7,<2`; not part of `[all]`, never required at import time.
3. `networkx` declared as a base dependency or removed from the two importers (owner choice; today it is used but undeclared).
4. No lock file exists. Procedure at change time: (a) edit `pyproject.toml`; (b) `python scripts/engineering_dependencies.py` regenerates `reports/engineering_dependencies.json` and `docs/engineering_dependencies.md`; (c) record the pip freeze of the resolved environment next to the baseline report (Wave 0); (d) run the full baseline on 3.11 and 3.13; (e) independent verification of the dependency rows. Deferred by owner decision: PyMC, NumPyro, knockpy, MAPIE, Numba, skfolio, Chronos and any pretrained weights.

## 8. Proposed benchmark-policy registry changes (return item 9)

Nothing in `src/benchmarks/policy.py` is edited. This section proposes entries in the schema of that file (`Policy`: id, title, architectures, task_family, targets, dataset_compat, baselines_required, baselines_optional, metrics, primary_metric, statistical, economic, evidence_required, failure, promotion, runner, runner_status, baselines_implemented, entry_points, promotable_sources, lower_is_better, notes, ladder_models; tiers library, exploratory, formal, promotion; registry `VERSION = 1`). Policies are task-specific; there is no universal threshold. Where a proposed metric or test is new to the repository it is named as such.

### 8.1 Rules common to all new families

1. Resolution risk. `policy_for(kind)` returns the first policy whose `architectures` contains the name. New architecture keys must be namespaced (`ts:lstm`, `ts:chronos`, `micro:logit`, ...) so that they cannot resolve to `ml.forward_return.neural`, which lists `lstm`, `gru`, `tcn` and others, or to `tsfm.zero_shot`, which lists `chronos` and `timesfm`. A new test must assert that the architecture sets of all policies are pairwise disjoint.
2. Registry `VERSION`. ASSUMPTION: adding entries is additive and keeps `VERSION = 1`; if stored records bind the version, the owner should decide whether a bump is wanted. This needs a check of `benchmarks/policy_records.jsonl` consumers before any edit.
3. No ghost policies. A policy is registered together with its runner or with `runner_status = "not_implemented"`, in which case the formal tier is refused (exploratory-only) exactly as for `pinn`, `rl.deep` and `graph.forecast` today.
4. Failure behaviour is the registry default (`_FAIL`): a missing, mismatched or tampered record refuses the formal run, a candidate that does not beat the best required baseline is stored as a failed verdict, a negative result is preserved. Evidence fields are the registry default `_EVID`; additions are listed per family.
5. Source classes. Evidence from simulated data has `promotable_sources = ()`; platform-data evidence follows the existing `("platform",)` default only where a real data source exists. Guarantees stay separated: theorem, analytical check, numerical recovery, synthetic experiment, retrospective empirical, prospective.
6. The statistical default is the paired Diebold-Mariano test with the Harvey-Leybourne-Newbold correction and a lag equal to the target overlap (already implemented); a model-confidence-set run is added where P29.10.01 asks for it, as a reported result and not as the acceptance rule, unless the owner decides otherwise.

### 8.2 Proposed families

| Policy id | Rows | Architectures (namespaced) | Baseline ladder (required; optional) | Primary metric and others | Gating | Existing policy it must NOT reuse, and why |
|---|---|---|---|---|---|---|
| `ts.classical` | P29.1.02 (P0), P29.1.01 | `ts:arima`, `ts:ets`, `ts:var`, `ts:dfm`, `ts:har` (econometric models are not neural, so S14.0.27 does not apply to them; the policy defines the protocol, not an obligation to beat) | naive, AR on trailing returns (`ar_ic`); seasonal naive only if seasonality is declared; optional drift | MASE or relative MSE against naive; RMSE and MAE reported; for nested pairs the Clark-West statistic | DM with HLN and a Newey-West lag of h-1; Clark-West for nested models; identical rolling origins, horizons, information sets and refit schedule for every model | `ml.forward_return.neural`: that policy is a cross-sectional rank-IC ladder for networks; a univariate series forecast has no cross-section and a different loss. `tsfm.zero_shot`: it declares seasonal naive not applicable and uses ridge as the classical rung, which is wrong for a family whose purpose is the classical rung |
| `ts.volatility` | P29.2.04, P29.2.06 | `ts:garch`, `ts:gjr`, `ts:egarch`, `ts:har_rv` | constant volatility, EWMA, GARCH(1,1) | QLIKE (primary; the exact form must be stated in the policy and tested for robustness to a noisy proxy, a property attributed to Patton 2011 in the literature: that reference is UNVERIFIED in this register and must be checked before the policy cites it); MSE on variance reported | DM on the QLIKE loss differential; proxy named (realised measure or squared return) | `dist.mdn_pnn`: that policy scores a whole predictive density by CRPS and has density baselines; a variance forecast is scored by a variance loss. Reusing it would let a variance forecast pass on a density metric it never produces |
| `ts.sequence` | P29.9.01 to P29.9.04 (deep nets on the common protocol) | `ts:lstm`, `ts:gru`, `ts:tcn`, `ts:patchtst`, `ts:nbeats`, `ts:nhits`, `ts:itransformer`, `ts:dlinear`, `ts:tft`, `ts:ssm` | naive, AR (`ar_ic`), ridge on lags; optional: ETS | MASE and relative MSE; for direction tasks a Brier score | DM against the best required baseline on identical origins; runner `sequence_evidence`, `runner_status = "not_implemented"` until written; S14.0.27 literal applies | `sde.neural` and `ml.forward_return.neural`: the first is a path-generation library with a not-implemented runner, the second a cross-sectional ladder. A series forecaster would otherwise pass on a ladder it cannot enter |
| `ts.foundation` | P29.9.05 (Blocked) | `ts:chronos`, `ts:timesfm` | naive, AR, ridge on lags, the best fitted classical model | MASE; probabilistic forms: CRPS or weighted interval score | evaluation window strictly after the model's pretraining cutoff, or contamination declared and the result labelled; no weights are downloaded (OD-12): the policy stays `not_implemented` and the row Blocked | `tsfm.zero_shot`: it has `chronos` and `timesfm` as architectures with the forward-return ladder; the namespaced keys avoid the clash, and this policy adds the contamination rule that the old one lacks. It is a candidate for a later owner-approved merge, not now |
| `micro.mid_direction`, `micro.fill_probability`, `micro.short_return` | P27.8.02 (P1), P27.2.04 (P3, Blocked) | `micro:logit`, `micro:gbm`, `micro:lstm` and similar | mid_direction: no-change prediction, sign persistence; fill probability: constant probability, touch-distance logit; short return: zero, last-return sign | Brier and log score for probabilities, calibration slope; RMSE for returns | DM with overlap-aware lag; simulated order flow only, `promotable_sources = ()`; real-data rows stay Blocked | `ml.forward_return.neural`: horizon and units differ (event time, not days) and the label is a microstructure event. `network.gnn`: simulated-task template, but with graph baselines that do not apply |
| `meta.learning` | P28.7.02 (P3) | `meta:maml` | pooled ERM, per-task ridge, closed-form quadratic oracle | query-set loss after k adaptation steps | task-level temporal split (adaptation tasks earlier than evaluation tasks); no leakage of evaluation tasks into the initialisation | `ml.factor_mlp`: single-task monthly cross-section; a meta-learner is evaluated across tasks |
| `online.aggregation` | P28.6.01, P28.6.02 (P1) | `online:ogd`, `online:eg`, `online:ons`, `online:adagrad`, `online:hedge` | best fixed expert in hindsight (oracle), equal weight, follow the leader | cumulative regret, and regret against the stated bound | the theorem (regret bound) is a guarantee stated separately from the empirical comparison; the empirical comparison is synthetic or retrospective and labelled | any neural policy: these are convex online algorithms with proven bounds, not complex neural architectures; S14.0.27 does not apply, and the policy only records evidence |
| `regime.detection` | Section 29 and 26 regime rows | `regime:hmm`, `regime:msar`, `regime:bocpd`, `regime:threshold` | single state, volatility threshold, label-shuffle control | log score of the filtered state probabilities; economic value only if stated | filtered (not smoothed) probabilities only, to avoid look-ahead; the shuffle control must lose | `dist.mdn_pnn`: density scoring of returns, not of state labels |
| `dist.neural_density` (conditional) | any new neural density architecture | new keys | as `dist.mdn_pnn` | as `dist.mdn_pnn` | reuse the existing walk-forward runner; `dist.mdn_pnn` itself stays unchanged | n/a |

For each row of the table, the "Existing policy it must NOT reuse" column is a design constraint proposed for owner approval. Metrics named here are standard in the forecast-evaluation literature; no equation number is quoted, and none of the cited works was read in full by this work (section 10).

### 8.3 MASTER_SPEC conflict analysis

* Classical, volatility, online and regime families contain no complex neural architecture, so S14.0.27 is not engaged; the policies define a common protocol and add no obligation. No conflict.
* Sequence, foundation, microstructure and meta-learning families contain neural architectures. S14.0.27 applies in its literal form: the formal tier must require the baseline ladder, and the exploratory tier is available only as the currently implemented explicit opt-in mode. No policy proposed here loosens the literal requirement; the exploratory tier remains subject to the separate approval below.
* The change of `VERSION`, the new optional policy field `exploratory_allowed` (suggested to make the exploratory behaviour policy-driven rather than route-driven) and the namespace convention are schema changes; each needs owner approval.
* Where a proposed baseline differs from MASTER_SPEC wording ("meaningful benchmarks"), the policy is stricter or equal; no weaker ladder is proposed.

### 8.4 Literal S14.0.27 and the exploratory-tier amendment (separate approval; not applied)

MASTER_SPEC.md section 14, line 296, row S14.0.27, mandatory, verbatim: "Prevent leakage via scaling, tuning, feature selection, graph construction and overlapping labels; require meaningful benchmarks before complex neural architectures."

The exact proposed amendment, as recorded in `KNOWN_LIMITATIONS.md` under "SPEC DISCREPANCY FOR OWNER APPROVAL" (for the owner to approve or reject; NOT applied, and no implementation workaround is proposed): "Require meaningful, task-appropriate benchmarks before any formal research experiment, model promotion or downstream strategy eligibility involving a complex neural architecture. Exploratory training without a benchmark is permitted only in an explicitly requested research mode whose outputs are labelled unvalidated, are excluded from promotion and downstream strategy use, and cannot be presented as validated. Low-level mathematical library execution requires no financial benchmark certificate."

State of the implementation until a decision: the default on every route is the mandatory benchmark (`enforce` or `formal`); the unvalidated mode is an explicit opt-in labelled `unvalidated` and `promotion_eligible: false`; the row S14.0.27 stays at most Implemented, unverified. The new Phase II families inherit exactly that behaviour and add no new opt-down.

## 9. Data-rights registry design (return item 10)

### 9.1 What exists and what this design adds

`src/dataplatform/registry.py` already implements the core (see ADR-0005, section "Reconciliation"). This section specifies the complete target and marks each element as merged or remaining.

| Element | Specification | State |
|---|---|---|
| Key | (provider, dataset); one row per dataset | merged |
| Operation states | per operation `yes`, `no` or `unknown`; `unknown` is denied everywhere | merged for redistribution, commercial use, access, storage, research, derived outputs, retention |
| Evidence | terms URL, date the terms were read, `verified` flag, `basis` (provider terms, self-generated, user responsibility) | merged |
| Evidence to add | reviewer, clause or section reference, short quotation (bounded length), date reviewed | remaining |
| Attribution | `attribution_required` and text | merged |
| Storage restriction | free text | merged |
| Retention | state `retention` | merged; retention duration and deletion rule not modelled |
| Gate | `licence_gate(operation, provider, dataset)` returns the row only for an explicit verified `yes`, else raises `LicenceError` | merged |
| Quarantine | `quarantined(provider, dataset)`; a dataset whose redistribution is not confirmed is refused by every export, bundle or publish operation | merged; 30 of 33 rows quarantined |
| Self-generated | a self-generated licence is valid only for a synthetic row | merged |
| Path routing | each repository export and publication path calls the gate | remaining (P24.14.01) |
| Scan test | a test fails on any writer or export path that is not on the inventory below | remaining |

### 9.2 Rules

Unknown equals denied. A state is `yes` only when the provider's own terms were read and a clause is recorded; a statement from a repository document, a README or memory is not evidence. A licence for a dataset whose terms cannot be read stays `unknown` and the dataset is quarantined. Quarantine means: usable locally for research, excluded from anything that leaves the working tree or enters a committed, packaged, published or shared artifact. Lifting a quarantine needs a recorded reading of the terms and, for a non-synthetic dataset, an owner decision. The operation model is per dataset and not per provider, because providers publish datasets under different terms (for example the ECB and the SEC publish different series under different conditions).

### 9.3 Licence gate API (existing names; proposed additions marked)

`licence_gate(operation, provider, dataset) -> ProviderRow` (merged); `require_redistribution`, `quarantined`, `rights`, `licence_ref` (merged); proposed: `check_path(path_id, datasets) -> GateDecision` in `gate.py`, mapping a named repository path to the operation it performs (for example CSV export of a result that contains vendor values performs `derived_outputs` and `redistribution`), with `mode = "shadow"` (record and allow what is allowed today) or `"enforce"`. The decision of which operation each path performs is an owner decision (section 9.4) because it determines which existing user-visible behaviour changes.

### 9.4 Export and publication paths found in the repository (inventory by search; to be guarded)

| Path | Where | What leaves the working tree | Proposed operation |
|---|---|---|---|
| `GET /api/health/export` | `src/webapp/health_api.py` (`export`) | CSV of data-health results | derived outputs |
| `GET /api/research/export` | `src/webapp/research_api.py` | CSV or Markdown of research results | derived outputs |
| `/api/fund/pit/export` | fundamentals API | Parquet written to `data/user/pit` | storage (local) and derived outputs on download |
| `/api/store` backups | store API | zip of `data/user` | storage and redistribution if shared |
| client-side `download()` | `src/webapp/static/app.js` (line 60) | any JSON, CSV or SVG the page holds | derived outputs; cannot be gated server-side except at the producing route |
| tearsheets and dashboards | `src/framework/tearsheet.py`, `src/framework/dashboard.py` | HTML and figures with series values | derived outputs and redistribution |
| model reports | `src/ml/model_report.py` | reports | derived outputs |
| `RawStore.export_bundle` | `src/dataplatform/rawstore.py` | raw objects | redistribution (already gated) |
| committed raw data | `data/raw/*` (15 Yahoo ETF CSVs, FRED macro, framework and alternative data, Fama-French factors, crypto, CFTC, 172 FOMC texts), manifests in `data/metadata/*.json` | in the repository and in the Docker image | redistribution; manifests carry no licence field today |
| package data | `src/assets/free_data/*.csv` via `[tool.setuptools.package-data]` | shipped inside the wheel | redistribution |
| script writers | about 41 scripts under `scripts/` and many `to_csv`, `to_parquet`, `write_text` calls under `src/` writing to `reports/` and `docs/` | files that may be committed | derived outputs and redistribution |

Observed fact that matters for rights: a large body of third-party data is already committed (228 tracked files under `data/`) and packaged. The registry records that only 7 of 33 rows have verified terms. The design does not decide that the committed data must be removed; it requires that the owner be told which committed datasets have `unknown` redistribution, which is a legal question outside the repository. This is a limitation, listed again in section 11.

Tension to resolve: P24.14.01 allows "export of a flagged dataset with an explicit override logged". OD-09 says unknown is denied and the owner decision prevails. The gate therefore implements no override; the row text needs an amendment approved by the owner. Guarding an existing route changes behaviour for unknown-licence data (an export that works today would be refused); hence shadow mode first, then an owner-confirmed enforce date.

### 9.5 Provider matrix (OD-03)

Everything in the table is NOT VERIFIED unless the status says that terms were read; "read" means read by the Phase II part-A audit on 2026-12-22 (`docs/phase_ii/part_a/data_sources_s24.md`), not re-read in this work. This work read no terms page; its entries repeat the audit and the registry. No licence fact is added from memory. Costs and historical depth are not stated where they were not read. No provider is activated and no paid subscription is taken.

| Need | Candidates named in the repository | Terms status | What would have to be read (primary sources) before any use |
|---|---|---|---|
| Survivorship-free equities (including delistings) | none in the platform; Yahoo (survivor bias), Massive (ex Polygon), Stooq, Alpha Vantage, Nasdaq Data Link | Yahoo read (derivation and redistribution restrictions per audit); others NOT VERIFIED | vendor terms of service, data licence, redistribution and derived-data clauses, delisting coverage and history depth in the vendor documentation |
| Fundamentals, as filed | SEC EDGAR and XBRL (companyfacts, submissions) | read (free, rate limit stated by the SEC; identification requirement) | SEC fair-access page already read; XBRL availability from about 2009-2011 as stated by the audit |
| Fundamentals, non-US | EDINET, OpenDART, CVM | NOT VERIFIED | each agency's terms of use and API conditions |
| Macro vintages | ALFRED (FRED) | FRED terms read (third-party series carry their own rights); host unreachable in the sandbox | FRED and ALFRED terms and the per-series copyright notes |
| Macro and rates, other | ECB Data Portal, US Treasury FiscalData | read (ECB: citation required; Treasury: free to copy and redistribute) | none beyond what was read, plus per-dataset notes |
| Macro, other | World Bank, Federal Reserve Board, Bank of England, BLS, EIA | World Bank partially read; the rest NOT VERIFIED | dataset-specific terms pages |
| Options and derivatives | Deribit public API, Cboe delayed quotes, Massive, historical vendors (OptionMetrics, Cboe DataShop, ORATS: paid, not investigated) | Deribit and Cboe NOT VERIFIED; historical vendors not investigated | vendor licence and academic-use terms; cost; whether storage and derived outputs are allowed |
| Positioning | CFTC Commitments of Traders | read (public US government data per the audit) | none beyond what was read |
| Event-level and order-book data | LOBSTER (paid), exchange feeds, Coinbase and Kraken public streams | NOT VERIFIED | vendor licence; storage and research rights; cost |
| Rates and credit | Treasury, ECB (read); TRACE and swap curves not investigated; FRED DGS unreachable here | partly read | FINRA TRACE licence, vendor swap-curve terms |
| Supply chains | none free identified | NOT VERIFIED | commercial vendor terms; S07.0.15 stays Blocked |
| Identifiers | OpenFIGI, GLEIF | OpenFIGI read (rate limits stated); GLEIF page returned 404 | GLEIF licence page |

Coverage, historical depth, timestamp semantics, access requirements, storage, research, redistribution and derived-output rights are recorded per row in `src/dataplatform/registry.py`; the fields not read are `unknown`. Priority of work if the owner activates providers, in order of value to Programme 4 and lowest risk: SEC (already usable), ECB and Treasury (already verified), then ALFRED vintage access (blocked here by the network), then everything else after a terms reading. This order is a proposal, not an activation.

## 10. Research reference verification register (return item 11)

Method. Each citation attached to a P0 or P1 row (the `references` column of the CSV) was identified, then looked up in Crossref, arXiv or the publisher's page. A match of authors, title, venue, year and volume or pages is "bibliographically verified". Status "implemented" means the repository has code for the method (and the row is Implemented, unverified); it does not mean a methodological review. No work in the register was read in full by this work, so no entry is "methodologically reviewed", "numerically reproduced", "empirically replicated" or "extended". Entries that could not be matched are UNVERIFIED REFERENCE and no equation number, theorem number or DOI is stated for them. The register is `docs/phase_ii/wave1_reference_register.csv` (columns key, match, citation, kind, status, doi, evidence); the table below is generated from it and its coverage of the P0/P1 `references` fragments is checked by `scripts/phase2_readiness.py --check`.

<!-- BEGIN GENERATED:register -->
118 register entries. Status counts: identified: 12, bibliographically verified: 76, implemented: 23, UNVERIFIED REFERENCE: 7.

| Key | Citation as cited by the requirement rows | Kind | Status | DOI / identifier | Evidence | Cited by P0/P1 rows |
|---|---|---|---|---|---|---|
| wilkinson2016 | Wilkinson et al., The FAIR Guiding Principles..., Scientific Data 3:160018 (2016) | journal article | bibliographically verified | 10.1038/sdata.2016.18 | Crossref record 10.1038/sdata.2016.18: Wilkinson et al., Scientific Data, vol 3, issue 1, 2016 (article number 160018 is encoded in the DOI suffix sdata.2016.18; the record has no page field); not read in full | P24.05.01 |
| wangstrong1996 | Wang & Strong, Beyond accuracy: what data quality means to data consumers, J. Management Information Systems 12(4):5-33 (1996) | journal article | bibliographically verified | 10.1080/07421222.1996.11518099 | Crossref record 10.1080/07421222.1996.11518099: Wang et al., Journal of Management Information Systems, vol 12(4), pages 5-33, year 1996; not read in full: methodological review NOT performed | P24.01.01, P24.01.02, P24.02.01 |
| snodgrass1999 | Snodgrass, Developing Time-Oriented Database Applications in SQL (Morgan Kaufmann 1999) | book | UNVERIFIED REFERENCE | none | Crossref search by title returned an unrelated record; no external record located: details UNVERIFIED | P24.02.02, P24.08.01 |
| croushore2001 | Croushore & Stark, A real-time data set for macroeconomists, J. Econometrics 105(1):111-130 (2001) | journal article | bibliographically verified | 10.1016/s0304-4076(01)00072-0 | Crossref record 10.1016/s0304-4076(01)00072-0: Croushore et al., Journal of Econometrics, vol 105(1), pages 111-130, year 2001; not read in full: methodological review NOT performed | P24.02.02, P24.08.01, P24.13.01 |
| fellegi1969 | Fellegi & Sunter, A theory for record linkage, JASA 64(328):1183-1210 (1969) | journal article | bibliographically verified | 10.1080/01621459.1969.10501049 | Crossref record 10.1080/01621459.1969.10501049: Fellegi et al., Journal of the American Statistical Association, vol 64(328), pages 1183-1210, year 1969; not read in full: methodological review NOT performed | P24.04.01 |
| openfigi | OpenFIGI documentation (rate limits) | provider documentation | identified | none | the part-A audit recorded 'rate limits read 2026-12-22'; this work did not re-read it; a documentation page, not a bibliographic work | P24.04.01 |
| prov | Moreau & Missier (eds), W3C PROV-DM Recommendation 2013-04-30 | standard | bibliographically verified | none | W3C page https://www.w3.org/TR/prov-dm/ fetched 2026-12-23: title 'PROV-DM: The PROV Data Model', editors Moreau and Missier, date 30 April 2013, status W3C Recommendation; not read in full | P24.12.01 |
| lopezdeprado2018 | Lopez de Prado, Advances in Financial Machine Learning (Wiley 2018) | book | UNVERIFIED REFERENCE | none | Crossref returned an unrelated SSRN paper by the same author; the book itself was not located: UNVERIFIED | P24.13.01 |
| kahn1962 | Kahn, Topological sorting of large networks, CACM 5(11):558-562 (1962) | journal article | implemented | 10.1145/368996.369025 | Crossref record 10.1145/368996.369025: Kahn et al., Communications of the ACM, vol 5(11), pages 558-562, year 1962; implemented in src/experiment/schedule.py (Kahn levels, compared in tests with networkx.topological_generations) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P25.01.01, P25.01.02 |
| cormen | Cormen et al., Introduction to Algorithms (MIT Press) | book | UNVERIFIED REFERENCE | none | edition not stated by the row; no external record located by this work: UNVERIFIED | P25.01.01 |
| bailey2014 | Bailey & Lopez de Prado, The deflated Sharpe ratio, J. Portfolio Management 40(5):94-107 (2014) | journal article | implemented | 10.3905/jpm.2014.40.5.094 | Crossref record 10.3905/jpm.2014.40.5.094: Bailey and Lopez de Prado, The Journal of Portfolio Management, vol 40(5), pages 94-107, 2014; implemented in src/stats/inference.py and src/backtest/metrics.py (existing code, Implemented - unverified); not read in full | P25.05.01, P26.00.01, P26.00.03, P26.05.01 |
| white2000 | White, A reality check for data snooping, Econometrica 68(5) (2000) | journal article | implemented | 10.1111/1468-0262.00152 | Crossref record 10.1111/1468-0262.00152: White et al., Econometrica, vol 68(5), pages 1097-1126, year 2000; pages not stated by the row; record gives 1097-1126; implemented in src/validation/multiple_testing.py::white_reality_check (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P25.05.01 |
| hansen2005 | Hansen, A test for superior predictive ability, JBES 23(4) (2005) | journal article | bibliographically verified | 10.1198/073500105000000063 | Crossref record 10.1198/073500105000000063: Hansen et al., Journal of Business &amp; Economic Statistics, vol 23(4), pages 365-380, year 2005; pages not stated by the row; not read in full: methodological review NOT performed | P25.05.01 |
| hou2020 | Hou, Xue & Zhang, Replicating anomalies, Rev. Financial Studies 33(5):2019-2133 (2020) | journal article | bibliographically verified | 10.1093/rfs/hhy131 | Crossref record 10.1093/rfs/hhy131: Hou et al., The Review of Financial Studies, vol 33(5), pages 2019-2133, year 2018; differences from the citation: year 2018; not read in full: methodological review NOT performed | P26.00.01, P26.00.03, P26.05.01 |
| wangramdas2022 | Wang & Ramdas, False discovery rate control with e-values, JRSSB 84(3):822-852 (2022) | journal article | implemented | 10.1111/rssb.12489 | Crossref record 10.1111/rssb.12489: Wang et al., Journal of the Royal Statistical Society Series B: Statistical Methodology, vol 84(3), pages 822-852, year 2022; implemented in src/validation/sequential.py::e_bh (RESEARCH_REGISTRY R4; FDR checked by simulation, not a replication of the paper's numbers) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.00.03, P26.08.01 |
| avellaneda2010 | Avellaneda & Lee, Statistical arbitrage in the US equities market, Quantitative Finance 10(7):761-782 (2010) | journal article | bibliographically verified | 10.1080/14697680903124632 | Crossref record 10.1080/14697680903124632: Avellaneda et al., Quantitative Finance, vol 10(7), pages 761-782, year 2010; not read in full: methodological review NOT performed | P26.01.01 |
| kipf2017 | Kipf & Welling, ICLR 2017, arXiv:1609.02907 | arXiv preprint / conference | bibliographically verified | arXiv:1609.02907 | arXiv API record: 'Semi-Supervised Classification with Graph Convolutional Networks', Thomas N. Kipf, Max Welling, first submitted 2016-09-09; the ICLR 2017 venue is not confirmed by this work; not read in full | P26.01.01 |
| lw2004 | Ledoit & Wolf, A well-conditioned estimator for large-dimensional covariance matrices, JMVA 88(2):365-411 (2004) | journal article | bibliographically verified | 10.1016/s0047-259x(03)00096-4 | Crossref record 10.1016/s0047-259x(03)00096-4: Ledoit et al., Journal of Multivariate Analysis, vol 88(2), pages 365-411, year 2004; not read in full: methodological review NOT performed | P26.02.01 |
| lw2020 | Ledoit & Wolf, Analytical nonlinear shrinkage of large-dimensional covariance matrices, Ann. Stat. 48(5):3043-3065 (2020) | journal article | bibliographically verified | 10.1214/19-aos1921 | Crossref record 10.1214/19-aos1921: Ledoit et al., The Annals of Statistics, vol 48(5), pages 3043-3065, year 2020; not read in full: methodological review NOT performed | P26.02.01 |
| elw2019 | Engle, Ledoit & Wolf, Large dynamic covariance matrices, JBES 37(2):363-375 (2019) | journal article | bibliographically verified | 10.1080/07350015.2017.1345683 | Crossref record 10.1080/07350015.2017.1345683: Engle et al., Journal of Business &amp; Economic Statistics, vol 37(2), pages 363-375, year 2017; differences from the citation: year 2017; not read in full: methodological review NOT performed | P26.02.01 |
| dgu2009 | DeMiguel, Garlappi & Uppal, Optimal versus naive diversification, RFS 22(5):1915-1953 (2009) | journal article | bibliographically verified | 10.1093/rfs/hhm075 | Crossref record 10.1093/rfs/hhm075: DeMiguel et al., Review of Financial Studies, vol 22(5), pages 1915-1953, year 2007; differences from the citation: year 2007; not read in full: methodological review NOT performed | P26.02.01 |
| hamilton1989 | Hamilton, A new approach to the economic analysis of nonstationary time series and the business cycle, Econometrica 57(2):357-384 (1989) | journal article | implemented | 10.2307/1912559 | Crossref record 10.2307/1912559: Hamilton et al., Econometrica, vol 57(2), pages 357, year 1989; differences from the citation: pages 357; record carries first page only (357); implemented in src/models/regime_hmm.py (RESEARCH_REGISTRY RG2: implemented from the formulas, Gaussian emissions only) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.03.01 |
| adams2007 | Adams & MacKay, Bayesian online changepoint detection, arXiv:0710.3742 (2007) | arXiv preprint | implemented | arXiv:0710.3742 | arXiv API record: 'Bayesian Online Changepoint Detection', Ryan Prescott Adams, David J. C. MacKay, 2007-10-19; src/models/regime_bayes.py::bocpd_online exists, its fidelity to the paper is UNVERIFIED (RESEARCH_REGISTRY queued list); not read in full | P26.03.01 |
| angbekaert2002 | Ang & Bekaert, International asset allocation with regime shifts, RFS 15(4):1137-1187 (2002) | journal article | bibliographically verified | 10.1093/rfs/15.4.1137 | Crossref record 10.1093/rfs/15.4.1137: Ang et al., Review of Financial Studies, vol 15(4), pages 1137-1187, year 2002; not read in full: methodological review NOT performed | P26.03.01 |
| guidolin2007 | Guidolin & Timmermann, Asset allocation under multivariate regime switching, JEDC 31(11):3503-3544 (2007) | journal article | bibliographically verified | 10.1016/j.jedc.2006.12.004 | Crossref record 10.1016/j.jedc.2006.12.004: Guidolin and Timmermann, Journal of Economic Dynamics and Control, vol 31(11), pages 3503-3544, 2007; not read in full | P26.03.01 |
| gneiting2007 | Gneiting & Raftery, Strictly proper scoring rules, prediction, and estimation, JASA 102(477):359-378 (2007) | journal article | implemented | 10.1198/016214506000001437 | Crossref record 10.1198/016214506000001437: Journal of the American Statistical Association, vol 102(477), pages 359-378, 2007; CRPS implemented in src/distributional/scoring.py (existing code, Implemented - unverified); not read in full | P26.04.01 |
| dgt1998 | Diebold, Gunther & Tay, Evaluating density forecasts with applications to financial risk management, Int. Economic Review 39(4):863-883 (1998) | journal article | bibliographically verified | 10.2307/2527342 | Crossref record 10.2307/2527342: Diebold et al., International Economic Review, vol 39(4), pages 863, year 1998; differences from the citation: pages 863; record carries first page only (863); not read in full: methodological review NOT performed | P26.04.01 |
| christoffersen1998 | Christoffersen, Evaluating interval forecasts, Int. Economic Review 39(4):841-862 (1998) | journal article | implemented | 10.2307/2527341 | Crossref record 10.2307/2527341: Christoffersen et al., International Economic Review, vol 39(4), pages 841, year 1998; differences from the citation: pages 841; record carries first page only (841); implemented in src/distributional/scoring.py and src/risk/var.py (Christoffersen coverage tests; RESEARCH_REGISTRY DF17) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.04.01 |
| kupiec1995 | Kupiec, Techniques for verifying the accuracy of risk measurement models, Federal Reserve Board FEDS Working Paper 95-24 (1995) | working paper | implemented | none | implemented in src/distributional/scoring.py::kupiec and src/risk/var.py (existing code); the working paper itself was not looked up by this work: citation as written in RESEARCH_REGISTRY DF17, UNVERIFIED REFERENCE | P26.04.01 |
| novymarx2013 | Novy-Marx, The other side of value: the gross profitability premium, JFE 108(1):1-28 (2013) | journal article | bibliographically verified | 10.1016/j.jfineco.2013.01.003 | Crossref record 10.1016/j.jfineco.2013.01.003: Novy-Marx et al., Journal of Financial Economics, vol 108(1), pages 1-28, year 2013; not read in full: methodological review NOT performed | P26.05.01 |
| ff2015 | Fama & French, A five-factor asset pricing model, JFE 116(1):1-22 (2015) | journal article | bibliographically verified | 10.1016/j.jfineco.2014.10.010 | Crossref record 10.1016/j.jfineco.2014.10.010: Journal of Financial Economics, vol 116(1), pages 1-22, 2015; not read in full | P26.05.01 |
| hawkes1971 | Hawkes, Spectra of some self-exciting and mutually exciting point processes, Biometrika 58(1):83-90 (1971) | journal article | implemented | 10.1093/biomet/58.1.83 | Crossref record 10.1093/biomet/58.1.83: HAWKES et al., Biometrika, vol 58(1), pages 83-90, year 1971; implemented in src/microstructure/hawkes.py (RESEARCH_REGISTRY RH1) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.06.01 |
| bacry2015 | Bacry, Mastromatteo & Muzy, Hawkes processes in finance, arXiv:1502.04592 (2015) | arXiv preprint | bibliographically verified | arXiv:1502.04592 | arXiv API record: 'Hawkes processes in finance', Emmanuel Bacry, Iacopo Mastromatteo, Jean-François Muzy, 2015-02-16; journal publication details (the row's RH4 reference to Market Microstructure and Liquidity 1(1):1550005) are NOT verified by this work; not read in full | P26.06.01 |
| rhannotation | (annotation in the row: journal volume not confirmed; RESEARCH_REGISTRY RH4 lists Market Microstructure and Liquidity 1(1):1550005) | annotation | identified | none | this is a fragment of the Bacry et al. citation, not a separate work; see bacry2015 | P26.06.01 |
| ogata1981 | Ogata, On Lewis' simulation method for point processes, IEEE Trans. Inf. Theory 27(1):23-31 (1981) | journal article | bibliographically verified | 10.1109/tit.1981.1056305 | Crossref record 10.1109/tit.1981.1056305: Ogata et al., IEEE Transactions on Information Theory, vol 27(1), pages 23-31, year 1981; not read in full: methodological review NOT performed | P26.06.01 |
| leeready1991 | Lee & Ready, Inferring trade direction from intraday data, J. Finance 46(2):733-746 (1991) | journal article | implemented | 10.1111/j.1540-6261.1991.tb02683.x | Crossref record 10.1111/j.1540-6261.1991.tb02683.x: LEE et al., The Journal of Finance, vol 46(2), pages 733-746, year 1991; implemented in src/microstructure/order_flow.py::lee_ready (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.06.01, P27.3.01 |
| gj2014 | Gatheral & Jacquier, Arbitrage-free SVI volatility surfaces, Quantitative Finance 14(1):59-71 (2014) | journal article | implemented | 10.1080/14697688.2013.819986 | Crossref record 10.1080/14697688.2013.819986: Quantitative Finance, vol 14(1), pages 59-71, issued 2013 (online-first year; the issue is 2014); SVI constrained fitting in src/derivatives/arbfree.py (existing code); not read in full | P26.07.01 |
| gjr2018 | Gatheral, Jaisson & Rosenbaum, Volatility is rough, Quantitative Finance 18(6):933-949 (2018) | journal article | bibliographically verified | 10.1080/14697688.2017.1393551 | Crossref record 10.1080/14697688.2017.1393551: Quantitative Finance, vol 18(6), pages 933-949, 2018; not read in full | P26.07.01 |
| bl1978 | Breeden & Litzenberger, Prices of state-contingent claims implicit in option prices, J. Business 51(4):621-651 (1978) | journal article | implemented | 10.1086/296025 | Crossref record 10.1086/296025: Breeden et al., The Journal of Business, vol 51(4), pages 621, year 1978; differences from the citation: pages 621; record carries first page only (621); implemented in src/derivatives/arbfree.py (Breeden-Litzenberger density; existing code) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.07.01 |
| wsr2024 | Waudby-Smith & Ramdas, Estimating means of bounded random variables by betting, JRSSB (2024) | journal article | implemented | 10.1093/jrsssb/qkad009 | Crossref record 10.1093/jrsssb/qkad009: Waudby-Smith et al., Journal of the Royal Statistical Society Series B: Statistical Methodology, vol 86(1), pages 1-27, year 2023; differences from the citation: year 2023; record lists vol 86(1):1-27, issued 2023 (online); the row gives no volume; implemented in src/validation/sequential.py betting confidence sequences (RESEARCH_REGISTRY R1) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.08.01 |
| rgvs2023 | Ramdas, Grunwald, Vovk & Shafer, Game-theoretic statistics and safe anytime-valid inference, Statistical Science 38(4):576-601 (2023) | journal article | implemented | 10.1214/23-sts894 | Crossref record 10.1214/23-sts894: Statistical Science, vol 38(4), pages 576-601, 2023; implemented in src/validation/sequential.py (RESEARCH_REGISTRY R2; existing code, Implemented - unverified); not read in full | P26.08.01 |
| howard2021 | Howard, Ramdas, McAuliffe & Sekhon, Time-uniform, nonparametric, nonasymptotic confidence sequences, Ann. Stat. 49(2):1055-1080 (2021) | journal article | implemented | 10.1214/20-aos1991 | Crossref record 10.1214/20-aos1991: Howard et al., The Annals of Statistics, vol 49(2), pages 1055-1080, year 2021; implemented in src/validation/sequential.py::confidence_sequence_subgaussian (RESEARCH_REGISTRY R3) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.08.01 |
| choeramdas2024 | Choe & Ramdas, Comparing sequential forecasters, Operations Research 72(4):1368-1387 (2024) | journal article | implemented | 10.1287/opre.2021.0792 | Crossref record 10.1287/opre.2021.0792: Choe et al., Operations Research, vol 72(4), pages 1368-1387, year 2024; implemented in src/validation/sequential.py::compare_forecasters (RESEARCH_REGISTRY R8) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.08.01 |
| shin2024 | Shin, Ramdas & Rinaldo, E-detectors, NEJSDS 2(2):229-260 (2024) | journal article | implemented | 10.51387/23-NEJSDS51 | Crossref record 10.51387/23-NEJSDS51: The New England Journal of Statistics in Data Science, pages 229-260, issued 2023-12 (online); volume/issue not in the record (the row gives 2(2)); arXiv:2203.03532 'E-detectors: a nonparametric framework for sequential change detection' by Shin, Ramdas, Rinaldo; implemented in src/validation/sequential.py::e_detector (RESEARCH_REGISTRY R10); not read in full | P26.08.01 |
| en2001 | Eisenberg & Noe, Systemic risk in financial systems, Management Science 47(2):236-249 (2001) | journal article | implemented | 10.1287/mnsc.47.2.236.9835 | Crossref record 10.1287/mnsc.47.2.236.9835: Eisenberg et al., Management Science, vol 47(2), pages 236-249, year 2001; implemented in src/systemic/clearing.py (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P26.09.01 |
| aot2015 | Acemoglu, Ozdaglar & Tahbaz-Salehi, Systemic risk and stability in financial networks, AER 105(2):564-608 (2015) | journal article | bibliographically verified | 10.1257/aer.20130456 | Crossref record 10.1257/aer.20130456: Acemoglu et al., American Economic Review, vol 105(2), pages 564-608, year 2015; not read in full: methodological review NOT performed | P26.09.01 |
| bp2009 | Brunnermeier & Pedersen, Market liquidity and funding liquidity, RFS 22(6):2201-2238 (2009) | journal article | bibliographically verified | 10.1093/rfs/hhn098 | Crossref record 10.1093/rfs/hhn098: Review of Financial Studies, vol 22(6), pages 2201-2238, issued 2008 (online-first; the issue is 2009); not read in full | P26.09.01 |
| covar2016 | Adrian & Brunnermeier, CoVaR, AER 106(7) (2016); cited by the row as 'Brunnermeier CoVaR' | journal article | bibliographically verified | 10.1257/aer.20120555 | Crossref record 10.1257/aer.20120555: Adrian and Brunnermeier, American Economic Review, vol 106(7), pages 1705-1741, 2016; the row names only Brunnermeier; not read in full | P26.09.01 |
| panyang2010 | Pan & Yang, A survey on transfer learning, IEEE TKDE 22(10):1345-1359 (2010) | journal article | bibliographically verified | 10.1109/tkde.2009.191 | Crossref record 10.1109/tkde.2009.191: Pan et al., IEEE Transactions on Knowledge and Data Engineering, vol 22(10), pages 1345-1359, year 2010; not read in full: methodological review NOT performed | P26.10.01 |
| gkx2020 | Gu, Kelly & Xiu, Empirical asset pricing via machine learning, RFS 33(5):2223-2273 (2020) | journal article | bibliographically verified | 10.1093/rfs/hhaa009 | Crossref record 10.1093/rfs/hhaa009: Gu et al., The Review of Financial Studies, vol 33(5), pages 2223-2273, year 2020; not read in full: methodological review NOT performed | P26.10.01 |
| lopezpaz2016 | Lopez-Paz & Oquab, Revisiting classifier two-sample tests, arXiv:1610.06545 | arXiv preprint | bibliographically verified | arXiv:1610.06545 | arXiv API record: 'Revisiting Classifier Two-Sample Tests', David Lopez-Paz, Maxime Oquab, 2016-10-20; not read in full | P26.10.01 |
| hasbrouck2007 | Hasbrouck, Empirical Market Microstructure (Oxford University Press 2007) | book | bibliographically verified | 10.1093/oso/9780195301649.001.0001 | Crossref/DOI record 10.1093/oso/9780195301649.001.0001: 'Empirical Market Microstructure', Hasbrouck, 2007 (edited-book); the row marks this UNVERIFIED REFERENCE; the DOI record found by this work resolves it; not read in full | P27.1.01, P27.1.02, P27.1.03, P27.1.04, P27.1.06, P27.3.01, P27.8.01, P27.8.03, P27.8.04, P29.10.02 |
| bouchaud2018 | Bouchaud, Bonart, Donier & Gould, Trades, Quotes and Prices (Cambridge University Press 2018) | book | bibliographically verified | 10.1017/9781316659335 | Crossref/DOI record 10.1017/9781316659335: 'Trades, Quotes and Prices', Bouchaud, Bonart, Donier, Gould, 2018 (monograph); DOI queried directly; not read in full | P27.1.06, P27.1.07 |
| cst2010 | Cont, Stoikov & Talreja, A stochastic model for order book dynamics, Operations Research 58(3):549-563 (2010) | journal article | bibliographically verified | 10.1287/opre.1090.0780 | Crossref record 10.1287/opre.1090.0780: Operations Research, vol 58(3), pages 549-563, 2010; not read in full | P27.1.07, P27.1.08, P27.1.09, P27.2.02, P27.5.01 |
| lmz2002 | Lo, MacKinlay & Zhang, Econometric models of limit-order executions, JFE 65(1):31-71 (2002) | journal article | bibliographically verified | 10.1016/s0304-405x(02)00134-4 | Crossref record 10.1016/s0304-405x(02)00134-4: Lo et al., Journal of Financial Economics, vol 65(1), pages 31-71, year 2002; not read in full: methodological review NOT performed | P27.2.03 |
| cks2014 | Cont, Kukanov & Stoikov, The price impact of order book events, J. Financial Econometrics 12(1):47-88 (2014) | journal article | bibliographically verified | 10.1093/jjfinec/nbt003 | Crossref record 10.1093/jjfinec/nbt003 (found with a container-title query): The Price Impact of Order Book Events, Cont, Kukanov, Stoikov, vol 12(1), pages 47-88, issued 2013 online-first; not read in full | P27.3.02 |
| stoikov2018 | Stoikov, The micro-price: a high-frequency estimator of future prices, Quantitative Finance 18(12):1959-1966 (2018) | journal article | bibliographically verified | 10.1080/14697688.2018.1489139 | Crossref record 10.1080/14697688.2018.1489139: Stoikov et al., Quantitative Finance, vol 18(12), pages 1959-1966, year 2018; not read in full: methodological review NOT performed | P27.1.07, P27.1.08, P27.1.09, P27.2.02, P27.3.02, P27.3.04, P27.5.01 |
| dm1995 | Diebold & Mariano, Comparing predictive accuracy, JBES 13(3):253-263 (1995) | journal article | implemented | 10.1080/07350015.1995.10524599 | Crossref record 10.1080/07350015.1995.10524599: Journal of Business &amp; Economic Statistics, vol 13(3), pages 253-263, 1995; implemented in src/validation/forecast_tests.py::diebold_mariano (existing code; P28.4.03 Implemented - unverified); not read in full | P27.8.02, P28.4.03, P28.8.01, P29.1.01, P29.1.02, P29.1.03, P29.10.01 |
| rw2005 | Romano & Wolf, Stepwise multiple testing as formalized data snooping, Econometrica 73(4):1237-1282 (2005) | journal article | bibliographically verified | 10.1111/j.1468-0262.2005.00615.x | Crossref record 10.1111/j.1468-0262.2005.00615.x: Econometrica, vol 73(4), pages 1237-1282, 2005; not read in full | (none of P0/P1) |
| vw2021 | Vovk & Wang, E-values: calibration, combination and applications, Ann. Stat. 49(3):1736-1754 (2021) | journal article | bibliographically verified | 10.1214/20-aos2020 | Crossref record 10.1214/20-aos2020: Vovk et al., The Annals of Statistics, vol 49(3), pages 1736-1754, year 2021; not read in full: methodological review NOT performed | (none of P0/P1) |
| hln2011 | Hansen, Lunde & Nason, The model confidence set, Econometrica 79(2):453-497 (2011) | journal article | bibliographically verified | 10.3982/ecta5771 | Crossref record 10.3982/ecta5771: Econometrica, vol 79(2), pages 453-497, 2011; no implementation in the repository (P28.4.01 MISSING); not read in full | P28.4.01, P28.8.01, P29.1.02, P29.1.03 |
| hln1997 | Harvey, Leybourne & Newbold, Testing the equality of prediction mean squared errors, Int. J. Forecasting 13(2):281-291 (1997) | journal article | bibliographically verified | 10.1016/s0169-2070(96)00719-4 | Crossref record 10.1016/s0169-2070(96)00719-4: Harvey et al., International Journal of Forecasting, vol 13(2), pages 281-291, year 1997; not read in full: methodological review NOT performed | (none of P0/P1) |
| cw2007 | Clark & West, Approximately normal tests for equal predictive accuracy in nested models, J. Econometrics 138(1):291-311 (2007) | journal article | implemented | 10.1016/j.jeconom.2006.05.023 | Crossref record 10.1016/j.jeconom.2006.05.023: Journal of Econometrics, vol 138(1), pages 291-311, 2007; implemented in src/validation/forecast_tests.py::clark_west (existing code); not read in full | P28.4.03 |
| pr1994 | Politis & Romano, The stationary bootstrap, JASA 89(428):1303-1313 (1994) | journal article | implemented | 10.1080/01621459.1994.10476870 | Crossref record 10.1080/01621459.1994.10476870: Politis et al., Journal of the American Statistical Association, vol 89(428), pages 1303-1313, year 1994; implemented in src/probability/resampling.py (stationary_indices, optimal_block_length) (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P28.5.02 |
| pw2004 | Politis & White, Automatic block-length selection for the dependent bootstrap, Econometric Reviews 23(1):53-70 (2004) | journal article | bibliographically verified | 10.1081/etc-120028836 | Crossref record 10.1081/etc-120028836: Politis et al., Econometric Reviews, vol 23(1), pages 53-70, year 2004; not read in full: methodological review NOT performed | P28.5.02 |
| hazan2016 | Hazan, Introduction to online convex optimization, Foundations and Trends in Optimization 2(3-4):157-325 (2016) | monograph | identified | 10.1561/9781680831719 | Crossref search found DOI 10.1561/9781680831719 for the title but the record has no container, volume or pages; the row's 'web-verified' marker is therefore NOT reproduced beyond identification | P28.6.01 |
| cesabianchi2006 | Cesa-Bianchi & Lugosi, Prediction, Learning, and Games (Cambridge University Press 2006) | book | bibliographically verified | 10.1017/cbo9780511546921 | Crossref/DOI record 10.1017/cbo9780511546921: 'Prediction, Learning, and Games', Cesa-Bianchi, Lugosi, 2006 (monograph); DOI queried directly; not read in full | P28.6.01, P28.6.02 |
| hw1998 | Herbster & Warmuth, Tracking the best expert, Machine Learning 32(2):151-178 (1998) | journal article | bibliographically verified | 10.1023/a:1007424614876 | Crossref record 10.1023/a:1007424614876: Herbster et al., Machine Learning, vol 32(2), pages 151-178, year 1998; not read in full: methodological review NOT performed | P28.6.02 |
| bc2015 | Barber & Candes, Controlling the false discovery rate via knockoffs, Ann. Stat. 43(5):2055-2085 (2015) | journal article | bibliographically verified | 10.1214/15-aos1337 | Crossref record 10.1214/15-aos1337: Barber et al., The Annals of Statistics, vol 43(5), pages 2055-2085, year 2015; not read in full: methodological review NOT performed | (none of P0/P1) |
| gw2006 | Giacomini & White, Tests of conditional predictive ability, Econometrica 74(6):1545-1578 (2006) | journal article | bibliographically verified | 10.1111/j.1468-0262.2006.00718.x | Crossref record 10.1111/j.1468-0262.2006.00718.x: Giacomini et al., Econometrica, vol 74(6), pages 1545-1578, year 2006; not read in full: methodological review NOT performed | P29.1.03 |
| lutkepohl2005 | Lutkepohl, New Introduction to Multiple Time Series Analysis (Springer 2005) | book | bibliographically verified | 10.1007/978-3-540-27752-1 | Crossref/DOI record 10.1007/978-3-540-27752-1: 'New Introduction to Multiple Time Series Analysis', Lütkepohl, 2005 (book); not read in full | P29.2.01, P29.2.02, P29.2.03 |
| durbin2012 | Durbin & Koopman, Time Series Analysis by State Space Methods, 2nd ed. (Oxford University Press 2012) | book | bibliographically verified | 10.1093/acprof:oso/9780199641178.001.0001 | Crossref/DOI record 10.1093/acprof:oso/9780199641178.001.0001: 'Time Series Analysis by State Space Methods', Durbin, Koopman, 2012 (monograph); edition not shown by the record; not read in full | P29.2.01, P29.2.02 |
| clk2013 | Creal, Koopman & Lucas, Generalized autoregressive score models with applications, J. Applied Econometrics 28(5):777-795 (2013) | journal article | bibliographically verified | 10.1002/jae.1279 | Crossref record 10.1002/jae.1279: Creal et al., Journal of Applied Econometrics, vol 28(5), pages 777-795, year 2012; differences from the citation: year 2012; record year 2012 is online-first; not read in full: methodological review NOT performed | P29.2.04 |
| bgr2010 | Banbura, Giannone & Reichlin, Large Bayesian vector auto regressions, J. Applied Econometrics 25(1):71-92 (2010) | journal article | bibliographically verified | 10.1002/jae.1137 | Crossref record 10.1002/jae.1137: Bańbura et al., Journal of Applied Econometrics, vol 25(1), pages 71-92, year 2010; differences from the citation: first author Bańbura; not read in full: methodological review NOT performed | P29.3.02 |
| baing2002 | Bai & Ng, Determining the number of factors in approximate factor models, Econometrica 70(1):191-221 (2002) | journal article | bibliographically verified | 10.1111/1468-0262.00273 | Crossref record 10.1111/1468-0262.00273: Bai et al., Econometrica, vol 70(1), pages 191-221, year 2002; not read in full: methodological review NOT performed | P29.4.01 |
| sw2002 | Stock & Watson, Forecasting using principal components from a large number of predictors, JASA 97(460):1167-1179 (2002) | journal article | bibliographically verified | 10.1198/016214502388618960 | Crossref record 10.1198/016214502388618960: Stock et al., Journal of the American Statistical Association, vol 97(460), pages 1167-1179, year 2002; not read in full: methodological review NOT performed | P29.4.01 |
| percival2000 | Percival & Walden, Wavelet Methods for Time Series Analysis (Cambridge University Press 2000) | book | bibliographically verified | 10.1017/cbo9780511841040 | DOI record queried directly 2026-12-23: 'Wavelet Methods for Time SeriesAnalysis', Percival and Walden, 2000; not read in full | P29.7.04 |
| merton1969 | Merton, Lifetime portfolio selection under uncertainty, Review of Economics and Statistics 51(3):247-257 (1969) | journal article | bibliographically verified | 10.2307/1926560 | Crossref record 10.2307/1926560: Merton et al., The Review of Economics and Statistics, vol 51(3), pages 247, year 1969; differences from the citation: pages 247; record carries first page only (247); not read in full: methodological review NOT performed | P30.2.01 |
| merton1971 | Merton, Optimum consumption and portfolio rules in a continuous-time model, Journal of Economic Theory 3(4):373-413 (1971) | journal article | bibliographically verified | 10.1016/0022-0531(71)90038-x | Crossref record 10.1016/0022-0531(71)90038-x: Merton et al., Journal of Economic Theory, vol 3(4), pages 373-413, year 1971; the row gives only 'Merton 1971, Journal of Economic Theory 3(4):373-413'; the title is taken from the Crossref record; not read in full: methodological review NOT performed | P30.2.01 |
| fleming2006 | Fleming & Soner, Controlled Markov Processes and Viscosity Solutions, 2nd ed. (Springer 2006) | book | bibliographically verified | 10.1007/0-387-31071-1 | Crossref/DOI record 10.1007/0-387-31071-1: 'Controlled Markov Processes and Viscosity Solutions', author list not in record, 2006 (book); author list not in record; not read in full | P30.2.01 |
| ls2001 | Longstaff & Schwartz, Valuing American options by simulation: a simple least-squares approach, RFS 14(1):113-147 (2001) | journal article | implemented | 10.1093/rfs/14.1.113 | Crossref record 10.1093/rfs/14.1.113: Longstaff et al., Review of Financial Studies, vol 14(1), pages 113-147, year 2001; implemented in src/derivatives/pricing.py::american_lsmc (existing code, Implemented - unverified; the paper was not read in full by this work, so methodological review is NOT claimed) | P30.3.01 |
| peskir2006 | Peskir & Shiryaev, Optimal Stopping and Free-Boundary Problems (Birkhauser 2006) | book | bibliographically verified | 10.1007/978-3-7643-7390-0 | Crossref/DOI record 10.1007/978-3-7643-7390-0: 'Optimal Stopping and Free-Boundary Problems', Peskir, Shiryaev, 2006 (book); DOI queried directly; not read in full | P30.3.01 |
| bs1977 | Brennan & Schwartz, The valuation of American put options, Journal of Finance 32(2):449-462 (1977) | journal article | bibliographically verified | 10.2307/2326779 | Crossref record 10.2307/2326779: Brennan et al., The Journal of Finance, vol 32(2), pages 449, year 1977; differences from the citation: pages 449; record carries first page only (449); not read in full: methodological review NOT performed | P30.3.01 |
| hw1990 | Hull & White, Pricing interest-rate-derivative securities, RFS 3(4):573-592 (1990) | journal article | bibliographically verified | 10.1093/rfs/3.4.573 | Crossref record 10.1093/rfs/3.4.573: Hull et al., Review of Financial Studies, vol 3(4), pages 573-592, year 1990; not read in full: methodological review NOT performed | P30.6.02 |
| brigo2006 | Brigo & Mercurio, Interest Rate Models - Theory and Practice, 2nd ed. (Springer 2006) | book | bibliographically verified | 10.1007/978-3-540-34604-3 | Crossref/DOI record 10.1007/978-3-540-34604-3: 'Interest Rate Models — Theory and Practice', author list not in record, 2006 (book); author list not in record; not read in full | P30.6.02 |
| asmussen2007 | Asmussen & Glynn, Stochastic Simulation: Algorithms and Analysis (Springer 2007) | book | bibliographically verified | 10.1007/978-0-387-69033-9 | Crossref/DOI record 10.1007/978-0-387-69033-9: 'Stochastic Simulation: Algorithms and Analysis', Asmussen, Glynn, 2007 (book); not read in full | P30.10.01 |
| bucklew2004 | Bucklew, Introduction to Rare Event Simulation (Springer 2004) | book | bibliographically verified | 10.1007/978-1-4757-4078-3 | Crossref/DOI record 10.1007/978-1-4757-4078-3: 'Introduction to Rare Event Simulation', Bucklew, 2004 (book); DOI queried directly; not read in full | P30.10.01 |
| munzner2014 | Munzner, Visualization Analysis and Design (CRC Press 2014) | book | bibliographically verified | 10.1201/b17511 | Crossref/DOI record 10.1201/b17511: 'Visualization Analysis and Design', Munzner, 2014 (book); DOI queried directly; the row also gives ISBN 978-1466508910 (not checked); not read in full | (none of P0/P1) |
| wilkinson2005 | Wilkinson, The Grammar of Graphics, 2nd ed. (Springer 2005) | book | bibliographically verified | 10.1007/0-387-28695-0 | Crossref/DOI record 10.1007/0-387-28695-0: 'The Grammar of Graphics', Wilkinson, 2005 (book); not read in full | (none of P0/P1) |
| wcag21 | W3C, Web Content Accessibility Guidelines (WCAG) 2.1 | standard | bibliographically verified | none | W3C page https://www.w3.org/TR/WCAG21/ fetched 2026-12-23: title 'Web Content Accessibility Guidelines (WCAG) 2.1'; the page lists a 05 June 2018 publication and the current republished Recommendation dated 06 May 2025; not read in full | (none of P0/P1) |
| saltelli2008 | Saltelli et al., Global Sensitivity Analysis: The Primer (Wiley 2008) | book | bibliographically verified | 10.1002/9780470725184 | Crossref/DOI record 10.1002/9780470725184: 'Global Sensitivity Analysis. The Primer', Saltelli, Ratto, Andres, Campolongo, 2007 (monograph); record year 2007 (online) versus cited 2008; not read in full | P31.2.01 |
| glasserman2004 | Glasserman, Monte Carlo Methods in Financial Engineering (Springer 2004) | book | bibliographically verified | 10.1007/978-0-387-21617-1 | Crossref/DOI record 10.1007/978-0-387-21617-1: 'Monte Carlo Methods in Financial Engineering', Glasserman, 2003 (book); Crossref issued year 2003 versus cited 2004: discrepancy NOT resolved; not read in full | P31.3.01 |
| wilk1968 | Wilk & Gnanadesikan, Probability plotting methods for the analysis of data, Biometrika 55(1):1-17 (1968) | journal article | bibliographically verified | 10.2307/2334448 | Crossref record 10.2307/2334448: Wilk et al., Biometrika, vol 55(1), pages 1, year 1968; differences from the citation: pages 1; record carries first page only (1); not read in full: methodological review NOT performed | P31.4.01 |
| kloeden1992 | Kloeden & Platen, Numerical Solution of Stochastic Differential Equations (Springer 1992) | book | bibliographically verified | 10.1007/978-3-662-12616-5 | Crossref/DOI record 10.1007/978-3-662-12616-5: 'Numerical Solution of Stochastic Differential Equations', Kloeden, Platen, 1992 (book); not read in full | P31.5.01 |
| hullman2015 | Hullman, Resnick & Adar, Hypothetical outcome plots outperform error bars and violin plots..., PLOS ONE 10(11):e0142444 (2015) | journal article | bibliographically verified | 10.1371/journal.pone.0142444 | Crossref record 10.1371/journal.pone.0142444: Hullman et al., PLOS ONE, vol 10(11), pages e0142444, year 2015; not read in full: methodological review NOT performed | P31.6.01 |
| terms_s24 | Terms pages fetched 2026-12-22 (data_sources_s24.md): SEC, ECB, FRED, Yahoo, Treasury, CFTC read; others NOT VERIFIED | provider terms | identified | none | a second-hand record: the part-A audit says the pages were read; this work did NOT re-read them, so none of their statements is entered as a granted right in the rights registry | (none of P0/P1) |
| terms_others | (continuation of the terms-pages citation) | annotation | identified | none | fragment of terms_s24 | (none of P0/P1) |
| sec_fair_access | SEC fair-access rules (10 requests per second, identifying User-Agent) | provider terms | identified | none | recorded by the part-A audit as read 2026-12-22 from the SEC page 'accessing-edgar-data'; not re-read by this work | P24.10.01 |
| licence_status | Licence status of Yahoo output, FRED third-party series, Fama-French library: NOT VERIFIED | provider terms | identified | none | explicitly NOT VERIFIED by the row itself; entered as unknown in the rights registry | P24.14.01 |
| not_applicable | Not applicable (process requirement) | none | identified | none | no reference | P30.12.01, P30.12.02, P31.1.07, P31.13.01 |
| bh1995 | Benjamini & Hochberg, Controlling the false discovery rate, JRSSB 57(1):289-300 (1995) | journal article | bibliographically verified | 10.1111/j.2517-6161.1995.tb02031.x | Crossref lookup 2026-12-24 (title+authors query), record 10.1111/j.2517-6161.1995.tb02031.x: Benjamini & Hochberg, JRSS Series B, vol 57 issue 1, pages 289-300, 1995; not read in full: methodological review NOT performed | P28.3.08, P28.8.01 |
| by2001 | Benjamini & Yekutieli, The control of the false discovery rate in multiple testing under dependency, Ann. Stat. 29(4):1165-1188 (2001) | journal article | bibliographically verified | 10.1214/aos/1013699998 | Crossref lookup 2026-12-24 (title+authors query), record 10.1214/aos/1013699998: Benjamini & Yekutieli, Annals of Statistics, vol 29 issue 4, pages 1165-1188, 2001; not read in full: methodological review NOT performed | P28.3.08 |
| hochberg1988 | Hochberg, A sharper Bonferroni procedure for multiple tests of significance, Biometrika 75(4):800-802 (1988) | journal article | bibliographically verified | 10.1093/biomet/75.4.800 | Crossref lookup 2026-12-24 (title+authors query), record 10.1093/biomet/75.4.800: Hochberg, Biometrika, vol 75 issue 4, pages 800-802, 1988; not read in full: methodological review NOT performed | (none of P0/P1) |
| storey2002 | Storey, A direct approach to false discovery rates, JRSSB 64(3):479-498 (2002) | journal article | bibliographically verified | 10.1111/1467-9868.00346 | Crossref lookup 2026-12-24 (title+authors query), record 10.1111/1467-9868.00346: Storey, JRSS Series B, vol 64 issue 3, pages 479-498, 2002; not read in full: methodological review NOT performed | P28.3.08 |
| javanmard2018 | Javanmard & Montanari, Online rules for control of false discovery rate and false discovery exceedance, Ann. Stat. 46(2):526-554 (2018) | journal article | bibliographically verified | 10.1214/17-aos1559 | Crossref lookup 2026-12-24 (title+authors query), record 10.1214/17-aos1559: Javanmard & Montanari, Annals of Statistics, vol 46 issue 2, pages 526-554, 2018; not read in full: methodological review NOT performed | (none of P0/P1) |
| hln1997 | Harvey, Leybourne & Newbold, Testing the equality of prediction mean squared errors, Int. J. Forecasting 13(2):281-291 (1997) | journal article | bibliographically verified | 10.1016/s0169-2070(96)00719-4 | Crossref lookup 2026-12-24 (title+authors query), record 10.1016/s0169-2070(96)00719-4: Harvey, Leybourne & Newbold, International Journal of Forecasting, vol 13 issue 2, pages 281-291, 1997; not read in full: methodological review NOT performed | P28.4.03 |
| clarkwest2007 | Clark & West, Approximately normal tests for equal predictive accuracy in nested models (NBER Technical Working Paper 326, 2006; published J. Econometrics 138(1):291-311 (2007)) | working paper | bibliographically verified | 10.3386/t0326 | Crossref lookup 2026-12-24 found only the NBER working-paper record 10.3386/t0326 (West & Clark, 2006); the journal publication details (J. Econometrics 138(1)) are from the citing row and were NOT confirmed by a Crossref record here; not read in full: methodological review NOT performed | P28.4.03 |
| holm_xu_ramdas | Holm (1979), Xu & Ramdas (2024), Ramdas et al. (2018): cited together by P28.3.08 as unverified | journal article | UNVERIFIED REFERENCE | none | cited by the row itself as UNVERIFIED; no external record was looked up for these three works: details UNVERIFIED (OD-17: no fabricated citations) | (none of P0/P1) |
| internal_assumption_registry | Internal pointer: the assumption registry of the sequential-evidence module (not a research reference) | annotation | identified | none | internal repository pointer, not a research reference | (none of P0/P1) |
| internal_sequential_sim | Internal pointer: modelled on src validation.sequential_sim (not a research reference) | annotation | identified | none | internal repository pointer, not a research reference | P28.8.03 |
| internal_od22 | Internal pointer: owner decision OD-22 (five-layer visualisation verification; not a research reference) | annotation | identified | none | internal governance pointer, not a research reference | P31.1.01, P31.1.02, P31.1.03, P31.1.04, P31.1.05, P31.1.06 |
| internal_dataviz | Internal pointer: the dataviz skill guidance read before UI work (not a research reference) | annotation | identified | none | internal tooling guidance, not a research reference; no citation is claimed | P31.1.01, P31.1.02, P31.1.03, P31.1.04, P31.1.05, P31.1.06 |
| bh1995 | Benjamini & Hochberg, Controlling the false discovery rate: a practical and powerful approach to multiple testing, JRSS-B 57(1):289-300 (1995) | journal article | bibliographically verified | 10.1111/j.2517-6161.1995.tb02031.x | Crossref lookup in an earlier Wave 3 round matched title, journal, volume, pages and year to this DOI; not read in full: methodological review NOT performed | P28.3.08, P28.8.01 |
| by2001 | Benjamini & Yekutieli, The control of the false discovery rate in multiple testing under dependency, Annals of Statistics 29(4):1165-1188 (2001) | journal article | bibliographically verified | 10.1214/aos/1013699998 | Crossref lookup in an earlier Wave 3 round matched title, journal, volume, pages and year to this DOI; not read in full: methodological review NOT performed | P28.3.08 |
| storey2002 | Storey, A direct approach to false discovery rates, JRSS-B 64(3):479-498 (2002) | journal article | bibliographically verified | 10.1111/1467-9868.00346 | Crossref lookup in an earlier Wave 3 round matched title, journal, volume, pages and year to this DOI; not read in full: methodological review NOT performed | P28.3.08 |
| holm1979 | Holm, A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6(2):65-70 (1979) | journal article | UNVERIFIED REFERENCE | none | The Crossref title search did not return this record: details not confirmed; no DOI stated | P28.3.08, P28.8.01 |
| am1992 | Andrews & Monahan, An improved heteroskedasticity and autocorrelation consistent covariance matrix estimator, Econometrica (1992) | journal article | UNVERIFIED REFERENCE | none | Cited from memory for the prewhitened HAC interval; not looked up: volume, pages and DOI not stated | (none of P0/P1) |
| cgm2011 | Cameron, Gelbach & Miller, Robust inference with multiway clustering, J. Business & Economic Statistics (2011) | journal article | UNVERIFIED REFERENCE | none | Cited from memory for the two-way cluster variance and its negative-variance remedy; not looked up: volume, pages and DOI not stated | (none of P0/P1) |
<!-- END GENERATED:register -->

Discrepancies found while verifying (kept visible, not silently corrected): several records carry an online-first year that differs from the print year (for example Hou 2018, DeMiguel 2007, Gatheral and Jacquier 2013, Brunnermeier and Pedersen 2008, Creal 2012, Waudby-Smith 2023, Shin 2023); the Crossref record gives only the first page for Hamilton 1989, Diebold, Gunther and Tay, Christoffersen, Breeden and Litzenberger, Merton 1969, Brennan and Schwartz and Wilk and Gnanadesikan; Glasserman is year 2003 in Crossref and 2004 in the cited form (unresolved); Saltelli is 2007 in Crossref and 2008 in the cited form; CoVaR is Adrian and Brunnermeier (the row says "Brunnermeier"); the Hazan monograph is only identified because the record has no volume or pages. Unverified references: Snodgrass 1999, Lopez de Prado 2018 (book) and Cormen (textbook); Patton 2011, mentioned in section 8, is not in the register and is UNVERIFIED REFERENCE (an earlier guessed DOI resolved to a different paper and was discarded).

## 11. Remaining blockers and explicit limitations (return item 12)

**Blockers (owner or time).**

1. OD-05 implementation waits for owner approval of section 2; until then `ExperimentManager.spec_hash` and the `runs` table are unchanged and every cache hit rests on the weak data key described in section 2.3.
2. The baseline integrity gate: S05.1.03, S05.1.05 and S05.1.07 are Failed verification at the Section 5 round-10 verdict; a stable merged-tree baseline has not been run by this work (items 2 and 3 of the owner list are out of scope here).
3. P24.14.01 row text conflicts with OD-09 (override clause); the exact amendment needs owner approval.
4. The exploratory-tier amendment of S14.0.27 (section 8.4) awaits separate approval; no workaround is implemented.
5. Operation mapping per export path (section 9.4) needs the owner's confirmation before any existing route is gated.
6. Data: no provider is activated; real-vintage macro data, survivorship-free equities, option chains, event-level data and supply chains are not available; all rows that need them stay Blocked (P24.08.02, P24.09.02, P27.2.04, P29.9.05, P30.6.06 and others, per the CSV).
7. The prospective semiconductor study stays unfrozen and blocked; the consumed NVDA and MU holdout stays protected. No holdout access or evaluation key creation took place in this work.
8. `hypothesis` and `networkx` are used but not declared (section 7).

**Explicit limitations of this document.**

* No source file, test of source, dependency, tracker row or benchmark policy was changed. The generator reads the tracker, the architecture checker and the register and writes only this document.
* The terms of every provider were taken second-hand from the part-A audit and the merged registry; this work did not re-read any terms page and did not contact any data provider.
* The dependency survey is a dry run on this machine's index access on one date; wheels and versions change, and a resolution on 3.10 was not performed with numpy or scipy at their newest versions because those need 3.12 or newer.
* The reference register is bibliographic. No paper was read in full; none of the methods was replicated by this work.
* The OD-05 mutation tests (M1 to M19) are specified, not implemented; the generated demonstration shows current behaviour only and is an observation on synthetic data.
* The cycle analysis is of module-level imports as seen by `scripts/check_architecture.py`; lazy imports place `dataplatform` in the large deferred-import cycle, which is baselined and unchanged.
* ASSUMPTIONS made and listed where used: registry `VERSION` unchanged by additive entries; the exact hypothesis pin installs on 3.11 and 3.12; the MarketStore part of P24.02.02 cannot be completed in Wave 1; the operation mapping of export paths.

**Open questions for the owner (new evidence only; settled decisions are not re-asked).**

1. Approve or amend the OD-05 proposal (section 2), in particular the assumptions listed in section 2.10.
2. Confirm the operation mapping of each export path and the date after which the gate moves from shadow to enforce (section 9.4).
3. Approve the amendment of the P24.14.01 row text (no override) and, separately, the exploratory-tier amendment of S14.0.27.
4. Decide on `networkx` (declare or remove) and on the `reference` extra for PyWavelets (CVXPY and the two deferred candidates stay out).
5. Decide whether committed third-party data with unknown redistribution rights (section 9.4) requires any action.
