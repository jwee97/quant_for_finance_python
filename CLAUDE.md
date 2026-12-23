# CLAUDE.md

The first part (down to the line "Repository-specific") is the repository owner's permanent instruction set, merged verbatim from the former `CLAUDE.MD`; it is authoritative and is changed only by the owner. The second part holds repository-specific commands and the exact session state.

---

Permanent Quantitative Finance Development Instructions

Source of truth

Always read MASTER_SPEC.md, IMPLEMENTATION_TRACKER.md, ARCHITECTURE.md, AUDIT_REPORT.md and KNOWN_LIMITATIONS.md before beginning substantial development.

The complete master specification remains authoritative across sessions.

Never silently reduce its scope.

Development standards

- Use maximum appropriate reasoning effort.
- Inspect existing implementations before adding new ones.
- Prefer mathematical correctness over implementation speed.
- Prefer research validity over attractive backtest results.
- Preserve backward compatibility.
- Avoid duplicate abstractions.
- Never substitute placeholders for required implementations.
- Never fabricate data, research findings or test results.
- Never conceal known limitations.
- Never weaken tests to hide implementation defects.
- Never claim completion without supporting evidence.

Task execution protocol

For every implementation task:

1. Read the requirement and acceptance criteria.
2. Inspect existing code.
3. Identify mathematical assumptions and dependencies.
4. Design the implementation.
5. Implement the actual functionality.
6. Integrate with existing APIs and research workflows.
7. Integrate applicable frontend controls.
8. Write automated tests.
9. Verify numerical and mathematical correctness.
10. Run regression tests.
11. Update documentation.
12. Update the persistent implementation tracker.
13. Record supporting evidence.

Quantitative research integrity

Enforce point-in-time data availability, temporal validation, realistic execution assumptions, appropriate statistical inference and reproducible research.

Always distinguish prediction, association and causation.

Always distinguish simulated, historical, replicated and prospective results.

Context and session management

Do not rely on conversation history as the sole record of project requirements.

Persist progress after every meaningful implementation milestone.

When approaching context or resource limits, record:

- Completed tasks.
- Files modified.
- Tests executed.
- Test results.
- Unresolved issues.
- Outstanding requirements.
- Next executable action.

On subsequent sessions, resume from this persistent state.

Completion

A module existing in the repository does not establish that its functionality is complete.

A passing unit test does not establish empirical alpha.

A frontend page does not establish working backend integration.

A model is verified only when all applicable acceptance criteria are supported by evidence.

Continue implementing outstanding feasible requirements rather than stopping after planning or partial delivery.

---

# Repository-specific

## Parallel workstreams
See `WORKSTREAM_BRIEF.md` (agents work in git worktrees; shared files are touched only through marked `slot:` lines; tracker updates travel as `tracking/updates/<name>.json` and are applied by `python scripts/tracker.py apply`; only an independent verification pass may use `--allow-verified`). `python scripts/run_baseline.py` runs the full suite resumably in chunks (`--report` prints totals).

## Resume protocol
Read `MASTER_SPEC.md` → `IMPLEMENTATION_TRACKER.md` → `VERIFICATION_REPORT.md` → `KNOWN_LIMITATIONS.md` → `AUDIT_REPORT.md`, then `python scripts/tracker.py summary`.

## Tracker
`tracking/requirements.csv` is the source of truth (one row per bullet of MASTER_SPEC sections 5–23). `python scripts/tracker.py sync|summary|render|check|set`. *Verified* requires every layer (backend, api, ui, unit,
integration, numerical, empirical, docs) `yes` or `n/a` with a reason, evidence naming a command and result, and existing test files (`tracker.py check` enforces it). `scripts/tracker_seed_audit.py` records the
audit and the verified section-6 work and is idempotent. Never delete a row to shrink the denominator.

## Commands
- Evidence engine: `python -m pytest tests/test_sequential_evidence.py tests/test_sequential_evidence_api.py tests/test_webapp_sequential_evidence_browser.py -q -o addopts=""` (61 tests, ~35 s)
- Full baseline: `python -m pytest tests -q -n 4 -o addopts=""` → `reports/baseline/pytest_baseline_full.log` (very long)
- Simulations: `python scripts/run_sequential_simulations.py` → `reports/sequential_simulations.json` (synthetic)

## Session state (session 3 started Dec 18; see also the continuation assignment below)
* **PHASE II GO-AHEAD (owner, Dec 23)**: "Start phase 2" after the audit (docs/phase_ii/part_{a,b,c}; consolidation to PHASE_II_*.md and tracking/phase_ii_requirements.csv in progress). Rules unchanged: MASTER_SPEC.md and the 474 denominator untouched; no live trading or order submission; no weakening of benchmark enforcement, temporal integrity, provenance or promotion gates; protected holdouts untouched; Phase II rows are Verified only after independent verification. First wave = work that depends on no open owner decision (in-repo experiment DAG with per-node policy gating, additive data-platform layer that does not migrate MarketStore). Existing remediation (S05.1.03/.05/.07, benchmark policy A1-D2, signed-token A1/T1/R1, S07/S16/S17 verification) continues in parallel and gates the Phase II studies that depend on it.
* **PHASE II OWNER DECISION RECORD (owner, Dec 23, AUTHORITATIVE, supersedes the provisional defaults below where they differ)**: approve Phase II direction subject to gates; original 474 denominator preserved, Phase II reported separately; approval is never approval to mark Verified. OD-01 documented bridge adapters, canonical temporal contract keeps event/valid/publication/receipt/known/available/revision/ingestion timestamps separate. OD-02 parallel immutable raw store first, MarketStore stays operational view (later migration needs fixture tests + independent verification). OD-03 provider investigation/licensing review/adapters with synthetic or authorised fixtures ONLY; no unrestricted collection, paid source or third-party storage; owner approval per provider activation. OD-04 exclude P27.8.05, P28.4.04, P28.5.01, P30.2.05 from counted denominator (stay visible). OD-05 principle approved (separate dataset hash, spec hash, execution fingerprint, artifact hash; mutation tests for stale cache) but the COMPLETE original proposal must be returned before changing ExperimentManager.spec_hash. OD-06 native in-repo DAG only (no Airflow/Prefect/Dagster); determinism claims limited to tested backends. OD-07 extend existing Research workspace; econometrics in Forecast Lab; no workspace per algorithm. OD-08 Programme 4 first, plus at most one reduced study from 2,3,8,10; 1,5,6,7,9 stay Blocked without data. OD-09 dataset-level rights registry, UNKNOWN = DENIED, quarantine unconfirmed redistribution, licence gate before any publication/export. OD-10 pydantic deferred. OD-11 hypothesis approved as pinned test-only dependency. OD-12 reject blanket native-only: PyWavelets and CVXPY approved as optional deps in principle (compat check, lock update, install plan first; use as independent numerical references); linearmodels and ruptures need specific justification first; defer PyMC, NumPyro, knockpy, MAPIE, Numba, skfolio, Chronos; NO pretrained weights or model-hub downloads. OD-13 PyArrow/Parquet approved; NO DuckDB/Polars as required deps. OD-14 no new paid data; synthetic validation; P30.6.06 stays Blocked. OD-15 layer-3 src/rates package approved (reuse Vasicek/CIR; ADR + exact LAYERS change first). OD-16 new task-specific benchmark families approved in principle; return exact policy ids/ladders/metrics/gating/MASTER_SPEC conflict analysis BEFORE editing src/benchmarks/policy.py; enforce in orchestrator as in routes. OD-17 verify primary sources before source-dependent maths; reference status ladder; no fabricated citations; blocked or owner-approved scope substitution if source unobtainable. OD-18 synthetic-only verification allowed only when consistent with the row's criteria; never mark an empirical requirement Verified by replacing its empirical criterion with n/a. OD-19 preregistration required for confirmatory event-level studies; exploratory allowed with trial logging; NO freeze or holdout activity authorised. OD-20 differential games approved, reuse S17.7.08 solvers. OD-21 mean-field games/control/strategic execution under ORIGINAL IDs S17.7.06-08 (not recounted). OD-22 five-layer visualisation verification + mutation controls; read visualisation guidance before UI work. OD-23 integrate Phase II tests/CSV into staleness guards, separate denominators, no automatic promotion on rebaseline. OD-24 layer-2 Protocols implemented by higher-layer packages; no relocation of verified stores; new packages must not join existing cycles; exact LAYERS diff + checks. CP-01..CP-06 approved in principle (CP-05: show removing catalogue->lineage edge loses no lineage guarantee; CP-03/04: one canonical event schema and provenance object). BASELINE INTEGRITY GATE before BROAD Wave 1: regenerate dependency/environment report (done Dec 23: Python 3.13.18), record versions, finish original integrity fixers, independently re-verify affected rows, resolve or isolate failures, rebaseline guards, run baseline on a stable merged tree, report actual results. Waves: 0 baseline/env; 1 data infra+temporal contracts+immutable storage+dataset identity+licensing; 2 orchestration; 3 visualisation+numerical fidelity; 4 Programme 4; 5 microstructure; 6 stat learning/econometrics/time series; 7 maths models/rates/control/games/credit. Do not implement all 287 at once. Protected holdouts: consumed NVDA/MU stays protected; prospective semiconductor study unfrozen+blocked; no freeze, evaluation key or confirmation; literal S14.0.27 wording + exact proposed exploratory-tier amendment returned for SEPARATE approval; no implementation workaround of the literal requirement. Authorised now: Wave 0, prepare detailed Wave 1 assignments, non-destructive internal work, synthetic fixtures, tests, docs, approved dependency planning. NOT authorised: external providers, editing benchmark policies, protected holdout activity, unapproved dependencies. Required return BEFORE broad Wave 1: (1) complete OD-05 proposal, (2) stable baseline results, (3) updated original + Phase II counts, (4) exact P0/P1 ids, (5) dependency graph + critical path, (6) Wave 1 assignments, (7) ADRs + proposed LAYERS changes, (8) dependency compatibility + install plan, (9) proposed benchmark-policy registry changes, (10) data-rights registry design, (11) research reference verification register, (12) remaining blockers/limitations. Do not re-ask settled decisions.
* **PHASE II FIRST WAVE (lead, Dec 23, PROVISIONAL, reversible, awaiting owner confirmation)**: documents PHASE_II_*.md and tracking/phase_ii_requirements.csv (270 counted rows; `python scripts/phase2_tracker.py summary|check`) are merged. Provisional defaults = the recommended option of each open item, all additive and conservative: OD-01 bridge not unify; OD-02 parallel immutable raw store, MarketStore untouched; OD-05 versioned spec_hash (v1 kept); OD-06 in-repo DAG (networkx); OD-10 hand-written validators consolidated, no new dependency; OD-13 pyarrow only; OD-24 layer-2 Protocols implemented in research, no move of verified code. Wave 1 = P25.01.*/P25.02.01 (WS-O) and P24.01.*/P24.02.01/P24.06.01 (WS-D). Phase II rows reach at most `Implemented — unverified` from implementers; Verified only by independent verifier via phase2_tracker apply --allow-verified.
* **OWNER DECISIONS (Dec 22, session 3, authoritative; pasted by the owner)**: (1) Extend meaningful-benchmark requirements to ALL research-facing complex neural architectures (distributional MDN/ProbabilisticNN, Scenarios generators, Chronos/TimesFM, ML factor MLP, network GNN, deep hedging, neural SDE, PINN, graph forecasting, deep RL) via TASK-SPECIFIC policies in one central benchmark policy registry (architecture/task family, eligible baselines, dataset/target compatibility, metrics, statistical + economic acceptance, evidence, failure behaviour, promotion restrictions); distinguish low-level library execution (no certificate), exploratory training (explicit unvalidated mode, never silently validated/production-eligible), formal experiments (task-appropriate baselines required) and promotion/downstream eligibility (enforced); any conflict with a mandatory MASTER_SPEC requirement must be identified and owner-approved before amending; never silently weaken enforcement; no universal thresholds; preserve negative results. (2) rank, riskadj, resid_ret, sector_ret are APPROVED forward-return-derived target families under enforce: inspect existing definitions, target-aware benchmark compatibility, metrics (rank: Spearman IC/rank ICIR/quantile spread/stability; riskadj; resid_ret: factor neutrality; sector_ret: within-sector), PIT factors/sector membership, purge/embargo, explicit units, no direct reading of ranks/residuals as returns without validated mapping, real operator-floor path for all four, fail-closed otherwise. (3) S15.2.28 signed-token route approved CONDITIONALLY (authenticated operator identity, mandatory dry run, explicit confirmation, short-lived single-use signed authorisation bound to operation/params/resources/dry-run result/underlying state version, server-side verify, expiry, replay protection + atomic consumption, revalidation before execution, fail-closed, full audit log, invalidation on state change, no client-visible/hardcoded secrets); adversarial tests listed by owner; if the security architecture cannot satisfy it keep library + dry run and document the route as BLOCKED; never mark Verified solely because a token mechanism exists. (4) NVDA/MU: authorised only to PREPARE a new prospective holdout pre-registration (no access/execution/consumption); the old holdout stays permanently consumed (retrospective/exploratory labels only); broader pre-specified semiconductor universe preferred, NVDA/MU a separately reported subgroup; dates/assets/thresholds not chosen by inspecting candidate holdout performance; freeze with immutable hashes after approval; submit plan for explicit owner approval; empirical verification row stays Blocked. Implementation order: reconcile tracker -> central benchmark policy architecture -> four target families + operator floors -> migrate neural trainers -> signed-token controls + independent verification -> pre-registration doc -> regression -> update tracker/VERIFICATION_REPORT/KNOWN_LIMITATIONS/CLAUDE.md. Final report must list before/after counts, policy coverage by architecture and target, remaining ungated paths, test + independent verification evidence, security results, empirical limitations, the proposed holdout plan, further owner decisions.
* **OWNER DECISION (Dec 18)**: S14.0.27 benchmark gate enforcement is APPROVED as required by MASTER_SPEC: default becomes `enforce`; tests that train deep models migrate through a shared fixture recording a real benchmark ladder (no blanket disable); `flag` only as explicit opt-in. Implementer a251d000766141839 is on it (`tracking/updates/fix_mllab5.json`); verifier a2b23091924691aed re-verifies afterwards.
* **Continuation assignment (owner, Dec 18)**: (1) reconcile state; (2) Section 5 data architecture (S05.1.07 historical universe membership, S05.1.10 currency/unit normalisation, contract adapters, adversarial research-integrity tests) -> implementer ad6f6788e8cdc6e0c (slot `datacontracts`, `tracking/updates/section5.json`), then independent verifier; (3) remaining 11 Section 6 rows -> verifier a8a377f69b8c62fe4 (`tracking/updates/verify_section6.json`), then an implementer for online e-BH (distinguish batch e-BH from online e-FDR/e-LOND); (4) cross-lab integrations: S10.0.18 distribution-driven allocation, S18.0.28 rates/swaps API/UI, Fundamentals->Alpha, regime probabilities into alpha/portfolio, systemic -> portfolio constraints, research-contract adapters, backend validation + end-to-end tests; (5) engineering/verification hardening (strict API schemas, type safety, hypothesis property tests, import cycle incremental, browser races); (6) data-ingestion interfaces for blocked rows (event-level data, supply-chain, analyst estimates) without fabricating data; never reuse the consumed NVDA/MU plan. Final report must list before/after tracker counts (checkpoint at start of session 3: Verified 362, Existing-verified 1, Implemented-unverified 42, Existing-unverified 16, In progress 45, Not started 5, Blocked 3, Failed 0 of 474), commits, test results, limitations, decisions, next action.

## Session state (session 2 summary; superseded where the session 3 notes above differ)
* **Tracker** (`tracker.py summary`): Verified 346 (+1 Existing — verified), Implemented — unverified 60, In progress 42, Blocked 3 (S11.0.26 no event-level data; S07.0.15 no supply-chain data; S15.2.07 no analyst estimates), Failed verification 0, Existing — unverified 16, Not started 6 (of 474). Verified per section: 5 data layer/pipeline 0/29 (implemented, never independently verified); 6 sequential 9/20; 7 network 21/24; 8 covariance 23/24; 9 regimes 17/20; 10 distributional 17/18; 11 Hawkes 23/26; 12 systemic 21/21; 13 Alpha Lab 25/26; 14 ML Lab 25/27; 15 fundamentals 36/44; 16 options 28/28; 17 mathlib 48/70; 18 portfolio 28/29; 19 execution 24/25; 20 observatory 2/3; 21 engineering 0/23 (implemented, verification running); 22 frontend 0/14; 23 verification 0/3 (In progress by design). Baseline of the existing suite: `python scripts/run_baseline.py --report` (failures are load-sensitive browser tests, pre-existing ones recorded in VERIFICATION_REPORT.md, or fixed: one real regression I introduced was fixed by scoping an `#alphalab input[data-key=cost_bps]` assertion; a clean quiet-machine rerun is still pending before any "baseline green" claim).
* **Workflow that works**: implementer agent (worktree) -> merge + `tracker.py apply tracking/updates/<name>.json` -> independent verifier agent (tests in `tests/test_verify_<area>_*.py`, `tracking/updates/verify_<area>.json`, applied only by the lead with `--allow-verified`) -> fixer (the implementer) -> re-verifier. Typically 2-4 rounds. Agents stall on usage limits (5-hour and weekly): resume with SendMessage and restart the baseline runner (`python scripts/run_baseline.py --chunk-size 12 --workers 2`). **After every merge that adds or renames tests run** `python scripts/observatory_report.py --write-docs` and `python scripts/verification_coverage.py --update-baseline` (staleness guards; the Observatory fixer was asked to relax them), then `tracker.py check`, `render`, commit, push.
* **Running agents (ids for SendMessage)**: S21/S22 verifier a3e33d548b6f02549 (engineering + frontend conformance; output `tracking/updates/verify_engineering.json`); Observatory implementer a82be16c68fc3dba2 (polish: bundled_references double count, SY7/FL10/RH1 under-labels, Risk venue label, relax test-count staleness guards; output `tracking/updates/fix_observatory2.json`). Finished: Observatory verifier a0e5a38fb75176795; fundamentals implementer a0eca573a4b05d32f / verifier ac842938042ca11dd; ML/alpha implementer a251d000766141839 / verifiers a2b23091924691aed (S14), a9b7a7926a33c1e0e (S13); portfolio aa220651608ce1dfc / a68677d0803a322b4; options a8b4e51786abc3730 / a3796d83e5b9d8420; systemic a272d47b11bacca37 / a667a7aab363e3b14; distributional ae67df24f79d644d3 / a1181286f76544bb6; earlier: regimes afa8a9062de73e633 / acbbe11e55833f7b7; Hawkes a96503ea97e948f9d / a844d3bc23c8df589; mathlib a70fbf867f3fc7c56 / a052766877a1f8b6f; network ad8158110b36e49d5 / adf8d68d24afdad1b; covariance a0b5e99f740c10dbf.
* **Next executable action**: (1) when the S21/S22 verifier reports: merge its branch, `tracker.py apply tracking/updates/verify_engineering.json --allow-verified`, send defects to the engineering implementer afd4dd2e0f4b37c95, re-verify. (2) Merge the Observatory polish. (3) Remaining unverified work: section 5 (data layer, pipeline, research contracts: implemented, never independently verified), section 6 rows (11 awaiting re-verification), 17 mathlib not-started rows, S10.0.18 (distribution-driven allocation `run()` not wired), S18.0.28 asset classes (rates/swaps need API/UI), S13.0.24 / S14.0.26 / S15.2.21 / S15.2.28 / S15.1.16 (need time, data or a route), regimes/Hawkes/network residual rows. (4) Re-run the full baseline on a quiet machine and append the totals to VERIFICATION_REPORT.md. (5) Owner decision pending: S14.0.27 benchmark gate default `flag` (warning) vs `enforce` (spec says REQUIRED): code part verified clean under enforce; ~30 tests train deep models and would need migration.
* **Unresolved**: NVDA/MU final holdout evaluation blocked pending owner decision (do not reuse the consumed plan; protected ML segments untouched throughout); no real option-chain, institution, event-level, supply-chain, analyst-estimate or filing-day data on the platform: all those rows are mechanism-only on simulated/typed data and no empirical alpha is claimed; no research result is prospective (prospective ledgers need elapsed time); the delay-d ACI bound is the fixer's own extension of Gibbs-Candès; RL hedging toy MDP far from DP at default sample sizes; the HMAC provenance token and the benchmark gate are integrity/policy controls, not security boundaries; no paper has been read in full (registry: 0 read in full, 0 replicated); density-fed portfolio result is one development path with a pooled adjusted p of 0.0249 that understates the search.
* **Outstanding**: see "Next executable action" (3); online e-BH; adapters/API/UI for `research/contracts.py`; verification of the remaining "Existing — unverified" rows; mathlib not-started (mean-field games/control, strategic execution; multivariate EVT beyond bivariate); S5.1.07 historical universe membership and S5.1.10 currency normalisation; 72 upward imports and a 10-package import cycle (recorded, ratcheted, not refactored); mypy/pyright not installed.
