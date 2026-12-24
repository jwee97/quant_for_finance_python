# ADR-0009: Identity separation (OD-05) and a PROPOSAL for baseline-forecaster benchmark policies

Status: identity separation IMPLEMENTED, unverified (`src/experiment/identity_v2.py`, `run_manifest.py`, `cache.py`; tests `tests/test_phase2_identity_v2.py`). The baseline-policy part is a PROPOSAL for the separate, serialised policy-registry task; `src/benchmarks/policy.py` is NOT edited by this record.

## 1. Identity separation

The consolidated owner directive restates OD-05: separate semantic experiment identity, dataset content identity, execution identity, presentation metadata and run-manifest identity. Reconciliation with `PHASE_II_WAVE1_READINESS.md` section 2:

| Identity | Scheme | Notes |
|---|---|---|
| semantic spec | `dag-v2:` | behaviour-affecting fields + component DEFINITION hash + benchmark-policy identity (id, registry VERSION, hash of the whole policy record). `dag-v1:` is kept and read; never rewritten. |
| dataset content | `dataset-v2:` | `dataplatform.identity.dataset_hash`, reused. |
| execution | `exec-v2:` | semantic hash, dataset hashes, code revision, dependency versions, seed, research tier, policy VERSION, EFFECTIVE policy (environment restrictions), node id, input artifact hashes. |
| artifact | `artifact-v1:` | `dataplatform.identity.artifact_hash`, reused. |
| run manifest | `manifest-v1:` | hash of the entire manifest, presentation metadata included. |

`name` and `notes` are excluded from the semantic hash of a DAG spec because nothing reads them (`validate.py` already excluded them from `dag-v1`); they are kept in the manifest's `presentation`. For the FLAT `framework.PipelineSpec`, `name` is NOT excluded: `ExperimentManager` uses it as the trial group when `evaluation.group` is absent, so it is not strictly descriptive there (`notes` and `evaluation.n_trials` are excluded as in v1). `framework.experiments.spec_hash` is unchanged; `flat_spec_hash_v2` is a new function with the scheme `flatspec-v2:`; across schemes equality is refused (`require_same_scheme`). Field coverage is checked by reflection (`uncovered_fields`): a spec key or `Component` field that is neither hashed nor in the explicit descriptive allowlist fails a test.

Interpretation recorded: the directive lists "relevant code identity" under the semantic spec; this implementation puts the component DEFINITION there and the code REVISION and dependency versions in the execution identity (as in the readiness document, where the revision is a fingerprint part). Not done: the `ExperimentManager` database columns and dual write (stage 0 of the readiness document) and the reuse switch (stage 1); both need the owner's separate approval and an independent verifier.

## 2. PROPOSAL: policy entries for reference baselines (for the policy-registry task)

The six reference baselines are registered in the DAG catalogue as components `baseline.naive`, `baseline.historical_mean`, `baseline.persistence`, `baseline.random_walk`, `baseline.seasonal_naive`, `baseline.ridge` with the role `reference_baseline`: they PRODUCE SCORES, they are comparison rungs, they are not candidates for promotion. Until entries exist, `experiment.inheritance.baseline_ceiling` caps their output at the exploratory tier (fail closed); the cap lifts automatically when the ids below exist in `benchmarks.policy.POLICIES`.

| Proposed policy id | Task family | Required rung inside the ladder | Primary metric (lower is better unless noted) | Other metrics | Acceptance (no universal threshold) | Gating / promotion |
|---|---|---|---|---|---|---|
| `baseline.naive` | last-value forecast of the target | itself (it is the reference: `no_skill` rung) | squared error of the forecast | MAE, hit rate, rank IC where defined | the baseline is evaluated, never "passed": it must be computed on exactly the evaluation set and partition of the candidate | never promotable; promotion_eligible false; failure = refuse the ladder if it cannot be computed |
| `baseline.historical_mean` | expanding or windowed mean | same | squared error | MAE, bias | as above; window and start stated | same |
| `baseline.persistence` | previous-period target | same | squared error | MAE | as above | same |
| `baseline.random_walk` | zero-change forecast | same | squared error | MAE | as above | same |
| `baseline.seasonal_naive` | value one season ago (season stated) | same | squared error | MAE, seasonal-period diagnostic | the season is part of the identity; a season not supported by the data is a refusal | same |
| `baseline.ridge` | ridge on trailing returns (alpha, lookback stated) | the candidate's `ridge` rung (`ml.forward_return.neural` already lists `naive`, `ridge` as required baselines) | squared error | rank IC / ICIR | alpha chosen inside the training window only; tuning budget recorded | same |

Open points for the policy task: whether these are separate `Policy` records or `baselines_required` members of existing records (the registry already names `naive` and `ridge` as required baselines of the neural policies, so a separate record mainly adds the DAG-level declaration); whether `policy_for(kind)` should resolve the baseline names; the exact `runner` binding (`mllab.ablate.benchmark_ladder`); and a MASTER_SPEC conflict analysis (none is expected: the baselines add rungs, they weaken nothing).

## Fix round: identity (after independent verification; status unchanged)

* Mapping keys in hashed structures are typed, not `str()`-cast: `{1: x}`, `{"1": x}` and `{1: x, "1": x}` are three identities (`~int:1` style prefixes; a text key starting with `~` is escaped).
* New scheme `dataset-v3:` (`dataplatform.identity_v3`): one identity across pandas, Arrow, Polars and DuckDB through a canonical logical-type mapping (nullable integers stay integers). `dataset-v2:` is unchanged and never reinterpreted; both are accepted in an execution identity. Information destroyed before hashing (a nullable integer column already converted to `float64` by the default Polars `to_pandas`) cannot be recovered: pass the native object.
* The artifact cache is keyed by `exec-v2:` only (any other scheme is a miss on `get` and an error on `put`), is bounded (`max_entries`, default 1024) with deterministic least-recently-used eviction by a logical counter, never evicts a pinned (manifest-referenced) entry, cleans up its temporary file on a failed write, and refuses results stored under another consumed-holdout ledger state or overlapping a consumed holdout (read-only ledger mapping; no ledger or holdout data is opened or written).
* Manifest: per-node typed `artifact_hashes` (`{"inputs": {upstream: hash}, "output": hash}`, edge-consistent) and a data-vintage label (`revised-data` for latest-vintage data, which cannot support a formal run).
