# ADR-0010: Weakest-tier inheritance for claim-bearing inputs, runtime labels, and separate operator-floor verdict fields

Status: IMPLEMENTED, unverified (`src/experiment/inheritance.py`, `verdict.py`, `cache.py`; tests `tests/test_phase2_tier_inheritance.py`, `tests/test_phase2_identity_v2.py`). Decided by the consolidated owner directive (Part B items 8-9); supersedes the "interpretation to confirm" paragraph of `src/experiment/tiers.py`, which applied the same rule at plan time without roles.

## Decision

1. Components have one of five roles: `raw_data_source`, `neutral_library_utility`, `mathematical_operator`, `claim_bearing_artifact` (trained model, prediction, signal, statistical evidence, portfolio recommendation, promotion decision), `reference_baseline` (own role; claim-bearing, capped exploratory while its benchmark-policy entry is pending: ADR-0009). A registered component without a role fails a test.
2. A neutral utility or raw data does NOT downgrade downstream results. An exploratory model, prediction or signal propagates exploratory restrictions to EVERY claim-bearing descendant, including through neutral nodes (no laundering). Mixed inputs: the weakest claim-bearing tier wins. A formal request over an exploratory lineage is refused (no manual override). Data provenance and eligibility (`data_flags`: synthetic, estimated_availability, legacy_latency ...) are tracked separately from the tier.
3. Runtime labels are produced only by `derive_output`: a node cannot state its own output tier (a neutral node asking for one is refused). A label is bound to its payload hash and node by a seal (tamper evidence, not a security boundary); a serialised artifact without its label, with a stripped taint or with a stale seal is refused on read; an unlabelled input is refused (fail closed).
4. Verdicts keep five SEPARATE fields: `intrinsic_eligibility`, `requested_tier`, `effective_runtime_policy`, `environment_restrictions` (raw and effective `QUANT_BENCHMARK_GATE`, operator floor, tiers available) and `final_verdict`. Environment matrix: unset = default enforce (formal and exploratory available); `enforce` set = operator floor (exploratory refused); `flag` = the operator lowered the gate (formal cannot be certified and is refused, explicit exploratory allowed); any other value refuses every claim-bearing run. The environment never makes an intrinsically exploratory artifact formal.
5. Cache: the key is the execution identity, which includes the effective policy and the policy version, so a permissive earlier execution is a miss under a stricter environment; a hit is also re-judged against the CURRENT environment (defence in depth) and verified against its artifact hash.

## Not done / limits

* `validate_spec` and the HTTP route are unchanged (they still return `tiers.plan` output); the role-based planner `plan_roles` and `judge` are libraries for the executor (P25.04 and P25.06.01-02, not built). There is no executor, so nothing here runs a node.
* No report generator; the taint is in the manifest verdicts only.
* The seal detects accidental or naive edits only.

## Fix round (after independent verification; status unchanged: Implemented, unverified)

* The environment applies to pass-through nodes (neutral utilities and mathematical operators) that sit on claim-bearing lineage: the operator floor (`QUANT_BENCHMARK_GATE=enforce`) refuses a node whose output would be exploratory, a lowered gate (`flag`) refuses a node that would pass a formal lineage through as certified, and an invalid setting refuses every node on claim-bearing lineage. A pass-through node over no claim-bearing input is unaffected. An exploratory artifact produced under the default environment stays tagged exploratory with its taint origins and cannot feed a formal descendant (`derive_output` refuses).
* `TaggedArtifact` must be the exact type: a subclass (for example one that overrides `verify`) is refused everywhere.
* `check_roles` refuses a component of kind `forecaster` declared neutral, operator or raw (a trainer makes model-derived claims), and a `baseline` kind without the `reference_baseline` role.
* `verdict.judge_benchmarked` reads the benchmark registry (read-only): a node whose architecture is covered by a policy but whose component declares none is refused; a formal request for a gated component needs a stored record bound to the benchmark identity (`policy.find_record`); a `failed` record (a preserved negative result) refuses formal and leaves exploratory; `not_implemented` runners refuse formal; the operator floor refuses exploratory. One gated component now exists for each of the 11 registry entries.
* Run manifest: node verdicts must have been judged under the environment the manifest records, name the spec node's component, and the run tier cannot exceed the weakest claim-bearing node (`formal` needs every claim-bearing node `run_formal`). Taint origins are recorded in the manifest and rendered in a JSON and markdown report; `actual_tiers` reports the tiers the nodes ran at next to the plan-time tiers.
* Seals: the label seal stays unkeyed (tamper evidence only). `sealing.seal` adds an HMAC-SHA-256 option with a key from `QUANT_SEAL_KEY` or the caller (at least 16 bytes, never stored, never in an error text; a keyed seal is never verified without its key and never downgraded). `run_manifest.seal_manifest` uses it.

## Status update (round 4)

`judge()` fails closed for policy-gated nodes; `judge_benchmarked` is the only formal path and seals `run_formal` verdicts with the durable integrity key; `experiment.nodes.judge_spec` walks a spec through it. The vintage of a run is derived from the store read (`temporal_bridge.read_revisions`) and is part of the new `exec-v3` identity. See `docs/temporal_contract.md` section 9.

**Status update (temporal round 6).** A policy-gated claim-bearing node with no requested tier now takes the explicit exploratory status (refused under the operator floor); an unclaimed claim-bearing ancestor marks every descendant with the `untiered_lineage` data flag, which bars formal descendants through any number of neutral nodes. See docs/temporal_contract.md section 10.
