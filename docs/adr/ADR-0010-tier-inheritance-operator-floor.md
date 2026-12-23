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
