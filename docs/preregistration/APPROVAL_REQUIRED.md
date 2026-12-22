# Owner approval required before `semis_prospective_holdout_v1` can be frozen

Status: **awaiting owner approval. Not frozen. No holdout accessed, run or consumed.** The empirical-verification requirement for prospective evaluation (S13.0.24, S14.0.26) stays **Blocked** until every item below is settled and the elapsed time has passed.

## What the owner is asked to approve (the exact object)

The plan text `docs/preregistration/semis_prospective_holdout_v1.md` and the machine-readable plan `semis_prospective_holdout_v1.plan.json`. Approval is bound to the SHA-256 of the text file (`python scripts/preregistration_verify.py` shows the structural checks; `sha256sum docs/preregistration/semis_prospective_holdout_v1.md` gives the digest the approval record must name). Any later edit to the text invalidates the approval.

## Decisions needed

1. **Data source (blocking).** The platform bundles 15 ETFs; semiconductor single names come from Yahoo Finance without point-in-time membership, delisted names or a verified classification history. Approve or supply a vendor for: point-in-time industry classification and listing/delisting history (>= 10 years), unadjusted prices/volumes/corporate actions/delisting returns, and a forward daily feed. Until then the plan cannot be frozen.
2. **Universe thresholds:** median 60-session dollar volume >= US$10 million, price >= US$5, >= 252 sessions listed, quarterly reconstitution, minimum 30 names to freeze (20 with re-approval). Confirm the GICS sub-industry code list against the vendor file (not verified here).
3. **Effect sizes used for power:** H1 mean IC 0.05, H2 difference 0.03 (conventions, not derived from data). Smaller effects are not powered (section 15 of the plan). Confirm, or choose others (the power file tabulates 0.03 and 0.05; a different value needs `scripts/preregistration_power.py` re-run and a new length).
4. **Holdout length 156 decisions (about 3.1 years)** and the rule "no efficacy or futility stop, no extension". Confirm that a 3-year wait is acceptable; a shorter length lowers power (0.72 for P1 at 104 decisions in the central scenario).
5. **Costs:** 0.5 bps commission per side, 2 bps half-spread, square-root impact with 5% participation cap, 50 bps a year borrow, 2x stress. Confirm against the intended broker.
6. **Economic gate:** sign conditions only (net long-short mean > 0, also at 2x costs, HAC p <= 0.10 descriptive). Decide whether to add a minimum net Sharpe now (it must be set before the freeze, never after).
7. **Delisting-return policy:** owner to choose (realised post-delisting return where available, else a stated conservative return).
8. **Benchmark ladder mapping.** The task-specific benchmark policy registry (owner decision 1) is not on this branch tip. Confirm B0 to B5 (no-skill, equal weight, 12-1 momentum, short-term reversal, low volatility, ridge on momentum only) or ask for the registry mapping once it exists.
9. **Primary model:** ridge only (no neural component) for v1. Confirm.
10. **Freeze and approval procedure.** After approval the operator runs `scripts/preregistration_freeze.py` with the approver's name, the approval time, the text digest, the explicit freeze time and the fitted model artifact digest, commits the record, and reports the commit hash to the owner outside the working tree (a hash does not prove when it was made). Confirm who records the time, and where the commit hash is kept.
11. **Holdout access custody:** name the operator(s) allowed to run the forward feed and the final analysis, and the person who holds the single-use evaluation key.
12. **Old holdout:** confirm that `nvda_mu_allocation_study_v1` stays permanently consumed and that the conservative window 2008-01-02 to 2026-12-22 for NVDA and MU is acceptable (the study registry was not retained, so the exact end cannot be recovered).

## What is not requested

No access to any holdout, no run of the model on any candidate window, no relaxation of any acceptance criterion, and no empirical claim.
