# Wave 4 (time-series foundation) continuation state

Branch: worktree-agent-ad8768f452b149def (base 2dc9fa5). Implementer round 1 complete for the scoped rows; nothing is Verified (that is the independent verifier's).

## Done (all rows Implemented — unverified, except P29.1.02 In progress)
P29.1.01 protocol + adapters (`src/forecast/protocol.py`), P29.10.02 harness (`src/forecast/causality.py`), P29.1.02 `evaluate.evaluate_fair` + `forecast/ts_baselines.py`, P29.1.03 `research/ts_forecast.py`,
P29.2.02-06, P29.3.02, P29.4.01 verification suites (`tests/test_ts_econometrics_*.py`, `tests/test_ts_forecasters_dgp.py`), API `src/webapp/tsresearch_api.py`, UI `src/webapp/static/ts_research.js` (hook: one line in forecast.js),
dossier `docs/phase_ii/ts_econometrics_dossier.md`, simulations `scripts/run_ts_simulations.py` -> `reports/ts_wave4_simulations.json`, tracker update `tracking/updates/fix_phase2_wave4.json` (not applied on this branch).

## Production code changed (behaviour-preserving except input guards)
`econometrics/arima.py` (reject < max(10, 3(p+q+1)) observations), `econometrics/garch.py` (reject < 100 returns / constant series), `econometrics/var.py` (+`irf_bootstrap`), `econometrics/factor.py` (+`scale="ar_residual"`, default unchanged),
`forecast/evaluate.py` (+`evaluate_fair`, `ProtocolError`, `default_baselines`).

## Open / next executable actions
1. OWNER decision on `docs/phase_ii/ts_forecast_policy_proposal.md` (policy `ts.forecast.protocol`); then register in benchmarks/policy.py and mark P29.1.02 Implemented — unverified -> verifier.
2. Independent verifier for all eleven rows (re-derive oracles; do not reuse these tests as the only evidence).
3. Not built: foundation/deep (torch) adapters, quantile and mean+variance output kinds, HAR volatility baseline + QLIKE metric in `evaluate_fair`, transfer-entropy/Granger "universal causality" tests (not in the CSV row), RESEARCH_REGISTRY rows, a retrospective ETF run (all evidence is synthetic).
4. Findings to hand to the owner: IRF bootstrap under-covers (0.855 vs 0.90); Johansen null size 0.10; Bai-Ng IC3 only 0.615 (IC1/IC2 100 percent); BVAR legacy prior scale differs from BGR; KPSS power 0.77.
5. After merge: `python scripts/phase2_tracker.py apply tracking/updates/fix_phase2_wave4.json`, `render`, `python scripts/observatory_report.py --write-docs`, `python scripts/verification_coverage.py --update-baseline` (re-run if tests are added).

## Wave 4b (Dec 25): done
Architecture blocker fixed (compare_report moved to `src/research/ts_forecast.py`; `evaluate_fair` takes an injected `evidence` provider, default is an identical local implementation; upward imports 71). Added QLIKE/pinball/squared_error metrics, quantile and mean-variance output kinds, verified bibliography rows (RESEARCH_REGISTRY TS1-TS4, Corsi and Gneiting-Raftery re-checked), retrospective protocol written before the run (`ts_retrospective_protocol.md`, results in `ts_retrospective_results.md`), final policy proposal with conflict analysis, IRF-coverage and Johansen-size findings documented (not fixed). Update file: `tracking/updates/fix_phase2_wave4b.json` (applied on this branch). Not done: bias-corrected IRF bands, Johansen small-sample correction, registering the policy (owner decision), independent verification of any row.

## Wave 4c (Dec 25): verifier findings fixed
D1 (index/tz), D2, D3 (explicit causality opt-in + class scan), D4 (common refit schedule), D5, D6 (full evidence identity), D7 (search size = hypotheses tested), D8 (sign-correct skill); deep-net wrapper `src/research/ts_deep.py`; econometrics: monotone-index validator, interior-gap/constant refusals, pinv smoother, Johansen drift cases + simulated table, bias-corrected IRF bands (coverage 0.88/0.87, still below 0.90), BVAR theta, Bai-Ng selector (IC3 pin remains xfail: cannot meet 95%), diagnostics guards. Retired tests (RETIRED comment + skip, replacement in new files): see tests/test_ts_wave4c_*.py, tests/test_ts_causality_optin.py. Update JSON: `tracking/updates/fix_phase2_wave4c.json` (applied on this branch). Retrospective re-run with erratum file `ts_retrospective_protocol_erratum_1.md` (protocol file untouched). Not done: strict purge/embargo, policy registration, IRF coverage at nominal, driftless Johansen table beyond 8 variables, independent re-verification.
