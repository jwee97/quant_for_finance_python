# Wave 4b/4c retrospective results (protocol: `ts_retrospective_protocol.md`, design fixed there before the run; see `ts_retrospective_protocol_erratum_1.md`)

Evidence class: retrospective, descriptive, development sample. Not prospective, not a holdout, no alpha claim. Command: `python scripts/run_ts_retrospective.py` (output `reports/ts_retrospective.json`, deterministic, seed 0). The 120 origins cover 2021-11-19 to 2026-08-20 (120 x 10 trading days); earlier history is learning data. These are the numbers of the Wave 4c re-run (corrected code); the first run's note is superseded and its differences are listed under "Erratum on the first results note".

## Outcome
* 8 runs (SPY, TLT, GLD, EEM x CRPS, QLIKE), 7 non-benchmark models each (4 candidates + drift, AR-BIC, ridge-AR baselines), benchmark random walk, 5-day cumulative log return. The declared and enforced search size is **56** (4 assets x 2 metrics x 7 hypotheses).
* One within-run Holm-significant result (5%): SPY CRPS, GARCH versus random walk: skill +4.0%, HLN-DM p (one-sided) 0.0046, Holm within the 7 tests of the run 0.032. Over the declared 56-hypothesis search the Bonferroni-adjusted p is **0.255**: not significant. It is one retrospective observation and is not claimed as evidence of a usable edge.
* No other model beat the random walk under Holm in any run, and none passes the search-adjusted test. All results are retained in the JSON.
* HAR (registry implementation at 5 days, default settings) has a higher loss than the random walk on all four ETFs for CRPS (e.g. EEM 0.0171 vs 0.0153) and on QLIKE for TLT, GLD and EEM (EEM -5.33 vs -6.16); on SPY QLIKE its mean loss is slightly lower than the benchmark's (skill +0.9%, not significant, DM p 0.33). Giacomini-White rejects equal conditional predictive ability at 5% for HAR in CRPS on all four assets (p 0.0007, 0.0029, <0.0001, <0.0001) and in QLIKE only for TLT (p 0.046) and EEM (p < 0.0001); for SPY (0.107) and GLD (0.120) QLIKE it does not. No tuning was done after seeing this (zero tuning was pre-registered). A cause is a hypothesis, untested here: the registry HAR extrapolates a log-variance regression and can produce an occasional very high variance forecast after a spike, which QLIKE and CRPS punish.
* Model confidence set (alpha 0.05, 199 block-bootstrap draws), models excluded per run (the rest are statistically indistinguishable from the best):
  - SPY crps: excluded from MCS(95%): ['ar_bic', 'har']
  - SPY qlike: excluded from MCS(95%): ['ar_bic', 'drift', 'har', 'historical', 'ridge_ar']
  - TLT crps: excluded from MCS(95%): ['har']
  - TLT qlike: excluded from MCS(95%): none
  - GLD crps: excluded from MCS(95%): ['har']
  - GLD qlike: excluded from MCS(95%): none
  - EEM crps: excluded from MCS(95%): ['ar_bic', 'har', 'riskmetrics']
  - EEM qlike: excluded from MCS(95%): ['har']

## Erratum on the first results note (Wave 4b, superseded)
The first note (a) declared a search of 32 and stated a Bonferroni-adjusted p of 0.146 for the SPY CRPS GARCH result; the correct search is 56 and the adjusted p is 0.255. (b) Its QLIKE rows were produced by a report whose skill had the wrong sign for negative-valued losses (a lower QLIKE showed negative skill and the beat flag could never be true); the mean losses and all p-values were unaffected, skill and flags are corrected here. (c) It said GW p was about 0 for HAR in the QLIKE runs: that holds only for EEM (see above). Mean losses, DM p-values and MCS memberships are unchanged by the re-run.

## Limits
120 non-overlapping origins (horizon 5, spacing 10); DM assumes weak stationarity of the loss differential across 2021-2026 regimes; adjusted prices (levels carry later dividend adjustments); four assets chosen in advance; only the 5-day horizon; conclusions describe this sample only.
