# Wave 4b retrospective results (protocol: `ts_retrospective_protocol.md`, fixed before the run)

Evidence class: retrospective, descriptive, development sample. Not prospective, not a holdout, no alpha claim. Command: `python scripts/run_ts_retrospective.py` (output `reports/ts_retrospective.json`, deterministic, seed 0). The 120 origins cover 2021-11-19 to 2026-08-20 (120 x 10 trading days); earlier history is learning data.

## Outcome
* 8 runs (SPY, TLT, GLD, EEM x CRPS, QLIKE), 7 non-benchmark models each, benchmark random_walk, 5-day cumulative log return.
* One Holm-significant (within-run, 5%) result: SPY CRPS, GARCH vs random walk: skill 4.0%, HLN-DM p (one-sided) 0.0046, Holm-within-run 0.032. With the pre-declared search size of 32 candidate-vs-benchmark comparisons (4 assets x 2 metrics x 4 candidates) the raw p of 0.0046 gives a Bonferroni-adjusted 0.146: NOT significant across the pre-declared search. It is one retrospective observation and is not claimed as evidence of a usable edge.
* No other candidate beat the random walk under Holm in any run. Negative results retained in the JSON.
* HAR (registry implementation, 5-day horizon, default settings) is clearly worse than the random walk on CRPS in SPY/TLT/GLD/EEM (e.g. 0.0171 vs 0.0153 on EEM) and on QLIKE in TLT/GLD/EEM (EEM -5.33 vs -6.16); Giacomini-White rejects equal conditional predictive ability (p ~ 0) in the unfavourable direction. This is reported as found; no tuning was done after seeing it (the protocol fixed zero tuning). Possible cause (a hypothesis, not tested here): the registry HAR extrapolates realised-volatility regressions with a 22-day component and over-reacts to volatility spikes (the 2025 episode), producing an occasionally very high variance forecast that QLIKE punishes heavily. A diagnostic of that is a separate, logged follow-up.
* Model confidence set (alpha 0.05, 199 block-bootstrap draws): models excluded per run, the rest are statistically indistinguishable from the best:
  SPY crps: excluded from MCS(95%): ['ar_bic', 'har']
  SPY qlike: excluded from MCS(95%): ['ar_bic', 'drift', 'har', 'historical', 'ridge_ar']
  TLT crps: excluded from MCS(95%): ['har']
  TLT qlike: excluded from MCS(95%): []
  GLD crps: excluded from MCS(95%): ['har']
  GLD qlike: excluded from MCS(95%): []
  EEM crps: excluded from MCS(95%): ['ar_bic', 'har', 'riskmetrics']
  EEM qlike: excluded from MCS(95%): ['har']

## Limits
120 non-overlapping origins; DM assumes weak stationarity of the loss differential across 2021-2026 regimes; adjusted prices (levels carry later dividend adjustments); four assets chosen in advance; only 5-day horizon; conclusions describe this sample only.
