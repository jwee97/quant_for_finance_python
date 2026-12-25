# Wave 4b retrospective study protocol (written BEFORE any result was computed)

Status: drafted 2026-12-25 and committed before `scripts/run_ts_retrospective.py` was first executed. Evidence class: **retrospective, descriptive, development-sample**. Not prospective, not a holdout, not an alpha claim. The NVDA/MU consumed holdout and any single-stock data are NOT used.

## Question
On the bundled liquid ETFs, do the registry forecasters (HAR, GARCH, RiskMetrics, historical simulation) beat the fair-protocol baselines (random walk, drift, AR-BIC) in out-of-sample probabilistic accuracy of the 5-day cumulative log return (CRPS) and variance accuracy (QLIKE)?

## Fixed design (not to be changed after seeing results)
- Assets: SPY, TLT, GLD, EEM (four fixed in advance; all other bundled ETFs are untouched). Series: `adj_close` from `data/raw/<TICKER>.csv`, 2006-01-03 to the last bundled date, trading-day index as provided.
- Horizon 5 days. Rolling origins: 120 origins, step 10 days, ending at the last admissible date; refit every 63 days; 400 paths; seed 0.
- Candidates: `har`, `garch`, `riskmetrics`, `historical`. Baselines: `default_baselines()` (random_walk, drift, ar_bic). Tuning budget equal (zero tuning).
- Primary metrics pre-declared: CRPS (distribution) and QLIKE (variance), each its own run. Inference: `research.ts_forecast.comparison_report` (DM with HLN, one-sided, effective horizon ceil(5/10)=1; Holm over the candidates; MCS; Giacomini-White), reference benchmark = random_walk, alpha 0.05, 199 bootstrap draws, `search_size` = 4 assets x 2 metrics x 4 candidates = 32 hypotheses is reported alongside.
- Multiplicity: results are interpreted with Holm across the 32 candidate-vs-benchmark comparisons AND reported unadjusted per run; no other models, horizons, assets or periods will be tried. Any later variation is a new, logged trial.
- Negative results are reported as written. No outperformance threshold is set; there is no policy verdict (no task-family policy registered: `docs/phase_ii/ts_forecast_policy_proposal.md`).

## Known limitations declared in advance
Origins at step 10 with horizon 5 do not overlap; 120 origins give limited power (about 20-30% at plausible effect sizes); adjusted prices embed later dividend adjustments (small look-ahead in levels, none in returns' signs); the sample includes 2008 and 2020, so a regime-heterogeneous loss differential is expected and the DM test assumes weak stationarity of the loss differential.
