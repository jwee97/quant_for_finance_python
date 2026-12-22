# Pre-registration: prospective holdout for a frozen ridge ranking model on a point-in-time US semiconductor universe (v1, DRAFT)

Plan id `semis_prospective_holdout_v1`. Status: **DRAFT, submitted for explicit owner approval. Not frozen.** The machine-readable plan is `semis_prospective_holdout_v1.plan.json` (every field below is also there); the freeze tool `scripts/preregistration_freeze.py` has **not** been run; no holdout window exists, has been opened, or has been computed on. Evidence kind of everything this plan will produce: **prospective** (forward in time from the freeze). Everything the platform currently holds about semiconductor names is historical and, for NVDA and MU, consumed (section 17).

## 0. How this plan was prepared (disclosure)

* Allowed inspection: repository code, the tracker, the names of the bundled data files, and the data-fetch layer's documentation. **No price, return, IC or performance of any semiconductor name, of NVDA or MU, or of any candidate holdout window was read.** The design (universe rule, thresholds, length) comes from first principles, tradability arithmetic and a synthetic power simulation (`scripts/preregistration_power.py`), which reads no market data.
* No holdout start date, asset list or acceptance threshold is chosen here by looking at data. The start is a rule of the freeze time (section 4); the asset list is a rule evaluated at the freeze; thresholds are conventions that the owner may change before approval.
* Literature: only entries already in `RESEARCH_REGISTRY.md` are cited, with the registry's own verification status; the stationary bootstrap (Politis and Romano) is named but is **not** in the registry and **not verified** here.

## 1. Research hypothesis

A frozen ridge regression on price, momentum and volatility features ranks the next 5-session simple returns of a point-in-time semiconductor equity universe better than chance (**H1**) and better than the best pre-specified simple baseline (**H2**). The claim is predictive association, not causation.

* H1: mean per-decision cross-sectional Spearman IC of the model is > 0 (H0: <= 0).
* H2: mean IC of the model minus mean IC of the validation-selected best baseline is > 0 (H0: <= 0).
* Claim rule: both reject at one-sided alpha 0.05 at the single final analysis (intersection-union; size <= 0.05 without alpha splitting).
* Smallest effects of interest (used only for power): H1 mean IC 0.05; H2 difference 0.03. These are conventional magnitudes, not derived from any sample.

## 2. Endpoints

**Primary.** P1: mean per-decision IC (model score vs realised 5-session simple forward return), decisions every 5th session. P2: paired IC difference model minus best baseline.
**Secondary** (e-BH controlled, section 14): S1 net-of-cost equal-weight top-tercile minus bottom-tercile weekly long-short return (the economic gate); S2 net long-only top-tercile excess over the equal-weight universe; S3 model IC minus each baseline's IC; S4 NVDA/MU subgroup contribution (descriptive, section 3); S5 stability by half and by volatility tercile (descriptive).
**Descriptive only:** turnover, hit rate, decile spread, score calibration. Any other analysis is exploratory and labelled so.

## 3. Point-in-time asset universe

* Rule: common stocks listed on NYSE or Nasdaq in the semiconductor or semiconductor materials-and-equipment industries, from a **point-in-time** classification history (GICS sub-industries; the exact code list and the vendor file must be fixed at ingestion: not verified here).
* Liquidity: median 60-session dollar volume >= US$10 million, price >= US$5, >= 252 sessions listed (tradability for a small book; not return-based). Reconstituted quarterly (first session of Jan/Apr/Jul/Oct) from information known at the previous close; delistings follow the declared delisting-return policy.
* Size: freeze needs >= 30 eligible names; 20 to 29 only with the owner's re-approval of the power row; fewer than 20 cannot be frozen. A broader pre-specified universe is preferred over any hand-picked list.
* **The bundled data cannot support this universe.** The platform bundles 15 ETFs only (AGG, DBC, EEM, EFA, GLD, HYG, IEF, IWM, LQD, QQQ, SHY, SLV, SPY, TLT, VNQ). Single names such as NVDA and MU come from Yahoo Finance on demand: survivorship-biased, no point-in-time membership, no delisted names, vendor-adjusted prices. **Data-ingestion requirement (blocking the freeze):** (1) a point-in-time industry classification and listing/delisting history of US-listed semiconductor names for >= 10 years (stored bitemporally with `src/research/universe_pit.py`, coverage `complete`, read with `strict=True`); (2) unadjusted prices, volumes, corporate-action history and delisting returns; (3) a forward daily feed with the same fields for the holdout.
* **NVDA and MU** are a separately reported subgroup, not the confirmatory universe. They enter the universe only if they pass the rule at the freeze; their decision weight is zero; the subgroup report (S4) lists their long-short contribution and signed rank agreement (a cross-section of two names has no meaningful IC), and an e-value for the secondary family.

## 4. Periods and the prospective holdout

* Training: from the earliest session with complete point-in-time membership coverage; expanding window, refit every 63 sessions, minimum 756 sessions.
* Validation: the last 20% of pre-freeze sessions by count, ending 5 sessions (purge) before the freeze date; used only for hyperparameters, baseline selection and trial accounting.
* Final fit: one fit on data up to the freeze date minus the 5-session label horizon; coefficients frozen and hashed; **no refit** during the holdout (primary). A refit-every-63-sessions variant is reported as a labelled secondary.
* **Holdout start rule** (a function of the freeze time only): the holdout starts at `add_business_days(first US session strictly after the freeze date, 5)`. The verifier refuses a literal start date in the plan, a start on or before the freeze date, and any start that differs from the rule.
* Length: 156 decisions (every 5th session, about 780 sessions, 3.1 years). Justification: the smallest length on the grid {52, 78, 104, 130, 156, 208, 260} that reaches simulated power 0.80 for both P1 and P2 in the declared central scenario (section 15), fixed before any holdout exists.
* Analysis: once, after the 156th decision's label settles. Extension is forbidden.

## 5. Model architecture

Single ridge regression (platform kind `ridge`), no neural component. Alpha from {1, 10, 100, 1000, 10000} on validation. Complex neural architectures need the task-specific benchmark policy evidence of owner decision 1, which does not exist for this task; ridge is the simplest model the benchmark ladder would require anyway. The fitted coefficient vector, feature order and standardisation constants are hashed at the freeze (`model_artifact_sha256`).

## 6. Features and target

Features (groups price, momentum, volatility): `ret_k` for k in {1, 5, 21, 63, 126, 252} (simple returns), `mom_12_1` (t-252 to t-21), `vol_21`, `vol_63` (std of daily simple returns), `dollar_volume_log` (median 21-session). Each is ranked cross-sectionally at each decision date and mapped to [-0.5, 0.5]; a feature at decision t uses closes up to and including t. No fundamentals, sentiment, macro or sector feature (their point-in-time availability is not established on the platform).
Target: simple (not log) return from the close of decision day t to the close 5 sessions later, decimal units, cross-sectionally ranked for training; the IC uses raw realised returns ranked at the decision date; a delisting inside the window enters through the declared delisting return.

## 7. Benchmark models

The task-specific benchmark policy registry (owner decision 1) is not present on this branch tip, so the ladder follows MASTER_SPEC S14.0.27 and section 14 ("linear versus nonlinear benchmark comparisons"); the owner must confirm the mapping when the registry lands. B0 no-skill (IC = 0, for H1); B1 equal-weight universe (economic comparator); B2 12-1 momentum rank; B3 short-term reversal (-ret_5); B4 low volatility (-vol_63); B5 ridge on momentum features only. The best baseline B* is the maximiser of validation IC among B2 to B5 (ties: the simpler), recorded in the freeze record before the holdout opens.

## 8. Hyperparameter selection and tuning budget

Nested temporal validation (inner purged walk-forward on training; selection on validation only). Budget: at most 30 configurations (5 ridge alphas x 3 feature sets x refit every 63 sessions). Every configuration is registered as an operation of one study before it runs (`src/ml/research_controls.py`); the trial count and deflated Sharpe ratio are reported at the freeze. The holdout is never read during selection.

## 9. Model and configuration freeze

Frozen: plan text, plan content, dataset specification, configuration, model specification, declared code files and git commit, the fitted artifact, the universe at freeze, B*, the reconstitution rule. SHA-256 digests go to `semis_prospective_holdout_v1.freeze.json` (`scripts/preregistration_freeze.py`); the freeze record is committed and its commit hash is reported to the owner outside the working tree (a hash proves unchanged files, not when they were hashed). After the freeze nothing may change; a change is a new plan, and the holdout used so far counts as consumed for the old plan.

## 10. Data availability assumptions

Decisions after the close of day t using data known by 16:00 America/New_York; vendor files carry publication times; revisions are new vintages; corporate actions apply from their ex-dates; missing close: the name is dropped from that cross-section and counted; more than 5% dropped decisions in a quarter is an integrity event. The delisting-return policy is an owner decision (a convention, not verified here).

## 11. Purging and embargo

Label horizon 5 sessions; purge 5; embargo 5. No training label may overlap the validation window or the freeze date. The holdout starts 5 sessions after the first session following the freeze.

## 12. Transaction costs and slippage

Commission 0.5 bps per side, half-spread 2.0 bps, square-root impact through the platform's realism module with a 5% of 20-session ADV participation cap, borrow 50 bps a year on the short leg. Decision at close t, trade at the next close (delay 1; `src/ml/execution.py`). Stress: all costs doubled. Round conventional magnitudes fixed now, to be confirmed against the intended broker; they are not tuned.

## 13. Statistical tests and dependence-aware uncertainty

* Primary: one-sided studentised mean of the IC series and of the paired difference, with a Bartlett (Newey-West) HAC variance, lag floor(T^(1/3)), alpha 0.05. Labels do not overlap (decisions 5 sessions apart), so the HAC variance handles residual serial dependence; cross-sectional dependence is inside each IC, whose null SD is exactly 1/sqrt(n-1) for n untied names.
* Why not i.i.d.: simulated HAC size is 0.055 at AR(1) rho 0 and 0.059 at rho 0.3 for T = 156 (0.078 at T = 104, rho 0.3); an i.i.d. error would be worse. The stationary percentile bootstrap (mean block ceil(T^(1/3))) had simulated size 0.060 at rho 0 and 0.090 at rho 0.3 (T = 156, 500 replications, SE about 0.013), so it is reported as sensitivity and is not a claim route. The nominal alpha is therefore slightly optimistic when dependence is positive; this is stated, not corrected.
* Sensitivity: t-test on non-overlapping decisions; within-date permutation of scores.
* Anytime-valid monitoring: the platform's betting e-process on IC (mapped from [-1, 1], null mean 0) and the sequential model-versus-baseline comparison are logged at every decision as evidence. Crossing 1/alpha does **not** end the study or create a claim route (simulated power at T = 156 is 0.70 for P1 in the central scenario with n = 30, against 0.83 for the fixed test, and two claim routes would inflate size).

## 14. Multiple-testing control

Primary: intersection-union over {H1, H2}, no adjustment. Secondary S1 to S4: e-BH (`e_bh` in `src/validation/sequential.py`) at FDR 0.10 over the final betting e-process values on their bounded series, valid under arbitrary dependence; the family is fixed in advance, so online e-BH is not needed. Design multiplicity (30 configurations, 4 baselines) is reported through the trial count and deflated Sharpe ratio at freeze; only the single validation-selected model reaches the holdout.

## 15. Minimum sample size and statistical power

Reproducible: `python scripts/preregistration_power.py --reps 2000` (seed 20261222; synthetic only; Monte-Carlo SE reported per cell) writes `semis_prospective_holdout_v1.power.json`. Model: per-decision IC = delta + (k/sqrt(n-1)) * AR(1) noise clipped to [-1, 1]; k = 1 is the exact null SD for untied ranks, 1.25 is a stress for signal heterogeneity.
Closed form for 80% power of a one-sided z test: T = ((1.645 + 0.842) * k / (sqrt(n-1) * delta))^2 times (1 + rho)/(1 - rho). For n = 30 and delta = 0.05: 85 decisions at rho 0, 158 at rho 0.3, 247 at rho 0.3 with k = 1.25.
Simulated power of the fixed HAC test at **T = 156**, n = 30: P1 (delta 0.05): 0.96 (rho 0, k 1), 0.83 (rho 0.3, k 1, **central**), 0.68 (rho 0.3, k 1.25, stress); n = 20 central: 0.68. P2 (delta 0.03): 0.83 (IC correlation 0.7, **central**), 0.65 (0.5). **Not powered for smaller effects:** P1 with delta 0.03 has power 0.38 to 0.66 depending on dependence. A null outcome means "no skill detected at these effect sizes", never "no skill". Minimum sample: 156 decisions and 30 names; below either, the stated power does not hold.

## 16. Acceptance criteria, stopping rules

* Statistical: P1 and P2 both reject at one-sided 0.05 at T = 156.
* Economic (S1): net long-short mean weekly return point estimate > 0, also > 0 at doubled costs, one-sided HAC p <= 0.10 (descriptive support, not a second alpha spend); turnover and capacity reported. Sign conditions rather than a Sharpe target so that no threshold is tuned; the owner may add a minimum net Sharpe before approval.
* Integrity: no integrity event; hashes at the end equal the freeze record; the holdout opened exactly once.
* Outcomes: all met means prospective rank skill demonstrated at the stated effect size (promotion to paper trading is the owner's decision; a statistical result is not capital approval); otherwise a negative result is published unchanged. No criterion may be relaxed after the freeze.
* Stopping: no efficacy stop and no futility stop (each would bias the claim and the power calculation); integrity stops only (hash mismatch, universe rule breach or fewer than 20 names for 4 consecutive weeks, more than 5% dropped decisions in a quarter, an unvintaged vendor revision of a past close, access outside the registered pipeline). An integrity stop aborts and consumes the holdout and requires a new plan. Maximum length 156 decisions; no extension.

## 17. Holdout access controls and consumption policy

* Before the freeze the holdout does not exist; development reads only data dated before the freeze. After it: forward data are appended by an automated job; outcomes are read only through the prospective ledger (`src/ml/prospective.py`: immutable commitments, server timestamps, appended settlements) and the frozen evaluation path (`src/ml/frozen_eval.py`: one evaluation event per plan, append-only access ledger). Nobody changes the model, features, universe or thresholds after the freeze; nobody views holdout returns or IC other than the fixed monitoring output (which reveals direction of performance; it is logged and not a decision input).
* **One-shot.** Consumed when: the final analysis is run; any holdout outcome informs a decision about the model, features, universe or thresholds; the ledger records a second evaluation event; an integrity stop aborts the study. On breach the plan becomes `consumed`, the window is permanently unavailable for confirmatory testing, later analysis is labelled retrospective/exploratory, and a new plan and a new future window are required. Reuse, including by relabelling, is forbidden.
* **The previous NVDA/MU holdout (`nvda_mu_allocation_study_v1`) stays permanently consumed** (`consumed_holdouts.json`, `classify_use` in `src/research/prereg.py`): confirmatory use of NVDA or MU over 2008-01-02 to 2026-12-22 is refused; only labelled retrospective or exploratory use is permitted. The study's registry was not retained, so the exact end of its test and forward segments cannot be recovered; the bound is deliberately conservative.

## 18. Reproducibility requirements

Seeds recorded in the configuration (bootstrap and power study 20261222); environment recorded by `src/ml/provenance.py`; content hashes of every input table at the freeze and at each reconstitution; the holdout feed hash-chained daily; the final analysis reproducible from frozen code, artifact and the hashed feed to 1e-9 on IC; `scripts/preregistration_verify.py` must pass before the analysis and again after it.

## 19. Literature

In `RESEARCH_REGISTRY.md` (statuses as there): R1 and R2 (betting e-processes and anytime-valid inference), R4 (e-BH), R8 (sequential forecaster comparison), R12 (White, Hansen, Bailey and Lopez de Prado: fixed-sample comparators), OV13 (Newey and West: "not re-verified" in the registry). Stationary bootstrap (Politis and Romano 1994): not in the registry; not verified here. No result in this document is a replication of a published number.

## 20. What is not decided here

See `APPROVAL_REQUIRED.md`: data source, the universe thresholds, the effect sizes, costs, the delisting policy, the economic gate, the benchmark mapping, the freeze procedure and the approval record.
