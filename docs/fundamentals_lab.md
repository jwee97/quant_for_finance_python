# Fundamentals Lab expansion: data infrastructure and fundamental research (MASTER_SPEC section 15)

Open the **Fundamentals** tab and choose **Data and research lab** (19 analyses; book currency conversion, segment reconciliation, concentration and recast growth, share-count and EPS reconciliation and typed knowledge-graph queries are all on the page). Backend: `src/fundamentals/lab/`; API: `/api/fundlab/*` (`src/webapp/fundlab_api.py`); numbers below: `python scripts/run_fundamentals_studies.py`
(seeded; writes `reports/fundamentals_studies.json`; about 100 s). What was already there and what was added: `docs/fundamentals_lab_audit.md`.

**Read this first.** There is no analyst, supply-chain, intraday or filing-day price data on the platform and no network access to any regulator from where this was built. So: statements are either the
four real SEC files bundled for tests (HISTORICAL: Apple, Walmart, JPMorgan; annual, 2016 on: not a sample), records you type, or a SIMULATED world whose accounting identities hold exactly and in which effects are
planted. Planted-effect results show that a method finds what was put there and stays quiet when nothing was: they are positive and negative controls of the machinery, never evidence about a market. No result
here is an alpha, and an association (a high Beneish score, a factor's IC) is not causation.

## The point-in-time book
`StatementBook` holds every figure with `vintage` and `available_at` (the day it could first be used: filing date plus one day; a restatement is a later vintage, public from the day it was filed; a missing date
is period end plus a lag and flagged *estimated*, never the period end). `as_of(day)` keeps rows with `available_at <= day` and the latest vintage among them. A row dated available before its period ended is refused.
Tests rewrite the future: deleting every filing after a day cannot change what that day sees, a restatement filed later is invisible earlier, and every measure below that has a time dimension has such a test.

## 15.1 Data infrastructure
* **Identities** (`lab/identities.py`): assets = liabilities + equity + minority + redeemable equity; gross profit; pretax - tax = net income (warning: minorities, discontinued items); free cash flow; debt;
  operating + investing + financing cash flow = change in cash (warning: currency effects, a bank's cash definition); retained earnings roll-forward (information); four standalone quarters = year. Each check is
  `pass`, `fail` or `not_testable` with its residual and tolerance (relative to assets). **Real filings (HISTORICAL):** of 211 checks, 148 pass, 58 are not testable (a line absent), 5 fail, all warnings:
  Walmart's pretax-minus-tax differs from "net income" by 3.2% to 4.4% in four years (the source maps net income attributable to the parent) and JPMorgan's 2018 cash flows miss the change in cash by 15% of
  assets (a bank's cash is not the cash of the statement of cash flows). The balance sheet closes in all 31 real company-years. The simulated world passes all 400 checks by construction.
* **Confidence** (`confidence`, `book_confidence`, `calibration_report`): a sum of log-odds from an extraction-method prior, the scanner's confidence, identities the value takes part in, a second source and a
  person's confirmation. **The weights and priors are heuristic and not calibrated on real filings** (no labelled benchmark exists here). On a simulated set with known accuracies the heuristic scored a held-out
  expected calibration error of 0.060 (Brier 0.073); a monotone recalibration fitted on the other half brought it to 0.024 (Brier 0.066). That says the recalibration step works, not that the priors are right.
* **Provenance**: provider, source field, reference, accession, extraction method, vintage and public date per figure, with the share of figures that carry each (missing is reported, never filled); derived figures
  list their inputs and are known from the latest input's date.
* **Fiscal alignment and interim reports** (`lab/fiscal.py`): fiscal year named by the year it ends in; a 52/53-week year ending a few days from a month end belongs to that month. A calendar-year flow is the
  month-weighted sum of the overlapping fiscal years (assumes each fiscal year's flow is uniform over its months), usable only from the later filing's date (a March year end needs the statements of March of the
  next year); a stock is interpolated linearly between two balance sheets, never extrapolated. Cumulative figures (Q1, H1, nine months, year) are differenced into standalone quarters with the platform's
  `quarters.decumulate`, each with the date its latest input was public; a half-year reporter yields H2 and no quarters; the four quarters are checked to close on the year; TTM needs four consecutive quarters.
* **Accounting standards** (`lab/standards.py`): a difference table (US GAAP, IFRS/K-IFRS/SFRS(I), J-GAAP, CAS) **written from the author's general knowledge, with no standard text read: every row says
  `verified: false`**; and exact-arithmetic adjustments: LIFO to FIFO (inventory + reserve, cost of revenue - change in reserve, equity + reserve (1 - t), deferred tax + reserve t: the balance sheet identity is
  preserved), capitalised development to expensed, operating leases onto the IFRS 16 basis (EBITDA + lease cost, debt + liability), cash-flow classification (total unchanged).
* **Currency** (`lab/fxconv.py`): rates are currency per US dollar; flows and per-share flows at the average rate of the period, stocks at the closing rate, shares unconverted (current-rate method). The balance
  sheet identity survives exactly, ratios of two flows are unchanged, the translation adjustment is reported, and growth splits as (1 + reported) = (1 + local)(1 + FX). A spot rate is the last observation on or
  before the date (not after, not beyond 10 days); a missing rate leaves the figure unconverted and listed.
* **Segments** (`lab/segments.py`): a point-in-time segment book; operating segments + corporate + eliminations reconcile to the consolidated line (a gap is reported, never plugged); concentration (HHI,
  effective number of segments); growth against the prior year as first reported and as recast (they differ when segments were redefined); customer disclosures (above 10% of revenue is disclosed, per the
  description in Cohen and Frazzini).
* **Corporate actions** (`lab/actions.py`): a per-share figure is restated to the share basis of a date using only splits effective by then; shares outstanding between two years are explained by a known
  split, flagged as a possible unrecorded split near a usual ratio, or unexplained; EPS against income over shares; market capitalisation puts the filing's share count on the price date's basis.
* **Markets** (`lab/jurisdictions.py`): built from the connector registry. Singapore and China are links-and-files only (no interface for programs, automated collection restricted, enforced in code); the US,
  Japan and Korea have official interfaces (Japan and Korea need a key). Regime text is unverified; **no live request was made**.

## 15.2 Fundamental research
All scores read `StatementBook.pairs(day)` (a company-year with its prior year, usable from the later filing's date).
* **Anomalies**: Benford first and first-two-digit tests (chi-square, MAD). The MAD of a perfectly conforming sample is not zero (about `sqrt(0.007/n)` for two digits), so Nigrini's bands (a rule of thumb, not re-verified) are applied only when that sampling noise is below half of the first edge (about 20,000 numbers); below that the label says `not assessable at this n` unless the chi-square test rejects, and `mad_excess_ratio` (MAD over its expectation for a conforming sample) is reported. A statement has few numbers: low power, reported, and robust (median/MAD) outliers of
  year-on-year ratio changes within the same fiscal year, p-values from the normal reference, Benjamini-Hochberg q-values over every test.
* **Beneish M-score** (eight variables, coefficients as published: -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI; cutoff -1.78). Confirmed in secondary
  sources only; the paper's tables were not read. TATA defaults to (net income - operating cash flow)/assets because taxes payable and current maturities are not in the canonical vocabulary. Financial
  firms are refused. **Simulated** (60 firms, 8 years, 10 planted manipulators, 8 seeds): AUC 0.85 over all years (minimum 0.82), 1.00 once the manipulation has begun; the same labels on a world with no
  manipulation: AUC 0.50 (0.44 to 0.55); no honest firm crossed the cutoff. **Real** (AAPL, WMT, 19 company-years): all below -1.78, median -2.72: a screen, not a verdict.
* **Accruals and quality**: Sloan accruals (cash-flow and balance-sheet forms), the modified Jones residual estimated per fiscal year across the companies public (the manipulators are in the fit), Dechow-Dichev
  accrual quality (residual sd of working-capital change on last, current and next year's cash flow; recovers planted coefficients and residual sd in the test), and an earnings-quality panel
  (persistence, predictability, smoothness, cash conversion, accrual ratio, equal-weight composite). The AR(1) persistence estimate is biased downward in small samples (the test accepts 0.15 around the planted 0.9 at 100 years; at 40 years it estimated 0.67).
* **Surprises**: `SUE = (d_t - mean of the previous d) / their sd`, `d_t` the change against the SAME fiscal period a year earlier, found by DATE (the observation twelve months earlier within 35 days, so a 52/53-week
  year still matches), never by position: a period whose year-ago observation was not filed has no change and no surprise, and neither has the period after a gap (its trend is two periods stale). The quarterly basis
  uses the stored Q1-Q4 rows and, where a quarter is not stored, the standalone quarter derived from cumulative figures (Q1, H1, nine months, year: Q4 = year minus nine months), public from the latest input's
  date. Expectation from the past only: **model-based, not analyst-based**. Revenue, gross and operating margin, operating cash
  flow, free cash flow, net income over assets. Financing: net external financing over average assets = net debt issuance + net equity issuance (the change in equity not explained by income and dividends: it
  includes other comprehensive income) and its surprise, the residual on the financing deficit per cross-section. Momentum: changes in ROA, margin, turnover, Piotroski's nine signals and a composite.
  Earnings **revisions** run on estimate vintages you type (**none are held**; the empirical side is Blocked).
* **Nowcasting**: expanding-window pseudo-real-time regression of year-on-year log growth on an indicator's growth and the previous quarter's growth, tested against the company's own-history model with
  Diebold-Mariano with the Harvey-Leybourne-Newbold correction applied once: `dm = mean(d)/sqrt(gamma_0/n)` (gamma_0 with divisor n), `dm_hln = dm sqrt((n - 1)/n)` at one step, p-value from a Student t with n - 1 degrees of freedom. Simulated, 40 runs of 80 quarters: informative indicator RMSE ratio 0.32, rejection 40/40; irrelevant indicator ratio 1.007, rejection 1/40 (2.5%, Wilson 95%
  0.4% to 12.9%). The indicator is typed or simulated: the platform holds no alternative data.
* **Factors** (`lab/factorlab.py`): profitability (gross profitability, ROA, ROE, operating profitability), investment (asset growth, capex/assets), quality (F-score, negated cash accruals, low leverage,
  composite), growth (revenue, earnings, turnover change), each dated by the day its inputs were public and carried as a step function (dropped after 640 days). Evaluation reuses the Alpha Lab (HAC rank IC,
  Holm and BH over the family). **Simulated**, 80 firms x 12 years, a planted effect on gross profitability: its rank IC is 0.20 and it survives Holm; **the other twelve factors also look significant (ROA IC
  0.089) because they are correlated with it (mean absolute correlation 0.63); after removing gross profitability ROA keeps 2.6% of its IC.** A null world (no effect): the family-wise false-positive rate over
  40 runs is 2/40 = 5% (Wilson 0.014 to 0.165) against a nominal 5%. The evaluation now reports the mean and largest pairwise correlation of the factors and warns when they are collinear (mean above 0.3 or a pair above 0.7). Orthogonalisation (sequential or symmetric) brings the mean absolute correlation from 0.63 to 2e-16.
* **Decay**: a lagged IC of a step-function panel is flat (IC 0.78 at one month and 0.76 at twelve in the simulation) because the panel barely changes between filings, so the decay is measured in **event
  time**: IC of a filing's value against the return k months after its release, over filing cohorts (horizons up to 9 months: 12 and beyond are contaminated by the next annual filing). **Cause of an earlier
  long bias, isolated by the independent verifier and fixed:** with a normal signal and normal noise the population IC at month k is `g_k / sqrt(g_k^2 + s^2)`, which saturates when the signal-to-noise `g/s` is
  high, so an exponential fitted to the IC itself is too long. The fit is now made to the signal-to-noise curve `r / sqrt(1 - r^2)` where `r = 2 sin(pi * rank_IC / 6)` (the exact map from a Spearman to a Pearson
  correlation for a bivariate normal); on a planted geometric decay that curve is exactly exponential (an analytic test recovers the half-life to 1e-5). **The price is an assumption: normal signal and noise.**
  Re-measured on the planted worlds (six seeds each): at `gamma/sigma = 1` planted half-lives of 1.0, 1.9 and 4.3 months were estimated at 1.00, 2.00 and 4.45 (-0%, +3%, +4%; untransformed 1.27, 2.60 and 6.56:
  +27%, +34%, +54%). At `gamma/sigma = 0.2` the bias is +10%, +14% and +16% (the first-lag IC is barely above noise, the fit is flagged `reliable` in 17%, 33% and 100% of the runs), and at `gamma/sigma = 0.06` the
  later lags are indistinguishable from noise and the estimates (5.7, 7.4 and 10.2 months) are wrong and flagged not reliable in every run but one. `reliable` needs the first lag and at least four lags to be significant.
  The Alpha Lab's lagged-IC estimator was about 9% short in its own verification, a different estimator on a different design.
* **Capacity**: the Alpha Lab square-root-impact closed form on the book the signal implies; the market-impact coefficients are hypotheses.
* **Hand-off**: `to_alpha_lab` registers a factor panel only after a point-in-time check; `ml_feature_records` gives the records `src.ml.pit.vintage_asof` joins on availability; `portfolio_alpha` is the Alpha Lab's
  walk-forward calibration (nothing at date t uses a return after t: tested by rewriting later returns); `commit_to_ledger` writes to the immutable prospective ledger, where a commitment made before its
  outcome is prospective and a later one is a replay. **The library itself refuses** a signal whose data source is not the platform's own statements (`StatementBook.source`, carried on the factor events and panels; a
  declared `source=` cannot relabel a simulated one). The API endpoint is a **dry run**.
* **Valuation** (`lab/valuation.py`): invested capital (financing and operating approach, with the gap reported), NOPAT, economic profit `EP = NOPAT - WACC x IC_{t-1} = (ROIC - WACC) IC_{t-1}` (checked), WACC
  by CAPM from typed inputs; **reverse DCF** (the stage-one growth that equates a two-stage DCF to the observed enterprise value, bracketed root: 200 random round trips, maximum error 2.7e-15; the Gordon limit is
  checked); peers (median, trimmed mean, leave-one-out log-multiple regression on growth and margin, non-positive multiples excluded and counted); sum of the parts with low/mid/high multiples (a missing debt or cash line gives no enterprise value and no EV multiple, with the reason) and the implied
  conglomerate discount; value-driver segment valuation `V = NOPAT_1 (1 - g/RONIC)/(WACC - g)` against an explicit sum (relative error 1.2e-15). Every input is the caller's assumption.
* **Event study** (`lab/events.py`): market model, exact forecast-error variance of the CAR, plain cross-sectional t, Patell, **BMP** (Boehmer, Musumeci and Poulsen 1991) and a sign test; a filing accepted after
  the close or on a non-trading day is dated the next trading day. Simulated panels of 60 firms, 120 runs: type-I error 2.5% for every test with no event-induced variance (Wilson 0.9% to 7.1%); with a nine-fold
  event-day variance **Patell rejects 33% of the time (25% to 42%) while BMP stays at 1.7%**; power of BMP at an abnormal return of 0.5%, 1% and 2% (day-0 noise 2%): 8%, 50%, 100%. Clustered events on one day are
  warned about. No price history for real filings is bundled, so there is no real event study.
* **Text** (`lab/textlab.py`): cosine, Jaccard, and a word-level change share = (words deleted + added)/(words in both) in the spirit of Cohen, Malloy and Nguyen (2020) (not their tool; no replication);
  sentence additions and removals; sections by "Item N" headings; each signal is dated the day after the new report was filed. MD&A: extracted by heading, tone (counts per 1000 words from a lexicon **you supply**;
  the Loughran-McDonald dictionary is licensed and not bundled; the built-in lexicon is the author's illustration and is labelled DEMO), Gunning fog readability, forward-looking and numeric density.
  Exercised on the 171 real FOMC statements bundled for the macro code (HISTORICAL language, not annual reports): median change share between consecutive statements 0.13, between statements 40 apart 0.79.
* **Graph** (`lab/graph.py`): typed, dated, versioned relations; `as_of(day)` shows only links disclosed by then and the latest version of each; customer concentration, propagation of a customer shock
  (equal to the matrix power series), and the customer-momentum signal of Cohen and Frazzini (2008) built only from links known at each date; a link that has ended (`valid_to`) leaves the signal on that date, as it leaves `as_of`. Simulated, 60 suppliers, planted loading 0.4: IC t-statistic 33 (32 to
  35, eight seeds); no loading: t 0.4 (-1.4 to 1.9). The platform holds no supply-chain data: no empirical result.

## The API cost contract
Every route has a measured estimator (`COST` in `fundlab_api.py`: seconds = c0 + c1 rows/1000 + c2 filing days + c3 X + c4 Y, least-squares/NNLS fits to times measured here, times 1.4-1.5) and a job path: a
request estimated above 6 s runs as a job, above 240 s it is refused, and every numeric and choice setting present is checked, strictly typed, at submission whatever the size. Word counts of texts (15000 per
text) and record, rate, estimate and peer counts are capped before any work. Measured at the caps: identities 1.0 s (it was 19 s: a per-company loop for a check that needs quarters), confidence 1.3 s (26 s), a 15000-word
text diff up to 3.3 s (it was 111 s at 20000: sentences are aligned first and only changed sentences are diffed word by word; blocks above 1500 words are cut into pieces at equal fractions and flagged
`approximate`, which can overstate the change when an insertion shifts the cut), typed factor records with 250+ filing days 8-15 s (a job; the estimate uses the book's own filing days). `tests/test_fund_lab_api.py`
checks that actual time is at most twice the estimate for each kind.

## Not done, and why
* S15.1.03 XBRL/iXBRL and S15.1.04 PDF extraction were found and reused, not re-verified; the existing import tests were run (320 passed). One change to the iXBRL reader: a parenthesised number INSIDE a fact (`(300)`) is no longer read as -300 (in inline XBRL only the sign attribute carries the sign: the fact is now unreadable and is skipped).
* No live regulator request; EDINET and OpenDART need keys; SEC refused automated access from the build environment (earlier audit).
* Earnings revisions, nowcasting indicators, supplier-customer links, filing event studies, return-based factor tests: mechanism only, on typed or simulated data; the empirical rows are Blocked or unevidenced.
* The standards table, Nigrini bands, Beneish cutoff, Piotroski, Bernard-Thomas, Fama-French and Loughran-McDonald citations are from secondary sources or memory (see `RESEARCH_REGISTRY.md`).
* Knowledge graphs have no persistence beyond a request (records are sent with each call).
