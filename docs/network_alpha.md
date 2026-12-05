# Dynamic residual network statistical arbitrage (MASTER_SPEC section 7)

Code: `src/network/` (backend), `src/webapp/network_api.py` (13 routes under `/api/network/`), `src/webapp/static/network_lab.js` (the card on the **Signals** page, mounted by a one-line hook in `signals.js`;
the Stock Universe Explorer, Market Regime Lab, Research Evidence, Data health and Model Comparison pages are used by other workstreams), tests `tests/test_network_*.py`, `tests/test_webapp_network_browser.py`,
offline illustration `scripts/run_network_illustration.py` -> `reports/network_illustration.json`.

**Status of everything below: implemented, not independently verified.** Nothing here is a claim of alpha. Simulated results are SYNTHETIC (they show recovery of a planted structure), historical results are
backtests of a configuration fixed in advance on a small universe, and an edge in any network is an *association* (prediction), never a cause.

## 1. The point-in-time convention

A quantity stamped `t` uses rows up to and including `t` (the close of `t`) and nothing later; orders based on it are executed by the platform backtest after `t` (`signal_lag`, default 1). Every construction is audited by
`network.pit.rewrite_future_check`: run it, run it again on a copy whose rows after a cut are replaced by unrelated random numbers, and require every output dated on or before the cut to be identical to `1e-10`; a
second run with the rewrite starting AT the cut shows the check is not vacuous. The audit is applied in tests to: time-series, PCA and cross-sectional residuals, correlation / partial-correlation / cointegration /
filtered-TVGL graph series, relative-value, Ornstein-Uhlenbeck, contagion and centrality scores, lead-lag forecasts, pairs, ML scores, orthogonalisation and every harness strategy (`/api/network/audit` exposes it).
The audit **fails** for the smoothed time-varying graphical lasso (it borrows from later blocks): this is tested as a negative control. It proves a construction does not *read* later rows; it cannot prove that its
inputs were known at their stamped dates (a restated fundamental, a re-classified sector): that belongs to the data layer.

## 2. Factor models and residuals (S07.0.01, S07.0.02)

* **Time-series model** `r_{i,t} = a_i + b_i' f_t + e_{i,t}`; coefficients for a block of `step` days come from the `window` days strictly before the block (`rolling_ts_residuals`). Estimators: OLS; ridge
  (penalty `lambda n var(f_k)` on slopes); fixed shrinkage `(1-w) b_i + w mean_j b_j` with the intercept refitted; Vasicek weights `se_ik^2/(se_ik^2 + tau_k^2)`.
  Checked: noiseless model gives zero residuals and exact betas; block coefficients equal `numpy.linalg.lstsq`; `w=0`/`lambda=0` reduce to OLS and `w=1` gives equal slopes; Vasicek has lower beta error than OLS
  when true betas are nearly equal (paired t interval over 12 seeds).
* **Finding (pinned in `tests/test_network_factors_loo.py`)**: regressing every asset on the equal-weight mean of the same universe makes the residuals sum to *exactly zero* on every date (OLS slopes sum to `N`), so the residual correlation
  matrix is singular and partial correlations are meaningless. `loo_column="market"` replaces the factor by the mean of the *other* assets for each asset. The harness and API use it for the default market factor.
* **Cross-sectional model** `r_t = X_t g_t + e_t` per date (weighted/ridge least squares via the pseudo-inverse; unlabelled assets are left out rather than guessed): `X_t' W e_t = 0` exactly (tested); exposures can be sector dummies
  or the rolling betas above.
* **PCA residuals** (Avellaneda-Lee construction): loadings from the previous window's correlation matrix, `k` fixed or by Bai-Ng / Marchenko-Pastur on that window. `rolling_pca_residuals` reproduces the existing
  `signals.pca_strategy.rolling_residuals` to `1e-10` when the blocks agree (this *verifies* the audit's S07.0.01 candidate against an independent implementation), vanishes for an exact `k`-factor model, and is orthogonal to its loadings.
  **Finding**: the correlation matrix of PCA residuals is rank deficient inside one block; `partial_correlation_graph(method="ols")` refuses it (`GraphError: ... singular`), use Ledoit-Wolf or glasso.

## 3. Networks (S07.0.03-S07.0.06, S07.0.05 verification)

* **Correlation network**: Fisher-z test per pair (effective sample size `(sum w)^2/sum w^2` for exponentially weighted windows), Benjamini-Hochberg or Benjamini-Yekutieli control of the false discovery rate over the `N(N-1)/2`
  pairs (`benjamini_hochberg` equals `statsmodels.multipletests` fdr_bh / fdr_by on random inputs; the any-false-edge rate under independence is 4-6%).
* **Partial-correlation network** `rho_ij.rest = -P_ij/sqrt(P_ii P_jj)`: `ols` (exact t test with `T-N` df: **equal to the t statistic and p-value of the OLS regression of asset i on all the others**, checked against statsmodels; FDR),
  `ledoit_wolf`, `glasso`, `glasso_stable`. On a planted chain the OLS partial network recovers exactly the chain while the marginal network adds the indirect links.
* **Graphical lasso (existing code verified)**: the platform's `riskengine.covariance.graphical_lasso_covariance` and `portfolio.cov_advanced.glasso_stability_selection` were inspected; the graphs here call the same scikit-learn solver and
  `glasso_stability_selection`. The KKT conditions (`glasso_kkt_residual`) hold to 1e-3, `alpha -> 0` gives the inverse sample correlation, `alpha` large gives no edges, and the edge count falls monotonically in `alpha`. Stability selection recovers a
  planted chain with at most one false edge.
* **Time-varying graphical lasso** (Hallac, Park, Boyd, Leskovec 2017): ADMM with L1 temporal fusion, implemented from the problem statement (not replicated). With `beta = 0` it equals independent scikit-learn solves per block
  (`atol 2e-3`); with huge `beta` all blocks equal the glasso of the pooled covariance; the objective at its solution is no worse than perturbed points; fusion reduces edge flips on a stable planted network.
  `tvgl_filtered_graphs` reruns it on the blocks up to each date (point in time); the all-blocks smoother is flagged "not point in time" and fails the audit as it should.
* **Dynamic graphs**: `dynamic_graphs` stamps one graph per step with the date of its last row; `GraphSeries.at(date)` never returns a later graph.

## 4. Lead-lag and cointegration (S07.0.07, S07.0.08)

* **Lead-lag**: lagged cross-correlations, one test per ordered pair and lag, Sidak over lags, FDR (BY default) over `N(N-1)` ordered pairs. The default test statistic is **heteroskedasticity-robust** (White-type: `t = r / se` with `se^2 = var(z_i[t] z_j[t+k]) / n`); the classical `t = r sqrt((n-2)/(1-r^2))` (`robust=False`) assumes iid homoskedastic rows. Measured by `scripts/measure_network_diagnostics.py` (`reports/network_diagnostics.json`, SYNTHETIC; 8 assets, 250 rows, BY q = 0.05, no lead-lag at all, 300 runs): any-false-edge rate 0.013 (classical) and 0.020 (robust) with iid Gaussian rows; with a persistent COMMON stochastic volatility (log-volatility a random walk with sd 0.15 per day) **0.373 (classical; the independent verification measured 0.29 on its own seed, nominal 0.05) against 0.003 (robust)**. Power against one planted link of 0.25 at lag 2 (60 runs): 0.50 classical, 0.43 robust. The robust statistic repairs conditional heteroskedasticity of a martingale-difference null; it does not repair serial correlation of the squared products or a conditional mean dependence that is not a lead-lag. The pairwise **Granger F tests keep the classical (homoskedastic) variance** and share the weakness: do not rely on their FDR under stochastic volatility. Pairwise Granger F equals `statsmodels.grangercausalitytests`. On planted links the lagged-correlation network recovers direction and lag (recall > 0.95, lag right > 0.9 over 20 seeds).
* **Asynchronous data**: Hayashi-Yoshida covariation (brute-force agreement to 1e-12; unbiased for asynchronously sampled correlated Brownian motions while previous-tick sampling on a fine grid is biased towards zero by many standard errors)
  and a normalised lead-lag contrast over a grid of shifts (planted lead recovered within 0.011 in at least 17 of 20 runs). **Stated honestly**: the platform holds no tick data, so these run on simulated or supplied arrays only; the contrast is a *normalised variant* of the published one; on daily bars that close together lead-lag is
  a lagged-correlation question, and for assets with different closes part of a lag is non-synchronous trading rather than information flow.
* **Cointegration**: Engle-Granger with MacKinnon critical values (statistic, p and critical values **equal `statsmodels.coint`**; size 5% by simulation with a Wilson interval containing 0.05; a plain ADF critical value would over-reject at >10%), both orientations
  (p x 2), FDR over pairs, hedge ratio and AR(1) half-life; Johansen trace test for a pair (equals `coint_johansen`). Planted pairs recovered (recall > 0.8, false edges < 2% of non-pairs).

## 5. Signals (S07.0.09, S07.0.10, S07.0.18, S07.0.19)

State `s_{i,t}`: cumulative residual over `h` days divided by its own volatility times `sqrt(h)`. Scores (positive = long; the hypothesis, tested by the harness, is reversion towards what the neighbours imply):
`neighbour` (`row-normalised neighbour average - s`), `laplacian` (`(I + lambda L)^-1 s - s`: constant fields and `lambda=0` give zero, `lambda -> inf` the component mean, the mean is conserved), `conditional`
(`-sum_j P_ij s_j / P_ii - s_i`: equals the Gaussian conditional expectation given all other assets, checked against `Sigma_{i,-i} Sigma_{-i,-i}^-1 x_{-i}`).
Ornstein-Uhlenbeck scores: AR(1) fit on the cumulative residual of each window (`kappa = -ln b/dt`, `s = (X - m)/sigma_eq`), equal to `probability.ou.fit_ou` up to the residual-variance divisor; the parameter-recovery test shows the known upward bias of `kappa` in finite samples. **The reversion gate is a sanity filter, not a test**: `b` in (0, 1) with a half-life of 1 to 30 periods is passed by **84.6% of the 60-day windows of a pure random walk** (16040 windows; the verifier measured 86%). The optional `df_critical` gate (Dickey-Fuller t of the window below the value) cuts the pass rate to 4.8% at -2.86 and 1.1% at -3.4 (the Engle-Granger value); it is OFF by default, so an s-score alone is not evidence that the residual reverts.
Centrality (degree, strength, eigenvector, PageRank) equals networkx. Contagion: `sum_h alpha^{h-1} A^h s` with closed forms checked on a chain and `(I - alpha A)^-1 A s` as the limit.
Centrality and contagion are characteristics of the graph and of neighbours' shocks, not return forecasts.

## 6. Topology stability (S07.0.20)

Edge persistence, Jaccard similarity of consecutive edge sets against the random-graph expectation `d/(2-d)` (verified by simulation), normalised-Laplacian spectral distance and leading-subspace overlap, moving-block bootstrap edge frequencies, and a break flag.

**Break flag**: the Jaccard similarity of graph `t` and graph `t - break_lag` (default 1) is flagged when below `median - 3 max(robust sd, 0.05)` (robust sd = 1.4826 MAD). The floor 0.05 (`BREAK_SCALE_FLOOR`) repairs the case in which more than half of the consecutive graphs are identical (a perfectly stable network: robust sd exactly 0), where the earlier rule was switched off and a complete change of network was never flagged; with the floor a complete change of a perfectly stable network is flagged on exactly the date of the change (tested). On **estimated** graphs the flag is weak. Measured (`scripts/measure_network_diagnostics.py`, SYNTHETIC; a 10-asset partial-correlation network replaced completely at row 400 of 800, graphs of 120 rows every 5 and OLS partial correlations at BH q = 0.05; 30 seeds; 95% Wilson intervals): for consecutive graphs a flag falls in the 170 days after the change in **14/30** seeds (0.30-0.64), a flag falls BEFORE the change in **4/30** (0.05-0.30) and a flag appears in a world in which the network never changes in **10/30** (0.19-0.51). With `break_lag = 24` (graphs a window apart, sharing no rows) the same rule detects 0/30 (false flags before: 0, in a no-change world: 1): it is too conservative to be useful on graphs this noisy. The flag is a screening heuristic with low power and a high false-flag rate on estimated graphs, not a test; read the Jaccard series and its random-graph expectation instead.

## 7. Orthogonalisation and incremental alpha (S07.0.21)

Cross-section by cross-section least-squares projection of a network signal on controls (baseline signals, exposures, centrality): `Z' u = 0` to `1e-10`, idempotent, the planted novel part survives. `incremental_alpha`: regression on benchmark streams
with Newey-West errors (size near 5% in simulation).

## 8. The comparison harness (S07.0.23, S07.0.24)

`network.compare.run_harness`: benchmarks (linear-factor residual reversal; PCA-residual reversal; conventional pairs; non-graph ridge on the asset's own features, optionally boosted trees) and network candidates (correlation / partial-correlation neighbour,
Laplacian and conditional scores, neighbour spillover, lead-lag forecast, cointegrated pairs, and the conditional score orthogonalised against the PCA baseline). Scores -> dollar-neutral unit-gross weights -> the platform's `BacktestEngine` (weights decided at the close of `t` are
held from `t + signal_lag`; linear costs per unit turnover). Reported per strategy: net and gross Sharpe, the sensitivity to cost level and to the execution lag, turnover, cost drag, rank IC with HAC t, incremental alpha against the four benchmark streams,
factor neutrality (HAC regression on the factor streams, mean absolute book beta), capacity (the platform's square-root impact curve, `alphalab.capacity`, on the GROSS return stream with the LINEAR cost (the backtest's `cost_bps` per unit turnover) AND the square-root market impact deducted; the capacity is the capital at which that Sharpe halves relative to the smallest capital of the grid (1e5), and a strategy whose net Sharpe at the smallest capital is not positive has capacity `n/a`, as has any strategy without volumes), and `validation.evidence_engine.candidate_evidence` over **all** candidates
(sequential e-BH, White reality check, Hansen SPA, HAC with BH, deflated Sharpe of the best, PBO) so that selection among them is accounted for. The execution lag matters: with the platform's default of one day, short-horizon reversal strategies lose much of their edge.

## 9. Graph neural layers (S07.0.11-S07.0.14)

`network.gnn`: `GCNLayer` equals `D^-1/2 (A+I) D^-1/2 H W + b` to float precision and passes `gradcheck`; `GATLayer` equals a hand-written loop (LeakyReLU scores, masked softmax) and is the neighbourhood mean when the scores are zero; every layer and `NodeGNN` /
`TemporalGNN` are permutation equivariant; `TemporalGNN` is causal and takes one graph per day; `dynamic_spectral_embeddings` align spectral embeddings by orthogonal Procrustes (exact rotation recovered). Trained on a SIMULATED task whose target depends on the neighbours' features, the GCN / GAT with the true graph beat the MLP and beat the
GCN with a wrong graph (`/api/network/gnn`). **Not done**: no GNN is trained on market data, and the GNN is not a candidate in the harness; claims about market usefulness would need that and the evidence block.

## 10. Sector / industry, fundamental-similarity and supply-chain networks (S07.0.15-S07.0.17)

* Sector / industry / group: `label_graph` on hierarchical labels; the platform's ETF `group` and `asset_class` (config/universe.yaml) are the only labels it holds. These are *current* classifications, not point in time.
* Fundamental similarity: standardised, winsorised metrics of one date, pairwise cosine (or Gaussian) similarity over commonly observed metrics, symmetric k-NN edges; `snapshot_from_long` builds the table from the point-in-time long format (`available_at <= day`, latest period), so a later restatement can never enter. **The platform bundles no fundamentals**: it runs on a table you supply, a PIT export you have built, or simulated clusters (planted clusters recovered: > 90% of edges inside a cluster).
* Supply chain: **BLOCKED**. It needs customer-supplier relations with the date each became public (and ideally their size); the platform has none. `supply_chain_series` filters supplied relations by disclosure and end dates and otherwise raises `DataRequired` stating exactly this. Nothing is inferred or fabricated.

## 11. Findings and negative results

(See section 12 for the illustration numbers.)
* The residual factor model decides everything downstream: with only the market removed, a second common factor stays in the residuals, the partial-correlation graph becomes nearly complete (density 1.0 against a planted 0.2) and the network signals mostly re-measure that factor. The harness warns when mean density exceeds 0.8.
* Graphs estimated on PCA residuals recovered a planted neighbour-spillover mechanism poorly (rank-IC -0.007 against 0.118 with the true graph and 0.122 with a graph estimated on residuals of the true factors; seed 1, 16 assets, 1800 days); on a planted graph-reversion world the conditional score on PCA residuals had positive IC and the largest net Sharpe among network candidates, but the non-graph ridge on the asset's own features did better still (it captures the own-deviation part of the planted mechanism).
* In the null world (network of correlations, no predictability) sequential e-BH over all candidates rejects none and the White reality check does not reject (p = 1.00 with PCA residuals), but a naive per-candidate rank-IC t statistic is not a test: the linear-factor reversal shows t = -2.2 (a *negative* IC) among 12 candidates. In the planted worlds the rank IC sees the planted candidate (spillover world: t = 6.4 for the neighbour-spillover score with true-factor residuals); after 5 bp costs at one-day execution lag nearly every strategy has a negative net Sharpe because daily rebalancing turnover is 120-325 times a year. Even in the planted worlds, sequential e-BH over all candidates rejects none at 5% (net returns are small against the declared bounds); the White reality check does reject in the graph-reversion world (p < 0.001).
* The statistical power to recover a *weak* planted partial-correlation network with 120-day windows is low (density 4% found against 20% planted at q = 0.05 BH), which limits any strategy built on short-window partial-correlation graphs.
* **Diagnostics measured by `scripts/measure_network_diagnostics.py` (`reports/network_diagnostics.json`, SYNTHETIC).** (a) With a persistent common stochastic volatility and no lead-lag at all, the classical lead-lag test's any-false-edge rate (BY, q = 0.05) is **0.37** against 0.05 nominal (the verifier saw 0.29 on another seed); the heteroskedasticity-robust default gives 0.003; with iid rows both are near or below nominal (0.013 / 0.020). The Granger F tests are still classical. (b) The topology break flag on estimated graphs detects a complete network change in 14/30 seeds, flags before the change in 4/30 and in a no-change world in 10/30: a weak screening heuristic. (c) The Ornstein-Uhlenbeck reversion gate passes 85% of random-walk windows: it is not a test (the optional Dickey-Fuller gate passes 4.8%).

## 12. Illustration on the bundled data (HISTORICAL, 15 ETFs) and on simulations

See `reports/network_illustration.json` (produced by `python scripts/run_network_illustration.py`; harness defaults, nothing tuned) and the tables that were copied here when it was last regenerated (after the verification fixes: the lead-lag network now uses the robust test statistic and the capacity deducts the linear cost; every other strategy row is unchanged from the first run (checked number by number: 1203 numbers; the only differences are the `net_leadlag` row, the six capacities and the joint-evidence statistics that include `net_leadlag`: White reality check, deflated Sharpe, PBO, best candidate)):

**Bundled ETFs (HISTORICAL)**: 15 ETFs, 2007-04-12 to 2026-09-21 (4892 days), harness defaults (PCA residuals with k = 3, graphical-lasso partial correlations, 5 bp, one-day execution lag, 5 bp per unit turnover). Capacity (platform square-root impact curve with the linear cost deducted, volumes from the bundled files; a strategy whose net Sharpe at the smallest capital (100,000) is not positive has no capacity): net_leadlag $577,626; n/a for the other 11.

| Strategy | Net Sharpe | Gross Sharpe | Net Sharpe, lag 0 | Turnover / yr | Rank IC (t) | Alpha vs benchmarks, ann. (t) |
|---|---|---|---|---|---|---|
| linear_factor | -0.45 | 0.41 | -0.27 | 153 | 0.0212 (3.7) |  |
| pca_residual | -1.40 | 0.18 | -1.11 | 155 | 0.0069 (1.9) |  |
| pairs | -1.74 | 0.38 | -1.63 | 159 | 0.0079 (2.7) |  |
| ml_ridge | -3.34 | -0.13 | -2.89 | 306 | 0.0107 (2.8) |  |
| net_corr_neighbour | -1.54 | 0.02 | -1.24 | 152 | 0.0046 (1.2) | -1.0% (-1.6) |
| net_partial_neighbour | -1.57 | -0.01 | -1.34 | 152 | 0.0041 (1.1) | -1.3% (-2.0) |
| net_partial_laplacian | -1.56 | 0.00 | -1.31 | 151 | 0.0049 (1.3) | -0.7% (-1.2) |
| net_spillover | -3.15 | -0.19 | -3.10 | 325 | 0.0060 (1.4) | -12.9% (-8.4) |
| net_partial_conditional | -1.44 | 0.27 | -1.26 | 153 | 0.0077 (2.3) | 0.3% (0.4) |
| net_leadlag | 0.13 | 0.27 | -0.48 | 2 | -0.0530 (-1.1) | 0.1% (1.0) |
| net_cointegration | -0.25 | 0.22 | -0.28 | 31 | 0.0001 (0.0) | -1.2% (-1.6) |
| net_orthogonal | -1.39 | 0.42 | -1.58 | 168 | 0.0044 (1.2) | -5.0% (-3.7) |

Evidence over all 12 candidates (4890 aligned days): sequential e-BH rejected **0** at FDR 5%; White reality check p = 0.950; best by mean net return: net_leadlag (deflated-Sharpe probability 0.000); PBO (CSCV) 0.21.

Reading: 11 of 12 strategies have a negative net Sharpe after costs (the worst -3.34); the gross Sharpe ratios are small (at most 0.42) and turnover is 150-325 times a year for all but two. The exception is **net_leadlag**: net Sharpe +0.13 (gross 0.27) at the one-day lag, -0.48 when trading the signal's own close, on a book that trades 1.9 times a year, with a NEGATIVE rank IC (-0.053, t = -1.1) and incremental alpha +0.1% (t = 1.0): a handful of positions in a few episodes, indistinguishable from noise (sequential e-BH rejects none, White reality check p = 0.95). With the classical lead-lag test (before the robust statistic became the default) this candidate traded 78 times a year with a net Sharpe of -1.19: the headline 'every strategy is negative' of the first version of this report held only because of the miscalibrated test. No network candidate has a positive and significant incremental alpha against the benchmarks (the conditional-neighbour score's alpha is +0.3% with t = 0.4; most others are negative). This is a **negative result** on this universe and configuration, not evidence about stock-level networks.

**Simulated null world: network of correlations, nothing predictable (PCA residuals)** (SYNTHETIC; SIMULATED (synthetic): planted partial-correlation network and no predictability; network residuals: pca)

| Strategy | Net Sharpe | Gross Sharpe | Net Sharpe, lag 0 | Turnover / yr | Rank IC (t) | Alpha vs benchmarks, ann. (t) |
|---|---|---|---|---|---|---|
| linear_factor | -1.84 | -0.55 | -2.00 | 133 | -0.0178 (-2.2) |  |
| pca_residual | -1.86 | 0.03 | -2.08 | 134 | -0.0035 (-0.6) |  |
| pairs | -2.17 | -0.29 | -2.30 | 138 | -0.0033 (-0.6) |  |
| ml_ridge | -1.58 | 0.43 | -2.45 | 140 | -0.0053 (-0.9) |  |
| net_corr_neighbour | -1.99 | -0.19 | -2.30 | 127 | -0.0026 (-0.4) | -1.2% (-1.9) |
| net_partial_neighbour | -1.80 | -0.00 | -2.12 | 126 | -0.0007 (-0.1) | -0.3% (-0.5) |
| net_partial_laplacian | -1.78 | -0.06 | -2.05 | 125 | -0.0039 (-0.6) | -0.5% (-0.8) |
| net_spillover | -3.68 | -0.18 | -3.68 | 276 | 0.0088 (1.4) | -13.6% (-8.5) |
| net_partial_conditional | -1.87 | -0.02 | -1.99 | 126 | 0.0000 (0.0) | -0.3% (-0.7) |
| net_leadlag | -0.09 | 0.24 | -0.49 | 2 | nan (nan) | -0.0% (-0.4) |
| net_cointegration | nan | nan | nan | 0 | nan (nan) | 0.0% (nan) |
| net_orthogonal | -2.07 | -0.16 | -1.89 | 139 | -0.0062 (-1.0) | -7.8% (-5.8) |

Evidence over all 12 candidates (1798 aligned days): sequential e-BH rejected **0** at FDR 5%; White reality check p = 1.000; best by mean net return: net_cointegration (deflated-Sharpe probability n/a, the best candidate never trades and its stream is flat); PBO (CSCV) 0.40.

**Simulated spillover world (kappa 0.3), residuals of the TRUE factors (oracle)** (SYNTHETIC; SIMULATED (synthetic): planted partial-correlation network with graph spillover kappa=0.3; network residuals: ts; true factors given (oracle))

| Strategy | Net Sharpe | Gross Sharpe | Net Sharpe, lag 0 | Turnover / yr | Rank IC (t) | Alpha vs benchmarks, ann. (t) |
|---|---|---|---|---|---|---|
| linear_factor | -2.65 | -1.24 | -3.27 | 127 | -0.0348 (-5.0) |  |
| pca_residual | -2.04 | -0.27 | -2.62 | 130 | -0.0149 (-2.4) |  |
| pairs | -2.51 | -0.76 | -2.66 | 139 | -0.0094 (-1.5) |  |
| ml_ridge | -1.84 | 0.54 | -1.58 | 174 | 0.0146 (2.4) |  |
| net_corr_neighbour | -2.33 | -0.65 | -1.81 | 135 | 0.0007 (0.1) | -2.3% (-2.0) |
| net_partial_neighbour | -1.28 | -0.04 | -0.51 | 115 | 0.0092 (0.8) | -0.7% (-0.4) |
| net_partial_laplacian | -1.05 | 0.09 | -0.68 | 123 | 0.0101 (1.5) | -0.1% (-0.0) |
| net_spillover | -1.68 | 0.67 | -0.01 | 233 | 0.0496 (6.4) | -8.7% (-4.6) |
| net_partial_conditional | -2.69 | -1.09 | -2.42 | 130 | -0.0138 (-1.9) | -1.8% (-2.2) |
| net_leadlag | -0.95 | 0.32 | 0.64 | 126 | 0.0423 (5.0) | -5.6% (-2.5) |
| net_cointegration | 0.45 | 0.50 | 0.35 | 2 | 0.0551 (1.0) | 0.6% (1.1) |
| net_orthogonal | -2.51 | -1.24 | -1.73 | 133 | -0.0030 (-0.4) | -7.4% (-5.5) |

Evidence over all 12 candidates (1798 aligned days): sequential e-BH rejected **0** at FDR 5%; White reality check p = 0.943; best by mean net return: net_cointegration (deflated-Sharpe probability 0.001); PBO (CSCV) 0.11.

**Simulated spillover world (kappa 0.3), PCA residuals** (SYNTHETIC; SIMULATED (synthetic): planted partial-correlation network with graph spillover kappa=0.3; network residuals: pca)

| Strategy | Net Sharpe | Gross Sharpe | Net Sharpe, lag 0 | Turnover / yr | Rank IC (t) | Alpha vs benchmarks, ann. (t) |
|---|---|---|---|---|---|---|
| linear_factor | -2.11 | -0.91 | -2.72 | 128 | -0.0317 (-3.8) |  |
| pca_residual | -2.04 | -0.27 | -2.62 | 130 | -0.0149 (-2.4) |  |
| pairs | -2.51 | -0.76 | -2.66 | 139 | -0.0094 (-1.5) |  |
| ml_ridge | -1.84 | 0.54 | -1.58 | 174 | 0.0146 (2.4) |  |
| net_corr_neighbour | -1.97 | -0.29 | -2.72 | 123 | -0.0154 (-2.6) | -0.7% (-1.0) |
| net_partial_neighbour | -1.96 | -0.30 | -2.63 | 122 | -0.0146 (-2.3) | -0.4% (-0.7) |
| net_partial_laplacian | -1.92 | -0.31 | -2.39 | 121 | -0.0154 (-2.4) | -0.5% (-0.8) |
| net_spillover | -3.66 | -0.33 | -3.85 | 270 | -0.0010 (-0.2) | -15.2% (-8.6) |
| net_partial_conditional | -2.05 | -0.26 | -2.25 | 126 | -0.0064 (-1.0) | -0.8% (-1.4) |
| net_leadlag | 0.16 | 0.87 | 0.13 | 49 | 0.0314 (1.9) | 1.0% (0.6) |
| net_cointegration | 0.06 | 0.16 | 0.03 | 1 | nan (nan) | 0.0% (0.1) |
| net_orthogonal | -1.88 | -0.01 | -1.10 | 137 | 0.0097 (1.5) | -7.6% (-5.0) |

Evidence over all 12 candidates (1798 aligned days): sequential e-BH rejected **0** at FDR 5%; White reality check p = 0.947; best by mean net return: net_leadlag (deflated-Sharpe probability 0.000); PBO (CSCV) 0.24.

**Simulated graph-reversion world (kappa 0.08), PCA residuals** (SYNTHETIC; SIMULATED (synthetic): planted partial-correlation network with graph reversion kappa=0.08; network residuals: pca)

| Strategy | Net Sharpe | Gross Sharpe | Net Sharpe, lag 0 | Turnover / yr | Rank IC (t) | Alpha vs benchmarks, ann. (t) |
|---|---|---|---|---|---|---|
| linear_factor | -0.35 | 1.01 | -0.29 | 141 | 0.0243 (3.0) |  |
| pca_residual | 0.54 | 2.59 | 0.72 | 146 | 0.0417 (6.9) |  |
| pairs | 0.05 | 2.04 | 0.39 | 151 | 0.0410 (6.9) |  |
| ml_ridge | 1.85 | 3.51 | 2.00 | 123 | 0.0662 (10.3) |  |
| net_corr_neighbour | 0.04 | 1.98 | 0.05 | 138 | 0.0360 (5.7) | -1.6% (-2.6) |
| net_partial_neighbour | 0.23 | 2.18 | 0.32 | 137 | 0.0386 (6.5) | -0.9% (-1.6) |
| net_partial_laplacian | 0.20 | 2.08 | 0.31 | 136 | 0.0377 (6.0) | -1.0% (-1.7) |
| net_spillover | -3.46 | 0.06 | -3.36 | 282 | 0.0098 (1.6) | -13.7% (-8.8) |
| net_partial_conditional | 0.55 | 2.56 | 0.83 | 139 | 0.0429 (7.0) | 0.1% (0.2) |
| net_leadlag | -0.19 | 0.06 | -0.07 | 2 | nan (nan) | -0.1% (-0.8) |
| net_cointegration | 0.96 | 1.67 | 1.13 | 63 | 0.0432 (5.6) | 2.1% (1.4) |
| net_orthogonal | -1.27 | 0.81 | -1.15 | 151 | 0.0120 (2.1) | -4.6% (-3.8) |

Evidence over all 12 candidates (1798 aligned days): sequential e-BH rejected **0** at FDR 5%; White reality check p = 0.000; best by mean net return: ml_ridge (deflated-Sharpe probability 0.195); PBO (CSCV) 0.01.

## 13. Limitations

* 15 daily ETFs is a small, highly cross-correlated universe: a stock-level panel would give networks far more to work with, and the platform does not bundle one. Capacity needs volumes; simulated data have none.
* Tests of lead-lag, cointegration and partial correlation assume (approximately) independent rows; serial correlation and fat tails make the p-values optimistic.
* Edge definitions depend on the window, the FDR rule and `min_abs`; configurations are chosen by the user and every comparison is a multiple-testing problem beyond what the evidence block corrects (it counts the candidates shown, not the configurations tried).
* The conventional pairs benchmark is a simple most-correlated-partner rule, not a published implementation; the non-graph ML benchmark is a ridge (and optionally boosted trees) on the asset's own residual-state features.
* The harness executes at the platform's one-day lag by default; with lag 0 (trading the signal's own close) results are shown as a sensitivity and are optimistic.
* GNN layers are minimal dense implementations validated on a simulated mechanism; the platform's `ml.graph` GCN/GAT models (static graph from training correlations and sector labels) are a separate, older path and were not re-verified here.
* No prospective evidence exists; nothing here has been run on a protected holdout; the NVDA/MU holdout was not touched.

* Pairwise Granger F tests use the classical homoskedastic variance (the lead-lag network's t statistics are robust by default; the F tests are not): under stochastic volatility their false-edge rate is inflated like the classical lead-lag test's.
* Request times are ESTIMATED from the size (`src/webapp/network_cost.py`, constants from `scripts/calibrate_network_costs.py`, generous by design); on a much slower machine a request estimated as synchronous may take longer, and a job runs on the platform's single compute lane, behind other jobs.
* The break flag, the OU reversion gate and the robust lead-lag statistic are heuristics or approximations with the measured error rates quoted above; none replaces an out-of-sample test.

## 14. References (status of verification)

| Reference | Used for | Status |
|---|---|---|
| Avellaneda and Lee (2010), *Quantitative Finance* 10(7):761-782, doi:10.1080/14697680903124632 | PCA-residual statistical arbitrage, OU s-scores | bibliographic record verified by web search; implemented from the described construction, **not replicated** (results of the paper not reproduced) |
| Hallac, Park, Boyd and Leskovec (2017), KDD 2017, pp. 205-213, doi:10.1145/3097983.3098037, arXiv:1703.01958 | time-varying graphical lasso | record verified; implemented from the problem statement, not replicated |
| Friedman, Hastie and Tibshirani (2008), *Biostatistics* 9(3):432-441 | graphical lasso | verified earlier (RESEARCH_REGISTRY RC15) |
| Meinshausen and Buhlmann (2010), *JRSS B* 72(4):417-473 | stability selection | verified earlier (RC16) |
| Benjamini and Yekutieli (2001), *Annals of Statistics* 29(4):1165-1188, doi:10.1214/aos/1013699998 | FDR under dependence | record verified |
| Hayashi and Yoshida (2005), *Bernoulli* 11(2):359-379, doi:10.3150/bj/1116340299 | covariation of asynchronously observed processes | record verified |
| Hoffmann, Rosenbaum and Yoshida (2013), *Bernoulli* 19(2):426-461, doi:10.3150/11-BEJ407, arXiv:1303.4871 | lead-lag contrast (a normalised variant is implemented) | record verified; theorems not re-checked |
| MacKinnon (2010), QED Working Paper 1227 | cointegration critical values (through statsmodels) | record verified; response-surface coefficients not re-derived |
| Kipf and Welling (2017), ICLR, arXiv:1609.02907 | GCN layer | record verified |
| Velickovic et al. (2018), ICLR, arXiv:1710.10903 | GAT layer | record verified |
| Engle and Granger (1987) *Econometrica* 55(2):251-276; Johansen (1991) *Econometrica* 59(6):1551-1580; Granger (1969) *Econometrica* 37(3):424-438; Benjamini and Hochberg (1995) *JRSS B* 57(1):289-300; Page, Brin, Motwani and Winograd (1999), Stanford InfoLab Technical Report 1999-66 | classical methods | bibliographic records verified by the independent verification pass; implementations checked against statsmodels / networkx, not against the papers' tables. The Fisher z-transform was not looked up |

## 15. Request cost, background jobs and the independent verification

**Cost model.** Each route estimates its running time from the request's size (`src/webapp/network_cost.py`; constants measured with `scripts/calibrate_network_costs.py`, which also prints the estimate beside the measured time of whole requests with `--check`). An estimate of at most 6 s is answered in the request; up to 240 s the server answers
`{"job": id}` and runs the request through `app.submit_task` (the Signals-page card polls `/api/job/<id>` with `Q.waitJob` and draws the result; errors of the job reach the page as its message); beyond 240 s the request is refused with the reason. Hard caps that depend on a computed quantity (more than 300 graphs, more than 80 TVGL blocks, rows x assets x strategies above 460,000) are refused up front, never as a job.
Measured on the development machine (one CPU thread; after the leave-one-out residuals were made about 40 times faster): time-series residuals of 4000 days x 30 assets 0.2 s per run (3.7 s at step 1, 0.8 s with the audit), cross-sectional step 1 4.3 s, 300 glasso graphs 11 s (job), filtered TVGL at 80 blocks 34 s (job), the audit of the strategy scores at 4000 x 30 82 s (job),
the default comparison of 12 strategies on 2500 rows x 15 assets 8.8 s (job), 25 stability-selection recovery replications 6 s, the GNN at its caps 9.5 s (job).

**Defects found by the independent verification and fixed** (each has a regression test in `tests/test_network_fixes.py` and the strict xfail that pinned it was removed only because it now passes): explicit JSON null and non-integer numbers for numeric settings (HTTP 500 / silent truncation) now refused with a 400, strings and booleans are not numbers; `asset` must be a name; an integer `as_of` is a row of the full residual frame on every route
(`/signals` used to count after the leading residual-free rows) and the envelope's `as_of` of `/signals` is the date; supply-chain relations with a missing weight count 1 and malformed weights or dates are refused; `fit_node_regressor` re-initialises the model from its seed (the API's GNN is reproducible whatever the global torch state); `snapshot_from_long` keeps a missing newest figure as NaN instead of returning the older period's;
`engle_granger(trend="n")` returns a p-value with NaN critical values and a note; a non-increasing or duplicated index is refused by every residual model; the topology break flag has a scale floor; the lead-lag test is heteroskedasticity-robust by default; the harness capacity deducts the linear cost and is `n/a` for a non-positive net Sharpe (the first version reported capacities for six strategies with a negative net Sharpe: the illustration was regenerated; its capacity line, the `net_leadlag` rows and the joint-evidence statistics (White reality check, deflated Sharpe, PBO, best candidate) changed, every other strategy row reproduced exactly, so the ETF headline is now 11 of 12 strategies with a negative net Sharpe, the 12th being a near-flat lead-lag book that is not significant); the blocked supply-chain answer is no longer drawn as an error; `reports/network_illustration.json` stores arrays as lists.
