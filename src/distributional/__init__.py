"""Distributional alpha forecasting (MASTER_SPEC section 10).

* ``scoring``     proper scoring rules (CRPS, pinball, log, energy, variogram, interval), PIT diagnostics, coverage and conditional-coverage tests, calibration regressions, propriety checks
* ``sim``         simulated worlds with a KNOWN conditional distribution (the only places where a probabilistic claim can be checked against the truth)
* ``quantile``    linear quantile regression with crossing repair, quantile gradient boosting
* ``density``     conditional density estimation, distributional boosting (Gaussian / Student t, own implementation), Bayesian predictive distributions
* ``neural``      mixture density networks and probabilistic neural networks (torch, seeded, small)
* ``joint``       joint return-volatility forecasts and multivariate distribution forecasts
* ``conformal``   split / CQR / adaptive / time-series-aware conformal prediction and the ACI guarantee
* ``ensemble``    linear pooling vs quantile averaging, aleatoric / epistemic decomposition, tail-aware (EVT) prediction
* ``portfolio``   CVaR and expected-utility optimisation on forecast scenarios, the point-forecast comparison, the bridge to ``ml.portfolio_alloc``
* ``evidence``    sequential comparison of forecasters on score differences (reuses ``validation.sequential``)

Everything is a research tool: a distributional model that scores well on simulated data shows the method works when its assumptions hold, not that it has an edge on markets.
"""
