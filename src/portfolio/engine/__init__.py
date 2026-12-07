"""Portfolio construction and investment decision engine (MASTER_SPEC section 18).

Modules: ``core`` (one constraint model and one QP formulation shared by every allocator, with a KKT certificate, shadow prices and infeasibility diagnosis), ``scenario`` (CVaR, CDaR and Wasserstein
DRO linear programmes under the same constraints), ``robust`` (uncertainty sets), ``methods`` (the registry the API and the studies call, wrapping the existing estimators), ``regime`` (regime-conditioned
moments and dynamic risk budgets), ``multiperiod`` (finite-horizon dynamic programming and model-predictive control), ``analytics`` (marginal contributions and sensitivities), ``alpha`` (combination of
forecasts), ``instruments`` (mapping of futures, FX, crypto, options and swaps to exposures) and ``evaluate`` (out-of-sample comparison with multiple-testing control).
"""
