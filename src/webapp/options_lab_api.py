"""Options and Volatility Lab endpoints (MASTER_SPEC section 16): ``src/derivatives`` arbfree, roughvol, volstrat, hedging, modelrisk and pricing_validation behind strictly validated JSON bodies.

``GET  /api/optionslab/catalog``     the S16 requirement rows with what was reused and what is new, limits, references with verification status, limitations
``POST /api/optionslab/surface``     ``kind``: svi (arbitrage-constrained SVI fit), essvi, diagnose (calendar and butterfly diagnostics of an SSVI surface), localvol (Dupire PDE check), density (risk-neutral density)
``POST /api/optionslab/rough``       ``kind``: forward_variance, rbergomi, rough_heston, vol_of_vol, hurst
``POST /api/optionslab/volstrat``    ``kind``: heston_swaps, replication, swap_value, vrp, signals, dispersion, crossasset
``POST /api/optionslab/hedging``     ``kind``: static, dynamic, costs, rl, deep
``POST /api/optionslab/modelrisk``   ``kind``: stability, disagreement, scenarios, mot, attribution
``POST /api/optionslab/validation``  the pricing validation suite (analytical, no-arbitrage, limiting cases, convergence)

Sources: ``simulated`` (seeded synthetic option markets, simulated paths and generated quotes: ASSUMPTIONS, with a variance premium and skew built in; they show whether code recovers what was put in and
say nothing about any market), ``platform`` (the bundled daily PRICES: realised volatility only; the platform holds no option quotes and no tick data), ``user_file`` (numbers typed into a request). Every
request is validated strictly (booleans, strings, null and non-finite numbers are refused with a 400); sizes are capped before anything is allocated; anything that would take more than a few seconds
runs as a background job with an estimate."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..assets import common
from ..derivatives import arbfree, hedging, modelrisk, pricing_validation, roughvol, volstrat
from ..derivatives import levy
from ..derivatives import synthetic as sy
from ..derivatives.surface import fit_svi_slice, risk_neutral_density, ssvi_total_variance, svi_butterfly_density, svi_total_variance
from .api import ApiError
from .payload import clean
from .systemic_api import _bool, _choice, _num, _only, _vec
from src.utils.timeparse import as_timestamp

SYNC_SECONDS, JOB_SECONDS = 6.0, 300.0
CAPS = {"points": 400, "expiries": 8, "legs": 20, "paths_rb": 200_000, "steps_rb": 200, "steps_rh": 600, "u_nodes": 400, "n_days": 3000, "market_days": 400, "boot": 40, "starts": 10, "worlds": 30,
        "mc_paths": 20_000, "rl_nodes": 61, "rl_dates": 20, "mot_n": 101, "pde_space": 1500, "pde_time": 500, "mc_swap": 200_000, "assets": 8}
VOGT = {"a": -0.0410, "b": 0.1331, "rho": 0.3060, "m": 0.3586, "s": 0.4153}

ROWS = [
    ("S16.0.01", "Arbitrage-constrained SVI", "extends surface.fit_svi_slice", "arbfree.fit_svi_arbfree: hard constraints g >= 0, Lee wing cap, optional calendar floor; cutting planes; the penalty fit's residual arbitrage is reported"),
    ("S16.0.02", "SSVI", "reuse + new checks", "surface.fit_ssvi / SSVISurface reused; arbfree.ssvi_calendar_theorem adds the upper bound of Gatheral-Jacquier Theorem 4.1 that surface.ssvi_arbitrage_free omits"),
    ("S16.0.03", "eSSVI", "new", "arbfree.essvi_total_variance, pairwise Hendriks-Martini conditions compared with brute force, fit_essvi (slice-wise under the conditions)"),
    ("S16.0.04", "Calendar and butterfly arbitrage diagnostics", "new", "arbfree.diagnose_surface: g(k), calendar monotonicity, price-space monotonicity and convexity, with locations"),
    ("S16.0.05", "Local volatility", "reuse + new check", "surface.local_volatility (Gatheral) checked by arbfree.dupire_forward_pde: the PDE reprices the surface"),
    ("S16.0.06", "Stochastic volatility", "reuse + checks", "levy.Heston / pricing.heston_price verified by pricing_validation (Fourier vs Monte Carlo, vol-of-vol limit) and the closed-form Heston swaps"),
    ("S16.0.07", "Rough Bergomi", "new", "roughvol.RoughBergomi: exact Cholesky simulation of the Volterra process, conditional Monte Carlo, ATM skew scaling"),
    ("S16.0.08", "Rough Heston", "new", "roughvol.RoughHeston: Adams scheme for the fractional Riccati equation, Lewis prices, Mittag-Leffler mean variance"),
    ("S16.0.09", "Forward variance curves", "new", "roughvol.model_free_total_variance and forward_variance_curve (negative forward variance = calendar arbitrage)"),
    ("S16.0.10", "Volatility-of-volatility", "new", "roughvol.vol_of_vol_from_smile (implied), realised_vol_of_vol with noise and smoothing corrections, estimate_hurst"),
    ("S16.0.11", "Risk-neutral density extraction", "reuse + new", "surface.risk_neutral_density (from a surface) and arbfree.breeden_litzenberger (from quotes, negative-density count)"),
    ("S16.0.12", "Model-free implied variance", "reuse + new", "surface.variance_swap_strike / vix_style_index reused; volstrat.replication_bracket separates the strip truncation"),
    ("S16.0.13", "Volatility risk premium", "reuse + new", "volatility.variance_risk_premium reused; volstrat.vrp_estimates: ex post, ex ante (point-in-time HAR), trailing, HAC and bootstrap inference"),
    ("S16.0.14", "Variance and volatility swaps", "new", "volstrat.heston_* (exact variance and volatility swap strikes by the Laplace identity), variance_swap_value, convexity approximation"),
    ("S16.0.15", "Skew strategies", "reuse + new", "volstrat.smile_signals / SignalTimed over the existing RiskReversal strategy and OptionBacktester; signal_predictiveness with HAC"),
    ("S16.0.16", "Term-structure strategies", "reuse + new", "volstrat term_slope and forward_vol signals over the existing CalendarSpread"),
    ("S16.0.17", "Dispersion strategies", "reuse + new", "volatility.dispersion_backtest reused; volstrat.dispersion_study: null and premium worlds with Wilson intervals"),
    ("S16.0.18", "Cross-asset volatility relationships", "new", "volstrat.vol_panel / lead_lag (circular block bootstrap) / connectedness (Diebold-Yilmaz generalised FEVD)"),
    ("S16.0.19", "Delta-gamma-vega hedging", "new", "hedging.solve_neutral, static_hedge_errors (Taylor orders), dynamic_hedge_study with an implied-volatility state"),
    ("S16.0.20", "Transaction-cost-aware hedging", "reuse + new", "derivatives.costs (Leland, Whalley-Wilmott, DPZ) reused and checked; dynamic_hedge_study with costs and a no-trade tolerance"),
    ("S16.0.21", "Deep hedging", "reuse", "derivatives.deep_hedging reused (trained as a job on the same paths as the classical rules)"),
    ("S16.0.22", "Reinforcement learning hedging", "new", "hedging.HedgeMDP: tabular Q-learning against exact dynamic programming on the same finite MDP"),
    ("S16.0.23", "Model calibration stability", "reuse + new", "calibration.calibrate reused; modelrisk.calibration_stability: parametric bootstrap, extrapolated-price dispersion, multi-start"),
    ("S16.0.24", "Pricing model disagreement", "reuse + new", "assets.option_models pricing rows reused; modelrisk.pricing_disagreement: range, reserve, excess over the vanilla's range"),
    ("S16.0.25", "Joint spot-volatility-rates scenarios", "new", "modelrisk.joint_scenarios: full revaluation cube, sticky strike / delta, correlated Monte Carlo against the Taylor and delta-normal approximations"),
    ("S16.0.26", "Martingale optimal transport pricing bounds", "new", "modelrisk.mot_bounds: two-date LP with dual certificate"),
    ("S16.0.27", "P&L attribution", "reuse + new", "greeks.pnl_explain reused as the starting point; modelrisk.pnl_attribution adds vanna, volga, rho, carry, costs and an unexplained residual"),
    ("S16.0.28", "Validate pricing", "new", "pricing_validation.run_validation: 26 checks with independent references, positive controls and convergence orders"),
]
REFERENCES = {
    "gatheral_jacquier_2014": {"ref": "Gatheral, J. and Jacquier, A. Arbitrage-free SVI volatility surfaces, Quantitative Finance 14(1):59-71 (2014), DOI 10.1080/14697688.2013.819986; arXiv:1204.0646", "status": "verified (record by search; arXiv text read for the SSVI definition, Theorem 4.1 calendar iff, Theorem 4.2 butterfly sufficient conditions, the Lee wing condition and Example 3.1)"},
    "hendriks_martini_2019": {"ref": "Hendriks, S. and Martini, C. The extended SSVI volatility surface, Journal of Computational Finance 22(5) (2019)", "status": "record verified by search (volume/issue/pages not confirmed); the pairwise calendar conditions were read as RESTATED in Mingone 2022 (arXiv:2204.00312), not in the original; compared with brute force here"},
    "mingone_2022": {"ref": "Mingone, A. No arbitrage global parametrization for the eSSVI volatility surface, arXiv:2204.00312 (2022)", "status": "arXiv text read for the eSSVI parametrisation and the restated conditions; its own parametrisation is NOT implemented"},
    "bayer_friz_gatheral_2016": {"ref": "Bayer, C., Friz, P. and Gatheral, J. Pricing under rough volatility, Quantitative Finance 16(6):887-904 (2016)", "status": "bibliographic record verified by search (DOI 10.1080/14697688.2015.1099717; abstract level only); the model equations are implemented from the standard description, the covariance formula is derived here and checked by quadrature; no published number reproduced"},
    "el_euch_rosenbaum_2019": {"ref": "El Euch, O. and Rosenbaum, M. The characteristic function of rough Heston models, Mathematical Finance 29(1):3-38 (2019)", "status": "bibliographic record verified by search (DOI 10.1111/mafi.12173; abstract level: Riccati replaced by a fractional Riccati equation); the characterisation is implemented as recalled and checked against the Heston limit (alpha = 1), the martingale property, the Mittag-Leffler mean variance and the Heston closed form"},
    "gatheral_jaisson_rosenbaum_2018": {"ref": "Gatheral, J., Jaisson, T. and Rosenbaum, M. Volatility is rough, Quantitative Finance 18(6):933-949 (2018)", "status": "bibliographic record verified earlier in this repository (RESEARCH_REGISTRY ML25); the scaling regression is implemented from the standard description"},
    "brockhaus_long_2000": {"ref": "Brockhaus, O. and Long, D. Volatility swaps made simple, Risk 13(1):92-95 (2000)", "status": "citation verified only through a Risk.net teaser and a later paper's reference list (full text not read): the convexity approximation is a second-order Taylor expansion derived here; the exact Laplace-transform value is the benchmark"},
    "demeterfi_et_al_1999": {"ref": "Demeterfi, K., Derman, E., Kamal, M. and Zou, J. More than you ever wanted to know about volatility swaps, Goldman Sachs Quantitative Strategies Research Notes (1999)", "status": "not re-verified here: cited by the existing surface.variance_swap_strike docstring; replication formula checked against closed forms"},
    "breeden_litzenberger_1978": {"ref": "Breeden, D. T. and Litzenberger, R. H. Prices of state-contingent claims implicit in option prices, Journal of Business 51(4):621-651 (1978)", "status": "not re-verified here: the second-difference identity is standard and checked on the lognormal density"},
    "beiglboeck_henry_labordere_penkner_2013": {"ref": "Beiglboeck, M., Henry-Labordere, P. and Penkner, F. Model-independent bounds for option prices: a mass transport approach, Finance and Stochastics 17(3):477-501 (2013)", "status": "bibliographic record verified by search (DOI 10.1007/s00780-013-0205-8; abstract level: primal LP, dual semi-static hedging, no duality gap); the two-date primal and dual linear programmes are implemented from the standard formulation and checked by identities and an explicit martingale model"},
    "buehler_et_al_2019": {"ref": "Buehler, H., Gonon, L., Teichmann, J. and Wood, B. Deep hedging, Quantitative Finance 19(8):1271-1291 (2019)", "status": "bibliographic record verified by search (DOI 10.1080/14697688.2019.1571683; abstract level); cited by the existing deep_hedging module, whose network is a no-trade-band policy and not the paper's architecture"},
    "kolm_ritter_2019": {"ref": "Kolm, P. N. and Ritter, G. Dynamic replication and hedging: a reinforcement learning approach, Journal of Financial Data Science 1(1):159-171 (2019)", "status": "bibliographic record verified by search (DOI 10.3905/jfds.2019.1.1.159; mean-variance objective confirmed in a citing description, full text not opened); the MDP here is a tabular toy checked against dynamic programming, not a replication"},
    "diebold_yilmaz_2012": {"ref": "Diebold, F. X. and Yilmaz, K. Better to give than to receive: predictive directional measurement of volatility spillovers, International Journal of Forecasting 28(1):57-66 (2012)", "status": "bibliographic record verified by search (DOI 10.1016/j.ijforecast.2011.02.006; abstract level); the generalised-FEVD normalisation is implemented as recalled and checked against the horizon-one closed form"},
    "corsi_2009": {"ref": "Corsi, F. A simple approximate long-memory model of realized volatility, Journal of Financial Econometrics 7(2):174-196 (2009)", "status": "bibliographic record verified by search (DOI 10.1093/jjfinec/nbp001; abstract level); the daily/weekly/monthly regression form is used"},
    "newey_west_1987": {"ref": "Newey, W. K. and West, K. D. A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix, Econometrica 55(3):703-708 (1987)", "status": "not re-verified here: the Bartlett-kernel estimator is standard"},
    "dupire_1994": {"ref": "Dupire, B. Pricing with a smile, Risk 7(1):18-20 (1994)", "status": "not re-verified here: the forward equation is standard; Gatheral's local-volatility formula is already in surface.py"},
}
LIMITATIONS = [
    "The platform holds no historical option quotes: every option-based number on this page comes from a SEEDED SYNTHETIC market (a model with a variance premium and skew built in) or from numbers you type. A recovered premium shows the code works, not that a market pays one. Skew, term-structure and VRP strategy results on it are not evidence about any market.",
    "Rough volatility estimates from daily squared returns are biased towards zero roughness by measurement noise (shown in the tests); a small Hurst estimate from daily data is not evidence that volatility is rough.",
    "rBergomi prices are Monte Carlo with a standard error and the left-point time discretisation; rough Heston prices come from an explicit fractional scheme that becomes unstable at large frequencies (the Fourier integral is truncated where the characteristic function is below 1e-4, and the request is refused if it has not decayed). No published numerical benchmark was reproduced.",
    "The implied vol-of-vol of a smile is that of the lognormal stochastic-volatility model with the same skew and curvature at short maturity; for Heston data it is below xi / (2 sqrt(v0)). No VVIX-type quotes exist on the platform.",
    "The dynamic hedging study uses a flat implied-volatility model whose option prices are not arbitrage-free with each other: the mean of the hedging error is not zero when volatility moves (a model artefact); read the spread of outcomes. Gamma hedging with a long-dated option can ADD vega risk.",
    "The tabular RL hedger works on a coarse grid of a one-asset Black-Scholes world with proportional costs; it approaches the dynamic-programming solution of that toy MDP only with many samples (measured over three seeds: the learned policy's start-state value falls short of the optimum by 53% to 118% at the default 200 rounds x 2000 samples, by 17% to 21% at 250 x 3000 and by 2% to 3% at 250 x 24000, and its own value estimate is optimistic) and is not a claim that reinforcement learning hedges real markets. Deep hedging is trained on constant-volatility paths.",
    "Martingale optimal transport bounds depend on the two marginals only through their discretisation on the grid (the bounds move with the grid; refinement is reported); the marginals here are Black-Scholes laws, not market-implied ones, unless supplied.",
    "Joint scenario distributions are HYPOTHETICAL unless the request states where the parameters were estimated; a scenario loss is not a forecast.",
    "P&L attribution uses Black-Scholes Greeks of each leg at its own implied volatility and a Taylor expansion over ONE step: the unexplained residual (spot-rate cross term, charm, third order, model error) is reported, never forced to zero.",
    "Pricing model disagreement on a simulated chain measures how much a product depends on the model family; the calibrated models are fitted to another model there.",
    "eSSVI interpolation between slices is linear in total variance at fixed k: no theorem is claimed for it (the diagnostics check it on a grid). Arbitrage checks are on the grid supplied, not for every k.",
    "The existing penalty-based SVI fit (surface.fit_svi_slice) can return a slice that still admits butterfly arbitrage (shown for the Gatheral-Jacquier example), and surface.ssvi_arbitrage_free checks only the lower half of the calendar theorem; both are left unchanged for backward compatibility and the new functions should be used for diagnostics.",
]


def _legs(body: dict, key: str, default, max_n: int = CAPS["legs"]) -> list[dict]:
    raw = body.get(key, default)
    if not isinstance(raw, list) or not 1 <= len(raw) <= max_n:
        raise ApiError(f"{key} must be a list of 1 to {max_n} legs")
    out = []
    for i, leg in enumerate(raw):
        if not isinstance(leg, dict):
            raise ApiError(f"{key}[{i}] must be an object")
        extra = set(leg) - {"K", "T", "qty", "call", "iv", "type"}
        if extra:
            raise ApiError(f"{key}[{i}] has no setting {sorted(extra)[0]!r}")
        item = {"K": _num(leg, "K", None, 1e-3, 1e6), "T": _num(leg, "T", None, 1e-3, 30.0), "qty": _num(leg, "qty", None, -1e6, 1e6)}
        if item["qty"] == 0:
            raise ApiError(f"{key}[{i}].qty must not be zero")
        item["call"] = _bool(leg, "call", True)
        if "iv" in leg:
            item["iv"] = _num(leg, "iv", None, 1e-3, 5.0)
        out.append(item)
    return out


def _thin(a, n: int = CAPS["points"]):
    a = np.asarray(a)
    if len(a) <= n:
        return a
    return a[np.linspace(0, len(a) - 1, n).astype(int)]


class OptionsLabApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/optionslab/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/optionslab/" + n: self._route(n) for n in ("surface", "rough", "volstrat", "hedging", "modelrisk", "validation")}

    # ------------------------------------------------------------------------------------------------------------------ plumbing
    def _route(self, name: str):
        run = getattr(self, "_run_" + name)
        est = getattr(self, "_est_" + name, None)

        def route(body):
            try:
                if not isinstance(body, dict):
                    raise ApiError(f"/api/optionslab/{name} takes a JSON object")
                if est is None:
                    return run(body)
                seconds = est(body)
                if seconds > JOB_SECONDS:
                    raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): reduce paths, steps, bootstraps, expiries or days")
                if seconds <= SYNC_SECONDS:
                    return run(body)
                self._validate_before_job(name, body, run, est)
                return self.app.submit_task(f"options lab: {name} (~{seconds:.0f} s)", lambda progress: run(body))
            except ApiError:
                raise
            except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError, MemoryError, FloatingPointError, ImportError) as error:
                raise ApiError(str(error)) from None
        return route

    # Size settings replaced by their smallest valid values for the submission-time check of a request that will run as a job (route -> kind -> settings).
    SHRINK = {"surface": {"svi": {"n_starts": 1, "n_points": 9}, "essvi": {"n_pairs": 200}}, "rough": {"rbergomi": {"n_steps": 10, "n_paths": 1000}, "rough_heston": {"n_steps": 20, "n_u": 40}},
              "volstrat": {"signals": {"market_days": 120}, "dispersion": {"n_worlds": 2, "n_days": 300}, "heston_swaps": {"n_paths": 0}, "crossasset": {"n_boot": 0, "n_obs": 300}},
              "hedging": {"dynamic": {"n_paths": 200, "steps": 2}, "costs": {"n_paths": 500, "steps": 2}, "rl": {"n_dates": 3, "n_nodes": 15, "n_rounds": 20, "batch": 500}, "deep": {"iterations": 10, "batch": 256, "steps": 5}},
              "modelrisk": {"stability": {"n_boot": 0, "n_starts": 0}}}
    DEFAULT_KIND = {"surface": "svi", "rough": "rbergomi", "volstrat": "heston_swaps", "hedging": "dynamic", "modelrisk": "stability"}

    def _validate_before_job(self, name: str, body: dict, run, est) -> None:
        """A request long enough to run as a background job must not discover an invalid setting minutes later inside the job: the same request is run once with every SIZE setting at its smallest valid
        value (when that is quick) so that every other setting goes through the real validation, and an ``ApiError`` from it is a 400 at submission. Anything that is not an ``ApiError`` (an engine failing
        on a tiny size, say) is ignored here: the job reports it."""
        kind = body.get("kind", self.DEFAULT_KIND.get(name))
        shrink = self.SHRINK.get(name, {}).get(kind) if isinstance(kind, str) else None
        if shrink is None:
            return
        small = {**body, **shrink}
        if name == "surface" and kind == "essvi" and isinstance(body.get("expiries"), list) and len(body["expiries"]) > 2:
            small["expiries"] = body["expiries"][:2]
        if name == "volstrat" and kind == "signals" and isinstance(body.get("backtest"), bool):
            small["backtest"] = False
        try:
            if est(small) > SYNC_SECONDS:
                return
            run(small)
        except ApiError:
            raise
        except Exception:                                                         # noqa: BLE001
            return

    @staticmethod
    def _env(kind: str, data: dict, source: str, warnings=None, notes=None) -> dict:
        return clean(common.envelope(kind, data, {"result": source}, warnings, None, notes))

    def catalog(self, query=None) -> dict:
        try:
            tickers = sorted(str(c) for c in self.app.builder.default_bundle().prices.columns)
        except Exception:
            tickers = []
        data = {"rows": [{"id": i, "label": l, "provenance": p, "where": w} for i, l, p, w in ROWS], "references": REFERENCES, "limitations": LIMITATIONS, "platform_tickers": tickers, "limits": {**CAPS, "sync_seconds": SYNC_SECONDS,
                "job_seconds": JOB_SECONDS}, "vogt_example": VOGT, "models": ["merton", "kou", "vg", "nig", "heston"]}
        return self._env("optionslab_catalog", data, "platform", None, ["Option-based results use a seeded synthetic market or numbers you type; underlying-only results can use the platform's bundled daily prices."])

    # ================================================================================================================ surface
    SURFACE_KEYS = {"kind", "source", "a", "b", "rho", "m", "s", "T", "n_points", "k_max", "noise", "seed", "n_starts", "expiries", "theta_scale", "eta", "gamma", "k", "iv", "n_space", "n_time", "n_pairs", "strike_step"}

    def _est_surface(self, body: dict) -> float:
        _only(body, self.SURFACE_KEYS, "/api/optionslab/surface")
        kind = _choice(body, "kind", ("svi", "essvi", "diagnose", "localvol", "density"), "svi")
        if kind == "svi":
            return 2.0 + 1.0 * _num(body, "n_starts", 3, 1, 8, integer=True)
        if kind == "essvi":
            exp = _vec(body, "expiries", 2, CAPS["expiries"], positive=True, default=[0.1, 0.25, 0.5, 1.0])
            if sorted(exp) != exp or len(set(exp)) != len(exp):
                raise ApiError("expiries must be increasing")
            pairs = _num(body, "n_pairs", 1500, 200, 5000, integer=True)
            return 0.5 + 0.2 * len(exp) + 3e-4 * pairs                    # measured 0.6 s (2 expiries) to 2.5 s (8 expiries, 5000 pairs); the estimate is about 1.5 times the measurement
        if kind == "localvol":
            return 0.3 + 4e-6 * _num(body, "n_space", 701, 101, CAPS["pde_space"], integer=True) * _num(body, "n_time", 200, 20, CAPS["pde_time"], integer=True)
        return 0.5

    def _svi_params(self, body: dict) -> tuple:
        src = _choice(body, "source", ("simulated", "vogt"), "simulated")
        if src == "vogt":
            return tuple(VOGT[k] for k in ("a", "b", "rho", "m", "s")), 1.0, "Gatheral-Jacquier Example 3.1 (Axel Vogt): a smile with a NEGATIVE density, as published"
        p = (_num(body, "a", 0.02, -1.0, 5.0), _num(body, "b", 0.08, 1e-4, 1.98), _num(body, "rho", -0.5, -0.99, 0.99), _num(body, "m", 0.0, -2.0, 2.0), _num(body, "s", 0.25, 1e-3, 3.0))
        return p, _num(body, "T", 0.5, 0.01, 10.0), "a simulated SVI smile with the parameters you gave"

    def _run_surface(self, body: dict) -> dict:
        _only(body, self.SURFACE_KEYS, "/api/optionslab/surface")
        kind = _choice(body, "kind", ("svi", "essvi", "diagnose", "localvol", "density"), "svi")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "svi":
            if _choice(body, "source", ("simulated", "vogt", "user"), "simulated") == "user":
                k = np.array(_vec(body, "k", 5, 200)); iv = np.array(_vec(body, "iv", 5, 200, positive=True)); T = _num(body, "T", 0.5, 0.01, 10.0)
                if len(k) != len(iv):
                    raise ApiError("k and iv must have the same length")
                desc, src = f"your {len(k)} quotes", "user_file"
            else:
                p, T, desc = self._svi_params(body)
                n = _num(body, "n_points", 41, 9, 200, integer=True)
                kmax = _num(body, "k_max", 1.5, 0.2, 3.0)
                k = np.linspace(-kmax, kmax, n)
                rng = np.random.default_rng(seed)
                iv = np.sqrt(np.maximum(svi_total_variance(k, *p), 1e-8) / T) + _num(body, "noise", 0.0, 0.0, 0.05) * rng.standard_normal(n)
                iv = np.maximum(iv, 1e-3)
                src = "simulated"
            n_starts = _num(body, "n_starts", 3, 1, 8, integer=True)
            fit = arbfree.fit_svi_arbfree(k, iv, T, n_starts=n_starts, seed=seed)
            old = fit_svi_slice(k, iv, T, n_starts=6, seed=seed)
            kk = np.linspace(k.min() - 0.5, k.max() + 0.5, 241)
            data = {"view": "svi", "description": desc, "T": T, "market": {"k": k, "iv": iv}, "grid": kk, "constrained": {"params": dict(zip(("a", "b", "rho", "m", "s"), fit.slice.params)), "rmse_vol": fit.rmse_vol, "iv": np.sqrt(np.maximum(fit.slice.w(kk), 1e-12) / T),
                    "g": svi_butterfly_density(kk, *fit.slice.params), "constraints_met": fit.constraints_met, "active": fit.active, "diagnostics": fit.diagnostics},
                    "penalty_fit": {"params": dict(zip(("a", "b", "rho", "m", "s"), old.params)), "rmse_vol": old.rmse, "iv": np.sqrt(np.maximum(old.w(kk), 1e-12) / T), "g": svi_butterfly_density(kk, *old.params), "min_g_dense": fit.unconstrained_min_g},
                    "reading": "A negative g means a negative risk-neutral density: butterfly arbitrage. The constrained fit trades a little fit error for g >= 0 on a grid four times denser than the solver's."}
            return self._env("optionslab_surface", data, src, ["g is checked on a finite grid: a violation between grid points or outside it is not seen"] + ([] if fit.constraints_met else ["the constrained fit did NOT meet all constraints: do not use it as arbitrage-free"]))
        if kind == "essvi":
            exp = _vec(body, "expiries", 2, CAPS["expiries"], positive=True, default=[0.1, 0.25, 0.5, 1.0])
            if sorted(exp) != exp or len(set(exp)) != len(exp):
                raise ApiError("expiries must be increasing")
            rho, eta, gamma = _num(body, "rho", -0.6, -0.95, 0.95), _num(body, "eta", 0.9, 0.05, 3.0), _num(body, "gamma", 0.45, 0.05, 0.95)
            scale = _num(body, "theta_scale", 0.2, 0.01, 1.0)
            noise = _num(body, "noise", 0.002, 0.0, 0.05)
            rng = np.random.default_rng(seed)
            qs = []
            for T in exp:
                th = scale * T ** 0.9
                kk = np.linspace(-0.7, 0.7, 29) * math.sqrt(T / 0.25)
                qs.append({"T": T, "k": kk, "iv": np.sqrt(ssvi_total_variance(kk, th, rho, eta, gamma) / T) + noise * rng.standard_normal(len(kk))})
            res = arbfree.fit_essvi(qs, seed=seed)
            check = arbfree.check_essvi_conditions_numerically(_num(body, "n_pairs", 1500, 200, 5000, integer=True), seed)
            kg = np.linspace(-1.5, 1.5, 61)
            data = {"view": "essvi", "description": f"SIMULATED SSVI world rho {rho}, eta {eta}, gamma {gamma}, noise {noise}", "params": res["params"], "rmse_vol_per_slice": res["rmse_vol_per_slice"], "conditions": res["conditions"], "infeasible_expiries": res["infeasible_expiries"],
                    "diagnosis": {k: v for k, v in res["diagnosis"].items() if k != "per_expiry"}, "per_expiry": res["diagnosis"]["per_expiry"], "grid": kg,
                    "slices": [{"T": T, "w": res["surface"].w(kg, T), "market_w": [None]} for T in exp], "condition_check": check}
            return self._env("optionslab_surface", data, "simulated", ["interpolation between slices is linear in total variance: no theorem is claimed, the diagnostics check the grid"])
        if kind in ("diagnose", "localvol", "density"):
            rho, eta, gamma = _num(body, "rho", -0.6, -0.99, 0.99), _num(body, "eta", 0.8, 0.05, 5.0), _num(body, "gamma", 0.5, -1.5, 0.99)
            scale = _num(body, "theta_scale", 0.2, 0.001, 2.0)
            if kind == "diagnose":
                exp = _vec(body, "expiries", 1, CAPS["expiries"], positive=True, default=[0.1, 0.25, 0.5, 1.0])
                if sorted(exp) != exp:
                    raise ApiError("expiries must be increasing")
                th = np.array([scale * T for T in exp])
                w = lambda k, T: ssvi_total_variance(k, scale * T, rho, eta, gamma)       # noqa: E731
                diag = arbfree.diagnose_surface(exp, w, np.linspace(-1.5, 1.5, 241))
                phi = lambda x: eta / (np.asarray(x, float) ** gamma * (1 + np.asarray(x, float)) ** (1 - gamma))      # noqa: E731
                thm = arbfree.ssvi_calendar_theorem(th, rho, phi)
                from ..derivatives.surface import ssvi_arbitrage_free
                old = ssvi_arbitrage_free(th, rho, eta, gamma)
                data = {"view": "diagnose", "description": f"SSVI surface with theta(T) = {scale} T, rho {rho}, eta {eta}, gamma {gamma} (the numbers you typed)", "diagnosis": diag, "theorem_4_1": thm,
                        "sufficient_butterfly": {"theta_phi_1_plus_abs_rho": [float(t * phi(t) * (1 + abs(rho))) for t in th], "theta_phi2_1_plus_abs_rho": [float(t * phi(t) ** 2 * (1 + abs(rho))) for t in th]},
                        "existing_check_surface_py": old, "reading": "The Gatheral-Jacquier theorem (calendar: iff) and the sufficient butterfly conditions are evaluated beside the brute-force diagnosis; the existing surface.ssvi_arbitrage_free omits the upper bound of the calendar theorem."}
                return self._env("optionslab_surface", data, "user_file", ["checked on the grid only; zero rates and dividends"])
            T = _num(body, "T", 0.5, 0.02, 5.0)
            w = lambda k, TT: ssvi_total_variance(k, scale * TT, rho, eta, gamma)           # noqa: E731
            if kind == "localvol":
                r = arbfree.dupire_forward_pde(w, T, n_space=_num(body, "n_space", 701, 101, CAPS["pde_space"], integer=True), n_time=_num(body, "n_time", 200, 20, CAPS["pde_time"], integer=True))
                yy = np.linspace(-1.0, 1.0, 81)
                from ..derivatives.surface import local_volatility
                data = {"view": "localvol", "description": f"Dupire forward PDE with the local volatility of the SSVI surface (theta = {scale} T, rho {rho}, eta {eta}, gamma {gamma}) at T = {T}", "y": _thin(r["y"]), "pde": _thin(r["pde"]), "black_scholes": _thin(r["bs"]),
                        "max_abs_error": r["max_abs_error"], "n_nan_local_vol": r["n_nan_local_vol"], "local_vol": {"k": yy, "sigma": local_volatility(w, yy, T), "implied": np.sqrt(w(yy, T) / T)},
                        "reading": "Prices are per unit forward; the PDE and the Black-Scholes prices of the surface's own implied volatility must agree (to the grid error shown). NaN local volatility marks butterfly arbitrage."}
                return self._env("optionslab_surface", data, "user_file", ["zero rates and dividends; local volatility by finite differences of the surface"])
            # density
            src_p = (rho, eta, gamma)
            kgrid = np.linspace(-3.0, 3.0, 1201)
            if _choice(body, "source", ("ssvi", "vogt"), "ssvi") == "vogt":
                wv = lambda k, TT: svi_total_variance(k, *[VOGT[x] for x in ("a", "b", "rho", "m", "s")]) * TT           # noqa: E731
                Tv = 1.0
            else:
                wv, Tv = w, T
            d = risk_neutral_density(wv, Tv, kgrid)
            Kf = np.exp(np.linspace(-1.2, 1.2, 241))
            step = _num(body, "strike_step", 0.0, 0.0, 0.2)
            noise = _num(body, "noise", 0.0, 0.0, 0.01)
            calls = arbfree.forward_call(np.log(Kf), wv(np.log(Kf), Tv))
            calls = calls + noise * np.random.default_rng(seed).standard_normal(len(calls))
            bl = arbfree.breeden_litzenberger(Kf, calls, 1.0)
            dk = d.to_numpy()
            data = {"view": "density", "description": "risk-neutral density of ln(S_T/F)", "k": _thin(kgrid), "surface_density": _thin(dk), "mass": float(np.trapezoid(dk, kgrid)), "forward_mean": float(np.trapezoid(np.exp(kgrid) * dk, kgrid)),
                    "min_density": float(dk.min()), "n_negative": int(np.sum(dk < -1e-9)), "breeden_litzenberger": {"strikes": bl["strikes"], "density": bl["density"], "n_negative": bl["n_negative"], "min_density": bl["min_density"], "mass": bl["mass"],
                    "mean": bl["mean"], "noise": noise}, "reading": "The surface density integrates to one with mean forward when the slice is free of butterfly arbitrage; a Breeden-Litzenberger second difference of NOISY quotes shows negative 'probabilities'."}
            return self._env("optionslab_surface", data, "simulated", ["a density from raw noisy quotes is not a probability: extract it from a smoothed arbitrage-free surface"])
        raise ApiError("unknown kind")

    # =================================================================================================================== rough
    ROUGH_KEYS = {"kind", "H", "eta", "rho", "xi0", "T", "n_steps", "n_paths", "seed", "k", "v0", "lam", "theta", "nu", "n_u", "u_max", "compare_heston", "expiries", "total_variance", "source", "kappa",
                  "alpha", "ticker", "window", "noise", "n", "skew_term", "theta_scale", "eta_s", "gamma_s", "xi", "n_boot", "lags", "step"}

    def _est_rough(self, body: dict) -> float:
        _only(body, self.ROUGH_KEYS, "/api/optionslab/rough")
        kind = _choice(body, "kind", ("forward_variance", "rbergomi", "rough_heston", "vol_of_vol", "hurst"), "rbergomi")
        if kind == "rbergomi":
            n, p = _num(body, "n_steps", 100, 10, CAPS["steps_rb"], integer=True), _num(body, "n_paths", 50_000, 1000, CAPS["paths_rb"], integer=True)
            return 0.4 + 2.5e-7 * n * p + 0.4 * (n / 100.0) ** 3
        if kind == "rough_heston":
            n, nu = _num(body, "n_steps", 200, 20, CAPS["steps_rh"], integer=True), _num(body, "n_u", 160, 40, CAPS["u_nodes"], integer=True)
            return 0.05 + 2.2e-8 * n * n * nu * (2 if body.get("compare_heston") else 1)
        return 0.5

    def _run_rough(self, body: dict) -> dict:
        _only(body, self.ROUGH_KEYS, "/api/optionslab/rough")
        kind = _choice(body, "kind", ("forward_variance", "rbergomi", "rough_heston", "vol_of_vol", "hurst"), "rbergomi")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "forward_variance":
            src = _choice(body, "source", ("ssvi", "user"), "ssvi")
            if src == "user":
                T = _vec(body, "expiries", 2, CAPS["expiries"] * 2, positive=True)
                W = _vec(body, "total_variance", 2, CAPS["expiries"] * 2, positive=True)
                if len(T) != len(W):
                    raise ApiError("expiries and total_variance must have the same length")
                origin = "user_file"
            else:
                T = _vec(body, "expiries", 2, CAPS["expiries"], positive=True, default=[0.1, 0.25, 0.5, 1.0, 2.0])
                rho, eta, gamma = _num(body, "rho", -0.6, -0.95, 0.95), _num(body, "eta_s", 0.8, 0.05, 3.0), _num(body, "gamma_s", 0.5, 0.05, 0.95)
                scale = _num(body, "theta_scale", 0.04, 0.001, 1.0)
                shape = _num(body, "alpha", 1.0, 0.3, 2.0)                                        # theta(T) = scale T^alpha: alpha < 1 concave (falling forward variance), alpha > 1 convex
                W = [roughvol.model_free_total_variance(lambda k, t, T0=T0: ssvi_total_variance(k, scale * T0 ** shape, rho, eta, gamma) + 0 * np.asarray(k, float), T0)["total_variance"] for T0 in T]
                origin = "simulated"
            if sorted(T) != list(T):
                raise ApiError("expiries must be increasing")
            c = roughvol.forward_variance_curve(T, W)
            tt = np.linspace(min(T) * 0.1, max(T), 120)
            data = {"view": "forward_variance", "expiries": T, "total_variance": W, "fair_variance_strike": [w / t for w, t in zip(W, T)], "t": tt, "xi0": c["xi0"](tt), "forward_between_expiries": c["forward_between_expiries"],
                    "negative_intervals": c["negative_intervals"], "repaired": c["repaired"], "reading": "xi_0(t) = d/dT of the model-free total variance; a negative forward variance between two expiries is calendar arbitrage in the quotes (the curve shown is then repaired by a running maximum)."}
            return self._env("optionslab_rough", data, origin, ["model-free total variance by replication on the surface, a lower bound if the strike range truncates the wings"] + (["negative forward variance: calendar arbitrage in the input"] if c["negative_intervals"] else []))
        if kind == "rbergomi":
            H, eta, rho, xi0 = _num(body, "H", 0.1, 0.02, 0.95), _num(body, "eta", 1.5, 0.0, 5.0), _num(body, "rho", -0.7, -0.99, 0.99), _num(body, "xi0", 0.04, 1e-4, 4.0)
            T = _num(body, "T", 0.5, 0.02, 3.0)
            n_steps, n_paths = _num(body, "n_steps", 100, 10, CAPS["steps_rb"], integer=True), _num(body, "n_paths", 50_000, 1000, CAPS["paths_rb"], integer=True)
            ks = _vec(body, "k", 1, 25, default=[-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2])
            rb = roughvol.RoughBergomi(H, eta, rho, xi0)
            sim = rb.simulate(T, n_steps, n_paths, seed)
            r = rb.price_from(sim, n_steps, [math.exp(x) for x in ks])
            data = {"view": "rbergomi", "description": f"SIMULATED rough Bergomi, H {H}, eta {eta}, rho {rho}, xi0 {xi0}, T {T}: {n_paths:,} paths, {n_steps} dates (exact Gaussian simulation, conditional Monte Carlo)", "k": ks, "iv": r["iv"], "iv_se": r["iv_se"], "price": r["price"], "price_se": r["se"],
                    "mean_V_check": {"t": _thin(sim["grid"], 60), "mean": _thin(sim["mean_V"], 60), "xi0": _thin(sim["xi0"], 60)}}
            if _bool(body, "skew_term", True):
                idx = [i for i in (n_steps // 10, n_steps // 5, 2 * n_steps // 5, 3 * n_steps // 5, 4 * n_steps // 5, n_steps) if i >= 1]
                data["skew_term_structure"] = roughvol.atm_skew_term_structure(sim, rb, idx) | {"theory_slope": H - 0.5}
            return self._env("optionslab_rough", data, "simulated", ["prices carry Monte Carlo error (shown); the time discretisation bias is not quantified"])
        if kind == "rough_heston":
            v0, lam, theta, nu, rho = _num(body, "v0", 0.04, 1e-4, 2.0), _num(body, "lam", 1.5, 0.0, 20.0), _num(body, "theta", 0.05, 1e-4, 2.0), _num(body, "nu", 0.4, 0.02, 3.0), _num(body, "rho", -0.7, -0.99, 0.99)
            H, T = _num(body, "H", 0.1, 0.02, 0.5), _num(body, "T", 0.5, 0.05, 3.0)
            n_steps, n_u = _num(body, "n_steps", 200, 20, CAPS["steps_rh"], integer=True), _num(body, "n_u", 160, 40, CAPS["u_nodes"], integer=True)
            ks = _vec(body, "k", 3, 41, default=list(np.linspace(-0.3, 0.3, 13)))
            rh = roughvol.RoughHeston(v0, lam, theta, nu, rho, H)
            K = np.exp(np.array(ks))
            iv = rh.implied_vols(K, T, n_steps=n_steps, n_u=n_u, u_max=_num(body, "u_max", 120.0, 20.0, 400.0))
            data = {"view": "rough_heston", "description": f"SIMULATED-model prices (Fourier) of rough Heston: H {H}, nu {nu}, rho {rho}, v0 {v0}, lam {lam}, theta {theta}, T {T}", "k": ks, "iv": iv, "mean_variance": {"t": np.linspace(0, T, 60), "m": rh.mean_variance(np.linspace(0, T, 60))},
                    "n_steps": n_steps}
            if _bool(body, "compare_heston", True):
                he = levy.Heston(v0=v0, kappa=max(lam, 0.05), theta=theta, xi=nu, rho=rho)
                from ..derivatives import fourier
                data["heston_iv"] = fourier.implied_vols(he, 1.0, K, T)
                data["heston_note"] = "Heston with the same parameters (the H = 1/2 model): the rough smile is steeper at short maturities"
            return self._env("optionslab_rough", data, "simulated", ["explicit fractional Adams scheme: refused when unstable at the frequencies needed; no published benchmark reproduced"])
        if kind == "vol_of_vol":
            src = _choice(body, "source", ("heston_smile", "platform", "simulated_ou", "user"), "heston_smile")
            if src == "user":
                k = _vec(body, "k", 5, 100)
                iv = _vec(body, "iv", 5, 100, positive=True)
                if len(k) != len(iv):
                    raise ApiError("k and iv must have the same length")
                r = roughvol.vol_of_vol_from_smile(k, iv)
                return self._env("optionslab_rough", {"view": "vol_of_vol_implied", "result": r, "description": "your short-maturity smile"}, "user_file", ["only meaningful for short maturities; model-dependent"])
            if src == "heston_smile":
                v0, kappa, theta, xi, rho = _num(body, "v0", 0.04, 1e-3, 1.0), _num(body, "kappa", 2.0, 0.1, 20.0), _num(body, "theta", 0.05, 1e-3, 1.0), _num(body, "xi", 0.5, 0.05, 2.0), _num(body, "rho", -0.7, -0.95, 0.95)
                T = _num(body, "T", 0.05, 0.005, 1.0)
                from ..derivatives import fourier
                kk = np.linspace(-0.1, 0.1, 21)
                iv = fourier.implied_vols(levy.Heston(v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho), 1.0, np.exp(kk), T)
                r = roughvol.vol_of_vol_from_smile(kk, iv, window=0.1)
                r["heston_xi_over_2_sqrt_v0"] = xi / (2 * math.sqrt(v0))
                r["skew_small_time_theory"] = rho * xi / (4 * math.sqrt(v0))
                return self._env("optionslab_rough", {"view": "vol_of_vol_implied", "result": r, "k": kk, "iv": iv, "description": f"SIMULATED Heston smile at T = {T}"}, "simulated",
                                 ["the lognormal-SV vol-of-vol that reproduces this Heston smile is below xi/(2 sqrt(v0)): model dependence"])
            window = _num(body, "window", 21, 5, 63, integer=True)
            if src == "platform":
                prices = self.app.builder.default_bundle().prices
                tk = str(body.get("ticker", prices.columns[0]))
                if tk not in prices.columns:
                    raise ApiError(f"ticker must be one of {[str(c) for c in prices.columns]}")
                ret = np.log(prices[tk]).diff().dropna().to_numpy()
                origin, desc = "platform", f"HISTORICAL daily returns of {tk} ({len(ret)} days, bundled prices): realised variance from squared daily returns"
            else:
                nu_true = _num(body, "nu", 1.2, 0.1, 4.0)
                n = _num(body, "n", 252 * 40, 2000, 20000, integer=True)
                rng = np.random.default_rng(seed)
                x = np.zeros(n)
                for t in range(1, n):
                    x[t] = x[t - 1] * (1 - 4.0 / 252) + nu_true * math.sqrt(1 / 252) * rng.standard_normal()
                ret = 0.01 * np.exp(x) * rng.standard_normal(n)
                origin, desc = "simulated", f"SIMULATED lognormal-volatility returns with true vol-of-vol of the log variance 2 x {nu_true} = {2 * nu_true:.2f}"
            rv = np.convolve(ret ** 2, np.ones(window) / window, mode="valid")
            rv = rv[rv > 0]
            est = roughvol.realised_vol_of_vol(rv, window, n_boot=_num(body, "n_boot", 100, 0, 300, integer=True), seed=seed)
            h = roughvol.estimate_hurst(0.5 * np.log(rv[::1]))
            return self._env("optionslab_rough", {"view": "vol_of_vol_realised", "description": desc, "result": est, "hurst_of_daily_proxy": h, "window": window,
                             "reading": "The vol-of-vol is that of log realised variance (annualised), corrected for the sampling noise of squared returns and the window smoothing. The Hurst estimate of this noisy proxy is biased towards 0: it is NOT evidence of rough volatility."},
                             origin, ["a daily realised-variance proxy is noisy; roughness estimates from it are biased towards zero"] + (["historical bundled prices: realised measures only"] if origin == "platform" else []))
        # hurst
        H = _num(body, "H", 0.1, 0.02, 0.95)
        n = _num(body, "n", 1500, 200, 3000, integer=True)
        noise = _num(body, "noise", 0.0, 0.0, 5.0)
        x = roughvol.simulate_fbm(H, n, seed)
        rng = np.random.default_rng(seed + 1)
        clean_est = roughvol.estimate_hurst(x)
        noisy_est = roughvol.estimate_hurst(x + noise * rng.standard_normal(len(x)))
        return self._env("optionslab_rough", {"view": "hurst", "description": f"SIMULATED exact fractional Brownian motion, H = {H}", "true_H": H, "clean": clean_est, "noisy": noisy_est, "noise": noise,
                         "reading": "With measurement noise the estimate is pulled towards 0: the known artefact."}, "simulated", ["exact Cholesky simulation of fBm"])

    # ================================================================================================================ volstrat
    VOL_KEYS = {"kind", "T", "v0", "kappa", "theta", "xi", "n_paths", "seed", "source", "sigma", "F", "r", "lo", "hi", "n_strikes", "strikes", "prices", "t", "realised_var", "forward_var", "strike_var", "notional",
                "premium", "n_days", "horizon", "n_boot", "market_days", "every", "backtest", "n_worlds", "n_assets", "corr_premium", "cost", "tickers", "window", "max_lag", "p", "H", "pair", "true_corr", "n_obs",
                "lam", "mu_j", "sigma_j"}

    def _est_volstrat(self, body: dict) -> float:
        _only(body, self.VOL_KEYS, "/api/optionslab/volstrat")
        kind = _choice(body, "kind", ("heston_swaps", "replication", "swap_value", "vrp", "signals", "dispersion", "crossasset"), "heston_swaps")
        if kind == "signals":
            days, every = _num(body, "market_days", 200, 120, CAPS["market_days"], integer=True), _num(body, "every", 2, 2, 10, integer=True)
            n = days / every
            return 1.0 + 0.07 * n + (0.35 * n if _bool(body, "backtest", False) else 0.0)
        if kind == "dispersion":
            return 0.2 + 0.25 * _num(body, "n_worlds", 8, 2, CAPS["worlds"], integer=True) * _num(body, "n_days", 1050, 300, 2000, integer=True) / 1050.0
        if kind == "heston_swaps":
            return 0.3 + 4e-4 * _num(body, "n_paths", 0, 0, CAPS["mc_swap"], integer=True) / 100.0
        if kind == "crossasset":
            return self._est_crossasset(body)
        return 0.5

    def _est_crossasset(self, body: dict) -> float:
        """The cost is the bootstrap: each of ``n_boot`` replications re-simulates the VAR(p) recursion through the whole sample in Python and refits it, so it grows with the sample length and with
        ``p`` (CPU time per replication, least-squares fit to 10 runs of n_boot 60-300, p 1-5, n_obs 500-5000 under Python 3.13 / numpy 2.5 / scipy 1.18, one thread: 0.70 ms + n (1.39 + 0.73 p) us; the estimate uses 1.3 ms + n (2.5 + 1.3 p) us, a 1.8x margin on the fit because the same run measured 1.7x slower in CPU time on a loaded machine (8.2 s quiet, 13.9 s at load 5): estimate/measured is 1.8 on a quiet core and stays above 1 up to that slowdown). All the settings are validated here, before a job is submitted."""
        src = _choice(body, "source", ("platform", "simulated"), "platform")
        W = _num(body, "window", 21, 5, 63, integer=True)
        p = _num(body, "p", 1, 1, 5, integer=True)
        _num(body, "H", 10, 2, 30, integer=True)
        _num(body, "max_lag", 10, 2, 30, integer=True)
        n_boot = _num(body, "n_boot", 0, 0, 300, integer=True)
        if src == "simulated":
            n = _num(body, "n_obs", 1500, 300, 5000, integer=True) - W
        else:
            tk = body.get("tickers")
            if tk is not None and (not isinstance(tk, list) or not 2 <= len(tk) <= CAPS["assets"]):
                raise ApiError(f"tickers must be 2 to {CAPS['assets']} different names")
            try:
                n = len(self.app.builder.default_bundle().prices) - 1 - W
            except Exception:
                n = 2500
        n = max(n, 0)
        return 0.5 + n_boot * (1.3e-3 + n * (2.5 + 1.3 * p) * 1e-6)

    def _run_volstrat(self, body: dict) -> dict:
        _only(body, self.VOL_KEYS, "/api/optionslab/volstrat")
        kind = _choice(body, "kind", ("heston_swaps", "replication", "swap_value", "vrp", "signals", "dispersion", "crossasset"), "heston_swaps")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "heston_swaps":
            return self._heston_swaps(body, seed)
        if kind == "swap_value":
            T = _num(body, "T", 1.0, 0.02, 10.0)
            t = _num(body, "t", 0.5 * T, 0.0, T)
            strike = _num(body, "strike_var", 0.045, 1e-6, 10.0)
            val = volstrat.variance_swap_value(t, T, _num(body, "realised_var", 0.04, 0.0, 10.0), _num(body, "forward_var", 0.05, 0.0, 10.0), strike, _num(body, "notional", 1.0, 1e-9, 1e12), _num(body, "r", 0.0, -0.1, 0.5))
            return self._env("optionslab_volstrat", {"view": "swap_value", "value": val, "variance_notional_per_unit_vega": volstrat.vega_to_variance_notional(1.0, math.sqrt(strike)), "description": "mark-to-market of a seasoned variance swap from the numbers you typed"},
                             "user_file", [])
        if kind == "replication":
            return self._replication(body)
        if kind == "vrp":
            return self._vrp(body, seed)
        if kind == "signals":
            return self._signals(body, seed)
        if kind == "dispersion":
            res = volstrat.dispersion_study(_num(body, "n_worlds", 8, 2, CAPS["worlds"], integer=True), _num(body, "n_assets", 10, 3, 30, integer=True), _num(body, "n_days", 1050, 300, 2000, integer=True),
                                            _num(body, "corr_premium", 0.1, 0.0, 0.5), _num(body, "cost", 0.5, 0.0, 5.0), _num(body, "true_corr", 0.35, 0.05, 0.9), seed)
            return self._env("optionslab_volstrat", {"view": "dispersion", "result": res, "reading": "Long single-name variance, short index variance in vega-neutral proportions, constant realised correlation. With no implied-correlation premium the strategy has no edge before costs; with a premium it earns about the premium's worth. The premium is an INPUT of the simulation."},
                             "simulated", ["variance-swap payoffs on simulated returns; the platform holds no single-stock option data"])
        return self._crossasset(body, seed)

    def _heston_swaps(self, body: dict, seed: int) -> dict:
        T, v0, ka, th, xi = _num(body, "T", 0.5, 0.02, 5.0), _num(body, "v0", 0.04, 1e-4, 2.0), _num(body, "kappa", 2.0, 0.05, 30.0), _num(body, "theta", 0.05, 1e-4, 2.0), _num(body, "xi", 0.6, 0.05, 3.0)
        kvar = volstrat.heston_variance_swap_strike(T, v0, ka, th)
        vol = volstrat.heston_volatility_swap_strike(T, v0, ka, th, xi)
        data = {"view": "heston_swaps", "description": f"closed forms for Heston v0 {v0}, kappa {ka}, theta {th}, xi {xi}, T {T}", "variance_strike": kvar, "variance_strike_vol": math.sqrt(kvar), **vol,
                "xi_grid": [{"xi": x, "convexity_gap": volstrat.heston_volatility_swap_strike(T, v0, ka, th, x)["convexity_gap"]} for x in (0.05, 0.2, 0.4, 0.6, 1.0, 1.5)]}
        n = _num(body, "n_paths", 0, 0, CAPS["mc_swap"], integer=True)
        if n:
            rng = np.random.default_rng(seed)
            m = 100
            dt = T / m
            d, c = 4 * ka * th / xi ** 2, xi ** 2 * (1 - math.exp(-ka * dt)) / (4 * ka)
            v = np.full(n, v0)
            integral = np.zeros(n)
            for _ in range(m):
                vn = c * rng.noncentral_chisquare(d, v * math.exp(-ka * dt) / c)
                integral += 0.5 * (v + vn) * dt
                v = vn
            rv = integral / T
            data["monte_carlo"] = {"n_paths": n, "variance_strike": float(rv.mean()), "volatility_strike": float(np.sqrt(rv).mean()), "volatility_strike_se": float(np.sqrt(rv).std(ddof=1) / math.sqrt(n)), "seed": seed,
                                   "note": "exact CIR transitions (non-central chi-square), trapezoid integral of the variance on 100 dates"}
        return self._env("optionslab_volstrat", data, "simulated", ["model-based strikes: they say what the model implies, not what the market quotes"])

    def _replication(self, body: dict) -> dict:
        from ..derivatives import fourier
        from ..derivatives.pricing import bsm_price
        from ..derivatives.surface import variance_swap_strike
        src = _choice(body, "source", ("flat_bs", "merton", "user"), "flat_bs")
        F, T, r = _num(body, "F", 100.0, 0.01, 1e6), _num(body, "T", 0.5, 0.02, 5.0), _num(body, "r", 0.02, -0.05, 0.3)
        if src == "user":
            K = np.array(_vec(body, "strikes", 5, 400, positive=True))
            Q = np.array(_vec(body, "prices", 5, 400, nonneg=True))
            if len(K) != len(Q):
                raise ApiError("strikes and prices must have the same length")
            truth, origin = None, "user_file"
        else:
            lo, hi = _num(body, "lo", 0.3, 0.02, 0.95), _num(body, "hi", 3.0, 1.05, 20.0)
            K = np.linspace(F * lo, F * hi, _num(body, "n_strikes", 200, 20, 400, integer=True))
            if src == "flat_bs":
                sig = _num(body, "sigma", 0.25, 0.02, 2.0)
                call = bsm_price(F * math.exp(-r * T), K, T, r, 0.0, sig, True)
                put = bsm_price(F * math.exp(-r * T), K, T, r, 0.0, sig, False)
                truth = sig ** 2
            else:
                mer = levy.Merton(sigma=_num(body, "sigma", 0.15, 0.02, 1.0), lam=_num(body, "lam", 0.6, 0.0, 5.0), mu_j=_num(body, "mu_j", -0.08, -1.0, 1.0), sigma_j=_num(body, "sigma_j", 0.12, 0.01, 1.0))
                call = fourier.price(mer, F, K, T, r, 0.0, call=True)
                put = fourier.price(mer, F, K, T, r, 0.0, call=False)
                truth = 2.0 * (mer.omega() - mer.cumulants()[0])
            Q = np.where(K < F, put, call)
            origin = "simulated"
        res = volstrat.replication_bracket(F, T, r, K, np.maximum(Q, 0.0))
        data = {"view": "replication", "result": res, "truth": truth, "existing_function": float(variance_swap_strike(F, T, r, K, np.maximum(Q, 0.0))), "fair_vol": math.sqrt(max(res["with_flat_wings"], 0.0)),
                "reading": "strike_variance integrates only the quoted strip and is a lower estimate; with_flat_wings extrapolates each wing at the volatility implied by the outermost option."}
        return self._env("optionslab_volstrat", data, origin, ["the wings beyond the strip contribute a non-negative amount: strike_variance is a lower estimate"])

    def _vrp(self, body: dict, seed: int) -> dict:
        n_days, h = _num(body, "n_days", 1500, 400, CAPS["n_days"], integer=True), _num(body, "horizon", 21, 5, 63, integer=True)
        pi = _num(body, "premium", 0.01, -0.05, 0.1)
        spec = sy.SyntheticMarketSpec()
        und = sy.simulate_underlying(spec, n_days, seed=seed)
        v = und["var"].to_numpy()
        hh = h / 252.0
        ev = spec.theta_p + (v - spec.theta_p) * (1 - math.exp(-spec.kappa_p * hh)) / (spec.kappa_p * hh)
        jump_var = spec.jump_intensity * (spec.jump_mean ** 2 + spec.jump_std ** 2)
        implied = pd.Series(ev + jump_var + pi, index=und.index)
        mt = min(250, n_days // 3)
        est = volstrat.vrp_estimates(implied, und["spot"], h, n_boot=_num(body, "n_boot", 100, 0, 300, integer=True), block=h, seed=seed, min_train=mt)
        data = {"view": "vrp", "description": f"SIMULATED: spot and variance from the synthetic market model; the implied variance is the exact conditional expectation of the next {h} days' variance plus a premium of {pi} (variance units) put in by construction",
                "true_premium": pi, "estimates": est, "series": {"t": [str(as_timestamp(d).date()) for d in _thin(und.index.to_numpy())], "implied": _thin(implied.to_numpy()), "realised_forward": _thin(volstrat.realised_forward(und["spot"], h).to_numpy()),
                                                                 "har": _thin(volstrat.har_forecast(und["spot"], h, min_train=mt).to_numpy())},
                "reading": "The ex post premium recovers the premium put in; the ex ante premium depends on the forecast model (HAR, refitted on completed windows only). The platform has no implied-variance history of a real market: NOT an estimate of any market's premium."}
        return self._env("optionslab_volstrat", data, "simulated", ["a premium put in by construction is recovered by construction: the check is of the estimators and their standard errors"])

    def _signals(self, body: dict, seed: int) -> dict:
        days, every = _num(body, "market_days", 200, 120, CAPS["market_days"], integer=True), _num(body, "every", 2, 2, 10, integer=True)
        premium = _num(body, "premium", 0.25, 0.0, 1.0)
        m = sy.generate_market(sy.SyntheticMarketSpec(variance_premium=premium), n_days=days, seed=seed, every=every, warm=100)
        sig = volstrat.signal_series(m)
        series = {"t": [str(as_timestamp(d).date()) for d in _thin(sig.index.to_numpy())]}
        for c in ("atm_front", "atm_back", "term_slope", "forward_vol", "rr", "bf"):
            series[c] = _thin(sig[c].to_numpy())
        hor = _num(body, "horizon", 10, 2, 40, integer=True)
        pred = {}
        for name in ("rr", "term_slope", "atm_front"):
            try:
                pred[name] = volstrat.signal_predictiveness(sig[name].dropna(), sig[name].dropna(), hor, min_obs=min(40, max(len(sig) // 4, 10)))
            except ValueError as exc:
                pred[name] = {"error": str(exc)}
        data = {"view": "signals", "description": f"SIMULATED synthetic option market, {days} days, a quote set every {every} days, variance premium {premium} built in, seed {seed}", "series": series, "predictiveness": pred, "horizon_dates": hor,
                "reading": "slope: effect of a one-standard-deviation expanding-window z-score of the signal on the signal's own change over the next dates (HAC t-statistic). The synthetic surface has fixed skew parameters: skew moves only with the variance level."}
        if _bool(body, "backtest", False):
            from ..derivatives.backtest import OptionBacktester
            from ..derivatives.strategies import CalendarSpread, RiskReversal
            bt = OptionBacktester(volstrat.market_chains(m), m.underlying["spot"], 1e6)
            rows = {}
            for label, strat in (("risk_reversal_untimed", RiskReversal()), ("risk_reversal_rr_timed", volstrat.SignalTimed(RiskReversal(), "rr", 0.0, 1, min_obs=30)),
                                 ("calendar_untimed", CalendarSpread()), ("calendar_slope_timed", volstrat.SignalTimed(CalendarSpread(), "term_slope", 0.0, 1, min_obs=30))):
                rows[label] = {k: float(v) for k, v in bt.run(strat).summary().items()}
            data["backtest"] = {"rows": rows, "note": "SIMULATED P&L of the platform's option backtester on the synthetic market (fills at the bid/ask, one-date lag). Costs and the built-in premium drive these numbers: not evidence about a market. Signals use only the quotes shown so far (expanding z-score)."}
        return self._env("optionslab_volstrat", data, "simulated", ["synthetic market with a built-in variance premium and fixed skew parameters"])

    def _crossasset(self, body: dict, seed: int) -> dict:
        src = _choice(body, "source", ("platform", "simulated"), "platform")
        W = _num(body, "window", 21, 5, 63, integer=True)
        if src == "platform":
            prices = self.app.builder.default_bundle().prices
            avail = [str(c) for c in prices.columns]
            tk = body.get("tickers", avail[:4])
            if not isinstance(tk, list) or not 2 <= len(tk) <= CAPS["assets"] or any(not isinstance(t, str) or t not in avail for t in tk) or len(set(tk)) != len(tk):
                raise ApiError(f"tickers must be 2 to {CAPS['assets']} different names from {avail}")
            ret = prices[tk].pct_change().dropna()
            origin, desc = "platform", f"HISTORICAL realised volatility ({W}-day) of {', '.join(tk)} from the bundled daily prices ({len(ret)} days)"
        else:
            n_obs = _num(body, "n_obs", 1500, 300, 5000, integer=True)
            rng = np.random.default_rng(seed)
            A = np.array([[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.05, 0.0, 0.9]])
            x = np.zeros((n_obs, 3))
            for t in range(1, n_obs):
                x[t] = A @ x[t - 1] + 0.1 * rng.standard_normal(3)
            ret = pd.DataFrame(0.01 * np.exp(x) * rng.standard_normal((n_obs, 3)), columns=["A", "B", "C"])
            tk = list(ret.columns)
            origin, desc = "simulated", "SIMULATED three-asset world: log-volatilities follow a VAR(1) with known coefficients (A feeds B, B feeds C, C feeds A weakly)"
        lv = volstrat.vol_panel(ret, W).dropna()
        n_boot = _num(body, "n_boot", 0, 0, 300, integer=True)
        con = volstrat.connectedness(lv, p=_num(body, "p", 1, 1, 5, integer=True), H=_num(body, "H", 10, 2, 30, integer=True), n_boot=n_boot, seed=seed, differences=False)
        pair = body.get("pair", [tk[0], tk[1]])
        if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(t, str) or t not in tk for t in pair) or pair[0] == pair[1]:
            raise ApiError(f"pair must be two different names from {tk}")
        ll = volstrat.lead_lag(lv[pair[0]], lv[pair[1]], _num(body, "max_lag", 10, 2, 30, integer=True), n_boot=n_boot, seed=seed)
        data = {"view": "crossasset", "description": desc, "names": tk, "volatility_correlation_of_changes": lv.diff().dropna().corr().to_numpy(), "connectedness": con, "lead_lag": {"pair": pair, **ll},
                "reading": f"Overlapping {W}-day windows make successive values strongly dependent: the lead-lag correlations are on first differences, the bands from a circular block bootstrap. Connectedness is a forecast-error-variance association, not causation."}
        return self._env("optionslab_volstrat", data, origin, ["volatility proxies from daily returns; overlapping windows"] + (["no implied-volatility series exist on the platform: realised volatility only"] if origin == "platform" else []))

    # ================================================================================================================ hedging
    HEDGE_KEYS = {"kind", "S", "K", "T", "r", "q", "sigma", "call", "cost_bps", "option_cost_bps", "tolerance", "steps", "n_paths", "seed", "levels", "horizon", "kappa", "nu", "rho", "sigma_bar", "hedge1_K", "hedge1_T",
                  "hedge2_K", "hedge2_T", "shocks", "vol_shock_ratio", "risk_aversion", "n_nodes", "n_hold", "n_dates", "n_rounds", "batch", "iterations", "mu", "research_mode"}

    def _est_hedging(self, body: dict) -> float:
        _only(body, self.HEDGE_KEYS, "/api/optionslab/hedging")
        kind = _choice(body, "kind", ("static", "dynamic", "costs", "rl", "deep"), "dynamic")
        if kind == "dynamic":
            return 0.2 + 3e-7 * _num(body, "n_paths", 3000, 200, 20000, integer=True) * _num(body, "steps", 21, 2, 126, integer=True) * 3
        if kind == "costs":
            return 0.2 + 4e-7 * _num(body, "n_paths", 5000, 500, 40000, integer=True) * _num(body, "steps", 21, 2, 252, integer=True) * 4
        if kind == "rl":
            N, nodes, rounds, batch = (_num(body, "n_dates", 8, 3, CAPS["rl_dates"], integer=True), _num(body, "n_nodes", 33, 15, CAPS["rl_nodes"], integer=True), _num(body, "n_rounds", 200, 20, 600, integer=True),
                                       _num(body, "batch", 2000, 500, 8000, integer=True))
            return 0.5 + 1.2 * (N / 6) * (rounds / 300) * (batch / 2000) * (nodes / 25) + 0.01 * N * nodes * nodes / 100
        if kind == "deep":
            self._hedge_policy(body)                                                         # owner decision 1: deep hedging is a complex architecture: formal (default) = benchmarked inline against no hedge and delta, or the explicit exploratory mode
            return 10.0 + 4e-7 * _num(body, "iterations", 40, 10, 120, integer=True) * _num(body, "batch", 1024, 256, 2048, integer=True) * _num(body, "steps", 21, 5, 42, integer=True) * 100
        return 0.3

    def _hedge_policy(self, body: dict) -> None:
        from ..benchmarks import policy as pol

        try:
            pol.gate_inline(self.app.root, "hedging.deep", body, "/api/optionslab/hedging")
        except ValueError as exc:
            raise ApiError(str(exc)) from None

    def _run_hedging(self, body: dict) -> dict:
        _only(body, self.HEDGE_KEYS, "/api/optionslab/hedging")
        kind = _choice(body, "kind", ("static", "dynamic", "costs", "rl", "deep"), "dynamic")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        S, K, T = _num(body, "S", 100.0, 1.0, 1e5), _num(body, "K", 100.0, 1.0, 1e5), _num(body, "T", 0.25, 0.02, 3.0)
        r, q, sigma = _num(body, "r", 0.02, -0.05, 0.3), _num(body, "q", 0.0, 0.0, 0.3), _num(body, "sigma", 0.2, 0.03, 2.0)
        call = _bool(body, "call", True)
        if kind in ("static", "dynamic"):
            return self._hedge_greeks(body, kind, seed, S, K, T, r, q, sigma, call)
        if kind == "costs":
            return self._hedge_costs(body, seed, S, K, T, r, q, sigma, call)
        if kind == "rl":
            res = hedging.rl_hedge(S, K, T, sigma, _num(body, "n_dates", 8, 3, CAPS["rl_dates"], integer=True), _num(body, "n_nodes", 33, 15, CAPS["rl_nodes"], integer=True), _num(body, "n_hold", 9, 3, 21, integer=True),
                                   _num(body, "cost_bps", 20.0, 0.0, 500.0) / 1e4, _num(body, "risk_aversion", 1.0, 0.0, 50.0), _num(body, "mu", 0.0, -1.0, 1.0), _num(body, "n_rounds", 200, 20, 600, integer=True),
                                   _num(body, "batch", 2000, 500, 8000, integer=True), seed, 20000)
            return self._env("optionslab_hedging", {"view": "rl", "result": res, "description": "SIMULATED: a short call on a log-spot grid, mean-variance step reward after proportional costs; the same finite MDP solved by dynamic programming and by tabular Q-learning from samples",
                             "reading": "value_error compares the learner with the exact optimum of the same MDP; 'rules' evaluates each policy on CONTINUOUS GBM paths (a coarse tabular rule against the Black-Scholes delta)."}, "simulated", ["a toy MDP: no claim that RL hedges real markets"])
        return self._hedge_deep(body, seed, S, K, T, r, q, sigma, call)

    def _hedge_greeks(self, body, kind, seed, S, K, T, r, q, sigma, call):
        h1 = {"type": "option", "K": _num(body, "hedge1_K", 100.0, 1.0, 1e5), "T": _num(body, "hedge1_T", 0.5, 0.05, 5.0), "call": True}
        h2 = {"type": "option", "K": _num(body, "hedge2_K", 110.0, 1.0, 1e5), "T": _num(body, "hedge2_T", 1.0, 0.05, 5.0), "call": True}
        if kind == "static":
            shocks = _vec(body, "shocks", 3, 8, positive=True, default=[0.0025, 0.005, 0.01, 0.02])
            if sorted(shocks) != shocks or max(shocks) > 0.3:
                raise ApiError("shocks must be increasing and at most 0.3")
            ratio = _num(body, "vol_shock_ratio", 0.0, 0.0, 3.0)
            res = hedging.static_hedge_errors([{"type": "option", "qty": -1.0, "K": K, "T": T, "call": call}], {"delta": [{"type": "stock"}], "delta_gamma": [{"type": "stock"}, h1], "delta_gamma_vega": [{"type": "stock"}, h1, h2]},
                                              S, r, q, sigma, shocks, ratio)
            return self._env("optionslab_hedging", {"view": "static", "result": res, "description": f"a SOLD option (K {K}, T {T}) hedged statically with shares and options K {h1['K']}/T {h1['T']} and K {h2['K']}/T {h2['T']}; error after a joint shock of the spot and the volatility ({ratio} x shock) by FULL revaluation",
                             "reading": "Slope of the log error against the log shock: 2 for delta, 3 or more for delta-gamma (pure spot shocks); a volatility shock makes the error first order unless vega is hedged."}, "simulated", ["Black-Scholes revaluation; flat implied volatility"])
        levels = body.get("levels", ["delta", "delta_gamma", "delta_gamma_vega"])
        if not isinstance(levels, list) or not levels or any(l not in ("delta", "delta_gamma", "delta_gamma_vega") for l in levels) or len(set(levels)) != len(levels):
            raise ApiError("levels must be a non-empty list of distinct names from delta, delta_gamma, delta_gamma_vega")
        horizon = _num(body, "horizon", 1 / 12, 0.01, 1.0)
        if horizon >= T:
            raise ApiError("horizon must be shorter than the option's expiry T")
        if h1["T"] <= horizon or h2["T"] <= horizon:
            raise ApiError("the hedge options must expire after the horizon")
        rho = _num(body, "rho", -0.6, -0.95, 0.95)
        opt_cost = None if body.get("option_cost_bps") is None else _num(body, "option_cost_bps", 0.0, 0.0, 1000.0)
        res = hedging.dynamic_hedge_study({"K": K, "T": T, "call": call}, [h1, h2], tuple(levels), S, sigma, r, q, horizon, _num(body, "steps", 21, 2, 126, integer=True), _num(body, "n_paths", 3000, 200, 20000, integer=True),
                                          _num(body, "kappa", 3.0, 0.01, 50.0), _num(body, "sigma_bar", sigma, 0.03, 2.0), _num(body, "nu", 0.8, 0.0, 3.0), rho, _num(body, "cost_bps", 0.0, 0.0, 200.0), opt_cost,
                                          _num(body, "tolerance", 0.0, 0.0, 2.0), seed)
        rows = {k: {a: b for a, b in v.items() if a != "pnl"} for k, v in res["levels"].items()}
        hist = {}
        for k, v in res["levels"].items():
            counts, edges = np.histogram(np.clip(v["pnl"], -0.8, 0.8), bins=40, range=(-0.8, 0.8))
            hist[k] = {"edges": edges, "counts": counts}
        data = {"view": "dynamic", "description": f"SIMULATED: a sold {'call' if call else 'put'} (K {K}, T {T}) hedged daily for {horizon:.3f} years; implied volatility is a mean-reverting lognormal state correlated with spot (rho {rho})", "levels": rows, "hist": hist,
                "initial_option_value": res["initial_option_value"], "model": res["model"], "cost_bps": res["cost_bps"], "option_cost_bps": res["option_cost_bps"], "tolerance": res["tolerance"],
                "reading": "Hedging error = final wealth of the self-financing strategy, in units of the option's initial price. The mean is not zero when volatility moves because flat implied-volatility prices are not arbitrage-free with each other: read the spread. Gamma hedging with a long option adds vega risk."}
        return self._env("optionslab_hedging", data, "simulated", ["simulated paths of spot and implied volatility; option prices are Black-Scholes at the state volatility"])

    def _hedge_costs(self, body, seed, S, K, T, r, q, sigma, call):
        from ..derivatives import costs
        steps, n_paths = _num(body, "steps", 21, 2, 252, integer=True), _num(body, "n_paths", 5000, 500, 40000, integer=True)
        cost = _num(body, "cost_bps", 10.0, 0.0, 500.0) / 1e4
        ra = _num(body, "risk_aversion", 1.0, 0.01, 100.0)
        rows = costs.compare_strategies(S, K, T, r, q, sigma, cost, steps, n_paths, call, ra, seed, ("none", "delta", "leland", "band"))
        spots = np.linspace(0.85 * S, 1.15 * S, 61)
        prem = float(costs.bsm_price(S, K, T, r, q, sigma, call))
        delta, half = costs.whalley_wilmott_band(spots, K, T, r, q, sigma, cost, ra / max(prem, 1e-6), call)
        le = costs.leland_number(sigma, T / steps, cost)
        data = {"view": "costs", "description": f"SIMULATED geometric Brownian motion paths; proportional cost {cost * 1e4:.1f} bp of the value traded; {steps} dates", "rows": rows, "leland_number": le,
                "leland_price": costs.leland_price(S, K, T, r, q, sigma, cost, T / steps, call, "sell") if le < 1.0 else None, "bs_price": prem, "band": {"spot": spots, "delta": delta, "half_width": half},
                "reading": "derivatives.costs reused: Leland's adjusted-volatility price, the Whalley-Wilmott no-trade band and simulated delta, Leland and band hedges."}
        return self._env("optionslab_hedging", data, "simulated", ["constant proportional cost; one volatility; geometric Brownian motion"])

    def _hedge_deep(self, body, seed, S, K, T, r, q, sigma, call):
        try:
            from ..derivatives import costs, deep_hedging
        except ImportError as exc:
            raise ApiError(f"deep hedging needs PyTorch: {exc}") from None
        steps = _num(body, "steps", 21, 5, 42, integer=True)
        cost = _num(body, "cost_bps", 20.0, 0.0, 500.0) / 1e4
        iters, batch = _num(body, "iterations", 40, 10, 120, integer=True), _num(body, "batch", 1024, 256, 2048, integer=True)
        prem = float(costs.bsm_price(S, K, T, r, q, sigma, call))
        ra = _num(body, "risk_aversion", 1.0, 0.01, 100.0) / max(prem, 1e-6)
        policy, curve = deep_hedging.train(S, K, T, r, q, sigma, cost, steps, call, ra, prem, iters, batch, seed=seed)
        paths = costs.gbm_hedging_paths(S, r - q, sigma, T, steps, 6000, np.random.default_rng(seed + 1))
        rows = {}
        for rule in ("delta", "band"):
            res = costs.simulate_hedging(S, K, T, r, q, sigma, cost, steps, 6000, rule, call, ra, seed=seed + 1)
            rows[rule] = {k: v for k, v in res.items() if k != "pnl"} | {"certainty_equivalent": deep_hedging.certainty_equivalent(res["pnl"], ra)}
        ev = deep_hedging.evaluate(policy, paths, K, T, r, q, sigma, cost, call, prem)
        rows["deep"] = {k: v for k, v in ev.items() if k != "pnl"} | {"certainty_equivalent": deep_hedging.certainty_equivalent(ev["pnl"], ra)}
        from ..benchmarks import policy as pol
        from ..benchmarks import runners as bench_runners

        if pol.research_mode(body) == "exploratory":
            status = pol.exploratory_status("hedging.deep")
        else:
            try:
                evidence = bench_runners.hedging_evidence(S, K, T, r, q, sigma, cost, steps, call, ra, prem, policy, paths=paths, seed=seed, iterations=iters)
                status = pol.finalise_inline(self.app.root, evidence, "/api/optionslab/hedging")
            except ValueError as exc:
                raise ApiError(f"the deep-hedging benchmark evidence is incomplete: {exc}") from None
        cv = np.asarray(curve, float)
        k_ = max(1, min(10, len(cv) // 3))
        first, last = float(np.mean(cv[:k_])), float(np.mean(cv[-k_:]))
        training = {"window": k_, "objective_first": first, "objective_last": last, "change": last - first, "improved": bool(last > first + 2.0 * float(np.std(cv[:k_], ddof=1)) / math.sqrt(k_)) if k_ > 1 else bool(last > first)}
        warns = ["constant volatility; short training: not a converged network"]
        if not training["improved"]:
            warns.append(f"the training objective (certainty equivalent per iteration) did not improve over {iters} iterations ({first:.4g} -> {last:.4g}, means of the first and last {k_}): the network is close to its starting band/delta rule; a NEGATIVE result, kept")
        return self._env("optionslab_hedging", {"view": "deep", "rows": rows, "benchmark_policy": status, "validation_status": status["validation_status"], "benchmark_label": status.get("label"), "training": training, "training_curve": _thin(np.array(curve), 100), "iterations": iters, "description": "SIMULATED: a network that places a no-trade band around the delta, trained on fresh constant-volatility paths and compared on common test paths",
                         "reading": "Deep hedging (derivatives.deep_hedging reused). With few iterations the network may not beat the Whalley-Wilmott band: compare certainty equivalents, not means."}, "simulated", warns)

    # ================================================================================================================ modelrisk
    RISK_KEYS = {"kind", "model", "noise", "n_boot", "n_starts", "seed", "models", "product", "dte", "strike_pct", "paths", "barrier_kind", "barrier_pct", "market_days", "legs", "S", "sigma", "r", "q", "spot_shocks",
                 "vol_shocks", "rate_shocks", "rule", "skew", "days", "mc", "sigma1", "T1", "sigma2", "T2", "payoff", "n", "S0", "S1", "r0", "r1", "dt_days", "sigma0", "sigma1_", "shares", "costs", "simulate", "steps",
                 "extrapolate_k"}
    MODEL_P = {"merton": {"sigma": 0.15, "lam": 0.6, "mu_j": -0.08, "sigma_j": 0.12}, "heston": {"v0": 0.04, "kappa": 2.0, "theta": 0.05, "xi": 0.5, "rho": -0.7}, "kou": {"sigma": 0.15, "lam": 1.0, "p": 0.4, "eta1": 12.0, "eta2": 8.0},
               "vg": {"sigma": 0.2, "nu": 0.3, "theta": -0.1}, "nig": {"alpha": 15.0, "beta": -4.0, "delta": 0.25}}
    SEC = {"merton": 0.25, "heston": 1.6, "kou": 0.6, "vg": 0.6, "nig": 0.6}

    def _est_modelrisk(self, body: dict) -> float:
        _only(body, self.RISK_KEYS, "/api/optionslab/modelrisk")
        kind = _choice(body, "kind", ("stability", "disagreement", "scenarios", "mot", "attribution"), "stability")
        if kind == "stability":
            model = _choice(body, "model", tuple(self.MODEL_P), "merton")
            return 1.0 + self.SEC[model] * (_num(body, "n_boot", 12, 0, CAPS["boot"], integer=True) + _num(body, "n_starts", 0, 0, CAPS["starts"], integer=True) + 3)
        if kind == "disagreement":
            self._disagreement_args(body)
            return 14.0 + 3e-4 * _num(body, "paths", 10000, 5000, 20000, integer=True) + 3.0 * _num(body, "market_days", 6, 3, 12, integer=True) / 6
        if kind == "mot":
            n = _num(body, "n", 41, 11, CAPS["mot_n"], integer=True)
            return 0.1 + 4e-3 * (n / 41.0) ** 4
        if kind == "scenarios":
            legs = _legs(body, "legs", [{"K": 100.0, "T": 0.25, "qty": -10.0, "call": True}, {"K": 90.0, "T": 0.25, "qty": -10.0, "call": False}])
            mcs = self._parse_mc(body, _num(body, "seed", 0, 0, 10 ** 6, integer=True))
            return 0.3 + 1.2e-4 * (mcs["n"] if mcs else 0) * len(legs)
        return 0.3

    def _run_modelrisk(self, body: dict) -> dict:
        _only(body, self.RISK_KEYS, "/api/optionslab/modelrisk")
        kind = _choice(body, "kind", ("stability", "disagreement", "scenarios", "mot", "attribution"), "stability")
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        if kind == "stability":
            model = _choice(body, "model", tuple(self.MODEL_P), "merton")
            true = levy.create(model, **self.MODEL_P[model])
            noise_q = _num(body, "noise", 0.002, 0.0, 0.03)
            q = modelrisk.quotes_from_model(true, 100.0, 0.02, 0.0, [0.1, 0.25, 0.5, 1.0], np.linspace(-0.3, 0.3, 11), noise_q, seed)
            r = modelrisk.calibration_stability(model, q, n_boot=_num(body, "n_boot", 12, 0, CAPS["boot"], integer=True), n_random_starts=_num(body, "n_starts", 0, 0, CAPS["starts"], integer=True), seed=seed,
                                                extrapolate_k=_num(body, "extrapolate_k", 0.45, 0.05, 1.0))
            r["true_params"] = dict(true.params)
            r["description"] = f"SIMULATED quotes from a {model} model with Gaussian noise {noise_q} (volatility units); true parameters known"
            return self._env("optionslab_modelrisk", {"view": "stability", "result": r}, "simulated", ["the bootstrap noise is an assumption (default: the base fit's own error), not the market's quote uncertainty"])
        if kind == "disagreement":
            return self._disagreement(body, seed)
        if kind == "scenarios":
            return self._scenarios(body, seed)
        if kind == "mot":
            return self._mot(body)
        return self._attribution(body, seed)

    def _disagreement_args(self, body):
        models = body.get("models", ["merton", "heston", "vg"])
        if not isinstance(models, list) or not 2 <= len(models) <= 5 or any(m not in self.MODEL_P for m in models) or len(set(models)) != len(models):
            raise ApiError(f"models must be 2 to 5 different names from {list(self.MODEL_P)}")
        product = _choice(body, "product", ("vanilla", "digital", "barrier", "asian"), "barrier")
        days = _num(body, "market_days", 6, 3, 12, integer=True)
        kw = {}
        if product == "barrier":
            kw = {"barrier_kind": _choice(body, "barrier_kind", ("down-out", "up-out", "down-in", "up-in"), "down-out")}
            if "barrier_pct" in body:
                kw["barrier_pct"] = _num(body, "barrier_pct", 90.0, 10.0, 400.0)
        return models, product, days, kw, _num(body, "dte", 90.0, 14.0, 365.0), _num(body, "strike_pct", 100.0, 50.0, 200.0), _num(body, "paths", 10000, 5000, 20000, integer=True)

    def _disagreement(self, body, seed):
        models, product, days, kw, dte, strike_pct, paths = self._disagreement_args(body)
        m = sy.generate_market(sy.SyntheticMarketSpec(quote_noise=0.001), n_days=days, seed=seed)
        chain = m.chain(m.dates()[-1])
        res = modelrisk.pricing_disagreement(chain, product, tuple(models), dte, strike_pct, paths, seed, **kw)
        res["description"] = "SIMULATED chain of the synthetic market; every model is calibrated to the same out-of-the-money quotes"
        return self._env("optionslab_modelrisk", {"view": "disagreement", "result": res}, "simulated", res["warnings"][:6])

    def _parse_mc(self, body, seed):
        mc = body.get("mc")
        if mc is None:
            return None
        if not isinstance(mc, dict):
            raise ApiError("mc must be an object or absent")
        _only(mc, {"n", "horizon_days", "vol_spot", "vol_vol", "vol_rate", "corr", "df", "source", "seed"}, "mc")
        corr = mc.get("corr", [[1, -0.7, 0.1], [-0.7, 1, -0.05], [0.1, -0.05, 1]])
        if not (isinstance(corr, list) and len(corr) == 3 and all(isinstance(rw, list) and len(rw) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and abs(x) <= 1 for x in rw) for rw in corr)):
            raise ApiError("mc.corr must be a 3x3 matrix of numbers in [-1, 1]")
        src_txt = mc.get("source", "hypothetical")
        if not isinstance(src_txt, str) or len(src_txt) > 200:
            raise ApiError("mc.source must be a short text")
        m = np.array(corr, float)
        if not np.allclose(m, m.T, atol=1e-9) or np.any(np.diag(m) != 1.0) or np.min(np.linalg.eigvalsh(m)) < -1e-9:
            raise ApiError("mc.corr must be symmetric with a unit diagonal and positive semi-definite")
        return {"n": _num(mc, "n", 3000, 200, CAPS["mc_paths"], integer=True), "horizon_days": _num(mc, "horizon_days", 10.0, 1.0, 250.0), "vol_spot": _num(mc, "vol_spot", 0.18, 0.01, 2.0), "vol_vol": _num(mc, "vol_vol", 0.6, 0.01, 5.0),
                "vol_rate": _num(mc, "vol_rate", 0.01, 0.0005, 0.1), "corr": corr, "df": _num(mc, "df", None, 2.5, 200.0, nullable=True), "source": src_txt, "seed": _num(mc, "seed", seed, 0, 10 ** 6, integer=True)}

    def _scenarios(self, body, seed):
        legs = _legs(body, "legs", [{"K": 100.0, "T": 0.25, "qty": -10.0, "call": True}, {"K": 90.0, "T": 0.25, "qty": -10.0, "call": False}])
        S0, sig, r, q = _num(body, "S", 100.0, 1.0, 1e5), _num(body, "sigma", 0.2, 0.03, 2.0), _num(body, "r", 0.02, -0.05, 0.3), _num(body, "q", 0.0, 0.0, 0.3)
        ss, vs, rs = _vec(body, "spot_shocks", 3, 11, default=[-0.1, -0.05, 0.0, 0.05, 0.1]), _vec(body, "vol_shocks", 2, 9, default=[-0.05, 0.0, 0.05, 0.1]), _vec(body, "rate_shocks", 1, 7, default=[-0.01, 0.0, 0.01])
        if any(x <= -0.95 or x >= 5 for x in ss) or any(abs(x) > 1 for x in vs) or any(abs(x) > 0.2 for x in rs):
            raise ApiError("spot shocks in (-0.95, 5), volatility shocks within +-1 and rate shocks within +-0.2")
        mcs = self._parse_mc(body, seed)
        res = modelrisk.joint_scenarios(legs, S0, sig, r, q, ss, vs, rs, _choice(body, "rule", ("sticky_strike", "sticky_delta"), "sticky_strike"), _num(body, "skew", -0.1, -1.0, 1.0), _num(body, "days", 0.0, 0.0, 365.0), mcs)
        res["description"] = "full Black-Scholes revaluation of the book you typed under joint shocks; parameters of the Monte Carlo are HYPOTHETICAL unless the source field says otherwise"
        return self._env("optionslab_modelrisk", {"view": "scenarios", "result": res}, "user_file", ["a scenario loss is not a forecast", "each leg's volatility: its own (typed) or the parametric skew around the at-the-money volatility"])

    def _mot(self, body):
        from ..derivatives.pricing import bsm_price
        s1, T1, s2, T2 = _num(body, "sigma1", 0.2, 0.03, 1.5), _num(body, "T1", 0.25, 0.02, 5.0), _num(body, "sigma2", 0.25, 0.03, 1.5), _num(body, "T2", 1.0, 0.05, 10.0)
        if not (T2 > T1 and s2 ** 2 * T2 > s1 ** 2 * T1):
            raise ApiError("need T2 > T1 and sigma2^2 T2 > sigma1^2 T1 (the second marginal must be larger in convex order)")
        payoff = _choice(body, "payoff", ("forward_start_call", "abs_return", "squared_increment", "second_date_call", "up_down_range"), "forward_start_call")
        fn = {"forward_start_call": lambda x, y: np.maximum(y / x - 1.0, 0.0), "abs_return": lambda x, y: np.abs(y / x - 1.0), "squared_increment": lambda x, y: (y - x) ** 2,
              "second_date_call": lambda x, y: np.maximum(y - 1.0, 0.0), "up_down_range": lambda x, y: np.abs(y - x) * (x > 1.0)}[payoff]
        n = _num(body, "n", 41, 11, CAPS["mot_n"], integer=True)
        res = modelrisk.mot_bounds(fn, s1, T1, s2, T2, n=n)
        s_model = math.sqrt(max(s2 ** 2 * T2 - s1 ** 2 * T1, 1e-12))
        atm = float(bsm_price(1.0, 1.0, 1.0, 0.0, 0.0, s_model, True))
        model_value = {"forward_start_call": atm, "abs_return": 2 * atm, "squared_increment": None, "second_date_call": float(bsm_price(1.0, 1.0, T2, 0.0, 0.0, s2, True)), "up_down_range": None}[payoff]
        data = {"view": "mot", "description": f"model-independent bounds on E[{payoff}] given the lognormal marginals at T1 = {T1} (sigma {s1}) and T2 = {T2} (sigma {s2}), forward 1, zero rates", "payoff": payoff, "n": n,
                "lower": res["lower"]["value"], "upper": res["upper"]["value"], "lower_dual": res["lower"]["dual_value"], "upper_dual": res["upper"]["dual_value"], "dual_violation": max(res["lower"]["dual_violation"], res["upper"]["dual_violation"]),
                "relaxed": bool(res["lower"].get("relaxed") or res["upper"].get("relaxed")), "feasibility_slack": max(res["lower"]["feasibility_slack"], res["upper"]["feasibility_slack"]), "independent_increment_model_value": model_value,
                "marginals": {"x": res["x"], "mu1": res["mu1"], "mu2": res["mu2"]}, "variances": res["variances"],
                "reading": "The bounds are over ALL martingale couplings of the two marginals. The independent-increment (Black-Scholes) model is one of them, so its value lies inside; a wide interval means the marginals alone say little about the payoff."}
        if payoff == "squared_increment":
            data["identity_check"] = {"variance_difference": res["variances"][1] - res["variances"][0], "note": "E(Y-X)^2 = Var Y - Var X for every martingale coupling: both bounds must equal it"}
        return self._env("optionslab_modelrisk", data, "simulated", ["marginals are Black-Scholes laws discretised on a grid (convex-order-preserving); bounds move with the grid"])

    def _attribution(self, body, seed):
        if _bool(body, "simulate", False):
            legs = _legs(body, "legs", [{"K": 100.0, "T": 0.25, "qty": -1.0, "call": True}])
            steps = _num(body, "steps", 21, 2, 126, integer=True)
            S0, sg0, r, q = _num(body, "S", 100.0, 1.0, 1e5), _num(body, "sigma", 0.2, 0.03, 2.0), _num(body, "r", 0.02, -0.05, 0.3), _num(body, "q", 0.0, 0.0, 0.3)
            S, sg = hedging.simulate_state(S0, sg0, r, q, steps / 252.0, steps, 1, 3.0, sg0, _num(body, "noise", 0.8, 0.0, 3.0), -0.6, seed)
            if min(l["T"] for l in legs) <= (steps + 2) / 252.0:
                raise ApiError("every leg must expire more than two days after the simulated horizon")
            tot, rows = {}, []
            costs_total = _num(body, "costs", 0.0, 0.0, 1e6)
            for i in range(steps):
                book = [{**l, "T": l["T"] - i / 252.0} for l in legs]
                g = sum(l["qty"] * float(hedging.bsm_greeks(S[0, i], l["K"], l["T"], r, q, sg[0, i], l["call"])["delta"]) for l in book)
                a = modelrisk.pnl_attribution(book, float(S[0, i]), float(S[0, i + 1]), r, r, q, 365.0 / 252.0, float(sg[0, i]), float(sg[0, i + 1]), shares=-g, costs=costs_total / steps)
                for k, v in a["components"].items():
                    tot[k] = tot.get(k, 0.0) + v
                tot["actual"] = tot.get("actual", 0.0) + a["actual"]
                tot["unexplained"] = tot.get("unexplained", 0.0) + a["unexplained"]
                rows.append({"day": i + 1, "actual": a["actual"], "unexplained": a["unexplained"]})
            denom = max(sum(abs(v) for k, v in tot.items() if k not in ("actual", "unexplained")), 1e-12)
            data = {"view": "attribution_path", "description": "SIMULATED path of spot and implied volatility; the book is delta hedged every day with shares at the day's Black-Scholes delta; the P&L of each day is attributed and summed", "totals": tot, "daily": rows,
                    "residual_share": abs(tot["unexplained"]) / denom}
            return self._env("optionslab_modelrisk", data, "simulated", ["daily attribution of a daily delta-hedged book; calendar days per step 365/252"])
        legs = _legs(body, "legs", [{"K": 100.0, "T": 0.25, "qty": -1.0, "call": True}])

        def vol_arg(v, name):
            if isinstance(v, list):
                if len(v) != len(legs):
                    raise ApiError(f"{name} must be one number or one per leg")
                return [_num({name: x}, name, None, 0.005, 5.0) for x in v]
            return _num({name: v}, name, None, 0.005, 5.0)
        a = modelrisk.pnl_attribution(legs, _num(body, "S0", 100.0, 1.0, 1e5), _num(body, "S1", 101.0, 1.0, 1e5), _num(body, "r0", 0.02, -0.05, 0.3), _num(body, "r1", 0.02, -0.05, 0.3), _num(body, "q", 0.0, 0.0, 0.3),
                                     _num(body, "dt_days", 1.0, 0.0, 120.0), vol_arg(body.get("sigma0", 0.2), "sigma0"), vol_arg(body.get("sigma1_", 0.21), "sigma1_"), _num(body, "shares", 0.0, -1e7, 1e7), _num(body, "costs", 0.0, 0.0, 1e7))
        return self._env("optionslab_modelrisk", {"view": "attribution", "result": a, "description": "one-step attribution of the book and inputs you typed", "reading": "The unexplained residual is what the second-order Taylor terms do not capture (the spot-rate cross term, charm, third order, model error)."},
                         "user_file", [])

    # ============================================================================================================== validation
    def _est_validation(self, body: dict) -> float:
        _only(body, {"groups"}, "/api/optionslab/validation")
        return 3.0

    def _run_validation(self, body: dict) -> dict:
        _only(body, {"groups"}, "/api/optionslab/validation")
        groups = body.get("groups")
        if groups is not None and (not isinstance(groups, list) or not groups or any(g not in ("analytical", "no-arbitrage", "limiting", "convergence") for g in groups)):
            raise ApiError("groups must be a non-empty list from analytical, no-arbitrage, limiting, convergence")
        res = pricing_validation.run_validation(groups)
        for c in res["checks"]:
            for k in ("value", "reference", "tolerance"):
                if c.get(k) is not None and not isinstance(c[k], (int, float)):
                    c[k] = None
        return self._env("optionslab_validation", {"view": "validation", "result": res, "description": "independent references, positive controls and convergence orders; no published benchmark table reproduced"}, "simulated",
                         [] if res["failed"] == 0 else [f"{res['failed']} check(s) FAILED: see the table"])
