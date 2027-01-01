"""Statistical-inference foundations endpoints (PHASE II Wave 3: P28.4.03, P28.4.02, P28.4.01, P28.5.01, P28.3.08, P28.8.01, P28.8.04, P26.00.04).

``GET  /api/inference/registry``            the assumption-and-guarantee registry (theorem / simulation / empirical, references with their verification level, live numbers from the saved simulation report)
``GET  /api/inference/simulations``         the saved Monte Carlo report (synthetic; 'simulation recovery under assumed generator')
``POST /api/inference/forecast_comparison`` ``{test: dm|clark_west|giacomini_white, loss_a, loss_b | actual, restricted, unrestricted, [instruments], horizon, kernel, hln, alternative}``
``POST /api/inference/mcs``                 ``{losses: [[...]], [names], alpha, statistic, n_boot, seed}`` Hansen-Lunde-Nason model confidence set
``POST /api/inference/interval``            ``{series, statistic, method, level, n_boot, seed}`` dependence-aware interval; an i.i.d. interval for a serially correlated series is refused
``POST /api/inference/multiple_testing``    ``{method, p | e | selection, alpha}`` the single multiple-testing front door
``POST /api/inference/leakage_demo``        ``{control, seed}`` planted-leak positive / clean negative controls of the selection-leakage test on a synthetic dataset

Strict bodies (``typed``): unknown keys refused by name, booleans are not numbers, NaN only refused, sizes capped. Every reply carries ``source`` ('user_provided' or 'synthetic') and an ``evidence_class``. Nothing is stored.
"""

from __future__ import annotations

import numpy as np

from ..validation import assumption_registry as reg
from ..validation import dependent_resampling as dr
from ..validation import dm_tests as dm
from ..validation import inference_report as ir
from ..validation import model_confidence_set as mc
from ..validation import selection_leakage as sl
from ..validation import testing_frontdoor as tf
from .api import ApiError
from .payload import clean
from .typed import boolean, choice, items, num, numbers, only

MAX_SERIES = 20_000
MAX_MODELS = 30
MAX_MCS_ROWS = 5_000


def _guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except dm.InferenceError as exc:
        raise ApiError(str(exc)) from None
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ApiError(str(exc)) from None


class InferenceApi:
    def __init__(self, app=None, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/inference/registry": self.registry, "/api/inference/simulations": self.simulations}

    def post_routes(self) -> dict:
        return {"/api/inference/forecast_comparison": self.forecast_comparison, "/api/inference/mcs": self.mcs, "/api/inference/interval": self.interval,
                "/api/inference/multiple_testing": self.multiple_testing, "/api/inference/leakage_demo": self.leakage_demo,
                "/api/inference/panel_interval": self.panel_interval, "/api/inference/report": self.report}

    def registry(self, q: dict | None = None) -> dict:
        only(q or {}, set(), "/api/inference/registry")
        return clean({**reg.catalogue(), "source": "platform", "note": "References marked UNVERIFIED REFERENCE were not checked against a source; none was read in full or reproduced."})

    def simulations(self, q: dict | None = None) -> dict:
        only(q or {}, set(), "/api/inference/simulations")
        rep = reg.simulation_report()
        if rep is None:
            return clean({"available": False, "source": "synthetic", "note": "No saved report: run python scripts/run_inference_simulations.py"})
        return clean({"available": True, "source": "synthetic", **rep})

    def forecast_comparison(self, body: dict) -> dict:
        only(body, {"test", "loss_a", "loss_b", "actual", "restricted", "unrestricted", "instruments", "horizon", "kernel", "hln", "alternative", "distribution", "lag"}, "/api/inference/forecast_comparison")
        test = choice(body, "test", ("dm", "clark_west", "giacomini_white"), "dm")
        h = num(body, "horizon", 1, 1, 50, integer=True)
        kernel = choice(body, "kernel", dm.KERNELS if test != "giacomini_white" else ("bartlett", "parzen", "qs", "rectangular"), "rectangular" if test != "giacomini_white" else "bartlett")
        lag = body.get("lag")
        if lag is not None:
            lag = choice(body, "lag", dm.LAG_RULES, None) if isinstance(lag, str) else num(body, "lag", None, 0, 1000, integer=True)
        if test == "clark_west":
            need = {"actual", "restricted", "unrestricted"}
            if any(k in body for k in ("loss_a", "loss_b", "instruments")):
                raise ApiError("clark_west takes actual, restricted and unrestricted")
            v = {k: numbers(body, k, 8, MAX_SERIES) for k in need}
            r = _guard(dm.clark_west, v["actual"], v["restricted"], v["unrestricted"], horizon=h, lag=lag, kernel=kernel, distribution=choice(body, "distribution", ("normal", "t"), "normal"))
        else:
            if any(k in body for k in ("actual", "restricted", "unrestricted")):
                raise ApiError(f"{test} takes loss_a and loss_b")
            a, b = numbers(body, "loss_a", 8, MAX_SERIES), numbers(body, "loss_b", 8, MAX_SERIES)
            if test == "dm":
                r = _guard(dm.diebold_mariano, a, b, horizon=h, lag=lag, kernel=kernel, hln=boolean(body, "hln", True), alternative=choice(body, "alternative", dm.ALTERNATIVES, "two-sided"))
            else:
                ins = body.get("instruments")
                if ins is not None:
                    rows = items(body, "instruments", MAX_SERIES, 1)
                    if any(not isinstance(r_, list) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in r_) for r_ in rows) or len({len(r_) for r_ in rows}) != 1:
                        raise ApiError("instruments must be a list of equal-length rows of numbers")
                    ins = rows
                r = _guard(dm.giacomini_white, a, b, ins, horizon=h, lag=lag, kernel=kernel)
        return clean({**r, "source": "user_provided", "evidence_class": "theorem (asymptotic); finite-sample behaviour: simulation only", "registry_id": {"dm": "diebold_mariano", "clark_west": "clark_west", "giacomini_white": "giacomini_white"}[test]})

    def mcs(self, body: dict) -> dict:
        only(body, {"losses", "names", "alpha", "statistic", "n_boot", "seed", "mean_block"}, "/api/inference/mcs")
        rows = items(body, "losses", MAX_MCS_ROWS, 20)
        if any(not isinstance(r, list) or len(r) != len(rows[0]) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in r) for r in rows):
            raise ApiError("losses must be equal-length rows of numbers (one column per model)")
        if not 2 <= len(rows[0]) <= MAX_MODELS:
            raise ApiError(f"losses must have 2 to {MAX_MODELS} columns")
        names = body.get("names")
        if names is not None and (not isinstance(names, list) or any(not isinstance(x, str) or not x or len(x) > 40 for x in names)):
            raise ApiError("names must be a list of short non-empty strings")
        r = _guard(mc.model_confidence_set, rows, num(body, "alpha", 0.10, 0.001, 0.5), choice(body, "statistic", mc.STATISTICS, "T_R"), num(body, "n_boot", 499, 99, 4000, integer=True),
                   num(body, "mean_block", None, 1, 2500, nullable=True), num(body, "seed", 7, 0, 2 ** 31 - 1, integer=True), names)
        return clean({**r, "source": "user_provided", "evidence_class": "asymptotic only; finite-sample size is below nominal: all-equal-models kept at 0.89 to 0.91 against 0.90 (T_R, i.i.d. losses, m 2-5, n 100-500, 3000 replications) and 0.81 to 0.86 for serially dependent losses (squared AR(1), rho 0.5); simulation only", "registry_id": "model_confidence_set"})

    def interval(self, body: dict) -> dict:
        only(body, {"series", "statistic", "method", "level", "n_boot", "seed", "block"}, "/api/inference/interval")
        from ..validation import inference_adapter as ia

        x = numbers(body, "series", 30, MAX_SERIES)
        r = _guard(ia.series_interval, x, choice(body, "statistic", dr.STATISTICS, "mean"), choice(body, "method", ia.INTERVALS, "hac"), num(body, "level", 0.95, 0.5, 0.999),
                   num(body, "n_boot", 499, 99, 3000, integer=True), num(body, "seed", 0, 0, 2 ** 31 - 1, integer=True))
        cls = "simulation (asymptotic method; coverage measured under assumed generators)"
        if r.get("coverage_label") and r["method"] != "studentised":
            cls = "simulation (asymptotic method; the measured coverage of this percentile interval is BELOW its nominal level: nominal coverage not demonstrated, see coverage_label)"
        elif r["method"] == "studentised":
            cls = "simulation (asymptotic method; approximate interval, measured coverage quoted in coverage_label)"
        return clean({**r, "source": "user_provided", "evidence_class": cls, "registry_id": "dependent_bootstrap" if r["method"] != "hac" else "diebold_mariano"})

    def multiple_testing(self, body: dict) -> dict:
        only(body, {"method", "p", "e", "selection", "alpha", "lam", "q", "design", "returns", "n_boot", "seed", "block"}, "/api/inference/multiple_testing")
        method = choice(body, "method", tf.METHODS, "bh")
        kw = {}
        if method == "romano_wolf":
            rows = items(body, "returns", MAX_MCS_ROWS, 30)
            if any(not isinstance(r_, list) or len(r_) != len(rows[0]) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in r_) for r_ in rows) or not 2 <= len(rows[0]) <= MAX_MODELS:
                raise ApiError(f"returns must be equal-length rows of numbers with 2 to {MAX_MODELS} columns (one column per strategy)")
            if "seed" not in body:
                raise ApiError("romano_wolf draws a bootstrap: give an explicit seed")
            kw["returns"] = rows
            opts = {"n_boot": num(body, "n_boot", 499, 99, 2000, integer=True), "seed": num(body, "seed", None, 0, 2 ** 31 - 1, integer=True), "block": num(body, "block", None, 1, 2500, nullable=True)}
            opts = {k: v for k, v in opts.items() if v is not None}
            r = _guard(tf.multiple_testing, method, alpha=num(body, "alpha", 0.05, 0.0001, 0.5), **kw, **opts)
            rid = f"mt_{method}"
            return clean({**r.as_dict(), "source": "user_provided", "registry_id": rid, "evidence_class": f"{reg.entry(rid)['evidence_class']} (class assigned in the assumption registry, entry {rid})"})
        for k in ("p", "e"):
            if k in body:
                kw[k] = numbers(body, k, 1, 10_000)
        if "selection" in body:
            sel = items(body, "selection", 10_000, 1)
            if any(not isinstance(s, bool) for s in sel):
                raise ApiError("selection must be a list of true/false")
            kw["selection"] = sel
        opts = {k: num(body, k, None, 0.0, 1.0) for k in ("lam", "q") if k in body}
        if "design" in body:
            opts["design"] = choice(body, "design", ("fixed_x_n_ge_2p", "model_x_known_covariance", "other"), "other")
        r = _guard(tf.multiple_testing, method, alpha=num(body, "alpha", 0.05, 0.0001, 0.5), **kw, **opts)
        rid = f"mt_{method}"
        if method == "knockoff_selection":                                                   # a pass-through never carries a theorem badge: the registry class would read as a guarantee
            return clean({**r.as_dict(), "source": "user_provided", "registry_id": rid, "evidence_class": f"{tf.EXTERNAL_CLAIM} (no guarantee is claimed or checked here: no knockoff filter exists in this repository)"})
        return clean({**r.as_dict(), "source": "user_provided", "registry_id": rid, "evidence_class": f"{reg.entry(rid)['evidence_class']} (class assigned in the assumption registry, entry {rid})"})

    def panel_interval(self, body: dict) -> dict:
        only(body, {"values", "entity", "period", "cluster", "level"}, "/api/inference/panel_interval")
        v = numbers(body, "values", 10, MAX_SERIES)
        lab = {}
        for k in ("entity", "period"):
            a = items(body, k, MAX_SERIES, len(v))
            if len(a) != len(v) or any(isinstance(x, bool) or not isinstance(x, (int, str)) or (isinstance(x, str) and len(x) > 40) for x in a):
                raise ApiError(f"{k} must hold one short label (text or whole number) per value")
            lab[k] = a
        r = _guard(ir.panel_interval, v, lab["entity"], lab["period"], choice(body, "cluster", ("entity", "time", "two_way", "none"), "two_way"), num(body, "level", 0.95, 0.5, 0.999))
        return clean({**r, "source": "user_provided", "evidence_class": "theorem (asymptotic, many clusters); finite-sample coverage: simulation only", "registry_id": "panel_interval"})

    def report(self, body: dict) -> dict:
        only(body, {"programme", "results"}, "/api/inference/report")
        prog = body.get("programme")
        if not isinstance(prog, str) or not 0 < len(prog) <= 80:
            raise ApiError("programme must be a short non-empty text")
        res = items(body, "results", 200, 1)
        r = _guard(ir.build_report, prog, res)
        return clean({**r, "source": "user_provided", "registry_id": "inference_report"})

    def leakage_demo(self, body: dict) -> dict:
        only(body, {"control", "seed"}, "/api/inference/leakage_demo")
        control = choice(body, "control", tuple(sl.CONTROLS) + tuple(sl.STRUCTURAL_CONTROLS), "clean_screen")
        seed = num(body, "seed", 0, 0, 2 ** 31 - 1, integer=True)
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((240, 8))
        y = 0.4 * X[:, 0] + rng.standard_normal(240)
        if control in sl.STRUCTURAL_CONTROLS:
            r = _guard(sl.structural_leakage_audit, sl.STRUCTURAL_CONTROLS[control], X, y, 160)
        else:
            r = _guard(sl.selection_leakage_test, sl.CONTROLS[control], X, y, 160, 3, seed)
        r = {k: v for k, v in r.items() if k not in ("calls", "base", "violations")} | {"violations": [f"{v['name']} ({v['kind']}): {v['n_rows_outside_training']} rows at or after n_train" for v in r.get("violations", [])]}
        return clean({**r, "control": control, "expected": "leak_detected" if "leaky" in control else "passed", "source": "synthetic", "evidence_class": "simulation (planted control on a synthetic dataset)",
                      "registry_id": "selection_leakage_test"})
