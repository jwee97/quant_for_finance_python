"""The Statistical Evidence Lab's endpoints: anytime-valid evidence about returns, forecasts, risk models and alphas (``src/validation/sequential.py``, ``evidence_engine.py``).

``GET  /api/evidence/sequential/catalog``     the methods with their guarantee, null, boundedness, dependence and moment assumptions and references; the defaults
``POST /api/evidence/sequential/series``      the e-process and confidence sequence of one bounded series (``values`` or a saved ``experiment`` and ``segment``)
``POST /api/evidence/sequential/compare``     sequential comparison of two forecasters (``loss_a``, ``loss_b``, declared ``bound``) or of two saved experiments' returns
``POST /api/evidence/sequential/risk``        sequential VaR / ES backtest of a loss series against forecasts (``values``) or of a saved experiment against its rolling historical VaR/ES
``POST /api/evidence/sequential/candidates``  saved experiments as candidates: e-values and e-BH next to the Reality Check, SPA, BH, deflated Sharpe and PBO
``POST /api/evidence/sequential/fdr``         online false discovery rate control over a stream of p-values (LORD++, SAFFRON) or e-values (e-LOND, e-BH, e-Bonferroni)
``POST /api/evidence/sequential/sprt``        Wald's sequential probability ratio test of two simple Gaussian means
``POST /api/evidence/sequential/decay``       an e-detector for alpha decay: a reference level from the first days of an experiment, then a watch for a persistent fall
``POST /api/evidence/sequential/ledger``      the prospective ledger of a strategy version: sequential test and decay monitor on its settled rank ICs
``POST /api/evidence/sequential/simulate``    the Monte Carlo evidence about the methods themselves (synthetic data: labelled as such)

Experiment series come from the **train and validation segments only**. The protected test and forward segments are read only through an evaluation plan (``/api/ml/evaluate``): a
sequential look at them would be a look all the same, and the research protocol counts looks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..assets import common
from ..validation import evidence_engine as ee
from ..validation import sequential as sq
from ..validation import sequential_sim as ss
from .api import ApiError
from .typed import only as _only
from .typed import num as _num
from .typed import boolean_text as _bool
from .payload import clean

SEGMENTS = ("train", "validation")
MAX_VALUES = 20000
SIM_LIMITS = {"peeking": (50, 600), "power": (20, 300), "violations": (50, 600), "fdr": (20, 120), "var_es": (20, 200)}
FDR_PROCEDURES = ("lord_pp", "saffron", "e_lond", "e_bh", "online_e_bh", "e_bonferroni")
ASSUMPTION_KEY = {"lord_pp": "lord_plus_plus", "saffron": "saffron", "e_lond": "e_lond", "e_bh": "e_bh", "online_e_bh": "online_e_bh", "e_bonferroni": "e_bonferroni"}      # request name -> METHOD_ASSUMPTIONS key
P_PROCEDURES = ("lord_pp", "saffron")


def _values(body: dict, key: str = "values") -> np.ndarray:
    """A list of 5 to MAX_VALUES finite JSON numbers: strictly typed (no numeric strings, booleans or nulls) and checked BEFORE conversion, so a 400-digit integer is a 400 naming the setting."""
    raw = body.get(key)
    if not isinstance(raw, list) or not 5 <= len(raw) <= MAX_VALUES:
        raise ApiError(f"{key} must be a list of between 5 and {MAX_VALUES} numbers")
    out = np.empty(len(raw))
    for i, v in enumerate(raw):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ApiError(f"{key} must contain only numbers (entry {i} is not a JSON number; numeric strings such as 'NaN' or 'inf', booleans and nulls are refused: missing or infinite values must be removed before the analysis)")
        try:
            out[i] = float(v)
        except OverflowError:
            raise ApiError(f"{key} entry {i} is too large to be a finite number (missing or infinite values are refused)") from None
        if not np.isfinite(out[i]):
            raise ApiError(f"{key} contains a missing or infinite value; remove or fill it before the analysis (dropping an observation is a choice the test cannot make for you)")
    return out


def _bad_stream():
    raise ApiError("every entry of other_streams must be a list of p-values with the same length as values")


class SequentialApi:
    def __init__(self, app, ml):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/evidence/sequential/catalog": self.catalog}

    def post_routes(self) -> dict:
        p = "/api/evidence/sequential/"
        return {p + "series": self.series, p + "compare": self.compare, p + "risk": self.risk, p + "candidates": self.candidates, p + "ledger": self.ledger, p + "simulate": self.simulate,
                p + "fdr": self.fdr, p + "sprt": self.sprt, p + "decay": self.decay}

    # ------------------------------------------------------------------------------------------------------------------------------------ helpers
    def _experiment_returns(self, exp_id: str, segment: str, column: str = "net") -> pd.Series:
        from .ml_api import _id

        exp_id = _id({"id": exp_id})
        if segment not in SEGMENTS:
            raise ApiError(f"segment must be one of {list(SEGMENTS)}: the test and forward segments are protected and are read only through an evaluation plan")
        try:
            ret = pd.read_parquet(self.ml.registry.root / "experiments" / exp_id / "returns.parquet")
        except Exception as error:
            raise ApiError(f"experiment {exp_id}: its returns could not be read ({error})") from None
        if "segment" not in ret.columns or column not in ret.columns:
            raise ApiError(f"experiment {exp_id} has no {column!r} returns by segment")
        s = ret.loc[ret["segment"] == segment, column].astype(float)
        dropped = int(s.isna().sum())
        s = s.dropna()                                                                   # a missing day is dropped and reported, never imputed as a zero return
        s.attrs["dropped_missing"] = dropped
        if len(s) < 30:
            raise ApiError(f"experiment {exp_id} has {len(s)} day(s) in the {segment} segment; at least 30 are needed")
        return s

    @staticmethod
    def _dropped(*series) -> list[str]:
        n = sum(int(getattr(x, "attrs", {}).get("dropped_missing", 0)) for x in series)
        return [f"{n} day(s) with a missing return were dropped (not treated as zero returns)."] if n else []

    def _envelope(self, kind: str, data: dict, source: str, notes: list[str], warnings: list[str] | None = None) -> dict:
        data = dict(data)
        for reserved in ("notes", "warnings", "source", "sources", "kind", "as_of"):                      # keys the provenance envelope owns: the method's own text moves to method_<key>
            if reserved in data:
                data[f"method_{reserved}"] = data.pop(reserved)
        part = "simulated" if kind == "sequential_simulation" else ("user_file" if "user-supplied" in source else "platform")
        return clean(common.envelope(kind, {**data, "source_description": source}, {"evidence": part}, warnings or [], None, notes))

    # ------------------------------------------------------------------------------------------------------------------------------------ routes
    def catalog(self, q: dict) -> dict:
        _only(q, set(), "/api/evidence/sequential/catalog")
        return clean({"methods": ee.all_assumptions(), "defaults": {"alpha": 0.05, "bound": 0.2, "grid": 201}, "segments": list(SEGMENTS),
                      "notes": ["Sequential methods are valid under continuous monitoring and optional stopping; fixed-sample methods are valid once.",
                                "The bounds, null and horizon are assumptions that must be declared before the data are seen; the page shows which methods need which."]})

    def series(self, body: dict) -> dict:
        """The sequential analysis of one bounded series: ``values`` (a list) or ``experiment`` + ``segment`` (+ ``column``: net, gross or excess over the benchmark)."""
        _only(body, {"values", "experiment", "segment", "column", "lower", "upper", "bound", "null_mean", "alpha", "side", "clip", "sharpe"}, "/api/evidence/sequential/series")
        alpha = _num(body, "alpha", 0.05, 0.0001, 0.5)
        side = str(body.get("side", "greater"))
        if side not in ("greater", "less"):
            raise ApiError("side must be 'greater' (is the mean above the null?) or 'less'")
        source, dn = "user-supplied series", []
        if body.get("experiment"):
            col = str(body.get("column", "net"))
            seg = str(body.get("segment", "validation"))
            if col == "excess":
                exp, seg_s = str(body["experiment"]), seg
                net, bench = self._experiment_returns(exp, seg_s, "net"), self._experiment_returns(exp, seg_s, "benchmark")
                x = (net - bench.reindex(net.index).fillna(0.0)).to_numpy()                  # days with no benchmark return are treated as benchmark = 0 (stated in the notes)
                dn = self._dropped(net, bench) + (["days without a benchmark return were treated as benchmark return 0."] if bench.reindex(net.index).isna().any() else [])
            elif col in ("net", "gross"):
                sr = self._experiment_returns(str(body["experiment"]), seg, col)
                x, dn = sr.to_numpy(), self._dropped(sr)
            else:
                raise ApiError("column must be net, gross or excess")
            source = f"saved experiment {body['experiment']}, {seg} segment, {col} daily returns"
        else:
            x = _values(body)
        if ("lower" in body) != ("upper" in body):
            raise ApiError("give both lower and upper (the bounds are declared before the data are seen), or the symmetric bound alone")
        if "lower" in body and "bound" in body:
            raise ApiError("give either bound (symmetric) or lower and upper, not both")
        bound = _num(body, "bound", 0.2, 1e-9, 1e9) if "lower" not in body else None
        lower = _num(body, "lower", None, -1e12, 1e12) if "lower" in body else -bound
        upper = _num(body, "upper", None, -1e12, 1e12) if "upper" in body else bound
        null_mean = _num(body, "null_mean", 0.0, -1e9, 1e9)
        try:
            out = ee.series_evidence(x, lower, upper, null_mean, alpha, side, clip=_bool(body, "clip"), grid=201)
        except ValueError as error:
            raise ApiError(str(error)) from None
        cs = out.pop("confidence_sequence")
        out["confidence_sequence"] = cs.to_dict()
        out["times"] = cs.times.tolist()
        out["bounds"] = [lower, upper]
        out["source_description"] = source
        if _bool(body, "sharpe"):
            try:
                sh = sq.sequential_sharpe_bounds(x, lower, upper, alpha=alpha, grid=301, every=max(1, len(x) // 100), clip=_bool(body, "clip"))
            except ValueError as error:
                raise ApiError(str(error)) from None
            out["sharpe_bounds"] = {"times": sh["times"].tolist(), "lower": sh["lower"].tolist(), "upper": sh["upper"].tolist(), "estimate": sh["estimate"].tolist(), "notes": sh["notes"], "assumptions": sh["assumptions"]}
        for k in ("log_e_mixture", "log_e_agrapa"):
            out[k] = np.asarray(out[k])[::max(1, len(x) // 400)].tolist() if len(x) > 400 else np.asarray(out[k]).tolist()
        out["log_e_index"] = (np.arange(len(x))[::max(1, len(x) // 400)] + 1).tolist() if len(x) > 400 else list(range(1, len(x) + 1))
        return self._envelope("sequential_series", out, source, ["Anytime-valid: the statements hold at every look, not only the last."] + dn)

    def compare(self, body: dict) -> dict:
        _only(body, {"loss_a", "loss_b", "experiment_a", "experiment_b", "segment", "bound", "alpha"}, "/api/evidence/sequential/compare")
        alpha = _num(body, "alpha", 0.05, 0.0001, 0.5)
        if body.get("experiment_a"):
            seg = str(body.get("segment", "validation"))
            a, b = self._experiment_returns(str(body["experiment_a"]), seg), self._experiment_returns(str(body["experiment_b"]), seg)
            dn = self._dropped(a, b)
            idx = a.index.intersection(b.index)
            if len(idx) < 30:
                raise ApiError("the two experiments share fewer than 30 dates in that segment")
            la, lb = (-a.loc[idx]).to_numpy(), (-b.loc[idx]).to_numpy()                       # loss = minus the net return
            source = f"saved experiments {body['experiment_a']} and {body['experiment_b']}, {seg} segment, loss = minus the daily net return"
        else:
            dn = []
            la, lb = _values(body, "loss_a"), _values(body, "loss_b")
            if len(la) != len(lb):
                raise ApiError("loss_a and loss_b must have the same length")
            source = "user-supplied losses"
        bound = body.get("bound")
        bound = None if bound in (None, "") else _num(body, "bound", None, 1e-12, 1e12)
        try:
            out = sq.compare_forecasters(la, lb, bound=bound, alpha=alpha, grid=201, every=max(1, len(la) // 200))
        except ValueError as error:
            raise ApiError(str(error)) from None
        out["confidence_sequence"] = out["confidence_sequence"].to_dict()
        step = max(1, len(la) // 400)
        out["log_e_a_better"], out["log_e_b_better"] = out["log_e_a_better"][::step].tolist(), out["log_e_b_better"][::step].tolist()
        out["log_e_index"] = (np.arange(len(la))[::step] + 1).tolist()
        out["source_description"] = source
        return self._envelope("sequential_compare", out, source, ["A is the first series; 'A better' means A's loss is smaller on average."] + dn)

    def risk(self, body: dict) -> dict:
        _only(body, {"losses", "var", "es", "experiment", "segment", "level", "alpha", "window", "by_previous_breach"}, "/api/evidence/sequential/risk")
        level = _num(body, "level", 0.975, 0.5, 0.9999)
        alpha = _num(body, "alpha", 0.05, 0.0001, 0.5)
        notes = []
        if body.get("experiment"):
            seg = str(body.get("segment", "validation"))
            window = _num(body, "window", 250, 30, 2000, integer=True)
            r = self._experiment_returns(str(body["experiment"]), seg)
            notes.extend(self._dropped(r))
            loss = (-r).to_numpy()
            n = len(loss)
            if n <= window + 20:
                raise ApiError(f"{n} days is too few for a rolling window of {window}")
            var_f, es_f, L = np.empty(n - window), np.empty(n - window), loss[window:]
            for i in range(window, n):                                                     # the forecast for day i uses the window BEFORE day i only
                past = loss[i - window:i]
                v = float(np.quantile(past, level))
                tail = past[past >= v]
                var_f[i - window], es_f[i - window] = v, float(tail.mean()) if len(tail) else v
            es_f = np.maximum(es_f, var_f + 1e-12)
            source = f"saved experiment {body['experiment']}, {seg} segment, loss = minus the daily net return, forecasts = rolling {window}-day historical VaR and ES"
            notes.append("The forecasts are rolling historical VaR/ES made from days before each loss, so the test checks the platform's own simple risk model against its realised returns.")
        else:
            L, var_f = _values(body, "losses"), _values(body, "var")
            es_raw = body.get("es")
            es_f = _values(body, "es") if es_raw is not None else None
            if len(var_f) != len(L) or (es_f is not None and len(es_f) != len(L)):
                raise ApiError("losses, var and es must have the same length")
            source = "user-supplied losses and forecasts"
        try:
            v = sq.var_e_process(L, var_f, level, alpha_levels=(alpha,), by_previous_breach=_bool(body, "by_previous_breach"))
            out = {"level": level, "alpha": alpha, "n": len(L), "var": v.summary(), "log_e_var": v.log_e}
            if es_f is not None:
                e = sq.es_e_process(L, var_f, es_f, level, alpha_levels=(alpha,))
                j = sq.joint_var_es_e_process(L, var_f, es_f, level, alpha_levels=(alpha,))
                out.update({"es": e.summary(), "log_e_es": e.log_e, "joint": j.summary(), "log_e_joint": j.log_e})
        except ValueError as error:
            raise ApiError(str(error)) from None
        step = max(1, len(L) // 400)
        for k in [k for k in out if k.startswith("log_e_")]:
            out[k] = np.asarray(out[k])[::step].tolist()
        out["log_e_index"] = (np.arange(len(L))[::step] + 1).tolist()
        out["exceedances"] = int((np.asarray(L) > np.asarray(var_f)).sum())
        out["assumptions"] = {k: sq.METHOD_ASSUMPTIONS[k] for k in ("var_e_process", "es_e_process")}
        out["source_description"] = source
        return self._envelope("sequential_risk", out, source, notes)

    def candidates(self, body: dict) -> dict:
        _only(body, {"experiments", "segment", "bound", "alpha", "n_boot", "n_effective_trials", "clip"}, "/api/evidence/sequential/candidates")
        ids = body.get("experiments")
        if not isinstance(ids, list) or not 2 <= len(ids) <= 30:
            raise ApiError("experiments must be a list of between 2 and 30 saved experiments")
        seg = str(body.get("segment", "validation"))
        series = {str(i): self._experiment_returns(str(i), seg) for i in ids}
        dn = self._dropped(*series.values())
        frame = pd.DataFrame(series).dropna()
        if len(frame) < 60:
            raise ApiError(f"the experiments share only {len(frame)} dates in the {seg} segment; at least 60 are needed")
        bound = _num(body, "bound", 0.2, 1e-9, 1e9)
        trials = body.get("n_effective_trials")
        try:
            out = ee.candidate_evidence(frame.to_numpy(), list(frame.columns), -bound, bound, _num(body, "alpha", 0.05, 0.0001, 0.5), _num(body, "n_boot", 500, 100, 3000, integer=True),
                                        clip=_bool(body, "clip"), n_effective_trials=None if trials in (None, "") else _num(body, "n_effective_trials", trials, 1, 100000, integer=True))
        except ValueError as error:
            raise ApiError(str(error)) from None
        step = max(1, len(frame) // 300)
        out["log_e_paths"] = {k: np.asarray(v)[::step].tolist() for k, v in out["log_e_paths"].items()}
        out["log_e_index"] = (np.arange(len(frame))[::step] + 1).tolist()
        out["dates"] = [str(d)[:10] for d in frame.index[::step]]
        source = f"{len(ids)} saved experiments, {seg} segment, daily net returns on their shared dates"
        return self._envelope("sequential_candidates", out, source, ["Candidates are the saved experiments themselves: if they were chosen from a larger search, n_effective_trials must say how large."] + dn)

    def ledger(self, body: dict) -> dict:
        _only(body, {"strategy_version", "horizon", "alpha", "reference_ic", "delta"}, "/api/evidence/sequential/ledger")
        sv = str(body.get("strategy_version") or "")
        if not sv or len(sv) > 200:
            raise ApiError("strategy_version names the prospective ledger to read")
        ref = body.get("reference_ic")
        try:
            out = ee.ledger_evidence(self.ml.registry, sv, _num(body, "horizon", 1, 1, 260, integer=True), _num(body, "alpha", 0.05, 0.0001, 0.5), None if ref in (None, "") else _num(body, "reference_ic", ref, -0.9, 0.9),
                                     _num(body, "delta", 0.02, 0.0005, 0.5))
        except ValueError as error:
            raise ApiError(str(error)) from None
        if out.get("analysis"):
            cs = out["analysis"].pop("confidence_sequence")
            out["analysis"]["confidence_sequence"] = cs.to_dict()
            for k in ("log_e_mixture", "log_e_agrapa"):
                out["analysis"][k] = np.asarray(out["analysis"][k]).tolist()
        if out.get("decay_monitor"):
            out["decay_monitor"]["statistic"] = np.asarray(out["decay_monitor"]["statistic"]).tolist()
        return self._envelope("sequential_ledger", out, "prospective forecast ledger (settled, prospective commitments only)", ["Replays never count; decisions are thinned to non-overlapping outcome windows."])

    def fdr(self, body: dict) -> dict:
        """``POST /api/evidence/sequential/fdr {procedure, values, alpha, kappa?, lam?, other_streams?}``: ``lord_pp`` and ``saffron`` read **p-values** (independent); ``e_lond``, ``online_e_bh``, ``e_bh`` and
        ``e_bonferroni`` read **e-values** (arbitrary dependence), or p-values calibrated with ``kappa`` (``input: "p"``). Hypotheses are in the order they arrived. ``online_e_bh`` may reject a hypothesis
        after it arrived (accept-to-reject); ``e_bh`` and ``e_bonferroni`` are BATCH procedures. For the p-value procedures a dependence screen runs and its warning is returned (``other_streams``: aligned p-value series)."""
        _only(body, {"procedure", "values", "input", "alpha", "kappa", "lam", "other_streams"}, "/api/evidence/sequential/fdr")
        proc = body.get("procedure")
        if not isinstance(proc, str) or proc not in FDR_PROCEDURES:
            raise ApiError(f"procedure must be one of {', '.join(FDR_PROCEDURES)}")
        v = _values(body)
        if len(v) > 5000:
            raise ApiError("at most 5000 hypotheses per request")
        alpha = _num(body, "alpha", 0.05, 0.0001, 0.5)
        want_p = proc in P_PROCEDURES
        given = body.get("input", "p" if want_p else "e")
        if given not in ("p", "e"):
            raise ApiError("input must be 'p' (p-values) or 'e' (e-values)")
        notes, warnings, diag = [], [], None
        if "other_streams" in body and not want_p:
            raise ApiError("other_streams is read by the p-value procedures (lord_pp, saffron) only")
        if want_p:
            if given != "p" or np.any((v < 0) | (v > 1)):
                raise ApiError(f"{proc} reads p-values in [0, 1]")
            vals = v
            others = body.get("other_streams")
            if others is not None:
                if not isinstance(others, list) or not 1 <= len(others) <= 20:
                    raise ApiError("other_streams must be a list of 1 to 20 p-value series")
                others = [_values({"other_streams entry": o}, "other_streams entry") if isinstance(o, list) and len(o) == len(v) else _bad_stream() for o in others]
            try:
                diag = sq.dependence_diagnostic(vals, others)
            except ValueError as error:
                raise ApiError(str(error)) from None
            if diag["warning"]:
                warnings.append(diag["warning"])
        elif given == "p":
            if np.any((v < 0) | (v > 1)):
                raise ApiError("p-values must lie in [0, 1]")
            kappa = _num(body, "kappa", 0.1, 0.001, 0.999)
            vals = sq.p_to_e(v, kappa)
            notes.append(f"p-values were calibrated to e-values with kappa = {kappa:g}: a valid but weak conversion; evidence collected as e-values from the start is more powerful.")
        else:
            if np.any(v < 0):
                raise ApiError("e-values are non-negative")
            vals = v
        try:
            if proc == "lord_pp":
                r = sq.lord_plus_plus(vals, alpha)
            elif proc == "saffron":
                r = sq.saffron(vals, alpha, lam=_num(body, "lam", 0.5, 0.05, 0.95))
            elif proc == "e_lond":
                r = sq.e_lond(vals, alpha)
            elif proc == "online_e_bh":
                r = sq.online_e_bh(vals, alpha)
            elif proc == "e_bh":
                r = sq.e_bh(vals, alpha)
            else:
                r = sq.e_bonferroni(vals, alpha)
        except ValueError as error:
            raise ApiError(str(error)) from None
        out = {"procedure": proc, "alpha": alpha, "n": len(vals), "n_rejected": int(r["n_rejected"]), "rejected": r["rejected"].astype(int).tolist(), "guarantee": r["guarantee"],
               "levels": np.asarray(r["levels"]).tolist() if "levels" in r else None, "assumptions": {proc: sq.METHOD_ASSUMPTIONS[ASSUMPTION_KEY[proc]]}, "method_notes": notes,
               "dependence_diagnostic": diag}
        if proc == "online_e_bh":
            out["rejection_time"] = [int(t) if t > 0 else None for t in r["rejection_time"]]
            out["n_late_rejections"] = int(r["n_late"])
            out["k_star"] = np.asarray(r["k_star"]).tolist()
            notes.append("Online e-BH is an online procedure with accept-to-reject changes: a rejection is never retracted, but a hypothesis not rejected when it arrived can be rejected later (rejection_time gives the step). "
                         "The guarantee is for the sup over time of the false discovery proportion, so it holds at any stopping time.")
        elif proc == "e_bh":
            notes.append("e-BH is a BATCH procedure: adding later hypotheses can retract an earlier rejection. Use online_e_bh for a stream.")
        return self._envelope("sequential_fdr", out, "user-supplied p-values or e-values", notes, warnings)

    def sprt(self, body: dict) -> dict:
        """``POST /api/evidence/sequential/sprt``: Wald's test of ``mu0`` against ``mu1`` with a declared ``sigma``, on ``values`` or a saved experiment's returns."""
        _only(body, {"values", "experiment", "segment", "column", "mu0", "mu1", "sigma", "alpha", "beta"}, "/api/evidence/sequential/sprt")
        if body.get("experiment"):
            col = str(body.get("column", "net"))
            if col not in ("net", "gross"):
                raise ApiError("column must be net or gross")
            sr = self._experiment_returns(str(body["experiment"]), str(body.get("segment", "validation")), col)
            x, dn = sr.to_numpy(), self._dropped(sr)
            source = f"saved experiment {body['experiment']}, {body.get('segment', 'validation')} segment, {col} daily returns"
        else:
            x, source, dn = _values(body), "user-supplied series", []
        try:
            r = sq.sprt_gaussian(x, _num(body, "mu0", 0.0, -1e9, 1e9), _num(body, "mu1", 0.001, -1e9, 1e9), _num(body, "sigma", 0.01, 1e-12, 1e9), _num(body, "alpha", 0.05, 1e-6, 0.5), _num(body, "beta", 0.2, 1e-6, 0.5))
        except ValueError as error:
            raise ApiError(str(error)) from None
        step = max(1, len(x) // 400)
        llr = r["log_likelihood_ratio"]
        out = {"decision": r["decision"], "stopping_index": r["stopping_index"], "n_used": r["n_used"], "n": len(x), "upper_boundary": r["upper_boundary"], "lower_boundary": r["lower_boundary"],
               "llr": llr[::step].tolist(), "llr_index": (np.arange(len(x))[::step] + 1).tolist(), "final_llr": float(llr[-1]), "assumptions": {"sprt_gaussian": r["assumptions"]},
               "reading": ("The test stopped and accepted H1 (mean mu1)." if r["decision"] == "accept_h1" else "The test stopped and accepted H0 (mean mu0)." if r["decision"] == "accept_h0" else "The test has not reached a boundary: continue observing.")
                          + " It assumes independent Gaussian observations with the declared sigma, which returns do not satisfy exactly."}
        return self._envelope("sequential_sprt", out, source, dn)

    def decay(self, body: dict) -> dict:
        """``POST /api/evidence/sequential/decay``: the first ``reference_days`` of a saved experiment's segment fix a reference mean; the rest is watched by an e-detector for a persistent fall of at least ``delta``."""
        _only(body, {"experiment", "segment", "column", "reference_days", "delta", "alpha", "bound", "direction"}, "/api/evidence/sequential/decay")
        col = str(body.get("column", "net"))
        if col not in ("net", "gross"):
            raise ApiError("column must be net or gross")
        sr = self._experiment_returns(str(body.get("experiment") or ""), str(body.get("segment", "validation")), col)
        r, dn = sr.to_numpy(), self._dropped(sr)
        ref_n = _num(body, "reference_days", 250, 30, 5000, integer=True)
        if len(r) < ref_n + 30:
            raise ApiError(f"{len(r)} days is too few for a {ref_n}-day reference and at least 30 days of monitoring")
        bound, alpha = _num(body, "bound", 0.2, 1e-9, 1e9), _num(body, "alpha", 0.001, 1e-8, 0.5)
        ref_mean = float(r[:ref_n].mean())
        watch = r[ref_n:]
        delta = _num(body, "delta", abs(ref_mean) / 2 if ref_mean else 0.001, 1e-9, bound)
        try:
            d = sq.e_detector(watch, ref_mean, -bound, bound, delta=delta, alpha=alpha, direction=str(body.get("direction", "decrease")))
        except ValueError as error:
            raise ApiError(str(error)) from None
        step = max(1, len(watch) // 400)
        out = {"reference_mean": ref_mean, "reference_days": ref_n, "monitored_days": len(watch), "delta": delta, "alpha": alpha, "alarm_index": d["alarm_index"], "estimated_change_index": d["estimated_change_index"],
               "statistic": np.log10(np.maximum(d["statistic"], 1e-300))[::step].tolist(), "statistic_index": (np.arange(len(watch))[::step] + 1).tolist(), "threshold_log10": float(np.log10(d["threshold"])),
               "guarantee": d["guarantee"], "assumptions": {"e_detector": d["assumptions"]},
               "reading": (f"Alarm after {d['alarm_index'] + 1} monitored day(s); the fall most plausibly began about day {d['estimated_change_index'] + 1}." if d["alarm_index"] is not None else "No alarm: no persistent fall of that size has been detected.")
                          + f" The reference ({ref_mean:.5f} per day) is itself estimated from {ref_n} days, so the run-length guarantee is approximate to that extent."}
        return self._envelope("sequential_decay", out, f"saved experiment {body['experiment']}, {body.get('segment', 'validation')} segment, {col} daily returns", dn)

    def simulate(self, body: dict) -> dict:
        """``POST /api/evidence/sequential/simulate {study, n_sims, seed}``: Monte Carlo evidence about the methods. Synthetic data; capped so that it answers in seconds."""
        _only(body, {"study", "n_sims", "seed"}, "/api/evidence/sequential/simulate")
        study = str(body.get("study") or "")
        if study not in SIM_LIMITS:
            raise ApiError(f"study must be one of {list(SIM_LIMITS)}")
        lo, hi = SIM_LIMITS[study]
        n = _num(body, "n_sims", lo, lo, hi, integer=True, label="n_sims")
        seed = _num(body, "seed", 2026, 0, 2**31 - 1, integer=True)
        if study == "peeking":
            out = ss.peeking_type1(n, n_max=300, seed=seed)
        elif study == "power":
            out = ss.power_and_delay(n_sims=n, n_max=600, seed=seed)
        elif study == "violations":
            out = ss.assumption_violations(n, n=300, seed=seed)
        elif study == "fdr":
            out = {"independent": ss.online_fdr(n, n_tests=250, rho=0.0, seed=seed), "correlated": ss.online_fdr(n, n_tests=250, rho=0.5, seed=seed + 1)}
        else:
            out = ss.var_es_backtests(n, n=750, seed=seed)
        out["study"], out["seed"] = study, seed
        return self._envelope("sequential_simulation", out, "synthetic simulation", ["Synthetic data: this shows how the methods behave under stated assumptions, not how any market behaves."])
