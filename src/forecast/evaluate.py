"""Finding out how good each way of forecasting really is, by doing it the way it would have been done.

Walk forward over a stretch of recent history. At each origin (every ``step`` trading days) every method is given the prices up to that day and nothing later, forecasts the distribution of the return over the next
1, 5, 21 days (and the horizon you chose), and is scored against what then happened. A method is refitted only every ``refit_days`` (the fit is the slow part); in between it updates its state with each new day
and keeps the fitted numbers, which is what a live system would do. The scores (``forecast.scoring``) say how sharp and how right the distributions were, how often the outcome fell inside the ranges they gave, and
whether the means and directions they implied beat the random walk, which says nothing about direction.

A forecast is not a strategy: a method can describe the spread of returns well and make no money, and the other way round. This only asks how good the *forecast* is.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import hashlib
import json
import math
import time
import warnings
import zlib
from typing import Callable, Protocol

import numpy as np
import pandas as pd

from . import scoring as S
from .base import Forecast, ForecastError, History
from .registry import BASELINE, BLEND, BLEND_WEIGHTED, BLENDS, METHODS, VIEWS

LEVELS = S.LEVELS
COVERAGES = S.COVERAGES
MAX_HORIZON = 63
MIN_ORIGINS = 30
TRADING_DAYS = 252
HORIZONS = (1, 5, 21)
EFFORTS = {
    "quick": {"label": "Quick", "years": 4, "step": 21, "refit_days": 126, "n_paths": 500, "text": "Four years of forecasts, one every month, 500 simulated futures each: under a minute."},
    "standard": {"label": "Standard", "years": 8, "step": 10, "refit_days": 63, "n_paths": 1000, "text": "Eight years, a forecast every two weeks, 1,000 simulated futures each: a minute or two."},
    "thorough": {"label": "Thorough", "years": 12, "step": 5, "refit_days": 63, "n_paths": 2000, "text": "Twelve years, a forecast every week, 2,000 simulated futures each: several minutes."},
}
CONTROLS = {"gp_returns": "hull_white", "analog": "hull_white", "fhs": "garch", "hmm": "garch"}     # method -> the simpler method it must beat to have added anything
BENCH_DAYS = 1260                                  # the historical average each method's mean is compared with: five years of returns
FAN_PATHS = 4000
FAN_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99)
HIST_BINS = 41


@checked_counts(finite=('horizon',))
def scored_horizons(horizon: int) -> tuple[int, ...]:
    if not 1 <= int(horizon) <= MAX_HORIZON:
        raise ForecastError(f"the horizon must be between 1 and {MAX_HORIZON} trading days")
    return tuple(sorted(set(HORIZONS) | {int(horizon)}))


def _rng(seed: int, name: str, i: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), zlib.crc32(name.encode()), int(i)])


def _f(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


class _Tape:
    """What one method scored at every origin and horizon (NaN where it could not forecast, or the outcome is not known yet)."""

    def __init__(self, n_origins: int, n_h: int):
        shape = (n_origins, n_h)
        self.crps, self.hit50, self.hit90, self.below5, self.pit, self.mean, self.p_up, self.miss90 = (np.full(shape, np.nan) for _ in range(8))
        self.pinball = np.full(shape + (len(LEVELS),), np.nan)
        self.q05, self.q50, self.q95 = (np.full(shape, np.nan) for _ in range(3))                    # the forecast's own 5%, 50% and 95% quantiles, kept so the forecast can be drawn against what happened
        self.failures, self.fits, self.seconds = 0, 0, 0.0
        self.last_info: dict = {}
        self.last_error = ""


def combine(members: list[np.ndarray], rng: np.random.Generator, n: int) -> np.ndarray:
    """An equal-weight pool: the same number of draws from every member (a linear opinion pool)."""
    take = max(2, n // len(members))
    return np.concatenate([m[rng.choice(len(m), take, replace=len(m) < take)] for m in members])


def combine_weighted(members: dict[str, np.ndarray], weights: dict[str, float], rng: np.random.Generator, n: int) -> np.ndarray:
    """A linear opinion pool with unequal weights: from each member a number of draws proportional to its weight (at least one)."""
    parts = []
    for name, draws in members.items():
        take = max(1, int(round(n * weights[name])))
        parts.append(draws[rng.choice(len(draws), take, replace=len(draws) < take)])
    return np.concatenate(parts)


def inverse_loss_weights(losses: dict[str, np.ndarray], min_obs: int = 10) -> dict[str, float] | None:
    """Bates and Granger's (1969) weights from the average losses of each member: proportional to the inverse of the mean loss. ``None`` (so: equal weights) when a member has too few scored forecasts or a
    mean loss of zero."""
    means = {}
    for name, v in losses.items():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) < min_obs or v.mean() <= 0:
            return None
        means[name] = float(v.mean())
    inverse = {n: 1.0 / m for n, m in means.items()}
    total = sum(inverse.values())
    return {n: w / total for n, w in inverse.items()}


def settings_for(effort: str, history: History, names: list[str], horizon: int, *, years: float | None = None, step: int | None = None, refit_days: int | None = None, n_paths: int | None = None) -> dict:
    if effort not in EFFORTS:
        raise ForecastError(f"effort must be one of {', '.join(EFFORTS)}")
    e = EFFORTS[effort]
    hs = scored_horizons(horizon)
    need = max([METHODS[n].min_history for n in names if n in METHODS] + [260]) + 5
    last = history.n - 2
    usable = last - need
    span = min(int((years or e["years"]) * 252), usable)
    st = int(step or e["step"])
    if span < MIN_ORIGINS:
        raise ForecastError(f"the history is too short to evaluate these methods: they need {need} days of prices to learn from and at least {MIN_ORIGINS} more days to be tested on (there are {history.n}). Choose a longer history, or leave out the methods that need most.")
    st = max(1, min(st, span // (MIN_ORIGINS + 10)))
    return {"effort": effort, "horizons": hs, "years": span / 252.0, "span_days": span, "step": st, "refit_days": int(refit_days or e["refit_days"]), "n_paths": int(n_paths or e["n_paths"]), "need": need}


def _origins(history: History, cfg: dict) -> list[int]:
    last = history.n - 2
    lo = last - cfg["span_days"]
    return list(range(last, lo - 1, -cfg["step"]))[::-1]


@checked_counts(positive=('horizon',), whole=('horizon',))
def evaluate(history: History, names: list[str], horizon: int = 21, effort: str = "standard", seed: int = 0, progress: Callable[[str], None] | None = None,
             stop: Callable[[], bool] | None = None, **overrides) -> dict:
    """Walk-forward evaluation of ``names`` (method ids, and ``blend``) on ``history``. ``progress(text)`` is told where it is; ``stop()`` ends it after the origin it is on (what is done is scored and returned)."""
    names = [n for n in dict.fromkeys(names) if n != BASELINE]
    for n in names:
        if n not in METHODS and n not in BLENDS:
            raise ForecastError(f"unknown forecasting method '{n}'")
    run = [BASELINE] + names
    members = [n for n in run if n in METHODS]
    cfg = settings_for(effort, history, members, horizon, **overrides)
    hs, origins, n_paths = cfg["horizons"], _origins(history, cfg), cfg["n_paths"]
    hmax = max(hs)
    n_h = len(hs)
    j_head = hs.index(int(horizon))
    close = history.close
    realised = np.full((len(origins), n_h), np.nan)
    for oi, i in enumerate(origins):
        for j, hz in enumerate(hs):
            if i + hz < history.n:
                realised[oi, j] = math.log(close[i + hz] / close[i])
    bench = np.full((len(origins), n_h), np.nan)                          # the benchmark forecast of the average return: the mean of the last five years' returns, carried over the horizon
    logp = np.log(close)
    for oi, i in enumerate(origins):
        r = np.diff(logp[max(0, i - BENCH_DAYS):i + 1])
        bench[oi] = r.mean() * np.array(hs) if len(r) >= 250 else np.nan
    tapes = {n: _Tape(len(origins), n_h) for n in run}
    states: dict[str, object] = {}
    fitted_at: dict[str, int] = {}
    done = 0
    t_start = time.perf_counter()

    def score(name: str, oi: int, fc: Forecast) -> None:
        t = tapes[name]
        for j, hz in enumerate(hs):
            y = realised[oi, j]
            if not math.isfinite(y):
                continue
            x = fc.at(hz)
            t.crps[oi, j] = S.crps(x, y)[0]
            t.pinball[oi, j] = S.pinball(x, y)[0]
            t.hit50[oi, j] = float(S.interval_hits(x, y, 0.5)[0])
            t.hit90[oi, j] = float(S.interval_hits(x, y, 0.9)[0])
            t.miss90[oi, j] = float(S.interval_miss(x, y, 0.9)[0])
            t.below5[oi, j] = float(S.below_quantile(x, y, 0.05)[0])
            t.pit[oi, j] = S.pit(x, y)[0]
        for j, hz in enumerate(hs):                                          # the predictive mean and the chance of a rise do not need the outcome
            x = fc.at(hz)
            t.mean[oi, j], t.p_up[oi, j] = float(x.mean()), float((x > 0).mean())
            t.q05[oi, j], t.q50[oi, j], t.q95[oi, j] = (float(v) for v in np.quantile(x, (0.05, 0.5, 0.95)))

    for oi, i in enumerate(origins):
        if stop is not None and stop():
            break
        past = history.upto(i)
        got: dict[str, np.ndarray] = {}
        for name in run:
            if name in BLENDS:
                continue
            m, t = METHODS[name], tapes[name]
            t0 = time.perf_counter()
            try:
                with np.errstate(all="ignore"), warnings.catch_warnings():              # a degenerate stretch makes a method refuse; the refusal is counted, the numpy warning behind it is noise
                    warnings.simplefilter("ignore")
                    refit = name not in states or i - fitted_at[name] >= cfg["refit_days"] * (2 if m.heavy else 1)
                    if refit:
                        states[name] = m.fit(past.tail(m.window), hs)
                        fitted_at[name] = i
                        t.fits += 1
                    fc = m.predict(states[name], past.tail(m.lookback), hs, n_paths, _rng(seed, name, i))
                score(name, oi, fc)
                got[name] = fc.samples[:, :hmax]
                t.last_info = fc.info
            except (ForecastError, np.linalg.LinAlgError, FloatingPointError, ValueError) as error:
                t.failures += 1
                t.last_error = str(error)
                states.pop(name, None)                                       # try a fresh fit at the next origin
            t.seconds += time.perf_counter() - t0
        pool = {k: v for k, v in got.items() if k != BASELINE}
        for blend in (b for b in BLENDS if b in run):
            if len(pool) < 2:
                tapes[blend].failures += 1
                continue
            t0 = time.perf_counter()
            if blend == BLEND:
                draws = combine(list(pool.values()), _rng(seed, blend, i), n_paths)
            else:                                                            # weights from the forecasts whose outcome was already known at this origin
                known = [k for k in range(oi) if origins[k] + int(horizon) <= i]
                w = inverse_loss_weights({k: tapes[k].crps[known, j_head] for k in pool}) if known else None
                draws = combine_weighted(pool, w or {k: 1.0 / len(pool) for k in pool}, _rng(seed, blend, i), n_paths)
            score(blend, oi, Forecast(draws))
            tapes[blend].seconds += time.perf_counter() - t0
        done = oi + 1
        if progress is not None:
            progress(f"forecast {done} of {len(origins)} ({history.index[i].date() if history.index is not None else i}) · {time.perf_counter() - t_start:.0f} s")
    if done < MIN_ORIGINS:
        raise ForecastError(f"stopped after {done} forecasts: at least {MIN_ORIGINS} are needed to say anything")
    return _summarize(history, run, tapes, realised[:done], bench[:done], origins[:done], cfg, hs, horizon, done)


def _summarize(history: History, run: list[str], tapes: dict[str, _Tape], realised: np.ndarray, bench: np.ndarray, origins: list[int], cfg: dict, hs: tuple[int, ...], horizon: int, done: int) -> dict:
    base = tapes[BASELINE]
    step = cfg["step"]
    rows = {n: {"scores": {}} for n in run}
    for j, hz in enumerate(hs):
        stride = S.stride_for(hz, step)
        lag = stride - 1
        entries = {}
        for name in run:
            t = tapes[name]
            ok = np.isfinite(t.crps[:done, j]) & np.isfinite(base.crps[:done, j])
            n_ok = int(ok.sum())
            e = {"n": n_ok, "n_independent": int(math.ceil(n_ok / stride)) if n_ok else 0}
            if n_ok >= 10:
                e["crps"] = _f(t.crps[:done, j][ok].mean())
                e["crps_baseline"] = _f(base.crps[:done, j][ok].mean())
                e["skill"] = _f(S.skill(t.crps[:done, j][ok], base.crps[:done, j][ok])) if name != BASELINE else 0.0
                cmp = S.better_than(t.crps[:done, j][ok], base.crps[:done, j][ok], lag) if name != BASELINE else {"p": float("nan")}
                e["p"] = _f(cmp["p"])
                e["coverage"] = {"50": _f(np.nanmean(t.hit50[:done, j][ok])), "90": _f(np.nanmean(t.hit90[:done, j][ok]))}
                e["coverage_p"] = {"50": _f(S.binomial_p(t.hit50[:done, j][ok], 0.5, stride)), "90": _f(S.binomial_p(t.hit90[:done, j][ok], 0.9, stride))}
                e["stretch90"] = _f(S.conformal_stretch(t.miss90[:done, j][ok], 0.9))
                e["var5"] = _f(np.nanmean(t.below5[:done, j][ok]))
                e["var5_p"] = _f(S.binomial_p(t.below5[:done, j][ok], 0.05, stride))
                e["pit"] = [_f(v) for v in S.pit_histogram(t.pit[:done, j][ok])]
                e["pit_p"] = _f(S.pit_p(t.pit[:done, j][ok], stride))
                e["pinball"] = {str(q): _f(np.nanmean(t.pinball[:done, j, k][ok])) for k, q in enumerate(LEVELS)}
                if name in METHODS and METHODS[name].mean_signal or name in BLENDS:
                    y = realised[:, j][ok]
                    ms = S.mean_skill(y, t.mean[:done, j][ok], bench[:, j][ok], lag)
                    ds = S.direction_skill(y, t.p_up[:done, j][ok], lag)
                    e["mean"] = {"r2": _f(ms["r2"]), "p": _f(ms["p"]), "average": _f(np.nanmean(t.mean[:done, j][ok]))}
                    e["direction"] = {k: _f(v) for k, v in ds.items()}
            entries[name] = e
        ps = [entries[n].get("p", float("nan")) if n != BASELINE else float("nan") for n in run]
        adj = S.holm_adjust(ps)
        for n, a in zip(run, adj):
            if n != BASELINE and entries[n].get("p") is not None:
                entries[n]["p_adjusted"] = _f(a)
                entries[n]["beats_baseline"] = bool(entries[n].get("skill") is not None and entries[n]["skill"] > 0 and a < 0.05)
            rows[n]["scores"][str(hz)] = entries[n]
    controls = []
    for name, control in CONTROLS.items():
        if name in tapes and control in tapes:
            for j, hz in enumerate(hs):
                a, b = tapes[name].crps[:done, j], tapes[control].crps[:done, j]
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() >= 10:
                    cmp = S.better_than(a[ok], b[ok], S.stride_for(hz, step) - 1)
                    controls.append({"method": name, "control": control, "horizon": hz, "skill": _f(S.skill(a[ok], b[ok])), "p": _f(cmp["p"]), "n": int(ok.sum())})
    out_methods = []
    for name in run:
        t = tapes[name]
        view = METHODS[name].view() if name in METHODS else VIEWS[name]
        out_methods.append({**view, "scores": rows[name]["scores"], "failures": t.failures, "last_error": t.last_error, "fits": t.fits, "seconds": round(t.seconds, 1), "info": _plain(t.last_info)})
    dates = history.index
    j = hs.index(int(horizon))
    members = [n for n in run if n in METHODS and n != BASELINE]
    weights = inverse_loss_weights({n: tapes[n].crps[:done, j] for n in members}) if len(members) >= 2 else None
    gain, gain_scale = _cumulative_gain(run, tapes, done, j)
    series = _series(run, tapes, realised, done, j, [str(dates[i].date()) if dates is not None else i for i in origins], int(horizon))
    common = _common(run, tapes, done, hs, step)
    return {"horizons": list(hs), "headline": int(horizon), "baseline": BASELINE, "controls": controls, "methods": out_methods, "blend_weights": weights,
            "series": series, "common": common, "rolling": _rolling(series, run, S.stride_for(int(horizon), step)),
            "pairwise": _pairwise(run, tapes, done, j, S.stride_for(int(horizon), step) - 1, int(horizon)), "gain": gain, "gain_scale": gain_scale,
            "origin_dates": [str(dates[i].date()) if dates is not None else i for i in origins],
            "origins": {"count": done, "first": str(dates[origins[0]].date()) if dates is not None else origins[0], "last": str(dates[origins[-1]].date()) if dates is not None else origins[-1], "step_days": step,
                        "refit_days": cfg["refit_days"], "years": round(cfg["span_days"] / 252.0, 1), "paths": cfg["n_paths"], "history_days": history.n, "effort": cfg["effort"]}}


def _series(run: list[str], tapes: dict[str, _Tape], realised: np.ndarray, done: int, j: int, dates: list, horizon: int) -> dict:
    """What was forecast and what happened, origin by origin, at the headline horizon: the realised log return, and for each method its median and 5%/95% quantiles, mean, CRPS, whether the 90% range held it
    and its PIT value. ``null`` where a method made no forecast at that origin or the outcome is not yet known. The plots of forecast against outcome, the rolling errors and the common-sample comparison read these."""
    cut = lambda a: [_f(v) for v in a[:done, j]]
    return {"horizon": int(horizon), "dates": dates, "realised": cut(realised),
            "methods": {n: {"median": cut(tapes[n].q50), "q05": cut(tapes[n].q05), "q95": cut(tapes[n].q95), "mean": cut(tapes[n].mean), "crps": cut(tapes[n].crps), "hit90": cut(tapes[n].hit90), "pit": cut(tapes[n].pit)} for n in run}}


def _common(run: list[str], tapes: dict[str, _Tape], done: int, hs: tuple[int, ...], step: int) -> dict:
    """The comparison of methods on the dates every one of them forecast. A method that failed at some origins is scored on fewer dates than the others, and its average score is then not comparable with theirs:
    a method that could not forecast a turbulent month looks better for it. For each horizon this lists the origins all methods scored (``common``), what each method scored on those alone, its skill against the
    baseline there and in each half of them (a skill that exists in one half only is not a stable one), and how many origins each lost to failures or to a different horizon of data."""
    out = {}
    base = tapes[BASELINE]
    for j, hz in enumerate(hs):
        stack = np.vstack([np.isfinite(tapes[n].crps[:done, j]) for n in run])
        scorable = np.isfinite(base.crps[:done, j])                                          # the origins whose outcome is known and the baseline forecast
        mask = stack.all(axis=0)
        idx = np.flatnonzero(mask)
        half = len(idx) // 2
        stride = S.stride_for(hz, step)
        per = {}
        for n in run:
            own = np.isfinite(tapes[n].crps[:done, j])
            c, b = tapes[n].crps[:done, j][mask], base.crps[:done, j][mask]
            e = {"n_own": int(own.sum()), "n_common": int(mask.sum()), "lost": int((scorable & ~own).sum()), "crps_own": _f(np.nanmean(tapes[n].crps[:done, j][own])) if own.any() else None,
                 "crps_common": _f(c.mean()) if len(c) else None, "skill_own": _f(S.skill(tapes[n].crps[:done, j][own & scorable], base.crps[:done, j][own & scorable])) if (own & scorable).any() else None,
                 "skill_common": _f(S.skill(c, b)) if len(c) and n != BASELINE else (0.0 if len(c) else None),
                 "coverage90_common": _f(np.nanmean(tapes[n].hit90[:done, j][mask])) if len(c) else None}
            if n != BASELINE and len(idx) >= 20:
                k1, k2 = idx[:half], idx[half:]
                e["skill_first_half"] = _f(S.skill(tapes[n].crps[:done, j][k1], base.crps[:done, j][k1]))
                e["skill_second_half"] = _f(S.skill(tapes[n].crps[:done, j][k2], base.crps[:done, j][k2]))
                cmp = S.better_than(tapes[n].crps[:done, j][mask], base.crps[:done, j][mask], stride - 1)
                e["p_common"] = _f(cmp["p"])
            per[n] = e
        ps = [per[n].get("p_common", float("nan")) if n != BASELINE else float("nan") for n in run]
        for n, a in zip(run, S.holm_adjust(ps)):
            if n != BASELINE and per[n].get("p_common") is not None:
                per[n]["p_common_adjusted"] = _f(a)
        out[str(hz)] = {"horizon": hz, "n_scorable": int(scorable.sum()), "n_common": int(mask.sum()), "same_dates": bool(all(per[n]["n_own"] == int(scorable.sum()) for n in run)),
                        "first": int(idx[0]) if len(idx) else None, "last": int(idx[-1]) if len(idx) else None, "methods": per}
    return out


def _rolling(series: dict, run: list[str], stride: int, window: int = 24) -> dict:
    """Rolling measures at the headline horizon over the last ``window`` forecasts with an outcome: the median forecast's mean absolute error, the skill against the baseline (1 - CRPS ratio) and the share of
    outcomes inside the 90% range. A band for the coverage says how far from 90% a window of that many independent forecasts may be by chance (normal approximation, ``window / stride`` independent forecasts)."""
    y = np.array([np.nan if v is None else v for v in series["realised"]], dtype=float)
    n = len(y)
    arr = lambda m, k: np.array([np.nan if v is None else v for v in series["methods"][m][k]], dtype=float)
    base_crps = arr(BASELINE, "crps")
    out = {}
    for m in run:
        med, crps, hit = arr(m, "median"), arr(m, "crps"), arr(m, "hit90")
        mae, skill, cov = [], [], []
        for i in range(n):
            lo = max(0, i + 1 - window)
            w = slice(lo, i + 1)
            ok = np.isfinite(y[w]) & np.isfinite(med[w])
            mae.append(_f(np.mean(np.abs(y[w][ok] - med[w][ok]))) if ok.sum() >= 5 else None)
            okc = np.isfinite(crps[w]) & np.isfinite(base_crps[w])
            skill.append(_f(S.skill(crps[w][okc], base_crps[w][okc])) if okc.sum() >= 5 and m != BASELINE else None)
            okh = np.isfinite(hit[w])
            cov.append(_f(hit[w][okh].mean()) if okh.sum() >= 5 else None)
        out[m] = {"mae": mae, "skill": skill, "coverage90": cov}
    eff = max(window // max(stride, 1), 1)
    half = 1.96 * math.sqrt(0.9 * 0.1 / eff)
    return {"window": window, "independent_per_window": eff, "coverage_band": [_f(0.9 - half), _f(min(1.0, 0.9 + half))], "methods": out}


def _pairwise(run: list[str], tapes: dict[str, _Tape], done: int, j: int, lag: int, horizon: int) -> dict:
    """Every method against every other at the headline horizon: ``skill[a][b]`` is how far below ``b``'s average CRPS ``a``'s was (positive: ``a`` was better), ``p[a][b]`` the one-sided Diebold-Mariano
    p-value that ``a`` is better (Newey-West lag for the overlap of the forecasts). Unadjusted for the number of pairs: the page says so."""
    skill = [[None] * len(run) for _ in run]
    p = [[None] * len(run) for _ in run]
    for a, na in enumerate(run):
        for b, nb in enumerate(run):
            if a == b:
                continue
            x, y = tapes[na].crps[:done, j], tapes[nb].crps[:done, j]
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 10:
                skill[a][b] = _f(S.skill(x[ok], y[ok]))
                p[a][b] = _f(S.better_than(x[ok], y[ok], lag)["p"])
    return {"ids": list(run), "horizon": horizon, "skill": skill, "p": p}


def _cumulative_gain(run: list[str], tapes: dict[str, _Tape], done: int, j: int) -> tuple[dict, float | None]:
    """For each method the running sum, over the forecast origins, of how far its CRPS was below the random walk's, as a share of the random walk's average CRPS (the cumulative loss differential of
    Goyal and Welch 2008): a line that climbs is a method that kept beating the random walk, one that falls has been worse, and a line that rises and then goes flat stopped helping. An origin whose outcome
    is not yet known adds nothing. Returns the lines and the random walk's average CRPS they are measured in."""
    base = tapes[BASELINE].crps[:done, j]
    scale = float(np.nanmean(base)) if np.isfinite(base).any() else float("nan")
    out = {}
    for name in run:
        if name == BASELINE or not math.isfinite(scale) or scale <= 0:
            continue
        diff = base - tapes[name].crps[:done, j]
        out[name] = [_f(v) for v in np.cumsum(np.where(np.isfinite(diff), diff, 0.0)) / scale]
    return out, (scale if math.isfinite(scale) and scale > 0 else None)


def _plain(obj):
    """Fitted numbers as plain Python (the report is JSON)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return _f(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    return obj


def _terminal_histogram(samples: dict[str, np.ndarray], horizon: int) -> dict:
    """The distribution of the ``horizon``-day return of every method on common bins (the central 99.8% of all the draws pooled), as counts, so that the methods can be drawn on one axis."""
    ends = {name: x[:, horizon - 1] for name, x in samples.items()}
    pooled = np.concatenate(list(ends.values()))
    lo, hi = np.quantile(pooled, [0.001, 0.999])
    edges = np.linspace(lo, hi, HIST_BINS + 1)
    return {"horizon": int(horizon), "edges": [_f(e) for e in edges], "counts": {name: [int(c) for c in np.histogram(v, bins=edges)[0]] for name, v in ends.items()},
            "draws": {name: int(len(v)) for name, v in ends.items()}}


@checked_counts(positive=('horizon',), whole=('horizon',))
def forecast_now(history: History, names: list[str], horizon: int, n_paths: int = FAN_PATHS, seed: int = 0, progress: Callable[[str], None] | None = None, blend_weights: dict | None = None) -> dict:
    """Fit every method on the latest data and forecast from the last day: the fan of the price for each step up to ``horizon``, and a summary at each scored horizon."""
    names = [n for n in dict.fromkeys(names)]
    run = names if BASELINE in names else [BASELINE] + names
    hs = scored_horizons(horizon)
    last = float(history.close[-1])
    steps = max(hs)
    samples: dict[str, np.ndarray] = {}
    infos: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for k, name in enumerate(n for n in run if n not in BLENDS):
        m = METHODS[name]
        if progress is not None:
            progress(f"forecasting from {history.index[-1].date() if history.index is not None else 'the last day'}: {m.label} ({k + 1} of {len([n for n in run if n not in BLENDS])})")
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                state = m.fit(history.tail(m.window), hs)
                fc = m.predict(state, history.tail(m.lookback), hs, n_paths, _rng(seed, name, history.n))
            samples[name], infos[name] = fc.samples[:, :steps], _plain(fc.info)
        except (ForecastError, np.linalg.LinAlgError, FloatingPointError, ValueError) as error:
            errors[name] = str(error)
    pool = {k: v for k, v in samples.items() if k != BASELINE}
    for blend in (b for b in BLENDS if b in run):
        if len(pool) < 2:
            errors[blend] = "needs at least two other methods that could forecast"
            continue
        w = {k: blend_weights[k] for k in pool if blend_weights and k in blend_weights} if blend == BLEND_WEIGHTED else {}
        weighted = len(w) == len(pool) and abs(sum(w.values()) - 1.0) < 1e-6
        if blend == BLEND or not weighted:
            samples[blend] = combine(list(pool.values()), _rng(seed, blend, history.n), n_paths)
            infos[blend] = {"members": list(pool)} if blend == BLEND else {"members": list(pool), "weights": "equal: the evaluation had too few scored forecasts to weight by"}
        else:
            samples[blend] = combine_weighted(pool, w, _rng(seed, blend, history.n), n_paths)
            infos[blend] = {"members": list(pool), "weights": {k: round(v, 4) for k, v in w.items()}}
    out = {}
    for name, x in samples.items():
        q = np.quantile(x[:, :horizon], FAN_LEVELS, axis=0)
        view = METHODS[name].view() if name in METHODS else VIEWS[name]
        summary = {}
        for hz in hs:
            r = x[:, hz - 1]
            lo, md, hi = np.quantile(r, [0.05, 0.5, 0.95])
            tail = r[r <= lo]
            summary[str(hz)] = {"mean": _f(r.mean()), "median": _f(md), "q05": _f(lo), "q95": _f(hi), "p_up": _f((r > 0).mean()), "p_loss_5": _f((r < math.log(0.95)).mean()), "p_gain_5": _f((r > math.log(1.05)).mean()),
                                "sd": _f(r.std()), "vol_annual": _f(r.std() * math.sqrt(TRADING_DAYS / hz)), "es_05": _f(tail.mean()) if len(tail) else None}
        out[name] = {"id": name, "label": view["label"], "fan": {str(lv): [_f(last * math.exp(v)) for v in q[k]] for k, lv in enumerate(FAN_LEVELS)}, "summary": summary, "info": infos.get(name, {})}
    return {"last_price": last, "horizons": list(hs), "horizon": int(horizon), "methods": out, "errors": errors, "hist": _terminal_histogram(samples, horizon)}


# ------------------------------------------------------------------------------------------------------------------------------ P29.1.02: the fair benchmark protocol
class ProtocolError(ForecastError):
    """The fair-benchmark protocol refuses the run (missing baselines under the formal tier, unequal tuning budgets, too few origins)."""


REQUIRED_BASELINES = ("random_walk", "drift", "ar_bic")         # seasonal naive is not applicable to daily returns (stated in the result); ridge_ar is a recommended extra rung
TIERS = ("formal", "exploratory")
FAIR_METRICS = ("crps", "qlike", "pinball", "squared_error")


def horizon_loss(metric: str, draws, y: float) -> float:
    """One forecast's loss at the scored horizon. ``crps``: fair ensemble CRPS of the cumulative log-return draws. ``pinball``: mean pinball loss over ``scoring.LEVELS`` (quantile output).
    ``squared_error``: squared error of the draw mean (point/mean output). ``qlike``: variance output: the horizon variance forecast is the draws' sample variance ``v`` and the proxy is the realised
    squared cumulative return ``y**2`` (conditionally unbiased only if the conditional mean is ~0, an imperfect proxy: Patton 2011 shows QLIKE and MSE rank forecasts consistently under such a proxy);
    ``QLIKE = log v + y**2 / v`` (the additive constant of the normalised form is dropped, which changes no loss difference)."""
    x = np.asarray(draws, dtype=float).ravel()
    if metric == "crps":
        return float(S.crps(x, np.array([y]))[0])
    if metric == "pinball":
        return float(S.pinball(x, np.array([y])).mean())
    if metric == "squared_error":
        return float((x.mean() - y) ** 2)
    v = float(np.var(x, ddof=1))
    if not (v > 0.0 and math.isfinite(v)):
        raise ForecastError("non-positive variance forecast: QLIKE undefined")
    return math.log(v) + y * y / v


class EvidenceIdentity(Protocol):
    """What the fair protocol needs to stamp a run: a data fingerprint, a spec hash and the label of the unvalidated status. ``benchmarks.policy`` satisfies it structurally and is injected by
    ``research.ts_forecast`` (forecast may not import the layer-5 benchmark registry)."""
    UNVALIDATED: str

    def array_hash(self, *arrays) -> str: ...
    def identity_hash(self, spec: dict) -> str: ...


class _LocalEvidence:
    """Byte-identical to ``benchmarks.policy.array_hash`` / ``identity_hash`` (a test pins the equality), so injected and default runs carry the same hash."""
    UNVALIDATED = "unvalidated"

    @staticmethod
    def array_hash(*arrays) -> str:
        h = hashlib.sha256()
        for a in arrays:
            x = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
            h.update(str(x.shape).encode())
            h.update(x.tobytes())
        return h.hexdigest()[:16]

    @staticmethod
    def identity_hash(spec: dict) -> str:
        return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()[:16]


def _required_classes() -> dict:
    from .ts_baselines import ARBic, DriftMean                                      # noqa: PLC0415
    return {"random_walk": type(METHODS["random_walk"]), "drift": DriftMean, "ar_bic": ARBic}


def model_identity(m) -> dict:
    """A model's identity for the evidence record: its class and every simple (scalar / string / tuple) public attribute: hyperparameters, windows, minimum history and the declared tuning budget.
    Two models with the same name but different settings therefore carry different evidence identities."""
    def simple(v):
        if isinstance(v, (bool, int, float, str, type(None))):
            return v
        if isinstance(v, (tuple, list)) and all(isinstance(x, (bool, int, float, str, type(None))) for x in v):
            return list(v)
        return None
    attrs = {}
    for k in sorted(set(dir(m))):
        if k.startswith("_") or callable(getattr(type(m), k, None)) and not isinstance(getattr(type(m), k, None), property):
            continue
        try:
            v = simple(getattr(m, k))
        except Exception:                                                           # noqa: BLE001
            continue
        if v is not None or k in getattr(m, "__dict__", {}):
            attrs[k] = v
    out = {"class": f"{type(m).__module__}.{type(m).__qualname__}", "params": attrs}
    extra = _structured_identity(m, simple)
    if extra:
        out["structured"] = extra
    return out


def _structured_identity(m, simple) -> dict:
    """Identity of what ``simple`` cannot see: an ``options`` dict (VAR-family p, lam, rank ...), a ``panel`` frame (digest of its index, columns and values), and the settings of the regressor a ``factory``
    builds (a deep net's hidden size, epochs, learning rate, seed). Without these, two models with different settings would carry one evidence identity."""
    import hashlib

    extra = {}
    opts = getattr(m, "options", None)
    if isinstance(opts, dict) and opts:
        extra["options"] = {str(k): (simple(v) if simple(v) is not None else repr(v)) for k, v in sorted(opts.items(), key=lambda kv: str(kv[0]))}
    pan = getattr(m, "panel", None)
    if isinstance(pan, pd.DataFrame):
        hsh = hashlib.sha256()
        hsh.update(str(list(pan.columns)).encode())
        hsh.update(np.asarray(pan.index.asi8 if isinstance(pan.index, pd.DatetimeIndex) else pan.index.to_numpy()).tobytes())
        hsh.update(np.ascontiguousarray(pan.to_numpy(dtype=float)).tobytes())
        extra["panel_sha256"] = hsh.hexdigest()
        extra["panel_shape"] = list(pan.shape)
    fac = getattr(m, "factory", None)
    if callable(fac):
        try:
            inst = fac()
        except Exception:                                                           # noqa: BLE001
            inst = None
        if inst is not None:
            extra["factory_model"] = {"class": f"{type(inst).__module__}.{type(inst).__qualname__}", "params": {k: v for k, v in sorted(vars(inst).items()) if simple(v) is not None and not k.startswith("_")}}
    return extra


def default_baselines() -> dict:
    from .ts_baselines import TS_BASELINES
    return {"random_walk": METHODS["random_walk"], **{k: c() for k, c in TS_BASELINES.items()}}


@checked_counts(positive=('horizon','n_origins','n_paths','step'), whole=('horizon','n_origins','n_paths','step'))
def evaluate_fair(history: History, candidates: dict, horizon: int = 21, n_origins: int = 60, step: int = 10, refit_days: int = 63, n_paths: int = 500, seed: int = 0, tier: str = "formal",
                  baselines: dict | None = None, primary_metric: str = "crps", progress: Callable[[str], None] | None = None, evidence: "EvidenceIdentity | None" = None, purge_embargo: int | None = None, policy_ref: str | None = None) -> dict:
    """The fair benchmark protocol for time-series forecasters: EVERY model (candidates and baselines) is run on the identical rolling origins, the identical horizons, the identical information set (the history up
    to the origin), the same refit schedule (``refit_days``), the same loss (one of ``FAIR_METRICS`` at ``horizon``, pre-declared as ``primary_metric``; see :func:`horizon_loss`; HAR is a registry candidate and QLIKE the variance loss) and a declared equal tuning budget. Helpers (``_rng``,
    ``scored_horizons``, ``forecast.scoring``) are those of :func:`evaluate`; only the model set is generalised from the registry to any ``Forecaster``.

    ``tier='formal'``: every name in ``REQUIRED_BASELINES`` must be present in ``baselines`` (default: ``default_baselines()`` is NOT silently added: pass it, or the run is refused: fail closed). ``tier='exploratory'``
    runs without the requirement and stamps the result UNVALIDATED. Failed fits are kept (NaN loss, counted); a candidate that loses is reported as lost: nothing is filtered or re-run. No outperformance threshold is
    applied. The result carries the loss matrix (origins x models) for the comparison report (``research.ts_forecast.comparison_report``), the evidence identity hash and the validation status. No task-family policy is
    registered in ``benchmarks.policy`` yet (owner decision pending, see docs/phase_ii/ts_forecast_policy_proposal.md): a formal run is therefore never promotion-eligible.

    Purge and embargo. ``purge_embargo=None`` (default) accepts origins spaced closer than the horizon and labels the run overlapping. ``purge_embargo=e`` (an integer >= 0) ENFORCES that consecutive
    origins are at least ``horizon + e`` days apart: the target window of one origin (days ``i+1 .. i+horizon``) then never overlaps the target window or the information set of the next origin
    by construction, with ``e`` extra days of embargo between the end of one target window and the next origin; a smaller ``step`` is refused (fail closed). The setting is part of the
    evidence identity. Every model sees only the history up to the origin, so no training label ever lies inside a later target window.

    ``policy_ref`` (optional, default None) names the PROPOSED task-family policy id (docs/phase_ii/ts_forecast_policy_proposal.md, ``ts.forecast.protocol``). It is recorded in the status as
    ``proposed_policy_ref`` and nothing else: it neither registers a policy nor changes eligibility (promotion_eligible stays False until the owner registers the policy), and it is not part of the evidence hash."""
    bp = evidence if evidence is not None else _LocalEvidence()       # dependency inversion: the research layer injects ``benchmarks.policy``; the default is an identical local implementation

    if policy_ref is not None and (not isinstance(policy_ref, str) or not 1 <= len(policy_ref) <= 80):
        raise ForecastError("policy_ref must be a string of 1 to 80 characters (or None)")

    if tier not in TIERS:
        raise ProtocolError(f"tier must be one of {TIERS}")
    if primary_metric not in FAIR_METRICS:
        raise ProtocolError(f"primary_metric must be one of {FAIR_METRICS} (pre-declared before the run)")
    baselines = dict(baselines or {})
    if tier == "formal":
        missing = [b for b in REQUIRED_BASELINES if b not in baselines]
        if missing:
            raise ProtocolError(f"the formal tier requires the baselines {list(REQUIRED_BASELINES)}; missing {missing}: refused (fail closed)")
        wrong = {b: type(baselines[b]).__name__ for b, c in _required_classes().items() if type(baselines[b]) is not c}
        if wrong:
            raise ProtocolError(f"baseline slots must hold the baseline model itself, not another model under its name: {wrong} (expected {[c.__name__ for c in _required_classes().values()]}); refused (fail closed)")
    overlap = set(baselines) & set(candidates)
    if overlap:
        raise ProtocolError(f"a model cannot be both candidate and baseline: {sorted(overlap)}")
    models = {**baselines, **candidates}
    if not candidates:
        raise ProtocolError("no candidate model")
    budgets = {k: int(getattr(m, "tuning_budget", 0)) for k, m in models.items()}
    if len(set(budgets.values())) != 1:
        raise ProtocolError(f"unequal tuning budgets {budgets}: the protocol compares models at the same budget")
    horizon = int(horizon)
    if purge_embargo is not None:
        if isinstance(purge_embargo, bool) or not isinstance(purge_embargo, (int, np.integer)) or int(purge_embargo) < 0:
            raise ProtocolError("purge_embargo must be None or a non-negative integer number of days")
        if int(step) < horizon + int(purge_embargo):
            raise ProtocolError(f"purge/embargo enforced: origins must be at least horizon + embargo = {horizon + int(purge_embargo)} days apart, got step {int(step)}: refused (fail closed)")
    hs = scored_horizons(horizon)
    j = hs.index(horizon)
    need = max(m.min_history for m in models.values()) + 5
    last = history.n - 1 - max(hs)
    first = last - (int(n_origins) - 1) * int(step)
    if first < need:
        raise ProtocolError(f"the history ({history.n} days) is too short: {n_origins} origins every {step} days after {need} days of learning data are needed")
    origins = list(range(first, last + 1, int(step)))
    close = history.close
    realised = np.array([[math.log(close[i + hz] / close[i]) for hz in hs] for i in origins])
    loss = {k: np.full((len(origins), len(hs)), np.nan) for k in models}
    fails = {k: 0 for k in models}
    states, fit_calls, stale_used = {}, {k: 0 for k in models}, {k: 0 for k in models}
    sched_last = None                                   # ONE refit schedule for every model: a refit is attempted at an origin by all models alike, whatever failed before
    for oi, i in enumerate(origins):
        past = history.upto(i)
        refit = sched_last is None or i - sched_last >= int(refit_days)
        if refit:
            sched_last = i
        for name, m in models.items():
            try:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if refit:
                        fit_calls[name] += 1
                        try:
                            states[name] = m.fit(past.tail(m.window), hs)
                        except (ForecastError, np.linalg.LinAlgError, FloatingPointError, ValueError):
                            fails[name] += 1                                  # the failed fit is counted and the schedule is NOT changed
                            if name in states:
                                stale_used[name] += 1                         # explicit: the last good fit is reused until the next scheduled refit
                            else:
                                continue
                        used = getattr(m, "tuning_trials_used", None)
                        if used is not None and int(used) > budgets[name]:
                            raise ProtocolError(f"{name} used {int(used)} tuning trials but declared a budget of {budgets[name]}")
                    if name not in states:
                        continue
                    fc = m.predict(states[name], past.tail(m.lookback), hs, int(n_paths), _rng(seed, name, i))
                for jj, hz in enumerate(hs):
                    loss[name][oi, jj] = horizon_loss(primary_metric, fc.at(hz), realised[oi, jj])
            except ProtocolError:
                raise
            except (ForecastError, np.linalg.LinAlgError, FloatingPointError, ValueError):
                fails[name] += 1
        if progress is not None:
            progress(f"origin {oi + 1} of {len(origins)}")
    names = list(models)
    L = np.column_stack([loss[k][:, j] for k in names])
    complete = np.isfinite(L).all(axis=1)
    spec = {"kind": "ts_fair_protocol", "horizon": horizon, "horizons": list(hs), "origins": [int(o) for o in origins], "refit_days": int(refit_days), "n_paths": int(n_paths), "seed": int(seed),
            "primary_metric": primary_metric, "models": names, "baselines": sorted(baselines), "tuning_budget": budgets, "data": bp.array_hash(close), "tier": tier,
            "step": int(step), "purge_embargo": None if purge_embargo is None else int(purge_embargo), "model_identity": {k: model_identity(models[k]) for k in names}, "refit_schedule": "single common schedule",
            "dates": bp.array_hash(np.asarray(history.index.asi8 if history.index is not None else np.arange(history.n), dtype=np.float64)), "origin_dates": [str(history.index[i]) if history.index is not None else int(i) for i in origins],
            "high_low": bp.array_hash(history.high, history.low) if history.high is not None else None}
    exploratory = tier == "exploratory"
    status = {"tier": tier, "validation_status": bp.UNVALIDATED if exploratory else "protocol_complete_no_policy_verdict", "promotion_eligible": False,
              "promotion_blockers": (["exploratory tier: no benchmark was required"] if exploratory else []) + ["no task-family benchmark policy for time-series forecasting is registered in benchmarks.policy (owner decision pending)"],
              "proposed_policy_ref": policy_ref, "policy_registered": False, "label": ("UNVALIDATED (exploratory run): " if exploratory else "fair-protocol run, no registered policy verdict: ") + "no outperformance threshold is applied; results are retrospective on the supplied history"}
    return {"models": names, "baselines": sorted(baselines), "candidates": sorted(candidates), "horizon": horizon, "origins": origins, "origin_dates": [str(history.index[i].date()) if history.index is not None else i for i in origins],
            "loss": L, "loss_matrix_shape": list(L.shape), "n_complete_origins": int(complete.sum()), "failures": fails, "mean_loss": {k: _f(np.nanmean(L[:, a])) for a, k in enumerate(names)}, "mean_crps": {k: _f(np.nanmean(L[:, a])) for a, k in enumerate(names)} if primary_metric == "crps" else {},
            "primary_metric": primary_metric, "tuning_budget": budgets, "identity": {"spec": spec, "hash": bp.identity_hash(spec)}, "status": status,
            "step": int(step), "purge_embargo": None if purge_embargo is None else int(purge_embargo), "overlapping_targets": bool(int(step) < horizon), "fit_calls": fit_calls, "stale_state_reused": stale_used,
            "overlap_note": ("origins are spaced " + str(int(step)) + " days apart for a " + str(horizon) + "-day target: the targets OVERLAP; the run is accepted but every test on it must use the overlap-aware HAC lag (the comparison report derives it from this step); origin spacing is not a purge. Known limitation: in an independent verifier's simulation the end-to-end null rejection rate at horizon 21 and step 10 was 0.074, above the nominal level, so p-values from overlapping runs are somewhat too small; prefer step >= horizon for confirmatory comparisons") if int(step) < horizon else "targets do not overlap (origin spacing >= horizon)",
            "seasonal_naive": "not applicable to daily returns (no seasonal period claimed)", "evidence_class": "retrospective (bundled/user history) or synthetic: never prospective",
            "negative_results": "retained: every model's loss and every failed fit is reported; none dropped"}
