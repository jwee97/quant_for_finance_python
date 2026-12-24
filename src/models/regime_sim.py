"""Simulated regime data with known truth and the studies built on it (MASTER_SPEC section 9, evaluation): detection delay, false-alarm rate, F1 within a margin, parameter recovery of the HMM /
HSMM / BOCPD hazard, calibration of filtered regime probabilities, and the bias from using smoothed probabilities in a trading rule.

**Everything here is synthetic** (``source = "simulated"``): it measures how the methods behave when their assumptions hold (or are violated in a stated way), not how any market behaves. The
historical illustration (``historical_illustration``) reads an offline daily price file from ``data/raw`` and reports what the detectors say, **without** any performance claim: there is no
ground truth for market regimes, so nothing is scored.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import regime_bayes as rb
from . import regime_hmm as rh
from src.utils.timeparse import as_timestamp, read_csv_times

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


# ------------------------------------------------------------------------------------------------------------------------------------ generators
def simulate_changepoints(T: int, mean_run: float, level_sd: float = 3.0, vol_ratio: float = 1.0, seed: int = 0, min_run: int = 5) -> dict:
    """Piecewise-constant series: run lengths geometric (mean ``mean_run``, at least ``min_run``), each run a new N(level, 1) mean drawn from N(0, level_sd^2) and (if ``vol_ratio`` != 1) a
    standard deviation alternately 1 and ``vol_ratio``. Returns the series and the true change indices (the first observation of each new run)."""
    rng = np.random.default_rng(seed)
    x: list[float] = []
    cps: list[int] = []
    level, sd, flip = 0.0, 1.0, False
    while len(x) < T:
        n = max(min_run, int(rng.geometric(1.0 / mean_run)))
        x.extend(rng.normal(level, sd, n))
        cps.append(len(x))
        level = rng.normal(0.0, level_sd)
        if vol_ratio != 1.0:
            flip = not flip
            sd = vol_ratio if flip else 1.0
    cps = [c for c in cps if c < T]
    return {"x": np.array(x[:T]), "change_points": cps, "kind": "simulated"}


def f1_within_margin(true_cps, detected, margin: int, T: int | None = None) -> dict:
    """One-to-one matching of detections to true change points: a detection at time d matches the true change c if c <= d <= c + margin (a filtered detector cannot fire before the change; an alarm
    *before* it is a false alarm). Returns precision, recall, F1 and the delays of the matched pairs. Each true change and each detection is used at most once (greedy by time)."""
    true_cps = sorted(int(c) for c in true_cps)
    detected = sorted(int(d) for d in detected)
    used: set[int] = set()
    delays: list[int] = []
    for c in true_cps:
        for i, d in enumerate(detected):
            if i not in used and c <= d <= c + margin:
                used.add(i)
                delays.append(d - c)
                break
    tp = len(delays)
    prec = tp / len(detected) if detected else float("nan")
    rec = tp / len(true_cps) if true_cps else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if detected or true_cps else float("nan"))
    return {"precision": prec, "recall": rec, "f1": f1, "delays": delays, "n_true": len(true_cps), "n_detected": len(detected), "false_alarms": len(detected) - tp}


def _mean_se(v):
    v = np.asarray([a for a in v if np.isfinite(a)], float)
    return {"mean": float(v.mean()) if len(v) else None, "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None, "n": int(len(v))}


# ------------------------------------------------------------------------------------------------------------------------------------ studies
@checked_counts(positive=('n_sims',), whole=('n_sims',))
def detection_study(n_sims: int = 30, T: int = 400, mean_run: float = 100.0, level_sd: float = 3.0, seed: int = 0, threshold: float = 0.5, short: int = 5, margin: int = 20, kind: str = "student_t",
                    hazard: float | None = None, burn_in: int = 30) -> dict:
    """BOCPD alarm rule P(r_t <= ``short``) >= ``threshold`` on simulated changepoint series: delay, false alarms per 1000 observations, precision/recall/F1 within ``margin``; the same series with
    *no* change (``null``) give the false-alarm rate under the null. Alarms are first threshold crossings (filtered: each uses data up to its date)."""
    lam = float(hazard if hazard is not None else mean_run)
    rows, null_rows = [], []
    for i in range(n_sims):
        sim = simulate_changepoints(T + burn_in, mean_run, level_sd, 1.0, seed + 11 * i)
        out = rb.bocpd_online(sim["x"], kind, rb.ConstantHazard(lam), burn_in=burn_in, short_runs=(short,), keep="none")
        alarms = [a + burn_in for a in rb.alarm_times(out.short_mass[short], threshold, min_gap=margin // 2)]
        cps = [c for c in sim["change_points"] if c >= burn_in + 2]
        r = f1_within_margin(cps, alarms, margin)
        r["alarms_per_1000"] = 1000.0 * len(alarms) / T
        rows.append(r)
        rng = np.random.default_rng(seed + 10_000 + i)
        base = rng.normal(0, 1, T + burn_in)
        o0 = rb.bocpd_online(base, kind, rb.ConstantHazard(lam), burn_in=burn_in, short_runs=(short,), keep="none")
        null_rows.append(1000.0 * len(rb.alarm_times(o0.short_mass[short], threshold, min_gap=margin // 2)) / T)
    delays = [d for r in rows for d in r["delays"]]
    return {"kind": "simulated", "study": "detection", "n_sims": n_sims, "T": T, "mean_run": mean_run, "level_sd": level_sd, "threshold": threshold, "short_run": short, "margin": margin,
            "model": kind, "assumed_mean_run": lam, "delay": {**_mean_se(delays), "median": float(np.median(delays)) if delays else None},
            "precision": _mean_se([r["precision"] for r in rows]), "recall": _mean_se([r["recall"] for r in rows]), "f1": _mean_se([r["f1"] for r in rows]),
            "false_alarms_per_1000_under_change": _mean_se([1000.0 * r["false_alarms"] / T for r in rows]), "false_alarms_per_1000_null": _mean_se(null_rows),
            "n_true_changes": int(sum(r["n_true"] for r in rows)), "detected_changes": int(len(delays)),
            "note": "synthetic: Gaussian runs with a new mean at each change; detection uses filtered probabilities only"}


@checked_counts(positive=('n_sims',), whole=('n_sims',))
def hazard_recovery_study(n_sims: int = 12, T: int = 800, true_mean_run: float = 60.0, seed: int = 0, level_sd: float = 3.0) -> dict:
    """Does the marginal-likelihood hazard grid recover the generating mean run length? Reports the selected grid value and the log-ratio to the truth."""
    lam = (15, 30, 60, 120, 240, 480)
    picks = []
    for i in range(n_sims):
        sim = simulate_changepoints(T, true_mean_run, level_sd, 1.0, seed + 7 * i)
        res = rb.learn_constant_hazard(sim["x"], lambda: rb.StudentT(0.0, 0.1, 1.0, 1.0), lam)
        picks.append(res.best["hazard"]["mean_run_length"])
    picks = np.array(picks)
    return {"kind": "simulated", "study": "hazard_recovery", "n_sims": n_sims, "T": T, "true_mean_run": true_mean_run, "grid": list(lam), "selected": picks.tolist(),
            "median_selected": float(np.median(picks)), "share_within_factor_2": float(np.mean((picks >= true_mean_run / 2) & (picks <= true_mean_run * 2))),
            "log_ratio": _mean_se(np.log(picks / true_mean_run)), "note": "synthetic; the grid is coarse (factor 2) by design"}


@checked_counts(positive=('n_sims',), whole=('n_sims',))
def hmm_recovery_study(n_sims: int = 10, T: int = 1500, seed: int = 0, stay=(0.98, 0.95), sigma=(1.0, 3.0), hsmm: bool = False) -> dict:
    """Parameter recovery of the sticky HMM (self-transition probabilities, volatilities) and, with ``hsmm``, of the HSMM mean durations, on simulated chains."""
    A = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    err_stay, err_sig, err_dur = [], [], []
    for i in range(n_sims):
        s, y = rh.simulate_hmm(T, [0.5, 0.5], A, [0.0, 0.0], list(sigma), seed + 13 * i)
        fit = rh.fit_sticky_hmm(y, 2, seed=i, n_init=3).fit
        err_stay.append(np.abs(np.diag(fit.transmat) - np.array(stay)))
        err_sig.append(np.abs(np.sqrt(fit.covars.ravel()) - np.array(sigma)))
        if hsmm:
            dur = np.vstack([rh._geometric_pmf(a, 80) for a in stay])
            _, y2, _ = rh.simulate_hsmm(T, [0.5, 0.5], np.array([[0, 1.0], [1.0, 0]]), dur, [0.0, 0.0], list(sigma), seed + 17 * i)
            hs = rh.fit_hsmm(y2, 2, 80, n_iter=40, seed=i)
            true_mean = dur @ np.arange(1, 81)
            err_dur.append(np.abs(hs.mean_durations() - true_mean) / true_mean)
    out = {"kind": "simulated", "study": "hmm_recovery", "n_sims": n_sims, "T": T, "true_stay": list(stay), "true_sigma": list(sigma),
           "stay_abs_error": {"mean": np.mean(err_stay, axis=0).tolist(), "max": np.max(err_stay, axis=0).tolist()}, "sigma_abs_error": {"mean": np.mean(err_sig, axis=0).tolist(), "max": np.max(err_sig, axis=0).tolist()}}
    if hsmm:
        out["hsmm_mean_duration_relative_error"] = {"mean": np.mean(err_dur, axis=0).tolist(), "max": np.max(err_dur, axis=0).tolist()}
    return out


def _reliability(p, truth, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    ece = 0.0
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        conf, freq = float(p[m].mean()), float(truth[m].mean())
        z = 3.0
        c = (freq + z * z / (2 * n)) / (1 + z * z / n)
        h = z * np.sqrt(freq * (1 - freq) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        rows.append({"bin": b, "n": n, "mean_probability": conf, "frequency": freq, "wilson_low": float(c - h), "wilson_high": float(c + h)})
        ece += n / len(p) * abs(conf - freq)
    return rows, float(ece)


@checked_counts(positive=('n_sims', 'bins'), whole=('n_sims', 'bins'))
def calibration_study(n_sims: int = 20, T: int = 800, seed: int = 0, stay=(0.97, 0.94), sigma=(1.0, 2.5), fit_fraction: float = 0.5, bins: int = 10) -> dict:
    """Reliability of the *filtered* probability of the high-variance regime against the simulated truth, pooled over simulations: (a) with the true parameters (a correct filter is calibrated by
    construction: this checks the implementation), (b) with parameters fitted on the first ``fit_fraction`` of each series and filtering the remainder (the out-of-sample, tradable case).
    Also the *smoothed* probabilities (with true parameters), which are sharper but are not available in real time. Brier score and expected calibration error (ECE) are reported."""
    A = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    pt, pf, ps, tt, tf = [], [], [], [], []
    for i in range(n_sims):
        s, y = rh.simulate_hmm(T, [0.5, 0.5], A, [0.0, 0.0], list(sigma), seed + 5 * i)
        true_fit = rh.mr.HMMFit(np.array([0.5, 0.5]), A, np.zeros((2, 1)), np.array([[[sigma[0] ** 2]], [[sigma[1] ** 2]]]), 0.0)
        f = rh.filter_hmm(y, true_fit)["probs"][:, 1]
        sm = rh.smooth_hmm(y, true_fit)["probs"][:, 1]
        pt.append(f)
        ps.append(sm)
        tt.append(s)
        k = int(T * fit_fraction)
        fit = rh.fit_sticky_hmm(y[:k], 2, seed=i, n_init=3).fit
        pf.append(rh.filter_hmm(y, fit)["probs"][k:, 1])
        tf.append(s[k:])
    pt, ps, tt, pf, tf = (np.concatenate(a) for a in (pt, ps, tt, pf, tf))
    out = {"kind": "simulated", "study": "calibration", "n_sims": n_sims, "T": T, "stay": list(stay), "sigma": list(sigma), "fit_fraction": fit_fraction}
    for name, p, t, info, probs_kind in (("filtered_true_parameters", pt, tt, "known", "filtered"), ("filtered_fitted_out_of_sample", pf, tf, "estimated_before", "filtered"), ("smoothed_true_parameters", ps, tt, "known", "smoothed")):
        rel, ece = _reliability(p, t.astype(float), bins)
        out[name] = {"probability_kind": probs_kind, "parameters": info, "reliability": rel, "ece": ece, "brier": float(np.mean((p - t) ** 2)), "n": int(len(p)),
                     "accuracy_at_0_5": float(np.mean((p > 0.5) == (t == 1)))}
    return out


@checked_counts(positive=('n_sims',), whole=('n_sims',))
def smoothing_bias_demo(n_sims: int = 60, T: int = 600, seed: int = 0, calm_mean: float = 0.0006, stress_mean: float = -0.0010, calm_vol: float = 0.007, stress_vol: float = 0.02,
                        stay=(0.985, 0.95)) -> dict:
    """The look-ahead bias of trading on smoothed regime probabilities, on synthetic returns with known regimes. Rule: hold the asset on day t+1 iff P(calm | information) at the close of day t is
    above 0.5. With *filtered* probabilities that is implementable; with *smoothed* probabilities (conditioning on the whole sample, hence on day t+1's return) it is not, and it looks better.
    Parameters are the true ones in both cases, so the comparison isolates the smoothing look-ahead. Reports annualised Sharpe ratios averaged over simulations with standard errors."""
    A = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    fit = rh.mr.HMMFit(np.array([0.5, 0.5]), A, np.array([[calm_mean], [stress_mean]]), np.array([[[calm_vol ** 2]], [[stress_vol ** 2]]]), 0.0)
    res = {"filtered": [], "smoothed": [], "oracle": [], "buy_and_hold": []}
    agree = []
    for i in range(n_sims):
        s, _ = rh.simulate_hmm(T, [0.5, 0.5], A, [0, 0], [1, 1], seed + 3 * i)
        rng = np.random.default_rng(seed + 100_000 + i)
        r = np.where(s == 0, rng.normal(calm_mean, calm_vol, T), rng.normal(stress_mean, stress_vol, T))
        f = rh.filter_hmm(r, fit)["probs"][:, 0]
        sm = rh.smooth_hmm(r, fit)["probs"][:, 0]
        nxt = r[1:]
        def sharpe(pos):
            x = pos * nxt
            return float(np.sqrt(252) * x.mean() / x.std(ddof=1)) if x.std() > 0 else 0.0
        res["filtered"].append(sharpe((f[:-1] > 0.5).astype(float)))
        res["smoothed"].append(sharpe((sm[:-1] > 0.5).astype(float)))
        res["oracle"].append(sharpe((s[:-1] == 0).astype(float)))
        res["buy_and_hold"].append(sharpe(np.ones(T - 1)))
        agree.append(float(np.mean((f > 0.5) == (sm > 0.5))))
    diff = np.array(res["smoothed"]) - np.array(res["filtered"])
    return {"kind": "simulated", "study": "smoothing_bias", "n_sims": n_sims, "T": T, "annualised_sharpe": {k: _mean_se(v) for k, v in res.items()},
            "smoothed_minus_filtered": _mean_se(diff), "share_of_sims_smoothed_better": float(np.mean(diff > 0)), "label_agreement_filtered_vs_smoothed": float(np.mean(agree)),
            "note": "synthetic returns with true parameters. The smoothed rule uses day t+1's return in the day-t probability: it is not implementable, and its apparent edge is look-ahead, not skill."}


# ------------------------------------------------------------------------------------------------------------------------------------ historical illustration
def available_tickers() -> list[str]:
    return sorted(p.stem for p in RAW.glob("*.csv") if re.fullmatch(r"[A-Z0-9.\-]{1,10}", p.stem))


def load_daily_returns(ticker: str) -> pd.Series:
    """Daily log returns of the adjusted close from ``data/raw/<ticker>.csv`` (offline; nothing is fetched)."""
    if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", ticker or "") or ticker not in available_tickers():
        raise ValueError(f"{ticker!r} is not in the offline price store; available: {available_tickers()}")
    df = read_csv_times(RAW / f"{ticker}.csv", usecols=["date", "adj_close"], time_columns=["date"]).dropna()
    px = df.set_index("date")["adj_close"].astype(float)
    r = np.log(px).diff().dropna()
    return r[np.isfinite(r)]


def historical_illustration(ticker: str = "SPY", start: str | None = "2006-01-01", end: str | None = None, fit_fraction: float = 0.5, hazard: float = 250.0, burn_in: int = 250, short: int = 5, threshold: float = 0.5) -> dict:
    """What the detectors say about one offline daily return series. **No ground truth exists for market regimes, so nothing is scored and no performance is claimed.** BOCPD (Student-t, constant
    hazard) is filtered; the 2-state HMM is fitted on the first ``fit_fraction`` of the sample and *filters* the rest (out of sample), and its smoothed probabilities (full-sample fit) are shown
    for comparison only."""
    r = load_daily_returns(ticker)
    if start:
        r = r[r.index >= as_timestamp(start)]
    if end:
        r = r[r.index <= as_timestamp(end)]
    if len(r) < burn_in + 400:
        raise ValueError("not enough history in the requested window")
    x = r.to_numpy() * 100.0
    out = rb.bocpd_online(x, "student_t", rb.ConstantHazard(hazard), burn_in=burn_in, short_runs=(short,), keep="binned")
    dates = r.index[burn_in:]
    mass = out.short_mass[short]
    alarm_idx = rb.alarm_times(mass, threshold, min_gap=10)
    k = int(len(x) * fit_fraction)
    fit = rh.fit_sticky_hmm(x[:k], 2, seed=0, n_init=3).fit
    filt = rh.filter_hmm(x, fit)["probs"][:, 1]
    full = rh.fit_sticky_hmm(x, 2, seed=0, n_init=3).fit
    smooth = rh.smooth_hmm(x, full)["probs"][:, 1]
    return {"kind": "historical", "ticker": ticker, "source": "platform offline price store (data/raw)", "first": str(r.index[0].date()), "last": str(r.index[-1].date()), "n": int(len(x)),
            "bocpd": {"probability_kind": "filtered", "model": "student_t", "hazard": out.hazard, "dates": [str(d.date()) for d in dates], "short_run_mass": mass.tolist(), "short_run": short,
                      "expected_run_length": out.expected_run_length.tolist(), "bin_edges": list(out.bin_edges), "run_length_binned": out.binned.tolist(),
                      "alarm_dates": [str(dates[i].date()) for i in alarm_idx], "alarm_threshold": threshold},
            "hmm": {"dates": [str(d.date()) for d in r.index], "filtered_high_vol": {"probability_kind": "filtered", "parameters": "estimated_before (fitted on the first part only)", "fit_through": str(r.index[k - 1].date()),
                                                                                  "values": filt.tolist(), "out_of_sample_from": str(r.index[k].date())},
                    "smoothed_high_vol": {"probability_kind": "smoothed", "parameters": "estimated_full_sample", "values": smooth.tolist(), "note": "retrospective; not tradable"},
                    "sigma_percent": np.sqrt(fit.covars.ravel()).tolist(), "stay": np.diag(fit.transmat).tolist()},
            "note": "A historical illustration of detector output. No regime truth exists to score against and no trading performance is claimed."}
