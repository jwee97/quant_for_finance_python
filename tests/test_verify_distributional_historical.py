"""Independent re-implementation of the historical ETF walk-forward study (docs section 12): fresh features, fresh baseline MLE, statsmodels QuantReg, own CRPS formulas.
HISTORICAL data, prediction only; no claim of an edge is made or supported here."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats
from statsmodels.regression.quantile_regression import QuantReg

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "raw" / "SPY.csv").exists(), reason="bundled ETF prices not present")

LV9 = np.array([0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975])
Q19 = np.linspace(0.05, 0.95, 19)


def my_features(r: np.ndarray) -> np.ndarray:
    s = pd.Series(r)

    def std(k):
        v = s.rolling(k).var(ddof=1)
        return np.log(np.sqrt(np.maximum(v, 1e-18)))

    return np.column_stack([r, s.rolling(5).mean(), s.rolling(21).mean(), std(5), std(21), std(63), np.abs(r), s.rolling(63).sum()])


def my_targets(r, h):
    c = np.r_[0.0, np.cumsum(r)]
    y = np.full(len(r), np.nan)
    for t in range(len(r) - h):
        y[t] = c[t + h + 1] - c[t + 1]
    return y


def crps_normal(y, mu, s):
    z = (y - mu) / s
    return s * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))


def crps_q(levels, q, y):
    edges = np.r_[0.0, (levels[1:] + levels[:-1]) / 2, 1.0]
    w = np.diff(edges)
    d = y[:, None] - q
    pb = np.where(d >= 0, levels * d, (levels - 1) * d)
    return 2 * (pb * w).sum(axis=1)


def fit_volscaled(z, y):
    mu = y.mean()
    e2 = (y - mu) ** 2
    f = lambda t: np.sum(t[0] + t[1] * z + 0.5 * e2 * np.exp(-2 * (t[0] + t[1] * z)))
    r = optimize.minimize(f, [np.log(y.std()) - z.mean(), 1.0], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 2000})
    return mu, r.x


def run(ticker="SPY", h=5, min_train=1000, refit_every=40):
    df = pd.read_csv(ROOT / "data" / "raw" / f"{ticker}.csv", parse_dates=["date"]).sort_values("date")
    r = np.log(df["adj_close"].astype(float)).diff().dropna().to_numpy()[-5000:]
    X, y = my_features(r), my_targets(r, h)
    T = len(r)
    origins = np.arange(max(min_train, 63) + h, T - h, h)
    base_c, base_q, qr_q = [], [], []
    for b0 in range(0, len(origins), refit_every):
        idx = origins[b0:b0 + refit_every]
        first = idx[0]
        rows = np.arange(62, first - h + 1)
        Xt, yt = X[rows], y[rows]
        assert not np.isnan(yt).any() and not np.isnan(Xt).any()
        mu, (a, b) = fit_volscaled(Xt[:, 4] + 0.5 * math.log(h), yt)
        sig = np.exp(a + b * (X[idx, 4] + 0.5 * math.log(h)))
        base_c += crps_normal(y[idx], mu, sig).tolist()
        base_q += crps_q(Q19, mu + sig[:, None] * stats.norm.ppf(Q19), y[idx]).tolist()
        m, s = Xt.mean(0), Xt.std(0)
        Z = np.column_stack([np.ones(len(rows)), (Xt - m) / s])
        Zn = np.column_stack([np.ones(len(idx)), (X[idx] - m) / s])
        raw = np.column_stack([Zn @ QuantReg(yt, Z).fit(q=t, max_iter=5000).params for t in LV9])
        raw = np.sort(raw, axis=1)
        q19 = np.array([np.interp(Q19, LV9, row) for row in raw])
        qr_q += crps_q(Q19, q19, y[idx]).tolist()
    return np.array(base_c), np.array(base_q), np.array(qr_q), len(origins)


def test_spy_5day_linear_qr_skill_reproduces_with_independent_code():
    base_c, base_q, qr_q, n = run("SPY", 5)
    skill = 1 - qr_q.mean() / base_q.mean()
    d = qr_q - base_q
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    p = 2 * stats.t.sf(abs(t), len(d) - 1)
    print({"n": n, "skill": skill, "dm_p": p, "base_crps": base_c.mean()})
    published = json.load(open(ROOT / "reports" / "distributional_studies.json"))["historical"]["SPY_h5"]
    assert n == published["n_origins"]
    assert base_c.mean() == pytest.approx(published["models"]["vol_scaled_normal"]["crps"], rel=0.01)
    assert skill == pytest.approx(published["models"]["linear_qr"]["crps_skill_vs_baseline"], abs=0.01)


def test_docs_label_unadjusted_p_values_and_make_no_edge_claim():
    doc = (ROOT / "docs" / "distributional_forecasting.md").read_text()
    low = doc.lower()
    assert "unadjusted" in low and "no claim of an edge" in low and "mostly negative result" in low
    hist = json.load(open(ROOT / "reports" / "distributional_studies.json"))["historical"]
    pos = [(k, m) for k, v in hist.items() for m, r in v["models"].items() if m != "vol_scaled_normal" and r["crps_skill_vs_baseline"] > 0 and r.get("dm_p", 1) < 0.05]
    total = sum(len(v["models"]) - 1 for v in hist.values())
    assert total == 28 and sorted(pos) == [("SPY_h5", "linear_qr"), ("SPY_h5", "pnn_t")]
    ps = {f"{k}/{m}": r["dm_p"] for k, v in hist.items() for m, r in v["models"].items() if "dm_p" in r}
    assert len(ps) == 28
    surv = [k for k, p in ps.items() if p < 0.05 / 28]
    assert "SPY_h5/pnn_t" not in surv                      # the second 'positive' result does not survive a Bonferroni correction over the 28 pairs
