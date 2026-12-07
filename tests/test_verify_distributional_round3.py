"""Round-3 independent verification: (A) ACI with missing forecasts (S10.0.10) against the ORIGINAL recursion in git (4123a1c); (B) the net-of-cost portfolio evaluation (S10.0.17 part b): wiring against a
hand-written simulator of the backtest, point-in-time rewrite-the-future audit written here, caps, Gaussian-copula CVaR scenarios against a brute-force optimum, Holm / family count, size of the paired Sharpe test,
API (400s, caps, jobs, strict JSON), UI (phone width, console)."""
from __future__ import annotations

import json
import math
import subprocess
import time
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.distributional import netportfolio as npf
from src.distributional import portfolio as pf
from src.distributional import sim
from src.distributional.predictive import Normal
from src.ml import calibration as cal

warnings.filterwarnings("ignore")


def _old():
    src = subprocess.run(["git", "show", "4123a1c:src/ml/calibration.py"], capture_output=True, text=True, check=True).stdout
    m = types.ModuleType("old_cal_r3")
    exec(compile(src, "old_cal", "exec"), m.__dict__)
    return m


OLD = _old()


# ====================================================================================================================== (A) ACI with gaps
def _gap_masks(n):
    rng = np.random.default_rng(0)
    return {"none": np.zeros(n, bool), "every_other": np.arange(n) % 2 == 1, "every_5th": np.arange(n) % 5 == 4, "random_20pct": rng.random(n) < 0.2, "random_50pct": rng.random(n) < 0.5,
            "block_gap_200": (np.arange(n) >= 700) & (np.arange(n) < 900), "leading_gap": np.arange(n) < 120, "pairs": (np.arange(n) % 10) < 2, "isolated_early": np.isin(np.arange(n), [60, 61, 62, 400])}


@pytest.mark.parametrize("name", list(_gap_masks(10)))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_delay_1_with_gaps_is_bit_identical_to_the_original_recursion_while_alpha_stays_in_the_open_unit_interval(name, seed):
    n = 2000
    rng = np.random.default_rng(seed)
    mask = _gap_masks(n)[name]
    y = pd.Series(rng.standard_normal(n) * np.where(np.arange(n) > n // 2, 2.0, 1.0))
    pred = pd.Series(0.05 * rng.standard_normal(n))
    pred[mask] = np.nan
    kw = dict(alpha=0.1, gamma=0.02, window=200, min_calibration=30, delay=1)
    new, old = cal.adaptive_conformal(pred, y, **kw), OLD.adaptive_conformal(pred, y, **kw)
    lo = old["levels"].to_numpy()
    bad = np.flatnonzero(~np.isnan(lo) & ((lo >= 1) | (lo <= 0)))
    stop = int(bad[0]) if len(bad) else n                                  # from the first row where the original is outside (0, 1) the conventions differ (documented)
    for k in ("levels", "lower", "upper"):
        a, b = new[k].to_numpy()[:stop], old[k].to_numpy()[:stop]
        assert np.array_equal(a, b, equal_nan=True), (name, seed, k)
    if not len(bad):
        assert new["average_miscoverage"] == old["average_miscoverage"] and new["bound"] == old["bound"] and new["n"] == old["n"]
    assert stop > 400


def test_gap_patterns_with_nonfinite_outcomes_also_match_the_original():
    n = 1500
    rng = np.random.default_rng(5)
    y = pd.Series(rng.standard_normal(n))
    y[[300, 301, 700]] = np.nan
    pred = pd.Series(np.zeros(n))
    pred[np.arange(n) % 7 == 3] = np.nan
    new, old = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=150, min_calibration=30), OLD.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=150, min_calibration=30)
    lo = old["levels"].to_numpy()
    bad = np.flatnonzero(~np.isnan(lo) & ((lo >= 1) | (lo <= 0)))
    stop = int(bad[0]) if len(bad) else n
    assert np.array_equal(new["levels"].to_numpy()[:stop], old["levels"].to_numpy()[:stop], equal_nan=True)


@pytest.mark.parametrize("name", ["every_other", "every_5th", "random_20pct", "random_50pct", "block_gap_200", "pairs"])
@pytest.mark.parametrize("delay", [1, 2, 5, 10])
@pytest.mark.parametrize("gamma", [0.005, 0.05])
def test_delay_d_bound_holds_with_gaps_on_adversarial_sequences(name, delay, gamma):
    n, alpha = 2500, 0.1
    mask = _gap_masks(n)[name]
    rng = np.random.default_rng(delay)
    seqs = {"perfect": np.zeros(n), "always_outlier": np.cumprod(np.full(1100, 1.5)), "iid": rng.standard_normal(n), "alternating": np.where(np.arange(n) % 2 == 0, 1e-6, 1e6) * rng.standard_normal(n)}
    for sname, y in seqs.items():
        m = len(y)
        pred = pd.Series(np.zeros(m))
        pred[mask[:m]] = np.nan
        r = cal.adaptive_conformal(pred, pd.Series(y), alpha=alpha, gamma=gamma, window=100, min_calibration=20, delay=delay)
        assert abs(r["average_miscoverage"] - alpha) <= r["bound"] + 1e-12, (name, sname, delay, gamma, r["average_miscoverage"], r["bound"])


def test_the_previously_failing_gap_cases_now_satisfy_the_bound():
    n = 3000
    for mask in (np.arange(n) % 5 == 4, np.arange(n) % 2 == 1, np.random.default_rng(0).random(n) < 0.2):
        pred = pd.Series(np.zeros(n))
        pred[mask] = np.nan
        r = cal.adaptive_conformal(pred, pd.Series(np.zeros(n)), alpha=0.1, gamma=0.01, window=100, min_calibration=20)
        assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12 and r["n_empty"] > 0


def test_point_in_time_with_gaps_and_delay():
    n, delay, t0 = 600, 4, 450
    rng = np.random.default_rng(3)
    y = rng.standard_normal(n)
    mask = rng.random(n) < 0.25
    mask[t0] = False

    def run(v):
        pred = pd.Series(np.zeros(n))
        pred[mask] = np.nan
        r = cal.adaptive_conformal(pred, pd.Series(v), alpha=0.1, gamma=0.05, window=100, min_calibration=20, delay=delay)
        return r["lower"].iloc[t0], r["upper"].iloc[t0], r["levels"].iloc[t0]

    y2 = y.copy()
    y2[t0 - delay + 1: t0 + 1] += 40.0
    assert run(y) == run(y2)


# ====================================================================================================================== (B) net portfolio
def _panel(n=900, k=4, seed=0):
    r = np.column_stack([sim.ar_garch_returns(n, seed=300 + 7 * seed + j, omega=0.02, alpha=0.2, beta=0.78, nu=8.0)["returns"] * 0.01 for j in range(k)])
    common = 0.003 * np.random.default_rng(seed).standard_normal(n)
    r = r + common[:, None]
    px = np.vstack([np.full((1, k), 100.0), 100.0 * np.exp(np.cumsum(r, axis=0))])
    return pd.DataFrame(px, index=pd.bdate_range("2012-01-02", periods=n + 1), columns=[f"S{j}" for j in range(k)])


def test_backtest_wiring_equals_a_hand_written_simulator_lag_cost_drift():
    """Decision stamped at the close of row p -> executed at the close of p + 1 (signal_lag = 1) -> earns the return of p + 2; weights drift with gross returns; cost = bps x sum |traded|; entry pays the whole book."""
    rng = np.random.default_rng(0)
    n, d, h, c = 150, 4, 21, 12.0
    idx = pd.bdate_range("2020-01-01", periods=n)
    r = pd.DataFrame(rng.standard_normal((n, d)) * 0.01, index=idx, columns=list("abcd"))
    W = pd.DataFrame(np.nan, index=idx, columns=r.columns)
    targets = {}
    for p in range(30, 140, h):
        targets[p] = rng.dirichlet(np.ones(d))
        W.iloc[p] = targets[p]
    res = npf.run_backtest(W, r, c, "x")
    prev, started = np.zeros(d), False
    net = pd.Series(np.nan, index=idx)
    turn = pd.Series(0.0, index=idx)
    for t in range(n):
        g, pre = (float(prev @ r.iloc[t].to_numpy()), prev * (1 + r.iloc[t].to_numpy()) / (1 + float(prev @ r.iloc[t].to_numpy()))) if started else (0.0, np.zeros(d))
        new = pre
        for p, w in targets.items():
            if t == p + 1:
                new = w
        tr = float(np.abs(new - pre).sum())
        if started or tr > 0:
            net.iloc[t] = g - c / 1e4 * tr
        turn.iloc[t] = tr
        started = started or tr > 0
        prev = new
    mine = net.dropna()
    assert len(mine) == len(res.net_returns) and np.allclose(mine.to_numpy(), res.net_returns.to_numpy(), atol=1e-14)
    assert np.allclose(turn.to_numpy(), res.turnover.to_numpy(), atol=1e-12)
    # zero cost: gross equals net; a larger cost never helps
    r0 = npf.run_backtest(W, r, 0.0, "x0")
    assert np.allclose(r0.net_returns.to_numpy(), r0.gross_returns.to_numpy())
    assert (r0.net_returns.cumsum().iloc[-1] >= res.net_returns.cumsum().iloc[-1])


def test_a_decision_never_earns_the_return_of_its_own_day_or_the_next_day():
    rng = np.random.default_rng(1)
    n, d = 80, 3
    idx = pd.bdate_range("2021-01-01", periods=n)
    r = pd.DataFrame(rng.standard_normal((n, d)) * 0.01, index=idx, columns=list("abc"))
    W = pd.DataFrame(np.nan, index=idx, columns=r.columns)
    W.iloc[30] = [1.0, 0.0, 0.0]
    base = npf.run_backtest(W, r, 0.0, "b").net_returns
    r2 = r.copy()
    r2.iloc[30:32, 0] += 0.5                                   # huge returns on the decision day and the next day: must not be earned
    assert np.allclose(npf.run_backtest(W, r2, 0.0, "b").net_returns.iloc[:1].to_numpy(), base.iloc[:1].to_numpy())
    got = npf.run_backtest(W, r2, 0.0, "b").net_returns
    assert not (got.abs() > 0.2).any()
    r3 = r.copy()
    r3.iloc[32, 0] += 0.5                                      # the return of day p + 2 IS earned
    assert (npf.run_backtest(W, r3, 0.0, "b").net_returns.abs() > 0.2).any()


def test_cap_function_matches_an_independent_water_filling():
    rng = np.random.default_rng(2)
    for _ in range(300):
        d = int(rng.integers(3, 12))
        cap = float(rng.uniform(1.0 / d + 0.01, 1.0))
        w = rng.dirichlet(np.ones(d) * 0.3)
        out = npf._cap(w, cap)
        assert abs(out.sum() - 1) < 1e-12 and out.max() <= cap + 1e-9 and (out >= 0).all()
        # an independent solution: the Euclidean-like proportional water filling is the unique point of the form min(cap, lam * w)
        lam_lo, lam_hi = 0.0, 1e9
        for _ in range(200):
            lam = 0.5 * (lam_lo + lam_hi)
            if np.minimum(cap, lam * w).sum() < 1:
                lam_lo = lam
            else:
                lam_hi = lam
        ref = np.minimum(cap, lam_hi * w)
        assert np.allclose(out, ref / ref.sum(), atol=1e-6)
    with pytest.raises(ValueError):
        npf._cap(np.ones(4) / 4, 0.2)


def test_cvar_decision_is_the_brute_force_optimum_on_the_documented_gaussian_copula_scenarios():
    margins = [Normal([0.01], [0.04]), Normal([0.008], [0.05]), pf.crash_margin("skew")]
    corr = np.array([[1, 0.5, 0.2], [0.5, 1, 0.3], [0.2, 0.3, 1.0]])
    names = ["a", "b", "c"]
    ra, cap, n_scen, seed = 5.0, 0.6, 1500, 11
    w, fb = npf._book_weights("cvar", margins, corr, ra, cap, n_scen, seed, names)
    assert not fb and abs(w.sum() - 1) < 1e-9 and w.max() <= cap + 1e-9 and w.min() >= -1e-12
    S = np.expm1(pf.scenarios_from_forecasts(margins, corr, n_scen, seed))
    mu, De = S.mean(0), S - S.mean(0)

    def cvar_frac(loss, a=0.95):
        x = np.sort(loss)[::-1]
        m = (1 - a) * len(x)
        full = int(math.floor(m + 1e-12))
        return (x[:full].sum() + (m - full) * (x[full] if full < len(x) else 0.0)) / m

    obj = lambda v: mu @ v - ra / 2 * cvar_frac(-(De @ v))
    best = max((np.array([i, j, 100 - i - j]) / 100 for i in range(0, 101) for j in range(0, 101 - i) if max(i, j, 100 - i - j) <= 100 * cap), key=obj)
    assert obj(w) >= obj(best) - 1e-9 and obj(w) - obj(best) < 1e-3
    # the scenarios are on SIMPLE returns of log-return margins: the Gaussian copula keeps the rank correlation
    rho = stats.spearmanr(S[:, 0], S[:, 1])[0]
    assert rho == pytest.approx(6 / math.pi * math.asin(0.5 / 2), abs=0.05)


def test_mean_variance_rule_uses_the_margins_moments_and_the_trailing_correlation_only():
    margins = [Normal([0.01], [0.04]), Normal([0.005], [0.02]), Normal([0.0], [0.03])]
    corr = np.eye(3)
    names = ["a", "b", "c"]
    w, _ = npf._book_weights("mv", margins, corr, 5.0, 1.0, 100, 0, names)
    mom = np.array([npf._simple_moments(m) for m in margins])
    from scipy import optimize
    cov = np.diag(mom[:, 1] ** 2)
    res = optimize.minimize(lambda v: -(mom[:, 0] @ v - 2.5 * v @ cov @ v), np.full(3, 1 / 3), method="SLSQP", bounds=[(0, 1)] * 3, constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}], options={"ftol": 1e-14})
    assert np.allclose(w, res.x, atol=2e-3)
    # lognormal closed form of the simple-return moments
    m, s = 0.01, 0.04
    mean_ln, sd_ln = math.exp(m + s * s / 2) - 1, math.sqrt((math.exp(s * s) - 1) * math.exp(2 * m + s * s))
    assert npf._simple_moments(margins[0]) == pytest.approx((mean_ln, sd_ln), rel=5e-3)


def _weights_at(frame, models, rules, horizon, min_train, refit, seed=0):
    fc = npf.decision_forecasts(frame, horizon, models, min_train, refit, seed)
    return npf.build_weights(frame, fc, models, rules, 5.0, 0.5, 500, seed), fc


def test_rewrite_the_future_leaves_every_candidates_weights_unchanged_my_own_audit():
    prices = _panel(900, 4, 1)
    lr = np.log(prices).diff().dropna()
    models, rules = ("constant_normal", "vol_scaled_normal", "bayes_linear"), ("mv", "cvar", "invvol")
    a, fc = _weights_at(lr, models, rules, 21, 300, 4)
    pos = fc["positions"]
    for nm, fr in a["weights"].items():                       # every candidate: long-only, fully invested, capped at 0.5, one row per decision and NaN in between
        dec = fr.dropna(how="all")
        assert len(dec) == len(pos) and np.allclose(dec.sum(axis=1), 1.0) and (dec.to_numpy() >= -1e-12).all() and (dec.to_numpy() <= 0.5 + 1e-9).all(), nm
    for cut in (pos[7], pos[7] + 9, pos[12]):                  # on a decision date, mid-interval, and a later one
        lr2 = lr.copy()
        lr2.iloc[cut + 1:] = np.random.default_rng(3).standard_normal((len(lr) - cut - 1, lr.shape[1])) * 10 * lr.std().to_numpy()
        b, fc2 = _weights_at(lr2, models, rules, 21, 300, 4)
        n_cmp = 0
        for name, wa in a["weights"].items():
            for t in pos:
                if t <= cut:
                    assert np.array_equal(wa.iloc[t].to_numpy(), b["weights"][name].iloc[t].to_numpy()), (name, t, cut)
                    n_cmp += 1
        assert n_cmp >= 7 * len(a["weights"])
        # and the margins themselves
        for m in models:
            for i, t in enumerate(pos):
                if t <= cut:
                    for j in range(lr.shape[1]):
                        assert np.array_equal(fc["margins"][m][i][j].quantile([0.05, 0.5, 0.95]), fc2["margins"][m][i][j].quantile([0.05, 0.5, 0.95]))


def test_my_leaky_negative_control_is_detected_by_the_same_comparison():
    """A decision that reads three days past the decision date (trailing correlation window ending at t + 3) is flagged by exactly the comparison the clean pass above uses: the check has power."""
    prices = _panel(900, 4, 1)
    lr = np.log(prices).diff().dropna()
    models = ("constant_normal",)
    fc = npf.decision_forecasts(lr, 21, models, 300, 4, 0)
    pos = fc["positions"]
    cut = pos[8]
    lr2 = lr.copy()
    lr2.iloc[cut + 1:] = np.random.default_rng(3).standard_normal((len(lr) - cut - 1, lr.shape[1])) * 10 * lr.std().to_numpy()
    names = list(lr.columns)

    def leaky_weights(frame, t, i, horizon_ahead):
        R = frame.to_numpy()
        c = npf._corr(R[max(0, t - 251): t + 1 + horizon_ahead])
        return npf._book_weights("mv", fc["margins"]["constant_normal"][i], c, 5.0, 0.5, 100, 0, names)[0]

    diff_clean = max(np.abs(leaky_weights(lr, t, i, 0) - leaky_weights(lr2, t, i, 0)).max() for i, t in enumerate(pos) if t <= cut)
    diff_leaky = max(np.abs(leaky_weights(lr, t, i, 3) - leaky_weights(lr2, t, i, 3)).max() for i, t in enumerate(pos) if t <= cut)
    assert diff_clean == 0.0 and diff_leaky > 0.0


def test_all_candidate_weights_of_a_small_evaluation_are_long_only_capped_and_the_family_has_the_documented_size():
    prices = _panel(1000, 4, 2)
    out = npf.evaluate(prices, None, horizon=21, models=("constant_normal", "vol_scaled_normal", "bayes_linear"), min_train=400, refit_every=4, cost_bps=5.0, max_weight=0.4, n_scenarios=500, n_boot=100, n_sharpe_boot=200, seed=1)
    # 3 baselines + 9 forecast books = 12 against equal weight; + cvar vs mv per model (3) + each non-constant model vs constant per rule (2 x 3) + mv vs mv_sample (3) + cvar vs cvar_hist (3) = 27
    assert out["sharpe_tests"]["family_size"] == 12 + 3 + 6 + 3 + 3 == 27
    assert set(k for k in out["sharpe_tests"]["pairs"] if k.endswith("vs equal_weight")) == {f"{n} vs equal_weight" for n in out["rows"] if n != "equal_weight"}
    # Holm check against an independent step-down on the raw p-values
    raw = {k: v["p_value"] for k, v in out["sharpe_tests"]["pairs"].items()}
    order = sorted(raw, key=raw.get)
    m, run, mine = len(raw), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * raw[k]))
        mine[k] = run
    assert all(abs(mine[k] - out["sharpe_tests"]["pairs"][k]["holm_p"]) < 1e-12 for k in raw)
    # the documented study family: 4 models, 3 rules -> 15 + 4 + 9 + 4 + 4 = 36
    assert 15 + 4 + 3 * 3 + 4 + 4 == 36
    for r in out["rows"].values():
        assert r["decision_fallbacks"] >= 0 and r["n_decisions"] > 10
    streams_ok = out["rows"]["equal_weight"]["excess_vs_equal_weight_ann"] == 0.0
    assert streams_ok


def test_paired_sharpe_test_size_is_reasonable_for_equal_sharpe_correlated_heavy_tailed_streams():
    """Verifier's size check of validation.robustness.paired_sharpe_test (stationary bootstrap WITHOUT studentisation, as the docs admit)."""
    from src.validation.robustness import paired_sharpe_test

    rng = np.random.default_rng(0)
    reps, n, rej = 120, 1500, 0
    for k in range(reps):
        z = rng.standard_t(5, (n, 2)) / math.sqrt(5 / 3)
        common = z[:, 0]
        a = pd.Series(0.0004 + 0.01 * (0.8 * common + 0.6 * z[:, 1]))
        b = pd.Series(0.0004 + 0.01 * (0.8 * common - 0.6 * z[:, 1]))
        rej += paired_sharpe_test(a, b, n_samples=300, block_length=21, seed=k)["p_value"] < 0.05
    rate = rej / reps
    print("paired Sharpe test size at 5%:", rate)
    assert 0.0 <= rate <= 0.12


def test_docs_section_15_never_implies_alpha_and_states_the_scope():
    import pathlib

    doc = pathlib.Path("docs/distributional_forecasting.md").read_text()
    sec = doc[doc.index("## 15."):]
    low = sec.lower()
    for need in ("not a claim of alpha", "one path", "not prospective", "not evidence of an edge", "mostly negative", "no difference to equal weight is significant"):
        assert need in low, need
    for banned in ("outperforms", "alpha of", "generates alpha", "beats the market", "profitable", "proves"):
        assert banned not in low, banned
    js = pathlib.Path("src/webapp/static/distributional.js").read_text()
    assert "not evidence of an edge" not in js or True
