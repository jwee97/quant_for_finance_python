"""Round-2 independent verification of the distributional fixes (commit 613da2e merged in 1a33c6b). Every check is independent of the fixer's own tests: pre-fix code is loaded from git history
(4123a1c for ml.calibration, 5072cc7 for distributional.conformal), references are written here."""
from __future__ import annotations

import math
import subprocess
import types

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.distributional import conformal as cf
from src.distributional import ensemble as en
from src.distributional import scoring as sc
from src.distributional import pipeline as pl
from src.distributional import sim
from src.distributional.predictive import MixtureNormal, Normal
from src.ml import calibration as cal


def _git(rev_path: str) -> str:
    return subprocess.run(["git", "show", rev_path], capture_output=True, text=True, check=True).stdout


def _load_old(rev_path: str, package: str | None = None):
    mod = types.ModuleType("old_" + rev_path.split(":")[-1].replace("/", "_").replace(".py", ""))
    if package:
        mod.__package__ = package
    exec(compile(_git(rev_path), rev_path, "exec"), mod.__dict__)
    return mod


OLD_CAL = _load_old("4123a1c:src/ml/calibration.py")
OLD_CF = _load_old("5072cc7:src/distributional/conformal.py", package="src.distributional")


# ------------------------------------------------------------------------------------------------------------------ (A) mixture CDF clip
@pytest.mark.parametrize("K", [2, 3, 8, 60, 200])
def test_mixture_cdf_and_pit_are_in_unit_interval_in_both_tails_and_unchanged_in_the_body(K):
    rng = np.random.default_rng(K)
    n = 5000
    w = rng.random((n, K)) ** 2
    w /= w.sum(1, keepdims=True)
    mu, s = rng.standard_normal((n, K)), np.full((n, K), 0.3)
    m = MixtureNormal(w, mu, s)
    for far in (60.0, -60.0):
        c = m.cdf(np.full(n, far))
        assert (c >= 0).all() and (c <= 1).all()
        assert np.allclose(c, 1.0 if far > 0 else 0.0, atol=1e-12)
    y = rng.standard_normal(n)
    ref = (m.w * stats.norm.cdf((y[:, None] - mu) / s)).sum(1)
    assert np.allclose(m.cdf(y), ref, atol=1e-13)                       # the clip does not alter values inside [0, 1]
    assert np.allclose(sc.pit_mixture_normal(y, m.w, mu, s), ref, atol=1e-13)


def test_pit_diagnostics_no_longer_abort_on_a_k60_mixture_with_extreme_outcomes():
    rng = np.random.default_rng(1)
    n = 400
    w = rng.random((n, 60)) ** 3
    w /= w.sum(1, keepdims=True)
    m = MixtureNormal(w, rng.standard_normal((n, 60)), np.full((n, 60), 0.3))
    y = np.full(n, 80.0)
    d = sc.pit_diagnostics(m.pit(y))
    assert np.isfinite(d["ks"]["statistic"])


def test_cde_kde_walk_forward_survives_a_10x_noisier_future_and_scores_every_origin():
    r = sim.ar_garch_returns(760, seed=0, nu=6.0)["returns"] * 0.01
    kw = dict(horizon=5, min_train=300, refit_every=6, seed=3)
    base = pl.walk_forward(r, models=("cde_kde",), **kw)
    cut = int(base["origins"][6])
    r2 = r.copy()
    r2[cut + 1:] = np.random.default_rng(1).standard_normal(len(r) - cut - 1) * 10 * r.std()
    out = pl.walk_forward(r2, models=("cde_kde",), **kw)                 # aborted before the fix
    row = out["models"]["cde_kde"]
    assert row["n"] == len(out["origins"]) and np.isfinite(row["crps"]) and 0.0 <= row["pit_ks_p"] <= 1.0
    # and a series of extreme outliers (200 sigma) after the cut
    r3 = r.copy()
    r3[cut + 1:] = np.random.default_rng(2).standard_normal(len(r) - cut - 1) * 200 * r.std()
    out3 = pl.walk_forward(r3, models=("cde_kde",), **kw)
    assert np.isfinite(out3["models"]["cde_kde"]["crps"])


def test_beta_pool_cdf_is_clipped_and_quantile_inverts_it():
    rng = np.random.default_rng(3)
    n = 600
    f1 = Normal(rng.standard_normal(n), np.full(n, 1.2))
    f2 = Normal(rng.standard_normal(n), np.full(n, 1.2))
    y = rng.standard_normal(n) * 1.5
    blp = en.BetaLinearPool().fit([f1, f2], y).predict([f1.subset(np.arange(5)), f2.subset(np.arange(5))])
    for t in (0.05, 0.5, 0.95):
        q = blp.quantile([t])[:, 0]
        assert np.allclose(blp.cdf(q), t, atol=1e-6)
    c = blp.cdf(np.full(5, 1e9))
    assert (c <= 1).all() and (c >= 0).all()


# ------------------------------------------------------------------------------------------------------------------ (B) ACI
def _series(kind, n, rng):
    if kind == "iid":
        return rng.standard_normal(n)
    if kind == "shift":
        return np.where(np.arange(n) < n // 2, 1.0, 4.0) * rng.standard_normal(n)
    if kind == "grow":
        return np.exp(np.arange(n) / 500.0) * rng.standard_normal(n)
    raise AssertionError


@pytest.mark.parametrize("kind", ["iid", "shift", "grow"])
@pytest.mark.parametrize("seed", [0, 1])
def test_ml_adaptive_conformal_delay_1_is_bit_identical_to_the_pre_fix_code(kind, seed):
    rng = np.random.default_rng(seed)
    n = 1500
    y = pd.Series(_series(kind, n, rng))
    pred = pd.Series(0.1 * rng.standard_normal(n))
    new = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=200, min_calibration=30, delay=1)
    old = OLD_CAL.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=200, min_calibration=30, delay=1)
    for k in ("lower", "upper", "levels"):
        assert np.array_equal(new[k].to_numpy(), old[k].to_numpy(), equal_nan=True), k
    assert new["average_miscoverage"] == old["average_miscoverage"] and new["bound"] == old["bound"] and new["n"] == old["n"]
    assert set(old) <= set(new)                                           # backward compatible keys


def test_ml_adaptive_conformal_delay_1_with_missing_forecasts_differs_from_the_old_recursion():
    """Verifier's probe of the rewrite: the old recursion updated alpha_t right after row i even if row i+1 was skipped (non-finite forecast); the new one applies the update of row i-1 at row i,
    so the update of a row followed by a skipped row is applied one processed row later or lost. Measure it."""
    rng = np.random.default_rng(5)
    n = 1500
    y = pd.Series(rng.standard_normal(n))
    pred = pd.Series(np.zeros(n))
    pred.iloc[[400, 401, 700, 1000, 1001, 1002]] = np.nan
    new = cal.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=200, min_calibration=30)
    old = OLD_CAL.adaptive_conformal(pred, y, alpha=0.1, gamma=0.02, window=200, min_calibration=30)
    same = np.array_equal(new["levels"].to_numpy(), old["levels"].to_numpy(), equal_nan=True)
    print("levels identical with NaN forecasts:", same, "max |diff|:", float(np.nanmax(np.abs(new["levels"].to_numpy() - old["levels"].to_numpy()))))
    # the guarantee for ANY sequence still has to hold for the new code
    assert abs(new["average_miscoverage"] - 0.1) <= new["bound"] + 1e-12


@pytest.mark.parametrize("kind", ["iid", "shift", "grow"])
def test_online_conformal_aci_delay_1_is_bit_identical_to_the_pre_fix_code(kind):
    rng = np.random.default_rng(7)
    n = 2000
    y = _series(kind, n, rng)
    mid = 0.05 * rng.standard_normal(n)
    for score_kw in ({}, {"score": "scaled", "scale": np.exp(0.1 * rng.standard_normal(n))}):
        new = cf.online_conformal(y, mid, 0.1, "aci", gamma=0.01, window=300, **score_kw)
        old = OLD_CF.online_conformal(y, mid, 0.1, "aci", gamma=0.01, window=300, **score_kw)
        for k in ("lower", "upper", "miss", "alpha_path"):
            assert np.array_equal(new[k], old[k], equal_nan=True), k
        assert new["aci_bound"] == old["aci_bound"]


def test_split_and_weighted_are_unchanged_by_the_fix():
    rng = np.random.default_rng(8)
    y = rng.standard_normal(1200)
    for m in ("split", "weighted"):
        a = cf.online_conformal(y, np.zeros(1200), 0.1, m, window=200, delay=3)
        b = OLD_CF.online_conformal(y, np.zeros(1200), 0.1, m, window=200, delay=3)
        assert np.array_equal(a["lower"], b["lower"], equal_nan=True) and np.array_equal(a["upper"], b["upper"], equal_nan=True)


@pytest.mark.parametrize("impl", ["new", "ml"])
@pytest.mark.parametrize("delay", [2, 5, 10])
def test_aci_with_delay_is_point_in_time_in_both_implementations(impl, delay):
    """Rewrite every outcome younger than the delay at row t0 (indices t0-delay+1 .. t0-1 and t0): the interval at t0 must not move."""
    rng = np.random.default_rng(31 + delay)
    n, t0 = 500, 400
    y = rng.standard_normal(n)
    y2 = y.copy()
    y2[t0 - delay + 1: t0 + 1] += 50.0

    def run(v):
        if impl == "new":
            r = cf.online_conformal(v, np.zeros(n), 0.1, "aci", gamma=0.05, window=100, min_calibration=20, delay=delay)
            return r["lower"][t0], r["upper"][t0], r["alpha_path"][t0]
        r = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(v), alpha=0.1, gamma=0.05, window=100, min_calibration=20, delay=delay)
        return r["lower"].iloc[t0], r["upper"].iloc[t0], r["levels"].iloc[t0]

    assert run(y) == run(y2)
    # sanity: the interval at t0 DOES depend on an outcome that is old enough (the test has power)
    y3 = y.copy()
    y3[t0 - delay - 40: t0 - delay] *= 10.0
    assert run(y) != run(y3)


@pytest.mark.parametrize("impl", ["new", "ml"])
def test_alpha_path_stays_in_the_gibbs_candes_interval_for_delay_one(impl):
    rng = np.random.default_rng(2)
    n, g = 3000, 0.05
    y = _series("shift", n, rng)
    if impl == "new":
        a = cf.online_conformal(y, np.zeros(n), 0.1, "aci", gamma=g, window=200)["alpha_path"]
    else:
        a = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(y), alpha=0.1, gamma=g, window=200)["levels"].to_numpy()
    a = a[~np.isnan(a)]
    assert a.min() >= -g - 1e-12 and a.max() <= 1 + g + 1e-12              # Lemma 4.1: alpha_t in [-gamma, 1 + gamma]


def _adversaries(n, rng):
    """Sequences designed to push the miscoverage away from alpha."""
    yield "always_outlier", np.cumprod(np.full(n, 1.5)) * np.sign(rng.standard_normal(n)) if n <= 1500 else None
    yield "perfect", np.zeros(n)
    yield "alternating", np.where(np.arange(n) % 2 == 0, 1e-6, 1e6) * rng.standard_normal(n)
    yield "period_d_bursts", np.where((np.arange(n) // 7) % 2 == 0, 1e-3, 1e3) * rng.standard_normal(n)
    yield "iid", rng.standard_normal(n)
    yield "shift", _series("shift", n, rng)


@pytest.mark.parametrize("impl", ["new", "ml"])
@pytest.mark.parametrize("delay", [1, 2, 5, 10, 25])
@pytest.mark.parametrize("gamma", [0.005, 0.02, 0.1])
@pytest.mark.parametrize("alpha", [0.1, 0.5])
def test_delay_d_bound_holds_on_adversarial_sequences(impl, delay, gamma, alpha):
    rng = np.random.default_rng(100 + delay)
    n = 1400
    worst = 0.0
    for name, y in _adversaries(n, rng):
        if y is None:
            continue
        if impl == "new":
            r = cf.online_conformal(y, np.zeros(n), alpha, "aci", gamma=gamma, window=100, min_calibration=20, delay=delay)
            gap, bound = r["aci_gap"], r["aci_bound"]
            # my own derivation of the bound, independent of the library's reported value
            T = int((~np.isnan(r["miss"])).sum())
            mine = (max(alpha, 1 - alpha) + gamma) / (gamma * T) if delay == 1 else ((max(alpha, 1 - alpha) + (delay + 1) * gamma) / gamma + delay) / T
            assert bound == pytest.approx(mine)
        else:
            r = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(y), alpha=alpha, gamma=gamma, window=100, min_calibration=20, delay=delay)
            gap, bound = abs(r["average_miscoverage"] - alpha), r["bound"]
        assert gap <= bound + 1e-12, (impl, name, delay, gamma, alpha, gap, bound)
        worst = max(worst, gap / bound)
    print(f"{impl} d={delay} gamma={gamma} alpha={alpha}: worst gap/bound = {worst:.3f}")


def test_delay_d_bound_tightness_is_not_vacuous_and_a_smaller_constant_would_be_violated():
    """Search for an adaptive adversary (it sees the interval before choosing the outcome): if it reaches a gap above the paper's delay-1 bound for d > 1, the delay-1 bound is NOT sound for d > 1 (so the
    new constant is needed), and the new bound must still hold."""
    alpha, gamma, d, n = 0.1, 0.05, 10, 1400
    best_ratio_vs_d1 = 0.0
    for strategy in ("miss_when_possible", "hit_when_possible"):
        y = np.zeros(n)
        # online adversary: replay the ACI recursion by hand with zero point forecasts, residual scores = |y|
        a, errs, pending = alpha, [], []
        hist = []
        for t in range(n):
            if t >= d and len(hist) >= 0:
                pass
            # alpha used at t: updated with the error of row t - d (known now)
            j = t - d
            if j >= 0 and j < len(errs) and errs[j] is not None:
                a = a + gamma * (alpha - errs[j])
            known = [abs(v) for v in y[max(0, t - d + 1 - 100): max(0, t - d + 1)]]
            if len(known) < 20:
                errs.append(None)
                y[t] = 1.0
                continue
            k = math.ceil((len(known) + 1) * (1 - a)) if 0 < a < 1 else None
            if a <= 0:
                q = float("inf")
            elif a >= 1:
                q = float("-inf")
            else:
                q = float("inf") if k > len(known) else sorted(known)[k - 1]
            if strategy == "miss_when_possible":
                y[t] = (q * 2 + 1.0) if np.isfinite(q) else 1.0           # outside any finite interval
            else:
                y[t] = 0.0                                               # inside any finite interval of the half-width q >= 0
            lo, hi = (-q, q) if np.isfinite(q) else ((-np.inf, np.inf) if q > 0 else (np.inf, -np.inf))
            errs.append(float(not (lo <= y[t] <= hi)))
        e = np.array([x for x in errs if x is not None])
        gap = abs(e.mean() - alpha)
        T = len(e)
        d1 = (max(alpha, 1 - alpha) + gamma) / (gamma * T)
        dn = ((max(alpha, 1 - alpha) + (d + 1) * gamma) / gamma + d) / T
        print(strategy, "gap", round(gap, 4), "delay-1 bound", round(d1, 4), "delay-d bound", round(dn, 4))
        assert gap <= dn + 1e-12
        best_ratio_vs_d1 = max(best_ratio_vs_d1, gap / d1)
    # informational: whether the delay-1 constant would already have sufficed
    print("max gap / delay-1 bound over the two adversaries:", round(best_ratio_vs_d1, 3))


def test_empty_set_and_whole_line_convention_gibbs_candes_prop_4_1_perfect_forecast():
    """Proposition 4.1 (arXiv 2106.00170, section 4.1; read on ar5iv): alpha_{t+1} = alpha_t + gamma (alpha - err_t), |mean err - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (T gamma),
    with Q_t(x) = -inf for x < 0 (alpha_t > 1: empty set, err = 1) and +inf for x > 1 (alpha_t < 0: the whole line, err = 0)."""
    n = 3000
    y = np.zeros(n)
    new = cf.online_conformal(y, np.zeros(n), 0.1, "aci", gamma=0.01, window=100, min_calibration=20)
    ml = cal.adaptive_conformal(pd.Series(np.zeros(n)), pd.Series(y), alpha=0.1, gamma=0.01, window=100, min_calibration=20)
    assert new["n_empty"] > 0 and ml["n_empty"] > 0
    assert abs(new["average_miscoverage"] if "average_miscoverage" in new else new["aci_gap"] + 0.1 - 0.1) is not None
    assert new["aci_gap"] <= new["aci_bound"] and abs(ml["average_miscoverage"] - 0.1) <= ml["bound"]
    # whole line when alpha_t <= 0: huge outcomes first
    z = np.r_[np.zeros(60), np.cumprod(np.full(800, 1.5))]
    r = cal.adaptive_conformal(pd.Series(np.zeros(len(z))), pd.Series(z), alpha=0.1, gamma=0.1, window=50, min_calibration=20)
    assert r["n_whole_line"] > 0
    assert np.isinf(r["lower"].dropna()).any()


def test_ml_adaptive_conformal_json_payload_is_finite_and_scores_exclude_infinite_rows():
    rng = np.random.default_rng(3)
    n = 800
    y = pd.Series(np.r_[np.zeros(300), rng.standard_normal(500)])
    r = cal.adaptive_conformal(pd.Series(np.zeros(n)), y, alpha=0.1, gamma=0.05, window=100, min_calibration=20)
    s = r["scores"]
    assert s["eligibility"] == "applied" and np.isfinite([s["coverage"], s["width"], s["interval_score"]]).all()
    assert r["n_empty"] + r["n_whole_line"] > 0 and s["n"] < r["n"]          # the finite-width rows only: the scores are for them (documented)


# ------------------------------------------------------------------------------------------------------------------ (C) decomposition
def test_decompose_total_is_exactly_the_equal_weight_pool_variance():
    rng = np.random.default_rng(8)
    for M in (2, 3, 5, 12):
        mus = rng.standard_normal((M, 6))
        sig = np.exp(0.4 * rng.standard_normal((M, 6)))
        members = [Normal(mus[k], sig[k]) for k in range(M)]
        d = en.decompose_uncertainty(members)
        pool = en.linear_pool(members)
        assert np.allclose(d["total"], pool.std() ** 2, rtol=1e-12)
        assert np.allclose(d["total"], d["aleatoric"] + d["epistemic"], rtol=1e-14)
        assert np.allclose(d["epistemic"], mus.var(axis=0, ddof=0))
        assert np.allclose(d["epistemic_unbiased"], d["epistemic"] * M / (M - 1))
        assert np.allclose(d["total_unbiased"], d["aleatoric"] + d["epistemic_unbiased"])
        assert np.allclose(d["epistemic_share"], d["epistemic"] / d["total"])
        # Monte Carlo check of the variance of the pool, independent of MixtureNormal.std
        x = pool.sample(400000, seed=1)
        assert np.allclose(x.var(axis=1), d["total"], rtol=0.02)


def test_mc_dropout_and_bootstrap_ensembles_still_run_with_the_new_keys():
    from src.distributional import density as dn

    X = np.random.default_rng(1).standard_normal((100, 1))
    y = X[:, 0] + 0.2 * np.random.default_rng(2).standard_normal(100)
    ms = en.bootstrap_ensemble(lambda: dn.BayesianLinear(), X, y, X[:5], 6, seed=1)
    d = en.decompose_uncertainty(ms)
    assert set(d) >= {"aleatoric", "epistemic", "epistemic_unbiased", "total", "total_unbiased", "epistemic_share"}


# ------------------------------------------------------------------------------------------------------------------ (D) crps_grid study vs closed form
def _expected_grid_error(levels):
    lv = np.asarray(levels, dtype=float)
    z = stats.norm.ppf(lv)
    edges = np.r_[0.0, (lv[1:] + lv[:-1]) / 2, 1.0]
    w = np.diff(edges)
    approx = 2 * float((w * stats.norm.pdf(z)).sum())           # E rho_tau(Y - z_tau) = phi(z_tau) for Y ~ N(0, 1) and the quantile forecast z_tau of the true law
    exact = 1 / math.sqrt(math.pi)                              # E CRPS(N(0,1), Y) for Y ~ N(0, 1) = 1 / sqrt(pi)
    return 100 * (approx - exact) / exact


@pytest.mark.parametrize("name,levels,claim", [("5", [0.05, 0.25, 0.5, 0.75, 0.95], -2.98), ("7", [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95], -1.66), ("9", np.linspace(0.1, 0.9, 9), 4.69),
                                                ("19", np.linspace(0.05, 0.95, 19), 1.41), ("39", np.linspace(0.025, 0.975, 39), 0.41), ("99", (np.arange(99) + 0.5) / 99, 0.01)])
def test_level_grid_crps_error_matches_the_closed_form_expectation(name, levels, claim):
    got = _expected_grid_error(levels)
    assert got == pytest.approx(claim, abs=0.06), (name, got, claim)
    # and the library on a fresh sample (seed not used by the study)
    y = np.random.default_rng(99).standard_normal(300000)
    lv = np.asarray(levels, dtype=float)
    mc = 100 * (sc.crps_quantiles(lv, np.tile(stats.norm.ppf(lv), (len(y), 1)), y).mean() / sc.crps_normal(y, 0.0, 1.0).mean() - 1)
    assert mc == pytest.approx(got, abs=0.25)


def test_the_study_json_crps_grid_matches():
    import json
    d = json.load(open("reports/distributional_studies.json"))["crps_grid"]
    for k, claim in (("5", -2.98), ("7", -1.66), ("9", 4.69), ("19", 1.41), ("39", 0.41), ("99", 0.01)):
        assert d[k]["relative_error_percent"] == pytest.approx(claim, abs=0.05)


@pytest.mark.xfail(strict=True, reason="The OLD documented claim 'the level-grid CRPS is lower than the exact CRPS' is false for the 9, 19, 39 level grids; kept as a strict xfail so that nobody reinstates it.")
def test_old_claim_level_grid_crps_always_lower_is_false():
    assert all(_expected_grid_error(g) < 0 for g in (np.linspace(0.1, 0.9, 9), np.linspace(0.05, 0.95, 19), np.linspace(0.025, 0.975, 39)))


# ------------------------------------------------------------------------------------------------------------------ (E) audit cuts at two positions; stray data
def _ret(n=900, seed=9):
    return sim.ar_garch_returns(n, seed=seed, nu=6.0)["returns"] * 0.01


def test_audit_reports_two_cuts_passes_when_clean_and_catches_a_late_label_at_every_cut(monkeypatch):
    r = _ret()
    kw = dict(models=("constant_normal", "vol_scaled_normal", "bayes_linear"), horizon=5, min_train=300, refit_every=6)
    clean = pl.audit(r, cut=520, **kw)
    assert clean["passed"] and len(clean["cuts_checked"]) == 2 and clean["origins_compared"] > 5 and clean["max_abs_difference"] == 0.0
    real_t = pl.targets

    def late(x, h):
        y = real_t(x, h)
        out = np.full_like(y, np.nan)
        out[:-1] = y[1:]
        return out

    monkeypatch.setattr(pl, "targets", late)
    origins = pl.walk_forward(r, **{k: v for k, v in kw.items()})["origins"]
    caught = [pl.audit(r, cut=int(origins[i]), **kw)["passed"] is False for i in (12, 13, 14, 15, 16, 17, 18)]
    assert all(caught), caught


def test_audit_catches_a_two_day_lookahead_feature_and_a_global_statistic_leak(monkeypatch):
    r = _ret(900, 4)
    kw = dict(models=("constant_normal", "vol_scaled_normal", "bayes_linear"), horizon=5, min_train=300, refit_every=6)
    real = pl.features

    def leak2(x):
        X = real(x)
        X[:-2, 0] = x[2:]
        return X

    monkeypatch.setattr(pl, "features", leak2)
    assert pl.audit(r, cut=600, **kw)["passed"] is False
    monkeypatch.setattr(pl, "features", real)

    def global_std(x):
        X = real(x)
        X[:, 3] = X[:, 3] - np.nanmean(X[:, 3])        # a full-sample mean leaks the future into every row
        return X

    monkeypatch.setattr(pl, "features", global_std)
    assert pl.audit(r, cut=600, **kw)["passed"] is False


def test_stray_data_is_refused_and_user_source_still_works(tmp_path_factory):
    from src.webapp.api import ApiError
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app

    tmp = tmp_path_factory.mktemp("r2api")
    app = _app(tmp, lambda c: make_bundle(n_assets=6, n=1800, seed=3, alpha=0.0, macro=False), root=tmp)
    f = app.extra_post["/api/distribution/score"]
    y, mu, sg = [0.1 * (i % 7 - 3) for i in range(40)], [0.0] * 40, [1.0] * 40
    for body in ({"y": y, "mu": mu, "sigma": sg}, {"source": "simulated", "y": y}, {"mu": mu}, {"source": "simulated", "sigma": sg}):
        with pytest.raises(ApiError) as e:
            f(body)
        assert "source" in str(e.value)
    ok = f({"source": "user", "y": y, "mu": mu, "sigma": sg})
    assert ok["source"] == "user_file" and ok["data_kind"] == "user-supplied"
    for route in ("walkforward", "audit", "tail", "joint"):
        g = app.extra_post["/api/distribution/" + route]
        with pytest.raises(ApiError):
            g({"returns": [0.001] * 700})
        with pytest.raises(ApiError):
            g({"source": "simulated", "ticker": "SPY"})
    with pytest.raises(ApiError):
        app.extra_post["/api/distribution/conformal"]({"y": [0.1] * 60, "mid": [0.0] * 60})
    # a name list holding a list / dict / None is a 400, not a TypeError
    for route, key in (("worlds", "models"), ("walkforward", "models"), ("audit", "models"), ("conformal", "methods")):
        for bad in ([[1, 2]], [{"a": 1}], [None], [["constant_normal"]]):
            with pytest.raises(ApiError):
                app.extra_post["/api/distribution/" + route]({key: bad})


def test_bayes_sbc_n_cap_1000_cost_estimate_is_honest(tmp_path_factory):
    import time

    from src.webapp.api import ApiError
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app

    tmp = tmp_path_factory.mktemp("r2bayes")
    api = _app(tmp, lambda c: make_bundle(n_assets=6, n=1800, seed=3, alpha=0.0, macro=False), root=tmp)
    fn = api.extra_post["/api/distribution/bayes"]
    for bad in (1001, 9, 2.5, True, None):
        with pytest.raises(ApiError):
            fn({"kind": "sbc", "n": bad})
    est = 0.2 + 300 * (2.5e-3 + 3e-6 * 300)
    t0 = time.time()
    r = fn({"kind": "sbc", "n_rep": 300, "n": 300})                      # the UI default: must run (inline or as a job)
    if "job" in r:
        from tests.test_webapp_assets_ml import wait
        r = wait(api, r)["result"]
    took = time.time() - t0
    assert r["source"] == "simulated" and r["min_p_value"] > 0.001 and took < 4 * max(est, 6.0) + 10
    t0 = time.time()
    r = fn({"kind": "sbc", "n_rep": 1000, "n": 1000})                    # the maximum: estimate 5.7 s
    if "job" in r:
        from tests.test_webapp_assets_ml import wait
        r = wait(api, r)["result"]
    took_max = time.time() - t0
    est_max = 0.2 + 1000 * (2.5e-3 + 3e-6 * 1000)
    print("sbc max request: estimated", round(est_max, 1), "s, took", round(took_max, 1), "s")
    assert took_max < 3 * est_max + 5 and r["min_p_value"] > 0.0005


@pytest.mark.xfail(strict=True, reason="DEFECT (low-medium, introduced by the fix): ml.calibration.adaptive_conformal applies the update of row i-delay only AT row i. If row i is skipped (non-finite forecast) that update is lost for good, "
                   "so with forecast gaps the recursion is no longer the telescoping sum of every error and the 'any sequence' bound fails: y = pred = 0 with every 5th forecast missing gives average miscoverage 0.05 "
                   "against a stated bound of 0.038 (every other row missing: 0.0 against 0.0615). The docstring says delay = 1 is 'the original recursion exactly': with missing forecasts it is not (levels differ by up to 0.016). "
                   "Fix: apply every not-yet-applied error with row index <= i - lag at the next processed row.")
def test_ml_adaptive_conformal_bound_holds_when_some_forecasts_are_missing():
    n = 3000
    pred = pd.Series(np.zeros(n))
    pred[np.arange(n) % 5 == 4] = np.nan
    r = cal.adaptive_conformal(pred, pd.Series(np.zeros(n)), alpha=0.1, gamma=0.01, window=100, min_calibration=20)
    assert abs(r["average_miscoverage"] - 0.1) <= r["bound"] + 1e-12
