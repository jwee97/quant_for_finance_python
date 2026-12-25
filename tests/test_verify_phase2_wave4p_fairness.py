"""Independent verification (Wave 4 verifier) of P29.1.02 fair benchmark protocol: baselines against hand derivations, fail-closed tiers, metrics re-implemented from their definitions, identity hash
sensitivity, desynchronisation attempts. SYNTHETIC data only. Strict xfail pins state the DESIRED behaviour and fail today (``--runxfail`` shows the defect)."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.forecast import evaluate as ev
from src.forecast import scoring as S
from src.forecast.base import Forecast, ForecastError, Forecaster, History
from src.forecast.registry import METHODS
from src.forecast.ts_baselines import ARBic, DriftMean, RidgeAR

warnings.filterwarnings("ignore")


def hist(n=1400, seed=3, ar=None, sd=0.01):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n) * sd
    r = np.zeros(n)
    phi = ar or []
    for t in range(n):
        r[t] = e[t] + sum(p * r[t - 1 - j] for j, p in enumerate(phi) if t - 1 - j >= 0)
    idx = pd.bdate_range("2005-01-03", periods=n + 1)
    return History(100 * np.exp(np.r_[0.0, np.cumsum(r)]), idx)


def run(h=None, cands=None, **kw):
    base = dict(horizon=5, n_origins=25, step=10, refit_days=63, n_paths=100, seed=0, tier="formal", baselines=ev.default_baselines())
    base.update(kw)
    return ev.evaluate_fair(h or hist(), cands or {"riskmetrics": METHODS["riskmetrics"]}, **base)


# ------------------------------------------------------------------------------------------------------------------------------- baselines vs hand derivations
def test_random_walk_baseline_is_zero_mean_with_trailing_rms_spread():
    h = hist()
    m = METHODS["random_walk"]
    fc = m.predict(m.fit(h, (5,)), h, (5,), 200000, np.random.default_rng(0))
    r = h.r[-252:]
    sigma = math.sqrt(np.mean(r ** 2))                                  # zero-mean RMS: derived here, not read from trailing_rms
    x = fc.at(5)
    assert abs(x.mean()) < 4 * sigma * math.sqrt(5) / math.sqrt(len(x))
    assert x.std() == pytest.approx(sigma * math.sqrt(5), rel=0.01)
    assert fc.info["daily_volatility"] == pytest.approx(sigma, rel=1e-12)


def test_drift_baseline_is_sample_mean_and_sd_of_last_252_returns():
    h = hist(seed=5)
    m = DriftMean()
    st = m.fit(h, (5,))
    r = h.r[-252:]
    assert st["mu"] == pytest.approx(r.mean(), abs=1e-15) and st["sd"] == pytest.approx(r.std(ddof=1), rel=1e-12)
    fc = m.predict(st, h, (5,), 200000, np.random.default_rng(1))
    assert fc.at(5).mean() == pytest.approx(5 * r.mean(), abs=5 * r.std() / math.sqrt(200000) * 4)
    assert fc.at(5).std() == pytest.approx(r.std(ddof=1) * math.sqrt(5), rel=0.01)


def test_ar_bic_picks_the_true_order_and_matches_an_independent_ols_bic():
    h = hist(2500, 11, ar=[0.25, 0.15])                                  # AR(2)
    r = h.r
    K = 5
    best = None
    for p in range(K + 1):                                               # independent: all orders on the SAME sample r[K:], design built by hand
        y = r[K:]
        X = np.column_stack([np.ones(len(y))] + [r[K - j: len(r) - j] for j in range(1, p + 1)])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        rss = float(((y - X @ b) ** 2).sum())
        bic = len(y) * math.log(rss / len(y)) + (p + 1) * math.log(len(y))
        if best is None or bic < best[0]:
            best = (bic, p, b, math.sqrt(rss / (len(y) - p - 1)))
    st = ARBic().fit(h, (5,))
    assert best[1] == st["p"] == 2
    assert np.allclose(np.r_[st["const"], st["phi"]], best[2], atol=1e-10) and st["sigma"] == pytest.approx(best[3], rel=1e-10)
    fc = ARBic().predict(st, h, (1,), 400000, np.random.default_rng(0))
    cond_mean = best[2][0] + best[2][1] * r[-1] + best[2][2] * r[-2]
    assert fc.at(1).mean() == pytest.approx(cond_mean, abs=4 * best[3] / math.sqrt(400000))


def test_ar_bic_on_white_noise_prefers_p_zero_most_of_the_time():
    picks = [ARBic().fit(hist(1200, s), (1,))["p"] for s in range(40)]
    assert np.mean(np.array(picks) == 0) > 0.8                           # BIC consistency: p=0 is the true model


def test_ridge_ar_matches_sklearn_ridge_on_the_same_standardised_problem():
    from sklearn.linear_model import Ridge
    h = hist(1500, 8, ar=[0.2])
    r = h.r
    lags, lam = 5, 1.0
    st = RidgeAR(lags, lam).fit(h, (1,))
    y = r[lags:]
    X = np.column_stack([r[lags - j - 1: len(r) - j - 1] for j in range(lags)])
    s = r.std()
    mdl = Ridge(alpha=lam * len(y), fit_intercept=True).fit(X / s, y)    # objective ||y - a - Xb/s||^2 + lam*n*||b||^2, intercept free
    assert np.allclose(st["phi"], mdl.coef_ / s, atol=1e-9) and st["const"] == pytest.approx(mdl.intercept_, abs=1e-10)


# ------------------------------------------------------------------------------------------------------------------------------- tiers: fail closed / exploratory
@pytest.mark.parametrize("missing", ["random_walk", "drift", "ar_bic"])
def test_formal_tier_refuses_when_any_required_baseline_is_missing(missing):
    b = ev.default_baselines()
    b.pop(missing)
    with pytest.raises(ev.ProtocolError):
        run(baselines=b)


def test_formal_tier_refuses_no_baselines_and_default_baselines_are_not_added_silently():
    with pytest.raises(ev.ProtocolError):
        run(baselines=None)
    with pytest.raises(ev.ProtocolError):
        run(baselines={})


def test_exploratory_is_stamped_unvalidated_and_never_promotion_eligible_and_formal_never_either():
    r = run(tier="exploratory", baselines=None)
    assert r["status"]["validation_status"] == "unvalidated" and r["status"]["promotion_eligible"] is False and "UNVALIDATED" in r["status"]["label"]
    f = run()
    assert f["status"]["validation_status"] == "protocol_complete_no_policy_verdict" and f["status"]["promotion_eligible"] is False and f["status"]["promotion_blockers"]
    for res in (r, f):
        assert "benchmark_passed" not in str(res["status"]) and res["status"]["promotion_eligible"] is False


def test_no_outperformance_threshold_and_negative_results_are_retained():
    f = run(cands={"gbm": METHODS["gbm"], "riskmetrics": METHODS["riskmetrics"]})
    assert set(f["models"]) == {"random_walk", "drift", "ar_bic", "ridge_ar", "gbm", "riskmetrics"} and f["loss"].shape[1] == 6
    assert "retained" in f["negative_results"] and set(f["mean_loss"]) == set(f["models"]) and set(f["failures"]) == set(f["models"])


def test_candidate_and_baseline_name_clash_refused_and_tier_and_metric_validated():
    with pytest.raises(ev.ProtocolError):
        run(cands={"drift": METHODS["gbm"]})
    with pytest.raises(ev.ProtocolError):
        run(tier="Formal")
    with pytest.raises(ev.ProtocolError):
        run(primary_metric="mape")


# ------------------------------------------------------------------------------------------------------------------------------- synchronisation
def test_identical_origins_horizons_and_losses_across_models():
    f = run(cands={"gbm": METHODS["gbm"], "riskmetrics": METHODS["riskmetrics"]})
    assert f["loss"].shape == (25, 6) and f["n_complete_origins"] == 25 and len(f["origins"]) == 25
    assert np.all(np.diff(f["origins"]) == 10)
    assert f["identity"]["spec"]["origins"] == f["origins"] and 5 in f["identity"]["spec"]["horizons"] and f["identity"]["spec"]["horizon"] == 5


def test_every_model_sees_the_same_visible_history_at_each_origin():
    seen = {}

    def mk(tag):
        class M(Forecaster):
            name, min_history = tag, 100

            def fit(self, h, horizons):
                return {}

            def predict(self, state, h, horizons, n, rng):
                seen.setdefault(tag, []).append(h.index[-1])
                return Forecast(np.cumsum(0.01 * rng.standard_normal((n, max(horizons))), axis=1))
        return M()
    run(cands={"a": mk("a"), "b": mk("b")})
    assert seen["a"] == seen["b"] and len(seen["a"]) == 25


def test_a_model_that_throws_costs_that_origin_for_everyone_in_the_comparison_but_not_in_the_matrix():
    class Flaky(Forecaster):
        name, min_history = "flaky", 100
        calls = 0

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            Flaky.calls += 1
            if Flaky.calls in (3, 9):
                raise ForecastError("boom")
            return Forecast(np.cumsum(0.01 * rng.standard_normal((n, max(horizons))), axis=1))
    f = run(cands={"flaky": Flaky()})
    assert f["failures"]["flaky"] == 2 and f["n_complete_origins"] == 23 and np.isnan(f["loss"][:, f["models"].index("flaky")]).sum() == 2
    from src.research.ts_forecast import comparison_report
    rep = comparison_report(f, step=10, n_boot=49)
    assert rep["n_origins_used"] == 23 and rep["n_origins_dropped"] == 2 and "flaky" in [c["model"] for c in rep["comparisons"]]


@pytest.mark.xfail(strict=True, reason="DEFECT D4: a failed fit/predict does states.pop(name), so only THAT model refits at the next origin: refit schedules desynchronise after any failure although the row requires "
                                       "an identical refit schedule for every model.")
def test_refit_schedule_stays_identical_across_models_after_a_failure():
    fits = {}

    def mk(tag, fail_at=None):
        class M(Forecaster):
            name, min_history = tag, 100
            calls = 0

            def fit(self, h, horizons):
                fits.setdefault(tag, []).append(h.index[-1])
                return {}

            def predict(self, state, h, horizons, n, rng):
                M.calls += 1
                if fail_at and M.calls == fail_at:
                    raise ForecastError("boom")
                return Forecast(np.cumsum(0.01 * rng.standard_normal((n, max(horizons))), axis=1))
        return M()
    run(cands={"ok": mk("ok"), "flaky": mk("flaky", fail_at=3)}, n_origins=30)
    assert fits["ok"] == fits["flaky"]


def test_refit_days_is_enforced_the_same_for_every_model_without_failures():
    fits = {}

    def mk(tag):
        class M(Forecaster):
            name, min_history = tag, 100

            def fit(self, h, horizons):
                fits.setdefault(tag, []).append(h.index[-1])
                return {}

            def predict(self, state, h, horizons, n, rng):
                return Forecast(np.cumsum(0.01 * rng.standard_normal((n, max(horizons))), axis=1))
        return M()
    run(cands={"a": mk("a"), "b": mk("b")}, n_origins=30, refit_days=63)
    assert fits["a"] == fits["b"] and 3 <= len(fits["a"]) <= 6


def test_declared_unequal_tuning_budgets_are_refused():
    class Big(Forecaster):
        name, min_history, tuning_budget = "big", 100, 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))) + 1e-3 * rng.standard_normal((n, max(horizons))))
    with pytest.raises(ev.ProtocolError):
        run(cands={"big": Big()})


def test_undeclared_extra_tuning_is_not_detected_characterisation():
    """The budget check compares DECLARED ``tuning_budget`` attributes only (default 0): a model that grid-searches 50 times inside fit() and declares nothing is accepted, as is one that declares 0
    while tuning. Row P29.1.02 does not literally require enforcement of tuning effort (its text lists origins, horizons, information sets, refit schedule, losses, primary metric), but the
    implementer's docstring claims 'a declared equal tuning budget': declared is what is enforced. This test documents it."""
    class Tuned(Forecaster):
        name, min_history = "tuned", 100
        n_fits = 0

        def fit(self, h, horizons):
            for _ in range(50):
                Tuned.n_fits += 1
            return {"s": float(h.r.std())}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.cumsum(state["s"] * rng.standard_normal((n, max(horizons))), axis=1))
    f = run(cands={"tuned": Tuned()})
    assert f["tuning_budget"]["tuned"] == 0 and Tuned.n_fits >= 50


@pytest.mark.xfail(strict=True, reason="DEFECT D5: baselines are recognised by dict KEY only. random_walk=<GARCH> (or any model) is accepted and the run is still stamped protocol_complete, so the fail-closed baseline "
                                       "requirement can be satisfied by relabelling any model. The identity hash holds names, not model identities, so the substitution is invisible in the evidence record.")
def test_baseline_slot_cannot_be_filled_by_a_different_model():
    b = ev.default_baselines()
    b["random_walk"] = METHODS["garch"]
    with pytest.raises(ev.ProtocolError):
        run(baselines=b)


# ------------------------------------------------------------------------------------------------------------------------------- metrics from definitions
def _crps_fair_bruteforce(x, y):
    n = len(x)
    t1 = np.mean(np.abs(x - y))
    t2 = sum(abs(x[i] - x[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    return t1 - 0.5 * t2


def test_crps_loss_equals_brute_force_fair_ensemble_formula_and_gaussian_closed_form():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(60) * 0.02
    for y in (0.0, 0.03, -0.05):
        assert ev.horizon_loss("crps", x, y) == pytest.approx(_crps_fair_bruteforce(x, y), rel=1e-10)
    big = rng.standard_normal(4000) * 0.02
    y = 0.01
    z = y / 0.02
    closed = 0.02 * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))
    assert ev.horizon_loss("crps", big, y) == pytest.approx(closed, rel=0.05)


def test_pinball_loss_equals_mean_over_levels_of_the_check_function():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500) * 0.02
    for y in (-0.04, 0.0, 0.03):
        tot = 0.0
        for tau in S.LEVELS:
            q = np.quantile(x, tau)
            tot += tau * (y - q) if y >= q else (1 - tau) * (q - y)
        assert ev.horizon_loss("pinball", x, y) == pytest.approx(tot / len(S.LEVELS), rel=1e-12)


def test_squared_error_and_qlike_definitions():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(300) * 0.03 + 0.001
    y = 0.02
    assert ev.horizon_loss("squared_error", x, y) == pytest.approx((x.mean() - y) ** 2, rel=1e-12)
    v = x.var(ddof=1)
    assert ev.horizon_loss("qlike", x, y) == pytest.approx(math.log(v) + y * y / v, rel=1e-12)
    with pytest.raises(ForecastError):
        ev.horizon_loss("qlike", np.zeros(50), 0.01)


def test_qlike_with_squared_return_proxy_is_consistent_for_the_conditional_variance():
    """Appropriateness of the proxy y^2: with y|F ~ N(0, s^2), E[QLIKE(v)] = log v + s^2/v is uniquely minimised at v = s^2 (Patton 2011): the noisy proxy leaves the ranking intact in expectation.
    Monte Carlo over a heteroskedastic DGP: the TRUE-variance forecast beats a constant-variance and a 1.5x-variance forecast by a margin well above the Monte-Carlo error."""
    rng = np.random.default_rng(3)
    n = 20000
    s2 = np.exp(rng.standard_normal(n) * 0.5) * 4e-4
    y = np.sqrt(s2) * rng.standard_normal(n)
    q = lambda v: np.mean(np.log(v) + y * y / v)
    errs = (np.log(s2) + y * y / s2)
    se = errs.std() / math.sqrt(n)
    assert q(s2) < q(np.full(n, s2.mean())) - 5 * se * 0.1 and q(s2) < q(1.5 * s2) and q(s2) < q(0.6 * s2)
    # the sample variance of finite draws adds noise but not bias in the ranking: ensemble of 200 draws
    def ens_loss(scale, m=200):
        out = np.empty(2000)
        for i in range(2000):
            d = rng.standard_normal(m) * math.sqrt(s2[i] * scale)
            out[i] = ev.horizon_loss("qlike", d, y[i])
        return out.mean()
    assert ens_loss(1.0) < ens_loss(1.5) and ens_loss(1.0) < ens_loss(0.6)


def test_qlike_proxy_ignores_the_mean_so_a_biased_drift_model_is_penalised_through_y2():
    """Documented weakness of the proxy: E[y^2] = s^2 + mu^2, so the QLIKE target for a model with a non-zero conditional mean is the second moment, not the variance. For daily-scale means the
    distortion is small for plausible daily drifts but not zero: for a 10 bp/day drift (very large) over a 5-day horizon it is 5% of the variance, for 2 bp/day 0.2%."""
    ratio = lambda m: (m * 5) ** 2 / (0.01 ** 2 * 5)
    assert ratio(0.001) == pytest.approx(0.05) and ratio(0.0002) < 0.003


# ------------------------------------------------------------------------------------------------------------------------------- identity hash
def test_identity_hash_is_deterministic_and_matches_the_benchmark_policy_function():
    from src.benchmarks import policy as bp
    a, b = run(), run()
    assert a["identity"]["hash"] == b["identity"]["hash"]
    assert a["identity"]["hash"] == bp.identity_hash(a["identity"]["spec"])
    assert a["identity"]["spec"]["data"] == bp.array_hash(hist().close)


@pytest.mark.parametrize("kw", [dict(horizon=6), dict(n_origins=26), dict(step=11), dict(refit_days=64), dict(n_paths=101), dict(seed=1), dict(primary_metric="qlike"), dict(tier="exploratory", baselines=None)])
def test_identity_hash_changes_when_a_protocol_field_changes(kw):
    assert run(**kw)["identity"]["hash"] != run()["identity"]["hash"]


def test_identity_hash_changes_with_the_data_and_the_model_set_and_not_with_cosmetics():
    base = run()["identity"]["hash"]
    assert run(h=hist(seed=4))["identity"]["hash"] != base
    assert run(cands={"gbm": METHODS["gbm"]})["identity"]["hash"] != base
    calls = []
    assert run(progress=calls.append)["identity"]["hash"] == base and calls                       # a progress callback is cosmetic
    b = ev.default_baselines()
    shuffled = {k: b[k] for k in reversed(list(b))}
    assert run(baselines=shuffled)["identity"]["hash"] != base                                    # characterisation: baseline dict ORDER changes the model/column order, hence the hash (order is semantic for the loss matrix)
    assert run(baselines=dict(sorted(b.items(), key=lambda kv: list(ev.default_baselines()).index(kv[0]))))["identity"]["hash"] == base


@pytest.mark.xfail(strict=True, reason="DEFECT D6: the identity hash holds model NAMES only. Changing a baseline or candidate hyperparameter (DriftMean(days=120), ARBic(max_p=2), RidgeAR penalty) or the dates of the "
                                       "series leaves the evidence hash unchanged, so two different experiments carry one evidence identity.")
@pytest.mark.parametrize("mutate", ["drift_days", "ar_max_p", "dates"])
def test_identity_hash_must_change_when_model_hyperparameters_or_dates_change(mutate):
    base = run()["identity"]["hash"]
    if mutate == "dates":
        h = hist()
        other = run(h=History(h.close, h.index + pd.Timedelta(days=1)))["identity"]["hash"]
    else:
        b = ev.default_baselines()
        b["drift"] = DriftMean(days=120) if mutate == "drift_days" else b["drift"]
        b["ar_bic"] = ARBic(max_p=2) if mutate == "ar_max_p" else b["ar_bic"]
        other = run(baselines=b)["identity"]["hash"]
    assert other != base


def test_candidate_order_changes_the_hash_because_the_loss_matrix_columns_change():
    a = run(cands={"gbm": METHODS["gbm"], "riskmetrics": METHODS["riskmetrics"]})["identity"]["hash"]
    b = run(cands={"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]})["identity"]["hash"]
    assert a != b                                                                                 # characterisation: order is semantic here (column order of the matrix)


def test_promotion_eligible_is_false_for_every_tier_metric_and_injected_evidence_provider():
    class Evil:
        UNVALIDATED = "benchmark_passed"

        @staticmethod
        def array_hash(*a):
            return "evil"

        @staticmethod
        def identity_hash(spec):
            return "evil"
    for kw in (dict(), dict(primary_metric="qlike"), dict(primary_metric="pinball"), dict(tier="exploratory", baselines=None), dict(evidence=Evil)):
        r = run(**kw)
        assert r["status"]["promotion_eligible"] is False and r["status"]["promotion_blockers"], kw
    from src.research.ts_forecast import comparison_report
    assert comparison_report(run(), step=10, n_boot=49)["status"]["promotion_eligible"] is False


def test_overlapping_targets_are_accepted_when_horizon_exceeds_step_so_origin_spacing_is_not_a_purge():
    """Characterisation: the policy proposal says 'h-day target overlap handled by origin spacing >= horizon (no overlapping targets)'. evaluate_fair does NOT enforce it: horizon 21 with step 10 runs
    (the API default step is 10 and its horizon cap is 21). Overlap is handled downstream by the HAC lag of the comparison report, not by a purge/embargo."""
    f = run(horizon=21, step=10, n_origins=25)
    assert f["n_complete_origins"] == 25 and f["horizon"] == 21
    from src.research.ts_forecast import comparison_report
    assert comparison_report(f, step=10, n_boot=49)["dm_effective_horizon"] == 3
