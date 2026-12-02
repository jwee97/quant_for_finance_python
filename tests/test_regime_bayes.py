"""BOCPD (``src/models/regime_bayes.py``) against the textbook recursion, a brute-force enumeration of change point configurations, the platform's existing ``bocpd``, closed forms and
limiting cases. All series here are synthetic; nothing is fitted to market data."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src.models import regimes as mr
from src.models import regime_bayes as rb


# ---------------------------------------------------------------------------------------------------------------------------------------- brute force
def _fresh_run_logpred(model, seg) -> float:
    """log marginal likelihood of ``seg`` as one run: product of sequential predictives of a single run (index = len so far)."""
    m = model.clone()
    total = 0.0
    for i, v in enumerate(seg):
        total += float(m.log_pred(v)[i])
        m.update(v)
    return total


def enumerate_run_length_posterior(x, model, hazard) -> np.ndarray:
    """P(r_t = r | x_1..x_t) for t = 1..T by summing over all 2^t change configurations (c_s = 1 <=> the run ends after x_s)."""
    T = len(x)
    out = np.zeros((T, T + 1))
    cache: dict = {}

    def seg_ml(a, b):                                    # observations a..b-1 (0-indexed) as one run
        if (a, b) not in cache:
            cache[(a, b)] = _fresh_run_logpred(model, x[a:b])
        return cache[(a, b)]

    for t in range(1, T + 1):
        weights = np.zeros(t + 1)
        for c in itertools.product((0, 1), repeat=t):
            logp = 0.0
            start, r = 0, 0                              # r = run length before x_s
            for s in range(1, t + 1):
                h = float(hazard.h(np.array([r]))[0])
                logp += np.log(h if c[s - 1] else 1.0 - h)
                if c[s - 1]:
                    logp += seg_ml(start, s)
                    start, r = s, 0
                else:
                    r += 1
            logp += seg_ml(start, t)                     # the open segment holding the last observations
            # P(r_t) : r after the final step is r (c_t = 1 gives r = 0 and an empty open segment)
            weights[r] += np.exp(logp)
        out[t - 1, : t + 1] = weights / weights.sum()
    return out


def _series(seed=0, n=10, shift=3.0):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(0, 1, n // 2), rng.normal(shift, 1, n - n // 2)])


@pytest.mark.parametrize("hazard", [rb.ConstantHazard(5.0), rb.WeibullHazard(2.0, 4.0), rb.WeibullHazard(0.7, 6.0)])
def test_gaussian_known_variance_matches_enumeration_of_all_change_configurations(hazard):
    x = _series(1, 10)
    model = rb.GaussianKnownVariance(0.0, 4.0, 1.0)
    got = rb.run_bocpd(x, model.clone(), hazard, keep="full").run_length_posterior
    want = enumerate_run_length_posterior(x, model, hazard)
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("hazard", [rb.ConstantHazard(6.0), rb.WeibullHazard(1.8, 5.0)])
def test_student_t_nig_matches_enumeration(hazard):
    x = np.concatenate([np.random.default_rng(2).normal(0, 1, 5), np.random.default_rng(3).normal(1, 4, 5)])
    model = rb.StudentT(0.2, 0.7, 1.5, 2.0)
    got = rb.run_bocpd(x, model.clone(), hazard, keep="full").run_length_posterior
    want = enumerate_run_length_posterior(x, model, hazard)
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=1e-10)


def test_multivariate_niw_matches_enumeration():
    rng = np.random.default_rng(4)
    x = np.vstack([rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 5), rng.multivariate_normal([2, -1], [[2, -.3], [-.3, 1]], 5)])
    model = rb.MultivariateT([0.0, 0.0], 0.8, 4.5, np.array([[2.0, 0.3], [0.3, 1.5]]))
    hazard = rb.ConstantHazard(6.0)
    got = rb.run_bocpd(x, model.clone(), hazard, keep="full").run_length_posterior
    want = enumerate_run_length_posterior(x, model, hazard)
    np.testing.assert_allclose(got, want, atol=1e-11, rtol=1e-9)


def test_the_existing_bocpd_is_the_textbook_recursion_it_matches_the_enumeration():
    """``models.regimes.bocpd`` (burn-in 2, 11 days of recursion) against enumeration with its own prior and constant hazard."""
    x = pd.Series(_series(5, 13), index=pd.bdate_range("2020-01-01", periods=13))
    res = mr.bocpd(x, hazard_lambda=7.0, burn_in=2, short_runs=(0, 3))
    p = res.prior
    model = rb.StudentT(p["mu0"], p["kappa0"], p["alpha0"], p["beta0"])
    want = enumerate_run_length_posterior(x.to_numpy()[2:], model, rb.ConstantHazard(7.0))
    lengths = np.arange(want.shape[1])
    np.testing.assert_allclose(res.expected_run_length.to_numpy(), want @ lengths, atol=1e-10)
    np.testing.assert_allclose(res.short_mass["le_3"].to_numpy(), want[:, :4].sum(1), atol=1e-10)
    np.testing.assert_allclose(res.short_mass["le_0"].to_numpy(), want[:, 0], atol=1e-10)


def test_my_student_t_bocpd_reproduces_the_existing_one_on_a_long_series():
    rng = np.random.default_rng(6)
    x = pd.Series(np.concatenate([rng.normal(0, 1, 250), rng.normal(0, 1, 150), rng.normal(1.5, 1, 100), rng.normal(0, 3, 100)]), index=pd.bdate_range("2015-01-01", periods=600))
    old = mr.bocpd(x, hazard_lambda=100.0, burn_in=250, short_runs=(10,))
    p = old.prior
    new = rb.run_bocpd(x.to_numpy()[250:], rb.StudentT(p["mu0"], p["kappa0"], p["alpha0"], p["beta0"]), rb.ConstantHazard(100.0), short_runs=(10,), keep="none")
    np.testing.assert_allclose(new.expected_run_length, old.expected_run_length.to_numpy(), atol=1e-8)
    np.testing.assert_allclose(new.short_mass[10], old.short_mass["le_10"].to_numpy(), atol=1e-9)
    assert np.array_equal(new.map_run_length, old.map_run_length.to_numpy())


# ---------------------------------------------------------------------------------------------------------------------------------------- closed forms
def test_one_dimensional_niw_is_the_nig_with_alpha_nu_over_2_and_beta_psi_over_2():
    x = np.random.default_rng(7).standard_t(5, 40)
    nig = rb.StudentT(0.3, 0.9, 2.5, 1.7)
    niw = rb.MultivariateT([0.3], 0.9, 5.0, [[3.4]])
    a = rb.run_bocpd(x, nig, rb.ConstantHazard(20.0), keep="none")
    b = rb.run_bocpd(x[:, None], niw, rb.ConstantHazard(20.0), keep="none")
    np.testing.assert_allclose(a.log_pred, b.log_pred, atol=1e-10)
    np.testing.assert_allclose(a.expected_run_length, b.expected_run_length, atol=1e-9)


def test_a_single_run_predictive_integrates_to_one_and_matches_the_student_t_density():
    from scipy import stats
    from scipy.integrate import quad

    m = rb.StudentT(0.0, 2.0, 3.0, 4.0)
    m.update(1.0)
    m.update(-0.5)
    f = lambda v: np.exp(m.log_pred(v)[2])
    assert quad(f, -np.inf, np.inf)[0] == pytest.approx(1.0, abs=1e-8)
    nu, mu, scale2 = 2 * m.alpha[2], m.mu[2], m.beta[2] * (m.kappa[2] + 1) / (m.alpha[2] * m.kappa[2])
    assert f(0.7) == pytest.approx(stats.t.pdf(0.7, nu, loc=mu, scale=np.sqrt(scale2)), rel=1e-10)


def test_the_multivariate_t_predictive_matches_scipy():
    from scipy import stats

    m = rb.MultivariateT([0.0, 0.0], 1.5, 6.0, [[2.0, 0.4], [0.4, 1.0]])
    for v in ([0.3, -0.2], [1.0, 1.0], [-0.5, 0.2]):
        m.update(np.array(v))
    lp = m.log_pred(np.array([0.4, 0.1]))[3]
    df = m.nu[3] - 2 + 1
    shape = m.psi[3] * (m.kappa[3] + 1) / (m.kappa[3] * df)
    assert lp == pytest.approx(stats.multivariate_t.logpdf([0.4, 0.1], loc=m.mu[3], shape=shape, df=df), abs=1e-10)


def test_with_a_constant_hazard_the_change_probability_is_exactly_the_hazard():
    x = _series(8, 200, 2.0)
    out = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(50.0), keep="none")
    np.testing.assert_allclose(out.cp_prob, 1 / 50.0, atol=1e-12)
    assert out.hazard["informative_change_probability"] is False


def test_weibull_hazard_is_the_discrete_weibull_and_shape_one_is_geometric():
    w = rb.WeibullHazard(2.0, 10.0)
    r = np.arange(0, 40)
    surv = np.exp(-(r / 10.0) ** 2)
    np.testing.assert_allclose(w.h(r), 1 - np.exp(-((r + 1) / 10.0) ** 2) / surv, atol=1e-12)
    g = rb.WeibullHazard(1.0, 20.0)
    np.testing.assert_allclose(g.h(r), 1 - np.exp(-1 / 20.0), atol=1e-12)
    assert np.all(np.diff(rb.WeibullHazard(2.0, 10.0).h(r)) > 0)                    # rising hazard for shape > 1
    assert np.all(np.diff(rb.WeibullHazard(0.6, 10.0).h(r)) < 0)                    # falling for shape < 1


def test_hazard_from_a_duration_pmf_reproduces_the_geometric_and_survival():
    p = 0.1
    d = np.arange(1, 400)
    pmf = p * (1 - p) ** (d - 1)
    h = rb.hazard_from_durations(pmf)
    np.testing.assert_allclose(h.h(np.arange(200)), p, atol=1e-8)
    # a pmf with a finite support ends in certain change
    h2 = rb.hazard_from_durations([0.2, 0.3, 0.5])
    np.testing.assert_allclose(h2.values[:2], [0.2, 0.3 / 0.8], atol=1e-12)
    assert h2.values[2] > 0.999


def test_a_weibull_hazard_gives_an_informative_change_probability():
    x = _series(9, 120, 3.0)
    out = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.WeibullHazard(3.0, 40.0), keep="none")
    assert np.ptp(out.cp_prob) > 1e-3 and out.hazard["informative_change_probability"] is True


# ---------------------------------------------------------------------------------------------------------------------------------------- behaviour
def test_it_alarms_soon_after_a_mean_shift_and_the_map_run_length_tracks_the_time_since_change():
    rng = np.random.default_rng(10)
    x = np.concatenate([rng.normal(0, 1, 200), rng.normal(4, 1, 200)])
    out = rb.run_bocpd(x, rb.GaussianKnownVariance(0, 25.0, 1.0), rb.ConstantHazard(100.0), short_runs=(3,), keep="none")
    pre, post = out.short_mass[3][100:195], out.short_mass[3][200:]
    assert pre.max() < 0.3
    first = 200 + int(np.argmax(post > 0.5))
    assert 200 <= first <= 205
    assert abs(int(out.map_run_length[330]) - 130) <= 3                          # run began at t = 200


def test_the_filtered_posterior_up_to_t_does_not_depend_on_later_observations():
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, 150)
    y = x.copy()
    y[100:] += 5.0
    a = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(60.0), keep="full")
    b = rb.run_bocpd(y, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(60.0), keep="full")
    np.testing.assert_array_equal(a.run_length_posterior[:100], b.run_length_posterior[:100])
    np.testing.assert_array_equal(a.expected_run_length[:100], b.expected_run_length[:100])
    assert not np.allclose(a.run_length_posterior[100:], b.run_length_posterior[100:])
    assert a.kind == "filtered"


def test_online_wrapper_prior_uses_only_the_burn_in_and_start_is_reported():
    rng = np.random.default_rng(12)
    x = rng.normal(0, 1, 300)
    out = rb.bocpd_online(x, "student_t", rb.ConstantHazard(100.0), burn_in=50, keep="none")
    assert out.extra["start"] == 50 and len(out.cp_prob) == 250
    y = x.copy()
    y[200:] += 3
    out2 = rb.bocpd_online(y, "student_t", rb.ConstantHazard(100.0), burn_in=50, keep="none")
    np.testing.assert_array_equal(out.expected_run_length[:150], out2.expected_run_length[:150])
    with pytest.raises(ValueError, match="longer than the burn-in"):
        rb.bocpd_online(x[:30], burn_in=30)


def test_pruning_with_a_large_cap_is_exact_and_a_small_cap_reports_the_dropped_mass():
    x = _series(13, 200, 1.5)
    exact = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(20.0), keep="none")
    loose = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(20.0), max_run=500, keep="none")
    np.testing.assert_allclose(exact.expected_run_length, loose.expected_run_length, atol=1e-12)
    assert loose.truncated_mass == 0.0
    errors = []
    for cap in (20, 30, 60, 100):
        pruned = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(20.0), max_run=cap, keep="none")
        errors.append((pruned.truncated_mass, float(np.max(np.abs(pruned.expected_run_length - exact.expected_run_length))), float(np.max(np.abs(pruned.short_mass[5] - exact.short_mass[5])))))
    assert all(a[0] > b[0] and a[1] > b[1] for a, b in zip(errors, errors[1:]))                                  # a larger cap prunes less and errs less
    assert errors[-1][1] < 0.5 and errors[-1][2] < 0.005 and max(e[2] for e in errors) < 0.05                    # the short-run mass (what alarms use) is robust to pruning


def test_binned_posterior_sums_to_one_and_equals_the_dense_bins():
    x = _series(14, 120, 2.0)
    dense = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(30.0), keep="full")
    binned = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(30.0), keep="binned")
    np.testing.assert_allclose(binned.binned.sum(1), 1.0, atol=1e-12)
    np.testing.assert_allclose(binned.binned[:, 0], dense.run_length_posterior[:, 0], atol=1e-12)
    np.testing.assert_allclose(binned.binned[:, 1], dense.run_length_posterior[:, 1:3].sum(1), atol=1e-12)


def test_the_log_marginal_is_the_sum_of_predictive_logs_and_a_good_hazard_beats_a_bad_one():
    rng = np.random.default_rng(15)
    x = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100), rng.normal(-2, 1, 100)])
    good = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(100.0), keep="none")
    bad = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(1.5), keep="none")
    assert good.log_marginal == pytest.approx(good.log_pred.sum())
    assert good.log_marginal > bad.log_marginal


# ---------------------------------------------------------------------------------------------------------------------------------------- hazard estimation
def _segments(rng, mean_len, total, delta=3.0):
    x, level = [], 0.0
    while len(x) < total:
        n = max(2, int(rng.geometric(1.0 / mean_len)))
        x.extend(rng.normal(level, 1.0, n))
        level = rng.normal(0, delta)
    return np.array(x[:total])


def test_the_marginal_likelihood_picks_a_shorter_mean_run_length_when_changes_are_frequent():
    lam = (10, 20, 40, 80, 160, 320, 640)
    fac = lambda: rb.StudentT(0, 0.1, 1.0, 1.0)
    fast = rb.learn_constant_hazard(_segments(np.random.default_rng(16), 25, 1200), fac, lam)
    slow = rb.learn_constant_hazard(_segments(np.random.default_rng(17), 300, 1200), fac, lam)
    assert fast.best["hazard"]["mean_run_length"] < slow.best["hazard"]["mean_run_length"]
    assert fast.best["hazard"]["mean_run_length"] <= 40 and slow.best["hazard"]["mean_run_length"] >= 80
    for res in (fast, slow):
        assert res.weights_final.sum() == pytest.approx(1.0) and np.allclose(res.weights_over_time.sum(1), 1.0)


def test_hazard_grid_weights_are_filtered_not_smoothed():
    rng = np.random.default_rng(18)
    x = _segments(rng, 40, 400)
    y = x.copy()
    y[300:] = rng.normal(0, 1, 100)
    fac = lambda: rb.StudentT(0, 0.1, 1.0, 1.0)
    a, b = rb.learn_constant_hazard(x, fac, (10, 40, 160)), rb.learn_constant_hazard(y, fac, (10, 40, 160))
    np.testing.assert_allclose(a.weights_over_time[:300], b.weights_over_time[:300], atol=1e-12)
    np.testing.assert_allclose(a.posterior_cp_prob[:300], b.posterior_cp_prob[:300], atol=1e-12)


def test_the_weibull_grid_prefers_a_rising_hazard_for_regular_runs():
    rng = np.random.default_rng(19)
    x, level = [], 0.0
    while len(x) < 1500:                                   # regular durations (about 60 +- 6): a rising hazard
        n = int(rng.normal(60, 6))
        x.extend(rng.normal(level, 1.0, n))
        level = rng.normal(0, 3.0)
    x = np.array(x[:1500])
    res = rb.learn_weibull_hazard(x, lambda: rb.StudentT(0, 0.1, 1.0, 1.0), shapes=(0.7, 1.0, 2.0, 4.0), scales=(40, 60, 90))
    assert res.best["hazard"]["shape"] >= 2.0
    const = rb.learn_constant_hazard(x, lambda: rb.StudentT(0, 0.1, 1.0, 1.0), (20, 40, 80, 160))
    assert res.best["log_marginal"] > const.best["log_marginal"]


# ---------------------------------------------------------------------------------------------------------------------------------------- invalid input
def test_invalid_inputs_are_refused():
    with pytest.raises(ValueError):
        rb.ConstantHazard(0.5)
    with pytest.raises(ValueError):
        rb.WeibullHazard(-1, 3)
    with pytest.raises(ValueError):
        rb.ArrayHazard([0.1, 1.0])
    with pytest.raises(ValueError, match="positive"):
        rb.StudentT(0, -1, 1, 1)
    with pytest.raises(ValueError, match="missing"):
        rb.run_bocpd([1.0, np.nan, 2.0], rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(10))
    with pytest.raises(ValueError, match="columns"):
        rb.run_bocpd(np.ones((5, 3)), rb.MultivariateT([0, 0]), rb.ConstantHazard(10))
    with pytest.raises(ValueError, match="max_run"):
        rb.run_bocpd(np.ones(5), rb.StudentT(0, 1, 1, 1), rb.ConstantHazard(10), max_run=1)
    with pytest.raises(ValueError, match="variance"):
        rb.prior_from_sample(np.ones(10), "student_t")
    with pytest.raises(ValueError, match="at least two"):
        rb.learn_constant_hazard(np.ones(20), lambda: rb.StudentT(0, 1, 1, 1), (10,))


def test_extreme_values_do_not_produce_nan():
    x = np.concatenate([np.random.default_rng(20).normal(0, 1e-8, 50), [1e6], np.random.default_rng(21).normal(0, 1e-8, 50)])
    out = rb.run_bocpd(x, rb.StudentT(0, 1, 1, 1e-16), rb.ConstantHazard(50.0), keep="none")
    assert np.isfinite(out.cp_prob).all() and np.isfinite(out.log_pred).all() and np.isfinite(out.expected_run_length).all()


def test_alarm_times_group_consecutive_exceedances():
    s = np.zeros(40)
    s[[5, 6, 7, 20, 21, 35]] = 1.0
    assert rb.alarm_times(s, 0.5, min_gap=3) == [5, 20, 35]
    assert rb.alarm_times(s, 0.5, min_gap=20) == [5]


# ---------------------------------------------------------------------------------------------------------------------------------------- the contract
def test_a_smoothed_path_can_never_be_used_where_a_realtime_one_is_required():
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    smoothed = rb.RegimePath(p, "smoothed", "known")
    with pytest.raises(rb.LookAheadError, match="smoothed"):
        smoothed.require_realtime("allocation")
    with pytest.raises(rb.LookAheadError):
        smoothed.as_of(1)
    with pytest.raises(rb.LookAheadError):
        rb.as_probs(smoothed)
    leaked = rb.RegimePath(p, "filtered", "estimated_full_sample")
    assert leaked.realtime is False
    with pytest.raises(rb.LookAheadError, match="parameter look-ahead"):
        leaked.require_realtime()
    ok = rb.RegimePath(p, "filtered", "estimated_before")
    assert ok.realtime and ok.as_of(1).probs.shape == (2, 2) and rb.as_probs(ok).shape == (3, 2)
    assert ok.to_dict()["kind"] == "filtered" and smoothed.to_dict()["kind"] == "smoothed"


def test_regime_path_validates_its_probabilities():
    with pytest.raises(ValueError):
        rb.RegimePath(np.array([[0.7, 0.7]]), "filtered")
    with pytest.raises(ValueError):
        rb.RegimePath(np.array([[0.5, 0.5]]), "forecast")
    with pytest.raises(ValueError):
        rb.RegimePath(np.array([[np.nan, 1.0]]), "filtered")
    with pytest.raises(ValueError):
        rb.as_probs([[0.4, 0.4]])
