"""Regression tests for the defects found by the independent verification of the regimes work (module level): the learned-hazard mixture is entirely filtered, huge observations do not break the Gaussian
recursion, the Gaussian BIC counts its parameters, degenerate input is refused."""

from __future__ import annotations

import numpy as np
import pytest

from src.models import regime_bayes as rb
from src.models import regime_breaks as rbk
from src.models import regime_hmm as rh
from src.models import regime_policy as rp


def test_the_learned_hazard_mixture_is_the_weighted_average_of_the_per_hazard_posteriors_and_is_causal():
    rng = np.random.default_rng(30)
    x = np.concatenate([rng.normal(0, 1, 80), rng.normal(3, 1, 60), rng.normal(0, 1, 40)])
    lam = (10, 40, 160)
    fac = lambda: rb.StudentT(0, 0.1, 1.0, 1.0)
    res = rb.learn_constant_hazard(x, fac, lam, short=5)
    runs = [rb.run_bocpd(x, fac(), rb.ConstantHazard(l), short_runs=(5,), keep="full") for l in lam]
    w = res.weights_over_time
    dense = sum(w[:, [g]] * runs[g].run_length_posterior for g in range(3))
    np.testing.assert_allclose(res.posterior_cp_prob, dense[:, 0], atol=1e-12)
    np.testing.assert_allclose(res.posterior_expected_run_length, dense @ np.arange(dense.shape[1]), atol=1e-9)
    np.testing.assert_allclose(res.posterior_short_mass, dense[:, :6].sum(1), atol=1e-12)
    np.testing.assert_array_equal(res.posterior_map_run_length, dense.argmax(1))
    np.testing.assert_allclose(res.binned.sum(1), 1.0, atol=1e-9)
    prev = np.vstack([np.full(3, 1 / 3), w[:-1]])
    lp = np.stack([r.log_pred for r in runs], axis=1)
    np.testing.assert_allclose(res.mixture_log_pred, np.log((prev * np.exp(lp)).sum(1)), atol=1e-10)         # the filtered Bayesian-model-average predictive
    assert res.mixture_log_marginal == pytest.approx(res.mixture_log_pred.sum())
    y = x.copy()
    y[120:] = rng.normal(-5, 4, 60)
    other = rb.learn_constant_hazard(y, fac, lam, short=5)
    for key in ("posterior_cp_prob", "posterior_expected_run_length", "posterior_short_mass", "posterior_map_run_length", "mixture_log_pred", "binned"):
        np.testing.assert_array_equal(getattr(res, key)[:120], getattr(other, key)[:120])


def test_a_huge_observation_does_not_break_the_gaussian_known_variance_recursion():
    x = np.random.default_rng(31).normal(0, 1, 80)
    x[50] = 1e200
    out = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(50.0), burn_in=20)
    assert np.isfinite(out.cp_prob).all() and np.isfinite(out.expected_run_length).all() and np.isfinite(out.log_pred).all()
    assert out.map_run_length[40] >= 1                                                                   # the outlier is treated as a changepoint candidate, not as NaN


@pytest.mark.parametrize("big", [1e8, 1e50, 1e150, 1e200])
def test_gaussian_run_length_rows_stay_normalised_at_a_huge_outlier_and_agree_with_the_ordinary_recursion_otherwise(big):
    x = np.random.default_rng(16).normal(0, 1, 100)
    ref = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(100.0), burn_in=30, keep="full")
    x[60] = big
    out = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(100.0), burn_in=30, keep="full")
    assert np.allclose(out.run_length_posterior.sum(1), 1.0, atol=1e-9) and np.isfinite(out.log_pred).all()
    np.testing.assert_allclose(out.run_length_posterior[:29], ref.run_length_posterior[:29], atol=1e-12)               # rows before the outlier are untouched


def test_the_gaussian_bic_counts_a_mean_and_a_variance_per_segment_plus_the_break_dates():
    rng = np.random.default_rng(32)
    y = np.concatenate([rng.normal(0, 1, 70), rng.normal(0, 3, 70)])
    bp = rbk.bai_perron(y, None, 2, 15, "gaussian")
    for m in range(3):
        assert bp.criteria[m]["bic"] == pytest.approx(bp.total_cost[m] + (2 * (m + 1) + m) * np.log(len(y)))


def test_degenerate_input_is_refused_by_every_break_test_and_the_dynamic_programme():
    x = np.full(100, 2.0)
    for call in (lambda: rbk.sup_f_test(x), lambda: rbk.ols_cusum(x), lambda: rbk.chow_test(x, 50), lambda: rbk.bai_perron(x, None, 2, 10)):
        with pytest.raises(ValueError, match="constant"):
            call()


def test_the_gibbs_sampler_reports_the_probability_of_the_inactive_states():
    y = np.random.default_rng(33).normal(size=80)
    g = rh.sticky_hdp_hmm_gibbs(y, 4, n_iter=60, burn=20, seed=1)
    np.testing.assert_allclose(g.prob_by_rank.sum(1) + g.prob_other, 1.0, atol=1e-9)


def test_conservative_risk_scale_says_why_it_refuses():
    with pytest.raises(ValueError, match="no regime has probability"):
        rp.risk_scale(np.array([0.5, 0.5]), [1.0, 0.4], mode="conservative", threshold=0.9)
