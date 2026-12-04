"""Round-3 independent verification: the Gaussian BOCPD normalisation fix (against a 60-digit mpmath recursion, not against the module) and the /hmm path-level real-time contract."""

from __future__ import annotations

import warnings

import mpmath as mp
import numpy as np
import pytest

from src.models import regime_bayes as rb
from src.webapp.regimes_api import RegimesApi

warnings.filterwarnings("ignore")
mp.mp.dps = 60
api = RegimesApi(None, None)


def mp_gaussian_rows(x, mu0, tau0sq, s2, lam, upto):
    """The exact Adams-MacKay recursion with the known-variance Gaussian predictive in 60-digit arithmetic; returns the run-length posterior (dict length -> probability) after each observation."""
    h = mp.mpf(1) / mp.mpf(lam)
    post = {0: mp.mpf(1)}
    stats_ = {0: (mp.mpf(mu0), mp.mpf(tau0sq))}            # run length -> (mean, tau^2) of the posterior of mu given that run
    rows = []
    for xt in x[:upto]:
        xt = mp.mpf(xt)
        joint = {}
        for r, p in post.items():
            m, t2 = stats_[r]
            var = t2 + s2
            joint[r] = p * mp.e ** (-(xt - m) ** 2 / (2 * var)) / mp.sqrt(2 * mp.pi * var)
        z = sum(joint.values())
        new = {0: sum(v * h for v in joint.values()) / z}
        new_stats = {0: (mp.mpf(mu0), mp.mpf(tau0sq))}
        for r, v in joint.items():
            new[r + 1] = v * (1 - h) / z
            m, t2 = stats_[r]
            prec = 1 / t2 + 1 / s2
            nt2 = 1 / prec
            new_stats[r + 1] = (nt2 * (m / t2 + xt / s2), nt2)
        post, stats_ = new, new_stats
        rows.append(dict(post))
    return rows


@pytest.mark.parametrize("big", [1e3, 1e8, 1e20, 1e50, 1e100, 1e140])
def test_gaussian_recursion_rows_equal_a_60_digit_reference_even_at_a_huge_outlier(big):
    rng = np.random.default_rng(16)
    x = rng.normal(0, 1, 40)
    x[25] = big
    mu0, tau0sq, s2 = 0.1, 1.3, 0.9
    out = rb.run_bocpd(x, rb.GaussianKnownVariance(mu0, tau0sq, s2), rb.ConstantHazard(50.0), keep="full")
    rows = mp_gaussian_rows(x, mu0, tau0sq, s2, 50, 30)                           # through five steps after the outlier
    for t, row in enumerate(rows):
        ref = np.array([float(row.get(r, 0)) for r in range(t + 2)])
        assert abs(out.run_length_posterior[t, : t + 2].sum() - 1) < 1e-9, (big, t)
        assert np.allclose(out.run_length_posterior[t, : t + 2], ref, atol=1e-9), (big, t, np.abs(out.run_length_posterior[t, : t + 2] - ref).max())


@pytest.mark.parametrize("big", [1e153, 1e200, 1e300])
def test_beyond_the_cap_the_row_is_a_probability_distribution_but_flat_not_the_exact_posterior(big):
    """Above ~1e150 the standardised square is capped: every run gets the same likelihood, so the row is a valid (normalised) but FLAT distribution over run lengths, not the exact posterior
    (exact arithmetic puts all the mass on the largest-variance run). Pinned as the documented trade-off; the API refuses |x| > 1e100 so this is reachable from the library only."""
    x = np.random.default_rng(16).normal(0, 1, 100)
    x[60] = big
    out = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(100.0), burn_in=30, keep="full")
    assert np.allclose(out.run_length_posterior.sum(1), 1.0, atol=1e-9) and np.isfinite(out.cp_prob).all() and np.isfinite(out.log_pred).all()
    mp_rows = mp_gaussian_rows([float(v) for v in x[30:]], *[float(v) for v in (out.extra["prior"]["mu0"], out.extra["prior"]["tau0sq"], out.extra["prior"]["s2"])], 100, 31)
    exact = np.array([float(mp_rows[30].get(r, 0)) for r in range(32)])
    flat = out.run_length_posterior[30, :32]
    assert exact.max() > 0.5 and flat.max() < 0.5                                    # the capped row differs from the exact one (documented limitation)


@pytest.mark.parametrize("big", [1e8, 1e100, 1e153, 1e200])
def test_expected_run_length_and_alarm_statistics_stay_in_range_at_an_outlier(big):
    x = np.random.default_rng(16).normal(0, 1, 100)
    x[60] = big
    out = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(100.0), burn_in=30, short_runs=(5,), keep="none")
    assert (out.short_mass[5] <= 1 + 1e-12).all() and (out.cp_prob >= 0).all() and (out.cp_prob <= 1 + 1e-12).all()
    assert (out.expected_run_length >= 0).all() and (out.expected_run_length <= np.arange(len(out.cp_prob)) + 1 + 1e-9).all()


# ----------------------------------------------------------------------------------------------------------------------------------------------- /hmm real-time contract
def two_regime(n=400, seed=2):
    return np.random.default_rng(seed).normal(0, np.r_[np.full(n // 2, 1.0), np.full(n - n // 2, 3.0)]).tolist()


@pytest.mark.parametrize("model", ["hmm", "sticky", "hsmm", "tvtp"])
@pytest.mark.parametrize("frac", [0.4, 0.6, 1.0])
def test_hmm_path_level_realtime_is_never_true_unless_every_row_is_realtime(model, frac):
    out = api.hmm({"values": two_regime(), "model": model, "fit_fraction": frac, "max_duration": 15})
    f, s = out["filtered"], out["smoothed"]
    assert s["realtime"] is False and s["probability_kind"] == "smoothed"
    # every fit_fraction in the API leaves at least the fitting window non-real-time, so the path-level flag must be False in all cases
    assert f["realtime"] is False and f["probability_kind"] == "filtered"
    if frac < 1.0:
        k = int(400 * frac)
        assert f["realtime_from"] == k == out["fit_window"]["out_of_sample_from"] and f["realtime_status"].startswith("partial") and f["rows_before_realtime_from_are_realtime"] is False
        assert "fitting window" in f["note"]
    else:
        assert f["realtime_from"] is None and f["realtime_status"].startswith("none") and f["parameters"] == "estimated_full_sample"


def test_a_consumer_that_reads_only_the_path_level_flag_can_no_longer_trade_in_sample_rows():
    """The round-1/2 hazard: `filtered.realtime` was true for fit_fraction < 1. A naive consumer that gates on the flag now trades nothing, and one that reads realtime_from gets exactly the out-of-sample rows."""
    out = api.hmm({"values": two_regime(), "fit_fraction": 0.6})
    f = out["filtered"]
    tradable = [] if not f["realtime"] else list(range(400))
    assert tradable == []
    rows = np.array(f["probabilities"])
    assert len(rows) == 400 and f["realtime_from"] == 240 and out["stride"] == 1
    # rows from realtime_from are unchanged when anything inside the fitting window... is NOT rewritten but the future IS: out-of-sample rows depend only on past data and fixed parameters
    v = np.array(two_regime())
    w = v.copy()
    w[330:] = np.random.default_rng(1).normal(6, 6, 70)
    a, b = api.hmm({"values": v.tolist(), "fit_fraction": 0.6}), api.hmm({"values": w.tolist(), "fit_fraction": 0.6})
    assert np.array_equal(np.array(a["filtered"]["probabilities"])[:330], np.array(b["filtered"]["probabilities"])[:330])


def test_the_restored_out_of_sample_start_assertion_of_round_1():
    """The fixer's edit of tests/test_verify_regimes_api.py turned `and oos['fit_window']['out_of_sample_from'] == 200` into part of a comment (so it no longer asserted); restored here."""
    out = api.hmm({"values": two_regime(400, 2), "model": "hmm", "fit_fraction": 0.5})
    assert out["fit_window"]["out_of_sample_from"] == 200 and out["filtered"]["parameters"] == "estimated_before" and out["filtered"]["realtime_from"] == 200
