"""Regression tests for the API defects found by the independent verification: causal calibration of the smc / switching models, a filtered learned hazard, the Gibbs burn-in default, the real-time rows of
a partly-fitted HMM, the causal TVTP covariate, and clean refusals."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.models import regime_hmm as rh
from src.webapp.api import ApiError
from src.webapp.regimes_api import _trailing_vol
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe

warnings.filterwarnings("ignore")
P = "/api/regimes/bayes/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("regimes_api_fixes")
    return _app(tmp, lambda config: make_bundle(n_assets=3, n=1500, seed=7, alpha=1.0, macro=False), root=tmp)


@pytest.fixture(scope="module")
def series():
    return rh.simulate_hmm(600, [0.5, 0.5], [[0.97, 0.03], [0.05, 0.95]], [0, 0], [1, 3], seed=1)[1].tolist()


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


def test_switching_and_smc_fix_their_scale_from_a_calibration_window_and_say_so(app, series):
    for route, extra in (("switching", {}), ("smc", {"n_particles": 100})):
        a = post(app, route, {"values": series[:300], "calibration_n": 50, **extra})
        assert a["calibration"]["realtime_from"] == 50 and "first 50 observations" in a["calibration"]["note"] and a["probability_kind"] == "filtered"
        v = list(series[:300])
        v[100:] = [float(u) * 5 for u in v[100:]]
        b = post(app, route, {"values": v, "calibration_n": 50, **extra})
        key = "high_state_probability" if route == "switching" else "volatility"
        assert a[key][:100] == b[key][:100]
    with pytest.raises(ApiError, match="calibration"):
        app.extra_post[P + "smc"]({"values": [0.0] * 40 + series[:100], "calibration_n": 20})


def test_learned_hazard_reports_the_filtered_mixture_for_every_quantity(app):
    rng = np.random.default_rng(8)
    v = np.concatenate([rng.normal(0, 1, 120), rng.normal(3, 1, 80)]).tolist()
    out = post(app, "bocpd", {"values": v, "hazard": "learned_constant", "lambdas": [10, 50, 200]})
    assert out["hazard"]["family"] == "learned (grid average)" and abs(np.sum(out["heatmap"]["rows"], axis=1) - 1).max() < 1e-6
    w = post(app, "bocpd", {"values": v[:150] + [float(u) + 9 for u in v[150:]], "hazard": "learned_constant", "lambdas": [10, 50, 200]})
    cut = 150 - out["start"]
    for key in ("map_run_length", "change_probability", "expected_run_length", "short_run_mass"):
        assert out[key][:cut] == w[key][:cut], key


def test_the_iteration_count_alone_is_enough_for_the_gibbs_sampler_and_hmm_marks_realtime_rows(app, series):
    for n_iter in (60, 80, 100):
        assert post(app, "hierarchical", {"values": series[:120], "n_iter": n_iter})["settings"]["burn"] == int(0.4 * n_iter)
    oos = post(app, "hmm", {"values": series[:300], "model": "hmm", "fit_fraction": 0.5})["filtered"]
    assert oos["realtime_from"] == 150 and oos["rows_before_realtime_from_are_realtime"] is False and "realtime_from" in oos["note"]
    assert post(app, "hmm", {"values": series[:300], "model": "hmm"})["filtered"]["realtime_from"] is None
    assert oos["realtime"] is False and oos["realtime_status"].startswith("partial")                    # a consumer reading only the path-level flag must not treat in-window rows as tradable
    full = post(app, "hmm", {"values": series[:300], "model": "hmm"})["filtered"]
    assert full["realtime"] is False and full["realtime_status"].startswith("none")


def test_the_tvtp_covariate_never_uses_a_later_value():
    x = np.random.default_rng(0).normal(size=60)
    y = x.copy()
    y[4:] += 50
    np.testing.assert_array_equal(_trailing_vol(x)[:4], _trailing_vol(y)[:4])
    np.testing.assert_array_equal(_trailing_vol(x)[:25], _trailing_vol(np.r_[x[:25], x[25:] * 9])[:25])
    assert _trailing_vol(x)[0] == 0.0 and np.isfinite(_trailing_vol(x)).all()


def test_non_string_dates_oversized_numbers_and_constant_series_are_clean_refusals(app):
    with pytest.raises(ApiError, match="date string"):
        app.extra_post[P + "illustration"]({"ticker": "SPY", "end": 20200101})
    with pytest.raises(ApiError, match="too large"):
        app.extra_post[P + "bocpd"]({"values": [0.1] * 100, "mean_run": 10 ** 400})
    with pytest.raises(ApiError, match="constant"):
        app.extra_post[P + "breaks"]({"values": [2.0] * 100})
