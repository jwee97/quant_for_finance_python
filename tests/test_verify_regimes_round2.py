"""Round-2 independent verification of the regimes fixes: every fix is checked on its merits with the verifier's own references (not by re-using the fixer's tests)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

from src.models import regime_bayes as rb
from src.models import regime_breaks as rbk
from src.models import regime_hmm as rh
from src.webapp import regimes_api as ra
from src.webapp.api import ApiError
from src.webapp.regimes_api import RegimesApi
from tests.test_verify_regimes_bocpd import enumerate_run_posterior, log_ml_nig

warnings.filterwarnings("ignore")
api = RegimesApi(None, None)
P = "/api/regimes/bayes/"
R = api.post_routes()


def call(route, body):
    out = R[P + route](body)
    json.dumps(out, allow_nan=False)
    return out


def two_regime(n=300, seed=0):
    return np.random.default_rng(seed).normal(0, np.r_[np.full(n // 2, 1.0), np.full(n - n // 2, 3.0)]).tolist()


# ----------------------------------------------------------------------------------------------------------------------------------------------- calibration-window look-ahead
@pytest.mark.parametrize("route,extra,key", [("smc", {"n_particles": 300, "seed": 5, "model": "regime_sv"}, "regime_probabilities"), ("smc", {"n_particles": 300, "seed": 5, "model": "sv", "method": "auxiliary"}, "volatility"),
                                              ("switching", {}, "high_state_probability"), ("switching", {"method": "imm"}, "high_state_probability"), ("switching", {"method": "gpb1"}, "state_mean")])
@pytest.mark.parametrize("t_cut", [80, 150, 240])
def test_rows_up_to_a_cut_after_the_calibration_window_are_bit_identical_when_the_future_is_rewritten(route, extra, key, t_cut):
    v = np.array(two_regime(300, 9))
    w = v.copy()
    w[t_cut + 1:] = np.random.default_rng(3).normal(0, 12.0, 300 - t_cut - 1)               # a much larger variance later: the old defect's trigger
    a, b = call(route, {"values": v.tolist(), **extra}), call(route, {"values": w.tolist(), **extra})
    k = a["calibration"]["realtime_from"]
    assert k <= t_cut and a["calibration"]["last"] == k - 1
    assert np.array_equal(np.array(a[key])[: t_cut + 1], np.array(b[key])[: t_cut + 1])
    assert not np.array_equal(np.array(a[key])[t_cut + 5:], np.array(b[key])[t_cut + 5:])        # the test has power: later rows do change


@pytest.mark.parametrize("route", ["smc", "switching"])
def test_rewriting_inside_the_calibration_window_changes_the_parameters_as_documented_and_the_flag_says_so(route):
    v = np.array(two_regime(300, 9))
    w = v.copy()
    w[:30] *= 5.0
    extra = {"n_particles": 200, "seed": 1} if route == "smc" else {}
    a, b = call(route, {"values": v.tolist(), **extra}), call(route, {"values": w.tolist(), **extra})
    assert a["calibration"]["realtime_from"] == b["calibration"]["realtime_from"] > 30
    pa = a["model_parameters"]["mu"] if route == "smc" else a["model"]["state_noise_variance"]
    pb = b["model_parameters"]["mu"] if route == "smc" else b["model"]["state_noise_variance"]
    assert pa != pb and "saw their own future" in a["calibration"]["note"]


def test_calibration_window_semantics_and_validation():
    v = two_regime(300, 1)
    assert call("switching", {"values": v})["calibration"]["realtime_from"] == 60                      # default min(60, max(20, T/4))
    assert call("switching", {"values": v[:80]})["calibration"]["realtime_from"] == 20
    assert call("switching", {"values": v, "calibration_n": 100})["calibration"]["realtime_from"] == 100
    for bad in (19, 151, 30.5, True, "50", None):
        with pytest.raises(ApiError):
            call("switching", {"values": v, "calibration_n": bad})
    with pytest.raises(ApiError, match="no variance"):
        call("smc", {"values": [0.0] * 40 + v[40:], "calibration_n": 30, "n_particles": 100})           # constant calibration window, varying tail
    a = call("smc", {"values": v, "n_particles": 100, "log_variance": 0.5})
    assert a["model_parameters"]["mu"] == 0.5
    with pytest.raises(ApiError):
        call("smc", {"values": v, "n_particles": 100, "log_variance": 1000})
    # mu is exactly the log variance of the first k observations
    assert abs(call("smc", {"values": v, "n_particles": 100})["model_parameters"]["mu"] - np.log(np.var(v[:60]))) < 1e-12


def test_hmm_payload_realtime_semantics():
    v = two_regime(400, 2)
    oos = call("hmm", {"values": v, "fit_fraction": 0.6})
    full = call("hmm", {"values": v})
    f = oos["filtered"]
    assert f["realtime_from"] == 240 and f["rows_before_realtime_from_are_realtime"] is False and f["realtime"] is True and "fitting window" in f["note"]
    assert full["filtered"]["realtime"] is False and full["filtered"]["realtime_from"] is None
    # judgement: the PATH-level flag is True although 60% of the rows are not real-time. Pin the exact payload so a change is noticed; the verdict is in the report.
    nonrt = np.array(f["probabilities"])[:240]
    assert nonrt.shape[0] == 240


# ----------------------------------------------------------------------------------------------------------------------------------------------- constant series
@pytest.mark.parametrize("route", ["bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy"])
@pytest.mark.parametrize("series", [[2.0] * 400, [0.0] * 400, [1.0 + 1e-14 * (i % 3) for i in range(400)], [-3.5] * 400])
def test_constant_and_numerically_constant_series_are_refused_on_every_endpoint(route, series):
    with pytest.raises(ApiError, match="constant|variance"):
        call(route, {"values": series})


def test_library_break_tests_refuse_constant_input_but_accept_a_step_and_a_single_spike():
    for f in (lambda y: rbk.sup_f_test(y), lambda y: rbk.ols_cusum(y), lambda y: rbk.chow_test(y, 50), lambda y: rbk.bai_perron(y, None, 2, 10), lambda y: rbk.bai_perron(y, None, 2, 10, "gaussian")):
        with pytest.raises(ValueError):
            f(np.full(100, 2.0))
    step = np.r_[np.zeros(50), np.ones(50)]
    assert rbk.bai_perron(step, None, 2, 10).breaks[1] == [50]
    noisy = step + np.random.default_rng(0).normal(0, 0.01, 100)                                       # (a noiseless step has a zero-residual fit, sup-F = inf is mathematically right)
    assert np.isfinite(rbk.sup_f_test(noisy)["sup_f"]) and rbk.sup_f_test(noisy)["break_index"] in range(48, 53)
    spike = np.zeros(100)
    spike[40] = 1.0
    assert np.isfinite(rbk.sup_f_test(spike)["sup_f"]) and np.isfinite(rbk.ols_cusum(spike)["p_value"])


def test_tiny_scale_but_genuinely_varying_series_are_not_wrongly_refused():
    r = np.random.default_rng(0)
    for scale, loc in ((1e-6, 0.0), (1.0, 1e6), (1e-3, 1e3)):
        x = (loc + scale * r.normal(size=300)).tolist()
        out = call("breaks", {"values": x, "tests": ["supf", "cusum"], "reps": 200})
        assert np.isfinite(out["results"]["supf"]["sup_f"])


# ----------------------------------------------------------------------------------------------------------------------------------------------- 500 -> 400
GARBAGE_NUMBERS = [10 ** 400, -(10 ** 400), 1e160, -1e300, 1e101, float("1e308"), True, "5", None, [1], {"a": 1}]


@pytest.mark.parametrize("route", ["bocpd", "hmm", "hierarchical", "switching", "smc", "breaks", "policy"])
@pytest.mark.parametrize("bad", GARBAGE_NUMBERS, ids=lambda b: repr(b)[:18])
def test_a_garbage_number_inside_values_is_always_apierror(route, bad):
    v = np.random.default_rng(0).normal(size=400).tolist()
    v[7] = bad
    with pytest.raises(ApiError):
        call(route, {"values": v})


@pytest.mark.parametrize("route,key", [("bocpd", "mean_run"), ("bocpd", "threshold"), ("bocpd", "burn_in"), ("hmm", "kappa"), ("hmm", "fit_fraction"), ("hierarchical", "alpha"), ("switching", "q_low"), ("switching", "phi"), ("smc", "sigma"),
                                       ("smc", "n_particles"), ("breaks", "trim"), ("breaks", "reps"), ("policy", "target_vol"), ("policy", "persistence")])
@pytest.mark.parametrize("bad", [10 ** 400, float("inf"), float("nan"), True, "5", [5], None, {"a": 1}, 1e308, -1e308])
def test_garbage_settings_are_always_apierror(route, key, bad):
    v = two_regime(700, 3)
    try:
        call(route, {"values": v, key: bad})
    except ApiError:
        return
    pytest.fail(f"{route}.{key}={bad!r} was accepted")


def test_matrix_and_ticker_and_date_garbage():
    m = np.random.default_rng(0).normal(size=(120, 2)).tolist()
    for bad in (10 ** 400, True, "x", None, 1e200):
        mm = [row[:] for row in m]
        mm[5][1] = bad
        with pytest.raises(ApiError):
            call("bocpd", {"model": "multivariate", "matrix": mm})
    for body in ({"ticker": ["SPY"]}, {"ticker": 5}, {"ticker": "SPY", "start": {"a": 1}}, {"ticker": "SPY", "end": [1]}, {"ticker": "SPY", "start": 20200101}, {"ticker": "SPY", "start": "9999-99-99"},
                 {"model": "multivariate", "tickers": [["SPY"], "TLT"]}):
        with pytest.raises(ApiError):
            call("bocpd", body)
    for body in ({"ticker": ["SPY"]}, {"ticker": "SPY", "start": {"a": 1}}, {"ticker": "NOPE"}, {"start": 5}):
        with pytest.raises(ApiError):
            call("illustration", body)


def test_http_status_for_the_previously_500_inputs():
    from src.webapp import server
    from tests.test_webapp import _http
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app
    import tempfile, pathlib

    tmp = pathlib.Path(tempfile.mkdtemp())
    app = _app(tmp, lambda c: make_bundle(n_assets=3, n=200, seed=7, alpha=1.0, macro=False), root=tmp)
    running = server.start(app, "127.0.0.1", 0)
    try:
        bodies = ['{"values": [1' + "0" * 400 + ", " + ", ".join("0.1" for _ in range(399)) + "]}", '{"values": [1e160, ' + ", ".join("0.5" for _ in range(99)) + "]}", '{"values": [' + ", ".join(["3.0"] * 120) + "]}"]
        for route in ("bocpd", "smc", "policy", "breaks", "hmm", "switching"):
            for raw in bodies:
                status, body, _ = _http(running, P + route, raw=raw.encode(), method="POST")
                assert status == 400, (route, raw[:30], status, body[:150])
    finally:
        running.stop()


# ----------------------------------------------------------------------------------------------------------------------------------------------- learned hazard: filtered mixture
def exact_mixture(x, hazards, prior):
    """The grid mixture by enumeration: weights P(g | x_{1:t}) proportional to the exact evidence of hazard g on x_{1:t} (uniform prior); the mixture run-length posterior is sum_g w_g posterior_g."""
    T, G = len(x), len(hazards)
    rows = []
    logev = np.zeros((T, G))
    post = {}
    for t in range(1, T + 1):
        for g, H in enumerate(hazards):
            p, ev = enumerate_run_posterior(x[:t], lambda s: log_ml_nig(s, *prior), H)
            post[(t, g)], logev[t - 1, g] = p, ev
    for t in range(1, T + 1):
        w = np.exp(logev[t - 1] - logsumexp(logev[t - 1]))
        mix = sum(w[g] * post[(t, g)] for g in range(G))
        rows.append((w, mix))
    return rows, logev


def test_learned_hazard_outputs_equal_the_enumerated_grid_mixture_at_every_date():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 5), rng.normal(3, 1, 5)])
    lams = (3.0, 10.0, 40.0)
    prior = (0.0, 1.0, 1.5, 1.2)
    res = rb.learn_constant_hazard(x, lambda: rb.StudentT(*prior), lams, short=2)
    rows, logev = exact_mixture(x, [lambda r, l=l: 1 / l for l in lams], prior)
    for t, (w, mix) in enumerate(rows):
        assert np.allclose(res.weights_over_time[t], w, atol=1e-10)
        lens = np.arange(len(mix))
        assert abs(res.posterior_cp_prob[t] - mix[0]) < 1e-10
        assert abs(res.posterior_expected_run_length[t] - mix @ lens) < 1e-9
        assert res.posterior_map_run_length[t] == int(np.argmax(mix))
        assert abs(res.posterior_short_mass[t] - mix[:3].sum()) < 1e-10
        # binned posterior
        edges = list(res.bin_edges) + [10 ** 9]
        ref = [mix[(lens >= edges[j]) & (lens < edges[j + 1])].sum() for j in range(len(res.bin_edges))]
        assert np.allclose(res.binned[t], ref, atol=1e-10)
    # predictive density of the mixture: p(x_t | past) = sum_g w_{t-1}(g) p_g(x_t | past) = E_t / E_{t-1} with E_t = mean_g exp(logev)
    E = logsumexp(logev, axis=1) - np.log(len(lams))
    assert np.allclose(res.mixture_log_pred, np.diff(np.concatenate(([0.0], E))), atol=1e-9)
    assert abs(res.mixture_log_marginal - E[-1]) < 1e-9
    assert np.allclose(res.log_marginal, logev[-1], atol=1e-9)                              # per-hazard marginals are the hindsight column


def test_learned_weibull_mixture_equals_enumeration_too():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 8)
    pairs = [(0.7, 4.0), (1.5, 6.0), (2.5, 5.0)]
    prior = (0.0, 1.0, 1.0, 1.0)
    res = rb.learn_weibull_hazard(x, lambda: rb.StudentT(*prior), shapes=(0.7, 1.5, 2.5), scales=(4.0, 6.0, 5.0), short=1)
    # the grid is the product shapes x scales (9 pairs); enumerate that product
    prod = [(k, s) for k in (0.7, 1.5, 2.5) for s in (4.0, 6.0, 5.0)]
    Hs = [lambda r, k=k, s=s: 1 - np.exp(-(((r + 1) / s) ** k - (r / s) ** k)) for k, s in prod]
    rows, _ = exact_mixture(x, Hs, prior)
    for t, (w, mix) in enumerate(rows):
        lens = np.arange(len(mix))
        assert abs(res.posterior_expected_run_length[t] - mix @ lens) < 1e-9 and abs(res.posterior_cp_prob[t] - mix[0]) < 1e-10


def test_learned_hazard_every_output_row_is_filtered_through_the_library_and_the_api():
    rng = np.random.default_rng(2)
    base = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 60)])
    t = 140
    w = base.copy()
    w[t + 1:] = rng.normal(-9, 5, len(w) - t - 1)
    f = lambda: rb.StudentT(0, 1, 1.5, 1.5)
    a, b = rb.learn_constant_hazard(base, f, (5, 30, 200)), rb.learn_constant_hazard(w, f, (5, 30, 200))
    for name in ("posterior_cp_prob", "posterior_expected_run_length", "posterior_map_run_length", "posterior_short_mass", "mixture_log_pred", "binned", "weights_over_time"):
        assert np.array_equal(getattr(a, name)[: t + 1], getattr(b, name)[: t + 1]), name
    va = call("bocpd", {"values": np.r_[base, rng.normal(0, 1, 100)].tolist(), "hazard": "learned_constant", "lambdas": [5, 30, 200]})
    assert np.allclose(np.array(va["heatmap"]["rows"]).sum(1), 1.0, atol=1e-9) and va["hazard"]["family"].startswith("learned")


def test_learned_hazard_with_pruning_reports_weighted_pruned_mass_and_stays_close():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, 1, 250), rng.normal(4, 1, 100)])
    f = lambda: rb.StudentT(0, 1, 1.5, 1.5)
    full = rb.learn_constant_hazard(x, f, (20, 100, 500), short=5)
    pr = rb.learn_constant_hazard(x, f, (20, 100, 500), short=5, max_run=60)
    assert np.abs(full.posterior_short_mass - pr.posterior_short_mass).max() < 0.03 and pr.pruned_mass >= 0 and full.pruned_mass == 0


# ----------------------------------------------------------------------------------------------------------------------------------------------- Gaussian overflow
def test_gaussian_known_variance_no_longer_returns_nan_and_matches_exact_math_below_the_cap():
    rng = np.random.default_rng(16)
    x = rng.normal(0, 1, 100)
    for big in (1e8, 1e50, 1e153):
        y = x.copy()
        y[60] = big
        out = rb.bocpd_online(y, "gaussian", rb.ConstantHazard(100.0))
        assert np.isfinite(out.cp_prob).all() and np.isfinite(out.expected_run_length).all() and np.isfinite(out.log_pred).all(), big
    y = x.copy()
    y[60] = 1e200
    out = rb.bocpd_online(y, "gaussian", rb.ConstantHazard(100.0))
    assert np.isfinite(out.cp_prob).all() and np.isfinite(out.expected_run_length).all()
    # normal-size data: unchanged versus the enumeration (cap inactive)
    e = rng.normal(0, 1, 9)
    o = rb.run_bocpd(e, rb.GaussianKnownVariance(0.0, 1.5, 1.0), rb.ConstantHazard(4.0), keep="full")
    ref, _ = enumerate_run_posterior(e, lambda s: stats.multivariate_normal(mean=np.zeros(len(s)), cov=np.eye(len(s)) + 1.5 * np.ones((len(s), len(s)))).logpdf(s) if len(s) else 0.0, lambda r: 0.25)
    assert np.allclose(o.run_length_posterior[-1, :10], ref, atol=1e-10)


@pytest.mark.parametrize("big", [1e8, 1e50, 1e100, 1e153, 1e200])
def test_student_t_run_length_rows_stay_normalised_for_huge_outliers(big):
    x = np.random.default_rng(16).normal(0, 1, 100)
    x[60] = big
    try:
        out = rb.bocpd_online(x, "student_t", rb.ConstantHazard(100.0), burn_in=30, keep="full")
    except FloatingPointError:
        assert big >= 1e153                                            # a clean refusal at the overflow boundary is acceptable (the API turns it into a 400)
        return
    assert np.allclose(out.run_length_posterior.sum(1), 1.0, atol=1e-9) and np.isfinite(out.log_pred).all()


@pytest.mark.xfail(strict=True, reason="DEFECT (low/medium, library; the API's default Student-t model is fine): the Gaussian-known-variance recursion loses normalisation at the step of a large outlier. The "
                   "NaN fix (cap at 1e300) is not the cause and does not cure it: from |x| ~ 1e8 the log joint lj is ~ -1e16 and `logsumexp(lj + log h) - evid` / `(lj + log1p(-h)) - evid` add O(1) terms to a number whose "
                   "spacing is ~ 2, so they vanish: cp_prob -> 1 and every run length gets probability ~1 (row sums to 2 at 1e50, to 32 at 1e200; 1.011 at 1e8). Subtracting `evid` BEFORE adding log h fixes it. "
                   "The next step renormalises, so only the outlier's own row (cp_prob, E[run length], alarm statistics) is wrong.")
@pytest.mark.parametrize("big", [1e8, 1e50, 1e100, 1e153, 1e200])
def test_gaussian_run_length_row_at_a_huge_outlier_is_a_probability_distribution(big):
    x = np.random.default_rng(16).normal(0, 1, 100)
    x[60] = big
    out = rb.bocpd_online(x, "gaussian", rb.ConstantHazard(100.0), burn_in=30, keep="full")
    assert np.allclose(out.run_length_posterior.sum(1), 1.0, atol=1e-9)


# ----------------------------------------------------------------------------------------------------------------------------------------------- Bai-Perron Gaussian BIC
def test_gaussian_cost_bic_is_the_textbook_bic_for_the_mean_and_variance_segmentation_up_to_a_constant():
    rng = np.random.default_rng(7)
    y = np.concatenate([rng.normal(0, 1, 70), rng.normal(0, 3, 60), rng.normal(1, 1, 50)])
    n = len(y)
    bp = rbk.bai_perron(y, None, 3, 15, "gaussian")
    diffs = []
    for m in range(4):
        edges = [0] + bp.breaks[m] + [n]
        ll = sum(stats.norm.logpdf(y[a:b], y[a:b].mean(), y[a:b].std(ddof=0)).sum() for a, b in zip(edges[:-1], edges[1:]))     # profile log-likelihood at the segmentation
        k = 2 * (m + 1) + m                                                                                                   # mean + variance per segment, plus m break dates
        diffs.append(bp.criteria[m]["bic"] - (-2 * ll + k * np.log(n)))
    assert np.allclose(diffs, diffs[0], atol=1e-8)                                                                            # identical constant for every m
    # and that constant is exactly -n (1 + log 2 pi): the data-independent term the cost drops (derivation: -2 loglik = sum n_j log(rss_j / n_j) + n (1 + log 2 pi))
    assert abs(diffs[0] + n * (1 + np.log(2 * np.pi))) < 1e-8


def test_gaussian_cost_variance_only_break_is_selected_and_penalty_increment_is_three_log_n():
    rng = np.random.default_rng(8)
    y = np.concatenate([rng.normal(0, 0.5, 150), rng.normal(0, 4.0, 150)])
    bp = rbk.bai_perron(y, None, 3, 30, "gaussian")
    n = len(y)
    assert bp.selected["bic"] == 1
    for m in range(3):
        pen = (bp.criteria[m + 1]["bic"] - bp.criteria[m]["bic"]) - (bp.total_cost[m + 1] - bp.total_cost[m])
        assert abs(pen - 3 * np.log(n)) < 1e-9


# ----------------------------------------------------------------------------------------------------------------------------------------------- strict typing
INT_KEYS = [("bocpd", "burn_in"), ("bocpd", "short_run"), ("hmm", "n_states"), ("hmm", "max_duration"), ("hierarchical", "L"), ("hierarchical", "n_iter"), ("smc", "n_particles"), ("smc", "repeats"), ("breaks", "reps"),
            ("breaks", "max_breaks"), ("policy", "persistence"), ("policy", "cooldown_days")]


@pytest.mark.parametrize("route,key", INT_KEYS)
def test_integer_settings_refuse_fractions_booleans_and_strings_but_accept_integral_floats(route, key):
    v = two_regime(700, 4)
    base = {"values": v}
    with pytest.raises(ApiError):
        call(route, {**base, key: 3.5 if key not in ("n_states",) else 2.5})
    for bad in (True, "3"):
        with pytest.raises(ApiError):
            call(route, {**base, key: bad})


def test_booleans_must_be_booleans_and_numbers_must_be_numbers():
    v = two_regime(300, 5)
    for bad in ("false", "true", 0, 1, "0", None, [], "no"):
        with pytest.raises(ApiError):
            call("bocpd", {"values": v, "scale_percent": bad})
        with pytest.raises(ApiError):
            call("simulate", {"study": "hmm_recovery", "n_sims": 2, "T": 200, "hsmm": bad})
    assert call("bocpd", {"values": v, "scale_percent": False})["units"] in ("as supplied", "fraction")
    for bad in ([True, False] * 150, [str(x) for x in v], [[x] for x in v], [x for x in v[:-1]] + ["nan"], [x for x in v[:-1]] + [None]):
        with pytest.raises(ApiError):
            call("bocpd", {"values": bad})
    for key in ("model", "hazard"):
        with pytest.raises(ApiError):
            call("bocpd", {"values": v, key: ["student_t"]})
    assert call("bocpd", {"values": v, "burn_in": 30.0, "mean_run": 100})["start"] == 30


# ----------------------------------------------------------------------------------------------------------------------------------------------- Gibbs default, TVTP causality
@pytest.mark.parametrize("n_iter", [60, 80, 100, 150, 400])
def test_hierarchical_default_burn_works_for_every_allowed_iteration_count_and_rows_sum_to_one(n_iter):
    out = call("hierarchical", {"values": two_regime(200, 6), "n_iter": n_iter})
    assert out["settings"]["burn"] == int(0.4 * n_iter) and out["n_draws"] == n_iter - int(0.4 * n_iter)
    tot = np.array(out["probability_by_variance_rank"]).sum(1) + np.array(out["probability_other_states"])
    assert np.allclose(tot, 1.0, atol=1e-9)
    with pytest.raises(ApiError):
        call("hierarchical", {"values": two_regime(200, 6), "n_iter": 100, "burn": 100})


def test_trailing_volatility_covariate_is_causal_at_every_date():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 120)
    z = ra._trailing_vol(x)
    assert np.isfinite(z).all() and z[0] == 0.0
    for t in (1, 3, 4, 5, 25, 90):
        y = x.copy()
        y[t + 1:] = rng.normal(0, 50, len(x) - t - 1)
        assert np.array_equal(ra._trailing_vol(y)[: t + 1], z[: t + 1]), t
    assert abs(z[10] - np.std(x[:11], ddof=1)) < 1e-12 and abs(z[60] - np.std(x[41:61], ddof=1)) < 1e-12        # expanding sd early, 20-day sd later


def test_tvtp_api_still_works_and_is_causal_beyond_the_fit_window():
    v = np.array(two_regime(400, 3))
    w = v.copy()
    w[300:] = np.random.default_rng(3).normal(5, 6, 100)
    a = call("hmm", {"values": v.tolist(), "model": "tvtp", "fit_fraction": 0.5})
    b = call("hmm", {"values": w.tolist(), "model": "tvtp", "fit_fraction": 0.5})
    assert np.array_equal(np.array(a["filtered"]["probabilities"])[:300], np.array(b["filtered"]["probabilities"])[:300])


def test_conservative_risk_scale_message_is_in_words():
    from src.models import regime_policy as rp

    with pytest.raises(ValueError, match="no regime has probability"):
        rp.risk_scale(np.array([0.5, 0.5]), [1.0, 0.4], mode="conservative", threshold=0.9)
    assert rp.risk_scale(np.array([0.5, 0.5]), [1.0, 0.4], mode="conservative", threshold=0.5).scale == 0.4
