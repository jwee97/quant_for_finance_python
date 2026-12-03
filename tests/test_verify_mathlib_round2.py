"""Round-2 independent re-verification of the mathlib fixes (merged tip after commit 1a28748): every pinned defect is re-derived with independent computations rather than by re-reading the fixer's tests.

References used: exact entropies of discrete laws, the sensemakr 0.1.6 R source (ported in the test), the VanderWeele-Ding conversion formulas, brute-force (re)computation of the dependence-test null from the
public statistics, brute-force leave-one-out refits, and wall-clock budgets at the top of every parameter range."""

from __future__ import annotations

import signal
import time

import numpy as np
import pytest
from scipy.stats import t as t_dist

from src.mathlib import catalog
from src.mathlib import dynamics as dy
from src.mathlib import infotheory as it
from src.mathlib import survival as sv
from src.webapp.api import ApiError
from src.webapp.mathlib_api import MathlibApi

API = MathlibApi(None)
POST = API.post_routes()


def call(area, body):
    return POST[f"/api/mathlib/{area}"](body)


# ---------------------------------------------------------------------------------------------------------------------------------------------- tie-aware binning
def test_binary_variable_independent_of_a_trend_has_near_zero_binned_mi():
    r = np.random.default_rng(1)
    n = 2000
    x = r.integers(0, 2, n).astype(float)
    trend = np.arange(n, dtype=float)
    assert abs(it.mutual_information_binned(x, trend, bins=8)) < 0.02
    assert abs(it.mutual_information_binned(x, trend, bins=8, correction="none")) < 0.02
    sign = np.sign(r.standard_normal(n))
    assert abs(it.mutual_information_binned(sign, np.cumsum(r.standard_normal(n)), bins=8)) < 0.05          # sign label against a random-walk level


def test_binned_mi_of_a_dependent_binary_pair_equals_the_exact_entropy_difference_at_several_bin_counts():
    r = np.random.default_rng(2)
    n = 20000                                                                                                     # the library's own cap on observations
    for p in (0.8, 0.6):
        x = r.integers(0, 2, n)
        y = np.where(r.random(n) < p, x, 1 - x)
        exact = np.log(2) + p * np.log(p) + (1 - p) * np.log(1 - p)                                         # log 2 - H(p)
        for bins in (2, 8, 20):
            assert it.mutual_information_binned(x.astype(float), y.astype(float), bins=bins) == pytest.approx(exact, abs=0.01)
    # three-valued discrete variables with a known joint law: I = H(X) + H(Y) - H(X,Y) from the exact table
    P = np.array([[0.20, 0.05, 0.05], [0.05, 0.25, 0.05], [0.02, 0.08, 0.25]])
    flat = r.choice(9, size=20000, p=P.ravel() / P.sum())
    xi, yi = flat // 3, flat % 3
    Pm = P / P.sum()
    exact3 = float((Pm * np.log(Pm / np.outer(Pm.sum(1), Pm.sum(0)))).sum())
    mine = it.mutual_information_binned(xi.astype(float), yi.astype(float), bins=8, correction="none")
    emp = np.bincount(flat, minlength=9).reshape(3, 3) / len(flat)                                                  # independent plug-in estimate from the same sample
    plug = float((emp[emp > 0] * np.log(emp[emp > 0] / np.outer(emp.sum(1), emp.sum(0))[emp > 0])).sum())
    assert mine == pytest.approx(plug, abs=1e-12) and mine == pytest.approx(exact3, abs=0.02)
    mm = it.mutual_information_binned(xi.astype(float), yi.astype(float), bins=8)
    assert mm == pytest.approx(plug - (3 - 1) * (3 - 1) / (2 * len(flat)), abs=1e-9)                              # Miller-Madow removes the leading (K-1)^2/(2N) of the plug-in


def test_conditional_mi_and_binned_transfer_entropy_are_correct_for_discrete_data():
    r = np.random.default_rng(3)
    n = 20000
    z = r.integers(0, 2, n)
    x = np.where(r.random(n) < 0.85, z, 1 - z).astype(float)
    y = np.where(r.random(n) < 0.85, z, 1 - z).astype(float)                                                  # common cause: X, Y independent given Z, dependent marginally
    assert abs(it.conditional_mutual_information_binned(x, y, z.astype(float), bins=4)) < 0.005
    agree = 0.85 * 0.85 + 0.15 * 0.15                                                                              # exact marginal MI = log 2 - H(P(x = y))
    assert it.mutual_information_binned(x, y, bins=4) == pytest.approx(np.log(2) + agree * np.log(agree) + (1 - agree) * np.log(1 - agree), abs=0.01)
    # binary Markov chain target driven by a binary source: TE from the exact transition table
    m = 20000
    s = r.integers(0, 2, m)
    t = np.zeros(m, int)
    for i in range(m - 1):
        t[i + 1] = int(r.random() < (0.9 if (t[i] ^ s[i]) == 0 else 0.2))                                        # probability that t_{i+1} = 1 depends on t_i xor s_i
    te = it.transfer_entropy(s.astype(float), t.astype(float), method="binned", bins=2)
    joint = {}
    for a, b, c in zip(t[1:], t[:-1], s[:-1]):
        joint[(a, b, c)] = joint.get((a, b, c), 0) + 1
    tot = sum(joint.values())
    P3 = {k: v / tot for k, v in joint.items()}
    def marg(keys):
        out = {}
        for k, v in P3.items():
            kk = tuple(k[i] for i in keys); out[kk] = out.get(kk, 0) + v
        return out
    pb, pab, pbc = marg([1]), marg([0, 1]), marg([1, 2])
    exact = sum(v * np.log(v * pb[(k[1],)] / (pab[(k[0], k[1])] * pbc[(k[1], k[2])])) for k, v in P3.items())
    assert te == pytest.approx(exact, abs=0.005) and te > 0.1                                                  # empirical-table TE (plug-in): equal up to the Miller-Madow term
    assert abs(it.transfer_entropy(t.astype(float), s.astype(float), method="binned", bins=2)) < 0.01          # no information from the chain to the i.i.d. source


def test_mrmr_and_cmim_with_a_sign_label_rank_the_true_signal_first_and_the_discretisation_is_monotone_invariant():
    r = np.random.default_rng(0)
    n = 2000
    walk, sig = np.cumsum(r.standard_normal(n)), r.standard_normal(n)
    y = np.sign(sig + r.standard_normal(n))
    X = np.column_stack([sig, walk, r.standard_normal(n)])
    for res in (it.mrmr(X, y, 2), it.cmim(X, y, 2)):
        assert res["selected"][0] == 0 and res["relevance"][0] > 5 * max(res["relevance"][1:])
    assert np.array_equal(it.discretise(sig, 8), it.discretise(np.exp(3 * sig) + 5, 8))
    codes = it.discretise(np.round(sig, 1), 8)                                                                    # tied values share a code
    vals = np.round(sig, 1)
    for v in np.unique(vals)[:10]:
        assert len(np.unique(codes[vals == v])) == 1
    c = np.bincount(it.discretise(r.standard_normal(8000), 8))
    assert c.min() > 0.9 * 1000 and c.max() < 1.1 * 1000                                                          # still equal-frequency for continuous data
    assert list(np.unique(it.discretise(np.array([3.0, 3.0, 7.0, 7.0, 7.0]), 8))) == [0, 1]
    assert abs(it.mutual_information_binned(np.ones(500), r.standard_normal(500))) < 1e-9                         # a constant carries no information


def test_continuous_binned_mi_is_unchanged_by_the_fix_and_still_below_the_exact_value():
    r = np.random.default_rng(3)
    x = r.standard_normal(3000)
    y = 0.8 * x + 0.6 * r.standard_normal(3000)
    assert 0.38 < it.mutual_information_binned(x, y, bins=8) < -0.5 * np.log(1 - 0.64) + 0.02


# ---------------------------------------------------------------------------------------------------------------------------------------------- dependence tests: precomputed matrices
@pytest.mark.parametrize("statistic", ["dcor", "hsic"])
@pytest.mark.parametrize("test", ["permute", "circular"])
def test_dependence_test_equals_a_brute_force_recomputation_of_the_statistic_for_every_draw(statistic, test):
    r = np.random.default_rng(7)
    n, n_perm, seed = 60, 40, 3
    x = r.standard_normal(n)
    y = 0.5 * x ** 2 + r.standard_normal(n)
    out = it.dependence_test(x, y, statistic, test, n_perm=n_perm, seed=seed)
    stat = (lambda a, b: it.distance_correlation(a, b, bias_corrected=True)) if statistic == "dcor" else (lambda a, b: it.hsic(a, b))
    assert out["value"] == pytest.approx(stat(x, y), abs=1e-12)
    rng = np.random.default_rng(seed)
    lo = max(2, n // 10)
    null = []
    for _ in range(n_perm):
        if test == "permute":
            yb = y[rng.permutation(n)]
        else:
            s = int(rng.integers(lo, n - lo + 1))
            yb = np.roll(y, -s)                                                                                       # the implementation indexes y[(i + s) % n]
        null.append(stat(x, yb))
    null = np.array(null)
    assert out["null_mean"] == pytest.approx(null.mean(), abs=1e-12)
    assert out["null_quantile_95"] == pytest.approx(np.quantile(null, 0.95), abs=1e-12)
    assert out["p_value"] == pytest.approx((1 + np.sum(null >= out["value"])) / (1 + n_perm))


def test_dependence_test_with_multivariate_inputs_a_constant_series_and_the_new_size_limits():
    r = np.random.default_rng(8)
    X = r.standard_normal((50, 2)); Y = X + 0.3 * r.standard_normal((50, 2))
    out = it.dependence_test(X, Y, "dcor", "permute", n_perm=19)
    assert out["value"] == pytest.approx(it.distance_correlation(X, Y, bias_corrected=True), abs=1e-12) and out["p_value"] <= 0.1
    const = it.dependence_test(np.ones(40), r.standard_normal(40), "dcor", "circular", n_perm=19)
    assert const["value"] == 0.0 and const["p_value"] == 1.0
    with pytest.raises(ValueError):
        it.dependence_test(np.arange(3.0), np.arange(3.0), "dcor")


# ---------------------------------------------------------------------------------------------------------------------------------------------- robustness value, hazard-ratio conversion
def _rv_sensemakr(t, dof, q=1.0, alpha=0.05):
    fq = q * abs(t / np.sqrt(dof))
    f_crit = abs(t_dist.ppf(alpha / 2, dof - 1)) / np.sqrt(dof - 1)
    fqa = fq - f_crit
    if fqa <= 0:
        return 0.0
    if fq > 1 / f_crit:
        return (fq ** 2 - f_crit ** 2) / (1 + fq ** 2)
    return 2 / (1 + np.sqrt(1 + 4 / fqa ** 2))


def test_robustness_value_matches_the_sensemakr_reference_on_the_published_points_and_on_a_random_grid():
    assert sv.robustness_value(50, 40, 1.0, 0.05) == pytest.approx(0.98260, abs=2e-5)
    assert sv.robustness_value(50, 10, 1.0, 0.05) == pytest.approx(0.99375, abs=2e-5)
    r = np.random.default_rng(0)
    for _ in range(400):
        t, df = r.uniform(-60, 60), int(r.integers(5, 2000))
        q, alpha = r.choice([0.25, 0.5, 1.0]), r.choice([0.01, 0.05, 0.1, 0.5])
        assert sv.robustness_value(t, df, q, alpha) == pytest.approx(_rv_sensemakr(t, df, q, alpha), abs=1e-9)
    f = 4.0 / np.sqrt(100)
    assert sv.robustness_value(4.0, 100) == pytest.approx(0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2), abs=1e-12)
    for t_, df_ in ((50, 40), (5, 500), (1.0, 50)):                                                               # the RV with alpha never exceeds 1 and never the alpha-free value
        assert 0.0 <= sv.robustness_value(t_, df_, 1.0, 0.05) <= sv.robustness_value(t_, df_) + 1e-12 <= 1.0 + 1e-12


def test_hazard_ratio_conversion_for_a_common_outcome_follows_vanderweele_and_ding_and_the_odds_ratio_keeps_the_square_root():
    for hr in (0.4, 0.8, 1.0, 2.0, 3.5):
        expect = (1 - 0.5 ** np.sqrt(hr)) / (1 - 0.5 ** np.sqrt(1 / hr)) if hr != 1.0 else 1.0
        got = sv.rr_from_odds_or_hazard_ratio(hr, common_outcome=True) if hr != 1.0 else sv.rr_from_odds_or_hazard_ratio(1.0, common_outcome=True, kind="hazard")
        assert got == pytest.approx(expect, rel=1e-6)
    assert sv.rr_from_odds_or_hazard_ratio(2.0, common_outcome=True) == pytest.approx(1.6125, abs=5e-4)
    assert sv.rr_from_odds_or_hazard_ratio(4.0, common_outcome=True, kind="odds") == 2.0
    assert sv.rr_from_odds_or_hazard_ratio(2.5) == 2.5 and sv.rr_from_odds_or_hazard_ratio(2.5, kind="odds") == 2.5
    assert sv.rr_from_odds_or_hazard_ratio(0.5, common_outcome=True) * sv.rr_from_odds_or_hazard_ratio(2.0, common_outcome=True) == pytest.approx(1.0, abs=1e-9)   # HR and 1/HR give reciprocal RRs
    with pytest.raises(ValueError):
        sv.rr_from_odds_or_hazard_ratio(2.0, common_outcome=True, kind="nonsense")
    with pytest.raises(ValueError):
        sv.rr_from_odds_or_hazard_ratio(-1.0)


# ---------------------------------------------------------------------------------------------------------------------------------------------- degenerate Monte Carlo (z-score helper), validation
@pytest.mark.parametrize("area,method,params", [("calculus", "girsanov", {"S0": 1.0}), ("calculus", "girsanov", {"K": 2000.0}), ("calculus", "feynman_kac", {"lam": 0.0}),
                                                ("calculus", "malliavin", {"S0": 1.0, "K": 2000.0, "n": 1000}), ("calculus", "malliavin", {"K": 2000.0, "sigma": 0.05, "T": 0.1, "n": 1000})])
def test_degenerate_monte_carlo_requests_inside_the_ranges_are_answered_with_honest_checks(area, method, params):
    out = call(area, {"method": method, "params": params})
    assert out["checks"] and all(np.isfinite(c["got"]) or c["got"] is None for c in out["checks"])
    for c in out["checks"]:
        assert c["ok"] in (True, False)
    if method == "feynman_kac":
        assert [c for c in out["checks"] if "Monte Carlo" in c["name"]][0]["ok"]                                   # exp(-0 * integral) = 1 exactly: zero difference is a pass


def test_zscore_is_zero_for_a_zero_difference_with_zero_se_and_infinite_for_a_nonzero_difference():
    from src.mathlib.registry import zscore
    assert zscore(0.0, 0.0) == 0.0 and zscore(1e-12, 0.0, 100.0) == 0.0 and zscore(0.5, 0.0) == float("inf")
    assert zscore(-3.0, 1.5) == 2.0


def test_event_flags_and_cause_codes_are_validated_in_library_and_api_and_valid_data_are_unaffected():
    r = np.random.default_rng(0)
    t = r.exponential(1, 60)
    ev = (r.random(60) < 0.7).astype(float)
    z = r.standard_normal(60)
    good = call("survival", {"method": "hazard", "params": {"x": t.tolist(), "y": ev.tolist(), "z": z.tolist()}})
    assert good["source"] == "user_file" and [s for s in good["summary"] if s["label"] == "Events"][0]["value"] == int(ev.sum())
    for bad in (2 * ev, 0.5 * ev, -ev, np.where(ev > 0, np.nan, 0.0)):
        with pytest.raises(ApiError):
            call("survival", {"method": "hazard", "params": {"x": t.tolist(), "y": [None if np.isnan(v) else float(v) for v in bad], "z": z.tolist()}})
        with pytest.raises(ValueError):
            sv.kaplan_meier(t, bad)
    for bad in (np.zeros(40), -np.ones(40), 0.5 * np.ones(40)):
        with pytest.raises(ApiError):
            call("survival", {"method": "competing", "params": {"x": r.exponential(1, 40).tolist(), "y": bad.tolist()}})
    with pytest.raises(ValueError):
        sv.cumulative_incidence(t, np.zeros(60))
    with pytest.raises(ValueError):
        sv.cox_ph(t, 2 * ev, z)
    codes = np.where(ev > 0, 1 + (r.random(60) < 0.4), 0)
    ok = call("survival", {"method": "competing", "params": {"x": t.tolist(), "y": codes.tolist()}})
    assert ok["source"] == "user_file"
    # a Cox fit on valid flags still equals the earlier statsmodels-verified value (unchanged behaviour)
    t2, e2, X2 = sv.simulate_cox(400, [0.5, -0.3], seed=1)
    m = sv.cox_ph(t2, e2, X2)
    from statsmodels.duration.hazard_regression import PHReg
    assert np.allclose(m["beta"], PHReg(t2, X2, status=e2, ties="breslow").fit().params, atol=1e-7)


@pytest.mark.xfail(strict=True, reason="RESIDUAL DEFECT (low-medium): survival.competing truncates typed cause codes with astype(int) BEFORE the library's whole-number validation runs, so a code of 1.5 or 2.7 is silently "
                   "accepted as cause 1 or 2 (0.5 gives a misleading 'no event' message). The library functions reject fractional codes; the demo bypasses that check.")
def test_fractional_cause_codes_in_typed_data_are_rejected_not_truncated():
    x = np.random.default_rng(0).exponential(1, 40).tolist()
    for codes in ([1.5] * 40, [2.7, 1.0] * 20):
        with pytest.raises(ApiError, match="whole"):
            call("survival", {"method": "competing", "params": {"x": x, "y": codes}})


def test_select_and_number_parameters_reject_lists_objects_and_booleans_with_a_client_error():
    for spec_key in ("infotheory.mi", "infotheory.te", "transport.sinkhorn", "causal.confounding"):
        spec = catalog.METHODS[spec_key]
        for p in spec["params"]:
            if p["type"] == "series":
                continue
            for bad in ([], {}, [1, 2], {"a": 1}, True) if p["type"] != "select" else ([], {}, [1], {"a": 1}, 1, True, None):
                if p["type"] == "select" and bad is None:
                    continue
                with pytest.raises(ApiError):
                    call(spec["area"], {"method": spec["id"], "params": {p["key"]: bad}})


# ---------------------------------------------------------------------------------------------------------------------------------------------- kernel ridge LOO
def test_kernel_ridge_loo_default_is_the_fixed_mean_shortcut_and_refit_mean_is_the_true_leave_one_out_residual():
    r = np.random.default_rng(4)
    X = r.standard_normal((60, 2)); y = np.sin(X[:, 0]) + 0.2 * r.standard_normal(60)
    m = dy.kernel_ridge_fit(X, y, lam=1e-2, length=1.0)
    K, n = m["K"], 60
    fixed, true = np.empty(n), np.empty(n)
    for i in range(n):
        idx = np.delete(np.arange(n), i)
        al = np.linalg.solve(K[np.ix_(idx, idx)] + n * 1e-2 * np.eye(n - 1), y[idx] - m["mean"])
        fixed[i] = y[i] - (m["mean"] + K[i, idx] @ al)
        mu = y[idx].mean()
        al = np.linalg.solve(K[np.ix_(idx, idx)] + n * 1e-2 * np.eye(n - 1), y[idx] - mu)
        true[i] = y[i] - (mu + K[i, idx] @ al)
    assert np.allclose(dy.kernel_ridge_loo(m, y), fixed, atol=1e-10)                                              # default: exact for the fixed-mean definition
    assert np.allclose(dy.kernel_ridge_loo(m, y, refit_mean=True), true, atol=1e-9)                              # option: exact leave-one-out with the mean re-estimated
    assert np.abs(fixed - true).max() > 1e-4                                                                      # the two definitions genuinely differ
    doc = dy.kernel_ridge_loo.__doc__
    assert "fixed" in doc and "refit_mean" in doc and "differs" in doc                                           # the default's definition is documented precisely
    with pytest.raises(ValueError):
        dy.kernel_ridge_loo(m, y[:-1])


# ---------------------------------------------------------------------------------------------------------------------------------------------- request caps (wall clock at the top of every range)
class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def _timed(area, method, params, budget=30):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(budget)
    t0 = time.time()
    try:
        call(area, {"method": method, "params": params})
        status = "ok"
    except ApiError as error:
        status = f"ApiError: {error}"
    finally:
        signal.alarm(0)
    return time.time() - t0, status


@pytest.mark.parametrize("key", sorted(catalog.METHODS))
def test_every_method_answers_within_the_budget_at_the_maxima_of_its_numeric_ranges(key):
    spec = catalog.METHODS[key]
    params = {p["key"]: p["max"] for p in spec["params"] if p["type"] in ("number", "int") and p["key"] != "seed"}
    elapsed, status = _timed(spec["area"], spec["id"], params)                                                    # generous 30 s budget: the machine is shared; measured values are quoted in the report
    assert elapsed < 30, (key, elapsed, status)
    print(f"CAPTIME {key} {elapsed:.1f}s {status[:60]}")


@pytest.mark.parametrize("key", sorted(k for k, s in catalog.METHODS.items() if any(p["type"] == "series" for p in s["params"])))
def test_every_series_method_answers_within_the_budget_with_series_at_their_maximum_length(key):
    spec = catalog.METHODS[key]
    r = np.random.default_rng(0)
    params = {p["key"]: r.standard_normal(p["max_len"]).tolist() for p in spec["params"] if p["type"] == "series"}
    if key == "survival.hazard" or key == "survival.competing":
        params["y"] = (r.random(len(params["x"])) < 0.6).astype(int).tolist()
        params["x"] = np.abs(np.array(params["x"])).tolist()
        params.pop("z", None)
    elapsed, status = _timed(spec["area"], spec["id"], params)
    assert elapsed < 30, (key, elapsed, status)
    print(f"CAPTIME-SERIES {key} {elapsed:.1f}s {status[:60]}")


def test_the_caps_are_visible_in_the_catalogue_and_the_documented_ranges_are_those_enforced():
    cat = API.catalog({})
    methods = {m["key"]: m for a in cat["areas"] for m in a["methods"]}
    te = {p["key"]: p for p in methods["infotheory.te"]["params"]}
    assert te["n"]["max"] == 1500 and te["k"]["max"] == 2 and te["l"]["max"] == 2 and te["n_surrogates"]["max"] == 79 and te["lag"]["max"] == 6
    for key, m in methods.items():                                                                                 # the server enforces exactly what the catalogue advertises
        for p in m["params"]:
            if p["type"] in ("number", "int") and p["key"] != "seed":
                with pytest.raises(ApiError):
                    call(m["area"], {"method": m["id"], "params": {p["key"]: p["max"] * 1.5 + 1}})
    assert te["n"]["max"] < 3000                                                                                   # was 3000 before the fix: a narrowing, disclosed here and in docs/mathematical_research_library.md


def test_mlmc_estimate_for_the_documented_default_is_unchanged_by_the_new_work_limit():
    from src.mathlib import calculus as ca
    res = ca.mlmc(100.0, 0.03, 0.25, 1.5, 105.0, 0.05, "european", seed=1)
    assert res["estimate"] == pytest.approx(11.97666655, abs=1e-6)                                                # value recorded in round 1 (same seed)
    with pytest.raises(ValueError, match="request limit"):
        ca.mlmc(100.0, 0.03, 0.25, 1.5, 105.0, 1e-3, "european", seed=1)


# ---------------------------------------------------------------------------------------------------------------------------------------------- i.i.d. permutation warnings
def test_block_one_permutation_tests_carry_a_warning_with_the_lag_one_autocorrelation_and_longer_blocks_do_not():
    r = np.random.default_rng(0)
    e = r.standard_normal(400)
    ar = np.zeros(400)
    for i in range(1, 400):
        ar[i] = 0.9 * ar[i - 1] + e[i]
    for area, method, extra in (("dynamics", "mmd", {"x": ar[:200].tolist(), "y": ar[200:].tolist()}), ("transport", "shift", {})):
        out = call(area, {"method": method, "params": {"n_perm": 19, **extra}})
        warn = [w for w in out["warnings"] if "i.i.d. permutation" in w]
        assert len(warn) == 1 and "lag-1 autocorrelation" in warn[0]
        if extra:
            assert warn[0].startswith("WARNING (autocorrelation detected)")                                       # lag-1 autocorrelation of the pooled AR(0.9) data is far above 0.2
        blocked = call(area, {"method": method, "params": {"n_perm": 19, "block": 20, **extra}})
        assert not [w for w in blocked["warnings"] if "i.i.d. permutation" in w]
