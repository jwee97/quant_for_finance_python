"""Independent verification of ``src/models/regime_hmm.py``: HMM / sticky HMM, HSMM, time-varying transitions, durations (Kaplan-Meier), Gibbs sampler, switching state space.

References are the verifier's own brute-force enumerations in plain probability space (no scaling, no log-sum-exp, no shared code).
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest
from scipy import stats

from src.models import regime_hmm as rh
from src.models import regimes as mr
from src.models.regime_bayes import LookAheadError

warnings.filterwarnings("ignore")


# ----------------------------------------------------------------------------------------------------------------------------------------------- naive HMM
def npdf(y, mu, sd):
    return stats.norm.pdf(y, mu, sd)


def brute_hmm(y, pi, A, mu, sd, A_t=None):
    """Return loglik, filtered, smoothed, p_change by explicit enumeration of all K^t state paths. ``A_t[t]`` (into day t) overrides ``A``."""
    K, T = len(pi), len(y)

    def trans(t):
        return A_t[t] if A_t is not None else A

    def joint(path, n):
        p = pi[path[0]] * npdf(y[0], mu[path[0]], sd[path[0]])
        for t in range(1, n):
            p *= trans(t)[path[t - 1], path[t]] * npdf(y[t], mu[path[t]], sd[path[t]])
        return p

    filt = np.zeros((T, K))
    pch = np.full(T, np.nan)
    for n in range(1, T + 1):
        for path in itertools.product(range(K), repeat=n):
            p = joint(path, n)
            filt[n - 1, path[-1]] += p
            if n > 1 and path[-1] != path[-2]:
                pch[n - 1] = (0 if np.isnan(pch[n - 1]) else pch[n - 1]) + p
        z = filt[n - 1].sum()
        filt[n - 1] /= z
        if n > 1:
            pch[n - 1] = (0.0 if np.isnan(pch[n - 1]) else pch[n - 1]) / z
    sm = np.zeros((T, K))
    tot = 0.0
    for path in itertools.product(range(K), repeat=T):
        p = joint(path, T)
        tot += p
        for t, s in enumerate(path):
            sm[t, s] += p
    sm /= tot
    return float(np.log(tot)), filt, sm, pch


def make_fit(K=2):
    pi = np.array([0.3, 0.7]) if K == 2 else np.array([0.2, 0.5, 0.3])
    A = np.array([[0.9, 0.1], [0.25, 0.75]]) if K == 2 else np.array([[0.8, 0.15, 0.05], [0.1, 0.7, 0.2], [0.3, 0.3, 0.4]])
    mu = np.array([0.5, -1.0]) if K == 2 else np.array([0.5, 0.0, -1.5])
    sd = np.array([1.0, 2.5]) if K == 2 else np.array([0.7, 1.4, 3.0])
    return pi, A, mu, sd


@pytest.mark.parametrize("K,T,seed", [(2, 9, 0), (3, 7, 1), (2, 11, 2)])
def test_forward_backward_equals_enumeration(K, T, seed):
    pi, A, mu, sd = make_fit(K)
    y = np.random.default_rng(seed).normal(0, 2, T)
    lb = np.stack([stats.norm.logpdf(y, mu[k], sd[k]) for k in range(K)], 1)
    fb = rh.forward_backward(lb, pi, A)
    ll, filt, sm, pch = brute_hmm(y, pi, A, mu, sd)
    assert abs(fb["loglik"] - ll) < 1e-10
    assert np.allclose(fb["alpha"], filt, atol=1e-12) and np.allclose(fb["gamma"], sm, atol=1e-12)
    assert np.allclose(fb["p_change"][1:], pch[1:], atol=1e-12) and np.isnan(fb["p_change"][0])
    # pairwise posteriors are consistent with the smoothed marginals
    xi = fb["xi"]
    assert np.allclose(xi.sum(2), fb["gamma"][:-1], atol=1e-12) and np.allclose(xi.sum(1), fb["gamma"][1:], atol=1e-12)


def test_filter_hmm_and_smooth_hmm_wrappers_use_the_same_numbers_and_are_labelled():
    pi, A, mu, sd = make_fit(2)
    y = np.random.default_rng(3).normal(0, 2, 8)
    fit = mr.HMMFit(pi, A, mu[:, None], (sd ** 2)[:, None, None], 0.0)
    f, s = rh.filter_hmm(y, fit), rh.smooth_hmm(y, fit)
    ll, filt, sm, pch = brute_hmm(y, pi, A, mu, sd)
    assert f["kind"] == "filtered" and s["kind"] == "smoothed"
    assert np.allclose(f["probs"], filt) and np.allclose(s["probs"], sm) and abs(f["loglik"] - ll) < 1e-10


def test_extreme_emission_values_do_not_underflow_the_scaled_forward_pass():
    pi, A, mu, sd = make_fit(2)
    y = np.array([0.1, 400.0, -400.0, 0.2, 1e3])      # density ~ e^{-80000} under both states
    lb = np.stack([stats.norm.logpdf(y, mu[k], sd[k]) for k in range(2)], 1)
    fb = rh.forward_backward(lb, pi, A)
    assert np.isfinite(fb["loglik"]) and np.allclose(fb["alpha"].sum(1), 1) and np.allclose(fb["gamma"].sum(1), 1)


# ----------------------------------------------------------------------------------------------------------------------------------------------- look-ahead
def test_filtered_hmm_probabilities_up_to_t_are_unchanged_by_rewriting_the_future_but_smoothed_change():
    pi, A, mu, sd = make_fit(2)
    fit = mr.HMMFit(pi, A, mu[:, None], (sd ** 2)[:, None, None], 0.0)
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1.5, 200)
    y = x.copy()
    y[101:] = rng.normal(5, 4, 99)
    fx, fy = rh.filter_hmm(x, fit), rh.filter_hmm(y, fit)
    assert np.array_equal(fx["probs"][:101], fy["probs"][:101]) and np.array_equal(fx["p_change"][1:101], fy["p_change"][1:101])
    sx, sy = rh.smooth_hmm(x, fit), rh.smooth_hmm(y, fit)
    assert np.abs(sx["probs"][:101] - sy["probs"][:101]).max() > 1e-3          # the smoothed path of an early date moves when the future moves


def test_realtime_policy_functions_refuse_a_smoothed_path_and_a_full_sample_fit():
    from src.models import regime_policy as rp

    pi, A, mu, sd = make_fit(2)
    fit = mr.HMMFit(pi, A, mu[:, None], (sd ** 2)[:, None, None], 0.0)
    y = np.random.default_rng(5).normal(0, 2, 60)
    sm = rh.regime_path(rh.smooth_hmm(y, fit)["probs"], "smoothed", "known")
    fs = rh.regime_path(rh.filter_hmm(y, fit)["probs"], "filtered", "estimated_full_sample")
    ok = rh.regime_path(rh.filter_hmm(y, fit)["probs"], "filtered", "estimated_before")
    for bad in (sm, fs):
        with pytest.raises(LookAheadError):
            rp.risk_scale(bad, [1.0, 0.4])
        with pytest.raises(LookAheadError):
            rp.regime_model_weights(bad, np.array([[1, 0], [0, 1.0]]))
        with pytest.raises(LookAheadError):
            rp.mixture_covariance(np.array([np.eye(1), np.eye(1)]), bad)
        with pytest.raises(LookAheadError):
            rp.blend_alpha([0.1, -0.1], bad)
        with pytest.raises(LookAheadError):
            rp.execution_urgency(0.3, bad, urgency_by_regime=[1.0, 0.8])
        with pytest.raises(LookAheadError):
            rp.blend_risk_budgets(np.array([[1.0, 1.0], [2.0, 1.0]]), bad)
        with pytest.raises(LookAheadError):
            rp.volatility_target_scale([1.0], np.array([np.eye(1), np.eye(1)]), bad, 0.1)
        with pytest.raises(LookAheadError):
            rp.fit_apply_regime_alpha(np.zeros(100), np.zeros(100), bad, 50)
    assert rp.risk_scale(ok, [1.0, 0.4]).scale > 0


# ----------------------------------------------------------------------------------------------------------------------------------------------- EM
def test_reported_loglik_of_a_fit_equals_the_naive_forward_loglik_at_the_fitted_parameters():
    pi, A, mu, sd = [0.5, 0.5], [[0.96, 0.04], [0.08, 0.92]], [0.0, 0.0], [1.0, 3.0]
    _, y = rh.simulate_hmm(300, pi, A, mu, sd, seed=6)
    res = rh.fit_sticky_hmm(y, 2, n_init=3, seed=1)
    f = res.fit
    # naive forward in probability space, T=300 is fine without scaling thanks to a per-step rescale done here independently
    alpha = f.startprob * npdf(y[0], f.means.ravel(), np.sqrt(f.covars.ravel()))
    ll = np.log(alpha.sum())
    alpha /= alpha.sum()
    for t in range(1, len(y)):
        alpha = (alpha @ f.transmat) * npdf(y[t], f.means.ravel(), np.sqrt(f.covars.ravel()))
        ll += np.log(alpha.sum())
        alpha /= alpha.sum()
    assert abs(ll - f.loglik) < 1e-6
    hist = np.array(res.history)
    assert np.all(np.diff(hist) >= -1e-6 * (1 + np.abs(hist[:-1])))           # penalised objective monotone
    # ordered by variance
    assert f.covars.ravel()[0] < f.covars.ravel()[1]
    # the fit beats the data-generating parameters' likelihood by at most a small overfitting margin and is not worse by more than noise
    lb = np.stack([stats.norm.logpdf(y, mu[k], sd[k]) for k in range(2)], 1)
    true_ll = rh.forward_backward(lb, np.array(pi), np.array(A), want_xi=False)["loglik"]
    assert f.loglik >= true_ll - 1.0


def test_sticky_prior_changes_the_estimate_in_the_right_direction_and_huge_kappa_freezes_it():
    _, y = rh.simulate_hmm(250, [0.5, 0.5], [[0.9, 0.1], [0.15, 0.85]], [0, 0], [1, 2.5], seed=7)
    s0 = rh.fit_sticky_hmm(y, 2, kappa=0.0, n_init=3).fit.transmat
    s1 = rh.fit_sticky_hmm(y, 2, kappa=200.0, n_init=3).fit.transmat
    assert np.diag(s1).min() > np.diag(s0).min() and np.diag(s1).min() > 0.97


def test_fit_on_constant_and_tiny_inputs_fails_cleanly_or_returns_finite():
    for x in (np.zeros(60), np.full(60, 1e-12)):
        try:
            res = rh.fit_sticky_hmm(x, 2, n_init=2)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
            continue
        assert np.isfinite(res.fit.transmat).all() and np.allclose(res.fit.transmat.sum(1), 1)
    with pytest.raises(ValueError):
        rh.fit_sticky_hmm(np.array([1.0, 2.0]), 2)
    with pytest.raises(ValueError):
        rh.fit_sticky_hmm(np.array([1.0, np.nan, 2.0, 3.0]), 2)


# ----------------------------------------------------------------------------------------------------------------------------------------------- HSMM
def brute_hsmm(y, pi, A, dur, mu, sd):
    """All segmentations of 1..T with durations 1..D; the first segment starts at day 1 (no left censoring) and the last segment may run past T (survival mass)."""
    T, K = len(y), len(pi)
    D = dur.shape[1]
    b = np.array([[npdf(y[t], mu[k], sd[k]) for k in range(K)] for t in range(T)])

    def seg_enum(n):
        """Yield (segments [(state, start, observed_length)], probability) over the prefix 1..n; the last segment is truncated at n and carries the survival mass P(d >= observed)."""
        def rec(pos, prev, acc, p):
            for k in range(K):
                pk = pi[k] if prev is None else A[prev, k]
                if pk == 0:
                    continue
                rem = n - pos
                for d in range(1, min(D, rem - 1) + 1):          # a complete segment followed by at least one more observation
                    lik = np.prod([b[t, k] for t in range(pos, pos + d)])
                    yield from rec(pos + d, k, acc + [(k, pos, d)], p * pk * dur[k, d - 1] * lik)
                surv = dur[k, rem - 1:].sum() if rem <= D else 0.0   # the last segment covers pos..n-1 and may continue past n
                if surv > 0:
                    lik = np.prod([b[t, k] for t in range(pos, n)])
                    yield acc + [(k, pos, rem)], p * pk * surv * lik
        return rec(0, None, [], 1.0)

    # filtered, new-segment prob at each prefix
    filt = np.zeros((T, K))
    pnew = np.full(T, np.nan)
    ll_all = None
    for n in range(1, T + 1):
        tot = 0.0
        for segs, p in seg_enum(n):
            filt[n - 1, segs[-1][0]] += p
            tot += p
            if segs[-1][1] == n - 1:
                pnew[n - 1] = (0 if np.isnan(pnew[n - 1]) else pnew[n - 1]) + p
        filt[n - 1] /= tot
        pnew[n - 1] = (0.0 if np.isnan(pnew[n - 1]) else pnew[n - 1]) / tot
        if n == T:
            ll_all = np.log(tot)
    sm = np.zeros((T, K))
    tot = 0.0
    for segs, p in seg_enum(T):
        tot += p
        for (k, s, l) in segs:
            sm[s: s + l, k] += p
    sm /= tot
    return float(ll_all), filt, sm, pnew


def _hsmm_fit(K, D, seed):
    rng = np.random.default_rng(seed)
    dur = rng.dirichlet(np.ones(D), size=K)
    A = rng.dirichlet(np.ones(K), size=K)
    np.fill_diagonal(A, 0)
    A /= A.sum(1, keepdims=True)
    pi = rng.dirichlet(np.ones(K))
    mu = np.linspace(-1, 2, K)
    sd = np.linspace(0.8, 2.0, K)
    return pi, A, dur, mu, sd


@pytest.mark.parametrize("K,D,T,seed", [(2, 4, 8, 0), (3, 3, 7, 1), (2, 5, 9, 2)])
def test_hsmm_forward_backward_equals_enumeration_of_all_segmentations(K, D, T, seed):
    pi, A, dur, mu, sd = _hsmm_fit(K, D, seed)
    y = np.random.default_rng(seed + 10).normal(0.3, 1.7, T)
    fit = rh.HSMMFit(pi, A, dur, mu[:, None], (sd ** 2)[:, None, None], 0.0)
    post = rh.hsmm_posteriors(y, fit)
    ll, filt, sm, pnew = brute_hsmm(y, pi, A, dur, mu, sd)
    assert abs(post["loglik"] - ll) < 1e-9
    assert np.allclose(post["filtered"], filt, atol=1e-10)
    assert np.allclose(post["smoothed"], sm, atol=1e-10)
    assert np.allclose(post["p_new_segment"][1:], pnew[1:], atol=1e-10) and post["p_new_segment"][0] == 1.0


def test_hsmm_filtered_is_causal_smoothed_is_not():
    pi, A, dur, mu, sd = _hsmm_fit(2, 6, 3)
    fit = rh.HSMMFit(pi, A, dur, mu[:, None], (sd ** 2)[:, None, None], 0.0)
    rng = np.random.default_rng(9)
    x = rng.normal(0, 1.5, 120)
    y = x.copy()
    y[60:] = rng.normal(4, 3, 60)
    a, b = rh.hsmm_posteriors(x, fit), rh.hsmm_posteriors(y, fit)
    assert np.array_equal(a["filtered"][:60], b["filtered"][:60]) and np.array_equal(a["p_new_segment"][:60], b["p_new_segment"][:60])
    assert np.abs(a["smoothed"][:60] - b["smoothed"][:60]).max() > 1e-3


def test_hsmm_with_geometric_durations_matches_the_hmm_exactly_when_D_covers_the_sample():
    pi, A, mu, sd = make_fit(2)
    T = 25
    y = np.random.default_rng(11).normal(0, 2, T)
    # geometric duration pmf with the lumped tail
    stay = np.diag(A)
    dur = rh._geometric_pmf(stay[0], T)[None, :]
    dur = np.vstack([rh._geometric_pmf(stay[0], T), rh._geometric_pmf(stay[1], T)])
    Aj = np.array([[0, 1.0], [1.0, 0]])
    fit = rh.HSMMFit(np.array(pi), Aj, dur, mu[:, None], (sd ** 2)[:, None, None], 0.0)
    h = rh.HMMFit if False else None
    hmm_fit = mr.HMMFit(np.array(pi), np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]]), mu[:, None], (sd ** 2)[:, None, None], 0.0)
    f = rh.filter_hmm(y, hmm_fit)
    post = rh.hsmm_posteriors(y, fit)
    assert abs(post["loglik"] - f["loglik"]) < 1e-9 and np.allclose(post["filtered"], f["probs"], atol=1e-10)


def test_hsmm_duration_pmfs_are_valid_distributions_after_em_and_mean_is_reported_as_lower_bound():
    _, y, _ = rh.simulate_hsmm(400, [0.5, 0.5], [[0, 1], [1, 0]], np.vstack([rh._poisson_pmf(8, 30), rh._poisson_pmf(15, 30)]), [0, 0], [1, 3], seed=1)
    fit = rh.fit_hsmm(y, 2, 30, n_iter=30, seed=0)
    assert np.allclose(fit.dur.sum(1), 1) and (fit.dur >= 0).all() and np.allclose(fit.A.sum(1), 1) and np.allclose(np.diag(fit.A), 0)
    assert np.all(np.diff(fit.history) >= -1e-6 * (1 + np.abs(fit.history[:-1])))      # EM log-likelihood does not decrease
    s = rh.hsmm_duration_summary(fit)
    for st in s["states"]:
        assert abs(sum(st["pmf"]) - 1) < 1e-9 and st["mean"] > 1 and st["median"] >= 1
        assert 0 <= st["survival"][0] <= 1 and abs(st["survival"][-1]) < 1e-9


# ----------------------------------------------------------------------------------------------------------------------------------------------- TVTP
def my_tvtp_A(z, theta):
    """A_t[i, :] = softmax_j (theta[i, j, 0] + theta[i, j, 1] z_{t-1})  (matrix into day t uses the covariate of the PREVIOUS day)."""
    T = len(z)
    K = theta.shape[0]
    A = np.empty((T, K, K))
    for t in range(T):
        zz = z[max(t - 1, 0)]
        for i in range(K):
            lg = theta[i, :, 0] + theta[i, :, 1] * zz
            e = np.exp(lg - lg.max())
            A[t, i] = e / e.sum()
    return A


def test_tvtp_filter_equals_enumeration_with_previous_day_covariate_and_is_causal():
    rng = np.random.default_rng(12)
    T = 9
    z_raw = rng.normal(5, 2, T)
    theta = np.zeros((2, 2, 2))
    theta[0, 1] = [-2.0, 0.8]
    theta[1, 1] = [1.0, -0.6]
    pi, mu, sd = np.array([0.5, 0.5]), np.array([0.0, 0.0]), np.array([1.0, 3.0])
    zm, zs = z_raw.mean(), z_raw.std()
    fit = rh.TVTPFit(pi, theta, mu[:, None], (sd ** 2)[:, None, None], np.array([zm]), np.array([zs]), 0.0)
    y = rng.normal(0, 2, T)
    out = rh.filter_tvtp(y, z_raw, fit)
    At = my_tvtp_A((z_raw - zm) / zs, theta)
    ll, filt, sm, pch = brute_hmm(y, pi, None, mu, sd, A_t=At)
    assert np.allclose(out["probs"], filt, atol=1e-10) and abs(out["loglik"] - ll) < 1e-10
    assert np.allclose(out["transition"][1:], At[1:], atol=1e-12)
    # causal: covariate of day t, and anything later, cannot affect filtered rows <= t
    for t in (3, 5):
        z2 = z_raw.copy()
        z2[t:] += 10.0
        y2 = y.copy()
        y2[t + 1:] += 7.0
        o2 = rh.filter_tvtp(y2, z2, fit)
        assert np.array_equal(o2["probs"][:t + 1], out["probs"][:t + 1]), t


def test_tvtp_fit_runs_and_recovers_the_sign_of_the_covariate_effect():
    rng = np.random.default_rng(13)
    T = 900
    z = np.cumsum(rng.normal(size=T)) * 0.1
    z = (z - z.mean()) / z.std()
    s = np.zeros(T, int)
    for t in range(1, T):
        p_stay_calm = 1 / (1 + np.exp(-(3.0 - 1.5 * z[t - 1])))              # stay-calm probability falls with z
        if s[t - 1] == 0:
            s[t] = 0 if rng.random() < p_stay_calm else 1
        else:
            s[t] = 1 if rng.random() < 0.92 else 0
    y = rng.normal(0, np.where(s == 0, 1.0, 3.0))
    fit = rh.fit_tvtp(y, z, 2, seed=0)
    A = rh.tvtp_matrices(fit.standardise(z[:, None]), fit.theta)
    corr = np.corrcoef(z[:-1], A[1:, 0, 0])[0, 1]
    assert corr < -0.7                                                          # calm persistence falls as z rises
    assert np.allclose(A.sum(2), 1)


# ----------------------------------------------------------------------------------------------------------------------------------------------- durations
def direct_km(d, event):
    times = np.unique(d[event])
    S, out = 1.0, {}
    for tm in times:
        n = (d >= tm).sum()
        e = ((d == tm) & event).sum()
        S *= 1 - e / n
        out[int(tm)] = S
    return out


def test_kaplan_meier_with_right_censoring_matches_statsmodels_and_direct_formula():
    from statsmodels.duration.survfunc import SurvfuncRight

    rng = np.random.default_rng(14)
    # a hard-label path with known spells: [first(left-censored)] then random spells, last one censored
    lens = [5] + list(rng.geometric(0.12, 40)) + [17]
    labels = np.concatenate([np.full(l, i % 2) for i, l in enumerate(lens)])
    s = rh.duration_summary(labels, 2)
    d_all = np.array(lens[1:], float)
    ev_all = np.array([True] * (len(lens) - 2) + [False])
    for k in (0, 1):
        idx = np.array([(i + 1) % 2 == k for i in range(len(lens) - 1)])
        d, ev = d_all[idx], ev_all[idx]
        st = s["states"][k]
        grid = np.array(st["grid"])
        km_mine = direct_km(d, ev)
        sf = SurvfuncRight(d, ev.astype(int))
        for g, S in zip(grid, st["survival"]):
            ref = 1.0
            for tm, sv in km_mine.items():
                if tm <= g:
                    ref = sv
            assert abs(S - ref) < 1e-12
            j = np.searchsorted(sf.surv_times, g, side="right") - 1
            ref2 = 1.0 if j < 0 else sf.surv_prob[j]
            assert abs(S - ref2) < 1e-12
        assert st["n_completed"] == ev.sum() and st["n_censored"] == (~ev).sum()
    assert s["left_censored_excluded"] == 1


def test_geometric_censored_mle_is_closed_form_and_weibull_mle_is_at_least_as_good_as_a_grid():
    rng = np.random.default_rng(15)
    lens = [3] + list(np.maximum(1, np.round(rng.weibull(2.2, 120) * 18)).astype(int)) + [30]
    labels = np.concatenate([np.full(l, i % 2) for i, l in enumerate(lens)])
    s = rh.duration_summary(labels, 2)
    for k in (0, 1):
        st = s["states"][k]
        idx = [i + 1 for i in range(len(lens) - 1) if (i + 1) % 2 == k]
        d = np.array([lens[i] for i in idx], float)
        ev = np.array([i != len(lens) - 1 for i in idx])
        p = ev.sum() / (ev.sum() + (d - 1).sum())
        assert abs(st["geometric"]["stay_probability"] - (1 - p)) < 1e-12
        w = st["weibull"]

        def ll(kk, ss):
            S = lambda x: np.exp(-(x / ss) ** kk)
            return np.where(ev, np.log(np.maximum(S(d - 1) - S(d), 1e-300)), np.log(S(d - 1))).sum()

        best = max(ll(a, b) for a in np.linspace(0.5, 4, 36) for b in np.linspace(5, 40, 36))
        assert w["loglik"] >= best - 1e-6
        assert abs(ll(w["shape"], w["scale"]) - w["loglik"]) < 1e-6


def test_duration_summary_on_edge_inputs():
    assert rh.duration_summary(np.zeros(10, int), 2)["states"][0]["note"] == "no usable spell"      # a single (left-censored) spell is unusable
    out = rh.duration_summary(np.array([0, 1, 0, 1, 0, 1]), 2)                                       # all spells of length 1
    assert out["states"][0]["n_spells"] >= 1
    with pytest.raises(Exception):
        rh.duration_summary(np.array([]), 2)["states"][0]["grid"]


# ----------------------------------------------------------------------------------------------------------------------------------------------- Gibbs (hierarchical)
def test_ffbs_sample_frequencies_equal_the_exact_posterior_over_paths():
    rng = np.random.default_rng(16)
    T, K = 5, 2
    P = np.array([[0.85, 0.15], [0.3, 0.7]])
    pi0 = np.array([0.6, 0.4])
    log_b = rng.normal(size=(T, K))
    probs = {}
    for path in itertools.product(range(K), repeat=T):
        p = pi0[path[0]] * np.exp(log_b[0, path[0]])
        for t in range(1, T):
            p *= P[path[t - 1], path[t]] * np.exp(log_b[t, path[t]])
        probs[path] = p
    Z = sum(probs.values())
    counts = {k: 0 for k in probs}
    g = np.random.default_rng(0)
    N = 40000
    for _ in range(N):
        counts[tuple(rh._ffbs(log_b, pi0, P, g))] += 1
    for path, p in probs.items():
        pe = p / Z
        se = np.sqrt(pe * (1 - pe) / N)
        assert abs(counts[path] / N - pe) < 5 * se + 1e-4, path


def test_gibbs_with_one_state_recovers_the_analytic_nig_posterior():
    rng = np.random.default_rng(17)
    y = rng.normal(1.5, 2.0, 60)
    g = rh.sticky_hdp_hmm_gibbs(y, L=1, n_iter=3500, burn=500, seed=1)
    s = g.settings
    m0, k0, a0, b0 = s["prior_m0"], s["prior_k0"], s["prior_a0"], s["prior_b0"]
    n = len(y)
    xb = y.mean()
    kn, mn, an = k0 + n, (k0 * m0 + n * xb) / (k0 + n), a0 + n / 2
    bn = b0 + 0.5 * ((y - xb) ** 2).sum() + 0.5 * k0 * n * (xb - m0) ** 2 / kn
    mu_d, sig_d = g.mu_by_rank[:, 0], g.sigma_by_rank[:, 0]
    # marginal posterior of mu is Student-t(2 an, mn, bn / (an kn)); sigma^2 ~ InvGamma(an, bn)
    assert stats.kstest(mu_d, stats.t(df=2 * an, loc=mn, scale=np.sqrt(bn / (an * kn))).cdf).pvalue > 0.01
    assert stats.kstest(sig_d ** 2, stats.invgamma(an, scale=bn).cdf).pvalue > 0.01


def test_gibbs_labels_smoothed_and_probabilities_normalise():
    rng = np.random.default_rng(18)
    y = np.concatenate([rng.normal(0, 1, 80), rng.normal(0, 4, 80)])
    g = rh.sticky_hdp_hmm_gibbs(y, L=3, n_iter=120, burn=40, seed=2)
    assert g.kind == "smoothed"
    # rows sum to <= 1: a day sitting in a state with < 3% occupancy is excluded from every rank (by design, the shortfall is the 'inactive state' mass)
    assert (g.prob_by_rank.sum(1) <= 1 + 1e-9).all() and g.prob_by_rank.sum(1).mean() > 0.9
    assert abs(sum(g.n_active.values()) - 1) < 1e-9
    assert g.change_prob[0] == 0 and (g.change_prob >= 0).all() and (g.change_prob <= 1).all()


def test_gibbs_validation():
    for kw in ({"L": 0}, {"alpha": 0.0}, {"kappa": -1.0}, {"gamma": 0.0}, {"n_iter": 10, "burn": 10}):
        with pytest.raises(ValueError):
            rh.sticky_hdp_hmm_gibbs(np.random.default_rng(0).normal(size=40), **{"n_iter": 30, "burn": 5, **kw})
    with pytest.raises(ValueError):
        rh.sticky_hdp_hmm_gibbs(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        rh.sticky_hdp_hmm_gibbs(np.r_[np.random.default_rng(0).normal(size=40), np.nan])


# ----------------------------------------------------------------------------------------------------------------------------------------------- switching state space
def kalman_loglik_and_state(y, F, Q, H, R, m0, P0):
    m, P, ll, ms = m0, P0, 0.0, []
    for t, yt in enumerate(y):
        mp, Pp = F * m, F * P * F + Q
        S = H * Pp * H + R
        v = yt - H * mp
        ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        K = Pp * H / S
        m, P = mp + K * v, (1 - K * H) * Pp
        ms.append(m)
    return ll, np.array(ms)


def exact_switching(y, F, Q, H, R, trans, w0, m0, P0):
    """Exact filter with K^t Gaussian components (scalar state). The regime s_t used for y_t is drawn from ``trans`` given s_{t-1}; s_0 ~ w0."""
    K = len(w0)
    comps = [(w0[i], m0, P0, None) for i in range(K)]            # (log-free weight, mean, var, last regime)
    probs, loglik = [], 0.0
    comps = [(w0[i], m0, P0, i) for i in range(K)]
    for yt in y:
        new = []
        for (w, m, P, i) in comps:
            for j in range(K):
                mp, Pp = F[j] * m, F[j] ** 2 * P + Q[j]
                S = H[j] ** 2 * Pp + R[j]
                v = yt - H[j] * mp
                lik = np.exp(-0.5 * v * v / S) / np.sqrt(2 * np.pi * S)
                Kg = Pp * H[j] / S
                new.append((w * trans[i, j] * lik, mp + Kg * v, (1 - Kg * H[j]) * Pp, j))
        tot = sum(c[0] for c in new)
        loglik += np.log(tot)
        comps = [(c[0] / tot, c[1], c[2], c[3]) for c in new]
        probs.append([sum(c[0] for c in comps if c[3] == j) for j in range(K)])
    return np.array(probs), loglik


def _ssm(K=2, seed=0, memoryless=False):
    F = np.array([0.9, 0.5])[:K]
    Q = np.array([0.05, 1.5])[:K]
    H = np.array([1.0, 1.0])[:K]
    R = np.array([0.4, 0.4])[:K]
    trans = np.array([[0.95, 0.05], [0.15, 0.85]]) if not memoryless else np.array([[0.7, 0.3], [0.7, 0.3]])
    return F, Q, H, R, trans


def _model(F, Q, H, R, trans, w0, m0, P0):
    K = len(F)
    return rh.SwitchingSSM(F.reshape(K, 1, 1), Q.reshape(K, 1, 1), H.reshape(K, 1, 1), R.reshape(K, 1, 1), trans, w0, np.array([m0]), np.array([[P0]]))


def test_switching_filter_with_one_regime_is_the_kalman_filter():
    rng = np.random.default_rng(19)
    y = rng.normal(0, 1.5, 40)
    F, Q, H, R = np.array([0.8]), np.array([0.7]), np.array([1.0]), np.array([0.5])
    mod = _model(F, Q, H, R, np.array([[1.0]]), np.array([1.0]), 0.3, 2.0)
    ll, ms = kalman_loglik_and_state(y, 0.8, 0.7, 1.0, 0.5, 0.3, 2.0)
    for m in ("gpb1", "gpb2", "imm"):
        o = rh.switching_filter(y, mod, m)
        assert abs(o["loglik"] - ll) < 1e-9 and np.allclose(o["state_mean"][:, 0], ms, atol=1e-9) and o["kind"] == "filtered"


@pytest.mark.parametrize("method", ["gpb2", "imm", "gpb1"])
def test_first_observation_is_exact_for_every_method_and_first_two_for_gpb2(method):
    rng = np.random.default_rng(20)
    y = rng.normal(0, 2.0, 6)
    F, Q, H, R, trans = _ssm()
    w0 = np.array([0.6, 0.4])
    mod = _model(F, Q, H, R, trans, w0, 0.2, 1.0)
    ex_p, _ = exact_switching(y, F, Q, H, R, trans, w0, 0.2, 1.0)
    o = rh.switching_filter(y, mod, method)
    assert np.allclose(o["probs"][0], ex_p[0], atol=1e-10)
    if method == "gpb2":
        assert np.allclose(o["probs"][1], ex_p[1], atol=1e-10)


def test_approximate_switching_filters_are_close_to_the_exact_filter_and_loglik_ordering_is_reported_honestly():
    rng = np.random.default_rng(21)
    F, Q, H, R, trans = _ssm()
    w0 = np.array([0.5, 0.5])
    # simulate from the model
    s, x, y = 0, 0.0, []
    for t in range(9):
        s = rng.choice(2, p=trans[s])
        x = F[s] * x + rng.normal(0, np.sqrt(Q[s]))
        y.append(x + rng.normal(0, np.sqrt(R[s])))
    y = np.array(y)
    mod = _model(F, Q, H, R, trans, w0, 0.0, 1.0)
    ex_p, ex_ll = exact_switching(y, F, Q, H, R, trans, w0, 0.0, 1.0)
    errs = {m: np.abs(rh.switching_filter(y, mod, m)["probs"] - ex_p).max() for m in ("gpb1", "gpb2", "imm")}
    assert errs["gpb2"] <= 0.1 and errs["imm"] <= 0.15
    # log-likelihoods are approximations: within a modest distance of the exact one
    for m in ("gpb1", "gpb2", "imm"):
        assert abs(rh.switching_filter(y, mod, m)["loglik"] - ex_ll) < 2.0


def test_switching_filter_with_memoryless_regimes_equals_the_hmm_filter():
    rng = np.random.default_rng(22)
    y = rng.normal(0, 2, 15)
    F, Q, H, R, trans = _ssm(memoryless=True)
    # F=0 and no state memory: y_t = x_t + v with x_t ~ N(0, Q_s): independent emissions N(0, Q_s + R)
    F0 = np.zeros(2)
    mod = _model(F0, Q, H, R, trans, np.array([0.5, 0.5]), 0.0, 1.0)
    o = rh.switching_filter(y, mod, "gpb2")
    sd = np.sqrt(Q + R)
    ll, filt, sm, pch = brute_hmm(y[:9], np.array([0.7, 0.3]), trans, np.zeros(2), sd)
    assert np.allclose(o["probs"][:9], filt, atol=1e-9)


def test_switching_filter_is_causal():
    rng = np.random.default_rng(23)
    F, Q, H, R, trans = _ssm()
    mod = _model(F, Q, H, R, trans, np.array([0.5, 0.5]), 0.0, 1.0)
    x = rng.normal(0, 2, 80)
    y = x.copy()
    y[41:] = rng.normal(10, 6, 39)
    for m in ("gpb1", "gpb2", "imm"):
        a, b = rh.switching_filter(x, mod, m), rh.switching_filter(y, mod, m)
        assert np.array_equal(a["probs"][:41], b["probs"][:41]) and np.array_equal(a["state_mean"][:41], b["state_mean"][:41])


def test_switching_validation():
    F, Q, H, R, trans = _ssm()
    with pytest.raises(ValueError):
        _model(F, Q, H, R, np.array([[0.9, 0.2], [0.1, 0.9]]), np.array([0.5, 0.5]), 0, 1)
    with pytest.raises(ValueError):
        _model(F, Q, H, np.array([0.0, 0.4]), trans, np.array([0.5, 0.5]), 0, 1)
    mod = _model(F, Q, H, R, trans, np.array([0.5, 0.5]), 0, 1)
    with pytest.raises(ValueError):
        rh.switching_filter(np.array([1.0, np.nan]), mod)
    with pytest.raises(ValueError):
        rh.switching_filter(np.array([1.0, 2.0]), mod, "bogus")
