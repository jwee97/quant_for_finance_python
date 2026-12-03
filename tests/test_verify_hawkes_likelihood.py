"""Independent verification of the Hawkes log-likelihood and its analytic gradient (verifier's own implementation).

The reference here shares NO code with ``src/microstructure/hawkes.py`` beyond the data containers: the intensity is evaluated event by event with explicit sums, and the compensator is
integrated NUMERICALLY (adaptive Gauss-Kronrod between every breakpoint: piece edges and event times), not through a closed-form kernel integral. Conventions taken from the model definition in the
docs: events strictly before ``t`` excite (ties do not), a covariate piece is left-open / right-closed (an event sees the value in force just before it)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from src.microstructure import hawkes as hk


# ============================================================================================================================================== independent reference
class Ref:
    """Brute-force reference model. ``times[j]`` sorted arrays, optional ``marks[j]``; parameters as in :class:`hk.HawkesParams` but read from plain arrays."""

    def __init__(self, times, T, mu, alpha, kernel, kp, edges=None, state=None, factors=None, kappa=None, gamma=None, mark_ref=None, marks=None, H=math.inf):
        self.times, self.T, self.marks = times, T, marks
        self.D = len(times)
        self.mu, self.alpha, self.kernel, self.kp, self.H = np.asarray(mu, float), np.asarray(alpha, float), kernel, kp, H
        self.edges = np.array([0.0, T]) if edges is None else np.asarray(edges, float)
        P = len(self.edges) - 1
        self.state = np.zeros(P, int) if state is None else np.asarray(state, int)
        self.K = 0 if factors is None else np.asarray(factors, float).shape[1]
        self.factors = np.zeros((P, 0)) if factors is None else np.asarray(factors, float)
        self.kappa = np.zeros((self.D, self.K)) if kappa is None else np.asarray(kappa, float)
        self.gamma = np.zeros(self.D) if gamma is None else np.asarray(gamma, float)
        self.mark_ref = np.ones(self.D) if mark_ref is None else np.asarray(mark_ref, float)

    def piece(self, t):                                                      # (edges[p], edges[p+1]]: the piece in force just before t
        p = int(np.searchsorted(self.edges, t, side="left")) - 1
        return min(max(p, 0), len(self.state) - 1)

    def g(self, i, j, u):
        if self.kernel == "exp":
            b = self.kp[i][j]
            return b * math.exp(-b * u)
        eta, c = self.kp
        if u > self.H:
            return 0.0
        return (eta - 1.0) * c ** (eta - 1.0) * (u + c) ** (-eta)

    def weight(self, j, k):
        if self.marks is None:
            return 1.0
        return (self.marks[j][k] / self.mark_ref[j]) ** self.gamma[j]

    def lam(self, i, t):
        p = self.piece(t)
        z = self.state[p]
        base = self.mu[z, i] * math.exp(float(self.factors[p] @ self.kappa[i])) if self.K else self.mu[z, i]
        tot = base
        for j in range(self.D):
            for k, s in enumerate(self.times[j]):
                if s < t:
                    tot += self.alpha[z, i, j] * self.weight(j, k) * self.g(i, j, t - s)
        return tot

    def comp(self, i, t0):
        """int_{t0}^T lambda_i(t) dt by adaptive quadrature between breakpoints."""
        extra = [s + self.H for tj in self.times for s in tj] if (self.kernel == 'power' and math.isfinite(self.H)) else []   # the truncated kernel is discontinuous at s + H
        pts = np.unique(np.r_[self.edges, [s for tj in self.times for s in tj], extra, t0, self.T])
        pts = pts[(pts >= t0) & (pts <= self.T)]
        tot = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a < 1e-14:
                continue
            v, _ = integrate.quad(lambda t: self.lam(i, t), a, b, epsabs=1e-13, epsrel=1e-12, limit=200)
            tot += v
        return tot

    def loglik(self, t_start=0.0):
        ll = 0.0
        for i in range(self.D):
            for s in self.times[i]:
                if s >= t_start:
                    ll += math.log(self.lam(i, s))
            ll -= self.comp(i, t_start)
        return ll


def _events(D, T, n, seed, marks=False):
    rng = np.random.default_rng(seed)
    t = [np.sort(rng.uniform(0, T, k)) for k in n[:D]]
    return t, ([rng.lognormal(0, 0.6, len(x)) for x in t] if marks else None)


def _ref_from(ev: hk.EventData, p: hk.HawkesParams, cov=None) -> Ref:
    kp = p.beta.tolist() if p.kernel == "exp" else (p.eta, p.c)
    cv = cov
    return Ref(ev.times, ev.T, p.mu, p.alpha, p.kernel, kp, None if cv is None else cv.edges, None if cv is None else cv.state, None if cv is None else cv.factors, p.kappa, p.gamma, p.mark_ref, ev.marks, p.H)


# ============================================================================================================================================== value against the independent reference
def test_univariate_exponential_value_matches_independent_quadrature():
    t, _ = _events(1, 30.0, (45,), 1)
    ev = hk.EventData(t, 30.0)
    p = hk.HawkesParams.simple([0.7], [[0.45]], 2.5)
    assert hk.loglik(ev, p) == pytest.approx(_ref_from(ev, p).loglik(), abs=1e-8)


def test_bivariate_per_pair_beta_value_and_conditional_window_match():
    t, _ = _events(2, 25.0, (40, 33), 2)
    ev = hk.EventData(t, 25.0)
    p = hk.HawkesParams.simple([0.5, 0.8], [[0.3, 0.2], [0.1, 0.35]], [[2.0, 7.0], [0.7, 4.0]])
    ref = _ref_from(ev, p)
    assert hk.loglik(ev, p) == pytest.approx(ref.loglik(), abs=1e-8)
    for t0 in (8.0, 17.3):
        assert hk.loglik(ev, p, t_start=t0) == pytest.approx(ref.loglik(t0), abs=1e-8)


def test_exact_ties_between_and_within_components_do_not_excite_each_other():
    ev = hk.EventData([np.array([1.0, 2.0, 2.0, 3.5]), np.array([0.5, 2.0, 3.5, 4.0])], 6.0)
    p = hk.HawkesParams.simple([0.6, 0.5], [[0.4, 0.3], [0.2, 0.3]], [[3.0, 2.0], [5.0, 4.0]])
    assert hk.loglik(ev, p) == pytest.approx(_ref_from(ev, p).loglik(), abs=1e-8)


@pytest.mark.parametrize("H", [math.inf, 4.0])
def test_power_law_bivariate_value_matches_independent_quadrature(H):
    t, _ = _events(2, 20.0, (30, 25), 3)
    ev = hk.EventData(t, 20.0)
    p = hk.HawkesParams.simple([0.5, 0.6], [[0.3, 0.15], [0.1, 0.3]], 1.0, kernel="power", eta=2.3, c=0.4, H=H)
    ref = _ref_from(ev, p)
    assert hk.loglik(ev, p) == pytest.approx(ref.loglik(), abs=1e-7)
    assert hk.loglik(ev, p, t_start=9.0) == pytest.approx(ref.loglik(9.0), abs=1e-7)


def test_marked_value_matches_independent_quadrature():
    t, m = _events(2, 25.0, (35, 30), 4, marks=True)
    ev = hk.EventData(t, 25.0, m)
    ref_m = [float(x.mean()) for x in m]
    p = hk.HawkesParams.simple([0.5, 0.6], [[0.3, 0.1], [0.2, 0.3]], [[3.0, 2.0], [4.0, 5.0]], gamma=[0.6, -0.4], mark_ref=np.array(ref_m))
    assert hk.loglik(ev, p) == pytest.approx(_ref_from(ev, p).loglik(), abs=1e-8)


def _states_factors(T, seed):
    rng = np.random.default_rng(seed)
    edges = np.sort(np.r_[0.0, rng.uniform(1, T - 1, 7), T])
    state = rng.integers(0, 2, 8)
    fac = rng.normal(size=(8, 1)) * 0.6
    return hk.Covariates(edges, state, fac)


def test_states_and_factor_value_matches_independent_quadrature():
    T = 24.0
    t, m = _events(2, T, (36, 30), 5, marks=True)
    ev = hk.EventData(t, T, m)
    cov = _states_factors(T, 6)
    p = hk.HawkesParams(np.array([[0.5, 0.7], [0.9, 0.4]]), np.array([[[0.3, 0.1], [0.2, 0.4]], [[0.1, 0.2], [0.3, 0.2]]]), [[2.0, 3.0], [4.0, 5.0]], kappa=[[0.5], [-0.3]], gamma=[0.4, 0.7],
                        mark_ref=np.array([float(x.mean()) for x in m]))
    ref = _ref_from(ev, p, cov)
    assert hk.loglik(ev, p, cov) == pytest.approx(ref.loglik(), abs=1e-8)
    assert hk.loglik(ev, p, cov, t_start=10.0) == pytest.approx(ref.loglik(10.0), abs=1e-8)


def test_covariate_is_left_continuous_an_event_does_not_see_its_own_jump():
    """A covariate that jumps AT an event time: the event must be evaluated with the value in force just before the jump. Changing only the post-jump value of the factor must not change the
    log-likelihood contribution of that event, but must change the compensator after it (checked through the reference)."""
    T = 10.0
    ev = hk.EventData([np.array([2.0, 5.0, 7.0])], T)
    kap = [[1.3]]
    p = hk.HawkesParams.simple([0.8], [[0.0]], 1.0, kappa=kap)
    edges = np.array([0.0, 2.0, 5.0, T])
    # factor values per piece: piece0 (0,2], piece1 (2,5], piece2 (5,T]; the events at 2 and 5 sit exactly on edges
    f = np.array([[0.3], [-0.4], [0.9]])
    cov = hk.Covariates(edges, np.zeros(3, int), f)
    ll = hk.loglik(ev, p, cov)
    want = (math.log(0.8 * math.exp(1.3 * 0.3)) + math.log(0.8 * math.exp(1.3 * -0.4)) + math.log(0.8 * math.exp(1.3 * 0.9))) \
        - sum(0.8 * math.exp(1.3 * f[k, 0]) * (edges[k + 1] - edges[k]) for k in range(3))
    # event at 2.0 uses piece0 (value just before), event at 5.0 piece1, event at 7.0 piece2
    assert ll == pytest.approx(want, abs=1e-12)
    assert ll == pytest.approx(_ref_from(ev, p, cov).loglik(), abs=1e-9)
    # an event at exactly the end of the sample sees the last piece
    ev2 = hk.EventData([np.array([2.0, T])], T)
    assert hk.loglik(ev2, p, cov) == pytest.approx(math.log(0.8 * math.exp(0.39)) + math.log(0.8 * math.exp(1.3 * 0.9)) - sum(0.8 * math.exp(1.3 * f[k, 0]) * (edges[k + 1] - edges[k]) for k in range(3)), abs=1e-12)


def test_intensity_at_event_time_uses_the_pre_event_covariate_and_strict_past():
    ev = hk.EventData([np.array([1.0, 2.0])], 4.0)
    cov = hk.Covariates(np.array([0.0, 2.0, 4.0]), np.array([0, 1]), np.zeros((2, 0)))
    p = hk.HawkesParams(np.array([[1.0], [3.0]]), np.array([[[0.5]], [[0.9]]]), 2.0)
    lam = hk.intensity_at(ev, p, [2.0, 2.0 + 1e-9], cov)[:, 0]
    # at t=2 exactly: state 0 (just before the edge), only the event at 1.0 counts
    assert lam[0] == pytest.approx(1.0 + 0.5 * 2.0 * math.exp(-2.0 * 1.0), rel=1e-12)
    # just after 2: state 1, both events (2.0 is now strictly past)
    assert lam[1] == pytest.approx(3.0 + 0.9 * 2.0 * (math.exp(-2.0 * (2.0 + 1e-9 - 1.0)) + math.exp(-2.0 * 1e-9)), rel=1e-9)


# ============================================================================================================================================== gradient against finite differences of the REFERENCE
def _num_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for k in range(len(x)):
        e = np.zeros_like(x)
        e[k] = h
        g[k] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def test_exponential_gradient_matches_finite_differences_of_the_independent_reference():
    T = 14.0
    t, m = _events(2, T, (22, 18), 7, marks=True)
    ev = hk.EventData(t, T, m)
    cov = _states_factors(T, 8)
    mref = np.array([float(x.mean()) for x in m])
    p = hk.HawkesParams(np.array([[0.5, 0.7], [0.9, 0.4]]), np.array([[[0.3, 0.1], [0.2, 0.4]], [[0.1, 0.2], [0.3, 0.2]]]), [[2.0, 3.0], [4.0, 5.0]], kappa=[[0.5], [-0.3]], gamma=[0.4, 0.7], mark_ref=mref)
    ll, g = hk.loglik(ev, p, cov, grad=True)

    def unpack(x):
        mu = x[:4].reshape(2, 2)
        al = x[4:12].reshape(2, 2, 2)
        be = x[12:16].reshape(2, 2)
        ka = x[16:18].reshape(2, 1)
        ga = x[18:20]
        return mu, al, be, ka, ga

    def fref(x):
        mu, al, be, ka, ga = unpack(x)
        r = Ref(ev.times, T, mu, al, "exp", be.tolist(), cov.edges, cov.state, cov.factors, ka, ga, mref, ev.marks)
        return r.loglik()

    x0 = np.r_[p.mu.ravel(), p.alpha.ravel(), p.beta.ravel(), p.kappa.ravel(), p.gamma]
    assert fref(x0) == pytest.approx(ll, abs=1e-8)
    num = _num_grad(fref, x0, 1e-5)
    mu_n, al_n, be_n, ka_n, ga_n = unpack(num)
    assert np.allclose(g["mu"], mu_n, rtol=2e-5, atol=2e-6)
    assert np.allclose(g["alpha"], al_n, rtol=2e-5, atol=2e-6)
    assert np.allclose(g["kernel"][:, :, 0], be_n, rtol=2e-5, atol=2e-6)
    assert np.allclose(g["kappa"], ka_n, rtol=2e-5, atol=2e-6)
    assert np.allclose(g["gamma"], ga_n, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("H", [math.inf, 5.0])
def test_power_law_gradient_matches_finite_differences_of_the_independent_reference(H):
    T = 12.0
    t, _ = _events(2, T, (20, 16), 9)
    ev = hk.EventData(t, T)
    p = hk.HawkesParams.simple([0.5, 0.6], [[0.3, 0.15], [0.1, 0.3]], 1.0, kernel="power", eta=2.3, c=0.4, H=H)
    ll, g = hk.loglik(ev, p, grad=True)

    def fref(x):
        mu = x[:2].reshape(1, 2)
        al = x[2:6].reshape(1, 2, 2)
        r = Ref(ev.times, T, mu, al, "power", (x[6], x[7]), None, None, None, None, None, None, None, H)
        return r.loglik()

    x0 = np.r_[p.mu.ravel(), p.alpha.ravel(), p.eta, p.c]
    num = _num_grad(fref, x0, 1e-5)
    assert np.allclose(g["mu"].ravel(), num[:2], rtol=5e-5, atol=5e-6)
    assert np.allclose(g["alpha"].ravel(), num[2:6], rtol=5e-5, atol=5e-6)
    assert g["kernel"][:, :, 0].sum() == pytest.approx(num[6], rel=1e-4, abs=1e-5)           # eta and c are shared by all pairs: the analytic gradient is the sum over pairs
    assert g["kernel"][:, :, 1].sum() == pytest.approx(num[7], rel=1e-4, abs=1e-5)


def test_marked_power_law_gradient_in_gamma():
    T = 12.0
    t, m = _events(1, T, (25,), 10, marks=True)
    mref = np.array([float(m[0].mean())])
    ev = hk.EventData(t, T, m)
    p = hk.HawkesParams.simple([0.5], [[0.3]], 1.0, kernel="power", eta=2.4, c=0.5, gamma=[0.5], mark_ref=mref)
    ll, g = hk.loglik(ev, p, grad=True)

    def f(gm):
        return Ref(ev.times, T, p.mu, p.alpha, "power", (2.4, 0.5), None, None, None, None, [gm], mref, ev.marks).loglik()

    h = 1e-5
    assert g["gamma"][0] == pytest.approx((f(0.5 + h) - f(0.5 - h)) / (2 * h), rel=1e-4, abs=1e-6)


# ============================================================================================================================================== structural checks
def test_loglik_is_invariant_to_event_order_in_the_stream_constructor_and_rejects_bad_inputs():
    t = np.array([1.0, 0.4, 2.2])
    ty = np.array([0, 1, 0])
    a = hk.EventData.from_stream(t, ty, 5.0, 2)
    b = hk.EventData([np.array([1.0, 2.2]), np.array([0.4])], 5.0)
    p = hk.HawkesParams.simple([0.5, 0.5], 0.2, 3.0)
    assert hk.loglik(a, p) == pytest.approx(hk.loglik(b, p), abs=1e-14)
    with pytest.raises(ValueError):
        hk.EventData([np.array([2.0, 1.0])], 5.0)
    with pytest.raises(ValueError):
        hk.EventData([np.array([1.0, 6.0])], 5.0)
    with pytest.raises(ValueError):
        hk.EventData([np.array([1.0, float("nan")])], 5.0)
    with pytest.raises(ValueError):
        hk.HawkesParams.simple([0.5], [[-0.1]], 1.0)
    with pytest.raises(ValueError):
        hk.HawkesParams.simple([0.0], [[0.1]], 1.0)


def test_point_in_time_loglik_of_a_prefix_ignores_the_future():
    """The conditional log-likelihood of the window (a, b] given the past must not change if the events after b are rewritten."""
    rng = np.random.default_rng(11)
    T = 40.0
    ev = hk.EventData([np.sort(rng.uniform(0, T, 60)), np.sort(rng.uniform(0, T, 50))], T)
    p = hk.HawkesParams.simple([0.5, 0.6], [[0.3, 0.2], [0.1, 0.3]], 3.0)
    b = 30.0
    base = hk.loglik(ev.truncate(b), p, t_start=15.0)
    rewritten = hk.EventData([np.r_[ev.times[0][ev.times[0] <= b], np.sort(rng.uniform(b, T, 200))], ev.times[1][ev.times[1] <= b]], T)
    assert hk.loglik(rewritten.truncate(b), p, t_start=15.0) == pytest.approx(base, abs=1e-12)
    # intensity at q uses only events strictly before q
    q = np.array([12.0, 25.0, 29.9])
    assert np.allclose(hk.intensity_at(ev, p, q), hk.intensity_at(rewritten, p, q), atol=1e-12)
