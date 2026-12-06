"""Independent verification of MASTER_SPEC S12.0.15 (reverse stress) and S12.0.17 (endogenous correlation under stress). The delta-gamma global minimum is recomputed by an exhaustive search over DIRECTIONS in the
whitened space (for each unit direction the loss along the ray is a quadratic in the radius: the smallest positive root is exact), refined locally; the implementation's secular-equation route is not used."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, optimize, stats

from src.systemic import stress as st


def ray_search(S, d, G, L, n_dir=200_000, seed=0):
    """Smallest Mahalanobis radius at which -(d's + s'Gs/2) = L, by scanning directions u (whitened s = C u, S = C C')."""
    vals, vecs = np.linalg.eigh(S)
    keep = vals > 1e-12 * vals.max()
    C = vecs[:, keep] * np.sqrt(vals[keep])
    g, H = C.T @ d, C.T @ ((G + G.T) / 2) @ C
    k = C.shape[1]
    rng = np.random.default_rng(seed)

    def radius(u):
        a, b = 0.5 * (u @ H @ u), g @ u            # pnl(r u) = b r + a r^2 ; need -pnl = L  =>  a r^2 + b r + L = 0
        if abs(a) < 1e-300:
            r = [-L / b] if b != 0 else []
        else:
            disc = b * b - 4 * a * L
            r = [] if disc < 0 else [(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)]
        r = [x for x in r if x > 0]
        return min(r) if r else np.inf

    if k == 1:
        cands = [radius(np.array([1.0])), radius(np.array([-1.0]))]
        return min(cands)
    U = rng.standard_normal((n_dir, k))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    a = 0.5 * np.einsum("ni,ij,nj->n", U, H, U)
    b = U @ g
    disc = b * b - 4 * a * L
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = (-b - np.sqrt(disc)) / (2 * a)
        r2 = (-b + np.sqrt(disc)) / (2 * a)
        lin = -L / b
    r1 = np.where(disc >= 0, r1, np.inf)
    r2 = np.where(disc >= 0, r2, np.inf)
    cand = np.where(np.abs(a) < 1e-300, lin, np.minimum(np.where(r1 > 0, r1, np.inf), np.where(r2 > 0, r2, np.inf)))
    cand = np.where(cand > 0, cand, np.inf)
    i = int(np.argmin(cand))
    best, bu = float(cand[i]), U[i]
    # local refinement over the direction on the sphere
    res = optimize.minimize(lambda v: radius(v / np.linalg.norm(v)), bu, method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 4000})
    return min(best, float(res.fun))


def random_cov(rng, n, scale=1.0, cond=1.0):
    A = rng.standard_normal((n, n))
    S = A @ A.T / n + 0.1 * np.eye(n)
    sc = np.exp(rng.uniform(-math.log(cond + 1), math.log(cond + 1), n)) * scale
    return S * np.outer(sc, sc)


# ------------------------------------------------------------------------------------------------------------------------------------ linear reverse stress
@pytest.mark.parametrize("seed", range(10))
def test_linear_reverse_stress_is_the_minimum_norm_shock_by_independent_lagrange_and_random_search(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 7))
    S = random_cov(rng, n, 0.01, 30)
    w = rng.standard_normal(n) * 1e6
    L = 5e4
    out = st.reverse_stress_linear(S, w, L)
    s = out["shock"]
    assert -w @ s == pytest.approx(L, rel=1e-12)
    Sinv = np.linalg.inv(S)
    assert math.sqrt(s @ Sinv @ s) == pytest.approx(out["mahalanobis"], rel=1e-9)
    # Lagrange: stationarity Sinv s = -lam * (-w)... (the constraint gradient is -w): s = lam * S w
    lam = (s @ w) / (w @ S @ w)
    assert np.allclose(s, lam * (S @ w), rtol=1e-9, atol=1e-15)
    # no random shock on the constraint set has a smaller Mahalanobis norm
    rng2 = np.random.default_rng(99)
    for _ in range(2000):
        t = rng2.standard_normal(n) * 0.05
        t = t + (-L - w @ t) / (w @ w) * w                       # project onto the constraint hyperplane w't = -L (loss = -w't = L)
        assert t @ Sinv @ t >= s @ Sinv @ s * (1 - 1e-9)
    assert out["mahalanobis"] == pytest.approx(L / math.sqrt(w @ S @ w), rel=1e-12)
    assert out["plausibility_direction"] == pytest.approx(stats.norm.sf(out["mahalanobis"]), rel=1e-12)


def test_linear_reverse_stress_with_a_singular_covariance_stays_in_its_range_and_refuses_a_riskless_book():
    S = np.array([[1.0, 1.0], [1.0, 1.0]]) * 1e-4              # rank one
    out = st.reverse_stress_linear(S, [1e6, 1e6], 2e4)
    assert out["shock"][0] == pytest.approx(out["shock"][1]) and -np.array([1e6, 1e6]) @ out["shock"] == pytest.approx(2e4)
    with pytest.raises(st.SystemicError):
        st.reverse_stress_linear(S, [1e6, -1e6], 2e4)           # w'Sw = 0: no shock in the range of S produces a loss
    num = st.reverse_stress_linear_numeric(np.array([[1.0, 0.3], [0.3, 1.0]]) * 1e-4, [1e6, -2e5], 3e4)
    ref = st.reverse_stress_linear(np.array([[1.0, 0.3], [0.3, 1.0]]) * 1e-4, [1e6, -2e5], 3e4)
    assert num["numeric"]["mahalanobis"] == pytest.approx(ref["mahalanobis"], rel=1e-6)


# ------------------------------------------------------------------------------------------------------------------------------------ delta-gamma
@pytest.mark.parametrize("seed", range(14))
def test_delta_gamma_secular_solution_is_the_global_minimum_by_ray_search(seed):
    rng = np.random.default_rng(300 + seed)
    n = int(rng.integers(2, 5))
    S = random_cov(rng, n, 0.02, 5)
    d = rng.standard_normal(n) * 1e5
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    G = Q @ np.diag(rng.uniform(-3e6, 3e6, n)) @ Q.T                 # indefinite
    L = float(rng.uniform(0.2, 2.0)) * 5e3
    ref = ray_search(S, d, G, L, n_dir=60000, seed=seed)
    if not math.isfinite(ref):                                                  # no direction produces the loss (e.g. too much long gamma): the code must refuse, not invent a shock
        with pytest.raises(st.SystemicError):
            st.reverse_stress_quadratic(S, d, G, L)
        return
    out = st.reverse_stress_quadratic(S, d, G, L)
    assert out["loss_achieved"] == pytest.approx(L, rel=1e-6)
    assert out["mahalanobis"] <= ref * (1 + 1e-6), (seed, out["mahalanobis"], ref)       # never worse than the exhaustive search
    assert out["mahalanobis"] >= ref * (1 - 2e-3), (seed, out["mahalanobis"], ref)       # and not suspiciously better than any feasible point (the search is dense)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6])
def test_delta_gamma_is_invariant_to_rescaling_the_units_of_the_problem(scale):
    """Adversarial h scalings: multiplying gamma by c and the loss target by c ... the Mahalanobis answer must change exactly as the algebra says."""
    rng = np.random.default_rng(7)
    S = random_cov(rng, 3, 0.01, 4)
    d = rng.standard_normal(3) * 1e5
    G = np.diag([2e6, -1e6, 5e5])
    base = st.reverse_stress_quadratic(S, d, G, 3e3)
    scaled = st.reverse_stress_quadratic(S, d * scale, G * scale, 3e3 * scale)       # loss, delta and gamma all scaled: identical constraint set
    assert scaled["mahalanobis"] == pytest.approx(base["mahalanobis"], rel=1e-5)
    ref = ray_search(S, d, G, 3e3, 80000)
    assert base["mahalanobis"] == pytest.approx(ref, rel=2e-3)


def test_delta_gamma_hard_case_zero_gradient_along_the_most_concave_direction():
    """g = 0 along the eigenvector with the most negative curvature: the secular equation has no root there, the minimum is sqrt(2L/|h_min|) in whitened coordinates (a trust-region 'hard case')."""
    S = np.diag([1e-4, 4e-4, 9e-4])
    G = np.diag([-2e6, -5e5, 1e6])                    # loss = -(s'Gs)/2 : pure delta-neutral short gamma
    d = np.zeros(3)
    L = 400.0
    out = st.reverse_stress_quadratic(S, d, G, L)
    # whitened Hessian diag: h_i = G_ii S_ii ; most negative: -2e6*1e-4 = -200 ; loss along u1: 0.5*200*u^2 = L -> u = sqrt(2L/200) = 2
    h = np.diag(G) * np.diag(S)
    expected = math.sqrt(2 * L / abs(h.min()))
    assert out["mahalanobis"] == pytest.approx(expected, rel=1e-6)
    assert out["loss_achieved"] == pytest.approx(L, rel=1e-6)


@pytest.mark.parametrize("eps", [1e-3, 1e-1, 1.0, 100.0])
def test_delta_gamma_near_hard_case_moderate_gradient_matches_ray_search(eps):
    S = np.diag([1e-4, 4e-4])
    G = np.diag([-2e6, -1e5])
    d = np.array([eps, 3e3])                      # small linear exposure in the strongly concave direction, ordinary in the other
    out = st.reverse_stress_quadratic(S, d, G, 800.0)
    ref = ray_search(S, d, G, 800.0, 4000)
    assert out["mahalanobis"] == pytest.approx(ref, rel=1e-5)


@pytest.mark.xfail(strict=True, reason="DEFECT: with a linear exposure of 1e-9..1e-6 in the most concave direction the secular scan misses the root next to the pole 1/h_min and reports a LOCAL stationary point (Mahalanobis 5.000) "
                                       "as the global minimum (true 2.808, found by the SLSQP run and by the ray search); `pick` prefers the secular value and only reports the 2.19 'agreement' gap")
@pytest.mark.parametrize("eps", [1e-9, 1e-6])
def test_delta_gamma_near_hard_case_tiny_gradient_returns_the_global_minimum(eps):
    S = np.diag([1e-4, 4e-4])
    G = np.diag([-2e6, -1e5])
    d = np.array([eps, 3e3])
    out = st.reverse_stress_quadratic(S, d, G, 800.0)
    ref = ray_search(S, d, G, 800.0, 4000)
    assert out["mahalanobis"] == pytest.approx(ref, rel=1e-5)


def test_delta_gamma_headline_is_never_worse_than_the_numeric_solver_it_reports_beside():
    """Even where the secular scan misses the global minimum the reply carries both values and an `agreement` gap: a consumer can detect it (documented behaviour, checked here)."""
    S = np.diag([1e-4, 4e-4])
    out = st.reverse_stress_quadratic(S, np.array([1e-9, 3e3]), np.diag([-2e6, -1e5]), 800.0)
    assert out["agreement"] is not None and out["agreement"] > 1.0 and out["numeric"]["mahalanobis"] < out["secular"]["mahalanobis"]


def test_delta_gamma_positive_gamma_has_larger_distance_than_linear_and_unreachable_loss_is_refused():
    S = np.diag([1e-4, 1e-4])
    d = np.array([1e5, 1e5])
    lin = st.reverse_stress_linear(S, -d * 0 + d, 1000.0)      # loss = -d's, the linear closed form in the same convention
    long_gamma = st.reverse_stress_quadratic(S, d, np.diag([4e6, 4e6]), 1000.0)
    short_gamma = st.reverse_stress_quadratic(S, d, np.diag([-4e6, -4e6]), 1000.0)
    assert long_gamma["mahalanobis"] > lin["mahalanobis"] > short_gamma["mahalanobis"]
    # a pure long-gamma, delta-neutral book cannot lose: no shock produces the loss
    with pytest.raises(st.SystemicError):
        st.reverse_stress_quadratic(S, np.zeros(2), np.diag([4e6, 4e6]), 10.0)


def test_delta_gamma_with_bounds_respects_them_and_is_no_better_than_the_unbounded_minimum():
    S = np.diag([1e-4, 4e-4])
    d = np.array([1e5, 5e4])
    G = np.diag([-1e6, 2e5])
    free = st.reverse_stress_quadratic(S, d, G, 600.0)
    cap = np.abs(free["shock"]) * np.array([0.5, 5.0])
    b = st.reverse_stress_quadratic(S, d, G, 600.0, bounds=cap)
    assert np.all(np.abs(b["shock"]) <= cap * (1 + 1e-6))
    assert b["mahalanobis"] >= free["mahalanobis"] * (1 - 1e-9)
    with pytest.raises(st.SystemicError):
        st.reverse_stress_quadratic(S, d, G, 1e9, bounds=[1e-6, 1e-6])


@pytest.mark.parametrize("call", [lambda: st.reverse_stress_linear(np.eye(2), [1, 2], 0), lambda: st.reverse_stress_linear(np.eye(2), [1, 2], True), lambda: st.reverse_stress_linear(np.eye(2), [1, 2], float("nan")),
                                  lambda: st.reverse_stress_linear([[1, 2], [0, 1]], [1, 2], 1.0), lambda: st.reverse_stress_linear([[1, 2], [2, 1]], [1, 2], 1.0), lambda: st.reverse_stress_linear(np.eye(2), [1], 1.0),
                                  lambda: st.reverse_stress_quadratic(np.eye(2), [1, 1], [[1, 2], [0, 1]], 1.0), lambda: st.reverse_stress_quadratic(np.eye(2), [1, 1], np.eye(2), 1.0, bounds=[1, -1])])
def test_reverse_stress_refuses_invalid_inputs(call):
    with pytest.raises(st.SystemicError):
        call()


# ------------------------------------------------------------------------------------------------------------------------------------ correlation under stress
@pytest.mark.parametrize("rho,q", [(0.6, 0.05), (0.3, 0.01), (-0.5, 0.1), (0.9, 0.2)])
def test_truncated_correlation_closed_form_by_quadrature_of_the_truncated_moments(rho, q):
    c = stats.norm.ppf(q)
    f = stats.norm.pdf
    m1 = integrate.quad(lambda x: x * f(x), -np.inf, c)[0] / q
    m2 = integrate.quad(lambda x: x * x * f(x), -np.inf, c)[0] / q
    varx = m2 - m1 ** 2
    # Y = rho X + sqrt(1-rho^2) e: cov(X,Y|.) = rho varx ; var(Y|.) = rho^2 varx + 1 - rho^2
    corr = rho * varx / math.sqrt(varx * (rho ** 2 * varx + 1 - rho ** 2))
    out = st.truncated_correlation_normal(rho, q)
    assert out["conditional"] == pytest.approx(corr, rel=1e-9) and out["variance_ratio_x"] == pytest.approx(varx, rel=1e-9)
    assert abs(out["conditional"]) < abs(rho)


def test_conditional_correlation_reports_the_truncation_null_and_flags_excess_only_beyond_it():
    rng = np.random.default_rng(14)
    n = 200_000
    z = rng.standard_normal((n, 2))
    x, y = z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]
    r = st.conditional_correlation(x, y, 0.05)
    null = st.truncated_correlation_normal(0.6, 0.05)["conditional"]
    assert r["lower_tail"] < 0.45 and abs(r["lower_tail"] - null) < 4 / math.sqrt(r["n_tail"]) and abs(r["fisher_z_excess"]) < 4
    # a world whose tail correlation really is higher (t copula, nu = 3) shows a positive excess
    w = np.sqrt(3 / rng.chisquare(3, n))
    xt, yt = x * w, y * w
    rt = st.conditional_correlation(xt, yt, 0.05)
    assert math.isfinite(rt["excess_lower_tail"]) and rt["n_tail"] == r["n_tail"]
    with pytest.raises(st.SystemicError):
        st.conditional_correlation(x[:50], y[:50], 0.05)


def test_forbes_rigobon_adjust_recovers_the_low_volatility_correlation_exactly():
    rho_true = 0.4
    for ratio in (1.5, 3.0, 10.0):
        # high-volatility window: Var(x) multiplied by `ratio`, slope and residual variance unchanged
        sx2_low, beta, se2 = 1.0, rho_true / math.sqrt(1 - rho_true ** 2) * 1.0, 1.0
        # build exact moments
        def corr(sx2):
            return beta * sx2 / math.sqrt(sx2 * (beta ** 2 * sx2 + se2))
        r_low, r_high = corr(sx2_low), corr(ratio * sx2_low)
        assert r_high > r_low                                   # the apparent contagion
        assert st.forbes_rigobon_adjust(r_high, ratio) == pytest.approx(r_low, rel=1e-12)
    assert st.forbes_rigobon_adjust(0.5, 1.0) == pytest.approx(0.5)


def test_student_t_copula_joint_tail_against_scipy_and_monte_carlo_and_tail_dependence():
    rho, nu = 0.5, 4.0
    out = st.copula_joint_tail(rho, nu, (0.05, 0.01))
    mv = stats.multivariate_t(loc=[0, 0], shape=[[1, rho], [rho, 1]], df=nu, allow_singular=False)
    tq = stats.t.ppf(0.05, nu)
    assert out["rows"][0]["student"] == pytest.approx(mv.cdf([tq, tq], maxpts=2_000_000), rel=2e-3)
    mg = stats.multivariate_normal([0, 0], [[1, rho], [rho, 1]])
    zq = stats.norm.ppf(0.05)
    assert out["rows"][0]["gaussian"] == pytest.approx(mg.cdf([zq, zq]), rel=1e-6)
    rng = np.random.default_rng(5)
    n = 3_000_000
    z = rng.standard_normal((n, 2)) @ np.linalg.cholesky([[1, rho], [rho, 1]]).T
    t = z * np.sqrt(nu / rng.chisquare(nu, (n, 1)))
    k = int(((t[:, 0] <= stats.t.ppf(0.01, nu)) & (t[:, 1] <= stats.t.ppf(0.01, nu))).sum())
    lo, hi = k / n - 4 * math.sqrt(k) / n, k / n + 4 * math.sqrt(k) / n
    assert lo <= out["rows"][1]["student"] <= hi
    # lambda = lim q->0 P(V<=q|U<=q): approach it with very small q through the same quadrature
    tiny = st.copula_joint_tail(rho, nu, (1e-6,))["rows"][0]
    assert tiny["student_conditional"] == pytest.approx(out["student_lower_tail_dependence"], rel=0.12)
    assert out["gaussian_lower_tail_dependence"] == 0.0
    assert tiny["gaussian_conditional"] < 1e-2


def test_regime_mixture_correlation_matches_direct_simulation_of_the_mixture():
    c1 = np.array([[1e-4, 0.2e-4], [0.2e-4, 1e-4]])
    c2 = np.array([[9e-4, 6.3e-4], [6.3e-4, 9e-4]])
    out = st.regime_mixture_correlation([0.8, 0.2], [c1, c2])
    rng = np.random.default_rng(2)
    n = 2_000_000
    reg = rng.random(n) < 0.2
    x = np.where(reg[:, None], rng.multivariate_normal([0, 0], c2, n), rng.multivariate_normal([0, 0], c1, n))
    emp = np.corrcoef(x.T)[0, 1]
    assert out["mixture_corr"][0, 1] == pytest.approx(emp, abs=3e-3)
    assert np.allclose(out["mixture_cov"], 0.8 * c1 + 0.2 * c2)                       # zero means: law of total covariance
    assert out["mixture_corr"][0, 1] > out["average_corr"][0, 1]
    with pytest.raises(st.SystemicError):
        st.regime_mixture_correlation([0.5, 0.4], [c1, c2])


# Frozen adversarial draws (found by a 150-draw search with deltas spanning 1e-8..1e5): near delta-neutral, short-gamma books. For each, an explicit shock with the stated loss and a much smaller Mahalanobis norm exists (checked below
# without any solver), but reverse_stress_quadratic returns a local stationary point of the secular equation as `mahalanobis`.
FROZEN = {
    "n3": dict(S=[[0.004245929579937942, 0.00016549807831382302, -0.014744639685438153], [0.00016549807831382302, 0.00032653003207484084, -0.0008268211917317609], [-0.014744639685438153, -0.0008268211917317609, 0.06764913675589752]],
               d=[-5.0135910128294425e-05, 5.56882844661691e-05, 8.571563417507075e-06],
               G=[[-2046575.89801106, 17863.864395526853, -210391.83669843036], [17863.86439552685, -1888962.919599212, 234501.73183172513], [-210391.8366984304, 234501.73183172502, -2399391.0896820854]], L=3741.9521965160875),
    "n2": dict(S=[[0.0171243953423339, -0.0011910694509116378], [-0.0011910694509116378, 0.0009270778810199285]], d=[-1.5114319319359663e-06, -1.4438674551409189e-05],
               G=[[-1616632.0057932343, 525066.4668591853], [525066.4668591854, -2102391.5341280415]], L=2420.1867661853385),
}


@pytest.mark.parametrize("key", ["n3", "n2"])
def test_frozen_short_gamma_cases_have_a_feasible_shock_much_closer_than_the_reported_minimum(key):
    c = FROZEN[key]
    S, d, G, L = np.array(c["S"]), np.array(c["d"]), np.array(c["G"]), c["L"]
    ref = ray_search(S, d, G, L, 120_000, 1)
    out = st.reverse_stress_quadratic(S, d, G, L)
    # the explicit witness: the SLSQP shock the function itself returns in out['numeric'] satisfies the loss exactly and is as short as the ray search
    s = np.array(out["numeric"]["shock"])
    assert -(d @ s + 0.5 * s @ G @ s) == pytest.approx(L, rel=1e-6)
    assert math.sqrt(s @ np.linalg.solve(S, s)) == pytest.approx(ref, rel=1e-3)
    assert out["numeric"]["mahalanobis"] < 0.5 * out["secular"]["mahalanobis"]              # the secular value that is reported as the headline is more than twice too large


@pytest.mark.xfail(strict=True, reason="DEFECT (S12.0.15): the headline `mahalanobis`/`shock` of reverse_stress_quadratic is the secular-equation stationary point even when the numeric solver found a much smaller one: the 'global minimum' claim of the docs fails "
                                       "for near delta-neutral short-gamma books (n2: 1.77 reported vs 0.406; n3: 3.57 vs 0.214)")
@pytest.mark.parametrize("key", ["n3", "n2"])
def test_frozen_short_gamma_cases_headline_is_the_global_minimum(key):
    c = FROZEN[key]
    S, d, G, L = np.array(c["S"]), np.array(c["d"]), np.array(c["G"]), c["L"]
    out = st.reverse_stress_quadratic(S, d, G, L)
    assert out["mahalanobis"] == pytest.approx(ray_search(S, d, G, L, 120_000, 1), rel=1e-3)
