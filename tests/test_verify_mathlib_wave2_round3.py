"""Re-verification of the wave-two fixes (commit 84e418a): the Riemannian-Newton Frechet mean against an independent Karcher computation and a brute-force minimiser over the whole API range, the standardised Cox separation
warning, the numpy evaluation of the neural-SDE networks (results identical to the torch evaluation recorded before the change), the convex minorant of the Pickands estimate, and the measured coverage of the causal-forest
intervals with the fixer's `widen` option (independent seeds, Wilson intervals)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.linalg import eigvalsh
from scipy.optimize import minimize
from statsmodels.stats.proportion import proportion_confint

from src.mathlib import evtmv as ev
from src.mathlib import neuralsde as ns
from src.mathlib import optdiff as od
from src.mathlib import survival as sv
from src.mathlib.causalforest import CausalForest
from src.portfolio import cov_spd
from src.webapp.api import ApiError
from src.webapp.mathlib_api import MathlibApi

POST = MathlibApi(None).post_routes()


# ---------------------------------------------------------------------------------------------------------------------------------------------- SPD Frechet mean
def _pw(M, p):
    w, V = np.linalg.eigh(M)
    return (V * w ** p) @ V.T


def _lg(M):
    w, V = np.linalg.eigh((M + M.T) / 2)
    return (V * np.log(w)) @ V.T


def _objective(X, mats, w):
    return sum(wi * np.sum(np.log(eigvalsh(M, X)) ** 2) for wi, M in zip(w, mats))               # generalised eigenvalues of (A, X): d^2 = sum log^2, independent of cov_spd


def _karcher(X, mats, w):
    Xm = _pw(X, -0.5)
    return float(np.linalg.norm(sum(wi * _lg(Xm @ M @ Xm) for wi, M in zip(w, mats))))


def _spd_set(dim, k, spread, seed):
    r = np.random.default_rng(seed)
    base = r.standard_normal((dim, dim)); base = base @ base.T / dim + 0.5 * np.eye(dim)
    out = []
    for _ in range(k):
        S = r.standard_normal((dim, dim)) * spread
        out.append(cov_spd.powm_spd(base, 0.5) @ cov_spd.expm_sym((S + S.T) / 2) @ cov_spd.powm_spd(base, 0.5))
    return out


def _brute_force(mats, w):
    d = mats[0].shape[0]
    iu = np.triu_indices(d)

    def unpack(v):
        S = np.zeros((d, d)); S[iu] = v
        return S + S.T - np.diag(np.diag(S))

    def obj(v):
        wv, V = np.linalg.eigh(unpack(v))
        return _objective((V * np.exp(wv)) @ V.T, mats, w)
    r = minimize(obj, sum(wi * _lg(M) for wi, M in zip(w, mats))[iu], method="BFGS", options={"gtol": 1e-10, "maxiter": 2000})
    wv, V = np.linalg.eigh(unpack(r.x))
    return (V * np.exp(wv)) @ V.T, r.fun


@pytest.mark.parametrize("dim,k,spread", list(itertools.product((2, 4, 8), (2, 5, 12), (0.05, 0.5, 1.0, 1.5))))
def test_frechet_mean_newton_converges_over_the_whole_api_range_and_satisfies_the_karcher_condition(dim, k, spread):
    for seed in (0, 1):
        mats = _spd_set(dim, k, spread, seed)
        w = np.full(k, 1.0 / k)
        res = od.spd_frechet_mean_rgd(mats)
        X = res["mean"]
        assert res["converged"] and res["iterations"] < 100 and res["solver"] == "newton"
        assert _karcher(X, mats, w) < 1e-8 and abs(res["karcher_residual"] - _karcher(X, mats, w)) < 1e-9                  # the reported residual is the true one
        assert res["objective"] == pytest.approx(_objective(X, mats, w), rel=1e-8, abs=1e-10)
        assert np.allclose(X, X.T) and np.linalg.eigvalsh(X).min() > 0


@pytest.mark.parametrize("dim,k,spread", [(2, 2, 0.5), (2, 12, 1.5), (3, 5, 1.0), (3, 12, 1.5), (4, 5, 1.5)])
def test_frechet_mean_equals_an_independent_brute_force_minimiser_and_never_has_a_larger_objective(dim, k, spread):
    mats = _spd_set(dim, k, spread, 3)
    w = np.full(k, 1.0 / k)
    X = od.spd_frechet_mean_rgd(mats)["mean"]
    Xb, fb = _brute_force(mats, w)
    assert _objective(X, mats, w) <= fb + 1e-8 * max(1.0, fb) and np.abs(X - Xb).max() < 1e-4 * max(1.0, np.abs(X).max())


def test_frechet_mean_solvers_weights_degenerate_inputs_and_backward_compatibility_of_the_platform_reference():
    mats = _spd_set(4, 5, 0.5, 0)
    n, g = od.spd_frechet_mean_rgd(mats), od.spd_frechet_mean_rgd(mats, solver="gradient")
    assert g["converged"] and np.abs(n["mean"] - g["mean"]).max() < 1e-9 and n["iterations"] < g["iterations"]       # Newton is much faster than the damped fixed point
    wv = od.spd_frechet_mean_rgd(mats, weights=[3, 1, 0, 0, 0])
    assert wv["converged"] and _karcher(wv["mean"], mats, np.array([0.75, 0.25, 0, 0, 0])) < 1e-9
    assert np.abs(od.spd_frechet_mean_rgd([mats[0]])["mean"] - mats[0]).max() < 1e-12
    for bad in ({"solver": "newtonish"}, {"weights": [-1, 1, 1, 1, 1]}, {"weights": [0, 0, 0, 0, 0]}, {"weights": [1, 1]}, {"weights": [1, 1, 1, 1, float("nan")]}):
        with pytest.raises(ValueError):
            od.spd_frechet_mean_rgd(mats, **bad)
    with pytest.raises(ValueError):
        od.spd_frechet_mean_rgd([])
    ref = cov_spd.frechet_mean(mats)                                                                             # the platform's own reference keeps its interface and still agrees on a well-posed set
    assert {"mean", "iterations", "gradient_norm", "converged", "metric"} <= set(ref) and ref["converged"] and np.abs(ref["mean"] - n["mean"]).max() < 1e-8


@pytest.mark.parametrize("params", [{}, {"dim": 8, "k": 12, "spread": 1.5}, {"dim": 8, "k": 6, "spread": 1.0, "seed": 2}, {"dim": 2, "k": 2, "spread": 0.05}, {"dim": 8, "k": 12, "spread": 1.5, "seed": 5}, {"dim": 5, "k": 9, "spread": 1.2, "seed": 7}])
def test_spd_demo_checks_all_pass_across_the_parameter_range(params):
    out = POST["/api/mathlib/optimisation"]({"method": "spd", "params": params})
    assert out["checks"] and all(c["ok"] for c in out["checks"]), [c["name"] for c in out["checks"] if not c["ok"]]


# ---------------------------------------------------------------------------------------------------------------------------------------------- Cox separation on the standardised scale
@pytest.mark.parametrize("beta,scale", [(50.0, 0.01), (0.5, 1.0), (5000.0, 1e-4), (0.001, 1000.0)])
def test_cox_warning_is_silent_for_well_identified_coefficients_at_any_covariate_scale(beta, scale):
    r = np.random.default_rng(5)
    n = 3000
    xs = scale * r.standard_normal(n)
    T = -np.log(r.uniform(size=n)) / np.exp(beta * xs)
    C = r.uniform(0, 3 if beta == 50.0 else 5, n)
    f = sv.cox_ph(np.minimum(T, C), (T <= C).astype(int), xs[:, None])
    assert abs(f["beta"][0] - beta) < 4 * f["se"][0] and f["warnings"] == []


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_cox_warning_still_fires_for_a_separating_covariate_at_any_scale_with_or_without_another_covariate(scale):
    r = np.random.default_rng(0)
    t = np.sort(r.exponential(1, 60)); z = np.sort(r.standard_normal(60)); e = (r.random(60) < 0.7).astype(float)
    assert sv.cox_ph(t, e, scale * z)["warnings"]
    assert sv.cox_ph(t, e, np.column_stack([scale * z, r.standard_normal(60)]))["warnings"]
    out = POST["/api/mathlib/survival"]({"method": "hazard", "params": {"x": t.tolist(), "y": e.tolist(), "z": (scale * z).tolist()}})
    assert any("not identified" in w for w in out["warnings"])


# ---------------------------------------------------------------------------------------------------------------------------------------------- multivariate EVT: convex Pickands function
def test_pickands_estimates_are_convex_within_bounds_and_the_minorant_is_the_greatest_convex_minorant():
    for theta in (1.0, 1.5, 2.5, 4.0):
        U = ev.gumbel_copula_sample(theta, 4000, seed=1)
        for m in ("cfg", "pickands"):
            pk = ev.pickands_function(U[:, 0], U[:, 1], method=m)
            A, t = pk["A"], pk["t"]
            assert np.all(A[:-2] - 2 * A[1:-1] + A[2:] >= -1e-12) and A[0] == A[-1] == 1.0                          # convex
            assert np.all(A >= np.maximum(t, 1 - t) - 1e-12) and np.all(A <= 1 + 1e-12)
            assert np.abs(A - ((1 - t) ** theta + t ** theta) ** (1 / theta)).max() < 0.02
    rng = np.random.default_rng(3)
    for _ in range(20):
        t = np.linspace(0, 1, 40)
        a = 1 - t * (1 - t) + 0.05 * rng.standard_normal(40)
        c = ev._convex_minorant(t, a)
        assert np.all(c <= a + 1e-12) and np.all(c[:-2] - 2 * c[1:-1] + c[2:] >= -1e-12) and np.abs(ev._convex_minorant(t, c) - c).max() < 1e-12
        # greatest: any convex piecewise-linear function through two of the points that stays below all points is below c  (checked via the supporting lines of the lower hull)
        for i, j in itertools.combinations(range(40), 2):
            line = a[i] + (a[j] - a[i]) / (t[j] - t[i]) * (t - t[i])
            if np.all(line <= a + 1e-12):
                assert np.all(line <= c + 1e-9)


def test_multivariate_evt_stays_bivariate_and_in_progress_in_the_documentation():
    from tests.test_verify_mathlib_wave2_api import _rows
    row = _rows()["S17.8.01"]
    assert row["status"] in ("In progress", "Not started") and "ivariate only" in row["limitations"]
    with pytest.raises(ValueError):
        ev.gumbel_copula_sample(2.0, 100, dim=7)


# ---------------------------------------------------------------------------------------------------------------------------------------------- neural SDE: numpy evaluation changes nothing
@pytest.mark.skipif(not ns.HAS_TORCH, reason="PyTorch not installed")
def test_neural_sde_results_are_numerically_identical_to_the_torch_evaluation_recorded_before_the_change():
    th, mu, sg = 1.5, 0.5, 0.4
    drift = lambda x: -th * (x - mu)  # noqa: E731
    diff = lambda x: sg + 0 * x  # noqa: E731
    expected = {(10.0, 500, 4): (0.15852099729089178, 0.01407668581452223), (10.0, 2500, 4): (0.13351248930267523, 0.003668367889358639)}      # drift / diffusion rmse recorded in round 1 with torch evaluation (epochs 400, seeds 1 and 0)
    for (T, steps, paths), (d0, s0) in expected.items():
        P = ns.simulate_sde(drift, diff, 0.5, T, steps, paths, seed=1)
        f = ns.fit_neural_sde(P, T / steps, epochs=400, seed=0)
        lo, hi = f["x_range"]
        g = np.linspace(lo, hi, 25)
        assert np.sqrt(np.mean((f["drift"](g) - drift(g)) ** 2)) == pytest.approx(d0, rel=1e-6) and np.sqrt(np.mean((f["diffusion"](g) - sg) ** 2)) == pytest.approx(s0, rel=1e-6)
    P = ns.simulate_sde(drift, diff, 0.5, 10.0, 500, 20, seed=1)                                                  # the recovery claims of round 1: diffusion within 0.02, drift rmse < 0.15
    f = ns.fit_neural_sde(P, 10.0 / 500, epochs=300, seed=0)
    g = np.linspace(*f["x_range"], 25)
    assert np.sqrt(np.mean((f["diffusion"](g) - sg) ** 2)) < 0.02 and np.sqrt(np.mean((f["drift"](g) - drift(g)) ** 2)) < 0.15
    out = f["drift"](g), f["diffusion"](g)
    assert out[0].shape == g.shape and np.all(np.isfinite(out[0])) and np.all(out[1] > 0)                           # shapes, finiteness and positivity of the diffusion


# ---------------------------------------------------------------------------------------------------------------------------------------------- causal forest: documented coverage against independent seeds
def _data(n, seed, tau):
    r = np.random.default_rng(seed)
    X = r.uniform(-1, 1, (n, 4)); w = r.binomial(1, 0.5, n)
    return X, 2 * X[:, 1] + w * tau(X) + r.standard_normal(n), w


def test_widen_option_is_validated_and_scales_the_interval_exactly():
    X, y, w = _data(600, 0, lambda X: 1 + X[:, 0])
    pt = np.zeros((3, 4))
    a = CausalForest(40, seed=1).fit(X, y, w).predict(pt)
    b = CausalForest(40, seed=1, widen=1.5).fit(X, y, w).predict(pt)
    assert np.allclose(a["tau"], b["tau"]) and np.allclose(a["se"], b["se"]) and b["widen"] == 1.5
    assert np.allclose(b["upper"] - b["lower"], 1.5 * (a["upper"] - a["lower"]))
    for bad in (0.5, 6.0, float("nan")):
        with pytest.raises(ValueError):
            CausalForest(40, widen=bad)
    assert CausalForest(40).widen == 1.0                                                                          # the library default is unchanged (plain interval)


def test_documented_coverage_numbers_match_independent_simulation_for_the_plain_and_the_widened_interval():
    """Independent seeds (data 9000 + r, forest 100 + r; the fixer's script uses 500 + r). Nominal 95 %: the claims are that the plain interval under-covers (about 84 %), the factor 1.5 gets close to 95 % for the smooth and
    constant effects and 90 % away from the jump, and that nothing is valid at the jump."""
    g = np.zeros((7, 4)); g[:, 0] = np.linspace(-0.6, 0.6, 7)
    designs = {"smooth": lambda X: 1 + X[:, 0], "constant": lambda X: np.full(len(X), 1.5), "step": lambda X: 1 + 2.0 * (X[:, 0] > 0)}
    cover = {}
    for name, tau in designs.items():
        T, S = [], []
        for rep in range(24):
            X, y, w = _data(1500, 9000 + rep, tau)
            pr = CausalForest(160, seed=100 + rep, min_leaf=8).fit(X, y, w).predict(g)
            T.append(pr["tau"]); S.append(pr["se"])
        T, S, truth = np.array(T), np.array(S), tau(g)
        masks = {"all": np.ones(7, bool)} if name != "step" else {"away": np.abs(g[:, 0]) > 0.3, "jump": np.abs(g[:, 0]) <= 0.3}
        for lab, m in masks.items():
            for f in (1.0, 1.5):
                hit = np.abs(T[:, m] - truth[m]) <= 1.96 * f * S[:, m]
                cover[(name, lab, f)] = (hit.mean(), proportion_confint(int(hit.sum()), hit.size, method="wilson"))
    for name in ("smooth", "constant"):
        plain, wide = cover[(name, "all", 1.0)], cover[(name, "all", 1.5)]
        assert plain[1][1] < 0.95 and 0.75 < plain[0] < 0.95                                                       # plain: significantly below nominal
        assert wide[0] >= 0.82 and wide[0] > plain[0] + 0.05                                                       # widened: clearly better and within about 10 points of nominal (measured 0.90 smooth, 0.95 constant at 40 replications)
    assert cover[("step", "away", 1.5)][0] >= 0.85 and cover[("step", "away", 1.0)][0] < 0.85
    assert cover[("step", "jump", 1.5)][0] < 0.80                                                                  # no valid coverage at the discontinuity, as the documentation states
    print("COVERAGE", {k: round(v[0], 3) for k, v in cover.items()})


def test_forest_demo_defaults_to_the_widened_interval_and_labels_it_as_such():
    out = POST["/api/mathlib/causal"]({"method": "forest", "params": {"n": 600, "trees": 40}})
    cols = out["tables"][0]["columns"]
    assert "widened" in cols[2] and "nominal 95%" in cols[2]
    text = " ".join(__import__("src.mathlib.catalog", fromlist=["METHODS"]).METHODS["causal.forest"]["assumptions"])
    assert "NOT approximately valid" in text and "83.6" in text and "jump" in text
    with pytest.raises(ApiError):
        POST["/api/mathlib/causal"]({"method": "forest", "params": {"widen": 0.5}})
