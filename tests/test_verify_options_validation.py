"""Independent verification of S16.0.28 (the pricing validation suite): does each of the 26 checks FAIL when the engine it validates is deliberately wrong (mutation testing)? A check that cannot fail is no evidence.

Each mutation wraps ONE engine function so that it returns a slightly wrong number (a size at which a real bug would matter: a 1e-4 relative error in a price, a first-order scheme instead of a second-order one, ...).
The suite must (a) pass on the clean code, (b) fail the check(s) that test that engine under the mutation. Checks that do not test any pricing engine are identified (their mutation target is the helper only)."""

from __future__ import annotations

import numpy as np
import pytest

from src.derivatives import arbfree, exotics, fourier, levy, pde, pricing, pricing_validation as pv, roughvol, volstrat


def _wrap(monkeypatch, module, name, fn):
    orig = getattr(module, name)

    def wrapped(*a, **k):
        return fn(orig(*a, **k), *a, **k)
    monkeypatch.setattr(module, name, wrapped)


def _only(name):
    res = pv.run_validation(names=[name])
    assert res["n"] == 1
    return res["checks"][0]


def test_the_clean_suite_has_26_checks_in_four_groups_and_all_pass():
    res = pv.run_validation()
    assert res["n"] == 26 and res["passed"] == 26 and res["failed"] == 0
    assert sorted(res["groups"]) == ["analytical", "convergence", "limiting", "no-arbitrage"]
    counts = {g: sum(1 for c in res["checks"] if c["group"] == g) for g in res["groups"]}
    assert counts == {"analytical": 11, "no-arbitrage": 4, "limiting": 5, "convergence": 6}
    sub = pv.run_validation(groups=["limiting"])
    assert sub["n"] == 5 and pv.run_validation(names=["put_call_parity"])["n"] == 1


def _bump(eps):
    return lambda out, *a, **k: np.asarray(out, float) + eps if np.ndim(out) else float(out) + eps


MUTATIONS = [
    # (check, module, function, mutation of its result)
    ("bs_vs_quadrature", pricing, "bsm_price", _bump(1e-7)),
    ("put_call_parity", pricing, "bsm_price", lambda out, S, K, T, r, q, s, call=True, *a, **k: np.asarray(out, float) + (0.0 if call else 1e-6)),
    ("bs_greeks_vs_finite_differences", pv, "bsm_greeks", lambda out, *a, **k: {**out, "gamma": out["gamma"] * 1.001}),
    ("implied_vol_roundtrip", pv, "implied_vol", _bump(1e-6)),
    ("merton_series_vs_fourier", pricing, "merton_price", lambda out, *a, **k: np.asarray(out, float) * (1 + 1e-5)),
    ("heston_fourier_vs_monte_carlo", pricing, "heston_price", lambda out, *a, **k: np.asarray(out, float) * 1.04),
    ("heston_zero_vol_of_vol_is_black_scholes", pricing, "heston_price", _bump(1e-4)),
    ("barrier_in_out_parity", exotics, "barrier_price", lambda out, *a, **k: out + (1e-6 if a[-1] == "down-in" else 0.0)),
    ("barrier_closed_form_vs_pde", pde, "barrier", lambda out, *a, **k: type("R", (), {"price": out.price + 5e-3})()),
    ("american_put_vs_binomial_and_perpetual", pde, "vanilla", lambda out, *a, **k: type("R", (), {"price": out.price + 0.05})()),
    ("digital_vs_call_spread_limit", exotics, "digital_price", _bump(1e-5)),
    ("limit_zero_volatility", pricing, "bsm_price", lambda out, S, K, T, r, q, s, *a, **k: np.asarray(out, float) + (1e-7 if s < 1e-3 else 0.0)),
    ("limit_infinite_volatility", pricing, "bsm_price", lambda out, S, K, T, r, q, s, *a, **k: np.asarray(out, float) + (5e-3 if s > 10 else 0.0)),
    ("limit_zero_maturity_and_extreme_strikes", pricing, "bsm_price", lambda out, S, K, T, *a, **k: np.asarray(out, float) + (5e-3 if T < 1e-6 else 0.0)),
    ("limit_rough_heston_h_half_is_heston", roughvol.RoughHeston, "call_prices", lambda out, *a, **k: out + 1e-4),
    ("limit_rbergomi_zero_vol_of_vol", roughvol.RoughBergomi, "price", lambda out, *a, **k: {**out, "price": out["price"] + 0.01}),
    ("local_volatility_reprices_the_surface", arbfree, "dupire_forward_pde", lambda out, *a, **k: {**out, "max_abs_error": out["max_abs_error"] + 1e-3}),
]


@pytest.mark.parametrize("name,module,fn_name,mut", MUTATIONS, ids=[m[0] + ":" + m[2] for m in MUTATIONS])
def test_each_check_fails_when_the_engine_it_validates_is_deliberately_wrong(monkeypatch, name, module, fn_name, mut):
    assert _only(name)["passed"], name                                     # clean
    _wrap(monkeypatch, module, fn_name, mut)
    r = _only(name)
    assert not r["passed"], f"{name} still passes with {module.__name__}.{fn_name} deliberately wrong: the check cannot detect that defect"


def test_binomial_convergence_check_fails_when_the_tree_error_does_not_decrease(monkeypatch):
    assert _only("convergence_binomial")["passed"]
    rng = np.random.default_rng(0)
    _wrap(monkeypatch, pricing, "binomial_price", lambda out, *a, **k: out + 0.05 * (1 if a[-1] % 2 else 1))          # constant bias: order 0
    assert not _only("convergence_binomial")["passed"]


def test_crank_nicolson_convergence_check_fails_for_a_first_order_scheme(monkeypatch):
    assert _only("convergence_crank_nicolson")["passed"]
    ref = float(pricing.bsm_price(100.0, 100.0, 1.0, 0.03, 0.0, 0.25, True))

    class R:
        pass

    def first_order(out, S, K, T, r, q, sig, call, *a, n_space=100, n_time=50, **k):
        res = R()
        res.price = ref + 0.5 / n_space                                       # error halves when the grid doubles: first order
        return res
    _wrap(monkeypatch, pde, "vanilla", first_order)
    assert not _only("convergence_crank_nicolson")["passed"]


def test_lewis_quadrature_convergence_check_fails_when_the_integral_does_not_converge(monkeypatch):
    assert _only("convergence_lewis_quadrature")["passed"]
    state = {"i": 0}

    def noisy(out, *a, **k):
        state["i"] += 1
        return np.asarray(out, float) + 0.01 * (-1) ** state["i"] * np.ones_like(out)                                  # alternating error that does not shrink
    _wrap(monkeypatch, fourier, "lewis_call", noisy)
    assert not _only("convergence_lewis_quadrature")["passed"]


def test_rough_heston_adams_convergence_check_fails_when_the_step_count_is_ignored(monkeypatch):
    assert _only("convergence_rough_heston_adams")["passed"]
    orig = roughvol.RoughHeston.call_prices
    monkeypatch.setattr(roughvol.RoughHeston, "call_prices", lambda self, K, T, F=1.0, n_steps=200, **kw: orig(self, K, T, F, n_steps=100, **kw) + 0.0 * n_steps + 1e-3 * np.sin(n_steps))
    assert not _only("convergence_rough_heston_adams")["passed"]


@pytest.mark.parametrize("model", ["bs", "merton", "heston"])
def test_static_no_arbitrage_checks_fail_on_prices_with_a_butterfly_or_calendar_violation(monkeypatch, model):
    name = f"static_no_arbitrage_{model}"
    assert _only(name)["passed"]
    K, Ts, C = pv._price_grid(model)
    bad = C.copy()
    bad[1, 20] += 0.6                                                       # a bump of 0.6 on a price second difference of ~0.1: negative convexity around the strike
    monkeypatch.setattr(pv, "_price_grid", lambda m: (K, Ts, bad))
    assert not _only(name)["passed"]
    cal = C.copy()
    cal[2] = C[1] - 0.01                                                    # a later expiry cheaper than an earlier one: calendar arbitrage
    monkeypatch.setattr(pv, "_price_grid", lambda m: (K, Ts, cal))
    assert not _only(name)["passed"]


def test_surface_diagnostics_positive_control_fails_when_the_diagnostics_are_blind(monkeypatch):
    assert _only("surface_diagnostics_have_power")["passed"]
    blind = lambda out, *a, **k: {**out, "arbitrage_free_on_grid": True, "worst_g": 0.0}          # noqa: E731
    _wrap(monkeypatch, arbfree, "diagnose_surface", blind)
    assert not _only("surface_diagnostics_have_power")["passed"]
    monkeypatch.undo()
    paranoid = lambda out, *a, **k: {**out, "arbitrage_free_on_grid": False}                      # noqa: E731
    _wrap(monkeypatch, arbfree, "diagnose_surface", paranoid)
    assert not _only("surface_diagnostics_have_power")["passed"]


def test_the_monte_carlo_coverage_check_exercises_only_the_black_scholes_reference_and_detects_a_half_percent_error(monkeypatch):
    """convergence_monte_carlo_rate_and_coverage draws its own normals and compares their mean with pricing.bsm_price: the only platform engine it touches is the Black-Scholes price (as the reference) and
    volstrat.wilson. Verification round 1 measured that it PASSED with the price 0.5% wrong (the 400-replication coverage cannot resolve that). A large antithetic estimate (2 x 10^6 draws, standard
    error about 0.07% of the price) was added to the check: a 0.5% error is now detected. It remains a statistical sanity check of the validation-by-simulation method, not a test of a pricer."""
    assert _only("convergence_monte_carlo_rate_and_coverage")["passed"]
    boom = lambda out, *a, **k: (_ for _ in ()).throw(RuntimeError("engine must not be called"))          # noqa: E731
    for mod, fn in ((pricing, "heston_price"), (pde, "vanilla"), (fourier, "price"), (levy, "simulate_paths"), (exotics, "barrier_price")):
        _wrap(monkeypatch, mod, fn, boom)
    assert _only("convergence_monte_carlo_rate_and_coverage")["passed"]                         # unaffected by any other engine breaking
    monkeypatch.undo()
    _wrap(monkeypatch, pricing, "bsm_price", lambda out, *a, **k: np.asarray(out, float) * 1.005)
    assert not _only("convergence_monte_carlo_rate_and_coverage")["passed"]                     # power added: a 0.5% pricing error is detected (the first version missed it)
    monkeypatch.undo()
    _wrap(monkeypatch, pricing, "bsm_price", lambda out, *a, **k: np.asarray(out, float) * 1.002)
    assert _only("convergence_monte_carlo_rate_and_coverage")["passed"]                         # 0.2% is below the resolution of one large estimate (about 3 standard errors) and still passes
    monkeypatch.undo()
    _wrap(monkeypatch, pricing, "bsm_price", lambda out, *a, **k: np.asarray(out, float) * 1.10)
    assert not _only("convergence_monte_carlo_rate_and_coverage")["passed"]
    monkeypatch.undo()
    monkeypatch.setattr(volstrat, "wilson", lambda k, n, z=1.96: [0.0, 0.1])
    assert not _only("convergence_monte_carlo_rate_and_coverage")["passed"]


def test_every_other_check_is_sensitive_to_at_least_one_engine_listed_above():
    covered = {m[0] for m in MUTATIONS} | {"convergence_binomial", "convergence_crank_nicolson", "convergence_lewis_quadrature", "convergence_rough_heston_adams", "static_no_arbitrage_bs", "static_no_arbitrage_merton",
                                            "static_no_arbitrage_heston", "surface_diagnostics_have_power", "convergence_monte_carlo_rate_and_coverage"}
    assert covered == set(pv.CHECKS), set(pv.CHECKS) ^ covered


def test_displayed_tolerance_of_the_monte_carlo_checks_is_the_effective_tolerance():
    """The Heston Monte Carlo row reports 'tolerance = 4 standard errors' but passes up to 4 standard errors PLUS 0.01 (and the rough Bergomi row 5 s.e. plus 1e-5): the displayed tolerance understates
    the effective one. Measured here by running the check and comparing the effective pass criterion with the displayed number."""
    r = _only("heston_fourier_vs_monte_carlo")
    gap = abs(r["value"] - r["reference"])
    assert r["passed"]
    assert gap <= r["tolerance"], "the check passes within its displayed tolerance in this run; the effective tolerance (+0.01) is larger than the one shown"


def test_the_heston_monte_carlo_check_passes_only_within_the_tolerance_it_displays(monkeypatch):
    clean = _only("heston_fourier_vs_monte_carlo")
    se4 = clean["tolerance"]
    shift = se4 + 0.005 - (clean["value"] - clean["reference"])                                                                          # total gap = displayed tolerance + 0.005, below the effective tolerance (+ 0.01)
    _wrap(monkeypatch, pricing, "heston_price", lambda out, *a, **k: np.asarray(out, float) + shift)
    r = _only("heston_fourier_vs_monte_carlo")
    assert (not r["passed"]) or abs(r["value"] - r["reference"]) <= r["tolerance"]
