"""The multi-agent liquidation simulation (conservation, mean-field closed form, aggregate solver, seeds) and the integration scenario (calibrated vs hypothetical labelling, refusal of hypothetical forecasts)."""

from __future__ import annotations

import numpy as np
import pytest

from src.systemic import agents as ag
from src.systemic import firesale as fs
from src.systemic import scenario as sc
from src.systemic.measures import SystemicError


def _homog(N=10, V=100.0, m=0.25):
    return np.full((N, 1), V), np.full(N, m)


# ------------------------------------------------------------------------------------------------------------------------------ agents
@pytest.mark.parametrize("N,V,m,D,r0", [(10, 100.0, 0.25, 4000.0, -0.05), (30, 40.0, 0.20, 9000.0, -0.08), (4, 500.0, 0.30, 12000.0, -0.03)])
def test_homogeneous_clearing_run_reproduces_the_mean_field_closed_form(N, V, m, D, r0):
    H, m0 = _homog(N, V, m)
    run = ag.simulate(H, m0, [D], [r0], mode="clearing")
    cf = fs.mean_field_price(N, V, m, D, r0)
    assert cf["solvent"] and run["prices"][0] == pytest.approx(cf["price"], rel=1e-9) and run["n_insolvent"] == 0
    sold_dollars = N * V * (1 / m - 1) * (1 - cf["price"])                                                 # S = N q (1/m - 1)(1 - P) at the clearing price
    assert -run["market_maker"]["cash"] == pytest.approx(sold_dollars, rel=1e-9)
    assert run["market_maker"]["inventory_units"][0] == pytest.approx(sold_dollars / cf["price"], rel=1e-9)


def test_conservation_of_units_and_cash_is_exact_in_both_modes_with_heterogeneous_agents():
    for mode in ("clearing", "sequential"):
        for seed in range(4):
            pop = ag.draw_population(60, 5, seed, maintenance_gap=0.2 if seed % 2 else 0.0)
            run = ag.simulate(pop["holdings"], pop["margin0"], np.full(5, 8000.0), [-0.06, 0, 0, 0, 0], pop["maintenance"], pop["target"], mode, 120)
            c = run["conservation"]
            assert c["units_max_relative_error"] < 1e-12 and c["cash_relative_error"] < 1e-12, (mode, seed, c)
            units0 = pop["holdings"].sum(axis=0)
            assert np.allclose(run["units_held_after"] + run["market_maker"]["inventory_units"], units0, rtol=1e-12)
            assert run["market_maker"]["inventory_units"].min() >= -1e-12                                         # nobody ends up short the asset (one-sided sales)


def test_clearing_run_equals_the_independent_aggregate_solver_on_heterogeneous_populations():
    for seed in range(5):
        pop = ag.draw_population(80, 4, seed)
        D = np.full(4, 12000.0)
        r0 = np.array([-0.05, -0.01, 0.0, 0.0])
        debt = pop["holdings"].sum(axis=1) * (1 - pop["margin0"])
        eq = fs.equilibrium_fire_sale(pop["holdings"], debt, D, r0)
        run = ag.simulate(pop["holdings"], pop["margin0"], D, r0, mode="clearing")
        assert np.max(np.abs(run["prices"] - eq["prices"])) < 1e-9, (seed, run["prices"], eq["prices"])


def test_seed_reproducibility_and_different_seeds_differ():
    a = ag.study(50, 3, 4, 20000.0, -0.05)
    b = ag.study(50, 3, 4, 20000.0, -0.05)
    c = ag.study(50, 3, 5, 20000.0, -0.05)
    assert np.array_equal(a["run"]["prices"], b["run"]["prices"]) and np.array_equal(a["run"]["history"]["price"], b["run"]["history"]["price"])
    assert not np.allclose(a["run"]["prices"], c["run"]["prices"], atol=1e-6)


def test_sequential_spiral_is_milder_than_the_one_price_clearing_and_both_agree_to_first_order():
    """Sales executed at the (higher) prevailing prices leave the sellers with more equity than selling all at the final price: a path-dependence finding, measured here."""
    H, m0 = _homog(10, 100.0, 0.25)
    clear = ag.simulate(H, m0, [4000.0], [-0.05], mode="clearing")["prices"][0]
    seq = ag.simulate(H, m0, [4000.0], [-0.05], mode="sequential", rounds=300)
    assert seq["prices"][0] > clear and seq["rounds"] > 5                                                       # sequential 0.8712 vs clearing 0.8261 for this book
    small = [ag.simulate(H, m0, [4000.0], [e], mode=md, rounds=300)["returns"][0] for e in (-0.002, ) for md in ("clearing", "sequential")]
    lin = -0.002 / (1 - 0.75)
    assert abs(small[0] - lin) < 5e-5 and abs(small[1] - lin) < 5e-3                                             # first-order agreement with r0/(1 - B) (the sequential one converges to it more slowly in the shock)


def test_unstable_book_collapses_everybody_insolvent_and_the_lender_loses():
    H, m0 = _homog(10, 100.0, 0.25)
    run = ag.simulate(H, m0, [2800.0], [-0.05], mode="clearing")                                               # B = 1.07: no solvent clearing price
    assert run["n_insolvent"] == 10 and run["prices"][0] == pytest.approx(0.95 / (1 + 0.95 * 1000 / 2800), rel=1e-9) and run["lender_loss"] > 0
    seq = ag.simulate(H, m0, [800.0], [-0.05], mode="sequential", rounds=400)
    assert seq["n_insolvent"] == 10 and seq["lender_loss"] > 0
    assert seq["lender_loss"] == pytest.approx(float(np.clip(-seq["equity_after"], 0, None).sum()))
    deeper = ag.simulate(H, m0, [800.0], [-0.05], mode="clearing")
    assert deeper["lender_loss"] > seq["lender_loss"]


def test_sequential_is_not_always_milder_than_clearing_a_negative_expectation_reported():
    """For B just below 1 the sequential path ends with a HIGHER price (earlier sales are made at higher prices); for B = 2 it ends with a LOWER one (0.478 against 0.582). Path dependence has no fixed sign."""
    H, m0 = _homog(10, 100.0, 0.25)
    mild = (ag.simulate(H, m0, [2800.0], [-0.05], mode="sequential", rounds=400)["prices"][0], ag.simulate(H, m0, [2800.0], [-0.05], mode="clearing")["prices"][0])
    harsh = (ag.simulate(H, m0, [1500.0], [-0.05], mode="sequential", rounds=400)["prices"][0], ag.simulate(H, m0, [1500.0], [-0.05], mode="clearing")["prices"][0])
    assert mild[0] > mild[1] and harsh[0] < harsh[1]


def test_maintenance_margin_hysteresis_means_less_forced_selling():
    pop = ag.draw_population(60, 3, 2, margin_low=0.2, margin_high=0.3)
    D = np.full(3, 15000.0)
    r0 = [-0.04, 0, 0]
    plain = ag.simulate(pop["holdings"], pop["margin0"], D, r0, pop["margin0"], pop["margin0"])
    gap = ag.simulate(pop["holdings"], pop["margin0"], D, r0, pop["margin0"] * 0.7, pop["margin0"])               # a call only when equity falls 30% below the initial margin
    assert gap["prices"][0] > plain["prices"][0] and gap["market_maker"]["inventory_units"].sum() < plain["market_maker"]["inventory_units"].sum()


def test_no_selling_when_nothing_breaches():
    pop = ag.draw_population(20, 2, 1)
    run = ag.simulate(pop["holdings"], pop["margin0"], [1e6, 1e6], [-1e-9, 0.0], pop["maintenance"] * 0.5, pop["target"])
    assert run["rounds"] == 0 and np.allclose(run["returns"], [-1e-9, 0.0])


@pytest.mark.parametrize("kw", [dict(depth=[0.0]), dict(depth=[-1.0]), dict(shock=[-1.0]), dict(rounds=0), dict(rounds=10 ** 6), dict(mode="x")])
def test_invalid_simulation_settings_are_refused(kw):
    H, m0 = _homog(5)
    args = {"depth": [1000.0], "shock": [-0.05], "rounds": 10, "mode": "clearing", **kw}
    with pytest.raises(SystemicError):
        ag.simulate(H, m0, args["depth"], args["shock"], mode=args["mode"], rounds=args["rounds"])


def test_population_caps_are_enforced_before_any_allocation():
    with pytest.raises(SystemicError):
        ag.draw_population(100_000, 10, 0)
    with pytest.raises(SystemicError):
        ag.draw_population(10, 1000, 0)
    with pytest.raises(SystemicError):
        ag.draw_population(10, 3, 0, margin_low=0.5, margin_high=0.2)


# ------------------------------------------------------------------------------------------------------------------------------ the integration scenario
def test_every_parameter_is_hypothetical_by_default_and_the_outcome_is_not_a_forecast():
    out = sc.run(include_engine=False)
    rows = {r["name"]: r for r in out["parameters"]}
    assert all(r["status"] in ("hypothetical", "structure") for r in rows.values()) and rows["depth_total"]["status"] == "hypothetical" and rows["n_agents"]["status"] == "structure"
    p = out["presentation"]
    assert p["claim_level"] == "hypothetical" and p["is_prediction"] is False and p["may_be_presented_as_forecast"] is False and "depth_total" in p["hypothetical_parameters"]
    with pytest.raises(sc.HypotheticalScenarioError, match="depth_total"):
        sc.require_calibrated(out, "a forecast")


def test_calibration_needs_complete_evidence_and_an_incomplete_record_is_downgraded():
    ev = {"source": "bundled daily prices", "data_window": "2020-01-01 to 2022-12-31", "method": "sample sd", "error": "se 0.0004"}
    good = sc.build({"vol_daily": 0.02}, {"vol_daily": ev})
    row = next(r for r in good["table"] if r["name"] == "vol_daily")
    assert row["status"] == "calibrated" and row["evidence"] == ev
    for broken in ({**ev, "error": ""}, {k: v for k, v in ev.items() if k != "method"}, {**ev, "source": "  "}, "just trust me", {}):
        r = next(x for x in sc.build({"vol_daily": 0.02}, {"vol_daily": broken})["table"] if x["name"] == "vol_daily")
        assert r["status"] == "hypothetical" and r["evidence"] is None and ("DOWNGRADED" in r["note"] or "illustrative" in r["note"] or "chosen" in r["note"]), r
    shock = next(r for r in sc.build({"shock": -0.1}, {"shock": ev})["table"] if r["name"] == "shock")
    assert shock["status"] == "hypothetical" and "ignored" in shock["note"]                                      # a what-if shock cannot be "calibrated"


def test_a_fully_evidenced_scenario_is_calibrated_inputs_but_still_not_a_prediction():
    ev = {"source": "user study", "data_window": "2018-2023", "method": "regression", "error": "se small"}
    names = [n for n, v in sc.PARAMS.items() if n not in ("n_agents", "n_assets", "seed", "shock")]
    out = sc.run({}, {n: ev for n in names}, include_engine=False)
    assert out["presentation"]["claim_level"] == "calibrated_inputs" and out["presentation"]["hypothetical_parameters"] == []
    assert out["presentation"]["is_prediction"] is False and out["presentation"]["may_be_presented_as_forecast"] is False
    sc.require_calibrated(out, "a conditional simulation")
    mixed = sc.run({}, {n: ev for n in names[:-1]}, include_engine=False)
    assert mixed["presentation"]["claim_level"] == "hypothetical" and mixed["presentation"]["hypothetical_parameters"] == [names[-1]]


def test_calibrate_returns_recovers_known_volatility_and_correlation_with_honest_errors():
    rng = np.random.default_rng(0)
    n, k = 1500, 4
    cov = 0.015 ** 2 * (0.4 * np.ones((k, k)) + 0.6 * np.eye(k))
    x = rng.multivariate_normal(np.zeros(k), cov, n)
    c = sc.calibrate_returns(x, window_label="simulated, seed 0")
    assert c["vol_daily"] == pytest.approx(0.015, abs=4 * 0.015 / np.sqrt(2 * n) / 1) and c["correlation"] == pytest.approx(0.4, abs=4 / np.sqrt(n - 3))
    assert sc.evidence_ok(c["evidence"]["vol_daily"]) and sc.evidence_ok(c["evidence"]["correlation"]) and c["evidence"]["vol_daily"]["data_window"] == "simulated, seed 0"
    with pytest.raises(SystemicError):
        sc.calibrate_returns(np.zeros((100, 3)))
    with pytest.raises(SystemicError):
        sc.calibrate_returns(x[:30])


def test_scenario_components_agree_with_each_other_and_with_the_engine():
    out = sc.run({"n_agents": 30, "n_assets": 3, "seed": 2, "depth_total": 30000.0})
    fsr, ags = out["fire_sale"], out["agents"]
    assert fsr["status"] == "converged" and np.allclose(ags["clearing_returns"], fsr["nonlinear_returns"], atol=1e-9) and ags["agrees_with_aggregate_solver"] < 1e-9
    assert ags["conservation"]["units_max_relative_error"] < 1e-12 and out["cashflow"]["identities"]["assets_conserved"] < 1e-5
    assert out["engine_crosscheck"]["abs_difference"] < 1e-9 and out["engine_crosscheck"]["engine_checks_ok"]
    assert out["collateral"]["forced_liquidation"]["in_breach"] and "illustrates a mechanism" in " ".join(out["caveats"]).lower()
    again = sc.run({"n_agents": 30, "n_assets": 3, "seed": 2, "depth_total": 30000.0})
    assert np.array_equal(out["fire_sale"]["nonlinear_returns"], again["fire_sale"]["nonlinear_returns"])


def test_scenario_refuses_unknown_wrong_typed_and_out_of_range_parameters():
    for bad in ({"nope": 1}, {"depth_total": True}, {"depth_total": "40000"}, {"depth_total": None}, {"depth_total": -5}, {"n_agents": 2.5}, {"shock": 0.1}, {"margin_low": 0.5, "margin_high": 0.2}, {"seed": float("nan")}):
        with pytest.raises(SystemicError):
            sc.build(bad)
    with pytest.raises(SystemicError):
        sc.build({}, {"nope": {}})
