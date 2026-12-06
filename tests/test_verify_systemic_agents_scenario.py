"""Independent verification of MASTER_SPEC S12.0.18 (multi-agent liquidation) and S12.0.21 (integration scenario, calibrated vs hypothetical). The agent simulation is re-implemented here in a loop over agents; conservation is
recomputed from the returned state; the scenario's labelling rules are tested as a contract (calibration needs evidence, a hypothetical outcome is never a forecast)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from src.systemic import agents as ag
from src.systemic import firesale as fs
from src.systemic import scenario as sc


def ref_simulate(H, m0, D, r0, mm, mt, mode, rounds=60):
    """Independent explicit-loop implementation of the documented rules."""
    n, m = H.shape
    V0 = H.sum(axis=1)
    q = H.copy()
    cash = -V0 * (1 - m0)
    Ps = 1 + r0
    cum = np.zeros(m)
    P = Ps.copy()
    for _ in range(rounds):
        def sells(Pv):
            f = np.zeros(n)
            for i in range(n):
                V = q[i] @ Pv
                E = V + cash[i]
                if E <= 0:
                    f[i] = 1.0
                elif E < mm[i] * V:
                    f[i] = min(max(1 - E / (mt[i] * V), 0.0), 1.0)
            return f
        if mode == "clearing":
            Pc = P.copy()
            for _ in range(5000):
                f = sells(Pc)
                sold = (f[:, None] * q * Pc[None, :]).sum(axis=0)
                Pn = Ps * np.maximum(1 - (cum + sold) / D, 0.0)
                step = 0.5 * (Pn - Pc)
                Pc = Pc + step
                if np.max(np.abs(step)) < 1e-14:
                    break
            ex = Pc
        else:
            ex = P
        f = sells(ex)
        dollars = (f[:, None] * q * ex[None, :])
        if dollars.sum() <= 1e-10 * V0.sum():
            break
        cash = cash + dollars.sum(axis=1)
        q = q * (1 - f[:, None])
        cum = cum + dollars.sum(axis=0)
        P = Ps * np.maximum(1 - cum / D, 0.0) if mode == "sequential" else ex
    return P, q, cash


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("mode", ["clearing", "sequential"])
def test_agent_simulation_equals_an_independent_loop_implementation_and_conserves_units_and_cash(seed, mode):
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(3, 25)), int(rng.integers(1, 5))
    pop = ag.draw_population(n, m, seed, 100.0, float(rng.uniform(0, 1)), 0.1, 0.4, float(rng.choice([0.0, 0.3])), float(rng.uniform(0.5, 5)))
    D = rng.uniform(0.5, 2.0, m) * 3000.0
    r0 = -rng.uniform(0.01, 0.08, m)
    sim = ag.simulate(pop["holdings"], pop["margin0"], D, r0, pop["maintenance"], pop["target"], mode, 60)
    P, q, cash = ref_simulate(pop["holdings"], pop["margin0"], D, r0, pop["maintenance"], pop["target"], mode, 60)
    assert np.allclose(sim["prices"], P, atol=1e-9), (seed, mode)
    assert np.allclose(sim["units_held_after"], q.sum(axis=0), atol=1e-9)
    # conservation recomputed from the state, independent of the returned 'conservation' dict
    mmk = sim["market_maker"]
    assert np.allclose(sim["units_held_after"] + mmk["inventory_units"], pop["holdings"].sum(axis=0), rtol=1e-12, atol=1e-9)
    cash0 = -(pop["holdings"].sum(axis=1) * (1 - pop["margin0"])).sum()
    agents_cash = (sim["equity_after"] - sim["assets_after"]).sum()
    assert agents_cash + mmk["cash"] == pytest.approx(cash0, rel=1e-12, abs=1e-8)
    assert sim["conservation"]["units_max_relative_error"] < 1e-12 and sim["conservation"]["cash_relative_error"] < 1e-12
    assert np.all(sim["prices"] <= 1 + r0 + 1e-12) and np.all(sim["prices"] >= 0)


def test_homogeneous_clearing_reproduces_the_closed_form_and_matches_the_aggregate_solver():
    N, V, m, D, r0 = 10, 100.0, 0.25, 4000.0, -0.05
    H = np.full((N, 1), V)
    sim = ag.simulate(H, np.full(N, m), [D], [r0], mode="clearing")
    B = N * V * (1 / m - 1) / D
    Ps = 1 + r0
    assert sim["prices"][0] == pytest.approx(Ps * (1 - B) / (1 - B * Ps), abs=1e-9)
    assert sim["n_insolvent"] == 0
    eq = fs.equilibrium_fire_sale(H, np.full(N, V * (1 - m)), [D], [r0])
    assert sim["prices"][0] == pytest.approx(eq["prices"][0], abs=1e-9)
    # no breach, no trade: a shock too small to cross maintenance moves nothing beyond the shock
    gap = ag.simulate(H, np.full(N, m), [D], [-0.01], maintenance=np.full(N, 0.2), target=np.full(N, m))
    assert gap["rounds"] == 0 and gap["prices"][0] == pytest.approx(0.99)


def test_sequential_and_clearing_differ_and_the_sequential_geometric_limit_is_as_documented():
    """Sequential selling at the prevailing price: with identical agents the rounds are P_{k+1} = Ps (1 - cum_k / D); recomputed here independently for one asset."""
    N, V, m, D, r0 = 10, 100.0, 0.25, 4000.0, -0.05
    seq = ag.simulate(np.full((N, 1), V), np.full(N, m), [D], [r0], mode="sequential", rounds=300)
    clr = ag.simulate(np.full((N, 1), V), np.full(N, m), [D], [r0], mode="clearing")
    P, q, cash = ref_simulate(np.full((N, 1), V), np.full(N, m), np.array([D]), np.array([r0]), np.full(N, m), np.full(N, m), "sequential", 300)
    assert seq["prices"][0] == pytest.approx(P[0], abs=1e-9)
    assert abs(seq["prices"][0] - clr["prices"][0]) > 1e-3                      # timing convention matters
    assert seq["prices"][0] > clr["prices"][0]                                  # in this stable case earlier sales happen at higher prices: milder outcome


def test_agents_refuse_invalid_input_and_cap_sizes():
    H = np.full((3, 1), 100.0)
    bad = [dict(margin0=[0.25, 0.25, 1.2]), dict(margin0=[0.25, 0.25, -0.1]), dict(margin0=[0.25] * 3, maintenance=[0.3] * 3, target=[0.25] * 3), dict(margin0=[0.25] * 3, shock=[-1.0]), dict(margin0=[0.25] * 3, mode="x"),
           dict(margin0=[0.25] * 3, rounds=0), dict(margin0=[0.25] * 3, rounds=10 ** 6), dict(margin0=[0.25] * 3, depth=[0.0]), dict(margin0=[0.25] * 3, depth=[float("nan")])]
    for kw in bad:
        args = dict(holdings=H, margin0=[0.25] * 3, depth=[1000.0], shock=[-0.05])
        args.update(kw)
        with pytest.raises(sc.SystemicError):
            ag.simulate(**args)
    with pytest.raises(sc.SystemicError):
        ag.draw_population(10 ** 6, 3, 0)
    with pytest.raises(sc.SystemicError):
        ag.draw_population(10, 100, 0)
    with pytest.raises(sc.SystemicError):
        ag.study(10, 3, 0, 1000.0, 0.05)


def test_draw_population_is_seeded_and_study_reports_the_aggregate_solver_agreement():
    a, b = ag.draw_population(30, 3, 7), ag.draw_population(30, 3, 7)
    assert all(np.array_equal(a[k], b[k]) for k in ("holdings", "margin0", "maintenance", "target"))
    c = ag.draw_population(30, 3, 8)
    assert not np.array_equal(a["holdings"], c["holdings"])
    r = ag.study(60, 4, 3, 30000.0, -0.05, "clearing")
    assert r["aggregate_solver"]["max_abs_difference_to_clearing_run"] < 1e-8


# ------------------------------------------------------------------------------------------------------------------------------------ the integration scenario
def test_every_parameter_is_hypothetical_by_default_and_the_claim_is_never_a_prediction():
    r = sc.run(include_engine=False)
    status = {p["name"]: p["status"] for p in r["parameters"]}
    assert set(status.values()) == {"hypothetical", "structure"} and {k for k, v in status.items() if v == "structure"} == {"n_agents", "n_assets", "seed"}
    assert r["presentation"]["claim_level"] == "hypothetical" and r["presentation"]["is_prediction"] is False and r["presentation"]["may_be_presented_as_forecast"] is False
    assert len(r["presentation"]["hypothetical_parameters"]) == len(sc.PARAMS) - 3 - 1 and "shock" not in r["presentation"]["hypothetical_parameters"]
    with pytest.raises(sc.HypotheticalScenarioError):
        sc.require_calibrated(r, "a forecast")


def full_evidence():
    ev = {"source": "a file", "data_window": "2020-01-01 to 2023-12-31", "method": "sample sd", "error": "se 0.0003"}
    return {k: dict(ev) for k, v in sc.PARAMS.items() if k not in ("n_agents", "n_assets", "seed", "shock")}


def test_with_evidence_for_every_outcome_driver_the_claim_is_conditional_but_still_not_a_prediction():
    r = sc.run(None, full_evidence(), include_engine=False)
    assert r["presentation"]["claim_level"] == "calibrated_inputs" and r["presentation"]["is_prediction"] is False and r["presentation"]["may_be_presented_as_forecast"] is False
    sc.require_calibrated(r, "a conditional simulation")                       # does not raise
    shock = next(p for p in r["parameters"] if p["name"] == "shock")
    assert shock["status"] == "hypothetical"                                    # the shock is a what-if whatever the evidence says


@pytest.mark.parametrize("missing", ["source", "data_window", "method", "error"])
@pytest.mark.parametrize("blank", ["", "   ", None, [], {}])
def test_incomplete_evidence_is_downgraded_to_hypothetical_and_says_so(missing, blank):
    ev = full_evidence()
    ev["depth_total"] = {**ev["depth_total"], missing: blank}
    r = sc.run(None, ev, include_engine=False)
    row = next(p for p in r["parameters"] if p["name"] == "depth_total")
    assert row["status"] == "hypothetical" and "DOWNGRADED" in row["note"] and row["evidence"] is None
    assert r["presentation"]["claim_level"] == "hypothetical" and "depth_total" in r["presentation"]["hypothetical_parameters"]
    with pytest.raises(sc.HypotheticalScenarioError):
        sc.require_calibrated(r, "a forecast")


def test_one_calibrated_parameter_does_not_make_the_scenario_calibrated():
    r = sc.run(None, {"vol_daily": full_evidence()["vol_daily"]}, include_engine=False)
    assert next(p for p in r["parameters"] if p["name"] == "vol_daily")["status"] == "calibrated" and r["presentation"]["claim_level"] == "hypothetical"
    assert "vol_daily" in r["presentation"]["calibrated_parameters"]


def test_evidence_for_structure_and_shock_is_ignored_and_unknown_names_refused():
    ev = full_evidence()
    ev["shock"] = ev["depth_total"]
    ev["seed"] = ev["depth_total"]
    r = sc.build(None, ev)
    st = {p["name"]: p["status"] for p in r["table"]}
    assert st["shock"] == "hypothetical" and st["seed"] == "structure"
    with pytest.raises(sc.SystemicError):
        sc.build({"nonsense": 1})
    with pytest.raises(sc.SystemicError):
        sc.build(None, {"nonsense": full_evidence()["depth_total"]})


@pytest.mark.parametrize("value", [True, False, "0.1", None, float("nan"), float("inf"), -1e9, 1e30, [0.1]])
def test_scenario_values_are_strict_numbers_within_range(value):
    with pytest.raises(sc.SystemicError):
        sc.build({"participation": value})


def test_integer_parameters_must_be_whole_and_margin_order_is_checked():
    with pytest.raises(sc.SystemicError):
        sc.build({"n_agents": 10.5})
    with pytest.raises(sc.SystemicError):
        sc.build({"margin_low": 0.4, "margin_high": 0.2})
    assert sc.build({"n_agents": 12.0})["values"]["n_agents"] == 12


def test_scenario_is_reproducible_and_seed_changes_the_population():
    a = sc.run({"n_agents": 20, "seed": 4}, include_engine=False)
    b = sc.run({"n_agents": 20, "seed": 4}, include_engine=False)
    c = sc.run({"n_agents": 20, "seed": 5}, include_engine=False)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("caveats",)}
    assert repr(strip(a)) == repr(strip(b)) and repr(strip(a)) != repr(strip(c))


def test_scenario_components_are_consistent_with_each_other_and_with_closed_forms():
    r = sc.run({"n_agents": 30, "n_assets": 3, "depth_total": 60000.0, "shock": -0.04}, include_engine=True)
    assert r["agents"]["agrees_with_aggregate_solver"] < 1e-8 and r["agents"]["conservation"]["units_max_relative_error"] < 1e-12
    cc = r["engine_crosscheck"]
    assert cc["abs_difference"] < 1e-9 and cc["engine_checks_ok"]
    col = r["collateral"]
    assert col["forced_liquidation"]["in_breach"] in (True, False)
    cf = r["cashflow"]
    assert max(cf["identities"].values()) < 1e-6 * r["liquidity"]["book_dollars"]
    assert r["liquidity"]["lvar_endogenous"] >= r["liquidity"]["unstressed"]["lvar_endogenous"] - 1e-9          # a volume haircut cannot lower liquidation risk
    assert r["presentation"]["is_prediction"] is False and any("not a prediction" in c for c in r["caveats"])


def test_calibrate_returns_estimates_and_standard_errors_from_data_and_no_future():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 4)) @ np.linalg.cholesky(0.5 * np.ones((4, 4)) + 0.5 * np.eye(4)).T * 0.012
    c = sc.calibrate_returns(x)
    assert c["vol_daily"] == pytest.approx(np.mean(x.std(axis=0, ddof=1)))
    cm = np.corrcoef(x, rowvar=False)
    assert c["correlation"] == pytest.approx((cm.sum() - 4) / 12)
    assert sc.evidence_ok(c["evidence"]["vol_daily"]) and sc.evidence_ok(c["evidence"]["correlation"])
    # point in time: appending future rows changes the estimate only through the data it is given; the first 500 rows alone give the same numbers
    c2 = sc.calibrate_returns(np.vstack([x, rng.standard_normal((100, 4)) * 0.1])[:500])
    assert c2["vol_daily"] == c["vol_daily"]
    with pytest.raises(sc.SystemicError):
        sc.calibrate_returns(x[:30])
    with pytest.raises(sc.SystemicError):
        sc.calibrate_returns(np.zeros((100, 3)))
    with pytest.raises(sc.SystemicError):
        sc.calibrate_returns(np.full((100, 3), np.nan))


@pytest.mark.xfail(strict=True, reason="DEFECT (labelling): evidence_ok accepts any non-empty value, including booleans and numbers, so {'source': True, 'data_window': 1, 'method': 1, 'error': False} turns a hypothetical parameter into 'calibrated'; "
                                       "the status is self-asserted, never checked against the value (see the API test for the platform-calibration variant)")
def test_evidence_records_must_be_descriptive_strings():
    assert not sc.evidence_ok({"source": True, "data_window": 1, "method": 1, "error": False})
