"""Regression tests for the S13/S14 fix round (the verifier's findings): conventions of cost and capacity, collinear guards, Bayesian weights out of sample, point-in-time filters, the ledger's clock,
point-in-time position scaling and the manifest on every ML result."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import combine as cb
from src.alphalab import economics as ec
from src.alphalab import lifecycle as lc
from src.alphalab import orthogonal as og
from src.alphalab.world import simulate_alpha_world
from src.mllab import economics as me
from src.ml import prospective as pr


def test_traded_notional_is_twice_the_one_way_turnover_and_the_break_even_cost_is_per_traded_dollar():
    w = simulate_alpha_world(n_assets=40, n_days=300, betas=(0.1,), phi=(0.8,), seed=3)
    b = ec.signal_book(w["signals"]["signal_0"], w["returns"])
    assert np.allclose(b["turnover"], 2 * b["turnover_one_way"]) and np.allclose(b["turnover"], b["weights"].diff().abs().sum(axis=1).loc[b["turnover"].index])
    r = ec.breakeven_cost(b["gross"], b["turnover"], n_boot=20)
    net = b["gross"].loc[b["turnover"].index] - r["breakeven_bps"] * 1e-4 * b["turnover"]
    assert net.mean() == pytest.approx(0.0, abs=1e-12)                       # at the break-even cost per traded dollar the net mean is zero
    assert r["traded_per_year"] == pytest.approx(252 * b["turnover"].mean())


def test_capacity_for_book_uses_traded_notional_and_refuses_a_book_that_never_trades():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=300)
    g, t = pd.Series(0.0006 + 0.004 * rng.standard_normal(300), index=idx), pd.Series(0.3, index=idx)
    out = ec.capacity_for_book(g, t, 0.01, 1e9, 1.0, 0.0001)
    assert out["traded_per_year"] == pytest.approx(0.3 * 252) and out["closed_form"]["A0"] > 0
    assert out["kappa"] == pytest.approx(ec.kappa_from_market(0.01, 1e9, 0.3 * 252, 1.0))
    with pytest.raises(ValueError):
        ec.capacity_for_book(g, t * 0, 0.01, 1e9)
    assert ec.capacity_for_book(-g.abs(), t, 0.01, 1e9)["closed_form"] is None


def test_marginal_sharpe_flags_every_exact_multiple_as_collinear_and_never_raises_a_bare_linalg_error():
    rng = np.random.default_rng(10)
    x = rng.standard_normal(2000) * 0.01 + 0.0004
    for k in (1.5, -2.0, 0.37, 1e3):
        r = og.marginal_sharpe(pd.DataFrame({"x": x}), pd.Series(k * x))
        assert r["collinear"] and r["gain_sr2"] == 0.0 and "collinear" in r["note"] and np.isnan(r["t"])
    y = rng.standard_normal(2000) * 0.01
    ok = og.marginal_sharpe(pd.DataFrame({"x": x}), pd.Series(0.5 * x + y))
    assert not ok["collinear"] and ok["gain_sr2"] == pytest.approx(ok["sr2_with_new"] - ok["sr2_existing"], rel=1e-8, abs=1e-12)
    dup = pd.DataFrame({"a": x, "b": x, "c": y})                              # a duplicated EXISTING book: no error, and the best combination is the same as without the duplicate
    assert og.max_sharpe_sq(dup) == pytest.approx(og.max_sharpe_sq(dup[["a", "c"]]), rel=1e-8)


def test_redundancy_effective_number_aligns_signs_of_strongly_correlated_pairs_only():
    rng = np.random.default_rng(14)
    idx, cols = pd.bdate_range("2018-01-01", periods=150), [f"s{i}" for i in range(40)]

    def panel():
        return pd.DataFrame(rng.standard_normal((150, 40)), index=idx, columns=cols)

    a, c = panel(), panel()
    neg = og.redundancy_report({"a": a, "b": -a + 0.01 * panel(), "c": c})
    pos = og.redundancy_report({"a": a, "b": a + 0.01 * panel(), "c": c})
    assert neg["sign_flipped"] == ["b"] and pos["sign_flipped"] == []
    assert neg["effective_number"] == pytest.approx(pos["effective_number"], rel=0.02) and neg["effective_number"] <= 3.0
    assert neg["redundant"] == ["b"]


def test_bayes_method_is_evaluated_out_of_sample_point_in_time_and_needs_three_signals():
    w = simulate_alpha_world(n_assets=40, n_days=700, betas=(0.08, 0.05, 0.0, 0.0), phi=(0.7, 0.5, 0.5, 0.5), seed=5)
    sigs = {k: w["signals"][k] for k in ("signal_0", "signal_1", "signal_2", "signal_3")}
    fwd = w["returns"].shift(-1)
    wf = cb.walk_forward_combination(sigs, fwd, 1, ("equal", "optimal", "bayes"), 250, 21, 0.1, None, "pearson", 8)
    assert "bayes" in wf["summary"].index and wf["summary"].loc["bayes", "mean_ic"] > 0.02
    # point in time: rewriting the future after a refit date leaves the weights up to that date unchanged
    cut = 450
    fwd2 = fwd.copy()
    fwd2.iloc[cut:] = np.random.default_rng(0).standard_normal(fwd2.iloc[cut:].shape)
    wf2 = cb.walk_forward_combination(sigs, fwd2, 1, ("bayes",), 250, 21, 0.1, None, "pearson", 8)
    pd.testing.assert_frame_equal(wf["weights"]["bayes"].iloc[:cut], wf2["weights"]["bayes"].iloc[:cut])
    with pytest.raises(ValueError, match="at least 3"):
        cb.walk_forward_combination({k: sigs[k] for k in ("signal_0", "signal_1")}, fwd, 1, ("bayes",), 250, 21, 0.1, None, "pearson", 8)


def test_local_level_default_observation_variance_is_expanding_and_point_in_time():
    rng = np.random.default_rng(11)
    x = pd.Series(0.03 + 0.1 * rng.standard_normal(300))
    y = x.copy()
    y.iloc[201:] = 5.0 * rng.standard_normal(99)
    a, b = cb.local_level_filter(x, state_var=0.0004), cb.local_level_filter(y, state_var=0.0004)
    pd.testing.assert_frame_equal(a.iloc[:201], b.iloc[:201])
    assert not np.allclose(a.iloc[250:], b.iloc[250:], equal_nan=True)


def test_decision_record_hash_covers_cost_and_capital_and_evidence_domain_is_enforced():
    good = {"n_dates": 800, "t_hac": 3.6, "adjusted_pass": True, "ic_stability": 0.8, "incremental_share": 0.7, "marginal_t": 3.0, "breakeven_bps": 20.0, "turnover_per_year": 20.0}
    assert lc.evaluate_stage("research", good, lc.Policy(), 5.0)["hash"] != lc.evaluate_stage("research", good, lc.Policy(), 6.0)["hash"]
    assert lc.evaluate_stage("paper", {}, lc.Policy(), 5.0, 1e6)["hash"] != lc.evaluate_stage("paper", {}, lc.Policy(), 5.0, 2e6)["hash"]
    for bad in ({"ic_stability": 5}, {"ic_stability": -0.1}, {"turnover_per_year": -1}, {"decay_alarms": -1}, {"decay_alarms": 1.5}, {"n_dates": True}, {"t_hac": "3"}, {"t_hac": float("inf")}, {"adjusted_pass": 1}, {"capacity": -5}):
        with pytest.raises(ValueError):
            lc.evaluate_stage("research", {**good, **bad})
    assert lc.evaluate_stage("research", {**good, "marginal_t": None, "ic_stability": float("nan")})["decision"] == "hold"        # missing evidence is not an error: it fails its criterion


# RETIRED (S14.0.27 round 8): the premise (model_created before an unstated fit cutoff that defaults to the decision) violates the round-18 prospective-order rule (commit 8eac5c1); the same body runs with an explicit fit cutoff in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: model created before its fit cutoff; see tests/test_s14027_alpha_ledger_order.py")
def test_a_commitment_cannot_become_prospective_by_declaring_a_later_label_start():
    created = pd.Timestamp("2026-12-01 10:00")
    dec = pd.Timestamp("2024-03-01")
    for claimed in (dec + pd.offsets.BDay(1), dec + pd.offsets.BDay(2), pd.Timestamp("2035-01-01")):
        cls, why = pr.classify(created, dec, claimed, dec, dec, pd.Timestamp("2024-01-01"))
        assert cls == "replay", (claimed, why)                                # committed years after the decision: its first return was observable long before
    soon = pd.Timestamp("2024-03-01 20:00")
    assert pr.classify(soon, dec, dec + pd.offsets.BDay(1), dec, dec, pd.Timestamp("2024-01-01"))[0] == "prospective"
    assert pr.classify(soon, dec, pd.Timestamp("2035-01-01"), dec, dec, pd.Timestamp("2024-01-01"))[0] == "prospective"          # capped, and still before the capped day: written right after the decision


def test_pit_sigma2_uses_only_labels_known_at_each_date_and_scores_drop_the_burn_in():
    rng = np.random.default_rng(6)
    T, N = 80, 6
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])
    y = pd.Series(rng.standard_normal(T * N) * 0.02, index=idx)
    for h in (1, 5):
        s2 = me.pit_sigma2(y, h, 20)
        dates = y.index.get_level_values(0).unique()
        t = 40
        known = y[y.index.get_level_values(0) <= dates[t - h]]                # the label of date u is known at u + h
        assert s2[y.index.get_level_values(0) == dates[t]].iloc[0] == pytest.approx(known.var(), rel=1e-10)
        assert s2[y.index.get_level_values(0) < dates[20 + h - 1]].isna().all()
    pred = pd.Series(0.2 * y.to_numpy() + rng.standard_normal(T * N) * 0.01, index=idx)
    s = me.economic_scores(pred, y)
    assert s["n"] == (T - 20) * N and s["sigma2_last"] > 0


def test_the_calibration_vol_shock_multiplies_the_label_volatility_by_x():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(200000)
    x = 2.5
    shocked = y + np.sqrt(x ** 2 - 1.0) * rng.standard_normal(len(y)) * y.std()
    assert shocked.std() / y.std() == pytest.approx(x, rel=0.01)
