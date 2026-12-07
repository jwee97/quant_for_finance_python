"""S13.0.23: multiple-testing-adjusted alpha discovery. Adjustment procedures against statsmodels, error rates by simulation with Wilson intervals, null and planted families, point-in-time signal library."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from src.alphalab import discover as dv
from src.alphalab.world import simulate_alpha_world


def test_adjustments_match_statsmodels():
    rng = np.random.default_rng(0)
    p = np.sort(rng.random(40) ** 3)
    rng.shuffle(p)
    assert np.allclose(dv._holm(p), multipletests(p, method="holm")[1])
    assert np.allclose(dv._bh(p), multipletests(p, method="fdr_bh")[1])
    assert np.allclose(dv._bh(p, by=True), multipletests(p, method="fdr_by")[1])


def test_wilson_interval_known_values():
    lo, hi = dv.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=5e-4) and hi == pytest.approx(0.5962, abs=5e-4)
    assert dv.wilson(0, 0)[0] != dv.wilson(0, 0)[0]
    lo, hi = dv.wilson(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2


def test_unadjusted_search_finds_something_in_pure_noise_and_corrections_do_not():
    res = dv.simulate_discovery(n_signals=30, n_true=0, n_assets=50, n_dates=250, reps=80, alpha=0.05, seed=1)
    pr = res["procedures"]
    lo, hi = pr["unadjusted_significant"]["fwer_ci95"]
    assert lo < res["unadjusted_fwer_theory"] < hi and pr["unadjusted_significant"]["fwer"] > 0.6          # 1 - 0.95^30 = 0.785: searching 30 noise signals almost always "finds" one
    for name in ("rejected_bonferroni", "rejected_holm", "rejected_bh", "rejected_by", "rejected_ebh"):
        assert pr[name]["fwer"] <= 0.13, (name, pr[name])                                                   # at or below the nominal 5% (Monte Carlo allowance for 80 families)
    assert pr["rejected_ebh"]["fwer"] <= pr["rejected_bh"]["fwer"] + 0.05


def test_corrections_keep_power_for_real_signals_and_control_the_false_discovery_proportion():
    res = dv.simulate_discovery(n_signals=30, n_true=5, true_ic=0.04, n_assets=50, n_dates=250, reps=60, alpha=0.05, seed=2)
    pr = res["procedures"]
    assert pr["rejected_holm"]["power"] > 0.4 and pr["rejected_bh"]["power"] >= pr["rejected_holm"]["power"] - 1e-9
    assert pr["rejected_bh"]["mean_fdp"] <= 0.09 and pr["rejected_ebh"]["mean_fdp"] <= 0.08                   # FDR <= 5% (Monte Carlo allowance)
    assert pr["rejected_ebh"]["power"] <= pr["rejected_bh"]["power"] + 1e-9                                    # the e-value route is the conservative one
    assert pr["unadjusted_significant"]["mean_fdp"] > pr["rejected_bh"]["mean_fdp"]


def test_discover_table_and_reality_check_on_planted_and_null_families():
    sig, fwd = dv.null_family(25, 60, 300, true_ic=0.08, n_true=3, rng=5)
    d = dv.discover(sig, fwd, n_boot=300)
    top3 = list(d["table"].index[:3])
    assert set(top3) == {"sig_000", "sig_001", "sig_002"} and d["table"].loc[top3, "rejected_holm"].all()
    assert d["reality_check"]["p_value"] < 0.01 and d["counts"]["rejected_holm"] >= 3
    assert d["table"].loc[top3, "rejected_ebh"].all()
    for col in ("p_bonferroni", "p_holm", "q_bh", "q_by", "p_sidak_meff", "p_anytime_valid"):
        assert d["table"][col].between(0, 1).all()
    assert (d["table"]["p_bonferroni"] >= d["table"]["p_holm"] - 1e-12).all() and (d["table"]["p_holm"] >= d["table"]["p_two_sided"] - 1e-12).all()
    assert 1.0 <= d["effective_tests"] <= 25.0 + 1e-9
    sig0, fwd0 = dv.null_family(25, 60, 300, rng=6)
    d0 = dv.discover(sig0, fwd0, n_boot=300)
    assert d0["counts"]["rejected_holm"] == 0 and d0["reality_check"]["p_value"] > 0.05
    assert d0["best"]["p_unadjusted"] < 0.3 and d0["best"]["p_holm"] > 0.05                                    # the best of 25 noise signals looks interesting unadjusted and is not after Holm


def test_effective_number_of_tests_counts_duplicates_once():
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.standard_normal((500, 4)))
    assert dv.effective_tests(base) > 3.5
    dup = pd.concat([base[[0]], base[[0]] + 1e-3 * rng.standard_normal((500, 1)), base[[0]] + 1e-3 * rng.standard_normal((500, 1))], axis=1)
    assert dv.effective_tests(dup) < 1.1


def test_signal_library_is_point_in_time_and_input_validation():
    w = simulate_alpha_world(n_assets=12, n_days=400, betas=(0.0,), seed=1)
    lib = dv.signal_library(w["prices"])
    assert len(lib) == 14 and all(v.shape == w["prices"].shape for v in lib.values())
    p2 = w["prices"].copy()
    p2.iloc[300:] = p2.iloc[300:] * 3.0 + 7.0
    lib2 = dv.signal_library(p2)
    for k in lib:
        pd.testing.assert_frame_equal(lib[k].iloc[:300], lib2[k].iloc[:300])
    with pytest.raises(ValueError):
        dv.discover({"a": lib["mom_63"]}, w["forward"])
    with pytest.raises(ValueError):
        dv.discover({"a": lib["mom_63"].iloc[:30], "b": lib["rev_5"].iloc[:30]}, w["forward"].iloc[:30])
    with pytest.raises(ValueError):
        from src.alphalab import signal_eval  # noqa: F401
        dv.discover({"a": lib["mom_63"], "b": lib["rev_5"]}, w["forward"], min_assets=2)
