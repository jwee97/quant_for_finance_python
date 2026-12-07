"""S13.0.26: the comparative dashboard assembles tested modules on one sample; checked on a world with a known structure (planted, duplicate and null signals)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import dashboard as db
from src.alphalab.world import simulate_alpha_world


@pytest.fixture(scope="module")
def result():
    w = simulate_alpha_world(n_assets=40, n_days=900, betas=(0.08, 0.06, 0.0, 0.0), phi=(0.9, 0.5, 0.5, 0.5), redundant_of={3: 0}, redundancy_noise=0.3, seed=21)
    return w, db.compare_signals(w["signals"], w["returns"], horizon=1, assumed_cost_bps=5.0)


def test_rows_columns_and_planted_structure(result):
    w, r = result
    t = r["table"]
    sig = t[t["kind"] == "signal"]
    assert list(sig.index) == ["signal_0", "signal_1", "signal_2", "signal_3"]
    assert sig.loc["signal_0", "t_hac"] > 4 and sig.loc["signal_1", "t_hac"] > 3 and abs(sig.loc["signal_2", "t_hac"]) < 3.2
    assert sig.loc["signal_3", "mean_ic"] > 0.5 * sig.loc["signal_0", "mean_ic"] > 0           # the duplicate (loading 0 of its own) inherits signal 0's IC through its correlation with it
    assert sig.loc["signal_0", "cluster"] == sig.loc["signal_3", "cluster"] != sig.loc["signal_1", "cluster"]
    assert sig.loc["signal_0", "p_holm"] < 0.01 and sig.loc["signal_2", "p_holm"] > 0.05
    assert bool(sig.loc["signal_0", "ebh_reject"]) and not bool(sig.loc["signal_2", "ebh_reject"])
    assert sig.loc["signal_0", "marginal_sr2"] > sig.loc["signal_2", "marginal_sr2"]
    assert (sig["vif"].dropna() >= 1 - 1e-9).all() and sig.loc["signal_0", "vif"] > sig.loc["signal_1", "vif"]
    assert set(t.index[t["kind"] != "signal"]) == {"combination: equal", "combination: optimal"}


def test_economics_and_portfolio_columns_are_consistent(result):
    _, r = result
    sig = r["table"].query("kind == 'signal'")
    assert (sig["turnover_per_year"] > 0).all()
    # the slow signal (phi = 0.9) turns over less than the fast one (phi = 0.5): closed form sqrt((1-phi)/2) per period
    assert sig.loc["signal_0", "turnover_per_year"] < sig.loc["signal_1", "turnover_per_year"]
    assert sig.loc["signal_0", "turnover_per_year"] == pytest.approx(252 * np.sqrt(0.1 / 2), rel=0.1)
    ok = sig.dropna(subset=["transfer_coefficient"])
    assert len(ok) == 4 and (ok["transfer_coefficient"].abs() <= 1 + 1e-9).all()
    assert (ok["ir_long_only"] <= ok["ir_unconstrained"] + 1e-9).all()
    assert r["family"]["counts"]["rejected_holm"] >= 2


def test_inputs_are_validated():
    w = simulate_alpha_world(n_assets=10, n_days=300, betas=(0.05,), seed=1)
    with pytest.raises(ValueError):
        db.compare_signals(w["signals"], w["returns"])
