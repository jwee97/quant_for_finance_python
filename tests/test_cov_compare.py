"""The covariance catalogue and the out-of-sample comparison harness: point-in-time construction, loss formulas against closed forms, portfolio diagnostics, paired HAC intervals, reproducibility, reporting of failures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.portfolio import cov_advanced as ca
from src.portfolio import cov_compare as cc
from src.portfolio import cov_registry as reg


@pytest.fixture(scope="module")
def sim():
    return cc.simulate_factor_returns(1200, 16, n_factors=3, seed=11)


# ------------------------------------------------------------------------------------------------------------------------ simulation
def test_the_simulator_has_the_stated_covariance_tails_and_is_seeded():
    s = cc.simulate_factor_returns(60000, 6, 2, seed=1)
    assert s["data_kind"] == "synthetic" and np.allclose(s["true_cov"], s["true_cov"].T) and np.linalg.eigvalsh(s["true_cov"]).min() > 0
    assert np.allclose(np.cov(s["returns"].T), s["true_cov"], rtol=0.06, atol=2e-5)
    assert np.mean(np.diag(s["true_cov"])) == pytest.approx(0.01 ** 2)
    t = cc.simulate_factor_returns(60000, 6, 2, seed=1, tails="student", nu=5.0)
    assert np.allclose(np.cov(t["returns"].T), t["true_cov"], rtol=0.15, atol=3e-5), "the t draws keep the covariance"
    assert stats_kurtosis(t["returns"][:, 0]) > 2.0 > stats_kurtosis(s["returns"][:, 0]) + 1.0 or stats_kurtosis(t["returns"][:, 0]) > 1.0
    assert np.array_equal(cc.simulate_factor_returns(50, 4, seed=3)["returns"], cc.simulate_factor_returns(50, 4, seed=3)["returns"])
    with pytest.raises(ValueError):
        cc.simulate_factor_returns(50, 4, tails="x")
    with pytest.raises(ValueError):
        cc.simulate_factor_returns(50, 4, tails="student", nu=2.0)
    sp = cc.simulate_factor_returns(50, 8, sparse_pairs=True)
    assert sp["true_cov"][0, 1] != 0 and np.linalg.eigvalsh(sp["true_cov"]).min() > 0


def stats_kurtosis(x):
    from scipy.stats import kurtosis

    return float(kurtosis(x))


# ------------------------------------------------------------------------------------------------------------------------ losses
def test_losses_are_zero_at_the_truth_and_follow_their_closed_forms():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 5))
    s = a @ a.T / 5 + np.eye(5)
    z = cc.estimation_losses(s, s)
    assert z["frobenius"] == pytest.approx(0, abs=1e-18) and z["stein"] == pytest.approx(0, abs=1e-12) and z["min_variance"] == pytest.approx(0, abs=1e-12)
    e = 2.0 * s                                                       # a scaled estimate
    l = cc.estimation_losses(e, s)
    assert l["frobenius"] == pytest.approx(1.0)                       # ||2S - S||^2 / ||S||^2
    assert l["stein"] == pytest.approx((0.5 * 5 - 5 * np.log(0.5) - 5) / 5)
    # the min-variance loss ignores the overall scale of the estimate (weights are scale free) apart from the trace identity: tr(E^-1 S E^-1)/tr(E^-1)^2 = tr(S^-1)^-1 for E = cS
    assert l["min_variance"] == pytest.approx(0.0, abs=1e-12)
    assert cc.estimation_losses(np.eye(5), s)["min_variance"] > 0 and cc.estimation_losses(np.eye(5), s)["stein"] > 0


def test_the_oracle_estimator_is_never_worse_than_the_sample_in_frobenius_loss():
    for seed in range(5):
        s = cc.simulate_factor_returns(80, 20, 3, seed)
        x, truth = s["returns"], s["true_cov"]
        sample_loss = float(np.sum((ca.sample_covariance_array(x) - truth) ** 2) / np.sum(truth ** 2))
        assert cc.oracle_frobenius(x, truth) <= sample_loss + 1e-12


# ------------------------------------------------------------------------------------------------------------------------ portfolio diagnostics
def test_gmv_weights_minimise_the_variance_and_the_long_only_version_is_feasible():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((6, 6))
    s = a @ a.T / 6 + 0.2 * np.eye(6)
    w = cc.gmv_weights(s)
    assert w.sum() == pytest.approx(1.0) and np.allclose(w, np.linalg.solve(s, np.ones(6)) / np.linalg.solve(s, np.ones(6)).sum())
    for _ in range(200):
        v = rng.standard_normal(6)
        v = v / v.sum()
        assert v @ s @ v >= w @ s @ w - 1e-12
    lo = cc.gmv_weights(s, long_only=True)
    assert (lo >= -1e-12).all() and lo.sum() == pytest.approx(1.0) and lo @ s @ lo >= w @ s @ w - 1e-9


def test_effective_bets_diversification_ratio_and_cvar_on_known_cases():
    n = 5
    assert cc.effective_number_of_bets(np.full(n, 1 / n), np.eye(n)) == pytest.approx(n)
    one = np.diag([100.0, 1, 1, 1, 1])
    p = np.array([100.0, 1, 1, 1, 1]) / 104.0                       # variance shares of the principal portfolios (the identity weights are the axes)
    assert cc.effective_number_of_bets(np.full(n, 1 / n), one) == pytest.approx(np.exp(-np.sum(p * np.log(p))))
    assert cc.effective_number_of_bets(np.eye(n)[0], np.eye(n)) == pytest.approx(1.0)
    assert cc.diversification_ratio(np.full(n, 1 / n), np.eye(n)) == pytest.approx(np.sqrt(n))
    c = np.full((n, n), 1.0)                                          # perfectly correlated: no diversification
    assert cc.diversification_ratio(np.full(n, 1 / n), c) == pytest.approx(1.0)
    loss = np.arange(1.0, 101.0)
    r = cc.cvar(loss, 0.95)
    assert r["cvar"] == pytest.approx(np.mean([100, 99, 98, 97, 96])) and r["n_tail"] == 5 and r["var"] == 96.0


def test_the_hac_interval_has_the_right_size_under_independence_and_serial_dependence():
    rng = np.random.default_rng(2)
    for rho in (0.0, 0.4):
        rej = 0
        for _ in range(300):
            e = rng.standard_normal(400)
            x = np.zeros(400)
            for i in range(1, 400):
                x[i] = rho * x[i - 1] + e[i]
            h = cc._hac_diff(x)
            rej += int(h["lower"] > 0 or h["upper"] < 0)
        from src.validation.sequential_sim import wilson

        _, lo, hi = wilson(rej, 300)
        assert lo <= 0.08 and hi < 0.2, (rho, rej)                   # the nominal 5% is approached; HAC is known to be a little liberal in short samples with strong dependence


# ------------------------------------------------------------------------------------------------------------------------ the catalogue
def test_every_registered_estimator_returns_a_symmetric_positive_definite_matrix_and_is_described(sim):
    x = sim["returns"][:300]
    for name in reg.names():
        if name == "dcc_garch":
            continue                                                  # slow: covered by its own test below
        est, chk = reg.estimate(name, x)
        assert est.cov.shape == (16, 16) and np.allclose(est.cov, est.cov.T) and np.linalg.eigvalsh(est.cov).min() > 0, name
        assert chk.psd and est.method == name
    assert all(d["assumptions"] and d["reference"] for d in reg.catalogue())
    assert set(reg.names("existing")) >= {"sample", "ewma", "lw_constant_correlation", "lw_identity", "pca_denoised", "factor_mp", "graphical_lasso", "dcc_garch"}


def test_the_wrapped_existing_estimators_are_the_platform_functions(sim):
    from src.portfolio import covariance as pc

    x = sim["returns"][:300]
    frame = pd.DataFrame(x, columns=[f"a{i}" for i in range(16)])
    assert np.allclose(reg.estimate("sample", x)[0].cov, pc.sample_covariance(frame, annualise=False).to_numpy())
    assert np.allclose(reg.estimate("lw_constant_correlation", x)[0].cov, pc.ledoit_wolf_shrinkage(frame, "constant_correlation", annualise=False)[0].to_numpy())
    assert np.allclose(reg.estimate("ewma", x, {"halflife": 40})[0].cov, pc.ewma_covariance(frame, 40, annualise=False).to_numpy())
    assert np.allclose(reg.estimate("pca_denoised", x)[0].cov, pc.pca_denoised_covariance(frame, annualise=False).to_numpy())


def test_dcc_garch_wrapper_gives_a_positive_definite_forecast():
    s = cc.simulate_factor_returns(500, 4, 1, seed=2, scale=0.01)
    est, chk = reg.estimate("dcc_garch", s["returns"], {"horizon": 10})
    assert chk.psd and est.info["persistence"] < 1.0001 and est.cov.shape == (4, 4)
    assert np.allclose(np.diag(est.cov) ** 0.5, np.sqrt(np.diag(np.cov(s["returns"].T))), rtol=0.5)


def test_estimates_are_point_in_time_seeded_and_validate_inputs(sim):
    x = sim["returns"]
    for name in ("poet", "mcd", "glasso_stable", "eigenvector_regularised", "nonlinear_shrinkage", "tyler", "dynamic_factor"):
        a, _ = reg.estimate(name, x[:300])
        y = x.copy()
        y[300:] = 123.0
        b, _ = reg.estimate(name, y[:300])
        assert np.array_equal(a.cov, b.cov), f"{name}: a function of the rows it is given"
        assert np.allclose(a.cov, reg.estimate(name, x[:300])[0].cov), f"{name}: reproducible"
    with pytest.raises(ValueError, match="unknown covariance method"):
        reg.estimate("nope", x)
    with pytest.raises(ValueError, match="needs at least 12 assets"):
        reg.estimate("nonlinear_shrinkage", x[:, :8])
    with pytest.raises(ValueError, match="more observations than assets"):
        reg.estimate("tyler", x[:10, :12])
    with pytest.raises(ValueError, match="no parameter"):
        reg.estimate("sample", x, {"foo": 1})
    with pytest.raises(ValueError, match="between"):
        reg.estimate("ewma", x, {"halflife": 0.1})
    with pytest.raises(ValueError, match="one of"):
        reg.estimate("poet", x, {"threshold": "weird"})
    df = reg.estimate_dataframe(pd.DataFrame(x[:300], columns=list("ABCDEFGHIJKLMNOP")), "rmt_clipping")
    assert list(df.index) == list("ABCDEFGHIJKLMNOP") and np.allclose(df, df.T) and np.linalg.eigvalsh(df).min() > 0


# ------------------------------------------------------------------------------------------------------------------------ the harness
METHODS = ["sample", "lw_constant_correlation", "rmt_clipping", "tyler"]


def _run(returns, **kw):
    return cc.compare_covariance_estimators(returns, METHODS, window=120, step=21, **kw)


def test_the_harness_is_point_in_time_the_decision_never_sees_its_holding_period(sim):
    x = sim["returns"]
    base = _run(x, perturb=0)
    cut = 600
    y = x.copy()
    y[cut:] = 7.0 * np.random.default_rng(0).standard_normal((len(x) - cut, 16)) * 0.01          # rewrite the future from row `cut`
    alt = _run(y, perturb=0)
    for m in METHODS:
        d0, d1 = base["series"][m]["dates"], alt["series"][m]["dates"]
        fv0, fv1 = np.array(base["series"][m]["forecast_vol"]), np.array(alt["series"][m]["forecast_vol"])
        rv0, rv1 = np.array(base["series"][m]["realised_vol"]), np.array(alt["series"][m]["realised_vol"])
        k_fc = [i for i, d in enumerate(d0) if d <= cut]                   # decisions at or before the cut use rows < d <= cut: their forecasts are untouched
        k_rl = [i for i, d in enumerate(d0) if d + 21 <= cut]              # whose holding period also ends before the cut: realised risk untouched too
        assert d0 == d1 and k_fc and k_rl
        assert np.array_equal(fv0[k_fc], fv1[k_fc]), f"{m}: forecast moved when only the future changed"
        assert np.array_equal(rv0[k_rl], rv1[k_rl])
        later = [i for i, d in enumerate(d0) if d >= cut + 1]
        assert not np.allclose(rv0[later], rv1[later]), "rewriting the holding period must change the realised risk"


def test_the_harness_reports_every_diagnostic_and_the_losses_against_the_truth(sim):
    out = _run(sim["returns"], true_cov=sim["true_cov"], perturb=2, data_kind="synthetic")
    assert out["data_kind"] == "synthetic" and out["baseline"] == "sample" and out["portfolio"].startswith("unconstrained") and out["n_dates"] > 40
    for m in METHODS:
        r = out["methods"][m]
        assert r["failed_dates"] == 0 and r["oos_vol_annualised"] > 0 and r["effective_bets"] >= 1 and r["diversification_ratio"] >= 0.9
        assert r["cvar95_daily"]["cvar"] >= r["cvar95_daily"]["var"] > 0 and r["condition_mean"] >= 1 and r["repair_rate"] == 0.0
        assert r["turnover_one_way"] is not None and 0 <= r["turnover_one_way"] < 2
        assert r["loss"]["frobenius"] > 0 and r["loss"]["vs_oracle"] >= 0.99 and r["sensitivity"]["dates"] >= 1 and r["sensitivity"]["weight_change_half_l1"] > 0
        assert set(r["log_calibration"]) == {"mean", "lower", "upper"} and r["calibration_ratio_mean"] > 0
    assert out["methods"]["lw_constant_correlation"]["loss"]["frobenius"] < out["methods"]["sample"]["loss"]["frobenius"], "shrinkage beats the sample at q = 0.13 on this factor model"
    assert out["methods"]["sample"]["calibration_ratio_mean"] > out["methods"]["rmt_clipping"]["calibration_ratio_mean"], "the sample GMV portfolio's risk is under-forecast more"
    pc = out["paired_vs_baseline"]
    assert set(pc) == {"lw_constant_correlation", "rmt_clipping", "tyler"}
    for m, h in pc.items():
        assert h["lags"] >= 1 and h["lower"] <= h["mean"] <= h["upper"] and 0 <= h["p_value_holm"] <= 1 and h["p_value_holm"] >= h["p_value"] - 1e-12
        assert h["interval_excludes_zero"] == (h["lower"] > 0 or h["upper"] < 0)
    assert pc["lw_constant_correlation"]["mean"] < 0 and pc["lw_constant_correlation"]["interval_excludes_zero"], "lower realised variance than the sample, with an interval that excludes zero (this simulated sample)"
    assert any("no superiority" in n for n in out["notes"])


def test_the_harness_is_reproducible_and_does_not_change_its_inputs(sim):
    x = sim["returns"].copy()
    a = _run(x, perturb=2, seed=5)
    b = _run(x, perturb=2, seed=5)
    assert a["methods"] == b["methods"] and a["paired_vs_baseline"] == b["paired_vs_baseline"]
    assert np.array_equal(x, sim["returns"])


def test_a_method_that_cannot_be_fitted_is_reported_not_hidden(sim):
    out = cc.compare_covariance_estimators(sim["returns"][:, :8], ["sample", "nonlinear_shrinkage", "poet"], window=120, step=21)
    r = out["methods"]["nonlinear_shrinkage"]
    assert r["n_dates"] == 0 and r["failed_dates"] == out["n_dates"] and "at least 12" in r["failure_reason"] and out["unfitted"] == ["nonlinear_shrinkage"]
    assert out["methods"]["sample"]["n_dates"] == out["n_dates"]
    assert "nonlinear_shrinkage" not in out["paired_vs_baseline"] and "poet" in out["paired_vs_baseline"]


def test_the_repair_of_a_bad_estimate_is_counted_in_the_harness(monkeypatch):
    from src.portfolio import cov_registry

    def bad(x, **p):
        s = np.cov(x.T)
        s[0, 1] = s[1, 0] = 3.0 * np.sqrt(s[0, 0] * s[1, 1])          # correlation 3: indefinite
        return ca.Estimate("bad", s, {})

    monkeypatch.setitem(cov_registry.SPECS, "bad", cov_registry.Spec("bad", "bad", "new", bad, ["x"], "x"))
    s = cc.simulate_factor_returns(400, 6, 1, 1)
    out = cc.compare_covariance_estimators(s["returns"], ["sample", "bad"], window=100, step=30)
    assert out["methods"]["bad"]["repair_rate"] == 1.0 and out["methods"]["bad"]["repair_size_mean"] > 0 and out["methods"]["sample"]["repair_rate"] == 0.0


def test_harness_input_validation(sim):
    x = sim["returns"]
    with pytest.raises(ValueError, match="unknown"):
        cc.compare_covariance_estimators(x, ["sample", "zzz"])
    with pytest.raises(ValueError, match="choose at least one"):
        cc.compare_covariance_estimators(x, [])
    with pytest.raises(ValueError, match="at least 3 decision dates"):
        cc.compare_covariance_estimators(x[:150], ["sample"], window=120, step=21)
    with pytest.raises(ValueError, match="window >= 40"):
        cc.compare_covariance_estimators(x, ["sample"], window=10)
    bad = x.copy()
    bad[5, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cc.compare_covariance_estimators(bad, ["sample"])
    out = cc.compare_covariance_estimators(pd.DataFrame(x[:500], columns=[f"c{i}" for i in range(16)]), ["sample", "rmt_clipping"], window=100, step=40, long_only=True)
    assert out["assets"][0] == "c0" and out["portfolio"].startswith("long-only")


# ------------------------------------------------------------------------------------------------------------------------ synthetic study
def test_the_synthetic_study_is_labelled_paired_reproducible_and_ranks_the_loss_sensibly():
    methods = ["sample", "lw_identity", "nonlinear_shrinkage", "rmt_clipping"]
    a = cc.synthetic_study(methods, n_assets=30, n_obs=90, n_rep=12, seed=1)
    b = cc.synthetic_study(methods, n_assets=30, n_obs=90, n_rep=12, seed=1)
    assert a["methods"] == b["methods"] and a["data_kind"] == "synthetic" and a["q"] == pytest.approx(1 / 3)
    m = a["methods"]
    assert m["nonlinear_shrinkage"]["frobenius"]["mean"] < m["sample"]["frobenius"]["mean"]
    iv = m["nonlinear_shrinkage"]["paired_vs_baseline"]["frobenius"]
    assert iv["upper"] < 0 and iv["n"] == 12, "paired difference to the sample: negative with an interval below zero"
    assert m["sample"]["min_variance"]["mean"] > m["nonlinear_shrinkage"]["min_variance"]["mean"]
    assert all(v["vs_oracle"]["mean"] >= 0.99 for v in m.values())
    with pytest.raises(ValueError):
        cc.synthetic_study(methods, n_rep=1)
    odd = cc.synthetic_study(["sample", "nonlinear_shrinkage"], n_assets=8, n_obs=60, n_rep=3)
    assert odd["methods"]["nonlinear_shrinkage"]["failed"] == 3 and "at least 12" in odd["methods"]["nonlinear_shrinkage"]["failure_reason"]
