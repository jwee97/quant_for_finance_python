"""The Covariance research endpoints: validated requests, results that come from the computation, provenance labels, size caps, every reply JSON-safe."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe

warnings.filterwarnings("ignore")
P = "/api/covariance/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cov_api")
    bundle = make_bundle(n_assets=8, n=1600, seed=3, alpha=0.5, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body):
    return _safe(app.extra_post[P + name](body))


SIM = {"source": "simulated", "n_obs": 400, "n_assets": 16, "seed": 1}


def test_the_catalogue_lists_every_estimator_with_assumptions_and_references(app):
    cat = _safe(app.extra_get[P + "catalog"]({}))
    names = {e["name"] for e in cat["estimators"]}
    assert {"sample", "lw_constant_correlation", "nonlinear_shrinkage", "rie", "rmt_clipping", "poet", "tyler", "huber", "student_t", "mcd", "glasso_stable", "bayes_niw", "dynamic_factor", "dcc_garch", "graphical_lasso"} <= names
    assert all(e["assumptions"] and e["reference"] and e["family"] in ("existing", "new") for e in cat["estimators"])
    assert cat["limits"]["rows"] == 5000 and cat["sources"] == ["simulated", "platform", "user"] and len(cat["platform_tickers"]) == 8
    assert any("intraday" in n for n in cat["notes"])


def test_estimate_on_simulated_data_reports_spectra_checks_labels_and_the_truth(app):
    out = post(app, "estimate", {**SIM, "method": "nonlinear_shrinkage"})
    assert out["source"] == "simulated" and out["data_kind"] == "synthetic" and "SIMULATED" in out["source_description"] and out["family"] == "new"
    n = 16
    assert np.array(out["covariance"]).shape == (n, n) and np.array(out["correlation"]).shape == (n, n)
    sp = out["spectrum"]
    assert len(sp["sample"]) == n and len(sp["estimate"]) == n and sp["mp_upper"] > sp["mp_lower"] >= 0 and sp["sample"][0] >= sp["sample"][-1]
    assert out["check"]["psd"] and out["check"]["repaired"] is False and out["check"]["condition"] < out["check"]["condition_raw"] * 1.0001 + 1
    assert out["info"]["verified"] is True and out["loss_vs_truth"]["estimate"]["frobenius"] < out["loss_vs_truth"]["sample"]["frobenius"]
    assert out["assumptions"] and "Ledoit" in out["reference"] and out["units"] == "per day"


def test_estimate_every_method_runs_and_returns_a_positive_definite_matrix(app):
    for m in ("sample", "lw_constant_correlation", "rmt_clipping", "poet", "factor_informed", "tyler", "huber", "student_t", "bayes_niw", "dynamic_factor", "rie", "eigenvector_regularised", "mcd", "pca_denoised"):
        out = post(app, "estimate", {**SIM, "method": m})
        assert out["check"]["psd"] and np.linalg.eigvalsh(np.array(out["covariance"])).min() > 0, m
    out = post(app, "estimate", {**SIM, "method": "bayes_niw", "params": {"prior_obs": 40.0}})
    assert out["info"]["prior_weight"] == pytest.approx(40.0 / 440.0)
    out = post(app, "estimate", {**SIM, "method": "lw_constant_correlation"})
    assert 0.0 <= out["info"]["shrinkage_intensity"] <= 1.0


def test_estimate_on_the_platform_and_user_sources_and_provenance(app):
    out = post(app, "estimate", {"source": "platform", "method": "lw_identity", "tickers": [], "rows": 500})
    assert out["source"] == "platform" and out["data_kind"] == "historical" and out["n_assets"] == 8 and out["n_obs"] == 500 and "loss_vs_truth" not in out
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((120, 4)) * 0.01).tolist()
    out = post(app, "estimate", {"source": "user", "returns": x, "columns": ["a", "b", "c", "d"], "method": "sample"})
    assert out["source"] == "user_file" and out["assets"] == ["a", "b", "c", "d"] and out["data_kind"] == "user-supplied"
    wide = post(app, "estimate", {"source": "user", "returns": (rng.standard_normal((35, 38)) * 0.01).tolist(), "method": "rmt_clipping"})
    assert any("fewer rows than assets" in w for w in wide["warnings"]) and wide["check"]["psd"]


@pytest.mark.parametrize("body,needle", [
    ({"method": "nope"}, "unknown method"),
    ({"method": "sample", "bogus": 1}, "no setting 'bogus'"),
    ({"method": "sample", "source": "simulated", "n_obs": 10 ** 7}, "between"),
    ({"method": "sample", "source": "simulated", "n_assets": 500}, "between"),
    ({"method": "sample", "source": "platform", "tickers": ["ZZZZ"]}, "no bundled price file"),
    ({"method": "sample", "source": "user", "returns": [[1.0, 2.0]]}, "at least 30 rows"),
    ({"method": "sample", "source": "user", "returns": [[float("nan")] * 3] * 40}, "missing or infinite"),
    ({"method": "sample", "source": "user", "returns": "abc"}, "list of rows"),
    ({"method": "nonlinear_shrinkage", "source": "simulated", "n_assets": 8}, "at least 12"),
    ({"method": "bayes_niw", "source": "simulated", "params": {"prior_obs": -3}}, "between"),
    ({"method": "bayes_niw", "source": "simulated", "params": {"nonsense": 1}}, "no parameter"),
    ({"method": "sample", "source": "weird"}, "source must be"),
    ({"method": "tyler", "source": "user", "returns": (np.random.default_rng(0).standard_normal((35, 36)) * 0.01).tolist()}, "more observations"),
])
def test_invalid_estimate_requests_are_refused_with_the_reason(app, body, needle):
    with pytest.raises(ApiError, match=needle):
        app.extra_post[P + "estimate"](body)


def test_compare_gives_intervals_provenance_and_sensible_numbers(app):
    body = {**SIM, "n_obs": 1100, "methods": ["sample", "lw_constant_correlation", "rmt_clipping", "tyler"], "window": 150, "step": 21, "max_dates": 30, "perturb": 2}
    out = post(app, "compare", body)
    assert out["data_kind"] == "synthetic" and out["source"] == "simulated" and out["baseline"] == "sample" and out["n_dates"] == 30
    m = out["methods"]
    assert set(m) == {"sample", "lw_constant_correlation", "rmt_clipping", "tyler"} and all(r["n_dates"] == 30 and r["oos_vol_annualised"] > 0 for r in m.values())
    assert all("loss" in r and r["loss"]["frobenius"] > 0 and r["sensitivity"]["bootstrap"] == 2 for r in m.values())
    pc = out["paired_vs_baseline"]
    assert set(pc) == {"lw_constant_correlation", "rmt_clipping", "tyler"} and all("lower" in v and "p_value_holm" in v for v in pc.values())
    assert any("no superiority" in n for n in out["notes"]) and "series" in out and set(out["series"]) == set(m)


def test_compare_on_platform_data_is_labelled_historical_and_dates_are_calendar_dates(app):
    out = post(app, "compare", {"source": "platform", "methods": ["sample", "lw_constant_correlation"], "window": 200, "step": 42, "rows": 1000})
    assert out["data_kind"] == "historical" and out["source"] == "platform" and "loss" not in out["methods"]["sample"]
    d = out["series"]["sample"]["dates"][0]
    assert isinstance(d, str) and d[:2] == "20" or d[:2] == "19"


def test_compare_caps_and_failures_are_reported(app):
    with pytest.raises(ApiError, match="too long"):
        app.extra_post[P + "compare"]({**SIM, "n_obs": 3000, "methods": ["dcc_garch", "glasso_stable", "mcd", "poet"], "max_dates": 200, "step": 5})
    with pytest.raises(ApiError, match="decision dates"):
        app.extra_post[P + "compare"]({**SIM, "n_obs": 200, "methods": ["sample"], "window": 150})
    with pytest.raises(ApiError, match="list of 1 to 10"):
        app.extra_post[P + "compare"]({**SIM, "methods": []})
    out = post(app, "compare", {**SIM, "n_assets": 8, "n_obs": 700, "methods": ["sample", "nonlinear_shrinkage"], "window": 120, "max_dates": 10})
    assert out["unfitted"] == ["nonlinear_shrinkage"] and out["methods"]["nonlinear_shrinkage"]["failed_dates"] == 10 and "at least 12" in out["methods"]["nonlinear_shrinkage"]["failure_reason"]
    assert any("could not be fitted" in w for w in out["warnings"])


def test_study_is_labelled_synthetic_and_reproducible(app):
    body = {"methods": ["sample", "lw_identity", "nonlinear_shrinkage"], "n_assets": 20, "n_obs": 80, "n_rep": 6, "seed": 4}
    a, b = post(app, "study", body), post(app, "study", body)
    assert a == b and a["data_kind"] == "synthetic" and a["source"] == "simulated" and a["q"] == pytest.approx(0.25)
    assert set(a["methods"]) == set(body["methods"]) and a["methods"]["nonlinear_shrinkage"]["paired_vs_baseline"]["frobenius"]["n"] == 6
    with pytest.raises(ApiError, match="too long"):
        app.extra_post[P + "study"]({"methods": ["dcc_garch", "glasso_stable", "mcd"], "n_rep": 60})
    with pytest.raises(ApiError, match="tails"):
        app.extra_post[P + "study"]({"methods": ["sample"], "tails": "x"})


def test_geometry_gives_symmetric_distances_a_frechet_mean_and_a_geodesic(app):
    out = post(app, "geometry", {**SIM, "methods": ["sample", "lw_constant_correlation", "rmt_clipping"], "between": ["sample", "rmt_clipping"], "points": 5})
    d = np.array(out["affine_invariant_distance"])
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0, atol=1e-6) and d[0, 1] > 0
    assert out["frechet_mean_affine_invariant"]["converged"] and len(out["geodesic"]["logdet_geodesic"]) == 5
    g = np.array(out["geodesic"]["logdet_geodesic"])
    assert np.allclose(np.diff(g, 2), 0, atol=1e-8) and np.all(np.array(out["geodesic"]["logdet_chord"]) >= g - 1e-9)
    with pytest.raises(ApiError):
        app.extra_post[P + "geometry"]({**SIM, "methods": ["sample"]})
    with pytest.raises(ApiError, match="between"):
        app.extra_post[P + "geometry"]({**SIM, "methods": ["sample", "rmt_clipping"], "between": ["sample", "tyler"]})


def test_mixture_uses_the_probabilities_it_is_given_and_refuses_the_wrong_shape(app):
    rng = np.random.default_rng(0)
    t, n = 300, 4
    lab = (np.arange(t) // 75) % 2
    x = (rng.standard_normal((t, n)) * np.where(lab[:, None] == 0, 0.01, 0.03)).tolist()
    p = (np.eye(2)[lab] * 0.9 + 0.05).tolist()
    out = post(app, "mixture", {"source": "user", "returns": x, "probabilities": p, "kind": "log_euclidean"})
    assert out["source"] == "user_file" and np.array(out["covariance"]).shape == (n, n) and len(out["regime_covariances"]) == 2
    c0, c1 = np.array(out["regime_covariances"][0]), np.array(out["regime_covariances"][1])
    assert np.trace(c1) > 3 * np.trace(c0) and set(out["alternatives"]) == {"arithmetic", "log_euclidean", "affine_invariant"}
    with pytest.raises(ApiError, match="one row of regime probabilities"):
        app.extra_post[P + "mixture"]({"source": "user", "returns": x, "probabilities": p[:10]})
    with pytest.raises(ApiError):
        app.extra_post[P + "mixture"]({"source": "user", "returns": x, "probabilities": [[-1.0, 2.0]] * t})


def test_dependence_returns_rolling_tail_dependence_and_a_dynamic_copula_evaluation(app):
    out = post(app, "dependence", {"source": "platform", "tickers": [], "rows": 1500, "pair": None, "window": 400, "step": 126, "min_train": 700, "refit_every": 126})
    assert out["source"] == "platform" and len(out["pair"]) == 2 and len(out["rolling"]["lower_tail"]) >= 5
    assert all(0 <= v <= 1 for v in out["rolling"]["lower_tail"]) and "evaluation" in out and out["evaluation"]["n_oos"] > 300
    assert "dcc_student" in out["evaluation"]["models"] and len(out["dcc"]["rho"]) == len(out["dcc"]["dates"])
    short = post(app, "dependence", {"source": "platform", "rows": 500, "window": 200, "evaluate": True})
    assert "evaluation" not in short and any("too few" in w for w in short["warnings"])
    with pytest.raises(ApiError, match="pair must name"):
        app.extra_post[P + "dependence"]({"source": "platform", "pair": ["SPY", "ZZZ"]})


def test_realised_refuses_daily_data_and_recovers_the_truth_on_a_simulation(app):
    with pytest.raises(ApiError, match="intraday"):
        app.extra_post[P + "realised"]({"returns": (np.random.default_rng(0).standard_normal((20, 2)) * 0.01).tolist()})
    with pytest.raises(ApiError, match="kernel"):
        app.extra_post[P + "realised"]({"simulate": True, "kernel": "x"})
    out = post(app, "realised", {"simulate": True, "n": 23400, "n_days": 3, "noise_sd": 2e-4, "seed": 2})
    assert out["source"] == "simulated" and out["data_kind"] == "synthetic" and out["days"][0]["min_eigenvalue_kernel"] > 0
    dense = np.array(out["mean"]["realised_covariance_dense"])[0, 0]
    rk = np.array(out["mean"]["realised_kernel"])[0, 0]
    assert dense > 5 * 1e-4 and rk == pytest.approx(1e-4, rel=0.25), "the finest-grid realised variance is inflated by the noise; the kernel is not"
    assert any("no intraday data" in n for n in out["notes"])
    x = (np.random.default_rng(1).standard_normal((600, 2)) * 0.001).tolist()
    mine = post(app, "realised", {"returns": x})
    assert mine["source"] == "user_file" and mine["days"][0]["n_returns"] == 600


def test_every_reply_is_json_safe_and_requests_are_validated_strictly(app):
    for name, body in (("estimate", {**SIM, "method": "poet"}), ("study", {"methods": ["sample", "rie"], "n_rep": 3, "n_assets": 10, "n_obs": 60})):
        out = app.extra_post[P + name](body)
        json.dumps(out, allow_nan=False)
    for name in ("compare", "geometry", "dependence", "realised", "mixture", "study"):
        with pytest.raises(ApiError, match="no setting 'zzz'"):
            app.extra_post[P + name]({"zzz": 1})
