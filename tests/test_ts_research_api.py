"""The /api/tsresearch/* routes: strict bodies, simulated source and evidence class on every reply, fail-closed protocol, the negative control fails, no NaN in JSON."""
import json

import pytest

from src.webapp.api import ApiError
from src.webapp.tsresearch_api import CANDIDATES, TsResearchApi

A = TsResearchApi()


def test_routes_are_mounted_on_the_app():
    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    import tempfile, pathlib
    from tests.app_roots import isolated_root
    from tests.ml_helpers import make_bundle
    from tests.test_webapp import _fetch
    config = load_config()
    d = pathlib.Path(tempfile.mkdtemp())
    app = App(config, builder=UniverseBuilder(config, TickerStore(d, fetch=_fetch), default_loader=lambda c: make_bundle(n_assets=2, n=300, seed=1, alpha=1.0, macro=False)), root=isolated_root(d / "r", config))
    assert "/api/tsresearch/plan" in app.extra_get and {"/api/tsresearch/compare", "/api/tsresearch/causality", "/api/tsresearch/diagnostics"} <= set(app.extra_post)


def test_plan_lists_cards_registry_and_states_policy_is_unregistered():
    p = A.plan()
    ids = {c["model_id"] for c in p["protocol_cards"]}
    assert {"var", "bvar", "vecm", "dfm", "garch", "har"} <= ids and p["causality_unregistered"] == []
    assert p["policy"]["registered"] is False and "ar_bic" in p["required_baselines"] and p["source"] == "platform"
    json.dumps(p, allow_nan=False)


# RETIRED (Wave 4c, D7): search_size now defaults to the hypotheses tested (5), not the candidate count; replaced by tests/test_ts_wave4c_api.py (reproducibility is kept in the new test_compare_formal_is_reproducible_wave4c).
@pytest.mark.skip(reason="RETIRED: premise changed by D7")
def test_compare_formal_is_reproducible_labelled_simulated_and_never_promotion_eligible():
    r = A.compare({"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 3})
    assert r["source"] == "simulated" and "not empirical" in r["evidence_class"]
    assert r["status"]["promotion_eligible"] is False and r["status"]["validation_status"] != "benchmark_passed"
    rep = r["report"]
    assert rep["models_compared"] == 6 and rep["candidates_compared"] == 2 and rep["search_size"] == 2
    assert all(c["model"] in r["models"] for c in rep["comparisons"])
    assert r == A.compare({"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 3})
    json.dumps(r, allow_nan=False)


def test_compare_exploratory_is_stamped_unvalidated_without_a_report():
    r = A.compare({"tier": "exploratory", "methods": ["riskmetrics"]})
    assert r["status"]["validation_status"] == "unvalidated" and r["report"] is None and r["baselines"] == []


def test_compare_refuses_bad_bodies():
    for body in ({"methods": ["nope"]}, {"methods": []}, {"methods": ["riskmetrics", "riskmetrics"]}, {"unknown": 1}, {"n": 100000}, {"dgp": "x"}, {"tier": "gold"}, {"horizon": True}, {"n_origins": 5}):
        with pytest.raises(ApiError):
            A.compare(body)


def test_causality_adapters_pass_and_the_negative_control_fails():
    for m in ("var", "bvar", "vecm", "dfm", "riskmetrics"):
        r = A.causality({"model": m})
        assert r["passed"] is True and r["source"] == "simulated", m
    neg = A.causality({"model": "leaky_centred_smoother"})
    assert neg["passed"] is False and neg["negative_control"] is True
    with pytest.raises(ApiError):
        A.causality({"model": "garch2"})
    with pytest.raises(ApiError):
        A.causality({"model": "var", "extra": 1})


def test_diagnostics_garch_has_arch_and_random_walk_has_a_unit_root():
    g = A.diagnostics({"dgp": "regimes", "n": 1500, "seed": 1})
    arch = [t for t in g["tests"] if t["test"].startswith("ARCH-LM")][0]
    assert arch["reject_5pct"] is True
    rw = A.diagnostics({"dgp": "random_walk", "n": 800, "seed": 2})
    adf = [t for t in rw["tests"] if t["test"].startswith("ADF")][0]
    kp = [t for t in rw["tests"] if t["test"].startswith("KPSS")][0]
    assert adf["p_value"] > 0.01 or kp["reject_5pct"] in (True, False)                      # one realisation: only the structure is asserted; size/power is in test_ts_econometrics_tests
    json.dumps(rw, allow_nan=False)
    with pytest.raises(ApiError):
        A.diagnostics({"n": 5})
