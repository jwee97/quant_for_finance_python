"""The hand-off table (GET /api/workspaces/handoffs) agrees with the receivers' real catalogues: every carried field exists in the receiving analysis with a compatible type and range, every sender and receiver is
a workspace of the overview, provenance words are the platform's, and the receivers that need a new backend field have it."""

from __future__ import annotations

import pytest

from src.webapp import workspaces_api as wa
from tests.test_pfe_api import P, app  # noqa: F401

PROVENANCE = {"simulated", "platform", "user_file", "mixed"}
SAMPLE = {"scenarios": "density_forecast", "density_model": "linear_qr", "horizon": 5, "source": "platform", "use_liquidity": True, "max_participation": 0.05, "use_borrow": True, "borrow_bps": 200.0, "use_margin": True,
          "margin_rate": 0.5, "margin_budget": 1.0, "mode": "mixture", "n_states": 2, "use_means": True, "tickers": "SPY, TLT", "mu_method": "external", "alpha_text": "SPY:1", "alpha_asof": "2020-01-01", "alpha_ic": 0.02,
          "alpha_origin": "historical", "alpha_ref": "abc"}


def test_every_hand_off_names_workspaces_of_the_overview_and_known_provenance():
    names = {w[0] for w in wa.WORKSPACES}
    ids = [h["id"] for h in wa.HANDOFFS]
    assert len(ids) == len(set(ids))
    for h in wa.HANDOFFS:
        assert h["from"] in names, h["id"]
        assert h["to"] in names or h["id"] == "observatory_to_workspace", h["id"]
        assert set(h["accepts"]) <= PROVENANCE | {"any"} and set(h["refuses"]) <= PROVENANCE and not set(h["accepts"]) & set(h["refuses"]), h["id"]
        if h["refuses"]:
            assert h["why_refused"], h["id"]


def test_the_portfolio_hand_offs_only_carry_fields_the_receiving_analysis_has(app):  # noqa: F811
    cat = app.extra_get[P + "catalog"]({})
    for h in wa.HANDOFFS:
        if h["to"] != "Portfolio Construction Lab":
            continue
        t = h.get("target") or {"tab": "construct"}
        kinds = {k["id"]: k for k in cat["tabs"][t["tab"]]}
        assert t.get("kind", "mean_variance") in kinds, h["id"]
        fields = {f["key"]: f for f in kinds[t.get("kind", "mean_variance")]["fields"]}
        for key in h["fields"]:
            assert key in fields, (h["id"], key)
            f = fields[key]
            val = SAMPLE.get(key)
            if f["type"] == "select" and val is not None:
                assert val in f["options"], (h["id"], key)
            if f["type"] in ("number", "int") and val is not None:
                assert f["lo"] <= val <= f["hi"], (h["id"], key)


def test_the_alpha_hand_offs_target_analyses_the_alpha_lab_has():
    from src.webapp import alpha_kinds_a, alpha_kinds_b
    kinds = {**alpha_kinds_a._kinds(), **alpha_kinds_b._kinds()} if hasattr(alpha_kinds_a, "_kinds") else None
    ids = {k.id: tab for tab, ks in (kinds or {}).items() for k in ks}
    for h in wa.HANDOFFS:
        if h["to"] == "Alpha Lab":
            assert ids and ids[h["target"]["kind"]] == h["target"]["tab"], h["id"]


def test_the_alpha_hand_off_is_refused_for_everything_but_platform_data():
    h = next(x for x in wa.HANDOFFS if x["id"] == "alpha_to_pfe")
    assert h["accepts"] == ["platform"] and {"simulated", "user_file", "mixed"} <= set(h["refuses"])


def test_the_distributional_and_regime_hand_offs_refuse_typed_numbers():
    for i in ("dist_to_pfe", "regime_to_pfe", "regime_to_alpha", "regime_to_alpha_adaptive"):
        h = next(x for x in wa.HANDOFFS if x["id"] == i)
        assert "user_file" in h["refuses"] and "user_file" not in h["accepts"], i


def test_the_mathlib_demo_uses_the_blas_governor_and_leaves_blas_restored():
    import inspect

    from src.mathlib import demo_extras
    from src.utils import threads
    src = inspect.getsource(demo_extras)
    assert "blas_serial" in src and "threadpool_limits(limits=1)" not in src
    out = demo_extras.confounding({"effect": 1.0, "conf": 1.0, "n": 400, "hidden": "observed", "seed": 0})
    assert out["source"] == "simulated" and threads._SerialBlas._count == 0 and threads._SerialBlas._shared is None
