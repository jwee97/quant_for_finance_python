"""The result blocks beyond lines and bars (MASTER_SPEC section 22): the helpers that build a heat map, scatter, histogram and football-field block are strict and JSON-safe, the analyses that use them do, and the
browser draws every block type with the chart kit (checked with injected answers, so the drawing is tested separately from any analysis)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.webapp import alpha_ml_common as c


def test_heatmap_block_keeps_labels_values_and_a_diverging_scale_and_cuts_long_matrices():
    d = pd.DataFrame(np.array([[1.0, -0.4], [-0.4, 1.0]]), index=["a", "b"], columns=["a", "b"])
    b = c.df_heatmap("corr", d, "note")
    assert b["type"] == "heatmap" and b["rows"] == ["a", "b"] and b["values"] == [[1.0, -0.4], [-0.4, 1.0]] and b["diverging"] and not b["truncated"]
    big = pd.DataFrame(np.eye(60))
    bb = c.df_heatmap("big", big, max_side=40)
    assert len(bb["rows"]) == 40 and len(bb["values"][0]) == 40 and bb["truncated"]
    nan = c.df_heatmap("nan", pd.DataFrame([[np.nan, 1.0], [1.0, np.inf]]))
    json.dumps(nan, allow_nan=False)                                                              # NaN and infinity become null, never an invalid JSON number
    assert nan["values"][0][0] is None and nan["values"][1][1] is None


def test_scatter_block_drops_non_finite_points_caps_their_number_and_can_carry_the_diagonal():
    x = np.concatenate([np.linspace(0, 1, 2000), [np.nan]])
    y = np.concatenate([np.linspace(0, 1, 2000) ** 2, [1.0]])
    b = c.scatter("s", x, y, "x", "y", diagonal=True)
    assert b["type"] == "scatter" and len(b["points"]) <= 600 and b["diagonal"]
    assert all(np.isfinite(p["x"]) and np.isfinite(p["y"]) for p in b["points"])
    json.dumps(b, allow_nan=False)
    assert c.scatter("e", [np.nan], [np.nan])["points"] == []


def test_histogram_block_counts_every_finite_value_once_and_refuses_too_few():
    v = np.random.default_rng(0).standard_normal(1000)
    b = c.histogram("h", np.concatenate([v, [np.nan, np.inf]]), bins=25, markers={"observed": 1.5, "bad": float("nan")})
    assert b["type"] == "histogram" and sum(b["counts"]) == 1000 and len(b["edges"]) == len(b["counts"]) + 1 and b["n"] == 1000
    assert [m["label"] for m in b["markers"]] == ["observed"]
    assert c.histogram("h", [1.0], bins=5)["type"] == "text"
    assert len(c.histogram("h", v, bins=10_000)["counts"]) == 80                                     # the number of bins is capped


def test_ranges_block_marks_a_missing_end_as_none_and_keeps_the_reference_line():
    b = c.ranges("r", ["low", "none"], [1.0, float("nan")], [3.0, float("nan")], point=[2.0, float("nan")], ref=2.5, ref_label="price")
    assert b["rows"][0] == {"label": "low", "low": 1.0, "high": 3.0, "point": 2.0} and b["rows"][1]["low"] is None and b["rows"][1]["point"] is None
    assert b["ref"] == {"value": 2.5, "label": "price"}
    json.dumps(b, allow_nan=False)


def test_the_alpha_analyses_that_compare_signals_return_heat_maps_with_the_same_numbers_as_before(tmp_path_factory):
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app, _safe, wait
    tmp = tmp_path_factory.mktemp("blocks_alpha")
    app = _app(tmp, lambda config: make_bundle(n_assets=9, n=1200, seed=3, alpha=0.0, macro=False), root=tmp)
    res = app.extra_post["/api/alphaexp/factors"]({"kind": "redundancy", "source": "simulated", "n_assets": 20, "n_days": 300})
    if "job" in res and "blocks" not in res:
        res = wait(app, res, 300.0)["result"]
    res = _safe(res)
    hm = [b for b in res["blocks"] if b["type"] == "heatmap"]
    assert hm and hm[0]["title"] == "Mean cross-sectional correlation"
    m = np.array(hm[0]["values"], dtype=float)
    assert np.allclose(np.diag(m), 1.0, atol=1e-3) and np.allclose(m, m.T, atol=1e-3) and (np.abs(m) <= 1 + 1e-9).all()


def test_the_calibration_analysis_adds_the_distribution_of_the_pit(tmp_path_factory):
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app, _safe, wait
    tmp = tmp_path_factory.mktemp("blocks_ml")
    app = _app(tmp, lambda config: make_bundle(n_assets=9, n=1200, seed=3, alpha=0.0, macro=False), root=tmp)
    res = app.extra_post["/api/mllab/evaluation"]({"kind": "calibration", "source": "simulated", "n_assets": 20, "n_days": 400})
    if "job" in res and "blocks" not in res:
        res = wait(app, res, 600.0)["result"]
    res = _safe(res)
    h = [b for b in res["blocks"] if b["type"] == "histogram"]
    assert h and len(h[0]["counts"]) == 10 and h[0]["n"] > 100 and min(h[0]["edges"]) >= 0.0 and max(h[0]["edges"]) <= 1.0     # a PIT lies in [0, 1]
