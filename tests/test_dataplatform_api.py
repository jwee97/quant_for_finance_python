"""The data-platform routes: registry (no network), raw-store audit, quality on a dataset and on posted data, backend validation, the uncalibrated label on every surface."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from src.dataplatform.rawstore import RawStore
from src.webapp.api import ApiError
from tests.test_data_health import app  # noqa: F401  (the fixture builds an App over a temporary root)

ROOT = Path(__file__).resolve().parents[1]
D = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]
C = [100.0, 101.0, 100.5, 101.5, 102.0, 101.0]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_routes_are_mounted(app):  # noqa: F811
    assert "/api/dataplatform/registry" in app.extra_get and "/api/dataplatform/rawstore" in app.extra_get and "/api/dataplatform/quality" in app.extra_get
    assert "/api/dataplatform/quality" in app.extra_post


def test_registry_route_returns_every_row_with_licence_rights_origin_and_evidence_without_network(app):  # noqa: F811
    r = app.extra_get["/api/dataplatform/registry"]({"as_of": "2026-12-23"})
    from src.dataplatform import registry as R
    assert len(r["rows"]) == len(R.ROWS) and set(r["statuses"]) == set(R.STATUSES) and set(r["origins"]) == set(R.ORIGINS)
    row = next(x for x in r["rows"] if x["key"] == "fred/macro_series_csv")
    assert row["licence"]["verified"] and row["rights"]["redistribution"]["allowed"] is False and row["quarantined"] and row["origin"] == "historical"
    assert r["licence_summary"]["quarantined"] > 20 and any("not legal advice" in n for n in r["notes"])
    for bad in ("now", "garbage", "today"):
        with pytest.raises(ApiError):
            app.extra_get["/api/dataplatform/registry"]({"as_of": bad})


def test_rawstore_route_audits_a_store_under_the_user_folder(app):  # noqa: F811
    empty = app.extra_get["/api/dataplatform/rawstore"]({})["audit"]
    assert empty["ok"] and empty["objects"] == 0
    s = RawStore(app.root / "data" / "user" / "rawstore")
    rec = s.put(b"abc", provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23")
    assert app.extra_get["/api/dataplatform/rawstore"]({})["audit"]["objects"] == 1
    p = app.root / "data" / "user" / "rawstore" / "objects" / rec.sha256[:2] / rec.sha256
    p.chmod(0o644)
    p.write_bytes(b"abd")
    assert app.extra_get["/api/dataplatform/rawstore"]({})["audit"]["ok"] is False


def test_dataset_quality_reports_a_matrix_with_no_composite_score_and_one_series_in_full(app):  # noqa: F811
    r = app.extra_get["/api/dataplatform/quality"]({"dataset": "platform"})
    assert r["composite_score"] is None and r["legacy_quality_score_label"] == "uncalibrated heuristic" and set(r["matrix"]) == set(r["dimensions"]) and r["n_series"] > 0
    series = next(iter(app.extra_get["/api/health/report"]({"dataset": "platform"})["coverage"]))["series"]
    one = app.extra_get["/api/dataplatform/quality"]({"dataset": "platform", "series": series})["report"]
    assert one["series"] == series and len(one["checks"]) == 25 and one["composite_score"] is None
    with pytest.raises(ApiError):
        app.extra_get["/api/dataplatform/quality"]({"dataset": "nonsense"})
    with pytest.raises(ApiError):
        app.extra_get["/api/dataplatform/quality"]({"dataset": "platform", "series": "NOPE"})


def test_posted_quality_finds_a_planted_defect_and_labels_the_legacy_score(app):  # noqa: F811
    q = app.extra_post["/api/dataplatform/quality"]
    ok = q({"dates": D, "close": C, "as_of": "2024-01-10", "max_age_days": 5})
    assert ok["source_class"] == "user_provided" and not [c for c in ok["checks"] if c["applicable"] and c["n_flagged"]]
    assert ok["legacy_quality_score"]["label"] == "uncalibrated heuristic" and ok["composite_score"] is None
    bad = q({"dates": D + ["2024-01-09"], "close": C + [101.0], "volume": [1, 2, 3, -4, 5, 6, 7]})
    flagged = {c["check"] for c in bad["checks"] if c["applicable"] and c["n_flagged"]}
    assert {"negative_volume", "duplicate_timestamps"} <= flagged


@pytest.mark.parametrize("body", [
    {"dates": D, "close": C, "mystery": 1},
    {"dates": D, "close": C[:-1]},
    {"dates": D},
    {"dates": [20240102] * 6, "close": C},
    {"dates": ["now"] * 6, "close": C},
    {"dates": D, "close": [True] * 6},
    {"dates": D, "close": ["1"] * 6},
    {"dates": D, "close": [float("nan")] + C[1:]},
    {"dates": D, "close": C, "as_of": 20240110},
    {"dates": D, "close": C, "as_of": "today"},
    {"dates": D, "close": C, "asset_class": "bond"},
    {"dates": D, "close": C, "jump": True},
    {"dates": D, "close": C, "stale_run": 1},
    {"dates": D, "close": C, "max_age_days": -1},
    {"dates": D, "close": C, "calendar": "MARS"},
    {"dates": [], "close": []},
    {"dates": "2024-01-02", "close": C},
    {"dates": ["2024-01-02"] * 20001, "close": [1.0] * 20001},
    [],
])
def test_posted_quality_is_validated_by_the_backend(app, body):  # noqa: F811
    with pytest.raises(ApiError):
        app.extra_post["/api/dataplatform/quality"](body)


def test_a_missing_value_is_json_null_and_counted(app):  # noqa: F811
    r = app.extra_post["/api/dataplatform/quality"]({"dates": D, "close": [100.0, None, 101.0, 100.0, 99.0, 98.0]})
    assert next(c for c in r["checks"] if c["check"] == "missing_values")["n_flagged"] == 1
    json.dumps(r)


def test_every_surface_that_shows_the_legacy_score_labels_it(app):  # noqa: F811
    from src.webapp.datalayer_api import DataLayerApi

    r = DataLayerApi().quality({"dates": D, "close": C})
    blob = json.dumps(r)
    assert "uncalibrated heuristic" in blob and "not a calibrated measure" in blob
    js = (ROOT / "src" / "webapp" / "static" / "data_layer.js").read_text()
    assert "stated heuristic, not a calibrated measure" in js
    assert "uncalibrated heuristic" in (ROOT / "src" / "webapp" / "static" / "dataplatform.js").read_text()
    from src.research import datalayer as dl
    import pandas as pd
    assert dl.quality_score(pd.DataFrame({"close": C}, index=pd.to_datetime(D)), "x").as_dict()["label"] == "uncalibrated heuristic"


def test_an_empty_dataset_answers_with_an_empty_matrix_not_an_error(app):  # noqa: F811
    r = app.extra_get["/api/dataplatform/quality"]({"dataset": "market"})
    assert r["n_series"] == 0 and r["empty"] is True and r["composite_score"] is None
