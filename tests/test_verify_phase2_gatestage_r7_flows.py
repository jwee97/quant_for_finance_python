"""INDEPENDENT verification (gate stage round 7): internal workflows under a SYNTHETIC activation record (enforcement): at least 20 must NOT be refused. Temporary root only. NOT written by the implementer."""
from __future__ import annotations

import json

import pytest

from src.dataplatform import gate
from tests.test_verify_phase2_gatestage_r7_routes import live, tree, refused, _iso, app  # noqa: F401

FLOWS = [("GET", "/api/health/snapshots", None), ("GET", "/api/health/report?dataset=platform", None), ("GET", "/api/health/datasets", None), ("GET", "/api/health/capabilities", None), ("GET", "/api/storage/backups", None),
         ("GET", "/api/catalog", None), ("GET", "/api/docs", None), ("GET", "/api/jobs", None), ("GET", "/api/dataplatform/gate", None), ("GET", "/api/ml/catalog", None), ("GET", "/api/data/status", None),
         ("GET", "/api/health/readiness", None), ("GET", "/api/viz/catalog", None), ("GET", "/api/research/sessions", None), ("GET", "/api/inference/registry", None), ("GET", "/api/mathlib/catalog", None),
         ("POST", "/api/execsim/audit", {}), ("POST", "/api/fundlab/signals", {}), ("POST", "/api/optionslab/surface", {}), ("POST", "/api/systemic/measure", {}), ("POST", "/api/research/session/create", {}),
         ("POST", "/api/viz/render", {"builder": "ou_paths", "params": {}}), ("POST", "/api/viz/export", {"builder": "ou_paths", "params": {}, "format": "csv"}), ("POST", "/api/covariance/estimate", {}),
         ("POST", "/api/distribution/score", {}), ("POST", "/api/cash", {}), ("POST", "/api/exec", {}), ("POST", "/api/network/graph", {}), ("POST", "/api/microstructure/simulate", {}), ("POST", "/api/training/archive", {"id": "nope"}),
         ("POST", "/api/health/verify-backup", {"name": "quant-lab-backup-20200101-000000.zip"})]


@pytest.mark.parametrize("method,path,body", FLOWS)
def test_internal_flow_is_not_refused_under_enforcement(live, method, path, body):  # noqa: F811
    c, _a, _r = live
    st, b = c.call(method, path, body)
    assert not refused(st, b) and st < 500, (path, st, b[:150])


def test_the_simulated_figure_export_returns_a_csv_under_enforcement(live):  # noqa: F811
    c, _a, _r = live
    st, b = c.call("POST", "/api/viz/export", {"builder": "ou_paths", "params": {}, "format": "csv"})
    assert st == 200 and json.loads(b)["content"].count("\n") > 2


def test_backup_creation_is_refused_under_enforcement_by_design_and_listing_still_works(live):  # noqa: F811
    """Observation (a limit the owner must accept): under an activation record the local backup route is export-class (repository_bundling) and is refused with no resolver, so a user cannot make a local backup of data/user while enforced."""
    c, _a, _r = live
    assert refused(*c.call("POST", "/api/storage/backup", {}))
    assert not refused(*c.call("GET", "/api/storage/backups"))
