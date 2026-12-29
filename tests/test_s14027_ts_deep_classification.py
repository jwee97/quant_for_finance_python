"""S14.0.27 (A-001), round 7: classification of src/research/ts_deep.py (Wave 4 DeepForecaster, LSTM/GRU behind forecast.protocol.NetForecaster). Reading the code: it is reachable only as a registered NAME of the
causality harness (the HTTP route offers a fixed model list that excludes it: not reachable over HTTP); it reads no saved experiment, writes nothing to the registry and has no path to promotion or formal selection. It is therefore EXPLORATORY-ONLY, and these tests pin
that: its protocol card says exploratory, the route cannot run it, and no module of the promotion / governance / selection path can import it."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
THIS = "src/research/ts_deep.py"


def test_only_the_tsresearch_route_module_imports_ts_deep():
    pat = re.compile(r"(from\s+\.+(research|research\.ts_deep)\s+import\s+[^\n]*ts_deep|from\s+\S*ts_deep\s+import|import\s+\S*ts_deep|research\.ts_deep)")
    users = sorted(str(p.relative_to(REPO)) for d in ("src", "scripts") for p in (REPO / d).rglob("*.py") if p.name != "ts_deep.py" and pat.search(p.read_text(errors="replace")))
    assert users == ["src/webapp/tsresearch_api.py"], users


def test_no_promotion_governance_selection_or_registry_module_reaches_the_deep_forecaster():
    for pkg in ("src/ml", "src/ops", "src/experiment", "src/benchmarks"):
        for p in (REPO / pkg).rglob("*.py"):
            t = p.read_text(errors="replace")
            assert "ts_deep" not in t and "net_deep_lstm" not in t, p


def test_the_ts_deep_module_does_not_write_to_any_registry_or_claim_promotion():
    t = (REPO / THIS).read_text()
    assert not re.search(r"log_experiment|register_version|promote|Registry\(|to_parquet|write_text|promotion_eligible\s*[:=]\s*True", t)
    assert "UNVALIDATED" in t and "exploratory" in t.lower()


def test_the_protocol_card_of_the_net_adapter_says_exploratory_and_unvalidated():
    from src.forecast.protocol import NetForecaster
    from src.research import ts_deep

    spec = ts_deep.deep_net_forecaster().spec
    assert spec.evidence_class.startswith("mechanism (exploratory") and "UNVALIDATED" in NetForecaster.fails


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _default, _fetch

    warnings.filterwarnings("ignore")
    config = load_config()
    root = tmp_path_factory.mktemp("tsd")
    return App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("tsdpx"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))


def test_the_deep_model_is_not_offered_by_any_route_it_cannot_be_run_over_http(app):
    from src.webapp import tsresearch_api
    from src.webapp.api import ApiError

    assert "net_deep_lstm" not in tsresearch_api.CAUSAL_MODELS                                         # the causality route offers a fixed list; the deep net is only in the harness registry (a name)
    with pytest.raises(ApiError, match="model must be one of"):
        app.extra_post["/api/tsresearch/causality"]({"model": "net_deep_lstm", "seed": 0, "origin": 700})


def test_no_route_body_can_construct_the_deep_forecaster():
    t = (REPO / "src" / "webapp" / "tsresearch_api.py").read_text()
    assert "deep_net_forecaster" not in t and "DeepRNNRegressor" not in t and "NetForecaster(" not in t


def test_the_route_reads_no_saved_experiment_and_is_not_a_status_policy_reader():
    from src.webapp import status_policy as sp

    assert ("POST", "/api/tsresearch/causality") not in sp.ROUTES                                      # the whole-table scan (tests/test_s14027_fixer_round6.py) finds no experiment-store access here
