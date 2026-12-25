"""S14.0.27 round-2 fixes: the unvalidated label on the Backtest payload / page and on the ML Lab leaderboard (API, CLI table payload and page). Synthetic data only. The unit tests run everywhere; the browser tests skip
without Playwright / Chromium and use the REAL backend result (a real deep_window backtest trained opted down) and real registry rows."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import pytest

from src.ml.registry import Registry
from src.ml.visualization import leaderboard_payload
from src.utils.config import load_config

ENV = "QUANT_BENCHMARK_GATE"


def _exp(reg, eid, kind, params, mode, monkeypatch, sharpe):
    monkeypatch.setenv(ENV, mode)
    cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": params}, "signal": {"method": "rank"}}
    reg.log_experiment(eid, cfg, "h" + eid, "k", 0)
    reg.log_metrics(eid, {"validation": {"sharpe": sharpe}})


# RETIRED (S14.0.27 round-3 fixer, Dec 25): premise superseded: owner reading Dec 24-25: ONE leaderboard order passed/not applicable > recorded > unknown/legacy > unvalidated. Re-baselined in tests/test_s14027_fixer_round3.py; the assertions are kept unedited as the record of the old premise.
@pytest.mark.skip(reason="RETIRED: owner reading Dec 24-25: ONE leaderboard order passed/not applicable > recorded > unknown/legacy > unvalidated; see tests/test_s14027_fixer_round3.py")
def test_the_registry_leaderboard_labels_and_demotes_unvalidated_experiments(tmp_path, monkeypatch):
    reg = Registry(tmp_path / "reg")
    _exp(reg, "unval", "lstm", {"epochs": 1}, "flag", monkeypatch, 9.0)                      # the best Sharpe, but trained opted down
    _exp(reg, "recorded", "lstm", {"epochs": 1}, "enforce", monkeypatch, 2.0)                # a ladder record exists
    _exp(reg, "plain", "ridge", {}, "flag", monkeypatch, 1.0)
    _exp(reg, "ens", "model_ensemble", {"members": "ridge,lstm[epochs=1]"}, "flag", monkeypatch, 5.0)
    _exp(reg, "legacy", "lstm", {"epochs": 1}, "enforce", monkeypatch, 3.0)
    (Path(reg.get_experiment("legacy")["artifact_dir"]) / "benchmark_status.json").unlink()                 # saved before the record existed
    rows = leaderboard_payload(reg.leaderboard("validation.sharpe", 50))
    by = {r["id"]: r["validation_status"] for r in rows}
    assert by == {"unval": "unvalidated", "recorded": "benchmark_recorded", "plain": "not_applicable", "ens": "unvalidated", "legacy": "unknown/legacy"}
    ids = [r["id"] for r in rows]
    assert ids[:3] == ["legacy", "recorded", "plain"] and set(ids[3:]) == {"unval", "ens"} and ids[3] == "unval"      # the unvalidated rows are last (Sharpe order within); legacy is labelled, not hidden, not validated
    assert reg.leaderboard("validation.sharpe", 2)[0]["id"] == "legacy"                                    # the limit applies after the demotion


def test_a_corrupt_benchmark_record_is_unvalidated(tmp_path, monkeypatch):
    reg = Registry(tmp_path / "reg")
    _exp(reg, "x", "lstm", {"epochs": 1}, "enforce", monkeypatch, 1.0)
    (Path(reg.get_experiment("x")["artifact_dir"]) / "benchmark_status.json").write_text("{not json")
    assert reg.leaderboard()[0]["validation_status"] == "unvalidated"


def test_the_ml_report_cli_prints_the_status_column(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from src.ml import cli as mlcli

    reg = Registry(tmp_path / "reg")
    _exp(reg, "unval", "lstm", {"epochs": 1}, "flag", monkeypatch, 9.0)
    rc = mlcli.cmd_report(SimpleNamespace(registry=str(tmp_path / "reg"), experiment=None, list=True, sort="validation.sharpe", limit=10), load_config())
    assert rc == 0 and "unvalidated" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------------------------ browser
sync_api = pytest.importorskip("playwright.sync_api")
from src.webapp import server  # noqa: E402
from src.webapp.api import App  # noqa: E402
from src.webapp.universe import TickerStore, UniverseBuilder  # noqa: E402
from tests.app_roots import isolated_root  # noqa: E402
from tests.test_webapp import _default, _fetch, _wait  # noqa: E402
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _mode, _page, _wait_until  # noqa: E402

MODEL = {"name": "deep_window", "params": {"kind": "fnn", "min_train": 504, "refit_every": 252, "max_epochs": 1, "patience": 1}}


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = tmp_path_factory.mktemp("s14027_root")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    os.environ["QUANT_APP_ROOT"] = str(root)
    os.environ[ENV] = "flag"                                                                              # the explicit opt-down: the network trains without a ladder
    try:
        app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("s14027_prices"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))
        warnings.filterwarnings("ignore")
        job = app.submit({"models": [MODEL], "allocator": "forecast_stack"})["job"]                       # a REAL backtest, trained here
        view = _wait(app, job, 600)
        assert view["status"] == "done", view
        reg = app.research.ml.registry
        for eid, kind, mode, sh in (("exp_unval", "lstm", "flag", 9.0), ("exp_ridge", "ridge", "flag", 1.0)):
            os.environ[ENV] = mode
            cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": {}}, "signal": {"method": "rank"}}
            reg.log_experiment(eid, cfg, "h" + eid, "k", 0)
            reg.log_metrics(eid, {"validation": {"sharpe": sh}})
        running = server.start(app, "127.0.0.1", 0)
        yield running, app, job, view
        running.stop()
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_the_backtest_payload_names_the_unvalidated_status_for_the_neural_form(live):
    _, _, _, view = live
    r = view["result"]
    assert r["validation_status"] == "unvalidated" and r["benchmark_validation"]["promotion_eligible"] is False and "UNVALIDATED" in r["validation_warning"]
    assert r["validation"]["validation_status"] == "unvalidated" and "deflated_sharpe_probability" in r["validation"]       # the existing fields are kept


def test_the_backtest_page_flags_the_unvalidated_result_visibly(browser, live):  # noqa: F811
    running, app, job, _ = live
    pg = _page(browser, running)
    pg.route("**/api/backtest", lambda route, request: route.fulfill(status=200, content_type="application/json", body=json.dumps({"job": job})) if request.method == "POST" else route.continue_())
    pg.click("#run")
    pg.wait_for_selector(".kpis", timeout=120_000)
    chip = pg.locator("[data-role=validation-status][data-status=unvalidated]")
    assert chip.count() == 1 and "Unvalidated" in chip.inner_text() and chip.is_visible()
    banner = pg.locator("[data-role=validation-banner]")
    assert banner.count() == 1 and "UNVALIDATED" in banner.inner_text() and banner.is_visible()
    assert not pg.problems, pg.problems
    pg.close()


def test_the_ml_leaderboard_shows_the_benchmark_status_and_ranks_unvalidated_last(browser, live):  # noqa: F811
    running, app, _, _ = live
    api = app.extra_get["/api/ml/experiments"]({})
    rows = api["data"]["rows"] if "data" in api else api["rows"]
    st = {r["id"]: r["validation_status"] for r in rows}
    assert st["exp_unval"] == "unvalidated" and st["exp_ridge"] == "not_applicable"
    assert [r["id"] for r in rows].index("exp_unval") > [r["id"] for r in rows].index("exp_ridge")       # Sharpe 9.0 but last
    pg = _page(browser, running)
    pg.click("#tab-ml")
    pg.wait_for_selector("#ml .panel")
    _mode(pg, "ml", "experiments")
    pg.wait_for_selector("#ml-results table.lb", timeout=60_000)
    _wait_until(pg, "document.querySelectorAll('#ml-results [data-role=validation-status]').length >= 1", timeout=60.0)
    chips = pg.locator("#ml-results [data-role=validation-status][data-status=unvalidated]")
    assert chips.count() == 1 and "Unvalidated" in chips.inner_text() and "Benchmark" in pg.locator("#ml-results table.lb thead").inner_text()
    assert pg.locator("#ml-results table.lb tbody tr").count() == 2
    assert "exp_ridge" in pg.locator("#ml-results table.lb tbody tr").nth(0).inner_text() and "exp_unval" in pg.locator("#ml-results table.lb tbody tr").nth(1).inner_text()      # the unvalidated row is last
    assert not pg.problems, pg.problems
    pg.close()
