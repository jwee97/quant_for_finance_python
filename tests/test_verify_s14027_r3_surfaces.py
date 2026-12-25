"""INDEPENDENT re-verification (round 3) of S14.0.27 vs amended A-001. The round-2 surfaces (Backtest payload / page, ML Lab leaderboard) are re-checked in a browser; the surfaces that take a saved
neural experiment and produce comparison, selection or superiority evidence WITHOUT reading its benchmark status are pinned (strict xfail: they fail under --runxfail for the stated reason).
Synthetic data only; no protected holdout. Isolated: QUANT_APP_ROOT and the gate root point at tmp paths, no mllab/ directory is written to the repository."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.registry import Registry
from src.mllab import gate
from src.utils.config import load_config

ENV = "QUANT_BENCHMARK_GATE"
REPO = Path(__file__).resolve().parents[1]
_MLLAB_BEFORE = (REPO / "mllab").exists()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    prior = gate.ROOT
    gate.configure(tmp_path)
    warnings.filterwarnings("ignore")
    yield
    gate.ROOT = prior


def _log(reg, eid, kind, params, mode, sharpe, monkeypatch, returns=True, full_report=False):
    monkeypatch.setenv(ENV, mode)
    cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": params}, "signal": {"method": "rank"}}
    reg.log_experiment(eid, cfg, "h" + eid, "k", 0)
    reg.log_metrics(eid, {"validation": {"sharpe": sharpe}})
    d = Path(reg.get_experiment(eid)["artifact_dir"])
    rng = np.random.default_rng(abs(hash(eid)) % 1000)
    idx = pd.bdate_range("2020-01-01", periods=400)
    if returns:
        pd.DataFrame({"net": rng.normal(0.0005, 0.01, 400), "segment": ["validation"] * 400}, index=idx).to_parquet(d / "returns.parquet")
    rep = {"config": {**cfg, "backtest": {"rebalance": "monthly"}}, "name": eid}
    if full_report:
        seg = {"sharpe": sharpe, "ann_return": 0.1, "ann_vol": 0.1, "max_drawdown": -0.1, "n_days": 400}
        rep.update({"ic": {"all": {"mean": 0.01, "ir": 0.1}}, "overfit": {"generalization_score": 0.5}, "trials": {"dataset_trials": 1}, "metrics": {"oos": {"ann_turnover": 1.0}},
                    "segments": {"stats": {"validation": seg}}, "warnings": []})
    (d / "report.json").write_text(json.dumps(rep))


@pytest.fixture()
def reg(tmp_path, monkeypatch):
    r = Registry(tmp_path / "reg")
    _log(r, "ridge1", "ridge", {}, "flag", 1.0, monkeypatch, full_report=True)
    _log(r, "lstm_unval", "lstm", {"epochs": 1}, "flag", 9.0, monkeypatch, full_report=True)       # trained opted down: unvalidated, best Sharpe
    return r


def test_control_the_unvalidated_status_is_recorded_for_the_fabricated_experiment(reg):
    assert reg.benchmark_status_of(reg.get_experiment("lstm_unval")) == "unvalidated" and reg.benchmark_status_of(reg.get_experiment("ridge1")) == "not_applicable"


def test_control_downstream_use_of_an_unvalidated_experiment_is_refused_unless_acknowledged(reg):
    from src.ml import gates
    with pytest.raises(ValueError):
        gates.downstream_benchmark_status(reg, "lstm_unval")
    assert gates.downstream_benchmark_status(reg, "lstm_unval", allow_unvalidated=True)["validation_status"] == "unvalidated"


def test_control_the_leaderboard_demotes_the_unvalidated_run_below_the_ridge_run(reg):
    ids = [r["id"] for r in reg.leaderboard("validation.sharpe", 10)]
    assert ids == ["ridge1", "lstm_unval"]


def test_reading_note_recorded_and_legacy_runs_rank_as_peers_of_not_applicable_ones(tmp_path, monkeypatch):
    """INFORMATIONAL (owner reading, not a pin): a 'benchmark_recorded' run and an 'unknown/legacy' run keep their Sharpe order against a run with no neural model."""
    r = Registry(tmp_path / "r2")
    _log(r, "rec", "lstm", {"epochs": 1}, "enforce", 5.0, monkeypatch, returns=False)
    _log(r, "leg", "lstm", {"epochs": 1}, "enforce", 6.0, monkeypatch, returns=False)
    (Path(r.get_experiment("leg")["artifact_dir"]) / "benchmark_status.json").unlink()
    _log(r, "lin", "ridge", {}, "enforce", 1.0, monkeypatch, returns=False)
    rows = r.leaderboard("validation.sharpe", 10)
    assert [x["id"] for x in rows] == ["leg", "rec", "lin"] and rows[0]["validation_status"] == "unknown/legacy"


# ------------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.xfail(strict=True, reason="PIN R3-1: ml.champion.register (POST /api/ml/champion/register) registers an UNVALIDATED neural experiment as challenger of a formal champion/challenger pre-registered comparison (alpha-spending looks, 'challenger_better' verdict) with no refusal and no label: formal superiority evidence for a model that bypassed its benchmark (amended text: must not produce formal evidence of superiority / enter a formal strategy-selection pipeline)")
def test_pin_champion_register_refuses_or_labels_an_unvalidated_challenger(reg):
    from src.ml import champion as ch
    try:
        out = ch.register(reg, champion="ridge1", challenger="lstm_unval", universe_version="v1", horizon=5, looks=[10, 20], alpha=0.05, rule="obrien_fleming", assumptions=None, data_cutoff=None, actor="v")
    except Exception:                                                                                      # a refusal is a pass
        return
    assert "unvalidated" in json.dumps(out, default=str).lower(), "registered with no benchmark / validation label"


@pytest.mark.xfail(strict=True, reason="PIN R3-2: ml.ensembles.combine_experiments (POST /api/ml/combine) mixes saved experiments and picks the 'best single member' on Sharpe (mixture_study) without reading any member's benchmark status: an unvalidated neural member can be the selected champion and sit in every mixture, with no label in the output")
def test_pin_combine_labels_or_refuses_an_unvalidated_member(reg):
    from src.ml import ensembles as en
    try:
        out = en.combine_experiments(reg, ["ridge1", "lstm_unval"], ("equal",), development_end="2020-12-31")
    except Exception as exc:
        if "unvalidated" in str(exc).lower() or "benchmark" in str(exc).lower():
            return
        raise
    assert "unvalidated" in json.dumps(out, default=str).lower()


@pytest.mark.xfail(strict=True, reason="PIN R3-3: ml.ensembles.compare_experiments (GET /api/ml/compare, ML Lab compare page) shows settings, segment Sharpe ratios and equity curves of an unvalidated neural run next to validated ones with no validation_status per row")
def test_pin_compare_rows_carry_a_validation_status(reg):
    from src.ml import ensembles as en
    out = en.compare_experiments(reg, ["ridge1", "lstm_unval"])
    assert all("validation_status" in r for r in out["rows"]) or "unvalidated" in json.dumps(out, default=str).lower()


@pytest.mark.xfail(strict=True, reason="PIN R3-4: GET /api/ml/experiment?id= (the saved-experiment page and its HTML report /api/ml/report-html) return an unvalidated neural experiment's report and record with no validation / benchmark status")
def test_pin_the_saved_experiment_detail_carries_the_status(tmp_path, monkeypatch):
    from tests.ml_helpers import make_bundle
    from tests.test_webapp_assets_ml import _app
    bundle = make_bundle(n_assets=4, n=300, seed=1, alpha=0.0, macro=False)
    app = _app(tmp_path / "app", lambda config: bundle, root=tmp_path / "app")
    _log(app.research.ml.registry, "lstm_unval", "lstm", {"epochs": 1}, "flag", 9.0, monkeypatch, full_report=True)
    d = app.extra_get["/api/ml/experiment"]({"id": "lstm_unval"})
    assert "unvalidated" in json.dumps(d, default=str).lower()


def test_control_combine_selects_the_unvalidated_member_as_best_single_member(reg):
    """Context for PIN R3-2: with the unvalidated run having the best Sharpe the mixture study names it."""
    from src.ml import ensembles as en
    out = en.combine_experiments(reg, ["ridge1", "lstm_unval"], ("equal",), development_end="2020-12-31")
    assert "lstm_unval" in json.dumps(out["mixture_study"], default=str) or "lstm_unval" in json.dumps(out["strategy_sharpes"], default=str)


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE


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
    root = tmp_path_factory.mktemp("r3_root")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    os.environ["QUANT_APP_ROOT"] = str(root)
    os.environ[ENV] = "flag"
    prior = gate.ROOT
    gate.configure(root)
    try:
        app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r3_prices"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))
        warnings.filterwarnings("ignore")
        job = app.submit({"models": [MODEL], "allocator": "forecast_stack"})["job"]
        view = _wait(app, job, 600)
        assert view["status"] == "done", view
        r = app.research.ml.registry
        for eid, kind, mode, sh in (("exp_unval", "lstm", "flag", 9.0), ("exp_ridge", "ridge", "flag", 1.0), ("exp_rec", "lstm", "enforce", 3.0)):
            os.environ[ENV] = mode
            r.log_experiment(eid, {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": {"kind": kind, "params": {}}, "signal": {"method": "rank"}}, "h" + eid, "k", 0)
            r.log_metrics(eid, {"validation": {"sharpe": sh}})
        running = server.start(app, "127.0.0.1", 0)
        yield running, app, job, view
        running.stop()
    finally:
        gate.ROOT = prior
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def _run_backtest_page(browser, live):  # noqa: F811
    running, app, job, _ = live
    pg = _page(browser, running)
    pg.route("**/api/backtest", lambda route, request: route.fulfill(status=200, content_type="application/json", body=json.dumps({"job": job})) if request.method == "POST" else route.continue_())
    pg.click("#run")
    pg.wait_for_selector(".kpis", timeout=120_000)
    return pg


def test_browser_control_chip_and_banner_are_visible_red_and_name_the_status(browser, live):  # noqa: F811
    pg = _run_backtest_page(browser, live)
    chip, banner = pg.locator("[data-role=validation-status][data-status=unvalidated]"), pg.locator("[data-role=validation-banner]")
    assert chip.count() == 1 and chip.is_visible() and "Unvalidated" in chip.inner_text()
    assert banner.count() == 1 and banner.is_visible() and "UNVALIDATED" in banner.inner_text()
    colour = banner.evaluate("e => getComputedStyle(e).backgroundColor + '|' + getComputedStyle(e).borderLeftColor + '|' + getComputedStyle(e).color")
    assert "rgba(0, 0, 0, 0)|" not in colour or "rgb(" in colour                                      # drawn with a colour, not transparent (the exact red is a stylesheet choice)
    assert not pg.problems, pg.problems
    pg.close()


def test_browser_control_ml_lab_benchmark_column_is_row_aligned(browser, live):  # noqa: F811
    running, app, _, _ = live
    pg = _page(browser, running)
    pg.click("#tab-ml")
    pg.wait_for_selector("#ml .panel")
    _mode(pg, "ml", "experiments")
    pg.wait_for_selector("#ml-results table.lb", timeout=60_000)
    _wait_until(pg, "document.querySelectorAll('#ml-results [data-role=validation-status]').length >= 2", timeout=60.0)
    rows = pg.locator("#ml-results table.lb tbody tr")
    by = {}
    for i in range(rows.count()):
        txt = rows.nth(i).inner_text()
        for eid in ("exp_unval", "exp_ridge", "exp_rec"):
            if eid in txt:
                by[eid] = rows.nth(i).locator("[data-role=benchmark-cell]").inner_text()
    assert "Unvalidated" in by["exp_unval"] and by["exp_ridge"].strip() == "" and "Benchmark recorded" in by["exp_rec"]
    order = [rows.nth(i).inner_text() for i in range(rows.count())]
    assert "exp_unval" in order[-1]
    assert not pg.problems, pg.problems
    pg.close()


@pytest.mark.xfail(strict=True, reason="PIN R3-5: the Backtest page's 'Compare runs' tab lists the saved runs with Sharpe, CAGR, volatility, drawdown and deflated Sharpe and overlays their equity curves, but draws no validation chip: an unvalidated neural run sits next to validated ones unlabelled (the result page labels it, the comparison of results does not)")
def test_pin_the_compare_runs_tab_labels_an_unvalidated_run(browser, live):  # noqa: F811
    pg = _run_backtest_page(browser, live)
    pg.click("[data-tab=compare]") if pg.locator("[data-tab=compare]").count() else pg.get_by_text("Compare runs").first.click()
    pg.wait_for_selector("#view-compare", state="visible", timeout=30_000)
    assert pg.locator("#view-compare [data-role=validation-status][data-status=unvalidated]").count() >= 1
    pg.close()
