"""S14.0.27 round 7: a benchmark ladder unlocks a network only for the data it was run on.

The ladder record carries a dataset identity (universe, price window, label, feature specification, panel fingerprint, per-asset price fingerprints). The rule (``mllab.gate.mismatches``): same horizon; a forward-return
target; the request's universe a subset of the ladder's; an explicit start / end inside the ladder's window; the price history of every requested asset over that window identical. A legacy record without an identity
never unlocks. Also: a ladder needs distinct models including naive and a linear baseline, a damaged line in the record files is skipped (and logged) and never raises, the override reason is capped, and the
status route survives damaged files. Real ladders throughout (``tests.gate_helpers.record_real_ladder``); jobs are stubbed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from src.mllab import gate as bg
from src.webapp.api import ApiError
from tests.gate_helpers import default_prices, record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

DS = {"horizon": 42, "target": "fwd_ret_42"}


def M(kind):
    return {"kind": kind, "params": {}}


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture()
def app(tmp_path, bundle, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    monkeypatch.setattr(a, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})
    return a


def train(app, **dataset):
    return app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": {**DS, **dataset}})


def refusal(app, **dataset) -> str:
    with pytest.raises(ApiError) as exc:
        train(app, **dataset)
    return str(exc.value)


# ------------------------------------------------------------------------------------------------------------------ the identity is recorded
def test_a_real_ladder_records_the_data_it_was_run_on(bundle, tmp_path):
    rec = record_real_ladder(tmp_path, (42,), prices=bundle.prices.iloc[:, :4])[0]
    ds = rec["dataset"]
    assert ds["universe"] == list(bundle.prices.columns[:4]) and ds["horizon"] == 42 and ds["target"] == "excess_ret_42"
    assert ds["start"] == str(bundle.prices.index[0].date()) and ds["end"] == str(bundle.prices.index[-1].date())
    assert len(ds["panel_hash"]) == 16 and set(ds["asset_hashes"]) == set(ds["universe"]) and ds["features"]


def test_the_ui_ladder_route_records_the_identity_of_the_platform_panel_and_that_ladder_unlocks_the_same_data(tmp_path, bundle, monkeypatch):
    from tests.test_mllab_api import post

    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    live = _app(tmp_path, lambda config: bundle, root=tmp_path)                                       # real jobs: the route runs the ladder on the platform panel
    post(live, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 21})
    rec = bg.find(live.root, 21)
    assert rec and rec["dataset"]["panel_hash"] and set(rec["dataset"]["asset_hashes"]) == set(bundle.prices.columns) and rec["dataset"]["start"] >= str(bundle.prices.index[0].date())
    monkeypatch.setattr(live, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})
    res = live.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": {"horizon": 21, "target": "fwd_ret_21"}})       # the ladder the UI recorded unlocks the default request on the same data
    assert res["training_run"]["benchmark_gate"]["status"] == "satisfied"
    assert refusal(live, horizon=21, target="fwd_vol_21").count("target:") == 1                       # and not a different label


# ------------------------------------------------------------------------------------------------------------------ the rule
def test_the_same_data_unlocks_a_subset_unlocks_and_the_status_names_the_ladder(app, bundle):
    record_real_ladder(app.root, (42,), prices=bundle.prices)
    assert train(app)["training_run"]["benchmark_gate"]["status"] == "satisfied"
    assert train(app, universe=["A01", "A02", "A03"])["training_run"]["benchmark_gate"]["status"] == "satisfied"            # a subset of the ladder's universe
    assert train(app, start="2016-01-04", end="2019-12-31")["training_run"]["benchmark_gate"]["status"] == "satisfied"      # inside the ladder's window
    assert train(app, target="excess_ret_42")["training_run"]["benchmark_gate"]["status"] == "satisfied"
    st = bg.status(app.root)
    assert st["ladders"][-1]["identity"]["n_assets"] == 9 and st["ladders"][-1]["identity"]["panel_hash"]


@pytest.mark.parametrize("dataset,word", [({"universe": ["A05", "A06", "A07", "A08"]}, "universe"), ({"start": "2013-01-01"}, "dates"), ({"end": "2030-01-01"}, "dates"), ({"target": "fwd_vol_42"}, "target"),
                                           ({"target": "direction_42"}, "target")])
def test_a_ladder_on_other_assets_dates_or_a_different_target_does_not_unlock_and_the_refusal_names_why(app, bundle, dataset, word):
    record_real_ladder(app.root, (42,), prices=bundle.prices.iloc[:, :3] if word == "universe" else bundle.prices)
    msg = refusal(app, **dataset)
    assert f"{word}:" in msg and "no benchmark ladder exists" in msg and "Linear versus nonlinear benchmarks" in msg
    ev = [e for e in bg.read_events(app.root) if e["status"] == "refused"]
    assert f"{word}:" in ev[-1]["reason"]


def test_a_wider_request_universe_than_the_ladders_is_refused_with_the_assets_named(app, bundle):
    record_real_ladder(app.root, (42,), prices=bundle.prices.iloc[:, :3])
    msg = refusal(app)                                                                               # the default universe is all nine assets
    assert "universe:" in msg and "6 requested asset(s)" in msg and "A03" in msg


def test_a_ladder_on_other_prices_under_the_same_tickers_is_refused_as_a_fingerprint_mismatch(app, bundle):
    other = make_bundle(n_assets=9, n=1600, seed=99, alpha=0.0, macro=False)                          # same tickers and dates, another price history
    assert list(other.prices.columns) == list(bundle.prices.columns) and other.prices.index.equals(bundle.prices.index)
    record_real_ladder(app.root, (42,), prices=other.prices)
    msg = refusal(app)
    assert "fingerprint:" in msg and "universe:" not in msg and "dates:" not in msg


def test_a_ladder_at_another_horizon_names_the_horizon(app, bundle):
    record_real_ladder(app.root, (5,), prices=bundle.prices)
    msg = refusal(app)
    assert "horizon:" in msg and "horizon 42" in msg and "[5]" in msg


def test_the_gate_checks_every_sub_request_of_a_comparison_on_its_own_data(app, bundle):
    record_real_ladder(app.root, (42,), prices=bundle.prices.iloc[:, :3])
    with pytest.raises(ApiError, match="universe:"):
        app.extra_post["/api/ml/compare-strategies"]({"models": [M("lstm"), M("ridge")], "dataset": DS})


def test_the_library_choke_point_compares_the_data_of_the_run(tmp_path, bundle, monkeypatch):
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    record_real_ladder(tmp_path, (42,), prices=bundle.prices.iloc[:, :3])
    cfg = {"model": M("lstm"), "dataset": {**DS, "universe": "etf"}}
    with pytest.raises(ValueError, match="universe:"):
        bg.guard(cfg, bundle.prices)
    record_real_ladder(tmp_path, (42,), prices=bundle.prices)
    assert bg.guard(cfg, bundle.prices) is None
    from src.ml.experiments import ExperimentError, run_experiment

    other = make_bundle(n_assets=9, n=1600, seed=98, alpha=0.0, macro=False)
    with pytest.raises(ExperimentError, match="fingerprint:"):
        run_experiment({"model": M("lstm"), "dataset": DS}, bundle=other, save=False)


def test_the_factory_backstop_needs_a_ladder_with_an_identity_at_any_horizon(tmp_path, monkeypatch):
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    bg.record_ladder(tmp_path, 5, ["naive", "ridge"], "ridge", [], "legacy")                          # legacy: no identity
    with pytest.raises(ValueError, match="identity"):
        bg.guard_model("lstm", {})
    record_real_ladder(tmp_path, (5,), prices=default_prices())
    assert bg.guard_model("lstm", {}) is None


# ------------------------------------------------------------------------------------------------------------------ legacy records
def test_a_legacy_record_without_an_identity_never_unlocks_but_flag_is_an_explicit_opt_in(app):
    bg.record_ladder(app.root, 42, ["naive", "ridge"], "ridge", [], "legacy")
    msg = refusal(app)
    assert "identity" in msg and "re-run the benchmark" in msg
    flagged = app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS, "benchmark_gate": "flag"})
    assert flagged["training_run"]["benchmark_gate"]["status"] == "missing" and "FLAGGED" in flagged["training_run"]["benchmark_gate"]["warning"]


# ------------------------------------------------------------------------------------------------------------------ D2: what a ladder is
@pytest.mark.parametrize("models", [["naive", "naive"], ["ridge", "ridge"], ["naive"], ["ridge", "lasso"], ["naive", "gbm"], "naive", None, [1, 2], ["naive", ["ridge"]]])
def test_a_record_that_is_not_a_ladder_does_not_unlock(app, bundle, models):
    rec = record_real_ladder(Path(app.root) / "scratch", (42,), prices=bundle.prices)[0]
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**rec, "models": models}) + "\n")
    with pytest.raises(ApiError):
        train(app)
    assert bg.find(app.root, 42) is None


def test_distinct_naive_plus_a_linear_baseline_is_a_ladder(app, bundle):
    rec = record_real_ladder(Path(app.root) / "scratch", (42,), prices=bundle.prices, models=("naive", "enet"))[0]
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec) + "\n")
    assert bg.find(app.root, 42) is not None


# ------------------------------------------------------------------------------------------------------------------ D3 / D4: damaged files
BAD = ["[1,2]", "\"x\"", "3", "null", "true", "{not json", json.dumps({"source": "platform", "horizon": 42, "models": 5}), json.dumps({"source": "platform", "horizon": 42, "models": None}),
       json.dumps({"source": "platform", "horizon": "42", "models": ["naive", "ridge"]}), json.dumps({"source": "platform", "horizon": [42], "models": ["naive", "ridge"]}),
       json.dumps({"source": "platform", "horizon": 42, "models": ["naive", "ridge"], "dataset": 5}), json.dumps({"source": "platform", "horizon": 42, "models": ["naive", "ridge"], "dataset": {"universe": 3}})]


@pytest.mark.parametrize("line", BAD)
def test_a_damaged_ladder_line_is_skipped_with_a_warning_and_a_valid_ladder_after_it_is_read(app, bundle, line, caplog):
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    good = record_real_ladder(Path(app.root) / "scratch", (42,), prices=bundle.prices)[0]
    p.write_text(line + "\n" + json.dumps(good) + "\n")
    with caplog.at_level(logging.WARNING, logger="src.mllab.gate"):
        assert bg.find(app.root, 42) is not None
        assert train(app)["training_run"]["benchmark_gate"]["status"] == "satisfied"
    if not line.lstrip().startswith("{\"source\""):
        assert any("line 1" in r.message and "skipped" in r.message for r in caplog.records), [r.message for r in caplog.records]


@pytest.mark.parametrize("line", BAD)
def test_a_damaged_ladder_line_alone_is_a_clean_refusal_not_a_crash(app, line):
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(line + "\n")
    with pytest.raises(ApiError):
        train(app)


def test_the_status_route_survives_damaged_ladder_and_event_files(app, bundle):
    d = Path(app.root) / "mllab"
    d.mkdir(parents=True, exist_ok=True)
    good = record_real_ladder(Path(app.root) / "scratch", (5,), prices=bundle.prices)[0]
    (d / "gate_events.jsonl").write_text("garbage\n{\"status\": \"refused\"}\n[1]\n{\"status\": [1, 2]}\n{\"status\": {\"a\": 1}}\n5\n")
    (d / "ladders.jsonl").write_text("garbage\n[1]\n" + json.dumps({"source": "platform", "horizon": "x", "models": 5}) + "\n" + json.dumps({"source": "platform", "horizon": 7, "models": ["naive", "ridge"], "dataset": 4}) + "\n" + json.dumps(good) + "\n")
    st = app.extra_get["/api/ml/benchmark-gate"]() if "/api/ml/benchmark-gate" in app.extra_get else bg.status(app.root)
    assert st["ladder_horizons"] == [5, 7] and st["event_counts"]["refused"] == 1
    assert bg.status(app.root)["event_counts"]["refused"] == 1


# ------------------------------------------------------------------------------------------------------------------ D5
def test_an_override_reason_is_capped_at_500_characters_everywhere(app):
    ok = "r" * bg.MAX_OVERRIDE
    assert bg.mode_from({"benchmark_gate": "off", "benchmark_override": ok})[1] == ok
    for n in (bg.MAX_OVERRIDE + 1, 5000, 100000):
        with pytest.raises(ValueError, match="at most 500"):
            bg.mode_from({"benchmark_gate": "off", "benchmark_override": "x" * n})
        with pytest.raises(ApiError, match="at most 500"):
            app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": DS, "benchmark_gate": "off", "benchmark_override": "x" * n})
    assert not (Path(app.root) / "mllab" / "gate_events.jsonl").exists() or all(len(json.dumps(e)) < 4000 for e in bg.read_events(app.root))


# ------------------------------------------------------------------------------------------------------------------ D6 / D7
def test_the_scenarios_generators_are_documented_as_outside_the_gate_and_the_status_says_so():
    root = Path(__file__).resolve().parents[1]
    for f in ("docs/alpha_ml_lab.md", "KNOWN_LIMITATIONS.md", "src/mllab/gate.py"):
        text = (root / f).read_text()
        assert all(w in text for w in ("wgan_gp", "factor_vae", "diffusion")), f
    assert "wgan_gp" in bg.status(Path("/nonexistent_gate_root"))["covers"]


def test_no_comment_still_says_the_gate_flags_by_default():
    root = Path(__file__).resolve().parents[1]
    assert "flagged by default" not in (root / "src" / "webapp" / "training_api.py").read_text()
