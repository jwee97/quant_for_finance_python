"""Round-3 independent verification of S14.0.08 (shift.block_plan and its size-control warning), S14.0.27 (the neural benchmark gate at every choke point, the operator floor, the event log) and S14.0.26
(docs). The expected side never uses the fixer's helpers: phi is recomputed by explicit loops, bypasses are tried through the real /api routes with job submission stubbed (no network is trained; no protected segment,
saved experiment or holdout is read: the app is built on a synthetic bundle in a temporary root)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.mllab import core as cm
from src.mllab import gate as bg
from src.mllab import shift as sh
from src.webapp import ml_kinds_a
from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------------------------ S14.0.08: block_plan
def _phi_independent(X: pd.DataFrame) -> float:
    """Mean lag-1 autocorrelation of the per-asset feature series (>= 10 usable pairs, non-constant), clipped to [0, 0.995], by explicit loops."""
    rs = []
    for c in X.columns:
        for a in X.index.get_level_values(1).unique():
            v = X[c].xs(a, level=1).sort_index().to_numpy(float)
            u, w = v[:-1], v[1:]
            ok = np.isfinite(u) & np.isfinite(w)
            if ok.sum() >= 10 and u[ok].std() > 0 and w[ok].std() > 0:
                rs.append(np.corrcoef(u[ok], w[ok])[0, 1])
    return float(np.clip(np.mean(rs), 0.0, 0.995)) if rs else 0.0


@pytest.mark.parametrize("phi,n_days", [(0.0, 300), (0.5, 300), (0.9, 300), (0.97, 300), (0.99, 300), (0.9, 800), (0.99, 1200)])
def test_block_plan_equals_an_independent_recomputation(phi, n_days):
    p = cm.simulate_panel(15, n_days, 3, 0, "null", phi_x=phi, seed=5)
    di = p.X.index.get_level_values(0)
    cut = p.dates[int(0.6 * len(p.dates))]
    ref, new = p.X[di < cut], p.X[di >= cut]
    plan = sh.block_plan(ref, new)
    pooled = pd.concat([ref, new]).sort_index()
    ph = _phi_independent(pooled)
    needed = math.ceil(2.0 / (1.0 - ph))
    used = max(1, min(needed, n_days // 7))
    assert plan["phi"] == pytest.approx(ph, abs=1e-9) and plan["block_needed"] == needed and plan["block"] == used
    assert plan["size_controlled"] == (used >= 0.75 * needed)
    assert plan["n_blocks_reference"] == math.ceil(ref.index.get_level_values(0).nunique() / used) and plan["n_blocks_recent"] == math.ceil(new.index.get_level_values(0).nunique() / used)
    assert ("warning" in plan) == (not plan["size_controlled"])
    if not plan["size_controlled"]:
        assert "NOT size-controlled" in plan["warning"] and "per-feature KS" in plan["warning"]


def test_an_explicit_block_is_judged_by_the_same_rule_and_validated():
    p = cm.simulate_panel(15, 300, 3, 0, "null", phi_x=0.9, seed=2)
    di = p.X.index.get_level_values(0)
    ref, new = p.X[di < p.dates[180]], p.X[di >= p.dates[180]]
    assert sh.block_plan(ref, new, 5)["size_controlled"] is False and sh.block_plan(ref, new, 5)["block"] == 5
    assert sh.block_plan(ref, new, 40)["size_controlled"] is True
    with pytest.raises(ValueError):
        sh.block_plan(ref, new, 0)


def test_joint_tests_fold_count_is_limited_by_the_number_of_blocks_and_distinct_arrangements_are_reported():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((60, 2)), rng.standard_normal((40, 2))
    ga, gb = np.repeat(np.arange(3), 20), np.repeat(np.arange(3, 5), 20)            # 3 + 2 blocks: fewer than the default 4 folds
    r = sh.c2st(A, B, "logistic", 4, 20, seed=0, groups=(ga, gb))
    assert r["n_blocks"] == 5 and r["distinct_arrangements"] == math.comb(5, 3) == 10 and 0 < r["p_value"] <= 1
    assert sh.mmd_test(A, B, 20, seed=0, groups=(ga, gb))["distinct_arrangements"] == 10
    assert r["p_value"] >= 1.0 / 11 - 1e-12                                          # with 10 arrangements nothing finer than ~1/10 is reachable, never reported as 0


def test_the_page_carries_phi_block_used_and_needed_blocks_and_the_warning_when_not_controlled(monkeypatch):
    """Through the real route and the kind's runner: a phi 0.99 panel on 300 dates must come back flagged, with the warning in the payload and the reading withheld."""
    bundle = make_bundle(n_assets=9, n=900, seed=3, alpha=0.0, macro=False)
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    app = _app(tmp, lambda c: bundle, root=tmp)
    fake = cm.simulate_panel(20, 300, 4, 0, "null", phi_x=0.99, seed=1)
    fake.features_info = {"description": "SIMULATED test panel"}
    monkeypatch.setattr(ml_kinds_a, "make_panel", lambda app_, p, **over: fake)
    monkeypatch.setattr(app, "submit_task", lambda label, work, kind="task", lane="compute": {"__sync": work(lambda m: None)})                      # run the job inline
    body = {"kind": "shift_detection", "n_perm": 20, "n_assets": 20, "n_days": 300, "n_features": 4}

    def run(b):
        r = app.extra_post["/api/mllab/transfer"](b)
        return _safe(r["__sync"] if "__sync" in r else r)
    res = run(body)
    kv = next(b for b in res["blocks"] if b["type"] == "kv" and b["title"].startswith("Block permutation"))
    items = {k: v for k, v in kv["items"]}
    assert items["size controlled"] == "no" and items["feature persistence phi"] > 0.9 and items["block length needed dates"] > items["block length dates"]
    assert "blocks reference" in items and "blocks recent" in items and "distinct block arrangements" in items
    assert res["warnings"] and "NOT size-controlled" in res["warnings"][0] and res["reading"].startswith("NOT SIZE-CONTROLLED")
    fake2 = cm.simulate_panel(20, 300, 4, 0, "null", phi_x=0.5, seed=1)
    fake2.features_info = {"description": "SIMULATED test panel"}
    monkeypatch.setattr(ml_kinds_a, "make_panel", lambda app_, p, **over: fake2)
    ok = run(body)
    assert not ok["warnings"] and not ok["reading"].startswith("NOT SIZE")
    assert next(b for b in ok["blocks"] if b["type"] == "kv" and b["title"].startswith("Block permutation"))["items"]


def test_short_panels_run_or_are_refused_clearly_and_flag_when_blocks_are_too_few():
    for n_days in (60, 120, 200, 250):
        p = cm.simulate_panel(15, n_days, 4, 0, "null", phi_x=0.9, seed=3)
        try:
            r = sh.detect_shift(p, 0.6, 20, 0)
        except ValueError as e:
            assert "block" in str(e) or "at least" in str(e) or "dates" in str(e), (n_days, str(e))
            continue
        assert r["block_plan"]["n_blocks_reference"] >= 2 and 0 < r["c2st"]["p_value"] <= 1 and 0 < r["mmd"]["p_value"] <= 1


# ------------------------------------------------------------------------------------------------------------------ S14.0.27: the gate
@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture()
def app(tmp_path, bundle, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    monkeypatch.setattr(a, "submit_task", lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label})
    return a


DS = {"horizon": 42, "target": "fwd_ret_42"}


def M(kind, **params):
    return {"kind": kind, "params": params}


def _post(app, path, body):
    return app.extra_post[path](body)


def test_neural_kinds_cover_the_deep_graph_and_autoencoder_models():
    assert {"lstm", "gru", "tcn", "patchtst", "nbeats", "nhits", "itransformer", "dlinear", "tft", "autoencoder", "vae", "gcn", "gat", "ae"} <= bg.neural_kinds()
    assert not ({"ridge", "gbm", "forest", "naive", "mlp"} & bg.neural_kinds())


@pytest.mark.parametrize("kind", ["lstm", "gru", "tcn", "patchtst", "nbeats", "nhits", "itransformer", "dlinear", "tft", "autoencoder", "vae", "gcn", "gat"])
@pytest.mark.parametrize("extra", [{}, {"checkpointing": False}])
def test_the_four_formerly_pinned_bypasses_are_closed_on_train(app, kind, extra):
    with pytest.raises(ApiError, match="benchmark"):
        _post(app, "/api/ml/train", {"model": M(kind), "dataset": DS, "benchmark_gate": "enforce", **extra})


@pytest.mark.parametrize("path,body", [
    ("/api/ml/tune", {"model": M("lstm"), "dataset": DS, "n_trials": 4}),
    ("/api/ml/features/study", {"model": M("gcn"), "dataset": DS}),
    ("/api/ml/simulate", {"model": M("lstm"), "dataset": DS}),
    ("/api/ml/evaluation-plan", {"candidates": [{"model": M("lstm"), "dataset": DS}]}),
    ("/api/ml/compare-strategies", {"models": [M("lstm"), M("ridge")], "dataset": DS}),
])
def test_the_other_routes_refuse_a_neural_model_under_the_operators_enforce_floor(app, monkeypatch, path, body):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="benchmark"):
        _post(app, path, body)


def test_an_operator_floor_cannot_be_lowered_by_flag_off_or_an_invalid_value(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    for body in ({"benchmark_gate": "flag"}, {"benchmark_gate": "off", "benchmark_override": "my reason"}):
        with pytest.raises(ApiError, match="cannot lower"):
            _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, **body})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "off")
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "sometimes")
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})


def test_after_a_matching_platform_ladder_the_floor_is_satisfied_everywhere_including_the_library_guard(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    ds21 = {"horizon": 21, "target": "fwd_ret_21"}
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": ds21})
    from src.ml.config import experiment_config
    cfg = experiment_config({"model": M("lstm"), "dataset": ds21})
    with pytest.raises(ValueError, match="operator requires"):
        bg.guard(cfg)
    bg.record_ladder(app.root, 21, ["naive", "ridge"], "ridge", [], "r3")                  # the lab route writes exactly this record (verified in round 2)
    out = _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": ds21})
    assert out["training_run"]["benchmark_gate"]["status"] == "satisfied"
    assert bg.guard(cfg) is None
    with pytest.raises(ValueError):
        bg.guard(experiment_config({"model": M("lstm"), "dataset": {"horizon": 5, "target": "fwd_ret_5"}}))     # a ladder at ANOTHER horizon does not satisfy it


def test_direct_run_experiment_refuses_a_neural_model_under_the_floor_before_any_training(app, bundle, monkeypatch):
    from src.ml.experiments import ExperimentError, run_experiment
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    for kind in ("lstm", "gcn", "gat", "vae"):
        with pytest.raises(ExperimentError, match="operator requires"):
            run_experiment({"model": M(kind), "dataset": DS}, bundle=bundle, config=app.config, save=False)


def test_search_and_null_controls_cannot_train_neural_trials_under_the_floor(tmp_path, bundle, monkeypatch):
    """The routes accept the request (the base model is not neural) but every neural trial is refused by the library guard: nothing is trained."""
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    r = a.extra_post["/api/ml/search"]({"kinds": ["lstm", "gcn"], "n_random": 2, "n_bayes": 0, "generations": 0, "dataset": DS})
    job = wait(a, r, 300)
    assert job["status"] == "done"
    trials = job["result"]["trials"]
    assert trials and all("operator requires a benchmark ladder" in str(t.get("error") or t.get("status") or t) for t in trials), trials[:2]


def test_resume_goes_through_the_same_gated_route(app, monkeypatch):
    flagged = _post(app, "/api/ml/train", {"model": M("gru"), "dataset": DS, "run_id": "r3-resume"})
    assert flagged["training_run"]["benchmark_gate"]["status"] == "missing"
    (Path(flagged["training_run"]["dir"]) / "metrics.jsonl").write_text("")                    # make the (never trained) run listable, as a stopped fit would be
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    for mode in ("restart", "resume", "warm"):
        with pytest.raises(ApiError, match="benchmark|cannot lower"):
            app.extra_post["/api/training/resume"]({"id": "r3-resume", "mode": mode})


def test_every_neural_build_through_the_api_leaves_an_event_with_route_mode_and_status(app):
    app_root = Path(app.root)
    _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "run_id": "r3-ev"})
    _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "checkpointing": False})
    _post(app, "/api/ml/train", {"model": M("gcn"), "dataset": DS})
    _post(app, "/api/ml/tune", {"model": M("lstm"), "dataset": DS, "n_trials": 4})
    _post(app, "/api/ml/train", {"model": M("ridge"), "dataset": DS})
    rows = [json.loads(x) for x in (app_root / "mllab" / "gate_events.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds.count("lstm") >= 3 and "gcn" in kinds and "ridge" not in kinds, kinds
    assert all(r["mode"] == "flag" and r["status"] == "missing" and r["horizon"] == 42 and r["at"] for r in rows)
    assert {r["route"] for r in rows} >= {"ml:_overrides", "/api/ml/train"}


def test_flag_default_is_visible_on_the_response_and_the_saved_request_of_a_checkpointed_train(app):
    res = _post(app, "/api/ml/train", {"model": M("tcn"), "dataset": DS, "run_id": "r3-vis"})
    g = res["training_run"]["benchmark_gate"]
    assert g["status"] == "missing" and "FLAGGED" in g["warning"]
    assert json.loads((Path(res["training_run"]["dir"]) / "request.json").read_text())["benchmark_gate"]["status"] == "missing"


@pytest.mark.xfail(strict=True, reason="LIMITATION (S14.0.27, flag visibility): under the default flag a neural model trained with checkpointing=false, through /api/ml/tune, /search, /compare-strategies, /simulate, /features/study "
                                       "etc. gets NO gate status on the response or in any saved record of the experiment; the only trace is a row in mllab/gate_events.jsonl (and nothing at all from the library guard).")
def test_flag_is_visible_on_the_response_of_every_route_that_trains_a_neural_model(app):
    for path, body in (("/api/ml/train", {"model": M("tcn"), "dataset": DS, "checkpointing": False}), ("/api/ml/tune", {"model": M("lstm"), "dataset": DS, "n_trials": 4})):
        res = _post(app, path, body)
        assert "benchmark_gate" in json.dumps(res), (path, res)


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27, remaining bypass): model_ensemble accepts deep and graph kinds as MEMBERS (members='lstm,ridge' is parsed and built by make_model), but the gate looks only at the "
                                       "top-level model kind: with QUANT_BENCHMARK_GATE=enforce the request is accepted and a neural network is trained with no ladder, no flag and no event (route level; the library guard "
                                       "has the same blind spot).")
@pytest.mark.parametrize("members", ["lstm,ridge", "ridge,gcn"])
def test_a_neural_ensemble_member_is_covered_by_the_gate(app, monkeypatch, members):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(ApiError, match="benchmark"):
        _post(app, "/api/ml/train", {"model": M("model_ensemble", members=members), "dataset": DS})


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27, minor API honesty): /api/ml/search and /api/ml/compare-strategies accept a request-level benchmark_gate='enforce' and silently ignore it (their neural kinds "
                                       "are chosen after the experiment-configuration step); only the operator's environment floor applies there. The evaluation-plan, improvement and null-controls routes refuse the unknown key "
                                       "instead, which is the honest behaviour.")
@pytest.mark.parametrize("path,body", [("/api/ml/search", {"kinds": ["lstm"], "n_random": 2, "n_bayes": 0, "dataset": DS}), ("/api/ml/compare-strategies", {"models": [M("lstm"), M("ridge")], "dataset": DS})])
def test_request_level_enforce_is_never_silently_ignored(app, path, body):
    with pytest.raises(ApiError):
        _post(app, path, {**body, "benchmark_gate": "enforce"})


def test_the_library_guard_under_flag_is_silent_by_design_and_says_so():
    """Under the default flag the library choke point does nothing (flag/override are request-level): a neural trial inside a search run under flag leaves no event. Recorded, not a defect of enforce."""
    from src.ml.config import experiment_config
    assert bg.guard(experiment_config({"model": M("lstm"), "dataset": DS})) is None
    assert "request is not visible" in (bg.__doc__ or "")


# ------------------------------------------------------------------------------------------------------------------ S14.0.26: docs honesty
def test_the_prospective_docs_state_the_caller_supplied_claims_the_cap_and_no_prospective_evidence():
    text = (ROOT / "docs" / "alpha_ml_lab.md").read_text()
    assert "CALLER-SUPPLIED" in text and "more than one business day" in text and "nothing here is prospective evidence" in text.lower() or "prospective evidence until real time has elapsed" in text
    from src.ml import prospective as pr
    assert pr.MAX_FILL_LAG_BDAYS == 1
    assert "no result is prospective" in text
    assert re.search(r"S14\.0\.27 stays In progress", text)
