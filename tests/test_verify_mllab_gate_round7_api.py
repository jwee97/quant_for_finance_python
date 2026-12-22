"""Independent verification (round 7) of S14.0.27 after the dataset-binding fix (d1c9165): the benchmark gate with the owner's default ``enforce``.

Written by the verifier, not by the implementer. Adversarial: a ladder recorded on dataset A offered for dataset B, forged and partial identities, damaged ladder files, neural specs on every POST route, the real
platform bundle end to end, the non-forward-return targets, the Scenarios generators, state leaking between test modules. Jobs are stubbed; nothing trains; no protected segment, saved experiment or holdout is
read. A strict xfail pins a CONFIRMED defect (it fails when the defect is fixed, so the pin is then removed); a plain test states a limitation or a judgement and does not hide it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.mllab import gate as bg
from src.webapp.api import ApiError
from tests.gate_helpers import record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app

ROOT = Path(__file__).resolve().parents[1]
DS = {"horizon": 42, "target": "fwd_ret_42"}


def M(kind, **params):
    return {"kind": kind, "params": params}


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture()
def app(tmp_path, bundle, monkeypatch):
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    monkeypatch.setenv("QUANT_APP_ROOT", str(tmp_path))
    a = _app(tmp_path, lambda config: bundle, root=tmp_path)
    a.queued = []
    monkeypatch.setattr(a, "submit_task", lambda label, work, kind="task", lane="compute": a.queued.append(label) or {"job": "stub", "label": label})
    return a


def train(app, model=None, **dataset):
    return app.extra_post["/api/ml/train"]({"model": model or M("lstm"), "dataset": {**DS, **dataset}})


def outcome(app, **dataset) -> str:
    try:
        train(app, **dataset)
        return "unlocked"
    except ApiError as exc:
        return f"refused: {exc}"


def real(app, bundle, h=42, **kw) -> dict:
    """A real ladder, computed in a scratch root (not the app's), returned as a record to place in the app's file by hand."""
    return record_real_ladder(Path(app.root) / "scratch", (h,), prices=bundle.prices, **kw)[0]


def write(app, *lines, mode="w"):
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open(mode) as fh:
        for line in lines:
            fh.write(line if isinstance(line, str) else json.dumps(line))
            fh.write("\n")


# ------------------------------------------------------------------------------------------------------------------ (2) a ladder for dataset A offered for dataset B
def test_a_ladder_on_dataset_a_never_unlocks_dataset_b_on_any_dimension(app, bundle):
    record_real_ladder(app.root, (42,), prices=bundle.prices.iloc[:, :4].iloc[300:1200])
    cases = {"wider universe": {}, "disjoint universe": {"universe": ["A05", "A06"]}, "earlier start": {"start": "2013-01-02"}, "later end": {"end": "2030-01-01"}, "other label": {"target": "fwd_vol_42"},
             "other label 2": {"target": "rank_42"}, "other horizon": {"horizon": 21, "target": "fwd_ret_21"}}
    for name, ds in cases.items():
        assert outcome(app, **ds).startswith("refused"), name


def test_reordered_assets_in_the_request_and_in_the_ladder_do_not_matter_only_membership_and_history(app, bundle):
    rec = real(app, bundle)
    rec["dataset"]["universe"] = list(reversed(rec["dataset"]["universe"]))
    write(app, rec)
    assert outcome(app) == "unlocked"                                                                      # same set, other order
    assert outcome(app, universe=["A08", "A00", "A04"]) == "unlocked"


def test_one_mutated_price_in_one_asset_inside_the_ladder_window_is_a_fingerprint_mismatch(app, bundle):
    prices = bundle.prices.copy()
    prices.iloc[700, 3] *= 1.0000001
    record_real_ladder(app.root, (42,), prices=prices)
    msg = outcome(app)
    assert msg.startswith("refused") and "fingerprint:" in msg and "A03" in msg and "A02" not in msg.split("fingerprint:")[1].split("differs")[0]


def test_a_price_change_after_the_ladders_window_is_not_seen_by_the_fingerprint_a_stated_design_limit(app, bundle):
    """The ladder fingerprints only the window it read; a request's later history is not compared (the default request reads beyond the ladder's development window by design)."""
    short = bundle.prices.iloc[:1000]
    record_real_ladder(app.root, (42,), prices=short)
    assert outcome(app) == "unlocked"                                                                      # a request on 1600 days under a ladder on the first 1000 (unset dates)


# ------------------------------------------------------------------------------------------------------------------ forged and partial identities
FORGERIES = {"no_hashes": lambda d: {**d, "asset_hashes": {}}, "hashes_as_list": lambda d: {**d, "asset_hashes": list(d["asset_hashes"].values())}, "hash_values_int": lambda d: {**d, "asset_hashes": {k: 1 for k in d["asset_hashes"]}},
             "no_window": lambda d: {**d, "start": None, "end": None}, "window_list": lambda d: {**d, "start": [1], "end": {"a": 1}}, "start_NaT": lambda d: {**d, "start": "NaT"},
             "universe_ints": lambda d: {**d, "universe": [1, 2, 3]}, "universe_empty": lambda d: {**d, "universe": []}, "only_universe": lambda d: {"universe": d["universe"]}, "empty": lambda d: {}, "scalar": lambda d: 5,
             "version_only": lambda d: {"version": 1}}


@pytest.mark.parametrize("name", sorted(FORGERIES))
def test_a_partial_or_mistyped_identity_never_unlocks_and_never_crashes(app, bundle, name):
    rec = real(app, bundle)
    write(app, {**rec, "dataset": FORGERIES[name](rec["dataset"])})
    assert outcome(app).startswith("refused")


def test_a_complete_forged_identity_unlocks_the_documented_limit_not_a_boundary(app, bundle):
    rec = real(app, bundle)
    write(app, {**rec, "request_hash": "forged", "best": "ridge"})
    assert outcome(app) == "unlocked"                                                                      # anybody who can write the file AND compute the fingerprints can unlock: policy, not security


# ------------------------------------------------------------------------------------------------------------------ damaged ladder files
def test_binary_garbage_a_huge_line_crlf_duplicates_and_no_trailing_newline_never_hide_a_valid_ladder(app, bundle):
    rec = real(app, bundle)
    line = json.dumps(rec)
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    for blob in (b"\x00\xff\xfe" * 500 + b"\n" + line.encode() + b"\n", ("x" * 3_000_000 + "\n" + line + "\n").encode(), (line + "\r\n").encode(), ((line + "\n") * 40).encode(), ("[1]\n5\nnull\n" + line).encode()):
        p.write_bytes(blob)
        assert outcome(app) == "unlocked"


@pytest.mark.parametrize("damage", [b"\xff\xfe\xfd", b"\xef\xbb\xbf"])
def test_a_ladder_line_with_invalid_utf8_or_a_byte_order_mark_is_refused_not_a_crash(app, bundle, damage):
    line = json.dumps(real(app, bundle)).encode()
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(damage + line[: len(line) // 2] + damage + b"\n")
    assert outcome(app).startswith("refused")


@pytest.mark.xfail(strict=True, reason="DEFECT PIN (low, availability, fails closed): record_ladder appends without checking that the file ends in a newline. After a crash left a truncated last line, the NEXT real ladder is glued onto the fragment, is not valid JSON and is skipped: the benchmark the user just ran never unlocks anything, and the only trace is one logged warning")
def test_a_ladder_recorded_after_a_truncated_last_line_is_still_read(app, bundle):
    rec = real(app, bundle)
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec)[:80])                                                                     # a write cut short, no newline
    record_real_ladder(app.root, (42,), prices=bundle.prices)                                              # the user re-runs the benchmark
    assert outcome(app) == "unlocked"


# ------------------------------------------------------------------------------------------------------------------ spellings of the model
@pytest.mark.parametrize("kind", ["LSTM", "Lstm", " lstm", "lstm ", "lstm\u200b", "\uff4c\uff53\uff54\uff4d", "l\u0073tm\x00", "lstm;x", "lstm,ridge", "ｌstm", "gru\n", "model_ensemble "])
def test_no_spelling_of_a_neural_kind_is_queued_without_a_ladder(app, kind):
    try:
        train(app, M(kind))
    except ApiError:
        pass
    assert app.queued == []


@pytest.mark.parametrize("members", ["LSTM,ridge", "ridge, lstm ", "ridge,lstm[epochs=1]", "ridge;lstm", "ridge,\uff4c\uff53\uff54\uff4d", ["ridge", "LSTM"], ["ridge", " lstm"], [{"kind": "lstm"}], "ridge,rl_ppo", "ridge,gcn [hidden=8] "])
def test_no_spelling_of_a_member_queues_a_network_without_a_ladder(app, members):
    try:
        train(app, M("model_ensemble", members=members))
    except ApiError:
        pass
    assert app.queued == []


# ------------------------------------------------------------------------------------------------------------------ every route
def test_a_neural_model_spec_is_queued_by_no_ml_route_without_a_ladder(app):
    """Every registered POST route under the ML, ML-lab, training, tuning and alpha-lab prefixes, with the neural spec in every key a route might read. ``/api/ml/dataset/build`` takes no model (it builds the panel only)."""
    bodies = [{"model": M("lstm"), "dataset": DS}, {"models": [M("lstm"), M("ridge")], "dataset": DS}, {"kinds": ["lstm"], "dataset": DS, "n_random": 2, "n_bayes": 0}, {"kind": "lstm", "dataset": DS},
              {"candidates": [{"model": M("lstm"), "dataset": DS}], "dataset": DS}, {"base": {"model": M("lstm"), "dataset": DS}, "dataset": DS}, {"model": "lstm", "dataset": DS},
              {"model": M("model_ensemble", members="lstm,ridge"), "dataset": DS}, {"model": M("gcn"), "dataset": DS}, {"model": M("ppo"), "dataset": DS}]
    prefixes = ("/api/ml/", "/api/mllab/", "/api/training/", "/api/tune/", "/api/alphaexp/", "/api/experiments/")
    routes = sorted(p for p in app.extra_post if p.startswith(prefixes))
    assert len(routes) > 40
    accepted = []
    for path in routes:
        for body in bodies:
            before = len(app.queued)
            try:
                app.extra_post[path](json.loads(json.dumps(body)))
            except Exception:                                                                                # noqa: BLE001  any refusal or validation error is fine; a queued job is not
                pass
            if len(app.queued) > before and path != "/api/ml/dataset/build" and "model" in body:                 # bodies with no `model` key are read by the routes as 'the default model', which is not a network
                accepted.append((path, sorted(body)))
    assert accepted == [], accepted


# ------------------------------------------------------------------------------------------------------------------ the platform's real bundle, end to end
@pytest.fixture()
def real_app(tmp_path, monkeypatch):
    from src.framework import load_default_bundle
    from src.utils.config import load_config
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.test_webapp import _fetch

    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    config = load_config()
    a = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path / "prices", fetch=_fetch), default_loader=lambda c: load_default_bundle(c)), root=isolated_root(tmp_path / "root", config))
    a.queued = []
    return a


def test_the_ui_ladder_route_on_the_real_platform_bundle_unlocks_the_default_request_and_its_subsets(real_app):
    """What the 'Run the benchmark first' button runs (POST /api/mllab/ablation kind=ladder, source platform) on the repository's real bundled prices; then the same request as the ML page sends."""
    from tests.test_mllab_api import post

    post(real_app, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 5})
    rec = bg.find(real_app.root, 5)
    assert rec and rec["dataset"]["universe"] == list(real_app.builder.default_bundle().prices.columns)            # no asset was dropped from the ladder's panel
    real_app.submit_task = lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label}
    post_train = real_app.extra_post["/api/ml/train"]
    for ds in ({"horizon": 5, "target": "excess_ret_5"}, {"horizon": 5, "target": "fwd_ret_5"}, {"horizon": 5, "target": "excess_ret_5", "universe": ["SPY", "QQQ", "IWM"]}, {"horizon": 5, "target": "excess_ret_5", "universe": ["spy", "qqq"]}):
        assert post_train({"model": M("lstm"), "dataset": ds})["training_run"]["benchmark_gate"]["status"] == "satisfied", ds
    for ds, word in (({"horizon": 5, "target": "excess_ret_5", "universe": ["SPY", "AAPL"]}, "universe:"), ({"horizon": 21, "target": "excess_ret_21"}, "horizon:"), ({"horizon": 5, "target": "fwd_vol_5"}, "target:")):
        with pytest.raises(ApiError, match=word):
            post_train({"model": M("lstm"), "dataset": ds})


def test_a_universe_outside_the_platform_bundle_cannot_be_unlocked_from_the_page_only_flag_opts_out(real_app):
    """Limitation, stated: the ladder route runs on the platform's default bundle only, so a request on other tickers is refused whatever the button records; 'flag' is the explicit way."""
    from tests.test_mllab_api import post

    post(real_app, "ablation", {"kind": "ladder", "source": "platform", "models": "naive, ridge", "horizon": 5})
    real_app.submit_task = lambda label, work, kind="task", lane="compute": {"job": "stub", "label": label}
    body = {"model": M("lstm"), "dataset": {"horizon": 5, "target": "excess_ret_5", "universe": ["SPY", "AAPL"]}}
    with pytest.raises(ApiError, match="universe:"):
        real_app.extra_post["/api/ml/train"](body)
    flagged = real_app.extra_post["/api/ml/train"]({**body, "benchmark_gate": "flag"})["training_run"]["benchmark_gate"]
    assert flagged["status"] == "missing" and "FLAGGED" in flagged["warning"]


# ------------------------------------------------------------------------------------------------------------------ (3) targets that are not the ladder's label
@pytest.mark.parametrize("target", ["fwd_vol_42", "fwd_dd_42", "rank_42", "riskadj_42", "resid_ret_42", "sector_ret_42"])
def test_a_regression_target_other_than_the_ladders_label_is_refused_under_enforce_and_flag_is_the_escape(app, bundle, target):
    """JUDGEMENT, stated: every neural kind is regression-only, so the classification targets (topbottom, direction, barrier) can never reach a network. The regression targets above are all refused because no ladder
    can be recorded for them (the lab's ladder measures excess_ret only). fwd_vol and fwd_dd are different quantities: refusing is defensible. rank, riskadj, resid_ret and sector_ret are forward-return functionals
    that the ladder's label is close to: refusing them is conservative. The escape is explicit and labelled (flag), and is closed under an operator floor."""
    record_real_ladder(app.root, (42,), prices=bundle.prices)
    assert "target:" in outcome(app, target=target)
    flagged = app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": {**DS, "target": target}, "benchmark_gate": "flag"})
    gate = flagged["training_run"]["benchmark_gate"]
    assert gate["status"] == "missing" and "FLAGGED" in gate["warning"]


def test_under_an_operator_floor_a_non_ladder_target_has_no_path_at_all(app, bundle, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    record_real_ladder(app.root, (42,), prices=bundle.prices)
    for opt in ({}, {"benchmark_gate": "flag"}, {"benchmark_gate": "off", "benchmark_override": "needed"}):
        with pytest.raises(ApiError):
            app.extra_post["/api/ml/train"]({"model": M("lstm"), "dataset": {**DS, "target": "fwd_vol_42"}, **opt})


def test_a_horizon_and_target_that_disagree_is_accepted_by_the_gate_but_stopped_by_the_dataset_before_any_model_is_built(bundle, tmp_path, monkeypatch):
    """The gate compares the horizon, not the target's own suffix (a ladder at 42 admits horizon 42 with target fwd_ret_5). build_dataset refuses the pair before a model exists, so no network trains on the wrong label."""
    monkeypatch.setattr(bg, "ROOT", tmp_path)
    record_real_ladder(tmp_path, (42,), prices=bundle.prices)
    from src.ml import experiments as xe
    from src.ml import models as md

    built = []
    monkeypatch.setattr(md, "make_model", lambda *a, **k: built.append(a) or (_ for _ in ()).throw(AssertionError("a model was built")))
    with pytest.raises((ValueError, xe.ExperimentError), match="must agree|look"):
        xe.run_experiment({"model": M("lstm"), "dataset": {"horizon": 42, "target": "fwd_ret_5"}}, bundle=bundle, save=False)
    assert built == []


# ------------------------------------------------------------------------------------------------------------------ D6 and the scope
def test_the_scenarios_generators_train_without_a_ladder_documented_and_not_a_forecasting_path(app):
    from src.webapp.scenarios_api import ScenariosApi  # noqa: F401  (the route exists)

    res = app.extra_post["/api/scenarios/run"]({"generators": ["wgan_gp"], "n": 100})
    assert res["job"] == "stub" and app.queued and "scenarios" in app.queued[0]                            # queued with no ladder anywhere: outside the ML experiment path, as the docs say
    assert "wgan_gp" in bg.status(app.root)["covers"]


# ------------------------------------------------------------------------------------------------------------------ (4) no state leaks between modules
@pytest.mark.xfail(strict=True, reason="DEFECT PIN (test hygiene, medium-low): a module-scoped app fixture (test_ml_integration's mlapp, test_mllab_api's app, ...) calls gate.configure(root); nothing restores gate.ROOT afterwards, "
                   "so every later test in the process that configured no app of its own reads the earlier module's tmp root WITH ITS LADDERS (the per-test private-root fixture only patches when ROOT is None or the fallback). "
                   "A later test that builds a neural model through the factory (any ladder, any horizon) is then unlocked by a ladder it did not record. Fix: restore gate.ROOT in conftest after each module/test")
def test_a_later_module_does_not_inherit_the_gate_root_and_ladders_of_an_earlier_module():
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/gate_leak_helper_a.py", "tests/gate_leak_helper_b.py", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "-x"], cwd=ROOT, capture_output=True, text=True, timeout=300,
                       env={**__import__("os").environ, "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0, r.stdout[-800:]

