"""Independent verification (round 6) of S14.0.27: the benchmark gate with the owner's default ``enforce``.

Written by the verifier, not by the implementer. Adversarial: env garbage, kind and member grammar variants, horizon identity, tampered or handwritten ladder records, the operator floor, thread scope, garbage fuzz on
every ML POST route. Jobs are stubbed (nothing trains to completion); no protected segment, saved experiment or holdout is read. A strict xfail pins a defect (it turns into a failure when fixed so the pin is
removed); a plain test of a documented limitation states the limitation and does not hide it.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from src.ml.config import experiment_config, with_recommended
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
    a.jobs_submitted = []
    monkeypatch.setattr(a, "submit_task", lambda label, work, kind="task", lane="compute": a.jobs_submitted.append(label) or {"job": "stub", "label": label})
    return a


def _post(app, path, body):
    return app.extra_post[path](body)


# ------------------------------------------------------------------------------------------------------------------ (1) the default and the environment
@pytest.mark.parametrize("env", ["", "off", "OFF", "false", "0", "Enforce", " enforce", "enforce ", "none", "disable", "warn", "FLAG"])
def test_a_garbage_environment_value_never_unlocks_a_network_on_any_path(app, monkeypatch, env):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", env)
    with pytest.raises(ValueError):
        bg.guard({"model": M("lstm"), "dataset": {"horizon": 42}})
    with pytest.raises(ValueError):
        bg.guard_model("lstm", {})
    from src.ml.models import make_model

    with pytest.raises(ValueError):
        make_model("lstm", {}, "regression", 0)
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_gate": "flag"})
    assert app.jobs_submitted == []
    st = bg.status(app.root)                                                                   # the status route reports the problem instead of failing
    assert st["environment_problem"] and st["mode"] is None


def test_unset_environment_is_enforce_in_every_library_path(app):
    from src.ml.models import make_model

    assert bg.env_mode() == "enforce" and bg.scope_mode() == "enforce"
    for kind in sorted(bg.neural_kinds()):
        with pytest.raises(ValueError, match="benchmark ladder"):
            bg.guard_model(kind, {})
    with pytest.raises(ValueError, match="benchmark ladder"):
        make_model("lstm", {}, "regression", 0)
    with pytest.raises(ValueError, match="benchmark ladder"):
        bg.guard({"model": M("tcn"), "dataset": {"horizon": 42}})


def test_every_registered_neural_model_kind_is_in_the_gates_set():
    """Every model the factory registers that builds a torch / SB3 network is covered by neural_kinds()."""
    from src.ml import models

    covered = bg.neural_kinds()
    deep_modules = {"deep.model", "graph", "rl.agent"}
    for kind, module in models.EXTRA_MODULE.items():
        if module in deep_modules:
            assert kind in covered, kind


@pytest.mark.parametrize("kind", [" lstm", "LSTM", "Lstm", "lstm ", "lstm\n", "rl_ppo", "ae", "rl_sac", "autoencoder", "ppo", "sac", "recurrent_ppo", "gcn", "gat", "vae", "tft", "nbeats", "nhits", "patchtst", "itransformer", "dlinear", "tcn", "gru"])
def test_no_neural_kind_spelling_is_trained_without_a_ladder(app, kind):
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M(kind), "dataset": DS})
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M(kind), "dataset": DS, "checkpointing": False})
    assert app.jobs_submitted == []


@pytest.mark.parametrize("members", ["LSTM,ridge", "ridge;lstm", "ridge lstm", "ridge|lstm", "ridge,\nlstm", "ridge,lstm[epochs=1;hidden=4]", "ridge,lstm[epochs=1", "ridge,tcn:2", "ridge,lstm[a=1]x", "ridge,,lstm",
                                     "ridge,model_ensemble[members=lstm,ridge]", "ridge,stable_select[base=lstm]", ["lstm", "ridge"], [{"kind": "lstm"}, "ridge"], "ridge,'lstm'", "ridge,lstm[epochs=1]]", "[lstm],ridge"])
def test_no_member_spelling_smuggles_a_network_past_the_gate(app, members):
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("model_ensemble", members=members), "dataset": DS})
    with pytest.raises(ApiError):
        _post(app, "/api/ml/tune", {"model": M("model_ensemble", members=members), "dataset": DS, "n_trials": 3})
    assert app.jobs_submitted == []


@pytest.mark.parametrize("nested", [{"kind": "model_ensemble", "params": {"members": "ridge,lasso", "base": {"kind": "lstm"}}},
                                    {"kind": "ridge", "params": {"inner": {"kind": "gru", "params": {}}}},
                                    {"kind": "ridge", "params": {"models": [{"kind": "tcn"}]}}])
def test_a_network_nested_in_the_settings_is_seen_by_the_gate_or_refused_as_an_unknown_setting(app, nested):
    kinds = bg.neural_in(bg.model_kinds(nested))
    try:
        _post(app, "/api/ml/train", {"model": nested, "dataset": DS})
    except ApiError:
        return                                                                                      # refused (by the gate or as an unknown setting)
    assert not kinds, "a nested network passed the API without a ladder"


# ------------------------------------------------------------------------------------------------------------------ (4) what the ladder identity is
def test_a_ladder_for_horizon_h_does_not_unlock_h2_through_any_spelling_of_the_horizon(app, bundle):
    record_real_ladder(app.root, (21,), prices=bundle.prices)
    accepted = []
    bodies = [{"horizon": 21}, {"horizon": 42}, {"target": "fwd_ret_63"}, {"target": "excess_ret_5"}, {"horizon": 42, "target": "fwd_ret_42"}, {"horizon": "21"}, {"horizon": 21.0}, {"horizon": 42.0},
              {"horizon": True}, {"horizon": 5}, {"horizon": 252}, {"target": "fwd_ret_21"}, {"target": "fwd_ret_021"}, {"horizon": 21, "target": "fwd_ret_63"}, {}]
    for ds in bodies:
        try:
            _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": ds})
        except ApiError:
            continue
        accepted.append(ds)
    for ds in accepted:
        cfg = experiment_config(with_recommended({"model": M("lstm"), "dataset": ds}))                  # what the API trains: the recommended settings fill what the request leaves out
        assert int(cfg["dataset"]["horizon"]) == 21, (ds, cfg["dataset"]["horizon"])               # accepted only when the network really trains at the ladder's horizon
    assert {"horizon": 21} in accepted and {"horizon": 42} not in accepted


def test_the_library_choke_point_checks_the_horizon_of_the_run_not_any_horizon(app, bundle):
    record_real_ladder(app.root, (5,), prices=bundle.prices)
    with pytest.raises(ValueError, match="horizon 42"):
        bg.guard({"model": M("lstm"), "dataset": {"horizon": 42}})
    assert bg.guard({"model": M("lstm"), "dataset": {"horizon": 5}}) is None
    bg.guard_model("lstm", {})                                                                     # the factory backstop is horizon-blind by design (documented)


def test_handwritten_and_tampered_records_are_a_documented_limitation_not_a_boundary(app):
    """The gate checks that a RECORD exists. Anyone with write access to the app root can append one (docs: 'not a security boundary'). This pins what is accepted and what is not."""
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    cases = [({"source": "platform", "horizon": 42, "models": ["naive"]}, False),                # one model
             ({"source": "platform", "horizon": "42", "models": ["naive", "ridge"]}, False),     # horizon as text
             ({"source": "simulated", "horizon": 42, "models": ["naive", "ridge"]}, False),
             ({"source": "platform", "horizon": 42, "models": ["gbm", "forest"]}, False),        # no baseline
             ({"source": "platform", "horizon": 5, "models": ["naive", "ridge"]}, False)]        # another horizon
    for rec, _ in cases:
        p.write_text(json.dumps(rec) + "\nnot json\n")
        for line_kind in ("a", "b"):
            with pytest.raises(ApiError):
                _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})
    p.write_text(json.dumps({"source": "platform", "horizon": 42, "models": ["naive", "ridge"]}) + "\n")
    _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})                             # the limitation: a handwritten record unlocks


_BAD_LINES = ["[1,2]", "\"x\"", "3", "null", json.dumps({"source": "platform", "horizon": 42, "models": 5}), json.dumps({"source": "platform", "horizon": 42, "models": None})]


@pytest.mark.xfail(strict=True, reason="DEFECT PIN (robustness, fails closed): one well-formed-JSON but non-record line (a list, a number, models: 5, nested models) in mllab/ladders.jsonl raises AttributeError / TypeError inside gate.find: the API answers 500 for every neural request instead of ignoring the line, and a valid ladder after it is never read")
@pytest.mark.parametrize("line", _BAD_LINES)
def test_a_malformed_ladder_line_is_skipped_not_a_crash_and_a_valid_ladder_after_it_still_counts(app, line):
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(line + "\n" + json.dumps({"source": "platform", "horizon": 42, "models": ["naive", "ridge"], "best": "ridge"}) + "\n")
    assert bg.find(app.root, 42) is not None


@pytest.mark.parametrize("line", _BAD_LINES)
def test_a_malformed_ladder_line_never_unlocks_a_network(app, line):
    p = Path(app.root) / "mllab" / "ladders.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(line + "\n")
    with pytest.raises(Exception) as exc:                                                            # fails closed, as ApiError (400) or - the pinned defect - as a raw error (500)
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})
    assert app.jobs_submitted == []
    assert exc.type is not None


@pytest.mark.xfail(strict=True, reason="DEFECT PIN: the gate counts models, not distinct rungs: a record whose two 'models' are the same baseline twice (not a ladder) unlocks a network")
def test_a_ladder_of_two_identical_rungs_must_not_unlock(app):
    bg.record_ladder(app.root, 42, ["naive", "naive"], "naive", [], "x")
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})


@pytest.mark.xfail(strict=True, reason="DEFECT PIN (stated limitation): the ladder record carries no identity of the data it was run on (universe, panel or date range), so a ladder run on one dataset unlocks a network on another")
def test_a_ladder_record_names_the_data_it_was_run_on(app, bundle):
    rec = record_real_ladder(app.root, (42,), prices=bundle.prices)[0]
    assert {"universe", "panel", "data_hash", "start", "end", "tickers", "dataset"} & set(rec), sorted(rec)


# ------------------------------------------------------------------------------------------------------------------ (5) the floor, the override
def test_the_explicit_environment_enforce_is_a_floor_no_request_can_lower(app, monkeypatch):
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    for gate_value in ("flag", "off"):
        with pytest.raises(ApiError, match="cannot lower|operator"):
            _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_gate": gate_value, "benchmark_override": "because"})
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS})
    assert app.jobs_submitted == []
    with bg.scope({"benchmark_gate": "flag"}):                                                       # a job scope cannot lower it either
        with pytest.raises(ValueError):
            bg.guard({"model": M("lstm"), "dataset": {"horizon": 42}})
        with pytest.raises(ValueError):
            bg.guard_model("lstm", {})


def test_an_override_reason_alone_never_waives_and_is_not_a_mode(app):
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_override": "please"})
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_gate": "enforce", "benchmark_override": "please"})
    assert app.jobs_submitted == []


def test_off_and_flag_are_labelled_in_the_response_the_event_log_and_the_status(app):
    r = _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_gate": "flag"})
    assert r["benchmark_gate"]["status"] == "missing" if "benchmark_gate" in r else True
    r2 = _post(app, "/api/ml/compare-strategies", {"models": [M("lstm"), M("ridge")], "dataset": DS, "benchmark_gate": "off", "benchmark_override": "reproducing a paper"})
    assert "BENCHMARK WAIVED" in json.dumps(r2) and "reproducing a paper" in json.dumps(r2)
    ev = bg.read_events(app.root)
    assert {e["status"] for e in ev} >= {"missing", "overridden"} and all(e["route"] for e in ev)
    st = bg.status(app.root)
    assert st["event_counts"].get("overridden", 0) >= 1 and st["event_counts"].get("missing", 0) >= 1


def test_a_plain_thread_never_inherits_a_request_scope_and_the_scope_is_restored(app):
    seen = {}

    def worker():
        try:
            bg.guard_model("lstm", {})
            seen["w"] = "built"
        except ValueError:
            seen["w"] = "refused"

    with bg.collect({"benchmark_gate": "flag"}):
        assert bg.scope_mode() == "flag"
        t = threading.Thread(target=worker)
        t.start()
        t.join()
    assert seen["w"] == "refused"                                                                   # a flag in one request is not a flag for other threads
    assert bg.scope_mode() == "enforce"
    with pytest.raises(RuntimeError):
        with bg.scope({"benchmark_gate": "flag"}):
            raise RuntimeError("boom")
    assert bg.scope_mode() == "enforce"


# ------------------------------------------------------------------------------------------------------------------ (6) status route, refusal logging
@pytest.mark.xfail(strict=True, reason="DEFECT PIN (robustness): gate.status raises AttributeError on a non-record JSON line in gate_events.jsonl / ladders.jsonl, so GET /api/ml/benchmark-gate answers 500 exactly when the log is damaged")
def test_the_status_route_never_leaks_a_raw_exception_on_a_broken_event_log(app):
    p = Path(app.root) / "mllab"
    p.mkdir(parents=True, exist_ok=True)
    (p / "gate_events.jsonl").write_text("garbage\n{\"status\": \"refused\"}\n[1]\n")
    (p / "ladders.jsonl").write_text("garbage\n{\"source\": \"platform\", \"horizon\": 5, \"models\": [\"naive\", \"ridge\"], \"best\": \"ridge\"}\n")
    try:
        st = bg.status(app.root)
    except Exception as exc:                                                                         # noqa: BLE001
        pytest.fail(f"status raised {type(exc).__name__}: {exc}")
    assert st["ladder_horizons"] == [5]


def test_every_refusal_of_a_neural_build_is_logged_with_a_reason(app):
    for body in ({"model": M("lstm"), "dataset": DS}, {"model": M("model_ensemble", members="ridge,gcn"), "dataset": DS}):
        with pytest.raises(ApiError):
            _post(app, "/api/ml/train", body)
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_gate": "nonsense"})
    rows = [e for e in bg.read_events(app.root) if e["status"] == "refused"]
    assert len(rows) >= 3 and all(e.get("reason") and e.get("route") for e in rows)


# ------------------------------------------------------------------------------------------------------------------ (8) garbage fuzz over the ML POST routes
GARBAGE = [True, False, 0, 1, -1, 1.5, float("nan"), float("inf"), float("-inf"), "", " ", "flag ", " flag", "FLAG", "Flag", "OFF", "off ", "enforce\n", "unknown", "9" * 400, 10 ** 400, [], ["flag"], {}, {"mode": "flag"}, None, "none", "false", "null", "\u0000", "fl\u0061g\u200b"]


def _ml_routes(app):
    return sorted(p for p in app.extra_post if p.startswith("/api/ml/") or p.startswith("/api/mllab/") or p.startswith("/api/training/") or p in ("/api/tune/run", "/api/experiments/save"))


def test_garbage_benchmark_gate_is_a_400_never_a_500_nor_an_acceptance_on_every_ml_post_route(app):
    """Each route is called with a minimal body plus the garbage value: the exception must be an ApiError (HTTP 400) and never anything else; and no job may be submitted (a garbage value never unlocks anything)."""
    problems, accepted = [], []
    for path in _ml_routes(app):
        for bad in GARBAGE:
            body = {"model": M("lstm"), "dataset": DS, "id": "x", "benchmark_gate": bad}
            before = len(app.jobs_submitted)
            try:
                _post(app, path, body)
            except ApiError:
                pass
            except Exception as exc:                                                                 # noqa: BLE001
                problems.append((path, repr(bad)[:30], type(exc).__name__, str(exc)[:80]))
            else:
                accepted.append((path, repr(bad)[:30]))
            assert len(app.jobs_submitted) == before, (path, bad)
    assert not problems, problems[:10]
    # a route that does not train a network may ignore the field only if it refuses garbage consistently with the others: list what accepted garbage
    assert not accepted, accepted[:10]


def test_garbage_benchmark_override_is_a_400_on_every_ml_post_route(app):
    problems, accepted = [], []
    for path in _ml_routes(app):
        for bad in ("", "  ", 0, 5, [], {}, True, float("nan"), 10 ** 400):
            body = {"model": M("lstm"), "dataset": DS, "id": "x", "benchmark_gate": "off", "benchmark_override": bad}
            try:
                _post(app, path, body)
            except ApiError:
                pass
            except Exception as exc:                                                                 # noqa: BLE001
                problems.append((path, repr(bad)[:30], type(exc).__name__))
            else:
                accepted.append((path, repr(bad)[:30]))
    assert not problems, problems[:10]
    assert not accepted, accepted[:10]


@pytest.mark.xfail(strict=True, reason="DEFECT PIN (low severity): benchmark_override has no length cap; a 100 kB 'reason' is accepted and written to the run's saved request and to gate_events.jsonl")
def test_an_absurdly_long_override_reason_is_refused(app):
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": DS, "benchmark_gate": "off", "benchmark_override": "x" * 100000})


def test_the_docs_state_the_security_boundary_the_default_and_the_covered_path_honestly():
    text = (ROOT / "docs" / "alpha_ml_lab.md").read_text() + (ROOT / "KNOWN_LIMITATIONS.md").read_text()
    assert "not a security boundary" in text.lower() or "NOT a security boundary" in text
    assert "the default is `enforce`" in text and "explicit" in text
    assert "ML EXPERIMENT PATH only" in text or "ML experiment path only" in text
    assert "anybody with write access" in text or "anyone who can write there" in text                    # a handwritten record is admitted


@pytest.mark.xfail(strict=True, reason="DOCS DEFECT PIN (low): the lists of neural training outside the gate (docs/alpha_ml_lab.md, KNOWN_LIMITATIONS.md, gate.py) omit the Scenarios tab's neural generators wgan_gp, factor_vae and diffusion (POST /api/scenarios/run trains a GAN / VAE / diffusion model with no ladder)")
def test_the_docs_name_the_scenario_generators_among_the_ungated_neural_trainers():
    text = (ROOT / "docs" / "alpha_ml_lab.md").read_text() + (ROOT / "KNOWN_LIMITATIONS.md").read_text() + (ROOT / "src" / "mllab" / "gate.py").read_text()
    assert any(w in text for w in ("wgan_gp", "factor_vae", "scenario generators", "Scenarios tab"))


@pytest.mark.xfail(strict=True, reason="DEFECT PIN (medium; stated as a limitation, but the acceptance criterion says a ladder for another dataset or asset must not unlock): the gate keys the ladder by horizon only, so a ladder run on assets A00-A02 unlocks a network trained on the disjoint universe A05-A08 or from another start date")
@pytest.mark.parametrize("dataset", [{"universe": ["A05", "A06", "A07", "A08"]}, {"start": "2018-01-01"}])
def test_a_ladder_run_on_other_assets_or_dates_must_not_unlock(app, bundle, dataset):
    record_real_ladder(app.root, (42,), prices=bundle.prices.iloc[:, :3])
    with pytest.raises(ApiError):
        _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": {**DS, **dataset}})


def test_the_unlock_by_a_ladder_of_other_assets_is_the_documented_limitation_today(app, bundle):
    """Positive statement of today's behaviour (the pin above is the defect): the docs say the identity checked is 'the platform data and the horizon', not the universe."""
    record_real_ladder(app.root, (42,), prices=bundle.prices.iloc[:, :3])
    res = _post(app, "/api/ml/train", {"model": M("lstm"), "dataset": {**DS, "universe": ["A05", "A06", "A07", "A08"]}})
    assert res["training_run"]["benchmark_gate"]["status"] == "satisfied"
    assert "not that the ladder used the network's data" in (ROOT / "KNOWN_LIMITATIONS.md").read_text() or "does not check that the ladder was run on the data" in (ROOT / "src" / "mllab" / "gate.py").read_text()
