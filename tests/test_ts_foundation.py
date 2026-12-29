"""Wave 4d: the foundation-model adapter (P29.1.01). Everything here uses a deterministic TEST DOUBLE backend: mechanism evidence only, no weights, no network, no model hub. The tests prove the
adapter's refusals (identity record, checksum, training cutoff), its protocol conformance, causality-harness registration and identity coverage."""
from __future__ import annotations

import hashlib
import json
import socket

import numpy as np
import pandas as pd
import pytest

from src.forecast import causality as cz
from src.forecast import evaluate as ev
from src.forecast import protocol as pr
from src.forecast.base import ForecastError, History
from src.research import ts_foundation as tf


def hist(n=900, seed=0, start="2015-01-01"):
    r = np.random.default_rng(seed).standard_normal(n) * 0.01
    ix = pd.bdate_range(start, periods=n + 1)
    return History(100 * np.exp(np.r_[0.0, np.cumsum(r)]), ix)


def record(tmp_path, content=b"weights", cutoff="2016-01-01", **kw):
    f = tmp_path / "w.bin"
    f.write_bytes(content)
    d = {"model_name": "test-model", "version": "0.0", "checksum_sha256": hashlib.sha256(content).hexdigest(), "training_cutoff": cutoff, "contamination_note": "synthetic test record"}
    d.update(kw)
    return d, f


class NeedsWeights(tf.StubBackend):
    requires_weights = True
    backend_id = "stub_needing_weights_test_double"


def test_stub_adapter_is_a_forecaster_with_point_and_distribution_output_and_is_causal():
    h = hist()
    for kind in ("quantiles", "samples"):
        m = tf.FoundationForecaster(tf.StubBackend(96, kind))
        f = pr.forecast_at(m, h, 700, (1, 5), 200, 3)
        assert f.samples.shape == (200, 5) and np.isfinite(f.samples).all()
    assert "foundation_stub" in cz.CAUSALITY_REGISTRY and cz.uncovered() == []
    res = cz.check_causality(cz.CAUSALITY_REGISTRY["foundation_stub"], h, 700, None, (1, 5), 30, 1)
    assert res["passed"] is True


def test_context_window_limits_what_the_backend_sees_and_forecasts_are_reproducible():
    seen = []

    class Spy(tf.StubBackend):
        def predict_quantiles(self, context, horizon, levels):
            seen.append(len(context))
            return super().predict_quantiles(context, horizon, levels)
    h = hist()
    a = pr.forecast_at(tf.FoundationForecaster(Spy(64)), h, 700, (3,), 50, 5).samples
    b = pr.forecast_at(tf.FoundationForecaster(Spy(64)), h, 700, (3,), 50, 5).samples
    assert set(seen) == {64} and np.array_equal(a, b)


def test_quantile_backend_with_crossing_or_wrong_shape_is_refused():
    class Cross(tf.StubBackend):
        def predict_quantiles(self, context, horizon, levels):
            q = super().predict_quantiles(context, horizon, levels)
            return q[:, ::-1]
    with pytest.raises(ValueError):
        pr.forecast_at(tf.FoundationForecaster(Cross()), hist(), 700, (1,), 50, 1)

    class Shape(tf.StubBackend):
        def predict_quantiles(self, context, horizon, levels):
            return np.zeros((horizon + 1, len(levels)))
    with pytest.raises(ForecastError):
        pr.forecast_at(tf.FoundationForecaster(Shape()), hist(), 700, (1,), 50, 1)


def test_weights_are_refused_without_a_record_without_a_file_and_on_checksum_mismatch(tmp_path):
    d, f = record(tmp_path)
    with pytest.raises(tf.FoundationRefusal, match="no identity record"):
        tf.FoundationForecaster(NeedsWeights(), None, f)
    with pytest.raises(tf.FoundationRefusal, match="no local weights file"):
        tf.FoundationForecaster(NeedsWeights(), tf.IdentityRecord(**d), tmp_path / "missing.bin")
    f.write_bytes(b"tampered")
    with pytest.raises(tf.FoundationRefusal, match="differs from the recorded checksum"):
        tf.FoundationForecaster(NeedsWeights(), tf.IdentityRecord(**d), f)
    d2, f2 = record(tmp_path)
    assert tf.FoundationForecaster(NeedsWeights(), tf.IdentityRecord(**d2), f2).promotion_eligible is False


@pytest.mark.parametrize("bad", [{"model_name": ""}, {"version": " "}, {"checksum_sha256": "abc"}, {"checksum_sha256": "G" * 64}, {"training_cutoff": "yesterday"}, {"training_cutoff": ""}, {"contamination_note": ""}])
def test_incomplete_or_malformed_identity_records_are_refused(tmp_path, bad):
    d, _ = record(tmp_path, **bad)
    with pytest.raises(tf.FoundationRefusal):
        tf.IdentityRecord(**d)


def test_record_file_loading_refuses_missing_extra_fields_and_bad_json(tmp_path):
    with pytest.raises(tf.FoundationRefusal, match="no identity record"):
        tf.load_record(tmp_path / "none.json")
    d, _ = record(tmp_path)
    p = tmp_path / "r.json"
    p.write_text(json.dumps({**d, "extra": 1}))
    with pytest.raises(tf.FoundationRefusal, match="exactly the fields"):
        tf.load_record(p)
    p.write_text("{not json")
    with pytest.raises(tf.FoundationRefusal, match="not valid JSON"):
        tf.load_record(p)
    p.write_text(json.dumps(d))
    assert tf.load_record(p).model_name == "test-model"


def test_forecast_before_the_training_cutoff_is_refused_as_contamination(tmp_path):
    d, f = record(tmp_path, cutoff="2018-01-01")
    rec = tf.IdentityRecord(**d)
    m = tf.FoundationForecaster(NeedsWeights(), rec, f)
    h = hist()                                                                     # business days from 2015-01-01: index 700 is in 2017, before the cutoff
    assert h.index[700] < rec.cutoff
    with pytest.raises(tf.FoundationRefusal, match="contamination"):
        pr.forecast_at(m, h, 700, (1,), 50, 1)
    with pytest.raises(tf.FoundationRefusal, match="contamination"):
        tf.check_evaluation_window(rec, h.index[700])
    pr.forecast_at(m, h, 880, (1,), 50, 1)                                          # an origin after the cutoff is allowed
    with pytest.raises(tf.FoundationRefusal):
        tf.check_evaluation_window(None, h.index[880])


def test_identity_covers_backend_context_output_kind_and_record_digest(tmp_path):
    a = ev.model_identity(tf.FoundationForecaster(tf.StubBackend(96, "quantiles")))["params"]
    assert a["backend_id"] == "stub_ar1_test_double" and a["context_length"] == 96 and a["output_kind"] == "quantiles" and a["record_digest"] == "none"
    assert ev.model_identity(tf.FoundationForecaster(tf.StubBackend(64, "quantiles"))) != ev.model_identity(tf.FoundationForecaster(tf.StubBackend(96, "quantiles")))
    assert ev.model_identity(tf.FoundationForecaster(tf.StubBackend(96, "samples"))) != ev.model_identity(tf.FoundationForecaster(tf.StubBackend(96, "quantiles")))
    d, f = record(tmp_path)
    d2, f2 = record(tmp_path, contamination_note="another note")
    r1 = ev.model_identity(tf.FoundationForecaster(NeedsWeights(), tf.IdentityRecord(**d), f))["params"]["record_digest"]
    r2 = ev.model_identity(tf.FoundationForecaster(NeedsWeights(), tf.IdentityRecord(**d2), f2))["params"]["record_digest"]
    assert r1 != r2 and len(r1) == 64


def test_no_network_is_touched_by_the_adapter_or_its_tests(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", boom)
    d, f = record(tmp_path)
    m = tf.FoundationForecaster(NeedsWeights(), tf.IdentityRecord(**d), f)
    pr.forecast_at(m, hist(start="2018-01-01"), 700, (1,), 20, 1)
    import inspect
    src = inspect.getsource(tf)
    for banned in ("import requests", "urllib", "huggingface", "from_pretrained", "http://", "https://", "socket"):
        assert banned not in src.replace("No model-hub", "").replace("no network", ""), banned


def test_adapter_runs_through_the_fair_protocol_as_exploratory_and_never_promotable():
    h = hist(1500, 2)
    fair = ev.evaluate_fair(h, {"foundation_stub": tf.FoundationForecaster(tf.StubBackend(96, "quantiles"))}, horizon=5, n_origins=25, step=5, n_paths=100, seed=1, tier="exploratory")
    assert fair["status"]["promotion_eligible"] is False and "foundation_stub" not in fair.get("baselines", [])
    assert "UNVALIDATED" in tf.FoundationForecaster.fails or "unvalidated" in tf.FoundationForecaster.fails.lower()
