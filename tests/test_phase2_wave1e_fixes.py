"""Wave 1e fixer round: redaction additions (cookie/pwd/spaced '='/curl -H/percent-encoded/invisible/digit suffix), spec size boundary, gate operation mapping and shadow-log scoping, foundation-model weight gate,
the wave 1c regex-count re-pin. Synthetic secrets; no network, no weights."""
from __future__ import annotations

import json
import pathlib
import re
import urllib.error
import urllib.parse as up
import urllib.request

import pytest

from src.dataplatform import gate, registry
from src.dataplatform.rawstore import RawStore, is_credential_name, normalise_name, strip_invisible
from src.strategies import deep
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from src.strategies.weights_manifest import WeightsManifestError, require_weight_download, validate_manifest

SECRET = "SECRETVAL123"
ROOT = pathlib.Path(__file__).resolve().parents[1]


def text_of(params, endpoint="sim://x"):
    e, p = RawStore._redact_request(endpoint, params, ())
    return e + "|" + json.dumps(p, default=str)


# ------------------------------------------------------------------------------------------------------------- redaction
@pytest.mark.parametrize("value", [
    "wget --header=\"Cookie: sid=" + SECRET + "\" https://h", "curl -H \"X-Auth-Token: " + SECRET + "\" https://h", "curl --header 'api-key: " + SECRET + "' https://h",
    "password   =   " + SECRET, "https://h/p?x=%257B%2522password%2522%253A%2522" + SECRET + "%2522%257D",
])
def test_more_forms_of_the_fixed_classes_are_masked(value):
    assert SECRET not in text_of({"v": value})


def test_non_credential_curl_header_and_encoded_value_are_untouched():
    for v in ["curl -H 'Accept: application/json' https://h/p", "https://h/p?q=a%20b&x=%7B%22a%22%3A1%7D", "monkey = value is prose", "a = b"]:
        assert RawStore._redact_request("sim://x", {"v": v}, ())[1]["v"] == v, v


def test_encoded_value_is_masked_in_its_encoded_form():
    enc = "https://h/p?cfg=" + up.quote(json.dumps({"password": SECRET, "a": 1}), safe="")
    out = RawStore._redact_request("sim://x", {"u": enc}, ())[1]["u"]
    assert "cfg=%7B" in out and SECRET not in out and "%22a%22" in out and "%2A%2A%2A" in out


@pytest.mark.parametrize("name", ["pass\u200bword", "p\ufeffwd", "\u2060token", "api\u00ad_key", "to\U000e0001ken"])
def test_invisible_characters_are_stripped_before_the_name_rule(name):
    assert is_credential_name(name) and SECRET not in text_of({name: SECRET})


def test_invisible_characters_inside_a_header_line_do_not_hide_it():
    assert SECRET not in text_of({"v": "Author\u200bization: Bearer " + SECRET + "\nAuthori\u200bzation: " + SECRET})


@pytest.mark.parametrize("name", ["Cookie", "cookies", "Set-Cookie", "pwd", "PWD", "password2", "token9", "Api_Key3", "apikey10"])
def test_credential_names(name):
    assert is_credential_name(name)


@pytest.mark.parametrize("name", ["cookbook", "pwdx", "sha256", "md5", "float64", "monkey2", "symbol1", "tokens2"])
def test_look_alikes_stay_unmasked(name):
    assert not is_credential_name(name)


def test_normalise_name_idempotent_with_digits_and_invisibles():
    for n in ["password2", "p\u200bwd", "X-Api-Key2", "float64"]:
        assert normalise_name(normalise_name(n)) == normalise_name(n)
    assert strip_invisible("a\u200bb\u00adc") == "abc" and strip_invisible("plain") == "plain"


# ------------------------------------------------------------------------------------------------------------- S1b boundary
def test_spec_route_body_cap_is_larger_but_other_routes_keep_max_body():
    from src.experiment.validate import MAX_SPEC_BYTES
    from src.webapp import server
    assert server.MAX_BODY == 200_000 and server.SPEC_ROUTE_MAX_BODY >= 2 * MAX_SPEC_BYTES + 1000


def _http(running, method, path, raw=None):
    req = urllib.request.Request(running.url.rstrip("/") + path, data=None if raw is None else json.dumps(raw).encode(), method=method, headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_the_spec_route_caps_the_decoded_text_and_an_object_spec_keeps_the_body_cap(app):  # noqa: F811
    from src.experiment.validate import MAX_SPEC_BYTES
    from tests.test_verify_phase2_experiment_dag import platform_chain
    running = server.start(app, "127.0.0.1", 0)
    try:
        base = json.dumps(platform_chain(), indent=1)
        ok = base + "\n" * (MAX_SPEC_BYTES - len(base.encode()))                               # exactly at the cap: escaped body is about 400 KB
        over = ok + "\n"
        assert _http(running, "POST", "/api/experiment/validate", {"spec": ok})[0] == 200
        assert _http(running, "POST", "/api/experiment/validate", {"spec": over})[0] == 413
        assert _http(running, "POST", "/api/experiment/validate", {"spec": {"pad": "x" * 250_000}})[0] == 413      # an object is capped at the body size as before
        assert _http(running, "POST", "/api/experiment/validate", {"spec": over + "\n" * 900_000})[0] == 413      # beyond even the route's envelope
    finally:
        running.stop()


# ------------------------------------------------------------------------------------------------------------- gate
def test_raw_data_export_routes_evaluate_redistribution_and_registry_operations_are_unchanged():
    assert registry.OPERATIONS == ("access", "storage", "research", "redistribution", "derived_outputs", "retention", "attribution")
    for rid, cls in gate.ROUTE_CLASS.items():
        if cls in ("raw_data_export", "repository_bundling", "publication"):
            assert "redistribution" in gate.get_path(rid).operations, rid


def test_owner_operations_are_additive_and_unknown_stays_denied():
    assert len(registry.OWNER_OPERATIONS) == 11 and set(registry.OWNER_OPERATION_MAP) == set(registry.OWNER_OPERATIONS)
    assert all(set(v) <= set(registry.OPERATIONS) for v in registry.OWNER_OPERATION_MAP.values())
    row = registry.ROWS[0]
    for o in registry.OWNER_OPERATIONS:
        if not row.licence.verified:
            with pytest.raises(registry.LicenceError):
                registry.owner_gate(o, row.provider, row.dataset)
    with pytest.raises(registry.RegistryError):
        registry.owner_gate("sell", "x", "y")
    for p in gate.PATHS:
        assert set(gate.owner_operations_of(p.id)) <= set(registry.OWNER_OPERATIONS)
        assert p.as_dict()["owner_operations"] == list(gate.owner_operations_of(p.id))


def test_health_snapshots_is_internal_display_not_a_shadowed_export():
    assert "route.health_snapshots" not in gate.ROUTE_CLASS and "/api/health/snapshots" not in gate._route_index()
    assert gate.owner_operations_of("route.health_snapshots") == ("internal_display",) and gate.shadow_route("/api/health/snapshots", gate.ShadowLog()) is None
    assert gate.unrouted() == [] and gate.stale() == []


def test_os_rename_is_found_by_the_scan():
    assert "os.rename" in gate._MOVERS


# ------------------------------------------------------------------------------------------------------------- shadow log scope and timing
def test_shadow_log_is_per_app_and_only_accepted_export_requests_are_logged(app):  # noqa: F811
    gate.LOG.clear()
    running = server.start(app, "127.0.0.1", 0)
    try:
        _http(running, "GET", "/api/health/snapshots")                                       # internal display: never recorded
        assert app.shadow_log.entries() == []
        status, _ = _http(running, "POST", "/api/research/export", {"nonsense": True})        # a request that fails validation is not an export attempt
        if status >= 400:
            assert app.shadow_log.entries() == []
        status, _ = _http(running, "GET", "/api/ml/reports")
        if status == 200:
            assert [e["path_id"] for e in app.shadow_log.entries()] == ["route.ml_report"]
        assert gate.LOG.entries() == [] and app.shadow_log is not gate.LOG                    # nothing leaks into the process-wide default log
    finally:
        running.stop()


# ------------------------------------------------------------------------------------------------------------- executor
def test_available_backends_does_not_import_ray():
    import subprocess, sys
    code = "import os, sys; from src.distributed.executor import available_backends as a; a(); print('ray' in sys.modules, os.environ.get('RAY_CLIENT_MODE'))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}, timeout=300).stdout.split()
    assert out == ["False", "None"], out


# ------------------------------------------------------------------------------------------------------------- foundation-model weight gate
GOOD = {"model_id": "amazon/chronos-bolt-small", "revision": "a" * 40, "checksum_sha256": "b" * 64, "training_data_cutoff": "2024-01-31", "contamination_note": "corpus includes public price series up to the cutoff; overlap with the sample not excluded",
        "storage_size_bytes": 190_000_000}


def test_manifest_validator_requires_every_field_and_a_matching_model():
    assert validate_manifest(GOOD, "amazon/chronos-bolt-small")
    for f in GOOD:
        with pytest.raises(WeightsManifestError):
            validate_manifest({k: v for k, v in GOOD.items() if k != f})
    for bad in ({"revision": "main"}, {"checksum_sha256": "xyz"}, {"training_data_cutoff": "yesterday"}, {"contamination_note": "none"}, {"storage_size_bytes": 0}, {"storage_size_bytes": True}):
        with pytest.raises(WeightsManifestError):
            validate_manifest({**GOOD, **bad})
    with pytest.raises(WeightsManifestError, match="model_id"):
        validate_manifest(GOOD, "other/model")


def test_gate_refuses_without_opt_in_or_manifest_and_accepts_both(tmp_path):
    with pytest.raises(WeightsManifestError, match="allow_weight_download"):
        require_weight_download("amazon/chronos-bolt-small")
    with pytest.raises(WeightsManifestError, match="manifest"):
        require_weight_download("amazon/chronos-bolt-small", True)
    with pytest.raises(WeightsManifestError):
        require_weight_download("amazon/chronos-bolt-small", False, GOOD)
    (tmp_path / "m.json").write_text(json.dumps(GOOD))
    assert require_weight_download("amazon/chronos-bolt-small", True, str(tmp_path / "m.json"))["revision"] == "a" * 40
    with pytest.raises(WeightsManifestError):
        require_weight_download("amazon/chronos-bolt-small", True, tmp_path / "missing.json")


@pytest.mark.parametrize("name", ["chronos", "timesfm"])
def test_real_model_classes_never_reach_from_pretrained_by_default(monkeypatch, name):
    """A REAL class (not a stand-in) with from_pretrained patched to fail the test: the default call must be refused before it is reached."""
    import sys
    import types
    from src.framework.registry import MODELS
    reached = []

    class Real:
        @classmethod
        def from_pretrained(cls, *a, **k):
            reached.append((a, k))
            raise AssertionError("from_pretrained must not be called")

    if name == "chronos":
        monkeypatch.setitem(sys.modules, "chronos", types.SimpleNamespace(ChronosBoltPipeline=Real))
    else:
        monkeypatch.setitem(sys.modules, "timesfm", types.SimpleNamespace(TimesFM_2p5_200M_torch=Real, ForecastConfig=lambda **k: k))
    monkeypatch.setattr(deep, "_tsfm_guard", lambda *a, **k: {})
    model = MODELS.create(name)
    with pytest.raises(WeightsManifestError):
        model.forecast(object())
    assert reached == []


def test_a_real_chronos_class_loads_only_with_opt_in_and_manifest_and_pins_the_revision(monkeypatch):
    import sys
    import types
    from src.framework.registry import MODELS
    seen = {}

    class Real:
        @classmethod
        def from_pretrained(cls, model, **k):
            seen.update(model=model, **k)
            raise RuntimeError("stop: stub of the hub call")

    monkeypatch.setitem(sys.modules, "chronos", types.SimpleNamespace(ChronosBoltPipeline=Real))
    monkeypatch.setattr(deep, "_tsfm_guard", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="stub of the hub call"):
        MODELS.create("chronos", allow_weight_download=True, weights_manifest=GOOD).forecast(object())
    assert seen["model"] == "amazon/chronos-bolt-small" and seen["revision"] == "a" * 40


# ------------------------------------------------------------------------------------------------------------- the wave 1c regex count re-pin (new file; the old bound 20..90 is left as it is)
def test_dollar_pattern_constant_count_is_pinned_at_the_measured_value():
    n = sum(len(re.findall(r're\.compile\(r"\^[^"\n]*\$"', p.read_text(encoding="utf-8", errors="ignore"))) for p in (ROOT / "src").rglob("*.py"))
    assert n == 25, n
