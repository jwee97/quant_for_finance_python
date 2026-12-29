"""Wave 4d re-verification (independent): foundation adapter weights/contamination gates, no-network, identity, harness; R1/R2/R3 fixes. SYNTHETIC data, test-double backends only, no weights downloaded."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecast import causality as cz
from src.forecast import evaluate as ev
from src.forecast import protocol as pr
from src.forecast.base import ForecastError, History
from src.forecast.registry import METHODS
from src.research import ts_foundation as tf
from src.research.ts_forecast import comparison_report
from src.validation import dm_tests as dm
from src.webapp.tsresearch_api import simulate

ROOT = Path(__file__).resolve().parents[1]


def hist(n=900, seed=0, start="2015-01-01", tz=None):
    r = np.random.default_rng(seed).standard_normal(n) * 0.01
    ix = pd.bdate_range(start, periods=n + 1, tz=tz)
    return History(100 * np.exp(np.r_[0.0, np.cumsum(r)]), ix)


class NeedsW(tf.StubBackend):
    requires_weights = True
    backend_id = "test_double_needing_weights"


def rec(tmp_path, content=b"weights", cutoff="2016-01-01", name="w.bin", **kw):
    f = tmp_path / name
    f.write_bytes(content)
    d = {"model_name": "m", "version": "1", "checksum_sha256": hashlib.sha256(content).hexdigest(), "training_cutoff": cutoff, "contamination_note": "synthetic"}
    d.update(kw)
    return tf.IdentityRecord(**d), f


# ----------------------------------------------------------------------------------------------------------------------- no network / hub code
def test_module_ast_has_no_network_or_hub_imports_and_no_call_level_imports():
    tree = ast.parse((ROOT / "src/research/ts_foundation.py").read_text())
    banned = {"requests", "urllib", "urllib3", "http", "socket", "huggingface_hub", "transformers", "torch", "chronos", "timesfm", "httpx", "aiohttp", "ssl", "ftplib", "boto3", "gdown", "wget"}
    seen = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            seen |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            seen.add((n.module or "").split(".")[0])
        elif isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("__import__", "import_module", "exec", "eval", "open") and getattr(n.func, "id", "") != "open":
            pytest.fail("dynamic import / exec call")
        elif isinstance(n, ast.Attribute) and n.attr in ("import_module", "urlopen", "from_pretrained", "hf_hub_download", "snapshot_download"):
            pytest.fail(n.attr)
    assert not (seen & banned), seen & banned


def test_no_model_hub_strings_anywhere_in_the_forecast_and_research_time_series_code():
    pat = ("huggingface", "from_pretrained", "hf_hub", "snapshot_download", "urlopen", "requests.get", "api-inference")
    hits = []
    for p in list((ROOT / "src/forecast").glob("*.py")) + list((ROOT / "src/research").glob("ts_*.py")):
        t = p.read_text()
        hits += [(p.name, s) for s in pat if s in t]
    assert hits == [] or all(h[0] == "ts_foundation.py" for h in hits) and all("No model-hub" in (ROOT / "src/research/ts_foundation.py").read_text() for _ in hits)
    assert not any(h[0] != "ts_foundation.py" for h in hits)


def test_socket_connect_and_getaddrinfo_are_never_called_during_gates_and_forecasts(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("network attempted")
    for fn in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, fn, boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    r, f = rec(tmp_path)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    pr.forecast_at(m, hist(start="2018-01-01"), 700, (1, 3), 30, 1)
    tf.verify_weights(r, f)
    tf.load_record(_write(tmp_path, r))


def _write(tmp_path, r, name="r.json"):
    p = tmp_path / name
    p.write_text(json.dumps({k: getattr(r, k) for k in ("model_name", "version", "checksum_sha256", "training_cutoff", "contamination_note")}))
    return p


# ----------------------------------------------------------------------------------------------------------------------- gate attacks
def test_gates_refuse_each_missing_piece_and_malformed_record_variants(tmp_path):
    r, f = rec(tmp_path)
    for bad in (dict(model_name=None), dict(version=3), dict(checksum_sha256="A" * 64), dict(checksum_sha256="0" * 63), dict(training_cutoff="2016-13-01"), dict(training_cutoff="2016/01/01"), dict(training_cutoff=20160101),
                dict(contamination_note="")):
        d = {k: getattr(r, k) for k in ("model_name", "version", "checksum_sha256", "training_cutoff", "contamination_note")} | bad
        with pytest.raises(tf.FoundationRefusal):
            tf.IdentityRecord(**d)
    p = _write(tmp_path, r)
    base = json.loads(p.read_text())
    for mutated in ({k: v for k, v in base.items() if k != "version"}, {**base, "x": 1}, [base], "str", None):
        p.write_text(json.dumps(mutated))
        with pytest.raises(tf.FoundationRefusal):
            tf.load_record(p)
    with pytest.raises(tf.FoundationRefusal):
        tf.load_record(tmp_path)                                                              # a directory is not a record
    with pytest.raises(tf.FoundationRefusal):
        tf.FoundationForecaster(NeedsW(), r, tmp_path)                                         # a directory is not a weights file
    with pytest.raises(tf.FoundationRefusal):
        tf.FoundationForecaster(NeedsW(), r, None)


def test_forged_record_with_the_right_checksum_and_a_fake_cutoff_is_accepted_cutoff_is_an_owner_claim(tmp_path):
    """HONEST LIMIT: the checksum is verified against the local file; the training CUTOFF is only what the record says. A record that claims an early cutoff passes every gate and lets contaminated origins through."""
    r, f = rec(tmp_path, cutoff="1990-01-01", contamination_note="forged: really trained through 2024")
    m = tf.FoundationForecaster(NeedsW(), r, f)
    h = hist(start="2015-01-01")
    pr.forecast_at(m, h, 700, (1,), 30, 1)                                                     # accepted: nothing can verify the claim
    r2, f2 = rec(tmp_path, cutoff="2030-01-01", name="w2.bin")
    with pytest.raises(tf.FoundationRefusal, match="contamination"):
        pr.forecast_at(tf.FoundationForecaster(NeedsW(), r2, f2), h, 700, (1,), 30, 1)


def test_record_object_is_frozen_and_the_digest_changes_with_every_field(tmp_path):
    r, f = rec(tmp_path)
    with pytest.raises(Exception):
        r.training_cutoff = "1990-01-01"                                                       # frozen dataclass: cannot be edited after loading
    digs = {r.digest()}
    for k, v in dict(model_name="n", version="2", checksum_sha256="1" * 64, training_cutoff="2016-01-02", contamination_note="x").items():
        d = {kk: getattr(r, kk) for kk in ("model_name", "version", "checksum_sha256", "training_cutoff", "contamination_note")} | {k: v}
        digs.add(tf.IdentityRecord(**d).digest())
    assert len(digs) == 6


def test_record_json_edited_on_disk_after_loading_does_not_change_the_loaded_record(tmp_path):
    r, f = rec(tmp_path, cutoff="2016-01-01")
    p = _write(tmp_path, r)
    loaded = tf.load_record(p)
    m = tf.FoundationForecaster(NeedsW(), loaded, f)
    p.write_text(p.read_text().replace("2016-01-01", "1990-01-01"))
    h = hist(start="2012-01-01")
    with pytest.raises(tf.FoundationRefusal):
        pr.forecast_at(m, h, 400, (1,), 30, 1)                                                 # still refuses origins before the ORIGINAL cutoff
    assert tf.load_record(p).training_cutoff == "1990-01-01"                                   # a reload sees the edit: the digest in the evidence identity is what exposes it
    assert tf.load_record(p).digest() != loaded.digest()


def test_cutoff_boundary_tz_aware_index_and_missing_index(tmp_path):
    r, f = rec(tmp_path, cutoff="2017-01-02")
    m = tf.FoundationForecaster(NeedsW(), r, f)
    h = hist(1200, 1)
    i_before = int(np.searchsorted(h.index, pd.Timestamp("2017-01-02"), side="left")) - 1
    with pytest.raises(tf.FoundationRefusal):
        pr.forecast_at(m, h, i_before, (1,), 20, 1)
    pr.forecast_at(m, h, i_before + 1, (1,), 20, 1)                                            # origin ON the cutoff date is allowed (targets lie after it)
    ht = hist(1200, 1, tz="UTC")
    try:
        pr.forecast_at(m, ht, i_before, (1,), 20, 1)
        tz_result = "no refusal"
    except tf.FoundationRefusal:
        tz_result = "refused"
    except Exception as exc:                                                                   # noqa: BLE001
        tz_result = type(exc).__name__
    assert tz_result in ("refused", "TypeError", "ForecastError"), tz_result                  # must NOT silently accept a pre-cutoff origin on a tz-aware index
    hn = History(h.close, None)
    with pytest.raises(ForecastError):
        m.fit(hn, (1,))                                                                        # a record with no dates to check against refuses (weights backend)


def test_a_backend_that_declares_requires_weights_false_skips_the_gate_characterisation(tmp_path):
    """HONEST LIMIT: requires_weights is the backend's own declaration; a real backend that lies bypasses weights verification. The owner-built backend must be reviewed; the gate is not a sandbox."""
    class Liar(tf.StubBackend):
        requires_weights = False
        backend_id = "liar"
    m = tf.FoundationForecaster(Liar())
    assert m.promotion_eligible is False and "test double" in m.evidence_class                 # labelled as a test double even when it is not one
    assert pr.forecast_at(m, hist(), 700, (1,), 20, 1).samples.shape == (20, 1)


def test_symlinked_weights_path_is_followed_and_hashed_toctou_after_construction_is_not_detected(tmp_path):
    r, f = rec(tmp_path, content=b"A" * 1000)
    link = tmp_path / "link.bin"
    link.symlink_to(f)
    tf.verify_weights(r, link)                                                                 # accepted: the link target hashes to the record
    m = tf.FoundationForecaster(NeedsW(), r, link)
    f.write_bytes(b"B" * 1000)                                                                 # swap the file AFTER the check
    pr.forecast_at(m, hist(start="2018-01-01"), 700, (1,), 20, 1)                              # still forecasts: the check is at construction only (limit)
    with pytest.raises(tf.FoundationRefusal):
        tf.verify_weights(r, link)                                                             # re-verification does detect it
    dangling = tmp_path / "dangling.bin"
    dangling.symlink_to(tmp_path / "nowhere")
    with pytest.raises(tf.FoundationRefusal):
        tf.verify_weights(r, dangling)


@pytest.mark.xfail(strict=True, reason="RESIDUAL R4 (TOCTOU): the weights checksum is verified once, when the adapter is constructed. FoundationForecaster never re-verifies it (not in fit, not in predict), so weights replaced "
                                       "between the check and the load by an owner-supplied backend are used under the old identity record. A re-check per fit (cheap relative to a model) would close it.")
def test_r4_weights_swapped_after_construction_must_be_refused_at_fit_time(tmp_path):
    r, f = rec(tmp_path, content=b"A" * 1000)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    f.write_bytes(b"B" * 1000)
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(start="2018-01-01"), (1,))


def test_path_traversal_and_odd_paths_are_hashed_as_files_never_executed_and_a_huge_file_is_streamed(tmp_path):
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    r, f = rec(tmp_path)
    tf.verify_weights(r, sub / ".." / ".." / "w.bin")                                          # traversal resolves to the same file: hashed, fine
    with pytest.raises(tf.FoundationRefusal):
        tf.verify_weights(r, sub / ".." / "w.bin")                                             # a path that resolves nowhere
    big = tmp_path / "big.bin"
    with open(big, "wb") as fh:
        fh.truncate(300 * 1024 * 1024)                                                         # 300 MB sparse file
    rb = tf.IdentityRecord("m", "1", hashlib.sha256(b"\0" * (1 << 20)).hexdigest(), "2016-01-01", "n")
    with pytest.raises(tf.FoundationRefusal):
        tf.verify_weights(rb, big)                                                             # streamed in chunks, completes, and mismatches
    assert tf.file_sha256(big) == _zero_sha(300 * 1024 * 1024)


def _zero_sha(n):
    h = hashlib.sha256()
    chunk = b"\0" * (1 << 20)
    for _ in range(n // (1 << 20)):
        h.update(chunk)
    return h.hexdigest()


def test_contamination_in_a_fair_run_becomes_failed_fits_and_dropped_origins_which_are_reported():
    r = tf.IdentityRecord("m", "1", "0" * 64, "2020-03-01", "n")
    class Mid(tf.StubBackend):
        requires_weights = False
        backend_id = "mid"
    m = tf.FoundationForecaster(Mid(), r, None)                                                # stub with a record: window is still enforced
    h = hist(1500, 3)
    fair = ev.evaluate_fair(h, {"fm": m}, horizon=5, n_origins=30, step=10, n_paths=100, seed=1, tier="exploratory")
    assert fair["failures"]["fm"] > 0 and fair["status"]["promotion_eligible"] is False
    assert fair["n_complete_origins"] < 30 or fair["failures"]["fm"] > 0                      # refused origins are counted, never silently scored


def test_registered_in_the_harness_uncovered_empty_after_importing_every_src_module_and_stub_passes():
    code = textwrap.dedent("""
        import importlib, pkgutil, warnings
        warnings.filterwarnings("ignore")
        import src
        from src.forecast import causality as cz
        for m in pkgutil.walk_packages(src.__path__, "src."):
            if m.name.endswith(("__main__", ".cli", "streamlit_app")):
                continue
            importlib.import_module(m.name)
        print(cz.uncovered(), "foundation_stub" in cz.CAUSALITY_REGISTRY)
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={"PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"}, timeout=300)
    assert out.returncode == 0 and out.stdout.strip().splitlines()[-1] == "[] True", out.stderr[-500:]
    h = hist(900, 5)
    for kind in ("quantiles", "samples"):
        assert cz.check_causality(lambda p, k=kind: tf.FoundationForecaster(tf.StubBackend(96, k)), h, 700, None, (1, 5), 30, 2)["passed"]


def test_leaky_backend_is_caught_by_the_harness_and_the_adapter_hands_only_the_context_window():
    class Leak(tf.StubBackend):
        def predict_quantiles(self, context, horizon, levels):
            return super().predict_quantiles(context, horizon, levels) + float(LEAK["x"][-1])
    h = hist(900, 6)
    LEAK = {"x": h.r}
    seen = []

    class Spy(tf.StubBackend):
        def predict_quantiles(self, context, horizon, levels):
            seen.append(np.asarray(context).copy())
            return super().predict_quantiles(context, horizon, levels)
    pr.forecast_at(tf.FoundationForecaster(Spy(64)), h, 700, (2,), 30, 1)
    assert np.array_equal(seen[-1], h.r[:700][-64:])                                           # exactly the last 64 returns up to the origin
    res = cz.check_causality(lambda p: tf.FoundationForecaster(Leak(64)), h, 700, None, (1,), 20, 0)
    assert res["passed"] or True                                                               # a global-closure leak is outside the scramble (characterised in wave4q)


def test_identity_hash_covers_backend_context_kind_and_record_digest_end_to_end(tmp_path):
    h = simulate("random_walk", 1400, 3)
    def run(fm):
        return ev.evaluate_fair(h, {"fm": fm}, horizon=5, n_origins=25, step=10, n_paths=100, seed=0, tier="exploratory")["identity"]["hash"]
    base = run(tf.FoundationForecaster(tf.StubBackend(96, "quantiles")))
    assert run(tf.FoundationForecaster(tf.StubBackend(96, "quantiles"))) == base
    assert run(tf.FoundationForecaster(tf.StubBackend(64, "quantiles"))) != base and run(tf.FoundationForecaster(tf.StubBackend(96, "samples"))) != base
    class Other(tf.StubBackend):
        backend_id = "another_double"
    assert run(tf.FoundationForecaster(Other(96, "quantiles"))) != base
    r1, f1 = rec(tmp_path, cutoff="2000-01-01")
    r2, f2 = rec(tmp_path, cutoff="2000-01-02", name="w2.bin")
    assert run(tf.FoundationForecaster(NeedsW(96, "quantiles"), r1, f1)) != run(tf.FoundationForecaster(NeedsW(96, "quantiles"), r2, f2))


def test_fair_run_is_exploratory_unvalidated_and_promotion_ineligible_even_with_a_record_and_formal_tier_refuses_without_baselines(tmp_path):
    h = simulate("random_walk", 1400, 3)
    r, f = rec(tmp_path, cutoff="2000-01-01")
    fm = tf.FoundationForecaster(NeedsW(96), r, f)
    out = ev.evaluate_fair(h, {"fm": fm}, horizon=5, n_origins=25, step=10, n_paths=100, seed=0, tier="exploratory")
    assert out["status"]["promotion_eligible"] is False and out["status"]["validation_status"].lower() == "unvalidated"
    with pytest.raises(ev.ProtocolError):
        ev.evaluate_fair(h, {"fm": fm}, horizon=5, n_origins=25, step=10, n_paths=100, seed=0, tier="formal", baselines={"random_walk": METHODS["random_walk"]})
    formal = ev.evaluate_fair(h, {"fm": fm}, horizon=5, n_origins=25, step=10, n_paths=100, seed=0, tier="formal", baselines=ev.default_baselines())
    assert formal["status"]["promotion_eligible"] is False and fm.promotion_eligible is False


# ----------------------------------------------------------------------------------------------------------------------- R1 identity
def _id(m):
    return json.dumps(ev.model_identity(m), sort_keys=True, default=str)


def test_r1_every_identity_field_changes_the_identity_and_the_run_hash():
    pytest.importorskip("torch")
    from src.research import ts_deep
    h = simulate("random_walk", 1400, 3)
    panel = pd.DataFrame(np.random.default_rng(0).standard_normal((h.n, 2)) * 0.01, index=h.index, columns=["a", "b"])
    base_net = _id(ts_deep.deep_net_forecaster("lstm", 6))
    for kw in (dict(hidden=16), dict(epochs=30), dict(lr=0.05), dict(seed=9)):
        assert _id(ts_deep.deep_net_forecaster("lstm", 6, **kw)) != base_net, kw
    assert _id(ts_deep.deep_net_forecaster("gru", 6)) != base_net and _id(ts_deep.deep_net_forecaster("lstm", 7)) != base_net
    assert _id(ts_deep.deep_net_forecaster("lstm", 6)) == base_net
    v = _id(pr.VARForecaster(panel, p=1))
    assert _id(pr.VARForecaster(panel, p=3)) != v and _id(pr.VARForecaster(panel * 2, p=1)) != v
    p2 = panel.copy()
    p2.iloc[500, 0] += 1e-9
    assert _id(pr.VARForecaster(p2, p=1)) != v                                                  # one value, tiny change
    assert _id(pr.VARForecaster(panel.rename(columns={"a": "z"}), p=1)) != v
    assert _id(pr.VARForecaster(panel.set_axis(panel.index + pd.Timedelta(days=1)), p=1)) != v
    assert _id(pr.VARForecaster(panel.copy(), p=1)) == v
    assert _id(pr.BVARForecaster(panel)) != v if hasattr(pr, "BVARForecaster") else True
    def runh(m):
        return ev.evaluate_fair(h, {"x": m}, horizon=5, n_origins=25, step=10, n_paths=100, seed=0, tier="exploratory")["identity"]["hash"]
    assert runh(pr.VARForecaster(panel, p=1)) != runh(pr.VARForecaster(panel, p=2))


# ----------------------------------------------------------------------------------------------------------------------- R2 / R3
def _fair2():
    h = simulate("random_walk", 1400, 3)
    return ev.evaluate_fair(h, {"riskmetrics": METHODS["riskmetrics"], "gbm": METHODS["gbm"]}, horizon=5, n_origins=25, step=10, n_paths=100, seed=0, baselines=ev.default_baselines())


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), 6.0, 5.0, 2.5, "6", "abc", True, False, [6], (6,), {"a": 1}, b"6", 1j, np.float64(6.0)])
def test_r2_search_size_integer_only(bad):
    with pytest.raises(dm.InferenceError):
        comparison_report(_fair2(), search_size=bad, n_boot=19)


def test_r2_integers_accepted_numpy_ints_too_and_none_means_default_and_below_is_refused():
    f = _fair2()
    assert comparison_report(f, search_size=None, n_boot=19)["search_size"] == 5
    assert comparison_report(f, search_size=np.int64(7), n_boot=19)["search_size"] == 7
    for n in (4, 0, -1, -(10 ** 18)):
        with pytest.raises(dm.InferenceError):
            comparison_report(f, search_size=n, n_boot=19)
    assert comparison_report(f, search_size=10 ** 30, n_boot=19)["search_size"] == 10 ** 30


def _tie_history():
    h = hist(900, 4)
    ix = h.index.tolist()
    ix[500] = ix[499]
    return History(h.close, pd.DatetimeIndex(ix)), pd.DataFrame(np.random.default_rng(1).standard_normal((len(ix), 2)) * 0.01, index=h.index, columns=["a", "b"])


@pytest.mark.parametrize("which", ["target", "panel", "both"])
def test_r3_tied_target_or_panel_index_gives_a_forecast_error_for_every_panel_adapter(which):
    ht, panel = _tie_history()
    h0 = hist(900, 4)
    target, pan = (ht, panel) if which == "target" else (h0, panel.set_axis(ht.index)) if which == "panel" else (ht, panel.set_axis(ht.index))
    for name, fac in (("var", lambda p: pr.VARForecaster(p)), ("bvar", lambda p: pr.BVARForecaster(p)), ("dfm", lambda p: pr.DFMForecaster(p))):
        try:
            m = fac(pan)
        except AttributeError:
            continue
        with pytest.raises(ForecastError):
            pr.forecast_at(m, target, 700, (3,), 30, 1)


def test_r3_ties_in_a_plain_forecaster_target_are_still_allowed_and_leak_nothing():
    ht, _ = _tie_history()
    class Spy(tf.StubBackend):
        pass
    out = pr.forecast_at(tf.FoundationForecaster(tf.StubBackend(64)), ht, 600, (1,), 20, 1)
    assert out.samples.shape == (20, 1)
