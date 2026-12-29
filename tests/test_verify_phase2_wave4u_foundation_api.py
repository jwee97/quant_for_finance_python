"""Wave 4u independent verification: foundation-adapter weight races after the Wave 4f R4 fix (new races, the honest stat-key residual), contamination boundary, no network; and the /api/tsresearch/arima route:
strict bodies, independent recomputation against statsmodels, labels. Test doubles and synthetic data only; no weights, no network."""
from __future__ import annotations

import ast
import hashlib
import os
import pathlib

import numpy as np
import pytest

from src.forecast.base import ForecastError
from src.research import ts_foundation as tf
from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401
from tests.test_verify_phase2_wave4s_foundation import NeedsW, hist, rec

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run_fit_predict(m, h):
    s = m.fit(h, (1,))
    return m.predict(s, h, (1,), 20, np.random.default_rng(0))


# -------------------------------------------------------------------------------------------------------------- weight races
def test_every_detectable_swap_is_refused_at_fit_and_predict_on_a_fresh_instance_each(tmp_path):
    h = hist()
    cases = {}
    for name in ("truncate", "append", "replace_same_size", "replace_then_restore_mtime", "delete", "dir_instead_of_file"):
        d = tmp_path / name
        d.mkdir()
        r, f = rec(d, content=b"A" * 1000)
        m = tf.FoundationForecaster(NeedsW(), r, f)
        run_fit_predict(m, h)                                                        # verified, cached
        st = os.stat(f)
        if name == "truncate":
            f.write_bytes(b"A" * 999)
        elif name == "append":
            f.write_bytes(b"A" * 1000 + b"z")
        elif name == "replace_same_size":
            o = d / "o.bin"
            o.write_bytes(b"B" * 1000)
            os.replace(o, f)
        elif name == "replace_then_restore_mtime":
            o = d / "o.bin"
            o.write_bytes(b"B" * 1000)
            os.utime(o, ns=(st.st_atime_ns, st.st_mtime_ns))
            os.replace(o, f)                                                          # new inode: key changes even with identical size and mtime
        elif name == "delete":
            f.unlink()
        else:
            f.unlink()
            f.mkdir()
        cases[name] = m
    for name, m in cases.items():
        with pytest.raises((tf.FoundationRefusal, ForecastError), match=".+"):
            m.fit(h, (1,))
        with pytest.raises((tf.FoundationRefusal, ForecastError), match=".+"):
            m.predict({"origin": None}, h, (1,), 20, np.random.default_rng(0))


def test_swap_and_swap_back_between_calls_is_allowed_and_a_forged_record_does_not_help(tmp_path):
    r, f = rec(tmp_path, content=b"A" * 1000)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    run_fit_predict(m, hist())
    f.write_bytes(b"B" * 1000)
    with pytest.raises(tf.FoundationRefusal):
        m.fit(hist(), (1,))
    f.write_bytes(b"A" * 1000)                                                       # content restored: the hash is the identity, so it passes again
    run_fit_predict(m, hist())
    # an attacker who rewrites the weights AND swaps the record object attribute still has to hash to the new record's checksum, which the record digest in the run identity exposes
    forged = tf.IdentityRecord("m", "1", hashlib.sha256(b"B" * 1000).hexdigest(), "2016-01-01", "synthetic")
    f.write_bytes(b"B" * 1000)
    m2 = tf.FoundationForecaster(NeedsW(), forged, f)
    assert m2.record_digest != m.record_digest


@pytest.mark.xfail(strict=True, reason="RESIDUAL R5 (stated in the code and the tracker limitations): the re-check caches the SHA-256 against (resolved path, size, mtime_ns, inode, device). A writer that rewrites the file "
                   "IN PLACE and restores size and mtime_ns (os.utime) leaves the key unchanged, so the changed weights are used under the old identity record. Detecting it needs a hash per call "
                   "(cost proportional to the weights size) or an immutable/handle-based load. Fails under --runxfail: no refusal.")
def test_pin_in_place_rewrite_preserving_size_mtime_and_inode_is_refused(tmp_path):
    r, f = rec(tmp_path, content=b"A" * 1000)
    m = tf.FoundationForecaster(NeedsW(), r, f)
    run_fit_predict(m, hist())
    st = os.stat(f)
    with open(f, "r+b") as fh:
        fh.write(b"B" * 1000)
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert (os.stat(f).st_size, os.stat(f).st_mtime_ns, os.stat(f).st_ino) == (st.st_size, st.st_mtime_ns, st.st_ino)
    with pytest.raises(tf.FoundationRefusal):
        run_fit_predict(m, hist())


def test_a_backend_that_reads_the_file_itself_after_the_check_is_outside_the_guarantee_stated_honestly():
    src = (ROOT / "src/research/ts_foundation.py").read_text()
    assert "swaps the file between the check and the backend's own read" in src and "not detected" in src      # the limitation is in the code, not hidden


def test_no_record_with_a_weights_path_and_no_weights_backend_refuses(tmp_path):
    r, f = rec(tmp_path)
    class Quiet(tf.StubBackend):
        requires_weights = False
        backend_id = "quiet"
    with pytest.raises(tf.FoundationRefusal):
        tf.FoundationForecaster(Quiet(), None, f)
    with pytest.raises(tf.FoundationRefusal):
        tf.FoundationForecaster(NeedsW(), None, f)
    wrong = tf.IdentityRecord("m", "1", "0" * 64, "2016-01-01", "x")
    with pytest.raises(tf.FoundationRefusal):
        tf.FoundationForecaster(NeedsW(), wrong, f)


def test_contamination_boundary_origin_on_or_after_cutoff_allowed_before_refused_tz_and_naive(tmp_path):
    r, f = rec(tmp_path, cutoff="2016-01-01")
    m = tf.FoundationForecaster(NeedsW(), r, f)
    ok = hist(300, start="2016-01-01")                                                # last index well after the cutoff
    m.predict(m.fit(ok, (1,)), ok, (1,), 10, np.random.default_rng(0))
    early = hist(300, start="2014-01-01")                                             # origin = 2015: before the cutoff
    with pytest.raises(tf.FoundationRefusal, match="contamination"):
        m.predict({"origin": None}, early, (1,), 10, np.random.default_rng(0))
    with pytest.raises(tf.FoundationRefusal, match="contamination"):
        m.predict({"origin": None}, hist(300, start="2014-01-01", tz="UTC"), (1,), 10, np.random.default_rng(0))
    tf.check_evaluation_window(r, "2016-01-01")                                       # origin == cutoff is allowed
    with pytest.raises(tf.FoundationRefusal):
        tf.check_evaluation_window(r, "2015-12-31")
    with pytest.raises(tf.FoundationRefusal):
        tf.check_evaluation_window(None, "2020-01-01")
    for bad in ("2016-13-01", "2016-1-1 25:00", "", None, 5):
        with pytest.raises(Exception):
            tf.check_evaluation_window(r, bad)


def test_adapter_module_has_no_network_hub_or_model_download_code_and_every_import_is_top_level():
    tree = ast.parse((ROOT / "src/research/ts_foundation.py").read_text())
    banned = {"requests", "urllib", "urllib3", "http", "socket", "huggingface_hub", "transformers", "torch", "chronos", "timesfm", "httpx", "aiohttp", "ssl", "subprocess", "ftplib", "boto3"}
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            mods.add(n.module.split(".")[0])
    assert not (mods & banned), mods & banned
    assert not any(isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("__import__", "exec", "eval") for n in ast.walk(tree))


# ---------------------------------------------------------------------------------------------------------------------- API
ARIMA = "/api/tsresearch/arima"


def test_arima_route_numbers_equal_statsmodels_recomputed_from_the_route_own_seeded_series(live):  # noqa: F811
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from src.webapp.tsresearch_arima import simulate_arma
    st, r = post(live, {"dgp": "arma", "n": 300, "phi": 0.5, "theta": 0.2, "p": 1, "d": 0, "q": 1, "steps": 6, "alpha": 0.1, "seed": 4}, ARIMA)
    assert st == 200
    y, _ = simulate_arma("arma", 300, 0.5, 0.2, 4)
    par = np.array([r["mean"] * (1 - r["ar"][0]), r["ar"][0], r["ma"][0], r["sigma2"]])
    o = SARIMAX(y.values, order=(1, 0, 1), trend="c")
    assert abs(r["loglik"] - o.loglike(par)) < 1e-6
    fo = o.smooth(par).get_forecast(6)
    assert np.allclose([f["mean"] for f in r["forecast"]], fo.predicted_mean, atol=1e-6)
    ci = fo.conf_int(alpha=0.1)
    assert np.allclose([f["lower"] for f in r["forecast"]], ci[:, 0], atol=1e-6)
    assert r["aic"] == pytest.approx(-2 * r["loglik"] + 2 * 4, abs=1e-8) and r["source"] == "simulated"
    assert "exploratory" in str(r["status"]).lower() or "unvalidated" in str(r["status"]).lower()
    assert "simulat" in str(r["evidence_class"]).lower() or "synthetic" in str(r["evidence_class"]).lower() or "mechanism" in str(r["evidence_class"]).lower()


@pytest.mark.parametrize("field,bad", [("n", 300.0), ("n", True), ("n", None), ("n", "300"), ("p", 1.0), ("d", 0.0), ("q", False), ("steps", 5.0), ("lags", 10.0), ("seed", 1.0), ("seed", None), ("steps", [5]),
                                       ("phi", True), ("phi", "0.5"), ("alpha", None), ("alpha", float("nan")), ("trend", 1), ("dgp", ["arma"]), ("missing", None), ("n", 10 ** 400)])
def test_arima_strict_bodies_refuse_every_wrong_type(live, field, bad):  # noqa: F811
    body = ('{"%s": %s}' % (field, "NaN" if isinstance(bad, float) and bad != bad else __import__("json").dumps(bad))).encode()
    st, r = post(live, body, ARIMA)
    assert st == 400 and "error" in r, (field, bad, st, r)


@pytest.mark.parametrize("raw", [b'{"n": 300, "n": 301}', b'{"phi": 0.5, "phi": 0.6}', b'{"nope": 1}', b'[]', b'"x"', b'{"n": 99}', b'{"n": 1501}', b'{"steps": 0}', b'{"steps": 61}', b'{"alpha": 0.6}', b'{"p": 0, "q": 0, "d": 0}' if False else b'{"seed": -1}'])
def test_arima_duplicate_keys_unknown_fields_wrong_containers_and_bounds_are_400(live, raw):  # noqa: F811
    st, r = post(live, raw, ARIMA)
    assert st == 400 and "error" in r, (raw, st, r)


def test_arima_degenerate_but_valid_requests_give_json_errors_not_500(live):  # noqa: F811
    for body in ({"dgp": "white_noise", "p": 3, "q": 3, "n": 100}, {"dgp": "integrated", "d": 0, "n": 100}, {"d": 2, "n": 100, "p": 0, "q": 0}, {"missing": "interior"}, {"p": 0, "q": 0, "d": 0, "dgp": "white_noise", "trend": "n"}):
        st, r = post(live, body, ARIMA)
        assert st in (200, 400) and (st == 200 or "error" in r), (body, st, r)
        if st == 200:
            assert np.isfinite(r["loglik"]) and all(np.isfinite(f["se"]) for f in r["forecast"])


# --------------------------------------------------------------------------------------------------------- P29.1.01 adapters
def test_every_adapter_and_the_foundation_adapter_pass_the_scramble_future_test_and_their_samples_score_with_an_independent_crps_and_pinball():
    import pandas as pd
    from src.forecast import causality as C
    from src.forecast import protocol as P
    from src.forecast import scoring
    from src.forecast.base import History
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.01, (900, 3))
    idx = pd.bdate_range("2017-01-02", periods=900)
    h = History(100 * np.exp(np.cumsum(r[:, 0])), idx)
    panel = pd.DataFrame(r[:, 1:], index=idx, columns=["a", "b"])
    lv = pd.DataFrame(np.cumsum(r[:, 1:], axis=1), index=idx, columns=["a", "b"])
    for name in ("var", "bvar", "vecm", "dfm"):
        res = C.check_causality(C.CAUSALITY_REGISTRY[name], h, 700, lv if name == "vecm" else panel, (1, 5), 40, 0)
        assert res["passed"] and res["max_abs_diff"] == 0.0, (name, res)
        fc = P.forecast_at(C.CAUSALITY_REGISTRY[name](lv if name == "vecm" else panel), h, 700, (1, 5), 60, 0)
        assert fc.samples.shape[0] == 60 and np.isfinite(fc.samples).all()
        y = float(fc.samples.mean())
        s = fc.samples[:, 0]
        # independent energy-form CRPS and pinball from the definitions
        crps_def = np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :]))
        assert abs(float(scoring.crps(s[None, :], [y], fair=False)[0]) - crps_def) < 1e-9
        qs = (0.1, 0.5, 0.9)
        q = np.quantile(s, qs)
        mine = np.array([max(a_ * (y - qq), (a_ - 1) * (y - qq)) for a_, qq in zip(qs, q)])
        assert np.allclose(scoring.pinball(s[None, :], [y], qs)[0], mine, atol=1e-12)
    r2, f = rec(pathlib.Path(__import__("tempfile").mkdtemp()))
    fac = lambda _p: tf.FoundationForecaster(NeedsW(), r2, f)  # noqa: E731
    h2 = History(h.close, pd.bdate_range("2018-01-01", periods=len(h.close)))
    res = C.check_causality(fac, h2, 700, None, (1, 5), 40, 0)
    assert res["passed"] and res["max_abs_diff"] == 0.0
