"""Round-3 verification: the external-alpha input of the portfolio engine (point-in-time, strict, independent recomputation) and the hand-off table/audit hygiene."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.webapp import portfolio_engine_common as pec
from src.webapp.api import ApiError
from tests.test_pfe_api import P, app, post  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
BASE = {"source": "simulated", "n_obs": 400, "n_assets": 4, "seed": 1, "mu_method": "external", "alpha_asof": "2016-03-01", "alpha_ic": 0.05, "alpha_text": "S1:1.5, S2:-0.5, S3:0.2, S4:-1.1"}
KINDS = ("mean_variance", "max_sharpe", "robust")


def weights(r):
    out = []
    for b in r["blocks"]:
        if b["type"] == "table" and "weight" in " ".join(map(str, b.get("columns", []))).lower():
            out.append(b["rows"])
    return out


@pytest.mark.parametrize("kind", KINDS)
def test_rewriting_the_future_after_the_signal_date_changes_nothing_bit_for_bit(app, monkeypatch, kind):  # noqa: F811
    body = {**BASE, "kind": kind}
    base, _ = post(app, "construct", body)
    real = pec.load

    def future_rewritten(a, p, min_assets=3):
        ctx = real(a, p, min_assets)
        R = ctx.returns.copy()
        R.loc[R.index > pd.Timestamp(body["alpha_asof"])] = np.random.default_rng(9).standard_normal(R.loc[R.index > pd.Timestamp(body["alpha_asof"])].shape) * 0.2      # violent, different future
        ctx.returns = R
        return ctx

    import src.webapp.portfolio_engine_api as api_mod
    monkeypatch.setattr(pec, "load", future_rewritten)
    if hasattr(api_mod, "load"):
        monkeypatch.setattr(api_mod, "load", future_rewritten)
    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("src.webapp.portfolio_engine") and getattr(mod, "load", None) is real:
            monkeypatch.setattr(mod, "load", future_rewritten)
    rew, _ = post(app, "construct", body)
    assert weights(base) and weights(base) == weights(rew), "the weights moved when only the future changed"
    # control: rewriting the PAST does change them (the test is able to fail)
    def past_rewritten(a, p, min_assets=3):
        ctx = real(a, p, min_assets)
        R = ctx.returns.copy()
        R.iloc[:150] = np.random.default_rng(3).standard_normal(R.iloc[:150].shape) * 0.05
        ctx.returns = R
        return ctx
    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("src.webapp.portfolio_engine") and getattr(mod, "load", None) is future_rewritten:
            monkeypatch.setattr(mod, "load", past_rewritten)
    past, _ = post(app, "construct", body)
    assert weights(past) != weights(base)


def test_mu_equals_ic_times_volatility_times_z_by_independent_recomputation(app):  # noqa: F811
    ctx = pec.load(app, {"source": "simulated", "n_obs": 400, "n_assets": 4, "seed": 1, "mean_daily": 0.0003, "mean_dispersion": 0.0002, "n_factors": 2, "tails": "normal", "horizon": 21}, 3) if False else None
    from tests.test_pfe_api import P as _P  # noqa: F401
    # build the context the way the API does, from the catalogue defaults
    cat = app.extra_get[P + "catalog"]({})
    kd = next(k for k in cat["tabs"]["construct"] if k["id"] == "mean_variance")
    defaults = {f["key"]: f["default"] for f in kd["fields"]}
    p = {**defaults, **{k: v for k, v in BASE.items()}, "horizon": 21}
    ctx = pec.load(app, p, 3)
    win, mu, notes = pec.external_alpha(ctx, p)
    R = ctx.returns
    sel = R.loc[:pd.Timestamp(p["alpha_asof"])]
    assert win.equals(sel)
    z = pd.Series({"S1": 1.5, "S2": -0.5, "S3": 0.2, "S4": -1.1})
    expect = 0.05 * (sel.to_numpy().std(axis=0, ddof=1) * math.sqrt(21)) * z.reindex(R.columns).to_numpy()
    assert np.allclose(mu.to_numpy(), expect, rtol=1e-12, atol=1e-15)
    assert any("not evidence" in n for n in notes) and any("EXTERNAL ALPHA" in n for n in notes)


@pytest.mark.parametrize("kind", KINDS)
def test_garbage_in_every_alpha_field_is_a_400_never_a_500(app, kind):  # noqa: F811
    bad = [{"alpha_text": 5}, {"alpha_text": ["S1:1"]}, {"alpha_text": None}, {"alpha_text": "S1:1," * 2000}, {"alpha_asof": 5}, {"alpha_asof": "9" * 400}, {"alpha_asof": "2016-13-45"}, {"alpha_asof": "0001-01-01"}, {"alpha_asof": "2016-03-01T00:00"},
           {"alpha_ic": "x"}, {"alpha_ic": True}, {"alpha_ic": 1e999}, {"alpha_ic": -0.1}, {"alpha_ic": 0.6}, {"alpha_ic": 10 ** 400}, {"alpha_ic": None}, {"alpha_origin": "forged"}, {"alpha_origin": 3}, {"alpha_ref": "x" * 500}, {"alpha_ref": 5},
           {"alpha_text": "S1:1.5, S2:-0.5, S3:0.2, S4:" + "9" * 400}, {"alpha_text": "S1:1.5, S2:-0.5, S3:0.2, S4:-inf"}, {"mu_method": "external", "alpha_text": "S1:1;S2:1;S3:1;S4:1;;"}]
    five = []
    for extra in bad:
        try:
            post(app, "construct", {**BASE, "kind": kind, **extra})
        except ApiError:
            continue
        except Exception as e:      # noqa: BLE001
            five.append((extra, type(e).__name__, str(e)[:80]))
    assert not five, five


def test_signal_after_the_window_and_before_it_and_a_typed_table_are_refused(app):  # noqa: F811
    for asof, needle in (("2016-07-30", "future"), ("2030-01-01", "future"), ("2015-02-01", "at least 120")):
        with pytest.raises(ApiError) as e:
            post(app, "construct", {**BASE, "kind": "mean_variance", "alpha_asof": asof})
        assert needle in str(e.value) or "after the last day" in str(e.value), (asof, str(e.value))
    rows = ";".join(",".join(f"{0.001 * ((i * 7 + j * 3) % 11 - 5):.4f}" for j in range(3)) for i in range(150))
    with pytest.raises(ApiError) as e:
        app.extra_post[P + "construct"]({"kind": "mean_variance", "source": "user_file", "returns_text": rows, "mu_method": "external", "alpha_text": "A:1,B:0,C:-1", "alpha_asof": "2020-01-01"})
    assert "no dates" in str(e.value)


def test_the_result_never_presents_the_alpha_as_evidence_and_unchosen_kinds_refuse_the_fields(app):  # noqa: F811
    r, _ = post(app, "construct", {**BASE, "kind": "max_sharpe"})
    text = json.dumps(r).lower()
    assert "not evidence" in text and "evidence that the signal earns" in text
    for kind in ("min_variance", "hrp", "cvar", "black_litterman", "regime"):
        with pytest.raises(ApiError):
            post(app, "construct", {**BASE, "kind": kind})


def test_the_two_alpha_fields_are_inert_when_mu_method_is_not_external(app):  # noqa: F811
    a, _ = post(app, "construct", {"kind": "mean_variance", "source": "simulated", "n_obs": 400, "n_assets": 4, "seed": 1, "mu_method": "sample"})
    b, _ = post(app, "construct", {"kind": "mean_variance", "source": "simulated", "n_obs": 400, "n_assets": 4, "seed": 1, "mu_method": "sample", "alpha_text": "S1:1", "alpha_asof": "2030-01-01", "alpha_ic": 0.5})
    assert weights(a) == weights(b)


# ---------------------------------------------------------------------------------------------------------- hygiene
def test_running_the_verifier_audit_tests_rewrites_the_committed_audit_report():
    """Hygiene: tests/test_verify_engineering_* call scripts.audit_engineering.main() / subprocess; report whether the tracked file changes."""
    before = (ROOT / "reports" / "engineering_audit.json").read_bytes()
    subprocess.run([sys.executable, "scripts/audit_engineering.py"], cwd=ROOT, capture_output=True)
    after = (ROOT / "reports" / "engineering_audit.json").read_bytes()
    (ROOT / "reports" / "engineering_audit.json").write_bytes(before)
    print("audit script rewrites committed JSON; content changed:", before != after)
    src = (ROOT / "scripts" / "audit_engineering.py").read_text(encoding="utf-8")
    assert "write_text" in src


def test_the_mathlib_dml_demo_runs_under_the_governor_leaves_blas_and_openmp_as_found_and_is_unchanged_numerically():
    code = r'''
import json, threading
from threadpoolctl import ThreadpoolController
import src.mathlib.demo_extras as de
from src.utils import threads
def st(): return sorted((l.user_api, l.num_threads) for l in ThreadpoolController().lib_controllers)
before = st(); seen = {}
orig = threads._SerialBlas.__enter__
def spy(self):
    seen["entered"] = seen.get("entered", 0) + 1; return orig(self)
threads._SerialBlas.__enter__ = spy
p = {"effect": 1.0, "conf": 1.0, "n": 600, "seed": 3, "hidden": "observed", "folds": 3}
fn = de.confounding
import inspect
try:
    out1 = fn({**p})
except Exception as e:
    out1 = repr(e)
res = {"entered": seen.get("entered", 0), "same_state": [x for x in st() if x[0] == "blas"] == before and all(n == 4 for u, n in st() if u == "openmp"), "before": before, "after": st(), "ok": not isinstance(out1, str), "err": out1 if isinstance(out1, str) else ""}
out2 = fn({**p})
res["repeatable"] = json.dumps(out1, default=str) == json.dumps(out2, default=str)
print(json.dumps(res))
'''
    import os
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=600, env={**os.environ, "OMP_NUM_THREADS": "4"})
    assert r.returncode == 0, r.stderr[-800:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    print(res)
    assert res["entered"] >= 1 and res["same_state"] and res["ok"] and res["repeatable"], res
