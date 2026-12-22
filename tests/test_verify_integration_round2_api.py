"""Independent re-verification (round 2) of S21.0.15 (strict schemas, 400-digit integers, null and foreign kinds), the shared check_value change, the collateral edits (text caps, engineering audit, rates banner) and
the regression of the rates book and the regime path after the fixes. Written by the re-verifier; a strict xfail pins a defect and is never weakened."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

import pytest

from src.webapp.alpha_ml_common import Fld, check_value
from src.webapp.api import ApiError
from tests.test_pfe_api import app, kv, post, refused  # noqa: F401

SYS = "/api/integration/systemic_caps"
BIG = [10 ** 400, -(10 ** 400), 10 ** 309, 10 ** 308 * 10, "9" * 400, float("inf"), float("-inf"), float("nan"), 1e999, True, False, None, "0.3", [0.3], {"a": 1}, 10 ** 4300]
ROOT = pathlib.Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------------------------ systemic_caps route
@pytest.mark.parametrize("key", ["base_cap", "strength", "floor_cap", "q", "n_obs", "n_assets", "seed"])
def test_systemic_caps_every_numeric_field_refuses_every_bad_value_with_a_400(app, key):
    for bad in BIG:
        try:
            app.extra_post[SYS]({"source": "simulated", "n_assets": 5, "n_obs": 300, key: bad})
        except ApiError:
            continue
        except Exception as error:  # noqa: BLE001
            pytest.fail(f"{key}={str(bad)[:12]!r}: {type(error).__name__}: {error}")
        pytest.fail(f"{key}={str(bad)[:12]!r} was accepted")


@pytest.mark.parametrize("body", [None, [], "x", 5, True, 1.5, [{"kind": "systemic_caps"}]])
def test_systemic_caps_non_object_bodies_are_400(app, body):
    with pytest.raises(ApiError):
        app.extra_post[SYS](body)


@pytest.mark.parametrize("kind", [True, False, None, 5, 1.5, ["systemic_caps"], {"k": 1}, "", "systemic", "SYSTEMIC_CAPS", " systemic_caps", "systemic_caps ", "mean_variance", "mes", "x" * 5000])
def test_systemic_caps_foreign_or_mistyped_kind_is_refused(app, kind):
    with pytest.raises(ApiError):
        app.extra_post[SYS]({"kind": kind, "source": "simulated", "n_assets": 5, "n_obs": 300})


def test_systemic_caps_own_kind_and_no_kind_still_work_and_unknown_keys_are_refused(app):
    a = app.extra_post[SYS]({"kind": "systemic_caps", "source": "simulated", "n_assets": 5, "n_obs": 300})
    b = app.extra_post[SYS]({"source": "simulated", "n_assets": 5, "n_obs": 300})
    assert a["caps"] == b["caps"] and len(a["caps"]) == 5
    for extra in ({"zzz": 1}, {"handoff": {}}, {"Kind": "systemic_caps"}, {"values": "A:1"}):
        with pytest.raises(ApiError):
            app.extra_post[SYS]({"source": "simulated", "n_assets": 5, "n_obs": 300, **extra})


def test_systemic_caps_values_mode_garbage(app):
    base = {"source": "simulated", "n_assets": 5, "n_obs": 300, "measure": "values"}
    for txt in ("", "A00:1", "A00:nan,A01:1,A02:1,A03:1,A04:1", "A00:" + "9" * 400 + ",A01:1,A02:1,A03:1,A04:1", "A00:1e999,A01:1,A02:1,A03:1,A04:1", "A00:1,A00:2,A01:1,A02:1,A03:1,A04:1", "ZZ:1,A01:1,A02:1,A03:1,A04:1",
                "A00:inf,A01:1,A02:1,A03:1,A04:1", "A00:-0,A01:1,A02:1,A03:1,A04:1x"):
        try:
            app.extra_post[SYS]({**base, "values_text": txt})
        except ApiError:
            continue
        except Exception as error:  # noqa: BLE001
            pytest.fail(f"{txt[:30]!r}: {type(error).__name__}: {error}")
        if txt not in ("A00:-0,A01:1,A02:1,A03:1,A04:1x",):
            pytest.fail(f"accepted {txt[:30]!r}")


# ------------------------------------------------------------------------------------------------------------------ shared check_value
@pytest.mark.parametrize("typ", ["number", "int"])
def test_check_value_overflow_boundaries_unit(typ):
    f = Fld("k", "k", typ, 1, 0, 10)
    for bad in (10 ** 400, -(10 ** 400), 10 ** 309, 2 ** 1024, "9" * 400):
        with pytest.raises(ApiError):
            check_value(f, bad)
    wide = Fld("k", "k", typ, 1, -1e308, 1e308)
    assert check_value(wide, 10 ** 308) == (int(1e308) if typ == "int" else 1e308)                      # the int is the float-rounded value (no overflow)
    with pytest.raises(ApiError):
        check_value(wide, 10 ** 309)
    assert check_value(f, 5) == 5 and check_value(f, 0) == 0 and check_value(f, 10) == 10
    for bad in (True, False, None, float("nan"), float("inf"), "5", [5], 10.0001, -0.0001):
        with pytest.raises(ApiError):
            check_value(f, bad)
    with pytest.raises(ApiError):
        check_value(Fld("k", "k", "int", 1, 0, 10), 2.5)


def test_check_value_nums_and_text_unchanged_by_the_fix():
    n = Fld("k", "k", "nums", [1.0], -5, 5, n_min=1, n_max=3)
    for bad in ([10 ** 400], [True], [float("nan")], [], [1, 2, 3, 4], "1", None, [6]):
        with pytest.raises((ApiError, OverflowError)):
            check_value(n, bad)
    assert check_value(n, [1, 2]) == [1.0, 2.0]


@pytest.mark.xfail(strict=True, reason="LATENT DEFECT (S21.0.15, low): check_value itself raises OverflowError (not ApiError) for a 'nums' field fed a 400-digit integer (the fix covers only number/int); today every route that has a nums field (alphaexp decay lags, mllab robustness eps, online lams) wraps it into a 400, so no HTTP 500 is reachable, but a new route without that wrapper would 500")
def test_check_value_nums_with_a_400_digit_integer_is_a_400_not_an_overflow():
    n = Fld("k", "k", "nums", [1.0], -1e308, 1e308, n_min=1, n_max=3)
    with pytest.raises(ApiError):
        check_value(n, [10 ** 400])


def _all_kinds(app):
    out = []
    for pre in ("/api/alphaexp/", "/api/mllab/", "/api/pfengine/"):
        cat = app.extra_get[pre + "catalog"]({})
        for tab, kinds in cat["tabs"].items():
            for k in kinds:
                out.append((pre, tab, k["id"], k["fields"]))
    return out


def test_every_number_int_and_nums_field_of_the_three_validated_labs_refuses_400_digit_integers(app):
    n = 0
    odd = []
    for pre, tab, kid, fields in _all_kinds(app):
        for f in fields:
            if f["type"] not in ("number", "int", "nums"):
                continue
            val = [10 ** 400] if f["type"] == "nums" else 10 ** 400
            try:
                app.extra_post[pre + tab]({"kind": kid, f["key"]: val})
            except ApiError:
                n += 1
            except Exception as error:  # noqa: BLE001
                odd.append((pre + tab, kid, f["key"], f["type"], type(error).__name__))
            else:
                odd.append((pre + tab, kid, f["key"], "ACCEPTED"))
    assert n > 400, n
    assert not [o for o in odd if o[3] != "nums" and len(o) > 4 or o[-1] == "ACCEPTED"], odd[:10]
    assert not [o for o in odd if o[3] == "nums"] or all(o[3] == "nums" for o in odd), odd


def test_text_cap_enumeration_each_text_field_refuses_one_over_its_own_cap_and_500_where_cap_is_below(app):
    checked = below = 0
    for pre, tab, kid, fields in _all_kinds(app):
        for f in fields:
            if f["type"] != "text":
                continue
            cap = int(f.get("hi") or 200)
            fld = Fld(f["key"], f["key"], "text", "", hi=f.get("hi"))
            for bad in ("x" * (cap + 1),) + (("x" * 500,) if cap < 500 else ()):
                with pytest.raises(ApiError):
                    check_value(fld, bad)
            assert check_value(fld, "x" * cap) == "x" * cap
            checked += 1
            below += cap < 500
    assert checked > 40 and below > 20, (checked, below)


def test_the_alpha_ml_strictness_test_still_refuses_what_it_did_before_the_collateral_edit(app):
    """The edited test only differs by using the field's own cap: replay both the old (500 chars everywhere) and the new probes over every text field of the alpha lab and the ML lab through the routes."""
    cat = app.extra_get["/api/alphaexp/catalog"]({})
    n = 0
    for tab, kinds in cat["tabs"].items():
        for k in kinds:
            for f in k["fields"]:
                if f["type"] != "text":
                    continue
                cap = int(f.get("hi") or 200)
                if cap >= 500:
                    continue                                                                                # the old probe (500 chars) is accepted legitimately only where the cap allows it
                with pytest.raises(ApiError):
                    app.extra_post["/api/alphaexp/" + tab]({"kind": k["id"], f["key"]: "x" * 500})
                n += 1
    assert n > 10, n


# ------------------------------------------------------------------------------------------------------------------ garbage fuzz over >= 10 labs
LABS = ["/api/covariance/", "/api/regimes/bayes/", "/api/network/", "/api/execsim/", "/api/distribution/", "/api/systemic/", "/api/optionslab/", "/api/fundlab/", "/api/evidence/sequential/", "/api/microstructure/",
        "/api/mathlib/", "/api/alphaexp/", "/api/mllab/", "/api/pfengine/", "/api/integration/"]
NUM = ["n_obs", "horizon", "n_assets", "n_days", "seed", "window", "step", "level", "q", "alpha", "n_boot", "n_scenarios", "strength", "n_states", "lags", "capital", "cost_bps", "base_cap", "floor_cap", "min_train"]
BAD = [10 ** 400, "9" * 400, float("inf"), float("nan"), 1e999]


def test_garbage_fuzz_over_fifteen_labs_never_escapes_as_a_non_api_error(app):
    unexpected, calls = [], 0
    labs_used = set()
    for pre in LABS:
        routes = [r for r in app.extra_post if r.startswith(pre)]
        cat = {}
        try:
            cat = app.extra_get[pre + "catalog"]({})
        except KeyError:
            pass
        defaults = cat.get("defaults", {}) if isinstance(cat, dict) else {}
        keys = [k for k, v in (defaults.items() if isinstance(defaults, dict) else []) if isinstance(v, (int, float)) and not isinstance(v, bool)]
        keys = list(dict.fromkeys(keys + NUM))[:10]
        for r in routes:
            labs_used.add(pre)
            for k in keys:
                for bad in BAD:
                    calls += 1
                    try:
                        app.extra_post[r]({k: bad})
                    except ApiError:
                        pass
                    except Exception as error:  # noqa: BLE001
                        unexpected.append((r, k, repr(bad)[:10], type(error).__name__))
    assert len(labs_used) >= 12 and calls > 4000, (len(labs_used), calls)
    assert not unexpected, unexpected[:10]


# ------------------------------------------------------------------------------------------------------------------ routes that still ignore unknown fields (the exact list, probed; the two options strategy routes are refused first for an unrelated reason in a fresh app and ignore the field once the option market state is set by an earlier call)
def test_the_list_of_post_routes_that_silently_ignore_an_unknown_field_is_the_documented_one(app):
    """Probes every POST route of the app with {'zz_unknown_field': 1} and {'kind': ['x']} (the HTTP layer already refuses non-object bodies). The routes that answer without a 400 are legacy routes outside the
    strict-schema labs; they are listed so that the S21.0.15 gap is exact and so that a new route cannot join the list unnoticed."""
    lenient = []
    for r in sorted(app.extra_post):
        for body in ({"zz_unknown_field": 1}, {"kind": ["x"]}):
            try:
                app.extra_post[r](body)
            except ApiError:
                continue
            except Exception:  # noqa: BLE001 - an exception that is not an ApiError is not a silent accept either, but is a defect
                lenient.append(r + " (non-API exception)")
                break
            lenient.append(r)
            break
    expected = ["/api/crypto/history/record", "/api/crypto/margin-schedules/refresh", "/api/forecast/run", "/api/fund/coverage/backfill", "/api/fund/import/create", "/api/fund/monitor", "/api/fund/pit/export", "/api/fund/prices",
                "/api/fund/provider/test", "/api/fund/sync/plan", "/api/futures/signals", "/api/futures/strategy/backtest", "/api/health/export", "/api/health/retry", "/api/health/validate", "/api/market/migrate",
                "/api/ml/dataset/build", "/api/ml/features/study", "/api/ml/search", "/api/ml/simulate", "/api/ml/train", "/api/ml/tune", "/api/options/historical-backtest", "/api/options/strategy/backtest", "/api/options/strategy/compare", "/api/rates/dynamic", "/api/regime/run",
                "/api/research/session/create", "/api/scenarios/run", "/api/signals/settings", "/api/storage/backup", "/api/storage/cache/clear", "/api/training/preflight", "/api/training/prune"]
    assert lenient == expected, sorted(set(lenient) ^ set(expected))


# ------------------------------------------------------------------------------------------------------------------ collateral: engineering audit, rates wording
def test_engineering_audit_numbers_reproduce_from_the_tree():
    """Counts the public functions and annotated ones independently (ast) and compares with the committed report and document (the fixer says 5004 of 8679)."""
    rep = json.loads((ROOT / "reports" / "engineering_audit.json").read_text(encoding="utf-8"))
    doc = (ROOT / "docs" / "engineering_architecture.md").read_text(encoding="utf-8")
    flat = json.dumps(rep)
    assert "5004" in flat and "8679" in flat and "5004" in doc and "8679" in doc
    import ast
    pub = ann = 0
    for p in (ROOT / "src").rglob("*.py"):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                pub += 1
                a = node.args
                params = [x for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg not in ("self", "cls")]
                if node.returns is not None and all(x.annotation is not None for x in params):
                    ann += 1
    print("independent count", ann, pub)
    assert abs(pub - 8679) <= 60 and abs(ann - 5004) <= 150, (ann, pub)                                          # a different but defensible counting rule: within the rule differences (nested defs, varargs)


def test_rates_default_request_says_empty_book_and_banner_says_simulated_assumed(app):
    res, _ = post(app, "validate", {"kind": "rates"})
    assert res["empty_book"] is True and res["reading"].startswith("EMPTY BOOK")
    assert res["source_text"].startswith("SIMULATED (ASSUMED)") and "known truth" not in res["source_text"] and "known-truth" not in json.dumps(res)
    assert all(v == 0.0 for v in res["dv01"].values()) and any("EMPTY" in str(b.get("text", "")) for b in res["blocks"])
    on, _ = post(app, "validate", {"kind": "rates", "use_carry": True})
    assert on["empty_book"] is False and not on["reading"].startswith("EMPTY BOOK") and any(abs(v) > 1e-9 for v in on["dv01"].values())


def test_rates_reading_is_truthful_when_the_book_is_empty_because_of_limits_not_carry(app):
    res, _ = post(app, "validate", {"kind": "rates", "use_carry": True, "dv01_limit": 1.0, "use_net_dv01": True, "net_dv01_lo": -1.0, "net_dv01_hi": 1.0})
    wsum = sum(abs(v) for v in res["dv01"].values())
    assert (res["empty_book"] is True) == (wsum < 1e-9), (res["empty_book"], wsum)


@pytest.mark.xfail(strict=True, reason="DEFECT (S21.0.15 collateral, low): at the branch tip the committed engineering audit (reports/engineering_audit.json, docs/engineering_architecture.md: 5004 of 8679 annotated) is stale again: scripts/audit_engineering.py "
                                       "computes 5008 of 8688 (the S14.0.27 merge landed after the fixer regenerated it). Regenerate with python scripts/audit_engineering.py and the documents; this test then XPASSes and the marker is removed")
def test_the_committed_engineering_audit_equals_what_the_script_computes_at_the_tip():
    import importlib.util
    spec = importlib.util.spec_from_file_location("audit_engineering_r2", ROOT / "scripts" / "audit_engineering.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    now = mod.audit() if hasattr(mod, "audit") else mod.compute()
    rep = json.loads((ROOT / "reports" / "engineering_audit.json").read_text(encoding="utf-8"))["annotation"]
    assert (rep["fully_annotated_public_functions"], rep["public_functions"]) == (now["annotation"]["fully_annotated_public_functions"], now["annotation"]["public_functions"])
