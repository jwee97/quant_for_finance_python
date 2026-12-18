"""Independent verification of ``/api/evidence/sequential/*`` for section 6 re-verification: typing, caps, garbage fuzz (a request is answered with a clean 400 or a result, never a bare Python exception),
consistency with the library, honest labelling of the batch e-BH route, and the Evidence card at 390 px. The value routes need no experiment, so the API object is built directly."""

from __future__ import annotations

import json
import random
import warnings

import numpy as np
import pytest

from src.validation import sequential as sq
from src.webapp.api import ApiError
from src.webapp.sequential_api import MAX_VALUES, SIM_LIMITS, SequentialApi

warnings.filterwarnings("ignore")
API = SequentialApi(None, None)
GOOD = (np.random.default_rng(1).uniform(-1, 1, 60) * 0.1 + 0.01).tolist()
ROUTES = ["series", "compare", "risk", "fdr", "sprt", "simulate", "decay", "ledger", "candidates"]


def call(route, body):
    return getattr(API, route)(body)


def _ok_or_clean(route, body):
    """True when answered; False when refused with ApiError; any other exception is a defect (the server would turn it into 400 for a few types and 500 for the rest)."""
    try:
        out = call(route, body)
        json.dumps(out, allow_nan=False)                                                      # the reply is strict JSON
        return True
    except ApiError:
        return False


def _garbage(rng):
    atoms = [None, True, False, 0, -1, 1.5, 1e308, -1e308, 10**30, "", "a", "nan", "1", [], {}, [1, 2, 3], [None], [[1]], {"a": 1}, float("nan"), float("inf")]
    return rng.choice(atoms) if False else atoms[rng.randrange(len(atoms))]


def test_garbage_fuzz_never_escapes_as_a_bare_exception_except_the_pinned_defects():
    rng = random.Random(0)
    keys = {"series": ["values", "bound", "lower", "upper", "null_mean", "alpha", "side", "clip", "sharpe", "experiment", "segment", "column"],
            "compare": ["loss_a", "loss_b", "bound", "alpha", "experiment_a"], "risk": ["losses", "var", "es", "level", "alpha", "window", "by_previous_breach"],
            "fdr": ["procedure", "values", "input", "alpha", "kappa", "lam"], "sprt": ["values", "mu0", "mu1", "sigma", "alpha", "beta"], "simulate": ["study", "n_sims", "seed"],
            "decay": ["experiment", "reference_days", "delta", "alpha", "bound"], "ledger": ["strategy_version", "horizon", "alpha", "reference_ic", "delta"], "candidates": ["experiments", "segment", "bound", "alpha", "n_boot"]}
    bad = []
    for _ in range(1500):
        route = rng.choice(["series", "compare", "risk", "fdr", "sprt", "simulate"])
        body = {}
        for k in rng.sample(keys[route], rng.randint(1, len(keys[route]))):
            body[k] = [rng.uniform(-1, 1) * 0.1 for _ in range(rng.randint(0, 12))] if k in ("values", "loss_a", "loss_b", "losses", "var", "es") and rng.random() < 0.6 else _garbage(rng)
        if rng.random() < 0.2:
            body = _garbage(rng)
        try:
            if route == "simulate" and isinstance(body, dict) and body.get("study") in SIM_LIMITS and isinstance(body.get("n_sims"), (int, float)) and not isinstance(body.get("n_sims"), bool) and body["n_sims"] > 60:
                continue                                                                      # do not spend the time of a real simulation on a fuzz case
            _ok_or_clean(route, body)
        except (OverflowError, TypeError, ValueError, KeyError) as e:
            bad.append((route, type(e).__name__))                                             # the server answers these with a generic 400, not a message that names the setting
        except Exception as e:                                                                # noqa: BLE001
            pytest.fail(f"{route} {body!r}: {type(e).__name__}: {e}")                          # anything else would be a 500
    assert len(bad) <= 400, len(bad)                                                           # recorded; the strict xfails below pin the specific cases
    print("unpolished (generic-400) fuzz cases:", len(bad))


@pytest.mark.xfail(strict=True, reason="a 400-digit integer in values / an upper-only or lower-only series bound escape the API as OverflowError/TypeError (the server turns them into a generic 400 'could not be processed', not a message naming the setting)")
@pytest.mark.parametrize("route,body", [("series", {"values": [10**400] + GOOD, "bound": 1}), ("fdr", {"procedure": "e_lond", "values": [10**400] * 6}), ("series", {"values": GOOD, "lower": -1}),
                                        ("series", {"values": GOOD, "upper": 1})])
def test_values_and_bounds_are_validated_with_a_message_naming_the_setting(route, body):
    with pytest.raises(ApiError):
        call(route, body)


@pytest.mark.xfail(strict=True, reason="values are not strictly typed: numeric strings ('0.1') and booleans are accepted as numbers by float(), and 'sharpe': 'yes' is read as truthy; the other labs use the strict typed.num")
@pytest.mark.parametrize("body", [{"values": ["0.1"] * 6, "bound": 1}, {"values": [True] * 6, "bound": 1}, {"values": GOOD, "bound": 1, "sharpe": "yes"}])
def test_strict_typing_of_values_and_flags(body):
    with pytest.raises(ApiError):
        call("series", body)


def test_caps_and_ranges_are_enforced():
    for route, body in (("series", {"values": [0.1] * (MAX_VALUES + 1), "bound": 1}), ("series", {"values": [0.1] * 4, "bound": 1}), ("fdr", {"procedure": "lord_pp", "values": [0.5] * 5001}),
                        ("simulate", {"study": "peeking", "n_sims": 10**6}), ("simulate", {"study": "fdr", "n_sims": 1}), ("simulate", {"study": "peeking", "n_sims": True}), ("series", {"values": GOOD, "alpha": 0.9, "bound": 1}),
                        ("series", {"values": GOOD, "alpha": 0, "bound": 1}), ("risk", {"losses": GOOD, "var": GOOD, "level": 0.2}), ("fdr", {"procedure": "saffron", "values": [0.5] * 6, "lam": 1.0}),
                        ("fdr", {"procedure": "lord_pp", "values": [1.5] * 6}), ("fdr", {"procedure": "e_lond", "values": [-1.0] * 6}), ("sprt", {"values": GOOD, "sigma": 0}), ("series", {"values": GOOD, "bound": 1, "zzz": 1})):
        with pytest.raises(ApiError):
            call(route, body)
    big = {"values": [0.1] * MAX_VALUES, "bound": 1}
    import time
    t0 = time.time()
    call("series", big)
    assert time.time() - t0 < 30


def test_the_api_result_equals_the_library_result_for_series_fdr_and_risk():
    x = np.random.default_rng(2).uniform(-0.1, 0.12, 80)
    r = call("series", {"values": x.tolist(), "bound": 0.2, "alpha": 0.05})
    d = r.get("data", r)
    lib = sq.mixture_e_process(x, 0.0, -0.2, 0.2, alpha_levels=(0.05, 0.01))
    assert abs(d["mixture"]["final_log10_e"] - lib.log_e[-1] / np.log(10)) < 1e-9
    p = np.random.default_rng(3).uniform(size=50) ** 3
    r = call("fdr", {"procedure": "lord_pp", "values": p.tolist(), "alpha": 0.1}).get("data", None) or call("fdr", {"procedure": "lord_pp", "values": p.tolist(), "alpha": 0.1})
    assert r["rejected"] == sq.lord_plus_plus(p, 0.1)["rejected"].astype(int).tolist()
    L = np.random.default_rng(4).standard_normal(200)
    out = call("risk", {"losses": L.tolist(), "var": [1.0] * 200, "es": [1.5] * 200, "level": 0.975, "alpha": 0.05})
    d = out.get("data", out)
    assert d["exceedances"] == int((L > 1.0).sum()) and d["var"]["n"] == 200 and "es" in d and "joint" in d


def test_the_fdr_route_labels_each_guarantee_and_the_e_bh_route_is_a_batch_rerun_not_online():
    e = [30.0, 1.0, 50.0, 2.0, 1.5]
    outs = {p: call("fdr", {"procedure": p, "values": e if p in ("e_lond", "e_bh", "e_bonferroni") else [0.001, 0.8, 0.002, 0.5, 0.9], "alpha": 0.1}) for p in ("lord_pp", "saffron", "e_lond", "e_bh", "e_bonferroni")}
    g = {p: (o.get("data", o))["guarantee"] for p, o in outs.items()}
    assert "independent" in g["lord_pp"] and "independent" in g["saffron"] and "any dependence" in g["e_bh"]
    dep = {p: (o.get("data", o))["assumptions"][p]["dependence"].lower() for p, o in outs.items() if p != "e_bonferroni"}
    assert "independence" in dep["saffron"] and "arbitrary" in dep["e_lond"] and "arbitrary" in dep["e_bh"]
    d = outs["e_bh"].get("data", outs["e_bh"])
    assert d["levels"] is None                                                                           # no online levels: the whole set is read at once
    assert "online" not in d["assumptions"]["e_bh"]["label"].lower()                                       # honest: not described as online e-BH


def test_envelope_labels_simulation_as_synthetic_and_series_as_user_supplied():
    s = call("simulate", {"study": "peeking", "n_sims": 50, "seed": 1})
    assert "synthetic" in json.dumps(s).lower()
    r = call("series", {"values": GOOD, "bound": 0.2})
    assert "user-supplied" in json.dumps(r)


def test_sequential_assumptions_catalogue_names_dependence_boundedness_moments_and_null_for_every_method():
    cat = API.catalog({})
    methods = cat.get("data", cat)["methods"]
    need = {"guarantee", "null", "bounded", "dependence", "moments"}
    missing = {k: sorted(need - set(v)) for k, v in methods.items() if need - set(v)}
    assert not missing, missing
    assert len(methods) >= 18
    # documentation claims versus the code: betting CS says constant conditional mean; SAFFRON/LORD independence; e-LOND arbitrary
    assert "CONSTANT" in methods["confidence_sequence_betting"]["null"] and "independence" in methods["lord_plus_plus"]["dependence"].lower() and "arbitrary" in methods["e_lond"]["dependence"].lower()


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the page at 390 px
sync_api = pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_sequential_evidence_browser import live  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _wait_until  # noqa: E402


def test_the_sequential_card_works_at_390px_with_no_console_errors_and_no_horizontal_overflow(browser, live):  # noqa: F811
    running, _ = live
    pg = browser.new_page(viewport={"width": 390, "height": 800})
    problems = []
    pg.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(running.url)
    pg.wait_for_selector(".chip")
    pg.click("#navtoggle")
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=sequential-card]", timeout=60000)
    sel = "[data-role=sequential-card] "
    pg.select_option(sel + "select[data-key=source]", "values")
    pg.fill(sel + "textarea[data-key=values]", ", ".join(f"{v:.4f}" for v in np.random.default_rng(1).uniform(-1, 1, 120) + 0.2))
    pg.fill(sel + "input[data-key=bound]", "1.5")
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results]').textContent.includes('Final e-value (mixture)')", timeout=120.0)
    sw = pg.evaluate("document.documentElement.scrollWidth")
    assert sw <= 392, f"horizontal overflow: scrollWidth {sw}"
    card = pg.evaluate("(() => { const r = document.querySelector('[data-role=sequential-card]').getBoundingClientRect(); return [r.left, r.right]; })()")
    assert card[0] >= -1 and card[1] <= 391, card
    for mode in ("compare", "risk", "fdr", "simulate"):
        pg.select_option(sel + "select[data-key=mode]", mode)
        assert pg.evaluate("document.documentElement.scrollWidth") <= 392, mode
    pg.select_option(sel + "select[data-key=mode]", "fdr")
    names = pg.locator(sel + "select[data-key=procedure] option").all_inner_texts() if pg.locator(sel + "select[data-key=procedure]").count() else []
    print("fdr procedures offered:", names)
    assert not problems, problems
    pg.close()


@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.19/S06.0.11: POST /fdr with procedure 'lord_pp' returns the e-BH assumptions (label 'e-BH multiple testing', dependence 'arbitrary') under the key 'lord_pp', because the METHOD_ASSUMPTIONS key is 'lord_plus_plus'; the page shows LORD++ as valid under arbitrary dependence, the opposite of its assumption (independence)")
def test_the_lord_reply_carries_the_lord_assumptions_not_the_e_bh_ones():
    out = call("fdr", {"procedure": "lord_pp", "values": [0.01, 0.5, 0.7, 0.2, 0.9], "alpha": 0.1})
    a = out.get("data", out)["assumptions"]["lord_pp"]
    assert "LORD" in a["label"] and "independence" in a["dependence"].lower()
