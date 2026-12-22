"""Round-2 verification of the sequential card in a real browser (online e-BH option, dependence warning banner, 390 px fit) and of the real HTTP surface: garbage bodies on every sequential route (including the
registry-backed ones) answer 400 with a message, never 500. Run alone with OMP_NUM_THREADS=1."""

from __future__ import annotations

import json
import random
import urllib.error
import urllib.request

import numpy as np
import pytest

sync_api = pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_sequential_evidence_browser import _open, _run, live  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _wait_until  # noqa: E402

SEL = "[data-role=sequential-card] "
P = "/api/evidence/sequential/"


def _post(running, route, raw: bytes):
    req = urllib.request.Request(running.url.rstrip("/") + P + route, data=raw, method="POST", headers={"Content-Type": "application/json", "X-Token": running.token})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


GOOD = ",".join(f"{v:.4f}" for v in np.random.default_rng(1).uniform(-0.1, 0.1, 40))


@pytest.mark.parametrize("route", ["series", "fdr"])
def test_alpha_literals_that_json_allows_but_are_not_levels_answer_400(live, route):  # noqa: F811
    running, _ = live
    for lit in ("NaN", "Infinity", "-Infinity", "0", "1", "1.5", "-1", "true", "null", '"0.1"', "1" + "0" * 400, "[0.1]", "{}"):
        if route == "series":
            body = ('{"values":[%s],"bound":0.2,"alpha":%s}' % (GOOD, lit)).encode()
        else:
            body = ('{"procedure":"online_e_bh","values":[5,1,1,1,1,1],"alpha":%s}' % lit).encode()
        status, text = _post(running, route, body)
        assert status == 400, (route, lit, status, text[:200])
        assert "error" in json.loads(text)


def test_nan_and_overflow_literals_in_values_answer_400_with_a_message_naming_the_setting(live):  # noqa: F811
    running, _ = live
    for lit in ("NaN", "Infinity", "1" + "0" * 400, "true", "null", '"0.1"'):
        for route, extra in (("series", ',"bound":0.2'), ("sprt", ""), ("fdr", ',"procedure":"online_e_bh"'), ("fdr", ',"procedure":"lord_pp"')):
            status, text = _post(running, route, ('{"values":[0.1,0.2,0.1,0.3,0.2,%s]%s}' % (lit, extra)).encode())
            assert status == 400, (route, lit, status, text[:200])
            assert "values" in json.loads(text)["error"], text[:200]


def test_http_garbage_fuzz_over_every_sequential_route_never_returns_5xx(live):  # noqa: F811
    running, app = live
    exp = None
    atoms = [None, True, 0, -1, 1.5, 1e308, "", "a", "nan", [], {}, [1, 2, 3], [None], {"a": 1}, 10**30, 2, 0.5, "../../x", "x" * 300, ["a"] * 5, -(10**400)]
    keys = {"series": ["values", "bound", "lower", "upper", "null_mean", "alpha", "side", "clip", "sharpe", "experiment", "segment", "column"], "compare": ["loss_a", "loss_b", "bound", "alpha", "experiment_a", "experiment_b", "segment"],
            "risk": ["losses", "var", "es", "level", "alpha", "window", "by_previous_breach", "experiment", "segment"], "fdr": ["procedure", "values", "input", "alpha", "kappa", "lam", "other_streams"],
            "sprt": ["values", "mu0", "mu1", "sigma", "alpha", "beta", "experiment", "segment", "column"], "decay": ["experiment", "reference_days", "delta", "alpha", "bound", "direction", "segment", "column"],
            "candidates": ["experiments", "segment", "bound", "alpha", "n_boot", "n_effective_trials", "clip"], "ledger": ["strategy_version", "horizon", "alpha", "reference_ic", "delta"], "simulate": ["study", "n_sims", "seed"]}
    rng = random.Random(77)
    seen = {}
    for _ in range(450):
        route = rng.choice(sorted(keys))
        body = {k: atoms[rng.randrange(len(atoms))] for k in rng.sample(keys[route], rng.randint(1, min(4, len(keys[route]))))}
        if route == "simulate" and isinstance(body.get("n_sims"), int) and body["n_sims"] > 60:
            continue
        if rng.random() < 0.3 and "values" in keys[route]:
            body["values"] = [rng.uniform(-1, 1) * 0.1 for _ in range(rng.randint(4, 40))]
        status, text = _post(running, route, json.dumps(body).encode())
        seen[status] = seen.get(status, 0) + 1
        assert status < 500, (route, body, status, text[:200])
        if status == 400:
            assert json.loads(text).get("error")
    assert seen.get(400, 0) > 200


def test_online_e_bh_option_renders_the_accept_to_reject_table_and_the_honest_label_on_the_page(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(SEL + "select[data-key=mode]", "fdr")
    opts = pg.locator(SEL + "select[data-key=procedure] option").all_inner_texts()
    label = next(o for o in opts if o.startswith("Online e-BH"))
    assert "may reject a hypothesis after it arrived" in label
    assert "fully online" in next(o for o in opts if o.startswith("e-LOND")) and "fully online" not in label
    pg.select_option(SEL + "select[data-key=procedure]", "online_e_bh")
    pg.fill(SEL + "textarea[data-key=stream]", ", ".join(["40"] + ["1000000000"] * 5 + ["1"] * 4))
    pg.fill(SEL + "input[data-key=alpha]", "0.1") if pg.locator(SEL + "input[data-key=alpha]").count() else None
    text = _run(pg, "online e bh rejected")
    assert "Rejected at step" in text and "accept-to-reject" in text and "Rejections are never retracted" in text
    assert "Level at the end" in text
    row = pg.evaluate("""(() => { const rows = [...document.querySelectorAll('[data-role=seq-results] table tr')].map(r => [...r.children].map(c => c.textContent.trim())); return rows; })()""")
    first = next(r for r in row if r and r[0] == "1")
    assert first[1] == "rejected" and int(first[-1]) > 1                                         # hypothesis 1 was rejected at a step later than its arrival, and the table says which
    assert not pg.problems, pg.problems
    pg.close()


def test_batch_e_bh_and_e_lond_do_not_show_the_accept_to_reject_wording(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(SEL + "select[data-key=mode]", "fdr")
    for proc in ("e_bh", "e_lond"):
        pg.select_option(SEL + "select[data-key=procedure]", proc)
        pg.fill(SEL + "textarea[data-key=stream]", ", ".join(["500"] * 10 + ["1"] * 30))
        text = _run(pg, proc.replace("_", " ") + " rejected")
        assert "accept-to-reject" not in text and "Rejected at step" not in text
    pg.close()


def test_warning_banner_for_a_dependent_p_value_stream_and_not_for_an_independent_one(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(SEL + "select[data-key=mode]", "fdr")
    pg.select_option(SEL + "select[data-key=procedure]", "saffron")
    pg.fill(SEL + "textarea[data-key=stream]", ", ".join(["0.00001"] * 30 + ["0.6", "0.7", "0.8", "0.9", "0.5", "0.4"] * 5))
    text = _run(pg, "saffron rejected")
    assert pg.locator("[data-role=seq-results] .banner.warn").count() >= 1
    assert "looks dependent" in text and "detects only the listed patterns" in text
    rng = np.random.default_rng(5)
    pg.fill(SEL + "textarea[data-key=stream]", ", ".join(f"{v:.5f}" for v in rng.random(80)))
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "!document.querySelector('[data-role=seq-results]').textContent.includes('looks dependent') && document.querySelector('[data-role=seq-results]').textContent.includes('saffron rejected')", timeout=120.0)
    assert pg.locator("[data-role=seq-results] .banner.warn").count() == 0                       # a stale warning from the previous run is not left on the page
    assert not pg.problems, pg.problems
    pg.close()


def test_390px_online_e_bh_table_and_warning_banner_fit_without_overflow_or_console_errors(browser, live):  # noqa: F811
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
    pg.wait_for_selector(SEL + "select[data-key=exp] option", timeout=60000, state="attached")
    pg.select_option(SEL + "select[data-key=mode]", "fdr")
    pg.select_option(SEL + "select[data-key=procedure]", "saffron")
    pg.fill(SEL + "textarea[data-key=stream]", ", ".join(["0.00001"] * 30 + ["0.6", "0.7", "0.8", "0.9", "0.5", "0.4"] * 5))
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results]').textContent.includes('saffron rejected')", timeout=120.0)
    assert pg.locator("[data-role=seq-results] .banner.warn").count() >= 1
    assert pg.evaluate("document.documentElement.scrollWidth") <= 392
    pg.select_option(SEL + "select[data-key=procedure]", "online_e_bh")
    pg.fill(SEL + "textarea[data-key=stream]", ", ".join(["40"] + ["1000000000"] * 5 + ["1"] * 4))
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results]').textContent.includes('Rejected at step')", timeout=120.0)
    assert pg.evaluate("document.documentElement.scrollWidth") <= 392
    box = pg.evaluate("(() => { const t = document.querySelector('[data-role=seq-results] table'); const r = t.getBoundingClientRect(); const p = t.parentElement.getBoundingClientRect(); return [r.left, r.right, p.left, p.right, t.parentElement.scrollWidth]; })()")
    assert box[1] <= 391 or box[3] <= 391, box                                                   # the table fits, or its scroll container does
    assert not problems, problems
    pg.close()
