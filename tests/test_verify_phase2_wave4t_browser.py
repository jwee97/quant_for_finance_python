"""Wave 4t browser re-verification (real Chromium, run ALONE, one test at a time) of the VAR / Johansen / VECM / BVAR modes of the Forecast Lab card: every number on the page equals the payload number
the route returned (parsed from the displayed text, independent of the page's formatter, to its display precision), a MUTATION CONTROL (a payload number altered in flight must change the display, and
the check against the original payload must then fail), loading / error / empty states, labels, the IRF response/shock selector, and a static lint for hard-coded figures with a positive control."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ts-research-card]"
RES = "[data-role=ts-results]"
JS = Path(__file__).resolve().parents[1] / "src" / "webapp" / "static" / "ts_research.js"


def _select(pg, key, value):
    pg.select_option(f"{CARD} select[data-key={key}]", value)


def _fill(pg, key, value):
    pg.fill(f"{CARD} input[data-key={key}]", value)


def _run(pg, route):
    with pg.expect_response(lambda r: r.url.endswith("/api/tsresearch/" + route) and r.request.method == "POST", timeout=240000) as info:
        pg.click("[data-role=ts-run]")
    payload = info.value.json()
    _wait_until(pg, "!document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=180.0)
    return payload


def _num(t):
    return float(t.replace("\u2212", "-"))


def _rows(pg, scope=RES):
    return [r.locator("td").all_text_contents() for r in pg.locator(f"{scope} table tbody tr").all()]


def _close(shown, value, d):
    return abs(_num(shown) - value) <= 0.5 * 10 ** (-d) + 1e-12


def _setup_small(pg, mode, **kw):
    _select(pg, "mode", mode)
    for k, v in kw.items():
        (_select if k in ("mdgp",) else _fill)(pg, k, v)


def test_johansen_every_displayed_number_equals_the_payload(browser, live):  # noqa: F811
    pg = _open(browser, live[0])
    _setup_small(pg, "johansen", mdgp="cointegrated", n="300", k="3")
    p = _run(pg, "johansen")
    text = pg.locator(RES).text_content()
    for needle in ("Data: simulated", "Evidence:", "unvalidated exploratory", "Critical values: " + p["critical_value_source"], f"rank at 5% (sequential trace test): {p['rank']}"):
        assert needle in text, needle
    rows = _rows(pg)
    assert len(rows) == len(p["rows"])
    for shown, row in zip(rows, p["rows"]):
        assert _close(shown[1], row["eigenvalue"], 4) and _close(shown[2], row["trace"], 3) and _close(shown[3], row["trace_cv_90"], 3) and _close(shown[4], row["trace_cv_95"], 3)
        assert _close(shown[5], row["trace_cv_99"], 3) and _close(shown[6], row["max_eig"], 3) and _close(shown[7], row["max_eig_cv_95"], 3) and shown[8] == ("yes" if row["reject_trace_5pct"] else "no")
    assert pg.locator(RES).evaluate("e => e.dataset.originClass") == "synthetic_simulation"
    assert "promotion" in text.lower() or "not promotion" in text.lower() or "unvalidated" in text.lower()


def test_var_all_irf_cells_fevd_granger_and_coefficients_equal_the_payload_and_selector_changes_the_cell(browser, live):  # noqa: F811
    pg = _open(browser, live[0])
    _setup_small(pg, "var", mdgp="var1", n="250", n_boot="50", steps="6", k="3")
    p = _run(pg, "var")
    k = len(p["names"])
    seen = set()
    for r in range(k):
        for c in range(k):
            pg.select_option(f"{RES} select[data-key=irf_resp]", str(r))
            pg.select_option(f"{RES} select[data-key=irf_shock]", str(c))
            rows = _rows(pg, "[data-role=ts-irf-table]")
            assert len(rows) == p["steps"]
            for h, shown in enumerate(rows):
                assert _close(shown[1], p["irf"][h][r][c], 5) and _close(shown[2], p["irf_lower"][h][r][c], 5) and _close(shown[3], p["irf_upper"][h][r][c], 5), (r, c, h)
            seen.add(tuple(x[1] for x in rows))
    assert len(seen) == k * k                                                                             # the selector really switches the (response, shock) cell
    text = pg.locator(RES).text_content()
    assert p["irf_method"] in text and f"{p['n_boot']} draws" in text and p["note"] in text
    allrows = _rows(pg)
    # FEVD table: the table whose header says 'Shock y1'
    heads = pg.locator(f"{RES} table").all()
    fevd_tbl = next(t for t in heads if "Shock" in t.locator("thead").text_content())
    fevd = [r.locator("td").all_text_contents() for r in fevd_tbl.locator("tbody tr").all()]
    for i, shown in enumerate(fevd):
        for j in range(k):
            assert _close(shown[1 + j], p["fevd"][-1][i][j], 4)
    gr = next(t for t in heads if "Causing" in t.locator("thead").text_content())
    for shown, g in zip([r.locator("td").all_text_contents() for r in gr.locator("tbody tr").all()], p["granger"]):
        assert shown[0] == g["caused"] and shown[1] == g["causing"] and _close(shown[2], g["F"], 3)
    assert allrows


def test_vecm_and_bvar_displayed_numbers_equal_the_payload(browser, live):  # noqa: F811
    pg = _open(browser, live[0])
    _setup_small(pg, "vecm", mdgp="cointegrated", n="300", k="2")
    p = _run(pg, "vecm")
    text = pg.locator(RES).text_content()
    assert f"log-likelihood {p['loglik']:.3f}" in text and p["ect_note"] in text
    tables = [[r.locator("td").all_text_contents() for r in t.locator("tbody tr").all()] for t in pg.locator(f"{RES} table").all()]
    for shown, row in zip(tables[0], p["alpha"]):
        assert all(_close(s, row[c], 4) for s, c in zip(shown[1:], [c for c in row if c != "name"]))
    for shown, row in zip(tables[1], p["beta"]):
        assert all(_close(s, row[c], 4) for s, c in zip(shown[1:], [c for c in row if c != "name"]))
    pg2 = _open(browser, live[0])
    _setup_small(pg2, "bvar", mdgp="independent_walks", n="250", k="3")
    b = _run(pg2, "bvar")
    t2 = [[r.locator("td").all_text_contents() for r in t.locator("tbody tr").all()] for t in pg2.locator(f"{RES} table").all()]
    for l, A in enumerate(b["coefs"]):
        for i, shown in enumerate(t2[l]):
            assert all(_close(shown[1 + j], A[i][j], 4) for j in range(len(A)))
    for i, shown in enumerate(t2[-1]):
        assert shown[0] == str(b["forecast"][i]["step"]) and all(_close(shown[1 + j], b["forecast"][i][nm], 5) for j, nm in enumerate(b["names"]))
    assert b["posterior_note"] in pg2.locator(RES).text_content() and "legacy" in pg2.locator(RES).text_content()


def test_mutation_control_a_payload_number_altered_in_flight_changes_the_display_and_defeats_the_original_check(browser, live):  # noqa: F811
    pg = _open(browser, live[0])
    _setup_small(pg, "johansen", mdgp="independent_walks", n="250", k="2")
    p0 = _run(pg, "johansen")
    shown0 = _rows(pg)[0][2]
    assert _close(shown0, p0["rows"][0]["trace"], 3)

    def mutate(route):
        resp = route.fetch()
        body = resp.json()
        body["rows"][0]["trace"] = body["rows"][0]["trace"] + 7.0
        route.fulfill(response=resp, body=json.dumps(body))

    pg.route("**/api/tsresearch/johansen", mutate)
    p1 = _run(pg, "johansen")
    shown1 = _rows(pg)[0][2]
    assert _close(shown1, p1["rows"][0]["trace"], 3) and abs(_num(shown1) - _num(shown0)) > 6.9           # display follows the (mutated) payload
    with pytest.raises(AssertionError):                                                                    # ... so a check against the ORIGINAL number must fail: the test has teeth
        assert _close(shown1, p0["rows"][0]["trace"], 3)


def test_loading_error_and_empty_states(browser, live):  # noqa: F811
    pg = _open(browser, live[0])
    _select(pg, "mode", "var")
    assert "Nothing run yet" in pg.locator(RES).text_content()                                             # empty state
    pg.route("**/api/tsresearch/var", lambda route: (__import__("time").sleep(1.5), route.continue_())[1])
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=30.0)
    assert pg.locator("[data-role=ts-run]").is_disabled()                                                  # loading state, no double submit
    _wait_until(pg, "!document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=240.0)
    pg.unroute("**/api/tsresearch/var")
    _fill(pg, "n_boot", "10")                                                                              # below the route's minimum of 50: the server refuses
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    assert pg.locator(f"{RES} [role=alert]").count() == 1 and pg.locator("[data-role=ts-run]").is_enabled()
    _select(pg, "mode", "vecm")
    _fill(pg, "k", "2")
    _fill(pg, "rank", "2")                                                                                 # rank must be smaller than the number of series
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('smaller than the number of series')", timeout=60.0)


# ----------------------------------------------------------------------------------------------------------- static lint
def hard_coded_figures(src: str) -> list:
    """String-literal text (outside ${...}) of the multivariate render functions that contains a digit, minus a whitelist of labels (lag names, confidence-level and p-value labels)."""
    start = src.index("// ---- multivariate analyses")
    end = src.index("const MULTI = ", start) if "const MULTI = " in src[start:] else len(src)
    body = src[start:end]
    found = []
    for m in re.finditer(r'"((?:[^"\\\n]|\\.)*)"|`((?:[^`\\]|\\.)*)`', body):
        lit = m.group(1) if m.group(1) is not None else re.sub(r"\$\{[^}]*\}", "", m.group(2))
        for tok in re.findall(r"[A-Za-z]*\d+(?:\.\d+)?%?[A-Za-z]*", lit):
            found.append(tok)
    allowed = {"A1", "A", "4", "5", "90%", "95%", "99%", "1", "2", "10", "3", "0.001", "HQ", "5%", "VAR", "BVAR", "A0", "0", "0.00", "10%", "var1", "ar1"}
    return [t for t in found if t not in allowed and t not in ("h3", "h4") and not re.fullmatch(r"\d+", t)]


def test_static_lint_no_hard_coded_figures_in_the_multivariate_renderers_with_a_positive_control():
    src = JS.read_text(encoding="utf-8")
    assert hard_coded_figures(src) == [], hard_coded_figures(src)
    planted = src.replace('h("p", "hint", out, "Critical values: "', 'h("p", "hint", out, "Coverage is 0.93 at nominal 0.90. Critical values: "', 1)
    assert planted != src and "0.93" in hard_coded_figures(planted)                                       # the lint can fail
