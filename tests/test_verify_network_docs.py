"""INDEPENDENT check that the numbers quoted in docs/network_alpha.md (section 12 tables, evidence lines, capacity list) are the numbers in reports/network_illustration.json, and that the negative ETF result is what
the file says. (Re-running scripts/run_network_illustration.py reproduced the stored file exactly: 1267 numbers, max abs difference 0; that run takes about 4 minutes, so it is done by hand and recorded in the
verification report rather than inside the suite.)"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "network_alpha.md").read_text()
REP = json.loads((ROOT / "reports" / "network_illustration.json").read_text())
ORDER = ["platform_etfs", "null_world/pca", "spillover_world/ts", "spillover_world/pca", "reversion_world/pca"]


def _tables():
    sec = DOC[DOC.index("## 12."):DOC.index("## 13.")]
    tables, cur = [], None
    for line in sec.splitlines():
        m = re.match(r"\|\s*(linear_factor|pca_residual|pairs|ml_ridge|net_\w+)\s*\|(.*)\|\s*$", line)
        if m:
            cur = cur if cur is not None else []
            cells = [c.strip() for c in m.group(2).split("|")]
            cur.append((m.group(1), cells))
        elif cur is not None and not line.startswith("|"):
            tables.append(cur)
            cur = None
    if cur:
        tables.append(cur)
    return tables


def _f(x):
    return float("nan") if x in ("nan", "") else float(x)


def test_five_tables_are_documented():
    assert len(_tables()) == 5 and all(len(t) == 12 for t in _tables())


@pytest.mark.parametrize("i,key", list(enumerate(ORDER)))
def test_documented_table_equals_the_report_json(i, key):
    rows = _tables()[i]
    src = REP["platform_etfs"] if key == "platform_etfs" else REP["simulated"][key]
    for name, cells in rows:
        r = src["rows"][name]
        net, gross, lag0, turn, ic_cell, alpha_cell = cells[0], cells[1], cells[2], cells[3], cells[4], cells[5] if len(cells) > 5 else ""
        for doc, got, tol in ((net, r["net_sharpe"], 0.006), (gross, r["gross_sharpe"], 0.006), (lag0, r["net_sharpe_lag0"], 0.006), (turn, r["annual_turnover"], 0.6)):
            if doc == "nan":
                assert got is None or not np.isfinite(got), (key, name)
            else:
                assert got == pytest.approx(float(doc), abs=tol), (key, name, doc, got)
        m = re.match(r"(-?[\d.]+|nan) \((-?[\d.]+|nan)\)", ic_cell)
        assert m, ic_cell
        if m.group(1) != "nan":
            assert r["rank_ic"] == pytest.approx(float(m.group(1)), abs=6e-5), (key, name)
            assert r["rank_ic_t"] == pytest.approx(float(m.group(2)), abs=0.06), (key, name)
        if alpha_cell:
            ma = re.match(r"(-?[\d.]+)% \((-?[\d.]+|nan)\)", alpha_cell)
            assert ma, alpha_cell
            assert 100 * r["alpha_vs_benchmarks_ann"] == pytest.approx(float(ma.group(1)), abs=0.06), (key, name)


def test_documented_evidence_lines_equal_the_json():
    ev = re.findall(r"rejected \*\*(\d+)\*\* at FDR 5%; White reality check p = ([\d.]+); best by mean net return: (\w+) \(deflated-Sharpe probability ([\d.]+|n/a[^)]*)\); PBO \(CSCV\) (\d\.\d+)", DOC)
    assert len(ev) == 5
    for (n, p, best, dsr, pbo), key in zip(ev, ORDER):
        src = REP["platform_etfs"] if key == "platform_etfs" else REP["simulated"][key]
        assert src["e_bh_rejected"] == int(n) and src["white_rc_p"] == pytest.approx(float(p), abs=6e-4) and src["best_by_mean"] == best
        if dsr.startswith("n/a"):                                                                                  # the best candidate by mean never trades (a flat stream): its deflated Sharpe is undefined
            assert src["dsr_best"].get("probability") is None
        else:
            assert src["dsr_best"]["probability"] == pytest.approx(float(dsr), abs=6e-4)
        assert src["pbo"]["pbo"] == pytest.approx(float(pbo), abs=6e-3)


def test_documented_capacities_equal_the_json_and_the_negative_etf_result_holds():
    """Changed with the capacity fix (the first version asserted that capacities were reported for six strategies with a NEGATIVE net Sharpe, recording the defect that the capacity curve started from the gross
    return without the linear cost): the curve now deducts the linear cost and a strategy whose net Sharpe at the smallest capital is not positive has capacity 'n/a'."""
    caps = dict(re.findall(r"(\w+) \$([\d,]+)", DOC[DOC.index("Capacity (platform"):DOC.index("| Strategy")]))
    rows = REP["platform_etfs"]["rows"]
    for name, v in caps.items():
        assert rows[name]["capacity"] == pytest.approx(float(v.replace(",", "")), abs=1.0), name
    net = {k: r["net_sharpe"] for k, r in rows.items()}
    # the first version of the report had all 12 net Sharpe ratios negative (-3.34 to -0.25); with the robust lead-lag statistic the near-flat lead-lag book (1.9 trades a year) has +0.13, the other 11 are unchanged
    assert len(net) == 12 and sum(v < 0 for v in net.values()) == 11 and net["net_leadlag"] > 0
    assert min(net.values()) == pytest.approx(-3.34, abs=0.01) and max(v for k, v in net.items() if k != "net_leadlag") == pytest.approx(-0.25, abs=0.01)
    assert max(r["gross_sharpe"] for r in rows.values()) == pytest.approx(0.42, abs=0.01)
    assert REP["platform_etfs"]["e_bh_rejected"] == 0 and REP["platform_etfs"]["white_rc_p"] > 0.9               # no candidate survives the joint evidence
    ll = rows["net_leadlag"]
    assert ll["annual_turnover"] < 3 and ll["rank_ic"] < 0 and abs(ll["alpha_t"]) < 2                              # a near-flat book, wrong-signed IC, insignificant alpha: indistinguishable from noise
    # a strategy with a negative NET Sharpe has no capacity, and the documentation says so
    for k, r in rows.items():
        assert r["capacity"] == "n/a" or (isinstance(r["capacity"], (int, float)) and net[k] > 0), k
    assert set(caps) == {k for k, r in rows.items() if isinstance(r["capacity"], (int, float))}
    assert "n/a" in DOC[DOC.index("Capacity (platform"):DOC.index("| Strategy")]


def test_factor_neutrality_is_reported_and_not_perfect_in_the_illustration():
    rows = REP["platform_etfs"]["rows"]
    betas = {k: r["mean_abs_book_beta"] for k, r in rows.items()}
    assert max(betas.values()) < 0.4 and betas["linear_factor"] > 0.3                      # dollar neutral is not market-beta neutral: the linear-factor book carries |beta| 0.37 to the 15-ETF mean
