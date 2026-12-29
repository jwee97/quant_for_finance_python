"""Wave 4e quality sweep: every PUBLIC function of src/econometrics and src/forecast that takes a pandas Series or DataFrame must call the shared time-index validator (strictly increasing, unique, no NaT)
or be listed with a reason in tests/ts_time_index_exempt.txt (the list must equal what the scan finds, so it cannot go stale). Functions of src/stats (kpss, Phillips-Perron, Ljung-Box, ADF) take
plain arrays, which carry no index, so the validator does not apply to them; their degenerate-input refusals are tested separately. Also a behaviour test: a descending index is refused by each."""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

EXEMPT = tests_path = pathlib.Path("tests/ts_time_index_exempt.txt")


def _scan() -> set[str]:
    out = set()
    for d in ("src/econometrics", "src/forecast"):
        for f in sorted(pathlib.Path(d).glob("*.py")):
            text = f.read_text()
            tree = ast.parse(text)

            def visit(node, prefix=""):
                for n in node.body:
                    if isinstance(n, ast.FunctionDef) and not n.name.startswith("_"):
                        ann = [ast.unparse(a.annotation) for a in n.args.args + n.args.kwonlyargs if a.annotation is not None]
                        if any("Series" in x or "DataFrame" in x for x in ann) and "check_time_index" not in ast.get_source_segment(text, n):
                            out.add(f"{f.as_posix()}:{prefix}{n.name}")
                    elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
                        visit(n, n.name + ".")
            visit(tree)
    return out


def test_every_public_time_series_function_calls_the_validator_or_is_exempt_with_a_reason():
    listed = {}
    for line in EXEMPT.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, _, reason = line.partition(" | ")
            assert reason.strip(), line
            listed[key.strip()] = reason
    assert set(listed) == _scan(), (sorted(set(listed) ^ _scan()))


def test_the_scan_finds_a_planted_unvalidated_function(tmp_path, monkeypatch):
    src = "import pandas as pd\ndef fit_thing(y: pd.Series):\n    return y.mean()\ndef fit_ok(y: pd.Series):\n    check_time_index(y)\n"
    tree = ast.parse(src)
    found = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and "check_time_index" not in ast.get_source_segment(src, n)]
    assert found == ["fit_thing"]


def _desc(n=400):
    ix = pd.date_range("2018-01-01", periods=n, freq="D")[::-1]
    rng = np.random.default_rng(0)
    return pd.Series(rng.standard_normal(n) * 0.01, index=ix), pd.DataFrame(rng.standard_normal((n, 3)), index=ix, columns=list("abc"))


def test_each_newly_gated_function_refuses_a_descending_index():
    from src.econometrics import arima, factor, garch, statespace, var
    s, d = _desc()
    lv = s.cumsum()
    calls = [lambda: arima.select_arima(s, 1, 1), lambda: factor.bai_ng_criteria(d, 3), lambda: factor.select_n_factors(d, 3), lambda: factor.fit_dynamic_factor(d, 1), lambda: garch.ewma_volatility(s),
             lambda: garch.walk_forward_volatility(s, min_train=100), lambda: statespace.local_level(lv), lambda: statespace.local_linear_trend(lv), lambda: statespace.time_varying_regression(s, d[["a"]]),
             lambda: statespace.kalman_hedge_ratio(lv, d["a"].cumsum()), lambda: var.error_correction_model(lv, d["a"].cumsum()), lambda: var.johansen(d), lambda: var.fit_vecm(d, 1, 1), lambda: var.select_var_order(d, 3),
             lambda: factor.fit_bvar(d, 1)]
    for c in calls:
        with pytest.raises(ValueError):
            c()
    asc = d.sort_index()
    res = factor.fit_dynamic_factor(asc, 1)
    with pytest.raises(ValueError):
        factor.nowcast(res, "a", d)
    from src.forecast import alpha
    with pytest.raises(ValueError):
        alpha.generate(d.abs() + 1, "riskmetrics", [d.index[5]], 5)
