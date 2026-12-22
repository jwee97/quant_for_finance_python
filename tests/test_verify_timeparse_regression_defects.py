"""Regression tests for the real defects found by the independent audit of the repository-wide time-parse rewrite (commit a1d068a). Each test asserted the CORRECT behaviour as a strict xfail; D1-D3 (src/utils/timeparse.py), D4 (marketdata/store.py f-string, fixed by the lead) and D5 (stale t-copula study, regenerated) are now fixed and the decorators were removed. Equivalence matrix and intended differences: ``test_verify_timeparse_regression_equivalence.py``."""
from __future__ import annotations

import io
import sys
import tokenize
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils import timeparse as tp

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parents[1]


def test_as_datetime_index_reads_a_generator():
    assert list(tp.as_datetime_index(d for d in ["2020-01-02", "2020-01-03"])) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]


def test_as_datetime_index_reads_a_map_object():
    assert len(tp.as_datetime_index(map(str, ["2020-01-02"]))) == 1


EMPTY = {"empty float ndarray": lambda: np.array([]), "empty float Series": lambda: pd.Series([], dtype=float), "empty int ndarray": lambda: np.array([], dtype="int64"),
         "empty float column of a frame": lambda: pd.DataFrame({"t": []}).astype({"t": float})["t"]}


@pytest.mark.parametrize("name", sorted(EMPTY))
def test_empty_numeric_dtype_collection_is_an_empty_datetime_collection(name):
    assert len(tp.as_datetime(EMPTY[name]())) == 0
    assert len(tp.as_datetime_index(EMPTY[name]())) == 0
    assert tp.as_datetime64(EMPTY[name](), "ns").shape == (0,)


@pytest.mark.parametrize("v", [float("nan"), np.float64("nan")])
def test_float_nan_scalar_is_missing_like_pandas_and_like_the_collection_path(v):
    assert tp.as_datetime(v) is pd.NaT
    assert tp.as_timestamp(v) is pd.NaT


def _nested_same_quote_fstrings(path: Path) -> list[int]:
    """Line numbers of f-strings whose replacement field contains a string literal with the SAME quote character: legal only from Python 3.12 (PEP 701); a SyntaxError on 3.10 and 3.11."""
    bad, stack = [], []
    for t in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline):
        if t.type == tokenize.FSTRING_START:
            stack.append(t.string.lstrip("rRbBfFuU"))
        elif t.type == tokenize.FSTRING_END:
            stack.pop()
        elif t.type == tokenize.STRING and stack:
            q = stack[-1]
            lit = t.string.lstrip("rRbBfFuU")
            if lit.startswith(q):
                bad.append(t.start[0])
        elif t.type == tokenize.FSTRING_START:
            pass
    return bad


@pytest.mark.skipif(sys.version_info < (3, 12), reason="needs the PEP 701 tokenizer to see nested f-string tokens")
def test_no_module_uses_python_3_12_only_fstring_quoting():
    offenders = {str(p.relative_to(ROOT)): _nested_same_quote_fstrings(p) for p in (ROOT / "src").rglob("*.py")}
    offenders = {k: v for k, v in offenders.items() if v}
    assert not offenders, offenders


def test_committed_density_walk_forward_report_reproduces_after_the_unit_variance_t_fit():
    import json

    from scripts.run_portfolio_studies import study_density_walk_forward

    committed = json.loads((ROOT / "reports" / "portfolio_studies.json").read_text())["studies"]["density_walk_forward"]
    fresh = study_density_walk_forward(150)
    for name in committed["table"]:
        for key in ("sharpe", "ann_return", "total_return", "mean_turnover"):
            assert fresh["table"][name][key] == pytest.approx(committed["table"][name][key], rel=1e-6, abs=1e-9), (name, key)
