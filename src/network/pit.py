"""The point-in-time audit (MASTER_SPEC 7: 'Graph construction uses only information available at the prediction timestamp').

``rewrite_future_check(fn, data, cut)`` runs a graph / residual / signal construction ``fn`` on the data, then on a copy whose rows AFTER ``cut`` are replaced by unrelated random numbers of a similar
scale, and requires every output row dated on or before ``cut`` to be identical. A construction that peeks at any later row (a full-sample mean, a centred window, a smoothed state, a global
standardisation) changes an earlier output and fails. A second run with the rewrite extended to ``cut`` itself shows that the rewrite is not vacuous (the outputs at ``cut`` do change).

The test proves the absence of look-ahead for THIS construction on THIS data shape, to numerical equality; it cannot prove that the inputs themselves were known at their stamped dates
(a restated fundamental, a revised classification): that is a property of the data layer, not of the construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from src.utils.timeparse import as_datetime_index, as_timestamp


def _rows(out, cut: pd.Timestamp):
    """Flatten an output (DataFrame / Series / ndarray-with-dates dict / dict / list) into ``{name: ndarray}`` of the rows dated on or before ``cut``."""
    flat: dict = {}

    def walk(name, o):
        if isinstance(o, (pd.DataFrame, pd.Series)):
            flat[name] = o.loc[o.index <= cut].to_numpy(dtype=float)
        elif isinstance(o, dict):
            if set(o) >= {"dates", "values"}:
                d = as_datetime_index(o["dates"])
                flat[name] = np.asarray(o["values"], float)[np.asarray(d <= cut)]
            else:
                for k, v in o.items():
                    walk(f"{name}/{k}", v)
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(f"{name}[{i}]", v)
        elif o is not None:
            raise TypeError(f"cannot audit an output of type {type(o).__name__}: return DataFrames, Series or dicts with 'dates' and 'values'")

    walk("out", out)
    return flat


def rewrite_future(data, cut, seed: int = 0, include_cut: bool = False):
    """A copy of ``data`` (a DataFrame or a dict of DataFrames) whose rows after ``cut`` (or from ``cut`` on) are replaced by draws from a normal distribution with the column's mean and 3x its standard deviation."""
    cut = as_timestamp(cut, name="cut", naive=True, required=True)
    rng = np.random.default_rng(seed)

    def one(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        mask = (out.index >= cut) if include_cut else (out.index > cut)
        if mask.any():
            mu, sd = df.mean().to_numpy(), df.std().fillna(1.0).to_numpy() * 3.0 + 1e-9
            out.loc[mask] = mu + sd * rng.standard_normal((int(mask.sum()), df.shape[1]))
        return out

    return {k: one(v) for k, v in data.items()} if isinstance(data, dict) else one(data)


def rewrite_future_check(fn, data, cut, seed: int = 0, atol: float = 1e-10) -> dict:
    """Audit ``fn(data)`` for look-ahead at ``cut`` (see the module docstring). Returns ``passed``, the largest difference found, how many values were compared and whether the rewrite changed the output at ``cut``
    (``rewrite_effective``: if it did not, the check proves nothing and ``passed`` is False)."""
    cut = as_timestamp(cut, name="cut", naive=True, required=True)
    base = _rows(fn(data), cut)
    alt = _rows(fn(rewrite_future(data, cut, seed)), cut)
    if set(base) != set(alt):
        return {"passed": False, "reason": "the output structure changed when the future was rewritten", "max_abs_diff": float("nan"), "n_compared": 0, "rewrite_effective": False}
    worst, count = 0.0, 0
    for k in base:
        a, b = base[k], alt[k]
        if a.shape != b.shape:
            return {"passed": False, "reason": f"{k}: different number of rows on or before the cut", "max_abs_diff": float("nan"), "n_compared": count, "rewrite_effective": False}
        same_nan = np.array_equal(np.isnan(a), np.isnan(b))
        if not same_nan:
            return {"passed": False, "reason": f"{k}: missing values differ", "max_abs_diff": float("nan"), "n_compared": count, "rewrite_effective": False}
        if a.size and np.isfinite(a).any():
            worst = max(worst, float(np.nanmax(np.abs(a - b))))
        count += int(np.isfinite(a).sum())
    full = _rows(fn(data), cut + pd.Timedelta(days=36500))
    alt_full = _rows(fn(rewrite_future(data, cut, seed, include_cut=True)), cut + pd.Timedelta(days=36500))
    effective = any(a.shape == alt_full[k].shape and not np.allclose(a, alt_full[k], equal_nan=True, atol=atol) for k, a in full.items())
    return {"passed": bool(worst <= atol and effective and count > 0), "max_abs_diff": worst, "n_compared": count, "rewrite_effective": bool(effective), "atol": atol, "cut": str(cut.date()),
            "reason": None if (worst <= atol and effective and count > 0) else ("look-ahead: an output on or before the cut changed when the future was rewritten" if worst > atol else "the check is vacuous (nothing to compare, or the rewrite changed nothing)")}
