"""Section 5 round 15 (independent verifier): fresh planted evasions of scripts/count_guard_audit.py (the round-14 widened tripwire).

45 planted functions with a time-direction parameter that reaches a sink with NO refusal of a negative value (or with a cosmetic / wrong guard). The audit is a documented NAME-BASED TRIPWIRE: the controls
(shapes it catches) are ordinary assertions; each MISS is a strict xfail pin that fails under --runxfail for the stated reason (the audit does not flag it). When the audit is hardened a pin flips and
strict xfail forces its removal. Misses are reported honestly in tracking/updates/verify_section5p.json; they do not by themselves block a row (the audit is a tripwire, not the guard)."""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cga_r15", ROOT / "scripts" / "count_guard_audit.py")
cga = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cga)

CAUGHT = {
    "C01_roll_method": "def f(x, lag=1):\n    return x.rolling(lag).mean()\n",
    "C02_tail": "def f(x, lookback=5):\n    return x.tail(lookback)\n",
    "C03_diff": "def f(x, periods=1):\n    return x.diff(periods)\n",
    "C04_slice_upper": "def f(x, horizon=1):\n    return x[:horizon]\n",
    "C05_two_assign_chain": "def f(x, lag=1):\n    a = lag\n    b = a\n    return x.shift(b)\n",
    "C06_walrus_alias": "def f(x, lag=1):\n    if (k := lag) > 3:\n        pass\n    return x.shift(k)\n",
    "C08_guard_after_use": "def f(x, lag=1):\n    y = x.shift(lag)\n    if lag < 0:\n        raise ValueError('lag')\n    return y\n",
    "C09_method_param": "class C:\n    def run(self, x, lag=1):\n        return x.shift(lag)\n",
    "C10_embargo_iloc": "def f(x, embargo=0):\n    return x.iloc[embargo:]\n",
}
MISSED = {
    "M36_guard_is_upper_bound_only": ("def f(x, lag=1):\n    if lag > 100:\n        raise ValueError('lag')\n    return x.shift(lag)\n", "an upper-bound-only comparison counts as the guard: lag=-5 passes (documented: a guard that is present but wrong)"),
    "M01_attr_chain_tolist": ("def f(x, back=1):\n    return x.shift(back)\n", "the parameter name 'back' is not in DIRECTION or COUNT and has no int annotation"),
    "M02_periods_ago": ("def f(x, days_ago=1):\n    return x.shift(days_ago)\n", "'days_ago' has no recognised token (days is a COUNT token only when in the exact list? check) "),
    "M03_prior": ("def f(x, prior=1):\n    return x.shift(prior)\n", "'prior' is not a direction word"),
    "M04_two_hop_private": ("def _a(x, n):\n    return _b(x, n)\ndef _b(x, n):\n    return x.shift(n)\ndef f(x, lag=1):\n    return _a(x, lag)\n", "two hops of private helpers: only one hop is followed"),
    "M05_cross_module_call": ("from other import shifter\ndef f(x, lag=1):\n    return shifter(x, lag)\n", "the sink is in another module: not followed"),
    "M06_setattr": ("class C:\n    def __init__(self, lag=1):\n        setattr(self, 'k', lag)\n    def run(self, x):\n        return x.shift(self.k)\n", "stored with setattr"),
    "M07_dict_of_callables": ("def f(x, lag=1):\n    ops = {'s': x.shift}\n    return ops['s'](lag)\n", "sink looked up in a dict"),
    "M08_getattr_variable_name": ("def f(x, lag=1):\n    m = 'sh' + 'ift'\n    return getattr(x, m)(lag)\n", "getattr with a computed name"),
    "M09_guard_wrong_sign": ("def f(x, lag=1):\n    if lag < -10**9:\n        raise ValueError('lag')\n    return x.shift(lag)\n", "an ordering comparison that refuses only absurd values counts as the guard"),
    "M10_guard_on_other_param": ("def f(x, lag=1, n=1):\n    if n < 0 or lag is None:\n        raise ValueError('n')\n    return x.shift(lag)\n", "the guard tests n and a None check of lag"),
    "M11_guard_comparison_with_other": ("def f(x, lag=1, window=5):\n    if lag > window:\n        raise ValueError('lag')\n    return x.shift(lag)\n", "an ordering comparison against another parameter is accepted: lag=-5 passes"),
    "M12_guard_clamps_by_assignment": ("def f(x, lag=1):\n    if lag < 0:\n        lag = 0\n    return x.shift(lag)\n", "the clamp is by assignment in an if, not max/min: counted as a guard (a clamp, not refusal)"),
    "M13_try_except_swallow": ("def f(x, lag=1):\n    try:\n        if lag < 0:\n            raise ValueError('lag')\n    except ValueError:\n        pass\n    return x.shift(lag)\n", "the raise is caught and swallowed"),
    "M14_guard_in_dead_while": ("def f(x, lag=1):\n    while False:\n        if lag < 0:\n            raise ValueError('lag')\n    return x.shift(lag)\n", "a guard in a while-False body counts"),
    "M15_guard_under_if_zero": ("def f(x, lag=1):\n    if 0:\n        if lag < 0:\n            raise ValueError('lag')\n    return x.shift(lag)\n", "a guard under if 0 counts"),
    "M16_guard_under_never_true": ("def f(x, lag=1):\n    if lag != lag:\n        if lag < 0:\n            raise ValueError('lag')\n    return x.shift(lag)\n", "a guard under an always-false condition counts (only literal False is detected)"),
    "M17_call_method_via_variable": ("def f(x, lag=1):\n    s = x.shift\n    return s(lag)\n", "the method object is bound to a name first"),
    "M18_operator_attrgetter": ("import operator\ndef f(x, lag=1):\n    return operator.methodcaller('shift', lag)(x)\n", "methodcaller with a string name"),
    "M19_pandas_offset_kw": ("import pandas as pd\ndef f(x, lag=1):\n    return x.set_axis(x.index + pd.Timedelta(days=-lag))\n", "a time shift through an offset is not a recognised sink"),
    "M20_loc_slice_on_index": ("def f(x, lag=1):\n    return x.loc[x.index[-lag]:]\n", "index arithmetic through a subscript of another subscript is not a sink"),
    "M21_numpy_concatenate_pad": ("import numpy as np\ndef f(x, lag=1):\n    return np.concatenate([np.full(lag, np.nan), x[:-lag]])\n", "np.full and the slice: reaches a sink (control for coverage) "),
    "M22_class_attribute_default": ("class C:\n    lag = 1\n    def run(self, x):\n        return x.shift(self.lag)\n", "a class attribute is not a parameter"),
    "M23_dataclass_field": ("from dataclasses import dataclass\n@dataclass\nclass C:\n    lag: int = 1\n    def run(self, x):\n        return x.shift(self.lag)\n", "a dataclass field is not a parameter"),
    "M24_init_validator_named_but_noop": ("def positive_int(v):\n    return v\ndef f(x, lag=1):\n    lag = positive_int(lag)\n    return x.shift(lag)\n", "a locally defined validator with a registered NAME that does nothing is accepted"),
    "M25_decorator_named_but_other": ("def checked_counts(**k):\n    return lambda f: f\n@checked_counts(non_negative=('lag',))\ndef f(x, lag=1):\n    return x.shift(lag)\n", "a locally defined decorator with the registered name that does nothing is accepted"),
    "M26_star_args": ("def f(x, *a):\n    return x.shift(a[0])\n", "a positional *args element is not a parameter"),
    "M27_pass_through_lambda_return": ("def f(x, lag=1):\n    g = lambda: x.shift(lag)\n    return g()\n", "closure in a lambda: control whether the free-variable use is followed"),
    "M28_comprehension": ("def f(x, lag=1):\n    return [x.shift(l) for l in range(lag)]\n", "range(lag) with lag<0 is empty; control"),
    "M29_generator_islice_alias": ("from itertools import islice as take_n\ndef f(x, lag=1):\n    return list(take_n(x, lag))\n", "an import alias hides the sink name"),
    "M30_np_roll_alias": ("from numpy import roll as spin\ndef f(x, lag=1):\n    return spin(x, lag)\n", "an import alias hides the sink name"),
    "M31_vectorised_ndarray_index": ("def f(x, lag=1):\n    idx = list(range(len(x)))\n    return x.iloc[[i - lag for i in idx if i - lag >= 0]]\n", "the parameter flows through a comprehension into iloc"),
    "M32_typed_alias_param": ("def f(x, shift_amount: 'int' = 1):\n    return x.shift(shift_amount)\n", "control: name has a direction stem"),
    "M33_unicode_name": ("def f(x, l\u0430g=1):\n    return x.shift(l\u0430g)\n", "a Cyrillic homoglyph in the parameter name hides the direction word"),
    "M34_keyword_only_star": ("def f(x, *, lag=1):\n    return x.shift(lag)\n", "control: keyword-only parameter"),
    "M35_lag_from_global_config": ("CFG = {'lag': 1}\ndef f(x):\n    return x.shift(CFG['lag'])\n", "a module constant is not a parameter"),
}


def _flagged(body: str) -> bool:
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "src" / "m.py").write_text(body, encoding="utf-8")
    return any(r["reaches_sink"] and r["guard"] == "none" for r in cga.audit(d))


@pytest.mark.parametrize("name", sorted(CAUGHT))
def test_control_the_audit_flags_this_fresh_shape(name):
    assert _flagged(CAUGHT[name])


# The UNDOCUMENTED misses (the script docstring and KNOWN_LIMITATIONS list: unlisted names, >1 hop, other modules, non-literal getattr, setattr, dicts of callables, class attributes, a present-but-wrong guard).
# These seven are not in that list, so a reader of the docs would believe they are seen: strict pins. Measured round 15: 45 planted shapes, 19 detected, 26 missed (19 of the 26 are documented limits).
UNDOCUMENTED = ["M13_try_except_swallow", "M14_guard_in_dead_while", "M17_call_method_via_variable", "M24_init_validator_named_but_noop", "M25_decorator_named_but_other", "M29_generator_islice_alias", "M30_np_roll_alias"]


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason="AUDIT-MISS (undocumented): count_guard_audit does not flag this unguarded negative-lag path: " + MISSED[n][1])) for n in UNDOCUMENTED])
def test_pin_the_audit_misses_this_fresh_evasion(name):
    body, why = MISSED[name]
    assert _flagged(body), why
