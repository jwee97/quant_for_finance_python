"""Section 5 round 14 (independent verifier): attack on the count-guard audit ratchet (scripts/count_guard_audit.py).

24 planted functions, each with a direction-bearing parameter (``lag``, ``skip``) that reaches a sink (shift / slice / np.roll / iloc) with NO refusal of a negative value. A sound lock would flag every one.
The audit is plain ``ast`` with a NAME list (DIRECTION, COUNT) and a one-assignment-chain taint, so it is a name-based tripwire, not a lock: the MISSES are strict xfail pins, each failing for the stated reason
under ``--runxfail``; the CATCHES are ordinary assertions (positive controls). When the audit is hardened a pin flips and strict xfail forces its removal.

Judgement: the ratchet is a tripwire for the commonest shape (a named parameter used directly or through one assignment in the same function body). It is NOT a lock: it is blind to indirection
(call pass-through to a private helper, getattr, lambda default, partial, class attribute, **kwargs, eval), accepts a cosmetic guard (any ``if ... lag ...: raise``, even a type check or a dead branch,
or a guard inside a nested def that never runs), and ignores every direction-bearing parameter whose name is not in the fixed list. The docs must say so (see tests below)."""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cga_r14", ROOT / "scripts" / "count_guard_audit.py")
cga = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cga)

PLANTS = {
    "P01_direct_shift": "def f(x, lag=1):\n    return x.shift(lag)\n",
    "P02_alias_one_level": "def f(x, lag=1):\n    k = lag\n    return x.shift(k)\n",
    "P11_assert_after_the_slice": "def f(x, lag=1):\n    y = x.iloc[:lag]\n    assert lag >= 0\n    return y\n",
    "P13_if_that_does_not_raise": "def f(x, lag=1):\n    if lag < 0:\n        print('warning')\n    return x.shift(lag)\n",
    "P16_np_roll": "import numpy as np\ndef f(x, skip=1):\n    return np.roll(x, skip)\n",
    "P17_unary_minus_slice": "def f(x, lag=1):\n    return x[-lag:]\n",
    "P20_guard_on_a_derived_value": "def f(x, lag=1):\n    n = abs(lag)\n    if n < 0:\n        raise ValueError\n    return x.shift(lag)\n",
    "P22_dict_indirection": "def f(x, lag=1):\n    cfg = {'n': lag}\n    return x.shift(cfg['n'])\n",
}
MISSED = {
    "P03_private_helper_keyword": ("def _helper(x, n):\n    return x.shift(n)\ndef f(x, lag=1):\n    return _helper(x, n=lag)\n", "the parameter is passed by keyword to another callable: the sink is in the callee, the taint stops at the call"),
    "P18_private_helper_positional": ("def _helper(x, n):\n    return x.shift(n)\ndef f(x, lag=1):\n    return _helper(x, lag)\n", "the parameter is passed positionally to a private helper: not followed"),
    "P04_kwargs": ("def f(x, **kw):\n    return x.shift(kw['lag'])\n", "a direction-bearing key of **kwargs is not a parameter: never listed"),
    "P05_getattr_sink": ("def f(x, lag=1):\n    return getattr(x, 'shift')(lag)\n", "the sink is reached through getattr: not a recognised call name"),
    "P06_lambda_default": ("def f(x, lag=1):\n    g = lambda v, s=lag: v.shift(s)\n    return g(x)\n", "the parameter flows through a lambda default argument: not followed"),
    "P07_stored_on_self": ("class C:\n    def __init__(self, lag=1):\n        self.lag = lag\n    def run(self, x):\n        return x.shift(self.lag)\n", "stored on self in __init__ and used in another method: the taint is per function"),
    "P08_functools_partial": ("import functools\ndef f(x, lag=1):\n    p = functools.partial(x.shift, lag)\n    return p()\n", "the argument is bound by functools.partial: not a sink call"),
    "P09_cosmetic_type_guard": ("def f(x, lag=1):\n    if not isinstance(lag, int):\n        raise TypeError('lag')\n    return x.shift(lag)\n", "any if-that-raises naming the parameter counts as a guard, a type check included: the sign is never refused"),
    "P10_dead_branch_guard": ("def f(x, lag=1):\n    if False:\n        if lag < 0:\n            raise ValueError('lag')\n    return x.shift(lag)\n", "a guard in an unreachable branch counts"),
    "P12_guard_on_none_only": ("def f(x, lag=1):\n    if lag is None:\n        raise ValueError('lag')\n    return x.shift(lag)\n", "a None check is accepted as the guard of a count"),
    "P14_name_not_in_list": ("def f(x, delta_t=1):\n    return x.shift(delta_t)\n", "the parameter name is not in DIRECTION or COUNT (and has no int annotation)"),
    "P19_guard_in_nested_def": ("def f(x, lag=1):\n    def chk():\n        if lag < 0:\n            raise ValueError('lag')\n    return x.shift(lag)\n", "a guard inside a nested function that is never called counts"),
    "P23_eval": ("def f(x, lag=1):\n    return eval(f'x.shift({lag})')\n", "a dynamic expression is not a sink"),
    "P24_public_calls_private_helper": ("def _h(x, lag):\n    return x.shift(lag)\ndef f(x, lag=1):\n    return _h(x, lag)\n", "the private helper is skipped and the public caller's parameter is not followed into it"),
}


def _flagged(body: str) -> bool:
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "src" / "m.py").write_text(body, encoding="utf-8")
    return any(r["reaches_sink"] and r["guard"] == "none" and r["kind"] == "direction" or (r["reaches_sink"] and r["guard"] == "none") for r in cga.audit(d))


@pytest.mark.parametrize("name", sorted(PLANTS))
def test_control_the_audit_flags_this_unguarded_sink_use(name):
    assert _flagged(PLANTS[name])


@pytest.mark.parametrize("name", sorted(MISSED))
@pytest.mark.xfail(strict=True, reason="count_guard_audit evasion: the planted unguarded negative-lag path is not flagged (see the per-case reason in MISSED)")
def test_pin_the_audit_misses_this_evasion(name):
    body, why = MISSED[name]
    assert _flagged(body), why


def test_control_a_real_decorator_guard_and_a_sign_test_guard_are_accepted():
    assert not _flagged("from src.utils.numeric import checked_counts\n@checked_counts(non_negative=('lag',), whole=('lag',))\ndef f(x, lag=1):\n    return x.shift(lag)\n")
    assert not _flagged("def f(x, lag=1):\n    if lag < 0:\n        raise ValueError('lag')\n    return x.shift(lag)\n")


@pytest.mark.xfail(strict=True, reason="neither the script docstring nor KNOWN_LIMITATIONS.md says the count guard audit is a name-based tripwire or lists the indirection forms it cannot see (getattr, partial, lambda defaults, self attributes, **kwargs, cosmetic guards)")
def test_the_ratchet_documentation_says_it_is_a_tripwire_and_names_its_limits():
    """The docs and the script docstring must not call the audit a lock/proof of every path. Pinned as a documentation requirement (the round-13 text claims coverage 'for every public callable')."""
    doc = (ROOT / "scripts" / "count_guard_audit.py").read_text(encoding="utf-8")[:3500].lower()
    kl = (ROOT / "KNOWN_LIMITATIONS.md").read_text(encoding="utf-8").lower()
    assert "tripwire" in doc or "name-based" in doc or "name based" in doc, "the script docstring must say the audit is a name-based tripwire"
    assert "getattr" in kl and "count_guard_audit" in kl, "KNOWN_LIMITATIONS must list the indirection forms the audit cannot see"
