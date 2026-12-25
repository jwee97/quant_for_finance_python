"""Section 5 round 16 (independent verifier): positive controls for the round-15 additions that were checked by hand-probe (each an ordinary assertion): the fixer's extra refusals do not refuse the legitimate
inputs probed, and the refusals the fixer added are real under ``python -O``."""
from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def test_a_nat_available_at_is_a_domain_error_even_under_python_O():
    code = ("import warnings; warnings.filterwarnings('ignore')\nimport pandas as pd\nfrom src.marketdata.store import PointInTimeStore\nfrom src.marketdata.events import COLUMNS\n"
            "d={c:[None] for c in COLUMNS}; d.update(timestamp=[pd.Timestamp('2020-01-01')], available_at=[pd.NaT], vendor_timestamp=[pd.Timestamp('2020-01-01')], instrument_id=['A'], event_type=['bar'], revision=[0])\n"
            "try:\n    PointInTimeStore(pd.DataFrame(d)); print('BUILT')\nexcept ValueError as e:\n    print('REFUSED')\n")
    out = subprocess.run([sys.executable, "-O", "-c", code], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert out == "REFUSED", out


def test_latency_refuses_a_bool_a_bare_number_simulator_argument_and_accepts_python_numbers():
    from src.execution_sim.book import ExecutionSimulator, Latency
    for bad in (True, False, float("nan"), float("inf"), -1.0, "1"):
        with pytest.raises(ValueError):
            Latency(data=bad)
    Latency(data=3, submit=2.5, cancel=0.0, jitter=1)
    with pytest.raises(ValueError):
        ExecutionSimulator(latency=2.0)
    ExecutionSimulator(latency=Latency(data=1.0))


def test_a_business_day_walk_off_the_end_of_the_calendar_is_a_value_error_and_inside_it_still_works():
    from src.instruments.calendars import get_calendar
    for name in ("US", "WEEKDAY", "TARGET"):
        c = get_calendar(name)
        with pytest.raises(ValueError):
            c.add_business_days("9999-12-20", 50)
        assert c.add_business_days("9999-12-20", 5) >= pd.Timestamp("9999-12-27")
        assert c.add_business_days("0001-01-10", -3) == pd.Timestamp("0001-01-05")
        assert c.next_business_day("9999-12-31") == pd.Timestamp("9999-12-31")
    with pytest.raises(ValueError):
        get_calendar("US").previous_business_day("0001-01-01")


@pytest.mark.parametrize("level", [0.0, 1.0, float("inf"), float("nan"), -0.1, 1.5, True])
def test_a_probability_outside_the_open_unit_interval_is_refused_where_the_fixer_added_the_guard(level):
    from src.portfolio.cov_compare import cvar
    from src.probability.ruin import cdar
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
    with pytest.raises(ValueError):
        cvar(r.to_numpy(), level=level)
    with pytest.raises(ValueError):
        cdar(r, alpha=level)


@pytest.mark.parametrize("level", [0.01, 0.5, 0.95, 0.999])
def test_a_legitimate_probability_is_still_accepted(level):
    from src.portfolio.cov_compare import cvar
    from src.probability.ruin import cdar
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
    assert np.isfinite(cvar(r.to_numpy(), level=level)["cvar"]) and cdar(r, alpha=level) >= 0


def test_the_checked_counts_guard_accepts_numpy_integers_and_whole_floats_and_refuses_flags_and_negatives():
    from src.utils.numeric import checked_counts

    @checked_counts(non_negative=("lag",), whole=("lag",), maximum={"lag": 100})
    def f(lag=1):
        return lag
    for ok in (0, 1, np.int64(5), 5.0, np.float64(21.0), [1, 2, 3]):
        f(lag=ok)
    for bad in (-1, True, 2.5, float("nan"), float("inf"), 101, np.int64(-2), [1, -2]):
        with pytest.raises(ValueError):
            f(lag=bad)


# RETIRED in round 16 fix: asserted that bayesian_covariance(n_draws=0) is still refused (the pinned defect); the defect is fixed. Replacement: tests/test_checked_counts_defaults.py.
@pytest.mark.skip(reason="RETIRED round 16: the pinned n_draws default defect is fixed; see tests/test_checked_counts_defaults.py")
def test_every_checked_counts_default_and_a_set_of_legitimate_values_pass_its_own_guard_except_the_pinned_defect():
    """Differential run: for every function in src decorated with checked_counts (all 1,225 parameters found by ast) the DEFAULT value and the legitimate values 1, 2, 5, 10, 252, np.int64(5), 5.0 (0.05..0.99 for a
    probability) pass the guard. The one exception is the pre-round-15 defect pinned in tests/test_verify_phase2_section5r16_pins.py (bayesian_covariance n_draws=0)."""
    import ast
    import importlib
    import inspect

    from src.utils import numeric as nm
    env = {k: getattr(nm, k) for k in dir(nm) if k.startswith("MAX_")}
    legit_count, legit_prob = [1, 2, 5, 10, 252, np.int64(5), 5.0], [0.05, 0.5, 0.95, 0.99]
    bad, checked = [], 0
    for p in sorted((ROOT / "src").rglob("*.py")):
        if p.name == "__main__.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        mod = "src." + ".".join(p.relative_to(ROOT / "src").with_suffix("").parts)
        mod = mod[:-9] if mod.endswith(".__init__") else mod
        found = []

        def walk(node, prefix):
            for n in ast.iter_child_nodes(node):
                if isinstance(n, ast.FunctionDef):
                    for d in n.decorator_list:
                        if isinstance(d, ast.Call) and getattr(d.func, "id", getattr(d.func, "attr", "")) == "checked_counts":
                            try:
                                found.append((prefix + n.name, {k.arg: eval(compile(ast.Expression(k.value), "<k>", "eval"), {}, env) for k in d.keywords if k.arg != "error"}))
                            except Exception:                                                  # noqa: BLE001  (a non-literal keyword is skipped)
                                pass
                    if "<locals>" not in prefix:
                        walk(n, prefix + n.name + ".<locals>.")
                elif isinstance(n, ast.ClassDef):
                    walk(n, prefix + n.name + ".")
                else:
                    walk(n, prefix)
        walk(tree, "")
        if not found:
            continue
        m = importlib.import_module(mod)
        for qn, kw in found:
            if "<locals>" in qn:
                continue
            obj = m
            try:
                for part in qn.split("."):
                    obj = getattr(obj, part)
                sig = inspect.signature(inspect.unwrap(obj))
            except Exception:                                                                  # noqa: BLE001
                continue
            stub = lambda *a, **k: None                                                        # noqa: E731
            stub.__signature__, stub.__name__ = sig, qn
            g = nm.checked_counts(**kw)(stub)
            for n in set(kw.get("non_negative", ())) | set(kw.get("positive", ())) | set(kw.get("finite", ())) | set(kw.get("probability", ())):
                if n not in sig.parameters:
                    continue
                checked += 1
                cands = [sig.parameters[n].default] if sig.parameters[n].default not in (inspect._empty, None) else []
                for v in (legit_prob if n in kw.get("probability", ()) else legit_count):
                    if (n in kw.get("positive", ()) and v <= 0) or (n in kw.get("whole", ()) and v != int(v)) or (n in kw.get("maximum", {}) and v > kw["maximum"][n]):
                        continue
                    cands.append(v)
                for v in cands:
                    try:
                        g(**{n: v})
                    except Exception as e:                                                     # noqa: BLE001
                        bad.append((mod, qn, n, v, str(e)[:60]))
    assert checked > 1000, checked
    assert [b[:3] for b in bad] == [("src.portfolio.cov_advanced", "bayesian_covariance", "n_draws")], bad
