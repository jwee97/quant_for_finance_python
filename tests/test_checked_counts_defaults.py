"""Defaults sweep (round 16): a ``checked_counts`` guard sees only the arguments a caller passes, so a guard that refuses the function's OWN default would hide until someone passes that value
explicitly (bayesian_covariance(n_draws=0) was refused although 0 is the documented default). Every default of every guarded parameter, in every module of src, must pass its own guard."""
from __future__ import annotations

import importlib
import inspect
import pkgutil

import src


def _functions():
    for m in pkgutil.walk_packages(src.__path__, "src.", onerror=lambda n: None):
        if m.name.endswith(("__main__", ".cli")):
            continue
        try:
            mod = importlib.import_module(m.name)
        except (Exception, SystemExit):                                            # noqa: BLE001  (optional dependencies and CLI entry modules: other tests own them)
            continue
        for name, obj in vars(mod).items():
            if callable(obj) and hasattr(obj, "__count_check__") and getattr(obj, "__module__", None) == m.name:
                yield f"{m.name}:{name}", obj
            elif inspect.isclass(obj) and obj.__module__ == m.name:
                for mn, f in vars(obj).items():
                    if callable(f) and hasattr(f, "__count_check__"):
                        yield f"{m.name}:{name}.{mn}", f


def test_every_default_value_of_a_guarded_parameter_passes_its_own_guard():
    bad, n = [], 0
    for key, f in _functions():
        sig = inspect.signature(f)
        for pname in f.__count_names__:
            p = sig.parameters.get(pname)
            if p is None or p.default is inspect.Parameter.empty or p.default is None:
                continue
            n += 1
            try:
                f.__count_check__({pname: p.default})
            except ValueError as e:
                bad.append((key, pname, p.default, str(e)[:60]))
    assert n > 500, n
    assert bad == [], bad
