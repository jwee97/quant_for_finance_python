"""INDEPENDENT re-verification (round 7) of S14.0.27 vs amended A-001: the whole-dispatch-table status guard (tests/test_s14027_fixer_round6.py::reaches_experiment_store) attacked with handlers that read a saved experiment
through a helper the AST scan can miss. The guard claims 'a new route cannot ship without a status decision, independent of any prefix'. Controls pass today. Pins are strict xfail: each fails today for the stated reason
and must flip by decorator removal only. These are DEVELOPER-TIME gaps of the guard (an HTTP client cannot plant a route); the runtime consequence is a route that reads an experiment with no refusal and no label.
Synthetic data only; no experiment is trained here."""
from __future__ import annotations

import functools

import pytest

from tests.test_s14027_fixer_round6 import reaches_experiment_store


class _Reg:
    """A registry stand-in: the scan is static, so the object is never called."""

    def get_experiment(self, i):
        return {"id": i}

    def forward_signals(self, i):
        return []

    def leaderboard(self):
        return []

    def load_model_bytes(self, i):
        return b""


REGISTRY = _Reg()


def _reader_direct(body):
    return REGISTRY.get_experiment(body["id"])


# ------------------------------------------------------------------------------------------------------------------ controls: the scan sees the plain shapes
def test_control_a_direct_call_is_seen():
    assert reaches_experiment_store(_reader_direct)


def test_control_a_lambda_is_seen():
    h = lambda body: REGISTRY.get_experiment(body["id"])           # noqa: E731
    assert reaches_experiment_store(h)


def test_control_a_wrapped_function_is_seen_through_functools_wraps():
    def deco(f):
        @functools.wraps(f)
        def w(body):
            return f(body)
        return w
    assert reaches_experiment_store(deco(_reader_direct))


def test_control_an_unwrapped_decorator_is_seen_through_the_closure():
    def deco(f):
        def w(body):
            return f(body)
        return w
    assert reaches_experiment_store(deco(_reader_direct))


def test_control_a_handler_with_no_store_access_is_not_flagged():
    def h(body):
        return {"ok": True}
    assert not reaches_experiment_store(h)


# ------------------------------------------------------------------------------------------------------------------ pins
class _CallableHandler:
    def __call__(self, body):
        return REGISTRY.get_experiment(body["id"])


@pytest.mark.xfail(strict=True, reason="PIN R7-G1: a handler registered as a CALLABLE OBJECT (a class with __call__) is invisible to the scan: inspect.getsource(instance) raises TypeError, which reaches_experiment_store turns into `False` "
                   "(`except (OSError, TypeError): return False`). The route reads an experiment and the 'every route has a decision' guard passes. The scan must follow type(f).__call__ (or fail closed when it cannot read the source)")
def test_pin_a_callable_object_handler_that_reads_an_experiment_is_seen():
    assert reaches_experiment_store(_CallableHandler())


@pytest.mark.xfail(strict=True, reason="PIN R7-G2: a functools.partial handler is invisible to the scan (getsource(partial) raises TypeError -> False; the partial's .func is not followed). Same root as R7-G1: an unreadable source is "
                   "treated as 'no store access' (fail OPEN) instead of 'unknown' (fail closed)")
def test_pin_a_functools_partial_handler_that_reads_an_experiment_is_seen():
    assert reaches_experiment_store(functools.partial(_reader_direct))


def _reader_via_alias(body):
    g = REGISTRY.get_experiment                                     # the method is bound to a local name, so the Call's name is `g`, not `get_experiment`
    return g(body["id"])


@pytest.mark.xfail(strict=True, reason="PIN R7-G3: the scan collects the NAMES of Call nodes. A bound method assigned to a local (`g = registry.get_experiment; g(id)`) is called as `g`, so the reader is missed. Attribute REFERENCES that "
                   "are not immediately called (alias, dict value, callback argument) are not collected")
def test_pin_a_bound_method_alias_reader_is_seen():
    assert reaches_experiment_store(_reader_via_alias)


def _reader_via_getattr(body):
    return getattr(REGISTRY, "get_" + "experiment")(body["id"])


@pytest.mark.xfail(strict=True, reason="PIN R7-G4: getattr(registry, <computed name>)(id) is a Call whose name is `getattr`; the computed attribute is not resolved, so the reader is missed")
def test_pin_a_getattr_reader_is_seen():
    assert reaches_experiment_store(_reader_via_getattr)


_DISPATCH = {"read": REGISTRY.get_experiment}


def _reader_via_dict(body):
    return _DISPATCH["read"](body["id"])


@pytest.mark.xfail(strict=True, reason="PIN R7-G5: a dict-dispatched method (`TABLE[name](id)`) is a Call on a Subscript: no name, and the dict value (an attribute reference, not a call) is never collected")
def test_pin_a_dict_dispatched_reader_is_seen():
    assert reaches_experiment_store(_reader_via_dict)


def _reader_via_unlisted_method(body):
    return REGISTRY.forward_signals(body["id"])                      # Registry.forward_signals(exp_id) reads an experiment's signals; load_model_bytes / leaderboard likewise


@pytest.mark.xfail(strict=True, reason="PIN R7-G6: the scan is a fixed deny-list of method NAMES (STORE_CALLS). Registry methods that take an experiment id and read the store but are not in the list (forward_signals, load_model_bytes, "
                   "log_forward_signal ...) are not recognised. A new reader added to Registry later is also missed until the list is edited by hand")
def test_pin_a_registry_method_outside_the_name_list_is_seen():
    assert reaches_experiment_store(_reader_via_unlisted_method)


class _Facade:
    """The handler is a method of an object that is NOT `self` of the handler: the scan follows calls only on the handler's own owner."""

    def __init__(self):
        self.ml = type("ML", (), {"registry": REGISTRY, "inspect": lambda s, i: REGISTRY.get_experiment(i)})()

    def handler(self, body):
        return self.ml.inspect(body["id"])                           # another object's method hides the registry call


@pytest.mark.xfail(strict=True, reason="PIN R7-G7: a call through ANOTHER object's method (`self.research.ml.method(...)`, attribute chains) is followed only when the same name also exists on the handler's own owner or as a module "
                   "function. Most real handlers delegate to `self.research.ml.*` / library objects, so a reader one object away is missed")
def test_pin_a_reader_behind_another_objects_method_is_seen():
    assert reaches_experiment_store(_Facade().handler)
