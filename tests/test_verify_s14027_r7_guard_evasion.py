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


def test_pin_a_callable_object_handler_that_reads_an_experiment_is_seen():
    assert reaches_experiment_store(_CallableHandler())


def test_pin_a_functools_partial_handler_that_reads_an_experiment_is_seen():
    assert reaches_experiment_store(functools.partial(_reader_direct))


def _reader_via_alias(body):
    g = REGISTRY.get_experiment                                     # the method is bound to a local name, so the Call's name is `g`, not `get_experiment`
    return g(body["id"])


def test_pin_a_bound_method_alias_reader_is_seen():
    assert reaches_experiment_store(_reader_via_alias)


def _reader_via_getattr(body):
    return getattr(REGISTRY, "get_" + "experiment")(body["id"])


def test_pin_a_getattr_reader_is_seen():
    assert reaches_experiment_store(_reader_via_getattr)


_DISPATCH = {"read": REGISTRY.get_experiment}


def _reader_via_dict(body):
    return _DISPATCH["read"](body["id"])


def test_pin_a_dict_dispatched_reader_is_seen():
    assert reaches_experiment_store(_reader_via_dict)


def _reader_via_unlisted_method(body):
    return REGISTRY.forward_signals(body["id"])                      # Registry.forward_signals(exp_id) reads an experiment's signals; load_model_bytes / leaderboard likewise


def test_pin_a_registry_method_outside_the_name_list_is_seen():
    assert reaches_experiment_store(_reader_via_unlisted_method)


class _Facade:
    """The handler is a method of an object that is NOT `self` of the handler: the scan follows calls only on the handler's own owner."""

    def __init__(self):
        self.ml = type("ML", (), {"registry": REGISTRY, "inspect": lambda s, i: REGISTRY.get_experiment(i)})()

    def handler(self, body):
        return self.ml.inspect(body["id"])                           # another object's method hides the registry call


def test_pin_a_reader_behind_another_objects_method_is_seen():
    assert reaches_experiment_store(_Facade().handler)
