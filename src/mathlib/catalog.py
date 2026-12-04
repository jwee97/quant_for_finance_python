"""Imports every demonstration module so that the registry is complete, then re-exports it. The modules that exist are listed in ``DEMO_MODULES``; an area whose module is absent is simply not offered."""

from __future__ import annotations

import importlib

from . import registry
from .registry import AREAS, METHODS, ParamError, describe, run, validate  # noqa: F401

DEMO_MODULES = ("demo_infotheory", "demo_transport", "demo_signatures", "demo_dynamics", "demo_calculus", "demo_extras", "demo_bayes", "demo_optdiff", "demo_evtmv", "demo_forest", "demo_nsde")
for _name in DEMO_MODULES:
    try:
        importlib.import_module(f"{__package__}.{_name}")
    except ModuleNotFoundError as error:                       # a module that has not been written: its area is not offered (anything else is a real error and propagates)
        if error.name != f"{__package__}.{_name}":
            raise
