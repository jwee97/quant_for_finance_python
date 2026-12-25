"""TEST-ONLY helper: point the licence gate at a scratch tree so that a synthetic activation record can be exercised. Nothing in ``src`` imports this module; the production gate never accepts a root from a caller
(V5-W1/W5). Using it outside a test is a mistake: it changes which repository's ``config/gate_activation.json`` the gate reads."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from . import gate


@contextmanager
def use_root(path):
    previous = gate._SCRATCH_TREE
    gate._SCRATCH_TREE = Path(path)
    gate._ACTIVATION_CACHE.clear()
    gate._LAST_GOOD.clear()
    try:
        yield
    finally:
        gate._SCRATCH_TREE = previous
        gate._ACTIVATION_CACHE.clear()
        gate._LAST_GOOD.clear()
