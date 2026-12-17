"""Compatibility alias: the machine-resource helpers (CPU and memory limits, thread limits, the memory watchdog) live in :mod:`src.utils.resources`.

They are stdlib-only and are needed by the package's ``__init__`` (before numpy and torch are imported), so they belong to the foundation layer: ``src/__init__.py`` used to import this module from the research
layer, which made importing ANY module (even ``src.utils``) load ``src.ml`` (a violation found by the independent verification of the architecture checker). ``src.ml.resources`` is the same module object as
``src.utils.resources`` (not a copy), so ``from src.ml import resources`` and a test's ``monkeypatch.setattr(resources, ...)`` keep working.
"""

import sys

from ..utils import resources as _resources

sys.modules[__name__] = _resources
