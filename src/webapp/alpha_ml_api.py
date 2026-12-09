"""The Alpha Lab (section 13) and Machine Learning Lab (section 14) expansion endpoints, registered through one slot of ``api.py``.

``/api/alphaexp/*`` is :mod:`alpha_lab_api`, ``/api/mllab/*`` is :mod:`ml_lab_api`; both are built on :mod:`alpha_ml_common` (declarative strict request schemas, result blocks, jobs for slow requests).
"""

from __future__ import annotations

from .alpha_lab_api import alpha_routes


class AlphaMlApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml
        from ..mllab import gate as bench_gate

        bench_gate.configure(app.root)                                                               # where the benchmark-ladder record lives (the library choke point of the neural gate reads it)
        app.alpha_ml_registry_provider = (lambda: ml.registry) if ml is not None else None          # the platform's prospective ledger lives in the ML registry
        self.parts = [alpha_routes(app)]
        try:
            from .ml_lab_api import ml_routes

            self.parts.append(ml_routes(app))
        except ImportError:                                                                          # the ML part is added by the same slot once its module exists
            pass

    def get_routes(self) -> dict:
        out: dict = {}
        for p in self.parts:
            out.update(p.get_routes())
        return out

    def post_routes(self) -> dict:
        out: dict = {}
        for p in self.parts:
            out.update(p.post_routes())
        return out
