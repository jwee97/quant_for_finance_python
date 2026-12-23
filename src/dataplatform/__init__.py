"""Research data infrastructure (PHASE_II_MASTER_SPEC section 24), first wave: provider registry with licence records (P24.01.01-03), an append-only content-addressed raw store (P24.02.01) and a data-quality
framework that reports named dimensions (P24.06.01).

Layer 2 (data and contracts). It imports only ``utils`` and layer-2 packages (``data``, ``marketdata``, ``instruments``); the bridge to the research contracts lives in ``src/research/dataplatform_bridge.py``
(layer 6), because ``research`` is above this package (OD-24, option c). Nothing here makes a network request on import or on read; the optional live probe is ``scripts/probe_providers.py``.
"""
