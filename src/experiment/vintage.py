"""Data vintage labels (P24.08.01). Whether the data a run used was KNOWN at decision time is a property of the DATA and is tracked apart from the tier (``inheritance.Label.data_flags``).

``point_in_time``: every value is the one known at its decision time (a bitemporal ``as_of`` query). ``first_release``: the first published value of each observation (also decision-time knowable, but
not later corrections). ``as_of``: the vintage known at one stated date. ``latest_vintage``: the CURRENT values of a series that can be restated, read with hindsight: a model trained on it is labelled
``revised-data`` in its manifest and cannot make a formal point-in-time claim. ``unspecified``: the vintage was not stated (never assumed point-in-time).
"""

from __future__ import annotations

VINTAGES = ("point_in_time", "first_release", "as_of", "latest_vintage", "unspecified")
HINDSIGHT = ("latest_vintage",)
LABEL = "revised" + "-data"
UNSPECIFIED_LABEL = "vintage-unspecified"


class VintageError(ValueError):
    """An unknown vintage name."""


def label_for(vintage: str) -> str | None:
    """The manifest label a vintage carries: ``revised-data`` for latest-vintage data, ``vintage-unspecified`` when unstated, else ``None``."""
    if vintage not in VINTAGES:
        raise VintageError(f"vintage must be one of {VINTAGES}, got {vintage!r}")
    if vintage in HINDSIGHT:
        return LABEL
    return UNSPECIFIED_LABEL if vintage == "unspecified" else None


def labels(by_input) -> list:
    """Sorted distinct labels of a mapping ``input role -> vintage``."""
    return sorted({lab for v in dict(by_input).values() if (lab := label_for(v)) is not None})


def data_flags(by_input) -> tuple:
    """The ``data_flags`` to pass to ``verdict.judge`` / ``inheritance.derive_output`` (underscore form of the labels)."""
    return tuple(x.replace("-", "_") for x in labels(by_input))


def from_receipts(receipts) -> dict:
    """``{input role: vintage}`` from the receipts :func:`src.research.temporal_bridge.read_revisions` returned (the vintage is what the READ was, not what the caller says). A receipt that is not one is refused."""
    from ..research.temporal_bridge import READ_MODES, VintageReceipt

    out = {}
    for k, r in dict(receipts).items():
        if type(r) is not VintageReceipt or r.get("vintage") not in READ_MODES:
            raise VintageError(f"the receipt of input {k!r} is not a store-read VintageReceipt")
        out[k] = r["vintage"]
    return out
