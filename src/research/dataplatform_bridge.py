"""Bridge from the raw store (``src/dataplatform``, layer 2) to the research contracts and the asset provenance schema (OD-24: the layer-2 package defines the record, this layer-6 module adapts it).

It builds, from a raw fetch record, the objects the platform already has (:class:`src.research.contracts.Provenance` and :class:`src.assets.provenance.Provenance`) and does not define a third provenance type.
The time fields stay SEPARATE (OD-01): ``retrieved_at`` (receipt) becomes ``available_through`` of the contract (the platform could not have known the data before it received it, whatever the source's own
publication time was), the optional ``valid_time`` / ``event_time`` become ``observed_through``; publication, known, revision and ingestion times are carried in the label, not merged into either.
"""

from __future__ import annotations

from ..assets import provenance as ap
from ..dataplatform.rawstore import FetchRecord
from . import contracts as C

SOURCE_OF_ORIGIN = {"historical": "downloaded", "live_observation": "downloaded", "user_provided": "user_file", "synthetic": "simulated"}
KIND_OF_ORIGIN = {"historical": "historical_observed", "live_observation": "observed_live", "user_provided": "historical_observed", "synthetic": "synthetic"}


def receipt_time(rec: FetchRecord):
    """The receipt time of a stored response, or ``None`` when it was NOT RECORDED (``params['receipt_recorded'] is False``: ``retrieved_at`` then holds a placeholder, which is never a time)."""
    return None if (rec.params or {}).get("receipt_recorded") is False else rec.retrieved_at


def research_provenance(rec: FetchRecord) -> C.Provenance:
    """The research-contract provenance of one stored response: source class from the origin class, ``content_hash`` = the body's SHA-256, ``available_through`` = the receipt time, ``lineage`` = the fetch id."""
    t = rec.temporal or {}
    observed = t.get("valid_time") or t.get("event_time")
    avail = receipt_time(rec)
    if observed is not None and avail is not None and str(observed) > str(avail):
        observed = None                                   # a period labelled after receipt cannot be 'observed through' at receipt: the label says so, the contract is not made inconsistent
    label = f"{rec.provider}/{rec.dataset} origin={rec.origin}; quarantined={rec.licence_ref.get('quarantined')}" + ("; receipt time not recorded" if avail is None else "")
    for k in ("publication_time", "known_time", "available_at", "revision", "ingestion_time"):
        if k in t:
            label += f"; {k}={t[k]}"
    return C.Provenance(source=SOURCE_OF_ORIGIN[rec.origin], dataset_key=f"{rec.provider}/{rec.dataset}", content_hash=rec.sha256, observed_through=observed, available_through=avail, lineage=(rec.fetch_id,), label=label)


def asset_provenance(rec: FetchRecord) -> dict:
    """The asset-provenance block (``src.assets.provenance.Provenance``) of one stored response; a synthetic response is labelled synthetic, never historical."""
    p = ap.Provenance(kind=KIND_OF_ORIGIN[rec.origin], source=SOURCE_OF_ORIGIN[rec.origin], observed_at=receipt_time(rec), provider=rec.provider, instrument=rec.dataset, help=ap.HELP[KIND_OF_ORIGIN[rec.origin]],
                      warnings=(["Quarantined: redistribution is not confirmed; do not publish or export."] if rec.licence_ref.get("quarantined") else []))
    d = p.to_dict()
    if receipt_time(rec) is None:
        d["observed_at"] = "not_recorded"                  # the receipt time is missing, stated as such (never a time, never the placeholder)
        d["warnings"] = [*d["warnings"], "Receipt time not recorded for this response."]
    return d
