"""ONE definition of the benchmark / validation status ORDER and of the refusal / weakest-status rules every ML surface uses (S14.0.27 amended, A-001; owner readings of Dec 24-25).

Status order, strongest first (the rank is the ordering key of every ranking surface: ``Registry.leaderboard`` and ``ExperimentManager.leaderboard``):

    0  benchmark_passed, no_gated_model, not_applicable   a passed benchmark, or no neural architecture (the policy does not apply)
    1  benchmark_recorded                                  a ladder RECORD exists; the network was not shown to beat it
    2  unknown/legacy, benchmark_failed, benchmark_incomplete, benchmark_status_unrecorded
                                                           visibly labelled; never silently a peer of a recorded one
    3  unvalidated, anything unrecognised                  opted down without a ladder (fail closed for an unknown value)

A surface that produces FORMAL evidence or a SELECTION (champion/challenger comparison, combination with a best-member choice) refuses an ``unvalidated`` input unless the caller sets ``acknowledge_unvalidated``; the
output is then labelled exploratory with the WEAKEST status of its inputs.
"""
from __future__ import annotations

import threading

from typing import Iterable

UNVALIDATED = "unvalidated"
RANK = {"benchmark_passed": 0, "no_gated_model": 0, "not_applicable": 0, "benchmark_recorded": 1, "unknown/legacy": 2, "benchmark_failed": 2, "benchmark_incomplete": 2, "benchmark_status_unrecorded": 2, UNVALIDATED: 3}
UNKNOWN_RANK = 3


def rank(status) -> int:
    try:
        return RANK.get(status, UNKNOWN_RANK)
    except TypeError:                                                      # an unhashable (list / dict) status from a forged or corrupt record: unrecognised, ranks last
        return UNKNOWN_RANK


def weakest(statuses: Iterable) -> str:
    """The weakest (highest rank) status; ``not_applicable`` for none. Weakest-status inheritance for a combination of experiments."""
    ss = [s for s in statuses]
    return max(ss, key=rank) if ss else "not_applicable"


def inherit(own, parent_statuses: Iterable):
    """Weakest-status inheritance for a DERIVED experiment (re-backtest, meta-label, any child): the weaker of its own status and its parents'. A derivation can only weaken a status, never strengthen it."""
    w = weakest([own, *parent_statuses])
    return w if rank(w) < UNKNOWN_RANK or w == UNVALIDATED else UNVALIDATED          # an unrecognised (corrupt / forged) status reads as unvalidated, never as the junk string


def is_literal_true(flag) -> bool:
    """The acknowledge flags are the literal boolean True (a truthy string / 1 / list is not an acknowledgement)."""
    return flag is True


def order_sql(column: str) -> str:
    """A SQL ``CASE`` expression with the same ranks, for a column that is NULL for a legacy row (ExperimentManager's runs table)."""
    arms = " ".join(f"WHEN '{k}' THEN {v}" for k, v in RANK.items())
    return f"(CASE COALESCE({column}, 'unknown/legacy') {arms} ELSE {UNKNOWN_RANK} END)"


# ---- the runtime chokepoint: every status read (Registry.benchmark_status_of) leaves a trace here, so a route test can assert that a handler that read an experiment also CONSULTED its status
_TRACE_LOCK = threading.Lock()
_CONSULTED: set = set()
_LOCAL = threading.local()


def note_consulted(experiment_id: str) -> None:
    _LOCAL.consulted = True                                                                 # thread-local flag: this thread consulted a status
    with _TRACE_LOCK:
        _CONSULTED.add(experiment_id)


def consulted_ids() -> set:
    with _TRACE_LOCK:
        return set(_CONSULTED)


def consulted_in_this_thread() -> bool:
    return bool(getattr(_LOCAL, "consulted", False))


def reset_trace() -> None:
    _LOCAL.consulted = False
    with _TRACE_LOCK:
        _CONSULTED.clear()


def status_of_id(registry, experiment_id: str) -> str:
    """The status of ONE experiment id, never raising: a stored experiment reads its sealed record; a DELETED one reads the status kept (sealed) in its tombstone (``unvalidated`` when the tombstone has none or the seal fails); an id the registry
    never knew is ``unknown/legacy``; any other failure reads ``unvalidated`` (fail closed)."""
    try:
        row = registry.get_experiment(i := experiment_id)
    except Exception as exc:                                                                # noqa: BLE001
        if type(exc).__name__ == "RegistryError" or "unknown experiment" in str(exc):
            tomb = getattr(registry, "tombstone_status", None)
            if tomb is not None:
                try:
                    t = tomb(i)
                except Exception:                                                           # noqa: BLE001
                    return UNVALIDATED
                if t is not None:
                    return t
            return "unknown/legacy"
        return UNVALIDATED
    try:
        return registry.benchmark_status_of(row)
    except Exception:                                                                       # noqa: BLE001
        return UNVALIDATED


def statuses_of(registry, ids: Iterable[str]) -> dict:
    """``{experiment id: status}`` of saved experiments (an id never known to the registry is ``unknown/legacy``; a deleted one reads its tombstone's sealed status; any failure reads ``unvalidated``)."""
    return {i: status_of_id(registry, i) for i in ids}


def refuse_unvalidated(statuses: dict, *, acknowledged: bool, what: str) -> dict:
    """Raise ``ValueError`` when any input is ``unvalidated`` and the caller did not acknowledge exploratory use; otherwise return the label to attach to the output."""
    acknowledged = acknowledged is True
    bad = sorted(k for k, v in statuses.items() if rank(v) == UNKNOWN_RANK)
    if bad and not acknowledged:
        raise ValueError(f"{what} refused: {', '.join(bad)} {'is' if len(bad) == 1 else 'are'} UNVALIDATED (a neural network trained opted down, without a benchmark ladder), and a formal comparison or selection cannot be built on it. "
                         "Repeat the run under the default enforce gate, or pass acknowledge_unvalidated: true to run it as an EXPLORATORY analysis whose output is labelled unvalidated")
    w = weakest(statuses.values())
    return {"member_status": dict(statuses), "validation_status": w, "exploratory": bool(bad), "formal_evidence": not bad and rank(w) == 0,
            "label": ("EXPLORATORY: contains an unvalidated member (acknowledged): not formal evidence, not promotion eligible" if bad else f"weakest member status: {w}")}


def gate(registry, ids: Iterable[str], acknowledged, what: str) -> dict:
    """THE one entry point for a route or library function that turns a saved experiment into evidence, a selection or a promotion step: the statuses of ``ids`` read from the registry (inherited statuses
    included), refused when any is unvalidated unless ``acknowledged is True``; returns the label to attach to the output. Raises ``ValueError``."""
    ids = list(dict.fromkeys(str(i) for i in ids))
    return refuse_unvalidated(statuses_of(registry, ids), acknowledged=acknowledged is True, what=what)
