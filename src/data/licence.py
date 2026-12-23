"""The licence block of a provenance manifest (PHASE_II P24.01.02, OD-09: unknown is denied).

Every downloader that writes ``data/metadata/*_manifest.json`` adds ``licence_block(path, dataset_ids)`` to the manifest. The block asserts NO terms: status ``UNKNOWN``, effect ``denied``, and the registry rows
(:mod:`src.dataplatform.registry`) whose record is the authority. A block that is already in the file being replaced (for example one an owner edited after a licence review) is kept as it is: a forced
re-download never silently drops or downgrades a licence record. Standalone on purpose (no imports from the other data modules)."""

from __future__ import annotations

import json
from pathlib import Path

UNKNOWN_NOTE = "No licence terms are asserted here. Source, retrieval time and hashes above are provenance, not rights. See src/dataplatform/registry.py for the per-dataset record."


def unknown_block(dataset_ids) -> dict:
    return {"status": "UNKNOWN", "effect": "denied (OD-09: unknown = denied)", "dataset_registry_ids": list(dataset_ids), "note": UNKNOWN_NOTE}


def licence_block(manifest_path, dataset_ids) -> dict:
    """The licence entry for the manifest about to be written at ``manifest_path``: the one already there when it has one, otherwise the UNKNOWN block naming ``dataset_ids``."""
    try:
        old = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    if isinstance(old, dict) and isinstance(old.get("licence"), dict) and old["licence"].get("status"):
        return old["licence"]
    return unknown_block(dataset_ids)
