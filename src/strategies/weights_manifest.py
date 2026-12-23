"""Weights manifest for pre-trained foundation models (owner directive: NO model-hub download before the weight identity, checksum, training-data cutoff and contamination note are recorded).

:func:`require_weight_download` is the one gate in front of every ``from_pretrained`` call of a real model class (Chronos-Bolt, TimesFM): it refuses unless the caller passed ``allow_weight_download=True`` AND a manifest that
:func:`validate_manifest` accepts and that names the model being loaded. Nothing here touches the network; a manifest records what was decided BEFORE a download, it does not prove the download matched (the checksum is for
the owner or a later step to verify against the downloaded files)."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

REQUIRED_FIELDS = ("model_id", "revision", "checksum_sha256", "training_data_cutoff", "contamination_note", "storage_size_bytes")
MIN_NOTE_CHARS = 20
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{7,64}\Z")                      # a commit hash: a branch or tag name ('main') is not an identity


class WeightsManifestError(ValueError):
    """The weights manifest is missing or invalid, or the download was not explicitly allowed: the model hub is not contacted."""


def _required_text() -> str:
    return ("record, BEFORE any download, a weights manifest with: model_id (the hub id being loaded), revision (a commit hash, not a branch), checksum_sha256 (64 hex), training_data_cutoff (ISO date), "
            "contamination_note (what is known about overlap of the pre-training corpus with the evaluation prices, at least %d characters) and storage_size_bytes (a positive integer); then pass "
            "allow_weight_download=True and weights_manifest=<path or dict>" % MIN_NOTE_CHARS)


def load_manifest(source) -> dict:
    """A manifest from a dict or from a JSON file path."""
    if isinstance(source, dict):
        return dict(source)
    try:
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as error:
        raise WeightsManifestError(f"the weights manifest could not be read ({type(error).__name__}); {_required_text()}") from None
    if not isinstance(data, dict):
        raise WeightsManifestError("the weights manifest must be a JSON object")
    return data


def validate_manifest(manifest: dict, model_id: str | None = None) -> dict:
    """The manifest when valid, else :class:`WeightsManifestError` naming every problem. ``model_id`` (when given) must equal the manifest's."""
    if not isinstance(manifest, dict):
        raise WeightsManifestError("the weights manifest must be an object")
    problems = [f"missing or empty: {f}" for f in REQUIRED_FIELDS if manifest.get(f) in (None, "", [])]
    if not problems:
        if not isinstance(manifest["model_id"], str) or (model_id is not None and manifest["model_id"] != model_id):
            problems.append(f"model_id must be the model being loaded ({model_id!r})")
        if not isinstance(manifest["revision"], str) or not _REVISION.match(manifest["revision"]):
            problems.append("revision must be a commit hash (7-64 lowercase hex characters), not a branch or tag name")
        if not isinstance(manifest["checksum_sha256"], str) or not _SHA256.match(manifest["checksum_sha256"]):
            problems.append("checksum_sha256 must be 64 lowercase hex characters")
        try:
            date.fromisoformat(str(manifest["training_data_cutoff"]))
        except ValueError:
            problems.append("training_data_cutoff must be an ISO date (YYYY-MM-DD)")
        if not isinstance(manifest["contamination_note"], str) or len(manifest["contamination_note"].strip()) < MIN_NOTE_CHARS:
            problems.append(f"contamination_note must say what is known about corpus overlap (at least {MIN_NOTE_CHARS} characters)")
        size = manifest["storage_size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            problems.append("storage_size_bytes must be a positive integer")
    if problems:
        raise WeightsManifestError("invalid weights manifest: " + "; ".join(problems))
    return manifest


def require_weight_download(model_id: str, allow_weight_download: bool = False, weights_manifest=None) -> dict:
    """The manifest to load ``model_id`` under, or a refusal. Called before every ``from_pretrained`` of a real model class; the default (no opt-in, no manifest) never reaches the hub."""
    if allow_weight_download is not True:
        raise WeightsManifestError(f"refusing to download weights for {model_id!r}: pass allow_weight_download=True; the owner directive forbids a model-hub download until the weights are recorded. To proceed, {_required_text()}")
    if weights_manifest is None:
        raise WeightsManifestError(f"refusing to download weights for {model_id!r}: no weights manifest was supplied. To proceed, {_required_text()}")
    return validate_manifest(load_manifest(weights_manifest), model_id)
