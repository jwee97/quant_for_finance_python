"""Server-side exports of a viz spec (PHASE_II P31.1.04): CSV and JSON with the provenance header; the browser's SVG / PNG / CSV carry the same ``export_header`` lines.

CSV: leading comment lines ``# key: value`` (the export header), then one header row and one row per x value with FULL-precision numbers (``repr`` of the float), series columns ``<id>``, and ``<id>_lo`` /
``<id>_hi`` for a band. A reader that skips lines starting with ``#`` gets a plain parseable table whose numbers equal the figure's Table view to its display precision.
"""

from __future__ import annotations

import json

from .spec import canonical, digest, export_header, validate


def csv_columns(spec: dict) -> tuple[list[str], list[list[float]]]:
    s = validate(spec)
    xs = s["series"][0]["x"]
    names = [s["axes"]["x"]["label"]]
    cols = [xs]
    for e in s["series"]:
        names.append(e["id"]), cols.append(e["y"])
        if e["lo"] is not None:
            names += [e["id"] + "_lo", e["id"] + "_hi"]
            cols += [e["lo"], e["hi"]]
    return names, cols


def to_csv(spec: dict) -> str:
    s = validate(spec)
    names, cols = csv_columns(s)
    lines = [f"# {k}: {v}" for k, v in export_header(s)]
    lines.append(",".join('"' + n.replace('"', '""') + '"' for n in names))
    for i in range(len(cols[0])):
        lines.append(",".join(repr(float(c[i])) for c in cols))
    return "\n".join(lines) + "\n"


def to_json(spec: dict) -> str:
    s = validate(spec)
    return json.dumps({"export_header": export_header(s), "spec_hash": digest(s), "spec": json.loads(canonical(s))}, indent=1, sort_keys=True, allow_nan=False) + "\n"
