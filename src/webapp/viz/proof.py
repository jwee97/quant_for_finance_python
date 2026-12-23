"""Layer 1 of the genuine-calculation proof (PHASE_II P31.1.03): compare a payload with an independent recomputation, number by number.

``compare(spec, recomputed, rtol, atol)`` returns a report. It FAILS (``ok`` False) when any number differs beyond tolerance, when the payload holds a number the recomputation does not cover
(a coverage gap is a failure, so an unproven number cannot hide), when a series is missing on either side, or when a length differs. ``prove(key, params)`` builds through the registry and
recomputes from the normalised parameters. The mutation controls in the tests perturb one number of the payload (or of the builder) and require ``ok`` to turn False.

What this proves: the numbers in the payload equal what the stated formulas give at the stated parameters. It does not prove the model is a good description of anything.
"""

from __future__ import annotations

import math

from . import registry

RTOL, ATOL = 1e-9, 1e-12


def _close(a, b, rtol: float, atol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)


def compare(spec: dict, recomputed: dict, rtol: float = RTOL, atol: float = ATOL) -> dict:
    problems, n = [], 0
    payload = {s["id"]: s for s in spec["series"]}
    rec = recomputed["series"]
    for sid in sorted(set(payload) | set(rec)):
        if sid not in payload or sid not in rec:
            problems.append(f"series {sid!r} is missing from the {'recomputation' if sid in payload else 'payload'}")
            continue
        for field in ("x", "y", "lo", "hi"):
            a, b = payload[sid].get(field), rec[sid].get(field)
            if (a is None) != (b is None):
                problems.append(f"series {sid!r}.{field} is present on one side only")
            elif a is not None:
                if len(a) != len(b):
                    problems.append(f"series {sid!r}.{field} has {len(a)} values, the recomputation {len(b)}")
                    continue
                for i, (u, v) in enumerate(zip(a, b)):
                    n += 1
                    if not _close(u, v, rtol, atol):
                        problems.append(f"series {sid!r}.{field}[{i}]: payload {u!r} vs recomputed {v!r}")
    stats = {s["key"]: s["value"] for s in spec["statistics"]}
    for k in sorted(set(stats) | set(recomputed["statistics"])):
        if k not in stats or k not in recomputed["statistics"]:
            problems.append(f"statistic {k!r} is missing from the {'recomputation' if k in stats else 'payload'}")
            continue
        n += 1
        if not _close(stats[k], recomputed["statistics"][k], rtol, atol):
            problems.append(f"statistic {k!r}: payload {stats[k]!r} vs recomputed {recomputed['statistics'][k]!r}")
    ann = [a["value"] for a in spec["annotations"]]
    if len(ann) != len(recomputed["annotations"]):
        problems.append("the number of annotations differs")
    else:
        for i, (u, v) in enumerate(zip(ann, recomputed["annotations"])):
            n += 1
            if not _close(u, v, rtol, atol):
                problems.append(f"annotation[{i}]: payload {u!r} vs recomputed {v!r}")
    levels = {u["target"]: u["level"] for u in spec["uncertainty"]}
    want = recomputed.get("levels", {})
    if set(levels) != set(want):
        problems.append("the declared uncertainty levels are not all recomputed")
    for k in sorted(set(levels) & set(want)):
        n += 1
        if not _close(levels[k], want[k], rtol, atol):
            problems.append(f"uncertainty level of {k!r}: payload {levels[k]!r} vs recomputed {want[k]!r}")
    return {"ok": not problems, "numbers_compared": n, "problems": problems}


def prove(key: str, params=None, spec: dict | None = None, rtol: float = RTOL, atol: float = ATOL) -> dict:
    norm = registry.normalise(key, params)
    spec = spec if spec is not None else registry.render(key, norm)
    return compare(spec, registry.REGISTRY[key]["recompute"](norm), rtol, atol)
