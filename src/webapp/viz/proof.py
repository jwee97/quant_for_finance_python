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


def _compare_semantics(spec: dict, sem, problems: list) -> int:
    """Layer 1b: the labels that tell a reader what the numbers mean (axis labels, units, scales, series origin and role, the kind of each band, annotation labels, statistic units, the echoed seed and parameters).
    A recomputation that states no semantics is a coverage gap and fails."""
    if not isinstance(sem, dict):
        problems.append("the recomputation states no semantics (axis units, uncertainty kinds, seed, parameters): the labels are unproven")
        return 0
    k = 0

    def check(what, got, want):
        nonlocal k
        k += 1
        if got != want:
            problems.append(f"{what}: payload {got!r} vs recomputed {want!r}")

    for ax in ("x", "y"):
        a = spec["axes"][ax]
        check(f"axes.{ax} (label, unit, scale)", (a["label"], a["unit"], a["scale"]), tuple(sem["axes"][ax]))
    check("series origin and role", {s["id"]: (s["origin"], s["role"]) for s in spec["series"]}, {i: tuple(v) for i, v in sem["series_origin_role"].items()})
    check("uncertainty types", {u["target"]: u["type"] for u in spec["uncertainty"]}, sem["uncertainty_type"])
    check("annotation labels", [a["label"] for a in spec["annotations"]], sem["annotation_labels"])
    check("statistic units", {s["key"]: s["unit"] for s in spec["statistics"]}, sem["statistic_units"])
    check("provenance seed", spec["provenance"]["seed"], sem["seed"])
    check("echoed parameters", spec["parameters"], sem["parameters"])
    t = sem.get("text")
    if not isinstance(t, dict):
        problems.append("the recomputation states no text semantics (title, legend names, labels, method, caveats): the free text is unproven")
        return k
    check("title and subtitle", (spec["title"], spec["subtitle"]), (t["title"], t["subtitle"]))
    check("method key", spec["provenance"]["method_key"], t["method_key"])
    check("origin class and data source", (spec["origin"]["class"], spec["origin"]["data_source"]), (t["origin_class"], t["data_source"]))
    check("series names (the legend text)", {s_["id"]: s_["name"] for s_ in spec["series"]}, t["series_names"])
    check("statistic labels", {s_["key"]: s_["label"] for s_ in spec["statistics"]}, t["statistic_labels"])
    check("annotation kinds", [a["kind"] for a in spec["annotations"]], t["annotation_kinds"])
    check("uncertainty method and note", {u["target"]: (u["method"], u.get("note")) for u in spec["uncertainty"]}, {k_: tuple(v) for k_, v in t["uncertainty_text"].items()})
    check("transforms (target, op, detail)", [(x["target"], x["op"], x["detail"]) for x in spec["transforms"]], [tuple(x) for x in t["transforms"]])
    check("assumptions", list(spec["assumptions"]), t["assumptions"])
    check("caveats", list(spec["caveats"]), t["caveats"])
    return k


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
    if set(payload) == set(rec) and list(payload) != list(rec):
        problems.append(f"the order of the series (legend order, colour by position) is {list(payload)!r}, the recomputation states {list(rec)!r}")
    stats = {s["key"]: s["value"] for s in spec["statistics"]}
    if set(stats) == set(recomputed["statistics"]) and list(stats) != list(recomputed["statistics"]):
        problems.append(f"the order of the statistics (table row order) is {list(stats)!r}, the recomputation states {list(recomputed['statistics'])!r}")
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
    n += _compare_semantics(spec, recomputed.get("semantics"), problems)
    return {"ok": not problems, "numbers_compared": n, "problems": problems}


def prove(key: str, params=None, spec: dict | None = None, rtol: float = RTOL, atol: float = ATOL) -> dict:
    norm = registry.normalise(key, params)
    spec = spec if spec is not None else registry.render(key, norm)
    return compare(spec, registry.REGISTRY[key]["recompute"](norm), rtol, atol)
