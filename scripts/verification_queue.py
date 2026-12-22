"""Dependency-aware verification queue for MASTER_SPEC sections 6-23 (``python scripts/verification_queue.py``).

Reads ONLY repository files (nothing is imported from ``src`` except the AST import-graph builder in ``scripts/check_architecture.py``; no test is run, no date is parsed):
``tracking/requirements.csv``, ``tracking/updates/*.json``, the file names under ``tests/``, and the ``src`` import graph. Writes ``docs/verification_queue.md`` and
``reports/verification_queue.json``.  ``--check`` recomputes the queue and compares it with the committed JSON (see :func:`check`).

What the six states mean here (a flag is True only on the stated evidence; absence of a flag is NOT a finding of a defect, it is absence of independent evidence):

  implementation   backend layer ``yes`` and api/ui each ``yes`` or ``n/a`` in the tracker ("full"), or backend ``yes`` with api or ui ``no`` ("partial"), else "none".  Tracker layers are
                   author claims; this script does not execute anything.
  math             status Verified / Existing - verified AND a named independent-verification artefact: a ``tests/test_verify_*`` file in the row's ``tests`` column that exists on disk, or a
                   ``tracking/updates/verify_*.json`` entry for the row whose status is Verified.  A unit test written by the implementer never sets it.
  numerical        math AND numerical layer ``yes``.
  integration      math AND integration layer ``yes`` AND a ``tests/test_verify_*`` file whose name contains api, browser, integration or round-N-api/browser (an independent integration artefact).
  empirical        empirical layer ``yes`` (``n/a`` = no real historical data on the platform, reported separately as "n/a (no real data)"; ``no`` = open).
  external_data    status Blocked, or the limitations text matches one of the unavailability patterns in :data:`DATA_UNAVAILABLE`; ``data_needed`` names the data from :data:`DATA_NEEDED` rules.

A row demoted from Verified by ``tracking/updates/fix_section5f.json`` (the repo-wide time-parse rewrite) and still unverified is flagged ``rv`` (covered by the running re-verification):
the queue lists it but does not plan new work for it.

Priority classes (highest first) and the tagging rules are in :data:`CLASSES`: a row is tagged with every class whose keyword regex matches its requirement text or file paths, or whose module
list contains one of its ``src`` packages; ``primary`` is the highest-priority tag (a row with no tag is ``unclassified``, ordered last).  Dependency depth (interface packages webapp/cli ignored) is the longest module-level import path
from the row's ``src`` packages down to a leaf package in the CONDENSED package graph (``scripts/check_architecture.py``; cycles are collapsed), so foundations get low depth.  The queue order is
(primary class, depth, section, id).  Risk score (:func:`risk`) is a documented heuristic, not a measurement.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import check_architecture as ca  # noqa: E402

TRACKER = ROOT / "tracking" / "requirements.csv"
UPDATES = ROOT / "tracking" / "updates"
DOC = ROOT / "docs" / "verification_queue.md"
OUT = ROOT / "reports" / "verification_queue.json"
DEMOTION = UPDATES / "fix_section5f.json"
RULES_VERSION = 1
SECTIONS = list(range(6, 24))
VERIFIED = {"Verified", "Existing — verified"}
WAVE_MIN, WAVE_TARGET, WAVE_MAX = 15, 30, 40
DRIFT_TOLERANCE = 0.10          # --check: share of rows whose flags may differ from the committed JSON before the doc is "stale"

# (name, keyword regex over requirement text + file paths, src packages implying the class)
CLASSES: list[tuple[str, str, tuple[str, ...]]] = [
    ("data_leakage", r"point[- ]in[- ]time|\bPIT\b|leak|embargo|purg|look[- ]?ahead|bitemporal|as[- ]of|timestamp|holdout|walk[- ]forward|survivorship|availability|lineage|provenance|time[- ]?parse|data[- ]?layer|pitstore",
     ("research_db", "marketdata", "data", "universelab", "fundamentals")),
    ("statistical_inference", r"e-?value|e-?process|confidence|hypothesis|p-?value|multiple[- ]testing|\bFDR\b|bootstrap|deflated|sequential|conformal|significance|inference|reality check|posterior|bayes|changepoint|permutation|power analysis",
     ("validation", "stats")),
    ("model_selection", r"model selection|hyper-?parameter|benchmark|ensemble|cross[- ]valid|tuning|ablation|\bgate\b|information criterion|\bBIC\b|\bAIC\b|feature selection|model comparison|stacking",
     ("mllab",)),
    ("forecast_evaluation", r"forecast|scoring rule|\bCRPS\b|calibrat|log[- ]score|diebold|predictive|out[- ]of[- ]sample|coverage|evaluation|distributional",
     ("forecast", "distributional", "alphalab", "signals", "signalbook", "network", "models")),
    ("portfolio_construction", r"portfolio|allocation|optimi[sz]|covariance|weights|risk parity|black[- ]litterman|constraint|rebalanc|shrinkage|kelly|mean[- ]variance",
     ("portfolio",)),
    ("transaction_costs", r"transaction cost|slippage|market impact|turnover|bid[- ]ask|spread|\bfees?\b|cost model|commission|borrow",
     ()),
    ("execution_simulation", r"execution|\border\b|\bfills?\b|limit order|queue|\bTWAP\b|\bVWAP\b|latency|backtest|matching engine|hawkes|microstructure",
     ("execution_sim", "backtest", "microstructure")),
    ("risk_measurement", r"\brisk\b|\bVaR\b|\bCVaR\b|expected shortfall|drawdown|stress|systemic|contagion|\btail\b|\bEVT\b|extreme value|exposure|greeks?",
     ("risk", "riskengine", "systemic", "derivatives")),
    ("reproducibility", r"reproduc|\bseed|determinis|manifest|\bhash|fingerprint|registry|version|observatory|architecture|dependency|import|typing|schema|logging|config",
     ("ops", "research")),
]
CLASS_NAMES = [c[0] for c in CLASSES]

# What a verifier should try, per class (adversarial checks proposed by this plan; none has been run by this script).
ADVERSARIAL = {
    "data_leakage": "mutate future observations and require unchanged outputs at earlier decision times; shuffle availability timestamps; tz-aware / DST / numeric-epoch / NaT / bool inputs must raise; as-of at publication boundary (t-1ns, t, t+1ns)",
    "statistical_inference": "reproduce the reference statistic by an independent literal implementation; simulate the null for size/FDR control; dependence (ARCH, serial correlation) stress; optional-stopping and peeking checks; degenerate and constant inputs",
    "model_selection": "selection-on-test leakage probe (permute test labels, selected score must collapse); search-count honesty (pooled/adjusted p counts all tried variants); gate cannot be bypassed by a default path",
    "forecast_evaluation": "proper-scoring identity checks on closed forms; calibration under a known miscalibrated forecaster; evaluation windows strictly after training windows; coverage under distribution shift",
    "portfolio_construction": "constraint feasibility and KKT residual on random problems; invariance to asset order and scale; degenerate covariance (singular, 1 asset); turnover/cost netting agree with the cost model",
    "transaction_costs": "closed-form cost reproduction on one trade; zero-cost limit equals the frictionless result; costs monotone in size; sign and unit conventions (bps vs fraction)",
    "execution_simulation": "no fill at prices not yet observable; partial fill and queue accounting conserve quantity and cash; seed-for-seed determinism; replay equals live path for the same events",
    "risk_measurement": "VaR/ES against closed form for Gaussian and Student-t; coherence and monotonicity properties; backtest of exceedances (Kupiec/Christoffersen) on simulated data; tail-index estimator bias at small n",
    "reproducibility": "same seed => byte-identical artefact; manifest/hash changes when any input changes; run twice in different process order; no wall-clock or hash-order dependence",
    "unclassified": "general: invalid-input rejection, determinism, API schema (extra fields, wrong types), UI loading-state race",
}

DATA_UNAVAILABLE = re.compile(
    r"no real[^.;]{0,60}data|not available|unavailable|no (?:event-level|supply-chain|analyst|option[- ]chain|filing|institution)|requires? (?:genuine|real)|without (?:real|genuine)|blocked (?:pending|on|by)|no [^.;]{0,40}data on the platform|"
    r"mechanism-only|no historical", re.I)
DATA_NEEDED: list[tuple[str, str]] = [
    (r"option[- ]chain|implied vol|quotes|strike", "historical option chains (bid/ask, open interest by strike and expiry, point-in-time)"),
    (r"event[- ]level|\btick\b|trade[- ]level|order[- ]book|hawkes", "event-level trades/quotes with exchange timestamps"),
    (r"supply[- ]chain|customer|supplier", "supplier/customer link data (point-in-time)"),
    (r"analyst|estimate|consensus|revision", "point-in-time analyst estimates and revisions"),
    (r"institution|13F|holdings", "institutional holdings filings (with filing dates)"),
    (r"filing|XBRL|10-K|10-Q|fundamental", "point-in-time filings with acceptance timestamps"),
    (r"constituent|membership|delist|universe", "historical index membership and delisting records"),
]
# Interface/entry-point packages sit on top of everything (a row touching the web layer would otherwise get the maximum depth and the depth ordering would carry no information).
INTERFACE_PACKAGES = {"webapp", "cli", "__init__", "__main__"}
STATUS_WEIGHT = {"Failed verification": 5, "In progress": 3, "Not started": 3, "Existing — unverified": 3, "Implemented — unverified": 2, "Blocked": 1, "Verified": 0, "Existing — verified": 0}


# ------------------------------------------------------------------ loading
def load_rows() -> list[dict]:
    with TRACKER.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if int(r["id"][1:3]) in SECTIONS]


def _split(cell: str) -> list[str]:
    return [x.strip() for x in cell.split(",") if x.strip()]


def verifier_artefacts() -> dict[str, dict]:
    """row id -> {'verified_in': [verify_*.json files whose entry for the row has status Verified], 'touched_in': [every verify_*.json that has an entry]}."""
    out: dict[str, dict] = defaultdict(lambda: {"verified_in": [], "touched_in": []})
    for p in sorted(UPDATES.glob("verify_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for e in data if isinstance(data, list) else []:
            rid = e.get("section")
            if not isinstance(rid, str):
                continue
            out[rid]["touched_in"].append(p.name)
            if e.get("status") in VERIFIED:
                out[rid]["verified_in"].append(p.name)
    return out


def demoted_rows() -> set[str]:
    if not DEMOTION.exists():
        return set()
    data = json.loads(DEMOTION.read_text(encoding="utf-8"))
    return {e["section"] for e in data if e.get("status") == "Implemented — unverified"}


# ------------------------------------------------------------------ dependency depth
def package_depths() -> dict[str, int]:
    """Longest module-level import path from a package down to a leaf, on the cycle-condensed package graph."""
    g = ca.package_graph(ca.build_edges(), include_deferred=False)
    comps = ca.strongly_connected(g)
    comp_of: dict[str, int] = {}
    for i, c in enumerate(comps):
        for p in c:
            comp_of[p] = i
    nodes = set(g) | {d for v in g.values() for d in v}
    for p in nodes:
        comp_of.setdefault(p, 10_000 + len(comp_of))
    cg: dict[int, set[int]] = defaultdict(set)
    for a, ds in g.items():
        for d in ds:
            if comp_of[a] != comp_of[d]:
                cg[comp_of[a]].add(comp_of[d])
    memo: dict[int, int] = {}

    def depth(c: int) -> int:
        if c not in memo:
            memo[c] = 0           # DAG after condensation; placeholder guards re-entry
            memo[c] = 1 + max((depth(d) for d in cg.get(c, ())), default=-1)
        return memo[c]

    return {p: depth(comp_of[p]) for p in nodes}


def src_packages(files: list[str]) -> list[str]:
    pk = set()
    for f in files:
        m = re.match(r"src/([A-Za-z0-9_]+)(?:/|\.py$)", f)
        if m:
            pk.add(m.group(1))
    return sorted(pk)


# ------------------------------------------------------------------ per-row analysis
def classify(text: str, files: list[str], pkgs: list[str]) -> list[str]:
    hay = text + " " + " ".join(files)
    tags = []
    for name, rx, modules in CLASSES:
        if re.search(rx, hay, re.I) or any(p in modules for p in pkgs):
            tags.append(name)
    return tags


def data_needed(row: dict) -> list[str]:
    hay = row["text"] + " " + row["limitations"]
    return [what for rx, what in DATA_NEEDED if re.search(rx, hay, re.I)] or ["real historical data (not specified by the tracker)"]


def risk(status: str, primary: str, nclasses: int, empirical: str) -> int:
    """Heuristic (not a measurement): (9 - class index) * status weight + 2 per extra class + 2 if the empirical layer is open ('no')."""
    idx = CLASS_NAMES.index(primary) if primary in CLASS_NAMES else len(CLASS_NAMES)
    return (9 - min(idx, 9)) * STATUS_WEIGHT.get(status, 2) + 2 * max(nclasses - 1, 0) + (2 if empirical == "no" else 0)


def analyse_row(r: dict, art: dict, demoted: set[str], depths: dict[str, int]) -> dict:
    files, tests = _split(r["files"]), _split(r["tests"])
    pkgs = src_packages(files)
    verify_tests = [t for t in tests if Path(t).name.startswith("test_verify_") and (ROOT / t).exists()]
    a = art.get(r["id"], {"verified_in": [], "touched_in": []})
    verified = r["status"] in VERIFIED
    artefact = bool(verify_tests) or bool(a["verified_in"])
    api = r["api"] in ("yes", "n/a") and r["ui"] in ("yes", "n/a")
    impl = "full" if r["backend"] == "yes" and api else ("partial" if r["backend"] == "yes" else "none")
    math = verified and artefact
    integ_names = [t for t in verify_tests if re.search(r"api|browser|integration", Path(t).name)]
    lim = r["limitations"]
    m = DATA_UNAVAILABLE.search(lim)
    ext = r["status"] == "Blocked" or bool(m)
    tags = classify(r["text"], files, pkgs)
    primary = tags[0] if tags else "unclassified"
    depth = max((depths.get(p, 0) for p in pkgs if p not in INTERFACE_PACKAGES), default=0)
    return {
        "id": r["id"], "section": int(r["id"][1:3]), "text": r["text"], "status": r["status"], "implementation": impl,
        "math": math, "numerical": math and r["numerical"] == "yes", "integration": math and r["integration_test"] == "yes" and bool(integ_names),
        "empirical": {"yes": "established", "n/a": "n/a (no real data)", "no": "open"}.get(r["empirical"], r["empirical"]),
        "external_data": ext, "data_needed": data_needed(r) if ext else [],
        "external_data_evidence": ("status Blocked" if r["status"] == "Blocked" else lim[max(0, m.start() - 60): m.end() + 80].replace("\n", " ")) if ext else "",
        "layers": {k: r[k] for k in ("backend", "api", "ui", "unit_test", "integration_test", "numerical", "empirical", "docs")},
        "classes": tags, "primary": primary, "depth": depth, "packages": pkgs,
        "verifier_tests": verify_tests, "prior_verified_in": a["verified_in"], "verifier_updates": a["touched_in"],
        "rv": r["id"] in demoted and r["status"] not in VERIFIED, "tests": tests,
        "risk": risk(r["status"], primary, len(tags), r["empirical"]),
    }


# ------------------------------------------------------------------ waves
def order_key(x: dict) -> tuple:
    return (CLASS_NAMES.index(x["primary"]) if x["primary"] in CLASS_NAMES else len(CLASS_NAMES), x["depth"], x["section"], x["id"])


def make_waves(rows: list[dict]) -> list[dict]:
    queue = sorted((x for x in rows if x["status"] not in VERIFIED and not (x["status"] == "Blocked")), key=order_key)
    waves: list[list[dict]] = [[]]
    for x in queue:
        cur = waves[-1]
        boundary = bool(cur) and cur[-1]["primary"] != x["primary"] and len(cur) >= WAVE_MIN
        if cur and (len(cur) >= WAVE_MAX or boundary or (len(cur) >= WAVE_TARGET and cur[-1]["depth"] != x["depth"])):
            waves.append([])
        waves[-1].append(x)
    # merge an undersized wave into its predecessor when the result still fits, else into its successor
    i = 0
    while i < len(waves):
        if len(waves[i]) < WAVE_MIN and len(waves) > 1:
            j = i - 1 if i > 0 and len(waves[i - 1]) + len(waves[i]) <= WAVE_MAX else (i + 1 if i + 1 < len(waves) and len(waves[i + 1]) + len(waves[i]) <= WAVE_MAX else None)
            if j is not None:
                waves[j] = sorted(waves[j] + waves[i], key=order_key) if j > i else waves[j] + waves[i]
                del waves[i]
                i = max(i - 1, 0)
                continue
        i += 1
    out = []
    for n, w in enumerate((w for w in waves if w), 1):
        new = [x for x in w if not x["rv"]]
        tests = sorted({t for x in w for t in x["verifier_tests"]})
        other = sorted({t for x in w for t in x["tests"]} - set(tests))
        classes = Counter(x["primary"] for x in w)
        out.append({
            "wave": n, "rows": [x["id"] for x in w], "n_rows": len(w), "rv_rows": [x["id"] for x in w if x["rv"]], "new_rows": [x["id"] for x in new],
            "classes": dict(classes), "sections": sorted({x["section"] for x in w}), "depth_range": [min(x["depth"] for x in w), max(x["depth"] for x in w)],
            "verifier_test_files": tests, "implementer_test_files": other,
            "adversarial_checks": [{"class": c, "check": ADVERSARIAL[c]} for c in classes],
            "effort_hours_planning_heuristic": round(1.0 + 0.4 * len(new), 1),
            "external_data_rows": [x["id"] for x in w if x["external_data"]],
        })
    return out


# ------------------------------------------------------------------ build
def build() -> dict:
    art, demoted, depths = verifier_artefacts(), demoted_rows(), package_depths()
    rows = [analyse_row(r, art, demoted, depths) for r in load_rows()]
    rows.sort(key=lambda x: x["id"])
    waves = make_waves(rows)
    sec = {}
    for s in SECTIONS:
        rs = [x for x in rows if x["section"] == s]
        sec[str(s)] = {
            "rows": len(rs), "status": dict(Counter(x["status"] for x in rs)),
            "implementation_full": sum(x["implementation"] == "full" for x in rs), "implementation_partial": sum(x["implementation"] == "partial" for x in rs),
            "math": sum(x["math"] for x in rs), "numerical": sum(x["numerical"] for x in rs), "integration": sum(x["integration"] for x in rs),
            "empirical_established": sum(x["empirical"] == "established" for x in rs), "empirical_na": sum(x["empirical"].startswith("n/a") for x in rs), "empirical_open": sum(x["empirical"] == "open" for x in rs),
            "external_data": sum(x["external_data"] for x in rs), "rv": sum(x["rv"] for x in rs),
        }
    top = sorted((x for x in rows if x["status"] not in VERIFIED), key=lambda x: (-x["risk"], x["id"]))[:20]
    return {
        "rules_version": RULES_VERSION, "rows": rows, "sections": sec, "waves": waves, "top_risk": [x["id"] for x in top],
        "demotion_source": DEMOTION.name, "demoted_unverified_total": len(demoted), "class_order": CLASS_NAMES,
        "totals": dict(Counter(x["status"] for x in rows)),
    }


# ------------------------------------------------------------------ render
def _short(t: str, n: int = 70) -> str:
    return t if len(t) <= n else t[: n - 1] + "…"


def render(d: dict) -> str:
    rows = {x["id"]: x for x in d["rows"]}
    L: list[str] = []
    A = L.append
    A("# Verification queue, MASTER_SPEC sections 6-23")
    A("")
    A("Generated by `python scripts/verification_queue.py` from `tracking/requirements.csv`, `tracking/updates/*.json`, the file names under `tests/` and the `src` import graph. "
      "Nothing was executed to produce it: it is a READ of recorded claims and artefacts, not a verification. No row was promoted and no tracker status was changed.")
    A("")
    A("## How to read the six states")
    A("")
    A("* **impl**: tracker backend/api/ui layers (author claims). full = backend and api/ui yes or n/a; partial = backend yes, api or ui no.")
    A("* **math**: status Verified AND a named independent-verification artefact (a `tests/test_verify_*` file in the row's tests column, or a Verified entry in `tracking/updates/verify_*.json`). Implementer unit tests never set it.")
    A("* **num**: math AND numerical layer yes.  **int**: math AND integration layer yes AND an independent api/browser/integration verifier test.")
    A("* **emp**: empirical layer `yes`. The platform holds no real historical data, so `n/a (no real data)` is expected nearly everywhere: it is NOT 'established'; `open` = the tracker says the layer is still `no`.")
    A("* **ext**: Blocked, or the limitations text says required data is unavailable (pattern match, may over-include; see `external_data_evidence` in the JSON).")
    A("* **rv**: demoted from Verified by the time-parse rewrite (`tracking/updates/fix_section5f.json`) and still unverified; a separate re-verifier is working on these. The queue lists them but plans no new work for them. "
      "The exact set that verifier took (296 per the coordinator) cannot be read from the repository: this script marks every row `fix_section5f.json` demoted to Implemented - unverified that is not Verified now.")
    A("")
    A("## Per-section state counts")
    A("")
    A("| Sec | rows | Verified | Impl-unver | In prog | Exist-unver | Not started | Blocked | Failed | impl full | math | num | int | emp est | emp n/a | emp open | ext data | rv |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = Counter()
    for s in SECTIONS:
        c = d["sections"][str(s)]
        st = c["status"]
        vals = [c["rows"], st.get("Verified", 0) + st.get("Existing — verified", 0), st.get("Implemented — unverified", 0), st.get("In progress", 0), st.get("Existing — unverified", 0), st.get("Not started", 0),
                st.get("Blocked", 0), st.get("Failed verification", 0), c["implementation_full"], c["math"], c["numerical"], c["integration"], c["empirical_established"], c["empirical_na"], c["empirical_open"], c["external_data"], c["rv"]]
        tot.update(dict(enumerate(vals)))
        A(f"| {s} | " + " | ".join(map(str, vals)) + " |")
    A("| all | " + " | ".join(str(tot[i]) for i in range(17)) + " |")
    A("")
    A("## Priority classes and tagging rules")
    A("")
    A("Order of the queue: data leakage > statistical inference > model selection > forecast evaluation > portfolio construction > transaction costs > execution simulation > risk measurement > reproducibility; "
      "then dependency depth (longest module-level import path to a leaf package of the cycle-condensed graph; foundations first), then section, then id. A row is tagged with every class whose regex matches its requirement text or file paths, "
      "or whose package list holds one of its `src` packages; primary = first tag. Keyword tagging is crude (it will over-tag words like 'risk' or 'version'): treat the tags as a triage aid and re-order by judgement.")
    A("")
    A("| class | regex over text + files | packages |")
    A("|---|---|---|")
    for n, rx, pk in CLASSES:
        rx_cell = rx.replace("|", "\\|")
        pk_cell = ", ".join(pk) or "-"
        A(f"| {n} | `{rx_cell}` | {pk_cell} |")
    A("")
    cnt = Counter(x["primary"] for x in d["rows"] if x["status"] not in VERIFIED)
    A("Unverified rows by primary class: " + ", ".join(f"{k} {cnt[k]}" for k in CLASS_NAMES + ["unclassified"] if cnt[k]) + ".")
    A("")
    A("## Top-20 risk rows (unverified)")
    A("")
    A("Risk = (9 - class index) x status weight (Failed 5; In progress, Not started, Existing-unverified 3; Implemented-unverified 2; Blocked 1) + 2 per extra class + 2 if the empirical layer is `no`. A heuristic ordering, not a measurement.")
    A("")
    A("| id | status | primary | depth | risk | rv | text |")
    A("|---|---|---|---|---|---|---|")
    for i in d["top_risk"]:
        x = rows[i]
        A(f"| {i} | {x['status']} | {x['primary']} | {x['depth']} | {x['risk']} | {'rv' if x['rv'] else ''} | {_short(x['text'])} |")
    A("")
    A("## Wave plan")
    A("")
    A("Each wave is a set one verifier can take (target 15-40 rows; the last wave of a class may be smaller when merging would break the class order). Rows marked rv are being re-verified by the running time-parse verifier: "
      "do not duplicate them; the wave's `new` rows are the net new work. Effort = 1.0 h + 0.4 h per new row, a PLANNING HEURISTIC chosen here, not measured from past rounds.")
    A("")
    A("| wave | rows | new | rv | classes | sections | depth | effort h | ext-data rows |")
    A("|---|---|---|---|---|---|---|---|---|")
    for w in d["waves"]:
        A(f"| {w['wave']} | {w['n_rows']} | {len(w['new_rows'])} | {len(w['rv_rows'])} | {', '.join(f'{k} {v}' for k, v in w['classes'].items())} | {','.join(map(str, w['sections']))} | {w['depth_range'][0]}-{w['depth_range'][1]} | {w['effort_hours_planning_heuristic']} | {len(w['external_data_rows'])} |")
    A("")
    for w in d["waves"]:
        A(f"### Wave {w['wave']}")
        A("")
        A(f"* rows ({w['n_rows']}): {', '.join(w['rows'])}")
        A(f"* new (not rv) ({len(w['new_rows'])}): {', '.join(w['new_rows']) or 'none'}")
        A(f"* independent verifier test files already present: {', '.join(w['verifier_test_files']) or 'none (the verifier writes `tests/test_verify_<area>_*.py`)'}")
        A(f"* implementer test files to run first: {', '.join(w['implementer_test_files'][:25])}{' ...(' + str(len(w['implementer_test_files']) - 25) + ' more)' if len(w['implementer_test_files']) > 25 else ''}")
        for a in w["adversarial_checks"]:
            A(f"* adversarial ({a['class']}): {a['check']}")
        if w["external_data_rows"]:
            A(f"* external data likely missing: {', '.join(w['external_data_rows'])}")
        A("")
    A("## Blockers (external data unavailable)")
    A("")
    A("| id | status | data needed | evidence |")
    A("|---|---|---|---|")
    for x in d["rows"]:
        if x["external_data"] and x["status"] not in VERIFIED:
            A(f"| {x['id']} | {x['status']} | {'; '.join(x['data_needed'])} | {_short(x['external_data_evidence'].replace('|', '/'), 110)} |")
    A("")
    A("## What this queue does NOT know")
    A("")
    A("* It does not run any test, so a row with test files may still fail today; `math/num/int` flags say only that an independent artefact is NAMED, and only for rows whose tracker status is currently Verified.")
    A("* Rows demoted from Verified keep their historical verifier artefacts in `prior_verified_in` (JSON) but get no `math` flag until the re-verifier restores the status.")
    A("* Keyword tagging and the 'data unavailable' regex are heuristics; both can mis-tag. Row-to-row dependencies are not recorded by the tracker, so dependency depth is package-level (imports), not requirement-level.")
    A("* Empirical validity: no real historical market, filing, option-chain, event-level, supply-chain or analyst data is on the platform; every `n/a (no real data)` is exactly that and no row here is empirically validated unless its layer says `yes`.")
    A("* Effort estimates are a stated heuristic. Which exact 296 rows the running verifier holds is not recorded in the repository.")
    A("* Wave composition shifts whenever the tracker changes; regenerate with `python scripts/verification_queue.py`.")
    A("")
    return "\n".join(L)


# ------------------------------------------------------------------ check
def check(committed: dict | None = None, live: dict | None = None) -> list[str]:
    """Problems (empty = fresh).  STRICT on structure (rules version, the set of row ids, section list); TOLERANT of tracker churn: the doc/JSON is stale only when more than
    :data:`DRIFT_TOLERANCE` of the rows differ from the live analysis in status or any of the six flags (so a verifier round that moves a few rows, or a new test file, does not break the check).
    The doc must also be exactly the rendering of the committed JSON."""
    problems: list[str] = []
    if committed is None:
        if not OUT.exists():
            return [f"{OUT.relative_to(ROOT)} missing: run python scripts/verification_queue.py"]
        committed = json.loads(OUT.read_text(encoding="utf-8"))
    live = live or build()
    if committed.get("rules_version") != RULES_VERSION:
        problems.append("rules_version differs")
    a = {x["id"]: x for x in committed["rows"]}
    b = {x["id"]: x for x in live["rows"]}
    if set(a) != set(b):
        problems.append(f"row id sets differ ({len(set(a) ^ set(b))} ids)")
        return problems
    keys = ("status", "implementation", "math", "numerical", "integration", "empirical", "external_data", "rv", "primary")
    diff = [i for i in a if any(a[i][k] != b[i][k] for k in keys)]
    if len(diff) > DRIFT_TOLERANCE * len(a):
        problems.append(f"{len(diff)} of {len(a)} rows differ from the live analysis (tolerance {DRIFT_TOLERANCE:.0%}): regenerate")
    if DOC.exists() and DOC.read_text(encoding="utf-8") != render(committed):
        problems.append("docs/verification_queue.md is not the rendering of reports/verification_queue.json: regenerate")
    elif not DOC.exists():
        problems.append("docs/verification_queue.md missing")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when docs/verification_queue.md or reports/verification_queue.json is stale")
    args = ap.parse_args(argv)
    if args.check:
        probs = check()
        for p in probs:
            print("STALE:", p)
        return 1 if probs else 0
    d = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    DOC.write_text(render(d), encoding="utf-8")
    print(f"wrote {DOC.relative_to(ROOT)} and {OUT.relative_to(ROOT)}: {len(d['rows'])} rows, {len(d['waves'])} waves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
