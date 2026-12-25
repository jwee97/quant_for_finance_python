#!/usr/bin/env python
"""Inventory of every git-tracked file under data/ (the 218 under data/raw plus the 10 other tracked data files): source, acquisition method, dataset identity, SHA-256, known usage rights, redistribution status,
research dependencies, regenerability and synthetic replacement (owner directive, Dec 23, item 12; P24.14.01 stage 1-3 support).

    python scripts/data_raw_inventory.py --write     # reports/data_raw_inventory.json and docs/data_raw_inventory.md
    python scripts/data_raw_inventory.py --check     # exit 1 when a tracked data file has no entry, a hash differs, or the committed outputs are stale

Rules: NOTHING is deleted, moved or rewritten (no history rewrite). Rights come from :mod:`src.dataplatform.registry` only; an unknown right stays UNKNOWN and public accessibility is never read as permission. The dataset
mapping of a file is a CANDIDATE taken from its manifest (the provider named there) and the registry; it is not verified file by file. Research dependencies are found by a textual search of src/, tests/, scripts/,
experiments/ and config/ for the file name or path (direct) and for the group's loader tokens (group): the search finds where a file CAN be read, not what a run reads. Deterministic: no clock, no network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataplatform.gate_scripts import SCRIPTS  # noqa: E402
from src.dataplatform.gate_stages import mapping_digest  # noqa: E402
JSON_OUT = ROOT / "reports" / "data_raw_inventory.json"
MD_OUT = ROOT / "docs" / "data_raw_inventory.md"
SELF_OUTPUTS = {"reports/data_raw_inventory.json", "docs/data_raw_inventory.md", "tests/test_data_raw_inventory.py", "scripts/data_raw_inventory.py"}
CORPUS_DIRS = ("src", "scripts", "experiments", "benchmarks", "config")                 # tests/ is NOT searched: a new test must never make the report stale (V2-I2); tests/test_data_raw_inventory.py guards coverage instead
CORPUS_SUFFIXES = (".py", ".js", ".yaml", ".yml", ".toml", ".json", ".md", ".txt", ".cfg")
PROPOSED_LOCAL_DIR = "data/acquired/"                    # PROPOSAL: future acquisitions go to this ignored local path (git-ignored for the new path only); nothing is moved

# group -> (acquisition method, regenerability, synthetic replacement, loader tokens searched in the corpus)
GROUPS = OrderedDict([
    ("etf_daily", dict(method="src.data.download (yfinance, Yahoo Finance); one file per ticker, written once, refused overwrite without --force; manifest data/metadata/manifest.json",
                       regen="in principle (network, yfinance) but NOT bit-identical: adjusted prices are back-adjusted retroactively, so the committed copy is the only exact record",
                       synth="none for these series; generic synthetic market generators exist (src/engine/synthetic.py::synthetic_multi_asset_market) and are not a replica", tokens=("data/raw", "raw_dir", "stage01_data"))),
    ("macro_fred", dict(method="src.data.macro (FRED CSV endpoint); manifest data/metadata/macro_manifest.json", regen="in principle (network); FRED serves the latest vintage, so revised series differ from the committed copy; ALFRED first-release values are NOT reconstructible from it",
                        synth="none for these series; src/assets/rates.py::synthetic_curve_panel is a generic yield-curve generator, not a replica", tokens=("macro_manifest", "src.data.macro", "data/raw/macro", "load_macro"))),
    ("framework_fred", dict(method="src.data.macro (FRED CSV endpoint); manifest data/metadata/framework_manifest.json", regen="as macro_fred (latest vintage only)", synth="none; generic generators only",
                            tokens=("framework_manifest", "data/raw/framework"))),
    ("altdata", dict(method="src.data.altdata (FRED and Yahoo index quotes); manifest data/metadata/altdata_manifest.json", regen="as macro_fred for FRED series; Yahoo index series not bit-identical on re-download", synth="none; generic generators only",
                     tokens=("altdata_manifest", "data/raw/altdata", "src.data.altdata"))),
    ("cftc_positioning", dict(method="src.data.altdata CFTC Commitments of Traders: public zip files parsed into one table (zips are git-ignored, their SHA-256 are in data/metadata/cftc_manifest.json)", regen="yes in principle: the zips re-download from the URL in cftc_manifest.json and re-parse; the committed table is the parsed result",
                             synth="none", tokens=("cftc_positioning", "cftc_manifest"))),
    ("crypto", dict(method="src.data.crypto (Deribit public API perpetual funding and daily candles; DefiLlama stablecoin chart); manifest data/metadata/crypto_manifest.json", regen="in principle (network); exchange history may be revised or truncated", synth="none; generic generators only",
                    tokens=("crypto_manifest", "data/raw/crypto", "src.data.crypto"))),
    ("factors", dict(method="src.data.factors (Kenneth French data library zip files); manifest data/metadata/factors_manifest.json", regen="in principle (network); the library revises factor files, the committed copy is dated by the manifest fetch time",
                     synth="none; src/equity/synthetic.py::simulate_factor_panel is a generic factor-panel generator, not a replica", tokens=("factors_manifest", "data/raw/factors", "src.data.factors"))),
    ("fomc_text", dict(method="src.assistant.documents.ensure_fomc_corpus (federalreserve.gov press-release pages, URL per statement in data/raw/text/fomc/manifest.json)", regen="yes in principle (network; the URL per statement is recorded); page layout may change",
                       synth="none: the offline lexicon features need real statement text", tokens=("text/fomc", "ensure_fomc_corpus", "fomc_corpus"))),
    ("fomc_manifest", dict(method="written by src.assistant.documents.ensure_fomc_corpus (URL, title, SHA-256 and word count per statement)", regen="regenerated together with the corpus", synth="not applicable (provenance record)", tokens=("text/fomc", "ensure_fomc_corpus"))),
    ("metadata_manifest", dict(method="written by the downloader of the corresponding group (data version = hash of the file hashes); licence block from src.data.licence (status UNKNOWN)", regen="regenerated by the downloaders", synth="not applicable (provenance record)", tokens=("data/metadata", "_manifest.json"))),
    ("documentation", dict(method="hand-written documentation", regen="not applicable", synth="not applicable", tokens=())),
    ("placeholder", dict(method=".gitkeep placeholder for a git-ignored directory", regen="not applicable", synth="not applicable", tokens=())),
])
METADATA_DATASETS = {"manifest.json": ("etf_daily", ("yahoo/equity_etf_daily",)), "macro_manifest.json": ("macro_fred", ("fred/macro_series_csv",)), "framework_manifest.json": ("framework_fred", ("fred/macro_series_csv",)),
                     "altdata_manifest.json": ("altdata", ("fred/macro_series_csv", "yahoo/equity_etf_daily")), "cftc_manifest.json": ("cftc_positioning", ("cftc/commitments_of_traders",)),
                     "crypto_manifest.json": ("crypto", ("deribit/perpetual_daily_funding", "defillama/stablecoin_supply")), "factors_manifest.json": ("factors", ("fama_french/factors_daily",))}


def tracked_data_files(root: Path = ROOT) -> list:
    out = subprocess.run(["git", "ls-files", "-z", "data"], cwd=root, capture_output=True, text=True, check=True).stdout
    return sorted(p for p in out.split("\0") if p)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifests(root: Path) -> dict:
    """filename-or-key -> {declared_sha256, source, url, manifest} for every data/metadata manifest (series, files and the FOMC manifest)."""
    out = {}
    def put(group_key, name, sha, src, url, manifest):
        out[(group_key, name)] = {"declared_sha256": sha, "source": src, "url": url, "manifest": manifest}
    for m in sorted((root / "data" / "metadata").glob("*.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        rel = m.relative_to(root).as_posix()
        for key, v in (d.get("series") or {}).items():
            if isinstance(v, dict) and v.get("sha256"):
                f = v.get("file") or (key + ".csv")
                put(m.name, Path(f).name, v["sha256"], v.get("source") or v.get("provider") or d.get("provider", ""), "", rel)
        for name, v in (d.get("files") or {}).items():
            sha = v if isinstance(v, str) else (v or {}).get("sha256")
            if sha:
                put(m.name, name, sha, "", "", rel)
    fm = root / "data" / "raw" / "text" / "fomc" / "manifest.json"
    if fm.is_file():
        for key, v in json.loads(fm.read_text(encoding="utf-8")).items():
            if isinstance(v, dict) and v.get("sha256"):
                put("fomc", key + ".txt", v["sha256"], "federalreserve.gov", v.get("url", ""), fm.relative_to(root).as_posix())
    return out


def classify(rel: str) -> str:
    if rel == "data/README.md":
        return "documentation"
    if rel.endswith(".gitkeep"):
        return "placeholder"
    if rel.startswith("data/metadata/"):
        return "metadata_manifest"
    if rel == "data/raw/text/fomc/manifest.json":
        return "fomc_manifest"
    if rel.startswith("data/raw/text/fomc/"):
        return "fomc_text"
    if rel == "data/raw/altdata/cftc_positioning.csv":
        return "cftc_positioning"
    for sub, g in (("altdata", "altdata"), ("crypto", "crypto"), ("factors", "factors"), ("framework", "framework_fred"), ("macro", "macro_fred")):
        if rel.startswith(f"data/raw/{sub}/"):
            return g
    return "etf_daily" if re.fullmatch(r"data/raw/[A-Za-z0-9._-]+\.csv", rel) else "unclassified"


def corpus(root: Path) -> dict:
    out = {}
    for d in CORPUS_DIRS:
        for p in sorted((root / d).rglob("*")) if (root / d).is_dir() else []:
            rel = p.relative_to(root).as_posix()
            if not p.is_file() or p.suffix not in CORPUS_SUFFIXES or "__pycache__" in rel or "/node_modules/" in rel or "static/vendor/" in rel or rel in SELF_OUTPUTS or p.stat().st_size > 2_000_000:
                continue
            out[rel] = p.read_text(encoding="utf-8", errors="ignore")
    return out


def _qualified(rel: str, name: str, group: str, text: str) -> bool:
    """A reference to THIS file: its repository path, or the raw directory joined to the name (``raw / "SPY.csv"``, ``raw/SPY.csv``, ``"raw", "SPY.csv"``); the FOMC manifest is also matched by its quoted name in a module that names the FOMC corpus."""
    if rel in text:
        return True
    q = re.escape(name)
    parent = re.escape(Path(rel).parent.name)
    if re.search(parent + r"[\"']?\s*(/|,)\s*[\"']?" + q, text):
        return True
    return group == "fomc_manifest" and bool(re.search(r"[\"']manifest\.json[\"']", text)) and bool(re.search(r"fomc", text, re.I))


def rights_of(dataset_keys: tuple) -> dict:
    from src.dataplatform import registry
    per = {}
    for key in dataset_keys:
        provider, _, dataset = key.partition("/")
        try:
            row = registry.get(provider, dataset)
        except registry.RegistryError:
            per[key] = {"registered": False, "redistribution": "unknown", "ops": {op: "unknown" for op in registry.OPERATIONS}, "verified": False, "note": "not in the provider registry: every right is UNKNOWN, so denied"}
            continue
        lic = row.licence
        per[key] = {"registered": True, "verified": lic.verified, "terms_read_on": lic.terms_read_on, "ops": {op: getattr(lic, op) for op in registry.OPERATIONS}, "redistribution": lic.redistribution,
                    "redistribution_permitted_by_gate": lic.permits("redistribution"), "note": lic.note[:240]}
    return per


def build(root: Path = ROOT) -> dict:
    manifests, texts = load_manifests(root), corpus(root)
    files = tracked_data_files(root)
    entries, group_cache = [], {}
    for rel in files:
        p = root / rel
        group = classify(rel)
        g = GROUPS.get(group, dict(method="UNCLASSIFIED: add a group in scripts/data_raw_inventory.py", regen="unknown", synth="unknown", tokens=()))
        name = p.name
        info = None
        for (mname, fname), v in manifests.items():
            if fname == name and (group == "fomc_text" and mname == "fomc" or group != "fomc_text" and mname != "fomc"):
                if rel.startswith("data/raw/") or True:
                    info = v if info is None or (v["manifest"].find(group.split("_")[0]) >= 0) else info
        digest = sha256(p)
        datasets = ()
        if group in ("etf_daily",):
            datasets = ("yahoo/equity_etf_daily",)
        elif group in ("macro_fred", "framework_fred"):
            datasets = ("fred/macro_series_csv",)
        elif group == "altdata":
            datasets = ("yahoo/equity_etf_daily",) if (info or {}).get("source") == "yahoo" else ("fred/macro_series_csv",)
        elif group == "cftc_positioning":
            datasets = ("cftc/commitments_of_traders",)
        elif group == "crypto":
            datasets = ("defillama/stablecoin_supply",) if "stablecoin" in name else ("deribit/perpetual_daily_funding",)
        elif group == "factors":
            datasets = ("fama_french/factors_daily",)
        elif group in ("fomc_text", "fomc_manifest"):
            datasets = ("federal_reserve/fomc_statements",)
        elif group == "metadata_manifest":
            datasets = METADATA_DATASETS.get(name, (group, ()))[1]
        rights = rights_of(datasets) if datasets else {}
        redis_ok = bool(rights) and all(r.get("redistribution_permitted_by_gate") for r in rights.values())
        if not datasets:
            redistribution = "not provider data (repository documentation or placeholder)"
        elif redis_ok:
            redistribution = "permitted by a verified registry row"
        else:
            redistribution = "NOT PERMITTED UNTIL CONFIRMED: " + ("; ".join(f"{k}: {v['redistribution']}" for k, v in rights.items()))
        if group in ("fomc_text", "documentation", "placeholder", "metadata_manifest"):
            direct = []                                                  # one file of a uniform corpus (or a provenance file): referenced as a directory, never by name
        else:
            direct = sorted(r for r, t in texts.items() if _qualified(rel, name, group, t))[:25]
        if group not in group_cache:
            group_cache[group] = (sorted(r for r, t in texts.items() if any(tok in t for tok in g["tokens"]) and not r.startswith("tests/"))[:25],
                                  [])
        group_refs, _ = group_cache[group]
        entries.append(OrderedDict([
            ("path", rel), ("scope", "data/raw" if rel.startswith("data/raw/") else "data (other tracked)"), ("group", group), ("bytes", p.stat().st_size), ("sha256", digest),
            ("manifest_declared_sha256", (info or {}).get("declared_sha256")), ("manifest_hash_kind", "hash of the downloaded source page (HTML), not of the stored text: not comparable with this file" if group == "fomc_text" else ("hash of the stored file" if info else "none")),
            ("manifest_hash_matches", None if not info or group == "fomc_text" else info["declared_sha256"] == digest), ("manifest", (info or {}).get("manifest")),
            ("source", (info or {}).get("source") or ("see manifest" if group == "metadata_manifest" else "")), ("source_url", (info or {}).get("url", "")),
            ("acquisition_method", g["method"]), ("dataset_identity", {"candidate_registry_datasets": list(datasets), "content_id": "artifact-v1:" + digest, "basis": "candidate mapping from the manifest and registry; NOT verified file by file"}),
            ("usage_rights", rights if rights else "not provider data"), ("usage_rights_status", "UNKNOWN stays UNKNOWN; public accessibility is not a right" if datasets else "not applicable"),
            ("redistribution_status", redistribution), ("retention", "kept; no deletion and no history rewrite (owner directive)"),
            ("research_dependencies", {"direct_references": direct, "group_loader_references": group_refs, "method": "textual search of src, scripts, experiments, benchmarks and config; direct references are PATH-QUALIFIED (the repository path, or the raw directory joined to the name) or, for the FOMC manifest, the quoted name in a module that names the FOMC corpus; a bare file name is not a reference. Recall is partial (a name built at run time is found only through the group search). tests/ is not searched, so a new test cannot make this report stale"}),
            ("regenerable", g["regen"]), ("synthetic_replacement", g["synth"]),
        ]))
    by_group = Counter(e["group"] for e in entries)
    return OrderedDict([
        ("format", "data-raw-inventory-v1"), ("n_files", len(entries)), ("n_under_data_raw", sum(e["scope"] == "data/raw" for e in entries)), ("n_other_tracked_data", sum(e["scope"] != "data/raw" for e in entries)),
        ("by_group", dict(sorted(by_group.items()))), ("redistribution_not_permitted", sum(e["redistribution_status"].startswith("NOT PERMITTED") for e in entries)),
        ("hash_mismatches", sorted(e["path"] for e in entries if e["manifest_hash_matches"] is False)), ("without_manifest_hash", sorted(e["path"] for e in entries if e["manifest_hash_matches"] is None and e["group"] not in ("documentation", "placeholder", "metadata_manifest", "fomc_text"))),
        ("unclassified", sorted(e["path"] for e in entries if e["group"] == "unclassified")),
        ("proposal", {"future_acquisitions_local_dir": PROPOSED_LOCAL_DIR, "status": "PROPOSED and git-ignored for the new path only; nothing is moved, no existing file changes, no history is rewritten"}),
        ("classification", "inventory by static search of the repository and manifests; rights are the registry's, UNKNOWN stays UNKNOWN; not legal advice"),
        ("script_mappings", {k: {**v, "data_read": list(v["data_read"]), "writes": list(v["writes"])} for k, v in sorted(SCRIPTS.items())}),
        ("entries", entries),
    ])


def render_md(inv: dict) -> str:
    L = ["# Inventory of tracked data files (`data/`)", "",
         "Generated by `python scripts/data_raw_inventory.py --write`; the machine-readable form is `reports/data_raw_inventory.json`. Nothing is deleted, moved or rewritten. Rights are the provider registry's: UNKNOWN stays UNKNOWN, and a public download is never read as a right.", "",
         f"* Gate mapping digest at generation (`gate_stages.mapping_digest()`): `{mapping_digest()}`. A stage-4 report that verifies the mapping cites this value.",
         f"* Tracked files under `data/`: **{inv['n_files']}** ({inv['n_under_data_raw']} under `data/raw`, {inv['n_other_tracked_data']} elsewhere: README, two `.gitkeep`, seven provenance manifests). The owner's figure of 228 counts the whole `data/` tree; `data/raw` alone holds {inv['n_under_data_raw']}.",
         f"* Files whose redistribution is NOT permitted until confirmed: **{inv['redistribution_not_permitted']}** (every provider file in the tree).",
         f"* Manifest hash mismatches: {len(inv['hash_mismatches'])}; provider files with no comparable manifest hash: {len(inv['without_manifest_hash'])} ({', '.join(inv['without_manifest_hash'])}). Separately, the 171 FOMC statement texts are not hash-compared either: their manifest holds the hash of the downloaded page, not of the stored text; unclassified: {len(inv['unclassified'])}.",
         f"* Proposal (not done): future acquisitions go to the git-ignored local path `{inv['proposal']['future_acquisitions_local_dir']}`; `.gitignore` names only that new path.", "",
         "| Group | Files | Source and acquisition | Candidate dataset (registry) | Redistribution | Regenerable | Synthetic replacement |", "|---|---|---|---|---|---|---|"]
    groups = OrderedDict()
    for e in inv["entries"]:
        groups.setdefault(e["group"], []).append(e)
    for g, es in groups.items():
        e = es[0]
        ds = sorted({d for x in es for d in x["dataset_identity"]["candidate_registry_datasets"]})
        L.append(f"| {g} | {len(es)} | {e['acquisition_method']} | {', '.join(ds) or 'n/a'} | {e['redistribution_status'].split(':')[0]} | {e['regenerable']} | {e['synthetic_replacement']} |")
    L += ["", "## Per-file records", "", "Each file's record (SHA-256, manifest hash and match, source and URL, usage rights per operation, direct and group research dependencies) is in the JSON. Summary of dependencies by group:", "",
          "| Group | Direct readers (union) | Group loader references (union) |", "|---|---|---|"]
    for g, es in groups.items():
        u = lambda k: sorted({r for x in es for r in x["research_dependencies"][k]})
        L.append(f"| {g} | {', '.join(u('direct_references')[:6]) or 'none found'} | {', '.join(u('group_loader_references')[:6]) or 'none found'} |")
    L += ["", "## Writer scripts (experiments, benchmarks, Phase II scripts)", "", "Per-script record (`src/dataplatform/gate_scripts.py`; full records in the JSON under `script_mappings`). `reviewed` = the implementer enumerated every write, download and data-read site; `verified` = independent stage-4 check (none yet).", "",
          "| Script | Downloads | Reads provider data | Synthetic | Reviewed | Verified |", "|---|---|---|---|---|---|"]
    for f, r in inv["script_mappings"].items():
        L.append(f"| `{f}` | {'yes: ' + r['acquisition'].split(';')[0].split(':')[0][:60] if r['downloads'] else 'no'} | {', '.join(r['data_read']) or 'none'} | {'yes' if r['synthetic'] else 'no'} | {'yes' if r['implementer_reviewed'] else 'no'} | {'yes' if r['independently_verified'] else 'no'} |")
    L += ["", "## Limits", "", "* The dataset mapping is a candidate taken from each manifest; it is not verified file by file.", "* Dependencies come from a textual search; they say where a file can be read, not which run read it.",
          "* No licence terms are asserted. The FOMC statement corpus has no registry row: its rights are UNKNOWN.", "* A guard test (`tests/test_data_raw_inventory.py`) fails when a tracked file under `data/` has no entry or a different hash."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    inv = build()
    js = json.dumps(inv, indent=1, sort_keys=False) + "\n"
    md = render_md(inv)
    if a.write:
        JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
        JSON_OUT.write_text(js, encoding="utf-8")
        MD_OUT.write_text(md, encoding="utf-8")
        print(f"wrote {JSON_OUT.relative_to(ROOT)} and {MD_OUT.relative_to(ROOT)}: {inv['n_files']} files")
        return 0
    if a.check:
        bad = []
        if not JSON_OUT.is_file() or JSON_OUT.read_text(encoding="utf-8") != js:
            bad.append("reports/data_raw_inventory.json is missing or stale")
        if not MD_OUT.is_file() or MD_OUT.read_text(encoding="utf-8") != md:
            bad.append("docs/data_raw_inventory.md is missing or stale")
        bad += [f"hash mismatch: {p}" for p in inv["hash_mismatches"]] + [f"unclassified: {p}" for p in inv["unclassified"]]
        print("\n".join(bad) or f"inventory ok: {inv['n_files']} files")
        return 1 if bad else 0
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
