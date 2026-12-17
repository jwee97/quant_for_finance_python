"""Verification coverage (MASTER_SPEC section 23): which families of the code base have tests of which kind, computed from the repository itself.

Evidence used, and nothing else:

* ``tests/test_*.py``, parsed with :mod:`ast` (nothing is imported or run).  A *test* is a function or method whose name starts with ``test``.
* Which family a test exercises: the test's function body (and the fixtures and same-file helpers it reaches, two levels deep) references a name imported from ``src.<family>...``.  That is a
  **direct** attribution.  A file that imports a family without any test reaching the imported names counts only as **file-level** and is reported separately, never added to the direct count.
* Which kind of test it is: a *heuristic classifier* over the test's name, docstring, file name, class name and a few body facts (``pytest.raises``, infinities, seeds).  The classifier is
  rule-based (regular expressions below); its precision was measured on hand-labelled samples (``tests/fixtures/verification_labels.json``) and the figures are in the report and the
  documentation.  A tag is therefore *a test whose name or docstring says it checks this*, not a proof that it does.
* Tracker evidence: ``tracking/requirements.csv`` rows whose ``files`` lie in the family (status and the eight layer columns), shown beside the counts.  No tracker status is changed or inferred here.

What the matrix does **not** say: that a family is verified (only the independent verification passes recorded in the tracker say that), that a category is *applicable* (infrastructure
families are listed separately and excluded from the model-gap totals; the split is a declared judgement, ``INFRASTRUCTURE``), or that a tagged test is sufficient.

Three matrices: the 15 test categories of section 23, the 11 "where applicable" techniques, and the 11 empirical-strategy requirements (the last only for the strategy-bearing families
``EMPIRICAL_FAMILIES``, a declared list).  ``check_regressions`` compares a fresh scan with a stored baseline and fails if any count fell.
"""

from __future__ import annotations

import ast
import csv
import functools
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
SRC = ROOT / "src"
TRACKER = ROOT / "tracking" / "requirements.csv"
BASELINE = ROOT / "tracking" / "verification_coverage_baseline.json"

#: infrastructure families: the 15 categories mostly do not apply (parsers, storage, HTTP layer, helpers).  A declared judgement, shown in the report.
INFRASTRUCTURE = {"webapp", "store", "utils", "ops", "assistant", "data", "marketdata", "research_db", "research", "books", "distributed", "cli", "references", "ledger", "instruments", "engine"}
#: families that contain strategies or alpha signals, for which section 23's empirical-strategy list applies (a declared judgement)
EMPIRICAL_FAMILIES = {"strategies", "signals", "alphalab", "network", "backtest", "ml", "mllab", "finml", "algo", "framework", "portfolio", "execution_sim", "signalbook", "universelab", "cashflow", "fundamentals", "microstructure"}

R = re.IGNORECASE
CATEGORIES = [
    ("analytical_benchmarks", "Analytical benchmarks", r"closed form|closed-form|analytic|exact (?:solution|value|formula|result|answer|match)|quadrature|hand[- ]?(?:comput|calcul|worked)|by hand|hand values?|textbook|identity (?!target)|matches? (?:the )?(?:exact|theor)"),
    ("known_solutions", "Known solutions", r"known (?:solution|answer|value|example|case|result)|reference (?:value|implementation|solution)|worked example|published (?:value|number|table|example)|against (?:scikit|sklearn|statsmodels|scipy|numpy|brute|an independent|independent)|brute[- ]?force|independent(?:ly)? (?:solve|compute|check|reference|implementation)|equals? (?:scikit|sklearn|statsmodels|scipy)|textbook|paper's example|hand value"),
    ("limiting_cases", "Limiting cases", r"limiting|\blimits? (?:case|of|as|when|equals|is|behaviou?r)|\b(?:in|its|the|small|large|vanishing|poisson|continuum|infinite|zero|high|low|continuous[- ]time|diffusion) limits?\b|\band its limit\b|reduces? to|collapses?|special case|vanish|tends? to|asymptot|as .{1,25} (?:goes|tends|approaches) |when .{1,20} (?:is|=|equals) (?:zero|0|one|1)\b|zero[- ](?:width|vol|volatility|noise|cost|penalty|shrink)|identity limit"),
    ("parameter_recovery", "Parameter recovery", r"recover|true (?:parameter|value|param|mean|rate|alpha|beta|hurst|lambda|sigma)|parameter recovery|consisten(?:t|cy) (?:estimator|of)|estimates? (?:the )?(?:true|planted|known)|identif|mle (?:recovers|is)|fits? (?:the )?(?:true|known)"),
    ("synthetic_recovery", "Synthetic recovery", r"planted|injected|known truth|ground truth|recovers? (?:the )?(?:planted|injected|true|hidden|latent)|simulate[sd]? .{1,30}(?:recover|detect|find)|learns? the planted|seeded (?:world|data)"),
    ("convergence", "Convergence", r"converg|order of (?:convergence|accuracy)|grid (?:refinement|size)|mesh (?:refinement|size)|convergence rate|rate of convergence|richardson|monoton(?:e|ic)ally (?:decreas|increas)|error (?:shrinks|decreases|halves)|more (?:paths|samples|steps)|fixed[- ]point (?:iteration|converg)"),
    ("stability", "Stability", r"numerical(?:ly)? stab|stable (?:under|against|to|across)|stability (?:under|of the (?:solution|algorithm|result|estimate))|small perturbation|perturbation (?:bound|analysis|stability|sensitivity)|ill[- ]?condition|condition number|robust to|insensitiv|does not blow|noise sensitivity"),
    ("boundary_conditions", "Boundary conditions", r"boundar(?:y|ies) (?:condition|case|value|of)|boundary\b(?! of the)|edge[- ]case|at (?:zero|the (?:edge|boundary|bound|corner))|lower bound|upper bound|corner (?:case|solution)|length one|minimum (?:sample|length|size)|\bn ?= ?1\b|single observation|one observation|first (?:day|row|observation)|at maturity|zero maturity|zero time|empty (?:input|series|frame|list|window|book|portfolio)|too (?:short|few)"),
    ("invalid_inputs", "Invalid inputs", r"invalid|refus|reject|raises?|bad (?:input|request|body|value|param)|malformed|not finite|non[- ]?finite|wrong (?:type|shape|length|dimension)|unknown (?:kind|method|key|name|setting|option)|must (?:be|have|not)|error message|validation|garbage|fuzz|missing (?:column|key|field|value)|illegal|unsupported|not a number|negative (?:value|volatility|vol|weight|price|n\b)"),
    ("extreme_values", "Extreme values", r"extreme|huge|tiny|overflow|underflow|\binf\b|infinit|outlier|heavy[- ]tail|very (?:large|small|high|low)|large (?:values|numbers|scale)|\bnans?\b|degenerate|singular|near[- ]singular|collinear|constant (?:series|input|column)|zero variance|all (?:zeros|equal|identical)"),
    ("reproducibility", "Reproducibility", r"reproducib|\bseeds?\b|determinis|same (?:seed|result|output|answer|numbers)|identical (?:results|output|runs|under)|bit[- ]?identical|repeatable|twice (?:gives|yields|returns)|two runs|re-?run|stable across (?:runs|seeds)"),
    ("dimensional_consistency", "Dimensional consistency", r"shape|dimension|unit (?:error|mismatch|consisten|conversion)|annuali[sz]|scale[- ]equivar|scale[- ]invar|scale[- ]free|translation invarian|dimensionless|homogene(?:ous|ity)|equivarian|dtype|index (?:alignment|aligned)|same length|consistent (?:units|scale|conventions?)|sign convention|order of magnitude"),
    ("statistical_calibration", "Statistical calibration", r"calibrated (?:when|under|coverage|credible|intervals?|forecasts?|probabilit)|calibration (?:curve|error|test|check|plot|slope)|coverage|type[- ]?(?:i|1)\b|type[- ]?i error|size (?:of the test|control)|nominal|\bpit\b|uniform(?:ity)?|false discovery|\bfdr\b|rank histogram|rejection rate|miscoverage|\bsbc\b|false positive|rejects? (?:at|about|rarely|the null)|p-?values? (?:are|is) uniform|empirical (?:size|rate|level)|monte carlo (?:size|level|rate)|fdr control"),
    ("constraint_satisfaction", "Constraint satisfaction", r"constraints? (?:are |is )?(?:satisfied|respected|hold|binding|active)|never (?:break|violate|exceed|negative|above|below)|violat|feasib|sums? to (?:one|1)|weights? sum|budget|long[- ]only|non[- ]?negativ|nonneg|\bpsd\b|positive[- ](?:semi)?definite|within bounds|simplex|turnover (?:cap|limit)|leverage (?:limit|cap)"),
    ("computational_performance", "Computational performance", r"runtime|run ?time|time budget|wall[- ]?clock|computational (?:cost|complexity)|linear time|scal(?:es|ing) (?:linearly|with)|within \d+x|per (?:second|call)|interactive|would take|costs? at most|under \d+(?:\.\d+)? ?s\b|speed-?up|fast enough|time (?:estimate|limit)|cost estimate|measured time|takes? (?:less|under|at most)"),
]
TECHNIQUES = [
    ("property_based", "Property-based tests", r"property[- ]based|\bproperty\b|holds? for (?:all|any|random)|for random|random(?:ly)? (?:draws?|inputs?|matrices|portfolios|instances)|invariant under|randomi[sz]ed (?:check|test|inputs)"),
    ("finite_difference", "Finite-difference derivative checks", r"finite[- ]diff|numerical (?:derivative|gradient|jacobian|greek)|central diff|bump|check[- ]grad|gradcheck|fd (?:gradient|delta|check)|forward diff|derivative (?:matches|agrees|check)|greeks? (?:match|agree)"),
    ("monte_carlo_ci", "Monte Carlo confidence intervals", r"wilson (?:interval|ci|score)|confidence interval|within .{1,12}(?:sigma|\bse\b|standard errors?)|mc (?:error|standard)|monte carlo (?:error|interval|ci\b|standard)|simulated (?:size|coverage|level)|bootstrap interval|\bcovers? the true"),
    ("simulation_based_calibration", "Simulation-based calibration", r"simulation[- ]based calib|\bsbc\b|rank (?:histogram|uniform)|posterior (?:rank|calib)|coverage of (?:the )?(?:posterior|credible)"),
    ("gradient_verification", "Gradient verification", r"(?:gradient|jacobian|hessian|adjoint)s? (?:check|matches?|agrees?|equals?|verif)|gradients? (?:are|is) (?:exact|correct)|(?:analytic|exact|autograd|adjoint) (?:gradient|jacobian|hessian|sweep)|gradcheck|check[- ]grad|score function"),
    ("solver_feasibility", "Solver feasibility checks", r"feasib|solver|kkt|convex|optimality|slsqp|\bcvx|\blp\b|linear program|quadratic program|\bqp\b|primal|dual gap|stationar"),
    ("psd_checks", "PSD checks", r"\bpsd\b|positive[- ](?:semi)?[- ]?definite|eigenvalue|eigvalsh|cholesky|spd\b|covariance (?:is )?valid|symmetric"),
    ("no_arbitrage", "No-arbitrage checks", r"arbitrage|butterfly|calendar spread|put[- ]call parity|martingale|convex(?:ity)? in strike|monotone in (?:strike|maturity)|risk[- ]neutral|density (?:is )?(?:non[- ]?negative|positive)"),
    ("conservation_accounting", "Conservation and accounting identities", r"conserv(?:ation|ed|es?)\b|accounting (?:identit|check|equation)|reconcil|cash (?:balance|conserv)|pnl (?:equals|identity|reconc|attribution)|balance[- ]sheet (?:identity|balances)|mass (?:balance|conserv)|double[- ]entry|nothing (?:lost|created)|ledger (?:balances|reconcil)|attribution (?:sums|adds)"),
    ("leakage_detection", "Leakage detection", r"leak|look[- ]?ahead|lookahead|\bfuture\b(?! value| cash| contract| rate)|point[- ]in[- ]time|as[- ]of|rewrit|causal(?:ity)?\b|embargo|purg|no peeking|peek|information set|available at|survivorship"),
    ("timestamp_integrity", "Timestamp integrity checks", r"timestamp|monoton(?:ic|e) (?:index|time|dates)|sorted|duplicate (?:index|dates?|timestamps?)|time ?zone|\btz\b|business day|trading calendar|business calendar|calendar (?:alignment|gaps?)|stale|date alignment|gap(?:s)? in|index (?:is|must)|non[- ]?decreasing|out[- ]of[- ]order|trading (?:day|calendar)"),
]
EMPIRICAL = [
    ("walk_forward", "Walk-forward", r"walk[- ]?forward|rolling[- ]origin|expanding (?:window|origin)|anchored|rolling (?:window )?refit"),
    ("purged_cv", "Purged cross-validation", r"purg|cpcv|combinatorial|kfold|k-fold|blocked cv|cross[- ]valid"),
    ("embargo", "Embargo", r"embargo"),
    ("out_of_sample", "Out-of-sample evaluation", r"out[- ]of[- ]sample|\boos\b|hold[- ]?out|test segment|unseen|protected|forward segment|validation segment|train(?:ing)? and validation"),
    ("nested_selection", "Nested selection", r"nested|inner (?:loop|cv|fold)|outer (?:loop|fold)|selection (?:inside|within)|select(?:ed)? on (?:train|validation)|model selection"),
    ("multiple_testing", "Multiple-testing adjustment", r"multiple[- ]testing|bonferroni|\bholm\b|benjamini|\bfdr\b|reality check|\bspa\b|deflated|\bpbo\b|false discovery|e-?bh|selection bias|number of trials|trials? (?:count|adjust)|data[- ]snooping|snooping"),
    ("costs", "Transaction costs", r"\bcosts?\b|slippage|\bfees?\b|commission|spread|market impact|turnover|net of|after[- ]cost|financing|borrow"),
    ("liquidity", "Liquidity constraints", r"liquidity|capacity|\badv\b|participation|volume (?:cap|limit)|illiquid|short[- ]?sell|borrow|bid[- ]ask|fill rate"),
    ("benchmarks", "Benchmarks", r"benchmark|baseline|naive|buy[- ]and[- ]hold|random (?:signal|strategy|control)|null model|control (?:signal|strategy)|versus|vs\.?\b|compared? (?:with|to|against)"),
    ("robustness", "Robustness", r"robust|sensitiv|perturb|bootstrap|sub[- ]?period|stress|placebo|parameter (?:sweep|grid)|ablation|shuffle|permutation test|noise control|different seeds?"),
    ("prospective", "Prospective evaluation", r"prospective|paper[- ]trad|forward[- ]test|pre[- ]?regist|frozen (?:plan|protocol|spec)|live (?:track|record)|out[- ]of[- ]time|settled (?:rank|ic|forecast)"),
]
CATEGORY_KEYS = [k for k, _, _ in CATEGORIES]
TECHNIQUE_KEYS = [k for k, _, _ in TECHNIQUES]
EMPIRICAL_KEYS = [k for k, _, _ in EMPIRICAL]
_COMPILED = {k: re.compile(rx, R) for k, _, rx in CATEGORIES + TECHNIQUES + EMPIRICAL}


def classifier_version() -> str:
    """A short hash of every rule: the baseline stores it, and a baseline made with other rules is refused (the counts would not be comparable)."""
    h = hashlib.sha256()
    for k, _, rx in CATEGORIES + TECHNIQUES + EMPIRICAL:
        h.update(k.encode() + b"\0" + rx.encode() + b"\0")
    h.update(b"v2:raises,inf,seed,hypothesis")
    return h.hexdigest()[:12]


# ------------------------------------------------------------------------------------------------------------------------------- scanning tests
def _words(text: str) -> str:
    return re.sub(r"[_\s]+", " ", text).strip()


def _src_index() -> tuple[dict, set]:
    mods, pkgs = {}, set()
    for p in SRC.rglob("*.py"):
        rel = p.relative_to(SRC).with_suffix("")
        parts = rel.parts
        if parts[-1] == "__init__":
            pkgs.add("/".join(parts[:-1]))
            continue
        mods["/".join(parts)] = p
    return mods, pkgs


def families() -> dict[str, dict]:
    """Every top-level package of ``src`` (and the loose root modules as ``(root)``) with its modules."""
    mods, _ = _src_index()
    fam: dict[str, dict] = {}
    for m in sorted(mods):
        top = m.split("/")[0] if "/" in m else "(root)"
        if top == "__pycache__":
            continue
        fam.setdefault(top, {"modules": []})["modules"].append(m)
    for name, f in fam.items():
        f["kind"] = "infrastructure" if name in INFRASTRUCTURE or name == "(root)" else "model"
        f["empirical"] = name in EMPIRICAL_FAMILIES
    return fam


def _name_map(tree: ast.Module, mods: dict, pkgs: set) -> dict[str, tuple[str, str]]:
    """Local name -> (family, module path) for every name the file imports from ``src``."""
    out: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (node.module == "src" or node.module.startswith("src.")) and not node.level:
            base = node.module.split(".")[1:]
            for a in node.names:
                local = a.asname or a.name
                cand = "/".join(base + [a.name]) if a.name != "*" else None
                if cand and (cand in mods or cand in pkgs):                          # ``from src.x import module`` or ``from src import package``
                    top = cand.split("/")[0] if "/" in cand else (cand if cand in pkgs else "(root)")
                    out[local] = (top, cand if cand in mods else cand + "/__init__")
                elif base:
                    modpath = "/".join(base)
                    if modpath in pkgs:
                        modpath += "/__init__"
                    top = base[0]
                    out[local] = (top, modpath)
                else:
                    out[local] = ("(root)", a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("src."):
                    parts = a.name.split(".")[1:]
                    local = a.asname or "src"
                    if a.asname:
                        out[local] = (parts[0], "/".join(parts))
    return out


_REFS: dict[int, set] = {}


def _refs(node) -> set[str]:
    r = _REFS.get(id(node))
    if r is None:
        r = _REFS[id(node)] = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    return r


def _body_facts(fn, lines: list[str]) -> dict:
    src_text = "\n".join(lines[fn.lineno - 1: getattr(fn, "end_lineno", fn.lineno)])
    return {
        "raises": bool(re.search(r"pytest\.raises|assertRaises|pytest\.warns", src_text)),
        "inf": bool(re.search(r"float\(['\"]-?inf['\"]\)|\bnp\.inf\b|math\.inf|\b1e\+?(?:[89]|[1-9]\d)\b", src_text)),
        "seed": bool(re.search(r"default_rng\(|np\.random\.seed|random_state|\bseed\b", src_text)),
        "asserts": src_text.count("assert "),
    }


def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def scan_file(path: Path, mods: dict, pkgs: set) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.split("\n")
    _REFS.clear()
    names = _name_map(tree, mods, pkgs)
    file_fams = sorted({f for f, _ in names.values()})
    defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            for m in n.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.setdefault(m.name, m)

    def reach(fn, depth=2) -> set[str]:
        seen, frontier = _refs(fn) | {a.arg for a in fn.args.args}, {fn.name}
        for _ in range(depth):
            nxt = set()
            for nm in list(seen):
                d = defs.get(nm)
                if d is not None and d.name not in frontier and not d.name.startswith("test"):
                    nxt |= _refs(d) | {a.arg for a in d.args.args}
                    frontier.add(d.name)
            seen |= nxt
        return seen

    mark_hyp = bool(re.search(r"^\s*(?:from|import) hypothesis", text, re.M))
    stem = _words(path.stem[5:] if path.stem.startswith("test_") else path.stem)
    tests = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for m in node.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test"):
                    tests.append((m, node.name))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            tests.append((node, None))
    out = []
    for fn, cls in tests:
        got = {names[r] for r in reach(fn) if r in names}
        facts = _body_facts(fn, lines)
        facts["hypothesis"] = mark_hyp
        out.append({"file": _rel(path), "name": fn.name, "line": fn.lineno, "class": cls, "doc": ast.get_docstring(fn) or "", "stem": stem,
                    "families": sorted({f for f, _ in got}), "modules": sorted({m for _, m in got}), "file_families": file_fams, "facts": facts,
                    "parametrized": any("parametrize" in ast.dump(d) for d in fn.decorator_list)})
    return out


def classify(t: dict, which: str = "all") -> dict:
    """Categories, techniques and empirical requirements a test is tagged with.  The category text is the test's name, docstring and class name (the file name is added for techniques and empirical requirements); four body facts add tags: ``pytest.raises`` ->
    invalid_inputs, an infinity/NaN/1e+-NN literal -> extreme_values, a ``hypothesis`` import -> property_based."""
    own = _words(" ".join([t["name"][4:] if t["name"].startswith("test") else t["name"], t["doc"][:600], t["class"] or ""]))
    text = _words(own + " " + t["stem"])                                                       # the file's name is evidence only for techniques and empirical requirements, not for the 15 categories
    cats = {k for k in CATEGORY_KEYS if _COMPILED[k].search(own)}
    techs = {k for k in TECHNIQUE_KEYS if _COMPILED[k].search(text)}
    emp = {k for k in EMPIRICAL_KEYS if _COMPILED[k].search(text)}
    f = t["facts"]
    if f["raises"]:
        cats.add("invalid_inputs")
    if f["inf"]:
        cats.add("extreme_values")
    if f["hypothesis"]:
        techs.add("property_based")
    return {"categories": sorted(cats), "techniques": sorted(techs), "empirical": sorted(emp)}


#: progress of the scan in progress (read by the API while it runs in a background thread; plain integers, safe to read without a lock)
PROGRESS: dict = {"state": "idle", "files_done": 0, "files_total": 0, "tests_found": 0, "started": None}


@functools.lru_cache(maxsize=2)
def _scan(signature: tuple) -> tuple[dict, ...]:
    mods, pkgs = _src_index()
    out = []
    files = sorted(TESTS.glob("test_*.py"))
    PROGRESS.update({"state": "scanning", "files_done": 0, "files_total": len(files), "tests_found": 0, "started": time.time()})
    for i, p in enumerate(files, 1):
        for t in scan_file(p, mods, pkgs):
            t.update(classify(t))
            out.append(t)
        PROGRESS.update({"files_done": i, "tests_found": len(out)})
    PROGRESS["state"] = "done"
    return tuple(out)


def _signature() -> tuple:
    st = [(p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(TESTS.glob("test_*.py"))]
    return (len(st), hashlib.sha1(repr(st).encode()).hexdigest(), classifier_version())


_LAST: list = [None]


def scan() -> tuple[dict, ...]:
    sig = _signature()
    out = _scan(sig)
    _LAST[0] = sig
    return out


def is_cached() -> bool:
    """True when a scan of the current files (and rules) is already in memory, so the next ``scan()`` is instant."""
    return _LAST[0] == _signature() and _scan.cache_info().currsize > 0


# ---------------------------------------------------------------------------------------------------------------------------------- tracker
def tracker_by_family() -> dict[str, dict]:
    if not TRACKER.is_file():
        return {}
    out: dict[str, dict] = {}
    with TRACKER.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            fams = {m.group(1) for m in re.finditer(r"src/([a-z_0-9]+)/", row.get("files", ""))}
            for fam in fams:
                d = out.setdefault(fam, {"rows": 0, "status": {}, "layers": {k: {"yes": 0, "n/a": 0, "no": 0} for k in ("backend", "api", "ui", "unit_test", "integration_test", "numerical", "empirical", "docs")}})
                d["rows"] += 1
                d["status"][row["status"]] = d["status"].get(row["status"], 0) + 1
                for k in d["layers"]:
                    v = (row.get(k) or "no").strip().lower()
                    d["layers"][k]["yes" if v.startswith("yes") else "n/a" if v.startswith("n/a") else "no"] += 1
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ matrix
def _empty(keys) -> dict:
    return {k: 0 for k in keys}


def matrix() -> dict:
    """The coverage matrices.  ``direct`` counts attribute a test to a family only when the test reaches a name imported from it; ``file_level`` counts the tests of files that import the family
    without that test reaching it (reported, never added)."""
    tests = scan()
    fams = families()
    trk = tracker_by_family()
    rows = {}
    for name, info in fams.items():
        rows[name] = {"family": name, "kind": info["kind"], "empirical_family": info["empirical"], "modules": len(info["modules"]), "tests_direct": 0, "tests_file_level_only": 0,
                      "test_files": set(), "categories": _empty(CATEGORY_KEYS), "techniques": _empty(TECHNIQUE_KEYS), "empirical": _empty(EMPIRICAL_KEYS), "untagged_direct_tests": 0,
                      "module_tests": {}}
    for t in tests:
        direct = [f for f in t["families"] if f in rows]
        for f in direct:
            r = rows[f]
            r["tests_direct"] += 1
            r["test_files"].add(t["file"])
            for k in t["categories"]:
                r["categories"][k] += 1
            for k in t["techniques"]:
                r["techniques"][k] += 1
            for k in t["empirical"]:
                r["empirical"][k] += 1
            if not t["categories"]:
                r["untagged_direct_tests"] += 1
        for f in t["file_families"]:
            if f in rows and f not in direct:
                rows[f]["tests_file_level_only"] += 1
        for m in t["modules"]:
            fam = m.split("/")[0] if "/" in m else "(root)"
            if fam in rows:
                rows[fam]["module_tests"][m] = rows[fam]["module_tests"].get(m, 0) + 1
    out = []
    for name in sorted(rows):
        r = rows[name]
        r["test_files"] = len(r["test_files"])
        mods = fams[name]["modules"]
        r["modules_without_direct_test"] = [m for m in mods if m not in r["module_tests"] and m + "/__init__" not in r["module_tests"]]
        r["module_tests"] = dict(sorted(r["module_tests"].items()))
        r["categories_with_a_tagged_test"] = sum(1 for v in r["categories"].values() if v)
        r["category_gaps"] = [k for k, v in r["categories"].items() if not v]
        r["tracker"] = trk.get(name) or {"rows": 0, "status": {}, "layers": None}
        r["tracker_verified_rows"] = r["tracker"]["status"].get("Verified", 0)
        out.append(r)
    model = [r for r in out if r["kind"] == "model"]
    totals = {"tests_scanned": len(tests), "test_files": len({t["file"] for t in tests}), "families": len(out), "model_families": len(model),
              "model_families_with_no_direct_test": [r["family"] for r in model if r["tests_direct"] == 0],
              "model_cells_total": len(model) * len(CATEGORY_KEYS), "model_cells_with_a_tagged_test": sum(r["categories_with_a_tagged_test"] for r in model),
              "model_cells_thin": sum(1 for r in model for v in r["categories"].values() if 1 <= v <= 2), "model_cells_supported": sum(1 for r in model for v in r["categories"].values() if v >= 3),
              "tests_with_no_category_tag": sum(1 for t in tests if not t["categories"]), "tests_with_any_family": sum(1 for t in tests if any(f in rows for f in t["families"])),                       # a test that reaches only a name that is no listed family (src/cli.py) is not counted
              "property_based_tests": sum(1 for t in tests if "property_based" in t["techniques"] and t["facts"]["hypothesis"]),
              "classifier_version": classifier_version()}
    return {"categories": [{"key": k, "label": lab} for k, lab, _ in CATEGORIES], "techniques": [{"key": k, "label": lab} for k, lab, _ in TECHNIQUES],
            "empirical_requirements": [{"key": k, "label": lab} for k, lab, _ in EMPIRICAL], "families": out, "totals": totals,
            "reading": "A count is the number of tests whose own name, docstring or class matches the category's rules and which reach the family.  It is approximate in both directions: some tagged "
                       "tests do not check the thing (the tag's measured precision is in the report), and many tests that do are not tagged (recall is poor).  A cell with 1-2 tagged tests can consist "
                       "of false positives only: read it as 'a hint', not as coverage.  A gap means no such test was found by the rules.  Counts say nothing about adequacy.  Only independent "
                       "verification recorded in the tracker makes a family verified."}


def family_detail(name: str) -> dict | None:
    m = {r["family"]: r for r in matrix()["families"]}
    if name not in m:
        return None
    r = dict(m[name])
    tests = [t for t in scan() if name in t["families"]]
    r["examples"] = {k: [{"file": t["file"], "name": t["name"], "line": t["line"]} for t in tests if k in t["categories"]][:5] for k in CATEGORY_KEYS}
    return r


# ------------------------------------------------------------------------------------------------------------------------------- regression
#: totals whose FALL is a regression (the other totals in a snapshot are descriptive: they feed the documentation and may move either way)
REGRESSION_TOTALS = ("tests_scanned", "test_files", "model_cells_with_a_tagged_test", "tests_with_any_family")
TAG_KEYS = CATEGORY_KEYS + TECHNIQUE_KEYS + EMPIRICAL_KEYS


def snapshot() -> dict:
    mx = matrix()
    t = mx["totals"]
    keep = REGRESSION_TOTALS + ("tests_with_no_category_tag", "property_based_tests", "model_cells_total", "model_cells_thin", "model_cells_supported", "families", "model_families")
    return {"classifier_version": classifier_version(), "totals": {k: t[k] for k in keep}, "family_kinds": {r["family"]: r["kind"] for r in mx["families"]},
            "families": {r["family"]: {"tests_direct": r["tests_direct"], "categories": r["categories"], "techniques": r["techniques"], "empirical": r["empirical"],
                                       "modules_without_direct_test": len(r["modules_without_direct_test"])} for r in mx["families"]}}


def snapshot_tests() -> dict:
    """Per-test detail kept beside the baseline so that a drop can be traced to the tests that caused it: ``{"families": [...], "tags": [...], "tests": {"<file>::<name>": [[family index, ...], tag bit mask]}}``."""
    fams = sorted(families())
    idx = {f: i for i, f in enumerate(fams)}
    out = {}
    for t in scan():
        mask = 0
        for j, tag in enumerate(TAG_KEYS):
            if tag in t["categories"] or tag in t["techniques"] or tag in t["empirical"]:
                mask |= 1 << j
        out[f"{t['file']}::{t['name']}"] = [sorted(idx[f] for f in t["families"] if f in idx), mask]
    return {"families": fams, "tags": TAG_KEYS, "tests": out}


def _causes(fam: str, tag: str | None, base_tests: dict, cur_tests: dict, limit: int = 5) -> list[str]:
    """Tests that carried ``tag`` (or any test, when ``tag`` is None) for ``fam`` in the baseline and no longer do.  A test that disappeared but whose file gained a test with the same family and tags is a
    rename that kept its category: it is not a cause."""
    if not base_tests or not cur_tests or fam not in base_tests["families"] or base_tests["tags"] != cur_tests["tags"]:
        return []
    bi = base_tests["families"].index(fam)
    ci = cur_tests["families"].index(fam) if fam in cur_tests["families"] else -1
    bit = 1 << base_tests["tags"].index(tag) if tag else 0
    new = {k: v for k, v in cur_tests["tests"].items() if k not in base_tests["tests"]}
    out = []
    for key, (fams, mask) in base_tests["tests"].items():
        if bi not in fams or (bit and not mask & bit):
            continue
        now = cur_tests["tests"].get(key)
        if now is None:
            f = key.split("::")[0]
            if any(k.startswith(f + "::") and ci in v[0] and (not bit or v[1] & bit) for k, v in new.items()):
                continue                                                                          # renamed (or replaced) inside the same file with the same family and tag
            out.append(f"{key} (not found: removed or renamed)")
        elif ci not in now[0]:
            out.append(f"{key} (no longer reaches {fam})")
        elif bit and not now[1] & bit:
            out.append(f"{key} (tag lost: its name or docstring changed)")
    return out[:limit]


def check_regressions(baseline: dict, current: dict, base_tests: dict | None = None, cur_tests: dict | None = None) -> dict:
    """Compare a fresh snapshot with a baseline.  Failures: a family or count that fell, a family that vanished, a baseline made with other classifier rules.  ``modules_without_direct_test``
    failing means it *grew*.  Improvements are listed; they never fail.  With the per-test details (``snapshot_tests``) of both sides, each failure names up to five tests that caused it."""
    fails, gains = [], []
    if baseline.get("classifier_version") != current["classifier_version"]:
        return {"ok": False, "failures": [f"the baseline was made with classifier {baseline.get('classifier_version')} but the rules are now {current['classifier_version']}: regenerate it with --update-baseline and review the diff"], "improvements": []}

    def why(fam, tag):
        c = _causes(fam, tag, base_tests, cur_tests)
        return " [caused by: " + "; ".join(c) + "]" if c else ""

    for k in REGRESSION_TOTALS:
        v = baseline["totals"].get(k)
        c = current["totals"].get(k, 0)
        if v is not None and c != v:
            (fails if c < v else gains).append(f"total {k}: {v} -> {c}")
    for fam, b in baseline["families"].items():
        c = current["families"].get(fam)
        if c is None:
            fails.append(f"family {fam} has no tests or source any more")
            continue
        if c["tests_direct"] != b["tests_direct"]:
            (fails if c["tests_direct"] < b["tests_direct"] else gains).append(f"{fam}: direct tests {b['tests_direct']} -> {c['tests_direct']}" + (why(fam, None) if c["tests_direct"] < b["tests_direct"] else ""))
        for group in ("categories", "techniques", "empirical"):
            for k, v in b[group].items():
                n = c[group].get(k, 0)
                if n < v:
                    fails.append(f"{fam}.{group}.{k}: {v} -> {n}" + why(fam, k))
                elif n > v:
                    gains.append(f"{fam}.{group}.{k}: {v} -> {n}")
        if c["modules_without_direct_test"] > b["modules_without_direct_test"]:
            fails.append(f"{fam}: modules without a direct test {b['modules_without_direct_test']} -> {c['modules_without_direct_test']} (a module was added, or the only test that reached one was removed)")
    for fam in current["families"]:
        if fam not in baseline["families"]:
            gains.append(f"new family {fam}")
    return {"ok": not fails, "failures": fails, "improvements": gains}


def tests_path_for(baseline_path: Path = BASELINE) -> Path:
    return Path(baseline_path).with_suffix(".tests.json.gz")


def save_baseline_tests(path: Path, detail: dict) -> None:
    import gzip

    path.write_bytes(gzip.compress(json.dumps(detail, separators=(",", ":"), sort_keys=True).encode(), mtime=0))


def load_baseline_tests(path: Path) -> dict | None:
    import gzip

    try:
        return json.loads(gzip.decompress(path.read_bytes()))
    except (OSError, ValueError, EOFError):
        return None


def load_baseline(path: Path = BASELINE) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------------------------------------ validation
def evaluate(labels: dict[str, dict]) -> dict:
    """Precision of the tags on hand-judged tests.  ``labels``: ``{"<file>::<name>": {"categories": {key: bool}, "techniques": {...}, "empirical": {...}}}`` where the booleans are the human
    judgement of "does this test check this thing" for tags the classifier produced (and, for a recall sample, ``missed`` lists extra true tags)."""
    by = {f"{t['file']}::{t['name']}": t for t in scan()}
    res = {}
    for group in ("categories", "techniques", "empirical"):
        per: dict[str, dict] = {}
        for key, lab in labels.items():
            t = by.get(key)
            if t is None:
                continue
            for tag, truth in (lab.get(group) or {}).items():
                d = per.setdefault(tag, {"judged": 0, "correct": 0})
                if tag in t[group]:
                    d["judged"] += 1
                    d["correct"] += int(bool(truth))
        j, c = sum(d["judged"] for d in per.values()), sum(d["correct"] for d in per.values())
        res[group] = {"judged": j, "correct": c, "precision": round(c / j, 4) if j else None, "per_tag": {k: {**d, "precision": round(d["correct"] / d["judged"], 3) if d["judged"] else None} for k, d in sorted(per.items())}}
    missing = [k for k in labels if k not in by]
    return {**res, "labels_not_found": missing}


def evaluate_recall(truth: dict[str, list[str]]) -> dict:
    """Recall of the 15 category tags on a uniform random sample: ``truth`` maps ``<file>::<name>`` to the categories a reader says the test checks."""
    by = {f"{t['file']}::{t['name']}": t for t in scan()}
    tp = fn = fp = 0
    for key, cats in truth.items():
        tags, true = set(by[key]["categories"]), set(cats)
        tp, fn, fp = tp + len(tags & true), fn + len(true - tags), fp + len(tags - true)
    return {"true_tags": tp + fn, "found": tp, "missed": fn, "extra_tags_not_in_truth": fp, "recall": round(tp / (tp + fn), 4) if tp + fn else None, "tests": len(truth)}
