"""The Quantitative Research Observatory (MASTER_SPEC section 20): a structured, queryable per-paper registry built **from** ``RESEARCH_REGISTRY.md``.

One source of truth.  ``RESEARCH_REGISTRY.md`` (the table rows every workstream appended) is parsed here into records; nothing is stored twice and nothing is invented.  A field the registry
(or the repository) does not state is returned as ``not_recorded`` and the page prints it as NOT RECORDED.  The module never fetches anything from the network.

Record = one registry row.  Some rows bundle several references (``bundled_references`` > 1); the count is a heuristic (``count_papers``: citations at top-level separators and distinct citation years; a DOI and an arXiv number of one paper count once), reported, never used to split a row.

Fields (the 20 of MASTER_SPEC 20): bibliographic information, DOI or verified source, hypothesis, mathematical formulation, assumptions, dataset requirements, original sample period, original
benchmark, original reported results, replication methodology, replication results, reproducibility status, deviations, statistical evidence, transaction-cost assumptions, economic significance,
limitations, implementation files, tests, integration opportunities.  Each is ``{"status": recorded | partial | not_recorded, "value": ..., "source": ...}``.

* The registry's columns give: reference, hypothesis/result used, implementation, tests, reproducibility, deviations and limits (one column for both), verification status.
* A row may also carry labelled facts inside any cell as ``[[Label: text]]`` (labels: ``Original sample``, ``Original benchmark``, ``Reported results``, ``Transaction costs``, ``Economic
  significance``, ``Statistical evidence``, ``Dataset requirements``, ``Assumptions``, ``Formulation``, ``Integration``).  Only facts actually read in a source (and the source named in the row) go there.
* ``partial`` means a heuristic found something related (a formula-like statement in the one-line hypothesis, an assumption in the limits column, an implementation token that does not
  resolve to one file); the text is shown with that label, not as a complete record.

Derived labels (rule-based; the rules are in this file, their precision against a hand-labelled sample is in ``tests/fixtures/observatory_labels.json`` and ``tests/test_observatory.py``):

* ``reading_depth``: ``read_in_full`` (a row says so explicitly), ``read_in_part`` (a row says which parts of the text were read), ``abstract_only``, ``bibliographic_only`` (record verified, nothing of
  the text read), ``not_read`` (named from memory / not verified), ``mixed`` (a bundled row with both kinds of claim), ``not_recorded``.
* ``publication_status``: ``peer_reviewed`` | ``preprint_or_working_paper`` | ``book_or_classical`` | ``unknown``; ``maturity``: ``established`` (peer reviewed or a classical book/paper whose record
  was verified) or ``preliminary`` (preprint, working paper, unknown venue, or a record not verified).  This is a statement about the *record*, never about whether the result is true.
* ``replication_status``: ``replicated`` (published numbers reproduced), ``not_replicated`` (implemented from the formulas; no published number reproduced), ``not_implemented``, ``not_recorded``.

Tracker links come from ``tracking/requirements.csv`` (column ``references``); the status shown is the *implementing requirement's* status, not a statement about the paper.
"""

from __future__ import annotations

import csv
import functools
import glob
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "RESEARCH_REGISTRY.md"
TRACKER = ROOT / "tracking" / "requirements.csv"
NOT_RECORDED = "NOT RECORDED"

FIELDS = [
    ("bibliographic_information", "Bibliographic information"), ("doi_or_verified_source", "DOI or verified source"), ("hypothesis", "Hypothesis"),
    ("mathematical_formulation", "Mathematical formulation"), ("assumptions", "Assumptions"), ("dataset_requirements", "Dataset requirements"),
    ("original_sample_period", "Original sample period"), ("original_benchmark", "Original benchmark"), ("original_reported_results", "Original reported results"),
    ("replication_methodology", "Replication methodology"), ("replication_results", "Replication results"), ("reproducibility_status", "Reproducibility status"),
    ("deviations", "Deviations"), ("statistical_evidence", "Statistical evidence"), ("transaction_cost_assumptions", "Transaction-cost assumptions"),
    ("economic_significance", "Economic significance"), ("limitations", "Limitations"), ("implementation_files", "Implementation files"), ("tests", "Tests"),
    ("integration_opportunities", "Integration opportunities"),
]
FIELD_KEYS = [k for k, _ in FIELDS]
LABELS = {"original sample": "original_sample_period", "original benchmark": "original_benchmark", "reported results": "original_reported_results", "transaction costs": "transaction_cost_assumptions",
          "economic significance": "economic_significance", "statistical evidence": "statistical_evidence", "dataset requirements": "dataset_requirements", "assumptions": "assumptions",
          "formulation": "mathematical_formulation", "integration": "integration_opportunities"}
READING = ("read_in_full", "read_in_part", "abstract_only", "bibliographic_only", "not_read", "mixed", "not_recorded")
PUBLICATION = ("peer_reviewed", "preprint_or_working_paper", "book_or_classical", "unknown")
MATURITY = ("established", "preliminary")
REPLICATION = ("replicated", "not_replicated", "not_implemented", "not_recorded")

#: registry heading -> MASTER_SPEC sections (a regex on the heading is tried first; these cover headings that name no section)
HEADING_SECTIONS = [("sequential statistical evidence", [6]), ("Research data layer", [5]), ("Covariance and dependence", [8]), ("Bayesian changepoints", [9]), ("Hawkes", [11]),
                    ("Research Observatory", [20])]

#: topic -> regex on reference + hypothesis + implementation text (a record can carry several topics)
TOPICS = {
    "sequential inference": r"e-process|e-value|confidence sequence|anytime|sequential|Ville|SPRT|e-BH|e-LOND|online (?:rules|control|multiple)|false discovery|FDR|multiple testing|Reality Check",
    "covariance and dependence": r"covariance|shrinkage|correlation matri|random matri|POET|Marchenko|copula|realised kernel|graphical lasso|Tyler",
    "changepoints and regimes": r"change ?point|BOCPD|regime|Markov-switching|hidden Markov|structural change|CUSUM|particle filter",
    "Hawkes and microstructure": r"Hawkes|point process|microstructure|limit order|lead-lag|order book|Almgren|market impact|market making",
    "distributional forecasting": r"CRPS|scoring rule|conformal|quantile|density forecast|PIT|probabilistic forecast|calibrat",
    "statistical arbitrage and networks": r"statistical arbitrage|Avellaneda|network|graph|PageRank|cointegration|residual",
    "systemic risk and liquidity": r"systemic|SRISK|fire[- ]sale|forced sell|contagion|CoVaR|leverage|liquidity spiral|vulnerable bank",
    "options and volatility": r"volatility|option|SVI|Heston|Dupire|hedg|Greeks|implied|rough",
    "robust portfolio construction": r"portfolio|robust|CVaR|drawdown|risk parity|Black.Litterman|Bayes-Stein|mean-variance|HRP|Wasserstein|Markowitz",
    "machine learning and replication": r"machine learning|replicat|neural|boosting|ensemble|deep|conformal|stability selection|domain adaptation|anomal",
    "execution and backtesting": r"execution|slippage|backtest|transaction cost|implementation shortfall|Sharpe|deflated",
    "fundamentals and accounting": r"accrual|earnings|Beneish|Piotroski|10-K|fundamental|profitab|Benford",
    "mathematical library": r"signature|optimal transport|extreme|tail dependence|information theory|causal|fractional|Wasserstein|kernel|Koopman|mean-field",
    "data and conventions": r"delisting|survivorship|total-return|adjust",
}
#: the spec's priority list: id, label, regexes any of which on the reference/hypothesis/implementation text of a row counts as a *topical* match (never an exact-paper claim)
PRIORITY = [
    ("dynamic_residual_network_stat_arb", "Dynamic residual network statistical arbitrage", [r"statistical arbitrage", r"PCA[- ]residual", r"time-varying graphical lasso", r"Graph-Informed Deep Factor"]),
    ("factor_adjusted_hawkes", "Common-factor-adjusted Hawkes processes", [r"Common Signals, Spurious", r"Hawkes processes in finance", r"Cox-immigration|observed-factor"]),
    ("sequential_inference", "Sequential inference", [r"e-process", r"confidence sequence", r"anytime-valid", r"Game-theoretic statistics"]),
    ("e_backtesting_es", "E-backtesting of Expected Shortfall", [r"E-backtesting"]),
    ("eigenvector_regularised_covariance", "Eigenvector-regularised covariance", [r"nonlinear shrinkage", r"rotationally invariant|Cleaning large correlation", r"principal orthogonal complements", r"Marchenko"]),
    ("bocpd", "Bayesian online changepoint detection", [r"Bayesian online changepoint"]),
    ("distributional_alpha_forecasting", "Distributional alpha forecasting", [r"proper scoring rules", r"Conformal|conformal", r"NGBoost", r"CRPS"]),
    ("rl_delta_vega_hedging", "Reinforcement learning for delta-vega hedging", [r"reinforcement learning", r"Deep hedging", r"Delta-Vega"]),
    ("liquidity_forced_selling", "Liquidity-driven forced selling", [r"Vulnerable banks", r"fire[- ]sale", r"forced sell"]),
    ("rough_volatility", "Rough volatility", [r"[Rr]ough volatility", r"Volatility is rough"]),
    ("robust_portfolio_construction", "Robust portfolio construction", [r"Robust portfolio selection", r"distributionally robust", r"Wasserstein"]),
    ("financial_ml_replication", "Financial machine-learning replication", [r"Empirical Asset Pricing via Machine Learning", r"Replicating Anomalies", r"Virtue of Complexity", r"Lopez de Prado.*(?:backtest|overfit)"]),
]
#: the spec's foundational authors: id, label, regex applied to the *reference column* only (so a surname inside another author's title does not count)
FOUNDATIONAL = [
    ("ramdas", "Ramdas et al.", r"Ramdas, A"), ("adams_mackay", "Adams and MacKay", r"Adams, R\. ?P\."), ("ledoit_wolf", "Ledoit and Wolf", r"Ledoit, O"),
    ("fan", "Fan et al.", r"Fan, J"), ("avellaneda_lee", "Avellaneda and Lee", r"Avellaneda, M\.? and Lee|Avellaneda and Lee"), ("bacry", "Bacry et al.", r"Bacry, E"),
    ("gatheral", "Gatheral et al.", r"Gatheral"), ("buehler", "Buehler et al.", r"Buehler, H"), ("greenwood", "Greenwood et al.", r"Greenwood, R"),
    ("gibbs_candes", "Gibbs and Candès", r"Gibbs, I"), ("gneiting_raftery", "Gneiting and Raftery", r"Gneiting, T\.? and Raftery|Gneiting and Raftery"),
    ("chernozhukov", "Chernozhukov et al.", r"Chernozhukov, V"),
]

_DOI = re.compile(r"\b(?:doi|DOI)[: ]\s*(10\.\d{4,9}/[^\s,;)`]+)")
_ARXIV = re.compile(r"arXiv[: ]\s*(\d{4}\.\d{4,5}|[a-z\-]+/\d{7})")
_YEAR = re.compile(r"\b(1[6-9]\d\d|20[0-3]\d)\b")
_TICKS = re.compile(r"`([^`]+)`")
_LABELLED = re.compile(r"\[\[([A-Za-z ]+): ((?:[^\]]|\](?!\]))*)\]\]")
_ROW_ID = re.compile(r"^[A-Z]{1,3}\d{1,3}$")


# ---------------------------------------------------------------------------------------------------------------------------------------- parsing
def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split(" | ")]


def _role(header: str) -> str | None:
    h = header.lower()
    if h in ("#", "id"):
        return "id"
    if h.startswith("reference"):
        return "reference"
    if h.startswith("hypothesis") or h == "used for":
        return "hypothesis"
    if h.startswith("implementation") or h == "methods using it":
        return "implementation"
    if h == "tests":
        return "tests"
    if h.startswith("reproducibility"):
        return "reproducibility"
    if h.startswith("deviations") or h == "notes":
        return "deviations"
    if h in ("status", "verification status"):
        return "status"
    return None


@functools.lru_cache(maxsize=4)
def _parse_registry_text(text: str) -> tuple[dict, ...]:
    rows, group, roles, line_no = [], None, None, 0
    for line in text.split("\n"):
        line_no += 1
        if line.startswith("## "):
            group, roles = line[3:].strip(), None
            continue
        if not line.startswith("|"):
            continue
        cells = _split_row(line)
        if cells and cells[0].lower() in ("#", "id"):
            roles = [_role(c) for c in cells]
            continue
        if not roles or set(line.replace("|", "").strip()) <= set("-: "):
            continue
        if not _ROW_ID.match(cells[0]) or len(cells) != len(roles):
            continue                                                                 # a malformed line is skipped here and reported by ``integrity`` (counted, not hidden)
        row = {"line": line_no, "group": group}
        for role, cell in zip(roles, cells):
            if role:
                row[role] = cell
        rows.append(row)
    return tuple(rows)


def _malformed_lines(text: str) -> list[int]:
    bad, roles, n = [], None, 0
    for line in text.split("\n"):
        n += 1
        if line.startswith("## "):
            roles = None
        elif line.startswith("|"):
            cells = _split_row(line)
            if cells and cells[0].lower() in ("#", "id"):
                roles = cells
            elif roles and not set(line.replace("|", "").strip()) <= set("-: ") and (not _ROW_ID.match(cells[0]) or len(cells) != len(roles)):
                bad.append(n)
    return bad


# ----------------------------------------------------------------------------------------------------------------------------------- classifiers
_NOT_READ = re.compile(r"NOT\*{0,2} verified|not\*{0,2} verified|from memory|named from memory|not re-verified|neither re-verified|\*\*not\*\* re-verified|NOT\*{0,2} re-verified|not verified|search refused", re.I)
_PAREN_YEAR = re.compile(r"\((1[89]\d\d|20[0-3]\d)(?=[;,)])")
_VENUE_YEAR = re.compile(r"\b(?:ICLR|ICML|NeurIPS|NIPS|AISTATS|KDD|AAAI|ALT|COLT|IJCAI|CVPR|ECML) (1[89]\d\d|20[0-3]\d)\b|\(published (1[89]\d\d|20[0-3]\d)\)|\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\. (1[89]\d\d|20[0-3]\d)\b")
_SECONDARY = re.compile(r"corrigendum|erratum|working paper|NBER|discussion paper|preprint|SSRN|arXiv|technical report|WP \d", re.I)
_ARXIV_NEW = re.compile(r"arXiv[: ]\s*(\d{2})(\d{2})\.\d{4,5}")
_MONTH_YEAR = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec) (1[89]\d\d|20[0-3]\d)\b")


def parse_year(reference: str) -> tuple[int | None, str | None]:
    """The publication year of the *first* citation in a reference cell, from recognised citation positions only, or ``(None, reason)``.

    Recognised: a parenthesised year ``(2004)`` (the first one; a later one counts as a second reference unless it follows a corrigendum, working-paper, NBER, arXiv or similar mention), a
    conference year, else ``Month YYYY``.  An arXiv identifier is NOT turned into a year (the posting year is not the publication year, and the registry does not state it).  Several different primary years (a bundled row) give ``None``: the row has no single year.
    Page numbers and other four-digit numbers are never read as years."""
    years = _primary_years(reference)
    if len(set(years)) > 1:
        return None, "several references with different years in one row"
    if years:
        return years[0], None
    mm = _MONTH_YEAR.findall(reference)
    if len(set(mm)) == 1:
        return int(mm[0]), None
    return None, "no year at a recognised citation position"


_TAIL_YEAR = re.compile(r", (1[89]\d\d|20[0-3]\d)\)")
_CITE_FEATURE = re.compile(r"\b(?:1[89]\d\d|20[0-3]\d)\b|doi[: ]|arXiv[: ]|\b[A-Z][A-Za-z\-']+, [A-Z]\.")
_SECONDARY_START = re.compile(r"\s*(?:corrigendum|erratum|working paper|NBER|arXiv|HAL|SSRN|see also|also|published)\b", re.I)


def count_papers(reference: str) -> int:
    """How many distinct papers a reference cell cites.  A DOI and the arXiv number of the same paper are one paper: identifiers are never counted.  Counted: citations separated by a top-level
    semicolon (not inside parentheses) that carry a year, identifier or author, and distinct years at citation positions (parenthesised, conference year, or the year closing a parenthesis as in
    ``(JRSS B 57(1), 1995)``), leaving out a year that follows a corrigendum, working-paper, NBER or arXiv mention of the same citation."""
    segs, depth, cur = [], 0, []
    for ch in reference:
        depth += ch in "(["
        depth = max(0, depth - (ch in ")]"))
        if ch == ";" and depth == 0:
            segs.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    segs.append("".join(cur))
    n_seg = sum(1 for sg in segs if re.match(r"\s*[A-Z0-9\"*]", sg) and not _SECONDARY_START.match(sg) and _CITE_FEATURE.search(sg))
    marks = sorted([(m.start(), int(m.group(1))) for m in _PAREN_YEAR.finditer(reference)] + [(m.start(), int(m.group(1))) for m in _TAIL_YEAR.finditer(reference)]
                   + [(m.start(), int(next(g for g in m.groups() if g))) for m in _VENUE_YEAR.finditer(reference)])
    years, prev = set(), 0
    for pos, y in marks:
        if not _SECONDARY.search(reference[max(prev, reference.rfind(";", 0, pos)): pos]):
            years.add(y)
        prev = pos
    return max(1, n_seg, len(years))


def _primary_years(reference: str) -> list[int]:
    """Years at recognised citation positions, in the order they appear: a parenthesised year, a conference-year (``ICLR 2017``), ``(published 1995)``, ``Nov. 1990``.  A parenthesised year that follows a
    corrigendum, working-paper, NBER, arXiv or similar mention inside the same citation (no ``;`` between) is secondary and is not counted."""
    marks = [(m.start(), int(m.group(1)), "paren") for m in _PAREN_YEAR.finditer(reference)]
    for m in _VENUE_YEAR.finditer(reference):
        marks.append((m.start(), int(next(g for g in m.groups() if g)), "venue"))
    marks.sort()
    out: list[tuple[int, int]] = []
    for pos, year, kind in marks:
        if out:
            cut = max(reference.rfind(";", 0, pos), 0)
            ctx = reference[cut:pos]
            if kind == "paren" and (";" not in ctx or _SECONDARY.search(ctx)):
                continue
            if kind == "venue" and ";" not in ctx:
                continue
        out.append((year, pos))
    return [y for y, _ in out]


_QUALIFIER = re.compile(r"volume|issue|pages?\b|numbers?\b|month|DOI|details|formula|end page|theorem", re.I)     # "volume and pages NOT verified" qualifies a detail of a verified record, not the record
_IN_FULL = re.compile(r"(?<!not )(?<!not re-)(?<!re-)\bread in full|(?<!no )(?<!not )\bfull text (?:was )?read\b|\bread the full text", re.I)
_IN_PART = re.compile(r"read in the (?:published|ESRB|CREATES|arXiv|working|text)|arXiv text read|\*\*arXiv text read\*\*|confirmed from the text of|PDF\b.{0,40}\bread|read in the .{0,30}PDF|formulas?(?:(?!\bnot\b)[^|]){0,120}\bread in\b|(?:working[- ]paper|published|arXiv|journal|paper's|PDF) text read\b|\btext read:", re.I)
_NEGATED_READ = re.compile(r"\b(?:not|never|no)\b[^.;|]{0,30}$", re.I)
_ABSTRACT = re.compile(r"abstract", re.I)
_ABSTRACT_NEG = re.compile(r"abstract not|no abstract", re.I)
_BIBLIO = re.compile(r"record verified|bibliographic|verified by|verified through|verified against|\(verified|; verified|verified\)|verified;|title, authors|records? (?:and|verified)|confirmed by search|(?<!not )(?<!NOT )(?<!\*\* )(?<!re-)(?<!un)\bverified\b|\brecords? (?:and [a-z ]{1,30} )?by (?:web )?search|\brecord seen", re.I)


def classify_reading(text: str, bundled: bool = True) -> str:
    """The deepest reading the row claims, or ``mixed`` when it also names references that were not verified.  Rule-based; see the module docstring."""
    claims = set()
    if _IN_FULL.search(text):
        claims.add("read_in_full")
    if any(not _NEGATED_READ.search(text[max(0, m.start() - 40): m.start()]) for m in _IN_PART.finditer(text)):
        claims.add("read_in_part")
    if _ABSTRACT.search(text) and not _ABSTRACT_NEG.search(text):
        claims.add("abstract_only")
    if _BIBLIO.search(text):
        claims.add("bibliographic_only")
    weak = any(not _QUALIFIER.search(text[max(0, m.start() - 60): m.start()]) for m in _NOT_READ.finditer(text))
    if not bundled and claims:
        weak = False                                                                       # one reference with a positive claim: a "not verified" elsewhere in the row is about something else (a constant, a later extension)
    for level in ("read_in_full", "read_in_part", "abstract_only", "bibliographic_only"):
        if level in claims:
            return "mixed" if weak else level
    return "not_read" if weak else "not_recorded"


_PEER = re.compile(r"\*[^*]*(?:Journal|Annals|Econometrica|Review|Quantitative Finance|JASA|JRSS|JBES|Biometrika|Proceedings|Management Science|Operations Research|Statistical Science|Technometrics|Bernoulli|Physics Reports|"
                   r"Neural Computation|PNAS|Mathematical Programming|Statistica Sinica|Finance and Stochastics|Mathematical Finance|Econometrics Journal|Biostatistics|SIAM|Machine Learning|Artificial Intelligence|"
                   r"Transactions|Letters|Markets|Mathematics of Operations)[^*]*\*"
                   r"|NeurIPS|NIPS \d|ICML|ICLR|AISTATS|KDD|AAAI|IEEE|Journal of|J\. (?:Financial|Business|Econom|Royal|Multivariate|Portfolio|Accounting|Finance|Computational|Applied|Empirical|Risk|Comput|Monetary|Banking|Fixed|Forecasting|Derivatives|Mach)|"
                   r"Annals of|Econometrica|Quantitative Finance|JASA|JRSS|JBES|Biometrika|Statistica Sinica|Bernoulli|Technometrics|Quarterly Journal|QJRMS|Mat\. Sbornik|Math\. USSR|Monthly Weather|"
                   r"Accounting Review|Financial Analysts|Management Science|Operations Research|Review of Financial Studies|Physics Reports|Neural Computation|PNAS|Econometrics Journal|Statistical Science|Biostatistics|"
                   r"Scandinavian|Mathematical Programming|Mathematics of Operations|Artificial Intelligence|Finance and Stochastics|Mathematical Finance|Computational Statistics|Machine Learning \d|"
                   r"Journal of Risk|The Journal of|Journal\b|\bProc\.|Symposium|Conference|Advances in Mathematics|Physical Review|\bPhys\. Rev\.|IEE Proceedings")
_PREPRINT = re.compile(r"arXiv|SSRN|working[- ]paper|technical report|NBER|discussion paper|preprint|\bWP \d", re.I)
_BOOK = re.compile(r"\bbook\b|Springer|Wiley|\bOUP\b|Oxford Handbook|Princeton|Cambridge|MIT Press|2nd ed|textbook|Active Portfolio Management|(?-i:(?<!\*)\*(?![*\s])(?![^*]*(?:Magazine|not ))[A-Z][^*]{10,}?(?<!\*)\*(?!\*))", re.I)


def classify_publication(reference: str) -> str:
    """Venue class from the reference text: a recognised journal or proceedings name (or a journal DOI) makes it ``peer_reviewed`` (a row naming both a journal and an arXiv number is the journal
    version); only an arXiv/SSRN/working-paper record is ``preprint_or_working_paper``; a book or a result marked classical is ``book_or_classical``."""
    ref = reference
    if re.search(r"not\*{0,2} confirmed on a publisher|venue (?:is )?unconfirmed", ref, re.I):                            # a venue the row itself says is unconfirmed does not make the record peer reviewed
        return "preprint_or_working_paper" if _PREPRINT.search(ref) else "unknown"
    doi = _DOI.search(ref)
    doi_journal = bool(doi) and not re.search(r"arxiv|ssrn", doi.group(1), re.I)
    if _PEER.search(ref) or doi_journal:
        return "peer_reviewed"
    if _BOOK.search(ref):
        return "book_or_classical"
    if _PREPRINT.search(ref):
        return "preprint_or_working_paper"
    return "unknown"


_POSITIVE = re.compile(r"implemented (?:from|as|in|;|the|and)|\bimplemented\b|derived|checked|compared|tested|simulation|brute force|existing|reused|scikit|statsmodels|re-derived|from the (?:paper|formulas|description|model|algorithm|recursion|idea|abstract)|from memory|standard", re.I)
_NEG_REPL = re.compile(r"\bnot\b[^.;]{0,40}\breplicat|not replicated|not a replication|no published (?:number|result)|not against the paper|not reproduced|NOT replicated", re.I)


def classify_replication(reproducibility: str, implementation: str = "") -> str:
    """``replicated`` only when the cell says so without a negation; ``not_implemented`` when it says the method is not implemented and makes no positive implementation claim; ``not_replicated``
    when it describes an implementation, derivation or check without claiming published numbers were reproduced; ``not_recorded`` when it says nothing of the kind (empty, a dash, a bare label)."""
    t = reproducibility
    if re.search(r"(?<!not )(?<!NOT )(?<!non-)\breplicated\b", t, re.I) and not _NEG_REPL.search(t) and not re.search(r"\bnone is\b|\bnothing\b", t, re.I):
        return "replicated"
    positive = bool(_POSITIVE.search(re.sub(r"\bnot implemented\b", "", t, flags=re.I)))
    if re.search(r"not implemented|context only|not attempted", t, re.I) and not positive:
        return "not_implemented"
    if _NEG_REPL.search(t) or positive:
        return "not_replicated"
    return "not_recorded"


# ------------------------------------------------------------------------------------------------------------------------------- code and test links
@functools.lru_cache(maxsize=1)
def _source_index() -> dict:
    mods = {}
    for p in sorted((ROOT / "src").rglob("*.py")):
        rel = p.relative_to(ROOT).with_suffix("").as_posix()
        mods[rel] = p
    return mods


@functools.lru_cache(maxsize=2048)
def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def resolve_code_token(token: str) -> dict:
    """One backticked token of an Implementation cell -> ``{token, status, path, symbol_found}``.  ``status``: ``file`` (unique existing file), ``ambiguous`` (several files end the same way),
    ``unresolved`` (nothing)."""
    tok = token.strip().split(" ")[0].split("(")[0].strip(",;:")
    if not tok or tok.startswith(("tests/", "docs/")) or tok.endswith(("()",)) and "." not in tok:
        return {"token": token, "status": "unresolved", "path": None, "symbol_found": None}
    idx = _source_index()
    direct = [ROOT / tok, ROOT / "src" / tok]
    for d in direct:
        if tok.endswith((".py", ".js", ".md", ".json")) and d.is_file():
            return {"token": token, "status": "file", "path": d.relative_to(ROOT).as_posix(), "symbol_found": None}
    segs = re.split(r"[./]", tok[:-3] if tok.endswith(".py") else tok)
    segs = [s for s in segs if s]
    if not segs or not all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-]*", s) for s in segs):
        return {"token": token, "status": "unresolved", "path": None, "symbol_found": None}
    for k in range(len(segs), 0, -1):
        suffix = "/".join(segs[:k])
        hits = [rel for rel in idx if rel == "src/" + suffix or rel.endswith("/" + suffix)]
        pkg = [rel for rel in idx if rel.endswith("/" + suffix + "/__init__")]
        hits = hits or pkg
        if len(hits) == 1:
            symbol = segs[k] if k < len(segs) else None
            found = None
            if symbol:
                found = bool(re.search(r"\b" + re.escape(symbol) + r"\b", _read(str(idx[hits[0]]))))
            return {"token": token, "status": "file", "path": idx[hits[0]].relative_to(ROOT).as_posix(), "symbol_found": found}
        if len(hits) > 1:
            return {"token": token, "status": "ambiguous", "path": None, "symbol_found": None, "candidates": sorted(idx[h].relative_to(ROOT).as_posix() for h in hits)[:6]}
    return {"token": token, "status": "unresolved", "path": None, "symbol_found": None}


@functools.lru_cache(maxsize=1)
def _definitions() -> dict:
    """symbol -> set of source files that define it with ``def``/``class``/a top-level assignment (one pass over ``src``)."""
    out: dict[str, set] = {}
    rx = re.compile(r"^(?:[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)|(\w+)[ \t]*[:=][^=])", re.M)
    for path in _source_index().values():
        for m in rx.finditer(_read(str(path))):
            out.setdefault(m.group(1) or m.group(2), set()).add(path.relative_to(ROOT).as_posix())
    return out


def resolve_symbols(code: list[dict]) -> list[dict]:
    """Second pass over the tokens that are not files: a bare identifier (``betting_e_process``, ``Hedge.run``) is ``symbol`` when a file resolved in the same cell defines it, or ``symbol_global``
    when exactly one file in ``src`` defines it."""
    files = [c["path"] for c in code if c["status"] == "file" and c["path"]]
    defs = _definitions()
    out = []
    for c in code:
        if c["status"] in ("unresolved", "ambiguous"):
            name = re.split(r"[ (=\[,]", c["token"].strip())[0].split(".")
            sym = name[0] if name[0] and name[0] in defs else (name[-1] if name[-1] in defs else None)
            if sym:
                here = [f for f in files if f in defs[sym]]
                if here:
                    c = {**c, "status": "symbol", "path": here[0], "symbol_found": True}
                elif len(defs[sym]) == 1:
                    c = {**c, "status": "symbol_global", "path": next(iter(defs[sym])), "symbol_found": True}
        out.append(c)
    return out


def resolve_tests(text: str) -> tuple[list[str], list[str]]:
    """``tests/...`` tokens (globs expanded) -> (existing files, unresolved tokens)."""
    ok, bad = [], []
    for tok in _TICKS.findall(text) + re.findall(r"(?<![`\w/])(tests/[\w./*\-]+\.py)", text):
        tok = tok.strip()
        if not tok.startswith("tests/"):
            continue
        pat = tok.split(" ")[0].split("::")[0].rstrip(",;")
        found = sorted(Path(p).relative_to(ROOT).as_posix() for p in glob.glob(str(ROOT / pat)) if Path(p).is_file())
        if found:
            ok += [f for f in found if f not in ok]
        elif pat not in bad:
            bad.append(pat)
    return ok, bad


# ----------------------------------------------------------------------------------------------------------------------------------- tracker links
def _id_tokens(text: str, known: set[str]) -> set[str]:
    out = set()
    for m in re.finditer(r"\b([A-Z]{1,3})(\d{1,3})(?:\s*[-–]\s*(?:\1)?(\d{1,3}))?\b", text):
        pre, a, b = m.group(1), int(m.group(2)), m.group(3)
        lo, hi = a, int(b) if b else a
        if hi < lo or hi - lo > 80:
            continue
        for n in range(lo, hi + 1):
            if f"{pre}{n}" in known:
                out.add(f"{pre}{n}")
    return out


@functools.lru_cache(maxsize=4)
def _tracker_rows_cached(mtime: float, size: int) -> tuple[dict, ...]:
    if not TRACKER.is_file():
        return ()
    with TRACKER.open(encoding="utf-8", newline="") as fh:
        return tuple(csv.DictReader(fh))


def tracker_rows() -> tuple[dict, ...]:
    if not TRACKER.is_file():
        return ()
    st = TRACKER.stat()
    return _tracker_rows_cached(st.st_mtime, st.st_size)


# ----------------------------------------------------------------------------------------------------------------------------------- the records
def _labelled(row: dict) -> dict:
    out = {}
    for col in ("reference", "hypothesis", "implementation", "tests", "reproducibility", "deviations", "status"):
        for m in _LABELLED.finditer(row.get(col, "")):
            key = LABELS.get(m.group(1).strip().lower())
            if key:
                out.setdefault(key, []).append(m.group(2).strip())
    return out


def _strip_labels(text: str) -> str:
    return re.sub(r"\s+", " ", _LABELLED.sub("", text)).strip()


def _sections(group: str) -> list[int]:
    for key, secs in HEADING_SECTIONS:
        if key.lower() in group.lower():
            return secs
    m = re.search(r"[Ss]ections? ([\d]+)(?: and (\d+))?", group)
    if m:
        return sorted({int(g) for g in m.groups() if g})
    return []


def _topics(text: str) -> list[str]:
    return [t for t, rx in TOPICS.items() if re.search(rx, text)]


def _clause(cell: str, pattern: str) -> str | None:
    """The first clause (split at a full stop or semicolon) of ONE registry cell that matches ``pattern``, verbatim; cells are never joined.  Clauses holding a labelled fact are skipped."""
    for piece in re.split(r"(?<=\.)\s+|;\s+", cell.strip()):
        if "[[" not in piece and re.search(pattern, piece):
            return piece.strip()
    return None


def _field(status: str, value=None, source: str | None = None, note: str | None = None) -> dict:
    return {"status": status, "value": value, "source": source, "note": note}


def _build(row: dict, rows_by_id: dict, trk: list[dict], docs_text: dict) -> dict:
    rid, src = row["id"], f"RESEARCH_REGISTRY.md line {row['line']}"
    lab = _labelled(row)
    ref = _strip_labels(row.get("reference", ""))
    hyp = _strip_labels(row.get("hypothesis", ""))
    impl_raw, tests_raw = row.get("implementation", ""), row.get("tests", "")
    repro = _strip_labels(row.get("reproducibility", "")) or ""
    dev = _strip_labels(row.get("deviations", ""))
    status_txt = _strip_labels(row.get("status", ""))
    evidence_text = " ".join([ref, status_txt, repro, dev])
    dois = sorted(set(_DOI.findall(ref + " " + status_txt)))
    arxiv = sorted(set(_ARXIV.findall(ref + " " + status_txt)))
    n_cites = count_papers(ref)
    reading = classify_reading(evidence_text, bundled=n_cites > 1)
    pub = classify_publication(ref)
    repro_basis = repro or status_txt
    if repro:
        rep = classify_replication(repro)
    elif status_txt:                                                                       # a status cell is mostly about the reference: only an explicit word about replication or implementation counts
        rep = classify_replication(status_txt) if re.search(r"replicat|implement|reproduc|benchmark|compared|(?:checked|tested) (?:against|by|numerically|on|with)|statsmodels|scikit|brute|simulation|relied on|own construction|our (?:own|simplified)|not the paper|re-proved|re-derived|not read from", status_txt, re.I) else "not_recorded"
    else:
        rep = "not_recorded"
    year, year_note = parse_year(ref)
    bundled = n_cites

    # code and tests
    code_tokens = _TICKS.findall(impl_raw) or (_TICKS.findall(row.get("hypothesis", "")) if not impl_raw else [])
    code = resolve_symbols([resolve_code_token(t) for t in code_tokens if not t.strip().startswith("tests/")])
    files = sorted({c["path"] for c in code if c["status"] in ("file", "symbol", "symbol_global")})
    test_files, test_unres = resolve_tests(tests_raw + " " + impl_raw + " " + row.get("hypothesis", "") + " " + status_txt)
    if not test_files and not test_unres and tests_raw:
        pass

    # tracker
    linked = [{"id": t["id"], "status": t["status"], "section": t["section"], "text": t["text"][:140]} for t in trk]

    # documentation pointers
    first = re.match(r"([A-Z][A-Za-z\-' ]+?),", ref)
    surname = first.group(1) if first else None
    pointers = []
    for name, body in docs_text.items():
        hit = any(d in body for d in dois) or any(a in body for a in arxiv)
        if not hit and surname and year:
            hit = any(surname in ln and str(year) in ln for ln in body.split("\n"))
        if hit:
            pointers.append(name)
    pointers = sorted(pointers)[:8]

    f: dict[str, dict] = {}
    f["bibliographic_information"] = _field("recorded", ref, src) if ref else _field("not_recorded", None, src)
    ids = dois + [f"arXiv:{a}" for a in arxiv]
    if ids:
        f["doi_or_verified_source"] = _field("recorded", ids, src)
    elif reading in ("bibliographic_only", "abstract_only", "read_in_part", "read_in_full", "mixed"):
        f["doi_or_verified_source"] = _field("partial", [], src, "the row says the record was verified (by web search) but names no DOI or arXiv identifier")
    else:
        f["doi_or_verified_source"] = _field("not_recorded", None, src)

    def labelled_or(key, fallback=None):
        if key in lab:
            return _field("recorded", " | ".join(lab[key]), src + " (labelled fact)")
        return fallback or _field("not_recorded", None, None)

    f["hypothesis"] = _field("recorded", hyp, src) if hyp else _field("not_recorded", None, src)
    formula = _clause(row.get("hypothesis", ""), r"[=\u2248~]|<=|>=|\bsqrt|\bsum\b|\bE\[|\bargmin\b|\^")
    f["mathematical_formulation"] = labelled_or("mathematical_formulation", _field("partial", formula, src, "a clause of the registry's one-line statement that contains a formula (verbatim from that one cell); no derivation is recorded here") if formula else None)
    asum = _clause(row.get("deviations", ""), r"\bassum") or _clause(row.get("reproducibility", ""), r"\bassum")
    f["assumptions"] = labelled_or("assumptions", _field("partial", asum, src, "an assumption stated inside one cell (verbatim); not a full assumptions list") if asum else None)
    f["dataset_requirements"] = labelled_or("dataset_requirements")
    f["original_sample_period"] = labelled_or("original_sample_period")
    f["original_benchmark"] = labelled_or("original_benchmark")
    f["original_reported_results"] = labelled_or("original_reported_results")
    f["replication_methodology"] = _field("recorded", repro, src) if repro else (_field("recorded", status_txt, src, "from the row's status cell") if status_txt else _field("not_recorded", None, src))
    f["replication_results"] = (_field("recorded", "No published number was reproduced (the registry records the row as " + rep.replace("_", " ") + ").", src, "derived from the reproducibility cell")
                               if rep in ("not_replicated", "not_implemented") else _field("recorded", repro, src) if rep == "replicated" else _field("not_recorded", None, src))
    f["reproducibility_status"] = _field("recorded", rep, src, "rule-based label") if rep != "not_recorded" else _field("not_recorded", None, src)
    f["deviations"] = _field("recorded", dev, src, "the registry has one column for deviations and limits") if dev else _field("not_recorded", None, src)
    f["statistical_evidence"] = labelled_or("statistical_evidence")
    f["transaction_cost_assumptions"] = labelled_or("transaction_cost_assumptions")
    f["economic_significance"] = labelled_or("economic_significance")
    f["limitations"] = _field("recorded", dev, src, "the registry has one column for deviations and limits") if dev else _field("not_recorded", None, src)
    if files:
        unres = [c["token"] for c in code if c["status"] not in ("file", "symbol", "symbol_global")]
        f["implementation_files"] = _field("recorded" if not unres else "partial", files, src, f"{len(unres)} implementation token(s) did not resolve to one file" if unres else None)
    elif code_tokens:
        f["implementation_files"] = _field("partial", [], src, "tokens named but none resolves to one existing file: " + ", ".join(code_tokens[:4]))
    else:
        f["implementation_files"] = _field("not_recorded", None, src)
    if test_files:
        f["tests"] = _field("recorded" if not test_unres else "partial", test_files, src, f"{len(test_unres)} test path(s) named do not exist: {test_unres[:3]}" if test_unres else None)
    elif test_unres:
        f["tests"] = _field("partial", [], src, f"test path(s) named do not exist: {test_unres[:3]}")
    else:
        f["tests"] = _field("not_recorded", None, src)
    f["integration_opportunities"] = labelled_or("integration_opportunities")

    recorded = sum(1 for v in f.values() if v["status"] == "recorded")
    partial = sum(1 for v in f.values() if v["status"] == "partial")
    maturity = "established" if pub in ("peer_reviewed", "book_or_classical") and reading not in ("not_read", "not_recorded") else "preliminary"
    text_all = " ".join([ref, hyp, impl_raw])
    return {
        "id": rid, "registry_group": row["group"], "registry_line": row["line"], "spec_sections": _sections(row["group"]), "topics": _topics(text_all),
        "year": year, "year_note": year_note, "bundled_references": bundled, "reading_depth": reading, "publication_status": pub, "maturity": maturity, "replication_status": rep,
        "fields": f, "recorded_fields": recorded, "partial_fields": partial, "not_recorded_fields": len(f) - recorded - partial,
        "code_tokens": code, "documentation_pointers": pointers, "tracker_rows": linked,
        "tracker_status_counts": {s: sum(1 for t in linked if t["status"] == s) for s in sorted({t["status"] for t in linked})},
        "implementing_requirement_note": "Status of the requirement that uses the paper; a tracker status is not a statement about the paper." if linked else "No tracker row cites this registry id.",
        "limitations_notice": "A registry record is a bibliographic and implementation record; it does not establish that the paper's result is correct or that the implementation reproduces it.",
    }


@functools.lru_cache(maxsize=2)
def _records_cached(reg_mtime: float, reg_size: int, trk_mtime: float, trk_size: int) -> tuple[dict, ...]:
    text = REGISTRY.read_text(encoding="utf-8")
    rows = _parse_registry_text(text)
    by_id = {r["id"]: r for r in rows}
    known = set(by_id)
    links: dict[str, list[dict]] = {}
    for t in tracker_rows():
        for rid in _id_tokens(t.get("references", ""), known):
            links.setdefault(rid, []).append(t)
    docs = {}
    for p in sorted((ROOT / "docs").glob("*.md")):
        try:
            docs[p.relative_to(ROOT).as_posix()] = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return tuple(_build(r, by_id, links.get(r["id"], []), docs) for r in rows)


def records() -> tuple[dict, ...]:
    r, t = REGISTRY.stat(), TRACKER.stat() if TRACKER.is_file() else None
    return _records_cached(r.st_mtime, r.st_size, t.st_mtime if t else 0.0, t.st_size if t else 0)


def get(rid: str) -> dict | None:
    return next((r for r in records() if r["id"] == rid), None)


# ---------------------------------------------------------------------------------------------------------------------------------- search
SORTS = ("id", "year", "reading_depth", "section", "completeness", "maturity")
MAX_LIMIT, MAX_QUERY = 200, 200
_DEPTH_RANK = {k: i for i, k in enumerate(READING)}


def _haystack(r: dict) -> str:
    parts = [r["id"], r["registry_group"], " ".join(r["topics"])]
    for k in ("bibliographic_information", "hypothesis", "deviations"):
        v = r["fields"][k]["value"]
        if isinstance(v, str):
            parts.append(v)
    for k in ("implementation_files", "tests"):
        v = r["fields"][k]["value"]
        if isinstance(v, list):
            parts.append(" ".join(v))
    return " ".join(parts).lower()


def summary(r: dict) -> dict:
    ref = r["fields"]["bibliographic_information"]["value"] or NOT_RECORDED
    return {"id": r["id"], "reference": ref[:260] + ("…" if len(ref) > 260 else ""), "year": r["year"], "spec_sections": r["spec_sections"], "topics": r["topics"], "registry_group": r["registry_group"],
            "reading_depth": r["reading_depth"], "publication_status": r["publication_status"], "maturity": r["maturity"], "replication_status": r["replication_status"],
            "bundled_references": r["bundled_references"], "recorded_fields": r["recorded_fields"], "partial_fields": r["partial_fields"], "not_recorded_fields": r["not_recorded_fields"],
            "has_implementation": r["fields"]["implementation_files"]["status"] != "not_recorded", "has_tests": r["fields"]["tests"]["status"] != "not_recorded",
            "tracker_rows": [t["id"] for t in r["tracker_rows"]], "tracker_status_counts": r["tracker_status_counts"]}


def search(q: str = "", reading_depth: str | None = None, maturity: str | None = None, publication_status: str | None = None, replication_status: str | None = None,
           topic: str | None = None, section: int | None = None, has_implementation: bool | None = None, has_tests: bool | None = None, sort: str = "id", descending: bool = False,
           limit: int = 50, offset: int = 0) -> dict:
    """Filter, rank and page the records.  All terms of ``q`` (whitespace separated) must occur (case-insensitive) in the id, reference, hypothesis, limits, topics or file names."""
    if len(q) > MAX_QUERY:
        raise ValueError(f"q is at most {MAX_QUERY} characters")
    if sort not in SORTS:
        raise ValueError(f"sort must be one of {list(SORTS)}")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    if offset < 0 or offset > 100000:
        raise ValueError("offset must be between 0 and 100000")
    terms = [t for t in q.lower().split() if t][:12]
    out = []
    for r in records():
        if reading_depth and r["reading_depth"] != reading_depth or maturity and r["maturity"] != maturity:
            continue
        if publication_status and r["publication_status"] != publication_status or replication_status and r["replication_status"] != replication_status:
            continue
        if topic and topic not in r["topics"] or section is not None and section not in r["spec_sections"]:
            continue
        if has_implementation is not None and (r["fields"]["implementation_files"]["status"] != "not_recorded") != has_implementation:
            continue
        if has_tests is not None and (r["fields"]["tests"]["status"] != "not_recorded") != has_tests:
            continue
        if terms:
            h = _haystack(r)
            if not all(t in h for t in terms):
                continue
        out.append(r)
    keyfn = {"id": lambda r: (re.sub(r"\d+", "", r["id"]), int(re.sub(r"\D", "", r["id"]) or 0)), "year": lambda r: (r["year"] is None, r["year"] or 0),
             "reading_depth": lambda r: (_DEPTH_RANK[r["reading_depth"]], r["id"]), "section": lambda r: (min(r["spec_sections"]) if r["spec_sections"] else 999, r["id"]),
             "completeness": lambda r: (-r["recorded_fields"], r["id"]), "maturity": lambda r: (r["maturity"], r["id"])}[sort]
    if sort == "year":                                                                  # undated rows last whichever way the sort runs
        dated = sorted((r for r in out if r["year"] is not None), key=lambda r: (r["year"], keyfn(r)[1]) if False else (r["year"], r["id"]), reverse=descending)
        out = dated + [r for r in out if r["year"] is None]
    else:
        out.sort(key=keyfn, reverse=descending)
    total = len(out)
    return {"total": total, "limit": limit, "offset": offset, "sort": sort, "descending": descending, "rows": [summary(r) for r in out[offset: offset + limit]]}


def facets() -> dict:
    recs = records()

    def count(key):
        c: dict = {}
        for r in recs:
            c[r[key]] = c.get(r[key], 0) + 1
        return c

    topics: dict = {}
    sections: dict = {}
    for r in recs:
        for t in r["topics"]:
            topics[t] = topics.get(t, 0) + 1
        for s in r["spec_sections"]:
            sections[str(s)] = sections.get(str(s), 0) + 1
    return {"total": len(recs), "reading_depth": count("reading_depth"), "maturity": count("maturity"), "publication_status": count("publication_status"), "replication_status": count("replication_status"),
            "topics": dict(sorted(topics.items())), "spec_sections": dict(sorted(sections.items(), key=lambda kv: int(kv[0]))), "sorts": list(SORTS), "max_limit": MAX_LIMIT}


# ------------------------------------------------------------------------------------------------------------------------------- coverage report
def coverage() -> dict:
    """Field coverage over all records, the spec's priority list and foundational authors (with the registry rows that match), and link integrity.  Matches are keyword matches in the
    registry rows; they say a row *mentions* the topic, not that it is the paper the specification has in mind (the specification gives no citation)."""
    recs = records()
    n = len(recs)
    fields = []
    for key, label in FIELDS:
        c = {"recorded": 0, "partial": 0, "not_recorded": 0}
        for r in recs:
            c[r["fields"][key]["status"]] += 1
        fields.append({"field": key, "label": label, **c, "recorded_share": round(c["recorded"] / n, 4) if n else None})
    rows = {r["id"]: _full_text_for_match(r) for r in recs}
    text = REGISTRY.read_text(encoding="utf-8")
    reg_rows = {r["id"]: r for r in _parse_registry_text(text)}
    prio = []
    for pid, label, rxs in PRIORITY:
        hits = sorted((rid for rid, t in rows.items() if any(re.search(rx, t) for rx in rxs)), key=lambda x: (re.sub(r"\d", "", x), int(re.sub(r"\D", "", x))))
        best = min((_DEPTH_RANK[get(h)["reading_depth"]] for h in hits), default=None)
        prio.append({"id": pid, "label": label, "matched_rows": hits, "n_rows": len(hits), "has_row": bool(hits), "deepest_reading_among_rows": READING[min((_DEPTH_RANK[get(h)["reading_depth"]] for h in hits if get(h)["reading_depth"] != "not_recorded"), default=_DEPTH_RANK["not_recorded"])] if hits else None,
                     "note": None if best is not None else "no registry row mentions this topic"})
    found = []
    for fid, label, rx in FOUNDATIONAL:
        order = lambda x: (re.sub(r"\d", "", x), int(re.sub(r"\D", "", x)))                      # noqa: E731
        every = sorted((rid for rid, r in reg_rows.items() if re.search(rx, r.get("reference", ""))), key=order)
        hits = [h for h in every if get(h)["reading_depth"] != "not_read"]                          # a catch-all row "classical results ... NOT re-verified" is not a paper by that author
        found.append({"id": fid, "label": label, "matched_rows": hits, "n_rows": len(hits), "has_row": bool(hits), "readings": sorted({get(h)["reading_depth"] for h in hits}),
                      "excluded_unverified_rows": [h for h in every if h not in hits]})
    missing_files = [(r["id"], c["token"]) for r in recs for c in r["code_tokens"] if c["status"] in ("unresolved", "ambiguous")]
    unresolved_tests = [(r["id"], r["fields"]["tests"]["note"]) for r in recs if r["fields"]["tests"]["status"] == "partial"]
    return {
        "records": n, "field_coverage": fields, "reading_depth": facets()["reading_depth"], "replication_status": facets()["replication_status"], "maturity": facets()["maturity"],
        "records_with_tracker_rows": sum(1 for r in recs if r["tracker_rows"]), "records_without_implementation": [r["id"] for r in recs if r["fields"]["implementation_files"]["status"] == "not_recorded"],
        "records_without_tests": [r["id"] for r in recs if r["fields"]["tests"]["status"] == "not_recorded"], "bundled_rows": [r["id"] for r in recs if r["bundled_references"] > 1],
        "priority": prio, "foundational": found, "priority_missing": [p["label"] for p in prio if not p["has_row"]], "foundational_missing": [f["label"] for f in found if not f["has_row"]],
        "link_integrity": {"code_tokens": sum(len(r["code_tokens"]) for r in recs), "code_tokens_unresolved_or_ambiguous": len(missing_files), "test_cells_with_missing_paths": len(unresolved_tests),
                           "symbols_checked": sum(1 for r in recs for c in r["code_tokens"] if c.get("symbol_found") is not None), "symbols_not_found": [(r["id"], c["token"]) for r in recs for c in r["code_tokens"] if c.get("symbol_found") is False]},
        "malformed_registry_lines": _malformed_lines(text),
        "reading": "Field coverage counts what the registry actually records; a low share is a gap in the registry, not a property of the paper.  Not one record is marked as read in full unless its row says so.",
    }


def _full_text_for_match(r: dict) -> str:
    return " ".join(str(r["fields"][k]["value"] or "") for k in ("bibliographic_information", "hypothesis")) + " " + " ".join(c["token"] for c in r["code_tokens"])
