"""The research-workspace overview (MASTER_SPEC section 22: workspaces integrated, no disconnected pages): ``GET /api/workspaces/status``.

One read-only reply that lists every workspace of the platform (the twelve of section 22 and the supporting labs), the page and card it lives on, its documentation, and the status of the requirements it implements
exactly as the project tracker (``tracking/requirements.csv``) records them: how many are *Verified* (an independent verification pass), *Implemented - unverified*, *In progress*, *Blocked* (with the reason),
*Failed verification*, *Not started*. Nothing is computed or inferred beyond counting rows by status, so nothing can be claimed here that the tracker does not say. A status is about the SOFTWARE
requirement, never about a market, a strategy or alpha. Where the tracker file is not present (an installation without the repository's ``tracking`` folder) the reply says so instead of inventing numbers.

``GET /api/workspaces/handoffs``  the cross-workspace hand-offs the pages offer, what each carries, and the provenance each accepts (so the page and the tests read one table).
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from ..assets import common
from .payload import clean

ROOT = Path(__file__).resolve().parents[2]
TRACKER = ROOT / "tracking" / "requirements.csv"
STATUS_ORDER = ["Verified", "Existing — verified", "Implemented — unverified", "Existing — unverified", "In progress", "Blocked", "Failed verification", "Not started"]

# name, page (tab id), card (data-role of the card on that page; empty when the workspace is the page itself), tracker sections, documentation, listed in section 22
WORKSPACES = [
    ("Alpha Lab", "alphalab", "aml-card[aml-alpha]", ["S13"], "docs/alpha_ml_lab.md", True),
    ("Machine Learning Lab", "ml", "aml-card[aml-ml]", ["S14"], "docs/alpha_ml_lab.md", True),
    ("Fundamentals Lab", "fundamentals", "", ["S15"], "docs/fundamentals_lab.md", True),
    ("Options and Volatility Lab", "options", "ovl-card", ["S16"], "docs/options_vol_lab.md", True),
    ("Portfolio Construction Lab", "alphalab", "pfe-card", ["S18"], "docs/portfolio_engine.md", True),
    ("Covariance Research Lab", "universe", "cov-card", ["S08"], "docs/covariance_research.md", True),
    ("Regime Research Lab", "regime", "regime-bayes-card", ["S09"], "docs/bayesian_regimes.md", True),
    ("Market Microstructure Lab", "exec", "micro-card", ["S11"], "docs/hawkes_microstructure.md", True),
    ("Systemic Risk Lab", "scenarios", "sys-card", ["S12"], "docs/systemic_risk.md", True),
    ("Statistical Evidence Lab", "evidence", "sequential-card", ["S06"], "docs/sequential_evidence.md", True),
    ("Mathematical Research Lab", "modelcompare", "mathlib-card", ["S17"], "docs/mathematical_research_library.md", True),
    ("Research Observatory", "evidence", "obs-card", ["S20"], "docs/research_observatory.md", True),
    ("Network statistical arbitrage", "signals", "net-card", ["S07"], "docs/network_alpha.md", False),
    ("Distributional forecasting", "forecast", "dist-card", ["S10"], "docs/distributional_forecasting.md", False),
    ("Execution and backtesting realism", "strategy", "exec-card", ["S19"], "docs/execution_realism.md", False),
    ("Research data layer", "datahealth", "datalayer-card", ["S05"], "docs/research_data_layer.md", False),
]

# What may be handed from one workspace to another, and what each hand-off carries. ``accepts`` are the provenance labels the receiving card can use; anything else is refused by the page. A hand-off carries SETTINGS and
# a fingerprint of the request that produced them, never a result presented as if the receiver had computed it, and nothing simulated or typed ever reaches a ledger.
HANDOFFS = [
    {"id": "cov_to_pfe", "from": "Covariance Research Lab", "to": "Portfolio Construction Lab", "carries": "the covariance estimator and the data source of the analysis", "fields": ["cov_method", "source"],
     "accepts": ["simulated", "platform"], "refuses": ["user_file"], "why_refused": "typed numbers are not carried: the receiving card cannot see them"},
    {"id": "dist_to_pfe", "from": "Distributional forecasting", "to": "Portfolio Construction Lab", "carries": "the density model of a walk-forward comparison (the one with the best mean CRPS that the portfolio engine can use), the holding horizon and the data source; "
     "the portfolio then draws scenarios from that model's predictive density, fitted on the portfolio's own window up to the decision date. The receiving API checks the horizon, asset order, currency and model version the sender expects (``expect``) and returns the "
     "predictive distributions and the decision as research contracts", "fields": ["scenarios", "density_model", "horizon", "source", "center"], "target": {"tab": "construct", "kind": "distributional"},
     "accepts": ["simulated", "platform"], "refuses": ["user_file", "mixed"], "why_refused": "your own typed returns are not visible to the portfolio engine, so the density could not be reproduced there"},
    {"id": "exec_to_pfe", "from": "Execution and backtesting realism", "to": "Portfolio Construction Lab", "carries": "execution assumptions as constraints: the session volume limit becomes the largest trade as a share of daily volume, "
     "the borrow fee becomes the borrow cost, the leverage of the margin scenario becomes a margin rate of 1/leverage against the whole capital", "fields": ["use_liquidity", "max_participation", "use_borrow", "borrow_bps", "use_margin", "margin_rate", "margin_budget"],
     "target": {"tab": "constraints", "kind": "constrained"}, "accepts": ["simulated", "platform", "user_file"], "refuses": ["mixed"], "why_refused": "an assumption of mixed provenance cannot be labelled in the receiving book"},
    {"id": "regime_to_pfe", "from": "Regime Research Lab", "to": "Portfolio Construction Lab", "carries": "SETTINGS of the regime-conditioned allocation (allocation mode, number of regimes, regime-conditional means), the data source, and the real-time FILTERED regime-probability path "
     "when the study has one (only rows after the fitting window of a model fitted on part of the series): the portfolio then weights its window by the handed-over probabilities instead of fitting its own hidden-Markov model; a smoothed or in-sample-fitted path, a path dated after the window "
     "or off its calendar is refused by the receiving API", "fields": ["mode", "n_states", "use_means", "source", "regime_path_text", "regime_path_kind", "regime_path_ref"], "target": {"tab": "construct", "kind": "regime"},
     "accepts": ["simulated", "platform"], "refuses": ["user_file", "mixed"], "why_refused": "numbers typed into the regime lab are not visible to the portfolio engine"},
    {"id": "alpha_to_pfe", "from": "Alpha Lab", "to": "Portfolio Construction Lab", "carries": "the latest cross-section of a platform signal as z-scores with its date and the measured rank IC (the portfolio uses an IC you set), as the expected-return input of a mean-variance book",
     "fields": ["source", "tickers", "horizon", "mu_method", "alpha_text", "alpha_asof", "alpha_ic", "alpha_origin", "alpha_ref"], "target": {"tab": "construct", "kind": "mean_variance"}, "accepts": ["platform"], "refuses": ["simulated", "user_file", "mixed"],
     "why_refused": "a simulated alpha world has its own assets (S000, S001, ...) that are not the assets of the portfolio's world, and typed numbers have no data window to check the signal date against"},
    {"id": "regime_to_alpha", "from": "Regime Research Lab", "to": "Alpha Lab", "carries": "opens the regime-conditioned alpha weighting analysis with the data source of the regime study and, when the study has one, its real-time FILTERED regime-probability path (the alpha lab runs it on its own "
     "library signals; a smoothed or in-sample-fitted path, or one dated after the book, is refused by the receiving API)", "fields": ["source", "regime_path_text", "regime_path_kind", "regime_path_ref"],
     "target": {"tab": "combine", "kind": "regime"}, "accepts": ["simulated", "platform"], "refuses": ["user_file", "mixed"], "why_refused": "the alpha lab's analyses run on its own library signals, not on numbers typed into the regime lab"},
    {"id": "regime_to_alpha_adaptive", "from": "Regime Research Lab", "to": "Alpha Lab", "carries": "opens the walk-forward alpha combination (equal, IC, IC-IR, optimal and Bayesian adaptive weights) with the data source of the regime study", "fields": ["source"],
     "target": {"tab": "combine", "kind": "combination"}, "accepts": ["simulated", "platform"], "refuses": ["user_file", "mixed"], "why_refused": "the alpha lab's analyses run on its own library signals, not on numbers typed into the regime lab"},
    {"id": "fund_to_alpha", "from": "Fundamentals Lab", "to": "Alpha Lab", "carries": "a fundamentals factor as an external signal panel (dates x assets, each value public by its date) to be scored by the Alpha Lab's rank IC on the platform's sealed book; "
     "never committed to the prospective ledger", "fields": ["source", "signal", "horizon", "ext_signal_text", "ext_signal_origin", "ext_signal_ref", "ext_signal_token"], "target": {"tab": "ic", "kind": "cross_section"}, "accepts": ["platform"], "refuses": ["simulated", "user_file", "mixed"],
     "why_refused": "an external signal is scored only on the platform's sealed book: a simulated alpha world has its own assets and typed numbers have no calendar to check the signal dates against; a signal dated after the book's last day is refused"},
    {"id": "systemic_to_pfe", "from": "Systemic Risk Lab", "to": "Portfolio Construction Lab", "carries": "exposure caps per asset derived from a systemic-risk measure (MES, CoVaR, SRISK or a scenario loss) by a stated rule, enforced as hard bounds on the weights of the constrained allocation",
     "fields": ["source", "tickers", "n_assets", "use_systemic", "systemic_caps_text", "systemic_origin", "systemic_ref"], "target": {"tab": "constraints", "kind": "constrained"}, "accepts": ["simulated", "platform"], "refuses": ["user_file", "mixed"],
     "why_refused": "caps are matched to assets by name against the book the receiving request builds; a table you typed has its own column names and no window the measure could be computed on"},
    {"id": "observatory_to_workspace", "from": "Research Observatory", "to": "the workspace of each specification section the paper is cited by", "carries": "navigation only (the page and the card)", "fields": [],
     "accepts": ["any"], "refuses": [], "why_refused": ""},
]


def read_tracker(path: Path = TRACKER) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarise(rows: list[dict], sections: list[str]) -> dict:
    mine = [r for r in rows if any(r["id"].startswith(s + ".") for s in sections)]
    counts = {s: 0 for s in STATUS_ORDER}
    for r in mine:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    verified = counts["Verified"] + counts["Existing — verified"]
    return {"total": len(mine), "counts": {k: v for k, v in counts.items() if v}, "verified": verified,
            "blocked": [{"id": r["id"], "text": r["text"][:140], "reason": r.get("limitations", "")[:220]} for r in mine if r["status"] == "Blocked"],
            "failed": [{"id": r["id"], "text": r["text"][:140]} for r in mine if r["status"] == "Failed verification"]}


class WorkspacesApi:
    def __init__(self, app, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {"/api/workspaces/status": self.status, "/api/workspaces/handoffs": self.handoffs}

    def post_routes(self) -> dict:
        return {}

    def status(self, q: dict | None = None) -> dict:
        warnings: list[str] = []
        rows: list[dict] | None = None
        digest = None
        try:
            rows = read_tracker()
            digest = hashlib.sha256(TRACKER.read_bytes()).hexdigest()[:16]
        except (OSError, csv.Error, UnicodeDecodeError) as error:
            warnings.append(f"the project tracker could not be read ({type(error).__name__}): no status is shown; this installation may not include the tracking folder")
        out = []
        for name, tab, card, sections, doc, listed in WORKSPACES:
            item = {"name": name, "page": tab, "card": card, "sections": sections, "listed_in_section_22": listed, "documentation": doc if (ROOT / doc).exists() else None}
            item.update(summarise(rows, sections) if rows is not None else {"total": None, "counts": {}, "verified": None, "blocked": [], "failed": []})
            out.append(item)
        data = {"workspaces": out, "status_order": STATUS_ORDER, "tracker_digest": digest, "tracker_rows": None if rows is None else len(rows),
                "reading": "Counts of requirement rows by the status in tracking/requirements.csv. Verified = checked by an independent verification pass; Implemented - unverified = built and tested by its own author only. "
                           "A status describes the software requirement, never a market, a strategy or alpha."}
        return clean(common.envelope("workspaces_status", data, {"tracker": "platform"}, warnings, None, ["read-only; nothing is computed beyond counting rows"]))

    def handoffs(self, q: dict | None = None) -> dict:
        return clean(common.envelope("workspaces_handoffs", {"handoffs": HANDOFFS}, {"tracker": "platform"}, [], None, []))
