"""Fundamentals Lab expansion endpoints (MASTER_SPEC section 15): ``src/fundamentals/lab``.

``GET  /api/fundlab/catalog``    the 44 requirements with what was reused and what is new, the caps, references with verification status, limitations
``POST /api/fundlab/infra``      15.1: summary, identities, confidence, provenance, fiscal alignment, jurisdictions
``POST /api/fundlab/adjust``     15.1: accounting standards, currency conversion, segments, corporate actions (typed inputs)
``POST /api/fundlab/earnings``   15.2: Benford, ratio anomalies, Beneish, accruals, accrual quality, earnings quality
``POST /api/fundlab/signals``    15.2: surprises (revenue, margin, cash flow), financing, momentum, revisions (typed), nowcast
``POST /api/fundlab/factors``    15.2: factor definitions, evaluation with multiple-testing control, orthogonalisation, decay, capacity, hand-off (dry run)
``POST /api/fundlab/valuation``  15.2: WACC, economic profit, ROIC vs WACC, reverse DCF, peers, SOTP, segment valuation
``POST /api/fundlab/events``     15.2: filing event study (simulated panel or typed returns), text change, MD&A, knowledge graph

Sources: ``simulated`` (a generated world with the accounting identities exact: MECHANISM ONLY), ``platform`` (the real SEC annual statements bundled for tests: HISTORICAL, four companies; or the
platform's own fundamentals database), ``user_file`` (records you type or upload). Nothing here reads a saved experiment or touches the protected NVDA/MU holdout or ML test/forward segments. Every
number is strictly typed on the way in (booleans, strings, null, NaN and infinity are refused with a 400); request sizes are capped before any allocation; a request estimated to take more than
a few seconds runs as a job.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from ..assets import common
from ..fundamentals import canonical
from ..fundamentals.lab import actions as AC
from ..fundamentals.lab import earnings as ER
from ..fundamentals.lab import events as EV
from ..fundamentals.lab import factorlab as FL
from ..fundamentals.lab import fiscal as FI
from ..fundamentals.lab import fxconv as FX
from ..fundamentals.lab import graph as GR
from ..fundamentals.lab import identities as ID
from ..fundamentals.lab import jurisdictions as JU
from ..fundamentals.lab import segments as SG
from ..fundamentals.lab import standards as ST
from ..fundamentals.lab import surprise as SU
from ..fundamentals.lab import textlab as TX
from ..fundamentals.lab import valuation as VA
from ..fundamentals.lab.book import BookError, StatementBook, simulate_world
from .api import ApiError
from .typed import only as _only
from .typed import boolean as _bool, choice as _choice, num as _num
from .payload import clean
from src.utils.timeparse import as_datetime, as_datetime_index, as_timestamp, utc_clock_timestamp

SYNC_SECONDS, JOB_SECONDS = 6.0, 240.0
TRIVIAL_SECONDS = 0.3                                                               # a request estimated at no more than this always runs inline: its typed payload is then validated by the run itself, never accepted as a job and failed later
WORD_CAP = 15000                                                                    # words of one text: the word diff is bounded per block, but a text of any length is held in memory and tokenised
CAPS = {"n_firms": 120, "n_years": 15, "records": 20000, "events": 2000, "text_words": 15000, "peers": 500, "segments": 50, "fx_rows": 5000, "estimates": 5000, "days": 3000, "links": 2000}
SEC_TICKERS = ("AAPL", "WMT", "JPM")
SIM_LINES = 34                                                                       # statement lines per simulated company-year

ROWS = [
    ("S15.1.01", "International filing ingestion", "reuse + new", "src/fundamentals/filings (connectors) + importer; lab.jurisdictions reads the registry and states access, keys and live-check status per market"),
    ("S15.1.02", "Annual, quarterly and interim reports", "reuse + new", "quarters.decumulate and sec_quarters (existing); lab.fiscal.standalone_quarters / ttm / reporting_frequency add point-in-time availability, H2 for half-year reporters and the closure check"),
    ("S15.1.03", "XBRL and iXBRL", "reuse", "importer/xbrl.py (existing, audited by tests/test_fund_import.py); not re-verified"),
    ("S15.1.04", "PDF table extraction", "reuse", "importer/pdf.py + layout/ocr (existing); not re-verified"),
    ("S15.1.05", "Manual filing ingestion", "reuse", "manual.py + Report import page (existing); lab.StatementBook.from_records is the typed, point-in-time entry used by this lab"),
    ("S15.1.06", "Historical restatements", "reuse + new", "store.py vintages (existing); StatementBook.as_of picks the latest vintage public by the day (tests rewrite the future)"),
    ("S15.1.07", "Filing publication timestamps", "reuse + new", "pit.availability (existing); StatementBook refuses look-ahead dates and flags estimated ones"),
    ("S15.1.08", "Fiscal period alignment", "new", "lab.fiscal.align / calendarize_flow / calendarize_stock / calendarize_book"),
    ("S15.1.09", "Accounting standard differences", "new", "lab.standards (difference table: author's knowledge, unverified; adjustments: exact arithmetic)"),
    ("S15.1.10", "Currency conversion", "reuse + new", "importer/currency.py (existing, import-time); lab.fxconv converts a point-in-time book: flows at average, stocks at closing rates, identity checked"),
    ("S15.1.11", "Segment reporting", "new", "lab.segments: point-in-time segment book, reconciliation, concentration, recast growth, customers"),
    ("S15.1.12", "Corporate action reconciliation", "reuse + new", "corporate_actions.detect (existing); lab.actions adjusts per-share figures as known on a date and reconciles share counts"),
    ("S15.1.13", "Source-level financial statement provenance", "reuse + new", "observation_provenance (existing); lab.identities.provenance_report / derived_provenance"),
    ("S15.1.14", "Confidence scores for extracted values", "reuse + new", "importer confidence (existing, per column); lab.identities.confidence / book_confidence / calibration_report (heuristic, uncalibrated)"),
    ("S15.1.15", "Validation against accounting identities", "reuse + new", "quality.py and importer/reconcile.py (existing); lab.identities.validate on any point-in-time book"),
    ("S15.1.16", "US, Singapore, Japan, South Korea, China", "reuse + new", "lab.jurisdictions.support_matrix; Singapore and China are links-and-files only by design"),
    ("S15.2.01", "Accounting anomaly detection", "new", "lab.earnings.benford / book_benford / ratio_anomalies"),
    ("S15.2.02", "Earnings manipulation indicators", "new", "lab.earnings.beneish (8-variable M-score)"),
    ("S15.2.03", "Accrual quality", "new", "lab.earnings.sloan_accruals / modified_jones / dechow_dichev"),
    ("S15.2.04", "Earnings quality", "new", "lab.earnings.earnings_quality"),
    ("S15.2.05", "Fundamental nowcasting", "new", "lab.surprise.nowcast_backtest (typed or simulated indicator; no alternative data on the platform)"),
    ("S15.2.06", "Fundamental momentum", "reuse + new", "factors.py families (existing); lab.surprise.momentum_panel / piotroski"),
    ("S15.2.07", "Earnings revisions", "new", "lab.surprise.revisions on user-supplied estimate vintages (the platform holds no analyst data)"),
    ("S15.2.08", "Revenue and margin surprises", "new", "lab.surprise.surprise_panel (model-based SUE, not analyst-based)"),
    ("S15.2.09", "Cash-flow surprises", "new", "lab.surprise.surprise_panel (operating and free cash flow)"),
    ("S15.2.10", "Financing surprises", "new", "lab.surprise.financing_panel"),
    ("S15.2.11", "Profitability factors", "reuse + new", "factors.py (existing); lab.factorlab gross_profitability, roa, roe, operating_profitability on a point-in-time book"),
    ("S15.2.12", "Investment factors", "reuse + new", "lab.factorlab asset_growth, capex_to_assets"),
    ("S15.2.13", "Quality factors", "reuse + new", "lab.factorlab f_score, cash_accruals, low_leverage, quality_composite"),
    ("S15.2.14", "Fundamental growth factors", "reuse + new", "lab.factorlab revenue_growth, earnings_growth, asset_turnover_change"),
    ("S15.2.15", "Economic profit", "new", "lab.valuation.economic_profit"),
    ("S15.2.16", "ROIC versus WACC", "new", "lab.valuation.wacc / economic_profit / roic_wacc_sensitivity"),
    ("S15.2.17", "Peer-relative valuation", "new", "lab.valuation.peer_relative / multiples_from_book"),
    ("S15.2.18", "Reverse DCF", "new", "lab.valuation.reverse_dcf"),
    ("S15.2.19", "Sum-of-the-parts valuation", "new", "lab.valuation.sotp"),
    ("S15.2.20", "Segment-level valuation", "new", "lab.valuation.segment_valuation / value_driver"),
    ("S15.2.21", "Filing event studies", "new", "lab.events.study (market model, Patell, BMP, sign test)"),
    ("S15.2.22", "Annual report textual change detection", "new", "lab.textlab.compare / compare_sections / text_change_signal"),
    ("S15.2.23", "Management discussion analysis", "new", "lab.textlab.mdna_analysis"),
    ("S15.2.24", "Fundamental knowledge graphs", "new", "lab.graph.KnowledgeGraph (point-in-time versions)"),
    ("S15.2.25", "Supplier and customer relationships", "new", "lab.graph.concentration / propagate / customer_momentum"),
    ("S15.2.26", "Fundamental alpha orthogonalisation", "reuse + new", "alphalab.orthogonal (existing); lab.factorlab.orthogonalise / neutralise_size_sector"),
    ("S15.2.27", "Fundamental factor decay and capacity", "reuse + new", "alphalab.ic / economics (existing); lab.factorlab.announcement_decay / capacity_report"),
    ("S15.2.28", "Integration into Alpha Lab, ML, portfolio, prospective evaluation", "reuse + new", "lab.factorlab.to_alpha_lab (Alpha Lab external-signal scoring) and the operator-authorised signed route src/webapp/signalroute.py (panel registry, prospective-ledger commit). ML consumption of signed external signals is NOT implemented: ml_feature_records is a library helper that no ML path calls, and there is no integration into ML datasets or portfolio construction (the portfolio lab's alpha_origin is a label only)"),
]
REFERENCES = {
    "beneish_1999": {"ref": "Beneish, M. D. The detection of earnings manipulation, Financial Analysts Journal 55(5):24-36 (1999), DOI 10.2469/faj.v55.n5.2296", "status": "verified (record by search); the eight coefficients were confirmed in secondary sources only, the paper's tables were not read"},
    "dechow_dichev_2002": {"ref": "Dechow, P. M. and Dichev, I. D. The quality of accruals and earnings: the role of accrual estimation errors, The Accounting Review 77(s-1):35-59 (2002), DOI 10.2308/accr.2002.77.s-1.35", "status": "verified (record and the residual-of-working-capital-on-cash-flows design by search); implemented from that description"},
    "sloan_1996": {"ref": "Sloan, R. G. Do stock prices fully reflect information in accruals and cash flows about future earnings?, The Accounting Review 71(3):289-315 (1996)", "status": "verified (record by search); the cash-flow and balance-sheet accrual forms are the common ones, not read from the paper"},
    "novy_marx_2013": {"ref": "Novy-Marx, R. The other side of value: the gross profitability premium, Journal of Financial Economics 108(1):1-28 (2013), DOI 10.1016/j.jfineco.2013.01.003", "status": "verified (record by search); gross profits over assets as described in the abstract"},
    "cohen_malloy_nguyen_2020": {"ref": "Cohen, L., Malloy, C. and Nguyen, Q. Lazy prices, Journal of Finance 75(3):1371-1415 (2020), DOI 10.1111/jofi.12885", "status": "verified (record and the words-added-or-deleted measure by search); this module is in the spirit, not a replication"},
    "boehmer_musumeci_poulsen_1991": {"ref": "Boehmer, E., Musumeci, J. and Poulsen, A. B. Event-study methodology under conditions of event-induced variance, Journal of Financial Economics 30(2):253-272 (1991), DOI 10.1016/0304-405X(91)90032-F", "status": "verified (record by search); the standardised cross-sectional test is implemented from the method's description"},
    "cohen_frazzini_2008": {"ref": "Cohen, L. and Frazzini, A. Economic links and predictable returns, Journal of Finance 63(4) (2008)", "status": "verified in part (journal, the customer-momentum result and the 10% disclosure rule by search); volume pages not confirmed"},
    "bernard_thomas_1989": {"ref": "Bernard, V. L. and Thomas, J. K. Post-earnings-announcement drift: delayed price response or risk premium?, Journal of Accounting Research 27 (1989)", "status": "NOT verified in this session (named from memory)"},
    "piotroski_2000": {"ref": "Piotroski, J. D. Value investing: the use of historical financial statement information to separate winners from losers, Journal of Accounting Research 38 (2000)", "status": "NOT verified in this session (named from memory)"},
    "loughran_mcdonald_2011": {"ref": "Loughran, T. and McDonald, B. When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks, Journal of Finance 66(1):35-65 (2011)", "status": "NOT verified (the search was refused); the dictionary is not bundled"},
    "dss_1995": {"ref": "Dechow, P. M., Sloan, R. G. and Sweeney, A. P. Detecting earnings management, The Accounting Review 70(2) (1995)", "status": "NOT verified in this session (named from memory)"},
    "fama_french_2015": {"ref": "Fama, E. F. and French, K. R. A five-factor asset pricing model, Journal of Financial Economics 116(1) (2015)", "status": "NOT verified in this session (the operating-profitability definition is from memory)"},
    "nigrini": {"ref": "Nigrini, M. J. Benford's Law (2012): mean absolute deviation bands for the first two digits", "status": "NOT verified (the search was refused); the bands are a rule of thumb"},
}
LIMITATIONS = [
    "Simulated worlds (statements, returns, supply chains) demonstrate mechanisms with planted effects; they say nothing about any market. Where a result comes from real SEC files (four companies, annual, 2016 on) it is labelled HISTORICAL and is not a sample for any statistical claim.",
    "The platform holds no analyst forecasts, no option of alternative data, no supply-chain or customer data and no price history for real filings: earnings revisions, nowcasting indicators, supplier and customer links, filing event studies and any return-based factor test run on user-supplied or SIMULATED inputs only, and have no empirical result.",
    "Surprises are model-based (seasonal random walk with drift), not analyst-based. Beneish, accrual and anomaly scores are statistical screens, not evidence of manipulation. A high score is an association, not causation.",
    "Fundamental factors evaluated here use planted returns: a positive control for the machinery. An interesting factor is not a validated alpha; multiple testing is controlled by Holm and Benjamini-Hochberg over the family evaluated together.",
    "The standards difference table, the Nigrini bands, the Beneish cutoff and several named references come from the author's knowledge or secondary sources and are marked unverified. The extraction-confidence weights are heuristic and uncalibrated.",
    "No live request was made to any regulator: connectors are tested against stand-ins of the documented response shape. Singapore and China are links-and-files only.",
    "The event-time half-life is fitted to the signal-to-noise curve IC/sqrt(1-IC^2), which assumes a normal signal and noise; it is within about 5% of the planted value at high signal-to-noise, 10-16% long at moderate and unreliable (flagged) at low, and horizons of 12 months or more are contaminated by the next annual filing.",
]


def _date(body: dict, key: str, default=None):
    v = body.get(key, default)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, str):
        raise ApiError(f"{key} must be a date such as 2022-12-31")
    try:
        t = utc_clock_timestamp(v, key, ApiError)                                    # a zone-less clock text is refused; an aware one is converted to UTC, never just stripped
    except ApiError as exc:
        if "explicit zone" in str(exc) or "no zone" in str(exc):
            raise
        raise ApiError(f"{key} must be a date such as 2022-12-31") from None
    if pd.isna(t) or not 1990 <= t.year <= 2100:
        raise ApiError(f"{key} must be between 1990 and 2100")
    return t


def _list(body: dict, key: str, cap: int, default=None, minimum: int = 1) -> list:
    v = body.get(key, default)
    if not isinstance(v, list) or not minimum <= len(v) <= cap:
        raise ApiError(f"{key} must be a list of {minimum} to {cap} items")
    return v


def _nums(body: dict, key: str, lo_n: int, hi_n: int, positive: bool = False) -> list[float]:
    v = _list(body, key, hi_n, minimum=lo_n)
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or (positive and not float(x) > 0):
            raise ApiError(f"{key} must hold finite {'positive ' if positive else ''}numbers")
        out.append(float(x))
    return out


def _dicts(body: dict, key: str, cap: int, minimum: int = 1) -> list[dict]:
    v = _list(body, key, cap, minimum=minimum)
    if not all(isinstance(x, dict) for x in v):
        raise ApiError(f"{key} must be a list of objects")
    return v


SOURCE_KEYS = {"source", "n_firms", "n_years", "seed", "manipulators", "manip_start", "manip_size", "tickers", "records", "default_lag_days", "db", "day"}


class FundLabApi:
    def __init__(self, app, ml=None):
        self.app, self.ml = app, ml
        self._cache: dict = {}                                                 # the book built for a request while its cost was estimated (used once by the run)

    # ------------------------------------------------------------------------------------------------------------------------------ plumbing
    def get_routes(self) -> dict:
        return {"/api/fundlab/catalog": self.catalog}

    def post_routes(self) -> dict:
        return {"/api/fundlab/" + n: self._route(n) for n in ("infra", "adjust", "earnings", "signals", "factors", "valuation", "events")}

    def _route(self, name: str):
        run = getattr(self, "_run_" + name)

        def route(body):
            try:
                if not isinstance(body, dict):
                    raise ApiError(f"/api/fundlab/{name} takes a JSON object")
                self._validate(name, body)                                      # every numeric and choice setting is checked HERE, before any estimate, so a job-sized request never fails inside its job on a bad setting
                seconds = self._estimate(name, body)
                if seconds > JOB_SECONDS:
                    self._cache.pop(id(body), None)
                    raise ApiError(f"that request would take about {seconds:.0f} s (limit {JOB_SECONDS:.0f} s): use fewer companies, years, records, words or dates")
                if seconds <= max(SYNC_SECONDS, TRIVIAL_SECONDS):
                    return run(body)
                return self.app.submit_task(f"fundamentals lab: {name} (~{seconds:.0f} s)", lambda progress: run(body))
            except ApiError:
                self._cache.pop(id(body), None)
                raise
            except (ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError, MemoryError, IndexError, AttributeError) as error:
                self._cache.pop(id(body), None)
                raise ApiError(str(error)) from None
        return route

    @staticmethod
    def _env(kind: str, data: dict, source: str, warnings=None, notes=None) -> dict:
        if "as_of" in data:                                                           # reserved by the payload envelope: the day the figures were public by
            data = {**data, "public_on": data["as_of"]}
            del data["as_of"]
        clash = {"kind", "source", "sources", "warnings", "notes", "provenance", "data_provenance"} & set(data)
        if clash:                                                                     # keys the envelope owns: renamed, never dropped
            data = {(f"{k}_of_data" if k in clash else k): v for k, v in data.items()}
        return clean(common.envelope(kind, data, {"result": source}, warnings, None, notes))

    def catalog(self, query=None) -> dict:
        data = {"rows": [{"id": i, "label": l, "provenance": p, "where": w} for i, l, p, w in ROWS], "references": REFERENCES, "limitations": LIMITATIONS, "factors": {k: v[0] for k, v in FL.FACTORS.items()},
                "surprise_metrics": sorted(SU.SURPRISE_METRICS), "metrics": sorted(canonical.METRICS), "limits": {**CAPS, "sync_seconds": SYNC_SECONDS, "job_seconds": JOB_SECONDS}, "sec_tickers": list(SEC_TICKERS),
                "standards": sorted(ST.STANDARD_ALIASES), "relations": list(GR.RELATIONS)}
        return self._env("fundlab_catalog", data, "platform", None, ["Every simulated demonstration is labelled SIMULATED; nothing here is evidence about a market."])

    # ------------------------------------------------------------------------------------------------------------------------------ settings and cost
    DEFAULT_KIND = {"infra": "summary", "adjust": "standards", "earnings": "beneish", "signals": "surprise", "factors": "evaluate", "valuation": "reverse_dcf", "events": "event_study"}
    KINDS = {"infra": ("summary", "identities", "confidence", "provenance", "fiscal", "jurisdictions"), "adjust": ("standards", "currency", "segments", "actions"),
             "earnings": ("benford", "anomalies", "beneish", "accruals", "dechow_dichev", "quality"), "signals": ("surprise", "financing", "momentum", "revisions", "nowcast"),
             "factors": ("definitions", "evaluate", "orthogonalise", "decay", "capacity", "handoff"), "valuation": ("wacc", "economic_profit", "reverse_dcf", "peers", "sotp", "segments"),
             "events": ("event_study", "text_change", "mdna", "graph")}
    # (low, high, integer) of every numeric setting of every route; a setting that is present is checked at SUBMISSION whatever the request's size
    NUMERIC = {
        "infra": {"n_firms": (1, CAPS["n_firms"], True), "n_years": (2, CAPS["n_years"], True), "seed": (0, 10 ** 6, True), "manipulators": (0, CAPS["n_firms"], True), "manip_start": (1, 40, True), "manip_size": (0, 1, False),
                  "default_lag_days": (0, 400, True), "limit": (1, 2000, True), "year_end_month": (1, 12, True)},
        "earnings": {"n_firms": (1, CAPS["n_firms"], True), "n_years": (2, CAPS["n_years"], True), "seed": (0, 10 ** 6, True), "manipulators": (0, CAPS["n_firms"], True), "manip_start": (1, 40, True), "manip_size": (0, 1, False),
                     "default_lag_days": (0, 400, True), "digits": (1, 2, True), "threshold": (1.0, 20.0, False), "fdr": (1e-6, 0.5, False), "min_peers": (5, 200, True), "min_group": (6, 500, True), "min_obs": (5, 60, True),
                     "min_years": (4, 60, True), "limit": (1, 2000, True)},
        "signals": {"n_firms": (1, CAPS["n_firms"], True), "n_years": (2, CAPS["n_years"], True), "seed": (0, 10 ** 6, True), "manipulators": (0, CAPS["n_firms"], True), "manip_start": (1, 40, True), "manip_size": (0, 1, False),
                    "default_lag_days": (0, 400, True), "window": (2, 40, True), "min_obs": (2, 40, True), "min_group": (5, 500, True), "lookback_days": (7, 730, True), "min_train": (8, 200, True), "coef": (0.0, 2.0, False),
                    "n_quarters": (40, 400, True), "limit": (1, 2000, True)},
        "factors": {"n_firms": (1, CAPS["n_firms"], True), "n_years": (2, CAPS["n_years"], True), "seed": (0, 10 ** 6, True), "manipulators": (0, CAPS["n_firms"], True), "manip_start": (1, 40, True), "manip_size": (0, 1, False),
                    "default_lag_days": (0, 400, True), "gamma": (-0.5, 0.5, False), "sigma": (1e-4, 1.0, False), "persistence": (0.0, 0.95, False), "alpha": (0.001, 0.5, False), "n_dates": (36, 240, True), "rho": (0.05, 0.95, False),
                    "sigma_daily": (1e-4, 0.5, False), "adv": (1e3, 1e14, False), "impact": (0.01, 10.0, False), "linear_cost": (0.0, 0.1, False)},
        "valuation": {"n_firms": (1, CAPS["n_firms"], True), "n_years": (2, CAPS["n_years"], True), "seed": (0, 10 ** 6, True), "manipulators": (0, CAPS["n_firms"], True), "manip_start": (1, 40, True), "manip_size": (0, 1, False),
                      "default_lag_days": (0, 400, True), "wacc": (0.0, 0.5, False), "limit": (1, 2000, True)},
        "events": {"n_firms": (10, 600, True), "n_days": (400, 3000, True), "event_effect": (-0.2, 0.2, False), "seed": (0, 10 ** 6, True), "est_start": (-400, -20, True), "est_end": (-300, -2, True), "win_start": (-20, 0, True),
                   "win_end": (0, 20, True), "event_variance_mult": (1.0, 25.0, False), "cutoff_hour": (0, 23, True), "n_suppliers": (5, 150, True), "n_customers": (3, 60, True), "kappa": (0.0, 1.0, False), "lookback": (1, 12, True),
                   "depth": (1, 4, True), "hops": (1, 10, True)},
        "adjust": {}}
    CHOICES = {"infra": {"source": ("simulated", "sec_fixtures", "user", "store"), "db": ("real", "demo"), "op": ("matrix", "plan", "align", "calendarize", "quarters", "frequency"), "country": ("US", "JP", "KR", "SG", "CN")},
               "earnings": {"source": ("simulated", "sec_fixtures", "user", "store"), "db": ("real", "demo"), "tata_method": ("cashflow", "balance_sheet"), "method": ("cashflow", "balance_sheet", "modified_jones")},
               "signals": {"source": ("simulated", "sec_fixtures", "user", "store"), "db": ("real", "demo"), "basis": ("annual", "quarterly"), "metric": tuple(sorted(SU.SURPRISE_METRICS))},
               "factors": {"source": ("simulated", "sec_fixtures", "user", "store"), "db": ("real", "demo"), "method": ("sequential", "symmetric")},
               "valuation": {"source": ("simulated", "sec_fixtures", "user", "store"), "db": ("real", "demo"), "multiple": tuple(sorted(VA.MULTIPLES))},
               "events": {"op": ("overall", "sections", "customers", "suppliers", "concentration", "neighbours", "propagate", "customer_momentum")}, "adjust": {}}

    def _keys(self, name: str) -> set:
        return {"infra": self.INFRA_KEYS, "adjust": self.ADJUST_KEYS, "earnings": self.EARN_KEYS, "signals": self.SIG_KEYS, "factors": self.FACT_KEYS, "valuation": self.VAL_KEYS, "events": self.EVENT_KEYS}[name]

    def _validate(self, name: str, body: dict) -> None:
        """Unknown settings, the kind, and EVERY numeric and choice setting present, strictly typed and in range, before any estimate or job: a request that would run as a job fails here, with a 400, never inside the job."""
        _only(body, self._keys(name), f"/api/fundlab/{name}")
        _choice(body, "kind", self.KINDS[name], self.DEFAULT_KIND[name])
        for k, (lo, hi, integer) in self.NUMERIC[name].items():
            if k in body:
                _num(body, k, None, lo, hi, integer)
        for k, opts in self.CHOICES[name].items():
            if k in body:
                _choice(body, k, opts, opts[0])
        if "n_firms" in self.NUMERIC[name] and name != "events" and "manipulators" in body and "n_firms" in body and body["manipulators"] > body["n_firms"]:
            raise ApiError("manipulators cannot exceed n_firms")
        if name == "infra" and "tolerances" in body:
            tol = body["tolerances"]
            if not isinstance(tol, dict) or len(tol) > 20:
                raise ApiError("tolerances must be an object {identity: tolerance}")
            for k, v in tol.items():
                _num({k: v}, k, None, 0.0, 0.5)
        if name == "events":
            for k in ("old", "new", "text", "previous"):
                if body.get(k) is not None:
                    if not isinstance(body[k], str):
                        raise ApiError(f"{k} must be text")
                    if len(body[k]) > 400_000 or TX.count_words(body[k]) > WORD_CAP:
                        raise ApiError(f"{k} has more than {WORD_CAP} words: cut the report by section (the cap is applied before any work)")
            if body.get("edges") is not None:
                self._check_edges(body)
            if body.get("returns") is not None:
                self._returns_frame(body)
            if body.get("op") == "customer_momentum" and (not body.get("edges") or body.get("returns") is None):
                raise ApiError("customer_momentum needs your relations (edges) and your returns")
        kind = body.get("kind", self.DEFAULT_KIND[name])
        if name == "factors":
            names = list(FL.FACTORS) + ["quality_composite"]
            fl = body.get("factors")
            if fl is not None and (not isinstance(fl, list) or not 1 <= len(fl) <= 20 or not all(isinstance(x, str) and x in names for x in fl) or len(set(fl)) != len(fl)):
                raise ApiError(f"factors must be a list of 1 to 20 distinct names from {names}")
            hz = body.get("horizons")
            if hz is not None and (not isinstance(hz, list) or not 3 <= len(hz) <= 11 or not all(isinstance(h, int) and not isinstance(h, bool) and 1 <= h <= 11 for h in hz)):
                raise ApiError("horizons must be 3 to 11 whole numbers from 1 to 11 (12 months or more are contaminated by the next filing)")
            od = body.get("order")
            if od is not None:
                use = fl if fl is not None else names
                if not isinstance(od, list) or not all(isinstance(x, str) for x in od) or sorted(od) != sorted(use):
                    raise ApiError("order must list each of the factors evaluated exactly once")
        if name == "signals" and kind == "nowcast" and body.get("y") is not None:
            y = _nums(body, "y", 20, 400, True)
            ind = _nums(body, "indicator", len(y), len(y), True)
        if name == "adjust" and body.get("kind") == "currency" and body.get("op", "convert") == "convert":
            FX.FxTable(pd.DataFrame(_dicts(body, "rates", CAPS["fx_rows"])))                      # raises ValueError (a 400) on a malformed table
            StatementBook.from_records(_dicts(body, "book_records", CAPS["records"]), None if body.get("default_lag_days") is None else _num(body, "default_lag_days", None, 0, 400, integer=True))

    def _check_edges(self, body: dict) -> None:
        GR.KnowledgeGraph().add(_dicts(body, "edges", CAPS["links"], 0))

    def _returns_frame(self, body: dict) -> pd.DataFrame:
        """Typed returns ``{"dates": [...], "series": {ticker: [...]}}`` as a frame; strictly typed, capped before allocation (at most 600 dates and 200 series)."""
        r = body.get("returns")
        if not isinstance(r, dict) or set(r) - {"dates", "series"} or not isinstance(r.get("dates"), list) or not isinstance(r.get("series"), dict):
            raise ApiError("returns must be an object {dates: [...], series: {ticker: [numbers]}}")
        dates, series = r["dates"], r["series"]
        if not 20 <= len(dates) <= 600 or not 2 <= len(series) <= 200:
            raise ApiError("returns need 20 to 600 dates and 2 to 200 series")
        try:
            idx = as_datetime_index([as_timestamp(d) for d in dates])
        except Exception:
            raise ApiError("returns.dates must be dates such as 2021-03-26") from None
        if not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ApiError("returns.dates must be increasing and distinct")
        cols = {}
        for k, v in series.items():
            if not isinstance(k, str) or not isinstance(v, list) or len(v) != len(dates):
                raise ApiError(f"returns.series[{k!r}] must be a list with one number per date")
            for x in v:
                if x is not None and (isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)) or not -0.95 <= float(x) <= 10):
                    raise ApiError(f"returns.series[{k!r}] must hold simple returns (numbers between -0.95 and 10) or null")
            cols[k] = [np.nan if x is None else float(x) for x in v]
        return pd.DataFrame(cols, index=idx)

    # measured cost: seconds = c0 + cR * rows/1000 + cD * filing_days + cX * X + cY * Y, least-squares fits to times measured on the development machine (tests/test_fund_lab_api.py re-checks them)
    COST: dict = {
        ("infra", "identities"): (0.05, 0.03764, 2e-05, 0.0, 0.0),
        ("infra", "confidence"): (0.12618, 0.04865, 0.0, 0.0, 0.0),
        ("infra", "provenance"): (0.05, 0.01507, 0.0, 0.0, 0.0),
        ("infra", "fiscal"): (0.05, 0.01191, 4e-05, 0.0, 0.0),
        ("infra", "summary"): (0.05, 0.01659, 0.0, 0.0, 0.0),
        ("earnings", "benford"): (0.05, 0.0164, 0.0, 0.0, 0.0),
        ("earnings", "anomalies"): (0.05, 0.04823, 0.00134, 0.0, 0.0),
        ("earnings", "beneish"): (0.05, 0.02151, 0.00057, 0.0, 0.0),
        ("earnings", "accruals"): (0.05, 0.01455, 0.00144, 0.0, 0.0),
        ("earnings", "quality"): (0.28572, 0.01291, 0.0, 0.0, 0.0),
        ("earnings", "dechow_dichev"): (0.05, 0.01441, 0.0005, 0.0, 0.0),
        ("signals", "surprise"): (0.3769, 0.03553, 0.0, 0.0, 0.0),
        ("signals", "financing"): (0.09542, 0.01931, 0.00065, 0.0, 0.0),
        ("signals", "momentum"): (0.05, 0.0179, 0.00012, 0.0, 0.0),
        ("valuation", "economic_profit"): (0.05, 0.01501, 0.00059, 0.0, 0.0),
        ("events", "event_study"): (0.15891, 0.0, 0.0, 0.0359, 0.0),
        ("events", "text_change"): (0.05, 0.0, 0.0, 0.012, 0.0),
        ("events", "mdna"): (0.05, 0.0, 0.0, 0.012, 0.0),
        ("events", "graph"): (0.41278, 0.0, 0.0, 0.07077, 0.0),
        ("signals", "nowcast"): (0.05, 0.0, 0.0, 0.09601, 0.0),
        ("signals", "revisions"): (0.10452, 0.0, 0.0, 0.00117, 0.0),
        ("adjust", "currency"): (0.05, 0.094, 0.0, 0.0255, 0.0),
        ("adjust", "segments"): (0.05, 0.09153, 0.0, 0.0, 0.0),
        ("factors", "*"): (0.4886, 0.00322, 0.035, 0.0476, 0.0182),
    }                                                                           # (c0, cR per 1000 rows, cD per filing day, cX, cY): see tests/test_fund_lab_api.py::test_every_route_estimate_is_within_a_factor_of_two

    def _book_features(self, body: dict) -> tuple[float, float, str]:
        """(rows, distinct annual filing days, source) of the book a request would build, without building a simulated one; a typed or stored book is built once and kept for the run."""
        src = _choice(body, "source", ("simulated", "sec_fixtures", "user", "store"), "simulated")
        if src == "simulated":
            n, y = _num(body, "n_firms", 30, 1, CAPS["n_firms"], integer=True), _num(body, "n_years", 8, 2, CAPS["n_years"], integer=True)
            return float(n * y * SIM_LINES), float(y), src
        book = self._build_book(body)
        self._cache[id(body)] = book
        f = book[0].frame
        return float(len(f)), float(f[f["fiscal_period"] == "FY"]["available_at"].nunique()), src

    def _estimate(self, name: str, body: dict) -> float:
        kind = body.get("kind", self.DEFAULT_KIND[name])
        if (name, kind) == ("factors", "definitions"):
            return 0.0
        R, D, X, Y = self._features(name, body)
        c = self.COST.get((name, kind)) or self.COST.get((name, "*")) or (0.05, 0.0, 0.0, 0.0, 0.0)
        return float(c[0] + c[1] * R / 1000.0 + c[2] * D + c[3] * X + c[4] * Y)

    def _features(self, name: str, body: dict) -> tuple[float, float, float, float]:
        kind = body.get("kind", self.DEFAULT_KIND[name])
        R = D = X = Y = 0.0
        if name == "infra" and kind in ("identities", "confidence", "provenance", "fiscal", "summary"):
            R, D, _ = self._book_features(body)
        elif name == "earnings" or (name == "signals" and kind in ("surprise", "financing", "momentum")) or (name == "valuation" and kind == "economic_profit"):
            R, D, _ = self._book_features(body)
        elif name == "factors" and kind != "definitions":
            R, D, _ = self._book_features(body)
            nf = len(body["factors"]) if isinstance(body.get("factors"), list) and 1 <= len(body["factors"]) <= 20 else 13
            X, Y = D * nf / 13.0, nf * (R / 1000.0) / 13.0 * _num(body, "n_dates", 108, 36, 240, integer=True) / 108.0
        elif name == "events":
            if kind == "event_study":
                X = _num(body, "n_firms", 150, 10, 600, integer=True) * _num(body, "n_days", 900, 400, 3000, integer=True) / 1e5
            elif kind in ("text_change", "mdna"):
                X = sum(TX.count_words(body[k]) for k in ("old", "new", "text", "previous") if isinstance(body.get(k), str)) / 1000.0
            elif kind == "graph":
                X = (_num(body, "n_suppliers", 40, 5, 150, integer=True) * _num(body, "n_customers", 15, 3, 60, integer=True) / 1000.0) if not body.get("edges") else len(body["edges"]) / 100.0
                if isinstance(body.get("returns"), dict) and isinstance(body["returns"].get("dates"), list) and isinstance(body["returns"].get("series"), dict):
                    X += len(body["returns"]["dates"]) * len(body["returns"]["series"]) / 20000.0
        elif name == "signals" and kind == "nowcast":
            X = (len(body["y"]) if isinstance(body.get("y"), list) else _num(body, "n_quarters", 80, 40, 400, integer=True)) / 100.0
        elif name == "signals" and kind == "revisions":
            X = len(body["estimates"]) / 1000.0 if isinstance(body.get("estimates"), list) else 0.0
        elif name == "adjust" and kind in ("currency", "segments", "actions"):
            R = float(len(body["book_records"]) if isinstance(body.get("book_records"), list) else len(body["records"]) if isinstance(body.get("records"), list) else 0)
            X = len(body["rates"]) / 1000.0 if isinstance(body.get("rates"), list) else 0.0
        return R, D, X, Y

    # ------------------------------------------------------------------------------------------------------------------------------ data
    def _store_book(self, body: dict) -> StatementBook:
        from ..fundamentals.store import FundamentalsStore
        from .fundamentals_api import DEMO_FILE
        db = _choice(body, "db", ("real", "demo"), "real")
        path = self.app.root / DEMO_FILE if db == "demo" else self.app.root / "data" / "user" / "fundamentals.db"
        if not path.exists():
            raise ApiError(f"the {db} fundamentals database does not exist yet: import statements in the Fundamentals tab first")
        return StatementBook.from_store(FundamentalsStore(path))

    def _book(self, body: dict) -> tuple[StatementBook, str, str]:
        hit = self._cache.pop(id(body), None)                                  # built while the cost was estimated
        return hit if hit is not None else self._build_book(body)

    def _build_book(self, body: dict) -> tuple[StatementBook, str, str]:
        src = _choice(body, "source", ("simulated", "sec_fixtures", "user", "store"), "simulated")
        if src == "simulated":
            n, y = _num(body, "n_firms", 30, 1, CAPS["n_firms"], integer=True), _num(body, "n_years", 8, 2, CAPS["n_years"], integer=True)
            m = _num(body, "manipulators", 0, 0, n, integer=True)
            book = simulate_world(n, y, _num(body, "seed", 0, 0, 10 ** 6, integer=True), m, _num(body, "manip_start", 4, 1, 40, integer=True), _num(body, "manip_size", 0.12, 0.0, 1.0), lag_jitter=0)
            return book, "simulated", f"SIMULATED: {n} companies over {y} years, identities exact, {m} planted manipulators"
        if src == "sec_fixtures":
            t = body.get("tickers", list(SEC_TICKERS))
            if not isinstance(t, list) or not t or not all(isinstance(x, str) and x in SEC_TICKERS for x in t):
                raise ApiError(f"tickers must be a list from {list(SEC_TICKERS)}")
            return StatementBook.from_sec_fixtures(tuple(dict.fromkeys(t))), "platform", "HISTORICAL: real SEC annual statements (2016 on) bundled for tests; a few companies, not a sample"
        if src == "store":
            return self._store_book(body), "platform", "the platform's own fundamentals database (statements as imported)"
        recs = _dicts(body, "records", CAPS["records"])
        lag = body.get("default_lag_days")
        lag = None if lag is None else _num(body, "default_lag_days", None, 0, 400, integer=True)
        try:
            return StatementBook.from_records(recs, lag), "user_file", f"your {len(recs)} typed records"
        except BookError as e:
            raise ApiError(str(e)) from None

    def _day(self, body: dict, book: StatementBook):
        d = _date(body, "day")
        return d if d is not None else book.frame["available_at"].max()

    # ------------------------------------------------------------------------------------------------------------------------------ 15.1
    INFRA_KEYS = SOURCE_KEYS | {"kind", "tolerances", "metrics", "ticker", "op", "period_end", "country", "fiscal_period", "metric", "cal_year", "at", "year_end_month", "kind2", "limit"}

    def _run_infra(self, body: dict) -> dict:
        _only(body, self.INFRA_KEYS, "/api/fundlab/infra")
        kind = _choice(body, "kind", ("summary", "identities", "confidence", "provenance", "fiscal", "jurisdictions"), "summary")
        if kind == "jurisdictions":
            op = _choice(body, "op", ("matrix", "plan"), "matrix")
            if op == "matrix":
                return self._env("fundlab_jurisdictions", {"view": "matrix", **JU.support_matrix({})}, "platform", ["No live request was made to any regulator; regime text is unverified."])
            return self._env("fundlab_jurisdictions", {"view": "plan", **JU.ingestion_plan(_choice(body, "country", ("US", "JP", "KR", "SG", "CN"), "US"), _choice(body, "kind2", ("annual", "interim", "quarterly"), "annual"), {})}, "platform")
        book, src, desc = self._book(body)
        day = self._day(body, book)
        warn = []
        if kind == "summary":
            f = book.as_of(day)
            data = {"view": "summary", "description": desc, "as_of": str(day.date()), "companies": book.tickers[:200], "n_companies": len(book.tickers), "rows_public": int(len(f)), "rows_total": int(len(book.frame)),
                    "periods": sorted(book.frame["fiscal_period"].unique()), "estimated_date_share": float(book.frame["availability_estimated"].mean()), "coverage": JU.book_coverage(book)["rows"][:100],
                    "first_period": str(book.frame["period_end"].min().date()), "last_available": str(book.frame["available_at"].max().date())}
            return self._env("fundlab_summary", data, src, warn)
        if kind == "identities":
            tol = body.get("tolerances", {})
            if not isinstance(tol, dict):
                raise ApiError("tolerances must be an object {identity: tolerance}")
            r = ID.validate(book, day, None, {k: _num({k: v}, k, 0, 0, 0.5) for k, v in tol.items()})
            r["checks"] = r["checks"][:_num(body, "limit", 400, 1, 2000, integer=True)]
            warn.append("A failed identity can be the source's mapping (net income attributable to the parent, a bank's cash definition) and not an error in the filing: read the detail column.")
            return self._env("fundlab_identities", {"view": "identities", "description": desc, **r}, src, warn)
        if kind == "confidence":
            c = ID.book_confidence(book, day)
            s = c["score"].describe().to_dict() if len(c) else {}
            data = {"view": "confidence", "description": desc, "summary": s, "by_method": c.groupby("method")["score"].mean().to_dict() if len(c) else {}, "lowest": c.sort_values("score").head(40).to_dict("records") if len(c) else [],
                    "heuristic": True, "calibrated": False, "weights": ID.WEIGHTS, "priors": ID.METHOD_PRIOR}
            return self._env("fundlab_confidence", data, src, ["The score is a heuristic sum of log-odds with documented weights; it is NOT calibrated against labelled extraction errors."])
        if kind == "provenance":
            tk = body.get("ticker")
            if not isinstance(tk, str) or tk not in book.tickers:
                raise ApiError(f"ticker must be one of {book.tickers[:30]}")
            ms = body.get("metrics")
            if ms is not None and (not isinstance(ms, list) or len(ms) > 60 or not all(isinstance(m, str) and m in canonical.METRICS for m in ms)):
                raise ApiError("metrics must be a list of canonical metric codes")
            r = ID.provenance_report(book, day, tk, ms)
            r["figures"] = r["figures"][:_num(body, "limit", 200, 1, 1000, integer=True)]
            return self._env("fundlab_provenance", {"view": "provenance", "description": desc, **r}, src)
        # fiscal
        op = _choice(body, "op", ("align", "calendarize", "quarters", "frequency"), "frequency")
        if op == "align":
            ye = body.get("year_end_month")
            ye = None if ye is None else _num(body, "year_end_month", None, 1, 12, integer=True)
            end = _date(body, "period_end")
            if end is None:
                raise ApiError("period_end is required")
            return self._env("fundlab_fiscal", {"view": "align", **FI.align(end, ye)}, "user_file")
        tk = body.get("ticker")
        if not isinstance(tk, str) or tk not in book.tickers:
            raise ApiError(f"ticker must be one of {book.tickers[:30]}")
        if op == "frequency":
            return self._env("fundlab_fiscal", {"view": "frequency", "description": desc, **FI.reporting_frequency(book, tk)}, src)
        metric = _choice(body, "metric", sorted(canonical.METRICS), "revenue")
        if op == "quarters":
            q = FI.standalone_quarters(book, day, tk, metric)
            return self._env("fundlab_fiscal", {"view": "quarters", "description": desc, **q, "ttm": FI.ttm(book, day, tk, metric)}, src)
        kind3 = "flow" if canonical.METRICS[metric].kind in ("flow", "per_share") else "stock"
        panel = FI.calendarize_book(book, day, metric, kind3, [tk])
        rows = [] if panel.empty else [{"calendar_year": int(i), "value": float(v), "known_from": str(panel.attrs["known_from"].loc[i, tk])} for i, v in panel[tk].dropna().items()]
        return self._env("fundlab_fiscal", {"view": "calendarize", "description": desc, "metric": metric, "basis": kind3, "rows": rows, "assumption": "flows spread uniformly over each fiscal year; stocks interpolated linearly"}, src)

    ADJUST_KEYS = {"kind", "op", "values", "inputs", "rates", "target", "records", "customers", "splits", "ticker", "period_end", "day", "metric", "price", "price_day", "shares", "shares_period_end", "drift_tolerance",
                   "standards", "tolerance", "segment", "tickers", "db", "v0", "v1", "rate0", "rate1", "ni", "change_in_equity", "avg", "opening", "closing", "currency", "source", "book_records", "default_lag_days", "fiscal_period"}

    def _run_adjust(self, body: dict) -> dict:
        _only(body, self.ADJUST_KEYS, "/api/fundlab/adjust")
        kind = _choice(body, "kind", ("standards", "currency", "segments", "actions"), "standards")
        if kind == "standards":
            op = _choice(body, "op", ("differences", "lifo", "development", "lease", "cashflow"), "differences")
            if op == "differences":
                st = body.get("standards")
                if st is not None and (not isinstance(st, list) or not all(isinstance(s, str) for s in st)):
                    raise ApiError("standards must be a list of names")
                return self._env("fundlab_standards", {"view": "differences", **ST.differences(st)}, "platform", ["The difference table is from the author's general knowledge; no standard text was read."])
            v = body.get("values")
            if not isinstance(v, dict) or len(v) > 20:
                raise ApiError("values must be an object of named numbers")
            fn = {"lifo": ST.lifo_to_fifo, "development": ST.capitalised_development, "lease": ST.operating_lease, "cashflow": ST.cash_flow_classification}[op]
            return self._env("fundlab_standards", {"view": op, "result": fn(**v)}, "user_file", ["First-order arithmetic on the disclosures you typed; tax effects other than the LIFO reserve are not modelled."])
        if kind == "currency":
            op = _choice(body, "op", ("growth", "translation", "convert"), "convert")
            if op == "growth":
                return self._env("fundlab_currency", {"view": "growth", **FX.growth_decomposition(*(_num(body, k, None, 1e-12, 1e18) for k in ("v0", "v1", "rate0", "rate1")))}, "user_file")
            if op == "translation":
                return self._env("fundlab_currency", {"view": "translation", **FX.translation_difference(_num(body, "ni", None, -1e18, 1e18), _num(body, "change_in_equity", None, -1e18, 1e18), _num(body, "avg", None, 1e-9, 1e9),
                                                                                                 _num(body, "opening", None, 1e-9, 1e9), _num(body, "closing", None, 1e-9, 1e9))}, "user_file")
            rows = _dicts(body, "rates", CAPS["fx_rows"])
            fx = FX.FxTable(pd.DataFrame(rows))
            recs = _dicts(body, "book_records", CAPS["records"])
            book = StatementBook.from_records(recs, None if body.get("default_lag_days") is None else _num(body, "default_lag_days", None, 0, 400, integer=True))
            target = body.get("target", "USD")
            if not isinstance(target, str) or not 3 <= len(target) <= 4:
                raise ApiError("target must be a currency code")
            day = _date(body, "day") or book.frame["available_at"].max()
            out = FX.convert_book(book, fx, target, day, None, ("FY", "Q1", "Q2", "Q3", "Q4", "H1", "H2"))
            frame = out["book"].frame if out["book"] is not None else pd.DataFrame()
            return self._env("fundlab_currency", {"view": "convert", "target": target, "converted": out["converted"], "unconverted": out["unconverted"][:50],
                                                  "rows": frame[["ticker", "period_end", "metric_code", "value", "currency", "source_ref"]].head(300).to_dict("records") if len(frame) else []}, "user_file",
                             ["Flows are converted at the average rate of the period, stocks at the closing rate, shares not at all; no rate after the day is used."])
        if kind == "segments":
            op = _choice(body, "op", ("reconcile", "concentration", "growth", "customers"), "concentration")
            if op == "customers":
                return self._env("fundlab_segments", {"view": "customers", **SG.customers(_dicts(body, "customers", 200))}, "user_file")
            sb = SG.SegmentBook.from_records(_dicts(body, "records", CAPS["records"]))
            tk = str(body.get("ticker", ""))
            day = _date(body, "day") or sb.frame["available_at"].max()
            if tk not in set(sb.frame["ticker"]):
                raise ApiError("ticker must be one of the tickers in the records")
            pe = _date(body, "period_end") or sb.frame[sb.frame["ticker"] == tk]["period_end"].max()
            if op == "concentration":
                return self._env("fundlab_segments", {"view": "concentration", **SG.concentration(sb, day, tk, pe, _choice(body, "metric", SG.METRICS, "revenue"))}, "user_file")
            if op == "growth":
                return self._env("fundlab_segments", {"view": "growth", **SG.growth(sb, day, tk, str(body.get("segment", "")), _choice(body, "metric", SG.METRICS, "revenue"))}, "user_file")
            book = StatementBook.from_records(_dicts(body, "book_records", CAPS["records"]))
            return self._env("fundlab_segments", {"view": "reconcile", **SG.reconcile(sb, book, day, tk, pe, _num(body, "tolerance", 0.005, 0, 0.5))}, "user_file")
        splits = body.get("splits", [])
        if not isinstance(splits, list) or len(splits) > 100:
            raise ApiError("splits must be a list of {date, ratio} (at most 100)")
        op = _choice(body, "op", ("adjust", "reconcile_shares", "eps_check", "market_cap"), "adjust")
        try:
            if op == "adjust":
                pe, day = _date(body, "period_end"), _date(body, "day")
                if pe is None or day is None:
                    raise ApiError("period_end and day are required")
                v = _num(body, "price", None, -1e18, 1e18)
                return self._env("fundlab_actions", {"view": "adjust", "per_share": AC.adjust_per_share(v, pe, day, splits), "shares_factor": AC.cumulative_ratio(splits, pe, day), "as_of": str(day.date())}, "user_file")
            if op == "market_cap":
                return self._env("fundlab_actions", {"view": "market_cap", **AC.market_cap(_num(body, "price", None, 1e-12, 1e12), _date(body, "price_day"), _num(body, "shares", None, 1e-9, 1e15), _date(body, "shares_period_end"), splits)}, "user_file")
            if body.get("source") not in ("sec_fixtures", "store", "user"):
                raise ApiError("reconcile_shares and eps_check need source sec_fixtures, store or user (with records)")
            book, src, desc = self._book(body)
            tk = body.get("ticker")
            if tk not in book.tickers:
                raise ApiError(f"ticker must be one of {book.tickers[:30]}")
            day = self._day(body, book)
            if op == "reconcile_shares":
                return self._env("fundlab_actions", {"view": "reconcile_shares", "description": desc, **AC.reconcile_shares(book, day, tk, splits, _num(body, "drift_tolerance", 0.10, 0, 1))}, src)
            return self._env("fundlab_actions", {"view": "eps_check", "description": desc, **AC.eps_check(book, day, tk, _num(body, "tolerance", 0.05, 0, 1))}, src)
        except AC.ActionError as e:
            raise ApiError(str(e)) from None

    # ------------------------------------------------------------------------------------------------------------------------------ 15.2 earnings
    EARN_KEYS = SOURCE_KEYS | {"kind", "digits", "threshold", "fdr", "min_peers", "tata_method", "method", "min_group", "ticker", "min_obs", "min_years", "limit"}

    def _run_earnings(self, body: dict) -> dict:
        _only(body, self.EARN_KEYS, "/api/fundlab/earnings")
        kind = _choice(body, "kind", ("benford", "anomalies", "beneish", "accruals", "dechow_dichev", "quality"), "beneish")
        book, src, desc = self._book(body)
        day = self._day(body, book)
        lim = _num(body, "limit", 200, 1, 2000, integer=True)
        warn = ["A screen is an association with the pattern of accounting that manipulators have shown: not evidence of manipulation and not a trading signal until tested out of sample."]
        try:
            if kind == "benford":
                r = ER.book_benford(book, day, None, _num(body, "digits", 1, 1, 2, integer=True))
                return self._env("fundlab_benford", {"view": "benford", "description": desc, **r}, src, warn)
            if kind == "anomalies":
                r = ER.ratio_anomalies(book, day, None, _num(body, "threshold", 3.5, 1.0, 20.0), _num(body, "fdr", 0.10, 1e-6, 0.5), _num(body, "min_peers", 15, 5, 200, integer=True))
                r["flagged"] = r["flagged"][:lim]
                return self._env("fundlab_anomalies", {"view": "anomalies", "description": desc, **r}, src, warn)
            if kind == "beneish":
                m = ER.beneish(book, day, None, _choice(body, "tata_method", ("cashflow", "balance_sheet"), "cashflow"))
                if m.empty:
                    raise ApiError("no company-year with a prior year is public on that day")
                ok = m.dropna(subset=["m_score"])
                data = {"view": "beneish", "description": desc, "coefficients": ER.BENEISH, "cutoff": ER.BENEISH_CUTOFF, "n_scored": int(len(ok)), "n_unscored": int(len(m) - len(ok)), "flagged": int(ok["flag"].sum()) if len(ok) else 0,
                        "rows": ok.sort_values("m_score", ascending=False).head(lim).drop(columns=["missing"]).to_dict("records"), "unscored": m[m["m_score"].isna()].head(30)[["ticker", "period_end", "missing"]].to_dict("records")}
                if src == "simulated" and book.truth:
                    lab = ok["ticker"].isin(book.truth)
                    if lab.any() and (~lab).any():
                        data["truth"] = {"auc_against_planted_manipulators": ER.auc(ok["m_score"], lab), "n_planted": len(book.truth)}
                return self._env("fundlab_beneish", data, src, warn + ["The published cutoff -1.78 is a rule of thumb for non-financial firms; the paper's tables were not read (coefficients confirmed in secondary sources)."])
            if kind == "accruals":
                method = _choice(body, "method", ("cashflow", "balance_sheet", "modified_jones"), "cashflow")
                if method == "modified_jones":
                    d = ER.modified_jones(book, day, None, _num(body, "min_group", 15, 6, 500, integer=True))
                    return self._env("fundlab_accruals", {"view": "modified_jones", "description": desc, "rows": d.sort_values("discretionary_accruals", ascending=False).head(lim).to_dict("records"), "n": int(len(d)),
                                                          "note": "estimated cross-sectionally per fiscal year across the companies public on the day; manipulators are part of the fit"}, src, warn)
                d = ER.sloan_accruals(book, day, None, method)
                return self._env("fundlab_accruals", {"view": method, "description": desc, "rows": d.sort_values("accruals", ascending=False).head(lim).to_dict("records"), "n": int(len(d))}, src, warn)
            if kind == "dechow_dichev":
                tk = body.get("ticker")
                if not isinstance(tk, str) or tk not in book.tickers:
                    raise ApiError(f"ticker must be one of {book.tickers[:30]}")
                return self._env("fundlab_accrual_quality", {"view": "dechow_dichev", "description": desc, **ER.dechow_dichev(book, day, tk, _num(body, "min_obs", 7, 5, 60, integer=True))}, src, warn)
            q = ER.earnings_quality(book, day, None, _num(body, "min_years", 6, 4, 60, integer=True))
            return self._env("fundlab_earnings_quality", {"view": "quality", "description": desc, "rows": q.sort_values("composite", ascending=False).head(lim).to_dict("records") if "composite" in q else q.head(lim).to_dict("records"), "n": int(len(q))}, src, warn)
        except (ER.EarningsError, SU.SurpriseError, BookError) as e:
            raise ApiError(str(e)) from None

    # ------------------------------------------------------------------------------------------------------------------------------ 15.2 signals
    SIG_KEYS = SOURCE_KEYS | {"kind", "metric", "basis", "window", "min_obs", "min_group", "estimates", "lookback_days", "y", "indicator", "min_train", "coef", "n_quarters", "limit", "start"}

    def _run_signals(self, body: dict) -> dict:
        _only(body, self.SIG_KEYS, "/api/fundlab/signals")
        kind = _choice(body, "kind", ("surprise", "financing", "momentum", "revisions", "nowcast"), "surprise")
        lim = _num(body, "limit", 200, 1, 2000, integer=True)
        try:
            if kind == "revisions":
                est = _dicts(body, "estimates", CAPS["estimates"])
                d = _date(body, "day")
                if d is None:
                    raise ApiError("day is required")
                r = SU.revisions(est, d, _num(body, "lookback_days", 90, 7, 730, integer=True))
                return self._env("fundlab_revisions", {"view": "revisions", "rows": r.head(lim).to_dict("records"), "n": int(len(r)), "as_of": str(d.date())}, "user_file",
                                 ["Analyst estimates are NOT held by the platform: these revisions come from the vintages you typed. Only estimates dated on or before the day are used."])
            if kind == "nowcast":
                if body.get("y") is not None:
                    y = pd.Series(_nums(body, "y", 20, 400, True), index=pd.period_range("1990Q1", periods=len(body["y"]), freq="Q"))
                    ind = pd.Series(_nums(body, "indicator", len(y), len(y), True), index=y.index)
                    src, desc = "user_file", f"your {len(y)} quarters"
                else:
                    n = _num(body, "n_quarters", 80, 40, 400, integer=True)
                    rng = np.random.default_rng(_num(body, "seed", 0, 0, 10 ** 6, integer=True))
                    coef = _num(body, "coef", 0.9, 0.0, 2.0)
                    season = np.sin(np.arange(n) * np.pi / 2)
                    ind_level = np.exp(np.cumsum(0.01 + 0.025 * rng.standard_normal(n)) + 0.2 * season)
                    yoy = np.log(ind_level)
                    base = 100 * np.exp(np.cumsum(0.01 + 0.005 * rng.standard_normal(n)) + 0.2 * season)
                    idx = pd.period_range("2000Q1", periods=n, freq="Q")
                    y, ind = pd.Series(base * np.exp(coef * (yoy - yoy.mean())), index=idx), pd.Series(ind_level, index=idx)
                    src, desc = "simulated", f"SIMULATED: {n} quarters, the indicator's true loading on growth is {coef:g}"
                r = SU.nowcast_backtest(y, ind, _num(body, "min_train", 20, 8, 200, integer=True))
                keep = {k: r[k] for k in ("n_forecasts", "rmse_drift", "rmse_own_history", "rmse_nowcast", "ratio", "ratio_vs_drift", "dm", "dm_vs_drift", "training", "index", "actual", "own_history", "nowcast")}
                return self._env("fundlab_nowcast", {"view": "nowcast", "description": desc, **keep}, src, ["The indicator is typed or simulated: the platform holds no alternative data. The test of value is against the company's own-history model."])
            book, src, desc = self._book(body)
            day = self._day(body, book)
            if kind == "surprise":
                s = SU.surprise_panel(book, day, _choice(body, "metric", sorted(SU.SURPRISE_METRICS), "revenue"), _choice(body, "basis", ("annual", "quarterly"), "annual"), None, _num(body, "window", 8, 2, 40, integer=True), _num(body, "min_obs", 4, 2, 40, integer=True))
                if s.empty:
                    raise ApiError("no surprise can be computed yet: each needs a year-ago value and at least min_obs earlier changes (more years, or a smaller min_obs)")
                top = s.reindex(s["sue"].abs().sort_values(ascending=False).index).head(lim)
                return self._env("fundlab_surprise", {"view": "surprise", "description": desc, "n": int(len(s)), "rows": top.drop(columns=[c for c in ("value",) if c in top.columns]).to_dict("records"),
                                                      "definition": "SUE = (change vs a year ago - mean of the previous changes) / their sd; the expectation uses only the past (model-based, not analyst-based)"}, src,
                                 ["A model-based surprise is not the analyst-forecast surprise of the literature."])
            if kind == "financing":
                f = SU.financing_panel(book, day, None, _num(body, "min_group", 15, 5, 500, integer=True))
                return self._env("fundlab_financing", {"view": "financing", "description": desc, "n": int(len(f)), "rows": f.sort_values("net_external_financing", ascending=False).head(lim).to_dict("records")}, src,
                                 ["Net equity issuance is the change in equity not explained by income and dividends, so it includes other comprehensive income."])
            m = SU.momentum_panel(book, day)
            return self._env("fundlab_momentum", {"view": "momentum", "description": desc, "n": int(len(m)), "rows": m.sort_values("momentum_composite", ascending=False).head(lim).to_dict("records")}, src)
        except (SU.SurpriseError, BookError, ER.EarningsError) as e:
            raise ApiError(str(e)) from None

    # ------------------------------------------------------------------------------------------------------------------------------ 15.2 factors
    FACT_KEYS = SOURCE_KEYS | {"kind", "factors", "gamma", "sigma", "persistence", "method", "order", "alpha", "n_dates", "rho", "sigma_daily", "adv", "impact", "linear_cost", "dry_run", "factor", "name", "limit", "horizons"}

    def _est_factors(self, body: dict) -> float:
        """Kept for callers of the earlier interface: the estimate of a factors request (see :meth:`_estimate`)."""
        self._validate("factors", body)
        return self._estimate("factors", body)

    def _run_factors(self, body: dict) -> dict:
        _only(body, self.FACT_KEYS, "/api/fundlab/factors")
        kind = _choice(body, "kind", ("definitions", "evaluate", "orthogonalise", "decay", "capacity", "handoff"), "evaluate")
        if kind == "definitions":
            return self._env("fundlab_factors", {"view": "definitions", "factors": [{"name": k, "family": v[0], "note": FL.SIGN_NOTE.get(k, "")} for k, v in FL.FACTORS.items()] + [{"name": "quality_composite", "family": "quality", "note": ""}]}, "platform")
        book, src, desc = self._book(body)
        names = body.get("factors", list(FL.FACTORS) + ["quality_composite"])
        if not isinstance(names, list) or not 1 <= len(names) <= 20 or not all(isinstance(x, str) and (x in FL.FACTORS or x == "quality_composite") for x in names):
            raise ApiError(f"factors must be a list of 1 to 20 names from {list(FL.FACTORS) + ['quality_composite']}")
        names = list(dict.fromkeys(names))
        gamma, sigma, rho = _num(body, "gamma", 0.01, -0.5, 0.5), _num(body, "sigma", 0.05, 1e-4, 1.0), _num(body, "persistence", 0.0, 0.0, 0.95)
        ev = FL.factor_events(book, names)
        if ev.empty:
            raise ApiError("no factor value could be computed: the statements lack the lines (need two consecutive years)")
        lo = ev["available_at"].min() + pd.Timedelta(days=30)
        hi = ev["available_at"].max() + pd.Timedelta(days=400)
        dates = pd.date_range(lo.normalize(), min(hi, lo + pd.DateOffset(months=_num(body, "n_dates", 108, 36, 240, integer=True))), freq="ME")
        panels = {n: FL.factor_panel(ev, n, dates) for n in names if (ev["factor"] == n).any()}
        warn = ["Returns are SIMULATED with a planted dependence on the first factor named: a positive control of the machinery, not a market result."]
        lead = next(iter(panels))
        seed = _num(body, "seed", 0, 0, 10 ** 6, integer=True)
        try:
            if kind == "evaluate":
                pl = FL.planted_returns(panels[lead], gamma, sigma, rho, seed)
                rep = FL.evaluate_family(panels, pl["forward"], pl["returns"], 1, _num(body, "alpha", 0.05, 0.001, 0.5))
                rows = [{k: r[k] for k in ("factor", "rank_ic", "ci_low", "ci_high", "t", "p_raw", "p_holm", "p_bh", "survives_holm", "survives_bh", "long_short", "turnover", "stable", "n_assets_median")} for r in rep["table"]]
                return self._env("fundlab_factor_eval", {"view": "evaluate", "description": desc, "planted_factor": lead, "planted_gamma": gamma, "n_tested": rep["n_tested"], "rows": rows, "note": rep["note"], "warning": rep["warning"], "mean_abs_correlation": rep["mean_abs_correlation"],
                                                         "max_pair_correlation": rep["max_pair_correlation"], "most_correlated_pair": rep["most_correlated_pair"], "collinear": rep["collinear"],
                                                         "sign_notes": {k: v for k, v in FL.SIGN_NOTE.items() if k in panels}}, "simulated", warn + ([rep["warning"]] if rep["collinear"] else []))
            if kind == "orthogonalise":
                if len(panels) < 2:
                    raise ApiError("orthogonalisation needs at least two factors")
                o = FL.orthogonalise(panels, _choice(body, "method", ("sequential", "symmetric"), "sequential"), body.get("order"))
                pl = FL.planted_returns(panels[lead], gamma, sigma, rho, seed)
                from ..alphalab import orthogonal as ao
                inc = {k: ao.incremental_ic(panels[k], {lead: panels[lead]}, pl["forward"]) for k in panels if k != lead}
                rows = [{"factor": k, "ic_before": v["ic_before"]["mean"], "ic_after": v["ic_after"]["mean"], "share_kept": v["share_kept"], "r2_on_lead": v["mean_r2_on_existing"]} for k, v in inc.items()]
                return self._env("fundlab_orthogonal", {"view": "orthogonalise", "description": desc, "planted_factor": lead, "mean_abs_correlation_before": o["mean_abs_correlation_before"], "mean_abs_correlation_after": o["mean_abs_correlation_after"],
                                                        "incremental": rows, "method": o["method"]}, "simulated", warn + ["The incremental rows show how much of each factor's IC survives once the planted factor is removed."])
            if kind == "decay":
                R = FL.planted_event_returns(ev, lead, pd.date_range(ev["available_at"].min().normalize(), periods=_num(body, "n_dates", 108, 36, 240, integer=True), freq="ME"), gamma, max(min(_num(body, "rho", 0.7, 0.05, 0.95), 0.95), 0.05), sigma, seed)
                hz = body.get("horizons", [1, 2, 3, 4, 6, 9])
                if not isinstance(hz, list) or not 3 <= len(hz) <= 11 or not all(isinstance(h, int) and not isinstance(h, bool) and 1 <= h <= 11 for h in hz):
                    raise ApiError("horizons must be 3 to 11 whole numbers from 1 to 11 (12 months or more are contaminated by the next filing)")
                a = FL.announcement_decay(ev, lead, R, tuple(sorted(set(hz))))
                return self._env("fundlab_decay", {"view": "decay", "description": desc, "planted_rho": _num(body, "rho", 0.7, 0.05, 0.95), "planted_half_life_months": math.log(2) / -math.log(_num(body, "rho", 0.7, 0.05, 0.95)), **a}, "simulated", warn)
            if kind == "capacity":
                pl = FL.planted_returns(panels[lead], gamma, sigma, rho, seed)
                c = FL.capacity_report(panels[lead], pl["returns"], _num(body, "sigma_daily", 0.02, 1e-4, 0.5), _num(body, "adv", 2e8, 1e3, 1e14), 12.0, _num(body, "impact", 1.0, 0.01, 10.0), _num(body, "linear_cost", 0.0, 0.0, 0.1))
                return self._env("fundlab_capacity", {"view": "capacity", "description": desc, "planted_factor": lead, **c}, "simulated", warn + ["Capacity rests on HYPOTHESISED market-impact coefficients."])
            pan = panels[lead]
            from ..alphalab import registry as reg
            info = pan.copy()
            first = ev[ev["factor"] == lead].groupby("ticker")["available_at"].min()
            for c in info.columns:
                info[c] = first.get(c, pd.NaT)
            chk = reg.pit_violations(pan, info.apply(as_datetime))
            data = {"view": "handoff", "description": desc, "factor": lead, "dates": int(len(pan)), "assets": int(pan.shape[1]), "pit_check": chk, "dry_run": True, "signal_panel": self._signal_panel(pan, src, lead, chk, book=book, alpha_assets=self._alpha_assets()),
                    "would_register": {"alpha_lab": f"fund_{lead}", "ml": "records (reference_date, value, available_at) for src.ml.pit.vintage_asof", "portfolio": "alphalab.calibrate walk-forward expected returns", "ledger": "alphalab.lifecycle.commit_signal"},
                    "note": "This endpoint performs a DRY RUN only: it checks that no value is dated before it was public. Register and commit from real, non-simulated data in the Alpha Lab; a simulated signal must never enter the prospective ledger."}
            return self._env("fundlab_handoff", data, src, warn if src == "simulated" else None)
        except (FL.FactorError, BookError) as e:
            raise ApiError(str(e)) from None

    def _alpha_assets(self) -> list[str]:
        """The assets of the Alpha Lab's sealed platform book (the bundled ETFs), or [] when it cannot be read: a fundamentals panel is scorable there only on the assets both labs hold."""
        try:
            return [str(c) for c in self.app.builder.default_tickers()]
        except Exception:                                                                    # noqa: BLE001 - the panel is then simply reported as not scorable
            return []

    @staticmethod
    def _signal_panel(pan: pd.DataFrame, src: str, name: str, pit_check: dict, book: StatementBook | None = None, alpha_assets: list | None = None) -> dict:
        """The factor panel as the external-signal text of the Alpha Lab (``fund_to_alpha``): the last 24 dates with at least five assets, each value public by its date (the dry-run check above found no violation, or no panel is
        offered). ``origin`` is what the statement book's own provenance proves (a book sealed by the platform's loaders and unchanged since: ``historical``; a seeded world: ``simulated``; anything else: ``typed``) and the
        panel travels with ``token``, an HMAC over the exact panel text, the origin, the book digest and the issue time that the Alpha Lab verifies server-side (:mod:`src.fundamentals.lab.panelseal`): the origin is no longer a
        label the sender writes. Universe: the Alpha Lab scores only the assets of its sealed platform book (bundled ETFs, which have no statements); when five or more of the panel's tickers are in that book the panel
        is restricted to them (``scorable_in_alpha_lab`` true), otherwise the full panel is offered for inspection with the reason it cannot be scored there (``universe_reason``). Nothing is fabricated to bridge the gap."""
        from ..fundamentals.lab import panelseal as PS
        from .integration_inputs import NAME_RE, panel_to_text

        viol = (pit_check or {}).get("violations", (pit_check or {}).get("n_violations", 0))
        if viol:
            return {"available": False, "reason": "the point-in-time check found values dated before they were public: the panel is not offered"}
        cols = [c for c in pan.columns if NAME_RE.match(str(c))]
        sub = pan[cols].dropna(how="all")
        sub = sub[sub.notna().sum(axis=1) >= 5].tail(24)
        if len(sub) < 1 or sub.shape[1] < 5:
            return {"available": False, "reason": "fewer than five assets with a value on any date"}
        held = [c for c in sub.columns if c in set(alpha_assets or [])]
        scorable = False
        if len(held) >= 5:
            narrowed = sub[held]
            narrowed = narrowed[narrowed.notna().sum(axis=1) >= 5]
            if len(narrowed):
                sub, scorable = narrowed, True
        reason = ("" if scorable else
                  f"the Alpha Lab scores only the assets of its sealed platform book ({len(alpha_assets or [])} bundled ETFs); {len(held)} of this panel's {sub.shape[1]} tickers are in it and five are needed on a date. "
                  "A company factor cannot be scored on ETF returns: scoring it needs the companies' own price history in the Alpha Lab's book, which the platform does not hold for them.")
        text = panel_to_text(sub)
        if len(text) > 110_000:
            return {"available": False, "reason": "the panel is too large to hand over in one request"}
        origin = PS.origin_of_source(book.source if book is not None else "unknown")
        first, last = str(as_timestamp(sub.index[0]).date()), str(as_timestamp(sub.index[-1]).date())
        token = PS.sign_panel(text, origin, book.digest() if book is not None else "", name, first, last) if book is not None else ""
        return {"available": True, "text": text, "origin": origin, "factor": name, "dates": int(len(sub)), "assets": int(sub.shape[1]), "first": first, "last": last, "token": token,
                "scorable_in_alpha_lab": scorable, "universe_reason": reason, "book_source": book.source if book is not None else "unknown",
                "token_note": "an HMAC over the exact panel text, its origin and the book digest, verified by the Alpha Lab; an integrity control against relabelling, not a security boundary (same-process code can mint one)"}

    # ------------------------------------------------------------------------------------------------------------------------------ 15.2 valuation
    VAL_KEYS = SOURCE_KEYS | {"kind", "equity_value", "debt_value", "tax_rate", "cost_of_debt", "cost_of_equity", "risk_free", "beta", "equity_risk_premium", "wacc", "waccs", "nopat", "invested_capital", "enterprise_value", "fcf0",
                              "rate", "years", "g_terminal", "price", "shares", "net_debt", "minority", "peers", "target", "multiple", "segments", "corporate_cost", "corporate_multiple", "market_ev", "consolidated", "limit", "prices"}

    def _run_valuation(self, body: dict) -> dict:
        _only(body, self.VAL_KEYS, "/api/fundlab/valuation")
        kind = _choice(body, "kind", ("wacc", "economic_profit", "reverse_dcf", "peers", "sotp", "segments"), "reverse_dcf")
        note = "A valuation is conditional on the inputs you typed (rates, growth, multiples); it is not a forecast and no input is estimated from market data."
        try:
            if kind == "wacc":
                kw = {k: _num(body, k, None, -10, 1e18, nullable=True) for k in ("cost_of_equity", "risk_free", "beta", "equity_risk_premium") if body.get(k) is not None}
                r = VA.wacc(_num(body, "equity_value", None, 1e-9, 1e18), _num(body, "debt_value", 0.0, 0.0, 1e18), _num(body, "tax_rate", 0.25, 0.0, 0.6), _num(body, "cost_of_debt", 0.05, 0.0, 1.0), **kw)
                data = {"view": "wacc", **r}
                if body.get("nopat") is not None:
                    data["sensitivity"] = VA.roic_wacc_sensitivity(_num(body, "nopat", None, -1e18, 1e18), _num(body, "invested_capital", None, 1e-9, 1e18), _nums(body, "waccs", 1, 40) if body.get("waccs") else [r["wacc"]]).to_dict("records")
                return self._env("fundlab_wacc", data, "user_file", [note])
            if kind == "reverse_dcf":
                if body.get("price") is not None:
                    r = VA.reverse_dcf_from_price(_num(body, "price", None, 1e-9, 1e12), _num(body, "shares", None, 1e-9, 1e15), _num(body, "net_debt", 0.0, -1e18, 1e18), _num(body, "minority", 0.0, 0.0, 1e18),
                                                  _num(body, "fcf0", None, 1e-9, 1e18), _num(body, "rate", 0.09, 0.0, 0.5), _num(body, "years", 10, 1, 100, integer=True), _num(body, "g_terminal", 0.02, -0.05, 0.1))
                else:
                    r = VA.reverse_dcf(_num(body, "enterprise_value", None, 1e-9, 1e18), _num(body, "fcf0", None, 1e-9, 1e18), _num(body, "rate", 0.09, 0.0, 0.5), _num(body, "years", 10, 1, 100, integer=True), _num(body, "g_terminal", 0.02, -0.05, 0.1))
                grid = [{"rate": rr, "implied_growth": VA.reverse_dcf(r["enterprise_value"], r["fcf0"], rr, r["years"], r["terminal_growth"])["implied_growth"]} for rr in (r["discount_rate"] - 0.02, r["discount_rate"], r["discount_rate"] + 0.02) if 0 < rr < 0.5 and rr > r["terminal_growth"]]
                return self._env("fundlab_reverse_dcf", {"view": "reverse_dcf", **r, "sensitivity_to_rate": grid}, "user_file", [note])
            if kind == "sotp":
                segs = _dicts(body, "segments", CAPS["segments"])
                r = VA.sotp(segs, _num(body, "net_debt", 0.0, -1e18, 1e18), _num(body, "minority", 0.0, 0.0, 1e18), _num(body, "shares", None, 1e-9, 1e15, nullable=True) if body.get("shares") is not None else None,
                            _num(body, "corporate_cost", 0.0, 0.0, 1e18), _num(body, "corporate_multiple", None, 0.0, 1e4, nullable=True) if body.get("corporate_multiple") is not None else None,
                            _num(body, "market_ev", None, 1e-9, 1e18, nullable=True) if body.get("market_ev") is not None else None)
                return self._env("fundlab_sotp", {"view": "sotp", **r}, "user_file", [note])
            if kind == "segments":
                segs = _dicts(body, "segments", CAPS["segments"])
                cons = body.get("consolidated")
                r = VA.segment_valuation(segs, _num(body, "net_debt", 0.0, -1e18, 1e18), _num(body, "minority", 0.0, 0.0, 1e18), _num(body, "shares", None, 1e-9, 1e15, nullable=True) if body.get("shares") is not None else None,
                                         cons if isinstance(cons, dict) else None)
                return self._env("fundlab_segment_valuation", {"view": "segments", **r}, "user_file", [note])
            if kind == "peers":
                peers = _dicts(body, "peers", CAPS["peers"], 3)
                tgt = body.get("target", {})
                if not isinstance(tgt, dict):
                    raise ApiError("target must be an object")
                r = VA.peer_relative(peers, tgt, _choice(body, "multiple", sorted(VA.MULTIPLES), "ev_ebitda"))
                return self._env("fundlab_peers", {"view": "peers", **r}, "user_file", [note])
            book, src, desc = self._book(body)
            day = self._day(body, book)
            r = VA.economic_profit(book, day, _num(body, "wacc", 0.08, 0.0, 0.5), body.get("tax_rate", "effective") if not isinstance(body.get("tax_rate", "effective"), bool) else "x")
            if r.empty:
                raise ApiError("no company-year with a prior year is public on that day")
            lim = _num(body, "limit", 200, 1, 2000, integer=True)
            data = {"view": "economic_profit", "description": desc, "wacc": _num(body, "wacc", 0.08, 0.0, 0.5), "n": int(len(r)), "share_creating_value": float(r["creates_value"].mean()),
                    "max_identity_residual": float(np.nanmax(np.abs(r["identity_residual"]))), "rows": r.sort_values("economic_profit", ascending=False).head(lim).to_dict("records")}
            return self._env("fundlab_economic_profit", data, src, [note, "Invested capital is taken at the start of the year; EP = (ROIC - WACC) x capital exactly."])
        except (VA.ValuationError, BookError) as e:
            raise ApiError(str(e)) from None

    # ------------------------------------------------------------------------------------------------------------------------------ 15.2 events, text, graph
    EVENT_KEYS = {"kind", "n_firms", "n_days", "event_effect", "seed", "est_start", "est_end", "win_start", "win_end", "event_variance_mult", "cutoff_hour", "old", "new", "op", "lexicon", "previous", "text", "edges", "returns", "day", "entity",
                  "depth", "shock", "hops", "supplier", "n_suppliers", "n_customers", "kappa", "lookback"}

    def _run_events(self, body: dict) -> dict:
        _only(body, self.EVENT_KEYS, "/api/fundlab/events")
        kind = _choice(body, "kind", ("event_study", "text_change", "mdna", "graph"), "event_study")
        try:
            if kind == "event_study":
                s = EV.simulate_panel(_num(body, "n_firms", 150, 10, 600, integer=True), _num(body, "n_days", 900, 400, 3000, integer=True), _num(body, "event_effect", 0.01, -0.2, 0.2), None, 0.0,
                                      _num(body, "seed", 0, 0, 10 ** 6, integer=True), 0.02, _num(body, "event_variance_mult", 1.0, 1.0, 25.0))
                r = EV.study(s["returns"], s["market"], s["events"], (_num(body, "est_start", -250, -400, -20, integer=True), _num(body, "est_end", -30, -300, -2, integer=True)),
                             (_num(body, "win_start", -1, -20, 0, integer=True), _num(body, "win_end", 1, 0, 20, integer=True)), cutoff_hour=_num(body, "cutoff_hour", 16, 0, 23, integer=True))
                r["events_table"] = r["events_table"][:100]
                return self._env("fundlab_event_study", {"view": "event_study", "description": f"SIMULATED panel: one filing event per firm, planted abnormal return {s['truth']['event_effect']:g} on day 0", **r}, "simulated",
                                 ["No price history for real filings is bundled: this is a demonstration of the estimator with a planted effect."])
            if kind in ("text_change", "mdna"):
                texts = {k: body.get(k) for k in ("old", "new", "text", "previous")}
                for k, v in texts.items():
                    if v is not None and (not isinstance(v, str) or len(v) > 400_000):
                        raise ApiError(f"{k} must be text of at most 400000 characters")
                if kind == "text_change":
                    if not texts["old"] or not texts["new"]:
                        raise ApiError("old and new text are required")
                    if _choice(body, "op", ("overall", "sections"), "overall") == "sections":
                        return self._env("fundlab_text", {"view": "sections", **TX.compare_sections(texts["old"], texts["new"])}, "user_file")
                    return self._env("fundlab_text", {"view": "overall", **TX.compare(texts["old"], texts["new"], 25)}, "user_file", ["A change in wording is not a change in the business; boilerplate and reordering move the measures."])
                if not texts["text"]:
                    raise ApiError("text is required")
                lex = body.get("lexicon")
                if lex is not None and not isinstance(lex, dict):
                    raise ApiError("lexicon must be an object {positive, negative, uncertainty}")
                return self._env("fundlab_mdna", {"view": "mdna", **TX.mdna_analysis(texts["text"], lex, texts["previous"])}, "user_file",
                                 ["With no lexicon the DEMO lexicon is used: it is not Loughran-McDonald and its tone numbers are not finance-valid."] if lex is None else None)
            edges = _dicts(body, "edges", CAPS["links"], 0) if body.get("edges") else None
            if edges is None:
                sc = GR.simulate_supply_chain(_num(body, "n_suppliers", 40, 5, 150, integer=True), _num(body, "n_customers", 15, 3, 60, integer=True), 160, _num(body, "kappa", 0.3, 0.0, 1.0), 0.05, _num(body, "seed", 0, 0, 10 ** 6, integer=True))
                kg = GR.KnowledgeGraph().add(sc["links"])
                sig = GR.customer_momentum(kg, sc["returns"], _num(body, "lookback", 1, 1, 12, integer=True))
                from ..alphalab.ic import ic_series
                ic = ic_series(sig[sc["suppliers"]].dropna(how="all"), sc["returns"].shift(-1)[sc["suppliers"]], min_assets=10)
                t = float(ic.mean() / ic.std() * math.sqrt(len(ic))) if len(ic) > 5 and ic.std() > 0 else float("nan")
                return self._env("fundlab_graph", {"view": "customer_momentum", "description": f"SIMULATED supply chain: {len(sc['suppliers'])} suppliers, {len(sc['customers'])} customers, planted loading {sc['truth']['kappa']:g}", "mean_ic": float(ic.mean()),
                                                   "t": t, "n_dates": int(len(ic)), "links": sc["links"][:50]}, "simulated", ["The platform holds no supply-chain data (the S7 supply-chain row is Blocked for the same reason)."])
            kg = GR.KnowledgeGraph().add(edges)
            day = _date(body, "day") or kg.edges["known_from"].max()
            if body.get("op") == "customer_momentum":
                rets = self._returns_frame(body)
                sig = GR.customer_momentum(kg, rets, _num(body, "lookback", 1, 1, 12, integer=True))
                sup = [c for c in sig.columns if sig[c].notna().any()]
                if len(sup) < 5:
                    raise ApiError(f"the signal exists for {len(sup)} supplier(s) in these returns; at least 5 are needed for a cross-sectional rank (a link needs its customer's and its supplier's returns, and must be known by the dates)")
                from ..alphalab.ic import ic_series
                ic = ic_series(sig[sup].dropna(how="all"), rets.shift(-1)[sup], min_assets=5).dropna()
                if len(ic) < 5:
                    raise ApiError("fewer than 5 dates have a cross-section of suppliers with a signal and a next-period return")
                t = float(ic.mean() / ic.std() * math.sqrt(len(ic))) if ic.std() > 0 else float("nan")
                last = sig[sup].dropna(how="all").iloc[-1].dropna().sort_values(ascending=False)
                return self._env("fundlab_graph", {"view": "customer_momentum_typed", "description": f"TYPED: your {len(edges)} relations and your returns ({len(rets)} dates, {rets.shape[1]} series); the signal uses only the links known on each date",
                                                   "n_suppliers_with_signal": len(sup), "n_dates": int(len(ic)), "mean_ic": float(ic.mean()), "ic_t": t, "last_signal": [{"supplier": k, "signal": float(v)} for k, v in last.head(30).items()]},
                                 "user_file", ["TYPED data: neither the relations nor the returns come from the platform (it holds no supply-chain data). The IC is an association over the dates you typed, not evidence of an alpha."])
            op = _choice(body, "op", ("customers", "suppliers", "concentration", "neighbours", "propagate", "customer_momentum"), "customers")
            ent = body.get("entity")
            if op != "propagate" and not isinstance(ent, str):
                raise ApiError("entity must be a name")
            if op == "customers":
                return self._env("fundlab_graph", {"view": "customers", "entity": ent, "customers": kg.customers_of(ent, day), "as_of": str(day.date())}, "user_file")
            if op == "suppliers":
                return self._env("fundlab_graph", {"view": "suppliers", "entity": ent, "suppliers": kg.suppliers_of(ent, day), "as_of": str(day.date())}, "user_file")
            if op == "concentration":
                return self._env("fundlab_graph", {"view": "concentration", **kg.concentration(ent, day)}, "user_file")
            if op == "neighbours":
                return self._env("fundlab_graph", {"view": "neighbours", **kg.neighbours(ent, day, _num(body, "depth", 1, 1, 4, integer=True))}, "user_file")
            shock = body.get("shock")
            if not isinstance(shock, dict) or not 1 <= len(shock) <= 100:
                raise ApiError("shock must be an object {entity: shock}")
            r = GR.propagate(kg.adjacency(day), shock, _num(body, "hops", 3, 1, 10, integer=True))
            return self._env("fundlab_graph", {"view": "propagate", "total": r["total"].to_dict(), "spectral_radius": r["spectral_radius"], "converges": r["converges"], "as_of": str(day.date())}, "user_file")
        except (EV.EventError, TX.TextError, GR.GraphError) as e:
            raise ApiError(str(e)) from None
