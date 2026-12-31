"""A point-in-time statement book: every figure with the day it became public, and the as-of query that research must go through.

A ``StatementBook`` wraps one long table (the columns of :mod:`src.fundamentals.pitstore`): company, fiscal period, period end, canonical metric, value, currency, ``vintage`` (0 original, later = restated),
``available_at`` (the first day the figure could be used) and whether that date was estimated. ``as_of(day)`` keeps only rows with ``available_at <= day`` and, per company/period/metric, the latest vintage
public by then, so a restatement filed after ``day`` is invisible (rewriting the future cannot change the answer: tested). Nothing is filled or interpolated.

Sources: a platform store (:meth:`from_store`, through :func:`pitstore.frame`), typed or uploaded records (:meth:`from_records`) and the real SEC company-facts files bundled for tests
(:meth:`from_sec_fixtures`, annual statements 2016 on: HISTORICAL data, a few companies). :func:`simulate_world` builds a SIMULATED panel of companies whose statements satisfy the accounting identities
exactly (the cash balance is the plug of the balance sheet and the cash flow statement is the indirect-method derivation), with optional planted earnings manipulation, for mechanism tests only.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import gzip
import hashlib
import hmac
import json
import math
import os
import secrets
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import canonical
from src.utils.timeparse import as_datetime, as_timestamp, utc_clock_timestamp

COLUMNS = ["security_id", "ticker", "country", "sector", "fiscal_year", "fiscal_period", "period_end", "provider", "vintage", "metric_code", "value", "currency", "available_at", "availability_estimated",
           "quality_flag", "source_metric", "source_ref", "accession", "extraction_method", "confidence"]
PERIOD_MONTHS = {"FY": 12, "H1": 6, "H2": 6, "Q1": 3, "Q2": 3, "Q3": 3, "Q4": 3, "Q3YTD": 9}
FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sec"


class BookError(ValueError):
    pass


# A signing key for provenance tokens. It is read from FUNDLAB_SIGNING_KEY or drawn at random for the life of the process: a token proves that a signal was built, in this process, from a book that the
# platform's own loaders sealed with a data source and whose rows have not changed since. It is NOT a defence against code that can read this module's memory; it stops accidental or careless relabelling.
_KEY = (os.environ.get("FUNDLAB_SIGNING_KEY") or "").encode() or secrets.token_bytes(32)


def sign_provenance(source: str, digest: str) -> str:
    return hmac.new(_KEY, f"{source}|{digest}".encode(), hashlib.sha256).hexdigest()


def verify_provenance(token) -> str | None:
    """The data source a provenance token proves, or None when the token is missing, malformed or not signed by this process."""
    if not isinstance(token, dict) or not all(isinstance(token.get(k), str) for k in ("source", "digest", "signature")):
        return None
    return token["source"] if hmac.compare_digest(token["signature"], sign_provenance(token["source"], token["digest"])) else None


def ts(x, naive_clock: str = "refuse") -> pd.Timestamp:
    """The instant ``x`` on the lab's naive-UTC clock: a zone-less clock TEXT is refused (``naive_clock='utc'`` is the explicit legacy policy), an aware value is converted to UTC before its zone is dropped."""
    try:
        t = utc_clock_timestamp(x, "date", BookError, naive_clock)
    except BookError as exc:
        raise BookError(f"not a date: {x!r} ({exc})") from None
    if pd.isna(t):
        raise BookError(f"not a date: {x!r}")
    return t


class StatementBook:
    def __init__(self, frame: pd.DataFrame):
        f = frame.copy()
        for c in COLUMNS:
            if c not in f.columns:
                f[c] = np.nan if c in ("confidence", "value") else (0 if c == "vintage" else None)
        f["period_end"] = as_datetime(f["period_end"])
        f["available_at"] = as_datetime(f["available_at"])
        f["vintage"] = f["vintage"].fillna(0).astype(int)
        f["availability_estimated"] = f["availability_estimated"].fillna(False).astype(bool)
        if f["ticker"].isna().any():
            raise BookError("every row needs a ticker")
        if len(f) and (f["available_at"] < f["period_end"]).any():
            bad = f[f["available_at"] < f["period_end"]].iloc[0]
            raise BookError(f"{bad['ticker']} {bad['metric_code']} period ending {bad['period_end'].date()} is dated available on {bad['available_at'].date()}, before the period ended: look-ahead in the source dates")
        self.frame = f[COLUMNS].reset_index(drop=True)
        self.truth: set = set()
        self.declared_source: str = "unknown"                                         # what the constructor says: simulated or user_file (anything else is unknown until the platform's own loaders SEAL the book)
        self._sealed: tuple | None = None                                                # (source, digest of the rows at the time), set only by seal(): platform_historical (bundled real filings) or platform (the database)

    def digest(self) -> str:
        cols = ["ticker", "period_end", "fiscal_period", "metric_code", "value", "vintage", "available_at"]
        return hashlib.sha256(pd.util.hash_pandas_object(self.frame[cols], index=False).to_numpy().tobytes()).hexdigest()

    def seal(self, source: str) -> "StatementBook":
        """Called by the platform's own loaders (``from_store``, ``from_sec_fixtures``): records the data source together with a digest of the rows. A later change of any row breaks the seal."""
        self._sealed = (source, self.digest())
        return self

    @property
    def source(self) -> str:
        if self._sealed is not None:
            return self._sealed[0] if self._sealed[1] == self.digest() else "unknown (rows changed after the book was sealed)"
        return self.declared_source

    def provenance(self) -> dict | None:
        """A signed token ``{source, digest, signature}`` for the book as it is now; the signature exists only for a sealed, unchanged book (and for a simulated or typed one, signed under its own label, so the
        prospective ledger can tell what it is refusing)."""
        src = self.source
        if src.startswith("unknown"):
            return None
        d = self.digest()
        return {"source": src, "digest": d, "signature": sign_provenance(src, d)}

    # ------------------------------------------------------------------------------------------------------------------------------ constructors
    @classmethod
    def from_store(cls, store, settings=None) -> "StatementBook":
        from .. import pitstore
        return cls(pitstore.frame(store, settings)).seal("platform")

    @classmethod
    def from_records(cls, records: list[dict], default_lag_days: int | None = None) -> "StatementBook":
        """``records``: dicts with ``ticker``, ``period_end``, ``metric`` (canonical code), ``value`` and a public date ``filed`` (usable from the next day) or ``available_at``; optional ``fiscal_period``
        (default FY), ``currency``, ``vintage``, ``country``, ``sector``, ``source``, ``confidence``. A record without a public date is refused unless ``default_lag_days`` is given, in which case it is
        dated period end plus that lag and flagged ``availability_estimated`` (never silently the period end)."""
        rows = []
        for k, r in enumerate(records):
            if not isinstance(r, dict):
                raise BookError(f"record {k} is not an object")
            for need in ("ticker", "period_end", "metric", "value"):
                if need not in r:
                    raise BookError(f"record {k} lacks {need!r}")
            v = r["value"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise BookError(f"record {k}: value must be a finite number")
            if r["metric"] not in canonical.METRICS:
                raise BookError(f"record {k}: unknown metric {r['metric']!r} (the canonical vocabulary has {len(canonical.METRICS)} codes)")
            end = ts(r["period_end"])
            est = False
            if r.get("available_at") is not None:
                avail = ts(r["available_at"])
            elif r.get("filed") is not None:
                avail = ts(r["filed"]) + pd.Timedelta(days=1)
            elif default_lag_days is not None:
                avail, est = end + pd.Timedelta(days=int(default_lag_days)), True
            else:
                raise BookError(f"record {k} has no public date (filed): give one or a default lag")
            fp = r.get("fiscal_period", "FY")
            if fp not in PERIOD_MONTHS:
                raise BookError(f"record {k}: fiscal_period must be one of {sorted(PERIOD_MONTHS)}")
            rows.append({"ticker": str(r["ticker"]), "country": r.get("country"), "sector": r.get("sector"), "fiscal_year": r.get("fiscal_year", end.year), "fiscal_period": fp,
                         "period_end": end, "provider": r.get("provider", "manual"), "vintage": int(r.get("vintage", 0)), "metric_code": r["metric"], "value": float(v), "currency": r.get("currency"),
                         "available_at": avail, "availability_estimated": est, "quality_flag": r.get("quality_flag", "ok"), "source_ref": r.get("source"), "confidence": r.get("confidence")})
        if not rows:
            raise BookError("no records")
        f = pd.DataFrame(rows)
        f["security_id"] = f["ticker"].astype("category").cat.codes + 1
        b = cls(f)
        b.declared_source = "user_file"
        return b

    @classmethod
    def from_sec_fixtures(cls, names=("AAPL", "WMT", "JPM")) -> "StatementBook":
        """HISTORICAL: annual statements of real companies from the SEC company-facts files bundled for tests (2016 on). Read through the platform's own provider and store."""
        from ..providers.sec_edgar import parse_companyfacts
        from ..store import CompanyProfile, FundamentalsStore
        with tempfile.TemporaryDirectory() as d:
            store = FundamentalsStore(Path(d) / "f.db")
            for t in names:
                path = FIXTURES / f"{t}.json.gz"
                if not path.exists():
                    raise BookError(f"no bundled SEC file for {t}")
                with gzip.open(path, "rt", encoding="utf-8") as h:
                    periods, _ = parse_companyfacts(json.load(h))
                sid = store.upsert_security(CompanyProfile("sec_edgar", t, t, name=t, exchange="US", country="US", currency="USD"))
                store.store_financials(sid, "sec_edgar", periods)
            b = cls.from_store(store)
            return b.seal("platform_historical")

    # ------------------------------------------------------------------------------------------------------------------------------ queries
    @property
    def tickers(self) -> list[str]:
        return sorted(self.frame["ticker"].unique())

    def as_of(self, day, fiscal_periods=None, tickers=None, metrics=None) -> pd.DataFrame:
        """The long table of what was public on ``day``: latest vintage per company/period/metric among rows with ``available_at <= day``."""
        d = ts(day)
        f = self.frame
        f = f[f["available_at"] <= d]
        if fiscal_periods is not None:
            f = f[f["fiscal_period"].isin(list(fiscal_periods))]
        if tickers is not None:
            f = f[f["ticker"].isin(list(tickers))]
        if metrics is not None:
            f = f[f["metric_code"].isin(list(metrics))]
        if f.empty:
            return f
        f = f.sort_values(["ticker", "fiscal_period", "period_end", "metric_code", "vintage", "available_at"])
        return f.drop_duplicates(["ticker", "fiscal_period", "period_end", "metric_code"], keep="last").reset_index(drop=True)

    def wide(self, day, fiscal_period: str = "FY", tickers=None) -> pd.DataFrame:
        """Index ``(ticker, period_end)``, one column per canonical metric, plus ``available_at`` (the latest of the row's figures: the row is usable only from then)."""
        f = self.as_of(day, [fiscal_period], tickers)
        if f.empty:
            return pd.DataFrame()
        w = f.pivot_table(index=["ticker", "period_end"], columns="metric_code", values="value", aggfunc="last")
        w["available_at"] = f.groupby(["ticker", "period_end"])["available_at"].max()
        for c in ("sector", "country"):
            w[c] = f.groupby(["ticker", "period_end"])[c].first()
        w.columns.name = None
        return w.sort_index()


    def pairs(self, day, fiscal_period: str = "FY", tickers=None) -> pd.DataFrame:
        """One row per company-year public on ``day`` with the prior year's figures alongside (columns ``X`` and ``X_p``; the prior year is the row 330 to 400 days earlier), ``available_at`` (the later of
        the two filings: the pair is usable only from then), ``ticker`` and ``period_end``."""
        w = self.wide(day, fiscal_period, tickers)
        if w.empty:
            return pd.DataFrame()
        w = w.reset_index().sort_values(["ticker", "period_end"])
        prev = w.copy()
        prev["period_end"] = prev["period_end"] + pd.DateOffset(years=1)
        m = w.merge(prev.drop(columns=[]), on="ticker", suffixes=("", "_p"))
        m = m[((m["period_end"] - m["period_end_p"]).abs() <= pd.Timedelta(days=35))]
        m["period_end_prior"] = m["period_end_p"] - pd.DateOffset(years=1)
        m["available_at"] = m[["available_at", "available_at_p"]].max(axis=1)
        return m.drop(columns=["period_end_p", "available_at_p"]).reset_index(drop=True)

    def vintages(self, ticker: str, metric: str, period_end) -> pd.DataFrame:
        f = self.frame
        sel = f[(f["ticker"] == ticker) & (f["metric_code"] == metric) & (f["period_end"] == ts(period_end))]
        return sel.sort_values("vintage")[["fiscal_period", "vintage", "value", "available_at", "provider"]].reset_index(drop=True)

    def with_rows(self, rows: pd.DataFrame) -> "StatementBook":
        b = StatementBook(pd.concat([self.frame, rows], ignore_index=True))
        b.truth = set(self.truth)
        b.declared_source = self.declared_source if self._sealed is None else "unknown"        # new rows: a sealed book is no longer sealed
        return b


# ---------------------------------------------------------------------------------------------------------------------------------- a simulated world
@checked_counts(non_negative=('lag_days', 'lag_jitter'), whole=('lag_days', 'lag_jitter'))
@checked_counts(positive=('n_firms','n_years'), non_negative=('lag_days','lag_jitter','manip_start'), whole=('n_firms','n_years','lag_days','lag_jitter','manip_start'), maximum={'lag_days': 36500, 'lag_jitter': 36500})
def simulate_world(n_firms: int = 40, n_years: int = 10, seed: int = 0, manipulators: int = 0, manip_start: int = 4, manip_size: float = 0.12, lag_days: int = 60, start_year: int = 2010,
                   fiscal_year_end_month: int = 12, lag_jitter: int = 0) -> StatementBook:
    """SIMULATED annual statements of ``n_firms`` companies over ``n_years`` that satisfy, exactly:

    assets = liabilities + equity; operating + investing + financing cash flow = change in cash (cash is the plug of the balance sheet, the cash flow statement is the indirect method); gross profit =
    revenue - cost of revenue; net income = pretax - tax. The first ``manipulators`` firms add fictitious credit sales (``manip_size`` of revenue, growing each year) from year ``manip_start``: revenue
    and receivables rise, no cost is booked, the cash is never collected, tax is paid in cash. Statements are public ``lag_days`` (plus up to ``lag_jitter`` random days) after the fiscal year end. ``book.truth`` holds the manipulators."""
    if not (1 <= n_firms <= 400 and 2 <= n_years <= 40 and 0 <= manipulators <= n_firms and 0 <= manip_size <= 1 and manip_start >= 1):
        raise BookError("n_firms 1..400, n_years 2..40, manipulators 0..n_firms, manip_size 0..1, manip_start at least 1")
    rng = np.random.default_rng(seed)
    jrng = np.random.default_rng(seed + 10_000)
    rows, truth = [], set()
    for i in range(n_firms):
        tk = f"S{i:03d}"
        sector = ["TECH", "IND", "CONS", "HLTH"][i % 4]
        manip = i < manipulators
        if manip:
            truth.add(tk)
        base0 = float(rng.uniform(300, 3000)) * 1e6
        gm, sga_r, mu_g = float(rng.uniform(0.25, 0.55)), float(rng.uniform(0.08, 0.2)), float(rng.uniform(0.02, 0.10))
        ppe0, gw = base0 * float(rng.uniform(0.3, 0.7)), base0 * 0.1
        debt0 = base0 * float(rng.uniform(0.1, 0.4))
        cogs0 = base0 * (1 - gm)
        prev = dict(base=base0, rev=base0, cumfake=0.0, ar=base0 * 0.15, inv=cogs0 * 0.2, ap=cogs0 * 0.13, ppe=ppe0, debt=debt0, cash=base0 * 0.1, shares=float(rng.uniform(50, 200)) * 1e6)
        prev["equity"] = prev["cash"] + prev["ar"] + prev["inv"] + ppe0 + gw - prev["ap"] - debt0
        prev["rre"] = prev["equity"] * 0.5
        for y in range(1, n_years + 1):
            yr = start_year + y - 1
            base = max(prev["base"] * (1 + mu_g + 0.04 * rng.standard_normal()), 1e6)
            fake = manip_size * base * (1 + 0.5 * (y - manip_start)) if manip and y >= manip_start else 0.0
            cumfake = prev["cumfake"] + fake
            revenue = base + fake
            gmy = min(max(gm + 0.01 * rng.standard_normal(), 0.1), 0.8)
            cogs, sga = base * (1 - gmy), base * sga_r
            dep = 0.06 * prev["ppe"]
            capex = dep + 0.2 * max(base - prev["base"], 0.0) + 0.01 * base
            ebit = revenue - cogs - sga - dep
            interest = 0.05 * prev["debt"]
            pretax = ebit - interest
            tax = 0.25 * max(pretax, 0.0)
            ni = pretax - tax
            ar = base * (0.15 + 0.005 * rng.standard_normal()) + cumfake
            inv = cogs * (0.2 + 0.01 * rng.standard_normal())
            ap = cogs * (0.13 + 0.01 * rng.standard_normal())
            ppe = prev["ppe"] + capex - dep
            debt = max(prev["debt"] * (1 + 0.03 * rng.standard_normal()) + 0.2 * max(capex - dep, 0.0), 0.0)
            div = 0.3 * max(ni, 0.0)
            issuance = 0.0 if rng.random() > 0.15 else 0.02 * prev["equity"]
            equity = prev["equity"] + ni - div + issuance
            cash = debt + ap + equity - (ar + inv + ppe + gw)
            floor = 0.05 * revenue
            if cash < floor:
                debt += floor - cash
                cash = floor
            cfo = ni + dep - (ar - prev["ar"]) - (inv - prev["inv"]) + (ap - prev["ap"])
            cfi, cff = -capex, (debt - prev["debt"]) - div + issuance
            shares = prev["shares"] * (1 + issuance / max(prev["equity"], 1.0))
            cur = dict(base=base, rev=revenue, cumfake=cumfake, ar=ar, inv=inv, ap=ap, ppe=ppe, debt=debt, cash=cash, shares=shares, equity=equity, rre=prev["rre"] + ni - div)
            end = as_timestamp(year=yr, month=fiscal_year_end_month, day=1) + pd.offsets.MonthEnd(0)
            avail = end + pd.Timedelta(days=lag_days + 1 + (int(jrng.integers(0, lag_jitter + 1)) if lag_jitter else 0))
            vals = {"revenue": revenue, "cost_of_revenue": cogs, "gross_profit": revenue - cogs, "selling_general_admin": sga, "operating_income": ebit, "interest_expense": interest,
                    "income_before_tax": pretax, "income_tax": tax, "net_income": ni, "cash": cash, "cash_and_equivalents": cash, "accounts_receivable": ar, "inventory": inv,
                    "current_assets": cash + ar + inv, "total_assets": cash + ar + inv + ppe + gw, "ppe": ppe, "goodwill": gw, "accounts_payable": ap, "current_liabilities": ap + 0.2 * debt,
                    "short_term_debt": 0.2 * debt, "long_term_debt": 0.8 * debt, "total_debt": debt, "total_liabilities": ap + debt, "shareholders_equity": equity, "retained_earnings": cur["rre"],
                    "operating_cash_flow": cfo, "capital_expenditure": capex, "depreciation_amortization": dep, "dividends_paid": div, "investing_cash_flow": cfi, "financing_cash_flow": cff,
                    "shares_outstanding": shares, "eps_diluted": ni / shares, "free_cash_flow": cfo - capex}
            for code, v in vals.items():
                rows.append({"ticker": tk, "country": "XX", "sector": sector, "fiscal_year": yr, "fiscal_period": "FY", "period_end": end, "provider": "simulated", "vintage": 0, "metric_code": code,
                             "value": float(v), "currency": "USD", "available_at": avail, "availability_estimated": False, "quality_flag": "ok"})
            prev = cur
    f = pd.DataFrame(rows)
    f["security_id"] = f["ticker"].astype("category").cat.codes + 1
    book = StatementBook(f)
    book.truth = truth
    book.declared_source = "simulated"
    return book
