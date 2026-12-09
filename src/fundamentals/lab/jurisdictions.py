"""International filing ingestion and the five-market support matrix (S15.1.01, S15.1.16, S15.1.02 reporting regimes).

The ingestion machinery already exists (country connectors in ``src/fundamentals/filings``, the importer in ``src/fundamentals/importer``): this module does not fetch anything. It reads the connector
registry and states, per jurisdiction and from the code, what a program may do (official API, open data, or links and files only), what is implemented, what needs a key, and what was and was not
checked live. The reporting-regime facts (standard, usual interim frequency, formats) are written from the author's general knowledge and are marked ``regime_verified: false``: no regulator page was
read for them in this session. Support for Singapore and China is deliberately "links and files a person chose": their exchanges and portals publish no interface for programs and restrict
automated collection (the connector code enforces this), so "where reliable sources and permissions allow" is, for those two markets, manual or PDF ingestion only.
"""

from __future__ import annotations

from ..filings import registry

REGIMES = {
    "US": {"market": "United States", "standards": ["US GAAP", "IFRS (foreign private issuers)"], "interim": "quarterly (10-Q) and annual (10-K)", "formats": ["ixbrl", "xbrl", "html"], "currency": "USD"},
    "JP": {"market": "Japan", "standards": ["J-GAAP", "IFRS (voluntary)", "US GAAP (few)"], "interim": "annual securities report; interim reports (the quarterly regime changed in 2024: not verified here)",
           "formats": ["xbrl", "pdf"], "currency": "JPY"},
    "KR": {"market": "South Korea", "standards": ["K-IFRS"], "interim": "quarterly (Q1, H1, Q3) and annual", "formats": ["json (OpenDART account API)", "html", "pdf"], "currency": "KRW"},
    "SG": {"market": "Singapore", "standards": ["SFRS(I) (IFRS-identical)"], "interim": "half-yearly and annual for most issuers (quarterly for some)", "formats": ["pdf"], "currency": "SGD"},
    "CN": {"market": "China (Mainland A-shares)", "standards": ["CAS (ASBE)", "IFRS (some H-share and cross-listed issuers)"], "interim": "annual, half-year, Q1 and Q3 reports", "formats": ["pdf"], "currency": "CNY"},
}
CHECKED_LIVE = {"esef": "an ESEF package was read and cross-checked (docs/fundamentals_audit.md)", "cvm": "open data read live (docs/fundamentals_audit.md)"}
NOT_CHECKED_LIVE = "no live request was made in this session: the platform has no network access to the regulators; behaviour is tested against stand-ins of the documented response shape"


def support_matrix(env: dict | None = None) -> dict:
    """Per target market: the connectors registered for it, what each lets a program do and whether it is usable (a key is present), plus the regime facts. Built from the registry, so it cannot drift from the code."""
    env = {} if env is None else env
    rows = []
    for cc, reg in REGIMES.items():
        conns = []
        for name in registry.for_country(cc):
            d = registry.make(name, None, env).describe()
            conns.append({"name": name, "label": d["label"], "discovery": d["discovery"], "formats": d["formats"], "key_env": d["key_env"], "usable_now": d["available"], "reason": d["reason"],
                          "terms_url": d["terms_url"], "live_check": CHECKED_LIVE.get(name, NOT_CHECKED_LIVE)})
        best = "api" if any(c["discovery"] == "api" for c in conns) else "open_data" if any(c["discovery"] == "open_data" for c in conns) else "links_only" if conns else "none"
        rows.append({"country": cc, **reg, "regime_verified": False, "connectors": conns, "best_access": best,
                     "support": {"api": "programmatic ingestion where the key is set", "open_data": "programmatic ingestion of published files", "links_only": "links and files a person chose; PDF extraction with review",
                                 "none": "no connector"}[best], "pdf_extraction": True, "manual_entry": True})
    other = [d for d in registry.describe(None, env) if not set(d["countries"]) & set(REGIMES)]
    return {"markets": rows, "other_connectors": [{"name": d["name"], "countries": d["countries"], "discovery": d["discovery"], "usable_now": d["available"]} for d in other],
            "note": "Reporting-regime text is not verified against regulator pages. Support for Singapore and China is links-and-files only by design (permissions)."}


def ingestion_plan(country: str, kind: str = "annual", env: dict | None = None) -> dict:
    """What a person does to bring one kind of report of one market into the book, in order, from the support matrix."""
    cc = str(country).upper()
    if cc not in REGIMES:
        raise ValueError(f"country must be one of {sorted(REGIMES)}")
    if kind not in ("annual", "interim", "quarterly"):
        raise ValueError("kind must be annual, interim or quarterly")
    row = next(r for r in support_matrix(env)["markets"] if r["country"] == cc)
    steps = []
    api = [c for c in row["connectors"] if c["discovery"] in ("api", "open_data")]
    if api:
        c = api[0]
        if c["usable_now"]:
            steps.append(f"List filings with the {c['label']} connector (Fundamentals > Data coverage > backfill) and import the draft.")
        else:
            steps.append(f"Set {c['key_env']} to enable the {c['label']} connector ({c['reason']}).")
    else:
        steps.append("The market has no interface for programs: download the report yourself from the exchange or company site.")
    steps += ["Add the file or link in Fundamentals > Report import (XBRL, iXBRL, HTML, PDF, Excel or CSV).", "Review the extracted figures and units; only confirmed figures enter research.",
              "Give the filing's real publication date: without it the figure is dated period end plus a conservative lag and flagged estimated."]
    return {"country": cc, "kind": kind, "steps": steps, "standards": row["standards"], "currency": row["currency"], "best_access": row["best_access"]}


def book_coverage(book) -> dict:
    """What a book holds per country and fiscal period type (a book of typed or imported statements): companies, periods and the share with an estimated availability date."""
    f = book.frame
    out = []
    for (c, p), g in f.groupby([f["country"].fillna("NA"), "fiscal_period"]):
        out.append({"country": c, "fiscal_period": p, "companies": int(g["ticker"].nunique()), "periods": int(g[["ticker", "period_end"]].drop_duplicates().shape[0]),
                    "estimated_dates": float(g["availability_estimated"].mean())})
    return {"rows": out}
