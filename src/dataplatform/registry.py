"""The provider registry: ONE module, one row per (provider, dataset), with a licence record and an origin class (PHASE_II P24.01.01, P24.01.02, P24.01.03).

What a row says
---------------
``provider`` / ``dataset``       the key. ``asset_classes``, ``dataset_kind``, ``auth`` (``none`` / ``key`` / ``user-agent``), ``credential_env`` (the NAME of the variable, never a value), ``rate_limit`` (text) and
                                 ``rate_limit_documented`` (False when the repository holds no documented limit: the text then says so), ``pit_capability`` (are first-release timestamps served?), ``adapter_modules`` (dotted
                                 paths under ``src``; empty = the platform has no adapter for this row), ``status``.
``origin``                       ``historical`` | ``live_observation`` | ``user_provided`` | ``synthetic``. A synthetic row can never be read as historical: :func:`require_origin` refuses, and the raw store takes the origin
                                 from the registry, never from the caller.
``licence``                      a :class:`Licence`: terms URL, the date the terms were read, redistribution / commercial use (``yes`` | ``no`` | ``unknown``), attribution text, storage restriction, a ``verified`` flag.
                                 Rules enforced at construction: a row whose terms were not read (``verified`` False) can never say ``yes``; ``unknown`` is the explicit default, never ``yes``; a verified provider licence names
                                 its URL and the date it was read. The statuses are those of ``docs/phase_ii/part_a/data_sources_s24.md`` (investigation of 2026-12-22): this module does not decide any licence question.
                                 It is an engineering record, not legal advice.

Capability evidence (P24.01.03)
-------------------------------
The status vocabulary is the existing six of :mod:`src.marketdata.capability_registry`. :func:`capability_evidence` derives ONE status per row from (a) dated probe records, (b) recorded fixtures that exist
on disk and parse, (c) tests that name the adapter, and (d) the existing capability matrix, with these rules:

* ``verified_live`` needs a dated dataset-level probe (an answer that carried the fields the adapter reads). A probe older than :data:`STALE_AFTER_DAYS` (30) at ``as_of`` is DOWNGRADED to
  ``verified_recorded`` (a recorded fixture exists and a test uses it), else ``mock_tested`` (a test uses the adapter), else ``not_tested``; the row says it was downgraded. Reachability-only records (an HTTP 200
  from a time endpoint) never make a row ``verified_live``.
* A request the sandbox network refused (HTTP 403 / 451, an unreachable host, HTTP 429) is reported as ``observed_block`` with its date and code; it is NOT turned into ``unsupported``. ``unsupported`` is
  reserved for rows with no adapter or an endpoint the provider does not offer.
* Nothing here makes a request. Probe records are written by the optional ``scripts/probe_providers.py`` (never run by tests) and by hand from the investigation record.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from ..utils.timeparse import parse_time, refuse_naive_clock_time

STATUSES = ("verified_live", "verified_recorded", "mock_tested", "subscription_blocked", "unsupported", "not_tested")
STALE_AFTER_DAYS = 30
ORIGINS = ("historical", "live_observation", "user_provided", "synthetic")
AUTH_MODES = ("none", "key", "user-agent")
PIT_CAPABILITIES = ("first_release", "as_filed", "latest_only", "none", "not_applicable", "unknown")
ROW_STATUSES = ("implemented", "partial", "legacy", "demonstration", "no_adapter")
PERMISSIONS = ("yes", "no", "unknown")
LICENCE_BASES = ("provider_terms", "self_generated", "user_responsibility")
MAX_QUOTE = 300
RIGHT_FIELDS = ("redistribution", "commercial_use", "access", "storage", "research", "derived_outputs", "retention")
OPERATIONS = ("access", "storage", "research", "redistribution", "derived_outputs", "retention", "attribution")
# The owner's eleven operations (directive OD-09) as ADDITIVE vocabulary: each is evaluated through the registry rights it needs; no registry operation or Licence field is renamed or added, UNKNOWN stays denied.
# PROPOSED mapping (owner_decision_open): an owner operation is allowed only when EVERY registry operation listed for it is permitted.
OWNER_OPERATIONS = ("acquisition", "retention", "internal_research", "transformation", "derived_data_generation", "internal_display", "raw_data_export", "derived_result_export", "redistribution", "repository_bundling", "publication")
OWNER_OPERATION_MAP = {
    "acquisition": ("access",), "retention": ("retention",), "internal_research": ("research",), "transformation": ("research",), "derived_data_generation": ("derived_outputs",), "internal_display": ("research",),
    "raw_data_export": ("redistribution",), "derived_result_export": ("derived_outputs",), "redistribution": ("redistribution",), "repository_bundling": ("redistribution",), "publication": ("redistribution", "attribution"),
}
PROBE_KINDS = ("reachability", "dataset")
PROBE_OUTCOMES = ("answered", "blocked", "unreachable", "rate_limited", "not_entitled", "error")
ROOT = Path(__file__).resolve().parents[2]
PROBE_FILE = Path("config") / "provider_probes.json"
INVESTIGATION = "docs/phase_ii/part_a/data_sources_s24.md"


class RegistryError(ValueError):
    """A registry row, probe record or request that breaks the registry's rules."""


class LicenceError(PermissionError):
    """A refusal: the licence record does not allow what was asked (export, bundling) or is not known."""


def _stamp(x, name: str) -> str:
    return "" if x in (None, "") else str(parse_time(x, name, RegistryError).date())


@dataclass(frozen=True)
class Licence:
    """What is known about the terms of one provider dataset. ``unknown`` is explicit and is never read as permission."""

    terms_url: str = ""
    terms_read_on: str = ""                      # the date the terms page was read (ISO date); empty when it was not
    redistribution: str = "unknown"
    commercial_use: str = "unknown"
    access: str = "unknown"                      # rights registry (OD-09): each operation is yes | no | unknown, and unknown is DENIED by :func:`licence_gate`
    storage: str = "unknown"
    research: str = "unknown"
    derived_outputs: str = "unknown"
    retention: str = "unknown"
    attribution_required: str = "unknown"        # yes | no | unknown: the obligation must be known before anything is published
    attribution: str = ""
    storage_restriction: str = ""
    verified: bool = False                       # True only when the provider's own terms were read; False when they could not be
    basis: str = "provider_terms"
    note: str = ""
    reviewer: str = ""                           # who read the terms (a role or an investigation record, never an invented person); required for a verified provider licence
    reviewed_on: str = ""                        # ISO date of that review (normally equal to ``terms_read_on``)
    clause_ref: str = ""                         # the page section or clause the rights below rest on; required before any right may say ``yes`` on provider terms
    quotation: str = ""                          # a SHORT verbatim quotation of the clause (at most MAX_QUOTE characters); empty when only a summary was recorded

    def __post_init__(self):
        if len(self.quotation) > MAX_QUOTE:
            raise RegistryError(f"a licence quotation is at most {MAX_QUOTE} characters (record the clause reference, not the page)")
        object.__setattr__(self, "reviewed_on", _stamp(self.reviewed_on, "reviewed_on"))
        if any(getattr(self, f) not in PERMISSIONS for f in RIGHT_FIELDS + ("attribution_required",)):
            raise RegistryError(f"every right (and attribution_required) must be one of {PERMISSIONS}")
        if self.basis not in LICENCE_BASES:
            raise RegistryError(f"licence basis must be one of {LICENCE_BASES}")
        object.__setattr__(self, "terms_read_on", _stamp(self.terms_read_on, "terms_read_on"))
        today = datetime.now(timezone.utc).date().isoformat()
        for name in ("terms_read_on", "reviewed_on"):
            if getattr(self, name) > today:                                              # ISO dates compare as text; "" (not recorded) sorts first
                raise RegistryError(f"{name} {getattr(self, name)} is in the future: the evidence date of a licence record cannot post-date the record")
        if self.terms_read_on and self.reviewed_on and self.reviewed_on < self.terms_read_on:
            raise RegistryError("reviewed_on is earlier than terms_read_on: the terms cannot be reviewed before they were read")
        if not isinstance(self.verified, bool):
            raise RegistryError("licence.verified must be a boolean")
        if not self.verified and any(getattr(self, f) == "yes" for f in RIGHT_FIELDS):
            raise RegistryError("a licence whose terms were not read cannot grant any right: unknown is never defaulted to permitted")
        if self.verified and self.basis == "provider_terms" and not (self.terms_url and self.terms_read_on):
            raise RegistryError("a verified provider licence names its terms URL and the date the terms were read")
        if self.verified and self.basis == "provider_terms" and not self.reviewer:
            raise RegistryError("a verified provider licence names who reviewed the terms (a role or an investigation record)")
        if self.basis == "provider_terms" and any(getattr(self, f) == "yes" for f in RIGHT_FIELDS) and not self.clause_ref:
            raise RegistryError("a right may say 'yes' on provider terms only with the clause or section it rests on (clause_ref)")
        if self.basis == "self_generated" and self.verified is not True:
            raise RegistryError("a self-generated dataset's licence is its own: verified must be True")
        if not (self.note or self.terms_url or self.attribution or self.storage_restriction):
            raise RegistryError("a licence record is never empty: say what is known (the terms URL, or a note that the terms were not read)")

    @property
    def redistributable(self) -> bool:
        return self.verified and self.redistribution == "yes"

    def permits(self, operation: str) -> bool:
        """True only for an explicit, verified ``yes``. ``unknown`` and ``no`` are both denied (OD-09: an unknown permission is a denied one)."""
        if operation not in OPERATIONS:
            raise RegistryError(f"operation must be one of {OPERATIONS}")
        if operation == "attribution":
            return self.verified and self.attribution_required != "unknown"          # terms not read grants nothing, attribution included
        return self.verified and getattr(self, operation if operation != "redistribution" else "redistribution") == "yes"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ProviderRow:
    provider: str
    dataset: str
    asset_classes: tuple
    dataset_kind: str
    auth: str
    credential_env: str
    rate_limit: str
    rate_limit_documented: bool
    pit_capability: str
    adapter_modules: tuple
    status: str
    origin: str
    licence: Licence
    fixtures: tuple = ()                         # recorded responses, relative to the repository root
    test_tokens: tuple = ()                      # strings a test file contains when it exercises the adapter
    capability_keys: tuple = ()                  # (provider, dataset) pairs of the existing capability matrix that give evidence for this row
    note: str = ""

    def __post_init__(self):
        if not self.provider or not self.dataset:
            raise RegistryError("a registry row names its provider and dataset")
        if self.auth not in AUTH_MODES:
            raise RegistryError(f"{self.key}: auth must be one of {AUTH_MODES}")
        if self.origin not in ORIGINS:
            raise RegistryError(f"{self.key}: origin must be one of {ORIGINS}")
        if self.pit_capability not in PIT_CAPABILITIES:
            raise RegistryError(f"{self.key}: pit_capability must be one of {PIT_CAPABILITIES}")
        if self.status not in ROW_STATUSES:
            raise RegistryError(f"{self.key}: status must be one of {ROW_STATUSES}")
        if (self.auth == "key") != bool(self.credential_env):
            raise RegistryError(f"{self.key}: a keyed provider names its credential variable, and only a keyed one does")
        if self.status == "no_adapter" and self.adapter_modules:
            raise RegistryError(f"{self.key}: status no_adapter with adapter modules")
        if self.status != "no_adapter" and not self.adapter_modules:
            raise RegistryError(f"{self.key}: status {self.status} needs at least one adapter module")
        if not isinstance(self.licence, Licence) or not self.rate_limit:
            raise RegistryError(f"{self.key}: every row has a licence record and a rate-limit statement (say 'not documented' when it is)")
        if self.origin == "synthetic" and self.licence.basis != "self_generated":
            raise RegistryError(f"{self.key}: a synthetic row is generated by this repository")
        if self.licence.basis == "self_generated" and self.origin != "synthetic":
            raise RegistryError(f"{self.key}: only synthetic rows carry a self-generated licence")
        if self.origin == "user_provided" and self.licence.basis != "user_responsibility":
            raise RegistryError(f"{self.key}: a user-provided row leaves the licence to the user")
        object.__setattr__(self, "asset_classes", tuple(self.asset_classes))
        object.__setattr__(self, "adapter_modules", tuple(self.adapter_modules))

    @property
    def key(self) -> str:
        return f"{self.provider}/{self.dataset}"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["key"] = self.key
        return d


def _L(url="", read="", redistribution="unknown", commercial="unknown", attribution="", storage="", verified=False, basis="provider_terms", note="", **rights) -> Licence:
    """``storage`` here is the storage RESTRICTION text (kept for the earlier field name); the storage right is the keyword ``storage_right``."""
    if "storage_right" in rights:
        rights["storage"] = rights.pop("storage_right")
    return Licence(terms_url=url, terms_read_on=read, redistribution=redistribution, commercial_use=commercial, attribution=attribution, storage_restriction=storage, verified=verified, basis=basis, note=note, **rights)


NV = "terms NOT VERIFIED (not read): no permission is assumed; treat as personal research use only until a human reads them"
READ = "2026-12-22"
AUDIT = "Phase II part-A source audit (docs/phase_ii/part_a/data_sources_s24.md), 2026-12-22: terms pages read then; not re-read by later work"
_SELF = _L(redistribution="yes", commercial="yes", verified=True, basis="self_generated", access="yes", storage_right="yes", research="yes", derived_outputs="yes", retention="yes", attribution_required="no", note="generated by this repository's simulators; synthetic by construction")
_USER = _L(basis="user_responsibility", note="the user supplies the files and is responsible for their licence; the platform records source class user_provided")
_FRED_ATTR = "This product uses the FRED(R) API but is not endorsed or certified by the Federal Reserve Bank of St. Louis"


def _row(provider, dataset, classes, kind, auth, env, rate, rate_doc, pit, mods, status, origin, lic, fixtures=(), tokens=(), caps=(), note="") -> ProviderRow:
    return ProviderRow(provider, dataset, tuple(classes), kind, auth, env, rate, rate_doc, pit, tuple(mods), status, origin, lic, tuple(fixtures), tuple(tokens), tuple(caps), note)


_NR = "not documented in this repository"
ROWS: tuple = (
    _row("massive", "stocks_bars", ("equity",), "ohlcv_bars", "key", "MASSIVE_API_KEY", "plan-dependent; the client keeps a shared limiter (docs/free_data.md)", False, "none", ("marketdata.massive",), "implemented", "historical",
         _L(note=NV), caps=(("massive", "stocks.bars"),), note="bars are adjusted or revised by the provider: no first-release timestamps"),
    _row("massive", "futures_bars", ("futures",), "ohlcv_bars", "key", "MASSIVE_API_KEY", "plan-dependent (docs/free_data.md)", False, "none", ("marketdata.massive",), "implemented", "historical", _L(note=NV), caps=(("massive", "futures.bars"),)),
    _row("massive", "crypto_bars", ("crypto",), "ohlcv_bars", "key", "MASSIVE_API_KEY", "plan-dependent (docs/free_data.md)", False, "none", ("marketdata.massive",), "implemented", "historical", _L(note=NV), caps=(("massive", "crypto.bars"),)),
    _row("massive", "options_chain_snapshot", ("option",), "option_chain", "key", "MASSIVE_API_KEY", "plan-dependent (docs/free_data.md)", False, "none", ("marketdata.massive",), "implemented", "live_observation", _L(note=NV),
         caps=(("massive", "options.chain_snapshot"),), note="a snapshot taken now; becomes history only by collecting it over time"),
    _row("finzdata", "futures_contracts", ("futures",), "futures_contracts", "key", "FINZDATA_API_KEY", "free plan shows the last 30 days; the app counts calls per UTC day (the provider's own limit is not re-verified)", False, "none",
         ("assets.free_data.finzdata",), "implemented", "historical", _L(redistribution="no", storage="docs/free_data.md (second-hand): the provider's terms forbid publishing its data in raw or substantially raw form; keep files under data/user (git-ignored)", note="terms NOT VERIFIED here; the restriction is quoted second-hand from docs/free_data.md"),
         caps=(("finzdata", "futures_contracts"),)),
    _row("yahoo", "equity_etf_daily", ("equity", "etf"), "ohlcv_bars", "none", "", "none documented (unofficial endpoint); HTTP 429 observed from the sandbox egress on 2026-12-22", False, "none", ("data.download",), "implemented", "historical",
         _L("https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html", READ, "no", "unknown", storage="the developer-API terms read give a revocable licence, Yahoo owns all output, no sharing or sublicensing: do not redistribute downloaded files",
            note="only the Yahoo developer-API terms were read; the terms of the consumer finance service and of yfinance use were NOT: verified is False"), tokens=("YahooDownloader",), note="the 15 bundled ETF CSVs came from this path; their redistribution status is unknown"),
    _row("yahoo", "futures_chart", ("futures",), "ohlcv_bars", "none", "", "none documented (unofficial endpoint)", False, "none", ("assets.free_data.futures", "assets.free_data.yahoo_futures"), "implemented", "historical",
         _L("https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html", READ, "no", "unknown", storage="Yahoo owns all output; no sharing or sublicensing", note="developer-API terms only; the data terms were NOT read"),
         fixtures=("tests/fixtures/free_data/yahoo_clz26_chart.json",), tokens=("yahoo_clz26_chart",)),
    _row("deribit", "perpetual_daily_funding", ("crypto",), "funding_and_bars", "none", "", _NR, False, "none", ("data.crypto",), "implemented", "historical", _L(note=NV), caps=(("deribit", "funding_history"),)),
    _row("deribit", "dated_futures", ("crypto", "futures"), "futures_book_summary", "none", "", _NR, False, "none", ("assets.free_data.crypto",), "implemented", "live_observation", _L(note=NV),
         fixtures=("tests/fixtures/free_data/deribit_btc_futures.json", "tests/fixtures/exchanges/deribit_dated_futures.json"), caps=(("deribit", "dated_futures"),), note="a live snapshot, not a history"),
    _row("okx", "funding_history", ("crypto",), "funding_and_bars", "none", "", _NR, False, "none", ("assets.free_data.crypto",), "implemented", "historical", _L(note=NV), caps=(("okx", "funding_history"),)),
    _row("coinbase", "order_book", ("crypto",), "order_book", "none", "", "'public REST rate limit per IP' (no value stated on the page read 2026-12-22)", False, "none", ("assets.free_data.crypto",), "implemented", "live_observation", _L(note=NV),
         fixtures=("tests/fixtures/exchanges/coinbase_order_book.json",), caps=(("coinbase", "order_book"),)),
    _row("kraken", "order_book", ("crypto",), "order_book", "none", "", _NR, False, "none", ("assets.free_data.crypto",), "implemented", "live_observation", _L(note=NV), caps=(("kraken", "order_book"),)),
    _row("bitstamp", "order_book", ("crypto",), "order_book", "none", "", _NR, False, "none", ("assets.free_data.crypto",), "implemented", "live_observation", _L(note=NV),
         fixtures=("tests/fixtures/exchanges/bitstamp_order_book.json",), caps=(("bitstamp", "order_book"),)),
    _row("binance", "open_interest", ("crypto",), "open_interest", "none", "", _NR, False, "none", ("assets.free_data.crypto",), "implemented", "live_observation", _L(note=NV), caps=(("binance", "open_interest"),),
         note="api.binance.com answered HTTP 451 from the sandbox on 2026-12-22"),
    _row("bybit", "open_interest", ("crypto",), "open_interest", "none", "", _NR, False, "none", ("assets.free_data.crypto",), "implemented", "live_observation", _L(note=NV), caps=(("bybit", "open_interest"),)),
    _row("defillama", "stablecoin_supply", ("crypto",), "supply_series", "none", "", _NR, False, "latest_only", ("data.crypto",), "implemented", "historical", _L(note=NV)),
    _row("sec_edgar", "companyfacts", ("equity",), "fundamentals_facts", "user-agent", "", "10 requests per second (SEC access page read 2026-12-22); the adapter pauses at least 0.15 s", True, "as_filed", ("fundamentals.providers.sec_edgar",),
         "implemented", "historical", _L("https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data", READ, "unknown", "unknown", attribution="identify the client (company name and contact email) in the User-Agent",
         storage="no crawling outside the access policy; the page does not state redistribution terms and points to the SEC dissemination policy (not read)", verified=True, reviewer=AUDIT, reviewed_on=READ, clause_ref="SEC EDGAR access page, fair-access and User-Agent rules (as recorded by the audit; the SEC dissemination policy it points to was NOT read)", access="yes", note="access rules read; reuse and redistribution NOT stated on the page read"),
         fixtures=("tests/fixtures/sec/AAPL.json.gz",), tokens=("fixtures/sec",), caps=(("sec_edgar", "companyfacts"),), note="'as filed' figures with a filing date give point-in-time availability"),
    _row("sec_edgar", "filing_documents", ("equity",), "filings", "user-agent", "", "10 requests per second (SEC access page)", True, "as_filed", ("fundamentals.filings.sec",), "implemented", "historical",
         _L("https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data", READ, "unknown", "unknown", attribution="identify the client in the User-Agent", verified=True, reviewer=AUDIT, reviewed_on=READ, clause_ref="SEC EDGAR access page, fair-access and User-Agent rules (as recorded by the audit; the SEC dissemination policy it points to was NOT read)", note="access rules read; redistribution not stated; www.sec.gov answered HTTP 403 from the sandbox on 2026-12-22"),
        ),
    _row("fred", "macro_series_csv", ("macro", "rates"), "macro_series", "none", "", "no unreasonable bandwidth (terms read 2026-12-22); no numeric limit stated for the CSV endpoint", True, "latest_only", ("data.macro",), "implemented", "historical",
         _L("https://fred.stlouisfed.org/docs/api/terms_of_use.html", READ, "unknown", "unknown", attribution=_FRED_ATTR, storage="third-party series may be copyrighted: permission from the owner is needed for use beyond personal use; do not replicate the FRED/ALFRED experience",
            verified=True, reviewer=AUDIT, reviewed_on=READ, clause_ref="FRED API terms of use (as recorded by the audit; per-series copyright notices NOT read)", access="yes", attribution_required="yes", note="API terms read; ownership of each series NOT verified (bundled market-quote series such as VIX and MOVE may be third-party)"),
         note="the latest vintage only: seasonally adjusted series carry revision look-ahead (data/metadata/macro_manifest.json); ALFRED vintages are unreachable from the sandbox"),
    _row("ecb", "euro_fx_reference_rates", ("fx", "rates"), "macro_series", "none", "", _NR, False, "unknown", (), "no_adapter", "historical",
         _L("https://www.ecb.europa.eu/services/disclaimer/html/index.en.html", READ, "yes", "unknown", attribution="cite the ECB as source; reproduce accurately; state modifications (seasonal adjustment, growth rates) explicitly",
            storage="store the attribution and the 'modified' statement with the dataset", verified=True, reviewer=AUDIT, reviewed_on=READ, clause_ref="ECB disclaimer and copyright page, reuse paragraph (as recorded by the audit, summarised not quoted)", access="yes", derived_outputs="yes", attribution_required="yes", note="free use if the ECB is cited; the page states no general commercial permission or prohibition"), note="reachable from the sandbox (HTTP 200); the platform has no adapter"),
    _row("treasury_fiscaldata", "average_interest_rates", ("rates",), "macro_series", "none", "", _NR, False, "unknown", (), "no_adapter", "historical",
         _L("https://fiscaldata.treasury.gov/api-documentation/", READ, "yes", "yes", storage="the page also lists a 403 'API Key is not valid' code despite open access: treated as unresolved", verified=True, reviewer=AUDIT, reviewed_on=READ, clause_ref="FiscalData API documentation, licence statement", quotation="can be copied, adapted, redistributed, and used for both non-commercial and commercial purposes", access="yes", storage_right="yes", research="yes", derived_outputs="yes", retention="yes", attribution_required="no", note="'can be copied, adapted, redistributed, and used for both non-commercial and commercial purposes' (page read)"),
         note="the platform has no adapter"),
    _row("cftc", "commitments_of_traders", ("futures", "positioning"), "positioning", "none", "", "avoid overuse (page read 2026-12-22); no numeric limit", True, "none", ("data.altdata",), "implemented", "historical",
         _L("https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm", READ, "unknown", "unknown", storage="no formal licence statement on the page read", verified=True, reviewer=AUDIT, reviewed_on=READ, clause_ref="CFTC Commitments of Traders page (release timing only; no licence statement found on the page read)", note="release timing read: as of Tuesday close, released Friday 15:30 ET; availability is the release time, not the as-of date"),
         note="use a release lag (altdata.cftc_series lag_days)"),
    _row("fama_french", "factors_daily", ("equity", "factors"), "factor_returns", "none", "", _NR, False, "latest_only", ("data.factors",), "implemented", "historical", _L(note=NV), note="bundled in the repository; redistribution status not established"),
    _row("cboe", "delayed_option_chain", ("option",), "option_chain", "none", "", _NR, False, "none", ("assets.free_data.options",), "implemented", "live_observation", _L(note=NV), note="delayed quotes (about 15 minutes late); a snapshot"),
    _row("cboe", "vix_futures_history", ("futures",), "futures_contracts", "none", "", _NR, False, "none", ("assets.free_data.cboe_futures",), "implemented", "historical", _L(note=NV)),
    _row("edinet", "filings", ("equity",), "filings", "key", "EDINET_API_KEY", _NR, False, "as_filed", ("fundamentals.filings.edinet",), "implemented", "historical", _L(note=NV), caps=(("edinet", "filings"),)),
    _row("opendart", "filings", ("equity",), "filings", "key", "OPENDART_API_KEY", _NR, False, "as_filed", ("fundamentals.filings.dart",), "implemented", "historical", _L(note=NV), caps=(("opendart", "filings"),)),
    _row("cvm", "filings", ("equity",), "filings", "none", "", _NR, False, "as_filed", ("fundamentals.filings.cvm",), "implemented", "historical", _L(note=NV), caps=(("cvm", "filings"),)),
    _row("esef", "filings", ("equity",), "filings", "none", "", _NR, False, "as_filed", ("fundamentals.filings.esef",), "implemented", "historical", _L(note=NV)),
    _row("openfilings", "financials_as_filed", ("equity",), "fundamentals_facts", "key", "OPENFILINGS_API_KEY", "free plan 100 credits a day and 1,000 a month (from the adapter's docstring; not re-verified)", False, "as_filed", ("fundamentals.providers.openfilings",),
         "implemented", "historical", _L(note=NV)),
    _row("itick", "legacy_import", ("equity",), "ohlcv_bars", "key", "ITICK_API_KEY", _NR, False, "none", ("marketdata.legacy",), "legacy", "historical", _L(note=NV), note="one-off import of earlier downloads; adjusted status unknown"),
    _row("user_files", "csv_parquet_arrow_jsonl_sql", ("any",), "user_files", "none", "", "not applicable (local files)", True, "unknown", ("marketdata.loaders",), "implemented", "user_provided", _USER,
         note="the user states the lag explicitly"),
    _row("simulated", "fundamentals", ("equity",), "fundamentals_facts", "none", "", "not applicable (generated)", True, "not_applicable", ("fundamentals.providers.simulated",), "demonstration", "synthetic", _SELF),
)

# Adapter-bearing modules the discovery test scans, and the modules in those places that are NOT provider adapters (name -> reason). A module in the scan set that is neither in a row nor here fails the test.
ADAPTER_SCAN = ("src/fundamentals/providers/*.py", "src/fundamentals/filings/*.py", "src/assets/free_data/*.py", "src/marketdata/massive.py", "src/marketdata/legacy.py", "src/marketdata/loaders.py", "src/data/download.py", "src/data/macro.py",
                "src/data/altdata.py", "src/data/crypto.py", "src/data/factors.py")
NOT_ADAPTERS = {
    "fundamentals.providers.__init__": "package initialiser", "fundamentals.providers.base": "the provider interface (FundamentalDataProvider), not a provider", "fundamentals.providers.sec_quarters": "10-Q helper of sec_edgar (row sec_edgar/companyfacts)",
    "fundamentals.filings.__init__": "package initialiser", "fundamentals.filings._util": "helper", "fundamentals.filings.base": "connector interface and registry", "fundamentals.filings.calendar": "helper", "fundamentals.filings.labels": "helper",
    "fundamentals.filings.linkonly": "link-only connectors that fetch nothing", "fundamentals.filings.maps": "helper",
    "assets.free_data.__init__": "package initialiser", "assets.free_data.capabilities": "the live probe matrix of the exchange adapters (evidence, not an adapter)", "assets.free_data.http": "the shared HTTP client", "assets.free_data.sources": "the description table of the free sources",
    "assets.free_data.store": "where downloads are kept", "assets.free_data.finzdata_catalog": "bundled catalogue of Finzdata markets", "assets.free_data.massive": "download glue over marketdata.massive (row massive/*)",
}

_BY_KEY = {r.key: r for r in ROWS}
if len(_BY_KEY) != len(ROWS):
    raise RegistryError("duplicate (provider, dataset) rows in the registry")


# ------------------------------------------------------------------------------------------------------------------------------ lookups
def rows() -> tuple:
    return ROWS


def get(provider: str, dataset: str) -> ProviderRow:
    try:
        return _BY_KEY[f"{provider}/{dataset}"]
    except KeyError:
        raise RegistryError(f"no registry row for {provider}/{dataset}: a raw response can only be stored for a registered provider dataset") from None


def providers() -> tuple:
    return tuple(sorted({r.provider for r in ROWS}))


def require_origin(provider: str, dataset: str, allowed: str | tuple) -> ProviderRow:
    """The row, or a refusal when its origin class is not in ``allowed`` (for example ``require_origin(p, d, ('historical',))`` refuses a synthetic row: synthetic data is never read as historical)."""
    row = get(provider, dataset)
    allowed = (allowed,) if isinstance(allowed, str) else tuple(allowed)
    if row.origin not in allowed:
        raise RegistryError(f"{row.key} is {row.origin} data; this use needs {' or '.join(allowed)}")
    return row


def licence_gate(operation: str, provider: str, dataset: str) -> ProviderRow:
    """THE licence gate (OD-09): every export, bundle or publish path calls this with the operation it is about to perform (``redistribution`` for an export of provider data, ``derived_outputs`` for a published
    derivative, ``attribution`` before anything that must credit the source ...). Returns the row, or raises :class:`LicenceError` unless the licence is verified AND says ``yes`` for that operation: ``no`` and
    ``unknown`` are both denied, and public accessibility never implies a permission."""
    row = get(provider, dataset)
    if not row.licence.permits(operation):
        raise LicenceError(f"{row.key}: {operation} is '{getattr(row.licence, operation, 'unknown') if operation != 'attribution' else row.licence.attribution_required}' "
                           f"(terms verified: {row.licence.verified}); an unknown permission is a denied one, so this is refused")
    return row


def owner_operation_requirements(owner_operation: str) -> tuple:
    """The registry operations an owner operation needs (see :data:`OWNER_OPERATION_MAP`); an unknown name is an error, never a permission."""
    try:
        return OWNER_OPERATION_MAP[owner_operation]
    except KeyError:
        raise RegistryError(f"owner operation must be one of {OWNER_OPERATIONS}") from None


def owner_gate(owner_operation: str, provider: str, dataset: str) -> ProviderRow:
    """:func:`licence_gate` for one of the owner's eleven operations: every registry operation the owner operation needs must be permitted (unknown is denied)."""
    row = None
    for op in owner_operation_requirements(owner_operation):
        row = licence_gate(op, provider, dataset)
    return row


def require_redistribution(provider: str, dataset: str) -> ProviderRow:
    """Compatibility name for ``licence_gate('redistribution', ...)``."""
    return licence_gate("redistribution", provider, dataset)


def quarantined(provider: str, dataset: str) -> bool:
    """True when redistribution is not confirmed: the dataset is QUARANTINED from publication and external export (it stays usable locally, as before; those existing uses are reviewed separately)."""
    return not get(provider, dataset).licence.permits("redistribution")


def rights(provider: str, dataset: str) -> dict:
    """The rights registry entry: each operation with ``yes`` / ``no`` / ``unknown`` and whether the gate would allow it."""
    lic = get(provider, dataset).licence
    return {op: {"value": (lic.attribution_required if op == "attribution" else getattr(lic, op)), "allowed": lic.permits(op)} for op in OPERATIONS}


def licence_ref(provider: str, dataset: str) -> dict:
    """The part of the licence record stored beside every raw response."""
    lic = get(provider, dataset).licence
    return {"terms_url": lic.terms_url, "terms_read_on": lic.terms_read_on, "redistribution": lic.redistribution, "commercial_use": lic.commercial_use, "verified": lic.verified, "basis": lic.basis,
            "quarantined": not lic.permits("redistribution")}


# ------------------------------------------------------------------------------------------------------------------------------ probe records
def load_probes(root: str | Path | None = None) -> list[dict]:
    """The dated probe records (``config/provider_probes.json``). A record without a parseable date, an unknown kind or outcome, or naming no registry row is REFUSED, not skipped."""
    path = Path(root or ROOT) / PROBE_FILE
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RegistryError(f"{PROBE_FILE} cannot be read: {error}") from None
    out = []
    for i, r in enumerate(data.get("records", [])):
        if r.get("kind") not in PROBE_KINDS or r.get("outcome") not in PROBE_OUTCOMES:
            raise RegistryError(f"probe record {i}: kind must be one of {PROBE_KINDS} and outcome one of {PROBE_OUTCOMES}")
        if f"{r.get('provider')}/{r.get('dataset')}" not in _BY_KEY:
            raise RegistryError(f"probe record {i} names {r.get('provider')}/{r.get('dataset')}, which is not a registry row")
        if not r.get("probed_at"):
            raise RegistryError(f"probe record {i} has no date: an undated probe is not evidence")
        out.append({**r, "probed_at": str(parse_time(r["probed_at"], "probed_at", RegistryError))})
    return out


def record_probe(provider: str, dataset: str, kind: str, outcome: str, probed_at: object, http_status: int | None = None, host: str = "", detail: str = "", root: str | Path | None = None) -> dict:
    """Append one probe record to the probe file (a rewrite of the whole file through a temporary name). Used by ``scripts/probe_providers.py``; makes no request."""
    get(provider, dataset)
    if kind not in PROBE_KINDS or outcome not in PROBE_OUTCOMES:
        raise RegistryError(f"kind must be one of {PROBE_KINDS} and outcome one of {PROBE_OUTCOMES}")
    refuse_naive_clock_time(probed_at, "probed_at", RegistryError)                    # a probe stamp states its zone
    rec = {"provider": provider, "dataset": dataset, "kind": kind, "outcome": outcome, "probed_at": str(parse_time(probed_at, "probed_at", RegistryError)), "http_status": http_status, "host": host, "detail": detail[:300]}
    path = Path(root or ROOT) / PROBE_FILE
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema": 1, "records": []}
    data["records"].append(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return rec


# ------------------------------------------------------------------------------------------------------------------------------ capability evidence
_TEST_TEXT: dict = {}


def _tests_text(root: Path) -> str:
    files = sorted(root.glob("tests/test_*.py"))
    sig = (str(root), len(files), sum(f.stat().st_size for f in files))
    if sig not in _TEST_TEXT:
        _TEST_TEXT.clear()
        _TEST_TEXT[sig] = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in files)
    return _TEST_TEXT[sig]


def _module_tested(tests: str, module: str) -> bool:
    """A test file imports the adapter module (``src.<module>`` or ``from src.<package> import ... <leaf>``): the adapter is exercised by tests."""
    pkg, _, leaf = module.rpartition(".")
    return re.search(rf"src\.{re.escape(module)}\b|from src\.{re.escape(pkg)} import [^\n]*\b{re.escape(leaf)}\b", tests) is not None


def _fixture_state(root: Path, rel: str) -> dict:
    """A recorded fixture counts only when it exists, is not empty and parses (JSON, or gzip of JSON)."""
    p = root / rel
    out = {"path": rel, "exists": p.is_file(), "ok": False, "sha256": ""}
    if not out["exists"]:
        return out
    try:
        blob = p.read_bytes()
        out["sha256"] = hashlib.sha256(blob).hexdigest()
        text = gzip.decompress(blob) if p.suffix == ".gz" else blob
        if p.suffix in (".json", ".gz"):
            json.loads(text)
        out["ok"] = len(blob) > 0
    except (OSError, ValueError, EOFError):
        out["ok"] = False
    return out


def _age_days(stamp, as_of) -> float:
    return (as_of - parse_time(stamp, "probed_at", RegistryError)).total_seconds() / 86400.0


def capability_evidence(row: ProviderRow, as_of: object, root: str | Path | None = None, probes: list | None = None, matrix: list | None = None) -> dict:
    """One status for one row, with the basis. ``as_of`` is the injected clock (a date or timestamp; a number or a wall-clock word is refused). ``probes`` and ``matrix`` default to the probe file and the
    existing capability matrix; tests pass their own."""
    as_of = parse_time(as_of, "as_of", RegistryError)
    root = Path(root or ROOT)
    probes = load_probes(root) if probes is None else probes
    if matrix is None:
        from ..marketdata import capability_registry as cr
        matrix = cr.build(root, as_of.to_pydatetime().replace(tzinfo=__import__("datetime").timezone.utc))["rows"]
    mine = [p for p in probes if p["provider"] == row.provider and p["dataset"] == row.dataset]
    live = [p for p in mine if p["kind"] == "dataset" and p["outcome"] == "answered"]
    for k in row.capability_keys:                                                         # the existing matrix: a verified_live row there carries its own date
        for m in matrix:
            if (m["provider"], m["dataset"]) == tuple(k) and m["status"] == "verified_live" and m.get("verified_at"):
                live.append({"probed_at": str(parse_time(m["verified_at"], "verified_at", RegistryError)), "kind": "dataset", "outcome": "answered", "detail": m.get("evidence", "")})
    blocked = sorted((p for p in mine if p["outcome"] in ("blocked", "unreachable", "rate_limited")), key=lambda p: p["probed_at"])
    entitled = sorted((p for p in mine if p["outcome"] == "not_entitled"), key=lambda p: p["probed_at"])
    for k in row.capability_keys:
        for m in matrix:
            if (m["provider"], m["dataset"]) == tuple(k) and m["status"] == "subscription_blocked":
                entitled.append({"probed_at": str(parse_time(m["verified_at"], "verified_at", RegistryError)) if m.get("verified_at") else "", "detail": m.get("evidence", "")})
    fixtures = [_fixture_state(root, f) for f in row.fixtures]
    fixture_ok = bool(fixtures) and all(f["ok"] for f in fixtures)
    tests = _tests_text(root)
    tested = any(t in tests for t in row.test_tokens) or any(_module_tested(tests, m) for m in row.adapter_modules)
    basis, downgraded, status, age = [], None, "not_tested", None
    newest = max(live, key=lambda p: p["probed_at"]) if live else None
    if row.status == "no_adapter":
        status = "unsupported"
        basis.append("the platform has no adapter for this dataset")
    elif newest is not None:
        age = _age_days(newest["probed_at"], as_of)
        if age < 0:
            raise RegistryError(f"{row.key}: the newest probe is dated after as_of")
        if age <= STALE_AFTER_DAYS:
            status = "verified_live"
            basis.append(f"a dated dataset probe answered on {newest['probed_at'][:10]} ({age:.0f} days before as_of)")
        else:
            fall = "verified_recorded" if (fixture_ok and tested) else ("mock_tested" if tested else "not_tested")
            status, downgraded = fall, f"the live probe of {newest['probed_at'][:10]} is {age:.0f} days old (limit {STALE_AFTER_DAYS}): downgraded from verified_live"
            basis.append(downgraded)
    elif entitled:
        status = "subscription_blocked"
        basis.append("the provider refused this dataset for the plan: " + str(entitled[-1].get("detail", ""))[:140])
    if status in ("not_tested", "mock_tested", "verified_recorded") and row.status != "no_adapter" and newest is None and not entitled:
        if fixture_ok and tested:
            status = "verified_recorded"
            basis.append("parses a recorded response: " + ", ".join(f["path"] for f in fixtures))
        elif tested:
            status = "mock_tested"
            basis.append("tests exercise the adapter with responses the tests wrote" + ("; a recorded fixture is missing or unreadable: " + ", ".join(f["path"] for f in fixtures if not f["ok"]) if row.fixtures and not fixture_ok else ""))
        else:
            basis.append("no test or fixture exercises it")
    block = None
    if blocked:
        b = blocked[-1]
        block = {"probed_at": b["probed_at"][:10], "outcome": b["outcome"], "http_status": b.get("http_status"), "host": b.get("host", ""), "detail": b.get("detail", "")}
        if status not in ("verified_live",):
            basis.append(f"the sandbox network refused or could not reach it on {block['probed_at']} ({b['outcome']}" + (f", HTTP {b['http_status']}" if b.get("http_status") else "") + "): nothing is inferred about the endpoint")
    return {"status": status, "basis": basis, "downgraded": downgraded, "stale": downgraded is not None, "age_days": None if age is None else round(age, 1), "observed_block": block,
            "fixtures": fixtures, "tested": tested, "verified_at": None if newest is None else newest["probed_at"][:10]}


def build(root: str | Path | None = None, as_of: object = None) -> dict:
    """The whole registry with the evidence of every row, as a JSON-able dict. No network request is made."""
    from datetime import datetime, timezone

    root = Path(root or ROOT)
    as_of = parse_time(as_of if as_of is not None else datetime.now(timezone.utc), "as_of", RegistryError)
    probes = load_probes(root)
    from ..marketdata import capability_registry as cr
    matrix = cr.build(root, as_of.to_pydatetime().replace(tzinfo=timezone.utc))["rows"]
    out = []
    for r in ROWS:
        d = r.as_dict()
        d["evidence"] = capability_evidence(r, as_of, root, probes, matrix)
        d["capability_status"] = d["evidence"]["status"]
        d["rights"] = rights(r.provider, r.dataset)
        d["quarantined"] = quarantined(r.provider, r.dataset)
        out.append(d)
    counts = {s: sum(1 for d in out if d["capability_status"] == s) for s in STATUSES}
    return {"generated_at": str(as_of), "rows": out, "counts": counts, "statuses": list(STATUSES), "origins": list(ORIGINS), "stale_after_days": STALE_AFTER_DAYS,
            "licence_summary": {"verified": sum(1 for r in ROWS if r.licence.verified), "redistribution_yes": sum(1 for r in ROWS if r.licence.redistributable), "quarantined": sum(1 for r in ROWS if quarantined(r.provider, r.dataset)), "rows": len(ROWS)},
            "notes": [f"Licence statuses are those of {INVESTIGATION} (terms read 2026-12-22); NOT VERIFIED means no permission is assumed. This is an engineering record, not legal advice.",
                      "A reachable host does not make its data legally usable, and a fetch from the sandbox proves nothing about the deployment network.", "No request is made when this table is read."]}


def with_status(row: ProviderRow, **changes) -> ProviderRow:
    """A modified copy of a row (used by tests to plant a defect)."""
    return replace(row, **changes)
