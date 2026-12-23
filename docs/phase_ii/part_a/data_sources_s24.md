# Phase II Part A: data source and licence investigation (Section 24)

Investigation date 2026-12-22 (terms fetched with the WebFetch tool; sandbox reachability tested with `curl` through the agent proxy the same day; HTTP `Date` header 2026-12-22 23:58 GMT). This is an engineering record, not legal advice. "VERIFIED (read)" means the provider's own page was retrieved and the statement below is from it. "NOT VERIFIED" means the terms could not be read (page empty after fetch, redirect not followed, host blocked, or not attempted); in that case NO permission is assumed and the source must be treated as personal-research-only until read by a human.

Data class legend: HIST = actual historical data; LIVE = live observations (a snapshot taken now; becomes history only by collecting over time); USER = user-provided files; SYNTH = synthetic simulation.

## 1. Sandbox network policy observations (2026-12-22)

| Host | Result | Reading |
|---|---|---|
| data.sec.gov (submissions API) | HTTP 200 | reachable |
| www.sec.gov | HTTP 403 (Akamai) with a generic user agent | blocked from this sandbox or requires a compliant identifying user agent; not resolved |
| fred.stlouisfed.org | connection failed (000) | not reachable: FRED/ALFRED cannot be used from the sandbox |
| data-api.ecb.europa.eu | HTTP 200 (EXR daily USD/EUR, last observation) | reachable |
| www.ecb.europa.eu | HTTP 302 | reachable (redirect) |
| home.treasury.gov, fiscaldata.treasury.gov | HTTP 200 | reachable |
| www.federalreserve.gov, www.bankofengland.co.uk | HTTP 200 | reachable |
| www.cftc.gov | HTTP 200 | reachable |
| api.worldbank.org | HTTP 200 | reachable |
| www.bls.gov, www.eia.gov | HTTP 403 (Akamai) | blocked from the sandbox |
| www.deribit.com | HTTP 200 (`public/get_time`) | reachable |
| api.exchange.coinbase.com | HTTP 200 (`/time`) | reachable |
| api.kraken.com | HTTP 200 (`/0/public/Time`) | reachable |
| api.coingecko.com | HTTP 200 (`/ping`) | reachable |
| api.binance.com | HTTP 451 | blocked by geography/legal restriction |
| data.binance.vision | HTTP 200 | reachable (listing page) |
| query1.finance.yahoo.com | HTTP 429 | rate limited from this egress; unreliable |
| stooq.com, www.alphavantage.co, data.nasdaq.com, www.openfigi.com, lobsterdata.com | HTTP 200 (landing pages) | reachable; not tested for data endpoints |
| www.nasdaq.com | connection failed | not reachable |
| www.cboe.com/delayed_quotes | HTTP 307 | reachable; target not followed |
| api.massive.com | HTTP 404 on root | reachable; needs `MASSIVE_API_KEY` (not held in the repository) |
| www.gleif.org | HTTP 302 | reachable |
| github.com | HTTP 400 on root | proxy-limited |

The reachability of a host does not make its data legally usable and a successful fetch from the sandbox proves nothing about the deployment network.

## 2. Candidate sources by asset class

### Equities (daily prices, corporate actions)

| Source | Data class | Terms evidence | Constraints | Sandbox | Status |
|---|---|---|---|---|---|
| Yahoo Finance (via the unofficial chart endpoint / `yfinance` 1.9.0) | HIST | Yahoo Developer API terms retrieved: https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html (read 2026-12-22): non-exclusive revocable licence; no deriving income or sharing/sublicensing of the APIs without permission; Yahoo owns "all output"; rate limits and discontinuation at will. The terms of the consumer Yahoo Finance service and of `yfinance` use are NOT the page read. | Treat as personal research; do not redistribute bundled CSVs; unofficial endpoint can change; adjusted close definition not documented in the terms | HTTP 429 | PARTIAL: developer-API terms read; Finance data terms NOT VERIFIED. The 15 bundled ETF CSVs came from this path (`data/metadata/manifest.json`); their redistribution status is therefore unknown |
| Massive (formerly Polygon.io) | HIST, LIVE | Terms NOT VERIFIED (not fetched). Repository docs (`docs/free_data.md`) say plan-dependent entitlements and a rate limit | key required; plan-dependent; `capability_registry` asks the plan | root 404 | NOT VERIFIED |
| Finzdata | HIST (futures, 30-day free window) | Terms NOT VERIFIED here; the repository docs record "forbid publishing its data in raw or substantially raw form" (second-hand) | do not commit its files; `data/user` is git-ignored | not tested | NOT VERIFIED (second-hand only) |
| Stooq / Alpha Vantage / Nasdaq Data Link | HIST | NOT VERIFIED | | landing pages 200 | NOT VERIFIED |
| iTick (legacy) | HIST (legacy import) | NOT VERIFIED; `marketdata/legacy.py` records adjusted status unknown | | n/a | NOT VERIFIED |

Candidates for survivorship-free equity histories with delistings (CRSP, Compustat, Sharadar, Norgate, Bloomberg, Refinitiv) are paid; none was investigated, and none is available to the platform.

### Fundamentals and filings

| Source | Data class | Terms evidence | Constraints | Sandbox | Status |
|---|---|---|---|---|---|
| SEC EDGAR / XBRL companyfacts, submissions | HIST (US filers, XBRL era from about 2009-2011) | SEC page https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data (read 2026-12-22): free to access and download; maximum 10 requests per second; automated clients should identify themselves (company name and contact email in the User-Agent); no crawling by botnets or tools outside the policy; no technical support. The page does NOT state redistribution terms and points to the SEC dissemination policy (not read). | the adapter (`src/fundamentals/providers/sec_edgar.py`) requires the user to supply `SEC_EDGAR_USER_AGENT` and pauses at least `MIN_INTERVAL`; coverage excludes non-filers and pre-XBRL years; no delisting or constituent history; "as filed" figures with a filing date give PIT availability | `data.sec.gov` 200; `www.sec.gov` 403 | VERIFIED (read) for access rules; reuse/redistribution NOT VERIFIED |
| EDINET (Japan), OpenDART (Korea), CVM (Brazil) | HIST | NOT VERIFIED | keys for EDINET and OpenDART | not tested | NOT VERIFIED |
| openfilings, simulated provider | LIVE/HIST, SYNTH | the simulated provider is SYNTH by construction (`providers/simulated.py`) | | n/a | n/a |
| Analyst estimates, earnings revisions | | no free licensed source identified | S15.2.07 Blocked | | BLOCKED |

### Macro and rates

| Source | Data class | Terms evidence | Constraints | Sandbox | Status |
|---|---|---|---|---|---|
| FRED / ALFRED API | HIST (latest vintage; ALFRED gives vintages) | https://fred.stlouisfed.org/docs/api/terms_of_use.html (read 2026-12-22): third-party series may be copyrighted and the user must obtain permission from the owner for use beyond personal use; do not remove proprietary notices; may not build an app replicating the essential FRED/ALFRED experience; do not use unreasonable bandwidth; apps used by others must display "This product uses the FRED(R) API but is not endorsed or certified by the Federal Reserve Bank of St. Louis" and link the terms | The bundled macro files include market-quote series republished by FRED (VIX, MOVE and others) that may be third-party-owned: licence per series NOT VERIFIED | fred.stlouisfed.org unreachable | VERIFIED (read) for API terms; per-series ownership NOT VERIFIED; unreachable here |
| ECB Data Portal (euro FX reference rates, yield curves, ESTR) | HIST | https://www.ecb.europa.eu/services/disclaimer/html/index.en.html (read 2026-12-22): free use of information obtained from the ECB site if the ECB is cited as source, information reproduced accurately, modifications (e.g. seasonal adjustment, growth rates) stated explicitly; documents sold must say the information is available free; no general commercial permission or prohibition on the page | attribution and "modified" statement must be stored with the dataset | API 200 | VERIFIED (read) |
| US Treasury FiscalData API | HIST (e.g. average interest rates; yield-curve endpoints not confirmed on the page read) | https://fiscaldata.treasury.gov/api-documentation/ (read 2026-12-22): data free, "can be copied, adapted, redistributed, and used for both non-commercial and commercial purposes"; no token needed; rate limits not stated | the page lists a 403 "API Key is not valid" code despite open access: treat as unresolved | 200 | VERIFIED (read) |
| World Bank API | HIST (annual, low frequency) | page read (https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets) says datasets are governed by a separate dataset terms page that was not retrieved; the general-material terms require attribution and bar commercial use | dataset licence NOT VERIFIED | 200 | NOT VERIFIED |
| Federal Reserve Board, Bank of England, BLS, EIA | HIST | NOT VERIFIED | BLS and EIA blocked from the sandbox | | NOT VERIFIED |
| Fama-French Data Library (`mba.tuck.dartmouth.edu`) | HIST | NOT VERIFIED (not fetched) | bundled in the repository | not tested | NOT VERIFIED |

### Derivatives (futures, options, positioning)

| Source | Data class | Terms evidence | Constraints | Sandbox | Status |
|---|---|---|---|---|---|
| CFTC Commitments of Traders | HIST | https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm (read 2026-12-22): data as of Tuesday close, received Wednesday, normally released Friday 15:30 ET (holidays shift); historical data not updated after publication; Public Reporting API did not require a token at the time but avoid overuse; no formal licence statement on the page | availability = release time (Friday), NOT the Tuesday as-of date: the bundled `cftc_positioning.csv` must use a release lag (see `altdata.cftc_series(lag_days)`) | 200 | VERIFIED (read) for timing; licence NOT stated on page |
| Deribit public API (futures, options, perpetuals, funding) | LIVE snapshot + limited history | Terms of service page fetched but returned no body: NOT VERIFIED. API reachable. | historical option chains are not served as history; a forward-collected archive would be LIVE observations over time | 200 | NOT VERIFIED |
| Cboe delayed quotes (options chains, VIX futures) | LIVE | NOT VERIFIED | used by `docs/free_data.md` | HTTP 307 | NOT VERIFIED |
| Yahoo futures curves, Finzdata, Massive futures/options | HIST/LIVE | see above | | | NOT VERIFIED |
| Historical option chains (OptionMetrics, CBOE DataShop, ORATS) | HIST | paid; not investigated | | | not available to the platform |

### Fixed income

| Source | Data class | Terms evidence | Status |
|---|---|---|---|
| US Treasury (FiscalData), ECB yield-curve data, FRED DGS series | HIST | see macro rows | Treasury and ECB VERIFIED (read); FRED unreachable here |
| Corporate bond transaction data (TRACE), swap curves | | not investigated; TRACE is licensed | not available |

### Crypto

| Source | Data class | Terms evidence | Constraints | Sandbox | Status |
|---|---|---|---|---|---|
| Deribit (perpetual daily, funding), OKX funding | HIST/LIVE | NOT VERIFIED (Deribit); OKX not tested | bundled BTC/ETH files from Deribit | Deribit 200 | NOT VERIFIED |
| Coinbase Exchange public REST | LIVE (order books, trades; short history) | rate-limit page https://docs.cdp.coinbase.com/exchange/docs/rest-rate-limits (read 2026-12-22) states only "Public REST rate limit per IP" without a value; data-use terms not read | | 200 | NOT VERIFIED |
| Kraken public REST | LIVE, OHLC history limited | marketing page read: "real-time trade ticks and historical OHLCV ... L1/L2/L3 depth"; limits and terms not read | | 200 | NOT VERIFIED |
| Binance public data (`data.binance.vision`) | HIST (zipped klines/trades per day, as advertised by the project; not confirmed on the page read) | listing page fetched without terms text; the REST API is blocked (HTTP 451) | | listing 200 | NOT VERIFIED |
| CoinGecko | HIST (aggregated) | NOT VERIFIED | | ping 200 | NOT VERIFIED |
| DefiLlama (stablecoin supply, bundled) | HIST | NOT VERIFIED | | not tested | NOT VERIFIED |

### Market microstructure (tick, quote, order book)

| Source | Data class | Terms evidence | Status |
|---|---|---|---|
| LOBSTER (reconstructed NASDAQ limit order books), exchange feeds, vendor tick data | HIST (paid) | site reachable; description page returned no readable content; paid licence terms NOT VERIFIED | not available; S11.0.26 stays Blocked |
| Coinbase/Kraken WebSocket and REST books | LIVE (collect forward) | NOT VERIFIED | would give LIVE observations only, with history starting at first collection; storage permission unverified |
| Simulators (`microstructure/lob.py`, `hawkes_sim.py`) | SYNTH | n/a | always labelled simulated |

### Identifiers and reference data

| Source | Terms evidence | Status |
|---|---|---|
| OpenFIGI mapping API | https://www.openfigi.com/api/documentation (read 2026-12-22): mapping 25 requests/min without key (10 jobs per request), 250/min with key (100 jobs per request); search/filter 5 and 20 per minute; "free and open to the public"; licence terms for FIGI identifiers NOT stated on the page read | rate limits VERIFIED (read); licence NOT VERIFIED |
| GLEIF LEI data | licence page returned HTTP 404 at the URL tried | NOT VERIFIED |
| SEC `company_tickers_exchange.json` | within SEC access rules above | VERIFIED (access rules) |

### User-provided data and synthetic data

* USER: CSV/Parquet/Arrow/JSONL/SQL loaders (`src/marketdata/loaders.py`) with a column mapping and an explicit lag; the user owns responsibility for licence; the platform should record `source_class = user`.
* SYNTH: every simulator and the `simulated` fundamentals provider; labelled `simulated` in API replies and reports.

## 3. Summary for planning

* VERIFIED (read) terms: SEC EDGAR access rules, ECB reuse terms, FRED API terms, US Treasury FiscalData licence statement, CFTC release timing, OpenFIGI rate limits, Yahoo developer API terms (partial relevance).
* NOT VERIFIED: Massive, Finzdata, Yahoo Finance data terms for consumer data, Deribit, Cboe, Coinbase data-use, Kraken, Binance public data, CoinGecko, DefiLlama, LOBSTER, World Bank dataset terms, Fama-French library, Fed/BoE/BLS/EIA, GLEIF, Stooq, Alpha Vantage, Nasdaq Data Link, OKX, iTick.
* The 15 ETF CSVs, FRED CSVs and Fama-French files are already bundled in the repository (`data/raw`). Their redistribution rights are not established by this investigation. P24.14.01 must resolve this before any export, publication or new artifact.
* No source examined gives, within the sandbox, survivorship-free equity histories with delistings, fundamentals of delisted firms, historical option chains, tick data or institution-level data. Programmes 1, 5, 6, 7 and 9 therefore stay blocked unless the owner supplies licensed data (decision D3).
* FRED vintages (ALFRED) are unreachable from the sandbox, so P24.08.02 stays Blocked; the ECB and Treasury sources are reachable and clearly licensed for the macro/rates series they carry, and are the lowest-risk additions.
