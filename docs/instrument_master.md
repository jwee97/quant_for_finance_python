# Instrument master (P24.04.01, P24.04.02)

Module: `src/instruments/master.py` (layer 2; imports only `utils.timeparse`). Synthetic fixtures only; no identifier service is called (OpenFIGI terms recorded, activation needs the owner).

- Stable ids `INS-########`; renames and CUSIP changes change identifiers, never the id. A ticker reused by another issuer is a different instrument.
- Identifier assertions: `[valid_from, valid_to)` UTC instants plus a separate `known_at`. `resolve(scheme, value, as_of, exchange=None, known_at=None)`: default `known_at = as_of`; a later `known_at` is a labelled hindsight reading (`Resolution.hindsight`).
- Append-only: closing or correcting an interval is a new assertion with the same key and a later `known_at`. Overlaps (same scheme/value/exchange across instruments; two values of one scheme for one instrument/exchange) are refused at write time at every affected knowledge time; ambiguous lookups raise `AmbiguousIdentifier`.
- Coverage per scheme and for `universe`: complete / incomplete / unavailable (default unavailable).
- Lifecycle: listing, delisting, merger, ticker_change with effective and known times; terminal return policy (`supplied`, `zero_optimistic`, `performance_loss`, `missing`) and source are attached to the instrument; `missing` is flagged, never zero. `universe_on`: `listing <= as_of < delisting`.
- Persistence: JSON + SHA-256 (`save` / `load`, replay-verified). Parquet not provided.
- Adapters (pure, read-only): `import_security_master_rows` (fundamentals alias rows; needs a known time because the source stores none, a blanket value is a hindsight import), `universe_events` (rows for `PitUniverse.record`; an event announced ahead of its effective date enters at `known = max(announced, effective)` because `PitUniverse` refuses `known < effective`; `universe_announcements` returns the announcements separately), `delisting_policy` (exactly the keywords of `apply_delisting`; `missing_return` and `policy_source` are in `.info`, with read-through for old callers). Identifier values and exchange codes must be ASCII (refused, never case-folded: `str.upper()` turns `ß` into `SS`); an explicit instrument id must be a non-empty string without whitespace.
- Limits: no CUSIP/ISIN check digits; issuer fixed per instrument; no API/UI; `security_master` and `MarketStore` untouched.
