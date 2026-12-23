# ADR-0001: Canonical temporal contract and bridge adapters (OD-01)

Status: Accepted in principle (owner, 23 December). Implementation gated as in the readiness document, section 5 (Wave 1, workstream T).

Status update (consolidated owner directive, 23 December, Part B items 4-7): the contract is EXTENDED by schema version 2 (`src/dataplatform/temporal_v2.py`, `src/dataplatform/latency.py`; implemented, unverified). v1 below is kept unchanged as history and stays readable. Superseded in v2: the single ambiguous `known_time` is split into `source_known_at` and `available_at`; fields are renamed `source_published_at`, `received_at`, `ingested_at`; `decision_time` is added; estimated timestamps carry an `Estimate`; ordering invariants apply to OBSERVED historical records only and scheduled, forecast and future-effective information has its own record type; `latency_policy` is a structured validated object; naive timestamps are rejected at strict boundaries (legacy providers declare a `TimezonePolicy`). See `docs/temporal_contract.md` section 7.

## Context

Two time models coexist and a third is being specified:

* the simulation engine orders `Event(ts_ns, priority, seq)` and treats a data event as known from its `available_at` on (`src/engine/events.py`, `src/engine/broker.py`);
* the research layer stores bitemporal observations `(valid_time, known_time)` in an append-only table with triggers that refuse UPDATE and DELETE, and reads them with `as_of(known_at)` (`src/research/datalayer.py::BitemporalStore`);
* the research contracts carry `observed_through <= available_through <= as_of` (`src/research/contracts.py::Provenance`, S05.1.03, currently Implemented - unverified);
* the Phase II market-by-order schema adds `ts_event`, `ts_recv`, `available_at` (P27.1.01).

The names overlap but the meanings differ. A single field called "time" or "timestamp" that is sometimes the event time and sometimes the publication time is the standard source of look-ahead error.

## Decision

1. Define ONE contract of eight timestamps, each tz-aware UTC at nanosecond resolution, never conflated and never defaulted from each other: `event_time`, `valid_time` (instant or half-open interval), `publication_time`, `receipt_time`, `known_time`, `available_time`, `revision_time` (with `revision_id`), `ingestion_time`. Each record states which of them it carries; an absent one is absent, not copied from another.
2. The contract is a pure-data module in the new layer-2 package `dataplatform` (ADR-0008): frozen dataclasses, ordering invariants, a validator. It imports nothing from the engine or from `research`.
3. Bridges are adapters, placed in the higher layer that may import both sides (`research`, layer 6): `engine_event <-> contract` and `bitemporal_row <-> contract`. They are total and invertible on the fields both sides carry, and they refuse (do not guess) a field the source does not have.
4. Verified original components are NOT refactored. The adapters wrap them and are covered by regression tests that run the existing S05 suites unchanged.

Ordering invariants (all checked by the validator; a violation is a typed error, never a silent repair): `event_time <= publication_time` (a datum cannot be published before the event it describes; exceptions such as scheduled releases of expected values are a different record type), `publication_time <= available_time`, `receipt_time <= known_time`, `receipt_time <= ingestion_time`, `known_time <= available_time` only when a latency policy is declared, `first revision_time >= publication_time`. A decision at `t` may use a datum iff `available_time <= t` (non-strict, as `contracts.py` does).

Mapping of the existing vocabularies (what is carried today; "absent" means the existing component has no such field and the bridge must refuse to fabricate it):

| Contract field | Engine | Bitemporal store | Research contracts | MBO schema (P27.1.01) |
|---|---|---|---|---|
| event_time | payload time of the event | valid_time for a point observation | observed_through | ts_event |
| valid_time | absent | valid_time | absent | absent |
| publication_time | absent | absent | absent | absent |
| receipt_time | absent | absent | absent | ts_recv |
| known_time | absent | known_time | absent | absent |
| available_time | available_at | equal to known_time (assumption: the store has no separate latency) | available_through | available_at |
| revision_time / id | absent | later known_time for the same valid_time; `revision` counter | vintage first/revised | absent |
| ingestion_time | absent | not stored (row id order only) | absent | absent |

## Alternatives rejected

* Unify on one store (OD-01 option a): rewrites verified S05 code; the time-parse downgrade is not yet re-verified.
* Leave the vocabularies implicit: reproduces the conflation this record exists to prevent.

## Consequences

* Real-time macro vintages (P24.08.01), PIT panels (P24.13.01) and event data (P27.1.*) share one timestamp semantics.
* The bitemporal store has no `publication_time`, `receipt_time` or `ingestion_time`; adding them is a schema change and belongs to the raw store (ADR-0002), not to the store.

## Required tests (acceptance for the Wave 1 row set)

Point-in-time invariants (property tests over generated timestamp sets); delayed-publication (a datum published after the decision time is invisible at the decision time); revision (a later vintage never changes what an earlier `as_of` returns); timezone (DST transitions, offsets, naive input refused); historical replay (the engine replays a stored sequence and sees the same data as `as_of`); mutation controls (swapping `event_time` and `available_time` must fail at least one test).

## Open assumptions

The strictness of `event_time <= publication_time` for forward-dated releases, and the latency policy that relates `known_time` to `available_time`, are assumptions to confirm at implementation.

## Reconciliation with the merged implementation (tip dbe4533)

`RawStore.put(..., temporal=...)` already accepts event, valid, publication, known, available-at, revision and ingestion times as separate optional facts, takes the receipt time as `retrieved_at`, refuses impossible orders and normalises to UTC (tests: delayed publication, revision as a new record, time zones, replay). The bridge `research.dataplatform_bridge.research_provenance` maps a fetch record into the existing `research.contracts.Provenance`. What remains for this ADR: a single canonical dataclass of the eight timestamps shared by the store, `BitemporalStore` and the engine adapter, the engine-event adapter (`Event.ts_ns`/`available_at`), and the cross-store point-in-time invariants and historical-replay tests listed above.
