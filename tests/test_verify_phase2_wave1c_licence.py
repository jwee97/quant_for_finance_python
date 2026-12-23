"""Wave 1c independent re-verification of P24.01.02 (licence record): fuzz of the Licence invariants (unknown is never permission, attribution included), every registry row, the gate on every (row, operation), the three documented providers, the rawstore export refusal."""
from __future__ import annotations

import itertools
import random

import pytest

from src.dataplatform import registry as R
from src.dataplatform.rawstore import RawStore

KW = dict(provider="yahoo", dataset="equity_etf_daily", endpoint="https://q/x", retrieved_at="2026-12-23T10:00:00Z")


def random_licence(rng):
    kw = {f: rng.choice(R.PERMISSIONS) for f in R.RIGHT_FIELDS}
    kw.update(attribution_required=rng.choice(R.PERMISSIONS), verified=rng.random() < .5, basis=rng.choice(R.LICENCE_BASES), terms_url=rng.choice(["", "https://t/x"]),
              terms_read_on=rng.choice(["", "2026-12-01"]), reviewer=rng.choice(["", "role"]), clause_ref=rng.choice(["", "s2"]), note=rng.choice(["", "n"]), attribution=rng.choice(["", "credit"]))
    return kw


def test_licence_invariants_over_4000_random_records():
    built = refused = 0
    for seed in range(4000):
        rng = random.Random(seed)
        kw = random_licence(rng)
        try:
            lic = R.Licence(**kw)
        except R.RegistryError:
            refused += 1
            continue
        built += 1
        for op in R.OPERATIONS:
            got = lic.permits(op)
            if not lic.verified:
                assert got is False, (kw, op)                                   # terms not read grants nothing: attribution included (the old PIN4)
            elif op == "attribution":
                assert got == (lic.attribution_required != "unknown"), (kw, op)
            else:
                assert got == (getattr(lic, op) == "yes"), (kw, op)
        if not lic.verified:
            assert all(getattr(lic, f) != "yes" for f in R.RIGHT_FIELDS), kw
        assert lic.redistributable == (lic.verified and lic.redistribution == "yes")
    assert built > 300 and refused > 300, (built, refused)


@pytest.mark.parametrize("bad", [True, "yes", 1, None, "True"])
def test_verified_must_be_a_real_boolean(bad):
    with pytest.raises(R.RegistryError):
        R.Licence(note="n", verified=bad)


@pytest.mark.parametrize("field", list(R.RIGHT_FIELDS) + ["attribution_required"])
@pytest.mark.parametrize("bad", ["Yes", "YES", "true", "", " yes", "yes\n", "y", None, True, 1])
def test_rights_accept_only_the_three_exact_words(field, bad):
    with pytest.raises(R.RegistryError):
        R.Licence(note="n", **{field: bad})


def test_every_registry_row_has_a_nonempty_explicit_licence_and_unverified_rows_deny_everything():
    assert len(R.ROWS) >= 30
    for r in R.ROWS:
        lic = r.licence
        assert lic.note or lic.terms_url or lic.attribution or lic.storage_restriction, r.key
        if not lic.verified:
            for op in R.OPERATIONS:
                with pytest.raises(R.LicenceError):
                    R.licence_gate(op, r.provider, r.dataset)
        for op in R.OPERATIONS:
            try:
                R.licence_gate(op, r.provider, r.dataset)
                assert lic.permits(op)
            except R.LicenceError:
                assert not lic.permits(op)
        assert R.quarantined(r.provider, r.dataset) == (not lic.permits("redistribution"))


def test_the_three_documented_providers_are_encoded_and_refused_for_export():
    by = {r.key: r.licence for r in R.ROWS}
    fz = by["finzdata/futures_contracts"]
    assert fz.redistribution == "no" and "raw" in (fz.storage_restriction + fz.note).lower()
    fred = by["fred/macro_series_csv"]
    assert fred.redistribution != "yes" and "third-party" in (fred.storage_restriction + fred.note).lower()
    for k in ("yahoo/equity_etf_daily", "yahoo/futures_chart"):
        assert by[k].redistribution == "no" and "owns" in (by[k].storage_restriction + by[k].note).lower()
    for k in ("finzdata/futures_contracts", "fred/macro_series_csv", "yahoo/equity_etf_daily", "yahoo/futures_chart"):
        with pytest.raises(R.LicenceError):
            R.licence_gate("redistribution", *k.split("/"))


def test_rawstore_export_is_refused_for_no_redistribution_and_leaves_nothing_behind(tmp_path):
    s = RawStore(tmp_path / "rs")
    rec = s.put(b"body", **KW)
    assert rec.licence_ref["quarantined"] is True and rec.licence_ref["redistribution"] == "no"
    with pytest.raises(R.LicenceError):
        s.export_bundle(tmp_path / "out")
    with pytest.raises(R.LicenceError):
        s.export_bundle(tmp_path / "out", [rec.fetch_id])
    assert not (tmp_path / "out").exists()


def test_rawstore_export_mixed_selection_is_refused_as_a_whole(tmp_path):
    s = RawStore(tmp_path / "rs")
    ok = s.put(b"a", provider="ecb", dataset="euro_fx_reference_rates", endpoint="https://q/x", retrieved_at="2026-12-23T10:00:00Z")
    bad = s.put(b"b", **KW)
    if R.licence_gate("redistribution", "ecb", "euro_fx_reference_rates"):
        pass
    with pytest.raises(R.LicenceError):
        s.export_bundle(tmp_path / "out", [ok.fetch_id, bad.fetch_id])
    assert not (tmp_path / "out").exists()
    done = s.export_bundle(tmp_path / "out2", [ok.fetch_id])
    assert done["records"] == 1 and RawStore(tmp_path / "out2").audit()["ok"]


def test_the_licence_ref_stored_beside_a_response_comes_from_the_registry_not_the_caller(tmp_path):
    s = RawStore(tmp_path / "rs")
    with pytest.raises(TypeError):
        s.put(b"x", **KW, licence_ref={"redistribution": "yes"})
    with pytest.raises(TypeError):
        s.put(b"x", **KW, origin="historical")
    rec = s.put(b"x", **KW)
    assert rec.licence_ref == R.licence_ref("yahoo", "equity_etf_daily")


def test_origin_class_synthetic_cannot_be_stored_as_historical(tmp_path):
    s = RawStore(tmp_path / "rs")
    assert s.put(b"x", provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23").origin == "synthetic"
    assert s.put(b"x", **KW).origin == "historical"


strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


@strict("W1C-P1: a VERIFIED provider licence may say its terms were read (terms_read_on) or reviewed (reviewed_on) on a date in the future (2099-01-01 is accepted): the evidence date of a licence record cannot post-date the record")
@pytest.mark.parametrize("field", ["terms_read_on", "reviewed_on"])
def test_pin_licence_evidence_dates_cannot_be_in_the_future(field):
    kw = dict(note="n", verified=True, terms_url="https://t/x", terms_read_on="2026-12-01", reviewer="role", reviewed_on="2026-12-01")
    kw[field] = "2099-01-01"
    with pytest.raises(R.RegistryError):
        R.Licence(**kw)


@strict("W1C-P2: reviewed_on earlier than terms_read_on (the review happened before the terms were read) is accepted")
def test_pin_review_cannot_precede_reading():
    with pytest.raises(R.RegistryError):
        R.Licence(note="n", verified=True, terms_url="https://t/x", terms_read_on="2026-12-01", reviewer="role", reviewed_on="2026-01-01")


def test_user_responsibility_basis_can_assert_rights_without_a_clause_reported():
    """Design observation, not a pin: basis 'user_responsibility' with verified=True and 'yes' needs neither reviewer nor clause_ref. No committed user_responsibility row grants redistribution."""
    for r in R.ROWS:
        if r.licence.basis == "user_responsibility":
            assert not r.licence.permits("redistribution"), r.key                 # no committed row uses the loophole to grant redistribution
    lic = R.Licence(note="n", verified=True, basis="user_responsibility", redistribution="yes")
    assert lic.permits("redistribution")
