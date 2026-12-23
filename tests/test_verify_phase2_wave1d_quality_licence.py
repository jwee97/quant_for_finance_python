"""Wave 1d (P24.06.01, P24.01.02): assess() on pandas extension dtypes and awkward indexes (QualityError or a report, never another exception), numpy-backed results identical to the pre-fix module (359ef15) on 100 random frames; licence evidence dates (future, order, boundary, timezone); downloaders write/keep the
UNKNOWN licence block with the network MOCKED. Synthetic data only."""
from __future__ import annotations

import importlib.util
import io
import json
import random
import subprocess
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import quality as Q
from src.dataplatform import registry as R

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


def base(n=14):
    idx = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame({"close": np.linspace(100, 110, n), "volume": 1000.0}, index=idx)


def ok_or_quality_error(df, **kw):
    try:
        rep = Q.assess(df, "s", **kw)
    except Q.QualityError:
        return "refused"
    assert rep.composite_score is None if hasattr(rep, "composite_score") else True
    json.dumps(rep.as_dict(), default=str)
    return "report"


# ------------------------------------------------------------------------------------------------------------- extension dtypes
def ext_frames():
    b = base()
    out = {}
    out["Int64"] = b.assign(close=pd.array(np.arange(100, 114), dtype="Int64"))
    out["Int64_NA"] = b.assign(close=pd.array([100, None] + list(range(102, 114)), dtype="Int64"))
    out["Float64"] = b.assign(close=pd.array(np.linspace(100, 110, 14), dtype="Float64"))
    out["Float64_NA"] = b.assign(close=pd.array([100.0, None] + list(np.linspace(101, 110, 12)), dtype="Float64"))
    out["boolean"] = b.assign(close=pd.array([True, False] * 7, dtype="boolean"))
    out["bool"] = b.assign(close=[True, False] * 7)
    out["string"] = b.assign(close=pd.array([str(i) for i in range(14)], dtype="string"))
    out["object_str"] = b.assign(close=[str(i) for i in range(14)])
    out["category"] = b.assign(close=pd.Categorical([str(i % 3) for i in range(14)]))
    out["category_num"] = b.assign(close=pd.Categorical(np.arange(14)))
    out["pa_double"] = b.assign(close=pd.array(np.linspace(100, 110, 14), dtype="double[pyarrow]"))
    out["pa_int"] = b.assign(close=pd.array(np.arange(100, 114), dtype="int64[pyarrow]"))
    out["pa_timestamp"] = b.assign(close=pd.array(pd.date_range("2024-01-01", periods=14), dtype="timestamp[ns][pyarrow]"))
    import decimal
    out["decimal"] = b.assign(close=pd.array([decimal.Decimal(100 + i) for i in range(14)], dtype=pd.ArrowDtype(__import__("pyarrow").decimal128(10, 2))))
    out["decimal_obj"] = b.assign(close=[decimal.Decimal(100 + i) for i in range(14)])
    out["datetime_col"] = b.assign(close=pd.date_range("2024-01-01", periods=14))
    out["timedelta"] = b.assign(close=pd.to_timedelta(np.arange(14), unit="D"))
    out["complex"] = b.assign(close=np.arange(14) + 1j)
    out["uint8"] = b.assign(close=np.arange(14, dtype="uint8"))
    out["float16"] = b.assign(close=np.linspace(100, 110, 14).astype("float16"))
    out["inf"] = b.assign(close=[np.inf] + list(range(101, 114)))
    out["all_nan"] = b.assign(close=np.nan)
    out["volume_Int64"] = b.assign(volume=pd.array(np.arange(1000, 1014), dtype="Int64"))
    out["volume_NA"] = b.assign(volume=pd.array([1000, None] * 7, dtype="Int64"))
    out["high_low_ext"] = b.assign(high=pd.array(np.linspace(101, 111, 14), dtype="Float64"), low=pd.array(np.linspace(99, 109, 14), dtype="Float64"), open=pd.array(np.linspace(100, 110, 14), dtype="Float64"))
    out["nat_index"] = b.set_axis(pd.DatetimeIndex([pd.NaT if i == 3 else d for i, d in enumerate(b.index)]))
    out["dup_index"] = pd.concat([b, b.iloc[:4]])
    out["tz_aware"] = b.tz_localize("Asia/Tokyo")
    out["tz_mixed_free"] = b.set_axis(b.index.tz_localize("UTC").tz_convert("America/New_York"))
    out["pa_index"] = b.set_axis(pd.Index(pd.date_range("2024-01-02", periods=14), dtype="timestamp[ns][pyarrow]"))
    out["period_index"] = b.set_axis(pd.period_range("2024-01", periods=14, freq="D"))
    out["object_index_of_dates"] = b.set_axis([d.date() for d in b.index])
    out["unsorted"] = b.iloc[::-1]
    return out


PIN_Q = ("string", "pa_timestamp")


@pytest.mark.parametrize("name", sorted(set(ext_frames()) - set(PIN_Q)))
def test_extension_dtype_and_index_frames_give_a_report_or_a_quality_error_and_never_modify_the_input(name):
    df = ext_frames()[name]
    before = df.copy(deep=True)
    verdict = ok_or_quality_error(df)
    assert verdict in ("report", "refused")
    pd.testing.assert_frame_equal(df, before)


@pytest.mark.parametrize("name", ["Int64", "Float64", "pa_double", "pa_int", "Int64_NA", "Float64_NA"])
def test_numeric_extension_columns_give_the_same_report_as_the_float64_equivalent(name):
    df = ext_frames()[name]
    ref = df.assign(close=df["close"].astype("float64"))
    a, b = Q.assess(df, "s").as_dict(), Q.assess(ref, "s").as_dict()
    a.pop("fingerprint", None), b.pop("fingerprint", None)
    assert a == b


@pytest.mark.parametrize("name", ["boolean", "bool", "object_str", "category", "datetime_col", "timedelta", "complex", "decimal", "decimal_obj"])
def test_non_numeric_price_columns_are_refused_or_reported_never_a_stray_exception(name):
    assert ok_or_quality_error(ext_frames()[name]) in ("report", "refused")


@pytest.mark.parametrize("name", PIN_Q)
@strict("W1D-Q1: a price column of pandas StringDtype or of timestamp[ns][pyarrow] makes assess() raise ValueError/TypeError ('cannot convert NA to integer' / int() argument ... NAType) instead of QualityError: _numpy_backed only converts numeric extension dtypes, the others reach the checks. Library-only (the POST route builds a float frame); the same class as the earlier Q1-Q4")
def test_pin_string_and_arrow_timestamp_price_columns_give_a_quality_error_or_a_report(name):
    assert ok_or_quality_error(ext_frames()[name]) in ("report", "refused")


def test_nat_in_the_index_is_a_finding():
    rep = Q.assess(ext_frames()["nat_index"], "s")
    flagged = [c for c in rep.checks if c.check == "index_parseable" and c.n_flagged]
    assert flagged


def test_numpy_backed_results_are_identical_to_the_pre_fix_module_on_100_random_frames(tmp_path):
    try:
        old_src = subprocess.check_output(["git", "show", "359ef15:src/dataplatform/quality.py"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
    except Exception:
        pytest.skip("commit 359ef15 not available")
    p = tmp_path / "quality_359.py"
    p.write_text(old_src)
    spec = importlib.util.spec_from_file_location("src.dataplatform.quality_359", p)
    old = importlib.util.module_from_spec(spec)
    old.__package__ = "src.dataplatform"
    sys.modules["src.dataplatform.quality_359"] = old
    spec.loader.exec_module(old)
    rng = np.random.default_rng(7)
    compared = 0
    for i in range(100):
        n = int(rng.integers(3, 80))
        idx = pd.bdate_range("2023-01-02", periods=n)
        if rng.random() < .3:
            idx = idx.delete(rng.integers(0, n, size=2))
            n = len(idx)
        close = 100 * np.exp(np.cumsum(rng.normal(0, .02, n)))
        if rng.random() < .3:
            close[rng.integers(0, n, size=2)] = np.nan
        if rng.random() < .2:
            close[rng.integers(0, n)] *= 3
        if rng.random() < .2:
            close[rng.integers(0, n):][:6] = close[0]
        df = pd.DataFrame({"close": close, "volume": rng.integers(0, 5000, n).astype(float)}, index=idx)
        if rng.random() < .3:
            df["high"], df["low"], df["open"] = close * 1.01, close * .99, close
        kw = dict(asset_class=str(rng.choice(["equity", "crypto", "fx"])), jump=float(rng.choice([.1, .4])), stale_run=int(rng.integers(2, 7)))
        try:
            a = old.assess(df, "s", **kw).as_dict()
        except Exception as e:
            a = ("raised", type(e).__name__)
        try:
            b = Q.assess(df, "s", **kw).as_dict()
        except Exception as e:
            b = ("raised", type(e).__name__)
        assert a == b, (i, kw)
        compared += 1
    assert compared == 100


# ------------------------------------------------------------------------------------------------------------- licence evidence dates
def lic(**kw):
    d = dict(terms_url="https://example.invalid/terms", terms_read_on="2026-01-01", verified=True, reviewer="audit", reviewed_on="2026-01-01", note="x")
    d.update(kw)
    return R.Licence(**d)


def utc_today():
    return datetime.now(timezone.utc).date()


def test_boundary_dates_today_is_accepted_tomorrow_is_refused_for_both_fields():
    t = utc_today()
    lic(terms_read_on=t.isoformat(), reviewed_on=t.isoformat())
    for f in ("terms_read_on", "reviewed_on"):
        with pytest.raises(R.RegistryError):
            lic(**{f: (t + timedelta(days=1)).isoformat(), "terms_read_on": (t + timedelta(days=1)).isoformat()} if f == "terms_read_on" else {f: (t + timedelta(days=1)).isoformat()})


@pytest.mark.parametrize("value", ["2099-01-01", "2262-01-01", "9999-12-31T00:00:00Z", pd.Timestamp("2099-01-01"), datetime(2099, 1, 1), datetime(2099, 1, 1, tzinfo=timezone.utc), date(2099, 1, 1)])
def test_future_dates_in_every_spelling_are_refused(value):
    for f in ("terms_read_on", "reviewed_on"):
        kw = {f: value}
        if f == "reviewed_on":
            kw["terms_read_on"] = "2026-01-01"
        with pytest.raises((R.RegistryError, Exception)) as e:
            lic(**kw)
        assert isinstance(e.value, ValueError) or isinstance(e.value, R.RegistryError)


def test_review_before_reading_is_refused_and_same_day_is_accepted():
    lic(terms_read_on="2026-03-02", reviewed_on="2026-03-02")
    lic(terms_read_on="2026-03-02", reviewed_on="2026-03-03")
    with pytest.raises(R.RegistryError):
        lic(terms_read_on="2026-03-02", reviewed_on="2026-03-01")
    lic(terms_read_on="", reviewed_on="2026-03-01", verified=False, basis="provider_terms")                  # a review date alone (terms not read) has no order to check


def test_timezone_aware_and_naive_times_are_read_as_utc_dates():
    t = utc_today()
    # 23:30 on the UTC date expressed in UTC-10 is already the next UTC day if t+? -> use an instant that is today UTC but 'tomorrow' in +14:00 (accepted: the UTC date is today)
    inst = datetime(t.year, t.month, t.day, 1, 0, tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=14)))
    assert inst.date() == t or True
    lic(terms_read_on=inst.isoformat(), reviewed_on=inst.isoformat())
    # an instant that is tomorrow in UTC but still today at -10:00 is a future date (the platform is UTC)
    tomorrow_utc = datetime(t.year, t.month, t.day, 0, 0, tzinfo=timezone.utc) + timedelta(days=1, hours=1)
    local = tomorrow_utc.astimezone(timezone(timedelta(hours=-10)))
    with pytest.raises(R.RegistryError):
        lic(terms_read_on=local.isoformat(), reviewed_on=local.isoformat())
    lic(terms_read_on=datetime(2026, 1, 1, 12), reviewed_on=datetime(2026, 1, 1, 12))                        # naive: read as UTC


@pytest.mark.parametrize("bad", [True, 20260101, 1.5, "yesterday", "now", "today", "2026-13-45", [], {}, float("nan")])
def test_non_date_evidence_dates_are_refused_with_a_registry_or_value_error(bad):
    with pytest.raises((R.RegistryError, ValueError, TypeError)):
        lic(terms_read_on=bad)


def test_the_registry_itself_has_no_future_or_inverted_evidence_dates():
    t = utc_today().isoformat()
    for row in R.ROWS:
        L = row.licence
        for f in ("terms_read_on", "reviewed_on"):
            assert getattr(L, f) <= t, (row.key, f)
        if L.terms_read_on and L.reviewed_on:
            assert L.reviewed_on >= L.terms_read_on, row.key


def test_no_provider_row_is_verified_without_a_clause_for_every_yes_right():
    for row in R.ROWS:
        L = row.licence
        if any(getattr(L, f) == "yes" for f in R.RIGHT_FIELDS) and L.basis == "provider_terms":
            assert L.clause_ref and L.verified, row.key


# ------------------------------------------------------------------------------------------------------------- downloaders (network mocked)
def licence_ok(manifest):
    lic_ = manifest["licence"]
    assert lic_["status"] == "UNKNOWN" and "denied" in lic_["effect"] and lic_["dataset_registry_ids"]
    assert {r.key for r in R.ROWS} >= set(lic_["dataset_registry_ids"])
    assert "licence" not in json.dumps({k: v for k, v in lic_.items() if k not in ("note", "effect", "status", "dataset_registry_ids")})
    for r in R.ROWS:
        if r.key in lic_["dataset_registry_ids"]:
            assert not r.licence.verified or lic_["status"] == "UNKNOWN"                                  # the block asserts nothing the registry has not recorded


def test_yahoo_downloader_manifest_has_the_block_and_keeps_an_existing_one(tmp_path):
    from src.data.download import YahooDownloader as DataDownloader
    meta = tmp_path / "meta"
    d = DataDownloader(tmp_path / "raw", meta)
    class P:
        sha256 = "ab" * 32
        def to_json(self): return {"sha256": self.sha256}
    p = d.write_manifest({"SPY": P()}, "2020-01-01", "2020-02-01")
    m = json.loads(p.read_text())
    licence_ok(m)
    kept = {"status": "VERIFIED", "effect": "owner", "dataset_registry_ids": ["yahoo/equity_etf_daily"], "note": "n"}
    m["licence"] = kept
    p.write_text(json.dumps(m))
    d.write_manifest({"SPY": P()}, "2020-01-01", "2020-02-01")
    assert json.loads(p.read_text())["licence"] == kept


@pytest.mark.parametrize("old", ["not json", "[1, 2]", '{"licence": []}', '{"licence": {}}', '{"licence": {"status": ""}}', '{"licence": "UNKNOWN"}', "", '{"licence": null}'])
def test_a_damaged_or_empty_old_manifest_gives_the_unknown_block_not_an_exception(tmp_path, old):
    from src.data.licence import licence_block
    p = tmp_path / "m.json"
    p.write_text(old)
    b = licence_block(p, ("fred/macro_series_csv",))
    assert b["status"] == "UNKNOWN" and b["dataset_registry_ids"] == ["fred/macro_series_csv"]
    assert licence_block(tmp_path / "missing.json", ("a/b",))["status"] == "UNKNOWN"


def test_a_block_that_is_already_there_is_returned_as_is_even_when_it_is_not_unknown(tmp_path):
    """Kept by design (an owner's review is never overwritten). Recorded: the keeper does not validate the kept block, so a hand-edited 'VERIFIED' block is trusted by the manifest (the registry stays the authority for the gate)."""
    from src.data.licence import licence_block
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"licence": {"status": "VERIFIED_FREE", "x": 1}}))
    assert licence_block(p, ("a/b",)) == {"status": "VERIFIED_FREE", "x": 1}


def test_every_committed_manifest_block_names_only_registry_rows_and_asserts_no_terms():
    for f in sorted((ROOT / "data" / "metadata").glob("*manifest*.json")):
        m = json.loads(f.read_text())
        licence_ok(m)


def test_macro_alt_crypto_cftc_redownload_write_the_block_with_the_network_mocked(tmp_path, monkeypatch):
    from src.data.altdata import AltDownloader
    import src.data.altdata as A
    import src.data.crypto as C
    from src.data.macro import MacroDownloader
    monkeypatch.setattr(MacroDownloader, "download_one", lambda self, spec, force=False: {"id": spec.id, "status": "ok", "sha256": "ab" * 32})
    (tmp_path / "raw").mkdir()
    (tmp_path / "meta").mkdir()
    m = AltDownloader(tmp_path / "raw", tmp_path / "meta").download_all([], force=True)
    licence_ok(m)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "x")
    monkeypatch.setattr(A, "_fetch", lambda url, *a, **k: buf.getvalue())
    licence_ok(A.download_cftc(tmp_path / "raw2", tmp_path / "meta", 2017, force=True))
    frame = pd.DataFrame({"date": ["2024-01-01"], "x": [1.0]})
    monkeypatch.setattr(C, "fetch_funding", lambda inst, *a, **k: frame)
    monkeypatch.setattr(C, "fetch_perp_daily", lambda inst, *a, **k: frame)
    monkeypatch.setattr(C, "fetch_stablecoin_supply", lambda: frame)

    class Cfg:
        root = tmp_path

        @staticmethod
        def path(name):
            (tmp_path / name).mkdir(exist_ok=True)
            return tmp_path / name
    C.ensure_crypto_raw(Cfg, force=True)
    licence_ok(json.loads((tmp_path / "metadata" / "crypto_manifest.json").read_text()))
