"""Independent re-verification (round 2) of the Fundamentals -> Alpha panel token (S15.2.28) and of the model-version check (S10.0.18).

Written by the re-verifier, not the fixer. Tokens are minted here with the verifier's own HMAC code (same-process key, the documented limit) and attacked from the receiving side; a strict xfail pins a defect and is
never weakened."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json

import pandas as pd
import pytest

from src.fundamentals.lab import panelseal as PS
from src.fundamentals.lab.book import _KEY
from src.webapp import integration_inputs as ii
from src.webapp.api import ApiError
from tests.fundlab_panel_util import sealed_book, signed_panel
from tests.test_pfe_api import app, kv, post, refused  # noqa: F401
from tests.test_verify_integration_dist_rates import ASSETS, dist_body, handoff
from tests.test_verify_integration_labs import apost, arefused, book_px, ic_body, panel


def own_token(text, origin="historical", now=None, **over):
    """A token minted with the verifier's own canonical JSON + HMAC (not the fixer's sign_panel)."""
    t = now or dt.datetime.now(dt.timezone.utc)
    payload = {"v": 1, "origin": origin, "book": "b" * 64, "factor": "roe", "first": "2020-01-01", "last": "2020-02-01", "panel_sha256": hashlib.sha256(text.strip().encode()).hexdigest(), "issued_at": t.strftime("%Y-%m-%dT%H:%M:%SZ")}
    payload.update(over)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return raw.hex() + "." + hmac.new(_KEY, b"panel-seal-v1|" + raw, hashlib.sha256).hexdigest()


TEXT = "2020-01-02|A:1,B:2,C:3,D:4,E:5;2020-01-03|A:1,B:2,C:3,D:4,E:6"


# ---------------------------------------------------------------------------------------------------------------------------------------- unit: verify_panel_token
def test_own_minted_token_verifies_and_matches_the_fixers_format():
    assert PS.verify_panel_token(own_token(TEXT), TEXT)["origin"] == "historical"
    assert PS.verify_panel_token(PS.sign_panel(TEXT, "typed", "d", "f", "2020-01-02", "2020-01-03"), TEXT)["origin"] == "typed"


@pytest.mark.parametrize("bad", [None, "", " ", "\n", 0, 1, True, [], {}, ["a.b"], b"abc", 10 ** 400, float("nan")])
def test_non_string_or_empty_tokens_are_a_panel_token_error(bad):
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(bad, TEXT)


def test_unicode_lookalikes_and_odd_characters_are_a_panel_token_error_never_another_exception():
    tok = own_token(TEXT)
    body, sig = tok.split(".")
    cases = {
        "cyrillic in body": body[:-1] + "\u0430" + "." + sig,
        "fullwidth digit in body": "\uff11" + body[1:] + "." + sig,
        "nul": body + ".\x00" + sig,
        "dot variants": body + "\u2024" + sig,
        "double token": tok + "." + tok,
        "two tokens space separated": tok + " " + tok,
        "two tokens comma separated": tok + "," + tok,
        "truncated sig": body + "." + sig[:-1],
        "truncated body": body[:-2] + "." + sig,
        "odd length body": body[:-1] + "." + sig,
        "empty body": "." + sig, "empty sig": body + ".", "just dot": ".", "overlong": "a" * 5000 + "." + sig,
        "negative: only sig": sig, "0x prefix": "0x" + body + "." + sig,
    }
    for name, t in cases.items():
        with pytest.raises(PS.PanelTokenError):
            PS.verify_panel_token(t, TEXT)
            pytest.fail(f"accepted: {name}")


@pytest.mark.xfail(strict=True, reason="DEFECT (S15.2.28/S21.0.15, low): a token whose SIGNATURE half contains a non-ASCII character makes hmac.compare_digest raise TypeError (not PanelTokenError); resolve_panel_origin catches only PanelTokenError, so the Alpha Lab answers a 500 instead of a 400 refusal")
@pytest.mark.parametrize("sigpart", ["\u0430" * 64, "\u0661" * 64, "\U0001f600", "abc\u00e9", "\uff41" * 64])
def test_non_ascii_signature_is_a_panel_token_error(sigpart):
    body = own_token(TEXT).split(".")[0]
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(body + "." + sigpart, TEXT)


@pytest.mark.parametrize("sigpart", ["\u0430" * 64, "\U0001f600"])
def test_api_non_ascii_signature_is_still_a_400_because_the_route_wrapper_converts_the_TypeError(app, sigpart):
    px, df = panel(app, n=40, seed=33)
    body = signed_panel(df)[1].split(".")[0]
    with pytest.raises(ApiError):
        app.extra_post["/api/alphaexp/ic"](ic_body(df, origin="historical", ext_signal_token=body + "." + sigpart))


def test_case_and_whitespace_changes_never_change_what_a_token_proves():
    tok = own_token(TEXT)
    body, sig = tok.split(".")
    assert PS.verify_panel_token("  " + tok + "\n", TEXT)["origin"] == "historical"                          # outer whitespace is stripped: same token
    assert PS.verify_panel_token(body.upper() + "." + sig, TEXT) == PS.verify_panel_token(tok, TEXT)           # same bytes: the identical payload (documented as benign malleability of the hex spelling)
    # bytes.fromhex ignores ASCII whitespace inside the BODY: the same bytes, the same signature, the same payload (benign malleability, documented here)
    assert PS.verify_panel_token(body[:10] + " " + body[10:] + "." + sig, TEXT)["origin"] == "historical"
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(body + "." + sig.upper(), TEXT)                                                    # a different SPELLING of the signature is refused
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(tok.replace(".", ". "), TEXT)


def test_a_token_binds_the_exact_panel_text_different_panel_digit_date_asset_whitespace_case():
    tok = own_token(TEXT)
    for other in (TEXT.replace("E:6", "E:7"), TEXT.replace("2020-01-03", "2020-01-04"), TEXT.replace("A:", "Z:"), TEXT.replace("|", " |", 1), TEXT.replace(",", ", ", 1), TEXT.lower(),
                  TEXT + ";", TEXT.replace("1", "\u0661", 1), TEXT[:-1], "", TEXT + " x"):
        with pytest.raises(PS.PanelTokenError):
            PS.verify_panel_token(tok, other)
    assert PS.verify_panel_token(tok, "\n " + TEXT + "  \n")["origin"] == "historical"                           # only OUTER whitespace is ignored (the parser ignores it too)


@pytest.mark.parametrize("over", [{"origin": ""}, {"origin": None}, {"origin": "Historical"}, {"origin": "historical "}, {"origin": "platform"}, {"origin": ["historical"]}, {"v": 2}, {"v": "1"},
                                  {"panel_sha256": ""}, {"panel_sha256": None}, {"issued_at": "2020-01-01"}, {"issued_at": ""}, {"issued_at": None}, {"issued_at": "2099-01-01T00:00:00Z"}])
def test_a_correctly_signed_payload_with_a_bad_origin_version_hash_or_time_is_refused(over):
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(own_token(TEXT, **over), TEXT)


def test_empty_origin_and_missing_fields_in_a_signed_payload_are_refused():
    raw = json.dumps({"v": 1, "origin": "historical", "issued_at": "2020-01-01T00:00:00Z"}, sort_keys=True).encode()
    tok = raw.hex() + "." + hmac.new(_KEY, b"panel-seal-v1|" + raw, hashlib.sha256).hexdigest()
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(tok, TEXT)
    for raw in (b"[]", b"null", b"\xff\xfe", b"{}", b'"historical"'):
        tok = raw.hex() + "." + hmac.new(_KEY, b"panel-seal-v1|" + raw, hashlib.sha256).hexdigest()
        with pytest.raises(PS.PanelTokenError):
            PS.verify_panel_token(tok, TEXT)


def test_expiry_and_future_boundaries():
    now = dt.datetime(2026, 6, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
    ok = lambda ago: PS.verify_panel_token(own_token(TEXT, now=now - ago), TEXT, now=now)  # noqa: E731
    assert ok(dt.timedelta(days=13, hours=23))["origin"] == "historical"
    with pytest.raises(PS.PanelTokenError, match="expired"):
        ok(dt.timedelta(days=14, seconds=2))
    assert PS.verify_panel_token(own_token(TEXT, now=now + dt.timedelta(minutes=4)), TEXT, now=now)
    with pytest.raises(PS.PanelTokenError, match="future"):
        PS.verify_panel_token(own_token(TEXT, now=now + dt.timedelta(minutes=6)), TEXT, now=now)


def test_a_token_signed_with_another_key_or_another_domain_label_is_refused():
    raw = json.dumps({"v": 1, "origin": "historical", "panel_sha256": hashlib.sha256(TEXT.encode()).hexdigest(), "issued_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, sort_keys=True, separators=(",", ":")).encode()
    for key, dom in ((b"other key", b"panel-seal-v1|"), (_KEY, b""), (_KEY, b"panel-seal-v2|"), (_KEY, b"fundlab-provenance|")):
        tok = raw.hex() + "." + hmac.new(key, dom + raw, hashlib.sha256).hexdigest()
        with pytest.raises(PS.PanelTokenError, match="signature"):
            PS.verify_panel_token(tok, TEXT)


def test_origin_of_source_never_grants_historical_to_typed_or_unknown_books():
    for s in ("user_file", "mixed", "unknown", "", "Platform", "platform ", None, 5):
        assert PS.origin_of_source(s) == "typed"
    assert PS.origin_of_source("simulated") == "simulated" and PS.origin_of_source("platform") == "historical"


def test_a_book_that_is_not_platform_sealed_signs_typed_or_simulated_only():
    px_book = sealed_book("platform")
    assert PS.origin_of_source(px_book.source) == "historical"
    from src.fundamentals.lab.book import simulate_world
    raw = simulate_world(6, 3, 1, 0, 2, 0.1, lag_jitter=0)
    assert PS.origin_of_source(raw.source) != "historical"


# ---------------------------------------------------------------------------------------------------------------------------------------- API: the Alpha Lab receiver
def test_api_every_forged_form_of_the_token_is_a_400_never_a_500_and_never_a_historical_handoff(app):
    px, df = panel(app, n=40, seed=21)
    text, tok = signed_panel(df)
    body, sig = tok.split(".")
    cases = {
        "double": tok + "." + tok, "truncated": tok[:-3], "empty parts": ".", "overlong": "a" * 2000 + "." + sig,
        "upper sig": body + "." + sig.upper(), "token with panel text": tok + text, "unrelated": "historical", "0": "0",
    }
    for name, t in cases.items():
        arefused(app, "ic", ic_body(df, origin="historical", ext_signal_token=t), "ext_signal_token refused") if len(t) <= 2000 else None
    with pytest.raises(ApiError):
        app.extra_post["/api/alphaexp/ic"](ic_body(df, origin="historical", ext_signal_token="a" * 2001 + "." + sig))      # over the declared cap: a 400 from the field check


@pytest.mark.parametrize("field", ["ext_signal_ref", "ext_signal_text_tail", "kind_note"])
def test_a_valid_token_in_the_wrong_field_proves_nothing(app, field):
    px, df = panel(app, n=40, seed=22)
    text, tok = signed_panel(df)
    if field == "ext_signal_ref":
        body = ic_body(df, origin="historical", ext_signal_token="", ext_signal_ref=tok[:60])
        arefused(app, "ic", body, "needs ext_signal_token")
    elif field == "ext_signal_text_tail":
        body = ic_body(df, origin="historical", ext_signal_token="", ext_signal_text=text + ";" + tok)
        with pytest.raises(ApiError):
            app.extra_post["/api/alphaexp/ic"](body)
    else:
        with pytest.raises(ApiError):
            app.extra_post["/api/alphaexp/ic"]({**ic_body(df, origin="historical"), "token": tok})                  # an undeclared field name is refused


def test_a_token_for_another_panel_dates_or_book_is_refused_by_the_receiver(app):
    px, df = panel(app, n=40, seed=23)
    _, df2 = panel(app, n=40, seed=24)
    t1 = signed_panel(df)[1]
    for other in (df2, df.iloc[1:], df.iloc[:-1], df * 1.0000001):
        arefused(app, "ic", ic_body(other, origin="historical", ext_signal_token=t1), "issued for another panel")
    ok = apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=t1))
    assert ok["handoff"] is not None
    again = apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=t1))                              # replay on the SAME panel is a legitimate re-run, not a different claim
    assert again["handoff"]["z"] == ok["handoff"]["z"]


def test_a_declared_historical_origin_without_a_token_is_refused_whatever_else_is_sent(app):
    px, df = panel(app, n=40, seed=25)
    for tok in ("", "   ", None):
        for kind in ("cross_section", "time_series", "conditional", "decay", "turnover", "breakeven"):
            body = ic_body(df, origin="historical", ext_signal_token=tok)
            if tok is None:
                body.pop("ext_signal_token")
            body["kind"] = kind
            tab = "economics" if kind in ("turnover", "breakeven") else "ic"
            with pytest.raises(ApiError) as e:
                app.extra_post["/api/alphaexp/" + tab](body)
            assert "ext_signal_token" in str(e.value) or "needs" in str(e.value), (kind, str(e.value))


def test_typed_and_simulated_panels_are_labelled_not_verified_and_never_hand_on_for_every_scoring_kind(app):
    px, df = panel(app, n=90, seed=26, offset=5)
    for origin in ("typed", "simulated"):
        for kind, tab in (("cross_section", "ic"), ("time_series", "ic"), ("conditional", "ic"), ("decay", "ic"), ("turnover", "economics"), ("breakeven", "economics")):
            b = {**ic_body(df, origin=origin), "kind": kind}
            if kind in ("decay", "turnover", "breakeven"):
                b.pop("horizon")
            res = apost(app, tab, b)
            assert "NOT verified" in res["description"] and f"({origin}" in res["description"], (kind, origin)
            assert res.get("handoff") in (None, {}), (kind, origin)
    # a typed panel with a VALID typed-origin token is verified-as-typed and still not passed on
    _, ttok = signed_panel(df, source="user_file")
    res = apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=ttok))
    assert res["handoff"] is None and "VERIFIED" in res["description"] and "EXTERNAL SIGNAL (typed" in res["description"]


def test_no_path_lets_an_external_panel_reach_the_ledger_lifecycle_or_other_kinds(app):
    px, df = panel(app, n=40, seed=27)
    text, tok = signed_panel(df)
    cat = app.extra_get["/api/alphaexp/catalog"]({})
    with_ext = {k["id"] for tab in cat["tabs"].values() for k in tab if any(f["key"] == "ext_signal_token" for f in k["fields"])}
    assert with_ext == {"cross_section", "time_series", "conditional", "decay", "turnover", "breakeven"}
    for tab, kinds in cat["tabs"].items():
        for k in kinds:
            if k["id"] in with_ext:
                continue
            for extra in ({"signal": "external"}, {"ext_signal_token": tok}, {"ext_signal_text": text}, {"ext_signal_origin": "historical"}):
                with pytest.raises(ApiError):
                    app.extra_post["/api/alphaexp/" + tab]({"kind": k["id"], "source": "platform", **extra})
    # ledger-ish routes anywhere on the app that mention a signal: none accepts a panel or token
    routes = [r for r in app.extra_post if "ledger" in r or "prospective" in r or "lifecycle" in r]
    for r in routes:
        for extra in ({"ext_signal_text": text, "ext_signal_token": tok, "ext_signal_origin": "historical"},):
            try:
                out = app.extra_post[r](extra)
            except ApiError:
                continue
            except Exception as error:  # noqa: BLE001
                pytest.fail(f"{r}: {type(error).__name__}")
            else:
                assert "ext_signal" not in json.dumps(out, default=str), r


def test_the_portfolio_lab_takes_alpha_origin_as_a_label_and_the_docs_say_so(app):
    import pathlib
    doc = pathlib.Path("docs/portfolio_engine.md").read_text(encoding="utf-8")
    assert "`alpha_origin` field is still a label for numbers typed straight into it" in doc
    from src.webapp import handoff as hd
    assert "alpha_to_pfe" in {r["id"] for r in hd.RULES.values()} if hasattr(hd, "RULES") else True


def test_alpha_to_portfolio_handoff_requires_a_platform_sender_and_the_unverified_panel_gives_none(app):
    px, df = panel(app, n=40, seed=28)
    res = apost(app, "ic", ic_body(df, origin="typed"))
    assert res["handoff"] is None                                                                               # nothing to carry on to the Portfolio lab at all


def test_universe_mismatch_company_panel_is_refused_not_dropped(app):
    px, df = panel(app, n=40, seed=29)
    cols = list(df.columns)
    df2 = df.copy()
    df2.columns = [f"CO{i}" for i in range(len(cols))]
    text, tok = signed_panel(df2)
    arefused(app, "ic", {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "ext_signal_origin": "historical", "ext_signal_token": tok, "horizon": 1}, "names assets the platform book does not hold")


def test_narrowing_to_the_alpha_lab_tickers_gives_the_ic_i_recompute_independently(app):
    from scipy.stats import spearmanr

    from src.webapp.fundlab_api import FundLabApi
    px, df = panel(app, n=60, seed=30)
    mixed = df.copy()
    for c in ("ACME", "GLOBEX", "INITECH", "HOOLI"):
        mixed[c] = 3.0 + 0 * mixed.iloc[:, 0]
    mixed = mixed.sample(frac=1.0, axis=1, random_state=0)                                                      # column order must not matter
    sp = FundLabApi._signal_panel(mixed, "platform", "roe", {"violations": 0}, book=sealed_book("platform"), alpha_assets=list(px.columns))
    assert sp["scorable_in_alpha_lab"] is True
    parsed = ii.parse_signal_panel(sp["text"])
    assert set(parsed.columns) <= set(px.columns) and not {"ACME", "GLOBEX", "INITECH", "HOOLI"} & set(parsed.columns)
    assert len(parsed) == min(24, len(df))
    res = apost(app, "ic", {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": sp["text"], "ext_signal_origin": sp["origin"], "ext_signal_token": sp["token"], "horizon": 1})
    fwd = px.shift(-1) / px - 1.0
    ics = [spearmanr(parsed.loc[d].dropna().to_numpy(), fwd.loc[d, parsed.loc[d].dropna().index].to_numpy()).statistic for d in parsed.index if parsed.loc[d].notna().sum() >= 5]
    blk = next(b for b in res["blocks"] if b["type"] == "kv" and b["title"].startswith("Rank (Spearman)"))
    got = float({k: v for k, v in blk["items"]}["rank ic / mean"])
    assert got == pytest.approx(float(pd.Series(ics).mean()), abs=2e-6)


def test_exactly_four_shared_tickers_is_not_narrowed_and_five_is(app):
    from src.webapp.fundlab_api import FundLabApi
    px, df = panel(app, n=30, seed=31)
    base = {c: 1.0 + 0 * df.iloc[:, 0] for c in ("ACME", "GLOBEX", "INITECH", "HOOLI", "UMBRELLA")}
    for k in (4, 5):
        m = pd.concat([pd.DataFrame(base), df.iloc[:, :k]], axis=1)
        sp = FundLabApi._signal_panel(m, "platform", "roe", {"violations": 0}, book=sealed_book("platform"), alpha_assets=list(px.columns))
        assert sp["scorable_in_alpha_lab"] is (k >= 5), k


def test_a_simulated_book_panel_is_signed_simulated_and_a_typed_book_typed(app):
    from src.webapp.fundlab_api import FundLabApi
    px, df = panel(app, n=30, seed=32)
    for src, want in (("simulated", "simulated"), ("platform", "historical"), ("user_file", "typed")):
        sp = FundLabApi._signal_panel(df, src, "roe", {"violations": 0}, book=sealed_book(src), alpha_assets=list(px.columns))
        assert sp["origin"] == want and PS.verify_panel_token(sp["token"], sp["text"])["origin"] == want, src
    sp = FundLabApi._signal_panel(df, "platform", "roe", {"violations": 0}, book=None, alpha_assets=list(px.columns))
    assert sp["token"] == "" and sp["origin"] == "typed"                                                         # no book object, no seal, no token: typed


# ---------------------------------------------------------------------------------------------------------------------------------------- S10.0.18: model version of what ran
@pytest.mark.parametrize("scen", ["student_t_copula", "historical"])
@pytest.mark.parametrize("claimed", ["constant_normal", "vol_scaled_normal", "bayes_linear", "x", ""])
def test_s10018_model_version_claim_for_a_run_with_no_density_model_is_refused(app, scen, claimed):
    body = {**dist_body(), "scenarios": scen}
    h = handoff(model="constant_normal")
    h["expect"] = {**h["expect"], "model_version": claimed}
    if claimed == "":
        with pytest.raises(ApiError):
            app.extra_post["/api/pfengine/construct"]({**body, "handoff": h})
        return
    msg = refused(app, "construct", {**body, "handoff": h}, "no density model ran")
    assert "model_version" in msg


def test_s10018_density_run_compares_with_the_model_that_ran_and_reports_a_mismatch(app):
    ok, _ = post(app, "construct", {**dist_body("constant_normal"), "handoff": handoff("constant_normal")})
    assert "model_version equals the sender's" in ok["handoff_check"]["checks"]
    assert "constant_normal" in json.dumps(ok["details"]["scenarios"]["generator"] if "generator" in ok.get("details", {}).get("scenarios", {}) else ok)       # the model that ran
    assert ok["contracts"]["model_version"].startswith("constant_normal-")
    h = handoff("vol_scaled_normal")
    msg = refused(app, "construct", {**dist_body("constant_normal"), "handoff": h}, "mismatch")
    assert "'vol_scaled_normal'" in msg and "'constant_normal'" in msg
    other = refused(app, "construct", {**dist_body("vol_scaled_normal"), "handoff": handoff("constant_normal")}, "mismatch")
    assert "'constant_normal'" in other


def test_s10018_a_run_that_ran_density_x_cannot_claim_density_y_by_setting_scenarios_elsewhere(app):
    """The claim cannot be satisfied by a request that carries density_model=X but scenarios!=density_forecast (the setting is ignored by the engine, so it is no model that ran)."""
    body = {**dist_body("constant_normal"), "scenarios": "historical"}
    refused(app, "construct", {**body, "handoff": handoff("constant_normal")}, "no density model ran")


def test_s10018_pit_bit_identity_survives_the_fix(app, monkeypatch):
    """Own check: rewriting every return AFTER asof (different noise from the predecessor's) leaves contracts, weights and the hand-off record identical; a control without asof changes."""
    import numpy as np
    from src.webapp import portfolio_engine_common as pec
    from tests.test_verify_integration_dist_rates import window
    R, _ = window(app, dist_body("constant_normal"))
    asof = str(R.index[-70].date())
    body = {**dist_body("constant_normal"), "asof": asof, "handoff": handoff("constant_normal")}
    base, _ = post(app, "construct", dict(body))
    assert base["contracts"]["as_of"] == asof and base["contracts"]["dataset"]["observed_through"] == asof
    assert "model_version equals the sender's" in base["handoff_check"]["checks"]
    real = pec._load

    def rewritten(app_, p, min_assets=3):
        ctx = real(app_, p, min_assets)
        f = ctx.returns.copy()
        m = f.index > pd.Timestamp(asof)
        f.loc[m] = np.random.default_rng(99).standard_t(3, f.loc[m].shape) * 0.05
        ctx.returns = f
        return ctx

    monkeypatch.setattr(pec, "_load", rewritten)
    again, _ = post(app, "construct", dict(body))
    assert again["contracts"] == base["contracts"] and again["handoff_check"] == base["handoff_check"] and again["contracts"]["decision"]["weights"] == base["contracts"]["decision"]["weights"]
    nb = {k: v for k, v in body.items() if k not in ("asof", "handoff")}
    moved, _ = post(app, "construct", dict(nb))
    monkeypatch.setattr(pec, "_load", real)
    plain, _ = post(app, "construct", dict(nb))
    assert moved["contracts"]["decision"]["weights"] != plain["contracts"]["decision"]["weights"]


# ---------------------------------------------------------------------------------------------------------------------------------------- S22.0.05: content-hash marker and the legacy '#len:N'
def _enforce(marker, posted):
    from src.webapp import handoff as hd
    return hd.enforce({"id": "fund_to_alpha", "provenance": "platform", "sender_fingerprint": "", "fields": {"ext_signal_text": marker}, "label": "x", "expect": {}}, "alphaexp", "ic", "cross_section",
                      {"source": "platform"}, {"ext_signal_text": posted, "source": "platform"})


def test_sha256_marker_compares_content_and_character_count_and_is_case_and_length_strict():
    t = "x" * 300
    h = hashlib.sha256(t.encode()).hexdigest()
    assert _enforce(f"#sha256:{h}:300", t)["fields_modified_after_hand_off"] == []
    for marker, posted in ((f"#sha256:{h}:300", "x" * 299 + "y"), (f"#sha256:{h}:299", t), (f"#sha256:{h.upper()}:300", t), (f"#sha256:{h[:-1]}:300", t), (f"#sha256:{h}:300 ", t),
                           (f"#SHA256:{h}:300", t), (f"#sha256:{h}:300", t + " "), (f"#sha256:{h}:300", t.replace("x", "\u0445", 1))):                       # last: Cyrillic x lookalike
        rec = _enforce(marker, posted)
        assert rec["fields_modified_after_hand_off"] == ["ext_signal_text"], marker[-20:]
        assert rec["fields_unverifiable_length_only"] == []


def test_legacy_len_marker_is_listed_as_length_only_never_as_unmodified_and_a_different_length_is_modified():
    t = "x" * 300
    same_len_other = "y" * 300
    for posted in (t, same_len_other):
        rec = _enforce("#len:300", posted)
        assert rec["fields_unverifiable_length_only"] == ["ext_signal_text"] and rec["fields_modified_after_hand_off"] == []                  # honest: 'modified' is not claimed false, length is all that was checked
    rec = _enforce("#len:299", t)
    assert rec["fields_modified_after_hand_off"] == ["ext_signal_text"] and rec["fields_unverifiable_length_only"] == []


def test_a_short_value_is_compared_by_value_and_not_listed_as_length_only():
    rec = _enforce("abc", "abc")
    assert rec["fields_modified_after_hand_off"] == [] and rec["fields_unverifiable_length_only"] == []
    assert _enforce("abc", "abd")["fields_modified_after_hand_off"] == ["ext_signal_text"]
