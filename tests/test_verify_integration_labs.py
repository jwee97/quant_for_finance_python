"""Independent verification of the cross-lab integration, part 2: Fundamentals -> Alpha (S15.2.28), regime path -> portfolio and alpha (S09.0.17), systemic caps -> portfolio constraints (S12 -> S18), and the
backend enforcement of the hand-off table (S22.0.05, S21.0.15). Written by the verifier; a strict xfail pins a defect and is never weakened."""

from __future__ import annotations

import json
import pathlib
import tempfile

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.webapp import handoff as hd
from src.webapp import integration_inputs as ii
from src.webapp import portfolio_engine_common as pec
from src.webapp import workspaces_api as wa
from src.webapp.alpha_ml_common import platform_prices
from src.webapp.api import ApiError
from tests.fundlab_panel_util import signed_panel, sealed_book
from tests.test_pfe_api import app, kv, post, refused, table  # noqa: F401
from tests.test_webapp_assets_ml import wait

A = "/api/alphaexp/"
P = "/api/pfengine/"


def apost(app, tab, body):
    res = app.extra_post[A + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, 600.0)
        assert job["status"] == "done", job.get("error")
        return job["result"]
    return res


def arefused(app, tab, body, fragment=""):
    with pytest.raises(ApiError) as e:
        app.extra_post[A + tab](body)
    assert fragment in str(e.value), str(e.value)
    return str(e.value)


@pytest.fixture(scope="module")
def real():
    """The app on the repository's real bundled data (the default loader), the one the browser pages talk to."""
    from src.utils.config import load_config
    from src.webapp.api import App
    from tests.app_roots import isolated_root

    cfg = load_config()
    tmp = pathlib.Path(tempfile.mkdtemp())
    return App(cfg, root=isolated_root(tmp, cfg))


# ============================================================================================ (3) Fundamentals -> Alpha
def book_px(app):
    px, _ = platform_prices(app, 5, 300)
    return px


def panel(app, n=60, seed=0, offset=10):
    px = book_px(app)
    dates = list(px.index[-n - offset:-offset])
    rng = np.random.default_rng(seed)
    return px, pd.DataFrame(rng.normal(size=(len(dates), px.shape[1])), index=dates, columns=px.columns)


def ic_body(df, origin="historical", horizon=1, **kw):
    """A request for an external panel. An origin 'historical' is accompanied by a token the Fundamentals Lab would sign for exactly this text unless ``ext_signal_token`` is given (use "" for none)."""
    text = kw.get("ext_signal_text", ii.panel_to_text(df))
    if origin == "historical" and "ext_signal_token" not in kw:
        kw["ext_signal_token"] = signed_panel(df, text=text)[1]
    return {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": text, "ext_signal_origin": origin, "horizon": horizon, **kw}


def mean_rank_ic(res):
    blk = next(b for b in res["blocks"] if b["type"] == "kv" and b["title"].startswith("Rank (Spearman)"))
    return float({k: v for k, v in blk["items"]}["rank ic / mean"])


@pytest.mark.parametrize("h", [1, 5])
def test_independent_per_date_spearman_ic_of_an_external_panel(app, h):
    px, df = panel(app, n=70, seed=h)
    res = apost(app, "ic", ic_body(df, horizon=h))
    fwd = px.shift(-h) / px - 1.0                                                                       # the return from the signal date's close to h trading days later
    ics = []
    for d in df.index:
        f = fwd.loc[d]
        if f.notna().sum() >= 5:
            ics.append(spearmanr(df.loc[d].to_numpy(), f.to_numpy()).statistic)
    assert len(ics) >= 40
    assert mean_rank_ic(res) == pytest.approx(float(np.mean(ics)), abs=2e-6)


def test_a_signal_dated_on_a_weekend_is_scored_from_the_NEXT_trading_day_against_the_independent_ic(app):
    px = book_px(app)
    rng = np.random.default_rng(3)
    idx = px.index
    days = list(idx[-80:-12])
    rows, mapped = {}, {}
    skip = set()
    for i, d in enumerate(days):
        if d in skip:
            continue
        if d.dayofweek == 4 and i % 2 == 0 and i + 1 < len(days):
            skip.add(days[i + 1])                                                                           # the Monday is replaced by the Saturday row (both would land on Monday)                                                             # a Friday signal re-dated to the Saturday after: usable from the next Monday
            sat = d + pd.Timedelta(days=1)
            rows[sat] = rng.normal(size=px.shape[1])
            mapped[sat] = idx[idx.searchsorted(sat)]
        else:
            rows[d] = rng.normal(size=px.shape[1])
            mapped[d] = d
    df = pd.DataFrame(rows, index=px.columns).T.sort_index()
    assert any(k != v for k, v in mapped.items())
    res = apost(app, "ic", ic_body(df, horizon=1))
    fwd = px.shift(-1) / px - 1.0
    own = [spearmanr(df.loc[k].to_numpy(), fwd.loc[v].to_numpy()).statistic for k, v in mapped.items() if fwd.loc[v].notna().sum() >= 5]
    assert mean_rank_ic(res) == pytest.approx(float(np.mean(own)), abs=2e-6)
    wrong = [spearmanr(df.loc[k].to_numpy(), fwd.loc[idx[idx.searchsorted(k) - 1]].to_numpy()).statistic for k, v in mapped.items() if k != v]        # the EARLIER session would give another number
    assert wrong and "NEXT trading day" in res["description"]


def test_a_future_dated_panel_is_refused_even_by_one_day_and_via_weekend_mapping(app):
    px, df = panel(app, n=40)
    last = px.index[-1]
    for extra in (1, 2, 30, 4000):
        late = df.iloc[:6].copy()
        late.index = [last + pd.Timedelta(days=extra + i) for i in range(6)]
        arefused(app, "ic", ic_body(late), "future")
    on_last = panel(app, n=40, offset=1)[1]                                                                 # a panel whose last row is the day before the book's last day
    apost(app, "ic", ic_body(on_last))                                                                     # a panel through the day before the last is fine


def test_the_last_horizon_dates_are_not_scored_so_a_planted_look_ahead_gets_no_credit(app):
    """A signal equal to the FUTURE return of the last days must not appear to work through unscored tail dates: shifting the panel to end at the book's last day changes nothing but drops unscored dates."""
    px = book_px(app)
    h = 5
    fwd = px.shift(-h) / px - 1.0
    last_days = list(px.index[-30:])
    leak = fwd.loc[last_days].fillna(0.0)
    res = apost(app, "ic", ic_body(leak, horizon=h))
    scored = fwd.loc[last_days].notna().all(axis=1) | (fwd.loc[last_days].notna().sum(axis=1) >= 5)
    own = [spearmanr(leak.loc[d].to_numpy(), fwd.loc[d].to_numpy()).statistic for d in last_days if fwd.loc[d].notna().sum() >= 5]
    assert mean_rank_ic(res) == pytest.approx(float(np.mean(own)), abs=1e-6) and mean_rank_ic(res) > 0.9            # the planted signal IS the outcome on scored dates (positive control)
    assert int(scored.sum()) <= 30 - h + 1


def _tamper(token: str) -> str:
    body, sig = token.split(".")
    raw = bytes.fromhex(body).replace(b'"origin":"typed"', b'"origin":"historical"').replace(b'"origin":"simulated"', b'"origin":"historical"')
    return raw.hex() + "." + sig


def test_a_typed_panel_with_a_forged_origin_is_refused_and_never_passed_on_as_historical(app):
    """S15.2.28 fixed: 'historical' is no longer a label the sender writes. Without a valid Fundamentals Lab token it is refused; typed and simulated panels are scored, labelled and never handed on."""
    px, df = panel(app, n=40, seed=11)
    msg = arefused(app, "ic", ic_body(df, origin="historical", ext_signal_ref="TYPED BY HAND", ext_signal_token=""), "needs ext_signal_token")
    assert "label the sender writes" in msg
    for origin in ("typed", "simulated"):
        res = apost(app, "ic", ic_body(df, origin=origin))
        assert res["handoff"] is None and "NOT verified" in res["description"] and f"EXTERNAL SIGNAL ({origin}" in res["description"]


def test_panel_token_forged_edited_missing_other_key_expired_or_replayed_on_another_panel_is_refused(app):
    import datetime as dt

    from src.fundamentals.lab import panelseal as PS
    px, df = panel(app, n=40, seed=12)
    text, token = signed_panel(df)
    ok = apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=token))
    assert "origin VERIFIED" in ok["description"] and ok["handoff"] is not None and ok["handoff"]["source"] == "platform"
    _, other_df = panel(app, n=40, seed=13)
    other_text = ii.panel_to_text(other_df)
    _, typed_token = signed_panel(df, source="user_file")                                                 # a validly signed TYPED panel, relabelled by the sender as historical
    body, sig = token.split(".")
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=30))
    _, stale = signed_panel(df, now=old)
    future = signed_panel(df, now=dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=2))[1]
    cases = {
        "replayed on another panel": (ic_body(other_df, origin="historical", ext_signal_token=token), "issued for another panel"),
        "one character edited in the panel": (ic_body(df, origin="historical", ext_signal_token=token, ext_signal_text=text[:-1] + ("1" if text[-1] != "1" else "2")), "issued for another panel"),
        "payload edited, signature kept": (ic_body(df, origin="historical", ext_signal_token=_tamper(typed_token)), "signature is not valid"),
        "signature zeroed": (ic_body(df, origin="historical", ext_signal_token=body + "." + "0" * 64), "signature is not valid"),
        "signature of another key": (ic_body(df, origin="historical", ext_signal_token=body + "." + PS.hmac.new(b"another key", b"panel-seal-v1|" + bytes.fromhex(body), "sha256").hexdigest()), "signature is not valid"),
        "malformed": (ic_body(df, origin="historical", ext_signal_token="zz.zz"), "malformed"),
        "no dot": (ic_body(df, origin="historical", ext_signal_token=body), "malformed"),
        "expired": (ic_body(df, origin="historical", ext_signal_token=stale), "expired"),
        "dated in the future": (ic_body(df, origin="historical", ext_signal_token=future), "future"),
        "a token with origin typed is not accepted as typed either when edited": (ic_body(df, origin="typed", ext_signal_token=token[:-1] + ("0" if token[-1] != "0" else "1")), "signature is not valid"),
    }
    for name, (body_, frag) in cases.items():
        msg = arefused(app, "ic", body_, "ext_signal_token refused")
        assert frag in msg, (name, msg)
    # a missing token is the same as no proof: refused for 'historical', scored-and-labelled otherwise
    arefused(app, "ic", ic_body(df, origin="historical", ext_signal_token=""), "needs ext_signal_token")


def test_a_declared_origin_never_overrides_the_signed_one(app):
    px, df = panel(app, n=40, seed=14)
    text, sim_token = signed_panel(df, source="simulated")                                                 # signed as SIMULATED by its book
    res = apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=sim_token))
    assert res["handoff"] is None and "EXTERNAL SIGNAL (simulated" in res["description"] and "declared origin 'historical' was ignored" in res["description"]
    _, hist_token = signed_panel(df, source="platform")
    res = apost(app, "ic", ic_body(df, origin="typed", ext_signal_token=hist_token))                       # a historical token with a lower declared label is the signed origin
    assert res["handoff"] is not None and "EXTERNAL SIGNAL (historical" in res["description"]
    _, typed_token = signed_panel(df, source="user_file")
    assert apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=typed_token))["handoff"] is None


def test_the_fundamentals_lab_signs_its_panel_and_the_alpha_lab_verifies_it_end_to_end(app, real):
    """The sender side: the token in the Fundamentals Lab's signal_panel verifies for exactly its text and carries the book's provenance, not a label."""
    from src.fundamentals.lab import panelseal as PS
    r = real.extra_post["/api/fundlab/factors"]({"kind": "handoff", "source": "simulated"})
    sp = r["signal_panel"] if "signal_panel" in r else r["data"]["signal_panel"]
    payload = PS.verify_panel_token(sp["token"], sp["text"])
    assert payload["origin"] == "simulated" == sp["origin"] and payload["factor"] == sp["factor"] and payload["first"] == sp["first"] and payload["last"] == sp["last"]
    with pytest.raises(PS.PanelTokenError):
        PS.verify_panel_token(sp["token"], sp["text"] + ";")
    assert sp["scorable_in_alpha_lab"] is False and "ETFs" in sp["universe_reason"] and "cannot be scored on ETF returns" in sp["universe_reason"]
    # the Alpha Lab refuses it for the universe, never silently dropping the company tickers (the token is valid: the refusal is about assets, not provenance)
    arefused(app, "ic", {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": sp["text"], "ext_signal_origin": "simulated", "ext_signal_token": sp["token"], "horizon": 1},
             "names assets the platform book does not hold")


def test_a_panel_over_tickers_the_alpha_lab_holds_is_narrowed_signed_and_scorable(app):
    """The compatible-ticker route: where the Fundamentals Lab's panel shares at least five tickers with the Alpha Lab's sealed book, it is restricted to them, flagged scorable, signed and scored."""
    from src.webapp.fundlab_api import FundLabApi
    px, df = panel(app, n=30, seed=15)
    mixed = df.copy()
    for c in ("ACME", "GLOBEX", "INITECH"):
        mixed[c] = 1.0
    sp = FundLabApi._signal_panel(mixed, "platform", "roe", {"violations": 0}, book=sealed_book("platform"), alpha_assets=list(px.columns))
    assert sp["scorable_in_alpha_lab"] is True and sp["universe_reason"] == "" and sp["assets"] == px.shape[1]
    assert "ACME" not in sp["text"] and sp["origin"] == "historical"
    res = apost(app, "ic", {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": sp["text"], "ext_signal_origin": sp["origin"], "ext_signal_token": sp["token"], "horizon": 1})
    assert "origin VERIFIED" in res["description"] and res["handoff"] is not None
    few = FundLabApi._signal_panel(mixed[["ACME", "GLOBEX", "INITECH", px.columns[0], px.columns[1], px.columns[2]]], "platform", "roe", {"violations": 0}, book=sealed_book("platform"), alpha_assets=list(px.columns))
    assert few["scorable_in_alpha_lab"] is False and "ACME" in few["text"]                                  # 3 shared tickers: not narrowed, offered for inspection with the reason


def test_the_forged_label_no_longer_reaches_the_portfolio_lab_from_the_alpha_lab(app):
    """The old laundering path (typed panel + origin 'historical' -> res['handoff'] -> Portfolio lab) is closed at its first link; a verified token still opens it end to end."""
    px, df = panel(app, n=40, seed=12)
    arefused(app, "ic", ic_body(df, origin="historical", ext_signal_token=""), "needs ext_signal_token")
    text, token = signed_panel(df)
    res = apost(app, "ic", ic_body(df, origin="historical", ext_signal_token=token))
    z = res["handoff"]["z"]
    names = sorted(z)[:4]
    body = {"kind": "mean_variance", "source": "platform", "tickers": ", ".join(names), "n_obs": 400, "mu_method": "external", "alpha_text": ", ".join(f"{k}:{z[k]:.4f}" for k in names), "alpha_asof": res["handoff"]["as_of"],
            "alpha_ic": 0.03, "alpha_origin": "historical", "alpha_ref": "verified token"}
    out, _ = post(app, "construct", {**body, "handoff": {"id": "alpha_to_pfe", "provenance": "platform", "fields": ["source", "tickers", "mu_method", "alpha_text", "alpha_asof", "alpha_ic", "alpha_origin", "alpha_ref"], "expect": {}}})
    assert out["handoff_check"]["accepted"] and any("EXTERNAL ALPHA (historical" in n for n in out["notes"])


def test_the_ledger_and_every_non_ic_analysis_refuse_the_external_signal_and_its_panel(app):
    text = ii.panel_to_text(panel(app, n=30)[1])
    cat = app.extra_get[A + "catalog"]({})
    allowed = {"cross_section", "time_series", "conditional", "decay", "turnover", "breakeven"}
    for tab, kinds in cat["tabs"].items():
        for k in kinds:
            base = {"kind": k["id"], "source": "platform"}
            if k["id"] in allowed:
                continue
            with pytest.raises(ApiError):
                app.extra_post[A + tab]({**base, "ext_signal_text": text})
            with pytest.raises(ApiError):
                app.extra_post[A + tab]({**base, "signal": "external"})
    # the prospective ledger / lifecycle: nothing can be committed with a panel, a name, an origin or a handoff naming the fundamentals rule
    for body in ({"kind": "prospective", "source": "platform", "action": "commit", "name": "fund_x", "ext_signal_text": text, "ext_signal_origin": "historical"},
                 {"kind": "lifecycle", "source": "platform", "signal": "external", "action": "commit"},
                 {"kind": "prospective", "source": "platform", "action": "commit", "name": "fund_x", "handoff": {"id": "fund_to_alpha", "provenance": "platform", "fields": [], "expect": {}}}):
        with pytest.raises(ApiError):
            app.extra_post[A + "evidence"](body)
    # the portfolio's alpha-combination tab has no panel input either
    with pytest.raises(ApiError):
        app.extra_post[P + "alpha"]({"kind": "combine", "ext_signal_text": text})


def test_no_panel_the_fundamentals_lab_can_build_is_scorable_by_the_alpha_lab_today(app, real):
    """Honest end-to-end state: the Fundamentals Lab's panels are over company tickers (or S000..), the Alpha Lab's sealed book is 15 ETFs; the real SEC fixtures give no 5-asset panel at all."""
    r = real.extra_post["/api/fundlab/factors"]({"kind": "handoff", "source": "simulated"})
    sp = r["signal_panel"] if "signal_panel" in r else r["data"]["signal_panel"]
    assert sp["available"] and sp["origin"] == "simulated"
    arefused(app, "ic", {"kind": "cross_section", "source": "platform", "signal": "external", "ext_signal_text": sp["text"], "ext_signal_origin": "simulated", "horizon": 1}, "names assets the platform book does not hold")
    r2 = real.extra_post["/api/fundlab/factors"]({"kind": "handoff", "source": "sec_fixtures"})
    sp2 = r2["signal_panel"] if "signal_panel" in r2 else r2["data"]["signal_panel"]
    assert sp2["available"] is False                                                                      # 5 or more companies are needed on a date; the bundled fixtures have fewer


def test_same_process_seal_abuse_is_a_documented_limit_of_the_token_not_a_boundary():
    """Library level: a simulated book sealed as 'platform' in-process yields a token the ledger commit function accepts. Recorded as the stated limit (integrity label, not security)."""
    from src.fundamentals.lab import factorlab as FL
    from src.fundamentals.lab.book import sign_provenance, verify_provenance
    from src.fundamentals.lab.book import simulate_world

    book = simulate_world(12, 6, 1, 0, 4, 0.12, lag_jitter=0)
    assert book.source != "platform"
    book.seal("platform")
    assert book.source == "platform"
    forged = {"source": "platform", "digest": "x" * 64, "signature": sign_provenance("platform", "x" * 64)}
    assert verify_provenance(forged) == "platform"                                                         # a token for ANY digest can be minted by in-process code
    assert verify_provenance({"source": "platform", "digest": "x" * 64, "signature": "0" * 64}) is None   # but a guessed signature is refused
    assert verify_provenance({**forged, "source": "simulated"}) is None and verify_provenance(None) is None and FL.COMMITTABLE_SOURCES == ("platform", "platform_historical")


# ============================================================================================ (4) regime path -> portfolio / alpha
def hmm_path(real, end="2020-11-12", frac=0.6, start="2018-01-01", **kw):
    r = real.extra_post["/api/regimes/bayes/hmm"]({"ticker": "SPY", "model": "hmm", "n_states": 2, "fit_fraction": frac, "start": start, "end": end, **kw})
    return r


def test_the_hand_off_path_is_the_real_time_filter_not_the_smoother(real):
    r = hmm_path(real)
    hp = r["handoff_path"]
    k = r["fit_window"]["out_of_sample_from"]
    assert hp["available"] and hp["kind"] == "filtered_realtime" and hp["first"] == r["dates"][k] and hp["last"] == r["dates"][-1] and r["stride"] == 1
    path = ii.parse_regime_path(hp["text"], "filtered_realtime", 2)
    x = np.array(r["series"])
    A_ = np.array(r["parameters_fitted"]["transition"])
    mu, sd = np.array(r["parameters_fitted"]["means"]), np.array(r["parameters_fitted"]["sigma"])
    pi = np.array(r["parameters_fitted"]["stationary"])
    prev, own = pi, []
    for t in range(len(x)):                                                                               # the verifier's own causal forward filter with the reported parameters
        pred = prev if t == 0 else prev @ A_
        lik = np.exp(-0.5 * ((x[t] - mu) / sd) ** 2) / sd
        post_ = pred * lik
        prev = post_ / post_.sum()
        own.append(prev)
    own = np.array(own)
    got = path.to_numpy()
    assert len(got) == len(x) - k and np.abs(got - own[k:]).max() < 5e-3, np.abs(got - own[k:]).max()
    sm = np.array(r["smoothed"]["probabilities"])
    assert np.abs(got - sm[k:]).max() > 0.05                                                              # the smoother disagrees visibly: the handed-over rows are not it
    assert abs(got.sum(axis=1) - 1).max() < 1e-5


def test_the_hand_off_path_uses_only_the_data_up_to_each_date(real):
    full = hmm_path(real)["handoff_path"]
    cut = hmm_path(real, end="2020-06-30")["handoff_path"]
    # parameters are fitted on the first 60% of each series, which differ in length, so the numbers differ; what must hold is that the shorter run ends where it was cut and starts after its own window
    assert cut["last"] <= "2020-06-30" and cut["first"] > "2018-01-01" and full["last"] == "2020-11-12"
    assert not hmm_path(real, frac=1.0)["handoff_path"]["available"] and "parameters" in hmm_path(real, frac=1.0)["handoff_path"]["reason"]


def test_the_default_regime_study_path_cannot_reach_the_portfolio_on_the_bundled_data_without_an_end_date(real):
    """The regime lab reads the offline series to 2026-09-21; the allocation books end 2020-11-12 (train+validation only). The receiver refuses the default path, which is the right behaviour; it is recorded here."""
    hp = real.extra_post["/api/regimes/bayes/hmm"]({"ticker": "SPY", "model": "hmm", "n_states": 2, "fit_fraction": 0.6, "start": "2015-01-01"})["handoff_path"]
    assert hp["available"] and hp["last"] > "2021"
    body = {"kind": "regime", "source": "platform", "tickers": "SPY, TLT, GLD, EEM", "n_obs": 1500, "regime_path_text": hp["text"], "regime_path_kind": "filtered_realtime", "n_states": 2}
    msg = ""
    with pytest.raises(ApiError) as e:
        real.extra_post[P + "construct"](body)
    msg = str(e.value)
    assert "after the last day of the data window" in msg


def _pfe_regime(real, text, **kw):
    body = {"kind": "regime", "source": "platform", "tickers": "SPY, TLT, GLD, EEM", "n_obs": 1500, "regime_path_text": text, "regime_path_kind": "filtered_realtime", "n_states": 2, "regime_path_ref": "verifier", **kw}
    r = real.extra_post[P + "construct"](body)
    if "job" in r and "blocks" not in r:
        j = wait(real, r, 900.0)
        assert j["status"] == "done", j.get("error")
        r = j["result"]
    return r


def test_regime_path_to_portfolio_end_to_end_with_a_dated_study_and_rewriting_the_future_changes_nothing(real, monkeypatch):
    hp = hmm_path(real)["handoff_path"]
    h = {"id": "regime_to_pfe", "provenance": "platform", "fields": ["regime_path_text", "regime_path_kind", "regime_path_ref", "n_states", "source"], "expect": {"assets": ["SPY", "TLT", "GLD", "EEM"], "currency": "USD"}}
    res = _pfe_regime(real, hp["text"], handoff=h)
    assert res["handoff_check"]["accepted"] and any("EXTERNAL REGIME PATH" in n for n in res["notes"])
    w_ext = {r[0]: r[1] for r in table(res, "Weights: detail")["rows"]}
    own = _pfe_regime(real, "", regime_path_ref="")
    w_own = {r[0]: r[1] for r in table(own, "Weights: detail")["rows"]}
    assert abs(sum(w_ext.values()) - 1) < 1e-6 and w_ext != w_own
    # decision date inside the path: the receiver cuts its window there; the path rows after it are refused (they would be the future), the path cut at the same date is accepted
    asof = "2020-06-30"
    with pytest.raises(ApiError) as e:
        _pfe_regime(real, hp["text"], asof=asof)
    assert "after the last day of the data window" in str(e.value)
    cutp = hmm_path(real, end=asof)["handoff_path"]
    base = _pfe_regime(real, cutp["text"], asof=asof)
    realload = pec._load

    def rewritten(app_, p, min_assets=3):
        ctx = realload(app_, p, min_assets)
        f = ctx.returns.copy()
        m = f.index > pd.Timestamp(asof)
        f.loc[m] = np.random.default_rng(5).normal(0.02, 0.1, f.loc[m].shape)
        ctx.returns = f
        return ctx

    monkeypatch.setattr(pec, "_load", rewritten)
    again = _pfe_regime(real, cutp["text"], asof=asof)
    monkeypatch.setattr(pec, "_load", realload)
    w_base, w_again = {r[0]: r[1] for r in table(base, "Weights: detail")["rows"]}, {r[0]: r[1] for r in table(again, "Weights: detail")["rows"]}
    # NOT bit equality. The two runs compute the same numbers through BLAS, and OpenBLAS's result depends on the number of threads in use at that moment (measured on this machine: the same 500x500 product sums to
    # -15644.769275460108, ...105 and ...107 with 1, 2 and 4 threads) while ``blas_serial`` changes the process-wide count whenever any thread of the app is inside a small-system solver. One failure of the exact
    # comparison was seen in 37 repeated runs of this test (its message was not captured; the thread-count dependence is the demonstrated mechanism, not a proven cause of that run). Bound used instead: the
    # covariance of 1 500 daily rows carries a relative rounding error of at most n * eps = 1500 * 2.2e-16 = 3.3e-13; 1e-9 leaves three orders of magnitude for the QP's conditioning, and is still far below any
    # weight change a leaked future could cause (the rewritten rows have mean 0.02 and sd 0.1: ten times the daily sd of the data).
    assert set(w_base) == set(w_again) and max(abs(w_base[k] - w_again[k]) for k in w_base) < 1e-9, (w_base, w_again)
    assert max(abs(w_ext[k] - w_own[k]) for k in w_ext) > 1e-6                                              # control: the weights do respond to the regime input at this resolution


@pytest.mark.parametrize("kind, fragment", [("smoothed", "smoothed probabilities use the whole sample"), ("filtered_insample", "parameter look-ahead"), ("nonsense", "kind must be one of"), ("", "kind must be one of")])
def test_regime_path_kind_refusals(real, kind, fragment):
    hp = hmm_path(real)["handoff_path"]
    with pytest.raises(ApiError) as e:
        _pfe_regime(real, hp["text"], regime_path_kind=kind)
    assert fragment in str(e.value)


def test_regime_path_structural_refusals(real):
    hp = hmm_path(real)["handoff_path"]
    rows = hp["text"].split(";")
    bad = {
        "stale (ends 40 days early)": ";".join(rows[:-40]),
        "reversed": ";".join(reversed(rows)),
        "duplicate date": ";".join(rows[:80] + [rows[79]] + rows[80:]),
        "off calendar (Saturday)": ";".join([f"2019-03-02:{rows[0].split(':')[1]}"] + rows[1:]),
        "not a probability vector": ";".join([rows[0].split(":")[0] + ":0.7|0.7"] + rows[1:]),
        "negative probability": ";".join([rows[0].split(":")[0] + ":-0.2|1.2"] + rows[1:]),
        "three states in a two-state request": ";".join(r.split(":")[0] + ":0.2|0.3|0.5" for r in rows),
        "too short": ";".join(rows[-30:]),
        "nan": ";".join([rows[0].split(":")[0] + ":nan|nan"] + rows[1:]),
        "inf": ";".join([rows[0].split(":")[0] + ":inf|0"] + rows[1:]),
        "garbage": "hello",
    }
    for why, text in bad.items():
        with pytest.raises(ApiError):
            _pfe_regime(real, text)
    with pytest.raises(ApiError):
        _pfe_regime(real, hp["text"], source="simulated")                                                  # simulated returns have no such calendar


def test_regime_path_to_the_alpha_lab_is_filtered_realtime_only_and_labelled(real):
    hp = hmm_path(real)["handoff_path"]
    body = {"kind": "regime", "source": "platform", "horizon": 5, "regime_path_text": hp["text"], "regime_path_kind": "filtered_realtime"}
    r = real.extra_post[A + "combine"](body)
    if "job" in r and "blocks" not in r:
        r = wait(real, r, 900.0)["result"]
    assert "EXTERNAL filtered path" in r["description"]
    for kind in ("smoothed", "filtered_insample"):
        with pytest.raises(ApiError):
            real.extra_post[A + "combine"]({**body, "regime_path_kind": kind})


def test_soft_count_transition_matrix_overstates_switching_across_seeds_and_more_so_when_states_are_poorly_separated():
    from src.portfolio.engine import regime as rg

    def world(T, seed, sd):
        rng = np.random.default_rng(seed)
        A_ = np.array([[0.98, 0.02], [0.04, 0.96]])
        s = np.zeros(T, dtype=int)
        for t in range(1, T):
            s[t] = int(rng.random() < A_[s[t - 1], 1])
        sds = np.array(sd)
        r = rng.normal(size=T) * sds[s]
        prev, p = np.array([0.6, 0.4]), []
        for t in range(T):
            pred = prev @ A_
            lik = np.exp(-0.5 * (r[t] / sds) ** 2) / sds
            post_ = pred * lik
            prev = post_ / post_.sum()
            p.append(prev)
        return r, np.array(p), s, A_

    gaps = {}
    for label, sd in (("well separated", (0.004, 0.03)), ("poorly separated", (0.01, 0.014))):
        diffs = []
        for seed in range(6):
            r, p, s, A_ = world(3000, seed, sd)
            idx = pd.bdate_range("2010-01-01", periods=len(r))
            R = pd.DataFrame({"a": r, "b": 0.5 * r + np.random.default_rng(seed + 50).normal(0, 0.002, len(r)), "c": np.random.default_rng(seed + 80).normal(0, 0.01, len(r))}, index=idx)
            T_ = rg.path_regimes(R, pd.DataFrame(p, index=idx), horizon=1)["transition"]
            sw_est = (T_[0, 1] + T_[1, 0]) / 2
            sw_true = float(np.mean(s[1:] != s[:-1]))                                                        # realised switching frequency of the TRUE state path
            diffs.append(sw_est - sw_true)
        gaps[label] = float(np.mean(diffs))
        assert gaps[label] > 0, (label, diffs)
    assert gaps["poorly separated"] > gaps["well separated"]


# ============================================================================================ (5) systemic caps
SIM = {"source": "simulated", "n_assets": 6, "n_obs": 800, "seed": 4}
CAPS = "/api/integration/systemic_caps"


def own_caps(R, q, base, strength, floor):
    mkt = R.mean(axis=1).to_numpy()
    out = {}
    for a in R.columns:
        f = R[a].to_numpy()
        thr = np.quantile(mkt, q)
        out[a] = max(0.0, float(-f[mkt <= thr].mean()))
    top = max(out.values())
    s = {a: v / top if top > 0 else 0.0 for a, v in out.items()}
    return out, {a: max(floor, base * (1 - strength * s[a])) for a in R.columns}


def test_mes_and_cap_rule_recomputed_independently_on_simulated_and_platform_books(app):
    for body in (SIM, {"source": "platform", "tickers": "A00, A01, A02, A03, A04", "n_obs": 500}):
        r = app.extra_post[CAPS]({**body, "measure": "mes", "q": 0.1, "base_cap": 0.4, "strength": 0.8, "floor_cap": 0.05})
        ctx = pec.load(app, {**{"horizon": 21, "n_factors": 3, "tails": "gaussian", "mean_daily": 0.0003, "mean_dispersion": 0.0003, "tickers": "", "returns_text": "", "columns_text": "", "asof": ""}, **body})
        mes, caps = own_caps(ctx.returns, 0.1, 0.4, 0.8, 0.05)
        for a in ctx.returns.columns:
            assert r["measure"][a] == pytest.approx(-ctx.returns[a][ctx.returns.mean(axis=1) <= np.quantile(ctx.returns.mean(axis=1), 0.1)].mean(), rel=1e-12)
            assert r["caps"][a] == pytest.approx(caps[a], abs=1e-12)
        assert r["caps_text"].count(":") == len(caps)


def test_systemic_caps_are_point_in_time_the_future_of_the_decision_date_is_never_read(app, monkeypatch):
    px = book_px(app)
    asof = str(px.index[-60].date())
    body = {"source": "platform", "tickers": "A00, A01, A02, A03, A04", "n_obs": 500, "asof": asof, "measure": "mes"}
    base = app.extra_post[CAPS](dict(body))
    real_load = pec._load

    def rewritten(app_, p, min_assets=3):
        ctx = real_load(app_, p, min_assets)
        f = ctx.returns.copy()
        m = f.index > pd.Timestamp(asof)
        f.loc[m] = np.random.default_rng(2).normal(-0.03, 0.2, f.loc[m].shape)
        ctx.returns = f
        return ctx

    monkeypatch.setattr(pec, "_load", rewritten)
    again = app.extra_post[CAPS](dict(body))
    assert again["caps"] == base["caps"] and again["measure"] == base["measure"] and base["decision_date"] == asof
    with pytest.raises(ApiError):
        app.extra_post[CAPS]({**body, "asof": "2999-01-01"})


def _w(res):
    return {r[0]: r[1] for r in table(res, "Weights: detail")["rows"]}


def test_hard_bounds_hold_for_longs_and_shorts_and_the_binding_table_is_exactly_the_binding_set(app):
    base = {"kind": "constrained", **SIM, "max_weight": 0.8, "min_weight": -0.5, "net_mode": "free", "gross_max": 2.0, "mu_method": "sample", "risk_aversion": 0.2, "mean_daily": 0.0, "mean_dispersion": 0.002}
    free, _ = post(app, "constraints", base)
    caps = {"S1": 0.05, "S2": 0.10, "S3": 0.15, "S4": 0.3}
    txt = ", ".join(f"{a}:{c}" for a, c in caps.items())
    res, _ = post(app, "constraints", {**base, "use_systemic": True, "systemic_caps_text": txt, "systemic_origin": "typed"})
    w = _w(res)
    wf = _w(free)
    for a, c in caps.items():
        assert abs(w[a]) <= c + 1e-6, (a, w[a], c)
    assert any(abs(wf[a]) > caps[a] + 1e-6 for a in caps)                                                   # the caps bit: the free book breached at least one
    assert any(w[a] < -1e-6 for a in w) or any(wf[a] < -1e-6 for a in wf)                                    # shorts are in play in this setting
    assert all(-0.5 - 1e-6 <= v <= 0.8 + 1e-6 for v in w.values())                                          # the general limits still hold for unnamed assets
    tab = table(res, "Systemic exposure caps")["rows"]
    for a, cap, general, applied, wt, status in tab:
        assert applied == pytest.approx(min(0.8, caps[a])) and wt == pytest.approx(w[a], abs=1e-9)
        assert (status == "binding") == (abs(abs(w[a]) - applied) < 1e-6)
    assert {r[0] for r in tab} == set(caps)
    # a cap above the general maximum can not loosen it; a cap of zero pins the asset at zero
    res2, _ = post(app, "constraints", {**base, "max_weight": 0.2, "use_systemic": True, "systemic_caps_text": "S1:1.0, S2:0.0", "systemic_origin": "typed"})
    w2 = _w(res2)
    assert max(w2.values()) <= 0.2 + 1e-6 and abs(w2["S2"]) <= 1e-7


def test_infeasible_caps_are_diagnosed_not_answered_with_a_book(app):
    base = {"kind": "constrained", **SIM, "use_systemic": True, "systemic_origin": "typed"}
    res, _ = post(app, "constraints", {**base, "systemic_caps_text": ", ".join(f"S{i}:0.1" for i in range(1, 7))})                        # six names capped at 10%: a fully invested long-only book is impossible
    txt = " ".join(b.get("text", "") for b in res["blocks"] if b["type"] == "text")
    assert "No book" in txt and "infeasible" in txt.lower()
    assert not any(b["type"] == "table" and "Weights" in b["title"] for b in res["blocks"])


def test_the_systemic_caps_fields_exist_only_on_the_constrained_analysis_and_typed_origin_is_a_label(app):
    for kind in ("mean_variance", "min_variance", "distributional"):
        with pytest.raises(ApiError):
            app.extra_post[P + "construct"]({"kind": kind, "use_systemic": True, "systemic_caps_text": "S1:0.1"})
    typed = {"kind": "constrained", **SIM, "use_systemic": True, "systemic_caps_text": "S1:0.1, S2:0.1", "systemic_origin": "mes", "systemic_ref": "forged"}
    res, _ = post(app, "constraints", typed)
    assert any("SYSTEMIC CAPS (mes, forged)" in n for n in res["notes"])                                      # recorded limit: the origin is the sender's label, not verified by the receiver


# ============================================================================================ (6) the hand-off table, enforced by the backend
RECEIVERS = {"pfengine": P, "alphaexp": A}


def _targets(app):
    out = []
    for lab, prefix in RECEIVERS.items():
        cat = app.extra_get[prefix + "catalog"]({})
        for tab, kinds in cat["tabs"].items():
            for k in kinds:
                out.append((lab, prefix, tab, k["id"]))
    return out


def test_every_illegal_sender_receiver_pair_is_refused_by_the_backend(app):
    """Every hand-off id posted to every analysis of both receivers that is NOT its (receiver, tab, kind): refused with a reason, never computed."""
    legal = {}
    for r in wa.HANDOFFS:
        t = r.get("target") or {}
        legal[r["id"]] = (("pfengine" if r["to"] == "Portfolio Construction Lab" else "alphaexp" if r["to"] == "Alpha Lab" else None), t.get("tab"), t.get("kind"))
    targets = _targets(app)
    assert len(targets) > 50
    checked = 0
    for r in wa.HANDOFFS:
        for lab, prefix, tab, kid in targets:
            lab_ok, tab_ok, kind_ok = legal[r["id"]]
            if lab_ok == lab and (tab_ok is None or tab_ok == tab) and (kind_ok is None or kind_ok == kid):
                continue                                                                                       # a legal target
            h = {"id": r["id"], "provenance": "simulated", "fields": [], "expect": {}, "label": "illegal pair"}
            with pytest.raises(ApiError) as e:
                app.extra_post[prefix + tab]({"kind": kid, "handoff": h})
            msg = str(e.value)
            assert any(f in msg for f in ("addressed to", "targets", "has no setting", "not a receiver", "must be", "needs", "refuse", "too", "at least", "exceeds")), (r["id"], lab, tab, kid, msg)
            checked += 1
    assert checked > 400


def test_provenance_matrix_each_rule_refuses_what_its_row_says_it_refuses(app):
    """The sender's declared provenance must equal the request's actual source, and the rule's accepts/refuses must hold, on the legal target of each pfengine/alphaexp rule."""
    px = book_px(app)
    simple = {"cov_to_pfe": ("construct", "mean_variance", {"cov_method": "sample"}), "regime_to_pfe": ("construct", "regime", {"mode": "mixture"}), "regime_to_alpha_adaptive": ("combine", "combination", {})}
    for rid, (tab, kind, extra) in simple.items():
        rule = next(x for x in wa.HANDOFFS if x["id"] == rid)
        prefix = A if rule["to"] == "Alpha Lab" else P
        for src, prov in (("simulated", "simulated"), ("platform", "platform"), ("simulated", "platform"), ("platform", "simulated"), ("simulated", "mixed"), ("simulated", "user_file")):
            body = {"kind": kind, "source": src, **({"n_assets": 4, "n_obs": 300} if src == "simulated" and prefix == P else {}), **({"tickers": "A00, A01, A02", "n_obs": 400} if src == "platform" and prefix == P else {}), **extra}
            h = {"id": rid, "provenance": prov, "fields": ["source"], "expect": {}, "label": ""}
            ok_expected = prov == src and prov in rule["accepts"] and prov not in rule["refuses"]
            try:
                out = app.extra_post[prefix + tab](dict(body, handoff=h))
                if "job" in out and "blocks" not in out:
                    out = wait(app, out, 600.0)["result"]
                assert ok_expected, (rid, src, prov, "was ACCEPTED")
                assert out["handoff_check"]["provenance"] == src
            except ApiError as e:
                assert not ok_expected or "has no setting" in str(e), (rid, src, prov, str(e))


def test_tampered_fingerprints_and_changed_carried_values(app):
    body = {"kind": "regime", "source": "simulated", "n_assets": 4, "n_obs": 400, "mode": "mixture", "n_states": 2}
    h = {"id": "regime_to_pfe", "provenance": "simulated", "fields": {"mode": "mixture", "n_states": 3, "source": "simulated"}, "sender_fingerprint": "deadbeefdeadbeef", "expect": {}}
    res, _ = post(app, "construct", {**body, "handoff": h})
    rec = res["handoff_check"]
    assert rec["sender_fingerprint"] == "deadbeefdeadbeef" and rec["fields_modified_after_hand_off"] == ["n_states"]                    # a changed carried value is listed
    assert rec["request_fingerprint"] == hd.request_fingerprint(body) and rec["request_fingerprint"] != rec["sender_fingerprint"]
    for fp in ("zz", "DEADBEEF", "dead beef", "g" * 16, "a" * 65, 12345, True, [], {}):
        with pytest.raises(ApiError):
            app.extra_post[P + "construct"]({**body, "handoff": {**h, "sender_fingerprint": fp}})
    # the fingerprint covers the whole posted body: any other key, even a default value spelled out, changes it
    a = hd.request_fingerprint(body)
    assert a != hd.request_fingerprint({**body, "seed": 0}) and a != hd.request_fingerprint({**body, "n_obs": 401}) and a == hd.request_fingerprint({**body, "handoff": {"id": "other"}})


def test_a_same_length_edit_of_a_long_text_is_detected(app):
    """Fixed: a long text travels as '#sha256:<hex>:<characters>' and is compared by content; the legacy '#len:N' marker is listed as length-only, never as unmodified."""
    import hashlib
    px, df = panel(app, n=30)
    text, token = signed_panel(df)
    edited = text[:-1] + ("1" if text[-1] != "1" else "2")                                                 # the last digit of the last value: same length, another number
    assert edited != text and len(edited) == len(text)
    etext, etoken = signed_panel(df, text=edited)
    marker = f"#sha256:{hashlib.sha256(text.encode()).hexdigest()}:{len(text)}"
    h = {"id": "fund_to_alpha", "provenance": "platform", "fields": {"ext_signal_text": marker}, "expect": {}}
    rec = apost(app, "ic", {**ic_body(df), "ext_signal_text": edited, "ext_signal_token": etoken, "handoff": h})["handoff_check"]
    assert rec["fields_modified_after_hand_off"] == ["ext_signal_text"]
    same = apost(app, "ic", {**ic_body(df), "ext_signal_token": token, "handoff": h})["handoff_check"]
    assert same["fields_modified_after_hand_off"] == []
    legacy = {"id": "fund_to_alpha", "provenance": "platform", "fields": {"ext_signal_text": f"#len:{len(text)}"}, "expect": {}}
    rec = apost(app, "ic", {**ic_body(df), "ext_signal_text": edited, "ext_signal_token": etoken, "handoff": legacy})["handoff_check"]
    assert rec["fields_unverifiable_length_only"] == ["ext_signal_text"]                                     # the length alone cannot tell: the receiver says so


def test_handoff_object_garbage_is_refused_with_400(app):
    base = {"kind": "mean_variance", "source": "simulated", "n_assets": 4, "n_obs": 300}
    good = {"id": "dist_to_pfe", "provenance": "simulated", "fields": [], "expect": {}}
    junk = [True, False, None, 0, 1.5, "x", [], [1], float("nan"), float("inf"), "9" * 400, {"a": {"b": {}}}]
    for key in ("id", "provenance", "sender_fingerprint", "fields", "label", "expect"):
        for v in junk:
            try:
                app.extra_post[P + "construct"]({**base, "handoff": {**good, key: v}})
            except ApiError:
                pass
    for v in junk + [{"id": "x" * 500}, {"id": "dist_to_pfe", "provenance": "platform", "expect": {"assets": [1, 2]}}, {"id": "dist_to_pfe", "provenance": "platform", "expect": {"horizon_days": float("nan")}},
                     {"id": "dist_to_pfe", "provenance": "platform", "expect": {"horizon_days": 1e400}}, {"id": "dist_to_pfe", "provenance": "platform", "fields": {"k": [1]}}, {"id": "dist_to_pfe", "provenance": "platform", "fields": {"k": None}}]:
        with pytest.raises(ApiError):
            app.extra_post[P + "construct"]({**base, "handoff": v})


def test_a_handoff_is_not_silently_ignored_by_routes_that_are_not_receivers(app):
    h = {"id": "dist_to_pfe", "provenance": "simulated", "fields": [], "expect": {}}
    for route, body in (("/api/integration/systemic_caps", dict(SIM)), ("/api/regimes/bayes/hmm", {"values": list(np.random.default_rng(0).normal(size=200))}), ("/api/network/cointegration", {})):
        with pytest.raises(ApiError):
            app.extra_post[route]({**body, "handoff": h}) if route in app.extra_post else (_ for _ in ()).throw(ApiError("route absent"))


def test_alpha_lab_regime_weighting_with_an_external_path_is_causal_changing_later_rows_never_changes_earlier_results(real):
    """Swap the two regimes on every path row after D: the cumulative out-of-sample IC at dates up to D must be bit-identical (weights at t use the probabilities filtered at dates <= t only)."""
    hp = hmm_path(real)["handoff_path"]
    path = ii.parse_regime_path(hp["text"], "filtered_realtime", 2)
    D = pd.Timestamp("2019-12-31")
    flipped = path.copy()
    flipped.loc[flipped.index > D] = flipped.loc[flipped.index > D].to_numpy()[:, ::-1]
    runs = []
    for p_ in (path, flipped):
        body = {"kind": "regime", "source": "platform", "horizon": 5, "regime_path_text": ii.regime_path_to_text(p_), "regime_path_kind": "filtered_realtime"}
        r = real.extra_post[A + "combine"](body)
        if "job" in r and "blocks" not in r:
            r = wait(real, r, 900.0)["result"]
        blk = next(b for b in r["blocks"] if b["type"] == "line")
        runs.append((blk["x"], {q["name"]: q["values"] for q in blk["series"]}))
    (x0, s0), (x1, s1) = runs
    assert x0 == x1
    dates = pd.to_datetime(x0)
    cut = int((dates <= D).sum())
    assert cut > 50 and cut < len(dates) - 20
    for name in s0:
        a, b = np.array(s0[name], dtype=float), np.array(s1[name], dtype=float)
        assert np.array_equal(a[:cut], b[:cut], equal_nan=True), name
    assert any(not np.array_equal(np.array(s0[n], dtype=float), np.array(s1[n], dtype=float), equal_nan=True) for n in s0)               # control: the flip changes the later results
