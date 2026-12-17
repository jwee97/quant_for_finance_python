"""External alpha as the expected-return input of the portfolio engine (hand-off from the Alpha Lab): strictly typed, every asset covered, dated, point-in-time (a signal dated after the window is refused,
the moments use data up to the signal date only), labelled, scaled by a stated IC, and never presented as evidence."""

from __future__ import annotations

import pytest

from src.webapp.api import ApiError
from tests.test_pfe_api import P, app, post  # noqa: F401

BASE = {"kind": "mean_variance", "source": "simulated", "n_obs": 400, "n_assets": 4, "seed": 1, "mu_method": "external", "alpha_asof": "2016-06-01", "alpha_ic": 0.05}
Z = "S1:1.5, S2:-0.5, S3:0.2, S4:-1.1"


def run(app, **kw):  # noqa: F811
    body = {**BASE, **kw}
    return app.extra_post[P + "construct"](body)


def test_the_external_alpha_drives_the_expected_returns_and_is_labelled(app):  # noqa: F811
    r, _ = post(app, "construct", {**BASE, "alpha_text": Z, "alpha_origin": "simulated", "alpha_ref": "abc123"})
    text = " ".join(r.get("notes", []))
    assert "EXTERNAL ALPHA (simulated, abc123)" in text and "2016-06-01" in text and "not evidence" in text
    flat, _ = post(app, "construct", {k: v for k, v in BASE.items() if not k.startswith("alpha")} | {"mu_method": "zero"})
    assert r["source"] == "simulated" and flat["blocks"] != r["blocks"]            # the book moved with the signal


def test_a_larger_z_gives_a_larger_weight_with_the_sign_of_the_signal(app):  # noqa: F811
    r, _ = post(app, "construct", {**BASE, "alpha_text": Z, "alpha_ic": 0.2})
    tables = [b for b in r["blocks"] if b["type"] == "table" and "weight" in " ".join(map(str, b.get("columns", []))).lower()]
    assert tables
    rows = {row[0]: row[1] for row in tables[0]["rows"]}
    assert rows["S1"] > rows["S4"]


@pytest.mark.parametrize("kw,needle", [
    ({"alpha_text": ""}, "needs alpha_text"),
    ({"alpha_text": Z, "alpha_asof": ""}, "needs alpha_asof"),
    ({"alpha_text": Z, "alpha_asof": "2016/06/01"}, "YYYY-MM-DD"),
    ({"alpha_text": Z, "alpha_asof": "2030-01-01"}, "future"),
    ({"alpha_text": Z, "alpha_asof": "2015-01-05"}, "at least 120"),
    ({"alpha_text": "S1:1, S2:1, S3:1"}, "no value for"),
    ({"alpha_text": Z + ", S1:2"}, "twice"),
    ({"alpha_text": Z.replace("1.5", "abc")}, "not a number"),
    ({"alpha_text": Z.replace("1.5", "90")}, "within +-8"),
    ({"alpha_text": Z.replace("1.5", "nan")}, "within +-8"),
    ({"alpha_text": Z.replace("1.5", "1e999")}, "within +-8"),
    ({"alpha_text": "S1 1.5"}, "NAME:value"),
])
def test_an_invalid_external_alpha_is_refused_with_a_reason(app, kw, needle):  # noqa: F811
    with pytest.raises(ApiError) as e:
        run(app, **({"alpha_text": Z} | kw))
    assert needle in str(e.value)


def test_unknown_assets_in_the_signal_are_reported_not_silently_used(app):  # noqa: F811
    r, _ = post(app, "construct", {**BASE, "alpha_text": Z + ", ZZZ:1"})
    assert "also named ['ZZZ']" in " ".join(r["notes"])


def test_the_moments_use_only_data_up_to_the_signal_date(app):  # noqa: F811
    early, _ = post(app, "construct", {**BASE, "alpha_text": Z, "alpha_asof": "2015-12-01"})
    late, _ = post(app, "construct", {**BASE, "alpha_text": Z, "alpha_asof": "2016-06-01"})
    assert "up to that date" in " ".join(early["notes"]) and early["blocks"] != late["blocks"]


def test_a_table_without_dates_cannot_carry_an_external_alpha(app):  # noqa: F811
    rows = ";".join(",".join(f"{0.001 * ((i * 7 + j * 3) % 11 - 5):.4f}" for j in range(3)) for i in range(150))
    with pytest.raises(ApiError) as e:
        app.extra_post[P + "construct"]({"kind": "mean_variance", "source": "user_file", "returns_text": rows, "mu_method": "external", "alpha_text": "A:1, B:0, C:-1", "alpha_asof": "2020-01-01"})
    assert "no dates" in str(e.value)


@pytest.mark.parametrize("kind", ["min_variance", "hrp", "cvar"])
def test_kinds_that_do_not_take_an_external_alpha_do_not_offer_it(app, kind):  # noqa: F811
    with pytest.raises(ApiError):
        run(app, kind=kind, alpha_text=Z)


def test_the_catalogue_offers_external_only_where_it_is_supported(app):  # noqa: F811
    cat = app.extra_get[P + "catalog"]({})
    for k in cat["tabs"]["construct"]:
        opts = [f for f in k["fields"] if f["key"] == "mu_method"][0]["options"]
        assert ("external" in opts) == (k["id"] in ("mean_variance", "max_sharpe", "robust")), k["id"]
