"""Cross-workspace helpers (MASTER_SPEC sections 12 and 18): the part of a hand-off that is computed, not typed.

``POST /api/integration/systemic_caps``   per-asset exposure caps for the Portfolio Construction Lab derived from a systemic-risk measure of the SAME data the receiving book will use: ``measure`` ``mes`` (the marginal expected
shortfall of each asset against the equal-weighted market of the window, ``src.systemic.measures.mes_empirical``, computed on the window ending at ``asof``) or ``values`` (a measure you computed elsewhere, e.g. an SRISK
shortfall or a |Delta CoVaR| per name, typed as 'SPY:0.03, TLT:0.01'). The stated rule is :func:`portfolio_engine_integration.systemic_caps_from_measure`. The reply carries the caps text the receiving request takes,
the measure per asset and the rule: a risk-policy rule on an association-based measure, never a forecast or a causal claim.

Strict request schema (the declarations of the portfolio engine's data fields plus the rule's parameters); unknown keys, booleans, strings and non-finite numbers are refused with a 400.
"""

from __future__ import annotations

import numpy as np

from ..assets import common
from ..systemic import measures as ms
from .alpha_ml_common import Fld, Kind, validate
from .api import ApiError
from .integration_inputs import _number
from .payload import clean
from .portfolio_engine_common import DATA, load
from .portfolio_engine_integration import ASOF_FIELD, SYSTEMIC_ORIGINS, systemic_caps_from_measure

CAP_FIELDS = DATA + [ASOF_FIELD,
                     Fld("measure", "Systemic measure", "select", "mes", options=["mes", "values"], help="mes: computed here from the window; values: a per-asset measure you computed in the Systemic Risk Lab"),
                     Fld("origin", "What the values are", "select", "mes", options=list(SYSTEMIC_ORIGINS)),
                     Fld("values_text", "Values 'SPY:0.03, TLT:0.01' (measure values)", "text", "", hi=900, show=("measure", ["values"])),
                     Fld("q", "Tail level of the market (MES)", "number", 0.05, 0.01, 0.25, show=("measure", ["mes"])),
                     Fld("base_cap", "Cap of an asset with no systemic loading", "number", 0.3, 0.01, 1.0), Fld("strength", "How much the largest measure shrinks its cap (0 to 1)", "number", 0.7, 0.0, 1.0),
                     Fld("floor_cap", "Smallest cap", "number", 0.02, 0.0, 1.0)]
KIND = Kind("systemic_caps", "Exposure caps from a systemic-risk measure", ("S12.0.14", "S18.0.20"), CAP_FIELDS, lambda app, p: None)


def systemic_caps(app, body) -> dict:
    if not isinstance(body, dict):
        raise ApiError("/api/integration/systemic_caps takes a JSON object (not null)")
    if "kind" in body and body["kind"] != "systemic_caps":                                           # the only kind this route has; a mistyped or foreign one is refused, not dropped
        raise ApiError("kind, when given, must be 'systemic_caps'")
    body = {k: v for k, v in body.items() if k != "kind"}
    p = validate(KIND, body)
    if p["floor_cap"] > p["base_cap"]:
        raise ApiError("the smallest cap exceeds the cap of an asset with no systemic loading")
    ctx = load(app, p)
    R = ctx.returns
    assets = list(R.columns)
    if p["measure"] == "mes":
        mkt = R.mean(axis=1).to_numpy(dtype=float)
        raw = {}
        try:
            for a in assets:
                raw[a] = float(ms.mes_empirical(mkt, R[a].to_numpy(dtype=float), p["q"])["mes"])
        except Exception as error:                                                                   # noqa: BLE001 - the measure module's own error text is shown
            raise ApiError(str(error)) from None
        origin, desc = "mes", f"MES of each asset against the equal-weighted market of the window ({R.index[0].date() if hasattr(R.index[0], 'date') else R.index[0]} to the decision date), tail level {p['q']:g}"
    else:
        raw = {}
        for part in [x for x in p["values_text"].replace(";", ",").split(",") if x.strip()]:
            if ":" not in part:
                raise ApiError(f"values_text: write NAME:value (got {part.strip()!r})")
            n, v = part.rsplit(":", 1)
            n = n.strip()
            if n not in assets or n in raw:
                raise ApiError(f"values_text names {n!r}, which is not in the book {assets} or is repeated")
            raw[n] = _number(v, "values_text")
        missing = [a for a in assets if a not in raw]
        if missing:
            raise ApiError(f"values_text has no value for {missing}: every asset of the book needs one (an unnamed asset would silently go uncapped)")
        origin, desc = p["origin"], f"values you supplied ({p['origin']})"
    x = [max(raw[a], 0.0) for a in assets]                                                              # a negative MES is a gain in the market's tail: no systemic loading, not a negative one
    caps = systemic_caps_from_measure(assets, x, p["base_cap"], p["strength"], p["floor_cap"])
    data = {"caps_text": ", ".join(f"{a}:{caps[a]:.4f}" for a in assets), "caps": caps, "measure": {a: raw[a] for a in assets}, "origin": origin, "assets": assets, "description": desc,
            "rule": "cap_i = max(floor, base (1 - strength x_i / max_j x_j)) with x_i = max(measure_i, 0): a larger systemic loading gives a smaller cap",
            "decision_date": str(R.index[-1].date()) if hasattr(R.index[-1], "date") else None}
    return clean(common.envelope("integration_systemic_caps", data, {"result": ctx.source}, [], None, [
        "The caps are a risk-policy rule applied to an association-based measure computed on the window ending at the decision date (nothing later is read); they are not a forecast and say nothing about causation.",
        ctx.description]))


class IntegrationApi:
    def __init__(self, app, ml=None):
        self.app = app

    def get_routes(self) -> dict:
        return {}

    def post_routes(self) -> dict:
        return {"/api/integration/systemic_caps": lambda body=None: systemic_caps(self.app, body)}
