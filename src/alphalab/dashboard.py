"""Comparative alpha research dashboard (MASTER_SPEC 13: comparative research dashboards integrated with portfolio construction and statistical evidence).

:func:`compare_signals` puts a family of signals side by side on ONE sample and ONE set of assumptions, with every column coming from a module that is tested on its own:

* signal quality (:mod:`signal_eval`, :mod:`ic`): mean rank IC, HAC t, annualised IC information ratio, sign stability, decay half-life;
* economics (:mod:`economics`): one-way turnover per year and the traded notional per year (purchases plus sales, twice as much: the quantity a proportional cost is charged on), gross annual return of the
  dollar-neutral book, break-even cost per unit traded, net Sharpe ratio at the assumed cost;
* redundancy (:mod:`orthogonal`): cluster, variance inflation factor, and the marginal squared-Sharpe contribution to the best combination of all the books;
* statistical evidence (:mod:`discover`, :mod:`monitor`): Holm-adjusted p-value for the whole family, the anytime-valid e-value and e-BH decision, the deterioration monitor's state;
* portfolio construction (:mod:`breadth`; NOTE this is the module's own forecast-to-long-only-QP step, not the section-18 portfolio engine (``src/portfolio/engine``, implemented and unverified, is not wired in)): each signal's cross-section turned into an alpha forecast on the last date (``alpha = IC x vol x z``, the basic forecasting formula), then the information ratio
  of the unconstrained best portfolio and of the long-only one for the sample covariance, and the transfer coefficient: how much of the alpha survives the constraint;
* the equal-weight and walk-forward-optimal combinations as extra rows (:mod:`combine`).

The table is a description of one sample. It ranks nothing by itself: a signal at the top of any single column is a candidate, and the family-wise columns say how much to believe it. Nothing in it is
a forecast of future performance.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..models.regression import cross_sectional_ic
from . import breadth as br
from . import combine as cb
from . import discover as dv
from . import economics as ec
from . import ic as icm
from . import monitor as mo
from . import orthogonal as og


def _ledoit(returns: pd.DataFrame) -> np.ndarray:
    from sklearn.covariance import LedoitWolf

    X = returns.dropna(how="any").to_numpy()
    return LedoitWolf().fit(X).covariance_


@checked_counts(positive=('cov_lookback', 'horizon'), whole=('cov_lookback', 'horizon'))
def compare_signals(signals: dict[str, pd.DataFrame], returns: pd.DataFrame, horizon: int = 1, assumed_cost_bps: float = 5.0, min_assets: int = 5, periods_per_year: float = 252.0, monitor_burn_in: int = 250,
                    include_combinations: bool = True, cov_lookback: int = 504) -> dict:
    """Compare ``signals`` (dates x assets, known at the close of each date) on the one-period ``returns`` (return EARNED on each date) with forward windows of ``horizon`` periods for the IC. One row per
    signal (and, if asked, per combination); see the module docstring for the columns."""
    if len(signals) < 2:
        raise ValueError("a comparison needs at least two signals")
    fwd1 = returns.shift(-1)
    fwd = (1 + returns).rolling(int(horizon)).apply(np.prod, raw=True).shift(-int(horizon)) - 1 if int(horizon) > 1 else fwd1
    names = list(signals)
    disc = dv.discover(signals, fwd, horizon, 0.05, "spearman", min_assets, reality_check=False)
    red = og.redundancy_report(signals) if len(signals) >= 2 else None
    books = {k: ec.signal_book(signals[k], returns, lag=1) for k in names}
    R = pd.DataFrame({k: books[k]["gross"] for k in names}).dropna()
    loo = og.leave_one_out(R) if R.shape[0] > 3 * len(names) else None
    cl = {}
    if red is not None:
        for i, g in enumerate(red["clusters"], 1):
            for n in g:
                cl[n] = i
    cov = _ledoit(returns.iloc[-cov_lookback:])
    vol = np.sqrt(np.diag(cov))
    lags = [k for k in (1, 2, 3, 5, 10, 21) if k < len(returns) // 4]
    rows = {}
    for k in names:
        s = signals[k]
        ic = cross_sectional_ic(s, fwd, "spearman", min_assets).dropna()
        sm = icm.ic_summary(ic, horizon, periods_per_year)
        curve = icm.lagged_ic(s, returns, lags=lags, min_assets=min_assets) if len(lags) >= 3 else pd.DataFrame()
        fit = icm.fit_decay(curve) if len(curve) else {"half_life": float("nan")}
        g, tau = books[k]["gross"], books[k]["turnover"]
        both = pd.concat([g, tau], axis=1, keys=["g", "tau"]).dropna()
        try:
            be = ec.breakeven_cost(both["g"], both["tau"], periods_per_year, horizon=horizon, n_boot=50)
            be_bps, net_sr = be["breakeven_bps"], None
            net = both["g"] - assumed_cost_bps * 1e-4 * both["tau"]
            net_sr = float(net.mean() / net.std(ddof=1) * np.sqrt(periods_per_year)) if net.std(ddof=1) > 0 else float("nan")
            to_year, traded_year = 0.5 * be["traded_per_year"], be["traded_per_year"]            # one-way turnover (the policy's unit) and the traded notional the cost is charged on
            gross_ann = be["gross_ann_return"]
        except ValueError:
            be_bps = net_sr = to_year = traded_year = gross_ann = float("nan")
        # monitor
        mon_state = None
        if len(ic) >= monitor_burn_in + 60:
            try:
                m = mo.monitor_ic(ic, burn_in=monitor_burn_in, arl0=500, thin=max(int(horizon), 1), n_sim=300)
                mon_state = "alarm" if (m["cusum"]["alarm_index"] is not None or m["e_detector"]["alarm_index"] is not None) else "no alarm"
            except ValueError:
                mon_state = None
        # portfolio construction: alpha = IC x vol x z on the last date with a full cross-section
        last = s.dropna(how="any").index[-1] if s.dropna(how="any").shape[0] else None
        tc = ir_u = ir_lo = float("nan")
        if last is not None and np.isfinite(sm["mean"]):
            z = s.loc[last].reindex(returns.columns)
            z = (z - z.mean()) / z.std(ddof=0)
            a = sm["mean"] * vol * z.to_numpy()
            if np.isfinite(a).all():
                try:
                    r = br.constrained_transfer(a, cov, lb=0.0)
                    tc, ir_u, ir_lo = r["tc"], r["ir_unconstrained"], r["ir_constrained"]
                except Exception:
                    pass
        tr = disc["table"].loc[k]
        rows[k] = {"kind": "signal", "mean_ic": sm["mean"], "t_hac": sm["t"], "ic_ir_annual": sm["ir_annual"], "ic_stability": sm["stability"], "half_life": fit["half_life"], "turnover_per_year": to_year, "traded_per_year": traded_year,
                   "gross_ann_return": gross_ann, "breakeven_bps": be_bps, "net_sharpe_at_cost": net_sr, "cluster": cl.get(k), "vif": float(red["vif"][k]) if red is not None else float("nan"),
                   "marginal_sr2": float(loo.loc[k, "marginal_sr2"]) if loo is not None else float("nan"), "standalone_sr2": float(loo.loc[k, "standalone_sr2"]) if loo is not None else float("nan"),
                   "p_holm": float(tr["p_holm"]), "e_value": float(tr["e_value"]), "ebh_reject": bool(tr["rejected_ebh"]), "monitor": mon_state, "ir_unconstrained": ir_u, "ir_long_only": ir_lo, "transfer_coefficient": tc}
    if include_combinations:
        try:
            wf = cb.walk_forward_combination(signals, fwd, horizon, methods=("equal", "optimal"), min_history=min(250, max(60, len(returns) // 4)), refit_every=21, ic_method="spearman", min_assets=min_assets)
            for m in ("equal", "optimal"):
                s = wf["summary"].loc[m]
                rows["combination: " + m] = {"kind": "combination (out of sample)", "mean_ic": float(s["mean_ic"]), "t_hac": float(s["t"]), "ic_ir_annual": float(s["ir"]) * np.sqrt(periods_per_year / max(int(horizon), 1))}
        except ValueError:
            pass
    tab = pd.DataFrame(rows).T
    return {"table": tab, "n_signals": len(names), "horizon": int(horizon), "assumed_cost_bps": float(assumed_cost_bps), "family": {"effective_tests": disc["effective_tests"], "counts": disc["counts"]},
            "clusters": red["clusters"] if red else [], "sum_marginal_sr2": float(loo["marginal_sr2"].sum()) if loo is not None else None, "sr2_all": loo.attrs.get("sr2_all") if loo is not None else None,
            "note": "descriptive on one sample; family-wise columns (p_holm, e_value, ebh_reject) say how much of the best-looking columns to believe; the portfolio columns are this module's own forecast-to-long-only-QP step (not the section-18 engine in src/portfolio/engine, which is not wired in)"}
