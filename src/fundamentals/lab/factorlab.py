"""Fundamental factors on a point-in-time book, their evaluation with multiple-testing control, orthogonalisation, decay and capacity, and the hand-off to Alpha Lab, ML, portfolio construction and the
prospective ledger (S15.2.11 to S15.2.14, S15.2.26 to S15.2.28).

Definitions (annual, from the company-year and its prior year; the platform's factor engine ``src/fundamentals/factors.py`` holds 104 factors on the same inputs, this module is the point-in-time book
version so typed, imported and simulated books can be studied the same way):

profitability  ``gross_profitability`` = (revenue - cost of revenue) / total assets (Novy-Marx 2013); ``roa`` = net income / average assets; ``roe`` = net income / average equity;
               ``operating_profitability`` = (revenue - cost of revenue - SG&A - interest) / prior-year equity (the Fama-French 2015 form; their definition was not re-read here)
investment     ``asset_growth`` = assets / prior assets - 1 (low is the 'conservative' side); ``capex_to_assets``
quality        ``f_score`` (Piotroski 2000), ``cash_accruals`` (NEGATED so higher is better), ``leverage`` (negated), and ``quality_composite``: the mean cross-sectional z-score of gross profitability, ROE, -accruals,
               -leverage and cash flow over assets (a transparent composite, not the AQR 'quality minus junk')
growth         ``revenue_growth``, ``earnings_growth`` (change in net income over prior assets, robust to sign changes), ``asset_turnover_change``

A factor value is dated by the day its inputs were ALL public (``available_at`` of the pair) and carried forward as a step function until the next filing, dropped after ``max_age_days``
(the same rule as :func:`src.fundamentals.pit.step_panel`).

Evaluation reuses ``src/alphalab`` (HAC rank IC, quantiles, Holm and Benjamini-Hochberg across the family: an interesting factor among many is not a validated alpha). Orthogonalisation and
neutralisation reuse :mod:`src.alphalab.orthogonal` (date by date; no look-ahead). Decay uses :func:`src.alphalab.ic.lagged_ic` / ``fit_decay``, and the same-class estimator has a measured bias
(see the docs: the event-time half-life measured 27% to 54% too LONG on planted decays; the Alpha Lab lagged-IC estimator was about 9% short). Capacity uses the square-root impact closed form of :mod:`src.alphalab.economics`: a HYPOTHESIS about market impact.

``planted_returns`` builds SIMULATED returns that depend on a signal known at the date (with a chosen strength and persistence): the positive control for every evaluation here.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT

import numpy as np
import pandas as pd

from ..pit import step_panel
from ..quality import IDENTITY_TOLERANCE  # noqa: F401  (documented dependency: the same balance-sheet tolerance family)
from .book import StatementBook, ts, verify_provenance
from .surprise import piotroski
from src.utils.timeparse import as_datetime, as_datetime64, as_datetime_index, as_timestamp, refuse_naive_clock_times

FACTORS = {
    "gross_profitability": ("profitability", lambda p: (p["revenue"] - p["cost_of_revenue"]) / p["total_assets"]),
    "roa": ("profitability", lambda p: p["net_income"] / ((p["total_assets"] + p["total_assets_p"]) / 2)),
    "roe": ("profitability", lambda p: p["net_income"] / ((p["shareholders_equity"] + p["shareholders_equity_p"]) / 2)),
    "operating_profitability": ("profitability", lambda p: (p["revenue"] - p["cost_of_revenue"] - p["selling_general_admin"] - p["interest_expense"]) / p["shareholders_equity_p"]),
    "asset_growth": ("investment", lambda p: p["total_assets"] / p["total_assets_p"] - 1),
    "capex_to_assets": ("investment", lambda p: p["capital_expenditure"] / p["total_assets_p"]),
    "f_score": ("quality", lambda p: piotroski(p)["f_score"]),
    "cash_accruals": ("quality", lambda p: -(p["net_income"] - p["operating_cash_flow"]) / ((p["total_assets"] + p["total_assets_p"]) / 2)),
    "low_leverage": ("quality", lambda p: -(p["total_debt"] / p["total_assets"])),
    "revenue_growth": ("growth", lambda p: p["revenue"] / p["revenue_p"] - 1),
    "earnings_growth": ("growth", lambda p: (p["net_income"] - p["net_income_p"]) / p["total_assets_p"]),
    "asset_turnover_change": ("growth", lambda p: p["revenue"] / p["total_assets"] - p["revenue_p"] / p["total_assets_p"]),
}
SIGN_NOTE = {"asset_growth": "high asset growth is the 'aggressive' side: the literature's return premium is for LOW asset growth, so a negative IC is expected"}


class FactorError(ValueError):
    pass


def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def factor_events(book: StatementBook, names: list[str], tickers=None, until=None) -> pd.DataFrame:
    """One row per company-year and factor with ``available_at`` (when every input was public): computed at each knowledge date from what was public THEN (a later restatement is a later event)."""
    bad = [n for n in names if n not in FACTORS and n != "quality_composite"]
    if bad:
        raise FactorError(f"unknown factor {bad[0]!r}; known: {sorted(FACTORS) + ['quality_composite']}")
    fy = book.frame[book.frame["fiscal_period"] == "FY"]
    if tickers is not None:
        fy = fy[fy["ticker"].isin(list(tickers))]
    days = sorted(fy["available_at"].unique())
    if until is not None:
        until = ts(until)                                                                              # a zone-less clock text is refused; an aware one is converted to UTC
        days = [d for d in days if d <= as_datetime64(until)]
    rows = []
    want = [n for n in names if n != "quality_composite"] + (["gross_profitability", "roe", "cash_accruals", "low_leverage"] if "quality_composite" in names else [])
    arrivals = fy.groupby("available_at")["ticker"].unique()
    for d in days:
        p = book.pairs(as_timestamp(d), "FY", list(arrivals[d]))                    # only the companies whose statements arrive that day: the rest cannot produce a new event
        if p.empty:
            continue
        p = p[p["available_at"] == as_timestamp(d)]
        if p.empty:
            continue
        p = p.copy()
        for n in dict.fromkeys(want):
            with np.errstate(all="ignore"):
                try:
                    v = FACTORS[n][1](p)
                except KeyError:
                    continue
            v = pd.Series(v, index=p.index).replace([np.inf, -np.inf], np.nan)
            rows.append(pd.DataFrame({"ticker": p["ticker"], "period_end": p["period_end"], "available_at": p["available_at"], "factor": n, "value": v}))
    if not rows:
        out = pd.DataFrame(columns=["ticker", "period_end", "available_at", "factor", "value"])
        out.attrs["source"], out.attrs["provenance"] = book.source, book.provenance()
        return out
    ev = pd.concat(rows, ignore_index=True).dropna(subset=["value"])
    if "quality_composite" in names:
        wide = ev[ev["factor"].isin(["gross_profitability", "roe", "cash_accruals", "low_leverage"])].pivot_table(index=["ticker", "period_end", "available_at"], columns="factor", values="value").reset_index()
        for c in ("gross_profitability", "roe", "cash_accruals", "low_leverage"):
            if c not in wide:
                wide[c] = np.nan
        wide["value"] = wide.groupby("available_at")[["gross_profitability", "roe", "cash_accruals", "low_leverage"]].transform(_z).mean(axis=1)
        comp = wide[["ticker", "period_end", "available_at", "value"]].assign(factor="quality_composite")
        ev = pd.concat([ev[ev["factor"].isin(names)], comp], ignore_index=True)
    ev = ev[ev["factor"].isin(names)].reset_index(drop=True)
    ev.attrs["source"], ev.attrs["provenance"] = book.source, book.provenance()
    return ev


def factor_panel(events: pd.DataFrame, name: str, dates, max_age_days: int = 640) -> pd.DataFrame:
    """Dates by tickers: the latest value of ``name`` public on each date (a step function), NaN once the company has not filed for ``max_age_days`` after the last period end."""
    refuse_naive_clock_times(dates, "dates", FactorError)                                              # before any conversion: zone-less clock text is refused
    e = events[events["factor"] == name]
    if e.empty:
        raise FactorError(f"no values of {name}")
    tick = sorted(e["ticker"].unique())
    pos = {t: i for i, t in enumerate(tick)}
    ev = pd.DataFrame({"security_id": e["ticker"].map(pos), "available_date": as_datetime(e["available_at"]), "period_end": e["period_end"], "value": e["value"]})
    out = step_panel(ev, as_datetime_index(dates), list(range(len(tick))), max_age_days=max_age_days)
    out.columns = tick
    out.attrs["source"], out.attrs["provenance"] = events.attrs.get("source", "unknown"), events.attrs.get("provenance")
    return out


def planted_returns(signal: pd.DataFrame, gamma: float, sigma: float, persistence: float = 0.0, seed: int = 0) -> dict:
    """SIMULATED one-period returns ``r_t = gamma * sum_k persistence^k z_{t-1-k} + sigma * eps_t`` where ``z`` is the cross-sectional z-score of the signal (so the effect of a signal observed at ``t`` is on
    the return of ``t+1`` and, geometrically weaker, later). ``persistence`` 0 is a one-period effect. Returns ``returns`` and ``forward`` (the return of the next period, aligned to the signal's date)."""
    for n, v, lo, hi in (("gamma", gamma, -1.0, 1.0), ("sigma", sigma, 1e-6, 10.0), ("persistence", persistence, 0.0, 0.99)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise FactorError(f"{n} must be a number between {lo:g} and {hi:g}")
    rng = np.random.default_rng(seed)
    z = signal.sub(signal.mean(axis=1), axis=0).div(signal.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0.0)
    carried = np.zeros(z.shape[1])
    eff = np.zeros(z.shape)
    for t in range(len(z)):
        carried = persistence * carried + z.to_numpy()[t]
        eff[t] = carried
    drive = pd.DataFrame(eff, index=z.index, columns=z.columns)
    noise = pd.DataFrame(sigma * rng.standard_normal(z.shape), index=z.index, columns=z.columns)
    ret = (gamma * drive.shift(1) + noise).where(drive.shift(1).notna())
    ret.iloc[0] = noise.iloc[0]
    return {"returns": ret, "forward": ret.shift(-1)}


@checked_counts(positive=('step',), whole=('step',))
def correlation_summary(panels: dict[str, pd.DataFrame], min_assets: int = 8, step: int = 3) -> dict:
    """Mean absolute pairwise cross-sectional correlation of the factors (every ``step``-th date), and the most correlated pair: how much of the family is one signal seen several times."""
    names = list(panels)
    acc = np.zeros((len(names), len(names)))
    cnt = 0
    for t in panels[names[0]].index[::step]:
        m = pd.concat([panels[n].loc[t] for n in names], axis=1).dropna()
        if len(m) >= min_assets and len(names) > 1:
            acc += np.abs(m.corr().to_numpy())
            cnt += 1
    if not cnt:
        return {"mean_abs": float("nan"), "max_abs": float("nan"), "pair": None}
    c = acc / cnt
    iu = np.triu_indices(len(names), 1)
    k = int(np.argmax(c[iu]))
    return {"mean_abs": float(c[iu].mean()), "max_abs": float(c[iu][k]), "pair": [names[iu[0][k]], names[iu[1][k]]]}


def mean_abs_correlation(panels: dict[str, pd.DataFrame], min_assets: int = 8, step: int = 3) -> float:
    return correlation_summary(panels, min_assets, step)["mean_abs"]


def evaluate_family(panels: dict[str, pd.DataFrame], forward: pd.DataFrame, returns=None, horizon: int = 1, alpha: float = 0.05, controls=None, min_assets: int = 8) -> dict:
    """Rank IC with HAC standard errors for every factor and Holm / Benjamini-Hochberg adjusted p-values over the whole family (see :func:`src.alphalab.factors.compare_factors`)."""
    from ...alphalab import factors as af
    if not panels:
        raise FactorError("no factors")
    try:
        out = af.compare_factors(panels, forward, horizon, alpha, returns=returns, controls=controls, min_assets=min_assets)
    except af.FactorError as e:
        raise FactorError(str(e)) from None
    out["warning"] = "A factor evaluated with others is judged by its adjusted p-value; the raw column is shown only to display what multiplicity costs."
    cs = correlation_summary(panels, min_assets)
    mac = cs["mean_abs"]
    out["mean_abs_correlation"], out["max_pair_correlation"], out["most_correlated_pair"] = mac, cs["max_abs"], cs["pair"]
    out["collinear"] = bool(np.isfinite(mac) and (mac > 0.3 or cs["max_abs"] > 0.7))
    if out["collinear"]:
        out["warning"] += (f" The factors are collinear (mean absolute cross-sectional correlation {mac:.2f}; the most correlated pair, {cs['pair'][0]} and {cs['pair'][1]}, {cs['max_abs']:.2f}): when one of them carries a real effect the others inherit it and look significant too. "
                           "Holm and Benjamini-Hochberg control the number of tests, not this: orthogonalise before reading any single factor as an independent finding.")
    return out


@checked_counts(positive=('min_assets',), whole=('min_assets',))
def orthogonalise(panels: dict[str, pd.DataFrame], method: str = "sequential", order=None, min_assets: int = 8) -> dict:
    """Date-by-date orthogonalisation (Gram-Schmidt in ``order``, or symmetric Lowdin) and the realised mean absolute cross-sectional correlation before and after."""
    from ...alphalab import orthogonal as ao
    res = ao.orthogonalise(panels, method, order, min_assets)
    def mac(d):
        names = list(d)
        vals = []
        for t in d[names[0]].index[::3]:
            m = pd.concat([d[n].loc[t] for n in names], axis=1).dropna()
            if len(m) >= min_assets:
                c = m.corr().to_numpy()
                vals.append(np.abs(c[np.triu_indices(len(names), 1)]).mean())
        return float(np.mean(vals)) if vals else float("nan")
    return {"signals": res, "mean_abs_correlation_before": mac(panels), "mean_abs_correlation_after": mac(res), "method": method}


def neutralise_size_sector(panel: pd.DataFrame, size: pd.DataFrame | None, sectors: dict[str, str] | None, min_assets: int = 8) -> pd.DataFrame:
    from ...alphalab import orthogonal as ao
    groups = pd.Series(sectors) if sectors else None
    return ao.neutralise(panel, exposures={"size": size} if size is not None else None, groups=groups, min_assets=min_assets)


def decay_report(signal: pd.DataFrame, returns: pd.DataFrame, lags=(1, 2, 3, 4, 6, 9, 12), min_assets: int = 8) -> dict:
    """IC at each lag (the signal of ``t`` against the return of period ``t + k``) and the fitted ``IC1 exp(-(k-1)/tau)``. The fit is only attempted when the first-lag IC is significant."""
    from ...alphalab import ic as aic
    curve = aic.lagged_ic(signal, returns, lags=lags, min_assets=min_assets)
    fit = aic.fit_decay(curve)
    fit = {k: (v if not isinstance(v, pd.Series) else {str(i): float(x) for i, x in v.items()}) for k, v in fit.items()}
    return {"curve": {str(int(k)): {c: float(v) for c, v in r.items()} for k, r in curve.iterrows()}, "fit": fit,
            "note": "The lagged-IC half-life of a step-function panel is not identified (the panel barely changes between filings): use announcement_decay. The Alpha Lab lagged-IC estimator was about 9% short on planted decays."}


@checked_counts(non_negative=('lag',), whole=('lag',))
@checked_counts(finite=('lag',), maximum={'lag': MAX_COUNT})
def capacity_report(signal: pd.DataFrame, returns: pd.DataFrame, sigma_daily: float, adv: float, periods_per_year: float, impact_coefficient: float = 1.0, linear_cost: float = 0.0,
                    floor_share: float = 0.5, lag: int = 1) -> dict:
    """The square-root-impact capacity of the long-short book the signal implies (``alphalab.economics``): gross alpha and traded notional per year from the book itself, ``kappa`` from the HYPOTHESISED market
    (``sigma_daily``, aggregate ``adv`` in currency, impact coefficient). Not an estimate of any market's impact."""
    from ...alphalab import economics as ec
    b = ec.signal_book(signal, returns, lag=lag)
    r = ec.capacity_for_book(b["gross"], b["turnover"], sigma_daily, adv, impact_coefficient, linear_cost, floor_share, periods_per_year)
    r["assumptions"] = "square-root impact law cost = k * sigma * sqrt(Q / ADV), HYPOTHESISED coefficients; the book is dollar-neutral z-score weighted"
    return r


def planted_event_returns(events: pd.DataFrame, name: str, dates, gamma: float, rho: float, sigma: float, seed: int = 0) -> pd.DataFrame:
    """SIMULATED monthly returns in which each filing's cross-sectional z-score (among the filings of the same period) moves the company's return in the months after its release by
    ``gamma * rho^(m-1)`` in the m-th month after the release month (m >= 1), plus noise. The positive control of :func:`announcement_decay`: its half-life is ``ln 2 / (-ln rho)`` months."""
    for n, v, lo, hi in (("gamma", gamma, -1.0, 1.0), ("rho", rho, 0.01, 0.99), ("sigma", sigma, 1e-6, 10.0)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise FactorError(f"{n} must be a number between {lo:g} and {hi:g}")
    refuse_naive_clock_times(dates, "dates", FactorError)
    dates = as_datetime_index(dates)
    e = events[events["factor"] == name].copy()
    e["z"] = e.groupby("period_end")["value"].transform(_z)
    tick = sorted(e["ticker"].unique())
    pos = {t: i for i, t in enumerate(tick)}
    rng = np.random.default_rng(seed)
    out = sigma * rng.standard_normal((len(dates), len(tick)))
    month = dates.year * 12 + dates.month
    for r in e.itertuples():
        m0 = as_timestamp(r.available_at).year * 12 + as_timestamp(r.available_at).month
        k = month - m0
        w = np.where(k >= 1, gamma * rho ** np.clip(k - 1, 0, None), 0.0)
        out[:, pos[r.ticker]] += w * r.z
    return pd.DataFrame(out, index=dates, columns=tick)


@checked_counts(non_negative=('horizons',), whole=('horizons',))
def announcement_decay(events: pd.DataFrame, name: str, returns: pd.DataFrame, horizons=(1, 2, 3, 4, 6, 9), min_assets: int = 8) -> dict:
    """EVENT-TIME information decay: for each filing cohort (filings of the same calendar month of release) the rank correlation between the filing's value and the return ``k`` months after the release
    month, averaged over cohorts (each cohort is one observation: cohorts are not independent when they share the market's months, so the standard error is indicative). Unlike a lagged IC of a step-function
    panel (which is flat because the panel hardly changes between filings), this measures how long a new filing keeps predicting. Horizons of 12 months or more are contaminated by the company's NEXT annual
    filing (a persistent factor predicts again when its next value is released): the default stops at 9 months."""
    from scipy import stats as st

    from ...alphalab import ic as aic
    e = events[events["factor"] == name].copy()
    e["month"] = as_datetime(e["available_at"]).dt.to_period("M")
    idx = returns.index.to_period("M")
    rows = {}
    for k in horizons:
        ics = []
        for m, g in e.groupby("month"):
            target = m + int(k)
            if target not in set(idx):
                continue
            r = returns.loc[idx == target].iloc[0]
            both = pd.DataFrame({"v": g.groupby("ticker")["value"].last(), "r": r}).dropna()
            if len(both) >= min_assets and both["v"].std() > 0:
                ics.append(float(st.spearmanr(both["v"], both["r"]).statistic))
        n = len(ics)
        mean = float(np.mean(ics)) if n else float("nan")
        se = float(np.std(ics, ddof=1) / np.sqrt(n)) if n > 2 else float("nan")
        rows[int(k)] = {"ic": mean, "se": se, "t": mean / se if se and se > 0 else float("nan"), "n": n}
    curve = pd.DataFrame(rows).T.rename_axis("lag")
    fit = fit_exponential_signal_to_noise(curve)
    raw = aic.fit_decay(curve)
    raw = {k: (v if not isinstance(v, pd.Series) else {str(i): float(x) for i, x in v.items()}) for k, v in raw.items()}
    return {"factor": name, "curve": {str(int(k)): {c: float(v) for c, v in r.items()} for k, r in curve.iterrows()}, "fit": fit, "fit_on_raw_ic": raw,
            "note": "The half-life is fitted to the signal-to-noise curve IC/sqrt(1-IC^2) (after mapping the rank IC to a correlation, r = 2 sin(pi rho_s / 6), exact for a bivariate normal), not to the IC itself: "
                    "with normal signal and noise the population IC saturates at high signal-to-noise and an exponential fitted to it is too long (28-38% in the verification at gamma/sigma = 1); the "
                    "transformed curve is exactly exponential. The assumption (normal signal and noise) is the price of that."}


MAX_TAU_REL_SE = 0.25   # largest relative standard error of the fitted decay time (from the weighted fit's covariance) for which the half-life is called reliable; chosen on a grid of 24 planted cases, then checked on other seeds (docs/fundamentals_lab.md)


def fit_exponential_signal_to_noise(curve: pd.DataFrame) -> dict:
    """Fit ``z_k = z_1 exp(-(k - k_1)/tau)`` to ``z = r / sqrt(1 - r^2)`` where ``r = 2 sin(pi * rank_IC / 6)``: for a bivariate normal ``(signal, return)`` with return = effect_k * signal + noise, ``r_k`` is
    ``g_k / sqrt(g_k^2 + s^2)`` so ``z_k = g_k / s``, and an effect that decays geometrically makes ``z_k`` exactly exponential. Weighted by the delta-method standard errors. ``significant`` needs the first-lag t above 2."""
    from scipy.optimize import curve_fit
    c = curve.dropna(subset=["ic"])
    out = {"ic1": float("nan"), "z1": float("nan"), "tau": float("nan"), "half_life": float("nan"), "r2": float("nan"), "significant": False, "transformed": True}
    if len(c) < 3:
        return out
    k = c.index.to_numpy(float)
    rs = c["ic"].to_numpy(float)
    r = 2.0 * np.sin(np.pi * np.clip(rs, -0.999, 0.999) / 6.0)
    z = r / np.sqrt(1.0 - r ** 2)
    dz = (1.0 / (1.0 - r ** 2) ** 1.5) * (2.0 * np.pi / 6.0) * np.cos(np.pi * rs / 6.0)
    se = c["se"].to_numpy(float) * np.abs(dz)
    se = np.where(np.isfinite(se) & (se > 0), se, np.nanmedian(se[np.isfinite(se) & (se > 0)]) if np.isfinite(se).any() else 1.0)
    out["ic1"] = float(rs[0])
    t0 = c["t"].iloc[0]
    out["significant"] = bool(np.isfinite(t0) and abs(t0) > 2)
    out["lags_significant"] = int((c["t"].abs() > 2).sum())
    out["reliable"] = bool(out["significant"] and out["lags_significant"] >= 4)                  # a decay rate needs the later lags to be distinguishable from noise too (and the half-life must lie within the lags measured: see below)
    if not out["significant"]:
        return out
    k0 = k - k[0]
    try:
        (z1, tau), pcov = curve_fit(lambda x, a, b: a * np.exp(-x / b), k0, z, p0=(z[0], max(k0[-1] / 2.0, 1.0)), sigma=se, bounds=([-50.0, 1e-3], [50.0, 1e6]), maxfev=4000)
    except (RuntimeError, ValueError):
        return out
    fit = z1 * np.exp(-k0 / tau)
    ss_res, ss_tot = float(((z - fit) ** 2).sum()), float(((z - z.mean()) ** 2).sum())
    out.update(z1=float(z1), tau=float(tau), half_life=float(tau * np.log(2.0)) if tau < 1e5 else float("inf"), r2=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"), periods_to_90pct=float(-tau * np.log(0.1)))
    try:
        out["tau_rel_se"] = float(np.sqrt(pcov[1, 1]) / tau)
    except (ValueError, FloatingPointError, TypeError):
        out["tau_rel_se"] = float("nan")
    out["largest_lag"] = float(k[-1])
    out["extrapolating"] = bool(not np.isfinite(out["half_life"]) or out["half_life"] > k[-1])
    if out["extrapolating"]:                                                                       # a half-life longer than the longest lag measured is not measured: it is a guess beyond the data
        out["reliable"] = False
    if not (out["tau_rel_se"] <= MAX_TAU_REL_SE):                                                  # a decay time known only to within a large fraction of itself is not a measurement either
        out["reliable"] = False
    return out


# ------------------------------------------------------------------------------------------------------------------------------------ hand-off
def to_alpha_lab(registry, name: str, panel: pd.DataFrame, events: pd.DataFrame, factor: str, lag: int = 1, horizon: int = 1) -> dict:
    """Register a fundamental factor panel in the Alpha Lab signal registry after a point-in-time check: the panel must not hold a value earlier than the day its inputs were public. Returns the registry entry
    and the check."""
    from ...alphalab import registry as reg
    e = events[events["factor"] == factor]
    first = e.groupby("ticker")["available_at"].min()
    info = panel.copy()
    for c in info.columns:
        info[c] = first.get(c, pd.NaT)
    info = info.apply(as_datetime)
    chk = reg.pit_violations(panel, info)
    if not chk["ok"]:
        raise FactorError(f"{chk['violations']} cells carry a value before it was public: the signal is refused")
    entry = registry.register(name, panel, lag=lag, horizon=horizon, description=f"fundamental factor {factor} (Fundamentals Lab, point-in-time)", source="fundamentals_lab")
    return {"entry": entry, "pit_check": chk}


def ml_feature_records(events: pd.DataFrame, factor: str, ticker: str) -> pd.DataFrame:
    """The records ``src.ml.pit.vintage_asof`` joins on availability: ``reference_date`` (period end), ``value``, ``available_at`` (the day the value was public)."""
    e = events[(events["factor"] == factor) & (events["ticker"] == ticker)]
    return pd.DataFrame({"reference_date": e["period_end"].to_numpy(), "value": e["value"].to_numpy(), "available_at": e["available_at"].to_numpy()}).sort_values("available_at").reset_index(drop=True)


@checked_counts(finite=('horizon',), maximum={'horizon': MAX_COUNT})
def portfolio_alpha(panel: pd.DataFrame, returns: pd.DataFrame, horizon: int = 1, window: int = 36, min_obs: int = 12, min_assets: int = 8) -> dict:
    """Expected residual returns for portfolio construction from a factor, by the Alpha Lab's walk-forward calibration (``alphalab.calibrate``): z-score times the matured, shrunk IC times residual
    volatility. Nothing at date t uses a return after t."""
    from ...alphalab import calibrate as cal
    f = cal.calibrate(panel, returns, horizon=horizon, window=window, min_obs=min_obs, vol_window=min(12, window), min_assets=min_assets)
    return {"alpha": f.alpha, "ic_hat": f.ic_hat, "omega": f.omega}


COMMITTABLE_SOURCES = ("platform", "platform_historical")


def commit_to_ledger(ml_registry, name: str, version: str, decision_ts, signal_row: pd.Series, horizon: int = 1, model_created=None, now: float | None = None, source: str | None = None) -> dict:
    """Commit one date's factor values to the platform's immutable prospective ledger (the Alpha Lab lifecycle): a commitment made before its outcome is PROSPECTIVE, later ones are replays and never count.

    REFUSED unless the signal carries a valid provenance token (``attrs['provenance']``, set by ``factor_events`` / ``factor_panel`` from the book that built it): a token signed in this process for a book
    that the platform's own loaders sealed as ``platform`` or ``platform_historical`` and whose rows have not changed since. A simulated or typed book has no such token, a panel whose attributes were
    stripped has none, and a ``source=`` argument can neither supply nor override one. The token is an integrity check against careless relabelling, not a defence against code that can read this process's memory."""
    from ...alphalab import lifecycle as lc
    token = signal_row.attrs.get("provenance") if hasattr(signal_row, "attrs") else None
    proven = verify_provenance(token)
    if proven not in COMMITTABLE_SOURCES:
        shown = proven or signal_row.attrs.get("source", "unknown")
        raise FactorError(f"the signal's data source is {shown!r} and it carries {'no valid provenance token' if proven is None else 'a valid token'}: only a signal built from the platform's own statements (a book sealed as "
                          f"{list(COMMITTABLE_SOURCES)}, unchanged since) may enter the prospective ledger; simulated or typed data never counts as prospective evidence, and a declared source cannot relabel a signal")
    if source is not None and source != proven:
        raise FactorError(f"source={source!r} does not match the signal's proven source {proven!r}: a declaration cannot relabel a signal")
    # A factor is a FIXED formula over the statements: nothing is fitted after the definition exists, so the fit cutoff is the definition's creation time. commit_signal's default (the decision date) would say the
    # model was fitted on data that arrived after it was created, and the ledger's fit-order rule (round 18) would classify every honest commitment as a replay.
    return lc.commit_signal(ml_registry, name, version, decision_ts, signal_row, horizon, fit_cutoff=model_created, model_created=model_created, now=now)
