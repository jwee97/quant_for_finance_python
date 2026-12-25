"""``quant``: the command-line front door to the research framework.

    quant list models                     what can be run
    quant backtest --model momentum       a one-line strategy through the whole pipeline
    quant run spec.yaml --tearsheet       a full specification, with a tear sheet
    quant leaderboard / compare / tearsheet RUN_ID
    quant data check --prices my.csv      is your data fit to use?
    quant dashboard                       a self-contained HTML explorer of everything recorded
    quant explain "deflated sharpe"       a plain-language explanation of a term, technique or experiment
    quant demo                            a five-minute tour on cached data
    quant sweep --model dual_momentum --grid models.0.params.lookback=63,126,252   a parallel grid, each variant a counted trial
    quant sql --db runs "SELECT ..."      query your own runs
    quant capacity --model momentum       net Sharpe by assets under management
    quant docs build                      regenerate the strategy cards, chapter map and findings digest
    quant tune --model tsmom --space models.0.params.lookback=int:21:504 --trials 24   a hyperparameter search that counts its trials and deflates the winner
    quant forecast SPY --horizon 21       forecast a price as a distribution with Monte Carlo, Markov, Gaussian-process and other methods, and test each on the past (`--list` names them)
    quant models fit SPY                  fit Merton, Kou, variance gamma, NIG and Heston to an option chain; also `price` (a digital, barrier, average-price or American option under every model) and `hedge` (what hedging costs when trades cost money)
    quant scenarios SPY QQQ TLT --generators all   thousands of possible futures from eight generators (resampling, GARCH, a GAN, a variational autoencoder, a diffusion model) and how closely each resembles the history (`--list` names them)
    quant finml SPY                       financial ML pipeline on one ticker: triple-barrier labels, meta-labelling, purged validation, untouched holdout, evidence (docs/finml.md)
    quant lab alpha SPY QQQ IWM EFA EEM TLT GLD   the Alpha, Risk and Portfolio Lab in the terminal: `alpha`, `risk`, `portfolio` (`--methods nco hrp cdar ...`) or `trading` on a basket (docs/alphalab.md)
    quant signals run                     read every followed rule now (stocks, futures, crypto, options), say what changed and how past signals did; `follow`, `list`, `history` (put `quant signals run --refresh` in cron for a daily run)
    quant curve fit --file curve.txt      a Nelson-Siegel or Svensson yield curve (`--model svensson`); `quant curve dynamic` follows its level, slope and curvature through a history and tests the forecast
    quant benchmark --models tsmom momentum   score time and peak memory of models on the default bundle
    quant registry list                   versioned models: stages, lineage, promotion
    quant algo list                       the execution algorithms and where each strategy of the taxonomy lives; `quant algo run --algos vwap aim+vwap is:risk_aversion=0.01` compares them on a simulated day
    quant algo limit | route              the mix of limit and market orders (dynamic programme) and smart order routing across venues that learns their liquidity from censored fills
    quant cashflow simulate --deposit 1000   what deposits, withdrawals and dividends do to a portfolio under each policy; also `spending`, `redeem` and `ldi`
    quant fundamentals status | simulate | add | plan | sync | prices | factors | evaluate | discover | library | monitor | backtest   company fundamentals in a local database: factor studies, automated alpha discovery, the alpha library and the backtest of an alpha (see src/fundamentals/cli.py)
    quant ml-build-dataset | ml-train | ml-backtest | ml-report   the machine-learning platform: leak-free datasets, walk-forward training inside a costed backtest, re-backtests, reports (see src/ml/cli.py)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .framework import ALLOCATORS, DETECTORS, MODELS, PipelineSpec, bundle_from_prices, load_default_bundle, load_library, load_prices_csv
from .framework.allocation import BOOKS
from .framework.experiments import ExperimentManager
from .framework.requirements import factory_min_assets
from .utils.config import load_config


def _coerce(value: str):
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    return value


def _bundle(config, prices: str | None):
    if prices:
        return bundle_from_prices(load_prices_csv(prices), name=Path(prices).stem)
    return load_default_bundle(config)


def _print_frame(frame: pd.DataFrame, floatfmt: str = "{:.3f}") -> None:
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 60, "display.float_format", floatfmt.format):
        print(frame.to_string(index=False) if frame.index.name is None and not isinstance(frame.index, pd.MultiIndex) and list(frame.index) == list(range(len(frame))) else frame.to_string())


def cmd_list(args, config) -> int:
    registries = {"models": MODELS, "detectors": DETECTORS, "allocators": ALLOCATORS}
    if args.what == "books":
        print("\n".join(BOOKS))
        return 0
    registry = registries[args.what]
    rows = [{"name": e.name, "family": e.family, **({"tickers": factory_min_assets(e.factory)} if args.what == "models" else {}), "description": e.description[:110]} for e in registry.entries()]
    _print_frame(pd.DataFrame(rows))
    if args.what == "models":
        print("\ntickers: the fewest tickers the strategy can run on (1 = it trades each ticker on its own signal)")
    print(f"\n{len(rows)} {args.what}")
    return 0


def _spec_from_args(args) -> dict:
    params = {k: _coerce(v) for k, v in (p.split("=", 1) for p in (args.param or []))}
    spec = {"name": args.name or f"{args.model}", "models": [{"name": args.model, "params": params}]}
    if args.regime:
        spec["regime"] = {"detector": args.regime}
    if args.combine:
        spec["combination"] = {"rule": args.combine}
    if args.allocator:
        spec["allocation"] = {"allocator": args.allocator, "params": {k: _coerce(v) for k, v in (p.split("=", 1) for p in (args.alloc_param or []))}}
    elif getattr(args, "alloc_param", None):
        raise SystemExit("--alloc-param needs --allocator")
    if getattr(args, "aum", None):
        spec["execution"] = {"aum": float(args.aum)}
    if args.group:
        spec["evaluation"] = {"group": args.group}
    return spec


def _run(spec, args, config) -> int:
    manager = ExperimentManager(config)
    bundle = _bundle(config, getattr(args, "prices", None))
    run_id, result = manager.run(spec, bundle, tearsheet=args.tearsheet, force=args.force, validate=not args.no_validate)
    if result is None:
        print(f"run {run_id} already recorded for this spec, data and configuration (use --force to rerun)")
        _print_frame(manager.compare([run_id]).reset_index())
        return 0
    m = result.metrics
    print(f"\nrun {run_id}: {m['start']} to {m['end']}")
    print(f"  net Sharpe {m['sharpe']:+.2f}  (gross {m['gross_sharpe']:+.2f})  CAGR {m['cagr']:.1%}  vol {m['ann_vol']:.1%}  max drawdown {m['max_drawdown']:.1%}  turnover {m['ann_turnover']:.1f}x")
    print(f"  deflated Sharpe probability {result.validation['deflated_sharpe_probability']:.2f} ({result.validation['n_trials']} trial(s) in group)")
    from .framework.tearsheet import red_flags
    flags = [f for f in red_flags(result) if f["flag"]]
    print(f"  {len(flags)} red flag(s)" + ("" if not flags else ":"))
    for f in flags:
        print(f"    - {f['rule']}: {f['observed']}")
    if args.tearsheet:
        print(f"  tear sheet: reports/tearsheets/{run_id}/tearsheet.md")
    return 0


def cmd_backtest(args, config) -> int:
    return _run(_spec_from_args(args), args, config)


def cmd_run(args, config) -> int:
    spec = PipelineSpec.from_yaml(args.spec)
    if args.name:
        spec.name = args.name
    if args.group:
        spec.evaluation = {**spec.evaluation, "group": args.group}
    return _run(spec, args, config)


def cmd_leaderboard(args, config) -> int:
    _print_frame(ExperimentManager(config).leaderboard(args.group, args.top, args.by))
    return 0


def cmd_compare(args, config) -> int:
    _print_frame(ExperimentManager(config).compare(args.run_ids).reset_index())
    return 0


def cmd_tearsheet(args, config) -> int:
    manager = ExperimentManager(config)
    spec = manager.spec_of(args.run_id)
    from .framework import Pipeline
    from .framework.tearsheet import make_tearsheet
    result = Pipeline(spec, config, _bundle(config, args.prices)).run()
    path = make_tearsheet(result, config.root / "reports" / "tearsheets" / args.run_id, args.run_id)
    print(path)
    return 0


def cmd_data(args, config) -> int:
    from .framework.dataquality import check_prices, format_report
    prices = load_prices_csv(args.prices) if args.prices else load_default_bundle(config, with_macro=False).prices
    report = check_prices(prices)
    print(format_report(report))
    return 0 if not report["errors"] else 1


def cmd_dashboard(args, config) -> int:
    from .framework.dashboard import build_dashboard
    path = build_dashboard(config, Path(args.out))
    print(path)
    return 0


def cmd_explain(args, config) -> int:
    from .assistant.explain import explain
    print(explain(" ".join(args.term), config, full=args.full))
    return 0


def cmd_demo(args, config) -> int:
    from .framework.demo import run_demo
    return run_demo(config)


def cmd_capacity(args, config) -> int:
    """Net Sharpe against assets under management for a spec (a YAML file) or a one-model strategy, and the AUM at which it halves."""
    from .framework import Pipeline
    spec = PipelineSpec.from_yaml(args.spec) if args.spec else PipelineSpec.from_dict(_spec_from_args(args))
    spec.execution = {**spec.execution, "capacity": [float(g) for g in args.grid] if args.grid else True}
    result = Pipeline(spec, config, _bundle(config, args.prices)).run(validate=False)
    table = result.tables["capacity"].copy()
    table.index = [f"${a:,.0f}" for a in table.index]
    _print_frame(table.reset_index().rename(columns={"index": "AUM"}))
    cap = result.metrics.get("capacity_usd")
    print("\ncapacity (AUM at half the linear-cost Sharpe): " + (f"${cap:,.0f}" if cap == cap else result.metrics.get("capacity_note") or "n/a"))
    return 0


def _param_from_text(text: str):
    """``int:21:504``, ``float:0:1``, ``log:1e-4:1`` or ``cat:a,b,c`` -> a search distribution."""
    from .ops.hpo import Categorical, Float, Int, LogFloat

    kind, _, rest = text.partition(":")
    if kind == "cat":
        return Categorical(*[_coerce(v) for v in rest.split(",")])
    low, _, high = rest.partition(":")
    factory = {"int": Int, "float": Float, "log": LogFloat}.get(kind)
    if factory is None or not low or not high:
        raise SystemExit(f"search space '{text}': use int:LOW:HIGH, float:LOW:HIGH, log:LOW:HIGH or cat:A,B,C")
    cast = int if kind == "int" else float
    return factory(cast(low), cast(high))


def cmd_tune(args, config) -> int:
    """A hyperparameter search over a one-model strategy or a YAML spec. Every trial is a full pipeline run and a counted look at the data; the report deflates the winner."""
    from .ops.hpo import tune_pipeline

    spec = PipelineSpec.from_yaml(args.spec).to_dict() if args.spec else _spec_from_args(args)
    space = {}
    for item in args.space:
        path, _, text = item.partition("=")
        space[path] = _param_from_text(text)
    study = tune_pipeline(spec, _bundle(config, args.prices), config, space, n_trials=args.trials, method=args.method, n_blocks=args.blocks, seed=args.seed)
    frame = study.to_frame().sort_values("value", ascending=False)
    _print_frame(frame.head(args.top).reset_index(drop=True))
    best = study.best
    print(f"\nbest of {study.n_trials} trials: {best.params} (value {best.value:.3f})")
    report = study.selection_report()
    for key in ("best_annual_sharpe", "deflated_sharpe_probability", "pbo", "mean_oos_sharpe_of_is_winner", "romano_wolf_p_best", "survivors_at_5pct"):
        if key in report:
            print(f"  {key}: {report[key]:.3f}")
    return 0


def cmd_forecast(args, config) -> int:
    """Forecast one ticker's price as a distribution with several methods and test each of them on the past: the Forecast tab, in the terminal."""
    import json
    import time

    from .forecast import BASELINE, BLENDS, DEFAULT, METHODS, History, catalog
    from .forecast import evaluate as ev
    from .forecast.base import ForecastError
    from .forecast.report import format_report
    from .forecast.verdict import judge

    if args.list:
        for m in catalog():
            print(f"{m['id']:18s} {m['family']:17s} {m['label']}")
        return 0
    bundle = _bundle(config, args.prices)
    columns = {c.upper(): c for c in bundle.prices.columns}
    if not args.ticker or args.ticker.upper() not in columns:
        print(f"choose a ticker from {', '.join(bundle.prices.columns)}" + (f" ('{args.ticker}' is not in the data)" if args.ticker else ""), file=sys.stderr)
        return 2
    ticker = columns[args.ticker.upper()]
    names = list(METHODS) + list(BLENDS) if args.all else (args.methods or list(DEFAULT))
    unknown = [n for n in names if n not in METHODS and n not in BLENDS]
    if unknown:
        print(f"unknown forecasting method '{unknown[0]}'; choose from {', '.join(list(METHODS) + list(BLENDS))}", file=sys.stderr)
        return 2
    chosen = [n for n in dict.fromkeys(names) if n != BASELINE]
    if not chosen:
        print("choose at least one method besides the random walk, which is always run as the yardstick", file=sys.stderr)
        return 2
    history = History.from_frame(bundle.prices[ticker], None if bundle.high is None else bundle.high.get(ticker), None if bundle.low is None else bundle.low.get(ticker))
    last = [0.0]

    def progress(text: str) -> None:
        if time.time() - last[0] > 15:
            print(text, file=sys.stderr, flush=True)
            last[0] = time.time()

    try:
        evaluation = ev.evaluate(history, chosen, args.horizon, args.effort, args.seed, progress)
        now = ev.forecast_now(history, [BASELINE] + chosen, args.horizon, seed=args.seed, progress=progress)
    except ForecastError as error:
        print(error, file=sys.stderr)
        return 2
    verdict = judge(evaluation, args.horizon)
    asof = str(history.index[-1].date())
    print(format_report(ticker, asof, float(history.close[-1]), args.horizon, evaluation, now, verdict))
    if args.json:
        Path(args.json).write_text(json.dumps({"ticker": ticker, "asof": asof, "horizon": args.horizon, "evaluation": evaluation, "now": now, "verdict": verdict}, indent=1), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0


def cmd_finml(args, config) -> int:
    """The financial machine-learning pipeline on one ticker (see docs/finml.md): events, triple-barrier labels, meta-labelling, purged validation, an untouched holdout and the evidence."""
    import json

    from .finml.pipeline import PipelineError, run_pipeline
    from .webapp.api import App
    from .webapp.payload import clean

    builder = App(config).builder
    bundle, _ = builder.resolve([args.ticker.upper()], None, args.start, args.refresh, None, None)
    close = bundle.prices[args.ticker.upper()].dropna()
    cfg = {"primary": args.primary, "holdout": args.holdout, "cost_bps": args.cost_bps, "n_trials": args.n_trials, "entry_lag": args.entry_lag, "importance": False}
    try:
        r = run_pipeline(close, cfg)
    except PipelineError as error:
        print(f"cannot run: {error}")
        return 2
    print(f"{args.ticker.upper()}: {r['labels']['events']} labelled events ({r['quality']['effective_sample_size']:.0f} effectively independent); purging leak-free: {r['validation']['purging_leak_free']}; meta-model AUC {r['validation']['auc']:.3f}")
    for block in ("development", "holdout"):
        b = r.get(block)
        if not b:
            continue
        label = block if block == "development" else f"holdout {b['window']['start']} to {b['window']['end']}"
        print(f"  {label}: Sharpe primary {b['primary']['sharpe']:.2f}, filtered {b['meta_filter']['sharpe']:.2f} ({b['meta_filter']['taken']}/{b['meta_filter']['signals']} signals), sized {b['meta_sized']['sharpe']:.2f}, random filters {b['random_filter']['sharpe']:.2f}, buy and hold {b['buy_and_hold']['sharpe']:.2f}")
    cp = r["cpcv"]
    print(f"  CPCV: {cp['n_paths']} paths, Sharpe {cp['mean']:.2f} +/- {cp['std'] or 0:.2f}, negative in {cp['prob_negative'] * 100:.0f}%  (a research evaluation, not a prospective test)")
    print(r["verdict"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(clean(r), f, indent=1)
        print(f"wrote {args.json}")
    return 0


def cmd_lab(args, config) -> int:
    """The Alpha, Risk and Portfolio Lab on a basket of tickers (see docs/alphalab.md): ``alpha``, ``risk``, ``portfolio`` or ``trading``."""
    import json

    from .alphalab import studies as st
    from .portfolio import lab as pl
    from .webapp.api import App
    from .webapp.payload import clean
    from .webapp.universe import normalise

    tickers = normalise(args.tickers)
    builder = App(config).builder
    bundle, _ = builder.resolve(tickers, None, args.start, args.refresh, None, None)
    px = bundle.prices[tickers].dropna(how="any")
    try:
        if args.study == "alpha":
            r = st.alpha_study(px, args.signal, args.horizon)
            ic, fit, cal = r["ic"], r["decay"]["fit"], r["calibration"]
            print(f"{r['label']}, {r['horizon']}-day horizon, {len(r['assets'])} assets, {r['first']} to {r['last']}")
            print(f"  IC {ic['mean']:+.4f} (t {ic['t']:.1f}, annual IR {ic['ir_annual']:.2f}, hit rate {ic['hit_rate'] * 100:.0f}%, sign steady in {ic['stability'] * 100:.0f}% of blocks)")
            print("  information half-life: " + (f"{fit['half_life']:.1f} days (90% gone after {fit['periods_to_90pct']:.0f})" if fit.get("half_life") is not None and fit.get("significant") else "not estimable: the first-lag IC is not distinguishable from zero"))
            print(f"  calibration slope {cal['slope']:.2f} +/- {cal['se']:.2f}: {cal['verdict']}")
            b = r["breadth"]
            print(f"  breadth {b['breadth']:.0f} independent bets a year ({b['n_effective']:.1f} of {b['n_assets']} assets x {b['forecasts_per_year']:.0f} horizons x {(1 - b['rho']) * 100:.0f}% new)")
            if r["transfer"]:
                print(f"  transfer coefficient, long only: {r['transfer']['long_only_tc']:.2f}")
        elif args.study == "risk":
            r = st.risk_study(px.pct_change().iloc[1:], args.kind)
            print(f"{r['kind']} factor model, {len(r['assets'])} assets, {r['window']['first']} to {r['window']['last']}: {r['model']['factors']} factors, median R2 {r['model']['median_r2'] * 100:.0f}%")
            print(f"  equal-weight volatility {r['risk']['volatility'] * 100:.1f}% a year: {r['risk']['factor_share'] * 100:.0f}% from factors, {r['risk']['specific_share'] * 100:.0f}% specific")
            for c in r["contributions"]:
                print(f"    {c['factor']:<10} {c['contribution'] * 100:6.2f}%")
            print(f"  bias statistic {r['bias']['latest']:.2f}: {r['bias']['verdict']}")
        elif args.study == "portfolio":
            res = pl.compare(px.pct_change().iloc[1:], args.methods or None, args.lookback, args.step, args.cost_bps, args.cov_method, max_weight=args.max_weight, perturb=args.perturb)
            t = res["table"]
            print(f"{len(t)} methods, {res['config']['assets']} assets, {res['config']['first']} to {res['config']['last']}, {args.cov_method} covariance, cost {args.cost_bps} bp, cap {args.max_weight:.0%}")
            print(f"  {'method':<28}{'Sharpe':>8}{'+-':>6}{'return':>9}{'vol':>8}{'maxDD':>8}{'turn/yr':>9}{'effN':>6}{'fallbacks':>10}")
            for _, x in t.iterrows():
                print(f"  {x['method']:<28}{x['sharpe']:8.2f}{x['sharpe_se']:6.2f}{x['ann_return'] * 100:8.1f}%{x['ann_vol'] * 100:7.1f}%{x['max_drawdown'] * 100:7.1f}%{x['turnover_per_year']:9.1f}{x['effective_n']:6.1f}{int(x['fallbacks']):10d}")
            print("  differences smaller than about two standard errors (+-) are inside the noise")
            r = {"table": t.to_dict("records"), "config": res["config"]}
        else:
            r = st.trading_study(px, args.signal, args.horizon, cost_bps=args.cost_bps)
            print(f"{r['label']}: {r['days']} days; where the paper alpha goes (realised Sharpe):")
            for x in r["waterfall"]:
                print(f"  {x['index']:<20}{x['sharpe']:7.2f}  ({x['lost_sharpe']:+.2f})")
            for x in r["policies"]:
                print(f"  policy {x['index']:<10} net Sharpe " + ("never traded" if x["turnover_per_year"] == 0 else f"{x['sharpe']:.2f}") + f", turnover {x['turnover_per_year']:.1f} a year")
    except (st.StudyError, pl.LabError, ValueError) as error:
        print(f"cannot run: {error}")
        return 2
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(clean(r), f, indent=1)
        print(f"wrote {args.json}")
    return 0


def cmd_signals(args, config) -> int:
    """The signal book in the terminal: what is followed, a run of every follow (appended to the same ledger the Signals tab reads), and the snapshots issued."""
    import json

    from .webapp.api import ApiError, App
    from .webapp.payload import clean

    api = App(config).signals
    try:
        if args.action == "list":
            view = api.view()
            if not view["follows"]:
                print("nothing is followed yet: quant signals follow --market equity --name \"My ETFs\" --assets SPY QQQ TLT")
            for f in view["follows"]:
                print(f"{f['id']}  {f['market']:8s} {f['name']:30s} {len(f['rules'])} rules, {f['snapshots']} snapshots")
            return 0
        if args.action == "follow":
            key = {"equity": "tickers", "futures": "roots", "options": "underlyings"}.get(args.market)
            cfg = {key: args.assets} if key and args.assets else {}
            if args.market == "futures":
                cfg["data"] = args.data
            made = api.follow({"name": args.name or "", "market": args.market, "config": cfg, "rules": args.rules})["follow"]
            print(f"following {made['name']} ({made['market']}, {len(made['rules'])} rules): id {made['id']}")
            return 0
        if args.action == "unfollow":
            api.unfollow({"id": args.id or ""})
            print("removed; the snapshots already issued stay in the ledger")
            return 0
        if args.action == "history":
            for s in api.history({"id": args.id or ""})["snapshots"]:
                print(f"{s['as_of']}  issued {s['issued']}  long {s['long']:3d}  short {s['short']:3d}  flat {s['flat']:3d}" + ("  stale" if s["stale"] else "") + ("  simulated" if s["simulated"] else ""))
            return 0
        result = api.run_now([args.id] if args.id else None, args.refresh, lambda text: print(text, file=sys.stderr, flush=True))
    except ApiError as error:
        print(error, file=sys.stderr)
        return 2
    for e in result["follows"]:
        f = e["follow"]
        print(f"\n{f['name']} ({f['market']})")
        if e["error"]:
            print(f"  could not be read: {e['error']}")
            continue
        snap = e["snapshot"]
        print(f"  data to {snap['as_of']} ({snap['source']}), snapshot {e['snapshots']}")
        for problem in snap["data"]["problems"]:
            print(f"  ! {problem}")
        for c in e["consensus"]:
            print(f"  {c['asset']:12s} {c['view']:14s} long {c['long']:2d}  short {c['short']:2d}  no view {c['flat']:2d}")
        for c in e["changes"]:
            print(f"  changed: {c['asset']} {c['label']}: {c['from']} -> {c['to']}")
        rec = e["record"]
        if rec and rec["overall"]:
            for h, v in rec["overall"].items():
                print(f"  record at {h} day(s): {v['n']} signals, {v['hit_rate'] * 100:.0f}% right, average {v['mean'] * 100:+.2f}% against {v['baseline'] * 100:+.2f}% for always long")
        elif rec is not None:
            print("  record: no signal is old enough to score yet" + (f" ({rec['late']} snapshot(s) read on old data are left out)" if rec["late"] else ""))
        paper = e.get("paper")
        if paper and paper["stats"]:
            st = paper["stats"]
            print(f"  paper portfolio: {st['total_return'] * 100:+.2f}% over {paper['days']} day(s) after costs, against {st['baseline_return'] * 100:+.2f}% for holding them equally; worst fall {st['max_drawdown'] * 100:.2f}%")
        for t in (paper or {}).get("trades", []):
            print(f"  paper trade: {'buy' if t['change'] > 0 else 'sell'} {t['asset']} {abs(t['amount']):,.0f} (weight {t['from'] * 100:.0f}% -> {t['to'] * 100:.0f}%)")
    if args.json:
        Path(args.json).write_text(json.dumps(clean(result), indent=1), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0


def cmd_replicate(args, config) -> int:
    """Run the replication benchmarks: the platform's implementations of published methods against the publications (see ``validation.replication``). Exit status 1 if one does not hold."""
    import json

    from .validation import replication

    rows = replication.run_all(tuple(args.only) if args.only else None)
    if not rows:
        print("no benchmark matches: " + ", ".join(args.only))
        return 2
    print(replication.format_table(rows))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, indent=1)
    return 0 if all(r["passed"] for r in rows) else 1


def cmd_scenarios(args, config) -> int:
    """Make scenarios of a portfolio's returns with several generators and score each against the history: the Scenarios tab, in the terminal."""
    import json
    import time

    from .scenarios import report
    from .webapp.payload import clean

    if args.list:
        for g in report.catalog():
            print(f"{g['id']:12s} {g['family']:18s} {g['label']}")
        return 0
    bundle = _bundle(config, args.prices)
    columns = {c.upper(): c for c in bundle.prices.columns}
    wanted = args.tickers or list(bundle.prices.columns)[:4]
    missing = [t for t in wanted if t.upper() not in columns]
    if missing:
        print(f"choose tickers from {', '.join(bundle.prices.columns)} ('{missing[0]}' is not in the data)", file=sys.stderr)
        return 2
    tickers = [columns[t.upper()] for t in wanted]
    names = [g["id"] for g in report.catalog()] if args.generators == ["all"] else (args.generators or list(report.DEFAULT))
    returns = bundle.prices[tickers].pct_change().dropna()
    last = [0.0]

    def progress(text: str) -> None:
        if time.time() - last[0] > 10:
            print(text, file=sys.stderr, flush=True)
            last[0] = time.time()

    from .benchmarks import policy as bench_policy
    from .benchmarks import runners as bench_runners
    from .mllab import gate as bench_gate

    learned = [x for x in dict.fromkeys(names) if x in bench_runners.SCENARIO_CANDIDATES]
    mode = getattr(args, "research_mode", "formal")
    status = None
    try:
        if learned and mode == "exploratory":
            bench_policy.research_mode({"research_mode": mode})                       # refused under QUANT_BENCHMARK_GATE=enforce
            status = bench_policy.exploratory_status("scenario.generative")
        result = report.run(returns, names, args.n, args.horizon, args.seed, progress)
        if learned and status is None:                                                # formal (default): the learned generators are benchmarked on held-out windows (policy scenario.generative); a failure is printed, not hidden
            status = {c: bench_policy.finalise_inline(bench_gate.app_root(), ev, "cli scenarios") for c, ev in zip(learned, bench_runners.scenario_evidence(returns, learned, args.horizon, min(args.n, 200), args.seed, source="platform"))}
    except report.ScenarioError as error:
        print(error, file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"benchmark policy scenario.generative: {error}", file=sys.stderr)
        return 2
    if status:
        for key, st in ({"learned generators": status} if "validation_status" in status else status).items():
            print(f"[{key}] validation status: {st['validation_status']}: {st['label']}", file=sys.stderr)
    ok = [g for g in result["generators"] if not g["error"]]
    print(f"{len(tickers)} tickers ({', '.join(tickers)}), {result['days']} days {result['first']} to {result['last']}: {result['n']} scenarios of {result['horizon']} days from each generator\n")
    keys = [m["id"] for m in result["metrics"] if any(g["quality"].get(m["id"]) is not None for g in ok)]
    print(f"{'generator':22s} {'time':>6s} " + " ".join(f"{m['label'][:11]:>11s}" for m in result["metrics"] if m["id"] in keys))
    for g in ok:
        print(f"{g['label']:22s} {g['seconds']:5.1f}s " + " ".join(f"{('!' if g['flags'][k] == 'far' else ' ')}{g['quality'][k]:10.2f}" for k in keys))
    print("perfect copy:           " + " ".join(f"{m['target']:11.1f}" for m in result["metrics"] if m["id"] in keys) + "   (! = further than a rule of thumb allows)")
    for g in result["generators"]:
        if g["error"]:
            print(f"\n{g['label']} did not run: {g['error']}")
    h = result["history"]
    print(f"\nthe portfolio's return over {result['horizon']} days (equal weights): 5th percentile / median / 95th percentile, and the 95% expected shortfall")
    for g in ok:
        t = g["terminal"]
        print(f"{g['label']:22s} {t['quantiles'][1] * 100:7.2f}% {t['quantiles'][3] * 100:7.2f}% {t['quantiles'][5] * 100:7.2f}%   ES {t['es5'] * 100:6.2f}%")
    print(f"{'the history':22s} {h['quantiles'][1] * 100:7.2f}% {h['quantiles'][3] * 100:7.2f}% {h['quantiles'][5] * 100:7.2f}%   ES {h['es5'] * 100:6.2f}%")
    for note in result["notes"]:
        if "could not make scenarios" not in note:
            print(f"\n{note}")
    if args.json:
        Path(args.json).write_text(json.dumps(clean(result), indent=1), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0


def cmd_curve(args, config) -> int:
    """A yield curve: fit a Nelson-Siegel or Svensson curve to yields (the Rates tab's first view), or follow the factors of a history of curves (its second), from the same functions."""
    import json
    from pathlib import Path

    from .assets import rates
    from .webapp.payload import clean

    try:
        if args.action == "fit":
            if args.file:
                text = Path(args.file).read_text()
                tau, y = rates.parse_curve_text(text)
            elif args.maturities and args.yields and len(args.maturities) == len(args.yields):
                tau, y = [rates.parse_tenor(m) for m in args.maturities], [float(v) for v in args.yields]
            else:
                print("give --file with a maturity and a yield on each line, or --maturities and --yields of the same length (--maturities 3M 2Y 10Y --yields 5.1 4.3 4.2)")
                return 2
            rep = rates.curve_report(tau, y, args.model, args.lam, args.kind, percent=args.unit == "percent")
            print(f"{rep['model'].replace('_', '-')} curve through {len(rep['fit']['points'])} points: it misses the yields by {rep['fit']['rmse_bp']:.1f} basis points on average (largest {rep['fit']['max_abs_bp']:.1f})")
            for x in rep["shape"]:
                print(f"  {x['name']:24s} {'' if x['value'] is None else format(x['value'], '.3f'):>8s}  {x['text']}")
            print("  maturity   zero      forward   discount")
            for k in rep["key_rates"]:
                print(f"  {k['maturity']:7.2f}   {k['zero']:6.3f}%   {k['forward']:6.3f}%   {k['discount']:.4f}")
            for w in rep["warnings"]:
                print("WARNING:", w)
            for n in rep["notes"]:
                print("note:", n)
            out = rep
        else:
            if args.panel:
                panel = rates.parse_panel_text(Path(args.panel).read_text(), percent=args.unit == "percent")
            else:
                panel = rates.synthetic_curve_panel(n_days=1500, seed=args.seed)
                print("No --panel given: using the simulated history (Nelson-Siegel factors moving as a VAR(1)); it says nothing about real rates.")
            rep = rates.dynamic_report(panel, args.lam or 0.5, args.horizon, args.test_days, args.step)
            lat = rep["latest"]
            print(f"{rep['days']} days to {lat['date']}, decay {rep['lambda']}/year, the curve is fitted every day with an average miss of {rep['fit_rmse_bp']:.1f} bp")
            print(f"latest factors: level {lat['factors']['level']:.2f}%  slope {lat['factors']['slope']:.2f}%  curvature {lat['factors']['curvature']:.2f}%   in {rep['horizon']} days: "
                  f"{lat['forecast_factors']['level']:.2f}% {lat['forecast_factors']['slope']:.2f}% {lat['forecast_factors']['curvature']:.2f}%")
            for p_ in rep["persistence"]:
                print(f"  {p_['factor']:10s} autocorrelation {p_['ar1']:.4f}  mean {p_['mean']:.2f}%  sd {p_['std']:.2f}%")
            wf = rep["walk_forward"]
            if wf:
                print(f"walk-forward at {wf['origins']} dates ({wf['first']} to {wf['last']}), {wf['horizon']} days ahead: factor forecast misses by {wf['rmse_bp']['dynamic_ns']:.1f} bp, the random walk by "
                      f"{wf['rmse_bp']['random_walk']:.1f} bp; the forecast was closer on {wf['better_share'] * 100:.0f}% of the dates")
            out = rep
    except (ValueError, OSError) as error:
        print(f"error: {error}")
        return 2
    if args.json:
        Path(args.json).write_text(json.dumps(clean(out), indent=2))
        print("written", args.json)
    return 0


def cmd_models(args, config) -> int:
    """Option-pricing models on a chain: fit them, price a product under each, cost a hedge. The Options tab's three model views, in the terminal, from the same functions."""
    import json
    import sys as _sys

    from .assets import option_models as om
    from .assets import options_analytics as oa
    from .webapp.payload import clean

    if args.action == "list":
        for m in om.plan()["models"]:
            print(f"{m['id']:8s} {m['label']:32s} {', '.join(p['name'] for p in m['params'])}")
        print("products: " + ", ".join(om.PRODUCTS) + "   barriers: " + ", ".join(om.BARRIERS))
        return 0
    try:
        if args.chain:
            from .derivatives.synthetic import load_option_csv

            name, simulated = Path(args.chain).stem, False
            try:
                chain = oa.prepare_chain(load_option_csv(args.chain, underlying=name, default_rate=oa.DEFAULT_RATE if args.rate is None else args.rate, default_dividend=0.0 if args.dividend is None else args.dividend))
            except (ValueError, OSError) as error:
                raise ValueError(f"{args.chain}: {error}") from None
        else:
            bundle = _bundle(config, args.prices)
            columns = {c.upper(): c for c in bundle.prices.columns}
            if not args.underlying or args.underlying.upper() not in columns:
                print(f"choose an underlying from {', '.join(bundle.prices.columns)}, or a chain file with --chain" + (f" ('{args.underlying}' is not in the data)" if args.underlying else ""), file=_sys.stderr)
                return 2
            name, simulated = columns[args.underlying.upper()], True
            volume = bundle.volume[name] if bundle.volume is not None and name in bundle.volume.columns else None
            chain = oa.simulated_chain(name, bundle.prices[name], volume, args.rate, args.dividend, args.premium)[0]
        ids = om.check_models(args.models or None)
        settings = {"max_expiries": int(om.check_range("max_expiries", args.max_expiries, *om.LIMITS["max_expiries"])), "min_dte": int(om.check_range("min_dte", args.min_dte, *om.LIMITS["min_dte"])),
                    "window": float(om.check_range("window", args.window, *om.LIMITS["window"]))}

        def progress(text: str) -> None:
            print(text, file=_sys.stderr, flush=True)

        if args.action == "hedge":
            spec = om.product_spec(chain, "vanilla", expiry=args.expiry, dte=args.dte, strike_pct=args.strike, call=None if args.right is None else args.right == "call")
            inputs = om.hedge_inputs(chain, spec, args.vol, args.cost_bp, args.steps, args.risk_aversion, args.paths or om.DEFAULTS["hedge_paths"], args.seed)
            data, warnings, notes = om.hedge_report(name, spec, inputs, progress)
            text = om.format_hedge(data, warnings)
        else:
            quotes = om.select_quotes(chain, **settings)
            spec = (om.product_spec(chain, args.product, expiry=args.expiry, dte=args.dte, strike_pct=args.strike, call=None if args.right is None else args.right == "call", barrier_kind=args.barrier_kind,
                                    barrier_pct=args.barrier, fixings=args.fixings, paths=args.paths or om.DEFAULTS["paths"], seed=args.seed) if args.action == "price" else None)
            results, failed = om.FitCache().calibrate(quotes, ids, None, progress)
            if not results:
                print("no model could be fitted to this chain: " + "; ".join(f"{m}: {why}" for m, why in failed.items()), file=_sys.stderr)
                return 2
            if args.action == "fit":
                data, warnings, notes = om.fit_report(name, quotes, results, failed, settings, simulated)
                text = om.format_fit(data, warnings)
            else:
                data, warnings, notes = om.price_report(name, chain, spec, quotes, results, failed, simulated, progress)
                text = om.format_price(data, warnings)
    except (ValueError, OSError) as error:
        print(error, file=_sys.stderr)
        return 2
    print(text)
    if args.notes:
        print("\nHow this was made:\n" + "\n".join(f"  - {n}" for n in notes))
    if args.json:
        Path(args.json).write_text(json.dumps(clean({"data": data, "warnings": warnings, "notes": notes}), indent=1), encoding="utf-8")
        print(f"\nwritten to {args.json}")
    return 0


def cmd_benchmark(args, config) -> int:
    from .ops.profiling import benchmark_models

    table = benchmark_models(_bundle(config, args.prices), names=args.models, repeats=args.repeats)
    _print_frame(table.reset_index() if table.index.name else table)
    if args.csv:
        table.to_csv(args.csv)
        print(f"written to {args.csv}")
    return 0


def cmd_registry(args, config) -> int:
    from .ops.store import ModelRegistry

    registry = ModelRegistry(config.root / "data" / "registry" / "models.db")
    if args.action == "list":
        table = registry.versions(args.name)
        print("no registered models" if table.empty else table.to_string(index=False))
    elif args.action == "register-run":
        if not args.run_id:
            raise SystemExit("register-run needs --run-id")
        version = registry.register_run(ExperimentManager(config), args.run_id, name=args.name)
        print(f"registered version {version}")
    elif args.action == "promote":
        if not (args.name and args.version and args.stage):
            raise SystemExit("promote needs --name, --version and --stage")
        try:
            registry.promote(args.name, args.version, args.stage)
        except PermissionError as exc:                                                       # a benchmark-policy refusal (S14.0.27 amended): a clear reason, a non-zero exit
            raise SystemExit(f"promotion refused: {exc}") from exc
        print(f"{args.name} v{args.version} -> {args.stage}")
    elif args.action == "lineage":
        if not args.name:
            raise SystemExit("lineage needs --name")
        print(pd.DataFrame(registry.lineage(args.name, args.version)).to_string(index=False))
    return 0


def cmd_docs(args, config) -> int:
    from .framework.docs import build_docs
    for path in build_docs(config):
        print(path.relative_to(config.root))
    return 0


def cmd_sql(args, config) -> int:
    from .research_db.__main__ import main as sql_main
    return sql_main([args.sql, "--db", args.db])


def cmd_serve(args, config) -> int:
    from .webapp.server import serve
    return serve(config, args.host, args.port, not args.no_browser)


def cmd_massive_test(args, config) -> int:
    """Check MASSIVE_API_KEY with one request; with --probe, ask once per dataset what the plan includes (about fifteen requests). The key is never printed."""
    from .marketdata.massive import MassiveProvider
    from .marketdata.models import MarketDataError
    from .marketdata.prices import MassivePrices
    from .marketdata.service import MarketDataService

    svc = MarketDataService(config.root)
    out = MassivePrices(svc).test(args.symbol, kind=args.kind)
    print(("OK: " if out["ok"] else "FAILED: ") + out["message"])
    if args.probe and out["ok"]:
        try:
            caps = MassiveProvider.probe(svc.provider)
        except MarketDataError as exc:
            print("FAILED: " + str(exc))
            return 1
        for c in caps:
            print(f"  {c.asset_class:8s} {c.dataset:15s} {c.status:12s} {c.detail[:70]}")
    return 0 if out["ok"] else 1


def cmd_market_sync(args, config) -> int:
    """Bring stored Massive bars up to date, incrementally."""
    from .marketdata.models import MarketDataError
    from .marketdata.service import MarketDataService

    svc = MarketDataService(config.root)
    code = 0
    for sym in args.symbols:
        try:
            r = svc.sync_bars(sym, args.asset_class, args.start, adjusted=not args.unadjusted, progress=print, force=args.force)
            print(f"{sym}: " + ("up to date" if r["skipped"] else f"+{r['added']} rows, {r['revised']} revised") + "".join(f"\n  warning: {w}" for w in r.get("warnings", [])))
        except MarketDataError as exc:
            print(f"{sym}: FAILED {exc}")
            code = 1
    return code


def cmd_crypto_record(args, config) -> int:
    """Sample public order books, funding, open interest and Deribit's dated futures into data/user/crypto_history (read-only requests)."""
    import time

    from .assets.crypto_store import CryptoStore, StoreConfig, record_once
    from .assets.free_data.http import Http

    store = CryptoStore(config.root, StoreConfig(depth=args.depth, min_interval_s=args.interval, retention_days=args.retention_days, max_bytes=int(args.max_gb * 1e9)))
    http = Http()
    for i in range(args.passes):
        rep = record_once(http, store, args.coin.upper())
        print(f"pass {i + 1}/{args.passes}: books {rep['books']} failed {rep['failed']}")
        store.prune()
        if i + 1 < args.passes:
            time.sleep(args.interval)
    return 0


def cmd_market_migrate(args, config) -> int:
    """Import the earlier iTick downloads into the normalised store (read only; repeating it imports nothing twice)."""
    from .marketdata import legacy

    out = legacy.migrate(config.root)
    print(out["counts"], "integrity ok" if out["integrity"]["ok"] else out["integrity"])
    for f in out["files"]:
        print("  ", f["status"], f["file"])
    return 0 if out["integrity"]["ok"] else 1


def cmd_algo(args, config) -> int:
    """Execution algorithms: list them, run an order through the simulator, trace the cost-risk frontier, work a basket, or run a high-frequency simulation."""
    from .algo import catalog, factory

    if args.action == "list":
        _print_frame(catalog.table())
        print("\nalgorithms (quant algo run --algos ...):", ", ".join(sorted(factory.ALL_ALGORITHMS)))
        print("tactics to wrap them in, as tactic+algorithm:", ", ".join(sorted(factory.TACTICS)), "| styles:", "aggressive, working, passive", "| scenarios: normal, trend_up, trend_down, mean_reverting, crisis")
        return 0
    market = dict(side=args.side, shares=args.shares, adv=args.adv, sigma=args.sigma, price=args.price, spread_bps=args.spread_bps, intervals=args.intervals)
    if args.action == "run":
        out = factory.run_order(args.algos, style=args.style, scenario=args.scenario, paths=args.paths, seed=args.seed, target_bps=args.target_bps, max_participation=args.max_participation, **market)
        o = out["order"]
        print(f"{o['side']} {o['shares']:,.0f} shares (${o['value'] / 1e6:,.1f}M, {100 * o['participation']:.1f}% of a day's volume) | {out['style']['name']} orders | {out['scenario']['name']}: {out['scenario']['description']}")
        keep = ["algo", "shortfall_bps", "std_bps", "p05_bps", "p95_bps", "spread_bps", "temporary_bps", "permanent_bps", "timing_bps", "participation", "price_improvement"] + (["prob_beat_target"] if args.target_bps is not None else [])
        _print_frame(pd.DataFrame(out["rows"])[keep].set_index("algo"), "{:.2f}")
        print("\nshortfall_bps is the cost against the arrival price (lower is better); std_bps its spread across simulated days; the *_bps columns split the average into its parts")
        if args.schedule:
            sched = pd.DataFrame(out["schedules"]) * 100.0
            sched.insert(0, "market volume %", pd.Series(out["volume_profile"]) * 100.0)
            print("\nshare of the order traded in each interval, %:")
            _print_frame(sched, "{:.1f}")
        return 0
    if args.action == "frontier":
        out = factory.efficient_frontier(**market)
        _print_frame(pd.DataFrame(out["frontier"]).set_index("risk_aversion"), "{:.3f}")
        print(f"\nVWAP: cost {out['vwap']['cost_bps']:.2f} bps, risk {out['vwap']['risk_bps']:.1f} bps | TWAP: cost {out['twap']['cost_bps']:.2f} bps, risk {out['twap']['risk_bps']:.1f} bps")
        return 0
    if args.action == "basket":
        from .algo import basket as bk

        b = bk.random_basket(args.size, seed=args.seed)
        ra = args.risk_aversion
        joint, alone = bk.basket_cost_risk(b, bk.basket_schedule(b, ra, exact=True)), bk.basket_cost_risk(b, bk.independent_schedule(b, ra, exact=True))
        print(f"basket of {b.size} names, ${b.gross / 1e6:,.1f}M gross, net exposure ${b.exposure.sum() / 1e6:,.2f}M, risk aversion {ra:g}")
        _print_frame(pd.DataFrame({"joint": joint, "stock by stock": alone}).T[["cost_bps", "risk_bps"]].assign(objective=lambda f: f["cost_bps"] + ra * f["risk_bps"] ** 2), "{:.2f}")
        m = bk.minimum_trading_risk_quantity(b, share=0.5)
        print(f"\nminimum trading risk quantity at 50%: remaining risk ${m['residual_risk']:,.0f} (proportional execution leaves ${m['naive_risk']:,.0f}; the whole list ${m['original_risk']:,.0f})")
        t = bk.maximum_trading_opportunity(b, available=b.quantity * (b.side > 0))
        print(f"maximum trading opportunity with only the buys on offer: {100 * t['share_of_list']:.0f}% of the list's value can go before the remaining list is riskier ({'binding' if t['binding'] else 'not binding'})")
        pb = bk.program_block(b, block_threshold=args.block_threshold)
        print(f"program-block: block {pb['block'] or 'none'}, program {len(pb['program'])} names; dark-safe {pb['dark'] or 'none'}")
        return 0
    if args.action == "limit":
        from .algo import limit_orders as lo

        model = lo.LimitOrderModel(shares=args.shares, intervals=args.limit_intervals, half_spread_bps=args.half_spread_bps, impact_bps=args.impact_bps, drift_bps=args.drift_bps,
                                   adverse_selection_bps=args.adverse_bps, fill_first=args.fill_first, fill_decay=args.fill_decay, risk_bps=args.risk_bps, units=args.units)
        sol = lo.solve(model)
        rows = {}
        for name, policy in (("optimal mix", sol.policy), ("all market now", lo.all_market_policy(model)), ("equal market slices", lo.twap_market_policy(model)), ("limit orders, market at the end", lo.limit_then_market_policy(model))):
            sim = lo.simulate(model, policy, paths=args.paths, seed=args.seed)
            rows[name] = {"expected cost (bps)": lo.evaluate(model, policy), "simulated (bps)": sim["cost_bps"], "std (bps)": sim["std_bps"], "share by limit order": sim["limit_share"]}
        print(f"buy {model.shares:,.0f} shares in {model.intervals} intervals: half-spread {model.half_spread_bps:g} bps, impact {model.impact_bps:g} bps for the whole order, drift {model.drift_bps:g} bps an interval, adverse selection {model.adverse_selection_bps:g} bps, "
              f"a posted unit fills with probability {model.fill_first:g} and each further unit with {model.fill_decay:g} times that")
        _print_frame(pd.DataFrame(rows).T, "{:.2f}")
        print("\nwhat the optimal mix does in the first interval, by how much of the order is still to buy (units of the order):")
        plan = pd.DataFrame({f"{100 * share:.0f}% left": {"market": int(sol.policy.market[0, int(round(share * model.units))]), "limit": int(sol.policy.limit[0, int(round(share * model.units))])} for share in (1.0, 0.75, 0.5, 0.25)}).T
        _print_frame(plan, "{:.0f}")
        print(f"\n({model.units} units = the whole order; the cost includes the drift and risk charge while shares wait. A stylised model: it shows which way each force pushes, not what an order on a real stock will cost)")
        return 0
    if args.action == "route":
        import numpy as np

        from .algo import routing as rt

        venues = rt.example_venues()
        _print_frame(pd.DataFrame({v.name: {"P(fills anything)": v.first, "decay per lot": v.decay} for v in venues}).T, "{:.4f}")
        table = {}
        for policy in rt.POLICIES:
            runs = [rt.simulate_routing(venues, rounds=args.rounds, shares=args.lots, policy=policy, seed=args.seed + k) for k in range(5)]
            table[policy] = {"expected fill rate, last third": float(np.mean([r["expected_fill_rate_last_third"] for r in runs])), "realised, all rounds": float(np.mean([r["fill_rate"] for r in runs]))}
        print(f"\nrouting {args.lots} lots a round for {args.rounds} rounds (5 simulated runs each); the fill rate is the share of the lots sent that were filled")
        _print_frame(pd.DataFrame(table).T, "{:.3f}")
        print("\nthe learning router sees only min(sent, hidden liquidity) at each venue; the oracle knows the true distributions; 'best first-unit probability' sends everything to the venue most likely to fill anything")
        return 0
    if args.action == "hft":
        from .algo import blackbox as bb, hft

        if args.sim == "pairs":
            r = bb.simulate_pair_trading(seed=args.seed)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k not in ("daily_bps", "position", "spread")})
        elif args.sim == "etf":
            _print_frame(bb.latency_table(seed=args.seed), "{:.2f}")
        elif args.sim == "rebate":
            _print_frame(hft.pressure_table(seed=args.seed), "{:.2f}")
        else:
            _print_frame(hft.auto_market_making(seed=args.seed), "{:.2f}")
        print("\nthese are research simulators on stylised markets: they size an edge against costs and delay, they do not show that one exists")
        return 0
    return 1


def _mix(args, bundle) -> pd.Series:
    """The portfolio the cash-flow commands work on: ``--mix SPY=0.6,IEF=0.4`` or an equal weight of ``--tickers`` (default: the first few assets of the bundle)."""
    if args.mix:
        pairs = [item.split("=") for item in args.mix.split(",")]
        w = pd.Series({k.strip(): float(v) for k, v in pairs})
    else:
        names = args.tickers or list(bundle.assets)[:6]
        w = pd.Series(1.0 / len(names), index=names)
    missing = [t for t in w.index if t not in bundle.assets]
    if missing:
        raise SystemExit(f"not in the data: {missing}; available: {list(bundle.assets)}")
    return w / w.sum()


def cmd_cashflow(args, config) -> int:
    """Cash-flow strategies: deposits, withdrawals and dividends handled under each policy, payments out of a portfolio, the cost of a redemption, and liability-driven investing."""
    from .cashflow import flows as cf, liabilities, redemption, simulate, spending

    bundle = _bundle(config, args.prices)
    w = _mix(args, bundle)
    prices = bundle.prices[list(w.index)].dropna()
    if args.action == "simulate":
        flows = cf.flow_schedule(prices.index, deposit=args.deposit, withdraw=args.withdraw, growth=args.growth)
        rows = {}
        for policy in args.policies or ['pro_rata', 'correct_drift', 'rebalance', 'cash']:
            kind = "inflow_policy" if args.deposit >= args.withdraw else "outflow_policy"
            r = simulate.simulate_cashflows(prices, w, flows, initial=args.initial, rebalance=args.rebalance, dividend_yield=args.dividend_yield or None, dividend_policy=args.dividend_policy,
                                            cost_bps=args.cost_bps, dca_months=args.dca_months, **{kind: policy})
            s = r.summary
            rows[policy] = {"final_value": s["final_value"], "profit": s["profit"], "irr": s["irr"], "twr_annual": s["twr_annual"], "turnover": s["turnover"], "costs": s["costs"], "mean_deviation": s["mean_deviation"]}
        print(f"mix { {k: round(float(v), 3) for k, v in w.items()} } | {prices.index[0].date()} to {prices.index[-1].date()} | start ${args.initial:,.0f}, deposit ${args.deposit:,.0f} and withdraw ${args.withdraw:,.0f} a month, rebalance {args.rebalance}")
        _print_frame(pd.DataFrame(rows).T, "{:,.4f}")
        print("\nirr is the money-weighted return (what the investor earned on their dollars), twr_annual the time-weighted one (what the portfolio earned); mean_deviation is the average distance from the target mix")
        return 0
    if args.action == "spending":
        r = (prices.pct_change().dropna() @ w).to_numpy()
        rows = {}
        for rule in args.rules:
            o = spending.simulate_spending(r, rule=rule, initial=args.initial, rate=args.rate, years=args.years, paths=args.paths, inflation=args.inflation, seed=args.seed)
            rows[rule] = {"ruin_probability": o["ruin_probability"], "spending_cut_probability": o["spending_cut_probability"], "mean_real_spending": o["mean_real_spending"],
                          "median_final_real_wealth": o["final_real_wealth"][0.5], "p05_final_real_wealth": o["final_real_wealth"][0.05]}
        print(f"{args.years} years of spending {100 * args.rate:.1f}% of ${args.initial:,.0f} (inflation {100 * args.inflation:.1f}%), {args.paths} paths resampled from {len(r)} days of the mix")
        _print_frame(pd.DataFrame(rows).T, "{:,.3f}")
        safe = spending.sustainable_rate(r, target_ruin=args.target_ruin, rule="fixed_real", initial=args.initial, years=args.years, paths=args.paths, inflation=args.inflation, seed=args.seed)
        print(f"\nthe highest starting rate of a fixed real withdrawal whose chance of running out stays under {100 * args.target_ruin:.0f}%: {100 * safe:.2f}%")
        return 0
    if args.action == "redeem":
        dollars = (bundle.prices[list(w.index)] * bundle.volume[list(w.index)]).tail(60).median() if bundle.volume is not None else pd.Series(1e8, index=w.index)
        sigma = bundle.returns[list(w.index)].tail(252).std()
        table = redemption.compare_redemption_policies(w, args.aum, args.redemption, dollars, sigma, policies=args.policies or ('pro_rata', 'liquid'))
        print(f"a redemption of {100 * args.redemption:.1f}% of ${args.aum / 1e6:,.0f}M, sold at {100 * 0.1:.0f}% of each asset's dollar volume")
        _print_frame(table, "{:,.2f}")
        return 0
    if args.action == "ldi":
        if "DGS10" not in bundle.macro.columns:
            raise SystemExit("the ldi action needs the 10-year yield (DGS10) in the data's macro frame")
        hedge, seeking = args.hedge or [a for a in ("TLT", "IEF") if a in bundle.assets][:1], args.seeking or [a for a in ("SPY", "EFA") if a in bundle.assets][:2]
        if not hedge or not seeking:
            raise SystemExit("name the bond ETF(s) to hedge with (--hedge) and the return-seeking ones (--seeking)")
        liab = liabilities.Liability.level(100.0, args.liability_years)
        rows = {}
        for label, ratio in (("unhedged", 0.0), ("glide path", "glide"), ("fully hedged", 1.0)):
            o = liabilities.simulate_ldi(bundle.prices, bundle.macro["DGS10"], liab, hedge, seeking, initial_funding_ratio=args.funding_ratio, hedge_ratio=ratio, pay=False)
            rows[label] = o["summary"]
        print(f"a plan owing 100 a year for {args.liability_years} years, funded at {100 * args.funding_ratio:.0f}%; hedge with {hedge}, seek with {seeking}")
        _print_frame(pd.DataFrame(rows).T, "{:.3f}")
        return 0
    return 1


def cmd_new_strategy(args, config) -> int:
    from .strategies.user import new_strategy
    try:
        path = new_strategy(config.root, args.name)
    except (ValueError, FileExistsError) as error:
        print(error)
        return 1
    print(f"wrote {path}\nedit `score`, then:  quant backtest --model {args.name} --tearsheet   (or pick it in `quant serve`)")
    return 0


def cmd_ask(args, config) -> int:
    """Ask the research database a recognised question (templates) or, with --llm, let a model write the SQL (read-only, validated like any other statement)."""
    from .assistant.sqlguard import Refused, ResearchAssistant, SQLBackend
    db = config.root / "data" / "processed" / "research.db"
    if not db.exists():
        print(f"{db} does not exist yet: build it with `python -m experiments.stage29_research_db`")
        return 1
    backend = SQLBackend(args.llm) if args.llm else None
    try:
        answer = ResearchAssistant(db, backend).ask(" ".join(args.question))
    except Refused as refusal:
        print(f"I will not guess. {refusal}")
        return 1
    except ImportError as error:
        print(f"--llm needs the optional `anthropic` package and an API key ({error})")
        return 1
    print(f"-- {answer.backend}\n-- {answer.sql}  {answer.params if answer.params else ''}")
    _print_frame(answer.rows)
    return 0


def cmd_causal(args, config) -> int:
    """The causal estimators against simulated worlds with a known effect."""
    from .causal.check import recovery_table
    _print_frame(recovery_table(args.n, args.seed), "{:.3f}")
    return 0


def cmd_sweep(args, config) -> int:
    """Run a grid of variations of one specification in parallel; every variant counts as a trial for the deflated Sharpe ratio."""
    from .framework.experiments import expand_grid
    base = PipelineSpec.from_yaml(args.spec).to_dict() if args.spec else _spec_from_args(args)
    grid = {}
    for item in args.grid:
        key, _, values = item.partition("=")
        grid[key] = [_coerce(v) for v in values.split(",")]
    variants = expand_grid(base, grid)
    group = args.group or f"{base.get('name', 'sweep')}_sweep"
    for v in variants:
        v["evaluation"] = {**(v.get("evaluation") or {}), "group": group}
        if args.no_validate:
            v["evaluation"]["causality"] = False
    manager = ExperimentManager(config)
    ids = manager.sweep(variants, _bundle(config, args.prices), validate=not args.no_validate, backend=args.backend, n_jobs=args.jobs, force=args.force)
    board = manager.compare(ids).reset_index()
    print(f"{len(ids)} variants in group '{group}'")
    _print_frame(board[[c for c in ("run_id", "name", "validation", "sharpe", "gross_sharpe", "max_drawdown", "ann_turnover", "deflated_sharpe_probability", "n_trials") if c in board.columns]])   # the validation column ranks beside the Sharpe: an unvalidated variant is never shown as a peer
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="quant", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="list models, detectors, allocators or books")
    p.add_argument("what", choices=["models", "detectors", "allocators", "books"])
    p.set_defaults(func=cmd_list)

    def run_options(q):
        q.add_argument("--prices", help="your own wide CSV of prices (date column plus one column per asset)")
        q.add_argument("--name"); q.add_argument("--group", help="experiments in a group count as trials in the deflated Sharpe ratio")
        q.add_argument("--tearsheet", action="store_true"); q.add_argument("--force", action="store_true"); q.add_argument("--no-validate", action="store_true")

    p = sub.add_parser("backtest", help="one model through the whole pipeline")
    p.add_argument("--model", required=True); p.add_argument("--param", action="append", help="key=value, repeatable")
    p.add_argument("--regime"); p.add_argument("--combine"); p.add_argument("--allocator")
    p.add_argument("--alloc-param", action="append", help="allocator parameter key=value, repeatable (e.g. --allocator static --alloc-param book=hrp)")
    p.add_argument("--aum", type=float, help="assets under management in dollars: charges square-root market impact")
    run_options(p); p.set_defaults(func=cmd_backtest)
    p = sub.add_parser("run", help="run a YAML specification")
    p.add_argument("spec"); run_options(p); p.set_defaults(func=cmd_run)
    p = sub.add_parser("leaderboard", help="the recorded runs")
    p.add_argument("--group"); p.add_argument("--top", type=int, default=20); p.add_argument("--by", default="sharpe"); p.set_defaults(func=cmd_leaderboard)
    p = sub.add_parser("compare", help="compare recorded runs"); p.add_argument("run_ids", nargs="+"); p.set_defaults(func=cmd_compare)
    p = sub.add_parser("tearsheet", help="regenerate the tear sheet of a recorded run")
    p.add_argument("run_id"); p.add_argument("--prices"); p.set_defaults(func=cmd_tearsheet)
    p = sub.add_parser("data", help="check a price file"); p.add_argument("action", choices=["check"]); p.add_argument("--prices"); p.set_defaults(func=cmd_data)
    p = sub.add_parser("dashboard", help="write a self-contained HTML dashboard"); p.add_argument("--out", default="reports/dashboard.html"); p.set_defaults(func=cmd_dashboard)
    p = sub.add_parser("explain", help="explain a term, a technique or an experiment"); p.add_argument("term", nargs="+"); p.add_argument("--full", action="store_true", help="print the whole guide"); p.set_defaults(func=cmd_explain)
    p = sub.add_parser("demo", help="a five-minute tour"); p.set_defaults(func=cmd_demo)
    p = sub.add_parser("capacity", help="net Sharpe by assets under management (square-root market impact)")
    p.add_argument("--spec"); p.add_argument("--model"); p.add_argument("--param", action="append"); p.add_argument("--regime"); p.add_argument("--combine"); p.add_argument("--allocator")
    p.add_argument("--alloc-param", action="append"); p.add_argument("--name"); p.add_argument("--group"); p.add_argument("--prices"); p.add_argument("--aum", type=float)
    p.add_argument("--grid", type=float, nargs="*", help="AUM values in dollars")
    p.set_defaults(func=cmd_capacity)
    p = sub.add_parser("docs", help="regenerate strategy cards, the chapter map and the findings digest"); p.add_argument("action", choices=["build"]); p.set_defaults(func=cmd_docs)
    p = sub.add_parser("sql", help="a read-only query on the research database (--db runs: your own experiment runs)"); p.add_argument("sql")
    p.add_argument("--db", choices=["research", "runs"], default="research"); p.set_defaults(func=cmd_sql)
    p = sub.add_parser("serve", help="open the dashboard: backtest on your own tickers, compare runs, build formula strategies, read the guides")
    p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8765); p.add_argument("--no-browser", action="store_true"); p.set_defaults(func=cmd_serve)
    p = sub.add_parser("massive-test", help="check your MASSIVE_API_KEY with one request (--probe: ask once per dataset what your plan includes); the key is never printed")
    p.add_argument("--symbol", default="AAPL"); p.add_argument("--kind", choices=["futures", "crypto"], default=None); p.add_argument("--probe", action="store_true"); p.set_defaults(func=cmd_massive_test)
    p = sub.add_parser("market-sync", help="bring stored Massive bars up to date (incremental, gap-filling)")
    p.add_argument("symbols", nargs="+"); p.add_argument("--asset-class", choices=["stocks", "options", "futures", "crypto", "indices"], default="stocks"); p.add_argument("--start")
    p.add_argument("--unadjusted", action="store_true"); p.add_argument("--force", action="store_true"); p.set_defaults(func=cmd_market_sync)
    p = sub.add_parser("crypto-record", help="record exchange order books, funding, open interest and dated futures to Parquet (public read-only requests; history starts when you first run it)")
    p.add_argument("--coin", default="BTC"); p.add_argument("--passes", type=int, default=1); p.add_argument("--interval", type=float, default=30.0, help="seconds between passes (and the least spacing of a stored book)")
    p.add_argument("--depth", type=int, default=50); p.add_argument("--retention-days", type=int, default=30); p.add_argument("--max-gb", type=float, default=2.0); p.set_defaults(func=cmd_crypto_record)
    p = sub.add_parser("market-migrate", help="import the earlier iTick downloads into the normalised store as provider itick (read only, repeatable)"); p.set_defaults(func=cmd_market_migrate)
    p = sub.add_parser("new-strategy", help="write a template for your own strategy into user_strategies/"); p.add_argument("name"); p.set_defaults(func=cmd_new_strategy)
    p = sub.add_parser("ask", help="ask the research database a question in words"); p.add_argument("question", nargs="+"); p.add_argument("--llm", help="model that writes the SQL (needs the anthropic package and an API key)"); p.set_defaults(func=cmd_ask)
    p = sub.add_parser("causal", help="causal estimators against simulated worlds with a known effect"); p.add_argument("--n", type=int, default=3000); p.add_argument("--seed", type=int, default=7); p.set_defaults(func=cmd_causal)
    p = sub.add_parser("sweep", help="a parallel grid of variations of one specification, counted as trials")
    p.add_argument("--spec"); p.add_argument("--model"); p.add_argument("--param", action="append"); p.add_argument("--regime"); p.add_argument("--combine"); p.add_argument("--allocator")
    p.add_argument("--alloc-param", action="append"); p.add_argument("--name"); p.add_argument("--aum", type=float); p.add_argument("--prices"); p.add_argument("--group")
    p.add_argument("--grid", action="append", required=True, help="dotted.path=v1,v2,... repeatable, e.g. models.0.params.lookback=63,126,252")
    p.add_argument("--backend", default="joblib", choices=["serial", "joblib", "dask", "ray"]); p.add_argument("--jobs", type=int, default=-1)
    p.add_argument("--force", action="store_true"); p.add_argument("--no-validate", action="store_true"); p.set_defaults(func=cmd_sweep)
    p = sub.add_parser("tune", help="hyperparameter search that counts its trials and deflates the winner")
    p.add_argument("--spec"); p.add_argument("--model"); p.add_argument("--param", action="append"); p.add_argument("--regime"); p.add_argument("--combine"); p.add_argument("--allocator")
    p.add_argument("--alloc-param", action="append"); p.add_argument("--name"); p.add_argument("--aum", type=float); p.add_argument("--prices"); p.add_argument("--group")
    p.add_argument("--space", action="append", required=True, help="dotted.path=int:LOW:HIGH | float:LOW:HIGH | log:LOW:HIGH | cat:A,B,C, repeatable")
    p.add_argument("--trials", type=int, default=20); p.add_argument("--method", default="tpe", choices=["random", "grid", "tpe", "halving"])
    p.add_argument("--blocks", type=int, default=4, help="average the Sharpe ratio over this many contiguous blocks and penalise their dispersion (1: the plain Sharpe)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--top", type=int, default=8); p.set_defaults(func=cmd_tune)
    p = sub.add_parser("forecast", help="forecast a price as a distribution with Monte Carlo, Markov chain, Gaussian-process and other methods, and test each one on the past")
    p.add_argument("ticker", nargs="?", help="a column of the platform's 15 ETFs, or of --prices"); p.add_argument("--list", action="store_true", help="name the methods and stop")
    p.add_argument("--horizon", type=int, default=21, help="trading days ahead (1 to 63; the methods are also scored at 1, 5 and 21)"); p.add_argument("--methods", nargs="*", help="method ids (default: the recommended set; see --list)")
    p.add_argument("--all", action="store_true", help="every method and their blend"); p.add_argument("--effort", choices=["quick", "standard", "thorough"], default="standard", help="how many past forecasts to test on (about 1, 3 and 10 minutes)")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--prices", help="a CSV of prices (one date column and one column per asset) instead of the platform's ETFs"); p.add_argument("--json", help="also write the whole result to this file")
    p.set_defaults(func=cmd_forecast)
    p = sub.add_parser("finml", help="the financial machine-learning pipeline on one ticker: CUSUM events, triple-barrier labels, meta-labelling, purged validation, an untouched holdout and the evidence (docs/finml.md)")
    p.add_argument("ticker"); p.add_argument("--primary", choices=["momentum", "mean_reversion", "ma_cross", "always_long"], default="momentum"); p.add_argument("--start"); p.add_argument("--refresh", action="store_true")
    p.add_argument("--holdout", type=float, default=0.2, help="share of the history never used to fit or choose anything"); p.add_argument("--cost-bps", type=float, default=5.0, dest="cost_bps"); p.add_argument("--entry-lag", type=int, default=1, dest="entry_lag")
    p.add_argument("--n-trials", type=int, default=1, dest="n_trials", help="how many configurations you tried before this one (deflates the Sharpe ratio)"); p.add_argument("--json", help="also write the whole report to this file"); p.set_defaults(func=cmd_finml)
    p = sub.add_parser("lab", help="the Alpha, Risk and Portfolio Lab on a basket of tickers: signal quality and decay, a factor model of the risk, optimisers compared like for like, and where the alpha goes when it is traded (docs/alphalab.md)")
    p.add_argument("study", choices=["alpha", "risk", "portfolio", "trading"]); p.add_argument("tickers", nargs="+"); p.add_argument("--start"); p.add_argument("--refresh", action="store_true")
    p.add_argument("--signal", default="momentum", choices=["momentum", "reversal", "low_vol", "trend"], help="alpha, trading: the price-based signal"); p.add_argument("--horizon", type=int, default=5, help="alpha, trading: forecast horizon in days")
    p.add_argument("--kind", choices=["statistical", "time_series"], default="statistical", help="risk: the factor model")
    p.add_argument("--methods", nargs="*", help="portfolio: method ids (default: equal_weight min_variance risk_parity hrp nco max_sharpe)"); p.add_argument("--lookback", type=int, default=252); p.add_argument("--step", type=int, default=21)
    p.add_argument("--cost-bps", type=float, default=10.0, dest="cost_bps"); p.add_argument("--cov-method", default="shrinkage", dest="cov_method", choices=list(__import__("src.portfolio.lab", fromlist=["COV_METHODS"]).COV_METHODS)); p.add_argument("--max-weight", type=float, default=1.0, dest="max_weight")
    p.add_argument("--perturb", type=int, default=0, help="portfolio: bootstrap resamples for the weight-stability column"); p.add_argument("--json", help="also write the whole result to this file"); p.set_defaults(func=cmd_lab)
    p = sub.add_parser("signals", help="the signal book: follow rules on stocks, futures, crypto and options, read them all now, see what changed and how past signals did")
    p.add_argument("action", choices=["run", "list", "follow", "unfollow", "history"]); p.add_argument("--id", help="one follow (run, unfollow, history)")
    p.add_argument("--market", choices=["equity", "futures", "crypto", "options"], default="equity", help="follow: the market"); p.add_argument("--name", help="follow: a name for it")
    p.add_argument("--assets", nargs="*", help="follow: tickers, futures roots or option underlyings (default: the platform's)"); p.add_argument("--rules", nargs="*", help="follow: rule ids (default: all of the market's)")
    p.add_argument("--data", choices=["simulated", "real"], default="simulated", help="follow futures: simulated roots or the curves you downloaded"); p.add_argument("--refresh", action="store_true", help="run: download new prices first")
    p.add_argument("--json", help="run: also write the whole result to this file")
    p.set_defaults(func=cmd_signals)
    p = sub.add_parser("replicate", help="check the platform's implementations of published methods against the publications (Ledoit-Wolf, Bailey and Lopez de Prado, White, Hansen, Almgren-Chriss, Gu-Kelly-Xiu), each labelled exact, simulation, approximate or method only")
    p.add_argument("only", nargs="*", help="run only the benchmarks whose name contains one of these words (for example ledoit almgren)"); p.add_argument("--json", help="also write the rows to this file")
    p.set_defaults(func=cmd_replicate)
    p = sub.add_parser("scenarios", help="make thousands of possible futures for some tickers with eight generators (resampling, statistical models, a GAN, a variational autoencoder, a diffusion model) and score each against the history")
    p.add_argument("tickers", nargs="*", help="columns of the platform's ETFs, or of --prices (default: the first four); at most 12"); p.add_argument("--list", action="store_true", help="name the generators and stop")
    p.add_argument("--generators", nargs="*", help="generator ids, or `all` (default: bootstrap, arima_garch, factor_vae; see --list)"); p.add_argument("--horizon", type=int, default=21, choices=[5, 10, 21, 63], help="trading days per scenario")
    p.add_argument("--n", type=int, default=500, help="scenarios per generator (100 to 2000)"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--research-mode", choices=("formal", "exploratory"), default="formal", help="formal (default): the learned generators are benchmarked against the bootstrap and the Student copula; exploratory: explicit opt-in, the output is labelled UNVALIDATED")
    p.add_argument("--prices", help="a CSV of prices (one date column and one column per asset) instead of the platform's ETFs"); p.add_argument("--json", help="also write the whole result to this file")
    p.set_defaults(func=cmd_scenarios)
    p = sub.add_parser("models", help="option-pricing models on a chain: fit Merton, Kou, variance gamma, NIG and Heston, price a digital, barrier, average-price or American option under each, and cost a hedge when trades cost money")
    p.add_argument("action", choices=["fit", "price", "hedge", "list"], help="fit the models to the chain; price one product under every fitted model; cost the hedging of an option; list what exists")
    p.add_argument("underlying", nargs="?", help="a column of the platform's ETFs (the chain is then a model at its real price: see the warning), or of --prices")
    p.add_argument("--chain", help="a vendor option chain (CSV: date, expiry, strike, right, bid, ask, underlying, optionally rate and dividend) instead of an ETF"); p.add_argument("--prices", help="a CSV of prices instead of the platform's ETFs")
    p.add_argument("--rate", type=float, help="interest rate as a fraction (default 0.04 for an ETF)"); p.add_argument("--dividend", type=float, help="dividend yield as a fraction (default the ETF's)")
    p.add_argument("--premium", type=float, default=0.15, help="implied over realised variance premium of an ETF's model chain (default 0.15)")
    p.add_argument("--models", nargs="*", help="fit or price under these (merton kou vg nig heston; default all five)")
    p.add_argument("--max-expiries", type=int, default=6, help="expiries used in the fit (2 to 8)"); p.add_argument("--min-dte", type=int, default=7, help="shortest expiry in the fit, in days"); p.add_argument("--window", type=float, default=0.30, help="strikes within this log distance of the forward")
    p.add_argument("--product", choices=["vanilla", "digital", "barrier", "asian", "american"], default="vanilla", help="what `price` prices")
    p.add_argument("--right", choices=["call", "put"], help="call or put (default a call, a put for the American)"); p.add_argument("--strike", type=float, default=100.0, help="strike as a per cent of the price")
    p.add_argument("--expiry", help="a listed expiry, 2026-12-18"); p.add_argument("--dte", type=float, default=90.0, help="or the listed expiry nearest this many days")
    p.add_argument("--barrier-kind", default="down-out", choices=["down-out", "up-out", "down-in", "up-in"]); p.add_argument("--barrier", type=float, help="barrier as a per cent of the price (default 90 for a down barrier, 110 for an up barrier)")
    p.add_argument("--fixings", type=int, default=12, help="averaging dates of an average-price option")
    p.add_argument("--paths", type=int, help="simulated paths (default 50,000 to price, 10,000 to hedge)"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vol", type=float, help="hedge: volatility in per cent (default the at-the-money volatility of the expiry)"); p.add_argument("--cost-bp", type=float, default=5.0, help="hedge: the cost of one trade in basis points of the value traded")
    p.add_argument("--steps", type=int, help="hedge: rebalancing dates (default every trading day)"); p.add_argument("--risk-aversion", type=float, default=1.0, help="hedge: in units of the option's price")
    p.add_argument("--notes", action="store_true", help="also print how the numbers were made"); p.add_argument("--json", help="also write the whole result to this file")
    p.set_defaults(func=cmd_models)
    p = sub.add_parser("curve", help="a yield curve: fit a Nelson-Siegel or Svensson curve to yields, or follow the level, slope and curvature of a history of curves and test the forecast against the random walk")
    p.add_argument("action", choices=["fit", "dynamic"], help="fit one curve; or the dynamic Nelson-Siegel analysis of a history (simulated unless --panel is given)")
    p.add_argument("--file", help="fit: a text file with a maturity and a yield on each line (3M 5.1)"); p.add_argument("--maturities", nargs="*", help="fit: maturities, in years or as 3M 2Y 30Y"); p.add_argument("--yields", nargs="*", help="fit: the yields, one for each maturity")
    p.add_argument("--model", choices=["nelson_siegel", "svensson"], default="nelson_siegel"); p.add_argument("--kind", choices=["zero", "par"], default="zero", help="fit: zero (spot) rates or par yields (bootstrapped first)")
    p.add_argument("--lam", type=float, help="the decay per year: fixed for a Nelson-Siegel fit (found if omitted); 0.5 for `dynamic`"); p.add_argument("--unit", choices=["percent", "decimal"], default="percent", help="how the yields are written")
    p.add_argument("--panel", help="dynamic: a CSV of dates by maturities (3M, 2Y, 10Y or years) of yields"); p.add_argument("--horizon", type=int, default=21, help="dynamic: days ahead to forecast"); p.add_argument("--test-days", type=int, default=750, help="dynamic: the walk-forward window")
    p.add_argument("--step", type=int, default=5, help="dynamic: days between test dates"); p.add_argument("--seed", type=int, default=0, help="dynamic: seed of the simulated history"); p.add_argument("--json", help="also write the whole result to this file")
    p.set_defaults(func=cmd_curve)
    p = sub.add_parser("benchmark", help="score time and peak memory of registered models on the default bundle")
    p.add_argument("--models", nargs="*"); p.add_argument("--repeats", type=int, default=1); p.add_argument("--prices"); p.add_argument("--csv"); p.set_defaults(func=cmd_benchmark)
    p = sub.add_parser("algo", help="execution algorithms: where every strategy of the taxonomy lives, simulated orders (VWAP, TWAP, IS, AIM ...), the cost-risk frontier, baskets and high-frequency simulations")
    p.add_argument("action", choices=["list", "run", "frontier", "basket", "hft", "limit", "route"])
    p.add_argument("--algos", nargs="*", default=["twap", "vwap", "is"], help="[tactic+]name[:key=value,...], e.g. vwap  pov:rate=0.15  aim+vwap  target_cost+is:risk_aversion=0.003")
    p.add_argument("--side", choices=["buy", "sell"], default="buy"); p.add_argument("--shares", type=float, default=200_000.0); p.add_argument("--adv", type=float, default=2_000_000.0, help="average daily volume, shares")
    p.add_argument("--sigma", type=float, default=0.02, help="daily volatility as a fraction"); p.add_argument("--price", type=float, default=50.0); p.add_argument("--spread-bps", type=float, default=4.0)
    p.add_argument("--intervals", type=int, default=26, help="intervals in the day"); p.add_argument("--max-participation", type=float, default=0.35)
    p.add_argument("--style", choices=["aggressive", "working", "passive"], default="aggressive"); p.add_argument("--scenario", default="normal", help="normal, trend_up, trend_down, mean_reverting or crisis")
    p.add_argument("--paths", type=int, default=400); p.add_argument("--seed", type=int, default=0); p.add_argument("--target-bps", type=float, help="report the probability of beating this cost")
    p.add_argument("--schedule", action="store_true", help="also print the average schedule"); p.add_argument("--size", type=int, default=8, help="names in the demonstration basket")
    p.add_argument("--risk-aversion", type=float, default=1e-3); p.add_argument("--block-threshold", type=float, default=0.005, help="a name is a block when its trade is at least this share of a day's volume")
    p.add_argument("--sim", choices=["pairs", "etf", "rebate", "amm"], default="etf", help="which high-frequency simulation (quant algo hft)")
    p.add_argument("--limit-intervals", type=int, default=10, help="intervals to work the order in (quant algo limit)"); p.add_argument("--units", type=int, default=50, help="resolution of the order for the dynamic programme (quant algo limit)")
    p.add_argument("--half-spread-bps", type=float, default=3.0); p.add_argument("--impact-bps", type=float, default=8.0, help="impact of buying the whole order at the market in one interval, bps")
    p.add_argument("--drift-bps", type=float, default=0.0, help="how far the price is expected to run away each interval, bps (the urgency)"); p.add_argument("--adverse-bps", type=float, default=1.0, help="expected loss per share filled by a limit order, bps")
    p.add_argument("--fill-first", type=float, default=0.5, help="probability that a posted unit fills in an interval"); p.add_argument("--fill-decay", type=float, default=0.97, help="each further unit fills with this times the probability of the one before")
    p.add_argument("--risk-bps", type=float, default=0.0, help="risk charge per interval for the whole order outstanding, bps")
    p.add_argument("--rounds", type=int, default=300, help="rounds of orders to route (quant algo route)"); p.add_argument("--lots", type=int, default=400, help="lots to route per round (quant algo route)"); p.set_defaults(func=cmd_algo)
    p = sub.add_parser("cashflow", help="cash-flow strategies: deposits, withdrawals and dividends under each policy, payments out of a portfolio (spending rules), the cost of a redemption, liability-driven investing")
    p.add_argument("action", choices=["simulate", "spending", "redeem", "ldi"])
    p.add_argument("--prices", help="a CSV of prices (default: the platform's 15 ETFs)"); p.add_argument("--mix", help="the portfolio as ticker=weight,..., e.g. SPY=0.6,IEF=0.4"); p.add_argument("--tickers", nargs="*", help="an equal-weight mix of these")
    p.add_argument("--initial", type=float, default=100_000.0); p.add_argument("--deposit", type=float, default=0.0, help="dollars added each month"); p.add_argument("--withdraw", type=float, default=0.0, help="dollars taken each month")
    p.add_argument("--growth", type=float, default=0.0, help="yearly growth of the monthly amounts"); p.add_argument("--policies", nargs="*", help="flow policies to compare (simulate: pro_rata correct_drift rebalance cash; redeem: pro_rata liquid)")
    p.add_argument("--rebalance", default="none", help="none, monthly, quarterly or annual"); p.add_argument("--dividend-yield", type=float, default=0.0); p.add_argument("--dividend-policy", choices=["reinvest", "flow", "cash"], default="flow")
    p.add_argument("--cost-bps", type=float, default=5.0); p.add_argument("--dca-months", type=int, default=1, help="invest each deposit over this many months")
    p.add_argument("--rules", nargs="*", default=["fixed_real", "percent_of_nav", "endowment", "guardrails"]); p.add_argument("--rate", type=float, default=0.04, help="starting spending rate"); p.add_argument("--years", type=int, default=30)
    p.add_argument("--paths", type=int, default=2000); p.add_argument("--inflation", type=float, default=0.02); p.add_argument("--target-ruin", type=float, default=0.05); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aum", type=float, default=1e9); p.add_argument("--redemption", type=float, default=0.10, help="fraction of the fund redeemed")
    p.add_argument("--hedge", nargs="*", help="bond ETFs that hedge the liability (ldi)"); p.add_argument("--seeking", nargs="*", help="return-seeking ETFs (ldi)")
    p.add_argument("--funding-ratio", type=float, default=0.85); p.add_argument("--liability-years", type=int, default=25); p.set_defaults(func=cmd_cashflow)
    p = sub.add_parser("registry", help="the model registry: versions, stages, lineage")
    p.add_argument("action", choices=["list", "register-run", "promote", "lineage"]); p.add_argument("--name"); p.add_argument("--version", type=int)
    p.add_argument("--stage", choices=["staging", "production", "archived"]); p.add_argument("--run-id"); p.set_defaults(func=cmd_registry)
    from .ml.cli import register as register_ml

    register_ml(sub)                                                         # ml-build-dataset, ml-train, ml-backtest, ml-report
    from .fundamentals.cli import register as register_fundamentals

    register_fundamentals(sub)                                               # fundamentals status | simulate | add | plan | sync | prices | factors | evaluate | discover | library | monitor | backtest
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()
    load_library()
    return int(args.func(args, config) or 0)


if __name__ == "__main__":
    sys.exit(main())
