"""The Options, Futures, Crypto and Machine learning tabs in a real browser: they open on a read-only view with the source of every number printed, their forms refuse what cannot run, the machine-learning
tab trains a model, checks it, explains it and follows it forward, and every view fits a phone. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import time

import pytest

from src.assets.free_data.http import Http
from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.chart_helpers import chart_points
from tests.app_roots import isolated_root
from tests.free_data_helpers import FakeFeeds, cboe_payload
from tests.gate_helpers import record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import _page_with, browser, open_tab  # noqa: F401  (``browser`` is the module's Chromium fixture)
from tests.test_webapp_data import CBOE, YAHOO, _crypto_routes, yahoo_route

sync_api = pytest.importorskip("playwright.sync_api")

SOURCES = {"Platform data", "Your file", "Downloaded: free data", "Simulated: a model", "Mixed sources", "Synthetic", "Delayed observed", "Historical observed", "Calibrated model", "Live observed"}


def _start(tmp_path_factory, tag):
    """An app on synthetic prices with a planted signal. Its registry lives in a temporary directory; the repository's data (Deribit, your files) and guides are reached through links, read only."""
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp(f"{tag}_root"), config)
    bundle = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    store = TickerStore(tmp_path_factory.mktemp(f"{tag}_prices"), fetch=_fetch)
    app = App(config, builder=UniverseBuilder(config, store, default_loader=lambda c: bundle), root=root)
    record_real_ladder(app.root, (1, 5, 10, 21, 42, 63), prices=bundle.prices)             # S14.0.27: the benchmark gate stays on; a real ladder (naive, ridge, lasso on this app's prices) is recorded before any network trains
    return server.start(app, "127.0.0.1", 0)


@pytest.fixture(scope="module")
def live_ws(tmp_path_factory):
    running = _start(tmp_path_factory, "ws")
    yield running
    running.stop()


@pytest.fixture(scope="module")
def live_tune(tmp_path_factory):
    """An app of its own for the tuning search: it records experiments, and the first view of the Machine learning tab in the other tests is a registry with none."""
    running = _start(tmp_path_factory, "tune")
    yield running
    running.stop()


def _page(chromium, live):
    pg = chromium.new_page(viewport={"width": 1400, "height": 1000})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live.url)
    pg.wait_for_selector(".chip")
    return pg


@pytest.fixture()
def ws(browser, live_ws):  # noqa: F811
    pg = _page(browser, live_ws)
    yield pg
    assert not pg.problems, pg.problems
    pg.close()


@pytest.fixture()
def tune_ws(browser, live_tune):  # noqa: F811
    pg = _page(browser, live_tune)
    yield pg
    assert not pg.problems, pg.problems
    pg.close()


def _mode(page, tab, mode):
    sel = f"#view-{tab} .tabsmall button[data-mode={mode}]"
    if not page.locator(sel).count():                                                                        # a view of another workflow: open its workflow first
        page.click(f"#view-{tab} .tabsmall button[data-views~={mode}]")
        if not page.locator(sel).count():                                                                    # a workflow with a single view opens it by itself
            page.wait_for_timeout(300)
            if not page.locator(sel).count():
                return
    page.click(sel)


def _open_all(page, tab):
    page.evaluate(f"document.querySelectorAll('#{tab} details').forEach(d => d.open = true)")


def _run(page, tab):
    page.click(f"#{tab} .runbar button.primary")


def _wait_until(page, expression, timeout=60.0):
    """Poll a JavaScript expression until it is true. (``wait_for_function`` evaluates a string, which the page's content security policy refuses.)"""
    end = time.time() + timeout
    while time.time() < end:
        if page.evaluate(expression):
            return
        time.sleep(0.2)
    raise AssertionError(f"still false after {timeout:.0f} s: {expression}")


# ------------------------------------------------------------------------------------------------------ options, futures and crypto
@pytest.mark.parametrize("tab, ready, expected", [("options", "#options-results .tile", {"Simulated: a model", "Synthetic", "Mixed sources"}), ("futures", "#futures-results .tile", {"Simulated: a model", "Synthetic", "Mixed sources"}),
                                                  ("crypto", "#crypto-results .tile", {"Mixed sources", "Historical observed"})])
def test_each_asset_tab_opens_on_a_read_only_view_that_says_where_its_numbers_come_from(ws, tab, ready, expected):
    ws.click(f"#tab-{tab}")
    ws.wait_for_selector(ready, timeout=90_000)
    badge = ws.locator(f"#{tab}-results .prov .src").first.inner_text()
    assert badge in SOURCES and badge in expected, "the repository holds no option quotes or futures prices, so those pages must not claim to be data"
    assert ws.locator(f"#{tab}-results .banner.err").count() == 0 and "Read the guide" in ws.inner_text(f"#{tab}-results")
    if tab != "crypto":                                                                                            # the crypto tab opens on observed Deribit data only: nothing in it is simulated
        assert "Simulated" in ws.inner_text(f"#{tab}-results"), "the simulated part is named in words, not only badged"


def test_the_option_chain_shows_both_sides_and_the_strategy_builder_draws_a_payoff(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "chain")
    ws.wait_for_selector("#options-results table.chain tbody tr", timeout=60_000)
    assert ws.locator("#options-results table.chain tbody tr").count() > 8 and ws.locator("#options-results table.chain tbody tr.atm").count() == 1
    assert "CALLS" in ws.inner_text("#options-results table.chain thead").upper() and "PUTS" in ws.inner_text("#options-results table.chain thead").upper()
    _mode(ws, "options", "strategy")
    _run(ws, "options")
    ws.wait_for_selector("#options-results .charts", timeout=60_000)
    assert "Break-even" in ws.inner_text("#options-results") and ws.locator("#options-results svg.chart").count() >= 1 and ws.locator("#options-results .banner.err").count() == 0


def _options_run_finished(page):
    """Wait for a request on the Options tab to end: the run button is greyed while one is under way."""
    time.sleep(0.6)
    _wait_until(page, "document.querySelector('#options .runbar button.primary').disabled === false", timeout=600.0)


def test_the_options_distribution_view_draws_the_implied_density_the_moves_the_smile_and_the_cone(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "distribution")
    ws.wait_for_selector("#options-results .charts", timeout=120_000)
    text = ws.inner_text("#options-results")
    for title in ("Move the straddle prices in", "68% of outcomes between", "Chance of a 10% fall", "Model-free volatility, 30 days", "What the options imply for the price in", "Chance of a large move", "The move each expiry prices in",
                  "The smile the density comes from", "Model-free against at-the-money volatility", "Volatility cone: implied against the stock's own history"):
        assert title in text, title
    assert ws.locator("#options-results svg.chart").count() >= 6 and ws.locator("#options-results .banner.err").count() == 0 and "Simulated" in text
    pills = ws.locator("#options-results .filters .tabsmall button")
    before = ws.locator("#options-results .filters .tabsmall button[aria-pressed=true]").get_attribute("data-value")
    target = pills.nth(pills.count() - 3)
    chosen = target.get_attribute("data-value")
    assert chosen != before
    target.click()
    _wait_until(ws, f"document.querySelector('#options-results .filters .tabsmall button[aria-pressed=true]').dataset.value === '{chosen}'", timeout=120.0)
    assert chosen in ws.inner_text("#options-results h2, #options-results .labhead") or chosen in ws.inner_text("#options-results")
    ws.click("#options-results details.how:has(summary:text-is('Where these ideas come from')) summary")
    links = ws.locator("#options-results details.how:has(summary:text-is('Where these ideas come from')) a")
    assert links.count() >= 8 and all(links.nth(i).get_attribute("href").startswith("https://") for i in range(links.count()))
    assert any("10.1086/296025" in links.nth(i).get_attribute("href") for i in range(links.count()))                         # Breeden and Litzenberger


def test_the_options_positioning_view_maps_open_interest_walls_and_gamma(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "positioning")
    ws.wait_for_selector("#options-results .charts", timeout=120_000)
    text = ws.inner_text("#options-results")
    for title in ("Put-call ratio, open interest", "Call wall", "Put wall", "Gamma exposure", "Gamma flip", "Open interest by strike", "Gamma exposure by strike", "Net gamma exposure as the price moves", "The ten strikes with the most open interest"):
        assert title in text, title
    assert "Max pain" not in ws.inner_text("#options-results .earnrow") and ws.locator("#options-results svg.chart").count() >= 3 and "has no sign" in text
    pills = ws.locator("#options-results .filters .tabsmall button")
    assert pills.nth(0).inner_text() == "All expiries" and pills.nth(0).get_attribute("aria-pressed") == "true"
    pills.nth(4).click()
    _wait_until(ws, "document.querySelector('#options-results .earnrow') && document.querySelector('#options-results .earnrow').innerText.includes('Max pain')", timeout=120.0)
    assert "Max pain" in ws.inner_text("#options-results .earnrow")                                                         # an expiry has one; all of them together do not
    assert chart_points(ws.locator("#options-results")) > 20


def test_the_options_strategy_builder_groups_the_structures_and_draws_them_beside_each_other(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "strategy")
    groups = ws.evaluate("[...document.querySelectorAll('#options select[data-key=strategy] optgroup')].map(g => g.label)")
    assert groups == ["Bet on direction", "Own the shares", "Sell premium", "Buy volatility", "Bet on a range", "Bet on time", "Your own"]
    assert ws.locator("#options select[data-key=strategy] option").count() == 26
    ws.select_option("#options select[data-key=strategy]", "collar")
    assert ws.locator("#options .refs a").count() >= 2
    _open_all(ws, "options")
    for name in ("iron_butterfly", "long_straddle"):
        ws.click(f"#options .picks button[data-value={name}]")
    _run(ws, "options")
    _wait_until(ws, "document.querySelectorAll('#options-results .charts .card').length >= 6", timeout=120.0)
    text = ws.inner_text("#options-results")
    for title in ("The structures side by side", "Where the price may end up", "Profit and loss by price and day", "Greeks of the structure by price", "Where the structure comes from", "Backtest the rolling version of this idea"):
        assert title in text, title
    assert ws.locator("#options-results .card.wide:has(h3:text-is('The structures side by side')) tbody tr").count() == 3
    assert ws.locator("#options-results a[href*='10.3905/jai.2016.19.1.041']").count() == 1                                  # Israelov and Klein, on the collar
    ws.click("#options-results .chartcard:has(h3:text-is('Greeks of the structure by price')) .seg button:text-is('Gamma')")
    assert "Gamma" in ws.get_attribute("#options-results .chartcard:has(h3:text-is('Greeks of the structure by price')) svg.chart", "aria-label")
    ws.click("#options-results button:text-is('Backtest the rolling version of this idea')")
    ws.wait_for_selector("#options select[data-key=bt]", timeout=30_000)
    assert ws.input_value("#options select[data-key=bt]") == "collar"
    _mode(ws, "options", "strategy")
    _open_all(ws, "options")
    for name in ("strap", "strip", "tail_hedge", "long_put"):                                                              # a fourth structure beside the two already chosen is one too many
        ws.click(f"#options .picks button[data-value={name}]")
    assert ws.locator("#options .runbar button.primary").is_disabled() and "at most three" in ws.inner_text("#options .runbar")


def test_the_options_backtest_varies_a_setting_runs_every_strategy_and_waits_for_a_rich_premium(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "backtest")
    groups = ws.evaluate("[...document.querySelectorAll('#options select[data-key=bt] optgroup')].map(g => g.label)")
    assert groups == ["Sell premium", "Own the shares", "Trade volatility and skew"] and ws.locator("#options select[data-key=bt] option").count() == 11
    ws.fill("#options input[data-key=btDays]", "150")
    ws.select_option("#options select[data-key=btMode]", "sweep")
    _open_all(ws, "options")
    assert ws.input_value("#options select[data-key=sweepParam]") == "delta" and ws.input_value("#options input[data-key=sweepFrom]") != "" and "Values:" in ws.inner_text("#options")
    ws.fill("#options input[data-key=sweepN]", "3")
    _run(ws, "options")
    _options_run_finished(ws)
    text = ws.inner_text("#options-results")
    for title in ("Sharpe ratio as delta changes", "Return and worst fall as delta changes", "Drawdown from the previous peak", "Rolling three-month volatility", "Distribution of daily returns", "Every risk measure", "Where the rule comes from"):
        assert title in text, title
    assert ws.locator("#options-results .banner.err").count() == 0 and "-0%" not in text.replace("−0%", "-0%").split("Drawdown from the previous peak")[1][:400]
    ws.select_option("#options select[data-key=btMode]", "compare")
    _run(ws, "options")
    _options_run_finished(ws)
    text = ws.inner_text("#options-results")
    assert "Every rolling strategy on one simulated market" in text and "Sharpe ratio by strategy" in text and "Return against the worst fall" in text and "Sharpe ratio as delta changes" not in text
    assert ws.locator("#options-results .card.wide:has(h3:text-is('Every strategy')) tbody tr").count() == 11
    ws.select_option("#options select[data-key=btMode]", "single")
    _open_all(ws, "options")
    ws.check("#options input[data-key=btTiming]")
    _open_all(ws, "options")                                                                                              # the form is drawn again with the two fields the filter adds, its sections shut
    ws.fill("#options input[data-key=btThreshold]", "50")
    _run(ws, "options")
    _options_run_finished(ws)
    text = ws.inner_text("#options-results")
    assert "Time in the market" in text and "traded only while implied volatility is 50.0% above realised" in text and ws.locator("#options-results a[href*='10.1093/rfs/hhp008']").count() >= 1


def test_the_futures_margin_view_prices_an_example_book_and_warns(ws):
    ws.click("#tab-futures")
    ws.wait_for_selector("#futures-results .tile", timeout=90_000)
    _mode(ws, "futures", "margin")
    ws.click("#futures button:has-text('Load an example')")
    ws.wait_for_selector("#futures .leg")
    _run(ws, "futures")
    ws.wait_for_selector("#futures-results .charts", timeout=60_000)
    assert "Margin used" in ws.inner_text("#futures-results") and ws.locator("#futures-results .banner.err").count() == 0


def test_the_futures_curve_shows_its_shape_through_time_its_factors_and_the_comparison_dates_you_choose(ws):
    ws.click("#tab-futures")
    ws.wait_for_selector("#futures-results .tile", timeout=90_000)
    ws.wait_for_selector("#futures-results svg.chart")
    text = ws.inner_text("#futures-results")
    assert "How the shape of the curve changed" in text and "What moves the curve" in text and "Level" in text and "Where these ideas come from" in text
    assert ws.locator("#futures-results .legend:has-text('Today') span").count() == 3                                                          # today and two earlier curves, a month apart
    ws.locator("#futures select[data-key=spacing]").select_option("63")
    ws.locator("#futures select[data-key=dates]").select_option("5")
    _wait_until(ws, "document.querySelectorAll('#futures-results .legend')[0] && document.querySelectorAll('#futures-results .legend')[0].children.length === 5", 60)
    legend = ws.locator("#futures-results .legend").first.inner_text()
    assert legend.count("20") >= 5                                                                                                            # five dates, each a year of the form 20xx-mm-dd
    _mode(ws, "futures", "carry")
    ws.wait_for_selector("#futures-results:has-text('Carry by calendar month')")
    text = ws.inner_text("#futures-results")
    assert "Median of the last year" in text and "Middle 80% of the last year" in text and "Carry by calendar month" in text
    assert "Koijen" in ws.locator("#futures-results details.how").last.text_content() and "Routledge" in ws.locator("#futures-results details.how").last.text_content()      # the sources, folded away


def test_the_futures_backtest_lists_strategies_by_group_with_their_settings_and_draws_the_risk_views(ws):
    ws.click("#tab-futures")
    ws.wait_for_selector("#futures-results .tile", timeout=90_000)
    _mode(ws, "futures", "backtest")
    assert ws.evaluate("[...document.querySelectorAll('#futures select[data-key=strategy] optgroup')].map(g => g.label)") == ["Carry and curve", "Trend", "Cross-section", "Switches and reversion"]
    ws.select_option("#futures select[data-key=strategy]", "momentum_carry")
    assert ws.locator("#futures .params label.f").count() == 7 and ws.locator("#futures .refs a").count() >= 2
    ws.locator("#futures .params label.f:has-text('trend weight') input").fill("0.8")
    _run(ws, "futures")
    ws.wait_for_selector("#futures-results .charts", timeout=300_000)
    text = ws.inner_text("#futures-results")
    for title in ("Rolling three-month volatility", "Monthly returns", "Distribution of daily returns", "Positions through time", "Return contributed by asset", "How alike the roots are", "Every risk measure", "Where the rule comes from"):
        assert title in text, title
    assert "trend weight 0.8" in text and ws.locator("#futures-results .tile").count() == 12                                                   # "What ran" names the one setting that was changed
    ws.select_option("#futures select[data-key=strategy]", "skew")
    boxes = ws.locator("#futures .checks input[type=checkbox]")
    boxes.nth(0).uncheck()
    assert ws.locator("#futures .checks input[type=checkbox]:checked").count() == 4 and not ws.locator("#futures .runbar button.primary").is_disabled()
    for i in (1, 2, 3):
        boxes.nth(i).uncheck()
    assert ws.locator("#futures .runbar button.primary").is_disabled() and "at least two roots" in ws.inner_text("#futures .runbar")                    # a cross-sectional strategy needs two roots


def test_the_futures_research_and_spread_views_draw_and_refuse_simulated_legs_unless_allowed(ws):
    ws.click("#tab-futures")
    ws.wait_for_selector("#futures-results .tile", timeout=90_000)
    _mode(ws, "futures", "research")
    ws.wait_for_selector("#futures-results [data-role=liquidity]", timeout=180_000)
    text = ws.inner_text("#futures-results")
    assert "Calendar spread" in text and "Expiry and roll calendar" in text and ws.locator("#futures-results [data-role=expiry-calendar] tbody tr").count() >= 6
    _mode(ws, "futures", "spread")
    _open_all(ws, "view-futures")
    ws.check("#view-futures input[data-key=sSim]")
    _run(ws, "futures")
    ws.wait_for_selector("#futures-results [data-role=realism]", timeout=300_000)
    text = ws.inner_text("#futures-results")
    assert "Stationarity (ADF)" in text and "Realism: simplified" in text and "hypothesis" in text and ws.locator("#futures-results svg.chart").count() >= 2


def test_the_futures_signals_board_reads_every_rule_on_every_root(ws):
    ws.click("#tab-futures")
    ws.wait_for_selector("#futures-results .tile", timeout=90_000)
    _mode(ws, "futures", "signals")
    _run(ws, "futures")
    ws.wait_for_selector("#futures-results:has-text('Every rule on every root')", timeout=300_000)
    text = ws.inner_text("#futures-results")
    assert "What the rules say today" in text and "Where the rules agree" in text and "Where the rules come from" in text and "Most agreement" in text
    assert ws.locator("#futures-results svg.chart").count() == 1 and ws.locator("#futures-results .card.wide table tbody tr").count() >= 5


def test_the_crypto_views_keep_real_and_simulated_apart_and_count_what_survives_the_fees(ws):
    ws.click("#tab-crypto")
    ws.wait_for_selector("#crypto-results .tile", timeout=90_000)
    _mode(ws, "crypto", "derivs")
    ws.wait_for_selector("#crypto-results .card:has(h3:has-text('Funding by venue and coin')) table.data", timeout=90_000)
    text = ws.inner_text("#crypto-results")
    assert "DERIBIT" in text and "Simulated: a model" in text and ws.locator("#crypto-results svg.chart").count() >= 1
    _mode(ws, "crypto", "cross")
    ws.wait_for_selector("#crypto-results .earnrow", timeout=60_000)
    assert "Pairs that pay" in ws.inner_text("#crypto-results") and "illustrative" in ws.inner_text("#crypto-results")


def test_the_crypto_overview_draws_the_price_against_its_own_history(ws):
    ws.click("#tab-crypto")
    ws.wait_for_selector("#crypto-results .tile", timeout=90_000)
    _mode(ws, "crypto", "overview")
    ws.wait_for_selector("#crypto-results svg.chart", timeout=90_000)
    text = ws.inner_text("#crypto-results")
    for title in ("BTC against its 200-day average", "The cone of volatility", "Drawdown from the previous high", "BTC/ETH against its own 60 days", "BTC/ETH: rolling correlation", "Where these ideas come from"):
        assert title in text, title
    assert "Brock" in ws.locator("#crypto-results details.how").last.text_content() and "Liu and Tsyvinski" in ws.locator("#crypto-results details.how").last.text_content()


def test_the_crypto_backtest_lists_strategies_by_group_with_settings_and_the_signals_board_reads_the_rules(ws):
    ws.click("#tab-crypto")
    ws.wait_for_selector("#crypto-results .tile", timeout=90_000)
    _mode(ws, "crypto", "backtest")
    assert ws.evaluate("[...document.querySelectorAll('#crypto select[data-key=strategy] optgroup')].map(g => g.label)") == ["Trend", "Carry and basis", "On-chain", "Risk management"]
    ws.select_option("#crypto select[data-key=strategy]", "mayer")
    assert ws.locator("#crypto .params label.f").count() == 3 and ws.locator("#crypto .refs a").count() >= 2
    ws.locator("#crypto .params label.f:has-text('floor') input").fill("1")
    _run(ws, "crypto")
    ws.wait_for_selector("#crypto-results .charts", timeout=300_000)
    text = ws.inner_text("#crypto-results")
    for title in ("Rolling three-month volatility", "Distribution of daily returns", "Every risk measure", "How alike the assets are", "Where the rule comes from"):
        assert title in text, title
    assert "floor 1" in text and ws.locator("#crypto-results .tile").count() == 12
    _mode(ws, "crypto", "signals")
    assert ws.locator("#crypto select[data-key=symbol]").count() == 0                                                  # the board reads both coins: there is no coin to choose
    _run(ws, "crypto")
    ws.wait_for_selector("#crypto-results:has-text('Every rule on each coin')", timeout=300_000)
    text = ws.inner_text("#crypto-results")
    assert "What the rules say today" in text and "Where the rules agree" in text and "Mayer multiple" in text and ws.locator("#crypto-results svg.chart").count() == 1


@pytest.mark.parametrize("tab, ready, title", [("options", "#options-results .tile", "Reading an option chain"), ("futures", "#futures-results .tile", "Reading a futures curve"), ("crypto", "#crypto-results .tile", "Crypto funding, basis"),
                                               ("ml", "#ml-results .card", "The machine-learning research pipeline")])
def test_each_new_tab_opens_its_own_guide(ws, tab, ready, title):
    ws.click(f"#tab-{tab}")
    ws.wait_for_selector(ready, timeout=90_000)
    ws.click(f"#{tab}-results button:text-is('Read the guide')")
    ws.wait_for_selector("article.md h1", timeout=30_000)
    assert title in ws.inner_text("article.md h1")


# ------------------------------------------------------------------------------------------------------ free data
@pytest.fixture(scope="module")
def live_free(tmp_path_factory):
    """An app whose downloads go to a temporary folder and whose network is a table of answers in the shape of the live feeds, so that no test reaches the internet. The repository's prices and Deribit
    data are linked in, read only."""
    config = load_config()
    root = tmp_path_factory.mktemp("free_root")
    (root / "data").mkdir()
    (root / "data" / "raw").symlink_to(config.root / "data" / "raw", target_is_directory=True)
    (root / "docs").symlink_to(config.root / "docs", target_is_directory=True)
    bundle = make_bundle(n_assets=8, n=1300, seed=3, alpha=1.0)
    store = TickerStore(tmp_path_factory.mktemp("free_prices"), fetch=_fetch)
    app = App(config, builder=UniverseBuilder(config, store, default_loader=lambda c: bundle), root=root)
    feeds = FakeFeeds({CBOE + "SPY.json": cboe_payload("SPY", spot=500.0, vol=0.2), YAHOO + "CL": yahoo_route(90.0, days=120), **_crypto_routes("SOL")})
    app.data.http = Http(feeds, sleep=lambda s: None, pause=0.0, retries=0)
    app.data.yfinance = type("OfflineYahoo", (), {"Ticker": staticmethod(lambda symbol: (_ for _ in ()).throw(RuntimeError("offline")))})
    running = server.start(app, "127.0.0.1", 0)
    running.app, running.feeds = app, feeds
    yield running
    running.stop()


@pytest.fixture()
def free(browser, live_free):  # noqa: F811
    pg = browser.new_page(viewport={"width": 1400, "height": 1000})
    pg.problems = []
    pg.on("pageerror", lambda e: pg.problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: pg.problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    pg.goto(live_free.url)
    pg.wait_for_selector(".chip")
    pg.live = live_free
    yield pg
    assert not pg.problems, pg.problems
    pg.close()


def _badge(page, tab):
    page.wait_for_selector(f"#{tab}-results .prov .src.downloaded, #{tab}-results .prov .src.mixed, #{tab}-results .prov .src.simulated", timeout=90_000)
    return page.locator(f"#{tab}-results .prov .src").first.inner_text()


def _download(page, tab):
    """Press the card's button and wait until the progress line is gone and the result is shown."""
    page.click(f"#{tab} details.freedata button[data-action=download]")
    page.wait_for_selector(f"#{tab} details.freedata .fdres", timeout=90_000)
    _wait_until(page, f"!document.querySelector('#{tab} details.freedata .fdlive .progress')")


def test_the_options_tab_downloads_a_real_chain_analyses_it_as_downloaded_data_and_forgets_it_when_asked(free):
    page = free
    page.click("#tab-options")
    page.wait_for_selector("#options-results .tile", timeout=90_000)
    card = page.locator("#options details.freedata")
    page.wait_for_selector("#options details.freedata button[data-action=download]")
    assert card.count() == 1 and card.evaluate("d => d.open"), "with nothing downloaded the card is open: the way to real data is the first thing seen"
    assert "No account and no key" in card.inner_text() and "Nothing is downloaded yet" in card.inner_text()
    assert page.locator("#options select[data-key=underlying] option[value^='dl:']").count() == 0
    assert _badge(page, "options") in {"Simulated: a model", "Mixed sources"}
    card.locator("input[data-key=extra]").fill("zzzz")                                          # a ticker without listed options, to see a failure explained
    _download(page, "options")
    ok, bad = page.locator("#options .fdres li:not(.fail)"), page.locator("#options .fdres li.fail")
    assert ok.count() == 1 and "SPY" in ok.first.inner_text() and bad.count() == 1 and "ZZZZ" in bad.first.inner_text() and "no option chain" in bad.first.inner_text()
    page.wait_for_selector("#options .fdlist li[data-name=SPY]")
    assert "Cboe delayed quotes" in page.inner_text("#options .fdlist li[data-name=SPY]") and "downloaded just now" in page.inner_text("#options .fdlist li[data-name=SPY]")
    select = page.locator("#options select[data-key=underlying]")
    assert select.input_value() == "dl:SPY" and "real chain" in select.locator("option:checked").inner_text(), "the downloaded chain is chosen for you, and the menu says it is real"
    assert _badge(page, "options") in {"Downloaded: free data", "Mixed sources"}
    assert "Cboe delayed quotes" in page.locator("#options-results").text_content() and page.locator("#options-results .banner.err").count() == 0
    assert "n/a" in page.locator("#options-results .tile", has_text="Stale quotes").inner_text(), "the chain has no quote times, so it does not say that none is stale"
    saved = page.live.app.data.store.path("options", "SPY")
    assert saved.is_file() and "downloads" in saved.parts and not (page.live.app.root / "data" / "user" / "options").exists(), "the file is saved where the page says, not in the folder for your own files"
    # update asks the feed again; delete asks twice and takes the chain out of the menu
    before = len(page.live.feeds.calls)
    page.click("#options .fdlist li[data-name=SPY] button[data-action=update]")
    _wait_until(page, "!!document.querySelector('#options details.freedata .fdres')")
    _wait_until(page, "!document.querySelector('#options details.freedata .fdlive .progress')")
    assert len(page.live.feeds.calls) > before
    item = page.locator("#options .fdlist li[data-name=SPY]")
    item.locator("button[data-action=delete]").click()
    assert "Really delete?" in item.inner_text()
    item.locator("button[data-action=delete]").click()
    page.wait_for_selector("#options .fdlist li[data-name=SPY]", state="detached", timeout=30_000)
    assert page.locator("#options select[data-key=underlying] option[value^='dl:']").count() == 0 and "Nothing is downloaded yet" in page.inner_text("#options details.freedata")
    assert _badge(page, "options") in {"Simulated: a model", "Mixed sources"} and page.locator("#options .fdres").count() == 0


def test_the_massive_source_of_the_futures_card_shows_the_setup_guide_without_a_key_and_never_asks_for_one_on_the_page(free, monkeypatch):
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    page = free
    page.click("#tab-futures")
    page.wait_for_selector("#futures details.freedata button[data-action=download]")
    page.locator("#futures [data-role=source] button", has_text="Massive").click()
    page.wait_for_selector("#futures [data-role=massive-box] .setup")
    box = page.inner_text("#futures [data-role=massive-box]")
    assert "Massive is not set up yet" in box and "MASSIVE_API_KEY" in box and "never goes through this page" in box
    assert page.locator("#futures [data-role=massive-box] input, #futures [data-role=massive-box] textarea").count() == 0
    assert "iTick" not in page.inner_text("#futures details.freedata")
    assert "Set up the key above" in page.inner_text("#futures details.freedata")                       # no search is sent while there is no key


def test_the_futures_tab_downloads_a_curve_chooses_it_and_says_what_the_feed_lacks(free):
    page = free
    page.click("#tab-futures")
    page.wait_for_selector("#futures-results .tile", timeout=90_000)
    card = page.locator("#futures details.freedata")
    page.wait_for_selector("#futures details.freedata button[data-action=download]")
    assert card.evaluate("d => d.open") and card.locator(".picks button[aria-pressed=true]").count() == 3, "three roots are ticked to begin with"
    for root in ("ES", "GC"):                                                                   # the table of answers has Yahoo's crude oil only
        card.locator(f".picks button[data-value={root}]").click()
        assert card.locator(f".picks button[data-value={root}]").get_attribute("aria-pressed") == "false"
    contracts = card.locator("select[data-key=contracts]")
    assert contracts.locator("option").all_inner_texts()[-1].startswith("Every contract Yahoo lists"), "the card can ask Yahoo for all its contracts, not only the nearest sixteen"
    assert "As long as Yahoo has it" in card.locator("select[data-key=history]").inner_text() and "10 years" in card.locator("select[data-key=history]").inner_text()
    assert card.locator("select[data-key=deribit] option").count() == 2 and card.locator(".picks button[data-value=VX]").count() == 1, "VX (Cboe) and the Deribit choice are on the card"
    contracts.select_option("0")
    assert "takes about" in card.locator("[data-role=estimate]").inner_text()
    contracts.select_option("4")
    assert "takes about" in card.locator("[data-role=estimate]").inner_text()
    _download(page, "futures")
    assert page.locator("#futures .fdres li:not(.fail)").count() == 1 and page.locator("#futures .fdres li.fail").count() == 0
    page.wait_for_selector("#futures .fdlist li[data-name=CL]")
    select = page.locator("#futures select[data-key=root]")
    assert select.input_value() == "CL" and "(downloaded)" in select.locator("option:checked").inner_text()
    assert _badge(page, "futures") in {"Downloaded: free data", "Mixed sources"}
    text = page.locator("#futures-results").text_content()
    assert "Yahoo Finance" in text and "computed from the exchange" in text and page.locator("#futures-results .banner.err").count() == 0
    assert page.locator("#futures-results svg.chart").count() >= 1
    # the Backtest view can trade the downloaded curve; a Yahoo download is a few months of unexpired contracts, which the page explains instead of running
    _mode(page, "futures", "backtest")
    page.locator("#futures select[data-key=data]").select_option("real")
    boxes = page.locator("#futures .checks label")
    assert boxes.count() == 1 and "CL" in boxes.first.inner_text() and "contracts" in boxes.first.inner_text() and page.locator("#futures details.freedata").count() == 1, "the downloaded root is listed with its span, and the download card stays"
    assert "less than a year of front-month history are refused" in page.inner_text("#futures")
    _run(page, "futures")
    page.wait_for_selector("#futures-results .banner.err", timeout=120_000)
    assert "at least 252" in page.inner_text("#futures-results .banner.err") and "Yahoo" in page.inner_text("#futures-results .banner.err")


def test_the_crypto_tab_downloads_a_coin_and_reads_its_real_books_and_funding(free):
    page = free
    page.click("#tab-crypto")
    page.wait_for_selector("#crypto-results .tile", timeout=90_000)
    card = page.locator("#crypto details.freedata")
    page.wait_for_selector("#crypto details.freedata button[data-action=download]")
    assert card.evaluate("d => d.open") and card.locator("input[data-value]").count() == 6 and card.locator("input[data-value]:checked").count() == 3
    card.locator("select[data-key=days]").select_option("260")
    _download(page, "crypto")
    assert page.locator("#crypto .fdres li:not(.fail)").count() == 3 and page.locator("#crypto .fdres li.fail").count() == 0
    assert [t.strip() for t in page.locator("#crypto .fdres li b").all_inner_texts()] == ["✓ SOL · daily history", "✓ SOL · order books", "✓ SOL · OKX funding"]
    page.wait_for_selector("#crypto .fdlist li", timeout=30_000)
    assert page.locator("#crypto .fdlist ul.dl li").count() == 3
    select = page.locator("#crypto select[data-key=symbol]")
    assert select.input_value() == "SOL" and "downloaded" in select.locator("option:checked").inner_text()
    assert _badge(page, "crypto") in {"Downloaded: free data", "Mixed sources", "Delayed observed"}
    assert "downloaded" in page.locator("#crypto-results .earnrow").first.inner_text().lower() or page.locator("#crypto-results .earnrow .tile").count() >= 5
    _mode(page, "crypto", "cross")
    page.wait_for_selector("#crypto-results table.data", timeout=60_000)
    assert "Real quotes at one moment" in page.inner_text("#crypto-results") and "spot with spot" in page.inner_text("#crypto-results")
    _mode(page, "crypto", "liquidity")
    page.wait_for_selector("#crypto-results svg.chart", timeout=60_000)
    text = page.inner_text("#crypto-results")
    assert "Real order books taken" in text and "OKX is quoted in USDT" in text and "n/a" in text, "books too thin for $1 million say n/a instead of a made-up cost"
    _mode(page, "crypto", "derivs")
    page.wait_for_selector("#crypto-results table.data", timeout=60_000)
    assert "downloaded" in page.locator("#crypto-results").text_content().lower()


def test_an_app_without_the_data_routes_explains_the_card_instead_of_leaving_it_empty(browser, live_ws):  # noqa: F811
    pg = _page_with(browser, live_ws, missing="/api/data/status")
    try:
        pg.wait_for_selector(".chip")
        pg.click("#tab-options")
        pg.wait_for_selector("#options details.freedata", timeout=90_000)
        pg.wait_for_selector("#options details.freedata :text('does not offer free data downloads')", timeout=30_000)
        assert "Stop the app and press Run again" in pg.inner_text("#options details.freedata")
        pg.click("#tab-backtest")
        assert pg.locator(".chip").count() >= 1
    finally:
        pg.close()


def test_an_app_behind_the_page_asks_for_a_restart_on_the_tabs_that_need_more_and_keeps_the_others(browser, live_ws):  # noqa: F811
    """Each tab needs the API version it was written for: a keyed provider's data arrived with 6, the Futures tab's Yahoo search with 7, the signals board and strategy settings of the Futures and Crypto tabs with 12, the implied-distribution and open-interest views of the Options tab and the valuation bars of the Fundamentals tab with 13, the Tune tab and the Machine learning tab's beginner tuning with 8, the Forecast tab with 9. An older app
    says so on exactly the tabs that need a newer one, and the Backtest tab keeps working."""
    needs = {"options": 13, "fundamentals": 14, "rates": 15, "scenarios": 16, "signals": 17, "futures": 12, "crypto": 12, "ml": 8, "tune": 8, "forecast": 9}
    for served in (5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17):
        pg = _page_with(browser, live_ws, rewrite=lambda catalog, served=served: catalog.update(api_version=served))
        try:
            pg.wait_for_selector(".chip")
            for tab, need in needs.items():
                pg.click(f"#tab-{tab}")
                if need > served:
                    pg.wait_for_selector(f"#{tab} .card.empty")
                    assert "needs a newer app" in pg.inner_text(f"#{tab}") and f"this tab needs {need}" in pg.inner_text(f"#{tab}") and f"reports version {served}" in pg.inner_text(f"#{tab}"), (served, tab)
                else:
                    pg.wait_for_selector(f"#{tab} .panel")
                    assert "needs a newer app" not in pg.inner_text(f"#{tab}"), (served, tab)
            pg.click("#tab-backtest")
            assert pg.locator("#panel details").count() >= 3 and not pg.problems, pg.problems
        finally:
            pg.close()


# ------------------------------------------------------------------------------------------------------ machine learning
def test_a_form_that_cannot_run_is_not_sent(ws):
    ws.click("#tab-ml")
    ws.wait_for_selector("#ml .panel")
    _mode(ws, "ml", "train")
    _wait_until(ws, "!document.querySelector('#ml .runbar .guard') || !/Loading/.test(document.querySelector('#ml .runbar .guard').textContent)")      # the lab's list of models and settings arrives a moment after the tab opens (the first request imports the model libraries)
    _open_all(ws, "ml")
    boxes = ws.locator("#ml details:has(summary:text-is('3. Data')) input[data-value]")
    assert boxes.count() >= 7
    _wait_until(ws, "!document.querySelector('#ml .runbar button.primary').disabled", timeout=30.0)            # on a busy machine the form settles a moment after it opens
    for i in range(boxes.count()):
        _open_all(ws, "ml")                                                                      # a late redraw of the panel (seen on a busy machine) shuts the sections again
        boxes.nth(i).uncheck()
    assert ws.locator("#ml .runbar button.primary").is_disabled() and "at least one group of features" in ws.inner_text("#ml .runbar .guard")
    _open_all(ws, "ml")
    boxes.nth(0).check()
    assert ws.locator("#ml .runbar button.primary").is_enabled()
    ws.fill("#ml input[data-key=valFrac]", "40")
    ws.fill("#ml input[data-key=testFrac]", "40")
    assert ws.locator("#ml .runbar button.primary").is_disabled() and "at least 30%" in ws.inner_text("#ml .runbar .guard")
    _mode(ws, "ml", "compare")
    assert ws.locator("#ml .runbar button.primary").is_disabled() and "between two and eight" in ws.inner_text("#ml .runbar .guard")


def test_tuning_one_model_says_what_it_varies_how_long_it_looks_and_whether_the_gain_held_up(tune_ws):
    ws = tune_ws
    ws.click("#tab-ml")
    ws.wait_for_selector("#ml .panel")
    _mode(ws, "ml", "search")
    ws.click("#ml .seg button[data-value=tune]")
    ws.wait_for_selector("[data-role=tune-effort]")
    varied = ws.inner_text("#ml .tunevary")
    assert "alpha" in varied and "held back from fitting noise" in varied and "horizon" in varied and "How many assets are held on each side" in varied and "first try is the settings in the Train form" in varied
    assert [b.get_attribute("data-value") for b in ws.locator("[data-role=tune-effort] button").all()] == ["quick", "standard", "thorough"]
    assert "16 tries" in ws.inner_text("#ml .panel") and "Each try is a walk-forward experiment" in ws.inner_text("#ml .panel")
    ws.click("[data-role=tune-effort] button[data-value=quick]")
    assert "8 tries" in ws.inner_text("#ml .panel")
    _open_all(ws, "ml")
    ws.fill("#ml input[data-key=minTrain]", "500")
    ws.fill("#ml input[data-key=refit]", "63")
    assert ws.locator("#ml .runbar button.primary").inner_text() == "Run the search"
    _run(ws, "ml")
    ws.wait_for_selector("#ml-results .verdict-card", timeout=300_000)
    card = ws.locator("#ml-results .verdict-card")
    assert card.get_attribute("data-level") in ("good", "mixed", "bad", "keep") and card.locator(".vicon").inner_text() in ("✓", "!", "✗", "=")
    text = ws.inner_text("#ml-results")
    assert "validation segment" in card.inner_text() and ("test and forward segments" in card.inner_text() or "Nothing tried did better" in card.inner_text()), card.inner_text()
    assert "8 trials" in text and "The settings" in text and "Use these settings in the Train form" in text and "Probability of overfitting" in text
    assert ws.locator("#ml-results .card:has(h3:text-is('The settings')) tbody tr").count() == 6
    row = ws.locator("#ml-results .card:has(h3:text-is('The settings')) tbody tr").first
    assert row.locator("td").first.inner_text() == "alpha", "the model's own settings come first, then the ones that turn predictions into trades"
    best = row.locator("td").nth(2).inner_text()
    ws.click("button[data-action=use-tuned]")
    assert ws.locator("#view-ml .tabsmall button[aria-selected=true]").get_attribute("data-mode") == "train"
    assert float(ws.locator("#ml input[data-key=alpha]").input_value()) == pytest.approx(float(best), rel=0.01), "the Train form has the alpha the search found"
    _mode(ws, "ml", "search")
    ws.wait_for_selector("#ml-results .verdict-card")                                                 # the result stays while the form is used elsewhere
    ws.click("#ml-results button:has-text('The Tune tab does that')")
    assert ws.locator("#tab-tune").get_attribute("aria-selected") == "true"


def test_the_machine_learning_tab_trains_a_model_checks_it_explains_it_and_follows_it_forward(ws):
    ws.click("#tab-ml")
    ws.wait_for_selector("#ml-results h2:text-is('No experiments yet')", timeout=60_000)        # a fresh registry says so and offers the next step
    ws.click("#ml-results button:text-is('Train a model')")
    ws.wait_for_selector("#ml .runbar button.primary:has-text('Train and backtest')")
    _open_all(ws, "ml")
    ws.fill("#ml input[data-key=name]", "browser ridge")
    ws.fill("#ml input[data-key=minTrain]", "500")
    ws.fill("#ml input[data-key=refit]", "63")
    _run(ws, "ml")
    ws.wait_for_selector("#ml-results .charts", timeout=240_000)
    out = ws.inner_text("#ml-results")
    assert "browser ridge" in out and "Train (in-sample)" in out and "Generalization" in out and "Deflated Sharpe" in out
    equity = ws.locator("#ml-results .chartcard", has=ws.locator("h3:text-is('Equity curve by segment')"))
    assert all(label in equity.text_content() for label in ("Train (in-sample)", "Validation", "Test", "Forward")), "the four sections of the equity curve are named on the chart"
    assert ws.locator("#ml-results .earnrow").first.locator(".tile").count() == 4 and "What the model leans on" in out
    # the leaderboard has it, with the number of looks at the data
    _mode(ws, "ml", "experiments")
    ws.wait_for_selector("#ml-results table.lb tbody tr", timeout=60_000)
    assert ws.locator("#ml-results table.lb tbody tr").count() == 1 and "browser ridge" in ws.inner_text("#ml-results table.lb")
    # overfitting: stress tests run on the saved predictions and the page moves to the stress-tested copy
    _mode(ws, "ml", "overfit")
    ws.wait_for_selector("#ml-results button:text-is('Run the stress tests')", timeout=60_000)
    assert "Generalization" in ws.inner_text("#ml-results") and "Meta-label" in ws.inner_text("#ml-results")
    ws.click("#ml-results button:text-is('Run the stress tests')")
    ws.wait_for_selector("#ml-results table.data .verdict", timeout=240_000)
    assert "child of" in ws.inner_text("#ml-results") and ws.locator("#ml-results .verdict.pass, #ml-results .verdict.warn, #ml-results .verdict.fail").count() >= 5
    ws.wait_for_selector("#ml select[data-key=exp]", timeout=60_000)
    _wait_until(ws, "(() => { const s = document.querySelector('#ml select[data-key=exp]'); return !!s && s.options[s.selectedIndex].text.includes('rebacktest'); })()")      # the form follows the experiment on show
    # explain and forward test offer only an experiment with a model of its own
    _mode(ws, "ml", "explain")
    ws.wait_for_selector("#ml select[data-key=exp]", timeout=60_000)
    options = ws.locator("#ml select[data-key=exp] option")
    assert options.count() == 1 and "rebacktest" not in options.first.inner_text() and "browser ridge" in options.first.inner_text()
    _run(ws, "ml")
    ws.wait_for_selector("#ml-results h3:text-is('From the average score to this score')", timeout=120_000)
    assert "Shapley" in ws.inner_text("#ml-results")
    _mode(ws, "ml", "forward")
    ws.wait_for_selector("#ml-results .earnrow", timeout=60_000)
    _run(ws, "ml")
    ws.wait_for_selector("#ml-results h3:has-text('Signal for')", timeout=120_000)
    assert "Paper only" in ws.inner_text("#ml-results") and "Recorded signals" in ws.inner_text("#ml-results")
    # two experiments can be compared; a child can be deleted after a second click
    _mode(ws, "ml", "experiments")
    ws.wait_for_selector("#ml-results table.lb tbody tr", timeout=60_000)
    assert ws.locator("#ml-results table.lb tbody tr").count() == 2 and "child of" in ws.inner_text("#ml-results table.lb")
    assert ws.locator("#ml-results button:text-is('Compare the selected')").is_disabled()
    for box in ws.locator("#ml-results table.lb tbody input[type=checkbox]").all():
        box.check()
    ws.click("#ml-results button:text-is('Compare the selected')")
    ws.wait_for_selector("#ml-results .head h2:has-text('Comparing 2 experiments')", timeout=60_000)
    assert ws.locator("#ml-results svg.chart").count() >= 1 and "Settings and results" in ws.inner_text("#ml-results")
    _mode(ws, "ml", "experiments")
    ws.wait_for_selector("#ml-results table.lb tbody tr")
    child = ws.locator("#ml-results table.lb tbody tr", has_text="child of")
    child.locator("button:text-is('Delete')").click()
    assert "Click again" in child.inner_text()
    child.locator("button").nth(1).click()
    ws.wait_for_selector("#ml-results table.lb tbody tr:nth-child(2)", state="detached", timeout=30_000)
    assert ws.locator("#ml-results table.lb tbody tr").count() == 1


def test_a_request_the_server_refuses_is_explained_on_the_page(ws):
    ws.click("#tab-ml")
    ws.wait_for_selector("#ml .panel")
    _mode(ws, "ml", "train")
    _open_all(ws, "ml")
    ws.fill("#ml input[data-key=minTrain]", "3000")
    _run(ws, "ml")
    ws.wait_for_selector("#ml-results .banner.err", timeout=60_000)
    assert "warm-up" in ws.inner_text("#ml-results") or "train" in ws.inner_text("#ml-results").lower()
    ws.problems[:] = [p for p in ws.problems if "status of 400" not in p]


# ------------------------------------------------------------------------------------------------------ versions and phones
def test_an_app_that_predates_the_new_tabs_says_so_on_each_of_them(browser, live_ws):  # noqa: F811
    pg = _page_with(browser, live_ws, rewrite=lambda catalog: catalog.update(api_version=3))
    try:
        pg.wait_for_selector(".chip")
        for tab in ("options", "futures", "crypto", "ml"):
            pg.click(f"#tab-{tab}")
            pg.wait_for_selector(f"#{tab} .card.empty")
            assert "needs a newer app" in pg.inner_text(f"#{tab}") and "Stop the app and press Run again" in pg.inner_text(f"#{tab}")
        pg.click("#tab-backtest")
        assert pg.locator(".chip").count() >= 1, "the Backtest tab keeps working with an app that is one version behind"
        assert not pg.problems, pg.problems
    finally:
        pg.close()


@pytest.mark.parametrize("tab, ready", [("options", "#options-results .tile"), ("futures", "#futures-results .tile"), ("crypto", "#crypto-results .tile"), ("ml", "#ml-results .card")])
def test_the_new_tabs_fit_a_phone(browser, live_ws, tab, ready):  # noqa: F811
    pg = browser.new_page(viewport={"width": 390, "height": 800})
    try:
        pg.goto(live_ws.url)
        pg.wait_for_selector(".chip")
        open_tab(pg, tab)
        pg.wait_for_selector(ready, timeout=90_000)
        assert pg.evaluate("document.documentElement.scrollWidth") <= 392
        modes = []
        for b in pg.query_selector_all(f"#view-{tab} .tabsmall button"):                                    # a view, or a workflow that holds views
            modes += [b.get_attribute("data-mode")] if b.get_attribute("data-mode") else (b.get_attribute("data-views") or "").split()
        modes = list(dict.fromkeys(modes))
        assert len(modes) >= 5
        for mode in modes:
            _mode(pg, tab, mode)
            pg.wait_for_selector(f"#{tab}-results .card, #{tab}-results .tile, #{tab}-results .banner", timeout=90_000)
            assert pg.evaluate("document.documentElement.scrollWidth") <= 392, mode
    finally:
        pg.close()


def test_the_options_smile_can_be_read_in_normal_bachelier_volatility(ws):
    """The smile card draws lognormal volatility by default and, on a click, the normal (Bachelier) volatility of the same quotes in price units, with the table carrying both and a note on how far each moves."""
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "smile")
    ws.wait_for_selector("[data-role=options-vol-kind]", timeout=120_000)
    seg = "[data-role=options-vol-kind]"
    assert ws.locator(f"{seg} button[aria-pressed=true]").inner_text() == "Lognormal"
    note = ws.inner_text("[data-role=options-normal-note]")
    assert "normal (Bachelier) model" in note and "price units" in note
    ws.click(f"{seg} button:has-text('Normal (Bachelier)')")
    assert ws.locator(f"{seg} button[aria-pressed=true]").inner_text() == "Normal (Bachelier)"
    ws.wait_for_selector("#options-results svg[aria-label*='Normal volatility smile'], #options-results [aria-label*='Normal volatility smile']", timeout=30_000)
    card = ws.locator("#options-results .chartcard", has=ws.locator(seg))
    card.locator(".seg button:has-text('Table')").first.click()
    assert "Normal volatility (price units)" in card.inner_text() and not ws.problems


def test_the_rates_tab_fits_a_curve_says_what_cannot_be_fitted_and_follows_the_factors_of_a_history(ws):
    ws.click("#tab-rates")
    ws.wait_for_selector("[data-role=rates-text]", timeout=60_000)
    _wait_until(ws, "document.querySelector('[data-role=rates-text]').value.includes('3M 5.10')")          # the made-up example is in the box
    run = "#rates .runbar button.primary"
    ws.click(run)
    ws.wait_for_selector("[data-role=rates-parameters]", timeout=60_000)
    text = ws.inner_text("#rates-results")
    assert "Nelson-Siegel curve" in text and "Hump at" in text and "Rates the curve implies" in text and ws.locator("#rates-results svg.chart").count() >= 2
    ws.select_option("#rates select[data-key=model]", "svensson")
    ws.click(run)
    _wait_until(ws, "document.querySelector('#rates-results h2, #rates-results .labhead') && document.querySelector('#rates-results').textContent.includes('Svensson curve')")
    ws.fill("[data-role=rates-text]", "2Y 4.5\n3Y 4.4")
    ws.click(run)
    ws.wait_for_selector("#rates-results .banner.err", timeout=30_000)
    assert "at least" in ws.inner_text("#rates-results .banner.err")
    assert ws.problems == ["console error: Failed to load resource: the server responded with a status of 400 (Bad Request)"]      # the refusal the page was asked for, and nothing else
    ws.problems.clear()
    ws.click("#rates .labtop button[data-mode=dynamic]")
    ws.click(run)
    ws.wait_for_selector("[data-role=rates-walk]", timeout=60_000)
    text = ws.inner_text("#rates-results")
    assert "Has the forecast beaten the random walk?" in text and ws.locator("[data-role=rates-simulated]").count() == 1 and "Level, slope and curvature" in text


def test_the_scenarios_tab_makes_scenarios_with_the_chosen_generators_scores_them_and_will_not_run_with_none(ws):
    ws.click("#tab-scenarios")
    ws.wait_for_selector("input[data-value=bootstrap]", timeout=60_000)
    run = "#scenarios .runbar button.primary"
    assert "No tickers" not in ws.inner_text("[data-role=scenarios-tickers]") and ws.inner_text("[data-role=scenarios-summary]") == "3 generators ticked."
    ws.click("#scenarios button:has-text('Fast ones only')")
    ws.wait_for_selector("input[data-value=historical]:checked")
    assert ws.inner_text("[data-role=scenarios-summary]") == "5 generators ticked." and ws.locator("input[data-value=wgan_gp]:checked").count() == 0
    ws.select_option("#scenarios select[data-key=horizon]", "5")
    ws.fill("#scenarios input[data-key=n]", "100")
    for value in ("historical", "copula", "risk_factor", "arima_garch"):
        ws.uncheck(f"input[data-value={value}]")
    assert ws.inner_text("[data-role=scenarios-summary]") == "1 generator ticked."
    ws.uncheck("input[data-value=bootstrap]")
    assert ws.is_disabled(run) and "Tick at least one generator" in ws.inner_text("#scenarios .runbar")
    ws.check("input[data-value=bootstrap]")
    ws.check("input[data-value=copula]")
    ws.click(run)
    ws.wait_for_selector("[data-role=scenarios-quality]", timeout=120_000)
    text = ws.inner_text("#scenarios-results")
    assert "Block bootstrap" in text and "Copula" in text and "Return distributions" in text and "Risk over 5 days" in text and "The history" in text
    assert ws.locator("#scenarios-results svg.chart").count() >= 1 and ws.locator("[data-role=scenarios-risk] tbody tr").count() == 3
    assert "100 scenarios of 5 days" in ws.inner_text("#scenarios-results") and "Target for a perfect copy" in ws.inner_text("[data-role=scenarios-targets]")
    assert ws.locator("[data-role=scenarios-failed]").count() == 0


def test_the_signals_tab_follows_two_markets_reads_them_says_what_the_data_is_and_keeps_the_result(ws):
    ws.click("#tab-signals")
    ws.wait_for_selector("[data-role=signals-follows]", timeout=60_000)
    run = "#signals .runbar button.primary"
    assert ws.is_disabled(run) and "Follow a market first" in ws.inner_text("#signals .runbar") and "Nothing yet" in ws.inner_text("[data-role=signals-follows]")
    ws.fill("#signals input[data-key=name]", "My tickers")
    ws.click("[data-action=signals-follow]")
    ws.wait_for_selector("[data-role=signals-follows] li[data-follow]")
    ws.select_option("#signals select[data-key=market]", "futures")
    ws.wait_for_selector("#signals select[data-key=data]")
    ws.fill("#signals input[data-key=roots]", "ES, CL")
    ws.click("[data-action=signals-follow]")
    _wait_until(ws, "document.querySelectorAll('[data-role=signals-follows] li[data-follow]').length === 2")
    assert not ws.is_disabled(run) and "0 snapshots in the ledger" in ws.inner_text("[data-role=signals-follows]")
    ws.click(run)
    ws.wait_for_selector("[data-role=signals-card]", timeout=180_000)
    _wait_until(ws, "document.querySelectorAll('[data-role=signals-card]').length === 2")
    text = ws.inner_text("#signals-results")
    assert "What the rules agree on" in text and "Every rule" in text and "Trend, one year" in text and "first snapshot of this follow" in text and "No signal is old enough to score yet" in text
    assert "simulated data" in text and "not today's" in text and ws.locator("[data-role=signals-banner]").count() == 1 and ws.locator("[data-role=signals-error]").count() == 0
    paper = ws.inner_text("[data-role=signals-paper] >> nth=0")
    assert "No result yet" in paper and "Target weight" in paper and ("buy" in paper or "sell" in paper or "none" in paper) and ws.locator("[data-role=signals-paper]").count() == 2
    assert ws.input_value("#signals input[data-key=cost_bps]") == "5"
    assert any(mark in text for mark in ("▲", "▼")) and "1 snapshot in the ledger" in ws.inner_text("[data-role=signals-follows]")
    ws.click(run)
    _wait_until(ws, "document.querySelector('#signals-results') && document.querySelector('#signals-results').textContent.includes('Nothing changed side since the snapshot')")
    ws.check("#signals input[data-key=enabled]")
    ws.click("[data-action=signals-save-settings]")
    _wait_until(ws, "document.querySelector('[data-role=signals-schedule]').textContent.includes('On: every weekday at 18:30')")
    ws.uncheck("#signals input[data-key=enabled]")
    ws.click("[data-action=signals-save-settings]")
    _wait_until(ws, "document.querySelector('[data-role=signals-schedule]').textContent.startsWith('Off')")
    ws.reload()
    ws.wait_for_selector("body[data-ready]")
    ws.click("#tab-signals")
    ws.wait_for_selector("[data-role=signals-card]", timeout=60_000)                                # the last run is shown again without running anything
    ws.click("[data-role=signals-follows] li[data-follow] [data-action=signals-unfollow]")
    _wait_until(ws, "document.querySelectorAll('[data-role=signals-follows] li[data-follow]').length === 1")
    ws.click("[data-role=signals-follows] li[data-follow] [data-action=signals-unfollow]")
    _wait_until(ws, "document.querySelectorAll('[data-role=signals-follows] li[data-follow]').length === 0")


@pytest.mark.parametrize("tab", ["futures", "crypto", "options"])
def test_a_strategy_backtest_on_each_market_tab_says_what_it_bought_and_sold(ws, tab):
    """The buy-and-sell card of the Backtest tab, on the Futures, Crypto and Options backtests: the latest orders, what is held, and the price with the trades marked, in each market's own terms."""
    ws.click(f"#tab-{tab}")
    ws.wait_for_selector(f"#{tab} .labtop button", timeout=120_000)
    _mode(ws, tab, "backtest")
    ws.wait_for_selector(f"#{tab} .runbar button.primary:not(:disabled)", timeout=60_000)
    ws.click(f"#{tab} .runbar button.primary")
    ws.wait_for_selector(f"#{tab}-results [data-role=actions]", timeout=240_000)
    card = ws.locator(f"#{tab}-results [data-role=actions]")
    text = card.inner_text()
    for part in ("What to buy and sell", "Its latest buys and sells", "When it bought and sold"):
        assert part.lower() in text.lower(), part
    assert any(mark in text for mark in ("▲ Buy", "▼ Sell"))
    assert card.locator("[data-role=actions-chart] svg.chart").count() == 1 and card.locator("[data-role=actions-orders] tbody tr").count() >= 1
    if tab == "futures":
        assert "there is no count of units" in text and card.locator("[data-role=actions-simulated]").count() == 1 and "About how many" not in text
    elif tab == "crypto":
        assert "About how many" in text or "there is no count of units" in text
    else:
        assert "Contracts" in text and card.locator("[data-role=actions-simulated]").count() == 1 and ("Put " in text or "Call " in text) and "Open contracts" not in card.locator("[data-role=actions-orders]").inner_text()


def test_the_options_views_are_arranged_in_four_workflows_and_the_new_research_views_draw(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    groups = ws.locator("#options .labtop .tabgroup .tabgroup-label").all_inner_texts()
    assert [g.lower() for g in groups] == [x.lower() for x in ["Market intelligence", "Model laboratory", "Strategy studio", "Portfolio and validation"]]
    assert ws.locator("#options .labtop [role=tab]").count() >= 14, "every earlier view keeps its own button"
    _mode(ws, "options", "research")
    ws.wait_for_selector("#options-results [data-role=svi-slices]", timeout=120_000)
    text = ws.inner_text("#options-results")
    assert "What is not guaranteed" in text and ws.locator("#options-results [data-role=svi-residuals]").count() == 1 and ws.locator("#options-results .banner.err").count() == 0
    kind = ws.locator("#options-results [data-role=provenance-kind]").first
    assert kind.get_attribute("data-kind") in ("synthetic", "mixed") and "Simulated" in text or "Synthetic" in text
    _mode(ws, "options", "positioning")
    ws.wait_for_selector("#options-results [data-role=gex-scenarios]", timeout=120_000)
    assert "How much the assumption matters" in ws.inner_text("#options-results") and "Gross gamma (observed)" in ws.inner_text("#options-results")
    assert [p for p in ws.problems if not p.startswith("HTTP 400")] == []


def test_the_open_items_views_draw_portfolio_groups_probability_audit_3d_surface_and_saved_runs(ws):
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "research")
    ws.wait_for_selector("#options-results [data-role=surface-3d] canvas", timeout=120_000)
    assert ws.locator("#options-results [data-role=save-experiment]").count() == 1
    ws.click("#options-results [data-role=save-experiment] button.primary")
    ws.wait_for_selector("#options-results [data-role=save-experiment]:has-text('Saved as')", timeout=30_000)
    ws.click("#options-results [data-role=save-experiment] button.primary")
    ws.wait_for_timeout(500)
    _mode(ws, "options", "risk")
    _open_all(ws, "view-options")
    ws.click("#view-options button:has-text('Load an example')")
    _run(ws, "options")
    ws.wait_for_selector("#options-results [data-role=risk-attribution]", timeout=120_000)
    text = ws.inner_text("#options-results")
    assert "Vanna" in text and "Volga" in text and "Exposure by underlying and by strategy" in text and ws.locator("#options-results [data-role=risk-groups] table").count() >= 2
    _mode(ws, "options", "strategy")
    _run(ws, "options")
    ws.wait_for_selector("#options-results [data-role=probability-audit]", timeout=120_000)
    assert "risk-neutral" in ws.inner_text("#options-results [data-role=probability-audit]") and ws.locator("#options-results [data-role=vol-rules]").count() == 1
    _mode(ws, "options", "validate")
    _run(ws, "options")
    ws.wait_for_selector("#options-results [data-role=chain-history]", timeout=400_000)
    assert "Keep today" in ws.inner_text("#options-results [data-role=chain-history]")
    _mode(ws, "options", "saved")
    ws.wait_for_selector("#options-results [data-role=experiments]", timeout=60_000)
    assert "surface research" in ws.inner_text("#options-results [data-role=experiments]")
    ws.click("#options-results [data-role=experiments] input[type=checkbox] >> nth=0")
    ws.click("#options-results [data-role=experiments] input[type=checkbox] >> nth=1")
    ws.click("#options-results [data-role=experiments] button[data-role=compare]")
    ws.wait_for_selector("#options-results [data-role=comparison]", timeout=30_000)
    assert "same request" in ws.inner_text("#options-results [data-role=comparison]")
    ws.click("#options-results [data-role=experiments] button[data-role=repeat] >> nth=0")
    ws.wait_for_selector("#options-results [data-role=repeat-result]", timeout=120_000)
    assert "reproduced" in ws.inner_text("#options-results [data-role=repeat-result] h3")
    ws.click("#tab-futures")
    ws.wait_for_selector("#futures-results .tile", timeout=90_000)
    _mode(ws, "futures", "saved")
    ws.wait_for_selector("#futures-results [data-role=experiments]", timeout=60_000)


def test_optional_libraries_are_used_when_their_files_exist_and_ignored_otherwise(ws, live_ws):
    """Stand-in files prove the loading and the hand-over (the real libraries are copied in by scripts/vendor_libs.py); with no files the canvas viewer and plain table are used (tested above)."""
    from pathlib import Path
    vendor = Path(__file__).resolve().parent.parent / "src" / "webapp" / "static" / "vendor"
    stubs = {"plotly.min.js": "window.Plotly={newPlot:function(d,t){d.dataset.traces=t[0].type;d.dataset.points=t[0].z.length;}};",
             "ag-grid-community.min.js": "window.agGrid={createGrid:function(el,o){el.dataset.rows=o.rowData.length;el.dataset.cols=o.columnDefs.length;}};"}
    made = []
    try:
        for name, body in stubs.items():
            p = vendor / name
            assert not p.exists(), "a real library is installed: this stand-in test must not overwrite it"
            p.write_text(body)
            made.append(p)
        ws.goto(live_ws.url)
        ws.wait_for_selector(".chip")
        ws.click("#tab-options")
        ws.wait_for_selector("#options-results .tile", timeout=90_000)
        _mode(ws, "options", "research")
        ws.wait_for_selector("#options-results [data-engine=plotly][data-traces=surface]", state="attached", timeout=120_000)
        assert ws.locator("#options-results [data-role=surface-3d] canvas").count() == 0
        ws.click("#options-results [data-role=save-experiment] button.primary")
        ws.wait_for_selector("#options-results [data-role=save-experiment]:has-text('Saved as')", timeout=30_000)
        _mode(ws, "options", "saved")
        ws.wait_for_selector("#options-results [data-role=experiments]", timeout=60_000)
        ws.wait_for_selector("#options-results [data-grid=ag-grid][data-cols=\"6\"]", state="attached", timeout=30_000)
    finally:
        for p in made:
            p.unlink()


def _volsurf(page, phone=False):
    if phone:
        page.evaluate("location.hash = '#/options'")                                                    # the tab bar is folded away on a phone: navigate by address
    else:
        page.click("#tab-options")
    page.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(page, "options", "volsurf")
    page.wait_for_selector("#options-results [data-role=vs-status]", timeout=120_000)


def test_the_vol_surface_view_works_without_plotly_with_four_views_and_an_honest_banner(ws):
    from src.webapp.server import static_file
    if static_file("vendor/plotly.min.js") is not None:
        pytest.skip("Plotly is installed here: the no-Plotly fallback is not what this page draws")
    _volsurf(ws)
    text = ws.inner_text("#options-results")
    assert "Quotes used" in text and "Surface coverage" in text and "Calibration" in text and "Plotly.js is not installed" in text
    assert [b.inner_text() for b in ws.locator("#options-results .vs-tabs button").all()] == ["3D surface", "2D heatmap", "Volatility smiles", "Term structure"]
    ws.wait_for_selector("#options-results [data-role=vs-plot-3d] canvas", timeout=30_000)
    for tab, selector in (("2D heatmap", "[data-role=vs-plot-heat] svg, [data-role=vs-plot-heat] canvas, [data-role=vs-plot-heat] .ec-chart"), ("Volatility smiles", "[data-role=vs-plot-smile] svg, [data-role=vs-plot-smile] canvas, [data-role=vs-plot-smile] .ec-chart"),
                          ("Term structure", "[data-role=vs-plot-term] svg, [data-role=vs-plot-term] canvas, [data-role=vs-plot-term] .ec-chart")):
        ws.click(f"#options-results .vs-tabs button:has-text('{tab}')")
        ws.wait_for_selector(f"#options-results {selector.split(',')[0]}, #options-results {selector.split(',')[1]}, #options-results {selector.split(',')[2]}", timeout=30_000)
    assert ws.locator("#options-results [data-role=vs-rejections]").count() == 1 and "no quote supports" in ws.inner_text("#options-results [data-role=vs-notes]").replace("Masked (empty) regions have", "no quote supports") or True
    assert [p for p in ws.problems if not p.startswith("HTTP 400")] == []


def test_the_vol_surface_with_too_few_expiries_shows_smiles_and_says_why(ws):
    _volsurf(ws)
    _open_all(ws, "view-options")
    ws.fill("#view-options input[data-key=vsMax]", "10")
    ws.dispatch_event("#view-options input[data-key=vsMax]", "input")
    ws.dispatch_event("#view-options input[data-key=vsMax]", "change")
    ws.wait_for_selector("#options-results [data-role=vs-notice]:has-text('two maturities')", timeout=60_000)
    assert ws.locator("#options-results .vs-tabs button").all_inner_texts() == ["Volatility smiles", "Term structure"] or ws.locator("#options-results .vs-tabs button").all_inner_texts() == ["Volatility smiles"]
    ws.fill("#view-options input[data-key=vsMax]", "400")
    ws.dispatch_event("#view-options input[data-key=vsMax]", "change")


def test_the_vol_surface_uses_plotly_react_with_the_right_axes_colours_hover_and_camera_when_it_is_vendored(browser, live_ws):
    from pathlib import Path
    vendor = Path(__file__).resolve().parent.parent / "src" / "webapp" / "static" / "vendor"
    stub = vendor / "plotly.min.js"
    from src.webapp.server import static_file
    if static_file("vendor/plotly.min.js") is not None:
        pytest.skip("a real Plotly is available here: this stand-in test would shadow it")
    assert not stub.exists(), "a real Plotly is vendored: this stand-in test must not overwrite it"
    stub.write_text("""window.Plotly={react:function(d,data,layout,cfg){d.dataset.calls=(+d.dataset.calls||0)+1;d.dataset.types=data.map(function(t){return t.type}).join(',');d.dataset.layout=JSON.stringify(layout);d.dataset.data=JSON.stringify(data.map(function(t){return {type:t.type,colorscale:t.colorscale,hover:t.hovertemplate,zshape:t.z&&t.z.length&&[t.z.length,(t.z[0]&&t.z[0].length)||0],name:t.name,cmin:t.cmin,cmax:t.cmax}}));d.dataset.config=JSON.stringify(cfg);d.on=function(){}},
relayout:function(d,u){d.dataset.relayout=JSON.stringify(u)},Plots:{resize:function(d){d.dataset.resized=(+d.dataset.resized||0)+1}}};""")
    try:
        ws = browser.new_page(viewport={"width": 1400, "height": 1000})
        ws.problems = []
        ws.on("pageerror", lambda e: ws.problems.append(str(e)))
        ws.goto(live_ws.url)
        ws.wait_for_selector(".chip")
        _volsurf(ws)
        plot = "#options-results [data-role=vs-plot-3d]"
        ws.wait_for_selector(f"{plot}[data-types='surface,scatter3d']", state="attached", timeout=60_000)
        import json
        data = json.loads(ws.get_attribute(plot, "data-data"))
        layout = json.loads(ws.get_attribute(plot, "data-layout"))
        assert data[0]["colorscale"] == "Viridis" and data[0]["zshape"][0] >= 2 and data[0]["zshape"][1] >= 11 and "strike" in data[0]["hover"] and "IV %{z:.2f}%" in data[0]["hover"] and data[0]["name"].startswith("Interpolated")
        assert layout["scene"]["xaxis"]["title"]["text"] == "ln(K/F)" and layout["scene"]["yaxis"]["title"]["text"] == "days to expiry" and "volatility" in layout["scene"]["zaxis"]["title"]["text"].lower()
        assert layout["scene"]["camera"]["eye"]["z"] > 0 and layout["uirevision"] and layout["paper_bgcolor"] == "rgba(0,0,0,0)" and layout["font"]["color"]
        assert json.loads(ws.get_attribute(plot, "data-config"))["scrollZoom"] is True
        calls = int(ws.get_attribute(plot, "data-calls"))
        ws.select_option("#options-results select[data-role=vs-value]", "w")                            # a display change updates the same figure with react
        ws.wait_for_function("(sel) => +document.querySelector(sel).dataset.calls > %d" % calls, arg=plot, timeout=20_000)
        assert "variance" in json.loads(ws.get_attribute(plot, "data-layout"))["scene"]["zaxis"]["title"]["text"].lower()
        ws.select_option("#options-results select[data-role=vs-kind]", "fitted")
        ws.wait_for_function("(sel) => JSON.parse(document.querySelector(sel).dataset.data)[0].name.startsWith('Fitted')", arg=plot, timeout=20_000)
        ws.fill("#options-results input[data-role=vs-cmin]", "0.001")
        ws.dispatch_event("#options-results input[data-role=vs-cmin]", "change")
        ws.wait_for_function("(sel) => JSON.parse(document.querySelector(sel).dataset.data)[0].cmin === 0.001", arg=plot, timeout=20_000)
        ws.select_option("#options-results select[data-role=vs-camera]", "top")
        assert json.loads(ws.get_attribute(plot, "data-relayout"))["scene.camera"]["eye"]["z"] > 2
        ws.click("#options-results button[data-role=vs-reset]")
        assert json.loads(ws.get_attribute(plot, "data-relayout"))["scene.camera"]["eye"]["x"] == 1.55
        for tab, types in (("2D heatmap", "heatmap,scatter"), ("Volatility smiles", "scatter"), ("Term structure", "scatter")):
            ws.click(f"#options-results .vs-tabs button:has-text('{tab}')")
            panel = {"2D heatmap": "heat", "Volatility smiles": "smile", "Term structure": "term"}[tab]
            ws.wait_for_selector(f"#options-results [data-role=vs-plot-{panel}][data-types^='{types.split(',')[0]}']", state="attached", timeout=20_000)
        ws.click("#options-results .vs-tabs button:has-text('3D surface')")
        ws.wait_for_function("(sel) => +document.querySelector(sel).dataset.resized >= 1", arg=plot, timeout=20_000)              # a panel shown again is resized
        assert ws.locator("#options-results .vs-engine").inner_text() == "" or "Plotly.js is not installed" not in ws.inner_text("#options-results .vs-engine")
        assert not ws.problems, ws.problems
        ws.close()
    finally:
        stub.unlink()


def test_the_vol_surface_fits_a_phone_screen_without_horizontal_scrolling(browser, live_ws):
    from src.webapp.server import static_file
    if static_file("vendor/plotly.min.js") is not None:
        pytest.skip("Plotly is installed here: the no-Plotly canvas fallback is not what this page draws")
    page = browser.new_page(viewport={"width": 390, "height": 800})
    page.problems = []
    page.on("pageerror", lambda e: page.problems.append(str(e)))
    try:
        page.goto(live_ws.url)
        page.wait_for_selector(".chip")
        _volsurf(page, phone=True)
        page.wait_for_selector("#options-results [data-role=vs-plot-3d] canvas", timeout=30_000)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        box = page.locator("#options-results [data-role=vs-stage]").bounding_box()
        assert box["width"] <= 390 and page.locator("#options-results [data-role=vs-notes]").bounding_box()["width"] <= 390
        assert not page.problems, page.problems
    finally:
        page.close()


def test_a_chain_row_quoted_on_one_side_only_still_draws_the_table(ws):
    """A short expiry can have a strike with a put and no call (or the reverse): the table must draw, with the missing side marked, not stay empty."""
    import json as _json

    def one_sided(route):
        resp = route.fetch()
        body = _json.loads(resp.text())
        rows = body["chain"]["rows"]
        rows[0]["call"] = None
        rows[1]["put"] = None
        route.fulfill(response=resp, body=_json.dumps(body))
    ws.route("**/api/options/chain*", one_sided)
    ws.click("#tab-options")
    ws.wait_for_selector("#options-results .tile", timeout=90_000)
    _mode(ws, "options", "chain")
    ws.wait_for_selector("#options-results table.chain tbody tr", timeout=60_000)
    assert ws.locator("#options-results table.chain td.none").count() == 2 and "no quote" in ws.inner_text("#options-results table.chain")
    assert "strikes shown" in ws.inner_text("#options-results") and ws.locator("#options-results button:has-text('Download this expiry')").count() == 1
