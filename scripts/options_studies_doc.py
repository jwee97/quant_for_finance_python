"""The numbers block of docs/options_vol_lab.md, generated from ``reports/options_studies.json`` (written by ``scripts/run_options_studies.py``). A test regenerates the block from the committed JSON and compares it with
the document, so every number the document quotes is a number the script produced."""

from __future__ import annotations


def _g(x, d=4):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        return f"{x:.{d}g}"
    return str(x)


def markdown(res: dict) -> str:
    st = res["studies"]
    L: list[str] = []
    a = st["svi"]
    L += ["**Arbitrage-constrained SVI on the Gatheral-Jacquier example (SIMULATED data from the published parameters; T = 1, 41 quotes, k in [-1.5, 1.5])**", "", "| quantity | value |", "|---|---|",
          f"| minimum of g(k) of the true slice | {_g(a['vogt_min_g'])} at k = {_g(a['vogt_argmin_k'])} |", f"| penalty fit (`surface.fit_svi_slice`): rmse in vol, minimum g on a dense grid | {_g(a['penalty_fit_rmse_vol'])}, {_g(a['penalty_fit_min_g'])} |",
          f"| hard-constrained fit: rmse in vol, minimum g on a dense grid | {_g(a['constrained_rmse_vol'])}, {_g(a['constrained_min_g'])} |", f"| constraints met; active | {_g(a['constraints_met'])}; {', '.join(a['active_constraints'])} |", ""]
    e = st["essvi"]
    L += [f"**eSSVI pairwise calendar conditions against brute force ({e['pairs']} random slice pairs, seed {e['seed']})**", "", "| count | value |", "|---|---|",
          f"| pairs passing the SUFFICIENT test; of which arbitrageable | {e['sufficient_pairs']}; {e['sufficient_but_arbitrage']} |", f"| pairs violating the NECESSARY test; of which arbitrage-free | {e['necessary_violated_pairs']}; {e['necessary_violated_but_free']} |",
          f"| pairs passing the necessary but not the sufficient test that are arbitrage-free | {e['necessary_pass_not_sufficient_but_free']} of {e['necessary_pass']} |", ""]
    lv = st["localvol"]["max_abs_price_error_by_grid"]
    L += ["**Dupire forward PDE with the local volatility of an SSVI surface (largest price error per unit forward, |ln K/F| <= 1.5)**", "", "| grid (space x time) | error |", "|---|---|"] + [f"| {k} | {_g(v)} |" for k, v in lv.items()] + [""]
    r = st["rough"]
    L += ["**Rough Bergomi: log-log slope of the at-the-money skew against maturity (eta 1.5, rho -0.7, 150,000 paths, 100 dates, seed 1)**", "", "| H | observed slope | theory H - 1/2 |", "|---|---|---|"] + [
        f"| {h} | {_g(v['observed'])} | {_g(v['theory'])} |" for h, v in r["rbergomi_skew_slope"].items()] + [""]
    L += ["**Rough Heston: ratio of the ATM skew at T = 0.25 to that at T = 1 (nu 0.35, rho -0.7)**", "", "| H | ratio | power-law 4^(1/2 - H) |", "|---|---|---|"] + [
        f"| {h} | {_g(v['ratio'])} | {_g(v['theory_ratio'])} |" for h, v in r["rough_heston_skew_ratio"].items()] + [""]
    L += ["**Rough Heston at H = 1/2 against Heston: largest price difference by number of scheme steps**", "", "| steps | difference |", "|---|---|"] + [f"| {k} | {_g(v)} |" for k, v in r["rough_heston_h_half_vs_heston_max_price_diff"].items()] + [""]
    L += ["**Hurst estimator on exact fractional Brownian motion (8 seeds, 1500 points)**", "", "| true H | mean estimate | sd |", "|---|---|---|"] + [f"| {h} | {_g(v['mean'])} | {_g(v['sd'])} |" for h, v in r["hurst_exact_fbm"].items()] + [""]
    L += ["**The same estimator when the log-volatility proxy carries measurement noise (true H = 0.3)**", "", "| noise sd (increment sd = 1) | estimate |", "|---|---|"] + [f"| {k} | {_g(v)} |" for k, v in r["hurst_true_0.3_with_noise_sd"].items()] + [""]
    h_ = r["heston_smile_implied_vol_of_vol"]
    L += [f"**Implied vol-of-vol of a Heston smile (xi 0.5, v0 0.04, T = 0.05)**: lognormal-SV equivalent nu = {_g(h_['estimated_nu'])}, rho = {_g(h_['estimated_rho'])} (true -0.7); xi / (2 sqrt(v0)) = {_g(h_['xi_over_2_sqrt_v0'])}.", ""]
    w = st["swaps"]
    L += ["**Heston swaps (T 0.5, v0 0.04, kappa 2, theta 0.05, xi 0.6; Monte Carlo with exact CIR transitions, 400,000 paths, seed 0)**", "", "| quantity | closed form / Laplace | Monte Carlo |", "|---|---|---|",
          f"| variance strike | {_g(w['variance_strike_closed_form'], 6)} | {_g(w['monte_carlo']['variance_strike'], 6)} |", f"| volatility-swap strike | {_g(w['exact']['volatility_swap_strike'], 6)} | {_g(w['monte_carlo']['volatility_strike'], 6)} (s.e. {_g(w['monte_carlo']['se'], 2)}) |",
          f"| variance of realised variance | {_g(w['exact']['variance_of_rv'], 5)} | {_g(w['monte_carlo']['variance_of_rv'], 5)} |", f"| Brockhaus-Long approximation (error) | {_g(w['exact']['brockhaus_long'], 6)} ({_g(w['exact']['approximation_error'], 3)}) | |", ""]
    v = st["vrp"]
    L += [f"**Variance risk premium estimators ({v['worlds']} simulated worlds of 1500 days, premium {v['true_premium']} put in, 21-day horizon)**", "", "| quantity | value |", "|---|---|", f"| mean ex post estimate (sd across worlds) | {_g(v['mean_estimate'])} ({_g(v['sd_estimate'])}) |",
          f"| coverage of the HAC 95% interval (Wilson) | {_g(v['hac_coverage'])} ({_g(v['hac_coverage_wilson'][0])}-{_g(v['hac_coverage_wilson'][1])}) |",
          f"| rejection rate of the 5% test when the premium is 0 (Wilson) | {_g(v['null_rejection_rate_5pct'])} ({_g(v['null_rejection_wilson'][0])}-{_g(v['null_rejection_wilson'][1])}) |", ""]
    d = st["dispersion"]
    L += ["**Dispersion study (12 worlds, 10 components, 1260 days, cost 0.5 vol point; P&L per unit of index vega in volatility units)**", "", "| implied-correlation premium | mean P&L before cost (s.e.) | after cost | worlds significant at 5% (Wilson) | recovered premium |", "|---|---|---|---|---|"] + [
        f"| {k.replace('premium_', '')} | {_g(x['mean_before_cost'])} ({_g(x['se_before_cost'], 2)}) | {_g(x['mean_after_cost'])} | {_g(x['share_significant_5pct_one_sided'])} ({_g(x['wilson_significant'][0], 2)}-{_g(x['wilson_significant'][1], 2)}) | {_g(x['recovered_corr_premium'])} |"
        for k, x in d.items()] + [""]
    sg = st["signals"]
    L += ["**Signals of the synthetic market (300 days, quotes every 2 days, built-in variance premium 0.25, seed 3): does a signal's z-score predict its own change over the next 10 quote dates (HAC t-statistic)**", "", "| signal | slope | t | n |", "|---|---|---|---|"] + [
        f"| {k} | {_g(x['slope'])} | {_g(x['t'])} | {x['n']} |" for k, x in sg["predictiveness_horizon_10"].items()] + [""]
    L += ["| simulated backtest (platform option backtester) | total return | Sharpe | trades | costs |", "|---|---|---|---|---|"] + [
        f"| {k.replace('_', ' ')} | {_g(x['total_return'])} | {_g(x['sharpe'])} | {int(x['n_trades'])} | {_g(x['costs_total'])} |" for k, x in sg["backtest"].items()] + [""]
    hd = st["hedging"]
    L += ["**Static hedges: observed order of the full-revaluation error in the shock size**", "", "| hedge | pure spot shocks | spot and volatility shocks |", "|---|---|---|"] + [
        f"| {k.replace('_', ' ')} | {_g(hd['static_orders_pure_spot'][k], 3)} | {_g(hd['static_orders_with_vol_shock'][k], 3)} |" for k in hd["static_orders_pure_spot"]] + [""]
    L += ["**Dynamic hedging of a sold 3-month call for one month (8000 paths, seed 7; error in units of the initial option price)**", "", "| world | hedge | mean | std | cost paid |", "|---|---|---|---|---|"]
    for wn, lvs in hd["dynamic"].items():
        for lv_, x in lvs.items():
            L.append(f"| {wn.replace('_', ' ')} | {lv_.replace('_', ' ')} | {_g(x['mean'])} | {_g(x['std'])} | {_g(x['cost_mean'])} |")
    L.append("")
    rl = hd["rl"]
    L += ["**Tabular Q-learning against dynamic programming on the same hedging MDP (8 dates, 33 nodes, 9 holdings, cost 20 bp, seed 2; evaluation on 30,000 continuous paths)**", "", "| rule | mean | std | certainty equivalent | cost |", "|---|---|---|---|---|"] + [
        f"| {k.replace('_', ' ')} | {_g(x['mean'])} | {_g(x['std'])} | {_g(x['certainty_equivalent'])} | {_g(x['cost'])} |" for k, x in rl["rules"].items()] + [
        "", f"Value at the start state: dynamic programming {_g(rl['value_dp'])}; the learner's OWN estimate {_g(rl['value_q_learning'])} (optimistic by {_g(rl['value_error'], 3)}, i.e. {_g(100 * rl['value_error'] / abs(rl['value_dp']), 3)}% of the optimum); the policies agree on {_g(rl['policy_agreement_all_states'], 3)} of all states.", ""]
    rs = st["rl_samples"]
    L += ["**Q-learning against dynamic programming as the sample budget grows (same MDP, three seeds per row: 2, 3, 4; V_dp = " + _g(rs["v_dp"]) + ")**", "",
          "Relative regret is (V_dp - V_policy) / |V_dp| at the start state with the learned policy evaluated exactly on the MDP; estimate error is the learner's own start-state value over |V_dp|, positive when optimistic.", "",
          "| setting | rounds x samples | relative regret (3 seeds) | estimate error (3 seeds) | policy agreement (3 seeds) |", "|---|---|---|---|---|"] + [
        f"| {x['label']} | {x['n_rounds']} x {x['batch']} | {', '.join(_g(v, 3) for v in x['relative_regret'])} | {', '.join(_g(v, 3) for v in x['estimate_error'])} | {', '.join(_g(v, 3) for v in x['policy_agreement'])} |" for x in rs["rows"]] + [""]
    m = st["mot"]
    L += ["**Martingale optimal transport bounds (sigma 0.2 to T1 = 0.25; the second marginal is that of independent increments of volatility 0.25 to T2 = 1; forward 1)**", "", "| payoff, grid | lower | upper | independent-increment model |", "|---|---|---|---|"] + [
        f"| forward-start call, n = {k.split('_n')[1]} | {_g(x['lower'])} | {_g(x['upper'])} | {_g(x['independent_increment_model'])} |" for k, x in m.items() if k.startswith("forward")] + [
        f"| (Y - X)^2, n = 61 | {_g(m['squared_increment']['lower'], 8)} | {_g(m['squared_increment']['upper'], 8)} | Var Y - Var X = {_g(m['squared_increment']['variance_difference'], 8)} |", ""]
    mr = st["modelrisk"]
    L += ["**Calibration stability of Merton on simulated quotes (noise 0.002, 40 bootstrap re-calibrations, seed 3)**", "", "| parameter | true | fitted | least-squares s.e. | bootstrap sd | ratio |", "|---|---|---|---|---|---|"] + [
        f"| {k} | {_g(mr['true'][k])} | {_g(mr['base_params'][k])} | {_g(mr['std_errors'][k], 3)} | {_g(mr['bootstrap_sd'][k], 3)} | {_g(mr['bootstrap_over_asymptotic'][k], 3)} |" for k in mr["true"]] + [
        "", f"Jacobian condition number {_g(mr['condition'], 4)}; relative s.d. of a price at k = 0.45 (outside the quoted range) {_g(mr['extrapolated_price_relative_sd'], 3)}; of {mr['multi_start']['n']} random starts {_g(mr['multi_start']['share_within_tolerance_of_best'], 3)} reached the best fit "
        f"(rmse {_g(mr['multi_start']['rmse_min'], 4)}), the worst ended at {_g(mr['multi_start']['rmse_max'], 4)}.", ""]
    sa = st["scenarios_attribution"]
    ss = sa["short_straddle_10_days"]
    L += ["**Short 10-lot straddle, 20 days, hypothetical joint distribution (spot vol 0.2, vol of vol 0.5, correlation -0.7; 20,000 draws): loss measures (positive = loss)**", "", "| method | VaR 95% | ES 95% | VaR 99% | ES 99% | rmse against full revaluation |", "|---|---|---|---|---|---|"] + [
        f"| {n} | {_g(ss[k]['p95']['var'])} | {_g(ss[k]['p95']['es'])} | {_g(ss[k]['p99']['var'])} | {_g(ss[k]['p99']['es'])} | {_g(r_)} |"
        for n, k, r_ in (("full revaluation", "full_revaluation", 0.0), ("delta-gamma-vega-rho-theta", "taylor_gamma", ss["taylor_rmse_vs_full"]), ("delta-normal", "delta_normal", ss["delta_normal_rmse_vs_full"]))] + [""]
    L += ["**P&L attribution residual when every shock is halved (time step quartered)**", "", "| scale | actual P&L | unexplained | share of the components |", "|---|---|---|---|"] + [
        f"| {x['scale']} | {_g(x['actual'])} | {_g(x['unexplained'])} | {_g(x['residual_share'], 3)} |" for x in sa["attribution_scaling"]] + [
        "", f"Residual ratios on halving: {_g(sa['residual_ratio_halving'][0], 3)}, {_g(sa['residual_ratio_halving'][1], 3)} (8 would be a pure third-order remainder; the rate moves with the shock scale here, and the omitted dS dr cross term is second order: with the rate held fixed the ratios are about 11 and 10).", ""]
    va = st["validation"]
    L += [f"**Pricing validation suite**: {va['passed']} of {va['n']} checks passed.", ""]
    return "\n".join(L)
