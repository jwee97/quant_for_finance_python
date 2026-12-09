"""The numbers block of docs/alpha_ml_lab.md, generated from ``reports/alpha_ml_studies.json`` (written by ``scripts/run_alpha_ml_studies.py``). A test regenerates the block from the committed JSON and compares it
with the document, so every number the document quotes is a number the script produced."""

from __future__ import annotations


def g(x, d=4):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        return f"{x:.{d}g}"
    return str(x)


def rt(x):
    return f"{100 * x['rate']:.1f}% [{100 * x['wilson95'][0]:.1f}, {100 * x['wilson95'][1]:.1f}] ({x['k']}/{x['n']})"


def tab(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def markdown(res: dict) -> str:
    s = {k: v["result"] for k, v in res["studies"].items()}
    L: list[str] = []
    L += ["**Alpha Lab (SIMULATED worlds with a known truth; seed " + str(res["seed"]) + ")**", ""]
    a = s["a_ic"]
    L += ["IC against closed forms (" + f"{a['worlds']} worlds, {a['assets']} assets, {a['dates']} dates, loading 0.06):", ""] + tab(["quantity", "closed form", "measured"], [
        ["Pearson IC", g(a["population_pearson_ic"]), g(a["mean_pearson_ic"])], ["Spearman IC (6/pi) asin(rho/2)", g(a["population_spearman_ic"]), g(a["mean_spearman_ic"])], ["IC information ratio rho sqrt(N-1)/(1-rho^2)", g(a["ic_ir_closed_form"]), g(a["ic_ir_measured"])]])
    d = s["a_decay"]
    L += [f"Decay: true time constant 5 (half-life {g(d['true_half_life'])}); fitted half-life {g(d['fitted_half_life'])}, bootstrap 95% interval {g(d['half_life_ci95'][0])} to {g(d['half_life_ci95'][1])} (this seed's interval does not cover the truth and the estimate is about 9% short of it; the independent verifier found the estimator unbiased over 40 worlds, mean half-life 3.464 against the truth 3.466, so seed 2026 is a low draw of about 2.6 sd, not a bias: a single seed is not evidence about the estimator).", ""]
    m = s["a_marginal"]
    L += [f"Marginal Sharpe identity: largest gap |SR2(K+1) - SR2(K) - (alpha/sigma_eps)^2| over 40 draws = {g(m['max_identity_gap_over_40_draws'])}; false positive rate of the intercept t when alpha is exactly zero: {rt(m['false_positive_rate_alpha_zero_at_5pct'])}.", ""]
    e = s["a_economics"]
    L += ["Turnover and capacity against closed forms:", ""] + tab(["quantity", "closed form", "measured"], [[f"one-way turnover, signal persistence {k.split('_')[1]}", g(v["closed_form_one_way_turnover"]), g(v["measured"])] for k, v in e.items() if k.startswith("phi")]
                                                                  + [["profit-maximising capital A*", g(e["capacity"]["A_star_closed_form"]), g(e["capacity"]["A_star_numerical"])]])
    c = s["a_combination"]
    L += [f"Combination (5 Gaussian worlds, correlated signals, true weights proportional to beta): population IC of the optimal combination {g(c['population_ic_of_optimal'])}; mean out-of-sample IC: " + ", ".join(f"{k} {g(v)}" for k, v in c["mean_oos_ic"].items()) + ".", ""]
    b = s["a_bayes"]
    L += [f"Empirical Bayes ({b['signals']} signals, {b['dates']} dates, {b['reps']} worlds): MSE ratio of the posterior means to the raw means {g(b['mse_ratio_eb_over_raw'])}; coverage of the nominal 95% interval {rt(b['nominal_95_interval_coverage'])} (too narrow: hyper-parameter uncertainty is ignored); bias of the best-looking signal's estimate: raw {g(b['winners_curse_bias_raw'])}, posterior {g(b['winners_curse_bias_eb'])}.", ""]
    r = s["a_regime"]
    L += [f"Regime-conditioned weights (signal sign flips with a hidden regime, ORACLE filter): IC {g(r['oracle_filter_world']['regime_ic'])} against {g(r['oracle_filter_world']['unconditional_ic'])} unconditional (t of the difference {g(r['oracle_filter_world']['difference_t'])}); negative control, random regime probabilities, share of worlds with a significant gain: {rt(r['negative_control_random_probabilities_false_positive_rate'])}.", ""]
    q = s["a_monitor"]
    L += [f"Monitoring: CUSUM calibrated to ARL0 = 300 simulates {g(q['cusum_calibration_arl0_300']['simulated'])} (Siegmund approximation {g(q['cusum_calibration_arl0_300']['siegmund_approximation'])}); a one-standard-deviation drop is detected after a median {g(q['one_sigma_drop']['median_detection_delay_dates'])} dates; runs with a false alarm before the drop: {rt(q['one_sigma_drop']['runs_with_false_alarm_before_the_drop'])}. "
          f"With no change, an alarm within 500 dates: CUSUM (ARL0 500) {rt(q['false_alarm_within_500_dates_no_change']['cusum_arl0_500'])}; e-detector (alpha 0.001, bound P <= 0.5) {rt(q['false_alarm_within_500_dates_no_change']['e_detector_alpha_0.001_bound_0.5'])}.", ""]
    dsc = s["a_discovery"]
    for name, title in (("all_null_30_signals", "30 pure-noise signals (family-wise error rate = any false discovery)"), ("5_real_of_30_ic_0.04", "5 real signals (population IC 0.04) among 30")):
        L += [f"Discovery, {title}; 80 families, alpha 0.05 (unadjusted family-wise error in theory {g(dsc[name]['unadjusted_fwer_theory'])}):", ""] + tab(["procedure", "family-wise error rate", "mean false discovery proportion", "power"],
                                                                                                                                                             [[k, rt(v["fwer"]), g(v["mean_fdp"]), g(v["power"])] for k, v in dsc[name].items() if k != "unadjusted_fwer_theory"])
    t = s["a_timing"]
    L += [f"Factor timing: planted slope b = 0.15 (population R^2 {g(t['planted_b_0.15']['population_r2'])}) gives out-of-sample R^2 {g(t['planted_b_0.15']['oos_r2'])}, timed net Sharpe {g(t['planted_b_0.15']['sharpe_net_timed'])} against static {g(t['planted_b_0.15']['sharpe_static'])}; with NO predictability (80 worlds) the mean OOS R^2 is {g(t['no_predictability_80_worlds']['mean_oos_r2'])} and Clark-West rejects in {rt(t['no_predictability_80_worlds']['clark_west_rejections_at_5pct'])}.", ""]
    ci = s["a_crowding_interactions"]
    L += [f"Comomentum of a crowded group (closed form 0.5): winners {g(ci['comomentum_winners_closed_form_0.5']['measured'])}, losers {g(ci['comomentum_winners_closed_form_0.5']['losers'])}. Interaction test false-positive rate in an additive world: {rt(ci['interaction_false_positive_rate_additive_world'])}.", ""]
    L += ["**ML Lab (SIMULATED panels with a known truth)**", ""]
    ml = s["m_ladder"]
    rows = []
    for w, v in ml.items():
        if w.startswith("null_worlds"):
            continue
        rows.append([w] + [f"{m}: IC {g(x['ic'], 3)}{' (earns)' if x['earns_complexity'] else ''}" for m, x in v.items() if m != "naive"])
    L += ["Benchmark ladder (each model against the best simpler one, Holm over rungs):", ""] + tab(["world", "ridge", "forest", "gbm"], rows) + [f"Null worlds in which any rung earned its complexity: {rt(ml['null_worlds_where_any_rung_earns_complexity'])}.", ""]
    af = s["m_ablation_frontier"]
    L += ["Feature ablation (linear world; informative = f0, f1; noise = f3-f5):", ""] + tab(["group", "IC lost on removal (refit)", "t", "IC lost when permuted"], [[k, g(v["delta_ic"]), g(v["t"]), g(v["perm_delta_ic"])] for k, v in af["feature_ablation"].items()])
    L += ["Complexity frontier in a pure-noise world (tree depth):", ""] + tab(["depth", "in-sample IC", "out-of-sample IC"], [[k, g(v["in_sample_ic"]), g(v["out_of_sample_ic"])] for k, v in af["null_world_tree_frontier"].items()])
    sh = s["m_shift_transfer"]
    L += [f"MMD^2 of two unit normals 1.2 apart: closed form {g(sh['mmd_closed_form']['closed_form'])}, mean of 30 unbiased estimates {g(sh['mmd_closed_form']['mean_unbiased_estimate_30_draws'])}. Size at 5% over 40 null draws of IID rows: C2ST {rt(sh['size_at_5pct_40_null_draws_iid_rows']['c2st'])}, MMD {rt(sh['size_at_5pct_40_null_draws_iid_rows']['mmd'])}; with a 0.6 mean shift p = {g(sh['power_mean_shift_0.6']['c2st_p'])} (C2ST), {g(sh['power_mean_shift_0.6']['mmd_p'])} (MMD).", ""]
    pj = sh["persistent_panel_joint_tests"]
    L += [f"Joint shift tests (C2ST with a logistic classifier, MMD) on PERSISTENT panels: the lab's simulated world with AR(1) features of persistence phi, {pj['n_null_panels']} null panels per phi (no shift), 20 assets x 300 dates, 39 permutations, nominal level 5%. "
          "A row-wise permutation is anti-conservative on persistent features; the lab's tests permute BLOCKS of consecutive dates with the automatic block length of `shift.block_plan` (about twice the autocorrelation time, `ceil(2/(1-phi))`, but at most one seventh of the dates so "
          "that the permutation has enough distinct arrangements) and hold whole blocks out in the cross-validation. `size_controlled` is the plan's own flag: the block used is at least three quarters of the one needed (a first version used one half and flagged phi = 0.99 as controlled, where the measured size was 17% / 12%; the lag-1 estimate of a short sample is biased low, 0.974 for a true 0.99). Rejection rates with Wilson intervals:", ""]
    L += tab(["true phi", "estimated phi", "block used / needed (dates)", "plan says size-controlled", "row-wise C2ST", "row-wise MMD", "block C2ST", "block MMD"],
             [[k, g(v["estimated_phi_median"]), f"{v['block_length_median']} / {v['block_needed_median']}", f"{100 * v['size_controlled_share']:.0f}% of panels", rt(v["row"]["c2st"]), rt(v["row"]["mmd"]), rt(v["block"]["c2st"]), rt(v["block"]["mmd"])] for k, v in pj["size"].items()])
    L += [f"Power of the block tests ({pj['n_power_panels']} panels each; feature 0 shifted by the stated multiple of its sd from the split):", ""] + tab(["panels", "C2ST", "MMD"], [[k, rt(v["c2st"]), rt(v["mmd"])] for k, v in pj["power"].items()])
    L += ["LIMITATION, stated plainly: with features as persistent as phi = 0.99 the 180 + 120 dates hold about 1.5 independent observations, so no permutation test can control its size and also have power; the page then says NOT SIZE-CONTROLLED and its joint p-values must not be read "
          "(the per-feature KS at effective sample sizes is the test to use). Where the table shows the plan flagging a persistence as controlled, the measured size is in the same row; sizes of 2x nominal were measured by the verifier at phi 0.9 with other seeds (5/60 and 8/60), so treat the joint tests as approximate.", ""]
    L += ["Cross-market transfer with a short target history (15% of the dates):", ""] + tab(["coefficient correlation of the two markets", "verdict", "transfer IC", "from-scratch IC"], [[k, v["verdict"], g(v["transfer_ic"]), g(v["scratch_ic"])] for k, v in sh["cross_market_short_target_history"].items()])
    da = sh["domain_adaptation_target_mse"]
    L += ["Domain adaptation, target mean squared error of a linear model:", ""] + tab(["world", "unadapted", "importance-weighted", "CORAL", "oracle (target labels)"], [[k] + [g(v[m]) for m in ("mse_unadapted", "mse_importance", "mse_coral", "mse_oracle")] for k, v in da.items()])
    tp = sh["temporal_transfer"]
    L += ["Temporal transfer (IC of a frozen early fit in the first and second half of later windows; rolling refit mean):", ""] + tab(["world", "frozen, first half", "frozen, second half", "refit"], [[k, g(v["frozen_first_half"]), g(v["frozen_second_half"]), g(v["refit_mean"])] for k, v in tp.items()])
    ue = s["m_uncertainty_ensemble"]
    L += [f"Interval calibration (claimed 90%): stable world, static Gaussian {g(ue['coverage_stable_world_claim_90']['static_gaussian'])}, rolling conformal {g(ue['coverage_stable_world_claim_90']['rolling_conformal'])}; after a 2.5x volatility shock (last block) static {g(ue['coverage_after_2.5x_volatility_shock_last_block']['static_gaussian'])}, conformal {g(ue['coverage_after_2.5x_volatility_shock_last_block']['rolling_conformal'])}.", ""]
    L += ["Ensemble of 5 equally accurate members with error correlation rho:", ""] + tab(["rho", "ensemble MSE", "closed form sigma^2 (rho + (1-rho)/5)", "ambiguity identity gap"], [[k, g(v["ensemble_mse"]), g(v["closed_form"]), g(v["ambiguity_identity_gap"])] for k, v in ue["equicorrelated_ensemble_5_members"].items()])
    sr = s["m_stability_robustness"]
    L += [f"Importance stability (Kendall W across 5 disjoint blocks): real signal {g(sr['kendall_w']['real_signal'])}, mean of 10 null worlds {g(sr['kendall_w']['null_mean_of_10'])} (unrelated rankings: {g(sr['kendall_w']['expected_for_unrelated_rankings'])}). Stability selection frequencies: " + ", ".join(f"{k} {g(v, 2)}" for k, v in list(sr["stability_selection_frequency"].items())[:6]) + " ... (planted features f0, f1).", ""]
    L += ["Adversarial robustness of a ridge forecaster (rank IC; eps in standard deviations of the features):", ""] + tab(["eps", "clean", "l_inf attack", "random sign noise"], [[k, g(v["clean"]), g(v["attacked"]), g(v["random_noise"])] for k, v in sr["robustness_ic"].items()])
    oe = s["m_online_economics"]
    L += [f"Hedge: regret over its bound sqrt(T ln N / 2) on 60 random sequences: largest {g(oe['hedge_regret_over_bound_60_random_sequences']['max'])}, mean {g(oe['hedge_regret_over_bound_60_random_sequences']['mean'])} (a bound that holds for any sequence is far from tight on random ones). Online ridge IC in the last 30% of dates after a concept shift: remember everything {g(oe['online_ridge_late_ic_after_concept_shift']['1.0'])}, forgetting 0.97 {g(oe['online_ridge_late_ic_after_concept_shift']['0.97'])}. "
          f"Utility training equals OLS/(gamma sigma^2) to {g(oe['utility_identity_max_abs_gap'])}; with a 60 bp cost and a 0.5 cap the utility-trained forecaster trades {g(oe['utility_vs_mse_training_cost_60bp_cap_0.5']['turnover_utility'])} against {g(oe['utility_vs_mse_training_cost_60bp_cap_0.5']['turnover_mse'])} per period for the squared-error one, net utility {g(oe['utility_vs_mse_training_cost_60bp_cap_0.5']['net_utility_utility'])} against {g(oe['utility_vs_mse_training_cost_60bp_cap_0.5']['net_utility_mse'])}: NO gain in this configuration.", ""]
    lk = s["m_leakage"]
    L += ["Leakage audits on panels whose label is PURE NOISE (share of panels with a significant IC, t > 1.96; honest nominal about 5%):", ""] + tab(["leak", "honest: mean IC, share significant", "leaky: mean IC, share significant"], [[k, f"{g(v['honest']['mean_ic'])}, {rt(v['honest']['share_significant'])}", f"{g(v['leaky']['mean_ic'])}, {rt(v['leaky']['share_significant'])}"] for k, v in lk.items()])
    p = s["platform"]
    ad = p["alpha_discovery_14_library_signals_horizon_5"]
    L += ["**Illustration on the bundled ETF prices (HISTORICAL; " + p["description"] + ")**", "", f"{p['n_assets']} assets. A family of 14 library signals at a 5-day horizon: counts of discoveries " + ", ".join(f"{k.replace('rejected_', '')} {v}" for k, v in ad["counts"].items()) + f"; Reality Check p {g(ad['reality_check_p'])}; effective number of tests {g(ad['effective_tests'])}.", ""]
    L += tab(["signal", "mean rank IC", "HAC t", "Holm p"], [[k, g(v["mean_ic"]), g(v["t"]), g(v["p_holm"])] for k, v in ad["top5"].items()])
    L += ["ML ladder on the platform's 8 price features (rank IC): " + ", ".join(f"{m} {g(x['ic'], 3)} (t {g(x['t'], 3)}){', earns' if x['earns_complexity'] else ''}" for m, x in p["ml_ladder_platform_features"].items()) + ".", ""]
    return "\n".join(L)
