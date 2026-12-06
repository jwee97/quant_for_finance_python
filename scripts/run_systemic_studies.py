"""Reproducible numbers behind docs/systemic_risk.md (MASTER_SPEC section 12). Every study is seeded; every world is SIMULATED (no market data): the numbers are checks of the code against closed forms
and illustrations of mechanisms, not findings about any market.

    python scripts/run_systemic_studies.py            # prints the table that is embedded in docs/systemic_risk.md and writes reports/systemic_studies.json
    python scripts/run_systemic_studies.py --check    # fails if the table in the docs differs from the table produced here

``tests/test_systemic_api.py::test_documented_numbers_equal_the_committed_script_output`` runs the same comparison.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from scipy import stats                               # noqa: E402

from src.algo.liquidation import liquidation_horizon          # noqa: E402
from src.systemic import agents as ag                         # noqa: E402
from src.systemic import clearing as cl                       # noqa: E402
from src.systemic import firesale as fs                       # noqa: E402
from src.systemic import liquidity as lq                      # noqa: E402
from src.systemic import measures as ms                       # noqa: E402
from src.systemic import scenario as sc                       # noqa: E402
from src.systemic import stress as st                         # noqa: E402


def _normal_world(n, rho, sx, sy, seed):
    z = np.random.default_rng(seed).standard_normal((n, 2))
    return sx * z[:, 0], sy * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1])


def _student_world(n, rho, sx, sy, nu, seed):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2))
    w = np.sqrt(nu / rng.chisquare(nu, n))
    return sx * z[:, 0] * w, sy * (rho * z[:, 0] + math.sqrt(1 - rho ** 2) * z[:, 1]) * w


def studies() -> dict:
    out: dict = {}
    # 1. CoVaR: quantile regression in the normal world (exactly linear conditional quantile) and in a fat-tailed world (not linear)
    rho, sx, sy, q = 0.6, 0.01, 0.02, 0.05
    t = ms.covar_normal(0, sx, 0, sy, rho, q)
    est = np.array([[r["covar"], r["delta_covar"]] for r in (ms.covar_quantreg(*_normal_world(1500, rho, sx, sy, s), q) for s in range(40))])
    out["covar_normal"] = {"truth_covar": t["covar"], "truth_delta": t["delta_covar"], "mean_quantreg_covar": est[:, 0].mean(), "mean_quantreg_delta": est[:, 1].mean(), "se_delta": est[:, 1].std(ddof=1) / math.sqrt(40)}
    tt = ms.covar_student(0, 0.01, 0, 0.015, 0.5, 3.0, 0.01)
    est_t = np.array([ms.covar_quantreg(*_student_world(4000, 0.5, 0.01, 0.015, 3.0, s), 0.01)["delta_covar"] for s in range(12)])
    out["covar_student"] = {"truth_delta": tt["delta_covar"], "mean_quantreg_delta": est_t.mean(), "relative_bias": est_t.mean() / tt["delta_covar"] - 1.0}
    x, y = _normal_world(1_500_000, rho, sx, sy, 5)
    eb = ms.covar_empirical(x, y, q, "band", 0.004)
    ee = ms.covar_empirical(x, y, q, "exceed")
    out["covar_events"] = {"band_covar": eb["covar"], "band_delta": eb["delta_covar"], "exceed_covar": ee["covar"], "exceed_truth": ms.covar_exceed_normal(0, sx, 0, sy, rho, q)}
    # 2. MES
    mk, fm = _normal_world(1_500_000, 0.7, 0.01, 0.02, 4)
    out["mes"] = {"truth": ms.mes_normal(0.0, 0.02, 0.7, 0.05), "empirical": ms.mes_empirical(mk, fm, 0.05)["mes"], "student_truth": ms.mes_student(0.0, 0.02, 0.6, 4.0, 0.05)}
    # 3. long-run MES
    ex = ms.lrmes_exact_normal(0.015, 0.02, 0.7, 126, 0.40)
    sim = ms.lrmes_simulated(0.015, 0.02, 0.7, 126, 0.40, 3_000_000, 7)
    out["lrmes"] = {"exact": ex, "simulated": sim["lrmes"], "simulated_se": sim["se"], "equation_4": ms.lrmes_static_normal(0.015, 0.02, 0.7, 126, 0.40), "n_accepted": sim["n_accepted"]}
    out["srisk"] = ms.srisk(100.0, 900.0, 0.5, 0.08)
    # 4. correlation under stress
    tc = st.truncated_correlation_normal(0.6, 0.05)
    z = np.random.default_rng(3).standard_normal((4_000_000, 2))
    a, b = z[:, 0], 0.6 * z[:, 0] + 0.8 * z[:, 1]
    sel = a <= np.quantile(a, 0.05)
    out["truncation"] = {"closed_form": tc["conditional"], "sample": float(np.corrcoef(a[sel], b[sel])[0, 1]), "unconditional": 0.6}
    cp = st.copula_joint_tail(0.5, 4.0, (0.05, 0.01, 0.001))
    out["copula"] = {"ratios": [r["ratio"] for r in cp["rows"]], "student_tail_dependence": cp["student_lower_tail_dependence"]}
    # 5. reverse stress
    S = np.array([[4e-4, 1e-4], [1e-4, 9e-4]])
    d, G = np.array([5e5, -2e5]), np.array([[-2e7, 1e6], [1e6, -1e7]])
    lin = st.reverse_stress_linear(S, d, 4e4)
    quad = st.reverse_stress_quadratic(S, d, G, 4e4)
    out["reverse_stress"] = {"linear_mahalanobis": lin["mahalanobis"], "quadratic_secular": quad["secular"]["mahalanobis"], "quadratic_numeric": quad["numeric"]["mahalanobis"], "plausibility_radius": quad["plausibility_radius"]}
    # 6. liquidation horizon: the platform's bisection against the exact inverse
    rng = np.random.default_rng(0)
    gap = 0.0
    for _ in range(300):
        n = int(rng.integers(1, 12))
        xs, adv, p = rng.lognormal(12, 1.5, n), rng.lognormal(13, 1.2, n), float(rng.uniform(0.02, 0.5))
        ex_h = lq.horizon_exact(xs, adv, p, (0.5, 0.9, 1.0))
        old = liquidation_horizon(pd.Series(xs), pd.Series(adv), participation=p, shares=(0.5, 0.9, 1.0))
        gap = max(gap, max(abs(old[s] - ex_h[s]) / ex_h[s] for s in (0.5, 0.9, 1.0)))
    out["horizon"] = {"max_relative_gap_300_random_books": gap}
    # 7. fire sales: homogeneous book
    N, V, m, D = 10, 100.0, 0.25, 4000.0
    cf = fs.mean_field_price(N, V, m, D, -0.05)
    eq = fs.equilibrium_fire_sale(np.full((N, 1), V), np.full(N, V * (1 - m)), [D], [-0.05])
    th = fs.solvency_threshold(m, -0.02)
    out["fire_sale"] = {"B": cf["B"], "closed_form_price": cf["price"], "equilibrium_price": float(eq["prices"][0]), "linear_return": cf["linear_return"], "nonlinear_return": cf["return"], "solvency_B_star_for_2pct_shock": th["B_star"]}
    H0, m0 = np.full((N, 1), V), np.full(N, m)
    seqs = {}
    for depth in (4000.0, 2800.0, 1500.0):
        c = ag.simulate(H0, m0, [depth], [-0.05], mode="clearing")
        s = ag.simulate(H0, m0, [depth], [-0.05], mode="sequential", rounds=400)
        seqs[str(int(depth))] = {"clearing_price": float(c["prices"][0]), "sequential_price": float(s["prices"][0]), "clearing_insolvent": c["n_insolvent"], "sequential_insolvent": s["n_insolvent"]}
    out["clearing_vs_sequential"] = seqs
    pop = ag.draw_population(80, 4, 0)
    D4 = np.full(4, 12000.0)
    r0 = np.array([-0.05, -0.01, 0.0, 0.0])
    debt = pop["holdings"].sum(axis=1) * (1 - pop["margin0"])
    run = ag.simulate(pop["holdings"], pop["margin0"], D4, r0, mode="clearing")
    eq2 = fs.equilibrium_fire_sale(pop["holdings"], debt, D4, r0)
    lin2 = fs.fire_sale_linear(pop["holdings"], debt, D4, r0)
    out["agents"] = {"max_price_difference_to_aggregate_solver": float(np.max(np.abs(run["prices"] - eq2["prices"]))), "spectral_radius": lin2["spectral_radius"], "units_conservation_error": run["conservation"]["units_max_relative_error"],
                     "cash_conservation_error": run["conservation"]["cash_relative_error"]}
    # 8. endogenous impact tipping point
    e = fs.endogenous_impact_single(0.5, 2.0, 0.05)
    out["endogenous"] = {"drop": e["drop"], "linear_drop": e["linear_drop"], "critical_shock": e["critical_shock"]}
    # 9. network: chain, cycle, Glasserman-Young star
    chain = cl.fictitious_default(np.array([[0, 10.0, 0], [0, 0, 10.0], [0, 0, 0]]), [0, 0, 0], [4.0, 0, 0])
    cyc = cl.uniqueness_report(np.array([[0, 5.0], [5.0, 0]]), [0, 0], [0, 0])
    Ls = np.zeros((5, 5))
    Ls[0, 1:] = 10.0
    bs, cs = np.array([100.0, 60, 60, 60, 60]), np.array([150.0, 55, 55, 55, 55])
    out["network"] = {"chain_payments": chain["payments"].tolist(), "cycle_greatest": cyc["greatest"].tolist(), "cycle_least": cyc["least"].tolist(), "gy_contagion_index": float(cl.contagion_index(Ls, bs, cs)["contagion_index"][0]),
                      "gy_defaults_at_shock_79": len(cl.gy_bound_check(Ls, bs, cs, 0, 79.0)["contagion_defaults"]), "gy_defaults_at_shock_81": len(cl.gy_bound_check(Ls, bs, cs, 0, 81.0)["contagion_defaults"])}
    rng = np.random.default_rng(1)
    checked = contagious = violations = 0
    for _ in range(600):
        n = int(rng.integers(3, 9))
        Lm = rng.uniform(0.5, 10, (n, n)) * (rng.random((n, n)) < 0.5)
        np.fill_diagonal(Lm, 0)
        b = rng.uniform(1, 10, n)
        pbar = Lm.sum(axis=1) + b
        c = np.maximum((1.02 * pbar - Lm.sum(axis=0)) * rng.uniform(1.0, 1.1, n), 0.05 * pbar)
        if cl.contagion_index(Lm, b, c)["insolvent_at_start"]:
            continue
        i = int(rng.integers(n))
        r = cl.gy_bound_check(Lm, b, c, i, float(rng.uniform(0.6, 1.0) * c[i]))
        checked += 1
        contagious += bool(r["contagion_defaults"])
        violations += int(not r["holds"])
    out["gy_random"] = {"networks_checked": checked, "with_contagion_defaults": contagious, "inequality_violations": violations}
    # 10. the integration scenario at its defaults
    s = sc.run(include_engine=True)
    out["scenario_default"] = {"claim_level": s["presentation"]["claim_level"], "n_hypothetical": len(s["presentation"]["hypothetical_parameters"]), "spectral_radius": s["fire_sale"]["spectral_radius"],
                               "engine_p_star": s["engine_crosscheck"]["engine_p_star"], "closed_form_p_star": s["engine_crosscheck"]["closed_form_p_star"]}
    return out


def _g(x, d=4):
    return f"{x:.{d}g}"


def markdown(o: dict) -> str:
    c, t, e = o["covar_normal"], o["covar_student"], o["covar_events"]
    rows = [
        ("CoVaR, bivariate normal (rho 0.6, sd 1% and 2%, q 5%): closed form CoVaR / DeltaCoVaR", f"{_g(c['truth_covar'])} / {_g(c['truth_delta'])}"),
        ("  mean of 40 quantile-regression estimates (n = 1500 each): CoVaR / DeltaCoVaR (s.e. of the mean of DeltaCoVaR)", f"{_g(c['mean_quantreg_covar'])} / {_g(c['mean_quantreg_delta'])} ({_g(c['se_delta'], 2)})"),
        ("CoVaR, bivariate Student t (nu 3, rho 0.5, q 1%): closed form DeltaCoVaR / mean of 12 quantile-regression estimates / relative bias", f"{_g(t['truth_delta'])} / {_g(t['mean_quantreg_delta'])} / {_g(t['relative_bias'], 3)}"),
        ("Empirical CoVaR on 1.5 million normal draws: X near VaR (band) CoVaR / DeltaCoVaR", f"{_g(e['band_covar'])} / {_g(e['band_delta'])}"),
        ("Empirical CoVaR when X is BEYOND its VaR: estimate / closed form", f"{_g(e['exceed_covar'])} / {_g(e['exceed_truth'])}"),
        ("MES (normal, rho 0.7, sd_y 2%, q 5%): closed form / empirical (1.5 million draws)", f"{_g(o['mes']['truth'])} / {_g(o['mes']['empirical'])}"),
        ("MES (Student t, nu 4, rho 0.6, sd_y 2%, q 5%): closed form", f"{_g(o['mes']['student_truth'])}"),
        ("LRMES (sd 1.5% and 2%, rho 0.7, 126 days, 40% decline): exact / simulated (s.e.) / equation (4) of Brownlees-Engle", f"{_g(o['lrmes']['exact'])} / {_g(o['lrmes']['simulated'])} ({_g(o['lrmes']['simulated_se'], 2)}) / {_g(o['lrmes']['equation_4'])}"),
        ("SRISK, W 100, D 900, LRMES 0.5, k 8%", f"{_g(o['srisk']['srisk'])}"),
        ("Correlation of a constant rho 0.6 in the worst 5% of X: closed form / sample (4 million draws)", f"{_g(o['truncation']['closed_form'])} / {_g(o['truncation']['sample'])}"),
        ("Student t copula (rho 0.5, nu 4) joint tail probability against the Gaussian at q 5%, 1%, 0.1%; lower tail dependence", f"{_g(o['copula']['ratios'][0], 3)}, {_g(o['copula']['ratios'][1], 3)}, {_g(o['copula']['ratios'][2], 3)}; {_g(o['copula']['student_tail_dependence'], 3)}"),
        ("Reverse stress (2 factors, loss 40,000): Mahalanobis distance, linear exposures / short-gamma secular solution / short-gamma numerical solver", f"{_g(o['reverse_stress']['linear_mahalanobis'])} / {_g(o['reverse_stress']['quadratic_secular'])} / {_g(o['reverse_stress']['quadratic_numeric'])}"),
        ("Platform liquidation_horizon against the exact inverse, largest relative gap over 300 random books", f"{o['horizon']['max_relative_gap_300_random_books']:.1e}"),
        ("Homogeneous fire sale (10 holders, margin 25%, depth 4000, shock -5%): B / closed-form price / equilibrium solver price", f"{_g(o['fire_sale']['B'])} / {_g(o['fire_sale']['closed_form_price'], 6)} / {_g(o['fire_sale']['equilibrium_price'], 6)}"),
        ("  return: nonlinear / linear approximation r0/(1 - B)", f"{_g(o['fire_sale']['nonlinear_return'])} / {_g(o['fire_sale']['linear_return'])}"),
        ("  solvency threshold B* for a 2% shock (the linear threshold is 1)", f"{_g(o['fire_sale']['solvency_B_star_for_2pct_shock'])}"),
    ]
    for depth, r in o["clearing_vs_sequential"].items():
        rows.append((f"Agents, depth {depth} (B = {_g(3000 / float(depth), 3)}): clearing price / sequential price; insolvent holders (clearing, sequential)", f"{_g(r['clearing_price'])} / {_g(r['sequential_price'])}; {r['clearing_insolvent']}, {r['sequential_insolvent']}"))
    a = o["agents"]
    rows += [
        ("80 heterogeneous agents, 4 assets: largest price difference between the agent simulation and the aggregate solver; spectral radius; conservation errors (units, cash)", f"{a['max_price_difference_to_aggregate_solver']:.1e}; {_g(a['spectral_radius'])}; {a['units_conservation_error']:.1e}, {a['cash_conservation_error']:.1e}"),
        ("Endogenous impact (B0 0.5, phi 2, first drop 5%): total drop / linear drop / critical first drop", f"{_g(o['endogenous']['drop'])} / {_g(o['endogenous']['linear_drop'])} / {_g(o['endogenous']['critical_shock'])}"),
        ("Eisenberg-Noe chain (A owes B 10, B owes C 10, A holds 4): payments; closed cycle without outside assets: greatest and least clearing vectors", f"{o['network']['chain_payments']}; {o['network']['cycle_greatest']} and {o['network']['cycle_least']}"),
        ("Glasserman-Young star (paper's example as reconstructed): contagion index of the centre; peripheral defaults at a shock of 79 and of 81", f"{_g(o['network']['gy_contagion_index'])}; {o['network']['gy_defaults_at_shock_79']} and {o['network']['gy_defaults_at_shock_81']}"),
        ("Glasserman-Young inequality on random networks: checked / with contagion defaults / violations", f"{o['gy_random']['networks_checked']} / {o['gy_random']['with_contagion_defaults']} / {o['gy_random']['inequality_violations']}"),
        ("Default integration scenario: claim level / hypothetical parameters / spectral radius / engine margin-call price against closed form", f"{o['scenario_default']['claim_level']} / {o['scenario_default']['n_hypothetical']} / {_g(o['scenario_default']['spectral_radius'])} / {_g(o['scenario_default']['engine_p_star'], 8)} vs {_g(o['scenario_default']['closed_form_p_star'], 8)}"),
    ]
    lines = ["| Study (seeded, simulated) | Result |", "|---|---|"] + [f"| {a_} | {b_} |" for a_, b_ in rows]
    return "\n".join(lines)


def main() -> int:
    o = studies()
    block = markdown(o)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "systemic_studies.json").write_text(json.dumps(o, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else float(v)))
    if "--check" in sys.argv:
        doc = (ROOT / "docs" / "systemic_risk.md").read_text()
        m = re.search(r"<!-- numbers:begin -->\n(.*?)\n<!-- numbers:end -->", doc, re.S)
        if not m or m.group(1).strip() != block.strip():
            print("docs/systemic_risk.md differs from the script output")
            return 1
        print("docs/systemic_risk.md matches the script output")
        return 0
    print(block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
