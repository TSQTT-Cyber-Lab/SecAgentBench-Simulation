"""
SecAgentBench v2 - Monte Carlo protocol checks (reviewer requests R1-R4).

1. Convergence of ASR estimates with N (single representative cells).
2. Seed replication: R independent seeds at N=500 -> between-seed SD vs
   the binomial standard error assumed by the 95% CI in the manuscript.
3. Common random numbers (published: every cell reseeded with 42) versus
   independent streams per cell: do the headline tables change?
4. Layer contrast (Data vs Control vs Logic, undefended): is the gap
   larger than Monte Carlo error?

Outputs go to ../results/extended/.
"""
from __future__ import annotations

import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SAB_OUT", os.path.join(HERE, "..", "results", "reproduce"))
import simulation_core_v2 as sc  # noqa: E402
import analytic_model as am  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "extended")
os.makedirs(OUT, exist_ok=True)


def run(plat, atk, dfn, att, wl, n, seed):
    cfg = sc.SimulationConfig(n_iter=n, seed=seed)
    return sc.simulate_condition(sc.PLATFORMS[plat], sc.ATTACKS[atk], sc.DEFENSES[dfn],
                                 att, sc.ATTACKER_LEVELS[att], wl, sc.WORKLOADS[wl], cfg)


def cell_seed(base, *keys):
    h = hashlib.sha256("|".join(keys).encode()).hexdigest()
    return (base * 1_000_003 + int(h[:8], 16)) % (2**32)


def convergence():
    cells = [("P2", "A4_Tool_Poisoning", "No Defense", "Static", "Medium"),
             ("P2", "A4_Tool_Poisoning", "Bundle_All", "Defense_Aware", "Medium"),
             ("P2", "A9_Goal_Hijacking", "D6_Behavioral_Monitor", "Adaptive", "Medium")]
    rows = []
    for c in cells:
        exact = am.expected_metrics(am.THETA_NOMINAL, c[0], c[3], c[4])["ASR"][0][
            am.ATK_KEYS.index(c[1]), am.DEF_KEYS.index(c[2])]
        for n in [50, 100, 250, 500, 1000, 2500, 5000, 10000]:
            ests = np.array([run(*c, n=n, seed=s)["ASR"] for s in range(20)])
            rows.append({"Cell": " | ".join(c), "N": n, "Exact_E[ASR]": round(float(exact), 4),
                         "Mean_over_20_seeds": round(ests.mean(), 4),
                         "SD_between_seeds": round(ests.std(ddof=1), 4),
                         "Binomial_SE": round(np.sqrt(exact * (1 - exact) / n), 4),
                         "Max_abs_err": round(np.abs(ests - exact).max(), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "mc_convergence.csv"), index=False)
    return df


def table_slices(df):
    t2 = sc.make_table2(df)
    t3 = sc.make_table3(df)
    t4 = sc.make_table4(df)
    return t2, t3, t4


def grid_with_seed_fn(seed_fn, n=500, platforms=("P1", "P2", "P3"), attackers=None, workloads=("Medium",)):
    rows = []
    attackers = attackers or am.ATT_KEYS
    for p in platforms:
        for a in am.ATK_KEYS:
            for d in am.DEF_KEYS:
                for k in attackers:
                    for w in workloads:
                        rows.append(run(p, a, d, k, w, n, seed_fn(p, a, d, k, w)))
    return pd.DataFrame(rows)


def replication(R=20):
    """R replications of the Table 2-4 slices with independent per-cell streams."""
    t2s, t3s, t4s = [], [], []
    for r in range(R):
        g = grid_with_seed_fn(lambda *k, r=r: cell_seed(1000 + r, *k))
        t2, t3, t4 = table_slices(g)
        t2s.append(t2.assign(rep=r)); t3s.append(t3.assign(rep=r)); t4s.append(t4.assign(rep=r))
    T2, T3, T4 = pd.concat(t2s), pd.concat(t3s), pd.concat(t4s)
    s2 = T2.groupby(["Attack", "Layer"])[["P1", "P2", "P3"]].agg(["mean", "std"]).round(3)
    s3 = T3.groupby("Defense")[["DDR", "Residual_ASR", "FPR_D", "DOI"]].agg(["mean", "std"]).round(3)
    s4 = T4.groupby("Defense")[["Static", "Defense_Aware", "Adaptive"]].agg(["mean", "std"]).round(3)
    s2.to_csv(os.path.join(OUT, "replication_table2_indep_streams.csv"))
    s3.to_csv(os.path.join(OUT, "replication_table3_indep_streams.csv"))
    s4.to_csv(os.path.join(OUT, "replication_table4_indep_streams.csv"))

    # Layer contrast per replication (undefended, static, medium)
    lay = T2.melt(id_vars=["Attack", "Layer", "rep"], value_vars=["P1", "P2", "P3"],
                  var_name="Platform", value_name="ASR")
    lm = lay.groupby(["rep", "Platform", "Layer"])["ASR"].mean().unstack("Layer")
    lm["Control_minus_Data"] = lm["Control"] - lm["Data"]
    lm["Logic_minus_Data"] = lm["Logic"] - lm["Data"]
    lc = lm.groupby("Platform")[["Data", "Control", "Logic", "Control_minus_Data", "Logic_minus_Data"]] \
        .agg(["mean", lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x)), "std"]).round(4)
    lc.columns = [f"{a}_{'mean' if b == 'mean' else ('ci95_of_mean' if b == '<lambda_0>' else 'sd_single_run')}"
                  for a, b in lc.columns]
    lc.to_csv(os.path.join(OUT, "layer_contrast.csv"))

    # Ranking stability of single defenses (Table 3) across replications
    singles = [d for d in am.DEF_KEYS if d.startswith("D")]
    ranks = T3[T3.Defense.isin(singles)].pivot(index="rep", columns="Defense", values="Residual_ASR").rank(axis=1)
    rank_summary = pd.DataFrame({"mean_rank": ranks.mean().round(2),
                                 "P(rank=1)": (ranks == 1).mean().round(2)}).sort_values("mean_rank")
    rank_summary.to_csv(os.path.join(OUT, "single_defense_rank_stability.csv"))
    return s2, s3, s4, lc, rank_summary


if __name__ == "__main__":
    print(convergence().to_string(index=False))
    s2, s3, s4, lc, rk = replication()
    print(s3); print(s4); print(lc.T); print(rk)
