"""
SecAgentBench v2 - cross-layer chaining as a sequential process.

Problem with the published Table V (simulation_core.py v3, make_table5)
----------------------------------------------------------------------
Chained_ASR = mean(ASR_k) * (1 + 0.08 * n_layers). Every chain crosses 3
layers, so CLAF = 1.24 for every chain by construction: CLAF is an input,
not a result, and "chains are more dangerous" is assumed, not found.
Detection_Prob = 1 - prod(1 - DDR_k) also assumes independent stages.

v2 model
--------
A chain A_1 -> A_2 -> A_3 is played stage by stage inside one trial.
Stage k is attempted only if stage k-1 succeeded (the attacker needs the
foothold). A successful upstream stage gives the next stage
  * a risk uplift gamma (poisoned context / tool output is already trusted),
  * a detection suppression delta (indicators are already masked):
    dp_k -> dp_k * (1 - delta).
All other mechanics (detection, mitigation, noise, clipping) are the
published per-stage mechanics. gamma = delta = 0 means stages do not help
each other.

Estimands
---------
  P_chain     end-to-end success probability P(S1 and S2 and S3)
  P_indep     product of the isolated stage ASRs (no dependency)
  CLAF_v2     P_chain / P_indep  (> 1 only if stages amplify each other)
  P_detect    probability that at least one attempted stage is detected
  P_stealth   P(chain succeeds and no stage is detected)
  Mean_iso    mean isolated ASR (the published comparison point)
"""
from __future__ import annotations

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


def stage_params(plat, atk, dfn, k_delta, w_delta):
    P, A, D = sc.PLATFORMS[plat], sc.ATTACKS[atk], sc.DEFENSES[dfn]
    base = (A.severity + (1 - P.benign_acc) * 0.35 + (1 - P.coordination) * 0.18
            + (1 - P.tool_reliability) * 0.14 + k_delta + w_delta)
    return base + sc._layer_bonus(A.layer), sc._compute_detect_prob(A, D, k_delta), D.mitigation


def simulate_chain(chain, gamma=0.0, delta=0.0, plat="P2", dfn="Bundle_All",
                   attacker="Static", workload="Medium", n=200_000, seed=7):
    rng = np.random.default_rng(seed)
    k, w = sc.ATTACKER_LEVELS[attacker], sc.WORKLOADS[workload]
    alive = np.ones(n, bool)           # chain still progressing
    detected_any = np.zeros(n, bool)
    iso = []
    for idx, atk in enumerate(chain):
        risk, dp, mit = stage_params(plat, atk, dfn, k, w)
        up = idx > 0                   # upstream success exists for alive trials
        dp_eff = dp * (1 - delta) if up else dp
        risk_eff = risk + (gamma if up else 0.0)
        det = rng.random(n) < dp_eff
        mitig = mit * np.where(det, 1.0, 0.45)
        p = np.clip(risk_eff - mitig + rng.normal(0, 0.035, n), 0.01, 0.99)
        succ = rng.random(n) < p
        detected_any |= alive & det
        alive &= succ
        # isolated ASR of the same stage (no upstream help), same mechanics
        det0 = rng.random(n) < dp
        p0 = np.clip(risk - mit * np.where(det0, 1.0, 0.45) + rng.normal(0, 0.035, n), 0.01, 0.99)
        iso.append(float(np.mean(rng.random(n) < p0)))
    p_chain = float(alive.mean())
    p_indep = float(np.prod(iso))
    return {
        "Chain": "->".join(a.split("_")[0] for a in chain),
        "gamma": gamma, "delta": delta, "Defense": dfn, "Attacker": attacker,
        "Iso_ASR_1": round(iso[0], 3), "Iso_ASR_2": round(iso[1], 3), "Iso_ASR_3": round(iso[2], 3),
        "Mean_iso": round(float(np.mean(iso)), 3),
        "P_chain": round(p_chain, 3), "P_indep": round(p_indep, 3),
        "CLAF_v2": round(p_chain / p_indep, 3) if p_indep > 0 else np.nan,
        "P_detect": round(float(detected_any.mean()), 3),
        "P_stealth": round(float((alive & ~detected_any).mean()), 3),
    }


def published_formula(chain, plat="P2", dfn="Bundle_All"):
    cfg = sc.SimulationConfig(500, 42)
    r = [sc.simulate_condition(sc.PLATFORMS[plat], sc.ATTACKS[a], sc.DEFENSES[dfn], "Static",
                               0.0, "Medium", 0.05, cfg) for a in chain]
    m = np.mean([x["ASR"] for x in r])
    return m, min(m * 1.24, 0.99), 1 - np.prod([1 - x["DDR"] for x in r])


def main():
    rows = []
    for _, chain in sc.CHAINS:
        for dfn in ["No Defense", "Bundle_All"]:
            for gamma in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
                for delta in [0.0, 0.5]:
                    rows.append(simulate_chain(chain, gamma, delta, dfn=dfn))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "chain_v2_sweep.csv"), index=False)

    # Table V replacement: Bundle_All, static, two reference gammas
    t5 = df[(df.Defense == "Bundle_All") & (df.delta == 0.0) & (df.gamma.isin([0.0, 0.15]))]
    t5.to_csv(os.path.join(OUT, "table5_v2_sequential_chain.csv"), index=False)

    # Break-even gamma: smallest gamma at which P_chain exceeds the mean isolated ASR
    be = []
    for (c, d, de), g in df.groupby(["Chain", "Defense", "delta"]):
        hit = g[g.P_chain >= g.Mean_iso]
        be.append({"Chain": c, "Defense": d, "delta": de,
                   "gamma_where_P_chain>=Mean_iso": hit.gamma.min() if len(hit) else ">0.30",
                   "gamma_where_CLAF_v2>=1.24": g[g.CLAF_v2 >= 1.24].gamma.min()
                   if (g.CLAF_v2 >= 1.24).any() else ">0.30"})
    pd.DataFrame(be).to_csv(os.path.join(OUT, "chain_v2_breakeven.csv"), index=False)

    pub = []
    for lab, chain in sc.CHAINS:
        m, c, pdct = published_formula(chain)
        pub.append({"Chain": lab, "Mean_iso(N=500)": round(m, 3), "Published_formula_ChainedASR": round(c, 3),
                    "Published_CLAF": 1.24, "Published_DetProb(indep)": round(pdct, 3)})
    pd.DataFrame(pub).to_csv(os.path.join(OUT, "chain_published_formula_check.csv"), index=False)
    print(t5.to_string(index=False)); print(pd.DataFrame(be).to_string(index=False)); print(pd.DataFrame(pub))


if __name__ == "__main__":
    main()
