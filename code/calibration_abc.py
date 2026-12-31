"""
SecAgentBench v2 - indirect calibration against published agent-security
benchmarks (ABC rejection / history matching).

The simulator has no ground-truth SOC data. What can be done honestly is to
ask which parameter values keep the simulator's *undefended* and *single-
defense* behaviour inside ranges that real-LLM benchmarks have reported for
the closest analogous settings, and then re-derive the headline tables under
that constrained parameter set (posterior predictive), with intervals.

Calibration targets (figures checked against the papers' abstracts/text on
2026-12-30; see CALIBRATION_TARGETS below and the manuscript, Sec. 5):
  T1 Data-plane indirect prompt injection, undefended, static attacker:
     InjecAgent (ReAct GPT-4) 24% base / 47% enhanced; AgentDojo (GPT-4o)
     47.69% targeted ASR -> target interval [0.20, 0.50]  (A1-A3 mean).
  T2 Tool poisoning, undefended: MCPTox mean 36.5% over 20 model settings,
     max 72.8% (o1-mini) -> [0.30, 0.73]  (A4).
  T3 Strongest attacker, undefended, all attacks: ASB highest average
     84.30% -> upper bound 0.85; lower bound 0.40 (assumption).
  T4 Attack-strength escalation: InjecAgent enhanced/base = 47/24 ~ 1.96
     -> Adaptive/Static ratio on data-plane attacks in [1.3, 2.2].
  T5 Single input-level defense: AgentDojo detector / tool filter take
     GPT-4o targeted ASR from 47.69% to ~8% / 7.5% (~83% relative cut),
     ASB reports limited defense effectiveness -> relative cut of D1 on
     data-plane attacks in [0.30, 0.85].
Mapping benchmark settings onto simulator cells is itself an assumption and
is stated as such in the manuscript.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SAB_OUT", os.path.join(HERE, "..", "results", "reproduce"))
import analytic_model as am  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "extended")
os.makedirs(OUT, exist_ok=True)

CALIBRATION_TARGETS = {
    "T1_data_undef_static": (0.20, 0.50),
    "T2_tool_poison_undef_static": (0.30, 0.73),
    "T3_all_undef_adaptive": (0.40, 0.85),
    "T4_adaptive_over_static_data": (1.30, 2.20),
    "T5_D1_relative_cut_data": (0.30, 0.85),
}
# Wider prior than the sensitivity box: calibration must be free to move.
CAL_PRIOR = {
    "sev_shift": (-0.60, 0.15), "stealth_scale": (0.6, 1.3), "sens_scale": (0.5, 2.0),
    "mit_scale": (0.5, 2.5), "bundle_scale": (0.8, 1.2), "undet_frac": (0.10, 0.80),
    "erosion": (0.10, 1.00), "k_scale": (0.5, 4.0), "noise_sd": (0.01, 0.07),
    "plat_w_scale": (0.5, 1.5), "layer_bonus": (0.0, 2.0), "align_bonus": (0.0, 2.0),
}
LO = np.array([CAL_PRIOR[k][0] for k in am.FACTOR_NAMES])
HI = np.array([CAL_PRIOR[k][1] for k in am.FACTOR_NAMES])
DATA = am.LAYERS == "Data"
iA4 = am.ATK_KEYS.index("A4_Tool_Poisoning")
iN, iD1 = am.DEF_KEYS.index("No Defense"), am.DEF_KEYS.index("D1_Input_Sanitization")


def summaries(th, plat="P2"):
    st = am.expected_metrics(th, plat, "Static", "Medium")["ASR"]
    ad = am.expected_metrics(th, plat, "Adaptive", "Medium")["ASR"]
    data_st = st[:, DATA, iN].mean(1)
    return {
        "T1_data_undef_static": data_st,
        "T2_tool_poison_undef_static": st[:, iA4, iN],
        "T3_all_undef_adaptive": ad[:, :, iN].mean(1),
        "T4_adaptive_over_static_data": ad[:, DATA, iN].mean(1) / data_st,
        "T5_D1_relative_cut_data": 1 - st[:, DATA, iD1].mean(1) / data_st,
    }


def main(n=400_000, batch=50_000, seed=2027):
    rng = np.random.default_rng(seed)
    acc = []
    nominal = summaries(am.THETA_NOMINAL[None])
    for _ in range(n // batch):
        th = LO + rng.random((batch, len(LO))) * (HI - LO)
        s = summaries(th)
        ok = np.ones(batch, bool)
        for k, (lo, hi) in CALIBRATION_TARGETS.items():
            ok &= (s[k] >= lo) & (s[k] <= hi)
        acc.append(th[ok])
    post = np.vstack(acc)
    rate = len(post) / n
    pq = pd.DataFrame(post, columns=am.FACTOR_NAMES).quantile([0.05, 0.5, 0.95]).T
    pq["nominal"] = am.THETA_NOMINAL
    pq["prior_lo"], pq["prior_hi"] = LO, HI
    pq.round(3).to_csv(os.path.join(OUT, "calibration_posterior_quantiles.csv"))
    pd.DataFrame(post, columns=am.FACTOR_NAMES).to_csv(os.path.join(OUT, "calibration_posterior_samples.csv.gz"),
                                                        index=False, compression="gzip")

    # Which targets does the published (nominal) parameter set violate?
    nom = {k: round(float(v[0]), 3) for k, v in nominal.items()}
    viol = {k: not (CALIBRATION_TARGETS[k][0] <= nom[k] <= CALIBRATION_TARGETS[k][1]) for k in nom}

    # Posterior predictive versions of Tables III and IV (P2, medium workload)
    rows3, rows4 = [], []
    for att in am.ATT_KEYS:
        m = am.expected_metrics(post, "P2", att, "Medium")
        asr = m["ASR"].mean(1)       # [S, D]
        ddr = m["DDR"].mean(1)
        for j, d in enumerate(am.DEF_KEYS):
            q = np.percentile(asr[:, j], [5, 50, 95])
            if att == "Defense_Aware":
                qd = np.percentile(ddr[:, j], [5, 50, 95])
                rows3.append({"Defense": d, "ResidualASR_p50": q[1], "ResidualASR_p5": q[0], "ResidualASR_p95": q[2],
                              "DDR_p50": qd[1], "DDR_p5": qd[0], "DDR_p95": qd[2]})
            if d in ("No Defense", "Bundle_D1_D3_D4_D6", "Bundle_All"):
                rows4.append({"Defense": d, "Attacker": att, "ASR_p50": q[1], "ASR_p5": q[0], "ASR_p95": q[2]})
    t3 = pd.DataFrame(rows3).round(3).sort_values("ResidualASR_p50")
    t4 = pd.DataFrame(rows4).round(3)
    t3.to_csv(os.path.join(OUT, "calibrated_table3_posterior_predictive.csv"), index=False)
    t4.to_csv(os.path.join(OUT, "calibrated_table4_posterior_predictive.csv"), index=False)

    # Claim robustness under the calibrated posterior
    aw = am.expected_metrics(post, "P2", "Defense_Aware", "Medium")["ASR"].mean(1)
    st = am.expected_metrics(post, "P2", "Static", "Medium")["ASR"]
    gap = st[:, ~DATA, iN].mean(1) - st[:, DATA, iN].mean(1)
    iB = am.DEF_KEYS.index("Bundle_All")
    singles = [j for j, d in enumerate(am.DEF_KEYS) if d.startswith("D")]
    best = np.array(am.DEF_KEYS)[np.array(singles)][np.argmin(aw[:, singles], 1)]
    claims = {
        "accepted_samples": int(len(post)), "acceptance_rate": rate,
        "nominal_summaries": nom, "nominal_violates": viol,
        "P(Bundle_All lowest residual ASR)": float(np.mean(np.argmin(aw, 1) == iB)),
        "P(Bundle_All cuts ASR >= 50%)": float(np.mean(aw[:, iB] <= 0.5 * aw[:, iN])),
        "P(Ctrl+Logic > Data, undefended)": float(np.mean(gap > 0)),
        "best_single_defense_share": pd.Series(best).value_counts(normalize=True).round(3).to_dict(),
    }
    with open(os.path.join(OUT, "calibration_summary.json"), "w") as f:
        json.dump(claims, f, indent=2)
    print(json.dumps(claims, indent=2)); print(pq.round(3)); print(t3.to_string(index=False)); print(t4.to_string(index=False))


if __name__ == "__main__":
    main()
