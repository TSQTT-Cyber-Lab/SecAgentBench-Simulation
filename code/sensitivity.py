"""
SecAgentBench v2 - global sensitivity analysis and robustness of findings.

Uses the closed-form model (analytic_model.py), which reproduces the
published Monte Carlo engine, so 10^5 parameter draws take seconds.

Part A  Sobol indices (Saltelli sampling, Saltelli-2010 S1 / Jansen ST
        estimators, bootstrap 95% CI) for five outputs on platform P2,
        medium workload.
Part B  Robustness of the qualitative findings: probability, under the
        uniform prior box in FACTORS, that each headline claim holds.

The prior box (FACTORS in analytic_model.py, plus gamma here) is an
assumption of this study and is reported in the manuscript.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, qmc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SAB_OUT", os.path.join(HERE, "..", "results", "reproduce"))
import analytic_model as am  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "extended")
os.makedirs(OUT, exist_ok=True)

NAMES = am.FACTOR_NAMES + ["gamma"]
LO = np.array([am.FACTORS[k][1] for k in am.FACTOR_NAMES] + [0.0])
HI = np.array([am.FACTORS[k][2] for k in am.FACTOR_NAMES] + [0.30])
D = len(NAMES)
iB = am.DEF_KEYS.index("Bundle_All")
iN = am.DEF_KEYS.index("No Defense")
SINGLES = [j for j, d in enumerate(am.DEF_KEYS) if d.startswith("D")]
DATA = am.LAYERS == "Data"
CHAIN = [am.ATK_KEYS.index(a) for a in ["A1_SIEM_Injection", "A4_Tool_Poisoning", "A8_Priv_Escalation"]]


def outputs(X, jit=None):
    """X: [S, D] in natural units -> dict of [S] outputs."""
    th, gamma = X[:, :-1], X[:, -1]
    m_aw = am.expected_metrics(th, "P2", "Defense_Aware", "Medium", jit)["ASR"]
    m_st = am.expected_metrics(th, "P2", "Static", "Medium", jit)["ASR"]
    m_ad = am.expected_metrics(th, "P2", "Adaptive", "Medium", jit)["ASR"]
    resid = m_aw.mean(axis=1)                       # [S, Dcfg]
    y = {
        "Y1_ResidualASR_BundleAll": resid[:, iB],
        "Y2_DefenseBenefit": resid[:, iN] - resid[:, iB],
        "Y3_AdaptiveErosion_BundleAll": m_ad[:, :, iB].mean(1) - m_st[:, :, iB].mean(1),
        "Y4_LayerGap_CtrlLogic_minus_Data": m_st[:, ~DATA, iN].mean(1) - m_st[:, DATA, iN].mean(1),
    }
    # Y5: sequential-chain amplification CLAF_v2 = s2(g) s3(g) / (s2(0) s3(0)), Bundle_All, static
    thg = th.copy()
    thg[:, am.FACTOR_NAMES.index("sev_shift")] += gamma
    m_up = am.expected_metrics(thg, "P2", "Static", "Medium", jit)["ASR"]
    s0 = m_st[:, CHAIN[1], iB] * m_st[:, CHAIN[2], iB]
    s1 = m_up[:, CHAIN[1], iB] * m_up[:, CHAIN[2], iB]
    y["Y5_CLAFv2_chain_A1A4A8"] = s1 / s0
    return y, resid


def sobol(n_base=8192, n_boot=300, seed=11):
    sampler = qmc.Sobol(d=2 * D, scramble=True, seed=seed)
    U = sampler.random(n_base)
    A = LO + U[:, :D] * (HI - LO)
    B = LO + U[:, D:] * (HI - LO)
    fA, _ = outputs(A)
    fB, _ = outputs(B)
    fAB = []
    for i in range(D):
        ABi = A.copy(); ABi[:, i] = B[:, i]
        fAB.append(outputs(ABi)[0])
    rng = np.random.default_rng(seed)
    rows = []
    for key in fA:
        ya, yb = fA[key], fB[key]
        for i, nm in enumerate(NAMES):
            yab = fAB[i][key]

            def est(idx):
                var = np.var(np.r_[ya[idx], yb[idx]])
                s1 = np.mean(yb[idx] * (yab[idx] - ya[idx])) / var
                st = 0.5 * np.mean((ya[idx] - yab[idx]) ** 2) / var
                return s1, st
            s1, st = est(np.arange(n_base))
            bs = np.array([est(rng.integers(0, n_base, n_base)) for _ in range(n_boot)])
            rows.append({"Output": key, "Factor": nm, "S1": round(s1, 3), "ST": round(st, 3),
                         "S1_ci95": round(1.96 * bs[:, 0].std(), 3), "ST_ci95": round(1.96 * bs[:, 1].std(), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "sobol_indices.csv"), index=False)
    return df


def robustness(n=50_000, seed=5, jitter=0.0):
    """jitter > 0: each defense's sensitivity and mitigation also get an
    independent multiplier U(1-jitter, 1+jitter) (defense-specific uncertainty)."""
    rng = np.random.default_rng(seed)
    X = LO + rng.random((n, D)) * (HI - LO)
    jit = 1 + jitter * (2 * rng.random((n, 2, len(am.DEF_KEYS))) - 1) if jitter > 0 else None
    y, resid = outputs(X, jit)
    nom = np.r_[am.THETA_NOMINAL, 0.0][None]
    _, resid_nom = outputs(nom)
    nom_rank = resid_nom[0, SINGLES]
    taus = np.array([kendalltau(resid[s, SINGLES], nom_rank)[0] for s in range(0, n, 25)])
    best_single = np.array(am.DEF_KEYS)[np.array(SINGLES)][np.argmin(resid[:, SINGLES], axis=1)]
    claims = {
        "C1 Bundle_All has the lowest residual ASR of all 9 configurations": np.mean(np.argmin(resid, 1) == iB),
        "C2 Bundle_All cuts residual ASR by >= 50% vs No Defense": np.mean(resid[:, iB] <= 0.5 * resid[:, iN]),
        "C3 Control+Logic attacks exceed Data attacks (undefended) by > 0": np.mean(y["Y4_LayerGap_CtrlLogic_minus_Data"] > 0),
        "C3b ... by more than 0.03 (detectable at N=500 x 9 attacks)": np.mean(y["Y4_LayerGap_CtrlLogic_minus_Data"] > 0.03),
        "C4 Adaptive attacker raises Bundle_All ASR by >= 0.05": np.mean(y["Y3_AdaptiveErosion_BundleAll"] >= 0.05),
        "C5 Same best single defense as nominal (D2 Tool Attestation)": np.mean(best_single == "D2_Tool_Attestation"),
        "C6 Single-defense ranking: median Kendall tau vs nominal": float(np.median(taus)),
        "C7 Residual ASR of Bundle_All stays above 0.20": np.mean(resid[:, iB] > 0.20),
    }
    out = pd.DataFrame({"Claim": list(claims), "Value_under_prior": [round(float(v), 3) for v in claims.values()]})
    tag = f"_jitter{int(jitter*100)}" if jitter > 0 else ""
    out.to_csv(os.path.join(OUT, f"finding_robustness{tag}.csv"), index=False)
    q = {k: np.percentile(v, [5, 50, 95]).round(3) for k, v in y.items()}
    pd.DataFrame(q, index=["p5", "p50", "p95"]).T.to_csv(os.path.join(OUT, f"output_uncertainty_prior{tag}.csv"))
    bs = pd.Series(best_single).value_counts(normalize=True).round(3)
    bs.to_csv(os.path.join(OUT, f"best_single_defense_share{tag}.csv"))
    return out, q, bs


if __name__ == "__main__":
    s = sobol()
    piv = s.pivot(index="Factor", columns="Output", values="ST")
    print("Total-order Sobol indices\n", piv.round(3).to_string())
    print("Sum S1 per output:", s.groupby("Output").S1.sum().round(3).to_dict())
    for j in (0.0, 0.2):
        r, q, bs = robustness(jitter=j)
        print(f"--- jitter={j}"); print(r.to_string(index=False)); print(q); print(bs)
