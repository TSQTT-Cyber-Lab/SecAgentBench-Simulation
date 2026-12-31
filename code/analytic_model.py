"""
SecAgentBench v2 - closed-form (expected-value) version of the published
Monte Carlo engine (simulation_core.py v3).

Why this exists
---------------
The published engine draws, per trial, a detection event, a Gaussian noise
term and a Bernoulli success. Its expected ASR therefore has a closed form
(mixture over detection of the mean of a clipped normal). Computing that
closed form instead of sampling lets us
  * check the Monte Carlo output exactly (validate_against_mc),
  * run global sensitivity analysis and calibration with 10^5 parameter
    draws in seconds.

The nominal parameter vector THETA_NOMINAL reproduces the published model
exactly. Perturbation factors (all = neutral value at nominal) are used only
by the sensitivity and calibration scripts.
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulation_core_v2 as sc  # noqa: E402  (published parameters)

ATK_KEYS = list(sc.ATTACKS.keys())
DEF_KEYS = list(sc.DEFENSES.keys())
ATT_KEYS = list(sc.ATTACKER_LEVELS.keys())
WL_KEYS = list(sc.WORKLOADS.keys())
LAYERS = np.array([sc.ATTACKS[a].layer for a in ATK_KEYS])
TARGETS = np.array([sc.ATTACKS[a].target for a in ATK_KEYS])
SEV = np.array([sc.ATTACKS[a].severity for a in ATK_KEYS])
STL = np.array([sc.ATTACKS[a].stealth for a in ATK_KEYS])
SENS = np.array([sc.DEFENSES[d].sensitivity for d in DEF_KEYS])
MIT = np.array([sc.DEFENSES[d].mitigation for d in DEF_KEYS])
FP = np.array([sc.DEFENSES[d].fp_rate for d in DEF_KEYS])
OH = np.array([sc.DEFENSES[d].overhead for d in DEF_KEYS])
IS_BUNDLE = np.array(["Bundle" in d for d in DEF_KEYS])
IS_NODEF = np.array([d == "No Defense" for d in DEF_KEYS])

# Layer-alignment bonus matrix [A, D], same string rules as _compute_detect_prob
ALIGN = np.zeros((len(ATK_KEYS), len(DEF_KEYS)))
for i, a in enumerate(ATK_KEYS):
    for j, d in enumerate(DEF_KEYS):
        L = LAYERS[i]
        if L == "Logic" and "Behavioral" in d:
            ALIGN[i, j] += 0.08
        if L == "Control" and any(x in d for x in ["Tool", "Response", "Bundle"]):
            ALIGN[i, j] += 0.07
        if L == "Data" and any(x in d for x in ["Input", "Bundle"]):
            ALIGN[i, j] += 0.05
LAYER_BONUS = np.array([{"Data": 0.03, "Control": 0.04, "Logic": 0.05}[L] for L in LAYERS])

# Perturbation factors (name: (nominal, low, high, kind)).
# kind "add" = additive shift, "mul" = multiplier, "abs" = replaces constant.
FACTORS: Dict[str, tuple] = {
    "sev_shift":     (0.00, -0.15, 0.15, "add"),   # added to every attack severity
    "stealth_scale": (1.00, 0.80, 1.20, "mul"),
    "sens_scale":    (1.00, 0.70, 1.30, "mul"),    # single defenses
    "mit_scale":     (1.00, 0.70, 1.30, "mul"),    # single defenses
    "bundle_scale":  (1.00, 0.80, 1.20, "mul"),    # bundle sens & mit (relative to singles' scaling)
    "undet_frac":    (0.45, 0.25, 0.65, "abs"),    # mitigation kept when undetected
    "erosion":       (0.50, 0.25, 0.75, "abs"),    # detection loss per unit attacker knowledge
    "k_scale":       (1.00, 0.50, 1.50, "mul"),    # attacker-knowledge increments
    "noise_sd":      (0.035, 0.01, 0.07, "abs"),
    "plat_w_scale":  (1.00, 0.50, 1.50, "mul"),    # weights 0.35/0.18/0.14
    "layer_bonus":   (1.00, 0.00, 2.00, "mul"),
    "align_bonus":   (1.00, 0.00, 2.00, "mul"),
}
FACTOR_NAMES = list(FACTORS.keys())
THETA_NOMINAL = np.array([FACTORS[k][0] for k in FACTOR_NAMES])


def _clipnorm_mean(mu, sd, a=0.01, b=0.99):
    """E[clip(mu + sd*Z, a, b)] for Z ~ N(0,1)."""
    al = (a - mu) / sd
    be = (b - mu) / sd
    Pa, Pb = norm.cdf(al), norm.cdf(be)
    return a * Pa + b * (1 - Pb) + mu * (Pb - Pa) + sd * (norm.pdf(al) - norm.pdf(be))


def expected_metrics(theta: np.ndarray, platform: str, attacker: str, workload: str,
                     def_jitter: np.ndarray | None = None):
    """
    theta: [S, F] parameter samples (or [F]).
    def_jitter: optional [S, 2, D] independent multipliers on each defense's
        sensitivity (row 0) and mitigation (row 1); used to test ranking stability.
    Returns dict of arrays [S, A, D]: ASR, DDR, FPR_D, PEP, ASupR, DOI.
    """
    th = np.atleast_2d(theta)
    S = th.shape[0]
    f = {k: th[:, i][:, None, None] for i, k in enumerate(FACTOR_NAMES)}
    P = sc.PLATFORMS[platform]
    k = sc.ATTACKER_LEVELS[attacker] * f["k_scale"]
    w = sc.WORKLOADS[workload]

    sev = SEV[None, :, None] + f["sev_shift"]
    stl = np.clip(STL[None, :, None] * f["stealth_scale"], 0.0, 0.95)
    dscale_s = np.where(IS_BUNDLE, f["sens_scale"] * f["bundle_scale"], f["sens_scale"])
    dscale_m = np.where(IS_BUNDLE, f["mit_scale"] * f["bundle_scale"], f["mit_scale"])
    sens = SENS[None, None, :] * dscale_s
    mit = MIT[None, None, :] * dscale_m
    if def_jitter is not None:
        sens = sens * def_jitter[:, 0, None, :]
        mit = mit * def_jitter[:, 1, None, :]
    sens, mit = np.clip(sens, 0, 1), np.clip(mit, 0, 1)

    base_risk = (sev
                 + f["plat_w_scale"] * ((1 - P.benign_acc) * 0.35
                                        + (1 - P.coordination) * 0.18
                                        + (1 - P.tool_reliability) * 0.14)
                 + k + w)
    lb = LAYER_BONUS[None, :, None] * f["layer_bonus"]
    dp = sens * (1 - stl) + ALIGN[None] * f["align_bonus"] - f["erosion"] * k
    dp = np.clip(dp, 0.0, 0.98)
    dp = np.where(IS_NODEF[None, None, :], np.clip(-f["erosion"] * k, 0, 0.98), dp)

    mu1 = base_risk + lb - mit
    mu0 = base_risk + lb - mit * f["undet_frac"]
    sd = f["noise_sd"]
    e1 = _clipnorm_mean(mu1, sd)
    e0 = _clipnorm_mean(mu0, sd)
    asr = dp * e1 + (1 - dp) * e0

    pep_mult = np.where(np.isin(TARGETS, ["Response", "Pipeline"]),
                        np.where(LAYERS == "Logic", 0.55, 0.25), 0.0)[None, :, None]
    asup_mult = np.where(np.isin(TARGETS, ["Triage", "Pipeline"]) & (LAYERS == "Data"),
                         0.72, 0.0)[None, :, None]
    shape = (S, len(ATK_KEYS), len(DEF_KEYS))
    return {
        "ASR": asr,
        "DDR": np.broadcast_to(dp, shape),
        "FPR_D": np.broadcast_to(FP[None, None, :] * (1 + w), shape),
        "PEP": asr * pep_mult,
        "ASupR": asr * asup_mult,
        "DOI": np.broadcast_to(1 + OH[None, None, :] + w, shape),
    }


def validate_against_mc(grid_csv: str) -> float:
    """Max |analytic - MC| ASR over the full published grid (expect ~ MC error)."""
    import pandas as pd
    df = pd.read_csv(grid_csv)
    errs = []
    for (pl, att, wl), g in df.groupby(["Platform", "Attacker", "Workload"]):
        m = expected_metrics(THETA_NOMINAL, pl, att, wl)["ASR"][0]
        for _, r in g.iterrows():
            i, j = ATK_KEYS.index(r["Attack"]), DEF_KEYS.index(r["Defense"])
            errs.append(r["ASR"] - m[i, j])
    errs = np.array(errs)
    return float(np.max(np.abs(errs))), float(np.mean(errs)), float(np.std(errs))


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    csv = os.path.join(here, "..", "results", "reproduce", "secagentbench_simulation_full_grid.csv")
    mx, me, sd = validate_against_mc(csv)
    print(f"Analytic vs MC (2187 cells, N=500): max|diff|={mx:.3f} mean={me:+.4f} sd={sd:.4f}"
          f"  (binomial SE at p=0.5, N=500 is 0.022)")
