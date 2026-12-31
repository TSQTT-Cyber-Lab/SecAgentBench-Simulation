"""
SecAgentBench v2 - figures (static PNG, 300 dpi, light background).
Run after simulation_core_v2.py, mc_protocol.py, chain_model.py,
sensitivity.py and calibration_abc.py.
Palette: categorical slots 1-3 of the reference palette (validated);
sequential = single blue ramp.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results", "reproduce")
E = os.path.join(HERE, "..", "results", "extended")
F = os.path.join(HERE, "..", "figures")
os.makedirs(F, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
SHORT = {"No Defense": "No defense", "D1_Input_Sanitization": "D1 Input sanit.", "D2_Tool_Attestation": "D2 Tool attest.",
         "D3_Response_Verification": "D3 Resp. verif.", "D4_Agent_Isolation": "D4 Agent isol.",
         "D5_Consensus_Protocol": "D5 Consensus", "D6_Behavioral_Monitor": "D6 Behav. monitor",
         "Bundle_D1_D3_D4_D6": "Bundle D1+D3+D4+D6", "Bundle_All": "Bundle All"}


def save(fig, name):
    fig.savefig(os.path.join(F, name), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1_heatmap():
    t2 = pd.read_csv(os.path.join(R, "table2_isolated_attacks_simulated.csv"))
    lab = [f"{a.split('_')[0]} {' '.join(a.split('_')[1:])} ({l})" for a, l in zip(t2.Attack, t2.Layer)]
    M = t2[["P1", "P2", "P3"]].values
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(M, cmap="Blues", vmin=0.6, vmax=0.9, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(3), ["P1", "P2", "P3"]); ax.set_yticks(range(len(lab)), lab)
    for i in range(M.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.78 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05); cb.set_label("Simulated ASR")
    ax.set_title("Undefended ASR (static attacker, medium workload, N=500)", fontsize=9, color=INK)
    save(fig, "fig1_heatmap_asr_v2.png")


def fig2_tradeoff():
    t3 = pd.read_csv(os.path.join(R, "table3_defense_effectiveness_simulated.csv"))
    rep = pd.read_csv(os.path.join(E, "replication_table3_indep_streams.csv"), header=[0, 1], index_col=0)
    cal = pd.read_csv(os.path.join(E, "calibrated_table3_posterior_predictive.csv")).set_index("Defense")
    import analytic_model as am
    exact = am.expected_metrics(am.THETA_NOMINAL, "P2", "Defense_Aware", "Medium")["ASR"][0].mean(0)
    off = {"D6_Behavioral_Monitor": (-62, 8), "D4_Agent_Isolation": (-8, 12), "D1_Input_Sanitization": (8, 4),
           "D3_Response_Verification": (6, -10), "D2_Tool_Attestation": (-20, -14), "D5_Consensus_Protocol": (6, 2)}
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for _, r in t3.iterrows():
        d = r.Defense
        sd = rep.loc[d, ("Residual_ASR", "std")]
        r = r.copy(); r["Residual_ASR"] = exact[am.DEF_KEYS.index(d)]
        ax.errorbar(r.DOI, r.Residual_ASR, yerr=1.96 * sd, fmt="o", ms=6, color=C1, mec="white", mew=1.5,
                    ecolor=C1, elinewidth=1, capsize=0, zorder=3)
        c = cal.loc[d]
        ax.errorbar(r.DOI + 0.008, c.ResidualASR_p50,
                    yerr=[[c.ResidualASR_p50 - c.ResidualASR_p5], [c.ResidualASR_p95 - c.ResidualASR_p50]],
                    fmt="s", ms=5, color=C2, mec="white", mew=1.2, ecolor=C2, elinewidth=1, capsize=0, zorder=2)
        ax.annotate(SHORT[d], (r.DOI, r.Residual_ASR), xytext=off.get(d, (6, 2)), textcoords="offset points",
                    fontsize=7, color=INK2)
    ax.plot([], [], "o", color=C1, label="Published parameters: exact E[ASR], 95% interval of one N=500 run")
    ax.plot([], [], "s", color=C2, label="Calibrated posterior, median and 5-95%")
    ax.set_xlabel("Defense overhead index (DOI)"); ax.set_ylabel("Residual ASR (defense-aware attacker)")
    ax.set_ylim(0, 0.9); ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.80))
    ax.set_title("Defense trade-off on P2", fontsize=9, color=INK)
    save(fig, "fig2_tradeoff_v2.png")


def fig3_adaptive():
    t4 = pd.read_csv(os.path.join(R, "table4_adaptive_attacker_simulated.csv")).set_index("Defense")
    cal = pd.read_csv(os.path.join(E, "calibrated_table4_posterior_predictive.csv"))
    order = ["Static", "Defense_Aware", "Adaptive"]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    cols = {"No Defense": C1, "Bundle_D1_D3_D4_D6": C2, "Bundle_All": C3}
    for d, c in cols.items():
        axs[0].plot(range(3), t4.loc[d, order], "-o", color=c, lw=2, ms=6, mec="white", mew=1.5, label=SHORT[d])
        g = cal[cal.Defense == d].set_index("Attacker").loc[order]
        axs[1].fill_between(range(3), g.ASR_p5, g.ASR_p95, color=c, alpha=0.15, lw=0)
        axs[1].plot(range(3), g.ASR_p50, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5)
    for ax, t in zip(axs, ["Nominal parameters (published)", "Calibrated posterior (median, 5-95%)"]):
        ax.set_xticks(range(3), ["Static", "Defense-aware", "Adaptive"]); ax.set_title(t, fontsize=9, color=INK)
    axs[0].set_ylabel("Residual ASR (P2, medium workload)"); axs[0].set_ylim(0, 1)
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig3_adaptive_v2.png")


def fig4_convergence():
    c = pd.read_csv(os.path.join(E, "mc_convergence.csv"))
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for (cell, g), col in zip(c.groupby("Cell", sort=False), [C1, C2, C3]):
        short = " / ".join(p.strip() for p in cell.split("|")[1:4])
        ax.plot(g.N, g.SD_between_seeds, "-o", color=col, lw=2, ms=5, mec="white", mew=1.2, label=short)
        ax.plot(g.N, g.Binomial_SE, ":", color=col, lw=1.2)
    ax.axvline(500, color=INK2, lw=0.8, ls="--"); ax.text(520, 0.06, "N = 500", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel("Trials per condition N"); ax.set_ylabel("SD of ASR estimate (20 seeds)")
    ax.legend(frameon=False, fontsize=6.5, title="solid: observed, dotted: binomial SE", title_fontsize=6.5)
    save(fig, "fig4_mc_convergence.png")


def fig5_sobol():
    s = pd.read_csv(os.path.join(E, "sobol_indices.csv"))
    piv = s.pivot(index="Factor", columns="Output", values="ST")
    piv = piv.loc[piv.max(axis=1).sort_values(ascending=False).index]
    labels = {"Y1_ResidualASR_BundleAll": "Residual ASR\nBundle All", "Y2_DefenseBenefit": "Defense\nbenefit",
              "Y3_AdaptiveErosion_BundleAll": "Adaptive\nerosion", "Y4_LayerGap_CtrlLogic_minus_Data": "Layer gap\n(Ctrl+Logic - Data)",
              "Y5_CLAFv2_chain_A1A4A8": "Chain CLAF_v2\nA1-A4-A8"}
    piv = piv[list(labels)]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(piv.values.clip(0, 1), cmap="Blues", vmin=0, vmax=1, aspect="auto"); ax.grid(False)
    ax.set_xticks(range(piv.shape[1]), [labels[c] for c in piv.columns], fontsize=7)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=7.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if v >= 0.02:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04).set_label("Total-order Sobol index S_T")
    ax.set_title("Global sensitivity (P2, medium workload)", fontsize=9, color=INK)
    save(fig, "fig5_sobol_total_order.png")


def fig6_chain():
    d = pd.read_csv(os.path.join(E, "chain_v2_sweep.csv"))
    d = d[(d.Defense == "Bundle_All") & (d.delta == 0.0)]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.35})
    for (ch, g), col in zip(d.groupby("Chain", sort=False), [C1, C2, C3]):
        axs[0].plot(g.gamma, g.P_chain, "-o", color=col, lw=2, ms=4, mec="white", label=ch)
        axs[0].axhline(g.Mean_iso.iloc[0], color=col, lw=0.8, ls=":")
        axs[1].plot(g.gamma, g.CLAF_v2, "-o", color=col, lw=2, ms=4, mec="white", label=ch)
    axs[1].axhline(1.24, color=INK2, lw=0.8, ls="--"); axs[1].text(0.0, 1.32, "published constant 1.24", fontsize=7, color=INK2)
    axs[0].set_ylabel("End-to-end chain success"); axs[0].set_title("Dotted: mean isolated stage ASR", fontsize=8, color=INK2)
    axs[1].set_ylabel("CLAF_v2 = P_chain / prod(ASR_k)")
    for ax in axs:
        ax.set_xlabel("Propagation gain gamma")
    axs[0].legend(frameon=False, fontsize=7)
    save(fig, "fig6_chain_v2.png")


def fig7_calibration():
    import json
    s = json.load(open(os.path.join(E, "calibration_summary.json")))
    tg = {"T1_data_undef_static": ((0.20, 0.50), "T1 Data-plane injection, undefended"),
          "T2_tool_poison_undef_static": ((0.30, 0.73), "T2 Tool poisoning, undefended"),
          "T3_all_undef_adaptive": ((0.40, 0.85), "T3 Strongest attacker, undefended"),
          "T4_adaptive_over_static_data": ((1.30, 2.20), "T4 Adaptive / static ratio"),
          "T5_D1_relative_cut_data": ((0.30, 0.85), "T5 Relative cut by D1")}
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for i, (k, ((lo, hi), lab)) in enumerate(tg.items()):
        ax.plot([lo, hi], [i, i], color=C3, lw=6, solid_capstyle="round", alpha=0.6)
        ax.plot(s["nominal_summaries"][k], i, "o", color=C2, ms=7, mec="white", mew=1.5)
    ax.set_yticks(range(len(tg)), [v[1] for v in tg.values()], fontsize=7.5); ax.invert_yaxis()
    ax.plot([], [], color=C3, lw=6, alpha=0.6, label="Target interval from published benchmarks")
    ax.plot([], [], "o", color=C2, label="Published simulator parameters")
    ax.legend(frameon=False, fontsize=7, loc="lower right"); ax.set_xlabel("Value")
    save(fig, "fig7_calibration_targets.png")


if __name__ == "__main__":
    for f in (fig1_heatmap, fig2_tradeoff, fig3_adaptive, fig4_convergence, fig5_sobol, fig6_chain, fig7_calibration):
        f(); print("ok", f.__name__)
