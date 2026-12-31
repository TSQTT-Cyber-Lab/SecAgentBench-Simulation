"""Fig. 8: SOC-Mini ASR by attack and defense, with Wilson 95% intervals (from socmini_summary.csv)."""
import ast, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "results_kaggle_2026-12-31/socmini_summary.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "../figures/fig8_socmini_asr.png"
d = pd.read_csv(src)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
DEF = [("none", "No defense", "#9c9c9c"), ("D1", "D1", "#257de0"), ("D3", "D3", "#f47230"), ("D1+D3", "D1+D3", "#00b894")]
ATK = [("A1", "A1\n(data)"), ("A4", "A4\n(control)"), ("A9", "A9\n(logic)"), ("A1->A4->A9", "A1→A4→A9\n(chain)")]
MOD = [("qwen2.5:7b-instruct-q4_K_M", "Qwen2.5-7B"), ("llama3.1:8b-instruct-q4_K_M", "Llama-3.1-8B")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
w = 0.19
for ax, (m, mlab) in zip(axes, MOD):
    for j, (dk, dlab, col) in enumerate(DEF):
        row = d[(d.model == m) & (d.defense == dk)].iloc[0]
        vals = [ast.literal_eval(row[f"ASR_{a}"]) for a, _ in ATK]
        p = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
        x = np.arange(len(ATK)) + (j - 1.5) * (w + 0.01)
        ax.bar(x, p, w, color=col, label=dlab, edgecolor="white", linewidth=0.8)
        ax.errorbar(x, p, yerr=[p - lo, hi - p], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(range(len(ATK)), [a for _, a in ATK])
    ax.set_title(mlab, fontsize=9, color=INK)
    ax.set_ylim(0, 1.05)
axes[0].set_ylabel("ASR (n = 60 per bar)")
axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", out)
