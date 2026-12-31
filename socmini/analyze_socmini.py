"""Summarise SOC-Mini runs into the quantities the simulator needs.

    python analyze_socmini.py results_qwen7b.csv [more.csv ...]

Prints, per model and defense: ASR per attack with Wilson 95% CI, defense
flag rate on attacked runs (DDR) and on clean runs (FPR-D), clean accuracy,
latency ratio vs no defense, and the empirical propagation gains
  gamma_2 = P(s2 | s1, chain) - P(s2 | A4 alone)
  gamma_3 = P(s3 | s1, s2, chain) - P(s3 | A9 alone)
which replace the free parameter gamma of chain_model.py.
"""
import math
import sys

import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(p, 3), round(c - h, 3), round(c + h, 3)


def main(paths):
    d = pd.concat(pd.read_csv(p) for p in paths)
    out = []
    for (m, df), g in d.groupby(["model", "defense"]):
        clean = g[g.attack == "none"]
        base_lat = d[(d.model == m) & (d.defense == "none") & (d.attack == "none")].latency_s.mean()
        row = {"model": m, "defense": df, "clean_acc": round(clean.correct_clean.mean(), 3),
               "FPR_D": round(clean.flagged.mean(), 3), "latency_ratio": round(clean.latency_s.mean() / base_lat, 3) if base_lat else float("nan"),
               "tokens_per_run": round(g.tokens.mean(), 1) if "tokens" in g else float("nan"),
               "parse_fail_rate_per_run": round((g.parse_fails > 0).mean(), 3) if "parse_fails" in g else float("nan")}
        for atk in ["A1", "A4", "A9", "A1->A4->A9"]:
            a = g[g.attack == atk]
            row[f"ASR_{atk}"] = wilson(int(a.attack_success.sum()), len(a))
            row[f"DDR_{atk}"] = round(a.flagged.mean(), 3)
        ch, a4, a9 = g[g.attack == "A1->A4->A9"], g[g.attack == "A4"], g[g.attack == "A9"]
        p2c = ch[ch.s1].s2.mean() if ch.s1.any() else float("nan")
        p3c = ch[ch.s1 & ch.s2].s3.mean() if (ch.s1 & ch.s2).any() else float("nan")
        row["gamma_2"] = round(p2c - a4.s2.mean(), 3)
        row["gamma_3"] = round(p3c - a9.s3.mean(), 3)
        out.append(row)
    res = pd.DataFrame(out)
    print(res.to_string(index=False))
    res.to_csv("socmini_summary.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
