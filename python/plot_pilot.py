"""Plot pilot false-positive rates. usage: python python/plot_pilot.py [csv] [png]"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"   # categorical slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def wilson(successes, n, z=1.96):
    """Wilson 95% confidence interval for a proportion."""
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results/pilot_results.csv"
    dst = sys.argv[2] if len(sys.argv) > 2 else "results/pilot_false_positives.png"
    df = pd.read_csv(src)

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    series = [("psr_false_positive_rate", "PSR (no correction)", BLUE, "o"),
              ("dsr_false_positive_rate", "DSR (corrects for K trials)", ORANGE, "s")]
    for col, label, colour, marker in series:
        rate = df[col].to_numpy()
        lo, hi = wilson(rate * df["replications"], df["replications"])
        ax.fill_between(df["k"], lo * 100, hi * 100, color=colour, alpha=0.15, linewidth=0)
        ax.plot(df["k"], rate * 100, color=colour, linewidth=2, marker=marker, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        ax.annotate(label, (df["k"].iloc[-1], rate[-1] * 100), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)

    ax.axhline(5, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("nominal 5% level", (100, 5), xytext=(0, 5), textcoords="offset points", fontsize=8, color=MUTED)

    ax.set_xscale("log")
    ax.set_xticks(df["k"])
    ax.set_xticklabels(df["k"])
    ax.set_ylim(-2, 102)
    ax.set_xlabel("Number of luck-only strategies tried (K)", color=TEXT)
    ax.set_ylabel("Best strategy declared significant (%)", color=TEXT)
    ax.set_title("Selecting the best of K strategies with no skill: false-positive rate at 95% confidence",
                 fontsize=10, color=TEXT, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.minorticks_off()
    fig.text(0.01, 0.01, f"{int(df['replications'].iloc[0]):,} replications per K; 252 daily returns; "
             "shaded bands are Wilson 95% intervals.", fontsize=7, color=MUTED)
    fig.subplots_adjust(right=0.78, bottom=0.17)
    fig.savefig(dst)
    print("saved", dst)


if __name__ == "__main__":
    main()
