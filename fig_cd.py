"""Critical-difference diagrams of the rank tests of experiments_e.py (extra diagnostic, not a figure of the manuscript).

Critical difference diagrams (Friedman test, Nemenyi post-hoc test at the 5% level) of eight controllers over the
100 independent runs of S3 with N = 8 (blocks), for the true-state bound (lower is better) and the mission progress (higher is
better). Reads simdata/stats_e.pkl written by experiments_e.py stats. Full-width figure with the two diagrams side by side.
"""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs
import matplotlib.pyplot as plt

LBL = {"ORCA-2.5+Proposed": "ORCA+Proposed"}


def cd_diagram(ax, ranks, cd, k, fsz=7.0):
    """Critical difference diagram in the style of Demsar (2006): average ranks on an axis from 1 (best) to k,
    the critical difference above it, and thick bars joining methods whose average ranks differ by less than CD."""
    names = sorted(ranks, key=ranks.get)            # best (lowest average rank) first
    r = np.array([ranks[n] for n in names])
    groups = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if r[jj] - r[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    half = (k + 1) // 2
    ybase = -0.10 - 0.07 * len(groups) - 0.06
    dy = 0.17
    ax.set_xlim(1 - 1.05 * (k - 1), k + 1.05 * (k - 1)); ax.set_ylim(ybase - dy * (half - 1) - 0.10, 0.66); ax.axis("off")
    ax.plot([1, k], [0, 0], color=fs.INK, lw=0.8, solid_capstyle="butt")
    for t in range(1, k + 1):
        ax.plot([t, t], [0, 0.07], color=fs.INK, lw=0.8)
        ax.text(t, 0.10, f"{t}", ha="center", va="bottom", fontsize=fsz)
    ax.plot([1, 1 + cd], [0.46, 0.46], color=fs.INK, lw=0.8)
    for x in (1, 1 + cd):
        ax.plot([x, x], [0.42, 0.50], color=fs.INK, lw=0.8)
    ax.text(1 + cd / 2, 0.52, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=fsz)
    for g, (a, b) in enumerate(groups):
        y = -0.10 - 0.07 * g
        ax.plot([r[a] - 0.05, r[b] + 0.05], [y, y], color=fs.INK, lw=2.0, solid_capstyle="butt", zorder=3)
    for i, (n, rr) in enumerate(zip(names, r)):
        col = fs.INK                                  # black lines and labels, as in the diagrams of Demsar (2006)
        if i < half:                                 # better methods to the left
            y = ybase - dy * i; xe = 1 - 0.30
            ax.plot([rr, rr, xe], [0, y, y], color=col, lw=0.8, zorder=2)
            ax.text(xe - 0.06, y, f"{LBL.get(n, n)} ({rr:.2f})", ha="right", va="center", fontsize=fsz, color=col)
        else:                                        # worse methods to the right
            j = k - 1 - i
            y = ybase - dy * j; xe = k + 0.30
            ax.plot([rr, rr, xe], [0, y, y], color=col, lw=0.8, zorder=2)
            ax.text(xe + 0.06, y, f"{LBL.get(n, n)} ({rr:.2f})", ha="left", va="center", fontsize=fsz, color=col)


def draw(path, stats):
    fs.style()
    k = len(stats["friedman"]["ctrls"]); cd = stats["friedman"]["cd"]
    h1 = 1.30; top = 0.02; bottom = 0.26
    H = top + h1 + bottom
    fig = plt.figure(figsize=(fs.TW_IN, H))
    for col, metric in enumerate(["oracle", "wp"]):
        ax = fig.add_axes([0.5 * col, bottom / H, 0.5, h1 / H])
        cd_diagram(ax, stats["friedman"][metric]["avg_rank"], cd, k, fsz=fs.FS)
        fig.text(0.25 + 0.5 * col, (bottom - 0.04) / H, f"({'ab'[col]})", ha="center", va="top", fontsize=fs.FS_LETTER)
    fig.savefig(path, bbox_inches=None); plt.close(fig)


if __name__ == "__main__":
    draw(os.path.join(HERE, "figs", "fig_cd.pdf"), pickle.load(open(os.path.join(HERE, "simdata", "stats_e.pkl"), "rb")))
