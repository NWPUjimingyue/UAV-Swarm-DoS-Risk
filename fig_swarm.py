"""Fig. 5: jammed encounters S1 and S2 and swarm S3 (1 x 3 equal panels)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import pickle, numpy as np, sys
sys.path.insert(0, HERE)
import figstyle as fs, swarmsim as ss
import matplotlib, matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


def jam_spans(ax, t, jam, color=fs.JAM):
    jam = np.asarray(jam, bool); t = np.asarray(t)
    on = False
    for k in range(len(t)):
        if jam[k] and not on:
            t0 = t[k]; on = True
        if on and (not jam[k] or k == len(t) - 1):
            ax.axvspan(t0, t[k], color=color, lw=0, zorder=0); on = False


def draw(path, s1, s2, s3):
    fs.style()
    fig, axs = fs.grid3(1, top=0.16)
    axs = axs[0]
    # (a) S1: look-ahead margin of link (1,2)
    ax = axs[0]
    r1 = s1["Proposed"]["rec"]; t1 = r1["t"]
    jam_spans(ax, t1, r1["jam"][:, 0])
    ep = r1["ephi12"][:, 0]; tau = r1["tau"][:, 0, 0, 1] + 0.01
    pr = ss.P()
    slope = pr.kap * pr.um + 0.5 / pr.gam * ss.psi(2 * pr.gam * pr.kap / pr.cL, pr)
    ax.plot(t1, ep, color=fs.COL["Proposed"], lw=1.3, label=r"margin $\varepsilon_\phi$", zorder=4)
    ax.plot(t1, np.log(pr.L) / pr.gam + slope * tau, color=fs.INK, lw=0.8, ls=(0, (3, 2)), label="first-order law", zorder=5)
    ax.set_xlim(2.5, 7.5); ax.set_ylim(0, 1.6)
    ax.axvline(4.1, color=fs.INK, lw=0.6, ls=(0, (1, 1.5)), zorder=3)
    ax.annotate("turn", xy=(4.1, 1.30), xytext=(3.80, 1.30), fontsize=fs.FS, va="center", ha="right",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color=fs.INK, mutation_scale=5, shrinkA=1, shrinkB=1))
    ax.set_xlabel("time [s]"); ax.set_ylabel(r"look-ahead margin [m]")
    from matplotlib.patches import Patch
    h_, l_ = ax.get_legend_handles_labels()
    ax.legend(h_ + [Patch(fc=fs.JAM, ec="none")], l_ + ["jamming"], loc="upper right", fontsize=fs.FS, handlelength=1.3,
              labelspacing=0.2, ncol=1)
    # (b) S2: minimum separation over time
    rec = s2["Proposed"]["rec"]; ax = axs[1]
    for c in ["Nominal", "D-CBF", "J-CBF", "Proposed"]:
        r_ = s2[c]["rec"]
        ax.plot(r_["t"], r_["minsep"][:, 0], color=fs.COL[c], lw=1.4 if c == "Proposed" else 1.0,
                ls=(0, (4, 2)) if c == "Nominal" else "-", label=c, zorder=4 if c == "Proposed" else 3)
    ax.axhline(0.6, color=fs.INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(29.2, 0.72, r"$d_{\min}$", ha="right", va="bottom", fontsize=fs.FS)
    ax.set_xlim(0, 30); ax.set_ylim(0, 10.5)
    ax.set_xlabel("time [s]"); ax.set_ylabel("min. separation [m]")
    ax.legend(loc="upper center", fontsize=fs.FS, handlelength=1.2, labelspacing=0.2, ncol=2, columnspacing=0.8)
    # (c) S3: waypoints against true-state bound
    ax = axs[2]
    for c in fs.CTRLS:
        o = s3[c]
        ax.scatter(o["oracle"], o["wp"], s=3.5, color=fs.COL[c], alpha=0.32, lw=0, zorder=2)
        mx, my = o["oracle"].mean(), o["wp"].mean(); ey = 1.96 * o["wp"].std(ddof=1) / np.sqrt(len(o["wp"]))
        ax.errorbar(mx, my, yerr=ey, fmt=fs.MARK[c], color=fs.COL[c], ecolor=fs.INK, ms=4.6, mec=fs.INK, mew=0.55,
                    zorder=6, label=c, **fs.EBAR)
    ax.set_xscale("log"); ax.set_xlabel("true-state bound per run"); ax.set_ylabel("waypoints per UAV")
    ax.set_xlim(2e-8, 5e-1); fs.decades(ax, "x", -7, -1, step=2); ax.set_ylim(-0.15, 3.9)
    ax.legend(loc="upper left", fontsize=fs.FS, handlelength=1.0, labelspacing=0.2, ncol=1)
    for k, t_ in enumerate(["Margin of a link in S1", "Separation in S2", "Risk and mission progress in S3"]):
        fs.letter(axs[k], "abc"[k], t_)
    fig.savefig(path); plt.close(fig)
