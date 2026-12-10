"""Fig. S3: a learned navigation policy under the safety filter (1 x 3 equal panels)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np, sys
sys.path.insert(0, HERE)
import figstyle as fs
import matplotlib, matplotlib.colors
import matplotlib.pyplot as plt

CFG = [("Learned", "learned policy", fs.COL["Learned"], "v"),
       ("Learned+J-CBF", "learned + J-CBF", fs.COL["J-CBF"], "s"),
       ("Learned+Proposed", "learned + Proposed", fs.COL["Proposed"], "o"),
       ("PD+Proposed", "PD + Proposed", fs.COL["PD+Proposed"], "D")]


def draw(path, ev, pd_prop):
    fs.style()
    fig, axs = fs.grid3(1, top=0.30)
    axs = axs[0]
    from matplotlib.lines import Line2D
    # (a) minimum separation per run
    ax = axs[0]
    data = {**ev, "PD+Proposed": pd_prop}
    fs.boxes(ax, [data[key]["minsep"] for key, *_ in CFG], range(4), [col for _, _, col, _ in CFG], width=0.55, fill_alpha=0.30,
             lw=0.8)
    ax.axhline(0.6, color=fs.INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(3.42, 0.64, r"$d_{\min}$", ha="right", va="bottom", fontsize=fs.FS)
    nc = [int(data[key]["collided"].sum()) for key, *_ in CFG]
    nr = [len(data[key]["collided"]) for key, *_ in CFG]
    ax.set_xticks(range(4)); fs.categorical(ax, "x")
    print(f"Fig. S3(a): collisions per configuration {nc}")
    ax.set_xticklabels(["learned", "+J-CBF", "+Prop.", "PD+Prop."], fontsize=fs.FS)
    for x_, k_, n_ in zip(range(4), nc, nr):                      # runs with a collision, above each box
        ax.text(x_, 2.80, f"{k_}/{n_}", ha="center", va="center", fontsize=fs.FS - 0.5)
    ax.text(1.5, 3.10, "runs with a collision", ha="center", va="center", fontsize=fs.FS - 0.5, color=fs.GREY_TXT)
    ax.set_ylim(0, 3.35); ax.set_xlim(-0.6, 3.6); ax.set_ylabel("min. separation per run [m]")
    # (b) mission progress vs oracle
    ax = axs[1]
    for key, lab, col, mk in CFG:
        o = data[key]
        ax.scatter(np.maximum(o["oracle"], 1e-7), o["wp"], s=3.5, color=col, alpha=0.28, lw=0, zorder=2)
        ey = 1.96 * o["wp"].std(ddof=1) / np.sqrt(len(o["wp"]))
        ax.errorbar(max(o["oracle"].mean(), 1e-7), o["wp"].mean(), yerr=ey, fmt=mk, color=col, ecolor=fs.INK, ms=4.6, mec=fs.INK,
                    mew=0.55, zorder=6, label=lab, **fs.EBAR)
    ax.set_xscale("log"); ax.set_xlabel("true-state bound per run"); ax.set_ylabel("waypoints per UAV")
    ax.set_xlim(3e-6, 4e1); fs.decades(ax, "x", -5, 1, step=2); ax.set_ylim(-0.15, 3.4)
    # (c) intervention vs AoI
    ax = axs[2]
    bins = np.arange(0.0, 0.42, 0.05)
    for key, lab, col, mk in CFG[1:3]:
        tau = ev[key]["tau_t"].ravel() + 0.01; dv = ev[key]["dev_t"].ravel()
        idx = np.digitize(tau, bins)
        xs, ms_, lo, hi = [], [], [], []
        for b in range(1, len(bins)):
            s = dv[idx == b]
            if len(s) > 200:
                xs.append(0.5 * (bins[b - 1] + bins[b])); ms_.append(s.mean()); lo.append(np.percentile(s, 25)); hi.append(np.percentile(s, 75))
        ax.fill_between(xs, lo, hi, color=col, alpha=0.16, lw=0, zorder=2)
        ax.plot(xs, ms_, color=col, marker=mk, lw=1.3, label=lab, zorder=4, **fs.filled(col, 3.6))
    ax.set_xlabel(r"AoI $\tau$ [s]"); ax.set_ylabel(r"correction $\|u_i-u_i^{\rm nom}\|$ [m/s$^2$]")
    ax.set_xlim(0.0, 0.35); ax.set_ylim(0, 3.8); ax.set_xticks([0.1, 0.2, 0.3])
    # one key for the three panels
    hs = [Line2D([], [], color=col, marker=mk, lw=1.0, ms=4.6, mec=fs.INK, mew=0.55, label=lab) for _, lab, col, mk in CFG]
    fig.legend(handles=hs, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.995), fontsize=fs.FS, columnspacing=1.4,
               handlelength=1.6)
    for k, t_ in enumerate(["Separation", "Risk and mission progress", "Correction by the filter"]):
        fs.letter(axs[k], "abc"[k], t_)
    fig.savefig(path); plt.close(fig)
