"""Fig. S1: scalability and model mismatch (1 x 3 panels of the three-column grid)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np, sys
sys.path.insert(0, HERE)
import figstyle as fs
import matplotlib.pyplot as plt
from scipy.stats import beta
import swarmsim as _ss
ss_dmin = _ss.P().dmin


def cp_hi(k, n, a=0.05):
    return beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0


def draw(path, mis, scal):
    fs.style()
    fig, axs = fs.grid3(1, top=0.30)
    # (a) scalability: mean minimum separation per run over the swarm size (arena growing with sqrt(N), K = 6)
    ax = axs[0, 0]
    Ns = [4, 8, 16, 32]
    for c, mk in [("D-CBF", "v"), ("Proposed", "o")]:
        ms_ = np.array([scal[(N, c)]["minsep"] for N in Ns])
        m = ms_.mean(1); ci = 1.96 * ms_.std(1, ddof=1) / np.sqrt(ms_.shape[1])
        nf = sum(int(scal[(N, c)]["failed"].sum()) for N in Ns)
        print(f"Fig. S1(a) {c}: min separation {np.round(m, 2)} m, failures {nf}")
        rng = np.random.default_rng(0)                      # horizontal jitter of the runs (drawing only)
        off = -0.07 if c == "D-CBF" else 0.07
        for N, row in zip(Ns, ms_):
            xj = N * 2.0 ** (off + rng.uniform(-0.045, 0.045, len(row)))
            ax.scatter(xj, row, s=3.0, color=fs.COL[c], alpha=0.30, lw=0, zorder=2)
        face = fs.filled(fs.COL[c], 3.6) if c == "Proposed" else fs.hollow(fs.COL[c], 3.4)
        ax.errorbar(Ns, m, yerr=ci, color=fs.COL[c], ecolor=fs.INK, marker=mk, lw=1.4 if c == "Proposed" else 0.9,
                    label=c, zorder=5, **face, **fs.EBAR)
    ax.axhline(ss_dmin, color=fs.INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(36.5, ss_dmin + 0.05, r"$d_{\min}$", ha="right", va="bottom", fontsize=fs.FS)
    ax.set_xscale("log", base=2); ax.set_xticks(Ns); ax.set_xticklabels([str(N) for N in Ns]); fs.categorical(ax, "x")
    ax.set_xlim(3.3, 39); ax.set_ylim(0, 3.4)
    ax.set_xlabel(r"swarm size $N$"); ax.set_ylabel("min. separation per run [m]")
    ax.legend(loc="upper center", ncol=2, fontsize=fs.FS, handlelength=1.5, columnspacing=1.0, borderaxespad=0.3)
    # (b), (c) model mismatch of the jump intensity and of the mark spread
    for k, (kind, xs, xl, true) in enumerate([("lam_hat", [0.0, 0.25, 0.5, 1.0, 1.5], r"design $\hat\lambda$ [s$^{-1}$]", 0.5),
                                              ("sJ_hat", [0.15, 0.225, 0.3, 0.375, 0.45], r"design $\hat\sigma_{\rm J}$ [m/s]", 0.3)]):
        ax = axs[0, k + 1]
        cert = [mis[(kind, x)]["cert"].mean() for x in xs]
        orc = [mis[(kind, x)]["oracle"].mean() for x in xs]
        fails = [int(mis[(kind, x)]["failed"].sum()) for x in xs]; n = len(mis[(kind, xs[0])]["failed"])
        ax.axvline(true, color="#c9c9c9", lw=4.5, zorder=1, solid_capstyle="butt")
        ax.plot(xs, cert, color=fs.COL["Proposed"], marker="o", lw=1.4, label="claimed online bound", zorder=4,
                **fs.filled(fs.COL["Proposed"], 3.6))
        ax.plot(xs, orc, color=fs.COL["J-CBF"], marker="s", lw=1.0, label="true-state bound, true law", zorder=4,
                **fs.hollow(fs.COL["J-CBF"], 3.3))
        ax.plot(xs, [cp_hi(f, n) for f in fails], color="#6e6e6e", lw=0.9, ls=(0, (4, 2)), label="CP limit, no failure", zorder=3)
        ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("risk bound")
        ax.set_ylim(5e-6, 1.0); fs.decades(ax, "y", -5, 0)
        ax.text(true, 4.5e-4, "true value", rotation=90, ha="center", va="center", fontsize=fs.FS - 0.5,
                color=fs.GREY_TXT, zorder=2)
        hs_, ls_ = ax.get_legend_handles_labels()
    fig.legend(hs_, ls_, loc="upper center", bbox_to_anchor=((fs.LEFT + 2.0 * fs.PW3 + 1.5 * fs.WSP) / fig.get_size_inches()[0], 0.995),
               ncol=3, fontsize=fs.FS, handlelength=1.6, columnspacing=1.2)
    for k, t_ in enumerate(["Scalability", r"Mismatch of $\lambda$", r"Mismatch of $\sigma_{\rm J}$"]):
        fs.letter(axs[0, k], "abc"[k], t_)
    fig.savefig(path); plt.close(fig)
