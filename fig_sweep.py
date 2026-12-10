"""Fig. 6: bounds over jamming length and jump intensity (1 x 3 equal panels, one legend above them).

(a), (b): true-state bounds of the five controllers (solid) and the online bound of Proposed (dashed) with its a
priori part, against the jamming length and the jump intensity; (c): mission progress against the jamming length.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
sys.path.insert(0, HERE)
import figstyle as fs
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROWS = [("TJ", [0.0, 0.1, 0.2, 0.3, 0.45, 0.6], r"jamming length $T_{\rm J}$ [s]"),
        ("lam", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0], r"jump intensity $\lambda$ [s$^{-1}$]")]
CERT = dict(color=fs.COL["Proposed"], lw=1.0, ls=(0, (4, 1.5)), marker="o", **fs.hollow(fs.COL["Proposed"], 3.4))
CERTJ = dict(color=fs.COL["Proposed"], lw=0.9, ls=(0, (1, 1.2)), marker="D", **fs.hollow(fs.COL["Proposed"], 2.8))
APRI = dict(color=fs.INK, lw=0.8, ls=(0, (1, 1.5)))


def _kw(c):
    mk = fs.filled(fs.COL[c], 3.6) if c == "Proposed" else fs.hollow(fs.COL[c], 3.3)
    return dict(color=fs.COL[c], marker=fs.MARK[c], lw=1.4 if c == "Proposed" else 0.9, zorder=5 if c == "Proposed" else 3, **mk)


def draw(path, res):
    fs.style()
    fig, axs = fs.grid3(1, top=0.42)
    axs = axs[0]
    for k, (kind, xs, xl) in enumerate(ROWS):
        ax = axs[k]; xs = np.array(xs)
        for c in fs.CTRLS:
            ax.plot(xs, [res[(kind, x, c)]["oracle"].mean() for x in xs], **_kw(c))
        cert = [res[(kind, x, "Proposed")]["cert"].mean() for x in xs]
        apri = [res[(kind, x, "Proposed")]["cert_init"].mean() + res[(kind, x, "Proposed")]["cert_cd"].mean() for x in xs]
        ax.plot(xs, cert, zorder=6, **CERT)
        ax.plot(xs, apri, zorder=2, **APRI)
        if kind == "TJ":
            xj = [x for x in xs if (kind, x, "Proposed/J") in res]
            ax.plot(xj, [res[(kind, x, "Proposed/J")]["cert"].mean() for x in xj], zorder=6, **CERTJ)
        fs.void(ax)
        ax.set_yscale("log"); ax.set_ylim(1e-8, 1e2); fs.decades(ax, "y", -8, 2, step=2)
        ax.set_xlabel(xl); ax.set_ylabel("true-state or online bound")
        print(f"Fig. 6 {kind}: online bound of Proposed {np.round(cert, 4)}, a priori part {np.round(apri, 4)}")
    ax = axs[2]
    kind, xs, xl = ROWS[0]; xs = np.array(xs)
    for c in fs.CTRLS:
        wp = np.array([res[(kind, x, c)]["wp"] for x in xs])
        m = wp.mean(1); ci = 1.96 * wp.std(1, ddof=1) / np.sqrt(wp.shape[1])
        ax.errorbar(xs, m, yerr=ci, ecolor=fs.COL[c], **fs.EBAR, **_kw(c))
    ax.set_xlabel(xl); ax.set_ylabel("waypoints per UAV"); ax.set_ylim(1.2, 3.6)
    handles = [Line2D([], [], label=c, **{k: v for k, v in _kw(c).items() if k != "zorder"}) for c in fs.CTRLS]
    handles += [Line2D([], [], label="online bound of Proposed", **CERT),
                Line2D([], [], label=r"online bound with min$\{\Phi,\Phi_{\rm J}\}$", **CERTJ),
                Line2D([], [], label="a priori part", **APRI),
                Patch(fc=fs.VOID, ec="#9a9a9a", lw=0.5, label="bound above one")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.995), fontsize=fs.FS,
               columnspacing=1.0, handlelength=2.0)
    for k, t_ in enumerate(["Jamming length", "Jump intensity", "Mission progress"]):
        fs.letter(axs[k], "abc"[k], t_)
    fig.savefig(path)
    return fig
