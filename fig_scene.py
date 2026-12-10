"""Fig. 3: S2 flown by the nominal controller, J-CBF and Proposed (1 x 3 square scene panels across the text width)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
sys.path.insert(0, HERE)
import figstyle as fs, swarmsim as ss
import matplotlib, matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

PANELS = [("Nominal", "Nominal"), ("J-CBF", "J-CBF"), ("Proposed", "Proposed")]


def scene(ax, rec, title, dmin, fig):
    """Tracks of one stored S2 run, the UAVs at the instant of the smallest separation, and the closest pair."""
    t = rec["t"]; P = rec["p"][:, 0]                        # (steps, N, 2)
    N = P.shape[1]
    cols = fs.tracks(N)
    k = int(np.argmin(rec["minsep"][:, 0]))
    from matplotlib.patches import Circle
    fs.nogrid(ax)
    ax.add_patch(Circle((0, 0), 9.0, fill=False, ec="#b5b5b5", lw=0.5, ls=(0, (3, 2.5)), zorder=1))    # circle of the starts
    for i in range(N):
        pts = P[::5, i]; seg = np.stack([pts[:-1], pts[1:]], 1)
        ax.add_collection(LineCollection(seg, colors=[(*matplotlib.colors.to_rgb(cols[i]), 0.9)] * len(seg), lw=0.8,
                                         zorder=2, capstyle="round"))
        ax.plot(*P[0, i], "s", ms=3.0, mfc="white", mec=cols[i], mew=0.9, zorder=3)
    V = (P[k] - P[max(k - 5, 0)]) / max(t[k] - t[max(k - 5, 0)], 1e-9)
    D = np.linalg.norm(P[k][:, None] - P[k][None], axis=-1) + np.eye(N) * 1e9
    a, b = np.unravel_index(np.argmin(D), D.shape)
    dk = D[a, b]
    for i in range(N):
        fs.quad(ax, *P[k, i], size=0.82, color=cols[i], heading=np.arctan2(V[i, 1], V[i, 0]) + np.pi / 4,
                lw=0.8 if i in (a, b) else 0.6)
    hits = 0
    if dk < dmin:
        m = 0.5 * (P[k, a] + P[k, b])
        ax.add_patch(Circle(m, 1.05, fill=False, ec=fs.INK, lw=0.9, zorder=11))
        ax.plot(*m, marker="x", color=fs.INK, ms=5.5, mew=1.2, zorder=12)
        hits = 1
        note = f"collision at {t[k]:.1f} s"
    else:
        for q in (a, b):                                      # the closest pair: rings and the joining line
            ax.add_patch(Circle(P[k, q], 0.78, fill=False, ec=fs.INK, lw=0.8, zorder=11))
        u = (P[k, b] - P[k, a]) / dk
        ax.plot(*np.stack([P[k, a] + 0.78 * u, P[k, b] - 0.78 * u]).T, color=fs.INK, lw=0.9, ls=(0, (1.2, 1.0)), zorder=12)
        note = f"closest pair {dk:.2f} m at {t[k]:.1f} s"
    ax.text(0.5, 1.025, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=fs.FS_TICK, zorder=13)
    ax.set_xlim(-10.4, 10.4); ax.set_ylim(-10.4, 10.4); ax.set_aspect("equal")
    ax.set_xticks([-8, -4, 0, 4, 8]); ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_xlabel("$x$ [m]"); ax.set_ylabel("$y$ [m]")
    return t[k], dk, hits


def draw(path, s2):
    fs.style()
    pr = ss.P()
    fig, axs = fs.grid(1, 3, fs.PW3, fs.PW3, left=fs.LEFT, right=fs.RIGHT, wspace=fs.WSP, bottom=fs.BOTTOM, top=0.20)
    for c, (key, title) in enumerate(PANELS):
        tk, dk, hit = scene(axs[0, c], s2[key]["rec"], title, pr.dmin, fig)
        print(f"Fig. 3 {key}: smallest separation {dk:.3f} m at t = {tk:.2f} s, collision mark {hit}")
        fs.letter(axs[0, c], "abc"[c], ["Nominal controller", "J-CBF", "Proposed"][c])
    fig.savefig(path); plt.close(fig)
