"""Fig. 7: higher-order conflicts in S3 (1 x 3 equal panels).

(a) one recorded triadic conflict in the swarm, (b) shares of the conflict orders against the swarm size,
(c) shares of the conflict orders against the AoI, the simulation counterpart of Fig. 2(c).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
sys.path.insert(0, HERE)
import figstyle as fs
import swarmsim as ss
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Patch
from matplotlib.lines import Line2D

LAB = {1: "order 1", 2: "order 2", 3: "order 3 (triadic)"}
SNAP = (12, 6)                        # swarm size and index of the recorded triadic conflict shown in (a)
BIN = 0.05                            # AoI bins of one slot


def engaged(pr, mg, p, v):
    """Engaged pairs of Eq. (active) from the true positions and velocities (same rule as experiments.EncounterHook)."""
    N = len(p)
    r = p[:, None, :] - p[None, :, :]
    dist = np.linalg.norm(r, axis=-1) + np.eye(N) * 1e9
    n = r / dist[..., None]; w = v[:, None, :] - v[None, :, :]
    phi = dist - pr.d + pr.kap * np.sum(n * w, -1)
    alpha = pr.gam * (1 + 2 * pr.kap * np.linalg.norm(w, axis=-1) / dist)
    eb = mg.logPhi(alpha, np.full(dist.shape, pr.H + pr.TJ + pr.Delta)) / pr.gam
    E = pr.Lam() - pr.c / pr.gam * np.exp(np.minimum(pr.gam * (phi - eb + pr.m), 700)) > 0
    return E & ~np.eye(N, dtype=bool)


def stack(ax, x, shares, width, label_min=0.15):
    """Stacked shares of the three orders with the percentages written inside the segments that have room."""
    bottom = np.zeros(len(x))
    for o in (1, 2, 3):
        sh = shares[:, o - 1]
        ax.bar(x, sh, bottom=bottom, width=width, color=fs.ORDER[o], edgecolor="white", lw=0.5, zorder=3)
        for x_, b_, s_ in zip(x, bottom, sh):
            if s_ >= label_min:
                ax.text(x_, b_ + s_ / 2, f"{100 * s_:.0f}", ha="center", va="center", fontsize=fs.FS - 0.5,
                        color="white" if o > 1 else fs.INK, zorder=4)
        bottom += sh
    ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25", "50", "75", "100"])


def draw(path, ho):
    fs.style()
    pr = ss.P(TJ=0.3); mg = ss.Margins(pr)
    fig, axs = fs.grid3(1, top=0.30)
    axs = axs[0]
    Ns = sorted(ho)
    conf = np.concatenate([ho[N]["conf"] for N in Ns])
    # (a) a recorded triadic conflict: engaged pairs of the encounter complex and the triangle of the conflict
    ax = axs[0]; fs.nogrid(ax)
    ex = ho[SNAP[0]]["examples"][SNAP[1]]
    p, ph, v, i, S = ex["p"], ex["ph"], ex["v"], int(ex["i"]), [int(s) for s in ex["S"]]
    E = engaged(pr, mg, p, v)
    tri = [(a, b, c) for a in range(len(p)) for b in range(a + 1, len(p)) for c in range(b + 1, len(p))
           if E[a, b] and E[b, c] and E[a, c]]
    print(f"Fig. 7(a): N = {SNAP[0]}, AoI {ex['tau']:.2f} s, jammed {ex['jam']}, engaged pairs {int(E.sum() // 2)}, "
          f"2-simplices {len(tri)}, UAV i engaged with all three {bool(E[i, S].all())}, "
          f"neighbors mutually engaged {[bool(E[S[a], S[b]]) for a, b in ((0, 1), (1, 2), (0, 2))]}")
    for a, b, c in tri:
        ax.add_patch(Polygon(p[[a, b, c]], closed=True, fc=fs.ORDER[1], alpha=0.5, ec="none", zorder=1))
    ax.add_patch(Polygon(ph[S], closed=True, fc=fs.ORDER[3], alpha=0.16, ec="none", zorder=1))
    ax.add_patch(Polygon(ph[S], closed=True, fill=False, ec=fs.ORDER[3], lw=0.9, zorder=2))
    for a in range(len(p)):
        for b in range(a + 1, len(p)):
            if E[a, b]:
                ax.plot(*p[[a, b]].T, color=fs.ORDER_EDGE[2], lw=0.8, ls=(0, (2.5, 1.5)), zorder=3)
    for k in range(len(p)):
        col = fs.COL["Proposed"] if k == i else (fs.ORDER_EDGE[3] if k in S else "#8a8a8a")
        fs.quad(ax, *p[k], size=0.42, color=col, heading=np.pi / 4, z=8 if (k in S or k == i) else 6)
    ax.annotate("UAV $i$", xy=p[i] + np.array([0.18, 0.28]), xytext=(p[i, 0] + 0.75, p[i, 1] + 1.25), ha="left",
                va="bottom", fontsize=fs.FS, zorder=9,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=fs.INK, shrinkA=0.5, shrinkB=0))
    bb = ax.get_position(); W_, H_ = fig.get_size_inches()
    y0, y1 = -1.9, 5.6
    XH = 0.5 * (y1 - y0) * (bb.width * W_) / (bb.height * H_)
    x0 = -3.3
    ax.set_xlim(x0, x0 + 2 * XH); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]"); ax.set_ylabel("$y$ [m]")
    hs = [Line2D([], [], color=fs.ORDER_EDGE[2], lw=0.8, ls=(0, (2.5, 1.5))),
          Patch(fc=(*to_rgb(fs.ORDER[3]), 0.16), ec=fs.ORDER[3], lw=0.9)]
    ax.legend(hs, ["engaged pair", "triadic conflict"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              fontsize=fs.FS, handlelength=1.4, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.45)
    # (b) shares of the conflict orders against the swarm size
    ax = axs[1]
    sh = np.array([[np.mean(ho[N]["conf"][:, 1] == o) for o in (1, 2, 3)] for N in Ns])
    for N, s_ in zip(Ns, sh):
        print(f"Fig. 7(b) N = {N}: shares of orders 1, 2, 3 = {np.round(100 * s_, 1).tolist()} %")
    stack(ax, np.arange(len(Ns)), sh, 0.64)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([str(n) for n in Ns]); ax.set_xlim(-0.6, len(Ns) - 0.4)
    fs.categorical(ax, "x")
    ax.set_xlabel("swarm size $N$"); ax.set_ylabel("share of conflicts [%]")
    # (c) shares of the conflict orders against the AoI at the conflict, in bins of one slot
    ax = axs[2]
    tau = np.round(conf[:, 3], 3)
    kb = np.ceil(tau / BIN - 1e-6).astype(int)                 # bin k holds AoIs in ((k-1) BIN, k BIN]
    ks = [k for k in range(1, kb.max() + 1) if (kb == k).sum() >= 1000]
    sa = np.array([[np.mean(conf[kb == k, 1] == o) for o in (1, 2, 3)] for k in ks])
    for k, s_ in zip(ks, sa):
        print(f"Fig. 7(c) AoI in ({(k - 1) * BIN:.2f}, {k * BIN:.2f}] s: {(kb == k).sum()} conflicts, "
              f"shares of orders 1, 2, 3 = {np.round(100 * s_, 1).tolist()} %")
    stack(ax, (np.array(ks) - 0.5) * BIN, sa, 0.8 * BIN)
    xt = np.arange(0, max(ks) * BIN + 1e-9, 0.1)
    ax.set_xlim(0, max(ks) * BIN); ax.set_xticks(xt); ax.set_xticklabels(["0"] + [f"{x_:.1f}" for x_ in xt[1:]])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False); ax.xaxis.grid(False)
    ax.set_xlabel("AoI at the conflict [s]"); ax.set_ylabel("share of conflicts [%]")
    # one legend for the orders, centred over (b) and (c)
    hs = [Patch(fc=fs.ORDER[o], ec="white", lw=0.5) for o in (1, 2, 3)]
    pb, pc = axs[1].get_position(), axs[2].get_position()
    fig.legend(hs, [LAB[o] for o in (1, 2, 3)], loc="lower center", bbox_to_anchor=(0.5 * (pb.x0 + pc.x1), pb.y1),
               bbox_transform=fig.transFigure, ncol=3, fontsize=fs.FS, handlelength=1.0, handletextpad=0.4,
               columnspacing=1.2, borderaxespad=0.45)
    # numbers quoted in the text
    o3 = conf[:, 1] == 3
    e = np.array([ho[N]["edges"] for N in Ns]); t = np.array([ho[N]["tri"] for N in Ns])
    print(f"Fig. 7 text: triadic conflicts {int(o3.sum())}, UAV i inside the triangle (largest angular gap below 180 deg) "
          f"in {int(np.sum(conf[o3, 5] < 180.0))}; exponents of engaged pairs and 2-simplices "
          f"{np.polyfit(np.log(Ns), np.log(e), 1)[0]:.2f}, {np.polyfit(np.log(Ns), np.log(t), 1)[0]:.2f}")
    for k_, t_ in enumerate(["Triadic conflict in S3", "Orders against $N$", "Orders against the AoI"]):
        fs.letter(axs[k_], "abc"[k_], t_)
    fig.savefig(path); plt.close(fig)
