"""Fig. 2: a triadic conflict (three panels).

(a) the configuration in the position plane; (b) the three rows of UAV i in its input plane at the same age, every pair of
which holds somewhere in the input box U while no input satisfies all three; (c) the conflict orders over distance and
common age, with the onset age of the triadic conflict. The onset age of the configuration of (a) and the age at which its first
pair loses a common input are printed for the text."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np, sys
sys.path.insert(0, HERE)
import figstyle as fs, swarmsim as ss
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.optimize import linprog


def pair_max(nj, nk, ub):
    res = linprog([0, 0, -1], A_ub=[[-nj[0], -nj[1], 1], [-nk[0], -nk[1], 1]], b_ub=[0, 0],
                  bounds=[(-ub, ub), (-ub, ub), (None, None)])
    return -res.fun


def phase(pr):
    mg = ss.Margins(pr, use_phiJ=True)
    bear = np.deg2rad([90, 210, 330]); N = np.array([-np.cos(bear), -np.sin(bear)]).T
    Mpair = min(pair_max(N[a], N[b], pr.ub) for a, b in [(0, 1), (1, 2), (0, 2)])
    Msing = min(pr.ub * np.abs(n).sum() for n in N)
    rs = np.linspace(1.2, 6.0, 385); ts = np.round(np.arange(0, 0.8001, 0.0025), 5)
    R, T = np.meshgrid(rs, ts)
    alpha = np.full(R.shape, pr.gam)
    # margins of Theorem 5 evaluated at each AoI value (the controller reads them from a table on the 0.01 s grid)
    ephi = np.where(T > 0, mg.logPhi(alpha, T) / pr.gam, 0.0)
    eI = ss.epsI_table(pr, ts, np.array([0.0]))[:, 0][:, None]
    y = (0.5 * pr.um * T**2 + eI) / R
    en = np.where(T > 0, np.where(y <= 1, np.sqrt(2) * y, 2.0), 0.0)
    C = pr.kap * pr.um * en + pr.Lam() / 2 - pr.c / (2 * pr.gam) * np.exp(pr.gam * (R - pr.d - ephi + pr.m))
    reg = np.where(C <= 0, 0, np.where(C <= pr.kap * Mpair, 3, np.where(C <= pr.kap * Msing, 2, 1)))
    return rs, ts, C, reg, pr.kap * Mpair, pr.kap * Msing


def offsets(pr, mg, P, tau):
    """Offsets b_ij(tau) of a hovering UAV at the origin whose neighbors are predicted at rest at the points P."""
    R = np.linalg.norm(P, axis=1)
    n = -P / R[:, None]                                    # n_hat_ij = (p_i - p_hat_ij) / |r_hat_ij|
    if tau <= 0:
        return n, R, pr.Lam() / 2 - pr.c / (2 * pr.gam) * np.exp(pr.gam * (R - pr.d + pr.m))
    lp = mg.logPhi(np.full(3, pr.gam), np.full(3, tau)); ephi = lp / pr.gam
    eI = ss.epsI_table(pr, [tau], np.array([0.0]))[0, 0]
    y = (0.5 * pr.um * tau**2 + eI) / R
    en = np.where(y <= 1, np.sqrt(2) * y, 2.0)
    b = pr.kap * pr.um * en + pr.Lam() / 2 - pr.c / (2 * pr.gam) * np.exp(pr.gam * (R - pr.d - ephi + pr.m))
    return n, R, b


def feasible(n, b, pr, idx):
    """Is there u in the box with kap n_j^T u >= b_j for j in idx (linear program)."""
    A = -pr.kap * n[list(idx)]; bb = -b[list(idx)]
    res = linprog([0, 0], A_ub=A, b_ub=bb, bounds=[(-pr.ub, pr.ub)] * 2)
    return res.status == 0


def margin(n, b, pr, idx, box=True):
    """Largest t such that every row j in idx holds with t to spare, kap n_j^T u - b_j >= t (inside the box U if box)."""
    A = np.hstack([-pr.kap * n[list(idx)], np.ones((len(idx), 1))]); bb = -b[list(idx)]
    bnds = ([(-pr.ub, pr.ub)] * 2 if box else [(None, None)] * 2) + [(None, None)]
    res = linprog([0, 0, -1], A_ub=A, b_ub=bb, bounds=bnds)
    return -res.fun if res.status == 0 else np.nan


def draw(path):
    fs.style()
    pr = ss.P()
    mg = ss.Margins(pr, use_phiJ=True)
    rs, ts, C, reg, c2, c1 = phase(pr)
    fig, axs = fs.grid3(1, top=0.30)
    axU, axM, axB = axs[0]
    # configuration of panels (a) and (b): hovering UAV i, three neighbors predicted at rest (bearings 100, 215, 330 deg)
    P = np.array([dd * np.array([np.cos(b), np.sin(b)]) for b, dd in zip(np.deg2rad([100, 215, 330]), [2.2, 2.4, 2.0])])
    tau0 = 0.15
    n, R, b = offsets(pr, mg, P, tau0)
    pairs_ok = all(feasible(n, b, pr, ij) for ij in [(0, 1), (1, 2), (0, 2)])
    triple_ok = feasible(n, b, pr, (0, 1, 2))
    print(f"Fig. 2 configuration at tau = {tau0:.2f} s: offsets b = {np.round(b, 3)} m/s, pairs feasible {pairs_ok}, "
          f"triple feasible {triple_ok}")
    # (a) the configuration in the plane: UAV i inside the triangle of its predicted neighbors
    ax = axU
    xi = np.linalg.solve(np.vstack([P.T, np.ones(3)]), np.array([0.0, 0.0, 1.0]))    # barycentric coordinates of p_i
    ephi = float(mg.logPhi(np.array([pr.gam]), np.array([tau0]))[0] / pr.gam)          # look-ahead margin at tau0
    print(f"Fig. 2(a): barycentric coordinates {np.round(xi, 3)}, look-ahead margin {ephi:.3f} m at tau = {tau0} s")
    fs.nogrid(axU); fs.nogrid(axM); fs.nogrid(axB)
    ax.add_patch(Polygon(P, closed=True, fc=fs.ORDER[3], alpha=0.16, ec="none", zorder=1))
    ax.add_patch(Polygon(P, closed=True, fill=False, ec=fs.ORDER[3], lw=0.9, zorder=2))
    for k in range(3):
        ax.plot([0, P[k, 0]], [0, P[k, 1]], color=fs.ORDER_EDGE[2], lw=0.5, ls=(0, (1.5, 1.2)), zorder=2)
        ax.add_patch(Circle(P[k], ephi, fill=False, ec=fs.ORDER_EDGE[2], lw=0.6, ls=(0, (2.5, 1.5)), zorder=3))
        fs.quad(ax, *P[k], size=0.42, color=fs.ORDER_EDGE[3], heading=np.pi / 4, z=5)
        off = P[k] / np.linalg.norm(P[k]) * 0.86
        ax.text(*(P[k] + off), rf"$\hat p_{{ij_{k + 1}}}$", ha="center", va="center", fontsize=fs.FS, zorder=6)
        ax.annotate("", xy=n[k] * 0.78, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=fs.INK,
                    mutation_scale=6, shrinkA=0, shrinkB=0), zorder=7)
    fs.quad(ax, 0.0, 0.0, size=0.42, color=fs.COL["Proposed"], heading=np.pi / 4, z=8)
    gap = np.deg2rad(68.0)                                  # between an arrow and a dotted line
    ax.text(0.74 * np.cos(gap), 0.74 * np.sin(gap), "$p_i$", ha="center", va="center", fontsize=fs.FS, zorder=9)
    bb = ax.get_position(); W_, H_ = fig.get_size_inches()
    y0, y1 = -2.65, 3.40
    XH = 0.5 * (y1 - y0) * (bb.width * W_) / (bb.height * H_)
    ax.set_xlim(-XH, XH); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3]); ax.set_yticks([-2, -1, 0, 1, 2, 3])
    ax.set_xlabel(r"$x-p_{i,x}$ [m]"); ax.set_ylabel(r"$y-p_{i,y}$ [m]")
    # onset age of the triple of (a) and the age at which its first pair loses a common input (printed for the text)
    taus = np.round(np.arange(0.005, 0.4001, 0.0025), 5)
    sets = {"pair": [(0, 1), (1, 2), (0, 2)]}
    from scipy.optimize import brentq
    A3 = np.vstack([P.T, np.ones(3)]); xi = np.linalg.solve(A3, np.array([0.0, 0.0, 1.0]))   # barycentric coordinates
    bary = lambda t: float(np.sum(xi * R * offsets(pr, mg, P, t)[2]))                         # sum in eq. (bary)
    tb = brentq(bary, 0.005, 0.4, xtol=1e-6)                                                  # onset age, Eq. (43)
    pmin = lambda t: min(margin(*offsets(pr, mg, P, t)[::2], pr, s_) for s_ in sets["pair"])
    td = brentq(pmin, 0.1, 0.4, xtol=1e-6)
    print(f"Fig. 2 text: onset age {tb:.4f} s (triple margin {margin(*offsets(pr, mg, P, tb + 1e-4)[::2], pr, (0, 1, 2)):.4f} "
          f"just after it), first pair infeasible at {td:.4f} s")
    # (b) the rows kap n_j^T u >= b_j of (a) at tau0 in the input plane of UAV i
    ax = axM
    beta = b / pr.kap                                                    # n_j^T u >= beta_j  [m/s^2]
    ub = pr.ub
    bbm = ax.get_position(); Wm, Hm = fig.get_size_inches()
    YH = 1.30 * ub; XHm = YH * (bbm.width * Wm) / (bbm.height * Hm)
    big = np.array([[-XHm, -YH], [XHm, -YH], [XHm, YH], [-XHm, YH]]) * 1.05

    def clip(poly, nn, bt):                                              # Sutherland-Hodgman, keep n^T u >= bt
        out = []
        for k in range(len(poly)):
            a, c = poly[k], poly[(k + 1) % len(poly)]
            fa, fc = nn @ a - bt, nn @ c - bt
            if fa >= 0:
                out.append(a)
            if fa * fc < 0:
                out.append(a + (c - a) * fa / (fa - fc))
        return np.array(out)

    box = np.array([[-ub, -ub], [ub, -ub], [ub, ub], [-ub, ub]])
    for a_, c_ in [(0, 1), (1, 2), (0, 2)]:                              # inputs in U that satisfy a pair of rows
        poly = clip(clip(box, n[a_], beta[a_]), n[c_], beta[c_])
        if len(poly) >= 3:
            ax.add_patch(Polygon(poly, closed=True, fc=fs.ORDER[1], ec="none", alpha=0.9, zorder=1))
    tri = big
    for k in range(3):                                                   # inputs that violate every row
        tri = clip(tri, -n[k], -beta[k])
    ax.add_patch(Polygon(tri, closed=True, fc=fs.ORDER[3], ec="none", alpha=0.85, zorder=2))
    for k in range(3):
        t_ = np.array([-n[k, 1], n[k, 0]])
        p0 = n[k] * beta[k]
        seg = np.array([p0 - 6 * t_, p0 + 6 * t_])
        ax.plot(seg[:, 0], seg[:, 1], color=fs.INK, lw=0.8, zorder=3)
        tip = p0 + n[k] * 0.45
        ax.annotate("", xy=tip, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=0.6, color=fs.INK,
                    mutation_scale=5, shrinkA=0, shrinkB=0), zorder=4)
        ha = "right" if n[k, 0] < -0.3 else ("left" if n[k, 0] > 0.3 else "center")
        va = "bottom" if n[k, 1] > 0.3 else ("top" if n[k, 1] < -0.3 else "center")
        ax.text(*(tip + n[k] * 0.06), rf"row $j_{k + 1}$", fontsize=fs.FS, ha=ha, va=va, zorder=5)
    ax.add_patch(plt.Rectangle((-ub, -ub), 2 * ub, 2 * ub, fill=False, ec=fs.INK, lw=0.7, ls=(0, (3, 1.5)), zorder=4))
    ax.text(ub - 0.08, ub - 0.1, r"$\mathcal{U}$", ha="right", va="top", fontsize=fs.FS + 1, zorder=5)
    ax.plot(0, 0, marker="+", color=fs.INK, ms=5, mew=0.8, zorder=5)
    from matplotlib.patches import Patch
    ax.legend([Patch(fc=fs.ORDER[1], ec="none"), Patch(fc=fs.ORDER[3], ec="none")],
              ["two rows hold", "no row holds"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.45)
    ax.set_xlim(-XHm, XHm); ax.set_ylim(-YH, YH); ax.set_aspect("equal")
    ax.set_xlabel(r"$u_{i,x}$ [m/s$^2$]"); ax.set_ylabel(r"$u_{i,y}$ [m/s$^2$]")
    print(f"Fig. 2(b): beta = {np.round(beta, 3)} m/s^2, box half-width {ub} m/s^2")
    # (c) conflict orders over distance and common age
    ax = axB
    Rm, Tm = np.meshgrid(rs, ts)
    ax.contourf(Rm, Tm, C, levels=[C.min() - 1, 0.0, c2, c1, C.max() + 1], colors=["white", fs.ORDER[3], fs.ORDER[2], fs.ORDER[1]],
                antialiased=True, zorder=1)
    ax.contour(Rm, Tm, C, levels=[0.0], colors=fs.INK, linewidths=1.0, zorder=2)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=fs.INK, lw=1.0)], [r"onset age $\tau_{\mathrm{b}}$"], loc="lower right",
              bbox_to_anchor=(1.0, 0.17), handlelength=1.6, borderaxespad=0.3)
    for ty, lab in [(0.05, r"one slot $\Delta$"), (0.4, r"$\bar\tau$, $T_{\mathrm{J}}=0.3$ s")]:
        ax.axhline(ty, color=fs.INK, lw=0.5, ls=(0, (3, 2)), zorder=3)
        ax.text(5.82, ty + 0.012, lab, ha="right", va="bottom",
                fontsize=fs.FS, zorder=3)
    for x, y, s_, col in [(4.75, 0.33, "no conflict", fs.INK), (1.92, 0.085, "order 3", "white"),
                          (1.95, 0.31, "order 2", fs.INK), (1.95, 0.64, "order 1", fs.INK)]:
        ax.text(x, y, s_, fontsize=fs.FS, ha="center", color=col, zorder=3)
    ax.set_xlim(rs[0], rs[-1]); ax.set_ylim(0, 0.8)
    ax.set_xlabel(r"predicted distance $\|\hat r_{ij}\|$ [m]"); ax.set_ylabel(r"AoI $\tau$ [s]")
    for k, (ax_, t_) in enumerate(zip(axs[0], ["Configuration", "Rows in the input plane", "Conflict order"])):
        fs.letter(ax_, "abc"[k], t_)
    fig.savefig(path); plt.close(fig)
