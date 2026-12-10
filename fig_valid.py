"""Fig. 4: validation of the theory (1 x 3 equal panels): (a) barrier bound, (b) exponential moments of the prediction
error, (c) stress test of the complete controller with the parts of its online bound. The tail bounds of Theorem 1(ii)
(tails_check) and the control-step check (steps_check) are printed for the text."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import pickle, numpy as np, sys
sys.path.insert(0, HERE)
import figstyle as fs, swarmsim as ss
from scipy.stats import beta
import matplotlib, matplotlib.ticker
import matplotlib.pyplot as plt

def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi

def moments_mc(rng, taus, n=200000, gam=8.0, kap=0.3, sig=0.15, lam=0.5, sJ=0.3):
    a, b = gam, gam * kap
    out = []; tails = {}
    for t in taus:
        z1 = rng.standard_normal((n, 2)); z2 = rng.standard_normal((n, 2))
        W = np.sqrt(t) * z1                      # W(t)
        IW = t * np.sqrt(t) / 2 * z1 + np.sqrt(t**3 / 12) * z2   # int_0^t W, cov t^2/2, var t^3/3
        M = sig * W; I = sig * IW
        k = rng.poisson(lam * t, n)
        for c_ in range(1, k.max() + 1 if k.size else 1):
            sel = k >= c_
            s = rng.uniform(0, t, sel.sum()); Z = rng.standard_normal((sel.sum(), 2)) * sJ
            M[sel] += Z; I[sel] += Z * (t - s)[:, None]
        val = np.exp(a * np.linalg.norm(I, axis=1) + b * np.linalg.norm(M, axis=1))
        m_ = val.mean(); se = val.std() / np.sqrt(n)
        out.append((t, m_, se))
        tails[t] = np.linalg.norm(I, axis=1)
    return np.array(out), tails

TOP = 0.53          # room above the panels for the three-row legends [in]
LEG = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=0.45, fontsize=fs.FS, handlelength=1.5,
           labelspacing=0.2, columnspacing=0.9, handletextpad=0.4)


def draw(path, data_a, calib, dtres=None):
    fs.style()
    pr = ss.P(ub=0.0)            # u_max = 0 in the moment bounds of panel (b)
    pr.um = 0.0
    fig, axs = fs.grid3(1, top=TOP)
    axs = axs[0]
    cB, cR = fs.COL["J-CBF"], fs.COL["Proposed"]
    # (a) barrier bound against first-passage frequencies
    ax = axs[0]
    ms = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75]); gam = 8.0
    mm = np.linspace(0.18, 0.82, 100)
    ax.plot(mm, np.exp(-gam * mm), color=fs.INK, lw=1.1, label=r"bound $e^{-\gamma m}$", zorder=3)
    ax.plot(ms, data_a["a_exact"], color="#6e6e6e", lw=0.9, ls=(0, (4, 2)), label="1-D exact, $\\lambda=0$", zorder=3)
    for lam, mk in [(0.0, "o"), (1.0, "s")]:
        hits, n = data_a["a_1d"][lam]
        ax.plot(ms, hits / n, mk, **fs.hollow(cB, 3.4), label=f"1-D, $\\lambda={lam:g}$", zorder=4)
        ph = np.array([data_a["a_planar_free"][(lam, m)][0] for m in ms]) / 4000
        lo_hi = np.array([cp(int(k * 4000), 4000) for k in ph])
        pos = ph > 0
        ax.errorbar(ms[pos], ph[pos], yerr=[ph[pos] - lo_hi[pos, 0], lo_hi[pos, 1] - ph[pos]], fmt=mk, color=cR, ecolor=cR,
                    **fs.filled(cR, 3.4), **fs.EBAR, label=f"planar, $\\lambda={lam:g}$", zorder=5)
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.0); ax.set_xlim(0.18, 0.82)
    fs.decades(ax, "y", -4, 0)
    ax.set_xlabel("buffer $m$ [m]"); ax.set_ylabel(r"$\mathbb{P}(\phi\leq -m$ within 10 s$)$")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, ncol=2, **LEG)      # columns: bound, exact, 1-D (0) | 1-D (1), planar (0), planar (1)
    # (b) exponential moments
    ax = axs[1]
    mc = data_a["c"]
    taus = mc[:, 0]
    tt = np.linspace(0.02, 0.8, 200)
    lP = ss.logPhi(8.0, 2.4, tt, pr); lJ = ss.logPhiJ(8.0, 2.4, tt, pr)
    ax.plot(tt, np.exp(lP), color=cB, lw=1.2, label=r"bound $\Phi$")
    ax.plot(tt, np.exp(lJ), color=fs.COL["WC-RCBF"], lw=1.2, ls=(0, (4, 2)), label=r"bound $\Phi_{\rm J}$")
    ax.errorbar(taus, mc[:, 1], yerr=1.96 * mc[:, 2], fmt="o", color=fs.INK, ecolor=fs.INK, **fs.hollow(fs.INK, 3.2), **fs.EBAR,
                label="Monte Carlo moment", zorder=4)
    ax.set_yscale("log"); ax.set_ylim(0.6, 1e6); ax.set_xlim(-0.02, 0.82)
    fs.decades(ax, "y", 0, 6, step=2)
    ax.set_xlabel(r"AoI $\tau$ [s]"); ax.set_ylabel("exponential moment")
    ax.legend(ncol=1, **LEG)
    # (c) stress test of the complete controller
    stress(axs[2], calib)
    for k, (a_, t_) in enumerate(zip(axs, ["Barrier bound", "Moment bounds", "Stress test"])):
        fs.letter(a_, "abc"[k], t_)
    tails_check(data_a)
    if dtres is not None:
        steps_check(dtres)
    fig.savefig(path)
    return fig


def tails_check(data_a):
    """Tail bound of Theorem 1(ii) against the Monte Carlo tails (printed for the text)."""
    pr2 = ss.P()
    for t in (0.2, 0.4, 0.8):
        x = np.sort(data_a["tails"][t]); n = len(x)
        eps = np.linspace(0.01, 1.2, 120)
        emp = 1 - np.searchsorted(x, eps) / n
        bnd = np.array([min(1.0, ss.Pbar(e_, t, pr2)) for e_ in eps])
        ok = emp > 0
        print(f"Fig. 4 text: tau = {t} s, tail bound >= empirical tail at every level: {bool(np.all(bnd[ok] >= emp[ok]))}, "
              f"smallest ratio {np.min(bnd[ok] / emp[ok]):.2f}")


CAL = [("D-CBF", "v"), ("J-CBF", "s"), ("Proposed", "o")]


def stress(ax, calib):
    """(c) failure frequency in jammed head-on encounters against the buffer, with the online bound of Proposed and its
    a priori part (the slack part is the difference)."""
    ms = sorted({k[0] for k in calib})
    x = np.arange(len(ms))
    cR = fs.COL["Proposed"]
    cert = np.array([calib[(m, "Proposed")]["cert"].mean() for m in ms])
    init = np.array([calib[(m, "Proposed")]["cert_init"].mean() + calib[(m, "Proposed")]["cert_cd"].mean() for m in ms])
    fs.void(ax)
    ax.plot(x, cert, color=cR, lw=1.0, ls=(0, (4, 1.5)), marker="o", **fs.hollow(cR, 3.4), label="online bound", zorder=3)
    ax.plot(x, init, color=fs.INK, lw=0.8, ls=(0, (1, 1.2)), marker="^", **fs.hollow(fs.INK, 3.2), label="a priori part",
            zorder=3)
    print("Fig. 4(c): online bound", np.round(cert, 3), "a priori part", np.round(init, 3),
          "slack share", np.round(1 - init / cert, 2))
    for name, mk in CAL:
        col = fs.COL[name]; fr, lo, hi = [], [], []
        for m in ms:
            f = calib[(m, name)]["failed"]; k, n = int(f.sum()), f.size
            l_, h_ = cp(k, n); fr.append(k / n); lo.append(l_); hi.append(h_)
        fr, lo, hi = map(np.array, (fr, lo, hi))
        pos = fr > 0
        ax.plot(x[pos], fr[pos], color=col, lw=1.3 if name == "Proposed" else 0.9, zorder=4)
        ax.errorbar(x[pos], fr[pos], yerr=[fr[pos] - lo[pos], hi[pos] - fr[pos]], fmt=mk, color=col, ecolor=col,
                    **fs.filled(col, 3.6), **fs.EBAR, label=name, zorder=5)
        if (~pos).any():                                   # no failure: CP upper limit
            ax.plot(x[~pos], hi[~pos], marker="v", ls="none", **fs.hollow(col, 3.6), zorder=5, label="CP limit, no failure")
        print(f"Fig. 4(c) {name}: failure frequency {np.round(fr, 4)}")
    ax.set_yscale("log"); ax.set_ylim(3e-4, 4.0); ax.set_xticks(x); ax.set_xticklabels([f"{m:g}" for m in ms])
    fs.decades(ax, "y", -3, 0); fs.categorical(ax, "x")
    ax.set_xlim(-0.35, len(ms) - 0.65)
    ax.set_xlabel("buffer $m$ [m]"); ax.set_ylabel("failure probability")
    h, l = ax.get_legend_handles_labels()
    keys = ["D-CBF", "J-CBF", "Proposed", "online bound", "a priori part", "CP limit, no failure"]
    order = [l.index(k) for k in keys]
    ax.legend([h[k] for k in order], [l[k] for k in order], ncol=2, **LEG)


def steps_check(dtres):
    """Online bound and true-state bound in S3 (N = 8) against the control step (printed for the text)."""
    for d in sorted({k[0] for k in dtres}, reverse=True):
        print(f"control step {1000 * d:g} ms: online bound {dtres[(d, 'Proposed')]['cert'].mean():.4f}, "
              f"slack part {dtres[(d, 'Proposed')]['cert_s'].mean():.4f}, oracle J-CBF {dtres[(d, 'J-CBF')]['oracle'].mean():.3e}, "
              f"oracle Proposed {dtres[(d, 'Proposed')]['oracle'].mean():.3e}")
