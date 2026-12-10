"""Fig. 8: disturbance model identified from the WEMUAV flight records and replay of the recorded wind disturbances (1 x 3 equal panels).

Data: simdata/flight.pkl (flight_records.py) and simdata/replay.pkl (experiments_f.py).
"""
import numpy as np, sys, pickle, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as fs
import matplotlib, matplotlib.ticker
import matplotlib.pyplot as plt
from scipy.special import gammaln
from scipy.stats import beta
import flight_records as fr


def norm_density(r, tau, sig, lam, sJ, kmax=12):
    """Density of the norm of a 2-D increment of sigma W + compound Poisson with isotropic Gaussian marks."""
    k = np.arange(kmax + 1)
    w = np.exp(-lam * tau + k * np.log(max(lam * tau, 1e-300)) - gammaln(k + 1))
    v = sig**2 * tau + k * sJ**2
    return np.sum(w[None] * (r[:, None] / v[None]) * np.exp(-r[:, None]**2 / (2 * v[None])), 1)


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def draw(path, fl, rp):
    fs.style()
    fig, axs = fs.grid3(1, top=0.16)
    axs = axs[0]
    tau = fr.TAU_BAR
    # (a) density of the norm of the increments over tau_bar
    ax = axs[0]
    edges, hist = fl["hist"]
    mid = 0.5 * (edges[1:] + edges[:-1]); ok = hist > 0
    r = np.linspace(1e-4, edges[-1], 300)
    f, b, c = fl["fit"], fl["bm"], fl["cal"]
    ax.plot(r, norm_density(r, tau, b["sig"], 0.0, 1.0), color=fs.GREY_TXT, lw=1.0, ls=(0, (4, 2)), label="Brownian fit", zorder=3)
    ax.plot(r, norm_density(r, tau, f["sig"], f["lam"], f["sJ"]), color=fs.COL["Proposed"], lw=1.4, label="jump-diffusion fit",
            zorder=4)
    ax.plot(r, norm_density(r, tau, c["sig"], c["lam"], c["sJ"]), color=fs.COL["J-CBF"], lw=1.1, ls=(0, (1, 1.2)),
            label="calibrated model", zorder=3)
    ax.plot(mid[ok], hist[ok], "o", **fs.hollow(fs.INK, 3.0), label="flight records", zorder=5)
    ax.set_yscale("log"); ax.set_xlim(0, edges[-1]); ax.set_ylim(max(hist[ok].min() / 5, 1e-3), hist.max() * 6)
    ax.set_xlabel(r"$\|M_{ij}\|$ at $\tau=\bar\tau$ [m/s]"); ax.set_ylabel("density")
    fs.decades(ax, "y", -2, 1)
    ax.legend(loc="upper right", handlelength=1.6, labelspacing=0.2)
    # (b) exponential moments of the integrated disturbance
    ax = axs[1]
    th_all = fl["thetas"]; vis = th_all <= 160.0                  # the plotted part of the calibration range
    th = th_all[vis]
    ramp = ["#b8c8d8", "#8aa3bd", "#4f6f92", "#253f5e"]; marks = ["v", "s", "D", "o"]
    for t_, col, mk in zip(fr.TAUS, ramp, marks):
        m = {k_: v_[vis] for k_, v_ in fl["moments"][t_].items()}
        ax.fill_between(th, np.maximum(m["lo"], 1e-6), m["hi"], color=col, alpha=0.28, lw=0, zorder=2)
        thf = np.geomspace(th[0], th[-1], 200)
        ax.plot(thf, fr.Psi_model(thf, t_, c["sig"], c["lam"], c["sJ"]), color=col, lw=1.1, zorder=3)
        sel = np.arange(0, len(th), 3)
        ax.plot(th[sel], m["emp"][sel], mk, **fs.hollow(col, 3.2), label=rf"$\tau={t_:g}$ s", zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(th[0] * 0.92, th[-1] * 1.08); ax.set_ylim(1e-4, 3e2)
    ax.set_xticks([20, 50, 100]); ax.set_xticklabels(["20", "50", "100"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); fs.decades(ax, "y", -4, 2, step=2)
    ax.set_xlabel(r"$\theta$ [s/m]"); ax.set_ylabel(r"log-moment of $a^{\top}I_{ij}$")
    ax.legend(loc="upper left", ncol=2, handlelength=1.0, labelspacing=0.15, columnspacing=0.8)
    # (c) failure frequency under the amplified recorded gusts
    ax = axs[2]
    amps = sorted({a for (_, a) in rp})
    for j, ctl in enumerate(["D-CBF", "S-CBF", "J-CBF", "Proposed"]):
        n = len(rp[(ctl, amps[0])]["failed"])
        k = np.array([int(rp[(ctl, a)]["failed"].sum()) for a in amps]); fq = k / n
        ci = np.array([cp(kk, n) for kk in k])
        xa = np.array(amps) + 0.09 * (j - 1.5)                  # the four controllers side by side at each amplitude
        face = fs.filled(fs.COL[ctl], 3.4) if ctl == "Proposed" else fs.hollow(fs.COL[ctl], 3.2)
        ax.errorbar(xa, fq, yerr=[fq - ci[:, 0], ci[:, 1] - fq], color=fs.COL[ctl], ecolor=fs.COL[ctl], marker=fs.MARK[ctl],
                    lw=1.4 if ctl == "Proposed" else 0.9, label=ctl, zorder=5 if ctl == "Proposed" else 3, **face, **fs.EBAR)
    ax.set_xlim(amps[0] - 0.5, amps[-1] + 0.5); ax.set_xticks(amps); fs.categorical(ax, "x")
    ax.set_ylim(-0.02, 0.6); ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel(r"disturbance amplification $a_{\mathrm{g}}$"); ax.set_ylabel("failure frequency")
    ax.legend(loc="upper left", handlelength=1.4, labelspacing=0.15)
    for k, t_ in enumerate(["Density of the increments", "Exponential moments", "Replay of the disturbances"]):
        fs.letter(axs[k], "abc"[k], t_)
    fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    L = lambda n: pickle.load(open(os.path.join(HERE, "simdata", n + ".pkl"), "rb"))
    draw(os.path.join(HERE, "figs", "fig_real.pdf"), L("flight"), L("replay"))
