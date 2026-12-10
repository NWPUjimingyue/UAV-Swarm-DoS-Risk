"""Fig. 10: risk budget and validity of the online bound (1 x 3 panels of the three-column grid).

Data: simdata/budget.pkl (experiments_h.py) and the stored runs of the certified controller in all other experiments.
(a) Online online bound, its a priori part and the true-state bound against the relaxation rate c (S3, N = 8, 100 paired runs).
(b) Mission progress against the online bound for the five rates of (a), with WC-RCBF and ORCA+Proposed of Table 3.
(c) Observed failure frequency (exact 95% Clopper-Pearson interval), true-state bound and online bound of Proposed in
    ten groups of experiments, which tests the chain P(failure) <= true-state bound <= online bound of Theorem 4.
"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import figstyle as fs
import matplotlib, matplotlib.ticker
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import beta

L = lambda n: pickle.load(open(os.path.join(HERE, "simdata", n + ".pkl"), "rb"))


def cp(k, n, a=0.05):
    """Exact two-sided Clopper-Pearson interval of a binomial proportion."""
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def pool(entries):
    """Pool runs of several settings: (runs, failures, run-weighted mean true-state bound, run-weighted mean online bound).

    Settings whose online bound arrays coincide are the same runs stored by two experiments and are counted once."""
    seen = set(); n = k = 0; orc = cert = 0.0
    for o in entries:
        key = np.asarray(o["cert"]).tobytes()
        if key in seen:
            continue
        seen.add(key)
        n += len(o["failed"]); k += int(np.sum(o["failed"]))
        orc += float(np.sum(o["oracle"])); cert += float(np.sum(o["cert"]))
    return n, k, orc / n, cert / n


def ladder_rows():
    """Groups of experiments of the controller Proposed, each with (label, runs, failures, oracle, online bound)."""
    s3 = L("s3_n8"); bud = L("budget"); sw = L("sweeps"); scal = L("scal"); ho = L("ho"); orca = L("orca")
    uv = L("uvosi"); dt = L("dt"); cal = L("calib"); rp = L("replay"); ai = L("ai_eval"); ai25 = L("ai_eval_s25")
    swarm = [s3["Proposed"]] + [bud[c] for c in sorted(bud)]
    swarm += [v for (kind, val, ctl), v in sw.items() if ctl == "Proposed" and float(np.mean(v["cert"])) < 1.0]
    swarm += [v for (N, ctl), v in scal.items() if ctl == "Proposed"]
    swarm += [ho[N] for N in sorted(ho)]
    swarm += [orca["ORCA-2.5+Proposed"]]
    swarm += [v for k, v in uv.items() if k[1] in ("every", "uvosi")]          # per-vehicle rules of Lemma 1(ii)
    swarm += [v for (h, ctl), v in dt.items() if ctl == "Proposed"]
    rows = [("S3", pool(swarm)),
            ("LP1", pool([ai["Learned+Proposed"]])),
            ("LP2", pool([ai25["Learned+Proposed"]])),
            ("G1–4", pool([rp[("Proposed", a)] for a in (1.0, 2.0, 3.0, 4.0)])),
            ("G5", pool([rp[("Proposed", 5.0)]])),
            ("G6", pool([rp[("Proposed", 6.0)]]))]
    rows += [(f"H{m:g}", pool([cal[(m, "Proposed")]])) for m in (0.4, 0.3, 0.2, 0.1)]
    return rows


def draw(path, bud=None, s3=None, orca=None, rows=None):
    bud = L("budget") if bud is None else bud
    s3 = L("s3_n8") if s3 is None else s3
    orca = L("orca") if orca is None else orca
    rows = ladder_rows() if rows is None else rows
    fs.style()
    fig, axs = fs.grid(1, 3, fs.PW3, 1.52, left=fs.LEFT, right=fs.RIGHT, wspace=fs.WSP, bottom=fs.BOTTOM, top=0.30)
    cP, cO, cW = fs.COL["Proposed"], fs.COL["J-CBF"], fs.COL["WC-RCBF"]
    cs = np.array(sorted(bud))
    cert = np.array([bud[c]["cert"].mean() for c in cs])
    apri = np.array([(bud[c]["cert_init"] + bud[c]["cert_cd"]).mean() for c in cs])
    orc = np.array([bud[c]["oracle"].mean() for c in cs])
    wp = np.array([bud[c]["wp"].mean() for c in cs])
    wpci = np.array([1.96 * bud[c]["wp"].std(ddof=1) / np.sqrt(len(bud[c]["wp"])) for c in cs])
    sep = np.array([bud[c]["minsep"].mean() for c in cs])
    nrun = len(bud[cs[0]]["failed"]); nfail = sum(int(bud[c]["failed"].sum()) for c in cs)
    hi0 = cp(0, nrun)[1]
    for c, a_, b_, o_, w_, s_ in zip(cs, cert, apri, orc, wp, sep):
        print(f"Fig. 10(a,b): c = {c:g} 1/s, online bound {a_:.3g} (a priori {b_:.3g}, slack share {100 * (a_ - b_) / a_:.0f}%), "
              f"true-state bound {o_:.3g}, waypoints {w_:.3f}, mean min separation {s_:.2f} m, "
              f"infeasible {100 * bud[c]['infeas']:.1f}%")
    print(f"Fig. 10(a): failures in {len(cs)} x {nrun} runs: {nfail}; CP upper limit of 0/{nrun}: {hi0:.4f}; "
          f"log-log slopes: online bound {np.polyfit(np.log10(cs), np.log10(cert), 1)[0]:.3f}, "
          f"true-state bound {np.polyfit(np.log10(cs), np.log10(orc), 1)[0]:.3f}")
    # (a) online bound, a priori part and true-state bound against the relaxation rate
    ax = axs[0, 0]
    fs.void(ax)
    ax.axhline(hi0, color="#6e6e6e", lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.text(cs[0] * 0.62, hi0 * 0.72, f"CP limit, 0/{nrun} runs", fontsize=fs.FS, ha="left", va="top")
    ax.plot(cs, apri, color=fs.INK, lw=0.8, ls=(0, (1.2, 1.2)), label="a priori part", zorder=3)
    ax.plot(cs, cert, color=cP, marker="o", lw=1.4, label="online bound", zorder=5, **fs.filled(cP, 3.6))
    ax.plot(cs, orc, color=cO, marker="s", lw=1.0, label="true-state bound", zorder=4, **fs.hollow(cO, 3.3))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(cs[0] / 2.2, cs[-1] * 2.2); ax.set_ylim(3e-8, 30.0)
    ax.set_xticks(cs[[0, 2, 4]]); ax.set_xticklabels([r"$2\times10^{-8}$", r"$2\times10^{-6}$", r"$2\times10^{-4}$"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator(cs[[1, 3]])); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fs.decades(ax, "y", -7, 1, step=2)
    ax.set_xlabel(r"relaxation rate $c$ [s$^{-1}$]"); ax.set_ylabel("risk bound")
    ax.legend(loc="upper left", ncol=1, fontsize=fs.FS, handlelength=1.6, labelspacing=0.15, borderaxespad=0.3)
    # (b) mission progress against the online bound
    ax = axs[0, 1]
    ax.errorbar(cert, wp, yerr=wpci, color=cP, ecolor=cP, marker="o", lw=1.4, label="Proposed", zorder=4, **fs.filled(cP, 3.6),
                **fs.EBAR)
    for c_, x_, y_, dx_, dy_, ha_, va_, pre in [(cs[0], cert[0], wp[0], 5, -8, "left", "top", "c="),
                                                (cs[-1], cert[-1], wp[-1], 2, 8, "right", "bottom", "")]:
        e_ = int(np.floor(np.log10(c_)))                       # the relaxation rates of the two ends of the curve
        ax.annotate(rf"${pre}2\times10^{{{e_}}}$", xy=(x_, y_), xytext=(dx_, dy_), textcoords="offset points",
                    fontsize=fs.FS - 0.5, ha=ha_, va=va_, color=fs.GREY_TXT)
    for name, o, col, mk in [("WC-RCBF", s3["WC-RCBF"], cW, "D"), ("ORCA+Proposed", orca["ORCA-2.5+Proposed"], fs.COL["ORCA-2.5+Proposed"], "^")]:
        w_ = o["wp"].mean(); ci = 1.96 * o["wp"].std(ddof=1) / np.sqrt(len(o["wp"]))
        ax.errorbar([o["cert"].mean()], [w_], yerr=[ci], color=col, ecolor=col, marker=mk, lw=0, label=name, zorder=5,
                    **fs.hollow(col, 3.8), **fs.EBAR)
        print(f"Fig. 10(b): {name}: online bound {o['cert'].mean():.4f}, waypoints {w_:.3f} +- {ci:.3f}; "
              f"Proposed at this online bound (log-linear interpolation): {np.interp(np.log10(o['cert'].mean()), np.log10(cert), wp):.2f}")
    print("Fig. 10(b): waypoints per decade of the online bound:", np.round(np.diff(wp), 3), "mean", round(float(np.mean(np.diff(wp))), 3),
          "; separation per decade:", np.round(-np.diff(sep), 3))
    ax.set_xscale("log"); ax.set_xlim(cert[0] / 3.0, cert[-1] * 3.0); ax.set_ylim(0.0, 2.3)
    fs.decades(ax, "x", -4, -1)
    ax.set_xlabel("online bound"); ax.set_ylabel("waypoints per UAV")
    ax.legend(loc="upper left", ncol=1, fontsize=fs.FS, handlelength=1.3, labelspacing=0.15, borderaxespad=0.3)
    # (c) observed failure frequency, true-state bound and online bound in ten groups of experiments
    ax = axs[0, 2]
    xlo, xhi = 1e-6, 60.0
    fs.void(ax, axis="x")
    y = np.arange(len(rows))[::-1]
    for (lab, (n, k, o_, c_)), yy in zip(rows, y):
        lo, hi = cp(k, n)
        if k > 0:
            ax.plot([lo, hi], [yy, yy], color=fs.INK, lw=1.5, solid_capstyle="butt", zorder=3)
            ax.plot([k / n], [yy], marker="|", color=fs.INK, ms=6.0, mew=1.1, zorder=4)
        else:
            ax.plot([xlo, hi], [yy, yy], color=fs.INK, lw=1.5, solid_capstyle="butt", zorder=3)
            ax.plot([hi], [yy], marker="|", color=fs.INK, ms=4.5, mew=0.9, zorder=4)
        ax.plot([o_], [yy], marker="s", zorder=5, **fs.hollow(cO, 3.5))
        ax.plot([c_], [yy], marker="o", zorder=6, **fs.filled(cP, 3.8))
        ok = (lo <= o_) and (o_ <= c_)
        print(f"Fig. 10(c) {lab:6s}: runs {n}, failures {k}, frequency {k / n:.4g}, CP [{lo:.3g}, {hi:.3g}], true-state bound {o_:.3g}, "
              f"online bound {c_:.3g}; CP lower limit <= true-state bound <= online bound: {ok}")
    ax.set_xscale("log"); ax.set_xlim(xlo, xhi); ax.set_ylim(-0.7, len(rows) - 0.3)
    fs.decades(ax, "x", -6, 1, step=2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=fs.FS)
    ax.tick_params(axis="y", which="both", length=0, right=False); ax.yaxis.grid(False)
    for yy in y[:-1]:                                          # thin separators between the groups
        ax.axhline(yy - 0.5, color=fs.GRID, lw=0.4, zorder=1)
    ax.set_xlabel("probability and its bounds")
    hs = [Line2D([], [], color=fs.INK, lw=1.5), Line2D([], [], marker="s", lw=0, **fs.hollow(cO, 3.5)),
          Line2D([], [], marker="o", lw=0, **fs.filled(cP, 3.8))]
    ax.legend(hs, ["failures", "true-state bound", "online bound"], loc="lower right", bbox_to_anchor=(1.0, 1.04), ncol=3,
              fontsize=fs.FS, handlelength=1.1, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.0,
              borderpad=0.35)
    for k_, t_ in enumerate(["Risk budget", "Cost of the bound", "Validity in ten groups"]):
        fs.letter(axs[0, k_], "abc"[k_], t_)
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    draw(os.path.join(HERE, "figs", "fig_budget.pdf")); plt.close("all")
