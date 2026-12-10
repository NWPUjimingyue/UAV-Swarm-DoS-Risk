"""Fig. S2: acquisition rules (1 x 3 equal panels, one legend above the panels).

(a), (b): every rule in the arena of half-width 6 m, the per-link rules of experiments.run_comm and the per-vehicle VoSI of
experiments_g.py (thresholds 0.005 to 0.04), mission progress and online risk against the request rate.
(c): every-slot acquisition, per-vehicle VoSI and per-link VoSI (eta = 0.01) in the arena of half-width 6 m and in an
arena of four times the area (half-width 12 m), online risk against the share of the every-slot requests (experiments_g.py).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
sys.path.insert(0, HERE)
import figstyle as fs
import matplotlib, matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

UV_COL = "#9b2d30"          # the VoSI hue (both forms of the rule), per-vehicle form with an open hexagon
RC = {"every": ("every slot", fs.INK, "*"), "vosi": ("VoSI, per link", fs.COL["Proposed"], "o"),
      "uvosi": ("VoSI, per vehicle", UV_COL, "H"),
      "periodic": ("periodic", fs.COL["J-CBF"], "s"), "random": ("random", "#8c8c8c", "D"),
      "proximity": ("proximity", fs.COL["WC-RCBF"], "^")}
ORDER = ["every", "periodic", "random", "proximity", "vosi", "uvosi"]
ci = lambda a: 1.96 * np.std(a, ddof=1) / np.sqrt(len(a))
EVERY_RATE = 19.95          # requests per link and second of every-slot acquisition (slot 50 ms, AoI never above H)


def _kw(rule):
    lab, col, mk = RC[rule]
    ms = 5.6 if mk == "*" else (4.2 if mk == "H" else 3.6)
    face = fs.filled(col, ms) if rule in ("vosi", "every") else fs.hollow(col, ms)
    return dict(color=col, marker=mk, lw=1.2 if rule in ("vosi", "uvosi") else 0.9,
                zorder=5 if rule in ("vosi", "uvosi") else (6 if rule == "every" else 3), **face)


def draw(path, res, ures):
    """res: simdata/comm.pkl (keys (rule, parameter)); ures: simdata/uvosi.pkl (keys (half-width, rule, eta))."""
    fs.style()
    fig, axs = fs.grid3(1, top=0.30)
    ax = axs[0]

    # ---- (a), (b): all rules in the arena of half-width 6 m
    rows = {r: sorted([k for k in res if k[0] == r], key=lambda k: res[k]["req_rate"].mean()) for r in ORDER if r != "uvosi"}
    data = {r: [res[k] for k in rows[r]] for r in rows}
    data["uvosi"] = sorted([o for k, o in ures.items() if k[0] == 6.0 and k[1] == "uvosi" and k[2] in (0.005, 0.01, 0.02, 0.04)],
                           key=lambda o: o["req_rate"].mean())          # the thresholds of the per-link rule
    for rule in ORDER:
        os_ = data[rule]
        x = np.array([o["req_rate"].mean() for o in os_])
        m = np.array([o["wp"].mean() for o in os_]); e = np.array([ci(o["wp"]) for o in os_])
        risk = np.array([o["cert"].mean() for o in os_]); inf = 100 * np.array([o["infeas"] for o in os_])
        kw = _kw(rule)
        ax[0].errorbar(x, m, yerr=e, ecolor=matplotlib.colors.to_rgba(RC[rule][1], 0.55), capsize=1.2, elinewidth=0.5,
                       capthick=0.5, **kw)
        ax[1].plot(x, risk, **kw)
        print(f"Fig. S2 {rule}: requests {np.round(x, 2)}, waypoints {np.round(m, 2)}, risk {np.round(risk, 4)}, "
              f"infeasible steps [%] {np.round(inf, 1)}")
    for a in ax[:2]:
        a.set_xlabel("requests per link and second"); a.set_xlim(3, 22)
    ax[0].set_ylabel("waypoints per UAV"); ax[0].set_ylim(0.6, 1.65)
    ax[1].set_yscale("log"); ax[1].set_ylabel("online risk")
    ev = res[("every", None)]
    apri = ev["cert_init"].mean() + ev["cert_cd"].mean()
    ax[1].axhline(apri, color=fs.INK, lw=0.8, ls=(0, (1, 1.5)), zorder=2)
    fs.void(ax[1])
    ax[1].set_ylim(apri / 2.6, 20); fs.decades(ax[1], "y", -1, 1)

    # ---- (c): online risk against the request share, two arenas, eta = 0.01
    rules = ["vosi", "uvosi", "every"]
    for h, ls in [(6.0, "-"), (12.0, (0, (4, 2)))]:
        os_ = [ures[(h, r, None if r == "every" else 0.01)] for r in rules]
        share = np.array([100 * o["req_rate"].mean() / EVERY_RATE for o in os_])
        cert = np.array([o["cert"].mean() for o in os_]); ce = np.array([ci(o["cert"]) for o in os_])
        ax[2].plot(share, cert, color="#5a5a5a", lw=0.9, ls=ls, zorder=2)
        for r, xx, yy, ee in zip(rules, share, cert, ce):
            kw = {k: v for k, v in _kw(r).items() if k not in ("lw",)}
            ax[2].errorbar([xx], [yy], yerr=[ee], ecolor=RC[r][1], lw=0, **fs.EBAR, **kw)
        print(f"Fig. S2(c) half-width {h:g} m: share [%] {np.round(share, 1)}, risk {np.round(cert, 4)} +- {np.round(ce, 4)}")
    ax[2].set_xlabel("requests [% of every slot]"); ax[2].set_xlim(22, 110); ax[2].set_xticks([40, 60, 80, 100])
    ax[2].set_ylabel("online bound or online risk"); ax[2].set_ylim(0.030, 0.048)
    ax[2].legend([Line2D([], [], color="#5a5a5a", lw=0.9), Line2D([], [], color="#5a5a5a", lw=0.9, ls=(0, (4, 2)))],
                 ["half-width 6 m", "half-width 12 m"], loc="upper left", handlelength=2.0)

    handles = [Line2D([], [], label=RC[r][0], **{k: v for k, v in _kw(r).items() if k != "zorder"}) for r in ORDER]
    handles.append(Line2D([], [], color=fs.INK, lw=0.8, ls=(0, (1, 1.5)), label="a priori part"))
    fig.legend(handles=handles, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 0.995), fontsize=fs.FS,
               columnspacing=0.8, handlelength=1.5)
    for k, (a, t_) in enumerate(zip(ax, ["Mission progress", "Online risk", "Two arena sizes"])):
        fs.letter(a, "abc"[k], t_)
    fig.savefig(path)
    return fig
