"""LaTeX bodies of Table 3 (comparison and ablation) and of Table S1 of the Supplementary Material (sensitivity) and the computation times quoted in Section 5.6.

    python tables_d.py          writes tables/table_compare.tex, tables/table_sens.tex, tables/table_time.tex
                                and prints every number that they contain.
"""
import os, sys, pickle
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda n: pickle.load(open(os.path.join(HERE, "simdata", n + ".pkl"), "rb"))
ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))


def sci(x):
    if x == 0:
        return "$0$"
    e = int(np.floor(np.log10(abs(x)))); m = x / 10**e
    if 0 <= e <= 1:
        return f"${x:.1f}$" if e == 0 else f"${x:.0f}$"
    return rf"${m:.1f}\times10^{{{e}}}$"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def ptxt(p):
    if not np.isfinite(p):
        return "--"
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return rf"$<10^{{{e + 1}}}$"
    return f"${p:.2f}$"


def bold(x):
    return "{\\boldmath" + x + "}" if x.startswith("$") else x


def compare():
    """S3 with N = 8: the controllers of Section 5.1, ORCA alone and as the nominal planner of Proposed, and three
    ablations of Proposed (100 paired runs each). Bold: the best of the controllers with an online bound in each column.
    p: two-sided paired Wilcoxon signed-rank test of the true-state bound against Proposed, Holm-corrected over all
    comparisons (simdata/stats_e.pkl). Replacing Phi by min{Phi, Phi_J} leaves all 100 runs unchanged in this
    setting and is reported in the text only."""
    s3, ab, oc, st = L("s3_n8"), L("ablation"), L("orca"), L("stats_e")
    rows = [("Nominal", "Nominal", s3["Nominal"], False), ("D-CBF", "D-CBF", s3["D-CBF"], False),
            ("S-CBF", "S-CBF", s3["S-CBF"], False), ("J-CBF", "J-CBF", s3["J-CBF"], False),
            ("ORCA-1.0", r"ORCA, $R=1.0$\,m", oc["ORCA-1.0"], False),
            ("ORCA-2.5", r"ORCA, $R=2.5$\,m", oc["ORCA-2.5"], False),
            ("WC-RCBF", "WC-RCBF", s3["WC-RCBF"], True), ("Proposed", "Proposed", s3["Proposed"], True),
            ("ORCA-2.5+Proposed", r"ORCA ($R=2.5$\,m) + Proposed", oc["ORCA-2.5+Proposed"], True),
            ("Proposed w/o eps_phi", r"w/o $\ephi$", ab["Proposed w/o eps_phi"], False),
            ("Proposed w/o eps_n", r"w/o $\en$", ab["Proposed w/o eps_n"], False),
            ("Proposed w/o jumps", r"w/o jump cost", ab["Proposed w/o jumps"], False)]
    same = ab["Proposed min{Phi,Phi_J}"]
    print("min{Phi,Phi_J} identical to Proposed in all runs:",
          bool(np.all(same["oracle"] == s3["Proposed"]["oracle"]) and np.all(same["wp"] == s3["Proposed"]["wp"])))
    adj = {k: v[1] for k, v in st["paired"].items()}
    cert_rows = {k: o for k, _, o, c in rows if c}
    best = {"minsep": max(cert_rows, key=lambda n: cert_rows[n]["minsep"].mean()),
            "closest": max(cert_rows, key=lambda n: cert_rows[n]["minsep"].min()),
            "oracle": min(cert_rows, key=lambda n: cert_rows[n]["oracle"].mean()),
            "cert": min(cert_rows, key=lambda n: cert_rows[n]["cert"].mean()),
            "wp": max(cert_rows, key=lambda n: cert_rows[n]["wp"].mean()),
            "infeas": min(cert_rows, key=lambda n: cert_rows[n]["infeas"])}
    out = []
    for key, name, o, cert in rows:
        c = int(o["collided"].sum()); f_ = int(o["failed"].sum())
        cells = {"minsep": f"${o['minsep'].mean():.2f}$", "closest": f"${o['minsep'].min():.2f}$",
                 "oracle": sci(o["oracle"].mean()), "cert": (f"${o['cert'].mean():.3f}$" if cert else "--"),
                 "wp": f"${o['wp'].mean():.2f}\\pm{ci(o['wp']):.2f}$", "infeas": f"${100 * o['infeas']:.1f}$"}
        for k in cells:
            if best[k] == key:
                cells[k] = bold(cells[k])
        line = [name, f"${f_}/{c}$", cells["minsep"], cells["closest"], cells["oracle"], cells["cert"], cells["wp"],
                cells["infeas"], ("--" if key == "Proposed" else ptxt(adj[key]))]
        if key == "Proposed w/o eps_phi":
            out.append(r"\midrule")
        out.append(" & ".join(line) + r"\\")
        print(name, [x for x in line[1:]])
    return out


def sens():
    s3, sv = L("s3_n8"), L("sensitivity")
    base = s3["Proposed"]
    lab = {"gam": r"$\gamma$ [m$^{-1}$]", "kap": r"$\kappa$ [s]", "L": r"$L$", "c": r"$c$ [s$^{-1}$]"}
    default = {"gam": 8.0, "kap": 0.3, "L": 8, "c": 2e-5}
    fmt = {"gam": lambda v: f"${v:g}$", "kap": lambda v: f"${v:g}$", "L": lambda v: f"${v:d}$",
           "c": lambda v: sci(v)}
    out = []
    for key in ["gam", "kap", "L", "c"]:
        vals = sorted([k[1] for k in sv if k[0] == key] + [default[key]])
        for k, v in enumerate(vals):
            o = base if v == default[key] else sv[(key, v)]
            vs = fmt[key](v) + (" (default)" if v == default[key] else "")
            line = [(lab[key] if k == 0 else ""), vs, f"${int(o['collided'].sum())}$", f"${o['minsep'].mean():.2f}$",
                    f"${o['minsep'].min():.2f}$", sci(o["oracle"].mean()), f"${o['cert'].mean():.3f}$",
                    f"${o['cert_s'].mean() / o['cert'].mean() * 100:.0f}$", f"${o['wp'].mean():.2f}$",
                    f"${100 * o['infeas']:.1f}$"]
            out.append(" & ".join(line) + r"\\")
            print(key, v, line[2:])
        out.append(r"\addlinespace[2pt]")
    return out[:-1]


def timing():
    t = L("timing")
    out = []
    for name in ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]:
        r = t[name]
        line = [name, f"${r['rows_us']:.1f}$", f"${r['qp_us']:.1f}$", f"${r['rows_us'] + r['qp_us']:.1f}$",
                ("yes" if name in ("WC-RCBF", "Proposed") else "no")]
        out.append(" & ".join(line) + r"\\")
        print(name, line[1:])
    return out


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
    for fn, f in [("table_compare.tex", compare), ("table_sens.tex", sens), ("table_time.tex", timing)]:
        try:
            body = f()
        except (FileNotFoundError, KeyError) as e:
            print("skipped", fn, e); continue
        open(os.path.join(HERE, "tables", fn), "w").write("\n".join(body) + "\n")
