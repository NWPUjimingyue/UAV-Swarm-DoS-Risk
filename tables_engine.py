"""Body of Table 4 (physics-engine study, Section 5.7.2) from simdata/mujoco.pkl; prints the LaTeX rows."""
import os, sys, pickle
import numpy as np
from scipy.stats import beta

HERE = os.path.dirname(os.path.abspath(__file__))


def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def rows(res, ctrls=("D-CBF", "J-CBF", "Proposed")):
    amps = sorted({a for k, a in [k for k in res if isinstance(k, tuple)]})
    out = []
    for a in amps:
        for j, c in enumerate(ctrls):
            o = res[(c, a)]; n = len(o["contact"])
            kc, kf = int(o["contact"].sum()), int(o["failed"].sum())
            wp = o["wp"]; ci = 1.96 * wp.std(ddof=1) / np.sqrt(n)
            cert = f"{o['cert'].mean():.3f}" if c == "Proposed" else "--"
            lead = f"\\multirow{{{len(ctrls)}}}{{*}}{{{a:g}}}" if j == 0 else ""
            name = f"\\textbf{{{c}}}" if c == "Proposed" else c
            out.append(f"{lead} & {name} & {kc}/{n} & {kf}/{n} & {o['minsep'].min():.2f} & {np.median(o['minsep']):.2f} & "
                       f"${wp.mean():.2f}\\pm{ci:.2f}$ & {cert} & {o['tilt_max'].max():.0f} \\\\")
        if a != amps[-1]:
            out.append("\\midrule")
    return out


def summary(res, ctrls=("D-CBF", "J-CBF", "Proposed")):
    amps = sorted({a for k, a in [k for k in res if isinstance(k, tuple)]})
    for a in amps:
        for c in ctrls:
            o = res[(c, a)]; n = len(o["contact"]); kc = int(o["contact"].sum()); kf = int(o["failed"].sum())
            lo, hi = cp(kc, n)
            print(f"a_g={a:g} {c:9s} contacts {kc}/{n} CP [{lo:.3f},{hi:.3f}]  failed {kf}  minsep min {o['minsep'].min():.2f} "
                  f"med {np.median(o['minsep']):.2f}  wp {o['wp'].mean():.2f}  cert {o['cert'].mean():.3f} "
                  f"(slack {o['cert_s'].mean():.3f})  tilt max {o['tilt_max'].max():.1f}  z err {o['z_err'].max():.3f}")


if __name__ == "__main__":
    res = pickle.load(open(os.path.join(HERE, "simdata", "mujoco.pkl"), "rb"))
    summary(res)
    print("\n".join(rows(res)))
