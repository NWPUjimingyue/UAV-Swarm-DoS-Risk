"""Print the numbers quoted in Section 5 from the result files in simdata/ (python quoted_numbers.py > numbers.txt).

The wall times of Section 5.6 depend on the machine; run with --timing to measure the QP time with K = 6 rows.
"""
import os, sys, pickle
import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss

L = lambda n: pickle.load(open(os.path.join(HERE, "simdata", n + ".pkl"), "rb"))
ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))
CTRL = ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]


def setup():
    print("== 8.1 Setup")
    pr = ss.P(); sJ = 0.3
    print(f"mean gust {sJ * np.sqrt(np.pi / 2):.3f} m/s, P(gust > 1 m/s) {np.exp(-1 / (2 * sJ**2)):.2e}")
    print(f"noise cost {pr.Lam():.4f} m/s, diffusion part {ss.P(lam=0.0).Lam():.4f}, ratio {pr.Lam() / ss.P(lam=0.0).Lam():.2f}")
    print(f"engagement distance {np.log(pr.gam * pr.Lam() / pr.c) / pr.gam:.3f} m")
    f = lambda g: g * 0.09 * 0.0225 + 2 * 2.0 * (np.exp(0.09 * (g * 0.3)**2 / 2) - 1) / g - 2 * 0.3 * 2.5
    print(f"gamma at which Lambda(lambda=2) = 2 kappa u_bar: {brentq(f, 5, 40):.2f} 1/m")


def validation():
    print("== 8.2 Validation")
    v = L("valid"); ms = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    print("1-D exact", np.round(v["a_exact"], 4).tolist())
    for lam in (0.0, 1.0):
        h, n = v["a_1d"][lam]; print(f"1-D MC lambda={lam}", np.round(h / n, 4).tolist())
    for key in ("a_planar_free", "a_planar_box"):
        for lam in (0.0, 1.0):
            rows = [v[key][(lam, m)] for m in ms]
            ratio = [round(r[2] / (r[0] / r[1]), 2) if r[0] else None for r in rows]
            print(key, lam, "failures", [r[0] for r in rows], "bound/frequency", ratio,
                  "slack added", [round(r[2] - np.exp(-8 * m), 5) for r, m in zip(rows, ms)])
    pr = ss.P(ub=0.0); pr.um = 0.0
    mc = v["c"]; t = mc[:, 0]
    lP = ss.logPhi(8.0, 2.4, t, pr); lJ = ss.logPhiJ(8.0, 2.4, t, pr)
    ratio = np.exp(np.minimum(lP, lJ)) / mc[:, 1]
    for tt, r, p in zip(t, ratio, np.exp(lP)):
        print(f"tau={tt:.2f} min(Phi,PhiJ)/MC={r:.2f} Phi={p:.3g}")


def encounters():
    print("== 8.3 Encounters")
    s1, s2, s3 = L("s1"), L("s2"), L("s3_n8")
    r = s1["Proposed"]["rec"]; ep = r["ephi12"][:, 0]; tau = r["tau"][:, 0, 0, 1]
    print(f"S1 margin after one step {ep[np.argmax(tau > 0.005)]:.3f}, max {ep.max():.3f}")
    pr = ss.P(); slope = pr.kap * pr.um + 0.5 / pr.gam * ss.psi(2 * pr.gam * pr.kap / pr.cL, pr)
    print(f"first-order slope {slope:.3f} m/s, share of kappa*u_max {pr.kap * pr.um / slope:.2f}")
    for c in ["D-CBF", "J-CBF", "Proposed"]:
        o = s1[c]; print(f"S1 {c}: minsep {o['minsep'][0]:.2f} oracle {o['oracle'][0]:.2e} risk {o['cert'][0]:.2e} slack {o['cert_s'][0]:.2e}")
    print("S2 minsep", {c: round(float(s2[c]["minsep"].min()), 2) for c in s2})
    for c in ["Nominal"] + CTRL:
        o = s3[c]
        print(f"S3 {c:9s} coll {int(o['collided'].sum())} fail {int(o['failed'].sum())} minsep {o['minsep'].mean():.2f} "
              f"closest {o['minsep'].min():.2f} wp {o['wp'].mean():.2f}+-{ci(o['wp']):.2f} oracle {o['oracle'].mean():.2e} "
              f"cert {o['cert'].mean():.4f}+-{ci(o['cert']):.4f} slack {o['cert_s'].mean():.4f}")
    p, j = s3["Proposed"], s3["J-CBF"]
    print(f"a priori part {p['cert_init'].mean() + 2 * 2e-5 * 20 * 28:.4f}, slack share {p['cert_s'].mean() / p['cert'].mean():.2f}")
    print(f"oracle J/Prop {j['oracle'].mean() / p['oracle'].mean():.1f}, mission progress Prop/J {p['wp'].mean() / j['wp'].mean():.2f}, "
          f"D/J {s3['D-CBF']['oracle'].mean() / j['oracle'].mean():.1f}, S/J {s3['S-CBF']['oracle'].mean() / j['oracle'].mean():.1f}")


def sweeps():
    print("== 8.4 Sweeps")
    sw = L("sweeps")
    for kind, xs in [("TJ", [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]), ("lam", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0])]:
        for x in xs:
            for c in CTRL + ["WC-RCBF/J", "Proposed/J"]:
                if (kind, x, c) in sw:
                    o = sw[(kind, x, c)]
                    print(f"{kind}={x} {c:11s} fail {int(o['failed'].sum())} coll {int(o['collided'].sum())} "
                          f"oracle {o['oracle'].mean():.2e} wp {np.mean(o['wp']):.2f} cert {o['cert'].mean():.4f} "
                          f"infeas {np.mean(o['infeas']):.3f} p1 {np.percentile(o['minsep'], 1):.2f}")


def acquisition():
    print("== 8.5 Acquisition")
    comm = L("comm")
    for k in sorted(comm, key=lambda k: (k[0], k[1] if k[1] is not None else 0)):
        o = comm[k]
        print(k, f"req {o['req_rate'].mean():.2f} wp {o['wp'].mean():.2f}+-{ci(o['wp']):.2f} risk {o['cert'].mean():.4f} fail {int(o['failed'].sum())}")
    o = comm[("vosi", 0.01)]; N = o["req_link"].shape[1]; mask = ~np.eye(N, dtype=bool)
    d = o["dist_link"][:, mask].ravel(); q = o["req_link"][:, mask].ravel(); qs = np.quantile(d, [0.125, 0.875])
    print(f"VoSI closest eighth {q[d <= qs[0]].mean():.2f}/s, farthest eighth {q[d >= qs[1]].mean():.2f}/s")


def mismatch_scal():
    print("== 8.6 Mismatch and scalability")
    mis, scal = L("mismatch"), L("scal")
    for k in sorted(mis):
        o = mis[k]
        print(k, f"fail {int(o['failed'].sum())} oracle {o['oracle'].mean():.2e} cert {o['cert'].mean():.4f} "
                 f"slack {o['cert_s'].mean():.4f} infeas {np.mean(o['infeas']):.4f}")
    for k in sorted(scal):
        o = scal[k]
        print(k, f"minsep {o['minsep'].mean():.2f} fail {int(o['failed'].sum())} us/UAV-step {o['us_per_uav_step']:.1f} (machine-dependent)")


def higher_order():
    print("== 8.7 Higher-order conflicts")
    ho = L("ho")
    for N in sorted(ho):
        cf = ho[N]["conf"]; o3 = cf[:, 1] == 3
        print(N, "conflicts", len(cf), "orders", [int((cf[:, 1] == k).sum()) for k in (1, 2, 3)], f"share3 {o3.mean():.3f}",
              "boxfree3", cf[o3, 4].mean() if o3.any() else None,
              "jam share by order", [round(float(cf[cf[:, 1] == k, 2].mean()), 2) for k in (1, 2, 3)],
              f"infeasible {ho[N]['infeas']:.3f}", f"gap median {np.nanmedian(cf[o3, 5]):.1f}",
              f"edges {ho[N]['edges']:.2f} tri {ho[N]['tri']:.2f} wp {ho[N]['wp'].mean():.2f}",
              f"slack {ho[N]['cert_s'].mean():.4f} oracle {ho[N]['oracle'].mean():.2e} fail {int(ho[N]['failed'].sum())}")
    allc = np.concatenate([ho[N]["conf"] for N in ho])
    for k in (1, 2, 3):
        a = allc[allc[:, 1] == k, 3]
        print(f"order {k}: AoI median {np.median(a):.3f} quartiles {np.percentile(a, [25, 75]).round(3).tolist()} "
              f"share at one slot {np.mean(a <= 0.061):.3f}")
    Ns = np.array(sorted(ho)); e = np.array([ho[N]["edges"] for N in Ns]); t = np.array([ho[N]["tri"] for N in Ns])
    print(f"exponents {np.polyfit(np.log(Ns), np.log(e), 1)[0]:.2f} {np.polyfit(np.log(Ns), np.log(t), 1)[0]:.2f}; "
          f"total {len(allc)}, order > 3: {(allc[:, 1] > 3).sum()}, triadic conflicts intrinsic: {bool(allc[allc[:, 1] == 3, 4].all())}")
    o3 = allc[:, 1] == 3
    print(f"UAV i inside the triangle of its three predicted neighbors: {int(np.sum(allc[o3, 5] < 180.0))} of {int(o3.sum())}")
    kb = np.ceil(np.round(allc[:, 3], 3) / 0.05 - 1e-6).astype(int)
    for k in range(1, kb.max() + 1):
        if (kb == k).sum() >= 1000:
            print(f"AoI in ({(k - 1) * 0.05:.2f}, {k * 0.05:.2f}] s: shares of orders 1-3 "
                  f"{[round(float(np.mean(allc[kb == k, 1] == o)), 3) for o in (1, 2, 3)]}")


def learned(train="ai_train", evn="ai_eval"):
    print(f"== 8.8 Learned policy ({train})")
    tr, ev = L(train), L(evn)
    h = np.array(tr["hist"]); R0 = tr["bc_eval"]
    print(f"after cloning: wp {float(R0[1][0]):.2f} col {float(R0[2][0]):.2f}; last five ES iterations: "
          f"wp {h[-5:, 2].mean():.2f} col {h[-5:, 3].mean():.2f}")
    for k, o in ev.items():
        print(f"{k:17s} coll {int(o['collided'].sum())} minsep {o['minsep'].mean():.2f} closest {o['minsep'].min():.2f} "
              f"wp {o['wp'].mean():.2f} oracle {o['oracle'].mean():.2e} cert {o['cert'].mean():.4f} slack {o['cert_s'].mean():.4f}")
    bins = np.arange(0.0, 0.42, 0.05)
    for key in ("Learned+J-CBF", "Learned+Proposed"):
        tau = ev[key]["tau_t"].ravel() + 0.01; dv = ev[key]["dev_t"].ravel(); idx = np.digitize(tau, bins)
        print(key, "correction by AoI", [(round(0.5 * (bins[b - 1] + bins[b]), 3), round(float(dv[idx == b].mean()), 2))
                                         for b in range(1, len(bins)) if (idx == b).sum() > 200])


def revision():
    """Numbers of the stress test, the step-size check, the common VoSI and the further policy seeds (experiments_c.py)."""
    from scipy.stats import beta
    print("\n== Stress test (Fig. 4(c)) ==")
    cal = L("calib")
    for m in sorted({k[0] for k in cal}):
        p = cal[(m, "Proposed")]
        k, n = int(p["failed"].sum()), p["failed"].size
        lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0; hi = beta.ppf(0.975, k + 1, n - k)
        line = (f"m={m}: Proposed fail {k}/{n} = {100 * k / n:.2f}% (CP {100 * lo:.2f}-{100 * hi:.2f}%), coll {int(p['collided'].sum())}, "
                f"cert {p['cert'].mean():.2f} (slack share {p['cert_s'].mean() / p['cert'].mean():.0%}), B0 {p['B0']:.3f}")
        for c in ("J-CBF", "D-CBF"):
            o = cal[(m, c)]
            line += f" | {c} fail {100 * o['failed'].mean():.2f}% coll {100 * o['collided'].mean():.2f}%"
        print(line)
    print("\n== Control step (Section 5.2) ==")
    dt = L("dt")
    for k in sorted(dt, key=lambda k: (k[1], -k[0])):
        o = dt[k]; ci = lambda a: 1.96 * np.std(a, ddof=1) / np.sqrt(len(a))
        print(f"{k}: cert {o['cert'].mean():.4f}+-{ci(o['cert']):.4f} slack {o['cert_s'].mean():.4f} "
              f"oracle {o['oracle'].mean():.2e} wp {o['wp'].mean():.2f}")
    print("\n== Common VoSI (Section 5.6) ==")
    for k, o in L("cvosi").items():
        print(f"{k}: requests per link and second {o['req_rate'].mean():.2f} (share of slots {o['req_rate'].mean() / 19.95:.0%}), "
              f"cert {o['cert'].mean():.4f}, wp {o['wp'].mean():.2f}")
    print("\n== Further policy seeds (Section 5.6) ==")
    for sd, r in sorted(L("ai_seeds").items()):
        U, J, Pp = r["Learned"], r["Learned+J-CBF"], r["Learned+Proposed"]
        print(f"seed {sd}: collisions {int(U['collided'].sum())}/{int(J['collided'].sum())}/{int(Pp['collided'].sum())} "
              f"oracle J/P {J['oracle'].mean() / Pp['oracle'].mean():.0f}, wp P/J {Pp['wp'].mean() / J['wp'].mean():.0%}, "
              f"cert {Pp['cert'].mean():.3f}, slack {Pp['cert_s'].mean():.3f}, infeasible {Pp['infeas']:.1%}")


def timing():
    import time
    rng = np.random.default_rng(0)
    for K in (6, 31):
        Pn = 20000; A = rng.standard_normal((Pn, K, 2)); b = rng.standard_normal((Pn, K)) - 1.0
        un = rng.uniform(-2.5, 2.5, (Pn, 2)); ts = []
        for _ in range(3):
            t0 = time.perf_counter(); ss.qp_solve(un, A, b, 2.5); ts.append(time.perf_counter() - t0)
        print(f"QP with {K} rows: {min(ts) / Pn * 1e6:.1f} us per QP (vectorized over {Pn})")


if __name__ == "__main__":
    for f in (setup, validation, encounters, sweeps, acquisition, mismatch_scal, higher_order, learned):
        f()
    learned("ai_train_s25", "ai_eval_s25")
    revision()
    if "--timing" in sys.argv:
        timing()
