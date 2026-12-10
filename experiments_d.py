"""Experiments of the revision that benchmark the proposed controller in the style of an ablation and sensitivity study.

    python experiments_d.py [ablation] [sensitivity] [timing] [stats]

ablation     S3 with N = 8, 100 runs, seed 2024 (the seed of simdata/s3_n8.pkl, so the runs are paired with those of
             Table 3): Proposed without the look-ahead margin, without the direction margin, without the jump cost,
             and Proposed with min{Phi, Phi_J}.                                  -> simdata/ablation.pkl
sensitivity  the same runs for Proposed with one design parameter changed at a time (gamma, kappa, L, c); the
             true-state bound is evaluated with the reference parameters of Table 2, so that all designs are judged by the same
             bound on the failure probability (Table S1).                        -> simdata/sensitivity.pkl
timing       time per UAV and control step of the rows (prediction, margins) and of the exact QP with K = 7 rows, for
             every controller, vectorized over 4000 UAV steps.                   -> simdata/timing.pkl
stats        paired tests (Wilcoxon signed-rank, Holm correction) of Proposed against every baseline in S3 with N = 8,
             and Friedman tests with Nemenyi critical differences over the twelve settings of Fig. 6
                                                                                 -> simdata/stats.pkl
"""
import os, sys, pickle, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex

P = lambda s: print(s, flush=True)
SEED, B, N, T, HALF = 2024, 100, 8, 20.0, 6.0


def _line(tag, o):
    return (f"{tag:28s} fail={int(o['failed'].sum())} coll={int(o['collided'].sum())} minsep={o['minsep'].mean():.2f} "
            f"(min {o['minsep'].min():.2f}) wp={o['wp'].mean():.2f} oracle={o['oracle'].mean():.2e} "
            f"cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} infeas={o['infeas']:.3f}")


def run_ablation():
    pr = ss.P(); res = {}
    for name, mg in [("Proposed w/o eps_phi", ss.Margins(pr)), ("Proposed w/o eps_n", ss.Margins(pr)),
                     ("Proposed w/o jumps", ss.Margins(pr)), ("Proposed", ss.Margins(pr, use_phiJ=True))]:
        tag = name if name != "Proposed" else "Proposed min{Phi,Phi_J}"
        t0 = time.time()
        o = ss.simulate(name, pr, B=B, N=N, T=T, rng=np.random.default_rng(SEED), half=HALF, mg=mg)
        res[tag] = ex.summary(o)
        P(_line(tag, o) + f"  [{time.time() - t0:.0f} s]")
    pickle.dump(res, open(os.path.join(HERE, "simdata", "ablation.pkl"), "wb"))


SENS = [("gam", [6.0, 10.0, 12.0]), ("kap", [0.2, 0.4]), ("L", [4, 16]), ("c", [2e-6, 2e-4])]


def run_sensitivity():
    ref = ss.P(); res = {}
    for key, vals in SENS:
        for val in vals:
            pr = ss.P(**{key: val}); mg = ss.Margins(pr)
            t0 = time.time()
            o = ss.simulate("Proposed", pr, B=B, N=N, T=T, rng=np.random.default_rng(SEED), half=HALF, mg=mg, oracle_pr=ref)
            res[(key, val)] = ex.summary(o)
            P(_line(f"Proposed {key}={val:g}", o) + f"  [{time.time() - t0:.0f} s]")
    pickle.dump(res, open(os.path.join(HERE, "simdata", "sensitivity.pkl"), "wb"))


def run_timing(reps=5):
    pr = ss.P(); mgs = {"Phi": ss.Margins(pr)}
    rng = np.random.default_rng(7)
    Bt, Nt = 500, 8
    p = rng.uniform(-6, 6, (Bt, Nt, 2)); v = rng.normal(0, 0.8, (Bt, Nt, 2))
    ph = np.broadcast_to(p[:, None], (Bt, Nt, Nt, 2)) + rng.normal(0, 0.1, (Bt, Nt, Nt, 2))
    vh = np.broadcast_to(v[:, None], (Bt, Nt, Nt, 2)) + rng.normal(0, 0.1, (Bt, Nt, Nt, 2))
    tau = rng.choice(np.arange(0, 0.41, pr.dt), (Bt, Nt, Nt))
    mask = np.broadcast_to(~np.eye(Nt, dtype=bool), (Bt, Nt, Nt)).copy()
    un = rng.uniform(-pr.ub, pr.ub, (Bt, Nt, 2))
    res = {}
    for name in ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]:
        ctrl = ss.CTRL[name]; mg = mgs["Phi"]
        tr, tq = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            R_ = ss.rows(pr, mg, ctrl, p, v, ph, vh, tau, pr.H + pr.TJ + pr.Delta, mask)
            t1 = time.perf_counter()
            ss.qp_solve(un.reshape(-1, 2), R_["A"].reshape(Bt * Nt, Nt, 2), R_["b"].reshape(Bt * Nt, Nt), pr.ub)
            t2 = time.perf_counter()
            tr.append(t1 - t0); tq.append(t2 - t1)
        res[name] = dict(rows_us=min(tr) / (Bt * Nt) * 1e6, qp_us=min(tq) / (Bt * Nt) * 1e6)
        P(f"timing {name:9s} rows {res[name]['rows_us']:.1f} us, QP {res[name]['qp_us']:.1f} us per UAV and step")
    pickle.dump(res, open(os.path.join(HERE, "simdata", "timing.pkl"), "wb"))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def run_stats():
    from scipy.stats import wilcoxon, friedmanchisquare, rankdata
    s3 = pickle.load(open(os.path.join(HERE, "simdata", "s3_n8.pkl"), "rb"))
    base = ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF"]
    out = {"paired": {}}
    for metric, alt in [("oracle", "less"), ("minsep", "greater")]:
        ps = [wilcoxon(s3["Proposed"][metric], s3[b][metric], alternative=alt).pvalue for b in base]
        adj = holm(ps)
        for b, p_, a_ in zip(base, ps, adj):
            out["paired"][(metric, b)] = (p_, a_)
            P(f"Wilcoxon Proposed vs {b:8s} {metric:6s} ({alt}): p = {p_:.2e}, Holm {a_:.2e}")
    sw = pickle.load(open(os.path.join(HERE, "simdata", "sweeps.pkl"), "rb"))
    keys = sorted({k[:2] for k in sw if isinstance(k, tuple) and len(k) == 3})
    ctrls = ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]
    settings = [k for k in keys if all((k[0], k[1], c) in sw for c in ctrls)]
    # the common setting (T_J = 0.3 s, lambda = 0.5 1/s) appears in both sweeps; keep it once
    uniq, seen = [], set()
    for k in settings:
        o = sw[(k[0], k[1], "Proposed")]["oracle"]
        sig = round(float(np.mean(o)), 12)
        if sig in seen:
            continue
        seen.add(sig); uniq.append(k)
    nset, kc = len(uniq), len(ctrls)
    qa = {5: 2.728}[kc]
    cd = qa * np.sqrt(kc * (kc + 1) / (6 * nset))
    out["friedman"] = {"settings": uniq, "cd": cd}
    for metric, sign in [("oracle", 1), ("wp", -1)]:
        M = np.array([[sign * np.mean(sw[(k[0], k[1], c)][metric]) for c in ctrls] for k in uniq])
        R = np.array([rankdata(r) for r in M])
        stat = friedmanchisquare(*M.T)
        out["friedman"][metric] = dict(avg_rank=dict(zip(ctrls, R.mean(0))), chi2=stat.statistic, p=stat.pvalue)
        P(f"Friedman {metric}: chi2 = {stat.statistic:.2f}, p = {stat.pvalue:.2e}; average ranks "
          + ", ".join(f"{c} {r:.2f}" for c, r in zip(ctrls, R.mean(0))) + f"; CD = {cd:.2f} over {nset} settings")
    pickle.dump(out, open(os.path.join(HERE, "simdata", "stats.pkl"), "wb"))


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "simdata"), exist_ok=True)
    args = sys.argv[1:] or ["ablation", "sensitivity", "timing", "stats"]
    for a in args:
        {"ablation": run_ablation, "sensitivity": run_sensitivity, "timing": run_timing, "stats": run_stats}[a]()
