"""Experiments added in the ninth revision round.

  orca     ORCA with the buffer of the barrier controllers (R = d = 1.0 m) and with the radius 2.5 m chosen on the
           tuning seed 7 (orca_tune.py), alone and as the nominal planner of Proposed; S3 with N = 8, seed 2024,
           100 runs of 20 s, paired with simdata/s3_n8.pkl                                    -> simdata/orca.pkl
  stats    paired Wilcoxon signed-rank tests against Proposed with Holm correction, and Friedman tests with the
           Nemenyi critical difference over the 100 independent runs (blocks)                  -> simdata/stats_e.pkl
  scal     scalability study of Section 5.6 with the violations of the omitted rows recorded as slacks
           (online bound of Proposed for N = 4 to 32, K = 6)                                    -> simdata/scal_cert.pkl

Usage: python experiments_e.py [orca] [stats] [scal]   (no argument: all three)
"""
import os, sys, time, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex
from orca_shield_test import orca_nominal

P = lambda s: print(s, flush=True)
SEED, B, N, T, HALF = 2024, 100, 8, 20.0, 6.0
L = lambda n: pickle.load(open(os.path.join(HERE, "simdata", n + ".pkl"), "rb"))
_save = lambda n, o: pickle.dump(o, open(os.path.join(HERE, "simdata", n + ".pkl"), "wb"))


def _line(tag, o):
    return (f"{tag:16s} coll={o['collided'].sum():3d} fail={o['failed'].sum():3d} minsep={o['minsep'].mean():.2f} "
            f"(min {o['minsep'].min():.2f}) wp={o['wp'].mean():.2f} oracle={o['oracle'].mean():.2e} "
            f"cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} infeas={o['infeas']:.3f}")


def run_orca():
    pr = ss.P(); mg = ss.Margins(pr); res = {}
    for tag, name, R in [("ORCA-1.0", "Nominal", 1.0), ("ORCA-2.5", "Nominal", 2.5),
                         ("ORCA-1.0+Proposed", "Proposed", 1.0), ("ORCA-2.5+Proposed", "Proposed", 2.5)]:
        t0 = time.time()
        o = ss.simulate(name, pr, B=B, N=N, T=T, rng=np.random.default_rng(SEED), half=HALF,
                        mg=mg if name == "Proposed" else None, nominal=orca_nominal(pr, R))
        res[tag] = ex.summary(o)
        P(_line(tag, o) + f"  [{time.time() - t0:.0f} s]")
    _save("orca", res)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


# upper 5% quantiles of the studentized range divided by sqrt(2) (Demsar, 2006, Table 5a)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def run_stats():
    from scipy.stats import wilcoxon, friedmanchisquare, rankdata
    s3, ab, oc = L("s3_n8"), L("ablation"), L("orca")
    allc = {**{k: s3[k] for k in ["Nominal", "D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]},
            **{k: ab[k] for k in ["Proposed w/o eps_phi", "Proposed w/o eps_n", "Proposed w/o jumps"]}, **oc}
    out = {"paired": {}}
    others = [k for k in allc if k != "Proposed"]
    ps = [wilcoxon(allc[k]["oracle"], allc["Proposed"]["oracle"]).pvalue for k in others]
    for k, p_, a_ in zip(others, ps, holm(ps)):
        out["paired"][k] = (p_, a_)
        P(f"Wilcoxon oracle {k:20s} vs Proposed: p = {p_:.2e}, Holm {a_:.2e}")
    ctrls = ["D-CBF", "S-CBF", "J-CBF", "ORCA-1.0", "ORCA-2.5", "WC-RCBF", "Proposed", "ORCA-2.5+Proposed"]
    k_ = len(ctrls); nb = len(allc["Proposed"]["oracle"])
    cd = Q05[k_] * np.sqrt(k_ * (k_ + 1) / (6 * nb))
    out["friedman"] = {"ctrls": ctrls, "cd": cd, "blocks": nb}
    for metric, sign in [("oracle", 1), ("wp", -1)]:
        M = np.array([sign * np.asarray(allc[c][metric]) for c in ctrls]).T      # (runs, controllers)
        R = np.array([rankdata(r) for r in M])
        st = friedmanchisquare(*M.T)
        out["friedman"][metric] = dict(avg_rank=dict(zip(ctrls, R.mean(0))), chi2=st.statistic, p=st.pvalue)
        P(f"Friedman {metric}: chi2 = {st.statistic:.1f}, p = {st.pvalue:.2e}, CD = {cd:.2f} over {nb} runs; ranks "
          + ", ".join(f"{c} {r:.2f}" for c, r in zip(ctrls, R.mean(0))))
    _save("stats_e", out)


def run_scal(Bs=40, seed=31):
    pr = ss.P(); mg = ss.Margins(pr); res = {}
    for n in [4, 8, 16, 32]:
        t0 = time.time()
        o = ss.simulate("Proposed", pr, B=Bs, N=n, T=10.0, rng=np.random.default_rng(seed), half=5.0 * np.sqrt(n / 4),
                        K=min(6, n - 1), mg=mg, slack_all=True)
        res[n] = ex.summary(o)
        P(f"N={n:2d} " + _line("Proposed", o) + f" a priori={o['cert_init'].mean() + o['cert_cd'].mean():.4f} [{time.time() - t0:.0f} s]")
    _save("scal_cert", res)


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "simdata"), exist_ok=True)
    for a in sys.argv[1:] or ["orca", "stats", "scal"]:
        dict(orca=run_orca, stats=run_stats, scal=run_scal)[a]()
