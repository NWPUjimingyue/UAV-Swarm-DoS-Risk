"""Experiments added in the revision (Sections 5.2, 5.6 and 5.9).

  calib    online bound against observed failures in jammed head-on encounters of two UAVs (Fig. 4(c))
  dt       S3 with N = 8 at control steps of 10, 5 and 2.5 ms (sample-and-hold check, Section 5.2)
  cvosi    common-information VoSI, a special case of the per-vehicle rules of Lemma 1(ii), against per-link VoSI
           (not quoted in the manuscript; Section 5.6 reports the per-vehicle VoSI of experiments_g.py)
  seeds    four further policies trained with seeds 102-105 and evaluated as in Fig. S3

Usage: python experiments_c.py [calib] [dt] [cvosi] [seeds]   (no argument: all four)
Writes simdata/calib.pkl, dt.pkl, cvosi.pkl and ai_seeds.pkl.
"""
import os, sys, time, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex, learnpol as lp, train_policy as tp

P = lambda s: print(s, flush=True)
OUT = os.path.join(HERE, "simdata")


def _save(name, obj):
    pickle.dump(obj, open(os.path.join(OUT, name + ".pkl"), "wb"))


# ----------------------------------------------------------------------------- online bound against observed failures
def head_on(pr, B, vc=1.0):
    """Two UAVs on the x axis, closing at vc, with look-ahead distance phi(0) = 0, i.e., B(x(0)) = exp(-gamma m)."""
    r0 = pr.d + pr.kap * vc
    p0 = np.zeros((B, 2, 2)); p0[:, 0, 0] = -r0 / 2; p0[:, 1, 0] = r0 / 2
    v0 = np.zeros((B, 2, 2)); v0[:, 0, 0] = vc / 2; v0[:, 1, 0] = -vc / 2
    return p0, v0


def push_together(pr):
    """Adversarial planner: full input towards the predicted position of the other UAV."""
    def nom(p, v, g, ph, vh, t):
        d = ph[:, [0, 1], [1, 0]] - p
        d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        return np.clip(pr.ub * d * np.sqrt(2), -pr.ub, pr.ub)
    return nom


def run_calib(log=P, B=4000, seed=81, T=5.0):
    res = {}
    for m in [0.1, 0.2, 0.3, 0.4]:
        pr = ss.P(m=m, TJ=0.3); mg = ss.Margins(pr)
        p0, v0 = head_on(pr, B)
        for name, ctrl, acq, par in [("Proposed", "Proposed", "every", None), ("J-CBF", "J-CBF", "every", None),
                                     ("D-CBF", "D-CBF", "every", None)]:
            rng = np.random.default_rng(seed)
            prr = pr if acq == "every" else ss.P(m=m, TJ=0.3, H=0.4)
            jam = ss.jam_schedule(np.random.default_rng(seed + 1), B, T, pr.TJ, gap=(0.05, 0.6))
            t0 = time.time()
            o = ss.simulate(ctrl, prr, B=B, N=2, T=T, rng=rng, p0=p0, v0=v0, goals0=np.zeros((B, 2, 2)), mg=mg,
                            nominal=push_together(pr), acq=acq, acq_par=par, scenario="none", jam=jam)
            o = ex.summary(o); o["B0"] = float(np.exp(-pr.gam * pr.m)); res[(m, name)] = o
            log(f"calib m={m} {name:14s} {time.time()-t0:3.0f}s fail={o['failed'].sum():4d} coll={o['collided'].sum():3d} "
                f"cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} oracle={o['oracle'].mean():.4f} "
                f"B0={o['B0']:.4f} infeas={o['infeas']:.3f}")
    _save("calib", res)
    return res


# ----------------------------------------------------------------------------- control step (sample-and-hold)
def run_dt(log=P, B=100, seed=5):
    res = {}
    for dt in [0.01, 0.005, 0.0025]:
        pr = ss.P(TJ=0.3, lam=0.5, dt=dt); mg = ss.Margins(pr)
        for ctrl in ["J-CBF", "Proposed"]:
            rng = np.random.default_rng(seed)
            t0 = time.time()
            o = ex.summary(ss.simulate(ctrl, pr, B=B, N=8, T=20.0, rng=rng, half=6.0, mg=mg))
            res[(dt, ctrl)] = o
            log(f"dt={dt} {ctrl:9s} {time.time()-t0:4.0f}s fail={o['failed'].sum()} oracle={o['oracle'].mean():.2e} "
                f"cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} wp={o['wp'].mean():.2f} "
                f"minsep={o['minsep'].mean():.2f} infeas={o['infeas']:.3f}")
    _save("dt", res)
    return res


# ----------------------------------------------------------------------------- common-information VoSI
def run_cvosi(log=P, B=40, seed=41):
    """Common-information VoSI (special case of Lemma 1(ii)) against per-link VoSI and every-slot acquisition, in the arena of Fig. S2
    (half-width 6 m) and in an arena four times as large (half-width 12 m)."""
    res = {}
    for half in [6.0, 12.0]:
        for acq, par in [("every", None), ("vosi", dict(eta=0.01, H=0.4)), ("cvosi", dict(eta=0.01, H=0.4))]:
            pr = ss.P(TJ=0.3, H=0.05 if acq == "every" else 0.4); mg = ss.Margins(pr)
            rng = np.random.default_rng(seed)
            t0 = time.time()
            o = ex.summary(ss.simulate("Proposed", pr, B=B, N=8, T=20.0, rng=rng, half=half, acq=acq, acq_par=par, mg=mg))
            res[(half, acq)] = o
            log(f"half={half} {acq:6s} {time.time()-t0:4.0f}s req={o['req_rate'].mean():.2f} wp={o['wp'].mean():.2f} "
                f"cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} fail={o['failed'].sum()}")
    _save("cvosi", res)
    return res


# ----------------------------------------------------------------------------- further policy seeds
def run_seeds(log=P, seeds=(102, 103, 104, 105)):
    res = {}
    for sd in seeds:
        tr = tp.train(1.5, log=lambda s: None, seed=sd)
        pr = ss.P(TJ=0.3, lam=0.5); mg = ss.Margins(pr)
        nom = lp.make_nominal(tr["theta"], pr.ub)
        res[sd] = dict(hist=tr["hist"])
        for name, ctrl in [("Learned", "Nominal"), ("Learned+J-CBF", "J-CBF"), ("Learned+Proposed", "Proposed")]:
            r = np.random.default_rng(2024)
            o = ex.summary(ss.simulate(ctrl, pr, B=100, N=8, T=20.0, rng=r, half=6.0, mg=mg, nominal=nom))
            res[sd][name] = o
            log(f"seed {sd} {name:17s} coll={o['collided'].sum():3d} minsep={o['minsep'].mean():.2f} wp={o['wp'].mean():.2f} "
                f"oracle={o['oracle'].mean():.2e} cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} "
                f"infeas={o['infeas']:.3f}")
        _save("ai_seeds", res)
    return res


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["calib", "dt", "cvosi", "seeds"]
    for j in jobs:
        dict(calib=run_calib, dt=run_dt, cvosi=run_cvosi, seeds=run_seeds)[j]()
