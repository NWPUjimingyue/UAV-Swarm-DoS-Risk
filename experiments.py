"""Experiments of Section 5 with the re-implemented simulator; each function saves a pickle in simdata/."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import pickle, time, itertools
import numpy as np
import swarmsim as ss

OUT = os.path.join(HERE, "simdata", "")
CTRLS = ["D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]


def _save(name, obj):
    pickle.dump(obj, open(OUT + name + ".pkl", "wb"))


def summary(o):
    return {k: v for k, v in o.items() if k not in ("rec",)}


def run_sweeps(log=print, B=200, seed=11):
    res = {}
    settings = [("TJ", x, dict(TJ=x, lam=0.5)) for x in [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]] + \
               [("lam", x, dict(TJ=0.3, lam=x)) for x in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]]
    for kind, x, kw in settings:
        pr = ss.P(**kw); mg = ss.Margins(pr)
        mgJ = ss.Margins(pr, use_phiJ=True)
        for c in CTRLS + (["WC-RCBF/J", "Proposed/J"] if kind == "TJ" and x >= 0.3 else []):
            t0 = time.time()
            name = c.split("/")[0]
            rng = np.random.default_rng(seed)
            o = ss.simulate(name, pr, B=B, N=4, T=20.0, rng=rng, half=5.0, mg=mgJ if c.endswith("/J") else mg)
            res[(kind, x, c)] = summary(o)
            log(f"{kind}={x} {c:11s} {time.time()-t0:4.0f}s fail={o['failed'].sum()} p1={np.percentile(o['minsep'],1):.2f} "
                f"oracle={o['oracle'].mean():.2e} wp={o['wp'].mean():.2f} cert={o['cert'].mean():.4f}")
        _save("sweeps", res)
    return res


def run_mismatch(log=print, B=200, seed=21):
    res = {}
    for kind, vals in [("lam_hat", [0.0, 0.25, 0.5, 1.0, 1.5]), ("sJ_hat", [0.15, 0.225, 0.3, 0.375, 0.45])]:
        for x in vals:
            pr = ss.P(TJ=0.3, lam=0.5, sJ=0.3, **{kind: x}); mg = ss.Margins(pr)
            rng = np.random.default_rng(seed)
            o = ss.simulate("Proposed", pr, B=B, N=4, T=20.0, rng=rng, half=5.0, mg=mg)
            res[(kind, x)] = summary(o)
            log(f"{kind}={x} cert={o['cert'].mean():.4f} oracle={o['oracle'].mean():.2e} fail={o['failed'].sum()} wp={o['wp'].mean():.2f}")
    _save("mismatch", res)
    return res


def run_scal(log=print, B=40, seed=31):
    res = {}
    pr = ss.P(); mg = ss.Margins(pr)
    for N in [4, 8, 16, 32]:
        half = 5.0 * np.sqrt(N / 4)
        for c in ["D-CBF", "Proposed"]:
            rng = np.random.default_rng(seed)
            t0 = time.time()
            o = ss.simulate(c, pr, B=B, N=N, T=10.0, rng=rng, half=half, K=min(6, N - 1), mg=mg)
            el = time.time() - t0
            o = summary(o); o["us_per_uav_step"] = el / (B * N * 1000) * 1e6
            res[(N, c)] = o
            log(f"N={N} {c} minsep={o['minsep'].mean():.2f} fail={o['failed'].sum()} wp={o['wp'].mean():.2f} us={o['us_per_uav_step']:.1f}")
    _save("scal", res)
    return res


def run_comm(log=print, B=40, seed=41):
    res = {}
    rules = [("every", None)] + [("vosi", dict(eta=e, H=0.4)) for e in [0.005, 0.01, 0.02, 0.04]] + \
            [("periodic", dict(period=x, H=0.4)) for x in [0.1, 0.15, 0.2, 0.3]] + \
            [("random", dict(prob=x, H=0.4)) for x in [0.2, 0.4, 0.6]] + \
            [("proximity", dict(thr=x, H=0.4)) for x in [3.0, 4.0, 5.0]]
    for rule, par in rules:
        pr = ss.P(TJ=0.3, H=0.05 if rule == "every" else 0.4); mg = ss.Margins(pr)
        rng = np.random.default_rng(seed)
        t0 = time.time()
        o = ss.simulate("Proposed", pr, B=B, N=8, T=20.0, rng=rng, half=6.0, acq=rule, acq_par=par, mg=mg)
        key = (rule, None if par is None else list(par.values())[0])
        res[key] = summary(o)
        log(f"{key} {time.time()-t0:4.0f}s req={o['req_rate'].mean():.2f} wp={o['wp'].mean():.2f} risk={o['cert'].mean():.4f} "
            f"dev={o['dev'].mean():.2f} fail={o['failed'].sum()}")
    _save("comm", res)
    return res


# ----------------------------------------------------------------------------- higher-order conflicts
def _feasible(A, b, ub):
    """Feasibility of {A u >= b} within the box (A rows nonzero)."""
    G = np.concatenate([A, np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)])
    h = np.concatenate([b, np.full(4, -ub)])
    pts = [np.array([[ub, ub], [ub, -ub], [-ub, ub], [-ub, -ub]], float)]
    for i, j in itertools.combinations(range(len(G)), 2):
        det = G[i, 0] * G[j, 1] - G[i, 1] * G[j, 0]
        if abs(det) > 1e-12:
            x = (h[i] * G[j, 1] - G[i, 1] * h[j]) / det; y = (G[i, 0] * h[j] - h[i] * G[j, 0]) / det
            pts.append(np.array([[x, y]]))
    P = np.concatenate(pts)
    return bool(np.any(np.all(P @ G.T >= h - 1e-9, 1)))


def _halfplanes_meet(A, b):
    """Do the half-planes A u >= b have a common point in R^2 (no box)? Farkas via the barycentric test for 3 rows."""
    big = 1e6
    return _feasible(A, b, big)


class HOHook:
    def __init__(self, pr):
        self.pr = pr; self.rec = []; self.examples = []

    def __call__(self, idx, R, p, ph, v, tau_m, jam_now, B, N):
        pr = self.pr
        A = R["A"].reshape(B * N, N, 2); b = R["b"].reshape(B * N, N); act = R["act"].reshape(B * N, N)
        phf = ph.reshape(B * N, N, 2); pf = p.reshape(B * N, 2)
        tauf = tau_m.reshape(B * N, N)
        for q in idx:
            rows_ = np.where(act[q])[0]
            if len(rows_) == 0:
                continue
            found = None
            for order in (1, 2, 3):
                for S in itertools.combinations(rows_, order):
                    S = list(S)
                    if not _feasible(A[q, S], b[q, S], pr.ub):
                        found = S; break
                if found is not None:
                    break
            if found is None:
                continue
            S = found; order = len(S)
            boxfree = (not _halfplanes_meet(A[q, S], b[q, S])) if order >= 2 else False
            gap = np.nan
            if order == 3:
                ang = np.sort(np.arctan2(*(phf[q, S] - pf[q]).T[::-1]))
                gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
                gap = np.degrees(gaps.max())
                if len(self.examples) < 8:
                    bb, ii = q // N, q % N
                    self.examples.append(dict(p=p[bb].copy(), ph=ph[bb, ii].copy(), v=v[bb].copy(), i=ii, S=list(S),
                                              jam=bool(jam_now[bb]), tau=float(tauf[q, S].max())))
            self.rec.append((q // N, order, bool(jam_now[q // N]), float(tauf[q, S].max()), boxfree, gap))


class EncounterHook:
    def __init__(self, pr, N, mg, every=10):
        self.pr = pr; self.N = N; self.mg = mg; self.every = every
        self.e = []; self.t = []
        self.tau_bar = pr.H + pr.TJ + pr.Delta

    def __call__(self, k, p, v, u, un, tau_m, jam_now):
        if k % self.every:
            return
        pr = self.pr; N = self.N
        r = p[:, :, None] - p[:, None, :]
        dist = np.linalg.norm(r, axis=-1) + np.eye(N) * 1e9
        n = r / dist[..., None]; w = v[:, :, None] - v[:, None, :]
        phi = dist - pr.d + pr.kap * np.sum(n * w, -1)
        alpha = pr.gam * (1 + 2 * pr.kap * np.linalg.norm(w, axis=-1) / dist)
        eb = self.mg.logPhi(alpha, np.full(dist.shape, self.tau_bar)) / pr.gam
        eng = pr.Lam() - pr.c / pr.gam * np.exp(np.minimum(pr.gam * (phi - eb + pr.m), 700)) > 0
        eng &= ~np.eye(N, dtype=bool)
        E = eng.astype(float)
        edges = E.sum((1, 2)) / 2
        tri = np.einsum("bij,bjk,bki->b", E, E, E) / 6
        self.e.append(edges); self.t.append(tri)


def run_ho(log=print, B=40, seed=51):
    res = {}
    pr = ss.P(TJ=0.3); mg = ss.Margins(pr)
    for N in [4, 6, 8, 10, 12]:
        rng = np.random.default_rng(seed)
        hh = HOHook(pr); eh = EncounterHook(pr, N, mg)
        t0 = time.time()
        o = ss.simulate("Proposed", pr, B=B, N=N, T=20.0, rng=rng, half=6.0, mg=mg, ho_hook=hh, step_hook=eh)
        o = summary(o); o["conf"] = np.array(hh.rec, dtype=float) if hh.rec else np.zeros((0, 6)); o["examples"] = hh.examples
        o["edges"] = np.mean(eh.e); o["tri"] = np.mean(eh.t)
        res[N] = o
        cf = o["conf"]
        log(f"N={N} {time.time()-t0:4.0f}s infeas={o['infeas']:.3f} conflicts={len(cf)} orders="
            f"{[int((cf[:,1]==k).sum()) for k in (1,2,3)]} edges={o['edges']:.2f} tri={o['tri']:.2f} wp={o['wp'].mean():.2f} "
            f"slack={o['cert_s'].mean():.4f} fail={o['failed'].sum()}")
        _save("ho", res)
    return res


def run_s1(log=print, seed=61):
    """Two UAVs head-on, lateral offset 0.6 m; UAV 2 swerves towards UAV 1 at 4.1 s while the channel is jammed."""
    pr = ss.P(TJ=0.3); mg = ss.Margins(pr)
    res = {}
    jam = [[(float(k), k + 0.3) for k in range(1, 14)]]
    for c in ["D-CBF", "J-CBF", "Proposed"]:
        rng = np.random.default_rng(seed)
        p0 = np.array([[[-8.0, 0.0], [8.0, 0.6]]]); g0 = np.array([[[30.0, 0.0], [-30.0, 0.6]]])
        def nom(p, v, g, ph, vh, t):
            u = ss.nominal_pd(p, v, g, pr)
            if 4.1 <= t < 4.5:
                u[:, 1, 1] = -pr.ub
            return u
        o = ss.simulate(c, pr, B=1, N=2, T=14.0, rng=rng, scenario="S1", mg=mg, p0=p0, goals0=g0, jam=jam,
                        nominal=nom, record=True)
        res[c] = o
        log(f"S1 {c} minsep={o['minsep'][0]:.2f} oracle={o['oracle'][0]:.2e} cert={o['cert'][0]:.2e} slack={o['cert_s'][0]:.2e}")
    _save("s1", res)
    return res


def run_s2(log=print, seed=71, B=1):
    pr = ss.P(TJ=0.3, lam=1.5); mg = ss.Margins(pr)
    ang = np.arange(8) * 2 * np.pi / 8
    p0 = (9.0 * np.stack([np.cos(ang), np.sin(ang)], -1))[None].repeat(B, 0)
    g0 = -p0
    res = {}
    for c in ["Nominal", "D-CBF", "J-CBF", "Proposed"]:
        rng = np.random.default_rng(seed)
        o = ss.simulate(c, pr, B=B, N=8, T=30.0, rng=rng, scenario="S2", mg=mg, p0=p0, goals0=g0, record=True,
                        bias_deg=35.0)
        res[c] = o
        log(f"S2 {c} minsep={o['minsep'].min():.2f} coll={o['collided'].sum()}")
    _save("s2", res)
    return res
