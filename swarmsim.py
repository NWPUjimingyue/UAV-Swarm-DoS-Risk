"""Vectorized re-implementation of the AoI-aware safety layer and its baselines.

Model (Section 2): planar double integrators driven by Brownian motion and compound Poisson jumps with
isotropic Gaussian marks; channel-wide DoS jammer with interval lengths U[T_J/2, T_J] and gaps U[0.3, 1.5] s;
slotted acquisition; constant-velocity prediction from the last received state.
Controllers (Section 5.1): Nominal, D-CBF, S-CBF, J-CBF, WC-RCBF and Proposed, all with the look-ahead
barrier, the bracket split, the predictor and an exact two-dimensional QP solver (Algorithm 1).
B independent runs are simulated in parallel.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
from scipy.special import erfi

# ----------------------------------------------------------------------------- parameters
DEF = dict(sig=0.15, lam=0.5, sJ=0.3, ub=2.5, kap=0.3, gam=8.0, c=2e-5, dmin=0.6, m=0.4, L=8,
           dt=0.01, Delta=0.05, H=0.05, TJ=0.3, vmax=1.5, kp=1.0, kd=2.0)


class P:
    def __init__(self, **kw):
        d = dict(DEF); d.update(kw)
        self.__dict__.update(d)
        # design law used by the controller (defaults to the true law)
        self.lam_hat = d.get("lam_hat", self.lam)
        self.sJ_hat = d.get("sJ_hat", self.sJ)
        self.um = np.sqrt(2) * self.ub
        self.d = self.dmin + self.m
        self.cL = np.cos(np.pi / self.L)
        self.slot = int(round(self.Delta / self.dt))

    def Lam(self, lam=None, sJ=None):
        lam = self.lam_hat if lam is None else lam
        sJ = self.sJ_hat if sJ is None else sJ
        g, k, s = self.gam, self.kap, self.sig
        return g * k**2 * s**2 + 2 * lam * (np.exp(sJ**2 * (g * k)**2 / 2) - 1) / g


# ----------------------------------------------------------------------------- moment bounds
def psi(th, pr):
    return 0.5 * pr.sig**2 * th**2 + pr.lam_hat * (np.exp(np.minimum(pr.sJ_hat**2 * th**2 / 2, 700)) - 1)


def Psi(th, t, pr):
    th = np.maximum(th, 1e-9)
    x = np.minimum(th * pr.sJ_hat * t / np.sqrt(2), 26.0)
    with np.errstate(over="ignore", invalid="ignore"):
        jt = np.sqrt(2 * np.pi) / (2 * th * pr.sJ_hat) * erfi(x) - t
    return pr.sig**2 * th**2 * t**3 / 6 + pr.lam_hat * jt


def logPhi(a, b, t, pr):
    cL = pr.cL
    return np.log(pr.L) + pr.um * (0.5 * a * t**2 + b * t) + 0.5 * Psi(2 * a / cL, t, pr) + 0.5 * t * psi(2 * b / cL, pr)


def logPhiJ(a, b, t, pr):
    cL, s, sJ, lam = pr.cL, pr.sig, pr.sJ_hat, pr.lam_hat
    a = np.maximum(a, 1e-9)
    brown = s**2 * ((a * t + b)**3 - b**3) / (6 * a * cL**2)
    k = sJ / (np.sqrt(2) * cL)
    with np.errstate(over="ignore", invalid="ignore"):
        jump = lam * (np.sqrt(2 * np.pi) * cL / (2 * a * sJ) * (erfi(np.minimum(k * (a * t + b), 26.0)) - erfi(k * b)) - t)
    return 2 * np.log(pr.L) + pr.um * (0.5 * a * t**2 + b * t) + brown + jump


_THETA = np.logspace(-1.5, 3.2, 1500)


def epsI_table(pr, taus, vs):
    """eps_I(tau, ell(v)) on a grid; ell = log(4 L gam (v + kap um) / c)."""
    ell = np.log(4 * pr.L * pr.gam * (vs + pr.kap * pr.um) / pr.c)
    out = np.zeros((len(taus), len(vs)))
    for i, t in enumerate(taus):
        if t <= 0:
            continue
        ps = Psi(_THETA, t, pr)
        val = (ps[None, :] + ell[:, None]) / (_THETA[None, :] * pr.cL)
        out[i] = np.nanmin(val, axis=1)
    return out


def Pbar(eps, t, pr):
    ps = Psi(_THETA, t, pr)
    return pr.L * np.exp(-np.max(_THETA * eps * pr.cL - ps))


# ----------------------------------------------------------------------------- QP
def _box_rows(Pn, ub):
    G = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], float)
    return np.broadcast_to(G, (Pn, 4, 2)), np.full((Pn, 4), -ub)


def qp_solve(unom, A, b, ub, tol=1e-9):
    """min |u-unom|^2 s.t. A_k u >= b_k (rows with A_k = 0 ignored) and |u|_inf <= ub.
    Exact by enumeration of active sets of size <= 2. Returns u, feasible flag."""
    Pn, K, _ = A.shape
    Gb, hb = _box_rows(Pn, ub)
    G = np.concatenate([A, Gb], 1); h = np.concatenate([b, hb], 1)
    M = K + 4
    nrm2 = np.sum(G**2, -1)
    valid = nrm2 > 1e-12
    cands = [unom[:, None, :]]
    lam1 = np.where(valid, (h - np.einsum("pmk,pk->pm", G, unom)) / np.where(valid, nrm2, 1), 0.0)
    cands.append(unom[:, None, :] + lam1[..., None] * G)
    I, J = np.triu_indices(M, 1)
    a1, a2 = G[:, I], G[:, J]
    det = a1[..., 0] * a2[..., 1] - a1[..., 1] * a2[..., 0]
    ok = (np.abs(det) > 1e-10) & valid[:, I] & valid[:, J]
    sd = np.where(ok, det, 1.0)
    x = (h[:, I] * a2[..., 1] - a1[..., 1] * h[:, J]) / sd
    y = (a1[..., 0] * h[:, J] - h[:, I] * a2[..., 0]) / sd
    pair = np.stack([x, y], -1)
    pair = np.where(ok[..., None], pair, np.nan)
    single = np.where(valid[..., None], cands[1], np.nan)
    C = np.concatenate([cands[0], single, pair], 1)  # (P, ncand, 2)
    lhs = np.einsum("pmk,pck->pcm", G, np.nan_to_num(C, nan=1e9))
    feas = np.all((lhs >= h[:, None, :] - 1e-7) | ~valid[:, None, :], -1) & ~np.isnan(C[..., 0])
    cost = np.sum((C - unom[:, None, :])**2, -1)
    cost = np.where(feas, cost, np.inf)
    k = np.argmin(cost, 1)
    u = C[np.arange(Pn), k]
    fe = np.isfinite(cost[np.arange(Pn), k])
    return u, fe


def slack_min(unom, A, b, w, ub):
    """Box point minimizing sum_k w_k (b_k - A_k u)^+ (vertex enumeration of the arrangement)."""
    Pn, K, _ = A.shape
    corners = np.array([[ub, ub], [ub, -ub], [-ub, ub], [-ub, -ub]], float)
    pts = [np.broadcast_to(corners, (Pn, 4, 2))]
    nz = np.sum(A**2, -1) > 1e-12
    for axis in (0, 1):
        for s in (ub, -ub):
            other = 1 - axis
            denom = np.where(np.abs(A[..., other]) > 1e-12, A[..., other], np.nan)
            val = (b - A[..., axis] * s) / denom
            p = np.empty((Pn, K, 2)); p[..., axis] = s; p[..., other] = val
            pts.append(p)
    I, J = np.triu_indices(K, 1)
    if len(I):
        a1, a2 = A[:, I], A[:, J]
        det = a1[..., 0] * a2[..., 1] - a1[..., 1] * a2[..., 0]
        sd = np.where(np.abs(det) > 1e-10, det, np.nan)
        x = (b[:, I] * a2[..., 1] - a1[..., 1] * b[:, J]) / sd
        y = (a1[..., 0] * b[:, J] - b[:, I] * a2[..., 0]) / sd
        pts.append(np.stack([x, y], -1))
    C = np.concatenate(pts, 1)
    inside = np.all(np.abs(C) <= ub + 1e-9, -1)
    C = np.clip(np.nan_to_num(C, nan=0.0), -ub, ub)
    viol = np.maximum(b[:, None, :] - np.einsum("pkd,pcd->pck", A, C), 0) * nz[:, None, :]
    obj = np.sum(w[:, None, :] * viol, -1) + 1e-9 * np.sum((C - unom[:, None, :])**2, -1)
    obj = np.where(inside, obj, np.inf)
    k = np.argmin(obj, 1)
    return C[np.arange(Pn), k]


# ----------------------------------------------------------------------------- jammer
def jam_schedule(rng, B, T, TJ, gap=(0.3, 1.5)):
    """List per run of (start, end) jamming intervals."""
    sched = []
    for _ in range(B):
        iv = []; t = rng.uniform(*gap)
        while TJ > 0 and t < T:
            ln = rng.uniform(TJ / 2, TJ); iv.append((t, t + ln)); t += ln + rng.uniform(*gap)
        sched.append(iv)
    return sched


def jammed_at(sched, t):
    return np.array([any(s <= t < e for s, e in iv) for iv in sched])


# ----------------------------------------------------------------------------- controllers
CTRL = {
    "Nominal":  dict(filter=False),
    "D-CBF":    dict(filter=True, lam_mode="none", margins=None),
    "S-CBF":    dict(filter=True, lam_mode="diff", margins=None),
    "J-CBF":    dict(filter=True, lam_mode="full", margins=None),
    "WC-RCBF":  dict(filter=True, lam_mode="full", margins="worst"),
    "Proposed": dict(filter=True, lam_mode="full", margins="actual"),
    # ablations of Proposed (Section 5.3); they carry no online bound
    "Proposed w/o eps_phi": dict(filter=True, lam_mode="full", margins="actual", zero="ephi", uncert=True),
    "Proposed w/o eps_n":   dict(filter=True, lam_mode="full", margins="actual", zero="en", uncert=True),
    "Proposed w/o jumps":   dict(filter=True, lam_mode="diff", margins="actual", uncert=True),
    # reciprocal velocity obstacles (ORCA) as a filter of the same nominal input (Section 5.3); no online bound
    "ORCA": dict(filter=True, orca=True, lam_mode="none", margins=None, tau_h=2.0),
}


def orca_rows(pr, ctrl, p, v, ph, vh, mask):
    """ORCA half-planes (van den Berg et al., 2011) of every UAV i for every neighbour j, on the predicted neighbour
    states, mapped to the acceleration plane through v_new = v_i + h u with h = kappa. Rows A u >= b as in rows()."""
    tau_h = ctrl.get("tau_h", 2.0); h = pr.kap; R = ctrl.get("R", pr.d)
    rel = ph - p[:, :, None, :]                 # p_hat_j - p_i
    relv = v[:, :, None, :] - vh                # v_i - v_hat_j
    d2 = np.maximum(np.sum(rel**2, -1), 1e-12)
    inv = 1.0 / tau_h
    w = relv - inv * rel
    wl = np.sqrt(np.maximum(np.sum(w**2, -1), 1e-24)); uw = w / wl[..., None]
    dot1 = np.sum(w * rel, -1)
    cut = (dot1 < 0) & (dot1**2 > R**2 * wl**2)
    n_cut = uw; uv_cut = (R * inv - wl)[..., None] * uw
    leg = np.sqrt(np.maximum(d2 - R**2, 0.0))
    rx, ry = rel[..., 0], rel[..., 1]
    left = rx * w[..., 1] - ry * w[..., 0] > 0
    dL = np.stack([rx * leg - ry * R, rx * R + ry * leg], -1) / d2[..., None]
    dR = -np.stack([rx * leg + ry * R, -rx * R + ry * leg], -1) / d2[..., None]
    dg = np.where(left[..., None], dL, dR)
    uv_leg = np.sum(relv * dg, -1)[..., None] * dg - relv
    n_leg = np.stack([-dg[..., 1], dg[..., 0]], -1)
    wc = relv - rel / h
    wcl = np.sqrt(np.maximum(np.sum(wc**2, -1), 1e-24)); uwc = wc / wcl[..., None]
    n_col = uwc; uv_col = (R / h - wcl)[..., None] * uwc
    coll = d2 <= R**2
    n = np.where(coll[..., None], n_col, np.where(cut[..., None], n_cut, n_leg))
    uv = np.where(coll[..., None], uv_col, np.where(cut[..., None], uv_cut, uv_leg))
    b = 0.5 * np.sum(n * uv, -1) / h
    red = b <= -pr.ub * np.sum(np.abs(n), -1)
    act = mask & ~red
    A = np.where(act[..., None], n, 0.0); b = np.where(act, b, -1.0)
    z = np.zeros(b.shape)
    return dict(A=A, b=b, act=act, n=n, en=z, ephi=z, lp=z, Bh=np.ones(b.shape), Lam=0.0)


def nominal_pd(p, v, g, pr):
    e = g - p
    vd = pr.kp * e
    nv = np.linalg.norm(vd, axis=-1, keepdims=True)
    vd = vd / np.maximum(1.0, nv / pr.vmax)
    return np.clip(pr.kd * (vd - v), -pr.ub, pr.ub)


class Margins:
    def __init__(self, pr, use_phiJ=False, tau_max=2.5):
        self.pr = pr; self.use_phiJ = use_phiJ
        self.taus = np.round(np.arange(0, tau_max + 1e-9, pr.dt), 6)
        self.vs = np.linspace(0, 8, 81)
        self.tab = epsI_table(pr, self.taus, self.vs)

    def epsI(self, tau, vnorm):
        pr = self.pr
        it = np.clip(np.rint(tau / pr.dt).astype(int), 0, len(self.taus) - 1)
        x = np.clip(vnorm, 0, self.vs[-1]) / (self.vs[1] - self.vs[0])
        i0 = np.clip(np.floor(x).astype(int), 0, len(self.vs) - 2); f = x - i0
        return self.tab[it, i0] * (1 - f) + self.tab[it, i0 + 1] * f

    def logPhi(self, alpha, tau):
        pr = self.pr
        lp = logPhi(alpha, pr.gam * pr.kap, tau, pr)
        if self.use_phiJ:
            lp = np.minimum(lp, logPhiJ(alpha, pr.gam * pr.kap, tau, pr))
        return np.where(tau > 0, lp, 0.0)

    def eps(self, alpha, dist, vnorm, tau):
        pr = self.pr
        lp = self.logPhi(alpha, tau)
        ephi = np.where(tau > 0, lp / pr.gam, 0.0)
        y = (0.5 * pr.um * tau**2 + self.epsI(tau, vnorm)) / dist
        en = np.where(tau > 0, np.where(y <= 1, np.sqrt(2) * y, 2.0), 0.0)
        return ephi, en, lp


def rows(pr, mg, ctrl, p, v, ph, vh, tau_m, tau_bar, mask):
    """Robust rows A u >= b of every UAV i for every neighbour j (B,N,N)."""
    r = p[:, :, None, :] - ph               # r_hat_ij = p_i - p_hat_ij
    dist = np.maximum(np.linalg.norm(r, axis=-1), 1e-6)
    n = r / dist[..., None]
    w = v[:, :, None, :] - vh
    phih = dist - pr.d + pr.kap * np.sum(n * w, -1)
    vnorm = np.broadcast_to(np.linalg.norm(v, axis=-1)[:, :, None], dist.shape)
    alpha = pr.gam * (1 + 2 * pr.kap * np.linalg.norm(w, axis=-1) / dist)
    if ctrl["lam_mode"] == "none":
        Lam = 0.0
    elif ctrl["lam_mode"] == "diff":
        Lam = pr.Lam(lam=0.0)
    else:
        Lam = pr.Lam()
    ephi = np.zeros_like(dist); en = np.zeros_like(dist)
    lp_act = mg.logPhi(alpha, tau_m) if mg is not None else np.zeros_like(dist)
    if ctrl["margins"] == "actual":
        ephi, en, _ = mg.eps(alpha, dist, vnorm, tau_m)
    elif ctrl["margins"] == "worst":
        tb = np.broadcast_to(tau_bar, dist.shape)
        ephi, en, _ = mg.eps(alpha, dist, vnorm, tb)
    if ctrl.get("zero") == "ephi":
        ephi = np.zeros_like(ephi)
    elif ctrl.get("zero") == "en":
        en = np.zeros_like(en)
    vi = v[:, :, None, :]
    b = (-np.sum(n * vi, -1) + (vnorm + pr.kap * pr.um) * en + Lam / 2
         - pr.c / (2 * pr.gam) * np.exp(np.minimum(pr.gam * (phih - ephi + pr.m), 700)))
    A = pr.kap * n
    red = b <= -pr.kap * pr.ub * np.sum(np.abs(n), -1)   # satisfied on the whole box
    act = mask & ~red
    A = np.where(act[..., None], A, 0.0); b = np.where(act, b, -1.0)
    Bh = np.exp(-pr.gam * np.minimum(phih + pr.m, 80))
    return dict(A=A, b=b, act=act, n=n, dist=dist, phih=phih, en=en, ephi=ephi, lp=lp_act, Bh=Bh, Lam=Lam)


# ----------------------------------------------------------------------------- simulation
def init_positions(rng, B, N, half, minsep=2.5):
    p = np.zeros((B, N, 2))
    for bb in range(B):
        pts = []
        while len(pts) < N:
            q = rng.uniform(-half, half, 2)
            if all(np.linalg.norm(q - x) >= minsep for x in pts):
                pts.append(q)
        p[bb] = pts
    return p


def simulate(ctrl_name, pr, B, N, T, rng, half=6.0, scenario="S3", K=None, acq="every", acq_par=None,
             nominal=None, record=False, ho_hook=None, mg=None, p0=None, v0=None, goals0=None,
             jam=None, goal_fn=None, waypoint_tol=0.5, bias_deg=0.0, step_hook=None, oracle_pr=None,
             slack_all=False, plant=None):
    """plant(k, p, v, u) -> (p, v) replaces the double-integrator dynamics of the design model when given
    (replayed flight records, Section 5.7.1; rigid-body quadrotors in a physics engine, Section 5.7.2)."""
    ctrl = CTRL[ctrl_name]
    certified = ctrl.get("margins") is not None and not ctrl.get("uncert", False)
    if ctrl.get("filter") and ctrl.get("margins") is not None and mg is None:
        mg = Margins(pr)
    if mg is None and ctrl.get("filter"):
        mg = Margins(pr) if certified else None
    steps = int(round(T / pr.dt))
    if p0 is None:
        p = init_positions(rng, B, N, half)
    else:
        p = p0.copy()
    v = np.zeros((B, N, 2)) if v0 is None else v0.copy()
    g = rng.uniform(-half, half, (B, N, 2)) if goals0 is None else goals0.copy()
    sched = jam if jam is not None else jam_schedule(rng, B, T, pr.TJ)
    tau_bar = pr.H + pr.TJ + pr.Delta
    eye = np.eye(N, dtype=bool)
    mask = np.broadcast_to(~eye, (B, N, N)).copy()
    # last received states (receiver i, sender j)
    tbar = np.zeros((B, N, N)); sp = np.broadcast_to(p[:, None], (B, N, N, 2)).copy()
    sv = np.broadcast_to(v[:, None], (B, N, N, 2)).copy()
    # last broadcast snapshot (states and goals of all UAVs), used only by the common-information rule "cvosi"
    # (a per-vehicle rule in which all UAVs decide together; a special case of Lemma 1(ii))
    cp, cv, cg = p.copy(), v.copy(), g.copy()
    iu, ju = np.triu_indices(N, 1)
    slot_t = np.arange(0, steps + 1, pr.slot) * pr.dt
    jam_mat = np.zeros((B, len(slot_t)), bool)
    for bb, iv in enumerate(sched):
        for s_, e_ in iv:
            jam_mat[bb] |= (slot_t >= s_) & (slot_t < e_)
    jam_now = np.zeros(B, bool)
    LamT = pr.Lam(lam=pr.lam, sJ=pr.sJ)
    po = pr if oracle_pr is None else oracle_pr          # parameters of the true-state bound (the design ones by default)
    LamO = LamT if oracle_pr is None else oracle_pr.Lam(lam=pr.lam, sJ=pr.sJ)
    # metrics
    def pairB():
        r = p[:, iu] - p[:, ju]; dist = np.linalg.norm(r, axis=-1); n = r / dist[..., None]
        w = v[:, iu] - v[:, ju]
        return dist, n, w
    dist0, n0, w0 = pairB()
    phi0 = dist0 - pr.d + pr.kap * np.sum(n0 * w0, -1)
    oracle = np.sum(np.exp(-pr.gam * (phi0 + pr.m)), 1)
    failed_pair = np.zeros((B, len(iu)), bool)
    cert_init = np.sum(np.exp(-pr.gam * (phi0 + pr.m)), 1) + pr.c * T * len(iu)
    cert_cd = np.zeros(B); cert_s = np.zeros(B)
    minsep = dist0.min(1); collided = np.zeros(B, bool); failed = np.zeros(B, bool)
    wp = np.zeros((B, N)); dev = np.zeros(B); infeas = 0; nprob = 0
    requests = np.zeros(B); req_link = np.zeros((B, N, N)); dist_link = np.zeros((B, N, N))
    rec = dict(t=[], p=[], minsep=[], tau=[], jam=[], ephi12=[], u=[], unom=[]) if record else None
    for k in range(steps):
        t = k * pr.dt
        # ---- acquisition at slot instants
        if k % pr.slot == 0:
            jm = jam_mat[:, k // pr.slot] if k > 0 else np.zeros(B, bool)
            jam_now = jm
            tau_now = t - tbar
            if acq == "every" or k == 0:
                req = np.broadcast_to(~eye, (B, N, N)).copy()
            else:
                Hf = acq_par.get("H", 0.4)
                force = tau_now >= Hf - 1e-9
                if acq == "periodic":
                    req = (tau_now >= acq_par["period"] - 1e-9) | force
                elif acq == "random":
                    req = (rng.random((B, N, N)) < acq_par["prob"]) | force
                elif acq == "proximity":
                    ph = sp + tau_now[..., None] * sv
                    dd = np.linalg.norm(p[:, :, None] - ph, axis=-1)
                    req = (dd < acq_par["thr"]) | force
                elif acq == "vosi":
                    req = vosi_requests(pr, mg, p, v, g, sp, sv, tau_now, Hf, acq_par["eta"], nominal, rng) | force
                elif acq == "cvosi":
                    # one decision for the whole swarm from the last broadcast snapshot only (special case of Lemma 1(ii))
                    fire = vosi_common(pr, mg, cp, cv, cg, tau_now[:, 0, 1], acq_par.get("look", Hf), acq_par["eta"])
                    req = np.broadcast_to((fire | force[:, 0, 1])[:, None, None], (B, N, N)).copy()
                elif acq == "uvosi":
                    # per-vehicle VoSI (Lemma 1(ii)): UAV i refreshes all its links at once when one of them
                    # reaches the threshold, from its own information only, so all its links share one age
                    fire = vosi_requests(pr, mg, p, v, g, sp, sv, tau_now, Hf, acq_par["eta"], nominal, rng)
                    row = np.any(fire, -1) | np.any(force & ~eye, -1)
                    req = np.broadcast_to(row[:, :, None], (B, N, N)).copy()
                req &= ~eye
            if k > 0:
                requests += np.sum(req, (1, 2)); req_link += req
            ok = req & ~jm[:, None, None]
            if acq == "cvosi":
                okb = ok[:, 0, 1]
                cp = np.where(okb[:, None, None], p, cp); cv = np.where(okb[:, None, None], v, cv)
                cg = np.where(okb[:, None, None], g, cg)
            tbar = np.where(ok, t, tbar)
            sp = np.where(ok[..., None], p[:, None], sp)
            sv = np.where(ok[..., None], v[:, None], sv)
        tau_cur = t - tbar
        tau_m = tau_cur + pr.dt
        ph = sp + tau_cur[..., None] * sv; vh = sv
        # ---- nominal input
        if nominal is None:
            un = nominal_pd(p, v, g, pr)
            if bias_deg:
                th = np.deg2rad(bias_deg); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                dmin_pred = np.min(np.where(eye, np.inf, np.linalg.norm(p[:, :, None] - ph, axis=-1)), -1)
                rot = (dmin_pred < 3.0)[..., None]
                un = np.where(rot, np.clip(np.einsum("ij,bnj->bni", R, un), -pr.ub, pr.ub), un)
        else:
            un = nominal(p, v, g, ph, vh, t)
        # ---- safety filter
        if ctrl.get("filter"):
            msk = mask
            if K is not None and K < N - 1:
                dd = np.linalg.norm(p[:, :, None] - ph, axis=-1) + np.where(eye, 1e9, 0)
                order = np.argsort(dd, -1)[..., :K]
                msk = np.zeros((B, N, N), bool)
                np.put_along_axis(msk, order, True, -1)
            if ctrl.get("orca"):
                R_ = orca_rows(pr, ctrl, p, v, ph, vh, msk)
                Af = R_["A"].reshape(B * N, N, 2); bf = R_["b"].reshape(B * N, N)
            elif slack_all and msk is not mask:
                # QP with the K nearest rows; the violations of the omitted rows are recorded as slacks (Section 3.5)
                R_ = rows(pr, mg, ctrl, p, v, ph, vh, tau_m, tau_bar, mask)
                qa = R_["act"] & msk
                Af = np.where(qa[..., None], R_["A"], 0.0).reshape(B * N, N, 2)
                bf = np.where(qa, R_["b"], -1.0).reshape(B * N, N)
            else:
                R_ = rows(pr, mg, ctrl, p, v, ph, vh, tau_m, tau_bar, msk)
                Af = R_["A"].reshape(B * N, N, 2); bf = R_["b"].reshape(B * N, N)
            u, fe = qp_solve(un.reshape(-1, 2), Af, bf, pr.ub)
            nprob += fe.size; infeas += np.sum(~fe)
            if not np.all(fe):
                idx = np.where(~fe)[0]
                lpf = R_["lp"].reshape(B * N, N)
                wgt = np.minimum(1.0, np.exp(np.minimum(np.log(np.maximum(R_["Bh"].reshape(B * N, N), 1e-300)) + lpf, 0.0)))
                u[idx] = slack_min(un.reshape(-1, 2)[idx], Af[idx], bf[idx], wgt[idx] + 1e-12, pr.ub)
                if ho_hook is not None:
                    ho_hook(idx, R_, p, ph, v, tau_m, jam_now, B, N)
            u = u.reshape(B, N, 2)
            hval = np.einsum("bijd,bid->bij", R_["A"], u) - R_["b"]
            s = np.where(R_["act"], np.maximum(-hval, 0), 0.0)
            if certified:
                expo = np.minimum(1.0, R_["Bh"] * np.exp(np.minimum(R_["lp"], 700)))
                rs = pr.gam * s * expo
                if ctrl["margins"] == "actual":
                    rcd = pr.c / 2 + pr.c / 2 * (R_["en"] < 2)
                else:
                    rcd = pr.c / 2 * np.exp(np.minimum(R_["lp"] - pr.gam * R_["ephi"], 0)) + pr.c / 2 * (R_["en"] < 2)
                rcd = np.where(mask, rcd, 0)
                cert_cd += np.sum(rcd, (1, 2)) * pr.dt
                cert_s += np.sum(np.where(mask, rs, 0), (1, 2)) * pr.dt
        else:
            u = un
        dev += np.mean(np.sum((u - un)**2, -1), 1)
        dist_link += np.linalg.norm(p[:, :, None] - p[:, None, :], axis=-1)
        if step_hook is not None:
            step_hook(k, p, v, u, un, tau_m, jam_now)
        # ---- true-state bound on the true states
        dist, n, w = pairB()
        wperp = w - np.sum(n * w, -1, keepdims=True) * n
        mu = (np.sum(n * w, -1) + po.kap * np.sum(wperp**2, -1) / dist
              + po.kap * np.sum(n * (u[:, iu] - u[:, ju]), -1))
        phi = dist - po.d + po.kap * np.sum(n * w, -1)
        Bt = np.exp(-po.gam * np.minimum(phi + po.m, 80))
        failed_pair |= phi <= -po.m
        LB = np.maximum(-po.gam * Bt * (mu - LamO), 0)
        oracle += np.sum(np.where(failed_pair, 0, LB), 1) * pr.dt
        failed |= np.any(phi <= -po.m, 1)
        collided |= np.any(dist < pr.dmin, 1)
        minsep = np.minimum(minsep, dist.min(1))
        if record:
            rec["t"].append(t); rec["p"].append(p.copy()); rec["minsep"].append(dist.min(1))
            rec["tau"].append(tau_cur.copy()); rec["jam"].append(jam_now.copy())
            rec["u"].append(u.copy()); rec["unom"].append(un.copy())
            if ctrl.get("filter"):
                rec["ephi12"].append(R_["ephi"][:, 0, 1].copy())
        # ---- dynamics (Euler-Maruyama with compound Poisson jumps), or an external plant
        if plant is not None:
            p, v = plant(k, p, v, u)
        else:
            dW = rng.standard_normal((B, N, 2)) * np.sqrt(pr.dt) * pr.sig
            nj = rng.poisson(pr.lam * pr.dt, (B, N))
            jumps = np.zeros((B, N, 2))
            if nj.any():
                for c_ in range(1, nj.max() + 1):
                    sel = nj >= c_
                    jumps[sel] += rng.standard_normal((sel.sum(), 2)) * pr.sJ
            p = p + v * pr.dt
            v = v + u * pr.dt + dW + jumps
        # ---- waypoints
        if scenario == "S3":
            reach = np.linalg.norm(p - g, axis=-1) < waypoint_tol
            wp += reach
            if reach.any():
                newg = rng.uniform(-half, half, (B, N, 2)) if goal_fn is None else goal_fn(rng, B, N)
                g = np.where(reach[..., None], newg, g)
    out = dict(minsep=minsep, collided=collided, failed=failed, oracle=oracle, wp=wp.mean(1),
               dev=dev / steps, infeas=infeas / max(nprob, 1),
               cert_init=cert_init, cert_cd=cert_cd, cert_s=cert_s,
               cert=cert_init + cert_cd + cert_s, req_rate=requests / (N * (N - 1) * T),
               req_link=req_link / T, dist_link=dist_link / steps)
    if record:
        out["rec"] = {k_: np.array(v_) for k_, v_ in rec.items() if len(v_)}
    return out


def vosi_requests(pr, mg, p, v, g, sp, sv, tau, H, eta, nominal, rng):
    """VoSI_ij >= eta at the prediction for age tau + H (Section 3.4)."""
    ctrl = CTRL["Proposed"]
    t2 = tau + H
    ph = sp + t2[..., None] * sv
    B, N = p.shape[:2]
    eye = np.eye(N, dtype=bool); mask = np.broadcast_to(~eye, (B, N, N))
    un = nominal_pd(p, v, g, pr)
    R1 = rows(pr, mg, ctrl, p, v, ph, sv, t2, None, mask)
    R0 = rows(pr, mg, ctrl, p, v, ph, sv, np.zeros_like(t2), None, mask)
    # rows() zeroes rows that are redundant; recompute raw offsets for both
    def raw_b(R):
        return np.where(R["act"], R["b"], -1e3)
    a_u = pr.kap * np.einsum("bijd,bid->bij", R1["n"], un)
    vosi = np.maximum(raw_b(R1) - a_u, 0) - np.maximum(raw_b(R0) - a_u, 0)
    return (vosi >= eta) & mask


def vosi_common(pr, mg, cp, cv, cg, tau, H, eta):
    """Common-information VoSI (a special case of the per-vehicle rules of Lemma 1(ii)): every UAV evaluates the same
    rule on the last broadcast snapshot.

    The states of all UAVs, own state included, are predicted from the snapshot to the age tau + H, and the nominal
    input uses the goals of the snapshot, so the decision depends on no information that only one UAV holds.
    Returns, per run, whether the whole swarm requests at this slot.
    """
    B, N = cp.shape[:2]
    t2 = np.broadcast_to((tau + H)[:, None, None], (B, N, N))
    P = cp + (tau + H)[:, None, None] * cv
    ph = np.broadcast_to(P[:, None], (B, N, N, 2)); vh = np.broadcast_to(cv[:, None], (B, N, N, 2))
    eye = np.eye(N, dtype=bool); mask = np.broadcast_to(~eye, (B, N, N))
    un = nominal_pd(P, cv, cg, pr)
    ctrl = CTRL["Proposed"]
    R1 = rows(pr, mg, ctrl, P, cv, ph, vh, t2, None, mask)
    R0 = rows(pr, mg, ctrl, P, cv, ph, vh, np.zeros_like(t2), None, mask)
    raw_b = lambda R: np.where(R["act"], R["b"], -1e3)
    a_u = pr.kap * np.einsum("bijd,bid->bij", R1["n"], un)
    vosi = np.maximum(raw_b(R1) - a_u, 0) - np.maximum(raw_b(R0) - a_u, 0)
    return np.any((vosi >= eta) & mask, (1, 2))
