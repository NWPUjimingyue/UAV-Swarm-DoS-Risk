"""Validation data of Fig. 4 and Section 5.2. Writes simdata/valid.pkl.

(a) First passage of the look-ahead distance phi to -m within 10 s from phi(0) = 0 while the constraint with c = 0 is
    active: exact one-dimensional value (lambda = 0), one-dimensional Monte Carlo (lambda = 0 and 1 /s) and planar Monte
    Carlo of two UAVs with the input box widened to 50 m/s^2 ("free") or the box of Table 2 ("box", with the slack term).
(b), (c) Exponential moments and tails of the disturbance terms (fig_valid.moments_mc).
"""
import os, sys, time, pickle
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, fig_valid as fv

gam, kap, sig, sJ = 8.0, 0.3, 0.15, 0.3
ms = np.array([0.25, 0.35, 0.45, 0.55, 0.65, 0.75]); Tf = 10.0; dt = 0.01; steps = int(round(Tf / dt))


def Lam(lam):
    return gam * kap**2 * sig**2 + 2 * lam * (np.exp(sJ**2 * (gam * kap)**2 / 2) - 1) / gam


def exact1d(m):
    """Brownian motion with drift Lam(0) and variance rate 2 kap^2 sig^2 reaching -m before Tf."""
    mu, s2 = Lam(0.0), 2 * kap**2 * sig**2; s = np.sqrt(s2 * Tf)
    return norm.cdf((-m - mu * Tf) / s) + np.exp(-2 * mu * m / s2) * norm.cdf((-m + mu * Tf) / s)


def mc1d(rng, lam, n=40000, chunk=10000):
    hits = np.zeros(len(ms))
    for _ in range(n // chunk):
        phi = np.zeros(chunk); hit = np.zeros((chunk, len(ms)), bool)
        for k in range(steps):
            phi = phi + Lam(lam) * dt + np.sqrt(2) * kap * sig * np.sqrt(dt) * rng.standard_normal(chunk)
            if lam > 0:
                for side in (1, -1):
                    nj = rng.poisson(lam * dt, chunk)
                    if nj.any():
                        z = np.zeros(chunk); idx = nj > 0
                        z[idx] = rng.standard_normal(idx.sum()) * sJ * np.sqrt(nj[idx])
                        phi = phi + side * kap * z
            hit |= phi[:, None] <= -ms[None, :]
        hits += hit.sum(0)
    return hits, n


def planar(rng, lam, m, ub, n=4000):
    """Two UAVs with exact states; each enforces its half of the constraint with c = 0; nominal input pulls the pair
    together and damps the velocity. Returns (failures, runs, mean bound incl. the slack term)."""
    d = 0.6 + m; Lm = Lam(lam)
    p = np.zeros((n, 2, 2)); p[:, 1, 0] = d; v = np.zeros((n, 2, 2)); hit = np.zeros(n, bool)
    led = np.full(n, np.exp(-gam * m))
    for k in range(steps):
        r = p[:, 0] - p[:, 1]; dist = np.linalg.norm(r, axis=-1); nn = r / dist[:, None]
        w = v[:, 0] - v[:, 1]; phi = dist - d + kap * np.sum(nn * w, -1)
        hit |= phi <= -m
        B = np.exp(-gam * (phi + m))
        U = np.zeros((n, 2, 2)); s = np.zeros(n)
        for i, sgn in ((0, 1.0), (1, -1.0)):
            ni = sgn * nn
            un = np.clip(-2.0 * ni - 2.0 * v[:, i], -ub, ub)
            A = (kap * ni)[:, None, :]; b = (-np.sum(ni * v[:, i], -1) + Lm / 2)[:, None]
            u, fe = ss.qp_solve(un, A, b, ub)
            if not fe.all():
                idx = ~fe
                u[idx] = ss.slack_min(un[idx], A[idx], b[idx], np.ones((idx.sum(), 1)), ub)
            U[:, i] = u
            s += np.maximum(b[:, 0] - np.einsum("nd,nd->n", A[:, 0], u), 0)
        led += np.where(hit, 0, gam * B * s * dt)
        dW = rng.standard_normal((n, 2, 2)) * np.sqrt(dt) * sig
        nj = rng.poisson(lam * dt, (n, 2)); J = np.zeros((n, 2, 2))
        if nj.any():
            idx = nj > 0; J[idx] = rng.standard_normal((idx.sum(), 2)) * sJ * np.sqrt(nj[idx])[:, None]
        p = p + v * dt; v = v + U * dt + dW + J
    return int(hit.sum()), n, float(led.mean())


def main():
    os.makedirs(os.path.join(HERE, "simdata"), exist_ok=True)
    out = {}; t0 = time.time()
    # (a) one-dimensional exact value and Monte Carlo
    rng = np.random.default_rng(7)
    out["a_exact"] = np.array([exact1d(m) for m in ms])
    out["a_1d"] = {lam: mc1d(rng, lam) for lam in [0.0, 1.0]}
    print("1-D hits", {k: v[0].tolist() for k, v in out["a_1d"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    # (b), (c) exponential moments and tails
    rng = np.random.default_rng(8)
    mc, tails = fv.moments_mc(rng, np.round(np.arange(0.05, 0.81, 0.05), 2))
    out["c"] = mc; out["tails"] = {t: tails[t] for t in [0.2, 0.4, 0.8]}
    print("moments", np.round(mc[:, :2], 3).tolist(), f"{time.time() - t0:.0f}s", flush=True)
    # (a) planar Monte Carlo, input box widened to 50 m/s^2 and box of Table 2
    rng = np.random.default_rng(9)
    out["a_planar_free"] = {}; out["a_planar_box"] = {}
    for lam in [0.0, 1.0]:
        for m in ms:
            out["a_planar_free"][(lam, m)] = planar(rng, lam, m, 50.0)
            out["a_planar_box"][(lam, m)] = planar(rng, lam, m, 2.5)
        print(lam, f"{time.time() - t0:.0f}s", "free", [out["a_planar_free"][(lam, m)][0] for m in ms],
              "box", [out["a_planar_box"][(lam, m)][0] for m in ms],
              "bound", [round(out["a_planar_box"][(lam, m)][2], 4) for m in ms], flush=True)
    pickle.dump(out, open(os.path.join(HERE, "simdata", "valid.pkl"), "wb"))


if __name__ == "__main__":
    main()
