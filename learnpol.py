"""Learned navigation policy: MLP trained by behaviour cloning of the PD law and then by evolution strategies.

Observation of UAV i (16 values), built from its own state and its aged predictions of the neighbours:
goal vector (clipped to 6 m, scaled 1/6), own velocity / 1.5, and for the 3 nearest predicted neighbours
the relative predicted position / 3 and relative predicted velocity / 1.5. Output: tanh * u_bar per axis.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import swarmsim as ss

KNN = 3
SIZES = [16, 32, 32, 2]


# Training episodes start with the UAVs at least 1.5 m apart, denser than the evaluation episodes (2.5 m),
# so that the policy meets close approaches more often during training.
TRAIN_MINSEP = 1.5

def n_params():
    return sum(a * b + b for a, b in zip(SIZES[:-1], SIZES[1:]))


def unpack(theta):
    """theta (..., n_params) -> list of (W, b) with leading batch dims."""
    out, i = [], 0
    for a, b in zip(SIZES[:-1], SIZES[1:]):
        W = theta[..., i:i + a * b].reshape(theta.shape[:-1] + (a, b)); i += a * b
        bb = theta[..., i:i + b]; i += b
        out.append((W, bb))
    return out


def observe(p, v, g, ph, vh):
    B, N = p.shape[:2]
    e = g - p
    ne = np.linalg.norm(e, axis=-1, keepdims=True)
    e = e / np.maximum(1.0, ne / 6.0) / 6.0
    rel = ph - p[:, :, None, :]                       # predicted neighbour j relative to i
    relv = vh - v[:, :, None, :]
    dd = np.linalg.norm(rel, axis=-1) + np.eye(N)[None] * 1e9
    idx = np.argsort(dd, -1)[..., :KNN]
    rp = np.take_along_axis(rel, idx[..., None], 2) / 3.0
    rv = np.take_along_axis(relv, idx[..., None], 2) / 1.5
    return np.concatenate([e, v / 1.5, rp.reshape(B, N, -1), rv.reshape(B, N, -1)], -1)


def forward(theta, obs, ub=2.5):
    """theta: (n,) or (B, n) for per-run weights; obs (B, N, 16)."""
    x = obs
    layers = unpack(theta)
    for li, (W, b) in enumerate(layers):
        if W.ndim == 2:
            x = x @ W + b
        else:
            x = np.einsum("bnk,bkh->bnh", x, W) + b[:, None, :]
        if li < len(layers) - 1:
            x = np.tanh(x)
    return ub * np.tanh(x)


def make_nominal(theta, ub=2.5):
    def nom(p, v, g, ph, vh, t):
        return forward(theta, observe(p, v, g, ph, vh), ub)
    return nom


def rollout_returns(thetas, pr, rng, N=8, T=10.0, half=6.0, eps_per=4, w_col=3.0, w_prox=2.0):
    """Unshielded episodes; thetas (Pop, n). Returns mean return, waypoints, collision events per UAV."""
    Pop = thetas.shape[0]
    th = np.repeat(thetas, eps_per, 0)
    B = th.shape[0]
    steps = int(round(T / pr.dt))
    p = ss.init_positions(rng, B, N, half, minsep=TRAIN_MINSEP); v = np.zeros((B, N, 2))
    g = rng.uniform(-half, half, (B, N, 2))
    sched = ss.jam_schedule(rng, B, T, pr.TJ)
    slot_t = np.arange(0, steps + 1, pr.slot) * pr.dt
    jam = np.zeros((B, len(slot_t)), bool)
    for bb, iv in enumerate(sched):
        for s_, e_ in iv:
            jam[bb] |= (slot_t >= s_) & (slot_t < e_)
    tbar = np.zeros(B); sp = p.copy(); sv = v.copy()
    iu, ju = np.triu_indices(N, 1)
    wp = np.zeros(B); col = np.zeros(B); prox = np.zeros(B)
    inside = np.zeros((B, len(iu)), bool)
    for k in range(steps):
        t = k * pr.dt
        if k % pr.slot == 0 and (k == 0 or True):
            ok = ~jam[:, k // pr.slot] if k > 0 else np.ones(B, bool)
            tbar = np.where(ok, t, tbar); sp = np.where(ok[:, None, None], p, sp); sv = np.where(ok[:, None, None], v, sv)
        tau = (t - tbar)[:, None, None]
        ph = np.broadcast_to((sp + tau * sv)[:, None], (B, N, N, 2)); vh = np.broadcast_to(sv[:, None], (B, N, N, 2))
        u = forward(th, observe(p, v, g, ph, vh), pr.ub)
        dW = rng.standard_normal((B, N, 2)) * np.sqrt(pr.dt) * pr.sig
        nj = rng.poisson(pr.lam * pr.dt, (B, N)); J = np.zeros((B, N, 2))
        if nj.any():
            idx = nj > 0; J[idx] = rng.standard_normal((idx.sum(), 2)) * pr.sJ * np.sqrt(nj[idx])[:, None]
        p = p + v * pr.dt; v = v + u * pr.dt + dW + J
        dist = np.linalg.norm(p[:, iu] - p[:, ju], axis=-1)
        now = dist < pr.dmin
        col += np.sum(now & ~inside, 1); inside = now
        prox += np.sum(np.maximum(1.5 - dist, 0)**2, 1) * pr.dt
        reach = np.linalg.norm(p - g, axis=-1) < 0.5
        wp += reach.sum(1)
        if reach.any():
            g = np.where(reach[..., None], rng.uniform(-half, half, (B, N, 2)), g)
    wpu = wp / N; colu = col / N; proxu = prox / N
    R = wpu - w_col * colu - w_prox * proxu
    return R.reshape(Pop, eps_per).mean(1), wpu.reshape(Pop, eps_per).mean(1), colu.reshape(Pop, eps_per).mean(1)


def bc_dataset(pr, rng, B=64, N=8, T=10.0, half=6.0):
    """Observations (with aged predictions under jamming) and PD actions."""
    X, Y = [], []
    steps = int(round(T / pr.dt))
    p = ss.init_positions(rng, B, N, half, minsep=TRAIN_MINSEP); v = np.zeros((B, N, 2)); g = rng.uniform(-half, half, (B, N, 2))
    sched = ss.jam_schedule(rng, B, T, pr.TJ)
    tbar = np.zeros(B); sp = p.copy(); sv = v.copy()
    for k in range(steps):
        t = k * pr.dt
        if k % pr.slot == 0:
            ok = ~ss.jammed_at(sched, t) if k > 0 else np.ones(B, bool)
            tbar = np.where(ok, t, tbar); sp = np.where(ok[:, None, None], p, sp); sv = np.where(ok[:, None, None], v, sv)
        tau = (t - tbar)[:, None, None]
        ph = np.broadcast_to((sp + tau * sv)[:, None], (B, N, N, 2)); vh = np.broadcast_to(sv[:, None], (B, N, N, 2))
        u = ss.nominal_pd(p, v, g, pr)
        if k % 5 == 0:
            X.append(observe(p, v, g, ph, vh).reshape(-1, 16)); Y.append(u.reshape(-1, 2) / pr.ub)
        dW = rng.standard_normal((B, N, 2)) * np.sqrt(pr.dt) * pr.sig
        p = p + v * pr.dt; v = v + u * pr.dt + dW
        reach = np.linalg.norm(p - g, axis=-1) < 0.5
        if reach.any():
            g = np.where(reach[..., None], rng.uniform(-half, half, (B, N, 2)), g)
    return np.concatenate(X), np.concatenate(Y)


def bc_train(X, Y, rng, epochs=60, lr=3e-3, batch=512):
    n = n_params(); theta = np.zeros(n)
    i = 0
    for a, b in zip(SIZES[:-1], SIZES[1:]):
        theta[i:i + a * b] = rng.standard_normal(a * b) * np.sqrt(1.0 / a); i += a * b + b
    m_ = np.zeros(n); v_ = np.zeros(n); t_ = 0
    Yc = np.clip(Y, -0.999, 0.999); Z = np.arctanh(Yc)       # regress pre-activation
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = perm[s:s + batch]; x = X[idx]; z = Z[idx]
            (W1, b1), (W2, b2), (W3, b3) = unpack(theta)
            h1 = np.tanh(x @ W1 + b1); h2 = np.tanh(h1 @ W2 + b2); out = h2 @ W3 + b3
            d3 = 2 * (out - z) / len(idx)
            gW3 = h2.T @ d3; gb3 = d3.sum(0)
            d2 = (d3 @ W3.T) * (1 - h2**2); gW2 = h1.T @ d2; gb2 = d2.sum(0)
            d1 = (d2 @ W2.T) * (1 - h1**2); gW1 = x.T @ d1; gb1 = d1.sum(0)
            grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, gW3.ravel(), gb3])
            t_ += 1; m_ = 0.9 * m_ + 0.1 * grad; v_ = 0.999 * v_ + 0.001 * grad**2
            theta -= lr * (m_ / (1 - 0.9**t_)) / (np.sqrt(v_ / (1 - 0.999**t_)) + 1e-8)
    (W1, b1), (W2, b2), (W3, b3) = unpack(theta)
    pred = np.tanh(np.tanh(np.tanh(X @ W1 + b1) @ W2 + b2) @ W3 + b3)
    return theta, float(np.mean((pred - Y)**2))


def es_train(theta0, pr, rng, iters=60, pop=16, sigma=0.04, lr=0.02, eps_per=4, log=None):
    theta = theta0.copy(); n = theta.size
    m_ = np.zeros(n); v_ = np.zeros(n); hist = []
    for it in range(iters):
        E = rng.standard_normal((pop, n))
        cand = np.concatenate([theta + sigma * E, theta - sigma * E, theta[None]])
        R, wpu, colu = rollout_returns(cand, pr, rng, eps_per=eps_per)
        Rp, Rm = R[:pop], R[pop:2 * pop]
        ranks = np.argsort(np.argsort(np.concatenate([Rp, Rm]))) / (2 * pop - 1) - 0.5
        rp, rm = ranks[:pop], ranks[pop:]
        grad = ((rp - rm)[:, None] * E).sum(0) / (2 * pop * sigma)
        m_ = 0.9 * m_ + 0.1 * grad; v_ = 0.999 * v_ + 0.001 * grad**2
        theta = theta + lr * (m_ / (1 - 0.9**(it + 1))) / (np.sqrt(v_ / (1 - 0.999**(it + 1))) + 1e-8)
        hist.append((it, R[-1], wpu[-1], colu[-1], R[:2 * pop].mean()))
        if log is not None and it % 5 == 0:
            log(f"it {it:3d} R_center={R[-1]:.3f} wp={wpu[-1]:.2f} col={colu[-1]:.3f} R_pop={R[:2*pop].mean():.3f}")
    return theta, np.array(hist)
