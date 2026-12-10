"""ORCA as the nominal planner under the safety layer (tuning seed 7)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import swarmsim as ss
pr = ss.P(); kw = dict(B=40, N=8, T=20.0, half=6.0)


def orca_nominal(pr, R, tau_h=2.0):
    ctrl = dict(tau_h=tau_h, R=R)
    def f(p, v, g, ph, vh, t):
        B, N = p.shape[:2]
        un = ss.nominal_pd(p, v, g, pr)
        mask = np.broadcast_to(~np.eye(N, dtype=bool), (B, N, N))
        R_ = ss.orca_rows(pr, ctrl, p, v, ph, vh, mask)
        A = R_["A"].reshape(B * N, N, 2); b = R_["b"].reshape(B * N, N)
        u, fe = ss.qp_solve(un.reshape(-1, 2), A, b, pr.ub)
        if not np.all(fe):
            idx = np.where(~fe)[0]
            u[idx] = ss.slack_min(un.reshape(-1, 2)[idx], A[idx], b[idx], np.ones((len(idx), N)), pr.ub)
        return u.reshape(B, N, 2)
    return f


if __name__ == "__main__":
    for R in [1.0, 2.0, 2.5]:
        for name in ["Nominal", "Proposed"]:
            t0 = time.time()
            o = ss.simulate(name, pr, rng=np.random.default_rng(7), nominal=orca_nominal(pr, R), **kw)
            lab = "ORCA" if name == "Nominal" else "ORCA+Proposed"
            print(f"R={R} {lab:14s} coll={o['collided'].sum()} fail={o['failed'].sum()} minsep={o['minsep'].mean():.2f} "
                  f"(min {o['minsep'].min():.2f}) wp={o['wp'].mean():.2f} oracle={o['oracle'].mean():.2e} "
                  f"cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f} infeas={o['infeas']:.3f} [{time.time()-t0:.0f}s]",
                  flush=True)
