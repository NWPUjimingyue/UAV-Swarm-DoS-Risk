"""Risk budget of the online bound (Section 5.8).

    python experiments_h.py                                                      -> simdata/budget.pkl

Proposed in S3 with N = 8 on the 100 paired runs of Table 3 (seed 2024, the seed of simdata/s3_n8.pkl) for relaxation
rates c from 2e-8 to 2e-4 1/s. By Theorem 5(i), the a priori part of the online bound is sum_{i<j} [B_ij(x(0)) + 3 c T],
so c is the risk budget per pair and unit time. The true-state bound is evaluated with the reference parameters of Table 2,
so that all designs are judged by the same barrier.
"""
import os, sys, pickle, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex

P = lambda s: print(s, flush=True)
SEED, B, N, T, HALF = 2024, 100, 8, 20.0, 6.0
CS = [2e-8, 2e-7, 2e-6, 2e-5, 2e-4]


def main():
    ref = ss.P(); res = {}
    for c in CS:
        pr = ss.P(c=c); mg = ss.Margins(pr)
        t0 = time.time()
        o = ss.simulate("Proposed", pr, B=B, N=N, T=T, rng=np.random.default_rng(SEED), half=HALF, mg=mg, oracle_pr=ref)
        res[c] = ex.summary(o)
        P(f"c={c:g}  fail={int(o['failed'].sum())} coll={int(o['collided'].sum())} minsep={o['minsep'].mean():.3f} "
          f"(min {o['minsep'].min():.3f}) wp={o['wp'].mean():.3f} oracle={o['oracle'].mean():.3e} "
          f"cert={o['cert'].mean():.5f} init={o['cert_init'].mean():.5f} cd={o['cert_cd'].mean():.5f} "
          f"slack={o['cert_s'].mean():.5f} infeas={o['infeas']:.4f}  [{time.time() - t0:.0f} s]")
        pickle.dump(res, open(os.path.join(HERE, "simdata", "budget.pkl"), "wb"))


if __name__ == "__main__":
    main()
