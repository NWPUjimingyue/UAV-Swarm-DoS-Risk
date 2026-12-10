"""Experiments behind Figs. 5(c), 6 and 8(b)-(c): S3 with N = 8, the two sweeps and the model-mismatch study.

Writes simdata/s3_n8.pkl, simdata/sweeps.pkl and simdata/mismatch.pkl.
"""
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex

P = lambda s: print(s, flush=True)


def s3():
    pr = ss.P(); mg = ss.Margins(pr); res = {}
    for name in ["Nominal", "D-CBF", "S-CBF", "J-CBF", "WC-RCBF", "Proposed"]:
        rng = np.random.default_rng(2024)
        o = ss.simulate(name, pr, B=100, N=8, T=20.0, rng=rng, half=6.0, mg=mg)
        res[name] = ex.summary(o)
        P(f"S3 {name:9s} coll={o['collided'].sum()} minsep={o['minsep'].mean():.2f} (min {o['minsep'].min():.2f}) "
          f"wp={o['wp'].mean():.2f} oracle={o['oracle'].mean():.2e} cert={o['cert'].mean():.4f} "
          f"slack={o['cert_s'].mean():.4f} infeas={o['infeas']:.3f}")
    pickle.dump(res, open(os.path.join(HERE, "simdata", "s3_n8.pkl"), "wb"))


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "simdata"), exist_ok=True)
    s3()
    ex.run_sweeps(log=P)
    ex.run_mismatch(log=P)
