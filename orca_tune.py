"""Tuning of ORCA on a seed (7) different from the evaluation seed (2024): time horizon at R = d, then the radii
R in {1.0, 1.5, 2.0, 2.5, 3.0} m. Section 5.3 uses R = d and the smallest radius whose true-state bound falls below that
of Proposed on the tuning seed (R = 2.5 m)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import swarmsim as ss


if __name__ == "__main__":
    pr = ss.P(); kw = dict(B=40, N=8, T=20.0, half=6.0)
    o = ss.simulate("Proposed", pr, rng=np.random.default_rng(7), **kw)
    print(f"Proposed (seed 7): wp={o['wp'].mean():.2f} oracle={o['oracle'].mean():.2e}", flush=True)
    for R in [1.0, 1.5, 2.0, 2.5, 3.0]:
        ss.CTRL["ORCA"]["tau_h"] = 2.0; ss.CTRL["ORCA"]["R"] = R
        t0 = time.time()
        o = ss.simulate("ORCA", pr, rng=np.random.default_rng(7), **kw)
        print(f"R={R}: coll={o['collided'].sum()} fail={o['failed'].sum()} minsep={o['minsep'].mean():.2f} "
              f"(min {o['minsep'].min():.2f}) wp={o['wp'].mean():.2f} oracle={o['oracle'].mean():.2e} "
              f"infeas={o['infeas']:.3f} [{time.time()-t0:.0f}s]", flush=True)
