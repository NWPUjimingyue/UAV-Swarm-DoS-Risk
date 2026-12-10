"""Replay of the recorded gusts in S3 (Section 5.7.1, Fig. 8(c)).

The disturbance acceleration records of flight_records.py replace the jump-diffusion of the design model: every UAV
receives a record with a random start and a random rotation, amplified by a_g, and all controllers use the calibrated
model with sigma and sigma_J multiplied by a_g. Writes simdata/replay.pkl.
"""
import os, sys, time, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss

AMPS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
CTRLS = ("D-CBF", "S-CBF", "J-CBF", "Proposed")


def gust_tensor(records, a_g, rng, B, N, T, rec_dt=0.1):
    n = int(round(T / rec_dt)) + 2
    out = np.zeros((B, N, n, 2))
    for b in range(B):
        for i in range(N):
            seq = []
            while sum(len(s) for s in seq) < n:
                r = records[rng.integers(len(records))]
                seq.append(r[rng.integers(0, max(1, len(r) - 10)):])
            x = np.concatenate(seq)[:n]
            th = rng.uniform(0, 2 * np.pi)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            out[b, i] = a_g * x @ R.T
    return out


def replay_plant(gusts, dt, rec_dt=0.1):
    def plant(k, p, v, u):
        x = k * dt / rec_dt; i0 = int(np.floor(x)); f = x - i0
        a = gusts[:, :, i0] * (1 - f) + gusts[:, :, i0 + 1] * f
        return p + v * dt, v + (u + a) * dt
    return plant


def main(B=100, N=8, T=20.0, seed=61, out=os.path.join(HERE, "simdata", "replay.pkl")):
    fl = pickle.load(open(os.path.join(HERE, "simdata", "flight.pkl"), "rb"))
    recs, cal = fl["records"], fl["cal"]
    res = {}
    for a_g in AMPS:
        pr = ss.P(sig=a_g * cal["sig"], lam=cal["lam"], sJ=a_g * cal["sJ"])
        for ctrl in CTRLS:
            t0 = time.time()
            rng = np.random.default_rng(seed)                       # same arena, goals and jamming for every controller
            gusts = gust_tensor(recs, a_g, np.random.default_rng(seed + 1), B, N, T)
            o = ss.simulate(ctrl, pr, B, N, T, rng, plant=replay_plant(gusts, pr.dt))
            res[(ctrl, a_g)] = o
            print(f"a_g={a_g:.0f} {ctrl:9s} failed={int(o['failed'].sum()):3d} collided={int(o['collided'].sum()):3d} "
                  f"minsep med {np.median(o['minsep']):.2f} min {o['minsep'].min():.2f} wp {o['wp'].mean():.2f} "
                  f"cert {o['cert'].mean():.3f}  {time.time() - t0:.0f}s", flush=True)
            pickle.dump(res, open(out, "wb"))
    return res


if __name__ == "__main__":
    main()
