"""Train the learned navigation policies of Section 5.6 (behaviour cloning, then evolution strategies).

The main policy is trained on episodes whose UAVs start at least 1.5 m apart (simdata/ai_train.pkl); the policy of the
sensitivity check is trained on episodes that start 2.5 m apart, as the evaluation episodes do
(simdata/ai_train_s25.pkl). Both use seed 101; experiments_c.py trains four further policies with seeds 102-105.
experiments_b.py evaluates the first two and must run afterwards.
"""
import os, sys, time, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, learnpol as lp

POLICIES = [(1.5, "ai_train"), (2.5, "ai_train_s25")]


def train(minsep, log=print, seed=101):
    lp.TRAIN_MINSEP = minsep
    pr = ss.P(TJ=0.3, lam=0.5)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    X, Y = lp.bc_dataset(pr, rng, B=48)
    theta0, mse = lp.bc_train(X, Y, rng, epochs=40)
    log(f"[start spacing {minsep} m, seed {seed}] BC: {len(X)} samples, mse={mse:.4f}, {time.time() - t0:.0f}s")
    R0 = lp.rollout_returns(theta0[None], pr, rng, eps_per=16)
    log(f"BC policy: return={R0[0][0]:.3f} wp={R0[1][0]:.2f} col={R0[2][0]:.3f}")
    theta, hist = lp.es_train(theta0, pr, rng, iters=50, pop=16, sigma=0.04, lr=0.02, eps_per=4, log=log)
    log(f"ES done {time.time() - t0:.0f}s")
    return dict(theta0=theta0, theta=theta, hist=hist, bc_mse=mse, bc_eval=R0, train_minsep=minsep, seed=seed)


def main(log=print):
    os.makedirs(os.path.join(HERE, "simdata"), exist_ok=True)
    for minsep, name in POLICIES:
        out = train(minsep, log)
        pickle.dump(out, open(os.path.join(HERE, "simdata", name + ".pkl"), "wb"))


if __name__ == "__main__":
    main(log=lambda s: print(s, flush=True))
