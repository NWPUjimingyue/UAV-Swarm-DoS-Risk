"""Experiments behind Figs. 3, 5(a)-(b), 7, 8(a), 9 and 10.

Evaluates the two trained policies (needs simdata/ai_train*.pkl from train_policy.py), then runs S1, S2, the acquisition
rules, the higher-order study and the scalability study. Writes simdata/ai_eval.pkl, ai_eval_s25.pkl, s1.pkl, s2.pkl, comm.pkl,
ho.pkl and scal.pkl.
"""
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex, learnpol as lp

P = lambda s: print(s, flush=True)


def ai_eval(train="ai_train", out="ai_eval"):
    tr = pickle.load(open(os.path.join(HERE, "simdata", train + ".pkl"), "rb"))
    pr = ss.P(TJ=0.3, lam=0.5); mg = ss.Margins(pr); res = {}
    nom = lp.make_nominal(tr["theta"], pr.ub)
    for name, ctrl in [("Learned", "Nominal"), ("Learned+J-CBF", "J-CBF"), ("Learned+Proposed", "Proposed")]:
        r = np.random.default_rng(2024)
        o = ss.simulate(ctrl, pr, B=100, N=8, T=20.0, rng=r, half=6.0, mg=mg, nominal=nom, record=True)
        rec = o.pop("rec")
        o["dev_t"] = np.linalg.norm(rec["u"] - rec["unom"], axis=-1).mean(-1).astype(np.float32)
        o["tau_t"] = rec["tau"][:, :, 0, 1].astype(np.float32)
        o["traj"] = rec["p"][:, :3].astype(np.float32)
        o["minsep_t"] = rec["minsep"][:, :3].astype(np.float32)
        o["jam_t"] = rec["jam"][:, :3]
        res[name] = o; del rec
        P(f"AI [{train}] {name:17s} coll={o['collided'].sum()} minsep={o['minsep'].mean():.2f} wp={o['wp'].mean():.2f} "
          f"oracle={o['oracle'].mean():.2e} cert={o['cert'].mean():.4f} slack={o['cert_s'].mean():.4f}")
    pickle.dump(res, open(os.path.join(HERE, "simdata", out + ".pkl"), "wb"))


if __name__ == "__main__":
    ai_eval("ai_train", "ai_eval")              # main policy (Fig. S3)
    ai_eval("ai_train_s25", "ai_eval_s25")      # sensitivity check of Section 5.6
    if "--policies-only" in sys.argv:
        sys.exit(0)
    ex.run_s1(log=P); ex.run_s2(log=P); ex.run_comm(log=P); ex.run_ho(log=P); ex.run_scal(log=P)
