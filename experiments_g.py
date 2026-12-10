
"""Per-vehicle VoSI of Lemma 1(ii) against every-slot acquisition and per-link VoSI (Section 5.6).

Under the per-vehicle rule (acq="uvosi" in swarmsim.simulate), UAV i requests the states of all other UAVs when the
VoSI of one of its links reaches the threshold or its age reaches H, so all its links share one age and the
online bound of Theorem 4 holds for every swarm size. Same seed, batch and arenas as run_cvosi of experiments_c.py:
the arena of Fig. S2 (half-width 6 m) and an arena of four times the area (half-width 12 m).

Usage: python experiments_g.py     (about 5 min on two cores)
Writes simdata/uvosi.pkl and simdata/uvosi_summary.csv and prints the numbers quoted in Section 5.6.
"""
import os, sys, time, pickle, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss, experiments as ex

P = lambda s: print(s, flush=True)
ci = lambda x: 1.96 * np.std(x, ddof=1) / np.sqrt(len(x))
OUT = os.path.join(HERE, "simdata")


def run_uvosi(log=P, B=40, seed=41):
    res = {}
    for half, etas in [(6.0, [0.005, 0.01, 0.02, 0.04, 0.1, 0.3, 1.0]), (12.0, [0.01, 0.1, 0.3, 1.0])]:
        rules = [("every", None), ("vosi", dict(eta=0.01, H=0.4))] + [("uvosi", dict(eta=e, H=0.4)) for e in etas]
        for acq, par in rules:
            pr = ss.P(TJ=0.3, H=0.05 if acq == "every" else 0.4); mg = ss.Margins(pr)
            rng = np.random.default_rng(seed)
            t0 = time.time()
            o = ex.summary(ss.simulate("Proposed", pr, B=B, N=8, T=20.0, rng=rng, half=half, acq=acq, acq_par=par, mg=mg))
            o["seconds"] = time.time() - t0
            res[(half, acq, None if par is None else par["eta"])] = o
            pickle.dump(res, open(os.path.join(OUT, "uvosi.pkl"), "wb"))
    return res


def table(res, log=P):
    rows = []
    for (half, acq, eta), o in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0)):
        rows.append(dict(arena_half_width_m=half, rule=acq, eta=eta, requests_per_link_s=round(o["req_rate"].mean(), 3),
                         share_of_every_slot=round(o["req_rate"].mean() / 19.95, 4), waypoints=round(o["wp"].mean(), 3),
                         waypoints_ci95=round(ci(o["wp"]), 3), accumulated_risk_mean=round(o["cert"].mean(), 5),
                         accumulated_risk_ci95=round(ci(o["cert"]), 5), slack_part=round(o["cert_s"].mean(), 5),
                         infeasible_share=round(float(o["infeas"]), 5), oracle_ledger=float("%.3g" % o["oracle"].mean()),
                         minsep_mean=round(o["minsep"].mean(), 3), minsep_min=round(o["minsep"].min(), 3),
                         failures=int(o["failed"].sum()), collisions=int(o["collided"].sum()), runs=len(o["wp"])))
    with open(os.path.join(OUT, "uvosi_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        log(f"half={r['arena_half_width_m']} {r['rule']:6s} eta={r['eta']} req={r['requests_per_link_s']:.2f} "
            f"share={r['share_of_every_slot']:.3f} wp={r['waypoints']:.2f}+-{r['waypoints_ci95']:.2f} "
            f"risk={r['accumulated_risk_mean']:.4f}+-{r['accumulated_risk_ci95']:.4f} slack={r['slack_part']:.4f} "
            f"infeas={r['infeasible_share']:.4f} oracle={r['oracle_ledger']:.2e} "
            f"minsep={r['minsep_mean']:.2f}/{r['minsep_min']:.2f} fail={r['failures']} coll={r['collisions']}")
    return rows


if __name__ == "__main__":
    table(run_uvosi())
