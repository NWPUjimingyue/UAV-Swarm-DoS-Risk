"""Draw all figures of the manuscript and of its Supplementary Material (Figs. 1-10 and S1-S3) from the files in simdata/.

Usage: python make_figures.py [output folder, default: figs] [figure names, default: all]
Fig. 1 is a schematic and Fig. 2 a closed-form construction; Figs. 3-8, 10 and S1-S3 plot the results of the released scripts
(Fig. 8 from the WEMUAV flight records processed by flight_records.py and the replay of experiments_f.py), and
Fig. 9 places the MuJoCo renderings written by mujoco_swarm.render_figure. The name fig_cd draws the critical-difference
diagrams of experiments_e.py, an extra diagnostic that is not a figure of the manuscript and is drawn only on request.
"""
import os, sys, pickle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def L(name):
    return pickle.load(open(os.path.join(HERE, "simdata", name + ".pkl"), "rb"))


def main(out="figs", only=None):
    import fig_arch, fig_encl, fig_valid, fig_scene, fig_swarm, fig_sweep, fig_cd, fig_comm, fig_mis, fig_ho, fig_ai, fig_real, fig_engine, fig_budget
    out = os.path.join(HERE, out) if not os.path.isabs(out) else out
    os.makedirs(out, exist_ok=True)
    f = lambda n: os.path.join(out, n)
    want = (lambda n: True) if not only else (lambda n: n in only)
    s3 = L("s3_n8") if any(want(n) for n in ("fig_swarm", "fig_ai")) else None
    if want("fig_arch"):
        fig_arch.draw(f("fig_arch.pdf"))                                       # Fig. 1 (schematic, no data)
    if want("fig_enclosure"):
        fig_encl.draw(f("fig_enclosure.pdf"))                                   # Fig. 2 (closed-form, no simulation data)
    if want("fig_scene"):
        fig_scene.draw(f("fig_scene.pdf"), L("s2"))                             # Fig. 3 (stored S2 runs)
    if want("fig_valid"):
        fig_valid.draw(f("fig_valid.pdf"), L("valid"), L("calib"), L("dt"))     # Fig. 4
    if want("fig_swarm"):
        fig_swarm.draw(f("fig_swarm.pdf"), L("s1"), L("s2"), s3)                # Fig. 5
    if only and "fig_cd" in only:
        fig_cd.draw(f("fig_cd.pdf"), L("stats_e"))                              # extra diagnostic (rank test, experiments_e.py)
    if want("fig_sweep"):
        fig_sweep.draw(f("fig_sweep.pdf"), L("sweeps"))                         # Fig. 6
    if want("fig_comm"):
        fig_comm.draw(f("fig_comm.pdf"), L("comm"), L("uvosi"))                 # Fig. S2 (uvosi.pkl from experiments_g.py)
    if want("fig_mis"):
        fig_mis.draw(f("fig_mis.pdf"), L("mismatch"), L("scal"))                # Fig. S1
    if want("fig_ho"):
        fig_ho.draw(f("fig_ho.pdf"), L("ho"))                                   # Fig. 7
    if want("fig_ai"):
        fig_ai.draw(f("fig_ai.pdf"), L("ai_eval"), s3["Proposed"])              # Fig. S3
    if want("fig_real"):
        fig_real.draw(f("fig_real.pdf"), L("flight"), L("replay"))              # Fig. 8
    if want("fig_engine"):
        fig_engine.draw(f("fig_engine.pdf"), folder=os.path.join(HERE, "figs"))  # Fig. 9 (MuJoCo renderings)
    if want("fig_budget"):
        fig_budget.draw(f("fig_budget.pdf"))                                    # Fig. 10 (budget.pkl from experiments_h.py)
    print("figures written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "figs", set(sys.argv[2:]) or None)
