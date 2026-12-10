# Online collision risk assessment for UAV swarms under denial-of-service attacks

Code and result files of the manuscript

> M. Ji, D. Zhao and Q. Pan, "Online Collision Risk Assessment and Higher-Order Conflicts in Unmanned Aerial Vehicle Swarms under Denial-of-Service Attacks," submitted to *Reliability Engineering & System Safety*.

When a jammer blocks the shared channel of a UAV swarm, each vehicle acts on aged states of its neighbors, which keep maneuvering under jump-diffusion disturbances. The decentralized safety layer of the manuscript evaluates its barrier constraints at the aged predictions with margins that follow the age of information, records every prediction error and every infeasible constraint as a risk rate, and bounds the collision probability of the mission by the expectation of the accumulated risk. The infeasible steps arise from conflicts of at most three neighbors, and the code classifies them by order.

This repository reproduces every result of Section 5 from fixed random seeds, including the disturbance model identified from the WEMUAV flight records and the physics-engine study, and draws the ten figures of the manuscript and the three figures of its Supplementary Material (Fig. 1 is a schematic, Fig. 2 a closed-form construction, Figs. 3–8, 10 and S1–S3 plots of these results and Fig. 9 renderings of the MuJoCo physics engine), together with the bodies of Tables 3 and 4 and of Table S1.

## Requirements

Python 3.10 or later with the packages in `requirements.txt` (the results were produced with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2, with OpenBLAS, and MuJoCo 4.1.0 for the physics-engine study). The figures use the STIX fonts that ship with Matplotlib (the same family as the text and mathematics of the manuscript), so no font needs to be installed; they are saved as PDF with embedded TrueType fonts, at a width of 6.48 in, which the manuscript scales to its text width.

```
pip install -r requirements.txt
```

## Reproducing everything

```
bash reproduce_all.sh
```

The script writes the result files to `simdata/`, the figures to `figs/` and every number quoted in Section 5 to `numbers.txt`. With three of the four steps running in parallel on a two-core cloud machine, they took 7 min (`train_policy.py`), 34 min (`experiments_a.py`), 42 min (`experiments_b.py`) and 14 min (`validation.py`); `experiments_c.py` took 28 min for the stress test, the common VoSI and the step-size check and 14 min for the four further policies, `experiments_d.py` took 7 min and `experiments_h.py` 4 min. `experiments_a.py`, `validation.py`, `experiments_c.py` and the pair `train_policy.py` → `experiments_b.py` are independent and can run in parallel. The engineering validation of Section 5.7 adds 4 min (`flight_records.py`, which needs the flight logs `FLY139.csv` and `FLY140.csv` of the WEMUAV repository in `./wemuav`), 18 min (`experiments_f.py`) and 14 min (`mujoco_swarm.py`, which needs `mujoco` and, without a display, `MUJOCO_GL=egl`).

| Script | Produces | Used in |
|---|---|---|
| `train_policy.py` | `simdata/ai_train.pkl` (main policy, training episodes start 1.5 m apart) and `ai_train_s25.pkl` (sensitivity check, 2.5 m); behaviour cloning and evolution strategies, seed 101 | Table S2 of the Supplementary Material, Section 5.6 |
| `experiments_a.py` | `s3_n8.pkl`, `sweeps.pkl`, `mismatch.pkl` | Figs. 5(c), 6, S1(b)–(c) |
| `experiments_b.py` | `ai_eval.pkl`, `ai_eval_s25.pkl`, `s1.pkl`, `s2.pkl`, `comm.pkl`, `ho.pkl`, `scal.pkl` (`--policies-only` evaluates only the two policies) | Figs. 3, 5(a)–(b), 7, S1(a), S2, S3, Section 5.6 |
| `validation.py` | `valid.pkl` | Figs. 4(a)–(b), tail check of Section 5.2 |
| `experiments_c.py` | `calib.pkl` (stress test), `dt.pkl` (control step), `cvosi.pkl` (common VoSI, a special case of the per-vehicle rules; not quoted in the manuscript), `ai_seeds.pkl` (four further policies, seeds 102–105); each part can be run alone, e.g. `python experiments_c.py calib` | Fig. 4(c), Sections 5.2 and 5.6, Section S3 of the Supplementary Material (control step) |
| `experiments_d.py` | `ablation.pkl` (three ablations of Proposed and the variant with min{Φ, Φ_J}), `sensitivity.pkl` (γ, κ, L, c), `timing.pkl` (computation time), `stats.pkl` (paired Wilcoxon tests with Holm correction, Friedman tests and critical differences); each part can be run alone, e.g. `python experiments_d.py stats`; needs `s3_n8.pkl` and `sweeps.pkl` | Table 3, Table S1 of the Supplementary Material, Section 5.3 |
| `experiments_g.py` | `uvosi.pkl`, `uvosi_summary.csv`: per-vehicle VoSI of Lemma 1(ii) (`acq="uvosi"`), in which a UAV refreshes all its links at once, against every-slot acquisition and per-link VoSI in the arena of Fig. S2 and in an arena of four times the area (40 runs each, thresholds 0.005 to 1.0); prints the numbers quoted in Section 5.6; about 4 min | Section 5.6 |
| `experiments_e.py` | `orca.pkl` (ORCA with $R=1.0$ and $2.5$ m, alone and as the nominal planner of Proposed), `stats_e.pkl` (paired Wilcoxon tests with Holm correction and Friedman tests with critical differences over the 100 runs), `scal_cert.pkl` (online bound of the scalability study with the omitted rows recorded as slacks); `orca_tune.py` chooses the ORCA radius on seed 7 | Table 3, Section 5.6 (the Friedman tests and `fig_cd.py` are an extra diagnostic that the manuscript does not report) |
| `tables_d.py` | `tables/table_compare.tex`, `table_sens.tex`, `table_time.tex` (bodies of Table 3 and of Table S1 of the Supplementary Material, and the timing numbers of Section 5.6) | Tables 3 and S1 |
| `flight_records.py` | `flight.pkl`: hover records of the disturbance acceleration, maximum-likelihood fits, block bootstrap, densities, exponential moments and the calibrated model, from the logs `FLY139.csv` and `FLY140.csv` of the WEMUAV data set (folder `sampleData/EPFL20210420/FLIGHT` of https://github.com/meierkilian/WEMUAV, MIT licence; pass the folder as argument) | Fig. 8(a)–(b), Section 5.7.1 |
| `experiments_f.py` | `replay.pkl`: S3 with $N=8$ under the recorded disturbances amplified by $a_g=1,\dots,6$, four controllers, 100 runs each | Fig. 8(c), Section 5.7.1 |
| `mujoco_swarm.py` | `mujoco.pkl`: rigid-body quadrotor swarms in MuJoCo under the recorded disturbances ($a_g=2$ and $4$, three controllers, 50 runs each) and two recorded runs; `render_figure()` writes the renderings `figs/engine_*.png`; needs the package `mujoco` and an OpenGL context (`MUJOCO_GL=egl` without a display); `python mujoco_swarm.py show` recomputes only the two recorded runs of Fig. 9 (`engine_show.pkl`) and their renderings, in about half a minute | Table 4, Fig. 9, Section 5.7.2 |
| `tables_engine.py` | rows of Table 4 | Table 4 |
| `experiments_h.py` | `budget.pkl`: Proposed in S3 with $N=8$ on the 100 paired runs of Table 3 for relaxation rates $c$ from $2\times10^{-8}$ to $2\times10^{-4}$ s$^{-1}$ (risk budget); about 4 min | Fig. 10(a)–(b), Section 5.8 |
| `fig_budget.py` | Fig. 10; panel (c) pools the stored runs of Proposed of all Monte Carlo experiments in ten groups (identical stored runs are counted once) and prints the failure counts, Clopper–Pearson intervals, true-state bounds and online bounds quoted in Section 5.8 | Fig. 10, Section 5.8 |
| `make_figures.py` | `figs/fig_*.pdf` | Figs. 1–10 and S1–S3 (Fig. 1 is a TikZ schematic without data, compiled from `fig_arch_tikz.tex` with pdflatex; Fig. 2 is computed in closed form) |
| `quoted_numbers.py` | the numbers quoted in Section 5 | text |

## Redrawing the figures from the published result files

The folder `simdata/` holds the result files from which `make_figures.py` redraws Figs. 1–10 and S1–S3 (including `budget.pkl` and `sensitivity.pkl`), the logs of the runs and the engine logs of the two recorded runs of Fig. 9 (`engine_show.pkl`). The folder `figs/` holds the figures of the manuscript and the three MuJoCo renderings `engine_*.png`. Run `python make_figures.py`, which takes about half a minute. The result files are Python pickles, so load only copies obtained from this repository. Six result files are not in the archive: `mujoco.pkl` (Table 4), `ai_seeds.pkl` (four further policies of Section 5.6), `timing.pkl` (computation times of Section 5.6), `stats.pkl`, `scal_cert.pkl` and `cvosi.pkl`. `reproduce_all.sh` writes them, and `quoted_numbers.py` and `tables_engine.py`, which read some of them, run after that script.

## Modules

| File | Content |
|---|---|
| `swarmsim.py` | Model, moment bounds, margins, risk rates, exact 2-D QP (active-set enumeration), slack-minimizing LP fallback, jammer, per-link, per-vehicle and common VoSI, and `simulate()`, which runs a batch of swarms in parallel |
| `experiments.py` | Sweeps, model mismatch, scalability, acquisition rules, higher-order conflicts with the encounter complex, S1 and S2 |
| `learnpol.py` | MLP navigation policy, behaviour cloning and evolution strategies |
| `figstyle.py`, `fig_*.py` | Shared figure style (fonts of the manuscript, light grid, minor ticks, panel labels with titles, shading of bounds above one) and one drawing function per figure |

## Determinism

Every experiment seeds its own `numpy.random.default_rng`; within one experiment all controllers use the same seed, so they see the same initial positions, goals, jamming schedules and disturbances. With the library versions above, a run of `reproduce_all.sh` in an empty folder reproduced every published result file bit for bit, except the wall times. Other NumPy or BLAS builds can change the last digits of floating-point sums; the evolution-strategy training amplifies such differences, so the learned policies of Section 5.6, and only these, may then differ from the published ones. The wall times of Section 5.6 depend on the machine (`python quoted_numbers.py --timing` measures the QP time).

Terminology: in the code and in the stored data, `oracle` is the true-state bound of the manuscript (the middle term of Eq. (36)) and `cert` is the online risk bound (the mean accumulated risk). The log `simdata/log_experiments_e.txt` ends with the traceback of a first attempt at the statistics, which ran before `ablation.pkl` existed; the statistics were then computed separately (`simdata/log_experiments_e_stats.txt`).

## Data

The engineering validation uses two flight logs of the open WEMUAV data set by K. Meier, R. Hann, J. Skaloud and A. Garreau (https://github.com/meierkilian/WEMUAV, MIT licence). The logs are not redistributed here; `simdata/flight.pkl` holds only the statistics derived from them.

## Licence

The code is released under the MIT licence (see `LICENSE`).

## Citation

If you use this code, please cite the manuscript above (see also `CITATION.cff`).
