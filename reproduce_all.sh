#!/bin/bash
# Reproduce every result of Section 5 and all figures of the manuscript from scratch.
# Measured on a 2-core cloud machine with three steps in parallel: train_policy 7 min, experiments_a 34 min,
# experiments_b 42 min, validation 14 min, experiments_c 28 min (calib, cvosi, dt) plus 14 min (seeds), experiments_d 7 min.
# experiments_a, validation, experiments_c and the pair (train_policy, experiments_b) are independent and can run in parallel.
set -e
cd "$(dirname "$0")"
mkdir -p simdata figs
python train_policy.py | tee simdata/log_train_policy.txt
python experiments_b.py | tee simdata/log_experiments_b.txt
python experiments_a.py | tee simdata/log_experiments_a.txt
python validation.py | tee simdata/log_validation.txt
python experiments_c.py | tee simdata/log_experiments_c.txt
python experiments_d.py | tee simdata/log_experiments_d.txt   # ablation, sensitivity, timing, statistics (needs the results of experiments_a)
python orca_tune.py | tee simdata/log_orca_tune.txt                # ORCA radius on the tuning seed 7
python experiments_e.py | tee simdata/log_experiments_e.txt     # ORCA, rank tests over runs, online bound of the scalability study
python experiments_g.py | tee simdata/log_experiments_g.txt     # per-vehicle VoSI of Lemma 1(ii) (Section 5.6), 4 min
python experiments_h.py | tee simdata/log_experiments_h.txt     # risk budget over four decades of c (Section 5.8), 4 min
python tables_d.py > simdata/log_tables_d.txt                   # LaTeX bodies of Tables 3 and S1
# Engineering validation (Section 5.7): WEMUAV flight logs FLY139.csv and FLY140.csv in ./wemuav
# (sampleData/EPFL20210420/FLIGHT of https://github.com/meierkilian/WEMUAV)
python flight_records.py wemuav | tee simdata/log_flight_records.txt     # disturbance model, 4 min
python experiments_f.py | tee simdata/log_experiments_f.txt              # replay of the recorded disturbances, 18 min
MUJOCO_GL=egl python -c "import mujoco_swarm as m; m.render_figure(m.main())" | tee simdata/log_mujoco.txt   # physics engine, 14 min
python tables_engine.py > simdata/log_tables_engine.txt          # rows of Table 4
python make_figures.py figs
python quoted_numbers.py > numbers.txt
echo "Done: figures in figs/, quoted numbers in numbers.txt"
