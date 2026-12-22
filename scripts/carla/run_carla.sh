#!/bin/bash
# On the remote, after the files of scripts/carla are in ~/DL4TSG/project/carla (plan.py, scene.py, selfcheck.py also in ~/DL4TSG/project/hw2) and a physics-only server is up (serve.sh nullrhi 2000).
# usage: ./run_carla.sh N     N = episodes per p (the three values of p get N each)
# stage 1 (GPU): scores of the oracle and all 21 checkpoints.  stage 2 (CARLA, no GPU): closed loop.  Output: plan.npz, out.npz, analysis_carla.txt
set -e
N=${1:-100}; C=~/DL4TSG/project/carla; H=~/DL4TSG/project/hw2
cd $H
CK=$(for m in gruc tfullc ssmc t16c t8c slotc gruss; do for s in 0 1 2; do echo ckpt3/${m}_s$s.pt; done; done)
[ -s $C/plan.npz ] || PYTHONPATH=.:$C python3 plan.py $C/plan.npz $N $CK > $C/plan.log 2>&1
cd $C
[ -s out.npz ] || ./venv/bin/python replay.py spot.json plan.npz out.npz --port 2000 > replay.log 2>&1
python3 analyze_carla.py out.npz > analysis_carla.txt
tail -n 3 analysis_carla.txt
