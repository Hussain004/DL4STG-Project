#!/bin/bash
# H3, one ball. Usage: [EPS=.25 STEPS=24000] run_ss.sh 0 1 2
# Per seed: train the GRU with scheduled sampling (train_ss.py -> gruss_sSEED), evaluate3.py, evaluate_rollout.py.  Then the open-loop evaluation of the baseline gruc_s0..2 (already trained).
# One GPU job at a time. Works in the repo layout and in the flat remote folder. A failed training is skipped (check for a missing .pt afterwards).
cd "$(dirname "$(readlink -f "$0")")"; M=
if [ -d ../../src ]; then cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; M=scripts/main/; else export PYTHONPATH=$PWD; fi
mkdir -p logs3 ckpt3 results3/rollout
for s in "$@"; do
  t=gruss_s$s
  [ -f ckpt3/$t.pt ] || python3 ${M}train_ss.py $s ${STEPS:-24000} >> logs3/$t.log 2>&1
  [ -f ckpt3/$t.pt ] && [ ! -f results3/$t.npz ] && python3 ${M}evaluate3.py ckpt3/$t.pt >> logs3/eval_$t.log 2>&1
  [ -f ckpt3/$t.pt ] && [ ! -f results3/rollout/$t.npz ] && python3 ${M}evaluate_rollout.py ckpt3/$t.pt >> logs3/rollout_$t.log 2>&1
done
for s in 0 1 2; do
  t=gruc_s$s; [ -f ckpt3/$t.pt ] && [ ! -f results3/rollout/$t.npz ] && python3 ${M}evaluate_rollout.py ckpt3/$t.pt >> logs3/rollout_$t.log 2>&1
done
echo "SS DONE $*" >> logs3/queue_ss.log
