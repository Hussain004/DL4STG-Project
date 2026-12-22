#!/bin/bash
# Seed queue, kind:seed pairs (e.g. gru:1 ssm:1). Cue-free weights; ssm goes through train4/evaluate4, the rest through train3/evaluate3. Skips finished work, resumes .part files.
# CHUNK=25 halves the evaluation memory so a small test can share the GPU.
cd "$(dirname "$(readlink -f "$0")")/../.."; export PYTHONPATH=$PWD/src:$PWD/scripts/main; mkdir -p logs3 ckpt3 results3; export CHUNK=25 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for job in "$@"; do
  kind=${job%%:*}; seed=${job##*:}
  if [ $kind = ssm ]; then TR="python3 scripts/main/train4.py $kind $seed 24000"; EV="python3 scripts/main/evaluate4.py"; else TR="python3 scripts/main/train3.py $kind $seed 24000"; EV="python3 scripts/main/evaluate3.py"; fi
  [ -f ckpt3/${kind}c_s${seed}.pt ] || CUEFREE=1 $TR >> logs3/${kind}c_s${seed}.log 2>&1
  [ -f results3/${kind}c_s${seed}.npz ] || $EV ckpt3/${kind}c_s${seed}.pt >> logs3/eval_${kind}c_s${seed}.log 2>&1
done
