#!/bin/bash
# Waits for run_queue3c.sh to finish, then trains + evaluates jobs given as kind:seed:steps (e.g. ssm:0:24000 slot:0:48000).
cd "$(dirname "$(readlink -f "$0")")/../.."; export PYTHONPATH=$PWD/src:$PWD/scripts/main; mkdir -p logs3 ckpt3 results3
while pgrep -f run_queue3c.sh > /dev/null; do sleep 60; done
for job in "$@"; do
  IFS=: read kind seed steps <<< "$job"
  [ -f ckpt3/${kind}c_s${seed}.pt ] || python3 scripts/main/train4.py $kind $seed $steps >> logs3/${kind}c_s${seed}.log 2>&1
  [ -f results3/${kind}c_s${seed}.npz ] || python3 scripts/main/evaluate4.py ckpt3/${kind}c_s${seed}.pt >> logs3/eval_${kind}c_s${seed}.log 2>&1
done
