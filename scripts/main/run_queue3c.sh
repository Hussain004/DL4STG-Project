#!/bin/bash
# cue-free-weight models: tag kind+c (gruc_s0 ...). Trains, then evaluates each model right away. Finished checkpoints are skipped, unfinished runs resume from .part.
cd "$(dirname "$(readlink -f "$0")")/../.."; export PYTHONPATH=$PWD/src:$PWD/scripts/main; mkdir -p logs3 ckpt3 results3
for job in "$@"; do
  kind=${job%%:*}; seed=${job##*:}
  [ -f ckpt3/${kind}c_s${seed}.pt ] || CUEFREE=1 python3 scripts/main/train3.py $kind $seed 24000 >> logs3/${kind}c_s${seed}.log 2>&1
  [ -f results3/${kind}c_s${seed}.npz ] || python3 scripts/main/evaluate3.py ckpt3/${kind}c_s${seed}.pt >> logs3/eval_${kind}c_s${seed}.log 2>&1
done
