#!/bin/bash
# Overnight queue, one GPU job at a time. Usage: [NS="0 1 2"] [SS5="0 1 2"] run_skip.sh
# NS : the GRU without its deepest skip (train_ns.py -> grund_sSEED), then evaluate3.py and evaluate_rollout.py through skipnet.py (they must build NetNS).
# SS5: scheduled sampling at a second share (EPS=.5 SUF=5 train_ss.py -> gruss5_sSEED), then evaluate3.py and evaluate_rollout.py.
# Finished work is skipped and training resumes from its .part, so the queue can be started again after a reboot. A failed job is skipped (check for missing files afterwards).
cd "$(dirname "$(readlink -f "$0")")"; M=
if [ -d ../../src ]; then cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; M=scripts/main/; else export PYTHONPATH=$PWD; fi
mkdir -p logs3 ckpt3 results3/rollout
for s in ${NS-0 1 2}; do
  t=grund_s$s
  [ -f ckpt3/$t.pt ] || python3 ${M}train_ns.py $s ${STEPS:-24000} >> logs3/$t.log 2>&1
  [ -f ckpt3/$t.pt ] && [ ! -f results3/$t.npz ] && python3 ${M}skipnet.py ${M}evaluate3.py ckpt3/$t.pt >> logs3/eval_$t.log 2>&1
  [ -f ckpt3/$t.pt ] && [ ! -f results3/rollout/$t.npz ] && python3 ${M}skipnet.py ${M}evaluate_rollout.py ckpt3/$t.pt >> logs3/rollout_$t.log 2>&1
done
echo "NS DONE" >> logs3/queue_skip.log
for s in ${SS5-0 1 2}; do
  t=gruss5_s$s
  [ -f ckpt3/$t.pt ] || EPS=.5 SUF=5 python3 ${M}train_ss.py $s ${STEPS:-24000} >> logs3/$t.log 2>&1
  [ -f ckpt3/$t.pt ] && [ ! -f results3/$t.npz ] && python3 ${M}evaluate3.py ckpt3/$t.pt >> logs3/eval_$t.log 2>&1
  [ -f ckpt3/$t.pt ] && [ ! -f results3/rollout/$t.npz ] && python3 ${M}evaluate_rollout.py ckpt3/$t.pt >> logs3/rollout_$t.log 2>&1
done
echo "SKIP QUEUE DONE" >> logs3/queue_skip.log
