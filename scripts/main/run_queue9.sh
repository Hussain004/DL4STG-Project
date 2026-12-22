#!/bin/bash
# Two-ball world. Usage: [STEPS=72000 SFX=long] run_queue9.sh gru:0 tfull:0 ...   Each job: train (resumes from .part), then evaluate. One GPU job at a time.
# STEPS overrides the step count (default 24000, slot 48000); SFX is put in the tag (SFX=long -> tfulllong2_s0), so a long run never skips on the short run's files.
# Works in the repo layout and in the flat remote folder. A failed training is skipped (check for a missing .pt afterwards).
cd "$(dirname "$(readlink -f "$0")")"; M=
if [ -d ../../src ]; then cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; M=scripts/main/; else export PYTHONPATH=$PWD; fi
mkdir -p logs ckpt6 results6
for job in "$@"; do
  k=${job%%:*}; s=${job##*:}; n=${STEPS:-24000}; [ -z "$STEPS" ] && [ "$k" = slot ] && n=48000; t=${k}${SFX}2_s$s
  [ -f ckpt6/$t.pt ] || TAG=$t python3 ${M}train6.py $k $s $n >> logs/$t.log 2>&1
  [ -f ckpt6/$t.pt ] && [ ! -f results6/$t.npz ] && python3 ${M}evaluate6.py ckpt6/$t.pt >> logs/eval6_$t.log 2>&1
done
echo "QUEUE9 DONE $*" >> logs/queue9.log
