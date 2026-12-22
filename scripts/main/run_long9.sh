#!/bin/bash
# Two-ball GRU longer-training control: 72k steps (3x the main runs), tag grulong2_s0. Usage: run_long9.sh QUEUE_PID
# Waits until that PID (the running run_queue9.sh) has exited, then trains and evaluates. One GPU job at a time.
cd "$(dirname "$(readlink -f "$0")")"; M=
if [ -d ../../src ]; then cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; M=scripts/main/; else export PYTHONPATH=$PWD; fi
mkdir -p logs ckpt6 results6; t=grulong2_s0
while kill -0 "$1" 2>/dev/null; do sleep 30; done
[ -f ckpt6/$t.pt ] || TAG=$t python3 ${M}train6.py gru 0 72000 >> logs/$t.log 2>&1
[ -f ckpt6/$t.pt ] && [ ! -f results6/$t.npz ] && python3 ${M}evaluate6.py ckpt6/$t.pt >> logs/eval6_$t.log 2>&1
echo "LONG9 DONE $t" >> logs/queue9.log
