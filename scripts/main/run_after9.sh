#!/bin/bash
# Waits for the GRU job (run_queue9.sh gru:0) to finish, then: baselines, and seed 0 of the other five models (Slot last, ~11 h). One GPU job at a time.
cd "$(dirname "$(readlink -f "$0")")"; M=
if [ -d ../../src ]; then cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; M=scripts/main/; else export PYTHONPATH=$PWD; fi
mkdir -p logs results6
while pgrep -f "^/bin/bash ./run_queue9.sh gru:0" > /dev/null; do sleep 30; done
[ -f results6/copy2_s0.npz ] || python3 ${M}evaluate_baselines6.py >> logs/baselines6.log 2>&1
${M:-./}run_queue9.sh tfull:0 t16:0 t8:0 ssm:0 slot:0
