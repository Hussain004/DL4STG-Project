#!/bin/bash
# Driving view for every checkpoint (6 models x seeds 0-2), one GPU job at a time -> results3/drive/*.npz. Works in the repo layout and in the flat hw2 folder. Logs: logs3/drive_*.log
cd "$(dirname "$(readlink -f "$0")")"; CHK=
[ -d ../../src ] && { cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; CHK=scripts/main/; }
mkdir -p logs3 results3/drive
for k in slot gru ssm tfull t16 t8; do for s in 0 1 2; do
  [ -f results3/drive/${k}c_s${s}.npz ] || python3 ${CHK}evaluate_drive.py ckpt3/${k}c_s${s}.pt >> logs3/drive_${k}c_s${s}.log 2>&1
done; done
