#!/bin/bash
# Slot cue check, one GPU job at a time: cue trace (slot, gru, ssm; seeds 0-2), side mass and cue probe (seeds 1-2). Works in the repo layout and in the flat hw2 folder.
# Logs: logs3/slotcheck_{trace,diag,probe}.log. Outputs of the trace: results3/diagnostics/slot_cue_trace_*.npz
cd "$(dirname "$(readlink -f "$0")")"; CHK=
[ -d ../../src ] && { cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; CHK=scripts/checks/; }
mkdir -p logs3
for s in 0 1 2; do for k in slot gru ssm; do SEED=$s KIND=$k python3 ${CHK}slot_cue_trace.py >> logs3/slotcheck_trace.log 2>&1; done; done
for s in 1 2; do SEED=$s python3 ${CHK}cue_diag4.py >> logs3/slotcheck_diag.log 2>&1; done
for s in 1 2; do SEED=$s python3 ${CHK}probe_cue2.py >> logs3/slotcheck_probe.log 2>&1; done
