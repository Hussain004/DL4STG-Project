#!/bin/bash
# One GPU job at a time, in this order (the 10.5 h slotu training goes last). Works in the repo layout and in the flat hw2 folder.
#  1. belief metrics + position/velocity probe for every checkpoint -> results3/belief/*.npz, logs3/belief_*.log; seed-0 side mass -> logs3/slotcheck_diag.log
#  2. seeds 1-2 of gru/tfull/ssm/t16/t8 were evaluated with CHUNK=25 (14,400 events): redo with the default 50 (28,800, same draws as everything else); old files -> results3/superseded/chunk25/
#  3. slotu (Slot with the cue cell NOT masked in its reconstruction loss): train, then A/F, driving view, the three cue checks (logs3/slotu_check.log) and the belief metrics
cd "$(dirname "$(readlink -f "$0")")"; M=; C=
[ -d ../../src ] && { cd ../..; export PYTHONPATH=$PWD/src:$PWD/scripts/main; M=scripts/main/; C=scripts/checks/; }
mkdir -p logs3 results3/drive results3/belief results3/superseded/chunk25; unset CHUNK
belief() { [ -f ckpt3/$1.pt ] && [ ! -f results3/belief/$1.npz ] && python3 ${M}evaluate_belief.py ckpt3/$1.pt >> logs3/belief_$1.log 2>&1; }
for k in gru slot ssm tfull t16 t8; do for s in 0 1 2; do belief ${k}c_s${s}; done; done
grep -q "^s0 slot" logs3/slotcheck_diag.log 2>/dev/null || SEED=0 python3 ${C}cue_diag4.py >> logs3/slotcheck_diag.log 2>&1      # seed-0 side mass (only seeds 1-2 were logged)
for k in gru tfull ssm t16 t8; do for s in 1 2; do
  f=${k}c_s${s}.npz
  [ -f results3/superseded/chunk25/$f ] && [ -f results3/$f ] && continue
  [ -f results3/$f ] && mv results3/$f results3/superseded/chunk25/$f
  python3 ${M}evaluate4.py ckpt3/${k}c_s${s}.pt >> logs3/eval50_${k}c_s${s}.log 2>&1
done; done
[ -f ckpt3/slotuc_s0.pt ] || python3 ${M}train4.py slotu 0 48000 >> logs3/slotuc_s0.log 2>&1
if [ -f ckpt3/slotuc_s0.pt ]; then
  [ -f results3/slotuc_s0.npz ] || python3 ${M}evaluate4.py ckpt3/slotuc_s0.pt >> logs3/eval_slotuc_s0.log 2>&1
  [ -f results3/drive/slotuc_s0.npz ] || python3 ${M}evaluate_drive.py ckpt3/slotuc_s0.pt >> logs3/drive_slotuc_s0.log 2>&1
  if ! grep -q DONE logs3/slotu_check.log 2>/dev/null; then
    SEED=0 KINDS=slotu python3 ${C}cue_diag4.py >> logs3/slotu_check.log 2>&1
    SEED=0 KINDS=slotu python3 ${C}probe_cue2.py >> logs3/slotu_check.log 2>&1
    SEED=0 KIND=slotu python3 ${C}slot_cue_trace.py >> logs3/slotu_check.log 2>&1 && echo DONE >> logs3/slotu_check.log
  fi
  belief slotuc_s0
fi
echo QUEUE8 DONE >> logs3/queue8.log
