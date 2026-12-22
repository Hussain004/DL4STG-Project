#!/bin/bash
# re-runs jobs that crashed in the seed queue (e.g. gru:1: GPU Xid 8 at step 20400); waits for run_queue5.sh to finish first, then resumes from .part
cd "$(dirname "$(readlink -f "$0")")/../.."; export PYTHONPATH=$PWD/src:$PWD/scripts/main
while pgrep -f "^/bin/bash .*run_queue5.sh" > /dev/null; do sleep 60; done
scripts/main/run_queue5.sh "$@"
