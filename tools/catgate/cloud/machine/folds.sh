#!/bin/bash
# The doubtful-click step: five held-out fits, the flag list, then the two
# trials that drop or down-weight the flagged crops.
cd /workspace
set -a; . /workspace/gate.env; set +a
PY=/workspace/venv/bin/python; LOG=/workspace/logs/gate_search.log
$PY /workspace/kit/search_gate.py /workspace/kit/gate_folds.yaml 2>&1 | tee -a "$LOG"
$PY /workspace/kit/flags_gate.py --runs "$GATE_RUNS" --rung f --pack "$PACK" \
    --out /workspace/gate/flags.json 2>&1 | tee -a "$LOG" || exit 1
$PY /workspace/kit/search_gate.py /workspace/kit/gate_r2.yaml 2>&1 | tee -a "$LOG"
