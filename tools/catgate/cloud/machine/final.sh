#!/bin/bash
# Fit the chosen recipe as the final model and score it on the working half.
#   final.sh NAME '{"res": 448, ...}'     the recipe as train_gate.py keys
# It trains on the training rows only (validation stays held out), exactly as
# the trial it repeats, so its numbers can be set beside the trial's.
cd /workspace
set -a; . /workspace/gate.env; set +a
NAME=${1:?a run name, e.g. final}; RECIPE=${2:?the recipe as JSON}
PY=/workspace/venv/bin/python; LOG=/workspace/logs/gate_search.log
echo "[gate] $(date -u '+%m-%d %H:%M') start $NAME: $RECIPE" | tee -a "$LOG"
$PY /workspace/kit/train_gate.py --pack "$PACK" --out "$GATE_RUNS/$NAME" \
    --params-json "$RECIPE" $TRAIN_ARGS >> "$GATE_RUNS/$NAME.log" 2>&1 \
  && echo "[gate] $(date -u '+%m-%d %H:%M') $NAME finished" | tee -a "$LOG" \
  || { echo "[gate] $(date -u '+%m-%d %H:%M') $NAME FAILED, see $GATE_RUNS/$NAME.log" | tee -a "$LOG"; exit 1; }
$PY /workspace/kit/score_gate.py score --model "$GATE_RUNS/$NAME" --pack "$PACK" --name "$NAME" \
    --out "$GATE_SCORES/$NAME.json" 2>&1 | tee -a "$LOG"
$PY /workspace/kit/score_gate.py compare "$GATE_SCORES/gen1.json" "$GATE_SCORES/$NAME.json" --pack "$PACK" \
    --out "$GATE_SCORES/${NAME}_vs_gen1.json" 2>&1 | tee -a "$LOG"
