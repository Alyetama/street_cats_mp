#!/bin/bash
# OPEN THE SEALED HALF. Once, for the model already chosen on the working
# half: scores it and the first cat gate on the sealed crops, each at the
# cut it earned on the working half, and compares them crop by crop.
#   seal.sh NAME            NAME is a run under $GATE_RUNS (e.g. final)
# Every opening is written to /workspace/pack/sealed_openings.jsonl.
cd /workspace
set -a; . /workspace/gate.env; set +a
NAME=${1:?the chosen run}
PY=/workspace/venv/bin/python; LOG=/workspace/logs/gate_search.log
echo "[gate] $(date -u '+%m-%d %H:%M') OPENING THE SEALED HALF for $NAME" | tee -a "$LOG"
for m in "gen1 $GEN1" "$NAME $GATE_RUNS/$NAME"; do
  set -- $m
  $PY /workspace/kit/score_gate.py score --model "$2" --pack "$PACK" --name "$1" \
      --halves dev,continuity,sealed --open-sealed \
      --out "$GATE_SCORES/$1_sealed.json" 2>&1 | tee -a "$LOG" || exit 1
done
$PY /workspace/kit/score_gate.py compare "$GATE_SCORES/gen1_sealed.json" "$GATE_SCORES/${NAME}_sealed.json" \
    --pack "$PACK" --out "$GATE_SCORES/${NAME}_vs_gen1_sealed.json" 2>&1 | tee -a "$LOG"
