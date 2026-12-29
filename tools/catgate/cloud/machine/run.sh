#!/bin/bash
# Wait for setup, score the first cat gate on the working half of the
# tests (the model to beat), then run the rung files given, in order.
#   run.sh [RUNG.yaml ...]        default: /workspace/kit/gate_r1.yaml
# Starting it again continues: finished trials are skipped, a cut-short one
# resumes from its last finished pass.
cd /workspace
until [ -e /workspace/.setup_done ]; do
  echo "[run] waiting for setup... $(date -u +%H:%M:%S) $(grep '^\[setup\]' logs/setup.log 2>/dev/null | tail -1)"; sleep 30
done
set -a; . /workspace/gate.env; set +a
PY=/workspace/venv/bin/python; LOG=/workspace/logs/gate_search.log
mkdir -p "$GATE_RUNS" "$GATE_SCORES"
if [ -d "$GEN1" ] && [ ! -s "$GATE_SCORES/gen1.json" ]; then
  echo "[gate] $(date -u '+%m-%d %H:%M') scoring the first cat gate" | tee -a "$LOG"
  $PY /workspace/kit/score_gate.py score --model "$GEN1" --pack "$PACK" --name gen1 \
      --out "$GATE_SCORES/gen1.json" 2>&1 | tee -a "$LOG"
fi
[ $# -gt 0 ] || set -- /workspace/kit/gate_r1.yaml
for RUNG in "$@"; do
  echo "[gate] $(date -u '+%m-%d %H:%M') rung file $RUNG" | tee -a "$LOG"
  $PY /workspace/kit/search_gate.py "$RUNG" 2>&1 | tee -a "$LOG"
done
echo "[gate] $(date -u '+%m-%d %H:%M') queue ended" | tee -a "$LOG"
