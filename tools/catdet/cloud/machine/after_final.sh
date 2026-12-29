#!/bin/bash
# When the final run ends, score it and the detector in use today on the
# frozen tests in every sweep mode, so the machine does not sit idle first.
cd /workspace; mkdir -p scores logs
set -a; . /workspace/train.env; set +a
until grep -q '^\[run\] final run ended' /workspace/runs/c2_final.log 2>/dev/null; do sleep 120; done
M=full1280,full1920,full2560,tiles1280
one() {
  n=$1; w=$2
  [ -f "$w" ] || { echo "[after] no weights for $n"; return; }
  for t in "$TESTS" ${TESTS_OA:-}; do
    [ -f "$t/tests.json" ] || continue
    o=scores/${n}__$(basename "$t").json
    [ -s "$o" ] && continue
    echo "[after] $(date -u +%T) start $n on $(basename "$t")"
    python /workspace/kit/score_cat.py score --weights "$w" --tests "$t" --modes $M --out "$o" \
      > "logs/score_${n}_$(basename "$t").log" 2>&1 && echo "[after] $(date -u +%T) done $n" || echo "[after] FAILED $n"
  done
}
one c2_final /workspace/runs/c2_final/weights/best.pt &
one catdet_v1 "$WEIGHTS_CATDET_V1" &
wait
echo "[after] ALL DONE $(date -u +%F\ %T)"
