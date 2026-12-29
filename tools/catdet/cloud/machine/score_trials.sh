#!/bin/bash
# Decision pass: every finished trial and the detector in use today on the
# frozen tests (and the other-animals test when it is on the machine), at the
# sweep's own resolution and at 1920.
cd /workspace; mkdir -p scores_trials logs
set -a; . /workspace/train.env; set +a
M=${MODES:-full1280,full1920}
one() {
  n=$1; w=$2
  [ -f "$w" ] || { echo "[quick] no weights for $n"; return; }
  for t in "$TESTS" ${TESTS_OA:-}; do
    [ -f "$t/tests.json" ] || continue
    o=scores_trials/${n}__$(basename "$t").json
    [ -s "$o" ] && continue
    echo "[quick] $(date -u +%T) $n on $(basename "$t")"
    python /workspace/kit/score_cat.py score --weights "$w" --tests "$t" --modes "$M" --out "$o" \
      > "logs/score_trial_${n}_$(basename "$t").log" 2>&1 || echo "[quick] FAILED $n"
  done
}
one catdet_v1 "$WEIGHTS_CATDET_V1"
for d in /workspace/runs/c1_*/; do
  one "$(basename "$d")" "$d/weights/best.pt"
done
echo "[quick] ALL DONE $(date -u +%T)"
