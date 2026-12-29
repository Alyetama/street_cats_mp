#!/bin/bash
# Queue the final run behind the trial queue (then_animals.sh): when that
# ends, pick the training list, train c2_final, score it, send the results.
#
# The list: the other-animals add-on list when its trial lost no more than
# MAX_LOSS (2 points) of cats found at 5% dogs against the baseline trial,
# averaged over the 1280 and 1920 whole-frame modes; otherwise the plain
# list. A trial that did not finish or was not scored counts as a loss.
#   bash then_final.sh          wait, then run
#   bash then_final.sh pick     only print the choice from the scores there now
cd /workspace
pick() {
  python - "${MAX_LOSS:-0.02}" <<'PY'
import csv, json, os, sys
loss = float(sys.argv[1])
def cats(run):
    d = json.load(open('/workspace/scores_trials/%s__catdet_tests_v2.json' % run))['modes']
    return [d[m]['operating_point']['cats_found_tolerant']['value'] for m in ('full1280', 'full1920')]
def passes(run):
    p = '/workspace/runs/%s/results.csv' % run
    return sum(1 for _ in csv.DictReader(open(p))) if os.path.exists(p) else 0
choice, why = 'dataset.yaml', ''
try:
    b, a = cats('c1_base'), cats(os.environ.get('ANIMALS_RUN', 'c1_data_animals'))
    n = passes(os.environ.get('ANIMALS_RUN', 'c1_data_animals'))
    diff = sum(a) / 2 - sum(b) / 2
    why = 'baseline %.3f/%.3f, add-on trial %.3f/%.3f, difference %+.3f, %d passes' % (b[0], b[1], a[0], a[1], diff, n)
    if n >= 10 and diff >= -loss:
        choice = 'dataset_train_animals.yaml'
except Exception as e:  # no score, no run: the plain list
    why = 'add-on trial not usable (%s: %s)' % (type(e).__name__, e)
print('%s\t%s' % (choice, why))
PY
}
if [ "${1:-}" = pick ]; then pick; exit; fi
while pgrep -f "then_animals.sh" > /dev/null; do sleep 60; done
got=$(pick); yaml=${got%%$'\t'*}
echo "[final] $(date -u +%F\ %T) training list $yaml: ${got#*$'\t'}" | tee -a logs/queue.log
DATA_YAML=$yaml bash /workspace/run_final.sh
bash /workspace/after_final.sh 2>&1 | tee -a logs/after_final.log
bash /workspace/push_results.sh once 2>&1 | tee -a logs/queue.log
echo "[final] $(date -u +%F\ %T) ALL DONE" | tee -a logs/queue.log
