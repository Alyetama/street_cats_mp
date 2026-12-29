#!/bin/bash
# On this PC, after the uploads: write the two link lists the rented machine
# needs, so no account key ever goes there.
#
#   STORE=<remote>:<bucket>/<prefix> DOGDET=<remote>:<bucket>/<key of the dog weights> \
#     [RUNS=<remote>:<bucket>/<prefix for results>] make_lists.sh OUTDIR [DAYS]
#
#   OUTDIR/fetch.list  expiring download links (rclone link) for the dataset
#                      tar, the tests tar and the three start weights, with
#                      the sha256 each must have
#   OUTDIR/put.list    upload-only links (presign_put.py) for the files a run
#                      leaves behind, under RUNS/<RUNS_NAME>/ (RUNS defaults to
#                      STORE/runs, RUNS_NAME to vast_<today>)
#
# STORE holds: catdet_tiles_v2.tar(.sha256), catdet_tests_v2.tar(.sha256),
# weights/yolo26x.pt, weights/catdet_v1.pt. Both lists hold signed links:
# they are written mode 600 and belong in no repository.
set -euo pipefail
: "${STORE:?set STORE=<remote>:<bucket>/<prefix>}"
: "${DOGDET:?set DOGDET=<remote>:<bucket>/<key of the dog detector weights>}"
OUT=${1:?give an output directory}; DAYS=${2:-6}
RUNS_NAME=${RUNS_NAME:-vast_$(date +%Y%m%d)}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; umask 077
sha() { rclone cat "$1.sha256" 2>/dev/null | awk '{print $1}' | grep -E '^[0-9a-f]{64}$' || echo -; }
{
  printf 'yolo26x.pt\tweights\t-\t%s\n' "$(rclone link --expire ${DAYS}d "$STORE/weights/yolo26x.pt")"
  printf 'catdet_v1.pt\tweights\t-\t%s\n' "$(rclone link --expire ${DAYS}d "$STORE/weights/catdet_v1.pt")"
  printf 'dogdet.pt\tweights\t-\t%s\n' "$(rclone link --expire ${DAYS}d "$DOGDET")"
  printf 'catdet_tiles_v2.tar\tdata\t%s\t%s\n' "$(sha "$STORE/catdet_tiles_v2.tar")" "$(rclone link --expire ${DAYS}d "$STORE/catdet_tiles_v2.tar")"
  printf 'catdet_tests_v2.tar\ttests\t%s\t%s\n' "$(sha "$STORE/catdet_tests_v2.tar")" "$(rclone link --expire ${DAYS}d "$STORE/catdet_tests_v2.tar")"
  # the other-animals add-on and its test, when they were uploaded
  have=$(rclone lsf "$STORE")
  if echo "$have" | grep -qx 'catdet_tiles_v2_animals.tar'; then
    printf 'catdet_tiles_v2_animals.tar\tdata\t%s\t%s\n' "$(sha "$STORE/catdet_tiles_v2_animals.tar")" "$(rclone link --expire ${DAYS}d "$STORE/catdet_tiles_v2_animals.tar")"
  fi
  if echo "$have" | grep -qx 'catdet_tests_oa_v1.tar'; then
    printf 'catdet_tests_oa_v1.tar\ttests\t%s\t%s\n' "$(sha "$STORE/catdet_tests_oa_v1.tar")" "$(rclone link --expire ${DAYS}d "$STORE/catdet_tests_oa_v1.tar")"
  fi
} > "$OUT/fetch.list"
echo "wrote $OUT/fetch.list ($(wc -l < "$OUT/fetch.list") links, valid $DAYS days)"
# what a run leaves behind: name <TAB> path on the machine <TAB> key under RUNS/<RUNS_NAME>
{
  for r in c1_base c1_cat_only c1_init_dogdet c1_tiles_only c1_bg_capped c1_data_animals c2_final; do
    for f in results.csv args.yaml weights/best.pt weights/last.pt; do
      printf '%s/%s\t/workspace/runs/%s/%s\t%s/%s\n' "$r" "$f" "$r" "$f" "$r" "$f"
    done
    printf '%s/train.log\t/workspace/runs/%s.log\t%s/train.log\n' "$r" "$r" "$r"
    for t in catdet_tests_v2 catdet_tests_oa_v1; do
      printf 'scores_trials/%s/%s\t/workspace/scores_trials/%s__%s.json\tscores_trials/%s__%s.json\n' "$r" "$t" "$r" "$t" "$r" "$t"
    done
  done
  for t in catdet_tests_v2 catdet_tests_oa_v1; do
    for n in c2_final catdet_v1; do
      printf 'scores/%s/%s\t/workspace/scores/%s__%s.json\tscores/%s__%s.json\n' "$n" "$t" "$n" "$t" "$n" "$t"
    done
    printf 'scores_trials/catdet_v1/%s\t/workspace/scores_trials/catdet_v1__%s.json\tscores_trials/catdet_v1__%s.json\n' "$t" "$t" "$t"
  done
  printf 'c1_summary.json\t/workspace/runs/c1_summary.json\tc1_summary.json\n'
  printf 'c1_summary.txt\t/workspace/runs/c1_summary.txt\tc1_summary.txt\n'
} > "$OUT/put.plan"
RUNS=${RUNS:-$STORE/runs}
remote=${RUNS%%:*}; path=${RUNS#*:}
rclone config dump | python3 "$HERE/presign_put.py" "$remote" "$path/$RUNS_NAME" "$OUT/put.list" $((DAYS*86400)) "$OUT/put.plan"
echo "results will land under $RUNS/$RUNS_NAME/"
