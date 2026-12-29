#!/bin/bash
# On this PC, after upload.sh: write the two link lists the rented machine
# needs, so no account key ever goes there.
#
#   STORE=<remote>:<bucket>/<prefix> PACK_TAR=<name of the pack tar> \
#     [RUNS=<remote>:<bucket>/<prefix for results>] make_lists.sh OUTDIR [DAYS]
#
#   OUTDIR/fetch.list  expiring download links (rclone link) for the pack,
#                      the DINOv3 weights and the first cat gate, with
#                      the sha256 each must have
#   OUTDIR/put.list    upload-only links (presign_put.py) for the files a run
#                      leaves behind, under RUNS/<RUNS_NAME>/ (RUNS defaults to
#                      STORE/runs, RUNS_NAME to vast_<today>)
#
# Both lists hold signed links: they are written mode 600 and belong in no
# repository.
set -euo pipefail
: "${STORE:?set STORE=<remote>:<bucket>/<prefix>}"
: "${PACK_TAR:?set PACK_TAR=<name of the pack tar in STORE>}"
OUT=${1:?give an output directory}; DAYS=${2:-6}
RUNS_NAME=${RUNS_NAME:-vast_$(date +%Y%m%d)}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
mkdir -p "$OUT"; umask 077
sha() { rclone cat "$1.sha256" 2>/dev/null | awk '{print $1}' | grep -E '^[0-9a-f]{64}$' || echo -; }
line() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$(sha "$STORE/$1")" "$(rclone link --expire ${DAYS}d "$STORE/$1")"; }
{
  # the small one first: wait_setup.sh probes the first link
  line catgate_gen1.tar model
  line hf_dinov3_vitl16.tar hf
  line hf_dinov3_vitb16.tar hf
  line "$PACK_TAR" pack
} > "$OUT/fetch.list"
echo "wrote $OUT/fetch.list ($(wc -l < "$OUT/fetch.list") links, valid $DAYS days)"
"$PY" "$HERE/plan_put.py" "$HERE"/gate_r1.yaml "$HERE"/gate_folds.yaml "$HERE"/gate_r2.yaml \
    --final final --final final_b > "$OUT/put.plan"
RUNS=${RUNS:-$STORE/runs}
remote=${RUNS%%:*}; path=${RUNS#*:}
rclone config dump | "$PY" "$HERE/presign_put.py" "$remote" "$path/$RUNS_NAME" "$OUT/put.list" $((DAYS*86400)) "$OUT/put.plan"
echo "results will land under $RUNS/$RUNS_NAME/"
