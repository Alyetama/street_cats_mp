#!/bin/bash
# Wait for setup, then run the trial rung. Restarting continues the rung:
# finished trials are skipped, a cut-short one resumes from its last.pt.
cd /workspace
until [ -e /workspace/.setup_done ]; do
  echo "[run] waiting for setup... $(date -u +%H:%M:%S) $(grep '^\[setup\]' logs/setup.log | tail -1)"; sleep 30
done
set -a; . /workspace/train.env; set +a
RUNG=${1:-/workspace/kit/search_c1.yaml}
echo "[run] starting rung $(date -u +%F\ %T)"
python /opt/dogdet/search.py "$RUNG" 2>&1 | tee -a /workspace/logs/search_c1.log
echo "[run] rung ended $(date -u +%F\ %T)" | tee -a /workspace/logs/search_c1.log
