#!/bin/bash
# The final run. Arguments are the choices the trials settled, as
# ultralytics key=value overrides (and DATA_YAML / WEIGHTS in the
# environment). Restarting this script resumes from the run's last.pt.
#   bash run_final.sh epochs=40
#   DATA_YAML=dataset_train_tiles.yaml bash run_final.sh classes=0
cd /workspace
set -a; . /workspace/train.env; set +a
export RUN_NAME=c2_final
echo "[run] final run starts $(date -u +%F\ %T) $*" | tee -a /workspace/runs/c2_final.log
python /opt/dogdet/train.py "$@" 2>&1 | tee -a /workspace/runs/c2_final.log
echo "[run] final run ended $(date -u +%F\ %T)" | tee -a /workspace/runs/c2_final.log
