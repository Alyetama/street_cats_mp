#!/bin/bash
# On this PC: copy the pack and the extras to object storage. THIS UPLOADS.
#   STORE=<remote>:<bucket>/<prefix> upload.sh PACK.tar EXTRAS_DIR
# PACK.tar is what build_gate2.py pack --tar wrote (with PACK.tar.sha256
# beside it); EXTRAS_DIR is what pack_extras.sh wrote.
set -euo pipefail
: "${STORE:?set STORE=<remote>:<bucket>/<prefix>}"
PACK=${1:?the pack tar}; EX=${2:?the extras directory}
for f in "$PACK" "$PACK.sha256" "$EX"/hf_dinov3_vitl16.tar "$EX"/hf_dinov3_vitb16.tar "$EX"/catgate_gen1.tar; do
  [ -s "$f" ] || { echo "missing $f"; exit 1; }
done
rclone copy --progress --s3-chunk-size 64M "$PACK" "$STORE/"
rclone copy "$PACK.sha256" "$STORE/"
for f in hf_dinov3_vitl16.tar hf_dinov3_vitb16.tar catgate_gen1.tar; do
  rclone copy --progress "$EX/$f" "$STORE/"; rclone copy "$EX/$f.sha256" "$STORE/"
done
rclone lsl "$STORE/"
