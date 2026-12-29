#!/bin/bash
# On this PC: tar what the rented machine needs besides the crop pack.
#   GEN1=<directory of the first cat gate> pack_extras.sh OUTDIR
#
#   OUTDIR/hf_dinov3_vitl16.tar   the DINOv3 ViT-L weights, as the local
#   OUTDIR/hf_dinov3_vitb16.tar   Hugging Face cache holds them (and ViT-B)
#   OUTDIR/catgate_gen1.tar          config.json + trainable.pt of that gate
# each with a .sha256 beside it. Nothing is uploaded here.
set -euo pipefail
: "${GEN1:?set GEN1=<directory of the first cat gate>}"
OUT=${1:?give an output directory}; mkdir -p "$OUT"
HUB=${HF_HOME:-$HOME/.cache/huggingface}/hub
for m in vitl16 vitb16; do
  d=models--facebook--dinov3-$m-pretrain-lvd1689m
  [ -d "$HUB/$d" ] || { echo "no $HUB/$d"; exit 1; }
  # the snapshot's files themselves, not the cache's links to its blob store
  # (the links point outside this directory and would unpack to nothing)
  tar -chf "$OUT/hf_dinov3_$m.tar" -C "$HUB" "$d/snapshots" "$d/refs"
  [ "$(stat -c %s "$OUT/hf_dinov3_$m.tar")" -gt 100000000 ] || { echo "hf_dinov3_$m.tar holds no weights"; exit 1; }
done
for f in config.json trainable.pt; do [ -s "$GEN1/$f" ] || { echo "no $GEN1/$f"; exit 1; }; done
# on the machine the model sits in /workspace/models/catgate_gen1
tar -cf "$OUT/catgate_gen1.tar" -C "$GEN1" --transform 's,^,catgate_gen1/,' config.json trainable.pt
for f in hf_dinov3_vitl16.tar hf_dinov3_vitb16.tar catgate_gen1.tar; do
  (cd "$OUT" && sha256sum "$f" > "$f.sha256"); ls -la "$OUT/$f"
done
