#!/bin/bash
# On the rented machine: fetch the weights, the tile dataset and the frozen
# tests from expiring links, verify, unpack. Safe to run again: finished
# items are skipped. /workspace/.fetch.list has one line per item:
#   name <TAB> kind <TAB> sha256 or - <TAB> url
# kind: data (a tar unpacked into /workspace/data), tests (a tar unpacked
# into /workspace/tests) or weights (a file kept as /workspace/weights/<name>).
set -uo pipefail
cd /workspace
mkdir -p weights dl data tests runs logs scores .ultralytics/Ultralytics
L=/workspace/.fetch.list
fail=0
while IFS=$'\t' read -r name kind want url; do
  case "$kind" in
    data)    out=/workspace/data;  dest=/workspace/dl/$name; mark=/workspace/data/.unpacked_$name ;;
    tests)   out=/workspace/tests; dest=/workspace/dl/$name; mark=/workspace/tests/.unpacked_$name ;;
    weights) out=;                 dest=/workspace/weights/$name; mark=$dest ;;
    *) echo "[setup] $name: unknown kind $kind"; fail=1; continue ;;
  esac
  if [ -e "$mark" ] && [ ! -e "$dest.part" ]; then echo "[setup] $name: already in place"; continue; fi
  echo "[setup] $name: downloading $(date -u +%H:%M:%S)"
  if ! curl -fL --retry 8 --retry-delay 5 --retry-all-errors -C - -o "$dest.part" "$url"; then
    echo "[setup] $name: DOWNLOAD FAILED"; fail=1; continue
  fi
  if [ "$want" != "-" ]; then
    echo "[setup] $name: checking sha256"
    got=$(sha256sum "$dest.part" | awk '{print $1}')
    if [ "$got" != "$want" ]; then echo "[setup] $name: SHA256 MISMATCH got $got"; fail=1; continue; fi
    echo "[setup] $name: sha256 ok"
  fi
  if [ -n "$out" ]; then
    echo "[setup] $name: unpacking $(date -u +%H:%M:%S)"
    if tar -xf "$dest.part" -C "$out" --no-same-owner --no-same-permissions; then
      rm -f "$dest.part"; touch "$mark"
    else echo "[setup] $name: UNPACK FAILED"; fail=1; continue; fi
  else
    mv "$dest.part" "$dest"
  fi
  echo "[setup] $name: done $(date -u +%H:%M:%S)"
done < "$L"
if [ "$fail" = 0 ]; then rm -f "$L"; touch /workspace/.setup_done; echo "[setup] ALL DONE"; else echo "[setup] FINISHED WITH FAILURES"; fi
df -h /workspace | tail -1
