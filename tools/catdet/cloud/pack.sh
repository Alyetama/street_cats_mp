#!/bin/bash
# Tar a built dataset or packed test directory, with its sha256 beside it:
#   pack.sh DIR [DIR ...]   ->   DIR.tar and DIR.tar.sha256
set -euo pipefail
for d in "$@"; do
  d=${d%/}; n=$(basename "$d")
  [ -d "$d" ] || { echo "not a directory: $d"; exit 1; }
  echo "packing $n"
  tar -cf "$d.tar.part" -C "$(dirname "$d")" --exclude='*.cache' "$n"
  mv "$d.tar.part" "$d.tar"
  sha256sum "$d.tar" | awk '{print $1}' > "$d.tar.sha256"
  echo "$n.tar: $(du -h "$d.tar" | cut -f1), sha256 $(cat "$d.tar.sha256")"
done
