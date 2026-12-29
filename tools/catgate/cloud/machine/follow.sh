#!/bin/bash
# Follow whichever trial log is newest.
while :; do
  f=$(ls -t /workspace/gate/runs/*.log 2>/dev/null | head -1)
  if [ -z "$f" ]; then echo "no trial log yet"; sleep 20; continue; fi
  echo "=== $f ==="; timeout 900 tail -n 25 -F "$f"
done
