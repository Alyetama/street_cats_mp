#!/bin/bash
# Wait until the bucket lets this machine read (its address has to be allowed
# first), then run setup. Safe to start before the address is allowed.
L=/workspace/.fetch.list
u=$(awk -F'\t' 'NR==1{print $4}' "$L")
until [ "$(curl -s -o /dev/null --max-time 15 -w '%{http_code}' -r 0-99 "$u")" = 206 ]; do
  echo "[wait] the bucket still refuses this machine ($(date -u +%H:%M:%S))"; sleep 20
done
echo "[wait] the bucket answers; starting setup"
bash /workspace/setup.sh 2>&1 | tee -a /workspace/logs/setup.log
