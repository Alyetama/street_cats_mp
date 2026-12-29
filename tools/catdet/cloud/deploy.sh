#!/bin/bash
# Copy the kit and the two link lists onto the rented machine (small files
# only; the data comes through the links).
#   deploy.sh HOST SSH_PORT SSH_KEY LISTS_DIR
# LISTS_DIR is where make_lists.sh wrote fetch.list and put.list.
set -euo pipefail
HOST=${1:?host}; PORT=${2:?ssh port}; KEY=${3:?ssh key}; LISTS=${4:?directory with fetch.list and put.list}
HERE=$(cd "$(dirname "$0")" && pwd)
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -p "$PORT" "root@$HOST")
SCP=(scp -q -i "$KEY" -o IdentitiesOnly=yes -P "$PORT")
for f in fetch.list put.list; do [ -s "$LISTS/$f" ] || { echo "missing $LISTS/$f"; exit 1; }; done
"${SSH[@]}" 'mkdir -p /workspace/kit /workspace/logs /workspace/runs'
"${SCP[@]}" "$HERE"/recipe_cat.yaml "$HERE"/search_c1.yaml "$HERE"/score_cat.py "root@$HOST:/workspace/kit/"
"${SCP[@]}" "$HERE"/machine/*.sh "root@$HOST:/workspace/"
"${SCP[@]}" "$LISTS/fetch.list" "root@$HOST:/workspace/.fetch.list"
"${SCP[@]}" "$LISTS/put.list" "root@$HOST:/workspace/.put.list"
"${SSH[@]}" '[ -e /workspace/train.env ]' || "${SCP[@]}" "$HERE/machine/train.env.example" "root@$HOST:/workspace/train.env"
"${SSH[@]}" 'chmod 600 /workspace/.fetch.list /workspace/.put.list; chmod +x /workspace/*.sh; ls /workspace /workspace/kit'
