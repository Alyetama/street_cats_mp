#!/bin/bash
# Copy the kit and the two link lists onto the rented machine (small files
# only; the data comes through the links).
#   [ROOT=/workspace/cat] deploy.sh HOST SSH_PORT SSH_KEY LISTS_DIR
# LISTS_DIR is where make_lists.sh wrote fetch.list and put.list.
#
# ROOT is where the kit lives on the machine (default /workspace). The kit
# is written for /workspace; with another ROOT, every /workspace in the
# copies that go to the machine is rewritten to ROOT. Use it on a machine
# whose /workspace already holds another kit (the dog gate's uses the same
# paths), and give the board the same root (BOARD_GATE_ROOT).
set -euo pipefail
HOST=${1:?host}; PORT=${2:?ssh port}; KEY=${3:?ssh key}; LISTS=${4:?directory with fetch.list and put.list}
ROOT=${ROOT:-/workspace}
case "$ROOT" in /*) ;; *) echo "ROOT must be an absolute path"; exit 1 ;; esac
case "$ROOT" in *[!A-Za-z0-9_/.-]*|*/) echo "ROOT: letters, digits, _ . - and / only, no trailing /"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes -p "$PORT" "root@$HOST")
SCP=(scp -q -i "$KEY" -o IdentitiesOnly=yes -P "$PORT")
for f in fetch.list put.list; do [ -s "$LISTS/$f" ] || { echo "missing $LISTS/$f"; exit 1; }; done

# a private copy of what goes to the machine (it holds the signed links)
umask 077
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/kit" "$TMP/machine"
# the kit, and the two production modules it calls (the network, the pixels
# and the optimiser are theirs)
cp "$HERE"/train_gate.py "$HERE"/score_gate.py "$HERE"/search_gate.py "$HERE"/flags_gate.py \
   "$HERE"/gate_metrics.py "$HERE"/gate_r1.yaml "$HERE"/gate_r2.yaml "$HERE"/gate_folds.yaml \
   "$HERE"/requirements.txt "$HERE"/catkit.py "$HERE"/vendor/leash_vit.py "$HERE"/vendor/train_leash_vit.py "$TMP/kit/"
cp "$HERE"/machine/*.sh "$HERE"/machine/gate.env.example "$TMP/machine/"
cp "$LISTS/fetch.list" "$LISTS/put.list" "$TMP/"
if [ "$ROOT" != /workspace ]; then
  sed -i "s,/workspace,$ROOT,g" "$TMP"/kit/* "$TMP"/machine/*
  # put.list: name <TAB> file on the machine <TAB> link. Only the file moves.
  awk -F'\t' -v OFS='\t' -v r="$ROOT" '{ sub(/^\/workspace/, r, $2); print }' "$LISTS/put.list" > "$TMP/put.list"
  if grep -rn "/workspace" "$TMP/kit" "$TMP/machine" | grep -v "$ROOT"; then echo "a /workspace path was left behind"; exit 1; fi
  if cut -f2 "$TMP/put.list" | grep -v "^$ROOT/" | grep -q .; then echo "put.list: a file outside $ROOT"; exit 1; fi
fi
for f in "$TMP"/machine/*.sh; do bash -n "$f"; done

"${SSH[@]}" "mkdir -p $ROOT/kit $ROOT/logs $ROOT/gate/runs $ROOT/gate/scores"
"${SCP[@]}" "$TMP"/kit/* "root@$HOST:$ROOT/kit/"
"${SCP[@]}" "$TMP"/machine/*.sh "root@$HOST:$ROOT/"
"${SCP[@]}" "$TMP/fetch.list" "root@$HOST:$ROOT/.fetch.list"
"${SCP[@]}" "$TMP/put.list" "root@$HOST:$ROOT/.put.list"
"${SSH[@]}" "[ -e $ROOT/gate.env ]" || "${SCP[@]}" "$TMP/machine/gate.env.example" "root@$HOST:$ROOT/gate.env"
"${SSH[@]}" "chmod 600 $ROOT/.fetch.list $ROOT/.put.list; chmod +x $ROOT/*.sh; ls $ROOT $ROOT/kit"
