#!/bin/bash
# Back up run files to object storage through upload-only links.
# A file is sent again only when it changed since its last upload.
#   push.sh          loop every SYNC_MINUTES        push.sh once     one pass
L=/workspace/.put.list; ST=/workspace/.put.state; mkdir -p "$ST"
[ -e /workspace/gate.env ] && { set -a; . /workspace/gate.env; set +a; }
EVERY=${SYNC_MINUTES:-20}
once() {
  sent=0; bad=0
  while IFS=$'\t' read -r name src url; do
    [ -f "$src" ] || continue
    m=$(stat -c '%Y.%s' "$src"); k="$ST/$(echo "$name" | tr '/' '_')"
    [ "$(cat "$k" 2>/dev/null)" = "$m" ] && continue
    cp -f "$src" /workspace/.put.tmp 2>/dev/null || continue   # a stable copy: the trainer rewrites these
    if curl -fsS --retry 3 -o /dev/null -T /workspace/.put.tmp "$url"; then echo "$m" > "$k"; sent=$((sent+1)); else bad=$((bad+1)); echo "[push] FAILED $name"; fi
  done < "$L"
  rm -f /workspace/.put.tmp
  echo "[push] $(date -u +%F\ %T) sent $sent, failed $bad"
}
if [ "${1:-}" = once ]; then once; exit; fi
while :; do once; sleep $((EVERY*60)); done
