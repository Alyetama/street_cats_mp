#!/bin/bash
# Run a command once programs that are running NOW have ended.
#   after.sh PATTERN COMMAND...   e.g. after.sh 'workspace/run.sh' bash /workspace/folds.sh
# PATTERN is matched once, at the start, against full command lines
# (pgrep -f); this script, its parents and its own wrapper shell are left
# out. It then waits for exactly those processes to end, so nothing that
# starts later (and nothing that merely mentions PATTERN) can hold it or
# release it early. A matched process also counts as ended once its command
# line stops matching: a tmux window started as "bash run.sh; exec bash" is
# a shell that matches while run.sh runs and then lives on as a plain bash.
# If nothing matches it refuses: a queue that starts at once because of a
# typo would run two trainings on one GPU.
PAT=${1:?pattern}; shift
[ $# -gt 0 ] || { echo "[after] no command given"; exit 2; }
mine=" $$ "; p=$$
while [ "$p" -gt 1 ] 2>/dev/null; do p=$(ps -o ppid= -p "$p" | tr -d ' '); mine="$mine$p "; done
pids=""
for q in $(pgrep -f -- "$PAT"); do case "$mine" in *" $q "*) ;; *) pids="$pids $q" ;; esac; done
if [ -z "$pids" ]; then echo "[after] nothing running matches '$PAT': not starting '$*'"; exit 1; fi
echo "[after] waiting for$pids to end ($(date -u +%H:%M:%S)):"; ps -o pid=,args= -p $(echo $pids | tr ' ' ',') | cut -c1-150
still() { [ -r "/proc/$1/cmdline" ] && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -Eq -- "$PAT"; }
for q in $pids; do while still "$q"; do sleep 20; done; done
echo "[after] they ended; running: $* ($(date -u +%H:%M:%S))"
exec "$@"
