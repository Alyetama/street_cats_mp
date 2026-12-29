#!/bin/bash
# Run what is left of the rung without anyone watching: wait for a running
# rung to end, score the finished trials on the frozen tests, run the rung
# file again (only trials added since, or cut short, run), then score what
# is new. Safe to start at any time; finished work is skipped.
cd /workspace
while pgrep -f "/opt/dogdet/search.py" > /dev/null; do sleep 60; done
echo "[queue] $(date -u +%F\ %T) scoring finished trials" | tee -a logs/queue.log
bash /workspace/score_trials.sh 2>&1 | tee -a logs/score_trials.log
echo "[queue] $(date -u +%F\ %T) running the rest of the rung" | tee -a logs/queue.log
bash /workspace/run_search.sh
echo "[queue] $(date -u +%F\ %T) scoring new trials" | tee -a logs/queue.log
bash /workspace/score_trials.sh 2>&1 | tee -a logs/score_trials.log
echo "[queue] $(date -u +%F\ %T) ALL DONE" | tee -a logs/queue.log
