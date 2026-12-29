#!/bin/bash
# Open the tmux session `gate` with everything running: setup (waits for the
# bucket), the first rung (waits for setup), the backup loop, a log follower.
#   start.sh [RUNG.yaml ...]
# Look in with: tmux attach -t gate
tmux has-session -t gate 2>/dev/null && { echo "session gate already exists: tmux attach -t gate"; exit 1; }
mkdir -p /workspace/logs
tmux new-session -d -s gate -n setup 'bash /workspace/wait_setup.sh; exec bash'
tmux new-window -t gate -n run "bash /workspace/run.sh $*; exec bash"
tmux new-window -t gate -n backup 'bash /workspace/push.sh; exec bash'
tmux new-window -t gate -n follow 'bash /workspace/follow.sh'
tmux list-windows -t gate
