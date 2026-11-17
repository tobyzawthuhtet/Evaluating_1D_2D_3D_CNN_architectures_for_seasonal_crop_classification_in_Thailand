#!/usr/bin/env bash
# Stop the training process(es) on THIS machine. The run in progress resumes from its last
# checkpoint when training is started again (scripts/train_season.sh); finished runs are kept.
#
# Only processes whose program arguments are "<python> scripts/09_train_models.py ..." are
# stopped - not shells, editors or `tail` commands that merely mention that file name.
set -uo pipefail

find_training() {
  local pid args
  for pid in $(pgrep -u "$USER" -f "09_train_models.py" || true); do
    [[ "$pid" == "$$" || ! -r /proc/$pid/cmdline ]] && continue
    mapfile -d '' args < /proc/$pid/cmdline
    # argv[0] must be a python interpreter and argv[1] the training script
    if [[ "${#args[@]}" -ge 2 && "$(basename "${args[0]}")" =~ ^python[0-9.]*$ && "${args[1]}" == *scripts/09_train_models.py ]]; then
      echo "$pid"
    fi
  done
}

PIDS=$(find_training)
if [[ -z "$PIDS" ]]; then echo "no training process on $(hostname)"; exit 0; fi
echo "stopping on $(hostname): $PIDS"
kill -TERM $PIDS
for _ in $(seq 1 30); do
  sleep 1
  [[ -z "$(find_training)" ]] && { echo "stopped"; exit 0; }
done
echo "still running after 30 s - forcing"; kill -KILL $PIDS
