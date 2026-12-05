#!/usr/bin/env bash
# SFT -> eval -> baseline eval -> RL -> eval on the local Mac, robust to the data drive dropping out.
# Run under caffeinate so the machine (and the USB drive) doesn't sleep:  caffeinate -ims scripts/train_local.sh
set -u
export PYTHONUNBUFFERED=1
DATA=${CHARTGEN_DATA:-/Volumes/maxone/chartgen}
L=$DATA/logs
cd "$(dirname "$0")/.."

wait_drive() {
  until [ -d "$DATA/processed" ]; do echo "$(date) waiting for $DATA" >&2; sleep 30; done
}

retry() {  # retry <name> <tries> <cmd...>: append to $L/<name>.log, wait for the drive between tries
  local name=$1 tries=$2; shift 2
  for i in $(seq 1 "$tries"); do
    wait_drive
    echo "=== $(date) attempt $i: $*" >> "$L/$name.log"
    if uv run chartgen "$@" >> "$L/$name.log" 2>&1; then return 0; fi
    echo "$(date) $name attempt $i failed" >&2
    sleep 60
  done
  return 1
}

retry sft 5 train --resume || exit 1
retry eval_sft 3 eval sft.pt
retry eval_base 3 eval --baseline
retry rl 3 rl || exit 1
retry eval_rl 3 eval rl.pt
echo "done"
