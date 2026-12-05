#!/bin/bash
REPO="$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)"
# repeat the inference worker until it reports ALL DONE
cd /Volumes/maxone/chartgen/instruments/adtstr
export CHARTGEN_GPU_SLOTS=2 CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big
for i in $(seq 400); do
  ~/.cache/adtstr/env/bin/python "$REPO"/experiments/instr/adtstr_infer.py "$@" 2>&1 | grep -av "Loading weights\|warn" >> drive.log
  grep -aq "ALL DONE" drive.log && break
done
