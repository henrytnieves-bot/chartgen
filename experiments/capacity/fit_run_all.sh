#!/bin/zsh
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2
for v in A C E B D; do
  st=6000; [ $v = E ] && st=3000
  [ -f /Volumes/maxone/chartgen/capacity/fit/$v.result.json ] || uv run python experiments/capacity/fit_train.py $v --steps $st --lr 5e-4 --eval_every 300 >> /Volumes/maxone/chartgen/capacity/fit/driver.log 2>&1
done
