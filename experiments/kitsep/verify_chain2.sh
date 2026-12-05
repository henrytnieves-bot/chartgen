#!/bin/bash
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export CHARTGEN_GPU_SLOTS=2 CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big
while pgrep -f verify_chain.sh >/dev/null; do sleep 20; done
.venv/bin/python experiments/kitsep/bench_fresh.py --cand vbase --device mps > /Volumes/maxone/chartgen/kitsep/verify/logs/f_vbase.log 2>&1
.venv/bin/python experiments/kitsep/bench_fresh.py --cand vsmk --device cpu > /Volumes/maxone/chartgen/kitsep/verify/logs/f_vsmk.log 2>&1
.venv/bin/python experiments/kitsep/bench_fresh.py --cand vds6 --device mps > /Volumes/maxone/chartgen/kitsep/verify/logs/f_vds6.log 2>&1
.venv/bin/python experiments/kitsep/bench_fresh.py --cand vls --device mps > /Volumes/maxone/chartgen/kitsep/verify/logs/f_vls.log 2>&1
