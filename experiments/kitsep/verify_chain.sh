#!/bin/bash
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export CHARTGEN_GPU_SLOTS=2 CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big
.venv/bin/python experiments/kitsep/bench.py --cand vbase --split test --device mps > /Volumes/maxone/chartgen/kitsep/verify/logs/vbase.log 2>&1
.venv/bin/python experiments/kitsep/bench.py --cand vsmk --split test --device cpu > /Volumes/maxone/chartgen/kitsep/verify/logs/vsmk.log 2>&1
.venv/bin/python experiments/kitsep/bench.py --cand vds6 --split test --device mps > /Volumes/maxone/chartgen/kitsep/verify/logs/vds6.log 2>&1
