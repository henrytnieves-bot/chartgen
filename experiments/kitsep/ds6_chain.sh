#!/bin/bash
# usage: ds6_chain.sh split key...   (sequential bench runs, cached-model only)
split=$1; shift
for k in "$@"; do
  KITSEP_CACHE_ONLY=1 .venv/bin/python experiments/kitsep/bench.py --cand $k --split $split --device mps > /Volumes/maxone/chartgen/kitsep/logs/${k}_${split}.log 2>&1
done
