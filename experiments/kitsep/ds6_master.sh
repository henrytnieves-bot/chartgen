#!/bin/bash
L=/Volumes/maxone/chartgen/kitsep/logs
while [ ! -f /Volumes/maxone/chartgen/kitsep/results/ds6_mixdirect_dev.json ]; do sleep 20; done
KITSEP_CACHE_ONLY=1 .venv/bin/python experiments/kitsep/bench.py --cand drumsep6_gate --split dev --device mps > $L/drumsep6_gate_dev.log 2>&1
.venv/bin/python experiments/kitsep/ds6_real.py > $L/ds6_real.log 2>&1
.venv/bin/python experiments/kitsep/bench.py --cand drumsep6_gate --split test --device mps > $L/drumsep6_gate_test.log 2>&1
KITSEP_CACHE_ONLY=1 .venv/bin/python experiments/kitsep/bench.py --cand ds6_pitchcover --split dev --limit 4 --device mps > $L/ds6_pitchcover_dev4.log 2>&1
.venv/bin/python experiments/kitsep/bench.py --cand ds6_pass2 --split dev --limit 4 --device mps > $L/ds6_pass2_dev4.log 2>&1
