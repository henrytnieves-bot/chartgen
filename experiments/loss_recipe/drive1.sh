#!/bin/zsh
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
for v in k2x ctrl; do uv run python experiments/loss_recipe/run.py $v --steps 1500 --evals 2; done
