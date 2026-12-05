#!/bin/zsh
# Relaunch the interrupted experiments with memory limits (after the Nov 30 OOM kernel panics).
#   - memguard kills any job that grows past 7 GB or drives the kernel into memory pressure
#   - at most 3 GPU jobs at once (was 5); the 4th waits for a free slot
#   - CPU feature jobs run one after another, not alongside each other
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
E=/Volumes/maxone/chartgen/experiments
export CHARTGEN_GPU_SLOTS=3

pgrep -f "experiments/memguard.py" >/dev/null || \
  nohup uv run python experiments/memguard.py >> $E/memguard.log 2>&1 &

# CPU: finish pitch features (skips done songs), then heuristic extras (chunked ADTOF, resumable)
nohup zsh -c 'uv run python experiments/lane_classifier/pitch_feats.py 2 && WORKERS=3 uv run python experiments/heuristic_fusion/extras.py' \
  >> $E/cpu_chain.out 2>&1 &

# GPU: three take the slots now
nohup zsh experiments/loss_recipe/drive1.sh >> $E/loss_recipe/drive1.out 2>&1 &
nohup uv run python experiments/lane_classifier/gpu_job.py >> $E/lane_classifier/gpu_job.out 2>&1 &
nohup uv run python experiments/swa_ensemble/snap_train.py --cycles 8 --steps 358 --init sft --prefix c_ \
  >> $E/swa_ensemble/run_c.out 2>&1 &
# GRPO last (lowest expected gain): starts after the others hold slots, then waits for one to free
nohup zsh -c 'sleep 90; uv run python experiments/rl_grpo_fix/grpo.py --tag v1' >> $E/rl_grpo_fix/run.out 2>&1 &
echo launched
