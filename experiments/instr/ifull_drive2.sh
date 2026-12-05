#!/bin/zsh
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2
O=/Volumes/maxone/chartgen/instruments/ifull
say() { echo "$(date +%H:%M:%S) DRIVER $*"; }
run() { v=$1; s=$2; n=${v}_s$s
  [[ -f $O/$n.pt ]] || uv run python experiments/instr/ifull_train.py $v --seed $s --steps 12000 >> $O/log_$n.txt 2>&1
  say "$n trained"
  [[ -f $O/eval_$n.json ]] || uv run python experiments/instr/ifull_eval.py $n > $O/evallog_$n.txt 2>&1
  say "$n evaluated"; }
run full 0; run full 1; run full_aug 0; run full_aug 1
uv run python experiments/instr/ifull_report.py start control=control_s0,control_s1 full=full_s0,full_s1 full_aug=full_aug_s0,full_aug_s1 control_s0 control_s1 full_s0 full_s1 full_aug_s0 full_aug_s1 --base control > $O/report.txt 2>&1
say "ALL DONE"
