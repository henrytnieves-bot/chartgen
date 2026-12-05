#!/bin/bash
# Resumable driver of the size sweep. Usage: size_run_all.sh STEPS   (re-running skips finished runs / resumes segments)
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2
O=/Volumes/maxone/chartgen/capacity/size; STEPS=$1; PY=.venv/bin/python
T0=$(date +%s); [ -f $O/driver_t0 ] && T0=$(cat $O/driver_t0) || echo $T0 > $O/driver_t0
say() { echo "$(date +%T) DRIVER $*" >> $O/driver.log; }
run() {  # name w seed [--adtof]
  local name=$1 w=$2 seed=$3; shift 3
  if [ ! -f $O/$name.pt ]; then
    say "train $name"
    while true; do
      $PY experiments/capacity/size_train.py --w $w --seed $seed --steps $STEPS "$@" 2>&1 | grep -v -i warn >> $O/train_$name.log
      rc=${PIPESTATUS[0]}; say "$name segment rc=$rc"
      [ $rc -eq 0 ] && break
      [ $rc -eq 3 ] && { sleep 45; continue; }
      say "$name FAILED rc=$rc, retrying in 120 s"; sleep 120
    done
  fi
  [ -f $O/eval_$name.json ] || { say "eval $name"; $PY experiments/capacity/size_eval.py $name 2>&1 | grep -v -i warn >> $O/eval_$name.log; }
}
[ -f $O/eval_start.json ] || { say "eval start (sft_big reference)"; $PY experiments/capacity/size_eval.py start 2>&1 | grep -v -i warn >> $O/eval_start.log; }
run w1_s0 1 0
run w2_s0 2 0
run w0.5_s0 0.5 0
run w1_adtof_s0 1 0 --adtof
if [ $(( $(date +%s) - T0 )) -lt 32400 ]; then run w1_s1 1 1; run w2_s1 2 1; else say "skipping second seeds: first four took > 9 h"; fi
say ALL DONE
