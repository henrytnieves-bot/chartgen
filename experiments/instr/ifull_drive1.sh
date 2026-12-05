#!/bin/zsh
# Stage 1 driver: control seeds 0 and 1 (train + eval), then, once the SFull cache is final, re-assemble it and evaluate start / control_s0 / control_s1
# with the final threshold pool. Everything runs strictly one after another. Re-runnable: finished steps are skipped, training resumes from its checkpoint.
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2
O=/Volumes/maxone/chartgen/instruments/ifull; S=/Volumes/maxone/chartgen/instruments/sfull
say() { echo "$(date +%H:%M:%S) DRIVER $*"; }
train() { [[ -f $O/$1_s$2.pt ]] || uv run python experiments/instr/ifull_train.py $1 --seed $2 --steps 12000 > $O/log_$1_s$2.txt 2>&1; }
ev() { n=$1; shift; f=$O/eval_$n${1:+_$1}.json; [[ -f $f ]] || uv run python experiments/instr/ifull_eval.py $n ${1:+--tag $1} > $O/evallog_$n${1:+_$1}.txt 2>&1; }
say start
train control 0;  say "control_s0 trained";  ev control_s0 prov; say "control_s0 prov eval done"
train control 1;  say "control_s1 trained"
until grep -q "done: " $S/run.log 2>/dev/null && ! pgrep -f "experiments/instr/sfull_run.py" >/dev/null; do sleep 60; done
say "SFull finished: $(tail -1 $S/run.log)"
[[ -f $S/stats.final ]] || { uv run python experiments/instr/sfull.py build > $O/sfull_build.txt 2>&1 && uv run python experiments/instr/sfull.py stats > $O/sfull_stats.txt 2>&1 && touch $S/stats.final; }
say "SFull assembled"
ev start; ev control_s0; ev control_s1
say "ALL DONE"
