#!/bin/zsh
# Overnight "largest local run" (started 2026-11-30 22:10, results by ~08:30):
#   A  until DATA_END   download more enchor charts + build them (2 Demucs shards)
#   B                   rebuild the memmap corpus cache (cache_big; val = the frozen 31 songs)
#   C  until SFT_END    SFT from ADTOF init on every train song, time-budgeted
#   D  until GRPO_END   GRPO (rl_grpo_fix v1 recipe, today's winner) from the new SFT
#   E                   score old + new models on the same 31 val songs -> big_run/report.md
# Memory: memguard (separate process) kills any job > 7 GB; builds skip songs > 15 min.
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1 CHARTGEN_GPU_SLOTS=1
D=/Volumes/maxone/chartgen; E=$D/experiments/big_run
export CHARTGEN_CACHE=$D/cache_big GRPO_NAME=big_run
DATA_END=${DATA_END:-$(date -j -f "%Y-%m-%d %H:%M" "2026-12-01 03:15" +%s)}
SFT_END=${SFT_END:-$(date -j -f "%Y-%m-%d %H:%M" "2026-12-01 07:00" +%s)}
GRPO_END=${GRPO_END:-$(date -j -f "%Y-%m-%d %H:%M" "2026-12-01 08:05" +%s)}
log() { echo "$(date +%T) $*" | tee -a $E/run.log; }
now() { date +%s; }

pgrep -f "experiments/memguard.py" >/dev/null || nohup uv run python experiments/memguard.py >> $D/experiments/memguard.log 2>&1 &

# ---- A: data
if [ $(now) -lt $DATA_END ]; then
  log "A: data until $(date -r $DATA_END +%T)"
  pgrep -f "chartgen download" >/dev/null || nohup uv run chartgen download >> $E/download.log 2>&1 &
  for sh in 0 1; do
    ( while [ $(now) -lt $DATA_END ]; do
        uv run chartgen build --shard $sh/2 >> $E/build_$sh.log 2>&1
        sleep 60   # nothing left to build: wait for more downloads
      done ) &
  done
  while [ $(now) -lt $DATA_END ]; do sleep 60; done
  log "A: deadline; stopping download/build"
  pkill -f "chartgen download"; pkill -f "chartgen build"; sleep 5
  pkill -9 -f "chartgen build"
fi
log "A: $(grep -c '"status": "ok"' $D/processed/index.jsonl) ok songs in index"

# ---- B: cache
if [ ! -f $CHARTGEN_CACHE/songs.pkl ]; then
  log "B: building cache"
  uv run python experiments/common.py build >> $E/cache.log 2>&1 || { log "B: cache build FAILED"; exit 1; }
fi
log "B: cache ready"

# ---- C: SFT (resumable; retries if killed)
for i in 1 2 3; do
  [ -f $E/sft_done ] && break
  [ $(now) -ge $SFT_END ] && break
  log "C: SFT attempt $i"
  uv run python experiments/big_run/sft.py --deadline $SFT_END --resume >> $E/sft.out 2>&1 && touch $E/sft_done
done
[ -f $D/checkpoints/sft_big.pt ] || { log "C: no sft_big.pt; stopping"; exit 1; }

# ---- D: GRPO, steps sized to the time left (~1.4 s/step + evals)
left=$(( GRPO_END - $(now) - 600 ))
steps=$(( left / 2 )); [ $steps -gt 1500 ] && steps=1500
if [ $steps -ge 250 ]; then
  log "D: GRPO $steps steps"
  uv run python experiments/rl_grpo_fix/grpo.py --tag v1 --init sft_big.pt --steps $steps >> $E/grpo.out 2>&1 || log "D: GRPO failed"
else
  log "D: skipped GRPO (only ${left}s left)"
fi

# ---- E: report
log "E: final scoring"
uv run python experiments/big_run/report.py >> $E/report.out 2>&1 || log "E: report failed"
log "done"
