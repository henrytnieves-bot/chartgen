#!/bin/bash
# LOCAL end-to-end mini test (CPU).  Run from the repo root:  bash experiments/aws/full/run_mini_test.sh   (log: /Volumes/maxone/chartgen/aws/full_test/mini_test.log)
set -x
export PATH=$PWD/.venv/bin:$PATH
R=/Volumes/maxone/chartgen/aws/full_test; PY=.venv/bin/python; X=experiments/aws/full; BIAS=0.011083935747135032
EV=/Volumes/maxone/chartgen/aws/bundle/eval
mkdir -p $R/runs
# 1. fake cloud input (40 old songs incl. 6 val31 | 60 other old songs as 2 'new' shards with fake non-ok records and traps)
[ -f $R/in/fixture.json ] || $PY $X/make_fake_input.py $R/in
# 2. build twice: with the local cache_big bias (exact label check) and with its own bias (the production behaviour)
rm -rf $R/cache_bias $R/cache_nb
$PY $X/build_cache_cloud.py --data $R/in --out $R/cache_bias --val200 10 --tune60 8 --bias $BIAS
$PY $X/check_cache_local.py $R/cache_bias || echo "CHECK FAILED (bias run)"
$PY $X/build_cache_cloud.py --data $R/in --out $R/cache_nb --val200 10 --tune60 8
$PY $X/check_cache_local.py $R/cache_nb --allow-y || true
# 3. training smoke tests, 20 steps each, tiny eval sets (--quick: 3 monitor songs, 3 songs/tracks per probs set)
C="--cache $R/cache_bias --out $R/runs --steps 20 --eval_every 10 --quick --probs_limit 2 --dev cpu --threads 4 --evaldir $EV --chunk 800"
/usr/bin/time -l $PY -u $X/train_full_aws.py $C --name w1_adtof --init adtof --w 1 --batch 16 --crop 400
/usr/bin/time -l $PY -u $X/train_full_aws.py $C --name w4_widen --init widen-adtof --w 4 --batch 2 --crop 400 --chunk 400
/usr/bin/time -l $PY -u $X/train_full_aws.py $C --name w4_scratch --init scratch --w 4 --batch 2 --crop 400 --chunk 400
/usr/bin/time -l $PY -u $X/train_full_aws.py $C --name w1_adtof_old --init adtof --w 1 --origin old --batch 16 --crop 400
# invalid combinations must be refused
$PY $X/train_full_aws.py $C --name bad --init adtof --w 4 --batch 2 2>&1 | tail -1
# 4. scoring (thresholds from the 8 tune60 songs; MDB/ENST on the 3 tracks each that were forwarded)
$PY $X/score_full_local.py --cache $R/cache_bias --dir $R/runs --boot 200 w1_adtof w4_widen w4_scratch w1_adtof_old
# 5. packaging + entrypoint (flat code dir under a path containing experiments/ so the memory guard sees it)
bash $X/make_code_tar.sh $R/experiments/fullcode
rm -rf $R/ep_out; mkdir -p $R/ep_out
SKIP_PIP=1 MODE=build DATA=$R/in OUT=$R/ep_out CACHE_OUT=$R/ep_cache BUILD_ARGS="--val200 10 --tune60 8" $PY $R/experiments/fullcode/entry_full.py
MODE=train DATA=$R/in OUT=$R/ep_out TRAIN_ARGS="--cache $R/ep_cache --out {OUT}/run --steps 4 --eval_every 2 --quick --probs_limit 2 --dev cpu --threads 4 --chunk 800 --name ep_w1 --init adtof --w 1 --batch 4" $PY $R/experiments/fullcode/entry_full.py
ls -la $R/ep_out $R/ep_out/pack; cat $R/ep_out/status_*.json; tar tf $R/ep_out/pack/ep_w1_results.tar
