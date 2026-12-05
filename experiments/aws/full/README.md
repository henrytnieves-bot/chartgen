# Full-corpus (~7k songs) cache build + training + local scoring

Files (all in experiments/aws/full/): make_oldpack.py, build_cache_cloud.py, train_full_aws.py, entry_full.py, make_code_tar.sh, score_full_local.py,
make_fake_input.py + check_cache_local.py + run_mini_test.sh (local test), README.md.

## Inputs / outputs
* make_oldpack.py (local, already run): /Volumes/maxone/chartgen/aws/oldpack/old_npz_0.tar (1064 songs, 4,468,367,360 B), old_npz_1.tar (1160 songs, 4,482,048,000 B),
  old_meta.tar (index_old.jsonl = all 2359 local index records, val_frozen.json). Members `processed/<md5>.npz`, no stems. Ran 1302 s, once.
* build_cache_cloud.py: reads every `$DATA/*/*.tar` (old tars above + `shard_XX_out.tar`), header scan + one read of every npz, no extraction. Writes to `$CACHE_OUT`
  (default /opt/work/cache7k): feats.npy f16[N,84], y2.npy u8[N,8], mask.npy u8[N,8], songs.json, events_all.npz, eval_refs.npz/.json, split_report.json, meta.json, CACHE_OK.
  Uploads every file to s3://$CACHE_BUCKET/$CACHE_PREFIX/ (boto3 multipart; CACHE_OK last) only if CACHE_BUCKET is set.
  Flags: --val200 200 --tune60 60 --seed 0 --bias X (testing only) --threads 4. Details (song key, split rules) are in the module docstring.
* train_full_aws.py: `--cache DIR --out DIR --name N --init {adtof,widen-adtof,scratch} --w {1,2,4} --steps K [--origin old] [--seed] [--eval_every 2500] [--amp] [--evaldir DIR]`
  (+ test flags --quick --dev cpu --batch --crop --chunk --threads --probs_limit). Outputs <name>.pt, <name>_step<steps//2>.pt, curve_<name>.json, train_<name>.json, probs_<name>.npz
  (keys `s_<md5>` for val31/val200/tune60, `mdb::<track>`, `enst::<track>`; float16).
* score_full_local.py: `--cache <dir with songs.json/eval_refs.*> --dir <dir with probs_*.npz> NAME [NAME...]` -> eval_<name>.json, eval_pairs.json, printed table.
  Needs only the small cache files (eval_refs.npz/json), not the .npz songs. MDB/ENST need the local /Volumes/maxone/chartgen/instruments data.

## Cloud environment variables (code dir = flat copy made by make_code_tar.sh: the 3 scripts, aws_common.py, widen.py, ./chartgen, ./adtof_pytorch)
* MODE=build: DATA (default /opt/ml/input/data; tars at $DATA/<channel>/*.tar), OUT (default /opt/ml/checkpoints), CACHE_OUT, CACHE_BUCKET, CACHE_PREFIX, BUILD_ARGS (e.g. "--val200 200 --seed 0"),
  SKIP_PIP=1 to skip the pip step. pip step installs librosa==0.11.0 mido soundfile mutagen pretty_midi scipy boto3 under a constraint file pinning the image's torch/numpy. Needs network for pip.
  Also copies the small outputs to $OUT/build/. Run: `python entry_full.py`.
* MODE=train: TRAIN_ARGS (the full train_full_aws.py argument string, `{DATA}`/`{OUT}` substituted; e.g.
  `--cache /opt/ml/input/data/cache --out {OUT}/run --name w4_widen --init widen-adtof --w 4 --steps 60000 --amp --evaldir /opt/ml/input/data/eval`), optional CACHE_DIR / EVALDIR env (used as defaults of
  --cache / --evaldir). One process only: launch one job (or one entry per GPU with CUDA_VISIBLE_DEVICES) per training. After it, $OUT is tarred (minus pack/ and cache/) to $OUT/pack/<name>_results.tar.
  The train job needs the cache (feats/y2/mask/songs.json) on local disk: copy from S3 before (the entry does NOT download it), and EVALDIR files from make_evalpack.py (/Volumes/maxone/chartgen/aws/bundle/eval).
* Both modes write $OUT/status_<mode>.json (rc of the child) and always exit 0.

## Mini test (local, CPU; log /Volumes/maxone/chartgen/aws/full_test/mini_test.log, driver run_mini_test.sh)
Fixture: 40 old songs (6 of val31) + 60 other songs as 2 fake "new" shards (+fake stems, 2 error/no_expert/out_of_sync records, 1 ok-without-npz, 1 npz duplicated in 2 shards, 3 renamed to a val31 key with case/markup variants,
2 with a frozen-val groupId, 2 sharing a key). Results: see the final report / log. Results with --bias = cache_big's bias: features, y2, mask, events and eval_refs identical for 95/95 cached songs.
Without --bias override the bias is the median over the (tiny) train subset (0.011206 vs 0.011084) so labels differ by that constant shift (4792 of 2,410,771 frames differ in y2, kick masks shift): expected, not a bug.

## Review changes (second pair of eyes)
- build_cache_cloud.py: charts sharing a groupId with a val200 song are now also dropped (dropped_dup, reason groupId_of_val31_or_val200); frames mismatch between index and npz warns and pads/truncates (recorded in meta.json frames_mismatch) instead of aborting a 30 min build; S3 upload retries 4x; --tune60 0 no longer yields 1 song.
- review_checks.py: independent label/ref equality for 5 songs, stricter-key leak check, gz-tar inputs generator. Gz tars, a retrying fake-boto3 upload and the groupId rule were exercised locally.
