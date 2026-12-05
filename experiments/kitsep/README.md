# kitsep: kit-only drum separation benchmark

Goal: a separator whose drum output contains only kit sounds (kick/snare/toms/hat/ride/crash), rejecting other percussion, without hurting the kit.

## Benchmark (24 items, built by `build_bench.py`, data in /Volumes/maxone/chartgen/kitsep/bench/{dev,test}/<id>/)
- Source: 30-45 s crops of real recordings with known kit onsets. MDB Drums full mix (drum-only stem as reference, scaled by LS gain to its level in the mix) and ENST minus-one (wet drums + accompaniment; wet drums as exact reference).
  DEV: 6 MDB + 6 ENST (drummers 1, 2). TEST: 5 MDB + 7 ENST (drummers 2, 3). Different source tracks in the two splits (MDB tracks with poor drum-only/mix correspondence were excluded).
- Injected non-kit percussion, rendered with tinysoundfont (GM channel 10): DEV soundfont GeneralUser GS, TEST soundfont FluidR3_GM. Random velocities, tone (low-pass), room (noise-IR reverb), pan.
  DEV instruments: bongo, conga, timbale, agogo, cabasa, maracas, guiro, claves, woodblock, triangle, shaker. TEST: the same plus held-out clap, tambourine, cowbell (9 of 12 test items contain one).
  Styles: sync_{groove,16th,8th,quarter,backbeat} on a tempo grid (librosa tempo/phase of the drum reference, so it sits on the kit's beat) and free_{poisson,bursts}. 1-2 instruments per item, each level drawn U(-9,+3) dB relative to the drum reference (active-frame RMS).
- Each item has mix.wav (no percussion), mixperc.wav, ref.wav, perc_<instrument>.wav, meta.json (all onsets, levels, kit onsets). Fixed seeds (1000+i dev, 2000+i test).
- Native non-kit percussion in the data (ENST `cb` cowbell, MDB `TMB` tambourine) is kept in the audio/reference; those onsets are not counted as kit (`native_perc_times`) .

## Candidate interface
`experiments/kitsep/cand_<key>.py` with `NAME` and `separate_kit(wav[C,N] float32 @44.1k, device) -> kit stem [C,N]`. Optional `USES_GPU=False` (bench otherwise holds a `gpu_slot`), `ORACLE=True` (gets `ref=`).

## Commands
    .venv/bin/python experiments/kitsep/build_bench.py            # once (done)
    .venv/bin/python experiments/kitsep/bench.py --cand <key> --split dev|test [--limit N] [--device mps|cpu]
    .venv/bin/python experiments/kitsep/summ.py /Volumes/maxone/chartgen/kitsep/results/<key>_<split>.json
Resumable: stems cached in kitsep/stems/<key>/<split>/, per-item json in kitsep/results/items/<key>/<split>/ (delete them to recompute). Result: kitsep/results/<key>_<split>.json.

## Metrics
- Rejection dB = 10log10( sum P^2 / sum L^2 ) over windows [-20 ms, +250 ms] around injected onsets, P = injected instrument as added to the mix, L = S(M+P) - S(M). 0 dB = nothing removed; 100 = exact (capped). `unmasked` (headline) skips onsets with a kit onset within [-30,+100] ms; `all` keeps them. `spec_rej` = same on 64-band mel power, averaged over bands (counts quiet HF percussion like shakers equally). `floor_db` = rejection value you would get if the only leakage were separator-nonlinearity energy measured in windows far from any injected onset (ceiling of measurable rejection). Per instrument entry; caveat: with 2 instruments in an item, L contains both instruments' leakage.
- Kit preservation: SI-SDR (stereo) and log-mel distance of S(M) and S(M+P) vs the drum-only ref; delta = damage caused by percussion.
- Downstream (checkpoint ifull/full_s0_infer.pt, CPU, `common.predict`+`decode_fast` with checkpoint thresholds, no post-processing): kit F1 via `mdb.score` / `enst.score` on the crops (per dataset and mean), on S(M) and S(M+P). False percussion notes/min = decoded notes within 50 ms of an injected onset and not within 50 ms of any kit onset; `net` subtracts the same count on S(M) (chance rate).
- Runtime = separator wall seconds per audio minute (inside the gpu slot), peak process RSS.

## Baseline (htdemucs drums stem, MPS) - measured with the commands above
| | DEV | TEST |
|---|---|---|
| rejection dB unmasked mean / median | 0.51 / 0.18 | 0.52 / -0.12 |
| spectral rejection dB | -1.41 | -1.48 |
| SI-SDR vs ref: S(M) -> S(M+P) | 0.53 -> -3.26 | 5.43 -> -0.72 |
| chart F1 on S(M): MDB / ENST / mean | 0.912 / 0.703 / 0.808 | 0.898 / 0.806 / 0.852 |
| chart F1 on S(M+P): MDB / ENST / mean | 0.808 / 0.574 / 0.691 | 0.756 / 0.604 / 0.680 |
| false perc notes/min (with / clean / net) | 61.4 / 4.6 / 56.9 | 123.5 / 4.8 / 118.7 |
| runtime s per audio-min | 3.0 | 3.0 (RSS ~2.5 GB) |
Conclusion: Demucs removes essentially none of the injected percussion (about 0 dB), and the chart model turns it into snare / y_cym / b_cym notes (net by pad on test: snare 238, y_tom 183, y_cym 371, b_cym 147).

## Sanity checks (dev items 0-3, `--limit 4 --device cpu`; files results/{oracle,passthrough}_dev_limit4.json)
- oracle: rejection 100 dB (cap), SI-SDR 100 (cap), net false notes 0, chart F1 on the reference audio MDB 0.898 / ENST 0.939 (mean 0.918, the kit-only ceiling for these crops).
- pass-through: rejection -0.8 dB, SI-SDR -4.5 -> -6.5, F1 0.833 -> 0.710, net false notes 60.3/min.

## Caveats
- Synthetic GM percussion is dry/short compared with real hand drums; do not read dB as absolute. Percussion is injected at random levels and some onsets coincide with kit hits (reported separately via masked/unmasked).
- MDB reference = drum-only stem scaled to the mix; for some tracks (dev06 Grunge -22 dB, test00 Britpop -21 dB SI-SDR even for good separators) the stem does not match the drums-in-mix well, so SI-SDR is unreliable on those; use F1/rejection primarily and compare candidates on the same items.
- Small n (12 items per split, 1-3 instrument entries per instrument): per-instrument numbers are noisy. Only one percussion pattern realisation per item. The "positive control" (kit hit injected as percussion) from the research notes was not implemented; kit preservation is measured via SI-SDR/F1 on S(M) instead.
- Chance rate of false notes on S(M) is ~4.5/min. Chart-model eval has no post-processing. The ENST test split includes drummer 2 (also in dev, different tracks).
