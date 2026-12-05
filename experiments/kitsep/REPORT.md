# kitsep: kit-only drum separation - report

## Outcome
**No shipping winner.** No candidate beats the Demucs baseline without costing kit notes. Nothing was changed in `src/chartgen` (no `--separator` option, no `kitsep.py`); default behaviour is untouched and no `(chartgen kit)` charts were generated. Best research direction: `smk_v2g2` (learned kit mask on top of the Demucs drum stem).

## Problem
The htdemucs `drums` stem also carries non-kit percussion (bongo, conga, timbale, shaker, tambourine, cowbell, claves, claps...). The chart model charts it as snare / tom / cymbal notes. Example: `test_charts/The Cruel Angel's Thesis Evangelion Finally.mp3`.

## Benchmark (`experiments/kitsep/README.md`, built by `build_bench.py`)
24 items of 30-45 s from MDB Drums (full mix) and ENST (minus-one), with known kit onsets. Non-kit GM percussion is synthesised (tinysoundfont) and injected at random levels (U(-9,+3) dB relative to the drums). DEV soundfont GeneralUser GS, TEST FluidR3_GM, FRESH (6 items, verification only) MuseScore General with new instruments and new tracks. Metrics: rejection dB of injected percussion (0 = nothing removed), chart-model F1 (checkpoint `ifull/full_s0_infer.pt`, no post-processing) on the clean mix and on the mix with percussion, and net false percussion notes per minute. Tuning used DEV only; TEST and FRESH are report-only (caveat: the smk author also ran v1 gamma 2 on TEST once; this did not change the chosen setting).

## Candidates (numbers from /Volumes/maxone/chartgen/kitsep/results/*.json; `rej` = unmasked rejection dB; F1 = mean of MDB and ENST; `net` = net false notes/min)
| Candidate | Split | rej dB | F1 clean | F1 +perc | net/min | s per audio-min |
|---|---|---|---|---|---|---|
| baseline (htdemucs drums) | DEV | 0.51 | 0.808 | 0.691 | 56.8 | 3.0 |
| baseline | TEST | 0.52 | 0.852 | 0.680 | 118.6 | 2.9 |
| baseline | FRESH | 1.64 | 0.891 | 0.589 | 164.3 | 3.1 |
| ls_mix (LarsNet re-sum, gains 1/.7/1/.5/1) | DEV | 3.02 | 0.779 | 0.678 | 41.3 | cached |
| ls_mix | TEST | 4.81 | 0.854 | 0.672 | 97.4 | 92.7 |
| ls_mix | FRESH | 5.83 | 0.837 | 0.548 | 147.1 | 9.7 |
| ls_nohat | DEV | 3.71 | 0.727 | 0.646 | 30.0 | |
| larsnet_sum / ls_ft_mix | DEV | -0.52 / 3.05 | 0.798 / 0.786 | 0.679 / 0.685 | 48.7 / 41.9 | |
| drumsep6_gate (MDX23C DrumSep + coverage and pitch gates) | DEV | 2.06 | 0.806 | 0.725 | 31.5 | |
| drumsep6_gate | TEST | 1.61 | 0.872 | 0.707 | 103.1 | 76.5 (verify re-run) |
| drumsep6_gate | FRESH | 2.01 | 0.895 | 0.591 | 160.7 | 80.6 |
| other ds6 variants (cover, full, pitchhh, tonaltoms, tonalall, resum, mixdirect) | DEV | -0.78 to 5.79 | 0.687-0.809 | 0.607-0.725 | 19.2-57.3 | |
| smk_g2 (v1 mask, gamma 2) | DEV / TEST | 9.60 / 12.73 | 0.808 / 0.845 | 0.749 / 0.777 | 15.0 / 9.2 | |
| smk_v2g1 | DEV | 8.99 | 0.812 | 0.721 | 39.8 | |
| smk_v2g15 | DEV | 9.45 | 0.810 | 0.735 | 27.7 | |
| **smk_v2g2** | DEV | 9.57 | 0.807 | 0.740 | 21.5 | 1.8 (mask only) |
| smk_v2g2 | TEST | 12.32 | 0.903 | 0.801 | 13.6 | 15.0 (with CPU Demucs) |
| smk_v2g2 | FRESH | 14.96 | 0.824 | 0.644 | 20.4 | 15.6 |
| smk_v2g3 | DEV | 9.55 | 0.800 | 0.738 | 16.3 | |
| smk other (g1, g25, g3, g4, cascades, s8k) | DEV | 6.2-9.9 | 0.79-0.82 | 0.64-0.81 | 6.1-49.8 | |
| oracle (ref audio, 4 DEV items) | DEV | 100 | 0.918 | 0.918 | 0 | |

Verification re-ran TEST for baseline, smk_v2g2 and ds6 from scratch and reproduced the stored numbers. FRESH was scored once.

## Why there is no winner
- smk_v2g2 is the only candidate with real rejection (12.3 dB TEST, 15.0 FRESH; net false notes 118.6 to 13.6 TEST, 164 to 20 FRESH), but it damages the kit on held-out data. FRESH clean F1 fell 0.891 to 0.824 (MDB-only 0.939 to 0.806); snare recall 0.79 to 0.71, hi-hat recall 0.85 to 0.77. The TEST gain (0.852 to 0.903) came mostly from ENST hat/ride recall, so it does not generalise.
- Real songs (chart-model note counts on stored stems, `verify_real.py`): yellow-cymbal (hi-hat) notes drop Hook 677 to 126 and Cruel's Thesis 1276 to 134 with smk_g2 (v2g1: 511 and 519). Stem RMS falls 17-36%. The hat lane is removed, not just the percussion. For Cruel, snare notes did not fall (890 to 931) and yellow-tom notes rose (102 to 283), so the likely percussion is still charted. It is not a fix for Cruel.
- ds6 and ls_mix reject little (1.6-2.0 dB and 4.8-5.8 dB). ds6 leaves shaker and tambourine at about 316-349 net false notes/min (baseline 320 and 348). ls_mix is worse than baseline on FRESH.

## Costs
- smk_v2g2: about 15 s per audio-min with CPU Demucs (1.9 s for the mask net alone), small extra memory; weights trained locally (E-GMD, TimGM6mb, STAR Drums test split).
- ds6: 76-140 s/min; ls_mix 10-93 s/min.
- Downloads and licences: see `LICENSES.md` (tinysoundfont MIT, GeneralUser GS, FluidR3_GM MIT, MuseScore General MIT, TimGM6mb GPL-2 used only for local rendering, LarsNet weights CC BY-NC 4.0, htdemucs_ft MIT, DrumSep upstream licence not stated). Local, non-commercial research only.

## Known failure modes
Castanets and timbale still leak through smk_v2g2 (FRESH net false notes/min: castanets 50.4, timbale 65.7, conga 13.8, cabasa 9.6; baseline castanets 45.8). Hat-like shaker parts and real hats are not separable by the mask, so real hats are removed. Synthetic GM percussion is dry compared with real hand drums, so dB values are not absolute. n is small (12 per split, 6 fresh). Quieter output (about 17% RMS) is invisible to F1. No audio was listened to and real songs have no ground truth.

## What would improve it
1. Train the mask on real percussion recordings (real multitrack percussion, not GM synthesis) plus a positive-control loss that penalises removing hi-hats, ride and kit tom hits.
2. Retrain the chart model on stems from the new separator so it sees the same artefacts.
3. Evaluate smk_v2g1 (a gentler setting) on TEST and FRESH. It was only run on DEV and real songs.
4. A hat-aware path (keep hi-hat/ride band from the baseline stem, mask only the snare/tom/low-mid bands) might preserve hats while still removing hand drums. Not tried.
5. Add listening checks and a real-song percussion annotation set.

## Reproduce
`.venv/bin/python experiments/kitsep/bench.py --cand <key> --split dev|test --device mps|cpu`; `bench_fresh.py --cand vbase|vsmk|vds6|vls`; `verify_report.py`; `verify_real.py`. Results are in `/Volumes/maxone/chartgen/kitsep/results/`.
