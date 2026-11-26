# chartgen — Clone Hero pro-drums charts from audio (SFT + RL)

```
mp3 ─► Demucs (drum stem) ─► policy net (8 pro-drums classes @100 fps) ─► decode ─┐
  └──► Beat This! beats ─► tempo map (octave-consistent, piecewise-constant) ──────┴► quantise ─► notes.chart
                                                                                         + Hard/Medium/Easy, song.ini,
                                                                                           song.opus (backing), drums.opus
```

## Training pipeline

| Stage | Command | What it does |
|---|---|---|
| Crawl | `chartgen manifest` | Pages Chorus Encore (`api.enchor.us/search/advanced`, the endpoint the open-source Bridge client uses) for 4-lane **pro** drums Expert charts with reviewed drums (7,870 as of 2026-11-26; `--all` for 24.6k incl. unreviewed). Throttled, resumable. |
| Download | `chartgen download [--limit N]` | Fetches `.sng` packages (~2.5 MB each) to `$CHARTGEN_DATA/raw`. Latest version per chart, one chart per song. Kept so reprocessing never re-downloads. |
| Build | `chartgen build` | Per package: mix all stems → Demucs drum stem → ADTOF-compatible spectrogram → parse `notes.mid`/`notes.chart` (tom markers, cymbal flags, disco flip, 2x kick, all difficulties) → **sync check** (cross-correlate chart vs drum-stem onsets; reject if < 75 % of notes land on an onset or the offset drifts > 35 ms across the song) → `.npz` + `stems/*.opus`. |
| SFT | `chartgen train` | Imitation of human charts. Backbone = ADTOF Frame-RNN (CNN + 3×BiGRU) **initialised from ADTOF's pretrained weights**; 8-way head (kick, snare, Y/B/G tom, Y/B/G cymbal) initialised from the matching 5-class rows. Masked BCE, ±1-frame target widening, kick loss masked around Expert+ 2x-kick notes. Per-class thresholds tuned on a song-disjoint val split. |
| RL | `chartgen rl [--unlabeled DIR]` | **GRPO**. Actions = Bernoulli note/no-note at each candidate site (local maxima of the policy's activation). G samples per crop, group-normalised advantages, closed-form Bernoulli KL to the frozen SFT model. Reward = human-chart F1 + drum-stem onset agreement − playability penalties (`rewards.py`). With `--unlabeled`, half the batches are songs with no chart (reward = audio agreement + rules only). |
| Eval | `chartgen eval CKPT` / `chartgen eval --baseline` | Event F1 @ 50 ms per class, lane F1 (tom/cym merged), rule violations per 100 notes. |
| Inference | `chartgen chart song.mp3 [--ckpt rl.pt \| --baseline]` | Writes a playable song folder. |

The **heuristic baseline** (`heuristic.py`: pretrained ADTOF + ride/crash and tom-pitch rules) is the reference the learned model has to beat. Its rules also make up the RL reward's playability terms (`events.playability_violations`): >2 hands at once, tom + cymbal on one lane, impossible re-hit speeds, double detections.

## Data and licensing

- Data root: `$CHARTGEN_DATA` (default `/Volumes/maxone/chartgen`).
- Chart packages contain copyrighted audio. The corpus is for local, non-commercial training only: never redistribute it, and keep the crawler throttled (defaults: 1.5 s between API calls, 2 s between downloads).
- ADTOF code and weights (via `adtof-pytorch`) are CC BY-NC-SA 4.0, so the models trained here inherit **non-commercial** terms.
- The ADTOF *dataset* (Zenodo 10.5281/zenodo.10084511) is request-only, needs an academic affiliation, and only has 5 merged classes. It can't supply tom/cymbal lane labels; the backbone weights already give us most of its value.

## Measured so far (4-song smoke test, 2026-11-26)

- Sync check: 91–97 % of chart notes on a drum-stem onset; drift ≤ 14 ms; ~11 s/song on M-series MPS.
- Writer/parser round trip: F1 ≥ 0.996 at 10 ms (losses are flams that collapse onto one tick).
- Zero-shot (ADTOF init, no training): F1 0.83; kick/snare ≈ 0.97; lane decisions (B cymbal 0.21, Y tom 0.40) are the weak spot the corpus is for.
- Tempo: 30 ms segment tolerance → 10–22 tempo events per song, median beat error 2–14 ms.

## Known gaps / next steps

1. **Tempo octave**: the tracker sometimes picks 2× the charter's BPM. It plays identically but reads busier. Fit the charter's octave choice from the corpus's human tempo maps.
2. **Difficulty reduction** is rule-based (`difficulty.py`); the corpus stores human Hard/Medium/Easy tracks for a learned reducer.
3. Accents/ghosts, drum fills/activation lanes, star power and sections are not generated yet.
4. Scale-out: the full 7,870-chart build is ~24 h of Demucs on the Mac, so it moves to AWS GPUs once the local subset results hold up.
