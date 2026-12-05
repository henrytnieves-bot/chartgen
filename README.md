# chartgen — Clone Hero pro-drums charts from audio (SFT + RL)

```
mp3 ─► Demucs (drum stem) ─► policy net (8 pro-drums classes @100 fps) ─► decode ─┐
  └──► Beat This! beats ─► tempo map (octave-consistent, piecewise-constant) ──────┴► quantise ─► notes.chart
                                                                                         + Hard/Medium/Easy, song.ini,
                                                                                           song.opus (backing), drums.opus
```

## Quick start: Chart Studio with the released model

Chart Studio is a small local web app: drop in a song, then tune per-drum confidence dials, ghost-snare amount, hi-hat↔ride
color and cleanup stages while previewing the chart against the audio, and export a Clone Hero song folder.

```sh
uv sync                                                    # project env (.venv)
export CHARTGEN_DATA=~/chartgen-data                       # cache for prepared songs (default /Volumes/maxone/chartgen)
curl -L -o models/w4_widen.pt \
  https://github.com/henrytnieves-bot/chartgen/releases/download/w4-widen-v1/w4_widen.pt
mkdir -p "$CHARTGEN_DATA/tools" && python3 -m venv "$CHARTGEN_DATA/tools/sepvenv"   # separate env for the drum separator
"$CHARTGEN_DATA/tools/sepvenv/bin/pip" install "audio-separator[cpu]"   # [gpu] on CUDA machines
export STUDIO_CH_DIR="$HOME/Clone Hero/Songs"              # optional: where "Send to Clone Hero" copies charts
scripts/studio.sh                                          # then open http://127.0.0.1:8765
```

- Songs go in `test_charts/` (or drag one onto the page). Preparing a song runs BS-Roformer-SW drum separation (the separator
  downloads its model on first use) plus the drum model once, ~3–4 min on an M-series Mac; after that every dial re-renders in ~20 ms.
- `STUDIO_CH_HOST=<ssh host>` sends to Clone Hero on another machine over ssh/rsync. Put per-machine settings in
  `scripts/studio.local.env` (git-ignored); `scripts/studio.sh` loads it.
- The server binds to localhost. If Tailscale is installed, `scripts/studio.sh` also exposes it to your own tailnet with
  `tailscale serve` (turn off: `tailscale serve --http=8765 off`). There is no login, so don't expose it to the open internet.

## Model weights

[`w4_widen.pt`](https://github.com/henrytnieves-bot/chartgen/releases/tag/w4-widen-v1) (28.6 MB, sha256 `8d04d2a8a01ef3bd…`), the model Chart
Studio uses. Load with `torch.load(path, weights_only=True)`; build with `experiments/capacity/size_common.build(ck["w"])`.

- Architecture: ADTOF Frame-RNN (CNN + 3×BiGRU) widened 4× (7.15 M parameters), 8 pro-drums outputs at 100 fps
  (kick, snare, Y/B/G tom, Y/B/G cymbal) from an 84-bin log spectrogram of a separated drum stem.
- Initialised by function-preserving widening of ADTOF's pretrained weights, then supervised training for 150k steps on
  7,063 community-charted songs (not distributed).
- Per-pad thresholds tuned on a 60-song tuning split: `models/w4_thresholds.json` (also stored in the checkpoint).
- Event F1 @ 50 ms with low toms merged: 0.866 on a 200-song held-out split, 0.886 on the original 31-song val set
  (the earlier 1× model: 0.828; it was trained on less data, so width and data size are not separated). Splits are song-disjoint, but the 200-song split comes from the same corpus as training.
- **License: CC BY-NC-SA 4.0** (`models/LICENSE`; attribution and list of changes in `models/NOTICE.md`), inherited from the
  [ADTOF](https://github.com/MZehren/ADTOF) weights (Zehren, Alunno, Bientinesi) it was initialised from. Non-commercial use only;
  share derivatives under the same license.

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

## First local training run (385 songs, 2026-11-26)

400 packages downloaded; 385 pass the sync check (15 rejected). Song-disjoint split: 358 train / 31 val (44,884 Expert notes).
SFT: 30 epochs × ~7 min on MPS (best val at epoch 30, plateau from ~epoch 16). RL: 2,000 GRPO steps, 75 min.

| Val (31 songs), F1 @ 50 ms | overall | kick | snare | Y tom | Y cym | B tom | B cym | G tom | G cym | kick-speed viol./100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Heuristic baseline | 0.754 | 0.907 | 0.925 | 0.342 | 0.705 | 0.145 | 0.516 | 0.313 | 0.362 | 1.82 |
| ADTOF init (no training) | 0.747 | 0.910 | 0.927 | 0.529 | 0.704 | 0.207 | 0.545 | 0.378 | 0.331 | — |
| SFT | 0.825 | 0.914 | 0.947 | 0.663 | 0.805 | 0.154 | 0.640 | 0.765 | 0.584 | 1.70 |
| SFT + RL (best = step 100) | 0.826 | 0.915 | 0.945 | 0.665 | 0.799 | 0.157 | 0.659 | 0.767 | 0.572 | 1.62 |
| Human charts | — | | | | | | | | | 0.06 |

- SFT gains +0.07 F1 over the baseline, almost all on tom/cymbal lanes (G tom +0.45, G cym +0.22, Y tom +0.32).
- RL as configured adds nothing measurable: later steps cut violations 1.65 → 1.17/100 but lose ~0.004 F1. The crop-level reward gives each
  note decision a very noisy credit signal.
- B tom is only 219 val notes in 13 songs, so its F1 is noisy.
- Kick re-hits under 70 ms: model 1.6–1.7/100 notes vs human 0.06. They are likely detections of Expert+ 2x-kick notes or double detections.

## Known gaps / next steps

1. **Tempo octave**: the tracker sometimes picks 2× the charter's BPM. It plays identically but reads busier. Fit the charter's octave choice from the corpus's human tempo maps.
2. **Difficulty reduction** is rule-based (`difficulty.py`); the corpus stores human Hard/Medium/Easy tracks for a learned reducer.
3. Accents/ghosts, drum fills/activation lanes, star power and sections are not generated yet.
4. Scale-out: the full 7,870-chart build is ~24 h of Demucs on the Mac, so it moves to AWS GPUs once the local subset results hold up.

## License

- Code: [PolyForm Noncommercial 1.0.0](LICENSE). Free for personal, research, hobby and other non-commercial use; no commercial use.
- Model weights: CC BY-NC-SA 4.0 (see [Model weights](#model-weights)).
- No chart data or audio is included or distributed.

Required Notice: Copyright (c) 2026 henrytnieves-bot (https://github.com/henrytnieves-bot/chartgen)
