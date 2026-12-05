"""Build the kit-separation benchmark (24 items: 12 dev + 12 test) under /Volumes/maxone/chartgen/kitsep/bench/.

Each item = a 30-45 s crop of a real recording with known kit onsets (MDB Drums full mix / ENST minus-one wet drums + accompaniment)
+ synthetic NON-KIT percussion rendered from a General-MIDI soundfont (DEV: GeneralUser GS, TEST: FluidR3_GM).
Files per item: mix.wav (no percussion), mixperc.wav (= mix + sum of percussion), ref.wav (drum-only reference scaled to its level in the mix),
perc_<k>.wav (each injected instrument as added to the mix), meta.json.   Resumable; fixed seeds.

    .venv/bin/python experiments/kitsep/build_bench.py [--split dev|test|both]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

sys.path.insert(0, "src")
from chartgen import audio, config  # noqa: E402

SR = 44100
ROOT = config.DATA_ROOT / "kitsep"
BENCH = ROOT / "bench"
SFDIR = ROOT / "sf"
MDB = config.DATA_ROOT / "instruments" / "mdb" / "MDB Drums"
MDBP = config.DATA_ROOT / "instruments" / "mdb_proc"
ENST = config.DATA_ROOT / "instruments" / "enst" / "ex" / "ENST-drums-public"
ENSTP = config.DATA_ROOT / "instruments" / "enst" / "proc"

INSTR = {"bongo": [60, 61], "conga": [62, 63, 64], "timbale": [65, 66], "agogo": [67, 68], "cabasa": [69], "maracas": [70],
         "guiro": [73, 74], "claves": [75], "woodblock": [76, 77], "triangle": [80, 81], "shaker": [82],
         "clap": [39], "tambourine": [54], "cowbell": [56]}
GROUP = {"bongo": "hand", "conga": "hand", "timbale": "hand", "cabasa": "shaker", "maracas": "shaker", "shaker": "shaker", "guiro": "shaker",
         "claves": "click", "woodblock": "click", "triangle": "click", "agogo": "click",
         "clap": "heldout", "tambourine": "heldout", "cowbell": "heldout"}

# (source dataset, track, [(instrument, style)])
PLAN = {
    "dev": {"soundfont": "GeneralUser-GS", "seed": 1000, "items": [
        ("mdb", "MusicDelta_Beatles", [("conga", "sync_groove")]),
        ("enst", "d1", [("bongo", "free_poisson")]),
        ("mdb", "MusicDelta_Disco", [("shaker", "sync_16th")]),
        ("enst", "d2", [("cabasa", "free_poisson"), ("timbale", "sync_groove")]),
        ("mdb", "MusicDelta_FunkJazz", [("claves", "sync_8th")]),
        ("enst", "d1", [("woodblock", "free_poisson")]),
        ("mdb", "MusicDelta_Grunge", [("maracas", "sync_16th"), ("conga", "free_poisson")]),
        ("enst", "d2", [("guiro", "free_bursts")]),
        ("mdb", "MusicDelta_Punk", [("triangle", "sync_8th"), ("bongo", "sync_groove")]),
        ("enst", "d1", [("agogo", "sync_8th")]),
        ("mdb", "MusicDelta_Shadows", [("timbale", "free_bursts")]),
        ("enst", "d2", [("shaker", "free_poisson"), ("claves", "sync_8th")])]},
    "test": {"soundfont": "FluidR3_GM", "seed": 2000, "items": [
        ("mdb", "MusicDelta_Britpop", [("clap", "sync_backbeat")]),
        ("enst", "d3", [("cowbell", "sync_8th")]),
        ("mdb", "MusicDelta_FusionJazz", [("tambourine", "sync_16th")]),
        ("enst", "d3", [("conga", "sync_groove"), ("cowbell", "free_poisson")]),
        ("mdb", "MusicDelta_Gospel", [("tambourine", "sync_backbeat"), ("shaker", "free_poisson")]),
        ("enst", "d2", [("bongo", "free_poisson")]),
        ("mdb", "MusicDelta_ModalJazz", [("clap", "free_poisson"), ("timbale", "sync_groove")]),
        ("enst", "d3", [("cowbell", "sync_quarter"), ("maracas", "sync_16th")]),
        ("mdb", "MusicDelta_SpeedMetal", [("tambourine", "free_bursts")]),
        ("enst", "d2", [("claves", "sync_8th")]),
        ("enst", "d3", [("clap", "sync_backbeat"), ("cabasa", "sync_16th")]),
        ("enst", "d2", [("guiro", "free_poisson"), ("triangle", "sync_8th")])]},
}


def active_rms(x: np.ndarray) -> float:
    """RMS over 50 ms frames within 30 dB of the loudest frame (mono)."""
    x = x.mean(0) if x.ndim == 2 else x
    n = len(x) // 2205
    e = (x[: n * 2205].reshape(n, 2205) ** 2).mean(1)
    k = e > e.max() * 1e-3
    return float(np.sqrt(e[k].mean())) if k.any() else 0.0


def read_ann(npz: Path):
    z = np.load(npz)
    return np.asarray(z["times"], float), np.array([str(x) for x in z["labels"]])


def enst_pool(drummer: str):
    out = []
    for p in sorted(ENSTP.glob(f"{drummer}_*.npz")):
        stem = p.stem[3:]
        wav = ENST / f"drummer_{drummer[1]}" / "audio" / "wet_mix" / f"{stem}.wav"
        if sf.info(wav).duration >= 30:
            out.append(p.stem)
    return out


# ----------------------------------------------------------------------------- percussion patterns
def patterns(style, notes, dur, bpm, phase, rng):
    """-> list of (time s, midi note, velocity)."""
    ev = []
    beat = 60.0 / bpm
    step = beat / 4
    if style.startswith("sync"):
        t0 = phase - np.ceil(phase / (4 * beat)) * 4 * beat  # start of a bar at or before 0
        nbar = int((dur - t0) / (4 * beat)) + 1
        base = None
        if style == "sync_groove":
            nstep = rng.integers(6, 10)
            base = {int(s): int(rng.choice(notes)) for s in rng.choice(16, nstep, replace=False)}
        for b in range(nbar):
            for s in range(16):
                t = t0 + b * 4 * beat + s * step + rng.normal(0, 0.004)
                if not (0 <= t < dur):
                    continue
                if style == "sync_16th":
                    ev.append((t, int(rng.choice(notes)), int(rng.integers(55, 100) + (20 if s % 4 == 0 else 0))))
                elif style == "sync_8th" and s % 2 == 0 and rng.random() > 0.1:
                    ev.append((t, int(rng.choice(notes)), int(rng.integers(75, 120))))
                elif style == "sync_quarter" and s % 4 == 0:
                    ev.append((t, int(rng.choice(notes)), int(rng.integers(80, 120))))
                elif style == "sync_backbeat" and s in (4, 12):
                    ev.append((t, int(rng.choice(notes)), int(rng.integers(90, 125))))
                elif style == "sync_groove" and s in base and rng.random() > 0.08:
                    ev.append((t, base[s], int(rng.integers(70, 120))))
    elif style == "free_poisson":
        t = rng.uniform(0, 1.0)
        rate = rng.uniform(1.5, 5.0)
        while t < dur:
            ev.append((t, int(rng.choice(notes)), int(rng.integers(55, 125))))
            t += max(0.07, rng.exponential(1 / rate))
    elif style == "free_bursts":
        t = rng.uniform(0, 2.0)
        while t < dur:
            n = int(rng.integers(4, 11)); sp = rng.uniform(0.08, 0.16)
            for i in range(n):
                if t + i * sp < dur:
                    ev.append((t + i * sp + rng.normal(0, 0.005), int(rng.choice(notes)), int(rng.integers(60, 120))))
            t += n * sp + rng.uniform(0.8, 3.5)
    return sorted(ev)


def render(sfpath, events, n, rng):
    """GM channel-10 render of one instrument -> [2,n] float32 (random pan, tone, light reverb)."""
    import tinysoundfont as tsf
    s = tsf.Synth(samplerate=SR)
    sid = s.sfload(str(sfpath))
    s.program_select(9, sid, 128, 0)
    out = np.zeros((n, 2), np.float32)
    pos = 0
    for t, note, vel in events + [(n / SR + 5, 0, 0)]:
        p = min(n, int(round(t * SR)))
        if p > pos:
            out[pos:p] = np.frombuffer(s.generate(p - pos), np.float32).reshape(-1, 2)
            pos = p
        if pos >= n:
            break
        s.noteon(9, note, vel)
    x = out.T.copy()
    if rng.random() < 0.6:  # random tone: low-pass
        x = sosfilt(butter(2, rng.uniform(5000, 16000), "low", fs=SR, output="sos"), x, axis=1).astype(np.float32)
    wet = rng.uniform(0.0, 0.3)
    if wet > 0.02:  # random room: exponentially decaying noise IR
        rt = rng.uniform(0.15, 0.8)
        t = np.arange(int(rt * SR)) / SR
        ir = rng.standard_normal((2, len(t))) * np.exp(-6.9 * t / rt)
        ir /= np.sqrt((ir ** 2).sum(1, keepdims=True))
        r = np.stack([fftconvolve(x[c], ir[c])[:n] for c in range(2)])
        x = ((1 - wet) * x + wet * r).astype(np.float32)
    pan = rng.uniform(-0.6, 0.6)
    x = x * np.array([[np.sqrt((1 - pan) / 2) * 1.414], [np.sqrt((1 + pan) / 2) * 1.414]], np.float32)
    return x


def build_item(split, idx, spec, plan):
    iid = f"{split}{idx:02d}"
    d = BENCH / split / iid
    if (d / "meta.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(plan["seed"] + idx)
    src, trk, perc = spec
    if src == "enst":
        name = rng.choice([t for t in enst_pool(trk) if t not in USED])
        USED.add(name)
        stem = name[3:]
        drum = audio.load_audio(ENST / f"drummer_{name[1]}" / "audio" / "wet_mix" / f"{stem}.wav")
        acc = audio.load_audio(ENST / f"drummer_{name[1]}" / "audio" / "accompaniment" / f"{stem}.wav")
        n = min(drum.shape[1], acc.shape[1])
        mix = drum[:, :n] + acc[:, :n]
        sc = 1.0 / max(1.0, float(np.abs(mix).max()))
        mix, ref = mix * sc, drum[:, :n] * sc
        times, labels = read_ann(ENSTP / f"{name}.npz")
        alpha = 1.0
    else:
        name = trk
        mix = audio.load_audio(MDB / "audio" / "full_mix" / f"{name}_MIX.wav")
        drum = audio.load_audio(MDB / "audio" / "drum_only" / f"{name}_Drum.wav")
        n = min(mix.shape[1], drum.shape[1]); mix, drum = mix[:, :n], drum[:, :n]
        times, labels = read_ann(MDBP / f"{name}.npz")
        alpha = float((mix * drum).sum() / (drum * drum).sum())  # drum-only stem -> its level inside the full mix
        ref = drum * alpha
    L = n / SR
    dur = min(L, float(rng.uniform(30, 45)))
    best = None
    for _ in range(20):  # prefer a crop with plenty of kit onsets
        st = float(rng.uniform(0, L - dur)) if L > dur else 0.0
        k = int(((times >= st) & (times < st + dur)).sum())
        if best is None or k > best[1]:
            best = (st, k)
        if k >= 60:
            break
    st = best[0]
    a, b = int(st * SR), int((st + dur) * SR)
    mix, ref = mix[:, a:b].astype(np.float32), ref[:, a:b].astype(np.float32)
    N = mix.shape[1]
    m = (times >= st) & (times < st + dur)
    kt, kl = times[m] - st, labels[m]
    nonkit = np.isin(kl, ["cb", "TMB"])  # percussion natively present in the dataset audio
    tempo, beats = __import__("librosa").beat.beat_track(y=ref.mean(0), sr=SR, units="time")
    bpm = float(np.atleast_1d(tempo)[0])
    while bpm < 70: bpm *= 2
    while bpm > 150: bpm /= 2
    phase = float(beats[0]) if len(beats) else 0.0
    ref_lvl = active_rms(ref)
    tracks, meta_p = [], []
    for ins, style in perc:
        notes = INSTR[ins]
        ev = patterns(style, notes, dur - 0.3, bpm, phase, rng)
        x = render(SFDIR / f"{plan['soundfont']}.sf2", ev, N, rng)
        lvl = float(rng.uniform(-9, 3))
        x *= ref_lvl * 10 ** (lvl / 20) / max(active_rms(x), 1e-9)
        tracks.append(x)
        meta_p.append(dict(instrument=ins, group=GROUP[ins], style=style, level_db=lvl, onsets=[round(e[0], 4) for e in ev],
                           notes=[e[1] for e in ev], vels=[e[2] for e in ev]))
    mp = mix + sum(tracks)
    peak = max(float(np.abs(mp).max()), float(np.abs(mix).max()))
    g = 0.98 / peak if peak > 0.98 else 1.0
    for fn, x in (("mix", mix), ("mixperc", mp), ("ref", ref)):
        sf.write(d / f"{fn}.wav", (x * g).T, SR, subtype="FLOAT")
    for p, x in zip(meta_p, tracks):
        sf.write(d / f"perc_{p['instrument']}.wav", (x * g).T, SR, subtype="FLOAT")
    json.dump(dict(id=iid, split=split, source=src, track=name, start=st, dur=N / SR, soundfont=plan["soundfont"], alpha=alpha,
                   tempo=bpm, phase=phase, gain=g, ref_active_rms=ref_lvl, perc=meta_p,
                   kit_times=[round(float(t), 4) for t in kt[~nonkit]], kit_labels=[str(x) for x in kl[~nonkit]],
                   native_perc_times=[round(float(t), 4) for t in kt[nonkit]], native_perc_labels=[str(x) for x in kl[nonkit]]),
              open(d / "meta.json", "w"))
    print(iid, src, name, f"{N / SR:.0f}s", "kit onsets", int((~nonkit).sum()), [(p["instrument"], p["style"], round(p["level_db"], 1)) for p in meta_p], flush=True)


USED: set = set()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="both")
    a = ap.parse_args()
    for split in (["dev", "test"] if a.split == "both" else [a.split]):
        for i, spec in enumerate(PLAN[split]["items"]):
            build_item(split, i, spec, PLAN[split])
