"""Build the training pools for synthmask_kitmask:  kit pool (E-GMD, kit-only MIDI, acoustic kits) and non-kit percussion pool
(TimGM6mb GM percussion renders + damped-sinusoid / noise-burst synthesis).  Output under /Volumes/maxone/chartgen/kitsep/synthmask/.
    .venv/bin/python experiments/kitsep/smk_pool.py kit|perc
CPU only, single process."""
import csv, json, os, sys
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100
OUT = "/Volumes/maxone/chartgen/kitsep/synthmask/"
EG = "/Volumes/maxone/chartgen/instruments/egmd/"
SF2 = "/Volumes/maxone/chartgen/kitsep/sf/TimGM6mb.sf2"
NONKIT_PITCH = {39, 54, 56, 69, 70, 82}   # clap, tambourine, cowbell, cabasa, maracas, shaker in the GM map


def build_kit():
    import pretty_midi
    kt = json.load(open(EG + "kit_table.json"))
    rows = [r for r in csv.DictReader(open(EG + "e-gmd-v1.0.0.csv")) if os.path.exists(EG + "files/" + r["audio_filename"])]
    keep, dropped = [], 0
    for r in rows:
        k = r["kit_name"]
        if kt.get(k, {}).get("class") != "acoustic" or "Cowbell" in k or "Tambourine" in k:
            dropped += 1; continue
        m = pretty_midi.PrettyMIDI(EG + "files/" + r["midi_filename"])
        if {n.pitch for i in m.instruments for n in i.notes} & NONKIT_PITCH:
            dropped += 1; continue
        keep.append(r)
    print("kit files kept", len(keep), "dropped", dropped, flush=True)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(keep))
    chunks, meta, pos = [], [], 0
    for j in order:
        r = keep[j]
        x, sr = sf.read(EG + "files/" + r["audio_filename"], dtype="float32")
        assert sr == SR
        if x.ndim > 1: x = x.mean(1)
        x = x[: 24 * SR]
        chunks.append(x.astype(np.float16)); meta.append({"file": r["audio_filename"], "kit": r["kit_name"], "off": pos, "n": len(x)})
        pos += len(x)
    np.save(OUT + "kit_pool.npy", np.concatenate(chunks))
    json.dump(meta, open(OUT + "kit_pool.json", "w"))
    print("kit pool", pos / SR / 60, "min", len(meta), "files")


# ------------------------------------------------------------------ percussion synthesis
def env_exp(n, tau):
    return np.exp(-np.arange(n) / SR / tau)


def bp(x, lo, hi):
    return sosfilt(butter(2, [lo, min(hi, SR / 2 - 100)], "band", fs=SR, output="sos"), x)


def hit_tonal(rng):  # conga / bongo / timbale like: damped sinusoids with pitch drop + noise attack
    f0 = np.exp(rng.uniform(np.log(100), np.log(1200)))
    n = int(rng.uniform(0.12, 0.6) * SR)
    t = np.arange(n) / SR
    drop = 1 + rng.uniform(0, 0.25) * np.exp(-t / 0.02)
    ph = 2 * np.pi * np.cumsum(f0 * drop) / SR
    tau = rng.uniform(0.04, 0.25)
    y = np.sin(ph) * env_exp(n, tau)
    for h, a in ((rng.uniform(1.5, 2.8), rng.uniform(0.1, 0.5)), (rng.uniform(2.8, 5.0), rng.uniform(0, 0.25))):
        y += a * np.sin(h * ph + rng.uniform(0, 6)) * env_exp(n, tau * rng.uniform(0.3, 0.8))
    k = int(rng.uniform(0.003, 0.015) * SR)
    y[:k] += rng.standard_normal(k) * rng.uniform(0.1, 0.6) * np.linspace(1, 0, k)
    if rng.random() < 0.5:  # metallic timbale ring
        y += rng.uniform(0.1, 0.4) * np.sin(2 * np.pi * f0 * rng.uniform(2.2, 3.5) * t) * env_exp(n, tau * 2)
    return y


def hit_shaker(rng):
    n = int(rng.uniform(0.04, 0.2) * SR)
    lo = rng.uniform(2500, 7000)
    y = bp(rng.standard_normal(n), lo, lo * rng.uniform(1.4, 2.6))
    sw = rng.uniform(0.2, 0.6)
    env = np.hanning(2 * n)[n:] ** 0.5 if rng.random() < 0.3 else np.minimum(np.arange(n) / (sw * n * 0.6 + 1), 1) * env_exp(n, rng.uniform(0.02, 0.08))
    return y * env


def hit_click(rng):  # claves / woodblock / cowbell / triangle: inharmonic damped partials
    n = int(rng.uniform(0.05, 1.0) * SR)
    t = np.arange(n) / SR
    base = np.exp(rng.uniform(np.log(500), np.log(3500)))
    y = np.zeros(n)
    for _ in range(rng.integers(1, 5)):
        f = base * rng.uniform(1, 3.2)
        y += rng.uniform(0.2, 1) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * env_exp(n, rng.uniform(0.01, 0.3) * (1 if rng.random() < 0.7 else 3))
    return y


def hit_clap(rng):
    n = int(rng.uniform(0.15, 0.4) * SR)
    y = np.zeros(n)
    for k in range(rng.integers(3, 6)):
        s = int(k * rng.uniform(0.006, 0.02) * SR)
        m = int(0.02 * SR)
        y[s: s + m] += rng.standard_normal(m)[: n - s] * np.linspace(1, 0.2, m)[: n - s]
    y = bp(y, rng.uniform(600, 1200), rng.uniform(2500, 6000))
    return y * (0.3 + env_exp(n, rng.uniform(0.04, 0.12)))


def hit_jingle(rng):  # tambourine
    n = int(rng.uniform(0.1, 0.5) * SR)
    t = np.arange(n) / SR
    y = bp(rng.standard_normal(n), rng.uniform(3000, 6000), 16000) * env_exp(n, rng.uniform(0.05, 0.2))
    for _ in range(rng.integers(2, 5)):
        y += 0.1 * np.sin(2 * np.pi * rng.uniform(4000, 9000) * t) * env_exp(n, 0.08)
    return y + 0.2 * hit_shaker(rng)[:n].mean() * 0


SYN = {"tonal": hit_tonal, "shaker": hit_shaker, "click": hit_click, "clap": hit_clap, "jingle": hit_jingle}
SF_NOTES = {"bongo": [60, 61], "conga": [62, 63, 64], "timbale": [65, 66], "agogo": [67, 68], "cabasa": [69], "maracas": [70], "guiro": [73, 74],
            "claves": [75], "woodblock": [76, 77], "triangle": [80, 81], "tambourine": [54], "cowbell": [56], "clap": [39], "shaker": [82], "vibraslap": [58]}


def pattern(rng, dur):
    style = rng.choice(["groove", "16th", "8th", "quarter", "backbeat", "poisson", "bursts"])
    out = []
    if style in ("poisson", "bursts"):
        t = rng.uniform(0, 0.5)
        while t < dur:
            if style == "poisson":
                out.append(t); t += rng.exponential(rng.uniform(0.15, 0.5))
            else:
                n = rng.integers(3, 10); sp = rng.uniform(0.06, 0.15)
                out += [t + i * sp for i in range(n)]; t += n * sp + rng.uniform(0.5, 2.5)
        return [x for x in out if x < dur]
    spb = 60 / rng.uniform(65, 185)
    t0 = rng.uniform(0, spb)
    div = {"groove": 4, "16th": 4, "8th": 2, "quarter": 1, "backbeat": 1}[style]
    step = spb / div
    pat = rng.random(16) < (0.55 if style == "groove" else 1.0)
    for i in range(int((dur - t0) / step)):
        if style == "backbeat" and (i % 4) not in (1, 3): continue
        if style == "groove" and not pat[i % 16]: continue
        out.append(t0 + i * step + rng.normal(0, 0.004))
    return [x for x in out if 0 <= x < dur]


def render_sf(synth, sid, name, times, vels, n):
    notes = SF_NOTES[name]
    out = np.zeros((n, 2), np.float32); pos = 0
    ev = sorted(zip(times, [int(np.random.choice(notes)) for _ in times], vels))
    for t, note, vel in ev + [(n / SR + 5, 0, 0)]:
        p = min(n, int(round(t * SR)))
        if p > pos:
            out[pos:p] = np.frombuffer(synth.generate(p - pos), np.float32).reshape(-1, 2); pos = p
        if pos >= n: break
        synth.noteon(9, note, vel)
    for note in range(128): synth.noteoff(9, note)
    return out.mean(1)


def render_syn(kind, times, vels, n, rng):
    y = np.zeros(n)
    kinds = [kind] if kind != "mixed" else None
    f0 = None
    for t, v in zip(times, vels):
        h = SYN[kind](rng) * (v / 127) ** 1.2
        s = int(t * SR)
        m = min(len(h), n - s)
        if m > 0: y[s: s + m] += h[:m]
    return y.astype(np.float32)


def build_perc(n_clips=600, dur=8.0):
    import tinysoundfont as tsf
    rng = np.random.default_rng(1)
    np.random.seed(1)
    n = int(dur * SR)
    clips, meta = [], []
    synth = tsf.Synth(samplerate=SR)
    sid = synth.sfload(SF2)
    synth.program_select(9, sid, 128, 0)
    sf_names, syn_names = list(SF_NOTES), list(SYN)
    for i in range(n_clips):
        use_sf = rng.random() < 0.55
        name = str(rng.choice(sf_names)) if use_sf else str(rng.choice(syn_names))
        times = pattern(rng, dur)
        if not times: continue
        vels = rng.integers(55, 128, len(times))
        x = render_sf(synth, sid, name, times, vels, n) if use_sf else render_syn(name, times, vels, n, rng)
        if rng.random() < 0.35 and name in ("tonal", "bongo", "conga", "timbale"):
            pass
        if np.abs(x).max() < 1e-4:
            continue
        x = x / (np.abs(x).max() + 1e-9) * 0.7
        clips.append(x.astype(np.float16)); meta.append({"src": "sf" if use_sf else "syn", "name": name, "onsets": [float(t) for t in times]})
        if (i + 1) % 100 == 0: print("perc clips", i + 1, flush=True)
    np.save(OUT + "perc_pool.npy", np.stack(clips))
    json.dump(meta, open(OUT + "perc_pool.json", "w"))
    print("perc pool", len(clips), "clips")


if __name__ == "__main__":
    {"kit": build_kit, "perc": build_perc}[sys.argv[1]]()
