"""Verify pilot: decode audio, check annotation vs audio onsets (re-synthesised drum stem), count hits per class.
uv run python experiments/instr/star_verify.py"""
import os, glob, json, sys, numpy as np, soundfile as sf
from collections import Counter, defaultdict
from scipy.signal import butter, sosfilt
R = "/Volumes/maxone/chartgen/instruments/star/STAR_publication/data"
CLS = "BD SD SS CHH PHH OHH HT MT LT RD RB CRC SPC CHC CL CLP TB CB".split()
ENV_FPS = 1000


def load_ann(p):
    rows = [l.split() for l in open(p) if l.strip()]
    return np.array([float(r[0]) for r in rows]), [r[1] for r in rows], np.array([int(r[2]) for r in rows])


def env(x, sr):
    x = sosfilt(butter(2, 200, "hp", fs=sr, output="sos"), x)
    e = np.abs(x); h = sr // ENV_FPS
    n = len(e) // h
    return e[:n * h].reshape(n, h).max(1)


def offsets(drum_path, ann_path, win=0.05):
    t, c, v = load_ann(ann_path)
    x, sr = sf.read(drum_path, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    e = env(x, sr)
    # isolated hits only (>=150 ms from any neighbour) so the nearest envelope rise belongs to this hit
    keep = np.ones(len(t), bool)
    for i in range(len(t)):
        d = np.abs(t - t[i]); d[i] = 9
        keep[i] = d.min() > 0.15
    out = []
    for i in np.where(keep)[0]:
        a, b = int((t[i] - win) * ENV_FPS), int((t[i] + win) * ENV_FPS)
        if a < 1 or b >= len(e): continue
        seg = e[a:b]; thr = 0.3 * seg.max()
        if seg.max() < 1e-3 or seg[:5].max() > 0.1 * seg.max(): continue   # needs a quiet lead-in to see an onset
        k = np.argmax(seg > thr)                      # first crossing of 30% of local peak = onset
        out.append((a + k) / ENV_FPS - t[i])
    return np.array(out), len(t), sr


def main():
    res = {}
    for split in ("training", "test"):
        ann = glob.glob(f"{R}/{split}/**/annotation/*.txt", recursive=True)
        cnt, empty, tot_dur = Counter(), 0, 0.0
        for p in ann:
            if os.path.getsize(p) == 0: empty += 1; continue
        res[split] = dict(n_ann_present=len(ann), n_empty=empty)
    # pilot = items with drums + annotation present
    pilot = []
    for dp in glob.glob(f"{R}/*/**/audio/re_synthesized_drum", recursive=True) + glob.glob(f"{R}/*/audio/re_synthesized_drum"):
        for f in glob.glob(dp + "/*.flac"):
            a = f.replace("/audio/re_synthesized_drum/", "/annotation/").replace("_re_synth_drum_", "_mix_").replace(".flac", ".txt")
            m = f.replace("re_synthesized_drum", "mix").replace("_re_synth_drum_", "_mix_")
            if os.path.exists(a) and os.path.exists(m): pilot.append((f, m, a))
    pilot = sorted(set(pilot)); print(len(pilot), "pilot items with annotation + mix + drum stem")
    allofs, per_item, dur_tot = [], [], 0.0
    hits = defaultdict(Counter)
    for f, m, a in pilot:
        sp = "training" if "/training/" in f else "test" if "/test/" in f else "validation"
        info = sf.info(f); mi = sf.info(m); dur_tot += info.duration
        t, c, v = load_ann(a)
        for k in c: hits[sp][k] += 1
        if os.path.getsize(a) == 0: continue
        o, n, sr = offsets(f, a)
        if len(o): allofs.append(o); per_item.append((os.path.basename(f), float(np.median(o)), len(o)))
    o = np.concatenate(allofs)
    fmt = dict(sr=info.samplerate, ch=info.channels, subtype=info.subtype, mix_sr=mi.samplerate, mix_ch=mi.channels)
    print("audio format example:", fmt)
    print("drum-stem onset - annotation (ms): median %.2f  mean %.2f  p10 %.2f p90 %.2f  n=%d" % tuple(
        [1000 * np.median(o), 1000 * o.mean(), *1000 * np.percentile(o, [10, 90]), len(o)]))
    med = np.array([x[1] for x in per_item]) * 1000
    print("per-item median offset ms: min %.1f median %.1f max %.1f over %d items" % (med.min(), np.median(med), med.max(), len(med)))
    print("total pilot duration (h): %.2f" % (dur_tot / 3600))
    for sp in hits:
        print(sp, sum(hits[sp].values()), {k: hits[sp][k] for k in CLS if hits[sp][k]})
    json.dump(dict(median_ms=float(1000 * np.median(o)), n_onsets=int(len(o)), hits={s: dict(h) for s, h in hits.items()},
                   hours=dur_tot / 3600, fmt=fmt, per_item=per_item),
              open("/Volumes/maxone/chartgen/instruments/star/pilot_verify.json", "w"))

if __name__ == "__main__":
    main()
