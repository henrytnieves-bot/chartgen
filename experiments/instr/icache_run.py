"""Resumable feature stages for the instrument-labelled cache.
  uv run python experiments/instr/icache_run.py sep_star | sep_egmd | clean   (run with nohup; sep_* hold a GPU slot while working)
Outputs under /Volumes/maxone/chartgen/instruments/icache/: feats/<cond>/<id>.npy (f16 [T,84]), accomp/<id>.npy (f16 [2,N] bass+other+vocals of STAR train mixes),
items.json (frozen item list + which E-GMD performances go through Demucs), sep_meta/<id>.json (mix levels etc.)."""
import json, os, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from chartgen import audio, config
import icache_items as I

SR = config.SAMPLE_RATE
O = I.OUT
CHUNK = 150 * SR


def freeze():
    p = O + "/items.json"
    if os.path.exists(p):
        return json.load(open(p))
    star = I.star_items(); eg = I.egmd_items()
    sub = sorted(I.egmd_sep_subset(eg))
    d = dict(star=star, egmd=eg, egmd_sep=sub)
    json.dump(d, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    return d


def save(path, a):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path + ".tmp.npy", a); os.replace(path + ".tmp.npy", path)


def sep_chunked(x):
    """x [2,N] -> dict of stems, 150 s chunks (memory)."""
    outs = [audio.separate(x[:, a:a + CHUNK]) for a in range(0, x.shape[1], CHUNK)]
    return {k: np.concatenate([o[k] for o in outs], 1) for k in outs[0]}


def sep_star(log):
    from common import gpu_slot
    d = freeze()
    for it in d["star"]:
        fp = f"{O}/feats/sep/{it['id']}.npy"; ap = f"{O}/accomp/{it['id']}.npy"
        if os.path.exists(fp) and (it["split"] != "train" or os.path.exists(ap)):
            continue
        t0 = time.time()
        x = audio.load_audio(it["audio"])
        with gpu_slot(log):
            s = sep_chunked(x)
        if it["split"] == "train":
            save(ap, (s["bass"] + s["other"] + s["vocals"]).astype(np.float16))
        save(fp, audio.features(s["drums"].mean(0)).astype(np.float16))
        log(f"star sep {it['id']} {x.shape[1]/SR:.0f}s {time.time()-t0:.1f}s")


def accomp_excerpt(pool, n, rng):
    """Random accompaniment excerpt of n samples, concatenated from random pool items if needed (20 ms crossfades)."""
    out = np.zeros((2, 0), np.float32); fade = int(0.02 * SR)
    while out.shape[1] < n:
        a = np.load(pool[int(rng.integers(len(pool)))], mmap_mode="r")
        need = n - out.shape[1]
        L = min(need, a.shape[1]); o = int(rng.integers(0, a.shape[1] - L + 1))
        seg = np.asarray(a[:, o:o + L], np.float32)
        if out.shape[1] and L > 2 * fade:
            w = np.linspace(0, 1, fade, dtype=np.float32)
            seg[:, :fade] *= w; out[:, -fade:] *= (1 - w)
            out[:, -fade:] += seg[:, :fade]; seg = seg[:, fade:]
        out = np.concatenate([out, seg], 1)
    return out[:, :n]


def sep_egmd(log):
    from common import gpu_slot
    d = freeze()
    pool = sorted(f"{O}/accomp/{it['id']}.npy" for it in d["star"] if it["split"] == "train")
    pool = [p for p in pool if os.path.exists(p)]
    assert len(pool) >= 100, f"only {len(pool)} accompaniment items; run sep_star first"
    pool = sorted(pool)
    sub = set(d["egmd_sep"])
    its = [it for it in d["egmd"] if it["id"] in sub]
    for k, it in enumerate(its):
        fp = f"{O}/feats/sep/{it['id']}.npy"
        if os.path.exists(fp):
            continue
        t0 = time.time()
        rng = I.rng_for(it["id"], "mix")
        dr = audio.load_audio(it["audio"], mono=True)[0]
        n = len(dr)
        ac = accomp_excerpt(pool, n, rng)
        rd = float(np.sqrt(np.mean(dr ** 2)) + 1e-9); ra = float(np.sqrt(np.mean(ac ** 2)) + 1e-9)
        db = float(rng.uniform(-6, 6))
        g = 10 ** (db / 20) * ra / rd
        mix = ac + g * dr[None]
        pk = float(np.abs(mix).max())
        if pk > 0.99:
            mix *= 0.99 / pk
        with gpu_slot(log):
            s = sep_chunked(mix.astype(np.float32))
        save(fp, audio.features(s["drums"].mean(0)).astype(np.float16))
        os.makedirs(O + "/sep_meta", exist_ok=True)
        json.dump(dict(drums_db_vs_acc=db, peak_scale=min(1.0, 0.99 / pk)), open(f"{O}/sep_meta/{it['id']}.json", "w"))
        log(f"egmd sep [{k+1}/{len(its)}] {it['id']} {n/SR:.0f}s db={db:+.1f} {time.time()-t0:.1f}s")


def clean(log):
    d = freeze()
    for it in d["star"] + d["egmd"]:
        src = it["drums"] if it["source"] == "star" else it["audio"]
        if src is None:
            continue
        fp = f"{O}/feats/clean/{it['id']}.npy"
        if os.path.exists(fp):
            continue
        t0 = time.time()
        x = audio.load_audio(src, mono=True)[0]
        save(fp, audio.features(x).astype(np.float16))
        log(f"clean {it['id']} {len(x)/SR:.0f}s {time.time()-t0:.1f}s")


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True)
    f = open(f"{O}/log_{sys.argv[1]}.txt", "a", buffering=1)
    def log(m):
        l = f"{time.strftime('%H:%M:%S')} {m}"; print(l, flush=True); f.write(l + "\n")
    {"sep_star": sep_star, "sep_egmd": sep_egmd, "clean": clean}[sys.argv[1]](log)
    log("done")
