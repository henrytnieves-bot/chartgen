"""Fast DEV-only sweep of larsnet_sum knobs (no chart model): rejection (unmasked mean), SI-SDR clean/perc, kit-energy retention.
usage: ls_sweep.py <split> '<json list of cfg dicts>' [--limit N]   (needs masks cached by a bench run)"""
import json, os, sys
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf
import bench, larsnet_core as lc

split = sys.argv[1]; cfgs = json.loads(sys.argv[2]); limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
metas = bench.load_items(split)[:limit]
data = []
for m in metas:
    d = bench.ROOT / "bench" / split / m["id"]
    ref = sf.read(d / "ref.wav", dtype="float32")[0].T.copy()
    ws = {t: sf.read(d / fn, dtype="float32")[0].T.copy() for t, fn in (("clean", "mix.wav"), ("perc", "mixperc.wav"))}
    xs = {t: np.load(lc.CACHE / f"dem_htdemucs_{lc._hash(w)}.npy") for t, w in ws.items()}
    ms = {t: lc.masks_cached(x) for t, x in xs.items()}
    Ps = {p["instrument"]: sf.read(d / f"perc_{p['instrument']}.wav", dtype="float32")[0].T for p in m["perc"]}
    data.append((m, ref, xs, ms, Ps))
for cfg in cfgs:
    rej, sc, sp, ret = [], [], [], []
    for m, ref, xs, ms, Ps in data:
        Sc, Sp = lc.resum(xs["clean"], ms["clean"], cfg), lc.resum(xs["perc"], ms["perc"], cfg)
        L = Sp - Sc
        kit = np.asarray(m["kit_times"], float); rng = np.random.default_rng(7)
        for p in m["perc"]:
            r = bench.rejection(Ps[p["instrument"]], L, p["onsets"], kit, rng)
            if r["rej_unmasked_db"] is not None: rej.append((r["rej_unmasked_db"], r["spec_rej_unmasked_db"]))
        sc.append(bench.sisdr(Sc, ref)); sp.append(bench.sisdr(Sp, ref))
        ret.append(10 * np.log10((Sc ** 2).sum() / (xs["clean"] ** 2).sum()))
    r = np.array(rej)
    print(json.dumps(cfg), f"| rej {r[:,0].mean():.2f} (med {np.median(r[:,0]):.2f}) spec {r[:,1].mean():.2f} | sisdr clean {np.mean(sc):.2f} perc {np.mean(sp):.2f} | kit energy kept vs demucs stem {np.mean(ret):.2f} dB", flush=True)
