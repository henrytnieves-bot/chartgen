"""Real-Demucs training pool for synthmask_kitmask v2 (the 'residual of Demucs outputs' mitigation).
STAR Drums (already on disk; test split, 26 tracks) = re-synthesised drum stem + real non-drum recording.  For each track take 4 random 40 s segments,
optionally inject synthetic percussion into the mix BEFORE Demucs (60%), run htdemucs (MPS inside gpu_slot) and store
  stem  = Demucs drums stem (mono mean)   kit = least-squares scaled re-synthesised drum reference (mono)   (non-kit target = stem - kit).
.venv/bin/python experiments/kitsep/smk_realpool.py"""
import glob, json, os, sys
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf
import common
import smk_lib as L

D = "/Volumes/maxone/chartgen/instruments/star/STAR_publication/data/test/audio/"
SEG, NSEG = 40 * 44100, 4
mixes = sorted(glob.glob(D + "mix/*.flac"))
rng = np.random.default_rng(5)
perc = np.load(L.POOL + "perc_pool.npy", mmap_mode="r"); pm = json.load(open(L.POOL + "perc_pool.json"))
stems, kits, meta = [], [], []
with common.gpu_slot() as slot:
    from chartgen import audio
    for ti, f in enumerate(mixes):
        ref_f = f.replace("/mix/", "/re_synthesized_drum/").replace("_mix_", "_re_synth_drum_")
        mix, sr = sf.read(f, dtype="float32"); ref, _ = sf.read(ref_f, dtype="float32")
        assert sr == 48000
        from scipy.signal import resample_poly
        mix, ref = resample_poly(mix.T, 147, 160, axis=1).astype(np.float32), resample_poly(ref.T, 147, 160, axis=1).astype(np.float32)
        n = min(mix.shape[1], ref.shape[1])
        val = ti % 7 == 3          # 4 held-out tracks -> val
        pidx = [i for i in range(len(pm)) if (i % 10 == 0) == val]
        for si in range(NSEG):
            st = int(rng.integers(0, max(1, n - SEG)))
            m, r = mix[:, st: st + SEG].copy(), ref[:, st: st + SEG]
            if r.shape[1] < SEG or np.abs(r).max() < 1e-3: continue
            injected = []
            if rng.random() < 0.6:
                rr = L.rms_active(r.mean(0))
                for _ in range(int(rng.integers(1, 3))):
                    c = np.asarray(perc[pidx[rng.integers(len(pidx))]], np.float32)
                    c = np.tile(c, int(np.ceil(SEG / len(c))))[:SEG]
                    if rng.random() < 0.7: c = L.rand_eq(c, rng, 8.0).astype(np.float32)
                    if rng.random() < 0.5: c = L.reverb(c, rng).astype(np.float32)
                    rp = L.rms_active(c)
                    if rp < 1e-5: continue
                    g = rr / rp * 10 ** (rng.uniform(-12, 3) / 20)
                    pan = rng.uniform(-0.5, 0.5)
                    m += np.stack([c * g * np.sqrt((1 - pan) / 2) * 1.414, c * g * np.sqrt((1 + pan) / 2) * 1.414])
                    injected.append(float(g))
            stem = audio.separate(m, device="mps")["drums"].mean(0)
            k = r.mean(0)
            a = float((stem * k).sum() / ((k * k).sum() + 1e-9))
            stems.append(stem.astype(np.float16)); kits.append((a * k).astype(np.float16))
            meta.append({"track": os.path.basename(f), "val": val, "start": st, "injected": len(injected), "a": a})
            print(ti, si, "val" if val else "tr", "inj", len(injected), "a %.2f" % a, flush=True)
np.save(L.POOL + "real_stems.npy", np.stack(stems)); np.save(L.POOL + "real_kits.npy", np.stack(kits))
json.dump(meta, open(L.POOL + "real_pool.json", "w"))
print("real pool", len(meta))
