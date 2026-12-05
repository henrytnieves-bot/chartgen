"""Scout: separate test songs with the current pipeline (cached), run best chart ckpt, save probs + events."""
import sys, os, json, glob
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, soundfile as sf, torch
import common
from chartgen import audio
from chartgen.model import load
OUT = Path("/Volumes/maxone/chartgen/kitsep/stems"); OUT.mkdir(parents=True, exist_ok=True)
CK = "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"
names = ["Cruel", "Hook", "Bosstones"]
for f, n in zip(sorted(glob.glob("test_charts/*.mp3")), None or [None]*3):
    short = "cruel" if "Cruel" in f else "hook" if "Hook" in f else "bosstones"
    sp = OUT / f"{short}_drums.flac"
    if not sp.exists():
        with common.gpu_slot():
            mix = audio.load_audio(Path(f)); st = audio.separate(mix, device="mps")
            sf.write(sp, st["drums"].T, 44100)
            del mix, st
    d = sf.read(sp, dtype="float32", always_2d=True)[0].T
    feats = audio.features(d.mean(0))
    model, ck = load(CK, "cpu")
    probs = common.predict(model, feats, "cpu")
    ev = common.decode_fast(probs, ck["thresholds"])
    np.savez_compressed(OUT / f"{short}_probs.npz", probs=probs.astype(np.float16), times=ev.times, pads=ev.pads)
    cnt = np.bincount(ev.pads.astype(int), minlength=8)
    print(short, "dur", d.shape[1]/44100, "notes", len(ev.times), "per class", cnt.tolist(), flush=True)
