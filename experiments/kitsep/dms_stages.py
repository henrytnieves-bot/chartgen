"""Stage caches for dual_model_subtract. Each stage runs ONE model in memory, in <=60 s windows with overlap.
Cache: /Volumes/maxone/chartgen/kitsep/dms/inter/<sha1(wav)>_{A,O,B,K}.npy  (float16)
  A = htdemucs drums [2,N]; O = htdemucs other [2,N]; B = htdemucs_ft drums-specialist drums [2,N]; K = DrumSep 6 stems of A [6,N] mono.
Run:  .venv/bin/python experiments/kitsep/dms_stages.py --stage A|B|K --target dev|test|real
"""
import argparse, hashlib, os, sys, time, resource
from pathlib import Path
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
os.environ.setdefault("TORCH_HOME", "/Volumes/maxone/chartgen/kitsep/dms/torch")
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf, torch
SR = 44100
INTER = Path("/Volumes/maxone/chartgen/kitsep/dms/inter"); INTER.mkdir(parents=True, exist_ok=True)
DS = Path("/Volumes/maxone/chartgen/instruments/drumsep")
WIN, OVL = 60 * SR, 4 * SR


def key(wav): return hashlib.sha1(np.ascontiguousarray(wav, np.float32).tobytes()).hexdigest()[:16]
def path(k, s): return INTER / f"{k}_{s}.npy"


def windowed(fn, wav, nout):
    """fn([C,n]) -> [nout,n]; <=60 s windows, 4 s overlap, linear crossfade."""
    N = wav.shape[1]
    if N <= WIN: return fn(wav)
    out = np.zeros((nout, N), np.float32); wsum = np.zeros(N, np.float32); hop = WIN - OVL; s = 0
    while s < N:
        e = min(N, s + WIN); y = fn(wav[:, s:e]); w = np.ones(e - s, np.float32)
        if s > 0: w[:OVL] = np.linspace(0, 1, OVL, dtype=np.float32)
        if e < N: w[-OVL:] = np.minimum(w[-OVL:], np.linspace(1, 0, OVL, dtype=np.float32))
        out[:, s:e] += y * w; wsum[s:e] += w
        if e == N: break
        s += hop
    return out / np.maximum(wsum, 1e-6)


def stage_A(wav, device):  # htdemucs drums + other (current chartgen separate)
    from chartgen import audio
    def f(x):
        d = audio.separate(x.astype(np.float32), device=device); return np.concatenate([d["drums"], d["other"]]).astype(np.float32)
    y = windowed(f, wav, 4); return y[:2], y[2:]


_ft = None
def stage_B(wav, device):  # htdemucs_ft drums-specialist model only
    global _ft
    from demucs.apply import apply_model
    if _ft is None: _ft = _load_ft().to(device).eval()
    def f(x):
        t = torch.from_numpy(x.astype(np.float32))[None]; ref = t.mean(0); mu, sd = ref.mean(), ref.std() + 1e-8
        with torch.no_grad(): o = apply_model(_ft, (t - mu) / sd, device=device, shifts=0, split=True, overlap=0.25, progress=False)[0]
        return ((o * sd + mu)[_ft.sources.index("drums")]).numpy()
    return windowed(f, wav, 2)


def _load_ft():
    from demucs.pretrained import get_model
    return get_model("f7e0c4bc")


_ds = None
def stage_K(A, device="cpu"):  # DrumSep on A (htdemucs drums) -> [6,N] mono
    global _ds
    sys.path.insert(0, str(DS / "purepy")); sys.path.insert(0, str(DS / "msst"))
    import yaml
    from ml_collections import ConfigDict
    from models.mdx23c_tfc_tdf_v3 import TFC_TDF_net
    from utils.model_utils import demix
    if _ds is None:
        cfg = ConfigDict(yaml.load(open(DS / "dl/config.yaml"), Loader=yaml.FullLoader)); m = TFC_TDF_net(cfg)
        sd = torch.load(DS / "dl/drumsep.ckpt", map_location="cpu", weights_only=False)
        m.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd); _ds = (m.eval().to(device), cfg)
    m, cfg = _ds; names = ["kick", "snare", "toms", "hh", "ride", "crash"]
    def f(x):
        o = demix(cfg, m, x.astype(np.float32), torch.device(device), "mdx23c"); return np.stack([o[k].mean(0) for k in names]).astype(np.float32)
    return windowed(f, A.astype(np.float32), 6)


def targets(name):
    if name == "real":
        from chartgen import audio
        import glob
        fs = sorted(f for f in glob.glob("test_charts/*") if f.lower().endswith((".mp3", ".ogg", ".flac", ".wav")))
        for f in fs: yield Path(f).stem, audio.load_audio(f).astype(np.float32)
    else:
        for d in sorted((Path("/Volumes/maxone/chartgen/kitsep/bench") / name).glob("*")):
            for tag in ["mix", "mixperc"]: yield f"{d.name}_{tag}", sf.read(d / f"{tag}.wav", dtype="float32")[0].T.copy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--target", required=True); ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import common
    for nm, wav in targets(a.target):
        k = key(wav)
        need = {"A": [path(k, "A"), path(k, "O")], "B": [path(k, "B")], "K": [path(k, "K")]}[a.stage]
        if all(p.exists() for p in need): continue
        t0 = time.time()
        if a.stage == "A":
            with common.gpu_slot(): A, O = stage_A(wav, a.device or "mps")
            np.save(path(k, "A"), A.astype(np.float16)); np.save(path(k, "O"), O.astype(np.float16))
        elif a.stage == "B":
            with common.gpu_slot(): B = stage_B(wav, a.device or "mps")
            np.save(path(k, "B"), B.astype(np.float16))
        else:
            torch.set_num_threads(3); A = np.load(path(k, "A")).astype(np.float32)
            K = stage_K(A, "cpu"); np.save(path(k, "K"), K.astype(np.float16))
        (INTER / "names.txt").open("a").write(f"{k} {a.target} {nm}\n")
        print(f"{a.stage} {nm} {wav.shape[1]/SR:.0f}s -> {time.time()-t0:.0f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f}GB", flush=True)
