"""synthmask_kitmask: Demucs drums stem -> learned kit-vs-other-percussion spectrogram mask (small U-Net + BiGRU, trained on synthetic injections).

Settings come from CFG (module default) or the env var KITSEP_SMK (json), keys:
  net    : checkpoint tag under /Volumes/maxone/chartgen/kitsep/synthmask/net_<tag>.pt   (default "v1")
  gamma, floor, smooth, bins_smooth : mask post-processing (see smk_lib.refine_mask)
  pre    : None -> htdemucs drums stem;  "<key>" -> use cand_<key>.separate_kit as the first stage (cascade)
Demucs stems of every distinct input are cached on disk (md5 of the wav) so repeated runs / sweeps only re-run the tiny mask net."""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "experiments")

NAME = "synthmask_kitmask: htdemucs drums -> learned kit mask"
USES_GPU = False   # tiny mask net runs on CPU; stage-1 Demucs stems are served from the disk cache when present
CFG = dict(net="v2", gamma=2.0, floor=0.0, smooth=1, bins_smooth=1, pre=None)
CACHE = "/Volumes/maxone/chartgen/kitsep/synthmask/stage1_cache/"
_NETS = {}


def _cfg(over=None):
    c = dict(CFG)
    if os.environ.get("KITSEP_SMK"): c.update(json.loads(os.environ["KITSEP_SMK"]))
    if over: c.update(over)
    return c


def _net(tag, dev):
    import torch, smk_lib as L
    if (tag, dev) not in _NETS:
        ck = torch.load(L.POOL + f"net_{tag}.pt", map_location="cpu")
        n = L.KitMaskNet(); n.load_state_dict(ck["sd"]); n.eval().to(dev)
        _NETS[(tag, dev)] = n
    return _NETS[(tag, dev)]


def stage1(wav, device, pre):
    os.makedirs(CACHE, exist_ok=True)
    h = hashlib.md5(np.ascontiguousarray(wav).tobytes()).hexdigest() + "_" + (pre or "demucs")
    f = CACHE + h + ".npy"
    if os.path.exists(f): return np.load(f)
    if pre is None:
        from chartgen import audio
        s = audio.separate(wav, device=device)["drums"].astype(np.float32)
    else:
        import importlib
        s = importlib.import_module(f"cand_{pre}").separate_kit(wav, device).astype(np.float32)
    np.save(f, s)
    return s


def make(over=None):
    def separate_kit(wav, device, **kw):
        import smk_lib as L
        c = _cfg(over)
        s = stage1(wav, device, c["pre"])
        net = _net(c["net"], device)
        post = {k: c[k] for k in ("gamma", "floor", "smooth", "bins_smooth")}
        return L.apply_mask(s, net, device, post)
    return separate_kit


separate_kit = make()
