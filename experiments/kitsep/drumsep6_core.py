"""Core of candidate drumsep6_gate: Demucs drum stem -> MDX23C DrumSep 6 stems -> re-sum with kit-coverage residual gating.
Raw model outputs are cached on disk (keyed by input hash) so gate settings can be tuned without re-running the models.
Run models only from experiments/ (memguard)."""
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")

D = Path("/Volumes/maxone/chartgen/instruments/drumsep")
CACHE = Path("/Volumes/maxone/chartgen/kitsep/cache/drumsep6")
CACHE.mkdir(parents=True, exist_ok=True)
SR = 44100
STEMS = ["kick", "snare", "toms", "hh", "ride", "crash"]
_MDX = None


def _key(wav, tag):
    return hashlib.sha1(np.ascontiguousarray(wav[:, ::7]).tobytes() + str(wav.shape).encode()).hexdigest()[:16] + "_" + tag


# ------------------------------------------------------------------ stage 1: demucs drum stem
def demucs_drums(wav, device):
    f = CACHE / (_key(wav, "demucs") + ".npy")
    if f.exists():
        return np.load(f).astype(np.float32)
    from chartgen import audio
    import common
    if device == "mps":
        with common.gpu_slot():
            d = audio.separate(wav, device=device)["drums"].astype(np.float32)
    else:
        d = audio.separate(wav, device=device)["drums"].astype(np.float32)
    audio._separator.cache_clear()
    np.save(f, d.astype(np.float16)) if False else np.save(f, d)
    return d


# ------------------------------------------------------------------ stage 2: MDX23C 6 stems (CPU, windowed)
def _load_mdx():
    global _MDX
    if _MDX is None:
        sys.path.insert(0, str(D / "msst")); sys.path.append(str(D / "purepy"))
        import yaml
        from ml_collections import ConfigDict
        from models.mdx23c_tfc_tdf_v3 import TFC_TDF_net
        torch.set_num_threads(3)
        cfg = ConfigDict(yaml.load(open(D / "dl/config.yaml"), Loader=yaml.FullLoader))
        m = TFC_TDF_net(cfg)
        sd = torch.load(D / "dl/drumsep.ckpt", map_location="cpu", weights_only=False)
        m.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
        _MDX = (m.eval(), cfg)
    return _MDX


def mdx_stems(x, tag="mdx", win_s=60.0, ov_s=3.0):
    """x [2,N] float32 -> [6,2,N] float16, windows <=60 s with 3 s linear crossfade; disk-cached."""
    f = CACHE / (_key(x, tag) + ".npy")
    if f.exists():
        return np.load(f)
    if os.environ.get("KITSEP_CACHE_ONLY"):
        raise FileNotFoundError(f)
    m, cfg = _load_mdx()
    from utils.model_utils import demix
    N = x.shape[1]
    W, O = int(win_s * SR), int(ov_s * SR)
    out = np.zeros((6, 2, N), np.float32); wsum = np.zeros(N, np.float32)
    s = 0
    while True:
        e = min(N, s + W)
        seg = x[:, s:e]
        r = demix(cfg, m, seg, torch.device("cpu"), "mdx23c")
        y = np.stack([r[k] for k in STEMS]).astype(np.float32)[:, :, : e - s]
        w = np.ones(e - s, np.float32)
        if s > 0: w[:O] = np.linspace(0, 1, O, endpoint=False)[: e - s] if e - s >= O else w[:O]
        if e < N: w[-O:] = np.linspace(1, 0, O, endpoint=False)
        w = np.maximum(w, 1e-3) if (s == 0 and e == N) else w
        out[:, :, s:e] += y * w; wsum[s:e] += w
        if e >= N: break
        s = e - O
    out = (out / np.maximum(wsum, 1e-6)).astype(np.float16)
    np.save(f, out)
    return out


# ------------------------------------------------------------------ stage 3: gating
NFFT, HOP = 2048, 512


def _stft(x):
    w = torch.hann_window(NFFT)
    x = torch.as_tensor(x, dtype=torch.float32)
    sh = x.shape[:-1]
    X = torch.stft(x.reshape(-1, x.shape[-1]), NFFT, HOP, window=w, return_complex=True)
    return X.reshape(*sh, *X.shape[-2:])  # [...,F,T]


def _istft(X, n):
    w = torch.hann_window(NFFT)
    sh = X.shape[:-2]
    return torch.istft(X.reshape(-1, *X.shape[-2:]), NFFT, HOP, window=w, length=n).reshape(*sh, n).numpy()


def _smooth(a, kt, kf):
    """box smooth [..., F, T] over freq (kf bins) and time (kt frames)."""
    if kt <= 1 and kf <= 1: return a
    sh = a.shape
    a = a.reshape(-1, 1, sh[-2], sh[-1])
    a = torch.nn.functional.avg_pool2d(a, (kf, kt), 1, (kf // 2, kt // 2), count_include_pad=False)
    return a.reshape(sh)


def _ss(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)


DEFAULT = dict(
    source="demucs",     # "demucs" (drum stem of the mix) | "mix" (full mix fed straight to MDX23C)
    passes=1,            # 1, or 2 = feed the re-summed kit back through the model
    gate="none",         # none | cover | stem | both
    lo=0.5, hi=0.9,      # coverage gate: smoothed ratio r=sum|S_k|/|X| mapped lo->0 .. hi->1
    floor=0.1,           # coverage gate floor (linear gain)
    kt=5, kf=9,          # smoothing (frames @ hop 512, bins) of the ratio
    beta=1.0,            # stem gate: g_k = e_k / (e_k + beta*e_R)
    stem_kt=5,
    stem_floor=0.0,
    stem_power=1.0,
    ref="demucs",        # reference X for gating when source == "mix"
    # extra discriminators (added after the residual gate showed ~0 dB rejection on DEV)
    tonal=0,             # 1 = per-stem spectral-flatness (tonality) gate
    tonal_stems=(1, 2),  # stems it applies to (0 kick 1 snare 2 toms 3 hh 4 ride 5 crash)
    fl_lo=-14.0, fl_hi=-7.0,  # flatness dB mapped lo->floor .. hi->1
    tonal_floor=0.1,
    pitch=0,             # 1 = toms-stem spectral-centroid (pitch height) gate
    c_lo=250.0, c_hi=450.0, pitch_floor=0.1,
    hhc=0,               # 1 = hh-stem brightness gate: spectral centroid (2-16 kHz) must be high (hats), shaker-like noise is lower
    hh_lo=5000.0, hh_hi=7000.0, hh_floor=0.1,
)


def _extra_gate(S, c):
    """per-stem, per-frame gains from tonality / pitch-height of each stem's own STFT; applied in the STFT domain. S [6,2,N] -> [6,2,N]"""
    N = S.shape[-1]
    Sk = _stft(S)                                                        # [6,2,F,T]
    A = Sk.abs().mean(1)                                                 # [6,F,T]
    fr = torch.arange(A.shape[1]).float() * SR / NFFT
    out = []
    for k in range(6):
        g = torch.ones(A.shape[-1])
        a = _smooth(A[k][None], 3, 1)[0]
        e = (a ** 2).sum(0)
        act = (e > e.max() * 1e-5).float()
        if c["tonal"] and k in c["tonal_stems"]:
            sel = (fr > 300) & (fr < 10000)
            b = a[sel] ** 2 + 1e-12
            fl = 10 * torch.log10(torch.exp(torch.log(b).mean(0)) / b.mean(0))
            gt = c["tonal_floor"] + (1 - c["tonal_floor"]) * _ss((fl - c["fl_lo"]) / (c["fl_hi"] - c["fl_lo"]))
            g = g * (act * gt + (1 - act))
        if c["pitch"] and k == 2:
            sel = (fr > 80) & (fr < 1500)
            b = a[sel] ** 2
            cen = (b * fr[sel][:, None]).sum(0) / (b.sum(0) + 1e-12)
            gp = c["pitch_floor"] + (1 - c["pitch_floor"]) * (1 - _ss((cen - c["c_lo"]) / (c["c_hi"] - c["c_lo"])))
            g = g * (act * gp + (1 - act))
        if c["hhc"] and k == 3:
            sel = (fr > 2000) & (fr < 16000)
            b = a[sel] ** 2
            cen = (b * fr[sel][:, None]).sum(0) / (b.sum(0) + 1e-12)
            gh = c["hh_floor"] + (1 - c["hh_floor"]) * _ss((cen - c["hh_lo"]) / (c["hh_hi"] - c["hh_lo"]))
            g = g * (act * gh + (1 - act))
        out.append(Sk[k] * g[None, None, :])
    return torch.stack([torch.as_tensor(_istft(o, N)) for o in out]).numpy()


def separate_kit_cfg(wav, device, cfg, return_parts=False, drums=None):
    c = {**DEFAULT, **cfg}
    wav = np.asarray(wav, np.float32)
    if wav.shape[0] == 1: wav = np.repeat(wav, 2, 0)
    N = wav.shape[1]
    if drums is None:
        drums = demucs_drums(wav, device)
    x0 = drums if c["source"] == "demucs" else wav
    S = mdx_stems(x0, "mdx_" + c["source"]).astype(np.float32)           # [6,2,N]
    ref = drums                                                          # reference for what "the stem/mix contained"
    if c["passes"] == 2:
        k1 = S.sum(0)
        S = mdx_stems(k1.astype(np.float32), "mdx2_" + c["source"] + "_" + _key(k1, "k")[:8]).astype(np.float32)
        ref = k1
    kit = _gate_chunked(S, ref, c)
    return (kit, S) if return_parts else kit


def _gate_chunked(S, ref, c, seg_s=30.0, ov_s=1.0):
    """gating is STFT based and memory hungry (6 stems x complex spectrogram): run it in 30 s segments (1 s linear crossfade) for long audio."""
    N = S.shape[-1]
    if N <= int(50 * SR):
        return _gate(S, ref, c)
    W, O = int(seg_s * SR), int(ov_s * SR)
    out = np.zeros((2, N), np.float32); ws = np.zeros(N, np.float32)
    s0 = 0
    while True:
        e = min(N, s0 + W)
        y = _gate(S[:, :, s0:e], ref[:, s0:e], c)
        w = np.ones(e - s0, np.float32)
        if s0 > 0: w[:O] = np.linspace(0, 1, O, endpoint=False)
        if e < N: w[-O:] = np.linspace(1, 0, O, endpoint=False)
        out[:, s0:e] += y * w; ws[s0:e] += w
        if e >= N: break
        s0 = e - O
    return out / np.maximum(ws, 1e-6)


def _gate(S, ref, c):
    N = S.shape[-1]
    if c["tonal"] or c["pitch"] or c["hhc"]:
        S = _extra_gate(S, c)
    if c["gate"] == "none":
        return S.sum(0)
    X = _stft(ref)                                                       # [2,F,T]
    Sk = _stft(S)                                                        # [6,2,F,T]
    A = Sk.abs(); Y = Sk.sum(0); AX = X.abs() + 1e-6
    g = torch.ones_like(AX)
    if c["gate"] in ("cover", "both"):
        r = A.sum(0) / AX
        r = _smooth(r.clamp(max=1.5), c["kt"], c["kf"])
        g = g * (c["floor"] + (1 - c["floor"]) * _ss((r - c["lo"]) / (c["hi"] - c["lo"])))
        Yg = Y * g
    else:
        Yg = Y
    if c["gate"] in ("stem", "both"):
        R = (AX - A.sum(0)).clamp(min=0) ** 2                            # residual power [2,F,T]
        eR = _smooth(R, c["stem_kt"], 1).sum(-2)                         # [2,T]
        tot = 0
        for k in range(6):
            ek = _smooth(A[k] ** 2, c["stem_kt"], 1).sum(-2)
            gk = (ek / (ek + c["beta"] * eR + 1e-9)) ** c["stem_power"]
            gk = c["stem_floor"] + (1 - c["stem_floor"]) * gk
            tot = tot + Sk[k] * gk[:, None, :] * (g if c["gate"] == "both" else 1)
        Yg = tot
    out = _istft(Yg, N).astype(np.float32)
    return out
