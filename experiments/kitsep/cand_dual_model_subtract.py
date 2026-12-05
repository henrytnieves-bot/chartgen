"""dual_model_subtract: consensus / Wiener-style removal of non-kit energy from the htdemucs drum stem A.
K = sum of DrumSep (MDX23C 6-stem) stems of A; B = htdemucs_ft drum stem; O = htdemucs 'other' stem.
Stages are cached by wav hash in /Volumes/maxone/chartgen/kitsep/dms/inter (see dms_stages.py); missing stages are computed here,
one model at a time, and freed.   CFG is overridable with env DMS_CFG='{"mode":"wiener",...}'."""
import json, os, sys, gc
import numpy as np, torch
sys.path.insert(0, "experiments/kitsep")
import dms_stages as S

NAME = "dual_model_subtract (htdemucs A, htdemucs_ft B, DrumSep K, htdemucs other O)"
USES_GPU = False  # stages take their own gpu_slot when they have to compute on MPS; combiner is CPU
CFG = dict(mode="wiener", p=1.0, beta=1.0, beta_o=0.0, smooth=1, gamma=1.0, use_b=True, nfft=2048, hop=512, floor=0.0)
if os.environ.get("DMS_CFG"): CFG.update(json.loads(os.environ["DMS_CFG"]))
EPS = 1e-8


def stages(wav, device):
    import common
    k = S.key(wav); out = {}
    if not (S.path(k, "A").exists() and S.path(k, "O").exists()):
        with common.gpu_slot(): A, O = S.stage_A(wav, device)
        np.save(S.path(k, "A"), A.astype(np.float16)); np.save(S.path(k, "O"), O.astype(np.float16)); gc.collect()
    if not S.path(k, "B").exists():
        with common.gpu_slot(): B = S.stage_B(wav, device)
        np.save(S.path(k, "B"), B.astype(np.float16)); S._ft = None; gc.collect()
    if not S.path(k, "K").exists():
        K = S.stage_K(np.load(S.path(k, "A")).astype(np.float32), "cpu"); np.save(S.path(k, "K"), K.astype(np.float16)); S._ds = None; gc.collect()
    return {s: np.load(S.path(k, s)).astype(np.float32) for s in "AOBK"}


def _stft(x, nfft, hop):
    x = torch.from_numpy(np.ascontiguousarray(x))
    return torch.stft(x, nfft, hop, window=torch.hann_window(nfft), return_complex=True, center=True)


def combine(st, cfg=None):
    c = {**CFG, **(cfg or {})}; nfft, hop = c["nfft"], c["hop"]; N = st["A"].shape[1]
    A = _stft(st["A"], nfft, hop)                       # [2,F,T] complex
    a = A.abs().pow(2).mean(0).sqrt()                   # mono magnitude
    kd = _stft(st["K"].sum(0), nfft, hop).abs()
    b = _stft(st["B"], nfft, hop).abs().pow(2).mean(0).sqrt()
    o = _stft(st["O"], nfft, hop).abs().pow(2).mean(0).sqrt()
    mode, p = c["mode"], c["p"]
    if mode == "min":
        m = torch.minimum(kd / (a + EPS), b / (a + EPS)) if c["use_b"] else kd / (a + EPS)
    elif mode == "geo":
        m = (kd / (a + EPS)).clamp(max=1) * ((b / (a + EPS)).clamp(max=1) if c["use_b"] else 1)
        m = m.sqrt() if c["use_b"] else m
    elif mode == "wiener":
        n = (a - kd).clamp(min=0)
        den = kd.pow(p) + c["beta"] * n.pow(p) + c["beta_o"] * o.pow(p)
        m = kd.pow(p) / (den + EPS)
        if c["use_b"]:  # B competes too: bins B does not claim are treated as non-kit
            nb = (a - b).clamp(min=0); m = m * (b.pow(p) / (b.pow(p) + c["beta"] * nb.pow(p) + EPS))
    else: raise ValueError(mode)
    m = m.clamp(0, 1)
    if c["smooth"] > 1:
        m = torch.nn.functional.avg_pool1d(m[None], c["smooth"], 1, c["smooth"] // 2, count_include_pad=False)[0][:, : m.shape[1]]
    m = m.pow(c["gamma"])
    if c["floor"] > 0: m = m.clamp(min=c["floor"])
    y = torch.istft(A * m[None], nfft, hop, window=torch.hann_window(nfft), length=N)
    return y.numpy().astype(np.float32)


def separate_kit(wav, device, **kw):
    return combine(stages(wav, device))
