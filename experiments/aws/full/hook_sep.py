"""Re-separate Hook's drums with higher-quality separator settings and re-run the crash probe (3:41.00 and the 4:05-4:13 run).
usage: .venv/bin/python experiments/aws/full/hook_sep.py <config> [...]   configs: base (htdemucs, as cached), ft, ft_s10, htd_s10
       or:   ... hook_sep.py --stem <drums.wav> <name>   (stem made elsewhere, e.g. a RoFormer model)
Saves /Volumes/maxone/chartgen/post/testsongs/sep/<name>.npz (feats + probs per model) and prints the probe."""
import sys, json, random, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
import numpy as np, torch, librosa
from common import gpu_slot
from chartgen import audio, config
from size_common import build
from chartgen.events import decode
O = "/Volumes/maxone/chartgen/post/testsongs/sep/"; MP3 = "test_charts/Blues Traveler - Hook.mp3"
SC = "/tmp/chartgen/ck"
CK = {"w4_widen": str(__import__("pathlib").Path(__file__).resolve().parents[3] / "models/w4_widen.pt"), "sft_big": f"{SC}/sft_big.pt"}
EV = "/Volumes/maxone/chartgen/hydra/w4/results/score"
CFG = {"base": ("htdemucs", 1, 0.25), "ft": ("htdemucs_ft", 1, 0.25), "ft_s10": ("htdemucs_ft", 10, 0.5), "htd_s10": ("htdemucs", 10, 0.5)}
REF = np.load("/Volumes/maxone/chartgen/post/testsongs/Blues_Traveler_-_Hoo.npz")["feats"].astype(np.float32)
T = [("4:05.5", 245.5), ("4:07.0", 247.0), ("4:08.4", 248.4), ("4:09.8", 249.8), ("4:11.3", 251.3), ("4:13.4", 253.4)]
fmt = lambda t: f"{int(t // 60)}:{t % 60:05.2f}"
@torch.no_grad()
def predict(m, x, chunk=6000, ov=200):
    m.eval(); n = len(x); out = np.zeros((n, 8), np.float32); s = 0
    while s < n:
        a, b = max(0, s - ov), min(n, s + chunk + ov)
        p = torch.sigmoid(m(torch.from_numpy(x[a:b]).unsqueeze(0)))[0].numpy(); k = min(chunk, n - s); out[s:s + k] = p[s - a:s - a + k]; s += chunk
    return out
def sep_demucs(model, shifts, overlap):
    from demucs.api import Separator
    mix = audio.load_audio(MP3)
    with gpu_slot(print):
        dev = audio.best_device(); sep = Separator(model=model, device=dev, progress=False, shifts=shifts, overlap=overlap)
        random.seed(audio.SEPARATE_SEED); torch.manual_seed(0); t = time.time()
        _, st = sep.separate_tensor(torch.from_numpy(mix), config.SAMPLE_RATE); d = st["drums"].cpu().numpy()
        if sep.samplerate != config.SAMPLE_RATE: d = librosa.resample(d, orig_sr=sep.samplerate, target_sr=config.SAMPLE_RATE)
        print(f"separated {model} shifts={shifts} overlap={overlap} on {dev} in {time.time() - t:.0f}s", flush=True)
    return d.mean(0).astype(np.float32)
def probe(name, mono):
    feats = audio.features(mono); n = min(len(feats), len(REF))
    lag = max(range(-5, 6), key=lambda L: np.corrcoef(feats[max(0, L):n + min(0, L), :40].mean(1), REF[max(0, -L):n - max(0, L), :40].mean(1))[0, 1])
    out = {"feats": feats.astype(np.float16)}
    print(f"\n### {name}: {feats.shape}, feature corr vs cached htdemucs feats {np.corrcoef(feats[:n].ravel(), REF[:n].ravel())[0, 1]:.4f} (best lag {lag} frames), mean abs diff {np.abs(feats[:n] - REF[:n]).mean():.4f}")
    for mn, p in CK.items():
        ck = torch.load(p, map_location="cpu", weights_only=False); m = build(float(ck.get("w", 1)), False); m.load_state_dict(ck["state_dict"])
        P = predict(m, feats); out["P_" + mn] = P.astype(np.float16)
        th = np.array(json.load(open(f"{EV}/eval_{mn}.json"))["thresholds_native_tomsmerged"], np.float32)
        w = P[21700:22500, 7]; i = int(w.argmax())
        ev = decode(P, th); et, ep = np.asarray(ev.times), np.asarray(ev.pads); c = et[ep == 7]
        at = np.abs(et - 221.0) < 0.05
        print(f"  {mn:<9} 3:41.00 probs k/s/ycym/bcym/gcym = " + "/".join(f"{P[22098:22103, j].max():.2f}" for j in (0, 1, 3, 5, 7)) +
              f" | g_cym peak 3:37-3:45 {w[i]:.2f} @ {fmt((21700 + i) / 100)} | charted @3:41: {sorted(set(int(x) for x in ep[at]))} (7=crash) | crashes total {len(c)}, 3:30-4:15 {[fmt(x) for x in c[(c > 210) & (c < 255)]]}")
        print(f"  {'':<9} 4:05-4:13 run g/b: " + "  ".join(f"{P[int(t * 100) - 15:int(t * 100) + 16, 7].max():.2f}/{P[int(t * 100) - 15:int(t * 100) + 16, 5].max():.2f}" for _, t in T), flush=True)
    np.savez_compressed(O + name + ".npz", **out)
if __name__ == "__main__":
    if sys.argv[1] == "--stem":
        y, sr = librosa.load(sys.argv[2], sr=config.SAMPLE_RATE, mono=True); probe(sys.argv[3], y.astype(np.float32))
    else:
        for c in sys.argv[1:]: probe(c, sep_demucs(*CFG[c]))
