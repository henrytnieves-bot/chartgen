"""Hook (Blues Traveler) crash test for the 7k-song models: does w4_widen see the crash around 3:40-3:41 that every human charter would chart?
Same windows/forward pass as experiments/aws/hook_probe.py, plus decoded notes 3:38-3:44 with each model's tune60 thresholds (eval_<name>.json).
CPU.   .venv/bin/python experiments/aws/full/hook_probe_full.py"""
import sys, glob, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
import numpy as np, torch
from size_common import build
from chartgen.events import decode
from chartgen.labels import CLASS_NAMES
SC = "/tmp/chartgen/ck"
CK = {"sft_big": f"{SC}/sft_big.pt", "rl": f"{SC}/rl.pt", "w4_widen": str(__import__("pathlib").Path(__file__).resolve().parents[3] / "models/w4_widen.pt")}
EV = "/Volumes/maxone/chartgen/hydra/w4/results/score"
f = [p for p in glob.glob("/Volumes/maxone/chartgen/post/testsongs/*.npz") if "Hoo" in p][0]
z = np.load(f); feats = z["feats"].astype(np.float32); PB = z["PB"].astype(np.float32)
T = [("3:40", 220.0, 3.0), ("4:05.5", 245.5, .15), ("4:07.0", 247.0, .15), ("4:08.4", 248.4, .15), ("4:09.8", 249.8, .15), ("4:11.3", 251.3, .15), ("4:13.4", 253.4, .15)]
@torch.no_grad()
def predict(m, x, chunk=6000, ov=200):
    m.eval(); n = len(x); out = np.zeros((n, 8), np.float32); s = 0
    while s < n:
        a, b = max(0, s - ov), min(n, s + chunk + ov)
        p = torch.sigmoid(m(torch.from_numpy(x[a:b]).unsqueeze(0)))[0].numpy(); k = min(chunk, n - s); out[s:s + k] = p[s - a:s - a + k]; s += chunk
    return out
fmt = lambda t: f"{int(t // 60)}:{t % 60:05.2f}"
print(f, feats.shape)
print(f"{'model':<10}" + "".join(f"{t[0]:>16}" for t in T) + "   (max p_green_cym / p_blue_cym; 3:40 window is +-3 s)")
R = {}
for name, p in CK.items():
    ck = torch.load(p, map_location="cpu", weights_only=False); m = build(float(ck.get("w", 1)), False); m.load_state_dict(ck["state_dict"])
    P = predict(m, feats); R[name] = P; row = ""
    for _, t, r in T:
        a, b = int((t - r) * 100), int((t + r) * 100) + 1; row += f"{P[a:b, 7].max():>9.2f}/{P[a:b, 5].max():<6.2f}"
    print(f"{name:<10}{row}", flush=True)
for name, P in R.items():
    th = np.array(json.load(open(f"{EV}/eval_{name}.json"))["thresholds_native_tomsmerged"], np.float32)
    a, b = 21700, 22500; g = P[a:b, 7]; top = np.argsort(g)[-4:][::-1]
    print(f"\n== {name}  (corr. of kick/snare with old ckpt B's saved probs: {np.corrcoef(P[:,0],PB[:,0])[0,1]:.3f}/{np.corrcoef(P[:,1],PB[:,1])[0,1]:.3f})  g_cym threshold {th[7]:.2f}")
    print("   top green-cym frames 3:37-3:45:", [(fmt((a + i) / 100), round(float(g[i]), 3)) for i in top])
    ev = decode(P, th); et, ep = np.asarray(ev.times), np.asarray(ev.pads)
    sel = (et > 218) & (et < 224)
    print("   charted 3:38-3:44:", " ".join(f"{fmt(t)}:{CLASS_NAMES[p][:6]}" for t, p in zip(et[sel], ep[sel])))
    crashes = et[ep == 7]; print(f"   green crashes in whole song: {len(crashes)}; in 3:30-4:15: {[fmt(t) for t in crashes[(crashes > 210) & (crashes < 255)]]}")
np.savez_compressed("/Volumes/maxone/chartgen/hydra/w4/results/hook_probs_7k.npz", **{k: v.astype(np.float16) for k, v in R.items()})
