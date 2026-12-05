"""Do wider models see the Hook crashes the user pointed out (about 3:40, and the run 4:05-4:13)? Crash/blue-cymbal probabilities from each size-sweep
checkpoint on the Hook drum-stem features. CPU.   .venv/bin/python experiments/aws/hook_probe.py"""
import sys, glob, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity")
import numpy as np, torch
from size_common import build
D = "/Volumes/maxone/chartgen/aws/out/size/size"
f = [p for p in glob.glob("/Volumes/maxone/chartgen/post/testsongs/*.npz") if "Hoo" in p][0]
z = np.load(f); feats = z["feats"].astype(np.float32); print(f, feats.shape, z.files)
T = [("3:40", 220.0, 3.0), ("4:05.5", 245.5, .15), ("4:07.0", 247.0, .15), ("4:08.4", 248.4, .15), ("4:09.8", 249.8, .15), ("4:11.3", 251.3, .15), ("4:13.4", 253.4, .15)]
@torch.no_grad()
def predict(m, x, chunk=6000, ov=200):
    m.eval(); n = len(x); out = np.zeros((n, 8), np.float32); s = 0
    while s < n:
        a, b = max(0, s - ov), min(n, s + chunk + ov)
        p = torch.sigmoid(m(torch.from_numpy(x[a:b]).unsqueeze(0)))[0].numpy(); k = min(chunk, n - s); out[s:s + k] = p[s - a:s - a + k]; s += chunk
    return out
print(f"{'model':<14}" + "".join(f"{t[0]:>16}" for t in T) + "   (max p_green_cym / p_blue_cym in the window; 3:40 window is +-3 s)")
for name in ["w0.5_s0", "w1_s0", "w1_s1", "w1_adtof_s0", "w2_s0", "w2_s1", "w4_s0", "w4_s1"]:
    ck = torch.load(f"{D}/{name}.pt", map_location="cpu", weights_only=False); m = build(ck["w"], False); m.load_state_dict(ck["state_dict"])
    P = predict(m, feats); row = ""
    for _, t, r in T:
        a, b = int((t - r) * 100), int((t + r) * 100) + 1; row += f"{P[a:b, 7].max():>9.2f}/{P[a:b, 5].max():<6.2f}"
    print(f"{name:<14}{row}", flush=True)
    if name in ("w1_s0", "w4_s0"):
        a, b = 21700, 22300; g = P[a:b, 7]; top = np.argsort(g)[-3:][::-1]
        print("   top green-cym frames near 3:40:", [(round((a + i) / 100, 2), round(float(g[i]), 2)) for i in top], "| snare/kick max there:", round(float(P[a:b, 1].max()), 2), round(float(P[a:b, 0].max()), 2))
