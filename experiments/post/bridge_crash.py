"""List the strongest crash-like events in the drum-stem spectrogram (broadband high-band burst with a long decay) and what each model did there.
Usage: uv run python experiments/post/bridge_crash.py <testsong npz> [top_n]"""
import sys, numpy as np, scipy.signal, scipy.ndimage
z = np.load(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 45
F = z["feats"].astype(np.float32); T = len(F)
hi = F[:, 50:].mean(1)                                   # upper bands
base = scipy.ndimage.percentile_filter(hi, 30, size=400)  # slow local floor (4 s, 30th percentile)
ex = hi - base
flux = np.maximum(0, np.diff(F[:, 50:], axis=0, prepend=F[:1, 50:])).mean(1)
pk = scipy.signal.find_peaks(flux, height=np.percentile(flux, 80), distance=10)[0]
rows = []
for f in pk:
    if f + 120 >= T: continue
    area = ex[f + 15:f + 100].clip(0).mean()              # sustained excess 0.15-1.0 s after the onset
    pre = ex[max(0, f - 30):max(1, f - 3)].clip(0).mean()  # excess just before (a wash already ringing scores lower)
    rows.append((area - 0.5 * pre, f, area, pre))
rows.sort(reverse=True)
keep = []
for s, f, a, p in rows:                                   # one event per 0.6 s
    if all(abs(f - g) > 60 for _, g, _, _ in keep): keep.append((s, f, a, p))
    if len(keep) >= N: break
def pmax(P, f, col, r=4): return float(P[max(0, f - r):f + r + 1, col].max())
PA, PB = z["PA"].astype(np.float32), z["PB"].astype(np.float32)
print(f"top {len(keep)} crash-like events by sustained high-band energy (score = decay area - 0.5*pre)")
print(" time    score | model B  p_green p_blue p_yellow -> charted | model A  p_green p_blue -> charted")
res = []
for s, f, a, p in sorted(keep, key=lambda r: r[1]):
    g, b, y = pmax(PB, f, 7), pmax(PB, f, 5), pmax(PB, f, 3); ga, ba = pmax(PA, f, 7), pmax(PA, f, 5)
    cb = "GREEN" if g >= .45 else ("blue" if b >= .70 else ("yellow" if y >= .65 else "NOTHING"))
    ca = "GREEN" if ga >= .30 else ("blue" if ba >= .40 else "other/none")
    res.append((f / 100, s, cb, ca))
    print(f"{int(f//6000)}:{(f/100)%60:05.2f}  {s:.3f} |  {g:.2f}  {b:.2f}  {y:.2f} -> {cb:8s}|  {ga:.2f}  {ba:.2f} -> {ca}")
t = np.array([r[0] for r in res]); cb = np.array([r[2] for r in res])
print("\nper 30 s: crash-like events / charted green by B / charted blue / yellow / nothing")
for a in range(0, int(T / 100), 30):
    m = (t >= a) & (t < a + 30)
    print(f"  {a//60}:{a%60:02d}  {int(m.sum()):2d} / {int((cb[m]=='GREEN').sum())} / {int((cb[m]=='blue').sum())} / {int((cb[m]=='yellow').sum())} / {int((cb[m]=='NOTHING').sum())}")
