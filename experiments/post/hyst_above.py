"""Peaks at/above the crash threshold that the decoder did not chart (two-hand-gem rule): human precision by what is charted there."""
import pickle, numpy as np
for split in ("tune_small", "holdout_small", "val"):
    T, _ = pickle.load(open(f"/Volumes/maxone/chartgen/post/hyst/table_{split}.pkl", "rb"))
    g, bg = T["h_g"], T["h_bg"]; a = T["above"]
    def row(n, m):
        k = int(m.sum()); return f"{n:30s} n={k:5d} green {g[m].sum():4d} ({g[m].mean() if k else 0:.3f}) bg {bg[m].sum():4d} ({bg[m].mean() if k else 0:.3f}) humHat {T['h_y'][m].mean() if k else 0:.2f} humRide {T['h_b'][m].mean() if k else 0:.2f}"
    print("==", split); print(row("above thr, uncharted", a))
    for nm, c in (("hat charted", T["c_y"]), ("ride charted", T["c_b"]), ("snare charted", T["c_sn"]), ("snare&hat", T["c_sn"] & T["c_y"]), ("kick&hat", T["c_k"] & T["c_y"]), ("kick", T["c_k"]), ("tom", T["c_tom"]), ("none", T["c_none"])):
        print(row("  " + nm, a & c))
