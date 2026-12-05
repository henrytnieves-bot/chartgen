"""Alignment check: for hits of a song, the peak of the drum-stem spectral flux (positive log-spectrogram diff summed over bands)
within +-6 frames of the labelled time; offset = peak frame - label frame (in frames; 1 frame = 10 ms). Only hits with no other
hit within 100 ms are used.   uv run python experiments/instr/icache_align.py   -> icache/alignment.json"""
import json, os, sys
sys.path.insert(0, "experiments/instr")
import numpy as np
import icache_items as I, icache_labels as L

W = 6


def flux(f):
    f = f.astype(np.float32)
    d = np.maximum(np.diff(f, axis=0, prepend=f[:1]), 0).sum(1)
    return d


def offsets(feats, times):
    fl = flux(feats); T = len(fl); out = []
    t = np.sort(times)
    for i, ti in enumerate(t):
        if (i > 0 and ti - t[i - 1] < 0.1) or (i + 1 < len(t) and t[i + 1] - ti < 0.1):
            continue
        c = int(round(ti * 100))
        if c - W < 0 or c + W >= T:
            continue
        w = fl[c - W:c + W + 1]
        out.append(int(np.argmax(w)) - W)
    return out


APPLIED = os.environ.get("ALIGN_APPLIED") == "1"   # 1: add the per-sequence E-GMD offsets (what the cache uses)
SEQ = json.load(open(I.OUT + "/egmd_seq_offsets.json")) if APPLIED else {}


def item_times(it):
    lab = L.load_star(it["ann"]) if it["source"] == "star" else L.load_egmd(it["ann"])
    sh = SEQ.get(it["seq"], 0.0) if it["source"] == "egmd" else 0.0
    return lab["time"] + sh, lab


def main():
    d = json.load(open(I.OUT + "/items.json"))
    res = {}; per = {}
    for it in d["star"] + d["egmd"]:
        for cond in ("sep", "clean"):
            p = f"{I.OUT}/feats/{cond}/{it['id']}.npy"
            if not os.path.exists(p):
                continue
            t, lab = item_times(it)
            keep = lab["pad"] >= 0
            o = offsets(np.load(p), t[keep])
            if o:
                per.setdefault((it["source"], cond), []).append((it["id"], float(np.median(o)), len(o)))
                res.setdefault((it["source"], cond), []).extend(o)
    out = {}
    for k, v in res.items():
        v = np.array(v); med_item = [m for _, m, _ in per[k]]
        out[f"{k[0]}/{k[1]}"] = dict(n_hits=len(v), median_frames=float(np.median(v)), mean_frames=float(v.mean()),
                                     frac_within_1=float((np.abs(v) <= 1).mean()), frac_exact0=float((v == 0).mean()),
                                     hist={int(a): int((v == a).sum()) for a in range(-W, W + 1)},
                                     per_item_median_min=float(min(med_item)), per_item_median_max=float(max(med_item)), n_items=len(med_item))
    json.dump(out, open(I.OUT + ("/alignment_applied.json" if APPLIED else "/alignment.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, {a: b for a, b in v.items() if a != "hist"}, v["hist"])


if __name__ == "__main__":
    main()
