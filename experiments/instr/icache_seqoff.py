"""E-GMD per-sequence label offset (audio vs MIDI): pooled over every kit, isolated kick/snare hits, flux peak vs label (clean feats).
Applied only if >=10 hits, >=80% of hits within 1 frame of the median, and |median| >= 2 frames; else 0.  -> icache/egmd_seq_offsets.json {seq: seconds}"""
import json, sys, collections
sys.path.insert(0, "experiments/instr")
import numpy as np
import icache_align as A, icache_items as I, icache_labels as L

d = json.load(open(I.OUT + "/items.json"))
offs = collections.defaultdict(list)
for it in d["egmd"]:
    f = np.load(f"{I.OUT}/feats/clean/{it['id']}.npy"); lab = L.load_egmd(it["ann"])
    fl = A.flux(f); T = len(fl); t = lab["time"]
    for i, (ti, pd) in enumerate(zip(t, lab["pad"])):
        if pd not in (0, 1): continue
        if (i > 0 and ti - t[i - 1] < 0.1) or (i + 1 < len(t) and t[i + 1] - ti < 0.1): continue
        c = int(round(ti * 100))
        if c - 6 < 0 or c + 6 >= T: continue
        offs[it["seq"]].append(int(np.argmax(fl[c - 6:c + 7])) - 6)
out = {}; stats = collections.Counter()
for s, v in offs.items():
    v = np.array(v); m = float(np.median(v))
    ok = len(v) >= 10 and np.mean(np.abs(v - m) <= 1) >= 0.8 and abs(m) >= 2
    if not ok and abs(m) >= 2:
        stats["unrel_n<10" if len(v) < 10 else "unrel_inconsistent"] += 1
    stats["applied" if ok else ("skipped_small" if abs(m) < 2 else "skipped_unreliable")] += 1
    if ok: out[s] = m / 100.0
json.dump(out, open(I.OUT + "/egmd_seq_offsets.json", "w"), indent=0)
print(len(offs), "sequences with kick/snare estimate;", dict(stats), "; offsets applied (frames):", dict(collections.Counter(int(round(v * 100)) for v in out.values())))
