"""Assemble feats.npy / y2.npy / mask.npy / songs.pkl in /Volumes/maxone/chartgen/instruments/icache/ from the per-item feature files.
  uv run python experiments/instr/icache_build.py [--offsets star/sep=0.0,...]
Songs: one per (item, condition). Labels shifted by OFFSET[source/cond] seconds (default 0; set from alignment.json).
Mask: 1 everywhere except +-3 frames around ignored hits (pedal hi-hat -> y_cym; tambourine/clap/TB/CLP -> y_cym + snare; ...), and
never at a frame whose target for that class is positive."""
import json, os, pickle, sys
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from chartgen.dataset import frame_targets
import icache_items as I, icache_labels as L

OFFSET = {}
for a in sys.argv[1:]:
    if a.startswith("--offsets="):
        for kv in a.split("=", 1)[1].split(","):
            k, v = kv.split(":"); OFFSET[k] = float(v)


def main():
    d = json.load(open(I.OUT + "/items.json")); O = I.OUT
    jobs = []
    for it in d["star"] + d["egmd"]:
        for cond in ("sep", "clean"):
            p = f"{O}/feats/{cond}/{it['id']}.npy"
            if os.path.exists(p):
                jobs.append((it, cond, p))
    n = sum(np.load(p, mmap_mode="r").shape[0] for _, _, p in jobs)
    print(len(jobs), "songs", n, "frames", n / 360000, "h", "offsets", OFFSET, flush=True)
    feats = np.lib.format.open_memmap(O + "/feats.npy", "w+", np.float16, (n, 84))
    y2 = np.lib.format.open_memmap(O + "/y2.npy", "w+", np.uint8, (n, 8))
    mask = np.lib.format.open_memmap(O + "/mask.npy", "w+", np.uint8, (n, 8))
    seqoff = json.load(open(O + "/egmd_seq_offsets.json")) if os.path.exists(O + "/egmd_seq_offsets.json") else {}
    songs = []; o = 0
    for it, cond, p in jobs:
        f = np.load(p); T = f.shape[0]
        lab = L.load_star(it["ann"]) if it["source"] == "star" else L.load_egmd(it["ann"])
        sh = OFFSET.get(f"{it['source']}/{cond}", 0.0) + (seqoff.get(it["seq"], 0.0) if it["source"] == "egmd" else 0.0)
        t = lab["time"] + sh
        keep = (lab["pad"] >= 0) & (t >= 0) & (t < T / 100)
        et, ep = t[keep], lab["pad"][keep].astype(np.int8)
        fine = [x for x, k in zip(lab["fine"], keep) if k]
        y, m = frame_targets(et, ep, np.zeros(0), T)
        for ti, pads in lab["ign"]:
            c = int(round((ti + sh) * 100))
            for pad in pads:
                a, b = max(0, c - 3), min(T, c + 4)
                if a < b:
                    m[a:b, pad] = np.where(y[a:b, pad] > 0, m[a:b, pad], 0)
        feats[o:o + T] = f
        y2[o:o + T] = np.round(y * 2).astype(np.uint8)
        mask[o:o + T] = m.astype(np.uint8)
        songs.append(dict(md5=f"{it['id']}:{cond}", item=it["id"], start=o, len=T, split=it["split"], expert_times=et, expert_pads=ep,
                          fine=fine, source=it["source"], kit=it["kit"], cond=cond, seq=it["seq"],
                          ign_times=np.array([x for x, _ in lab["ign"]]) + sh,
                          shift=sh, n_unmapped=int((lab["pad"] < 0).sum())))
        o += T
    for a in (feats, y2, mask):
        a.flush()
    pickle.dump(dict(songs=songs, offsets=OFFSET, n_frames=n), open(O + "/songs.pkl.tmp", "wb"))
    os.replace(O + "/songs.pkl.tmp", O + "/songs.pkl")
    print("built", len(songs), n)


if __name__ == "__main__":
    main()
