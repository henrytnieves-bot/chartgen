"""Full STAR Drums training cache ('sep' condition only): loader (mirrors icache.ICache) + assembler.
  Loader:   from sfull import SFull; c = SFull()     # /Volumes/maxone/chartgen/instruments/sfull
      c.songs, c.train, c.dev (alias c.val); song dict keys as ICache (md5, item, start, len, split, expert_times, expert_pads, fine, source='star',
      kit, cond='sep', seq, ign_times, collection). c.crop / random_crops / select / ref / ref_fine / song_feats identical to ICache.
  Assemble (minutes; re-run any time more features exist):  uv run python experiments/instr/sfull.py build
  Stats:                                                     uv run python experiments/instr/sfull.py stats   -> sfull/stats.json
Label map, ignore masks, +-3 frame mask logic = icache_labels / icache_build (imported, offset 0 for STAR/sep as in the pilot cache)."""
import json, os, pickle, sys
from pathlib import Path
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from icache import ICache

PATH = "/Volumes/maxone/chartgen/instruments/sfull"
COLS = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]


class SFull(ICache):
    def __init__(self, path=PATH, mmap=True):
        super().__init__(path, mmap)


def build():
    from chartgen.dataset import frame_targets
    import sfull_items as S, icache_labels as L
    O = S.OUT
    jobs = [(it, f"{O}/feats/{it['id']}.npy") for it in S.items()]
    jobs = [(it, p) for it, p in jobs if os.path.exists(p)]
    lens = [np.load(p, mmap_mode="r").shape[0] for _, p in jobs]
    n = sum(lens)
    print(len(jobs), "songs", n, "frames", n / 360000, "h", flush=True)
    feats = np.lib.format.open_memmap(O + "/feats.tmp.npy", "w+", np.float16, (n, 84))
    y2 = np.lib.format.open_memmap(O + "/y2.tmp.npy", "w+", np.uint8, (n, 8))
    mask = np.lib.format.open_memmap(O + "/mask.tmp.npy", "w+", np.uint8, (n, 8))
    songs = []; o = 0
    for (it, p), T in zip(jobs, lens):
        f = np.load(p)
        lab = L.load_star(it["ann"]); t = lab["time"]
        keep = (lab["pad"] >= 0) & (t >= 0) & (t < T / 100)
        et, ep = t[keep], lab["pad"][keep].astype(np.int8)
        fine = [x for x, k in zip(lab["fine"], keep) if k]
        y, m = frame_targets(et, ep, np.zeros(0), T)
        for ti, pads in lab["ign"]:
            c = int(round(ti * 100))
            for pad in pads:
                a, b = max(0, c - 3), min(T, c + 4)
                if a < b:
                    m[a:b, pad] = np.where(y[a:b, pad] > 0, m[a:b, pad], 0)
        feats[o:o + T] = f; y2[o:o + T] = np.round(y * 2).astype(np.uint8); mask[o:o + T] = m.astype(np.uint8)
        songs.append(dict(md5=f"{it['id']}:sep", item=it["id"], start=o, len=T, split=it["split"], expert_times=et, expert_pads=ep, fine=fine,
                          source="star", kit=it["kit"], cond="sep", seq=it["seq"], collection=it["collection"],
                          ign_times=np.array([x for x, _ in lab["ign"]]), shift=0.0, n_unmapped=int((lab["pad"] < 0).sum()),
                          n_fine_all=len(lab["fine"])))
        o += T
    for a in (feats, y2, mask):
        a.flush()
    del feats, y2, mask
    for nm in ("feats", "y2", "mask"):
        os.replace(f"{O}/{nm}.tmp.npy", f"{O}/{nm}.npy")
    pickle.dump(dict(songs=songs, offsets={}, n_frames=n), open(O + "/songs.pkl.tmp", "wb"))
    os.replace(O + "/songs.pkl.tmp", O + "/songs.pkl")
    print("built", len(songs), n)


def stats():
    import collections, sfull_items as S, icache_labels as L
    c = SFull(); out = {}
    skips = json.load(open(PATH + "/skips.json")) if os.path.exists(PATH + "/skips.json") else {}
    allit = S.items()
    for split in ("train", "dev", "all"):
        ss = c.songs if split == "all" else [s for s in c.songs if s["split"] == split]
        pads = collections.Counter(); fine = collections.Counter(); fine_all = collections.Counter()
        zero = 0; frames = 0
        for s in ss:
            frames += s["len"]; pads.update(int(p) for p in s["expert_pads"]); fine.update(s["fine"])
            zero += int(len(s["expert_pads"]) == 0)
        for s in ss:
            lab = L.load_star(_ann(s)); fine_all.update(lab["fine"])
        out[split] = dict(songs=len(ss), hours=frames / 360000, items_zero_hits=zero, hits={COLS[k]: v for k, v in sorted(pads.items())},
                          fine_mapped=dict(fine), fine_all_annotation_lines=dict(fine_all),
                          kits=len({s["kit"] for s in ss}), kit_names=sorted({s["kit"] for s in ss}),
                          collections=dict(collections.Counter(s["collection"] for s in ss)))
    out["n_items_total_listed"] = len(allit); out["n_done"] = len(c.songs); out["skipped"] = skips
    json.dump(out, open(PATH + "/stats.json", "w"), indent=1); print(json.dumps(out, indent=1))


_AN = None
def _ann(s):
    global _AN
    if _AN is None:
        import sfull_items as S; _AN = {"star_" + i["id"][5:] + ":sep": i["ann"] for i in S.items()}
    return _AN[s["md5"]]


if __name__ == "__main__":
    {"build": build, "stats": stats}[sys.argv[1]]()
