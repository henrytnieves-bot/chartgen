"""Ground-truth snare dynamics of the human expert charts: for every corpus train song whose chart marks dynamics, the dyn (0 normal,
1 ghost, 2 accent) of each expert snare, in the order of Corpus.ref(s) snares. Songs whose snare count differs from the cached ref are skipped.
Output: OUT/snare_dyn_gt.pkl {md5: int8 array}, plus a stats json."""
import sys; sys.path.insert(0, "experiments/post")
import io, json, pickle, collections
from snare_lib import *
from chartgen.sng import SngPackage
import mido

def snare_dyn(md5):
    pkg = SngPackage(config.RAW_DIR / f"{md5}.sng")
    names = {Path(n).name.lower(): n for n in pkg.files}
    out = {}  # tick -> dyn
    if "notes.mid" in names:
        mid = mido.MidiFile(file=io.BytesIO(pkg.read(names["notes.mid"])), clip=True)
        for tr in mid.tracks:
            if tr.name.strip().upper() != "PART DRUMS": continue
            en = any(m.type in ("text", "marker", "lyrics") and "ENABLE_CHART_DYNAMICS" in m.text.upper() for m in tr)
            if not en: return None
            t = 0
            for m in tr:
                t += m.time
                if m.type == "note_on" and m.velocity > 0 and m.note == 97:
                    out[t] = 1 if m.velocity == 1 else 2 if m.velocity == 127 else 0
        return out
    txt = pkg.read(names["notes.chart"]).decode("utf-8", "replace")
    cur = None; lanes = collections.defaultdict(set)
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("["): cur = line[1:-1]; continue
        if cur == "ExpertDrums" and "=" in line:
            k, v = line.split("=", 1); q = v.split()
            if q and q[0] == "N":
                try: lanes[int(k)].add(int(q[1]))
                except ValueError: pass
    for tick, ns in lanes.items():
        if 1 in ns: out[tick] = 1 if 40 in ns else 2 if 34 in ns else 0
    return out

if __name__ == "__main__":
    c, by = corpus()
    scan = {r["md5"]: r for r in json.load(open(OUT / "dyn_scan.json"))}
    gt, skipped = {}, collections.Counter()
    for s in c.train + c.val:
        m = s["md5"]; r = scan.get(m)
        if r is None: skipped["noscan"] += 1; continue
        try:
            d = snare_dyn(m)
        except Exception as e:
            skipped["err"] += 1; continue
        if d is None: skipped["mid_no_enable"] += 1; continue
        n_ref = int((s["expert_pads"] == 1).sum())
        if len(d) != n_ref: skipped["count_mismatch"] += 1; continue
        gt[m] = np.array([d[t] for t in sorted(d)], np.int8)
    pickle.dump(gt, open(OUT / "snare_dyn_gt.pkl", "wb"))
    allv = np.concatenate(list(gt.values()))
    st = {"songs_with_gt": len(gt), "skipped": dict(skipped), "snares": int(len(allv)), "ghost": int((allv == 1).sum()), "accent": int((allv == 2).sum()),
          "songs_with_ghost": int(sum((v == 1).any() for v in gt.values()))}
    json.dump(st, open(OUT / "snare_dyn_gt_stats.json", "w")); print(st)
