"""Per-snare-note feature tables from the stage's own features(): OUT/table_<key>_<split>.pkl = {"rows": [...], "pad_counts": {md5: [8,3]}, "n_ref_snare", "secs"}
Row: md5, time, tick, p, lv, r, anchor, pos, tp (matches a human snare within 50 ms), dyn (human dynamics of the matched snare, -1 unknown), gt_ghosts.
Usage: snare_table.py A,B tune_small,holdout_small,val"""
import sys; sys.path.insert(0, "experiments/post")
import pickle
from snare_lib import *
import chartgen.post_snare as ps

GT = pickle.load(open(OUT / "snare_dyn_gt.pkl", "rb"))

def build(item):
    notes, ref, ctx = item["notes"], item["ref"], item["ctx"]
    ft = ps.features(notes, ctx)
    cnt = counts(notes, ref)
    rows = []
    if len(ft["idx"]):
        e = ft["time"]; r = np.sort(ref.times[ref.pads == 1])
        jo = match_pairs(e, r); g = GT.get(item["md5"])
        for k, i in enumerate(ft["idx"]):
            rows.append(dict(md5=item["md5"], time=float(e[k]), tick=notes[i].tick, p=float(ft["p"][k]), lv=float(ft["lv"][k]), r=float(ft["r"][k]),
                             anchor=int(ft["anchor"][k]), pos=int(ft["pos"][k]), tp=bool(jo[k] >= 0),
                             dyn=int(g[jo[k]]) if (g is not None and jo[k] >= 0) else -1, gt_ghosts=int((g == 1).sum()) if g is not None else -1))
    return rows, cnt

if __name__ == "__main__":
    sp = split_md5s()
    keys = sys.argv[1].split(","); splits = sys.argv[2].split(",")
    for key in keys:
        for name in splits:
            rows, pc, miss = [], {}, 0
            for m in sp[name]:
                it = load_item(key, m)
                if it is None: miss += 1; continue
                rr, cnt = build(it); rows += rr; pc[m] = cnt
            pickle.dump({"rows": rows, "pad_counts": pc}, open(OUT / f"table_{key}_{name}.pkl", "wb"))
            print(key, name, len(rows), "snare rows", len(pc), "songs", miss, "missing probs", flush=True)
