"""per-class pooled P/R/F1 for clean and perc stems:  verify_report.py split key[,key...]  [bench_split_dir]"""
import sys, json
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, "experiments/kitsep")
import bench as B
split, keys = sys.argv[1], sys.argv[2].split(",")
metas = B.load_items(split)
CL = ["kick", "snare", "hihat", "ride", "crash", "high_tom", "low_tom"]
for k in keys:
    items = [json.load(open(B.ROOT / "results/items" / k / split / f"{m['id']}.json")) for m in metas]
    ev = lambda r, c: SimpleNamespace(times=np.array(r[f"ev_{c}"]["t"]), pads=np.array(r[f"ev_{c}"]["p"], dtype=int), probs=None)
    for cond in ("clean", "perc"):
        s = B.score({r["id"]: ev(r, cond) for r in items}, metas)
        # pooled across datasets
        import mdb, enst
        out = {}
        for src in s:
            pass
        print(f"== {k} {split} {cond}: F1 mean {np.mean([v['f1'] for v in s.values()]):.3f} ({', '.join(f'{a} {v['f1']:.3f}' for a,v in s.items())})")
    # raw per class recall via scorer internals
    import mdb, enst
    for cond in ("clean", "perc"):
        rows = {}
        for src, fn in (("mdb", mdb.score), ("enst", enst.score)):
            ms = [m for m in metas if m["source"] == src]
            if not ms: continue
            r = fn({it["id"]: ev(it, cond) for it in items}, "sep", trs=[B.make_track(m) for m in ms])
            for c, v in r["per_class"].items():
                a = rows.setdefault(c, [0, 0, 0])
                a[0] += round(v["r"] * v["n_ref"]); a[1] += v["n_est"]; a[2] += v["n_ref"]
        print("  ", cond, " ".join(f"{c}:R{a[0]/max(a[2],1):.2f}/P{a[0]/max(a[1],1):.2f}(n{a[2]})" for c, a in rows.items()))
    for cond in ("clean", "perc"):
        pass
    mins = sum(r["dur"] for r in items) / 60
    print("   notes/min clean", round(sum(r["false_clean"]["n_notes"] for r in items) / mins, 1), "perc", round(sum(r["false_perc"]["n_notes"] for r in items) / mins, 1),
          "fp perc/min", round(np.mean([r["fp_perc_per_min"] for r in items]), 1), "clean", round(np.mean([r["fp_clean_per_min"] for r in items]), 1))
