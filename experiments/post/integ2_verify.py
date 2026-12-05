"""v3 vs v4 test-song comparison from the written notes.chart files (parsed with charts.parse_dot_chart)."""
import json, collections
from pathlib import Path
import numpy as np
from chartgen.charts import parse_dot_chart
from chartgen.labels import Pad
R = Path("test_charts/out"); res = {}
def stats(d):
    out = {}
    for diff in ("expert", "hard", "medium", "easy"):
        c = parse_dot_chart(d / "notes.chart", diff); out[diff] = None if c is None else len(c.pads)
    c = parse_dot_chart(d / "notes.chart")
    t, p = np.asarray(c.times), np.asarray(c.pads)
    per = {Pad(i).name: int((p == i).sum()) for i in range(8)}
    key = np.round(t, 3); by = collections.defaultdict(list)
    for k, q in zip(key, p):
        if int(q) in (2, 4, 6): by[k].append(q)
    hits = len(by); st = sum(len(v) >= 2 for v in by.values()); stn = sum(len(v) for v in by.values() if len(v) >= 2)
    crash = t[p == int(Pad.G_CYM)]
    bins = np.bincount((crash // 15).astype(int), minlength=int(t.max() // 15) + 1)
    return dict(levels=out, notes=len(p), per_pad=per, tom_hits=hits, stacked_hits=st, stacked_tom_notes=stn,
                tom_notes=sum(per[k] for k in ("Y_TOM", "B_TOM", "G_TOM")), crash_per_15s=bins.tolist())
for v4 in sorted(R.glob("* (chartgen v4)")):
    v3 = R / v4.name.replace("v4", "v3"); res[v4.name] = {"v3": stats(v3), "v4": stats(v4), "ini": (v4 / "song.ini").read_text().splitlines()[1]}
    r = res[v4.name]; print("==", v4.name, r["ini"])
    for k in ("notes", "tom_hits", "stacked_hits", "stacked_tom_notes", "tom_notes"): print(" ", k, r["v3"][k], "->", r["v4"][k])
    print("  levels", r["v3"]["levels"], "->", r["v4"]["levels"])
    print("  per pad", {k: (r["v3"]["per_pad"][k], r["v4"]["per_pad"][k]) for k in r["v3"]["per_pad"]})
    print("  crash/15s v3", r["v3"]["crash_per_15s"]); print("  crash/15s v4", r["v4"]["crash_per_15s"])
Path("/Volumes/maxone/chartgen/post/integ2/testsongs_v3_v4.json").write_text(json.dumps(res, indent=1))
