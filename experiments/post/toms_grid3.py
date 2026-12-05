"""Grid 3: gap-only keep-both rule (raw prob gap vs logit gap), tie-break variants. tune_small."""
import json, sys, numpy as np
import toms_eval as E, toms_lib as L
from chartgen.post import sort_notes
from chartgen import post_toms as PT
LANE = PT.LANE
def make(g, mode, bar, tie, low):
    def stage(notes, ctx):
        by = {}
        for n in notes:
            if int(n.pad) in L.TOMS: by.setdefault(n.tick, []).append(n)
        drop = set()
        for tk, v in by.items():
            if len(v) < 2: continue
            f = (lambda p: np.log(p / (1 - p + 1e-6) + 1e-6)) if mode == "logit" else (lambda p: p)
            o = sorted(v, key=lambda n: -n.prob); a, b = o[0], o[1]
            if b.prob >= bar and f(a.prob) - f(b.prob) <= g: keep = [a, b]
            else:
                cand = [n for n in o if f(a.prob) - f(n.prob) < tie] if tie > 0 else [a]
                keep = [max(cand, key=lambda n: LANE[int(n.pad)]) if low else min(cand, key=lambda n: LANE[int(n.pad)])] if len(cand) > 1 else [a]
            ks = {int(n.pad) for n in keep}
            for n in v:
                if int(n.pad) not in ks: drop.add((tk, int(n.pad)))
        return [n for n in notes if (n.tick, int(n.pad)) not in drop]
    return stage
if __name__ == "__main__":
    base = {k: E.evaluate(k, "tune_small")[0] for k in "AB"}
    rows = []
    for mode, gs in (("raw", (0.05, 0.1, 0.15, 0.2, 0.3)), ("logit", (0.25, 0.5, 0.75, 1.0, 1.5))):
        for g in gs:
            for tie, low in ((0, False), (0.1, True), (0.1, False), (0.2, True)):
                row = dict(mode=mode, g=g, tie=tie, low=low)
                for k in "AB": row[k] = E.evaluate(k, "tune_small", stage=make(g, mode, 0.0, tie if mode == "raw" else tie * 5, low))[0]
                rows.append(row)
                print(mode, g, "tie", tie, "low" if low else "high", "|", " | ".join(f"{k}: sh {row[k]['share']:.3f} f1 {row[k]['f1']-base[k]['f1']:+.4f} tomF1 {row[k]['tomf1']-base[k]['tomf1']:+.4f} tomF1m {row[k]['tomf1m']-base[k]['tomf1m']:+.4f}" for k in "AB"), flush=True)
    json.dump({"base": base, "rows": rows}, open(L.OUT / "grid3.json", "w"), indent=1)
