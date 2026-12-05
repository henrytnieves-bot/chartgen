"""Option (a): re-tune B's y_cym / b_cym / g_cym thresholds on human charts (tune_small), objective merged overall F1."""
import sys, json; sys.path.insert(0, "experiments/post")
from crash_eval_lib import *
grid = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
bund = load("tune_small")
def ev(th, split_bund=bund):
    S = prepare_bund(split_bund, th); s, m = counts(S, [sg["base"] for sg in S]); return summary(s, m)
def prepare_bund(bs, th):
    out = []
    for sg in bs:
        grid_ = Grid(sg["knots"], [], []); probs = sg["probs"].astype(np.float32)
        out.append({"base": L.model_notes(probs, th, grid_), "ref": Events(sg["htimes"], sg["hpads"])})
    return out
if __name__ == "__main__":
    th = TH.copy(); cur = ev(th); print("start", th.tolist(), cur["f1_merged"], flush=True)
    for rnd in range(2):
        for col in (3, 5, 7):
            best = (cur["f1_merged"], th[col])
            for v in grid:
                t2 = th.copy(); t2[col] = v; r = ev(t2)
                if r["f1_merged"] > best[0] + 1e-6: best = (r["f1_merged"], v)
            th[col] = best[1]; cur = ev(th); print("round", rnd, "col", col, "->", best[1], cur, flush=True)
    json.dump({"th": th.tolist(), "tune_small": cur}, open("/Volumes/maxone/chartgen/post/crash/thresh_tuned.json", "w"), indent=1, default=float)
