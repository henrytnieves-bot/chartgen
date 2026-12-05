import sys, pickle, numpy as np, itertools
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_t06_kick_thin_tempo"
split = sys.argv[1]
recs = pickle.load(open(f"{SCR}/cache_{split}.pkl", "rb"))
TP0 = sum(r["TP"] for r in recs); NE0 = sum(r["NE"] for r in recs); NR = sum(r["NR"] for r in recs)
def runs_of(brk):  # brk[i]: True if gap between i-1 and i is "fast" (same run)
    n = len(brk) + 1; out = []; cur = [0]
    for i in range(1, n):
        if brk[i - 1]: cur.append(i)
        else: out.append(cur); cur = [i]
    out.append(cur); return out
def run(p, rs=recs):
    tp = TP0; ne = NE0
    for r in rs:
        kt = r["kt"]
        if len(kt) < 3: continue
        g = np.diff(kt)
        tau = np.full(len(g), p["thr"])
        if p.get("alpha"):
            sp = r["sp"]; spm = np.nanmedian(sp) if np.isfinite(sp).any() else np.nan
            spg = (sp[1:] + sp[:-1]) / 2
            spg = np.where(np.isfinite(spg), spg, np.nan_to_num(spm, nan=0))
            tau = np.where(spg > 0, np.minimum(p["alpha"] * spg, p["tmax"]), p["thr"])
        fast = g < tau
        drop = np.zeros(len(kt), bool)
        for ru in runs_of(fast):
            ml = p["minlen"]
            if len(ru) < ml and not (len(ru) == 2 and kt[ru[1]] - kt[ru[0]] < p.get("pair", 0)): continue
            ru = np.array(ru); A, B = ru[0::2], ru[1::2]
            mode = p.get("phase", "first")
            if mode == "first": dropset = B
            else:
                def sc(X):
                    if mode == "support": return -(np.minimum(r["dsn"][X], .05) + 0.5 * np.minimum(r["doth"][X], .05)).mean()
                    if mode == "strength": return r["ks"][X].mean()
                    if mode == "valley": return -r["val"][X].mean()  # lower valley before = well separated -> keep
                    if mode == "mix": return p["ws"] * r["ks"][X].mean() + p["wsup"] * -(np.minimum(r["doth"][X], .05)).mean() + p["wv"] * -r["val"][X].mean() + (p["wf"] if X is A else 0)
                dropset = B if sc(A) >= sc(B) else A
            if p.get("protect"):
                dropset = dropset[~((r["dsn"][dropset] < p["protect"]) | (r["doth"][dropset] < p["protect"]))]
            if p.get("vmin") is not None:  # drop only if shallow valley
                dropset = dropset[r["val"][dropset] >= p["vmin"]]
            drop[dropset] = True
        tp -= (r["kf"] & drop).sum(); ne -= drop.sum()
    return 2 * tp / (ne + NR)
if __name__ == "__main__":
    print("base", 2 * TP0 / (NE0 + NR))
    B = dict(thr=.14, minlen=3)
    print("keepfirst .14", run(B))
    for thr in (.12, .13, .15, .16): print("first thr", thr, run({**B, "thr": thr}))
    for ml in (2, 3, 4): print("minlen", ml, run({**B, "minlen": ml}))
    for pair in (.09, .11): print("pair", pair, run({**B, "minlen": 3, "pair": pair}))
    for alpha in (.2, .25, .3, .35, .4, .5):
        for tmax in (.16, .2, .25):
            print("alpha", alpha, "tmax", tmax, run({**B, "alpha": alpha, "tmax": tmax}))
    for mode in ("support", "strength", "valley"):
        for thr in (.14, .17, .2): print("phase", mode, thr, run({**B, "thr": thr, "phase": mode}))
    for pr in (.02, .03, .04, .06): print("protect", pr, run({**B, "protect": pr}))
    for v in (.1, .2, .3, .4): print("vmin", v, run({**B, "vmin": v}))
