import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
import r1_t06_sweep as S
recs = S.recs
def run(p, rs=recs):
    tp = S.TP0; ne = S.NE0
    for r in rs:
        kt = r["kt"]
        if len(kt) < 3: continue
        g = np.diff(kt); fast = g < p["thr"]
        if p["rho"]:
            ratio = np.ones(len(g)); ratio[1:] = g[1:] / g[:-1]
            # a gap links to the run only if regular w.r.t. previous gap (or previous is not fast)
            reg = (np.abs(np.log(ratio)) < np.log(1 + p["rho"])) | ~np.r_[False, fast[:-1]]
            fast = fast & reg
        sup = -np.minimum(r["doth"], p["w"]) / p["w"]
        drop = np.zeros(len(kt), bool)
        for ru in S.runs_of(fast):
            if len(ru) < p["minlen"]: continue
            if p.get("gmin") and np.median(np.diff(kt[ru])) < p["gmin"]: continue
            ru = np.array(ru); A, B = ru[0::2], ru[1::2]
            dropset = B if sup[A].mean() >= sup[B].mean() else A
            drop[dropset] = True
        tp -= (r["kf"] & drop).sum(); ne -= drop.sum()
    return 2 * tp / (ne + S.NR)
if __name__ == "__main__":
    for thr in (.14, .16, .18):
      for rho in (0, .15, .25, .4, .6):
        for gmin in (0, .09, .11):
            print(thr, rho, gmin, round(run(dict(thr=thr, minlen=3, w=.05, rho=rho, gmin=gmin)), 4))
