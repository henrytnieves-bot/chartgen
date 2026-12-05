import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
import r1_t06_sweep as S
recs = S.recs
def run(p, rs=recs):
    tp = S.TP0; ne = S.NE0
    for r in rs:
        kt = r["kt"]
        if len(kt) < 3: continue
        fast = np.diff(kt) < p["thr"]
        drop = np.zeros(len(kt), bool)
        sup = -(p["wsn"] * np.minimum(r["dsn"], p["w"]) + p["wh"] * np.minimum(r["dhat"], p["w"]) + p["wo"] * np.minimum(r["doth"], p["w"])) / p["w"]
        for ru in S.runs_of(fast):
            if len(ru) < p["minlen"]: continue
            ru = np.array(ru); A, B = ru[0::2], ru[1::2]
            dropset = B if sup[A].mean() + p["wf"] >= sup[B].mean() else A
            if p.get("protect"): dropset = dropset[~((r["dsn"][dropset] < p["protect"]) | (r["doth"][dropset] < p["protect"]))]
            drop[dropset] = True
        tp -= (r["kf"] & drop).sum(); ne -= drop.sum()
    return 2 * tp / (ne + S.NR)
if __name__ == "__main__":
    base = dict(thr=.14, minlen=3, wsn=0, wh=0, wo=1, w=.05, wf=0)
    print("ref", run(base))
    for w in (.03, .05, .08, .12):
        for wsn, wh, wo in ((1,0,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(1,1,0),(2,1,1),(1,0,.5)):
            for wf in (0, .02):
                print(f"w {w} sn {wsn} h {wh} o {wo} wf {wf}", round(run({**base, "w": w, "wsn": wsn, "wh": wh, "wo": wo, "wf": wf}), 4))
