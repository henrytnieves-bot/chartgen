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
        anc = (r[p["src"]] < p["w"])
        drop = np.zeros(len(kt), bool)
        for ru in S.runs_of(fast):
            if len(ru) < p["minlen"]: continue
            prev_kept = False
            for j, i in enumerate(ru):
                if j == 0: kept = True
                elif anc[i] and not (p.get("noanc2") and anc[ru[j-1]] and prev_kept): kept = True
                elif prev_kept: kept = False
                else: kept = True
                if p.get("anc_beats_prev") and kept is False: pass
                drop[i] = not kept; prev_kept = kept
            # optional: first stroke dropped if next is anchor and first not anchor
            if p.get("fixfirst") and not anc[ru[0]] and anc[ru[1]]: drop[ru[0]] = True
        tp -= (r["kf"] & drop).sum(); ne -= drop.sum()
    return 2 * tp / (ne + S.NR)
if __name__ == "__main__":
    for src in ("doth", "dhat", "dsn"):
        for w in (.02, .03, .05, .08):
            for ff in (0, 1):
                for na in (0, 1):
                    print(src, w, "fixfirst", ff, "noanc2", na, round(run(dict(thr=.14, minlen=3, src=src, w=w, fixfirst=ff, noanc2=na)), 4))
