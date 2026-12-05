"""Report-only: how many missed real crashes (MDB/ENST) have a sub-threshold p_g peak, and what sub-threshold g peaks (no other decoded cymbal) really are."""
import sys; sys.path.insert(0, "experiments/post")
from crash_real import *
from chartgen.events import candidates
def tab(mod, key, trs, reqmap):
    rows = []
    for t in trs:
        P = merge_tom(Z[f"{key}/{t.name}"].astype(np.float32)); ev = decode_fast(P, TH)
        lab = np.array([str(x) for x in t.labels], object); tt = np.asarray(t.times, float)
        cls = np.array([reqmap.get(x, "") for x in lab], object)
        cym_dec = np.sort(ev.times[np.isin(ev.pads, [3, 5, 7])])
        cand = candidates(P, floor=0.15)
        for f in np.flatnonzero(cand[:, 7] & (P[:, 7] < TH[7])):
            tm = f / 100
            other = len(cym_dec) and np.abs(cym_dec - tm).min() <= 0.03
            m = np.abs(tt - tm) <= 0.05
            c = set(cls[m]) if m.any() else set()
            rows.append((P[f, 7], bool(other), "crash" in c, "ride" in c, "hihat" in c, bool(m.any())))
    return np.array(rows, float)
for nm, mod, key, trs, rq in (("MDB", mdb, "mdb_sep", mdb.tracks("sep"), mdb.REQ), ("ENST", enst, "enst_sep", enst.tracks("sep"), {**enst.REQ, "c4": "crash"})):
    R = tab(mod, key, trs, rq)
    print(nm, "sub-threshold g peaks >=.15:", len(R))
    for a, b in ((.15, .25), (.25, .35), (.35, .45)):
        for oth in (0, 1):
            m = (R[:, 0] >= a) & (R[:, 0] < b) & (R[:, 1] == oth)
            if m.sum(): print(f"  p_g [{a},{b}) other_cymbal_decoded={oth} n={int(m.sum()):5d} crash {int(R[m,2].sum()):4d} ride {int(R[m,3].sum()):4d} hihat {int(R[m,4].sum()):4d} any-labelled {int(R[m,5].sum()):4d}")
    # crash refs missed by B
    miss = 0; tot = 0; pg = []
    for t in trs:
        P = merge_tom(Z[f"{key}/{t.name}"].astype(np.float32)); ev = decode_fast(P, TH)
        lab = np.array([str(x) for x in t.labels], object); tt = np.asarray(t.times, float)
        cr = tt[np.array([rq.get(x) == "crash" for x in lab], bool)]; ec = ev.times[ev.pads == 7]
        for x in cr:
            tot += 1
            if len(ec) == 0 or np.abs(ec - x).min() > 0.05:
                miss += 1; f = int(round(x * 100)); pg.append(P[max(0, f - 3):f + 4, 7].max())
    pg = np.array(pg); print(f"  crash refs {tot}, not charted as crash {miss}; their max p_g within +-3 frames: <.15 {int((pg<.15).sum())}, .15-.3 {int(((pg>=.15)&(pg<.3)).sum())}, .3-.45 {int(((pg>=.3)&(pg<.45)).sum())}")
