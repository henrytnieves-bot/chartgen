"""Cymbal lane conventions: per-song oracles for CY->b/g assignment, ref lane usage stats."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def R(d): return Events(d["ref"][0], d["ref"][1].astype(np.int8))
def F(fn):
    cc = 0
    for d in D:
        t, p, pr = d["post"]; p2 = fn(d, t, p.copy(), pr)
        cc = cc + class_counts(Events(t, p2.astype(np.int8)), R(d))
    return round(micro_f1(cc), 4), [round(prf(*cc[c])[2], 3) for c in (3, 5, 7)]
print("base", F(lambda d,t,p,pr: p))
# ref usage stats per song
nb = nbg = 0; use = []
for d in D:
    rp = d["ref"][1]; c = np.bincount(rp, minlength=8)
    use.append(c)
use = np.array(use)
print("songs with b_cym==0 in ref:", int((use[:,5]==0).sum()), " g_cym==0:", int((use[:,7]==0).sum()), " both zero:", int(((use[:,5]==0)&(use[:,7]==0)).sum()), "of", len(D))
print("songs w/ ref cymbals total >50:", int((use[:,[3,5,7]].sum(1)>50).sum()))
print("b_cym share of (b+g) in ref, per-song histogram:", np.histogram(use[:,5]/np.maximum(use[:,5]+use[:,7],1), bins=[0,.01,.1,.3,.5,.7,.9,.99,1.01])[0])
# all CY -> b, all CY -> g
print("all CY->g:", F(lambda d,t,p,pr: np.where(p==5, 7, p)))
print("all CY->b:", F(lambda d,t,p,pr: np.where(p==7, 5, p)))
# song-level oracle: choose best of {current, all b, all g, all y?}
def match_tp(est_t, ref_t, tol=.05):
    i=j=n=0
    while i<len(est_t) and j<len(ref_t):
        d=est_t[i]-ref_t[j]
        if abs(d)<=tol: n+=1;i+=1;j+=1
        elif d<0:i+=1
        else:j+=1
    return n
def song_oracle(d, t, p, pr):
    rt, rp = d["ref"]; cy = (p==5)|(p==7)
    if cy.sum()==0: return p
    best = None
    for opt in ("cur", "b", "g"):
        q = p.copy()
        if opt=="b": q[cy]=5
        if opt=="g": q[cy]=7
        tp = sum(match_tp(t[q==c], np.sort(rt[rp==c])) for c in (5,7))
        if best is None or tp > best[0]: best = (tp, q)
    return best[1]
print("song-level oracle {cur,allb,allg}:", F(song_oracle))
# per-note oracle on CY-sourced: choose b or g if one matches
def note_oracle(d, t, p, pr):
    rt, rp = d["ref"]; q = p.copy()
    for i in np.nonzero((p==5)|(p==7))[0]:
        near = np.abs(rt-t[i])<=.05
        if near.any():
            labs = set(rp[near])
            if int(p[i]) not in labs:
                for c in (5,7,3):
                    if c in labs and c in (5,7): q[i]=c
    return q
print("note-level oracle CY b<->g:", F(note_oracle))
# oracle: song-level hat lane: HH events relabel to the lane where ref hat is. Share of est y_cym matched to ref b/g
