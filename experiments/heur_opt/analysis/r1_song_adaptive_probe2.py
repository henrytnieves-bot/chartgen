"""Cymbal sub-problem oracles, kick alternate thinning, global shift. usage: split"""
import sys, numpy as np, copy
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from kit import Pad
from chartgen.events import Events, class_counts
split=sys.argv[1]
def near(t, ref_t, tol=0.05):
    if not len(ref_t): return np.zeros(len(t), bool)
    i=np.searchsorted(ref_t,t); a=np.abs(t-ref_t[np.clip(i-1,0,len(ref_t)-1)]); b=np.abs(t-ref_t[np.clip(i,0,len(ref_t)-1)])
    return np.minimum(a,b)<=tol
acc={}
def add(n,c): acc[n]=acc.get(n,0)+c
CYM=[3,5,7]
def sub(e,m): return Events(e.times[m],e.pads[m],e.probs[m])
def thin_alt(e, d):
    """in runs of kicks with gap<d drop every 2nd kick"""
    keep=np.ones(len(e),bool); idx=np.nonzero(e.pads==0)[0]; run=0; last=-9
    for j in idx:
        if e.times[j]-last<d: run+=1; 
        else: run=0
        if run%2==1: keep[j]=False
        last=e.times[j]
    return sub(e,keep)
with kit.cpu_slots(1):
  for s in kit.songs(split):
    v=s.blind(); e=base.predict(v); r=s.ref; add("v1",class_counts(e,r))
    rc=r.times[np.isin(r.pads,CYM)]
    # split oracle: which cymbal source
    hits=base.detect(v)
    isy=np.zeros(len(e),bool)
    # est cymbal events: identify their source by time match to detected HH hits
    hh=hits[3][0]; cy=hits[4][0]
    def srcmask(src):
        m=np.isin(e.pads,CYM); return m&near(e.times,src,0.001)
    for nm,cond in [("CYhits",srcmask(cy)),("HHhits",srcmask(hh)&~srcmask(cy))]:
        pads=e.pads.copy()
        for c in CYM:
            rt=r.times[r.pads==c]; m=cond&near(e.times,rt)&~near(e.times,r.times[np.isin(r.pads,[x for x in CYM if x!=c])])
            pads[m]=c
        add(f"oracle_lane_{nm}",class_counts(Events(e.times,pads,e.probs),r))
    for d in [0.1,0.13,0.16,0.2,0.25]: add(f"kick_alt_thin_{d}",class_counts(thin_alt(e,d),r))
    for sh in [0.003,0.005,0.008,0.01]: add(f"global_shift_{sh}",class_counts(Events(e.times+sh,e.pads,e.probs),r))
    # kick runs: fraction of est kicks in fast runs per song vs kick precision
    s.free()
def F(cc): return 2*cc[:,0].sum()/(cc[:,1].sum()+cc[:,2].sum())
b=F(acc["v1"]); print("v1",round(b,4))
for k,v in acc.items():
    if k!="v1": print(f"{k:30s} {F(v):.4f} ({F(v)-b:+.4f})")
