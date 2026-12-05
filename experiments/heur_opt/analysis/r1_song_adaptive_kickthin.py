"""Song-adaptive kick thinning prototype: if share of kicks with gap<G in song >= thr, drop every 2nd kick of runs with gap<d."""
import sys, numpy as np, itertools
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from chartgen.events import Events, class_counts
split=sys.argv[1]
def sub(e,m): return Events(e.times[m],e.pads[m],e.probs[m])
def thin(e,d):
    keep=np.ones(len(e),bool); idx=np.nonzero(e.pads==0)[0]; run=0; last=-9
    for j in idx:
        run = run+1 if e.times[j]-last<d else 0
        if run%2==1: keep[j]=False
        last=e.times[j]
    return keep
acc={}; 
grid=list(itertools.product([0.14,0.17,0.2,0.24],[0.3,0.4,0.5,0.6,0.7]))
with kit.cpu_slots(1):
  for s in kit.songs(split):
    e=base.predict(s.blind()); r=s.ref
    kt=e.times[e.pads==0]; fr=np.mean(np.diff(kt)<0.2) if len(kt)>2 else 0
    c0=class_counts(e,r); acc["v1"]=acc.get("v1",0)+c0
    for d,thr in grid:
        c=class_counts(sub(e,thin(e,d)),r) if fr>=thr else c0
        acc[(d,thr)]=acc.get((d,thr),0)+c
    s.free()
F=lambda cc: 2*cc[:,0].sum()/(cc[:,1].sum()+cc[:,2].sum())
b=F(acc["v1"]); print("v1",b)
for k in grid: print(k,round(F(acc[k]),4),f"{F(acc[k])-b:+.4f}")
