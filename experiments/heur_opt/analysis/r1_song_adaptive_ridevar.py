"""Prototype: ride rule variants (window, min count, hh condition). Full tune eval via cached detections."""
import sys, numpy as np, itertools
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from kit import Pad
from chartgen.events import class_counts
split=sys.argv[1]
grid=[(w,k,h) for w in (0.5,0.75,1.0) for k in (2,3,4,5) for h in (1,99)]
acc={}
with kit.cpu_slots(1):
  for s in kit.songs(split):
    v=s.blind(); r=s.ref; hits=base.detect(v); ks=base.kick_snare(v,hits); tm=base.toms(v,hits)
    hhev=[(t,int(Pad.Y_CYM),st) for t,st in zip(*hits[3])]; cy,hh=hits[4][0],hits[3][0]
    for (w,k,h) in grid:
        ev=[]
        for t,st in zip(*hits[4]):
            ride=np.sum(np.abs(cy-t)<=w)>=k and np.sum(np.abs(hh-t)<=w)<=h
            ev.append((t,int(Pad.B_CYM if ride else Pad.G_CYM),st))
        acc[(w,k,h)]=acc.get((w,k,h),0)+class_counts(base.post(v,ks+tm+hhev+ev),r)
    s.free()
F=lambda cc: 2*cc[:,0].sum()/(cc[:,1].sum()+cc[:,2].sum())
for k,v in sorted(acc.items(),key=lambda x:-F(x[1]))[:10]: print(k,round(F(v),4))
print("v1-equivalent",(1.0,4,1),round(F(acc[(1.0,4,1)]),4))
