"""FP in zones with no ref notes (intro/outro/breaks) and oracle gain; plus F1 by chart-density bucket."""
import sys, numpy as np
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from chartgen.events import Events, class_counts
def near(t, rt, tol):
    if not len(rt): return np.zeros(len(t),bool)
    i=np.searchsorted(rt,t); a=np.abs(t-rt[np.clip(i-1,0,len(rt)-1)]); b=np.abs(t-rt[np.clip(i,0,len(rt)-1)]); return np.minimum(a,b)<=tol
acc={}
def add(n,c): acc[n]=acc.get(n,0)+c
nfp=dict(total=0,lead=0,trail=0,gap1=0,gap2=0,gap4=0)
with kit.cpu_slots(1):
  for s in kit.songs("tune"):
    v=s.blind(); e=base.predict(v); r=s.ref
    if not len(r): s.free(); continue
    add("v1",class_counts(e,r)); rt=r.times
    ok=near(e.times,rt,0.05); fp=~ok
    nfp["total"]+=fp.sum()
    lead=e.times<rt.min()-0.1; trail=e.times>rt.max()+0.1
    nfp["lead"]+=(fp&lead).sum(); nfp["trail"]+=(fp&trail).sum()
    for g in (1,2,4): nfp[f"gap{g}"]+=(fp&~near(e.times,rt,g)).sum()
    for g in (1,2,4):
        m=near(e.times,rt,g)
        add(f"oracle_drop_est_farther_than_{g}s_from_any_ref",class_counts(Events(e.times[m],e.pads[m],e.probs[m]),r))
    m=~(lead|trail); add("oracle_trim_lead_trail",class_counts(Events(e.times[m],e.pads[m],e.probs[m]),r))
    s.free()
F=lambda cc: 2*cc[:,0].sum()/(cc[:,1].sum()+cc[:,2].sum()); b=F(acc["v1"])
print("FP counts",nfp)
for k,v in acc.items(): print(f"{k:55s} {F(v):.4f} ({F(v)-b:+.4f})")
