import sys, numpy as np, pickle
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from chartgen.events import Events, class_counts
def near(t, ref_t, tol=0.05):
    if not len(ref_t): return np.zeros(len(t), bool)
    i=np.searchsorted(ref_t,t); a=np.abs(t-ref_t[np.clip(i-1,0,len(ref_t)-1)]); b=np.abs(t-ref_t[np.clip(i,0,len(ref_t)-1)])
    return np.minimum(a,b)<=tol
rows=[]
with kit.cpu_slots(1):
  for s in kit.songs("tune"):
    v=s.blind(); e=base.predict(v); r=s.ref
    kt=e.times[e.pads==0]; rk=r.times[r.pads==0]
    ok=near(kt,rk); gap=np.diff(kt,prepend=-9)
    fast=gap<0.2
    # ref fast fraction
    rg=np.diff(rk,prepend=-9)
    # ADTOF BD act median gap in runs
    k2=s.chart.get("kick2x")
    rows.append(dict(n=len(kt),tp=int(ok.sum()),nref=len(rk),fast=int(fast.sum()),fast_fp=int((fast&~ok).sum()),fast_tp=int((fast&ok).sum()),ref_fast=int((rg<0.2).sum()),
        k2=len(k2) if k2 is not None else -1,T=s.seconds,
        # fraction of est kicks in runs of >=4 fast kicks
        ))
    s.free()
pickle.dump(rows,open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/kick_rows.pkl","wb"))
A=lambda k: np.array([r[k] for r in rows])
n,tp,fast,ffp,ftp,nref=A("n"),A("tp"),A("fast"),A("fast_fp"),A("fast_tp"),A("nref")
print("kick est",n.sum(),"tp",tp.sum(),"fp",(n-tp).sum(),"fast(<0.2s) est",fast.sum(),"fast fp",ffp.sum(),"fast tp",ftp.sum(),"nonfast fp",(n-tp-ffp).sum(), "ref fast",A("ref_fast").sum(),"ref kicks",nref.sum())
print("fast-kick precision",ftp.sum()/fast.sum(),"nonfast precision",(tp-ftp).sum()/(n-fast).sum())
fr=fast/np.maximum(1,n)
for lo,hi in [(0,.05),(.05,.15),(.15,.3),(.3,.5),(.5,1.01)]:
    m=(fr>=lo)&(fr<hi); print(f"fast frac [{lo},{hi}) songs {m.sum()} kick P {tp[m].sum()/n[m].sum():.3f} R {tp[m].sum()/nref[m].sum():.3f} FP {(n-tp)[m].sum()} fastFP {ffp[m].sum()} fast precision {ftp[m].sum()/max(1,fast[m].sum()):.3f}")
k2=A("k2"); print("k2 values: songs with kick2x >0",(k2>0).sum(),"k2 -1",(k2<0).sum())
for nm,m in [("k2>0",k2>0),("k2<=0",k2<=0)]:
    print(nm,"songs",m.sum(),"kick P",tp[m].sum()/n[m].sum(),"R",tp[m].sum()/nref[m].sum(),"fast FP",ffp[m].sum(),"kick FP",(n-tp)[m].sum())
