import sys, numpy as np
sys.path.insert(0,"experiments/heur_opt")
import kit
def near(t, rt, tol=0.05):
    if not len(rt): return np.zeros(len(t),bool)
    i=np.searchsorted(rt,t); a=np.abs(t-rt[np.clip(i-1,0,len(rt)-1)]); b=np.abs(t-rt[np.clip(i,0,len(rt)-1)]); return np.minimum(a,b)<=tol
rows=[]  # per song: med ioi, n est, tp, nref_yc
G=[];Y=[];PAR=[];SM=[]
with kit.cpu_slots(1):
  for s in kit.songs("tune"):
    v=s.blind(); ht,hs=kit.peaks(v.act[:,3],0.22,return_strength=True); r=s.ref
    rt=r.times[np.isin(r.pads,[3,5,7])]  # any cymbal lane (ignore lane)
    if len(ht)<20: s.free(); continue
    ok=near(ht,rt); gap=np.diff(ht,prepend=-9); med=np.median(np.diff(ht))
    run=np.zeros(len(ht),int)
    for j in range(1,len(ht)): run[j]=run[j-1]+1 if gap[j]<1.6*med else 0
    rows.append((med,len(ht),ok.sum(),len(rt)))
    G.append(gap/med); Y.append(ok); PAR.append(run%2); s.free()
rows=np.array(rows); G=np.concatenate(G);Y=np.concatenate(Y);PAR=np.concatenate(PAR)
print("songs",len(rows),"HH est",rows[:,1].sum(),"match any cym ref",rows[:,2].sum(),"ref cym",rows[:,3].sum())
for lo,hi in [(0,.08),(.08,.12),(.12,.17),(.17,.25),(.25,.4),(.4,9)]:
    m=(rows[:,0]>=lo)&(rows[:,0]<hi); 
    if m.sum(): print(f"median HH ioi [{lo},{hi}) songs {m.sum()} HH precision(any cym) {rows[m,2].sum()/rows[m,1].sum():.3f} recall {rows[m,2].sum()/rows[m,3].sum():.3f} est/ref {rows[m,1].sum()/rows[m,3].sum():.2f}")
print("TP rate by run parity",{p:round(float(Y[PAR==p].mean()),3) for p in (0,1)})
