import sys, numpy as np
sys.path.insert(0,"experiments/heur_opt")
import kit, base
def near(t, ref_t, tol=0.05):
    i=np.searchsorted(ref_t,t); a=np.abs(t-ref_t[np.clip(i-1,0,len(ref_t)-1)]); b=np.abs(t-ref_t[np.clip(i,0,len(ref_t)-1)])
    return np.minimum(a,b)<=tol
def auc(x,y):  # P(x_pos > x_neg)
    o=np.argsort(np.concatenate([x,y])); rk=np.empty(len(o)); rk[o]=np.arange(len(o)); return (rk[:len(x)].sum()-len(x)*(len(x)-1)/2)/(len(x)*len(y))
S=[];Y=[];RP=[];REL=[];GAP=[];NEXT=[]
with kit.cpu_slots(1):
  for s in kit.songs("tune_small"):
    v=s.blind(); a=v.act[:,0]; kt,ks=kit.peaks(a,0.22,return_strength=True); rk=s.ref.times[s.ref.pads==0]
    if len(kt)<10 or len(rk)<5 or np.mean(np.diff(kt)<0.2)<0.5: s.free(); continue
    ok=near(kt,rk); gap=np.diff(kt,prepend=-9); run=np.zeros(len(kt),int)
    for j in range(1,len(kt)): run[j]=run[j-1]+1 if gap[j]<0.2 else 0
    # relative strength vs neighbours
    rel=ks/np.maximum(1e-3,np.convolve(ks,np.ones(5)/5,'same'))
    f=gap<0.2  # only fast kicks (second+ of a run)
    S+=ks[f].tolist(); Y+=ok[f].tolist(); RP+=(run[f]%2).tolist(); REL+=rel[f].tolist(); GAP+=gap[f].tolist()
    s.free()
S,Y,RP,REL,GAP=map(np.array,(S,Y,RP,REL,GAP)); Y=Y.astype(bool)
print("n fast kicks in fast songs",len(Y),"TP frac",Y.mean())
print("AUC strength",auc(S[Y],S[~Y]),"AUC rel-strength",auc(REL[Y],REL[~Y]),"AUC -gap",auc(-GAP[Y],-GAP[~Y]))
print("TP rate by run parity (1=2nd,4th..):",{p:round(float(Y[RP==p].mean()),3) for p in (0,1)})
for lo,hi in [(0,.09),(.09,.11),(.11,.14),(.14,.17),(.17,.2)]:
    m=(GAP>=lo)&(GAP<hi); print(f"gap [{lo},{hi}) n={m.sum()} TP rate {Y[m].mean():.3f}")
