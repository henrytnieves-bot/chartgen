"""For detected CY hits that match a ref b_cym or g_cym note: AUC of audio features for 'crash(g)' vs 'ride(b)'."""
import sys, numpy as np, pickle
sys.path.insert(0,"experiments/heur_opt")
import kit, base
def match_cls(t, r, cls):
    rt=r.times[r.pads==cls]
    if not len(rt): return np.zeros(len(t),bool)
    i=np.searchsorted(rt,t); a=np.abs(t-rt[np.clip(i-1,0,len(rt)-1)]); b=np.abs(t-rt[np.clip(i,0,len(rt)-1)]); return np.minimum(a,b)<=0.05
def auc(x,y):
    o=np.argsort(np.concatenate([x,y]),kind="stable"); rk=np.empty(len(o)); rk[o]=np.arange(len(o)); return (rk[:len(x)].sum()-len(x)*(len(x)-1)/2)/(len(x)*len(y))
rows=[]; sid=[]
with kit.cpu_slots(1):
  for s in kit.songs(sys.argv[1]):
    v=s.blind(); r=s.ref; act=v.act; F=v.feats; env=v.env
    cy,cs=kit.peaks(act[:,4],0.30,return_strength=True); hh=kit.peaks(act[:,3],0.22)
    if len(cy)<3: s.free(); continue
    isb=match_cls(cy,r,5); isg=match_cls(cy,r,7); keep=isb^isg
    fr=np.clip((cy*100).astype(int),0,len(act)-12)
    for i in np.nonzero(keep)[0]:
        t=cy[i]; f=fr[i]
        n1=np.sum(np.abs(cy-t)<=1.0); n05=np.sum(np.abs(cy-t)<=0.5); nh=np.sum(np.abs(hh-t)<=1.0)
        prev=t-cy[i-1] if i>0 else 9; nxt=cy[i+1]-t if i+1<len(cy) else 9
        sp=F[f:f+3].mean(0); cen=(sp*np.arange(84)).sum()/max(1e-6,sp.sum())
        dec=F[f+3:f+12].mean()/max(1e-6,F[f:f+3].mean()); 
        # local periodicity: std of neighbouring ioi
        sid.append(s.md5); rows.append((isg[i],cs[i],n1,n05,nh,min(prev,nxt),cen,dec,env[f],act[f:f+5,4].max(),act[f:f+5,3].max(),act[f+10:f+20,4].mean() if f+20<len(act) else 0, act[f,2], s.seconds, t/s.seconds, prev, nxt, F[f:f+3,60:].mean()))
    s.free()
A=np.array(rows,float); g=A[:,0]>0
names=["strength","n_cy±1s","n_cy±.5s","n_hh±1s","min_ioi","centroid","decay","env","cy_act","hh_act","cy_act_tail(0.1-0.2s)","tt_act","T","relpos","prev_gap","next_gap","hi_energy"]
print("n",len(A),"crash frac",g.mean())
for j,n in enumerate(names): print(f"AUC(crash>ride) {n:24s} {auc(A[g,j+1],A[~g,j+1]):.3f}")
# test rules (columns: 2=n_cy±1s 3=n_cy±.5s 4=n_hh±1s)
for k in [2,3,4,5,6]:
    for h in [0,1,3,6,99]:
        pr=(A[:,2]>=k)&(A[:,4]<=h); print(f"ride if n_cy±1>={k} & n_hh±1<={h}: acc {((~pr)==g).mean():.3f}")
for k in [1,2,3,4]:
    pr=(A[:,3]>=k); print(f"ride if n_cy±.5>={k} (no hh cond): acc {((~pr)==g).mean():.3f}")
print("majority acc",max(g.mean(),1-g.mean()))

# within-song normalisation (subtract song median of each feature): does timbre separate ride/crash inside a song?
sid=np.array(sid); B=A.copy()
for m in set(sid):
    ix=sid==m
    if ix.sum()>=6: B[ix,1:]-=np.median(A[ix,1:],0)
print("--- song-median-normalised AUC (songs with >=6 matched hits)")
for j,n in enumerate(names): print(f"{n:24s} raw {auc(A[g,j+1],A[~g,j+1]):.3f} norm {auc(B[g,j+1],B[~g,j+1]):.3f}")
# songs: fraction of songs where one class dominates
fr=[(A[sid==m,0].mean()) for m in set(sid) if (sid==m).sum()>=10]
fr=np.array(fr); print("songs>=10 hits",len(fr),"crash share dist pct",np.percentile(fr,[10,25,50,75,90]).round(2),"pure(<.1 or >.9)",np.mean((fr<.1)|(fr>.9)))
