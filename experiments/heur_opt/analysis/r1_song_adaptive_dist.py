import pickle, numpy as np, sys
sys.path.insert(0,"experiments/heur_opt")
from chartgen.events import micro_f1
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"
R = pickle.load(open(SC+"base_tune.pkl","rb"))
def f1(cc):
    tp,ne,nr = cc[:,0].sum(),cc[:,1].sum(),cc[:,2].sum()
    return 2*tp/max(1,ne+nr)
tot = sum(r["cc"] for r in R); F = micro_f1(tot); print("micro",F, "n_ref",tot[:,2].sum(),"n_est",tot[:,1].sum(),"tp",tot[:,0].sum())
sf = np.array([f1(r["cc"]) for r in R]); nref=np.array([r["n_ref"] for r in R]); T=np.array([r["T"] for r in R])
print("per-song F1 pct", np.percentile(sf,[1,5,10,25,50,75,90,99]).round(3), "mean",sf.mean())
# error mass: FP+FN by song F1 bucket
err = np.array([r["cc"][:,1].sum()+r["cc"][:,2].sum()-2*r["cc"][:,0].sum() for r in R])
for lo,hi in [(0,.3),(.3,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)]:
    m=(sf>=lo)&(sf<hi); print(f"F1 [{lo},{hi}) songs {m.sum():4d} refshare {nref[m].sum()/nref.sum():.3f} errshare {err[m].sum()/err.sum():.3f}")
# oracle: bottom songs set to perfect
o=np.argsort(sf)
for q in [0.05,0.1,0.2]:
    k=int(q*len(R)); idx=o[:k]
    tp=tot[:,0].sum()+sum(R[i]["cc"][:,2].sum()-R[i]["cc"][:,0].sum() for i in idx)
    ne=tot[:,1].sum()+sum(R[i]["cc"][:,2].sum()-R[i]["cc"][:,1].sum() for i in idx)
    print(f"worst {q:.0%} songs perfect -> F1 {2*tp/(ne+tot[:,2].sum()):.4f}")
# correlates (spearman)
def sp(x,y):
    rx=np.argsort(np.argsort(x)); ry=np.argsort(np.argsort(y)); return np.corrcoef(rx,ry)[0,1]
feats={"T":T,"rms":[r["rms"] for r in R],"env_mean":[r["env_mean"] for r in R],"env_p90":[r["env_p90"] for r in R],"quiet":[r["quiet"] for r in R],
 "ref_density":nref/T,"est_density":np.array([r["n_est"] for r in R])/T,"est/ref":np.array([r["n_est"] for r in R])/np.maximum(1,nref)}
for k,n in zip(range(5),["BD","SD","TT","HH","CY"]):
    feats["actmean_"+n]=[r["act_mean"][k] for r in R]; feats["actp95_"+n]=[r["act_p95"][k] for r in R]
    feats["npk_share_"+n]=[r["npk"][k]/max(1,r["npk"].sum()) for r in R]; feats["npk_dens_"+n]=[r["npk"][k]/r["T"] for r in R]
feats["kick2x_flag"]=[float(r["kick2x"]>0) for r in R]
for k,v in feats.items(): print(f"spearman(songF1,{k}) = {sp(sf,np.array(v,float)):+.3f}")
# density buckets
dens=np.array([r["n_est"] for r in R])/T
for lo,hi in [(0,2),(2,4),(4,6),(6,8),(8,12),(12,99)]:
    m=(dens>=lo)&(dens<hi); 
    if m.sum(): 
        c=sum(R[i]["cc"] for i in np.nonzero(m)[0]); print(f"est density [{lo},{hi}) n={m.sum()} F1 {micro_f1(c):.3f} refshare {c[:,2].sum()/tot[:,2].sum():.3f}")
# intro/outro
for w in ["intro","mid","outro"]:
    c=sum(r[w] for r in R); print(w,"F1",round(micro_f1(c),4),"est",c[:,1].sum(),"ref",c[:,2].sum(),"tp",c[:,0].sum(), "P",c[:,0].sum()/c[:,1].sum(),"R",c[:,0].sum()/c[:,2].sum())
# est before first ref / after last ref
ef=np.array([r["est_first"] for r in R]); rf=np.array([r["ref_first"] for r in R]); el=np.array([r["est_last"] for r in R]); rl=np.array([r["ref_last"] for r in R])
print("first est - first ref: median",np.median(ef-rf),"frac >2s early",np.mean(ef<rf-2),"; last est - last ref median",np.median(el-rl),"frac >2s late",np.mean(el>rl+2))
# charter / kick2x
k2=np.array([r["kick2x"]>0 for r in R]); print("kick2x songs",k2.mean(), "F1 kick2x",micro_f1(sum(R[i]["cc"] for i in np.nonzero(k2)[0])),"no",micro_f1(sum(R[i]["cc"] for i in np.nonzero(~k2)[0])))
