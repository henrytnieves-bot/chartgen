import sys; sys.path.insert(0,"experiments/aws")
from verify_score import *
cfg=dict(tol=0.05,merge="noisyor",resolve=True,tie="all",algo="greedy")
R60=refs(S60); RV=refs(SV)
names=["w0.25_s0","w0.25_s1","w0.5_s0","w0.5_s1","w1_s0","w1_s1","w1_adtof_s0","w2_s0","w2_s1","w4_s0","w4_s1"]
rng=np.random.default_rng(5); splits_=[]
for _ in range(20):
    p=rng.permutation(31); splits_.append((p[:15],p[15:]))
out={}
for nm in names:
    P60=load(nm,"chart60",60); PV=load(nm,"val",31)
    a=[Song(p,r,cfg) for p,r in zip(P60,R60)]; v=[Song(p,r,cfg) for p,r in zip(PV,RV)]
    th60=tune(a,cfg); c60=np.array([s.counts(th60) for s in a]).sum(1); cv=np.array([s.counts(th60) for s in v]).sum(1)
    thv=tune(v,cfg); cvin=np.array([s.counts(thv) for s in v]).sum(1)
    # cross-tuned: per split, tune on A score B, tune on B score A -> pooled counts
    cross=[]
    for A,B in splits_:
        tA=tune([v[i] for i in A],cfg); tB=tune([v[i] for i in B],cfg)
        cnt=sum(v[i].counts(tA) for i in B)+sum(v[i].counts(tB) for i in A)   # [8,3]
        cross.append(cnt.sum(0)[None]) 
    out[nm]=dict(th60=th60,f1_chart60_songs=f1(c60),f1_val_th60=f1(cv),f1_val_thval_insample=f1(cvin),cross=[f1(x) for x in cross],cross_counts=cross,thv=thv,cv=cv,cvin=cvin)
    print(nm,"chart60(tune songs) %.4f | val@th60 %.4f | val@val-tuned(in-sample) %.4f | val 2-fold cross-tuned mean %.4f (sd %.4f)"%(f1(c60),f1(cv),f1(cvin),np.mean(out[nm]['cross']),np.std(out[nm]['cross'])),flush=True)
pickle.dump(out,open("/tmp/chartgen/res_cross.pkl","wb"))
def avg(ns,key): return np.mean([np.mean(out[n][key]) for n in ns])
for lab,ns in (("1x",["w1_s0","w1_s1"]),("2x",["w2_s0","w2_s1"]),("4x",["w4_s0","w4_s1"]),("0.5x",["w0.5_s0","w0.5_s1"]),("0.25x",["w0.25_s0","w0.25_s1"])):
    cr=np.mean([np.mean(out[n]["cross"]) for n in ns]); print(lab,"th60 %.4f  cross-tuned %.4f  val-insample-tuned %.4f  chart60 songs %.4f"%(np.mean([out[n]['f1_val_th60'] for n in ns]),cr,np.mean([out[n]['f1_val_thval_insample'] for n in ns]),np.mean([out[n]['f1_chart60_songs'] for n in ns])))
d=[np.mean([out[n]['cross'][k] for n in ("w4_s0","w4_s1")])-np.mean([out[n]['cross'][k] for n in ("w1_s0","w1_s1")]) for k in range(20)]
print("4x-1x cross-tuned per split: mean %.4f min %.4f max %.4f"%(np.mean(d),min(d),max(d)))
