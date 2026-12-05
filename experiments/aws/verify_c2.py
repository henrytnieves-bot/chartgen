import sys; sys.path.insert(0,"experiments/aws")
from verify_score import *
cfg=dict(tol=0.05,merge="noisyor",resolve=True,tie="all",algo="greedy")
R60=refs(S60); RV=refs(SV)
groups={"1x":["w1_s0","w1_s1"],"2x":["w2_s0","w2_s1"],"4x":["w4_s0","w4_s1"],"0.5x":["w0.5_s0","w0.5_s1"],"0.25x":["w0.25_s0","w0.25_s1"],"1x_adtof":["w1_adtof_s0"]}
MAP={0:0,1:1,2:4,4:4,3:5,5:5}   # lane-agnostic: toms (y/b)->4, cymbals (y/b)->5
cnt={}; cntm={}
for g,ns in groups.items():
    cs=[];cm=[]
    for nm in ns:
        P60=load(nm,"chart60",60); PV=load(nm,"val",31)
        th=tune([Song(p,r,cfg) for p,r in zip(P60,R60)],cfg)
        per=[];perm=[]
        for p,r in zip(PV,RV):
            s=Song(p,r,cfg); per.append(s.counts(th))
            # merged-colour: decode, map classes, match
            t,cl,pp=s.cand; k=pp>=th[cl]; t,cl,pp=resolve(t[k],cl[k],pp[k])
            e_cl=np.array([MAP.get(int(c),c) for c in cl]); rt,rp=r; r_cl=np.array([MAP.get(int(c),c) for c in rp])
            o=np.zeros((8,3),np.int64)
            for kk in (0,1,4,5): e=t[e_cl==kk]; rr=rt[r_cl==kk]; o[kk]=(match(e,rr,0.05),len(e),len(rr))
            perm.append(o)
        cs.append(np.array(per)); cm.append(np.array(perm))
    cnt[g]=sum(cs)/len(cs); cntm[g]=sum(cm)/len(cm)     # [31,8,3]
pickle.dump((cnt,cntm),open("/tmp/chartgen/res_c2.pkl","wb"))
rng=np.random.default_rng(3); idx=[rng.integers(0,31,31) for _ in range(4000)]
def cf(a,k): c=a[:,k].sum(0); return 2*c[0]/max(c[1]+c[2],1)
names={0:"kick",1:"snare",2:"y_tom",3:"y_cym",4:"b_tom",5:"b_cym"}
base=cnt["1x"]
print("per-class (colour-specific classes) F1 diff vs 1x, paired song bootstrap")
for g in ("0.25x","0.5x","2x","4x","1x_adtof"):
    row=[]
    for k in range(6):
        d=cf(cnt[g],k)-cf(base,k); bs=[cf(cnt[g][i],k)-cf(base[i],k) for i in idx]
        row.append(f"{names[k]} {d:+.3f}[{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
    print(g," | ".join(row))
print("\nlane-agnostic (colour merged: toms y+b, cymbals y+b) F1 per class; diff vs 1x")
for g in ("1x","2x","4x"):
    print(g," ".join(f"{n} {cf(cntm[g],k):.4f}" for k,n in ((0,"kick"),(1,"snare"),(4,"toms_any"),(5,"cym_any"))), "| micro %.4f"%(2*cntm[g].sum((0,1))[0]/(cntm[g].sum((0,1))[1]+cntm[g].sum((0,1))[2])), "colour-specific micro %.4f"%(2*cnt[g].sum((0,1))[0]/(cnt[g].sum((0,1))[1]+cnt[g].sum((0,1))[2])))
# decomposition of micro-F1 change into per-class TP/err changes: dF1 ~ per-class contribution of change in (2tp - F*(ne+nr))/(N)
def contrib(a,b):
    A=a.sum(0);B=b.sum(0); fa=2*A[:,0].sum()/(A[:,1].sum()+A[:,2].sum()); den=B[:,1].sum()+B[:,2].sum()
    # F_B-F_A = sum_k [2*dtp_k - fa*d(ne+nr)_k]/den_B  (exact)
    return {names[k]:(2*(B[k,0]-A[k,0])-fa*((B[k,1]+B[k,2])-(A[k,1]+A[k,2])))/den for k in range(6)}
for g in ("2x","4x"):
    c=contrib(base,cnt[g]); print("\ncontribution of each class to micro dF1 (%s - 1x):"%g,{k:round(v,4) for k,v in c.items()},"sum",round(sum(c.values()),4))
