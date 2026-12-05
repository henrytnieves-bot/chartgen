"""Does an audio stat predict the per-song optimal threshold multiplier? Simulate rule m=clip((stat/median)^a) on the sweep grid."""
import pickle, glob, numpy as np
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"
R=pickle.load(open(SC+"base_tune.pkl","rb")); D={}
for f in glob.glob(SC+"thsweep_tune_*.pkl"): D.update(pickle.load(open(f,"rb")))
MULT=np.array([0.5,0.7,0.85,1.0,1.2,1.5,2.0]); names=["BD","SD","TT","HH","CY"]
F=lambda t: 2*t[:,0].sum()/(t[:,1].sum()+t[:,2].sum())
for k in range(5):
    F0=F(D[(k,1.0)].sum(0))
    sc=np.stack([2*D[(k,m)][:,:,0].sum(1)-F0*(D[(k,m)][:,:,1].sum(1)+D[(k,m)][:,:,2].sum(1)) for m in MULT],1)
    ch=sc.argmax(1)
    stats={"p95":np.array([r["act_p95"][k] for r in R]),"mean":np.array([r["act_mean"][k] for r in R]),"max":np.array([r["act_max"][k] for r in R]),
           "npk_dens":np.array([r["npk"][k]/r["T"] for r in R]),"npk_share":np.array([r["npk"][k]/max(1,r["npk"].sum()) for r in R])}
    best=(F0,None)
    for sn,x in stats.items():
        xr=np.argsort(np.argsort(x)); cor=np.corrcoef(xr,ch)[0,1]
        med=np.median(x)+1e-9
        for a in (-1,-0.5,-0.25,0.25,0.5,1):
            m=np.clip((x/med)**a,0.5,2.0); j=np.abs(np.log(MULT)[None]-np.log(m)[:,None]).argmin(1)
            tot=sum(D[(k,MULT[jj])][i] for i,jj in enumerate(j)); f=F(tot)
            if f>best[0]: best=(f,(sn,a))
        print(f"  {names[k]} stat {sn}: spearman(optimal mult idx) {cor:+.3f}")
    print(f"{names[k]}: base {F0:.4f}, best adaptive rule {best[0]:.4f} {best[1]}, best global mult {max(F(D[(k,m)].sum(0)) for m in MULT):.4f}")
