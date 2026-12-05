import sys, pickle, glob, numpy as np
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"
split=sys.argv[1]
D={}
for f in glob.glob(SC+f"thsweep_{split}_*.pkl"): D.update(pickle.load(open(f,"rb")))
MULT=[0.5,0.7,0.85,1.0,1.2,1.5,2.0]; names=["BD","SD","TT","HH","CY"]
def F(tot): return 2*tot[:,0].sum()/(tot[:,1].sum()+tot[:,2].sum())
for k in range(5):
    if (k,1.0) not in D: continue
    base=D[(k,1.0)]; tot0=base.sum(0); F0=F(tot0)
    g=[F(D[(k,m)].sum(0)) for m in MULT]
    # oracle per song: maximise 2tp - F0*(ne+nr) (linearised micro-F1)
    sc=np.stack([2*D[(k,m)][:,:,0].sum(1)-F0*(D[(k,m)][:,:,1].sum(1)+D[(k,m)][:,:,2].sum(1)) for m in MULT],1)
    ch=sc.argmax(1); tot=sum(D[(k,MULT[j])][i] for i,j in enumerate(ch))
    print(f"{names[k]}: global sweep "+" ".join(f"{m}:{x:.4f}" for m,x in zip(MULT,g))+f" | per-song oracle {F(tot):.4f} (vs base {F0:.4f}, vs best global {max(g):.4f}) choice dist {np.bincount(ch,minlength=7).tolist()}")
