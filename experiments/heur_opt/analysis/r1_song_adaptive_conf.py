import pickle, numpy as np
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"
R = pickle.load(open(SC+"base_tune.pkl","rb"))
M=sum(r["conf"] for r in R); names=["K","S","yT","yC","bT","bC","gT","gC","none"]
print("rows=ref cols=est (x1000)"); print("      "+"".join(f"{n:>7}" for n in names))
for i,n in enumerate(names): print(f"{n:>5} "+"".join(f"{M[i,j]/1000:7.1f}" for j in range(9)))
tot=M.sum(); tp=np.trace(M[:8,:8]); print("TP",tp,"wrong pad",M[:8,:8].sum()-tp,"miss",M[:8,8].sum(),"extra",M[8,:8].sum())
cc=sum(r["cc"] for r in R)
# per-class error budget in F1 points: loss if class perfect
tp,ne,nr=cc[:,0].sum(),cc[:,1].sum(),cc[:,2].sum()
for c,n in enumerate(names[:8]):
    tp2=tp+cc[c,2]-cc[c,0]; ne2=ne+cc[c,2]-cc[c,1]
    print(n,"perfect ->",round(2*tp2/(ne2+nr),4),"n_ref",cc[c,2],"P",cc[c,0]/cc[c,1],"R",cc[c,0]/cc[c,2])
# tom lane perfect (one-tom unchanged): all toms lanes right, same detection
