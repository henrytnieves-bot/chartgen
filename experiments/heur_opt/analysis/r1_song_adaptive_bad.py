import pickle, numpy as np
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"
R=pickle.load(open(SC+"base_tune.pkl","rb"))
f1=lambda cc: 2*cc[:,0].sum()/max(1,cc[:,1].sum()+cc[:,2].sum())
sf=np.array([f1(r["cc"]) for r in R]); bad=sf<0.6
names=["K","S","yT","yC","bT","bC","gT","gC"]
for nm,m in [("bad(F1<0.6)",bad),("rest",~bad)]:
    M=sum(R[i]["conf"] for i in np.nonzero(m)[0]); tot=M.sum()
    tp=np.trace(M[:8,:8]); wrong=M[:8,:8].sum()-tp; miss=M[:8,8].sum(); extra=M[8,:8].sum(); n=tp+wrong+miss+extra
    print(nm,"songs",m.sum(),"TP",round(tp/n,3),"wrongpad",round(wrong/n,3),"miss",round(miss/n,3),"extra",round(extra/n,3),
      "| extra by class",{names[c]:int(M[8,c]) for c in range(8)},"| miss",{names[c]:int(M[c,8]) for c in range(8)})
    print("   mean ref density",np.mean([R[i]["n_ref"]/R[i]["T"] for i in np.nonzero(m)[0]]),"est density",np.mean([R[i]["n_est"]/R[i]["T"] for i in np.nonzero(m)[0]]),
          "kick2x frac",np.mean([R[i]["kick2x"]>0 for i in np.nonzero(m)[0]]), "mean TT share of ref",sum(R[i]["cc"][[2,4,6],2].sum() for i in np.nonzero(m)[0])/sum(R[i]["cc"][:,2].sum() for i in np.nonzero(m)[0]))
# charter effect: songs by charter with >=15 songs
import collections
ch=collections.defaultdict(list)
for r,f in zip(R,sf): ch[r["charter"]].append((f,r["cc"]))
rows=[(c,len(v),f1(sum(x[1] for x in v))) for c,v in ch.items() if len(v)>=15]
rows.sort(key=lambda x:x[2]); print("charters >=15 songs:",len(rows),"F1 min/median/max",rows[0][2],np.median([x[2] for x in rows]),rows[-1][2])
sd=np.std([x[2] for x in rows]); print("std of charter F1",sd,"; share of songs from these charters",sum(x[1] for x in rows)/len(R))
# between-charter variance share (all charters >=2 songs)
vals=[(f,c) for c,v in ch.items() if len(v)>=3 for f,_ in v]; 
g=np.array([f for f,_ in vals]); 
means={c:np.mean([f for f,_ in v]) for c,v in ch.items() if len(v)>=3}
print("R^2 of charter mean (in-sample, charters>=3 songs):",1-np.var([f-means[c] for f,c in vals])/np.var(g),"n songs",len(g))
