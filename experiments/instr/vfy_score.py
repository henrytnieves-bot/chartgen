import numpy as np, glob
O="/Volumes/maxone/chartgen/instruments/osc/"
rm=dict(np.load(O+"real_cym_meta.npz")); y=rm["y"]
drum=np.array([int(n.split("/")[1][1]) if n.startswith("enst") else 0 for n in rm["names"]])[rm["track"]]
isE=rm["bench"]=="enst"; isM=~isE; realb=rm["real"].astype(bool)
def comp(scheme,v,dirn,s):
    p=np.full((len(y),3),np.nan,np.float32)
    if scheme=="e1": return np.load(f"{O}{dirn}/cym_e1_{v}_s{s}.npz")["p_real"]
    for d in (1,2,3):
        z=np.load(f"{O}{dirn}/cym_e3_d{d}_{v}_s{s}.npz")["p_real"]; m=isE&(drum==d); p[m]=z[m]
    p[isM]=np.load(f"{O}{dirn}/cym_e3_all_{v}_s{s}.npz")["p_real"][isM]; return p
def conf(m,p):
    M=np.zeros((3,3),int); np.add.at(M,(y[m],p[m].argmax(1)),1); return M
for scheme in ("e1","e3"):
  for v in ("cnn","cnnctx"):
    for name,m in (("ENST all",isE),("ENST real",isE&realb),("MDB",isM)):
        rows=[]
        for dirn,ss in (("res",[0,1,2]),("vfy_res",[3])):
            for s in ss:
                try: M=conf(m,comp(scheme,v,dirn,s))
                except Exception as e: rows.append((dirn,s,None)); continue
                rows.append((dirn,s,M))
        ba=[(s,float((np.diag(M)/M.sum(1)).mean()),M) for _,s,M in rows if M is not None]
        old=[b for s,b,_ in ba if s<3]
        if not any(s==3 for s,_,_ in ba): continue
        new=[(b,M) for s,b,M in ba if s==3][0]
        print(f"{scheme} {v:7s} {name:10s} old seeds balacc {np.round(old,3).tolist()} mean {np.mean(old):.3f} sd {np.std(old):.3f} | new seed3 {new[0]:.3f} | seed3 crash recall {new[1][2,2]}/{new[1][2].sum()} crash->blue {new[1][2,1]} hat->blue {new[1][0,1]} ride-ok {new[1][1,1]}/{new[1][1].sum()}")
        olds=[M for s,b,M in ba if s<3]; print("    old mean crash-recall",np.mean([M[2,2] for M in olds]),"crash->blue",np.mean([M[2,1] for M in olds]),"hat->blue",np.mean([M[0,1] for M in olds]))
