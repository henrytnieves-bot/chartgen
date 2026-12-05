import sys
sys.path.insert(0,"experiments"); sys.path.insert(0,"experiments/heur_opt"); sys.path.insert(0,"experiments/instr"); sys.path.insert(0,"experiments/capacity")
import numpy as np
from size_common import get_corpus, splits
c=get_corpus(); chart60,tune150,monitor=splits(c)
print([k for k in c.train[0].keys()])
for k in c.train[0]:
    if isinstance(c.train[0][k],(str,int,float)): print(k,c.train[0][k])
# fingerprint: mean log-spectrum of whole song (84 dims), cosine nearest train neighbour for each val song
def fp(s):
    f=np.asarray(c.feats[s["start"]:s["start"]+s["len"]:5],np.float32); return f.mean(0)
T=np.stack([fp(s) for s in c.train]); V=np.stack([fp(s) for s in c.val])
def nrm(x): x=x-T.mean(0); return x/np.linalg.norm(x,axis=1,keepdims=True)
Tn,Vn=nrm(T),nrm(V); sim=Vn@Tn.T
print("val->train nearest cosine (fingerprint):",np.round(np.sort(sim.max(1))[-5:],3),"median",np.median(sim.max(1)))
tt=Tn@Tn.T; np.fill_diagonal(tt,-1); print("train->train nearest top5 of max:",np.round(np.sort(tt.max(1))[-5:],3),"median",np.median(tt.max(1)))
# length equality
tl={}
for i,s in enumerate(c.train): tl.setdefault(s["len"],[]).append(i)
print("val songs w/ exact frame length equal to a train song:",[(j,tl[s["len"]]) for j,s in enumerate(c.val) if s["len"] in tl])
j=int(sim.max(1).argmax()); i=int(sim[j].argmax()); print("closest pair val",j,"train",i,sim[j,i],c.val[j]["len"],c.train[i]["len"])
for k in c.val[0]:
    if isinstance(c.val[0][k],str): print(k, c.val[0][k])
