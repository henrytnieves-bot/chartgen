import sys, json
sys.path.insert(0,"experiments"); sys.path.insert(0,"experiments/heur_opt"); sys.path.insert(0,"experiments/instr"); sys.path.insert(0,"experiments/capacity")
import numpy as np
from size_common import get_corpus, splits, RELABEL
c=get_corpus(); chart60,tune150,monitor=splits(c)
print("train",len(c.train),"val",len(c.val),"songs",len(c.songs))
SO=np.load(RELABEL/"sub_offs.npy"); print("SO",SO.shape, SO[:5].tolist())
print("train lens first5",[s["len"] for s in c.train[:5]])
n=min(len(SO),len(c.train)); eq=sum(int(SO[i][1])==c.train[i]["len"] for i in range(n)); print("len equal at same idx:",eq,"/",n)
print("sets: chart60",len(chart60),"tune150",len(tune150),"monitor",len(monitor))
a,b,m=set(chart60),set(tune150),set(monitor)
print("c60&t150",len(a&b),"c60&mon",len(a&m),"t150&mon",len(b&m))
tm={s["md5"] for s in c.train}; vm={s["md5"] for s in c.val}
print("val&train md5",len(tm&vm), "distinct train md5",len(tm))
mon_set=m; pool=[i for i in range(len(SO)) if i not in mon_set]; print("pool",len(pool))
# does any pool idx exceed len(train)?
print("SO>train", len(SO)-len(c.train))
# check md5 of subset songs: compare frame lens of val songs against SO lens
vl={s["len"] for s in c.val}; print("val lens present among SO lens:", sum(int(l) in vl for l in SO[:,1]))
# per-index len match for chart60,tune150 members
print("c60 idx<len(SO) & len match:", sum(i<len(SO) and int(SO[i][1])==c.train[i]["len"] for i in chart60))
print("t150:", sum(i<len(SO) and int(SO[i][1])==c.train[i]["len"] for i in tune150))
print("mon:", sum(i<len(SO) and int(SO[i][1])==c.train[i]["len"] for i in monitor))
print("pool∩c60",len(set(pool)&a),"pool∩t150",len(set(pool)&b))
