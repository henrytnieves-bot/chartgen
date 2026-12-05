import sys
sys.path.insert(0,"experiments"); sys.path.insert(0,"experiments/heur_opt"); sys.path.insert(0,"experiments/instr"); sys.path.insert(0,"experiments/capacity")
import numpy as np
from size_common import get_corpus, splits, RELABEL
c=get_corpus(); chart60,tune150,monitor=splits(c)
SF=np.load(RELABEL/"sub_feats.npy",mmap_mode="r"); SO=np.load(RELABEL/"sub_offs.npy")
print("SF",SF.shape,SF.dtype)
rng=np.random.default_rng(0); idxs=rng.choice(len(c.train),40,replace=False)
ok=0; bad=[]
for i in idxs:
    s=c.train[i]; o,l=SO[i]; f0=np.asarray(SF[o+1500],np.float32)
    seg=np.asarray(c.feats[s["start"]:s["start"]+s["len"]],np.float32)
    d=np.abs(seg-f0).max(1); k=int(d.argmin())
    if d[k]<5e-3 and k-1500>=0:
        # verify whole window
        w=np.asarray(SF[o:o+l],np.float32); st=k-1500
        m=np.abs(seg[st:st+l]-w).max() if st+l<=len(seg) else 9
        ok+= m<5e-3
        if m>=5e-3: bad.append((int(i),m))
    else: bad.append((int(i),float(d[k])))
print("aligned to own song:",ok,"/",len(idxs),"bad",bad[:10])
# do the windows of monitor / chart60 songs get trained on? monitor idx excluded; chart60/tune150 in pool
