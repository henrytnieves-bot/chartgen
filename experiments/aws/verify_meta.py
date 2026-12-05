import sys
sys.path.insert(0,"experiments"); sys.path.insert(0,"experiments/heur_opt"); sys.path.insert(0,"experiments/instr"); sys.path.insert(0,"experiments/capacity")
import numpy as np, re
from size_common import get_corpus, splits
c=get_corpus(); chart60,tune150,monitor=splits(c)
norm=lambda s: re.sub(r"[^a-z0-9]","",str(s).lower())
key=lambda s:(norm(s["artist"]),norm(s["name"]))
tr={key(s):i for i,s in enumerate(c.train)}; tg={}
for i,s in enumerate(c.train): tg.setdefault(s["groupId"],[]).append(i)
vk=[key(s) for s in c.val]; print("val songs with same artist+title as a train song:",[(i,k) for i,k in enumerate(vk) if k in tr])
vg=[s["groupId"] for s in c.val]; print("val groupIds present in train:",[g for g in vg if g in tg], "n val groups",len(set(vg)))
print("same artist (any title) val-train:",sum(norm(s["artist"]) in {norm(t["artist"]) for t in c.train} for s in c.val),"/31")
print("groupId type/sample",vg[:5])
