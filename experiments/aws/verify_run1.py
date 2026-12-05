import sys; sys.path.insert(0,"experiments/aws")
from verify_score import *
import time
cfgs={"base":dict(tol=0.05,merge="noisyor",resolve=True,tie="all",algo="greedy"),
      "noresolve":dict(tol=0.05,merge="noisyor",resolve=False,tie="all",algo="greedy"),
      "maxmerge":dict(tol=0.05,merge="max",resolve=True,tie="all",algo="greedy"),
      "tiefirst":dict(tol=0.05,merge="noisyor",resolve=True,tie="first",algo="greedy"),
      "nearestmatch":dict(tol=0.05,merge="noisyor",resolve=True,tie="all",algo="nearest"),
      "tol30":dict(tol=0.03,merge="noisyor",resolve=True,tie="all",algo="greedy"),
      "tol70":dict(tol=0.07,merge="noisyor",resolve=True,tie="all",algo="greedy")}
names=sys.argv[1].split(","); which=sys.argv[2].split(",")
R60=refs(S60); RV=refs(SV)
res={}
for nm in names:
    P60=load(nm,"chart60",60); PV=load(nm,"val",31)
    theirs=json.load(open(f"{D}/eval_{nm}.json"))["val31"]["f1"]
    for cn in which:
        cfg=cfgs[cn]; a=[Song(p,r,cfg) for p,r in zip(P60,R60)]; v=[Song(p,r,cfg) for p,r in zip(PV,RV)]
        th=tune(a,cfg); per=np.array([s.counts(th) for s in v]); res[(nm,cn)]=per
        print(nm,cn,"F1 %.4f"%f1(per.sum(0) if False else per.reshape(-1,3) if False else per.sum(1)),"theirs %.4f"%theirs,"th",th.tolist(),flush=True)
pickle.dump(res,open("/tmp/chartgen/res_%s.pkl"%sys.argv[3],"wb"))
