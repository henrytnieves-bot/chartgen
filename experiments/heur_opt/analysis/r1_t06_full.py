import sys, numpy as np
sys.argv = [sys.argv[0], "tune"]
import r1_t06_sweep as S, r1_t06_sweep2 as S2, r1_t06_sweep3 as S3
print("base", 2*S.TP0/(S.NE0+S.NR))
print("keepfirst .14", S.run(dict(thr=.14, minlen=3)))
for thr in (.12,.13,.15,.16):
    print("keepfirst", thr, S.run(dict(thr=thr, minlen=3)))
b = dict(thr=.14, minlen=3, wsn=0, wh=0, wo=1, w=.05, wf=0)
for w in (.03,.05,.08):
  for src in ("o","h","sn"):
    q = {**b, "w": w, "wo": src=="o", "wh": src=="h", "wsn": src=="sn"}
    print("support", src, w, S2.run(q))
for thr in (.12,.13,.15,.16): print("support o .05 thr", thr, S2.run({**b, "thr": thr}))
for ml in (2,4): print("support minlen", ml, S2.run({**b, "minlen": ml}))
for src in ("doth","dsn"):
  for w in (.02,.03,.05): print("anchored", src, w, S3.run(dict(thr=.14, minlen=3, src=src, w=w, noanc2=1)))
