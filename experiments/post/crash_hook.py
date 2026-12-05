import sys; sys.path.insert(0,"experiments/post")
import numpy as np
from chartgen import post_crash as PC
z=np.load("/Volumes/maxone/chartgen/post/testsongs/Blues_Traveler_-_Hoo.npz"); P=z["PB"].astype(np.float32); print(P.shape)
f,s,pb,pg=PC.candidates(P, PC.PARAMS)
t=f/100; m=(t>=240)&(t<285)
print("candidates 4:00-4:45", m.sum())
hit=np.array([ (pg[x]<0.45) and (pb[x]<0.7) for x in f[m]])
th=np.array([0.5,0.55,0.55,0.65,0.55,0.7,0.55,0.45])
cyc=np.array([P[x-3:x+4,[3,5,7]].max(0)>=th[[3,5,7]] for x in f[m]]).any(1)
print("no cym firing within 3 frames", (~cyc).sum())
ss=s[m][~cyc]
for lo in (0.3,0.4,0.5,0.55,0.6,0.65,0.7): print(lo,(ss>=lo).sum())
print(np.percentile(ss,[10,25,50,75,90]).round(2))
