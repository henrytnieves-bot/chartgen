"""Sensitivity of the ENST 1x-vs-4x gap to the decoding thresholds (uses the repo's enst.score + common.decode_fast; read-only)."""
import sys, json
sys.path.insert(0,"experiments"); sys.path.insert(0,"experiments/instr"); sys.path.insert(0,"experiments/capacity"); sys.path.insert(0,"experiments/heur_opt")
import numpy as np
from common import decode_fast
import enst
D="/Volumes/maxone/chartgen/aws/out/size/size"
nm=json.load(open("/Volumes/maxone/chartgen/aws/bundle/eval/names.json"))["enst"]
def merge_tom(P): P=P.copy(); P[:,4]=1-(1-P[:,4])*(1-P[:,6]); P[:,6]=0; return P
for n in sys.argv[1:]:
    z=np.load(f"{D}/probs_{n}.npz"); Pe={k:merge_tom(z[f"enst_{i}"].astype(np.float32)) for i,k in enumerate(nm)}
    th=np.array(json.load(open(f"{D}/eval_{n}.json"))["thresholds_native_tomsmerged"],np.float32)
    row=[]
    for f in (0.4,0.55,0.7,0.85,1.0,1.15):
        t=np.clip(th*f,0.03,0.95); ev={k:decode_fast(p,t) for k,p in Pe.items()}; row.append((f,round(enst.score(ev,"sep",c1="optional")["f1"],4)))
    print(n,"th",np.round(th,2).tolist(),row,flush=True)
