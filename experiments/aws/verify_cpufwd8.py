"""Re-run val forward passes on CPU fp32 (no TF32/AMP) from the saved checkpoints and compare with the cloud probs_*.npz (fp16-stored sigmoid)."""
import sys; sys.path.insert(0,"experiments/aws")
from verify_score import *
import torch; torch.set_num_threads(2)
from size_common import build, logits_full
name=sys.argv[1]; cfg=dict(tol=0.05,merge="noisyor",resolve=True,tie="all",algo="greedy")
ck=torch.load(f"{D}/{name}.pt",map_location="cpu",weights_only=False); m=build(ck["w"],False); m.load_state_dict(ck["state_dict"]); m.eval()
x=np.load("/Volumes/maxone/chartgen/aws/bundle/eval/val_x.npy",mmap_mode="r"); offs=np.load("/Volumes/maxone/chartgen/aws/bundle/eval/val_offs.npy")
PV=[]; PC=load(name,"val",31); mx=0; 
for i,(o,l) in enumerate(offs):
    if i>=8: break
    z=logits_full(m,np.asarray(x[o:o+l]),"cpu"); p=1/(1+np.exp(-z)); PV.append(p.astype(np.float32)); mx=max(mx,float(np.abs(p-PC[i].astype(np.float32)).max()))
print(name,"max |p_cpu32 - p_cloud16| over val:",mx,flush=True)
R60=refs(S60); RV=refs(SV); P60=load(name,"chart60",60)
th=tune([Song(p,r,cfg) for p,r in zip(P60,R60)],cfg)   # thresholds from cloud chart60 probs (same for both)
a=np.array([Song(p,r,cfg).counts(th) for p,r in zip(PC[:8],RV[:8])]).sum(1); b=np.array([Song(p,r,cfg).counts(th) for p,r in zip(PV,RV[:8])]).sum(1)
print(name,"first-8-val-songs F1 cloud-probs %.4f  cpu-fp32-probs %.4f"%(f1(a),f1(b)))
