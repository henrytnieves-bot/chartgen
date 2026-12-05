import sys,pickle,numpy as np
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt"); sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt/tracks")
import kit, base
S='/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_t11_cross_class_confusion/'
split=sys.argv[1]
out=[]
with kit.cpu_slots(1):
  for s in kit.songs(split):
    b=s.blind(); act=s.act
    hits=base.detect(b)
    ev=base.kick_snare(b,hits)+base.toms(b,hits)+base.cymbals(b,hits)
    t=np.array([e[0] for e in ev]);p=np.array([e[1] for e in ev],np.int8);pr=np.array([e[2] for e in ev],np.float32)
    fr=np.clip(np.round(t*100).astype(int),0,len(act)-1)
    # act max within +-2 frames for each class
    pad=np.pad(act,((2,2),(0,0)),mode='edge')
    am=np.max(np.stack([pad[i:i+len(act)] for i in range(5)]),0)
    out.append(dict(t=t,p=p,pr=pr,a=act[fr],am=am[fr],rt=s.ref.times,rp=s.ref.pads.astype(np.int8),n=len(act)))
    s.free()
pickle.dump(out,open(S+f'ev_{split}.pkl','wb'))
print(len(out))
