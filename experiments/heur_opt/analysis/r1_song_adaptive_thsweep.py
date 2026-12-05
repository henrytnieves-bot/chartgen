"""Per-song cc for threshold multipliers per ADTOF class. usage: split cls1,cls2 -> scratch pkl"""
import sys, pickle, copy, numpy as np
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from chartgen.events import class_counts
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"
split=sys.argv[1]; classes=[int(x) for x in sys.argv[2].split(",")]
MULT=[0.5,0.7,0.85,1.0,1.2,1.5,2.0]
out={}  # (cls, mult) -> array [n_songs,8,3]
with kit.cpu_slots(1):
  sl=kit.songs(split)
  for k in classes:
    for m in MULT: out[(k,m)]=[]
  for s in sl:
    v=s.blind(); r=s.ref
    for k in classes:
        for m in MULT:
            P=copy.deepcopy(base.P); P["th"][k]*=m
            out[(k,m)].append(class_counts(base.predict(v,P),r))
    s.free()
pickle.dump({k:np.array(v) for k,v in out.items()},open(SC+f"thsweep_{split}_{sys.argv[2]}.pkl","wb"))
print("done")
