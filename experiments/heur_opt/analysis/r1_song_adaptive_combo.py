"""Combined cheap global tweaks (th TT x1.5, SD x0.6, CY x1.2, ride rule 0.5s/>=3 no HH cond, song-adaptive kick thin d=0.14 if fast share>=0.5)."""
import sys, copy, numpy as np
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from kit import Pad
P=copy.deepcopy(base.P); P["th"]=[0.22,0.24*0.6,0.32*1.5,0.22,0.30*1.2]
def predict(song, thin=True, ride=True):
    hits=base.detect(song,P); ev=base.kick_snare(song,hits,P)+base.toms(song,hits,P)
    ev+=[(t,int(Pad.Y_CYM),s) for t,s in zip(*hits[3])]
    cy=hits[4][0]
    for t,s in zip(*hits[4]):
        r=np.sum(np.abs(cy-t)<=0.5)>=3 if ride else base.cymbals(song,hits,P) and False
        ev.append((t,int(Pad.B_CYM if r else Pad.G_CYM),s))
    if thin:
        ks=sorted([x for x in ev if x[1]==0]); kt=np.array([x[0] for x in ks])
        if len(kt)>2 and np.mean(np.diff(kt)<0.2)>=0.5:
            drop=set(); run=0; last=-9
            for x in ks:
                run=run+1 if x[0]-last<0.14 else 0
                if run%2==1: drop.add(x)
                last=x[0]
            ev=[x for x in ev if x not in drop]
    return base.post(song,ev,P)
if __name__=="__main__":
    for nm,f in [("v1",base.predict),("combo",predict),("combo_nothin",lambda s:predict(s,thin=False))]:
        r=kit.evaluate(f,kit.songs(sys.argv[1])); print(nm,kit.summary(r).split("\n")[0])
