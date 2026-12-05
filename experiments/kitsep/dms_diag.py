import sys, json; sys.path.insert(0,"experiments/kitsep"); sys.path.insert(0,"src")
import numpy as np, soundfile as sf
import dms_stages as S
from pathlib import Path
split=sys.argv[1]
print("id  perc_energy_in_mix  | leak(L)/P for A O B Ksum and each K stem (dB, 0=all of P leaks into it)")
for d in sorted(Path("/Volumes/maxone/chartgen/kitsep/bench/"+split).glob("*"))[: int(sys.argv[2])]:
    mix=sf.read(d/"mix.wav",dtype="float32")[0].T; mp=sf.read(d/"mixperc.wav",dtype="float32")[0].T
    P=mp-mix; ep=(P**2).sum()
    st={}
    for tag,w in (("c",mix),("p",mp)):
        k=S.key(w)
        try: st[tag]={s:np.load(S.path(k,s)).astype(np.float32) for s in "AOBK"}
        except Exception as e: st=None;break
    if st is None: continue
    def r(f): return 10*np.log10(((f(st["p"])-f(st["c"]))**2).sum()/ep)
    out={"A":r(lambda s:s["A"]),"O":r(lambda s:s["O"]),"B":r(lambda s:s["B"]),"Ksum":r(lambda s:s["K"].sum(0)[None])}
    for i,n in enumerate(["kick","snare","toms","hh","ride","crash"]): out[n]=r(lambda s,i=i:s["K"][i][None])
    print(d.name," ".join(f"{k}:{v:.1f}" for k,v in out.items()),flush=True)
