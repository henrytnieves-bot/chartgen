"""Oracle probes on v1 events (no re-detection): timing offset, kick thinning, cymbal lane/ride, tom oracles."""
import sys, pickle, numpy as np
sys.path.insert(0,"experiments/heur_opt")
import kit, base
from kit import Pad
from chartgen.events import Events, class_counts
split = sys.argv[1] if len(sys.argv)>1 else "tune_small"
CYM=[3,5,7]; TOM=[2,4,6]
def cc_of(e, r): return class_counts(e, r)
def sub(e, m): return Events(e.times[m], e.pads[m], None if e.probs is None else e.probs[m])
def near(t, ref_t, tol=0.05):
    if not len(ref_t): return np.zeros(len(t), bool)
    i=np.searchsorted(ref_t,t); a=np.abs(t-ref_t[np.clip(i-1,0,len(ref_t)-1)]); b=np.abs(t-ref_t[np.clip(i,0,len(ref_t)-1)])
    return np.minimum(a,b)<=tol
acc={}
def add(name, cc): acc[name]=acc.get(name,0)+cc
offs={c:[] for c in range(8)}; song_off=[]
with kit.cpu_slots(1):
  for s in kit.songs(split):
    v=s.blind(); e=base.predict(v); r=s.ref; add("v1",cc_of(e,r))
    # timing: per class median signed error to nearest same-class ref within 80ms
    for c in range(8):
        et=e.times[e.pads==c]; rt=r.times[r.pads==c]
        if len(et) and len(rt):
            i=np.clip(np.searchsorted(rt,et),1,len(rt)-1); cand=np.stack([rt[i-1],rt[i]]); d=cand[np.argmin(np.abs(cand-et),0),np.arange(len(et))]-et
            d=d[np.abs(d)<0.08]; offs[c].extend(d.tolist())
    # per-song best global shift (oracle): try shifts
    best=(cc_of(e,r),0.0)
    f=lambda cc: 2*cc[:,0].sum()/max(1,cc[:,1].sum()+cc[:,2].sum())
    for sh in [-0.04,-0.03,-0.02,-0.01,0.01,0.02,0.03,0.04]:
        e2=Events(e.times+sh,e.pads,e.probs); c2=cc_of(e2,r)
        if f(c2)>f(best[0]): best=(c2,sh)
    add("oracle_song_shift",best[0]); song_off.append(best[1])
    # kick: oracle remove kick FP
    k=e.pads==0; kok=near(e.times,r.times[r.pads==0]); 
    add("oracle_kick_FP_removed", cc_of(sub(e,~(k&~kok)),r))
    # kick FP that are 2nd stroke: kick with previous kick within d
    kt=e.times[k]
    for d in [0.08,0.10,0.12,0.15,0.2]:
        keep=np.ones(len(e),bool); idx=np.nonzero(k)[0]; last=-9
        for j in idx:
            if e.times[j]-last<d: keep[j]=False
            else: last=e.times[j]
        add(f"kick_thin_{d}",cc_of(sub(e,keep),r))
    # kick FP breakdown
    kfp=k&~kok; 
    if kfp.any():
        prev=np.array([ (e.times[j]-kt[kt<e.times[j]].max()) if (kt<e.times[j]).any() else 9 for j in np.nonzero(kfp)[0]])
        add("kfp_n",np.array([len(prev)])); add("kfp_gap<0.2",np.array([np.sum(prev<0.2)])); add("kfp_gap<0.3",np.array([np.sum(prev<0.3)]))
    # cymbals: oracle lane for detected cymbal hits that match ref cymbal
    isc=np.isin(e.pads,CYM); pads=e.pads.copy()
    for c in CYM:
        rt=r.times[r.pads==c]; m=isc&near(e.times,rt)
        # only if not already right-lane matched is irrelevant: reassign any cymbal est near a ref cym-c note
        pads[m & ~near(e.times,r.times[np.isin(r.pads,[x for x in CYM if x!=c])]) ]=c
    add("oracle_cym_lane_hit",cc_of(Events(e.times,pads,e.probs),r))
    # cymbal: song-level choices
    hits=base.detect(v); ks=base.kick_snare(v,hits); tm=base.toms(v,hits)
    def mk(cy_fn, hh_pad=Pad.Y_CYM):
        ev=ks+tm+[(t,int(hh_pad),st) for t,st in zip(*hits[3])]+cy_fn()
        return base.post(v,ev)
    allg=lambda: [(t,int(Pad.G_CYM),st) for t,st in zip(*hits[4])]
    allb=lambda: [(t,int(Pad.B_CYM),st) for t,st in zip(*hits[4])]
    v1c=lambda: base.cymbals(v,hits)[len(hits[3][0]):]
    cands={"v1":e,"cyAllG":mk(allg),"cyAllB":mk(allb)}
    best=max(cands.values(),key=lambda x:f(cc_of(x,r))); add("oracle_song_ride_mode(v1/allG/allB)",cc_of(best,r))
    add("fixed_cyAllG",cc_of(cands["cyAllG"],r)); add("fixed_cyAllB",cc_of(cands["cyAllB"],r))
    # tom oracles
    ist=np.isin(e.pads,TOM); rtom=r.times[np.isin(r.pads,TOM)]
    add("oracle_tom_FP_removed",cc_of(sub(e,~(ist&~near(e.times,rtom))),r))
    add("no_toms",cc_of(sub(e,~ist),r))
    # tom lane oracle: assign lane of matched ref tom
    pads=e.pads.copy()
    for c in TOM:
        rt=r.times[r.pads==c]; m=ist&near(e.times,rt); pads[m]=c
    add("oracle_tom_lane",cc_of(Events(e.times,pads,e.probs),r))
    # snare/hh: remove FP
    for nm,c in [("snare",1),("yc",3)]:
        m=e.pads==c; ok=near(e.times,r.times[r.pads==c]); add(f"oracle_{nm}_FP_removed",cc_of(sub(e,~(m&~ok)),r))
    s.free()
def F(cc): return 2*cc[:,0].sum()/(cc[:,1].sum()+cc[:,2].sum())
base_f=F(acc["v1"]); print("v1",round(base_f,4))
for k,v in acc.items():
    if v.ndim==2 and k!="v1": print(f"{k:45s} {F(v):.4f}  ({F(v)-base_f:+.4f})")
print("kfp n",acc["kfp_n"],"gap<0.2",acc["kfp_gap<0.2"],"gap<0.3",acc["kfp_gap<0.3"])
print("median signed timing error (ref-est, ms) per class:",{c:round(1000*float(np.median(o)),1) for c,o in offs.items() if o})
so=np.array(song_off); print("song oracle shifts hist",{x:int((so==x).sum()) for x in sorted(set(so))})
