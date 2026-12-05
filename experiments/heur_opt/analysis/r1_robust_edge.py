import sys, os, time, numpy as np
HO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HO)
import kit, best_r1
from chartgen.events import playability_violations

class View:
    def __init__(s, act, feats, env, a4, key="x"):
        s.act, s.feats, s.env, s.audio4k = act, feats, env, a4
        s.n_frames = len(act); s.seconds = len(act)/100; s.key = key
    def audio_full(s): raise RuntimeError("n/a")

def check(name, v):
    t0 = time.time()
    try:
        ev = best_r1.predict(v)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"{name}: CRASH {type(e).__name__}: {e}"); return
    t, p = np.asarray(ev.times), np.asarray(ev.pads)
    ok = (np.all(np.diff(t) >= 0) if len(t) else True) and np.all(np.isfinite(t)) and (len(t)==0 or (t.min()>=0 and t.max()<=v.seconds+0.05)) and (len(p)==0 or (p.min()>=0 and p.max()<=7))
    pv = playability_violations(ev)
    print(f"{name}: n={len(t)} valid={bool(ok)} viol={pv} t={time.time()-t0:.2f}s")

def mk(s, sl=None, f=None):
    act, feats, env, a4 = s.act.copy(), s.feats.copy(), s.env.copy(), s.audio4k.copy()
    n = len(act)
    if sl is not None:
        act, feats, env, a4 = act[sl], feats[sl], env[sl], a4[sl.start*40:sl.stop*40]
    if f: f(act, feats, env, a4)
    return View(act, feats, env, a4)

with kit.cpu_slots(1):
    sl = kit.songs("tune_small")
    s = sl[0]
    check("real", mk(s))
    def z(a,fe,e,a4): a[:]=0; fe[:]=0; e[:]=0; a4[:]=0
    check("silent", mk(s, f=z))
    check("clip2s", mk(s, slice(1000,1200)))
    check("clip0.5s", mk(s, slice(1000,1050)))
    check("clip_1frame", mk(s, slice(1000,1001)))
    check("empty", mk(s, slice(0,0)))
    def c(col):
        def f(a,fe,e,a4): a[:,col]=0
        return f
    for col,nm in enumerate(["BD","SD","TT","HH","CY"]):
        check(f"no_{nm}", mk(s, f=c(col)))
    def single(a,fe,e,a4):
        a[:]=0; a[3000,1]=0.9; a[2999,1]=.3; a[3001,1]=.3
    check("single_snare", mk(s, f=single))
    def single_tt(a,fe,e,a4):
        a[:]=0; a[3000,2]=0.9
    check("single_tom", mk(s, f=single_tt))
    def single_cy(a,fe,e,a4):
        a[:]=0; a[3000,4]=0.9
    check("single_cy", mk(s, f=single_cy))
    def hit_end(a,fe,e,a4):
        a[:]=0; a[-1,2]=0.9; a[-1,1]=.9; a[-2,2]=.5; a[0,0]=.9; a[0,4]=.9
    check("hit_at_edges", mk(s, f=hit_end))
    def allone(a,fe,e,a4): a[:]=1.0
    check("act_all_one", mk(s, f=allone))
    def rnd(a,fe,e,a4): a[:]=np.random.RandomState(0).rand(*a.shape)
    check("act_random", mk(s, f=rnd))
    def nanb(a,fe,e,a4): a[:]=np.nan
    check("act_nan(not required)", mk(s, f=nanb))
    # tom hit but audio4k tiny / zeros near end
    def tomsrun(a,fe,e,a4):
        a[:]=0
        for i,k in enumerate(range(500, len(a)-5, 25)): a[k,2]=0.9
    check("dense_toms", mk(s, f=tomsrun))
    # 15 min song
    m = kit._load()
    long = [r for r in m["songs"] if r["md5"] in m["done"] and r["len"] > 80000]
    long.sort(key=lambda r: -r["len"])
    print("longest in corpus incl. split:", [r["len"]/6000 for r in long[:3]], "min")
    ls = kit.Song(long[0])
    t0=time.time(); ev = best_r1.predict(ls.blind()); print("longest real", ls.seconds/60, "min  n", len(ev), "viol", playability_violations(ev), f"{time.time()-t0:.2f}s")
    ls.free()
    # synthetic 15 min by tiling
    a=s.act; reps=int(np.ceil(90000/len(a)))
    act=np.tile(a,(reps,1))[:90000]; a4=np.tile(s.audio4k,reps)[:90000*40]
    t0=time.time(); check("tiled_15min", View(act, np.zeros((90000,1),np.float32), np.zeros(90000,np.float32), a4))
    # runtime on 30 tune songs
    ts=[]
    for so in kit.songs("tune")[:30]:
        v=so.blind(); v.act; v.audio4k
        t0=time.time(); best_r1.predict(v); ts.append(time.time()-t0); so.free()
    print("runtime 30 tune songs: mean %.3f max %.3f s (warm cache)"%(np.mean(ts), np.max(ts)))
    # cold-ish: include loading
    ts=[]
    for so in kit.songs("tune")[600:630]:
        t0=time.time(); best_r1.predict(so.blind()); ts.append(time.time()-t0); so.free()
    print("runtime incl. loading: mean %.3f max %.3f s"%(np.mean(ts), np.max(ts)))
