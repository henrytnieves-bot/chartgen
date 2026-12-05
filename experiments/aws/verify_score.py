"""Independent scorer (own peak picking / matching / tuning). Imports only Corpus (for reference events + split indices)."""
import sys, json, itertools, pickle
sys.path.insert(0,"experiments"); sys.path.insert(0,"experiments/heur_opt"); sys.path.insert(0,"experiments/instr"); sys.path.insert(0,"experiments/capacity")
import numpy as np
from scipy.ndimage import maximum_filter1d
from size_common import get_corpus, splits
D="/Volumes/maxone/chartgen/aws/out/size/size"; FPS=100.0
GRID=np.round(np.arange(0.10,0.86,0.05),2)
LANE={0:0,1:1,2:2,3:2,4:3,5:3,6:4,7:4}
c=get_corpus(); chart60,tune150,monitor=splits(c)
S60=[c.train[i] for i in chart60]; SV=c.val
def refs(S,merge=True):
    out=[]
    for s in S:
        t=np.asarray(s["expert_times"],float); p=np.asarray(s["expert_pads"]).astype(int)
        if merge: p=np.where(p==6,4,np.where(p==7,5,p))   # green tom->blue tom, green cym->blue cym
        out.append((t,p))
    return out
def merge_probs(P,mode):
    P=P.astype(np.float32).copy()
    for a,b in ((4,6),(5,7)):
        P[:,a]=1-(1-P[:,a])*(1-P[:,b]) if mode=="noisyor" else np.maximum(P[:,a],P[:,b])
        P[:,b]=0
    return P
def candidates(P,floor=0.03,r=2,tie="all"):
    mx=maximum_filter1d(P,size=2*r+1,axis=0,mode="constant")
    k=(P>=mx)&(P>floor)
    if tie=="first":   # plateau: keep only first of equal run (strictly greater than left neighbour)
        left=np.vstack([np.full((1,P.shape[1]),-1,np.float32),P[:-1]]); k&=(P>left)
    t,cl=np.nonzero(k); return t/FPS,cl,P[t,cl]
def match(e,r,tol,algo="greedy"):
    e=np.sort(e); r=np.sort(r)
    if algo=="greedy":
        i=j=n=0
        while i<len(e) and j<len(r):
            d=e[i]-r[j]
            if abs(d)<=tol+1e-9: n+=1;i+=1;j+=1
            elif d<0: i+=1
            else: j+=1
        return n
    # nearest-first: process all (e,r) pairs within tol sorted by distance
    used_e=set(); used_r=set(); n=0
    if len(e)==0 or len(r)==0: return 0
    pairs=[]
    lo=np.searchsorted(r,e-tol-1e-9); hi=np.searchsorted(r,e+tol+1e-9)
    for i in range(len(e)):
        for j in range(lo[i],hi[i]): pairs.append((abs(e[i]-r[j]),i,j))
    pairs.sort()
    for d,i,j in pairs:
        if i in used_e or j in used_r: continue
        used_e.add(i);used_r.add(j);n+=1
    return n
def resolve(t,cl,p,win=0.025,maxhands=2):
    if len(t)==0: return t,cl,p
    o=np.lexsort((cl,t)); t,cl,p=t[o],cl[o],p[o]; keep=np.ones(len(t),bool); i=0
    while i<len(t):
        j=i
        while j<len(t) and t[j]-t[i]<=win: j+=1
        idx=sorted(range(i,j),key=lambda k:-p[k]); lanes=set()
        for k in idx:
            L=LANE[int(cl[k])]
            if L in lanes: keep[k]=False
            else: lanes.add(L)
        hands=[k for k in idx if keep[k] and cl[k]!=0]
        for k in hands[maxhands:]: keep[k]=False
        i=j
    return t[keep],cl[keep],p[keep]
class Song:
    def __init__(s,P,ref,cfg):
        s.ref=ref; s.cfg=cfg; Pm=merge_probs(P,cfg["merge"]); s.cand=candidates(Pm,tie=cfg["tie"]); s.n=len(P)
    def counts(s,th):
        t,cl,p=s.cand; k=p>=th[cl]; t,cl,p=t[k],cl[k],p[k]
        if s.cfg["resolve"]: t,cl,p=resolve(t,cl,p)
        out=np.zeros((8,3),np.int64); rt,rp=s.ref
        for k_ in range(8):
            e=t[cl==k_]; r=rt[rp==k_]; out[k_]=(match(e,r,s.cfg["tol"],s.cfg["algo"]),len(e),len(r))
        return out
def tune(songs,cfg):
    th=np.full(8,0.5,np.float32)
    for k in range(8):
        best=-1
        for g in GRID:
            tp=ne=nr=0
            for s in songs:
                t,cl,p=s.cand; m=(cl==k)&(p>=g); e=t[m]; r=s.ref[0][s.ref[1]==k]
                tp+=match(e,r,cfg["tol"],cfg["algo"]); ne+=len(e); nr+=len(r)
            f=2*tp/max(ne+nr,1) if (ne+nr) else 0
            if f>best+1e-12: best=f;th[k]=g
    return th
def f1(cnt): tp,ne,nr=cnt.sum(0); return 2*tp/max(ne+nr,1)
def load(name,key,n):
    z=np.load(f"{D}/probs_{name}.npz"); return [z[f"{key}_{i}"] for i in range(n)]
