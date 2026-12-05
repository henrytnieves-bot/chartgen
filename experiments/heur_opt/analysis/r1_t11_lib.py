import sys,pickle,numpy as np
sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit
from kit import Events, class_counts, micro_f1
S='/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_t11_cross_class_confusion/'
def load(split): return pickle.load(open(S+f'ev_{split}.pkl','rb'))
def score(data, rule=None, resolve=True, conf=False):
    cc=0; oc=0; M=0
    for d in data:
        t,p,pr=d['t'],d['p'],d['pr']
        if rule is not None:
            keep,newp=rule(d)
            t,p,pr=t[keep],newp[keep],pr[keep]
        ev=Events(t.astype(float),p.astype(np.int8),pr).sorted()
        if resolve: ev=kit.resolve_conflicts(ev)
        ref=Events(d['rt'],d['rp'])
        cc=cc+class_counts(ev,ref); oc=oc+class_counts(kit.one_tom(ev),kit.one_tom(ref))
        if conf: M=M+kit.confusion(ev,ref)
    r=(micro_f1(cc),micro_f1(oc))
    return (r,cc,M) if conf else r

def tpflags(t,p,rt,rp,tol=0.05):
    """per-event: True if matched to ref of same class (greedy two-pointer, like metric)."""
    tp=np.zeros(len(t),bool)
    for c in range(8):
        ei=np.nonzero(p==c)[0]; rr=np.sort(rt[rp==c])
        ei=ei[np.argsort(t[ei])]
        i=j=0
        while i<len(ei) and j<len(rr):
            d=t[ei[i]]-rr[j]
            if abs(d)<=tol: tp[ei[i]]=True;i+=1;j+=1
            elif d<0:i+=1
            else:j+=1
    return tp
def refnear(t,rt,rp,tol=0.03):
    """for each event, set of ref pads within tol -> bitmask"""
    m=np.zeros(len(t),int)
    for c in range(8):
        r=np.sort(rt[rp==c])
        if len(r)==0: continue
        i=np.searchsorted(r,t)
        d=np.minimum(np.abs(t-r[np.clip(i,0,len(r)-1)]),np.abs(t-r[np.clip(i-1,0,len(r)-1)]))
        m|=((d<=tol)<<c)
    return m
