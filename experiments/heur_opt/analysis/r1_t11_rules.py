from r1_t11_lib import *
GRP={0:0,1:1,2:2,4:2,6:2,3:3,5:4,7:4}
GM=np.array([0,1,2,3,2,4,2,4])
def coinc(t,grp,h,w):
    tg=np.sort(t[grp==h])
    if len(tg)==0: return np.zeros(len(t),bool)
    n=np.searchsorted(tg,t+w)-np.searchsorted(tg,t-w)
    return (n-(grp==h))>0
def prep(D):
    for d in D:
        if 'grp' in d: continue
        d['grp']=GM[d['p']]
        d['co']={}
def co(d,h,w):
    k=(h,w)
    if k not in d['co']: d['co'][k]=coinc(d['t'],d['grp'],h,w)
    return d['co'][k]
def make_rule(specs):
    """specs: list of (g,h,r,w): drop events of group g coincident (w s) with group h events when a[g]<r*a[h]"""
    def rule(d):
        keep=np.ones(len(d['t']),bool)
        for g,h,r,w in specs:
            m=(d['grp']==g)&co(d,h,w)&(d['a'][:,g]<r*d['a'][:,h])
            keep&=~m
        return keep,d['p']
    return rule
