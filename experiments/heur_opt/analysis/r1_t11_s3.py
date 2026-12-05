from r1_t11_rules import *
import sys
D=load('tune_small'); prep(D)
def dom_rule(rs, excl=None):
    def rule(d):
        a=d['a']; keep=np.ones(len(a),bool)
        for g in range(5):
            if rs[g] is None: continue
            oth=[h for h in range(5) if h!=g and (excl is None or h in excl[g])]
            m=(d['grp']==g)&(a[:,g]<rs[g]*a[:,oth].max(1))
            keep&=~m
        return keep,d['p']
    return rule
base=score(D)[0]
for g in range(5):
    res=[]
    for r in [0.3,0.5,0.7,0.9,1.1]:
        rs=[None]*5; rs[g]=r
        f,o=score(D,dom_rule(rs)); res.append(f'{r}:{f:.4f}/{o:.4f}')
    print('dom',g,' '.join(res)); sys.stdout.flush()
