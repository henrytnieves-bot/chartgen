from r1_t11_rules import *
import sys
D=load('tune_small'); prep(D)
for g,h in [(2,0),(2,1),(4,3),(4,1),(4,0)]:
  for w in [0.02,0.03,0.05,0.07]:
    res=[]
    for r in [0.6,0.8,1.0,1.2]:
        f,o=score(D,make_rule([(g,h,r,w)]))
        res.append(f'{r}:{f:.4f}/{o:.4f}')
    print(g,h,w,' '.join(res)); sys.stdout.flush()
