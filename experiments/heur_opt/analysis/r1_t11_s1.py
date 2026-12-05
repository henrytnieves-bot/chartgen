from r1_t11_rules import *
import sys
D=load('tune_small'); prep(D)
print('base',score(D))
N=['K','S','T','H','C']
for g,h in [(2,0),(2,1),(0,2),(0,1),(1,0),(3,1),(3,0),(4,3),(3,4),(4,1),(4,0),(1,3),(1,4),(0,3),(0,4),(3,2),(4,2),(1,2)]:
    res=[]
    for r in [0.5,0.8,1.0,1.5,3.0,100]:
        f,o=score(D,make_rule([(g,h,r,0.03)]))
        res.append(f'{r}:{f:.4f}/{o:.4f}')
    print(N[g],'under',N[h],' '.join(res)); sys.stdout.flush()
