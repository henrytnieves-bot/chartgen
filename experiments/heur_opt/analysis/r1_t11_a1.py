from r1_t11_lib import *
np.set_printoptions(linewidth=200)
for sp in ['tune_small','tune']:
    D=load(sp); t0=__import__('time').time()
    r,cc,M=score(D,conf=True); print(sp,r,time:=__import__('time').time()-t0)
    if sp=='tune_small':
        print(M)
        L=kit.CLASS_NAMES+['none']
        cells=[(M[i,j],L[i],L[j]) for i in range(9) for j in range(9) if i!=j and not(i in(3,5,7) and j in(3,5,7)) and not(i in(2,4,6) and j in(2,4,6)) and not(i==8 and j==8)]
        for c in sorted(cells,reverse=True)[:16]: print(c)
