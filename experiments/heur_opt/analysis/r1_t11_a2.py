from r1_t11_lib import *
D=load('tune')
# for each event class group, precision by coincident other-class events within 30ms
rows=[]
G=[]
for d in D:
    t,p=d['t'],d['p']; tp=tpflags(t,p,d['rt'],d['rp'])
    o=np.argsort(t); 
    # coincident flags per source class (act classes): kick, snare, tom, hh, cy
    grp=np.array([{0:0,1:1,2:2,4:2,6:2,3:3,5:4,7:4}[int(x)] for x in p])
    co=np.zeros((len(t),5),bool)
    ts=np.sort(t)
    for g in range(5):
        tg=np.sort(t[grp==g])
        if len(tg)==0: continue
        i=np.searchsorted(tg,t); 
        dd=np.minimum(np.abs(t-tg[np.clip(i,0,len(tg)-1)]),np.abs(t-tg[np.clip(i-1,0,len(tg)-1)]))
        # exclude self: need second nearest if self; use count within 30ms >1 for same group
        n=np.searchsorted(tg,t+0.03)-np.searchsorted(tg,t-0.03)
        co[:,g]=(n-(grp==g))>0
    G.append(np.column_stack([grp,tp,co,d['a'],refnear(t,d['rt'],d['rp'])]))
G=np.vstack(G); np.save(S+'G.npy',G)
names=['kick','snare','tom','hh','cy']
print('precision of group by coincident group (30ms)')
for g in range(5):
    m=G[:,0]==g
    print(names[g],'n',m.sum(),'prec',G[m,1].mean().round(3))
    for h in range(5):
        if h==g: continue
        mm=m&(G[:,2+h]==1)
        print('   with',names[h],'n',mm.sum(),'prec',G[mm,1].mean().round(3),' without',G[m&(G[:,2+h]==0),1].mean().round(3))
