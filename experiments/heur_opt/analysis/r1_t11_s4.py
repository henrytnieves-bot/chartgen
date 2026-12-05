exec(open('r1_t11_s3.py').read().split('base=score')[0])
for name,ex in [('BD,SD',[0,1]),('BD',[0]),('SD',[1]),('BD,SD,TT',[0,1,2]),('HH',[3]),('TT,HH',[2,3]),('all',[0,1,2,3])]:
    res=[]
    for r in [0.5,0.6,0.7,0.8,0.9]:
        rs=[None]*5; rs[4]=r
        f,o=score(D,dom_rule(rs,{4:ex})); res.append(f'{r}:{f:.4f}/{o:.4f}')
    print('CY',name,' '.join(res)); sys.stdout.flush()
for name,ex in [('BD,SD',[0,1]),('BD',[0]),('SD',[1]),('HH,CY',[3,4])]:
    res=[]
    for r in [0.6,0.8,1.0,1.2]:
        rs=[None]*5; rs[2]=r
        f,o=score(D,dom_rule(rs,{2:ex})); res.append(f'{r}:{f:.4f}/{o:.4f}')
    print('TT',name,' '.join(res)); sys.stdout.flush()
