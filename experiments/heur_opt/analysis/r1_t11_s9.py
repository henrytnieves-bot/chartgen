exec(open('r1_t11_s7.py').read().split("print('core'")[0])
print('core',score(D,core)); 
def pair(g,h,r): 
    f=make_rule([(g,h,r,0.03)]); return both(f)
for g,h,rs in [(4,3,[1.0,1.5,2.0]),(3,4,[0.5,0.8,1.0]),(0,3,[0.4,0.6,0.8]),(0,4,[0.4,0.6,0.8]),(1,3,[0.4,0.6]),(3,1,[0.3,0.5,0.7]),(3,0,[0.3,0.5,0.7]),(0,2,[0.3,0.5,0.7]),(0,1,[0.3,0.5,0.7])]:
    res=[]
    for r in rs:
        f,o=score(D,pair(g,h,r)); res.append(f'{r}:{f:.4f}/{o:.4f}')
    print(g,h,' '.join(res)); sys.stdout.flush()
