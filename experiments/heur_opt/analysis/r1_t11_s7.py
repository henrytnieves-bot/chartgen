exec(open('r1_t11_s3.py').read().split('base=score')[0].replace("D=load('tune_small')","D=load('tune')"))
core=dom_rule([None,None,0.9,None,0.7],{2:[0,1],4:[0,1]})
def both(extra):
    def rule(d):
        k1,p=core(d); k2,_=extra(d); return k1&k2,p
    return rule
def abs_rule(g,s):
    return lambda d:(~((d['grp']==g)&(d['a'][:,g]<s)),d['p'])
print('core',score(D,core))
for g,nm,ss in [(0,'BD',[0.3,0.4,0.5]),(1,'SD',[0.3,0.4]),(3,'HH',[0.3,0.4,0.5]),(4,'CY',[0.4,0.5,0.6]),(2,'TT',[0.4,0.5,0.6])]:
    res=[]
    for s in ss:
        f,o=score(D,both(abs_rule(g,s))); res.append(f'{s}:{f:.4f}/{o:.4f}')
    print(nm,' '.join(res)); sys.stdout.flush()
