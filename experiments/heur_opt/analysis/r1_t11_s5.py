exec(open('r1_t11_s3.py').read().split('def dom_rule')[0])
def add_rule(g,c,th,key='a'):
    def rule(d):
        a=d[key]; mx=a[:,[0,1]].max(1)
        m=(d['grp']==g)&(a[:,g]-c*mx<th)
        return ~m,d['p']
    return rule
for g,nm in [(4,'CY'),(2,'TT')]:
  for key in ['a','am']:
    for c in [0.5,0.8,1.0]:
        res=[]
        for th in [0.0,0.1,0.2,0.3,0.4]:
            f,o=score(D,add_rule(g,c,th,key)); res.append(f'{th}:{f:.4f}/{o:.4f}')
        print(nm,key,c,' '.join(res)); sys.stdout.flush()
