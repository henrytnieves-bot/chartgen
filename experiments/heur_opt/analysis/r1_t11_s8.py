exec(open('r1_t11_s3.py').read().split('base=score')[0].replace("D=load('tune_small')","D=load('tune')"))
def dom2(rt,rc,key):
    def rule(d):
        a=d['a']; o=d[key][:,[0,1]].max(1)
        m=((d['grp']==2)&(a[:,2]<rt*o))|((d['grp']==4)&(a[:,4]<rc*o))
        return ~m,d['p']
    return rule
for key in ['a','am']:
    for rt,rc in [(0.9,0.7),(0.8,0.6),(1.0,0.8),(0.7,0.5)]:
        f,o=score(D,dom2(rt,rc,key)); print(key,rt,rc,f'{f:.4f}/{o:.4f}')
