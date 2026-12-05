exec(open('r1_t11_s3.py').read().split('base=score')[0].replace("D=load('tune_small')","D=load('tune')"))
print('base',score(D))
for rc in [0.6,0.7,0.8]:
    for rt in [0.6,0.8,1.0]:
        rs=[None,None,rt,None,rc]
        f,o=score(D,dom_rule(rs,{2:[0,1],4:[0,1]})); print(rc,rt,f'{f:.4f}/{o:.4f}'); sys.stdout.flush()
