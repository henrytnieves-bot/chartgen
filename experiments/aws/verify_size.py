"""Re-derive size-sweep numbers from eval_*.json (CPU, no models): seed-mean F1, paired song bootstrap vs 1x, per-class deltas, monitor-loss curves. """
import json, numpy as np
D='/Volumes/maxone/chartgen/aws/out/size/size'
L=lambda n: json.load(open(f'{D}/eval_{n}.json'))
def f1(cc): tp,ne,nr=cc.sum(0); return 2*tp/(ne+nr)
groups={'0.25':['w0.25_s0','w0.25_s1'],'0.5':['w0.5_s0','w0.5_s1'],'1':['w1_s0','w1_s1'],'1adtof':['w1_adtof_s0'],'2':['w2_s0','w2_s1'],'4':['w4_s0','w4_s1']}
S={k:np.mean([np.array(L(n)['val31']['per_song_counts'],float) for n in v],0) for k,v in groups.items()}  # seed-mean counts [31,8,3]
for k,v in S.items(): print(k,'F1 (seed-mean counts)',round(f1(v.sum(0).reshape(-1,3) if False else v.reshape(-1,3)),4) if False else round(f1(v.sum(1)),4))
rng=np.random.default_rng(0); n=31; idx=[rng.integers(0,n,n) for _ in range(5000)]
for k in ['0.25','0.5','1adtof','2','4']:
    d=[f1(S[k][i].sum(0))-f1(S['1'][i].sum(0)) for i in idx]; print(f'{k} vs 1x paired boot', round(f1(S[k].sum(0))-f1(S['1'].sum(0)),4), np.round(np.percentile(d,[2.5,97.5]),4))
    # per-seed single-run
for a,b in [('w4_s0','w1_s0'),('w4_s1','w1_s1'),('w4_s0','w1_s1'),('w2_s0','w1_s0'),('w2_s1','w1_s1'),('w1_s0','w1_s1')]:
    A=np.array(L(a)['val31']['per_song_counts'],float);B=np.array(L(b)['val31']['per_song_counts'],float)
    d=[f1(A[i].sum(0))-f1(B[i].sum(0)) for i in idx]; print(a,'-',b,round(f1(A.sum(0))-f1(B.sum(0)),4),np.round(np.percentile(d,[2.5,97.5]),4))
print('--- per-class counts [tp,nest,nref] summed over 31 songs (merged classes: 1=kick? see class order) ---')
names=['kick','snare','y_tom','y_cym','b_tom(+g)','b_cym(+g)','g_tom','g_cym']
for n_ in ['w0.25_s0','w1_s0','w1_s1','w2_s0','w2_s1','w4_s0','w4_s1','w1_adtof_s0']:
    cc=np.array(L(n_)['val31']['counts_tp_nest_nref']); out=[]
    for i,nm in enumerate(names[:6]):
        tp,ne,nr=cc[i]; out.append(f'{nm}: P{tp/max(ne,1):.3f} R{tp/max(nr,1):.3f} F{2*tp/(ne+nr):.3f} (n_ref {nr}, est {ne})')
    print(n_); print('   '+'\n   '.join(out))
print('--- monitor loss curves (step: loss) ---')
for n_ in ['w0.5_s0','w1_s0','w1_adtof_s0','w2_s0','w4_s0']:
    mc=L(n_)['monitor_curve']; print(n_, [(s,round(l,4)) for s,l in mc][3::4])
    tr=json.load(open(f'{D}/curve_{n_}.json'))['curve']; print('   train', [(r['step'],round(r['train_loss'],4)) for r in tr][19::20])
