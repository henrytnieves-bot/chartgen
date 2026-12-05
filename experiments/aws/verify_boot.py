import pickle, numpy as np
res=pickle.load(open("/tmp/chartgen/res_big.pkl","rb"))
def f1(c): tp,ne,nr=c.sum(0); return 2*tp/max(ne+nr,1)
def tot(a): return a.sum(1)  # [songs,3]
rng=np.random.default_rng(1); N=31
idx=[rng.integers(0,N,N) for _ in range(5000)]
for cn in ["base","noresolve","maxmerge","tiefirst","nearestmatch","tol30","tol70"]:
    A=(tot(res[("w1_s0",cn)])+tot(res[("w1_s1",cn)]))/2; B=(tot(res[("w4_s0",cn)])+tot(res[("w4_s1",cn)]))/2
    d=f1(B)-f1(A); bs=np.array([f1(B[i])-f1(A[i]) for i in idx])
    per=[f1(tot(res[("w4_s%d"%k,cn)]))-f1(tot(res[("w1_s%d"%k,cn)])) for k in (0,1)]
    print(f"{cn:13s} 1x {f1(A):.4f} 4x {f1(B):.4f} d {d:+.4f} CI [{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] P(d<=0) {np.mean(bs<=0):.3f}  seedwise s0 {per[0]:+.4f} s1 {per[1]:+.4f}  cross s0-s1 4x-1x: {f1(tot(res[('w4_s0',cn)]))-f1(tot(res[('w1_s1',cn)])):+.4f} {f1(tot(res[('w4_s1',cn)]))-f1(tot(res[('w1_s0',cn)])):+.4f}")
# pairing detail for base: all four seed combos, and songs where better
cn="base"; A=(tot(res[("w1_s0",cn)])+tot(res[("w1_s1",cn)]))/2; B=(tot(res[("w4_s0",cn)])+tot(res[("w4_s1",cn)]))/2
w=sum(f1(B[s:s+1])>f1(A[s:s+1]) for s in range(31)); print("4x better on",w,"/31 songs")
# per-class
nm=["kick","snare","ytom","ycym","btom","bcym"]
for k in range(6):
    a=(res[("w1_s0",cn)][:,k].sum(0)+res[("w1_s1",cn)][:,k].sum(0))/2; b=(res[("w4_s0",cn)][:,k].sum(0)+res[("w4_s1",cn)][:,k].sum(0))/2
    print(nm[k],"1x %.3f 4x %.3f d %+.3f  nref %d"%(f1(a[None]),f1(b[None]),f1(b[None])-f1(a[None]),a[2]))
