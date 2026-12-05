import pickle,numpy as np
cnt,cntm=pickle.load(open("/tmp/chartgen/res_c2.pkl","rb"))
def F(a): c=a.sum((0,1)) if a.ndim==3 else a.sum(0); return 2*c[0]/(c[1]+c[2])
rng=np.random.default_rng(11); idx=[rng.integers(0,31,31) for _ in range(5000)]
B=cnt["1x"]; print("1x",round(F(B),4))
for g in ("0.25x","0.5x","2x","4x","1x_adtof"):
    d=F(cnt[g])-F(B); bs=np.array([F(cnt[g][i])-F(B[i]) for i in idx]); print(g,"F1 %.4f d %+.4f CI [%+.4f,%+.4f]"%(F(cnt[g]),d,*np.percentile(bs,[2.5,97.5])))
d=F(cnt["4x"])-F(cnt["2x"]); bs=np.array([F(cnt["4x"][i])-F(cnt["2x"][i]) for i in idx]); print("4x-2x d %+.4f CI [%+.4f,%+.4f]"%(d,*np.percentile(bs,[2.5,97.5])))
d=F(cnt["4x"])-F(cnt["1x_adtof"]); bs=np.array([F(cnt["4x"][i])-F(cnt["1x_adtof"][i]) for i in idx]); print("4x-1x_adtof d %+.4f CI [%+.4f,%+.4f]"%(d,*np.percentile(bs,[2.5,97.5])))
d=F(cnt["1x_adtof"])-F(B); bs=np.array([F(cnt["1x_adtof"][i])-F(B[i]) for i in idx]); print("adtof-1x d %+.4f CI [%+.4f,%+.4f]"%(d,*np.percentile(bs,[2.5,97.5])))
# colour-merged micro diff 4x-1x with CI
def Fm(a): c=a.sum((0,1)); return 2*c[0]/(c[1]+c[2])
d=Fm(cntm["4x"])-Fm(cntm["1x"]); bs=np.array([Fm(cntm["4x"][i])-Fm(cntm["1x"][i]) for i in idx]); print("colour-merged micro 4x-1x d %+.4f CI [%+.4f,%+.4f]"%(d,*np.percentile(bs,[2.5,97.5])))
def Fk(a,k): c=a[:,k].sum(0); return 2*c[0]/(c[1]+c[2])
for k,n in ((4,"toms_any"),(5,"cym_any"),(0,"kick"),(1,"snare")):
    d=Fk(cntm["4x"],k)-Fk(cntm["1x"],k); bs=np.array([Fk(cntm["4x"][i],k)-Fk(cntm["1x"][i],k) for i in idx]); print(n,"colour-merged 4x-1x %+.4f CI [%+.4f,%+.4f]"%(d,*np.percentile(bs,[2.5,97.5])))
