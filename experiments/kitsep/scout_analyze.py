import sys; sys.path.insert(0,"src")
import numpy as np, soundfile as sf, librosa
S="/Volumes/maxone/chartgen/kitsep/stems/"
name=sys.argv[1]
x=sf.read(S+f"{name}_drums.flac",dtype="float32",always_2d=True)[0].mean(1)
z=np.load(S+f"{name}_probs.npz"); t=z["times"]; p=z["pads"].astype(int)
sp=np.abs(librosa.stft(x,n_fft=2048,hop_length=441))**2   # 100fps
fr=librosa.fft_frequencies(sr=44100,n_fft=2048)
def band(a,b): return sp[(fr>=a)&(fr<b)].sum(0)
lo,mid,hi=band(30,150),band(150,3000),band(6000,20000)
tot=lo+mid+hi+1e-12
W=8.0; n=int(len(x)/44100//W)
print("win  t0   notes  K  S  yT yC bT bC gT gC  | lo% mid% hi%  | centroid  flatness")
rows=[]
cent=librosa.feature.spectral_centroid(S=np.sqrt(sp),sr=44100,n_fft=2048)[0]
for w in range(n):
    a,b=w*W,(w+1)*W; m=(t>=a)&(t<b); c=np.bincount(p[m],minlength=8)
    s=slice(int(a*100),int(b*100))
    L,M,H=lo[s].sum(),mid[s].sum(),hi[s].sum();T=L+M+H
    rows.append((w,a,m.sum(),c,L/T,M/T,H/T,cent[s].mean()))
for r in rows:
    print(f"{r[0]:3d} {r[1]:5.0f} {r[2]:4d} "+" ".join(f"{v:3d}" for v in r[3])+f" | {r[4]*100:4.0f} {r[5]*100:4.0f} {r[6]*100:4.0f} | {r[7]:6.0f}")
