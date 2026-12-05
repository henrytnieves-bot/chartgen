import sys; sys.path.insert(0,"src")
import numpy as np, soundfile as sf, librosa
S="/Volumes/maxone/chartgen/kitsep/stems/"
def run(name,show=True):
    x=sf.read(S+f"{name}_drums.flac",dtype="float32",always_2d=True)[0].mean(1)
    z=np.load(S+f"{name}_probs.npz"); t=z["times"]; p=z["pads"].astype(int)
    sp=np.abs(librosa.stft(x,n_fft=4096,hop_length=441))**2   # 100fps, 10.8Hz bins
    fr=librosa.fft_frequencies(sr=44100,n_fft=4096)
    # per event, 60ms after onset: tonality = peak-to-median ratio in 200-4000Hz of mean spectrum; and band shares
    out=[]
    for ti,pi in zip(t,p):
        a=int(ti*100); seg=sp[:,a:a+6].mean(1)
        m=(fr>=200)&(fr<4000); s=seg[m]
        tonal=np.log10((s.max()+1e-12)/(np.median(s)+1e-12)); 
        # fraction of energy in the top 3 peaks (narrowness)
        top=np.sort(s)[-5:].sum()/(s.sum()+1e-12)
        T=seg.sum()+1e-12
        out.append((ti,pi,tonal,top,seg[fr<150].sum()/T,seg[(fr>=150)&(fr<1500)].sum()/T,seg[fr>=6000].sum()/T))
    return np.array(out)
if __name__=="__main__":
    for n in ["hook","cruel"]:
        o=run(n)
        for pi,nm in [(1,"snare"),(2,"y_tom"),(3,"y_cym"),(0,"kick")]:
            m=o[:,1]==pi
            if m.sum(): print(n,nm,m.sum(),"tonalpeak med %.2f p90 %.2f | top5share med %.2f p90 %.2f | lo/mid/hi med %.2f %.2f %.2f"%(np.median(o[m,2]),np.percentile(o[m,2],90),np.median(o[m,3]),np.percentile(o[m,3],90),*np.median(o[m,4:7],0)))
        np.save(S+f"{n}_evfeat.npy",o)
