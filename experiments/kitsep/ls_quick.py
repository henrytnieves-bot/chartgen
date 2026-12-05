import sys, time, resource
sys.path.insert(0, "experiments/kitsep")
import numpy as np, soundfile as sf
import larsnet_core as lc
d = lc.CACHE
import glob
f = sorted(glob.glob(str(d / "dem_htdemucs_*.npy")))[0]
x = np.load(f); print(x.shape)
t = time.time(); m = lc.masks_cached(x); print("masks", time.time() - t, m.shape, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "MB")
y = lc.resum(x, m, {})
print("energy ratio", (y**2).sum() / (x**2).sum())
for i, s in enumerate(lc.STEMS): print(s, float(m[i].astype(np.float32).mean()))
