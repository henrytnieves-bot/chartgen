"""Audio-only local tempo/beat estimation from ADTOF activations vs chart beats. Saves est beats per song.
usage: r1_rhythm_tempo.py <split> [n]"""
import sys, os, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import kit
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
W, HOP = 800, 400  # 8 s windows, 4 s hop (frames)
LMIN, LMAX = 28, 90  # beat period 0.28..0.90 s

def onset_sig(act):
    x = act[:, 0]*0.8 + act[:, 1]*1.0 + act[:, 3]*0.5 + act[:, 4]*0.5 + act[:, 2]*0.5
    return x

def local_period(x):
    """returns (period_frames, strength) for a window using autocorr with harmonic comb"""
    x = x - x.mean()
    n = len(x); f = np.fft.rfft(x, 2*n); ac = np.fft.irfft(f*np.conj(f))[:n]; ac /= (ac[0] + 1e-9)
    best = None
    for L in range(LMIN, LMAX+1):
        s = ac[L] + 0.5*ac[2*L] + 0.25*ac[min(4*L, n-1)] + 0.5*ac[L//2] * 0  # beats at L, 2L (bar-ish)
        s += 0.5*(ac[3*L//2] if 3*L//2 < n else 0)*0
        if best is None or s > best[1]: best = (L, s)
    # refine
    L = best[0]
    return L, best[1]

def refine_period(x, L0):
    """finer period (float frames) by maximising comb energy sum x[t0+kL] over period grid"""
    best = (L0, -1, 0)
    for L in np.arange(L0*0.97, L0*1.03, 0.1):
        n = int(len(x)//L)
        for t0 in np.arange(0, L, 2.0):
            idx = (t0 + L*np.arange(n)).astype(int); idx = idx[idx < len(x)]
            e = x[idx].mean()
            if e > best[1]: best = (L, e, t0)
    return best

def est_beats(act):
    x = onset_sig(act); T = len(x)
    out = []
    for a in range(0, max(1, T - W//2), HOP):
        seg = x[a:a+W]
        if len(seg) < 300: continue
        L, s = local_period(seg)
        L, e, t0 = refine_period(seg, L)
        out.append((a, L, t0, s, e))
    return out

if __name__ == "__main__":
    split = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    res = {}; tot = ok = ok2 = 0; ph_ok = ph_n = 0
    with kit.cpu_slots(1):
        for s in kit.songs(split, n):
            act = s.act; eb = est_beats(act)
            beats = np.asarray(s.chart["beats"], float)
            res[s.md5] = eb
            # compare each window: chart median beat period in window
            for (a, L, t0, st, e) in eb:
                m = (beats >= a/100) & (beats < (a+W)/100)
                if m.sum() < 4: continue
                cp = np.median(np.diff(beats[m]))*100
                r = L/cp; tot += 1
                ok += abs(r-1) < 0.04
                ok2 += any(abs(r/q-1) < 0.04 for q in (0.5, 1, 2, 2/3, 3/2))
                if abs(r-1) < 0.04:
                    # phase: distance of est beat to nearest chart beat (s)
                    eb_t = (a + t0 + L*np.arange(int(W//L)))/100
                    eb_t = eb_t[(eb_t >= a/100+0.5) & (eb_t < (a+W)/100-0.5)]
                    d = np.abs(eb_t[:, None] - beats[None]).min(1) if len(eb_t) else np.array([])
                    ph_ok += (d < 0.04).sum(); ph_n += len(d)
            s.free()
    print(f"windows {tot}: period within 4%: {ok/tot:.3f}; within octave/3:2 family: {ok2/tot:.3f}; phase hit (<40ms) given period ok: {ph_ok/max(1,ph_n):.3f}")
    pickle.dump(res, open(f"{SCR}/estbeats_{split}.pkl", "wb"))
