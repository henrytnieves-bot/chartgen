"""Fetch the same performance rendered on all 43 kits and compute spectral statistics per kit (acoustic vs electronic evidence)."""
import csv, json, os, sys
import numpy as np, soundfile as sf, librosa
sys.path.insert(0, os.path.dirname(__file__))
import egmd_fetch as F, egmd_labels as L
D = F.ROOT
rows = list(csv.DictReader(open(D + '/e-gmd-v1.0.0.csv')))
s = json.load(open(D + '/seq_stats.json'))
def ok(v): return v['split'] == 'train' and 25 < v['dur'] < 60 and v['kick'] > 10 and v['snare_head'] > 10 and v['crash'] + v['splash_edge_crash'] > 1 and v['ride_bow'] > 5 and v['tom_high'] + v['tom_floor'] > 3 and v['hh_open'] > 2
seq = sorted([k for k, v in s.items() if ok(v)])[0]
print('probe sequence', seq, s[seq])
kit_rows = {r['kit_name']: r for r in rows if r['id'] == seq}
idx = F.index()
names = [r['audio_filename'] for r in kit_rows.values()] + [r['midi_filename'] for r in kit_rows.values()]
F.fetch(names, idx, verbose=False)
midi = L.load_midi(os.path.join(D, 'files', list(kit_rows.values())[0]['midi_filename']))
out = {}
for kit, r in kit_rows.items():
    y, sr = sf.read(os.path.join(D, 'files', r['audio_filename']), always_2d=True); y = y.mean(1)
    n = 2048; hop = 441
    S = np.abs(librosa.stft(y, n_fft=n, hop_length=hop)) + 1e-9; fr = librosa.fft_frequencies(sr=sr, n_fft=n)
    f = {}
    for name, cls in [('kick', ['kick']), ('snare', ['snare_head']), ('hh', ['hh_closed']), ('ride', ['ride_bow']), ('crash', ['crash', 'splash_edge_crash'])]:
        ids = [L.F[c] for c in cls]; ts = midi['time'][np.isin(midi['fine'], ids)]
        cen = []; flat = []; dec = []
        for t in ts[:60]:
            i = int(t * sr / hop)
            if i + 40 >= S.shape[1]: continue
            seg = S[:, i:i + 12].mean(1)
            cen.append((fr * seg).sum() / seg.sum()); flat.append(np.exp(np.log(seg).mean()) / seg.mean())
            e = S[:, i:i + 40].sum(0); e = e / e.max(); dec.append(np.argmax(e < 0.1) * hop / sr if (e < 0.1).any() else 0.4)
        f[name] = dict(centroid=float(np.median(cen)), flatness=float(np.median(flat)), decay_s=float(np.median(dec)))
    # kick fundamental purity: share of 30-120 Hz energy in the single strongest bin pair at kick onsets
    ts = midi['time'][midi['fine'] == L.F['kick']][:60]; pur = []
    for t in ts:
        i = int(t * sr / hop)
        if i + 6 >= S.shape[1]: continue
        seg = S[(fr > 30) & (fr < 200), i + 1:i + 6].mean(1); pur.append(np.sort(seg)[-3:].sum() / seg.sum())
    f['kick_purity'] = float(np.median(pur)); f['peak'] = float(np.abs(y).max()); f['rms_db'] = float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9))
    out[kit] = f
json.dump(dict(seq=seq, stats=out), open(D + '/kit_probe.json', 'w'), indent=1)
print(sf.info(os.path.join(D, 'files', list(kit_rows.values())[0]['audio_filename'])))
for k, f in sorted(out.items()): print(f"{k:30s} kc{f['kick']['centroid']:6.0f} kd{f['kick']['decay_s']:.2f} kp{f['kick_purity']:.2f} sf{f['snare']['flatness']:.2f} sc{f['snare']['centroid']:6.0f} hc{f['hh']['centroid']:6.0f} hd{f['hh']['decay_s']:.2f} cd{f['crash']['decay_s']:.2f} rd{f['ride']['decay_s']:.2f} rms{f['rms_db']:.0f}")
