"""Pilot: stratified sample of performances on 10 acoustic-sounding kits; fetch, decode, check alignment, count hits.
  uv run python experiments/instr/egmd_pilot.py select   # writes pilot_list.json (+ size estimate from the zip index)
  uv run python experiments/instr/egmd_pilot.py fetch    # resumable
  uv run python experiments/instr/egmd_pilot.py verify   # decode + alignment + counts -> pilot_report.json
"""
import csv, json, os, sys, random, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import egmd_fetch as F, egmd_labels as L
D = F.ROOT
KITS = ["Acoustic Kit", "Classic Rock", "Jazz", "Heavy Metal", "Live Rock", "Pop-Rock (Studio)", "Studio (Live Room)", "Arena Stage", "60s Rock", "Alternative (METAL)"]
QUOTA = dict(train=70, validation=20, test=20); N_COMMON = 8   # common test sequences are rendered on every pilot kit
rows = list(csv.DictReader(open(D + '/e-gmd-v1.0.0.csv')))
S = json.load(open(D + '/seq_stats.json'))
cr = lambda v: v['crash'] + v['china'] + v['splash_edge_crash']
rd = lambda v: v['ride_bow'] + v['ride_bell'] + v['ride_edge']
tm = lambda v: v['tom_high'] + v['tom_mid'] + v['tom_floor']


def select():
    rng = random.Random(0); idx = F.index()
    pool = {sp: [k for k, v in S.items() if v['split'] == sp] for sp in QUOTA}
    rich = lambda k: cr(S[k]) > 0
    common = sorted(rng.sample([k for k in pool['test'] if rich(k) and rd(S[k]) + tm(S[k]) > 5], N_COMMON))
    byk = {(r['id'], r['kit_name']): r for r in rows}
    out = {}; tot = 0
    for kit in KITS:
        pick = list(common)
        for sp, q in QUOTA.items():
            have = sum(S[k]['split'] == sp for k in pick); need = q - have
            a = [k for k in pool[sp] if rich(k) and k not in pick]; b = [k for k in pool[sp] if not rich(k) and (rd(S[k]) > 0 or tm(S[k]) > 0) and k not in pick]
            na = min(len(a), round(need * 0.6)); pick += rng.sample(a, na) + rng.sample(b, min(len(b), need - na))
        files = []
        for k in pick:
            r = byk[(k, kit)]; files += [r['audio_filename'], r['midi_filename']]
        out[kit] = files
        tot += sum(idx[F.PREFIX + f]['csize'] for f in files)
    json.dump(dict(kits=out, common=common), open(D + '/pilot_list.json', 'w'))
    print('files', sum(len(v) for v in out.values()), 'compressed GB', tot / 1e9)


def fetch():
    L_ = json.load(open(D + '/pilot_list.json'))['kits']; idx = F.index()
    names = [f for v in L_.values() for f in v]
    print('downloaded GB', F.fetch(names, idx, workers=4) / 1e9)


def onset_env(y, sr, hop=64):
    """Spectral-flux onset strength, hop 64 samples (1.45 ms); frame i is centred on sample i*hop."""
    import librosa
    M = np.log1p(30 * np.abs(librosa.stft(y, n_fft=512, hop_length=hop)))
    return np.concatenate([[0], np.maximum(0, np.diff(M, axis=1)).sum(0)]).astype(np.float32), hop / sr


N_ALIGN = 30   # per kit: alignment measured on the 8 common + first 22 other performances; every file is decoded in full


def verify():
    import soundfile as sf
    L_ = json.load(open(D + '/pilot_list.json')); common = set(L_['common']); L_ = L_['kits']
    os.makedirs(D + '/pilot_cache', exist_ok=True)
    rep = dict(kits={}); allc = collections.Counter(); off_all = collections.defaultdict(list); nf = 0; hours = 0.0
    only = os.environ.get('EGMD_KITS')   # e.g. '2,3,4' to verify a subset of kits in a parallel process
    for ki, (kit, files) in enumerate(L_.items()):
        if only and str(ki) not in only.split(','): continue
        cf = D + '/pilot_cache/' + kit.replace(' ', '_').replace('(', '').replace(')', '') + '.json'
        if os.path.exists(cf):
            r = json.load(open(cf)); rep['kits'][kit] = r['rep']
            for k, v in r['offs'].items(): off_all[k] += v
            allc.update(r['rep']['counts']); hours += r['rep']['hours']; nf += r['rep']['n_perf']; continue
        wavs = [f for f in files if f.endswith('.wav')]; cnt = collections.Counter(); offs = collections.defaultdict(list); bad = 0; dh = 0; dur_diff = []; splits = collections.Counter(); na = 0
        meta = {r['audio_filename']: r for r in rows if r['kit_name'] == kit}
        for w in wavs:
            m = w[:-4] + '.midi'
            try:
                y, sr = sf.read(os.path.join(D, 'files', w), dtype='float32', always_2d=True); y = y.mean(1)
            except Exception as e:
                bad += 1; print('decode fail', w, e); continue
            ev = L.load_midi(os.path.join(D, 'files', m)); dh += len(y) / sr / 3600
            dur_diff.append(len(y) / sr - float(meta[w]['duration'])); splits[meta[w]['split']] += 1
            for i, n in enumerate(L.FINE): cnt[n] += int((ev['fine'] == i).sum())
            if not (meta[w]['id'] in common or na < N_ALIGN - len(common)): continue
            na += 1
            env, dt = onset_env(y, sr); t = ev['time']
            for j in range(len(t)):
                if ev['fine'][j] < 0 or ev['fine'][j] == L.F['hh_pedal']: continue
                if (j > 0 and t[j] - t[j - 1] < 0.12) or (j + 1 < len(t) and t[j + 1] - t[j] < 0.12): continue   # isolated hits only
                a, b = int((t[j] - 0.03) / dt), int((t[j] + 0.06) / dt)
                if a < 0 or b >= len(env): continue
                k = a + int(np.argmax(env[a:b])); offs[L.FINE[ev['fine'][j]]].append((k * dt - t[j]) * 1000)
        allo = np.concatenate([np.array(v) for v in offs.values()]) if offs else np.array([0.0])
        r = dict(n_perf=len(wavs), bad=bad, hours=dh, splits=dict(splits), counts=dict(cnt), n_aligned_perf=na, n_aligned_hits=int(len(allo)), median_offset_ms=float(np.median(allo)), p10_p90_ms=[float(np.percentile(allo, 10)), float(np.percentile(allo, 90))],
                 by_class_median_ms={k: float(np.median(v)) for k, v in offs.items() if len(v) >= 20}, median_dur_diff_s=float(np.median(dur_diff)), max_abs_dur_diff_s=float(np.max(np.abs(dur_diff))))
        json.dump(dict(rep=r, offs={k: v for k, v in offs.items()}), open(cf, 'w'))
        rep['kits'][kit] = r; allc.update(cnt); hours += dh; nf += len(wavs)
        for k, v in offs.items(): off_all[k] += v
        print(kit, r['median_offset_ms'], r['p10_p90_ms'], flush=True)
    rep['total'] = dict(perf=nf, hours=hours, counts=dict(allc), by_class_median_ms={k: float(np.median(v)) for k, v in off_all.items() if len(v) >= 20},
                        overall_median_ms=float(np.median(np.concatenate([np.array(v) for v in off_all.values()]))))
    json.dump(rep, open(D + '/pilot_report.json', 'w'), indent=1)
    print(json.dumps(rep['total'], indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]]()
