"""Per-sequence class counts from the MIDI zip (MIDI is identical across kits up to alignment; read one kit). -> seq_stats.json"""
import csv, json, zipfile, sys, io, os
sys.path.insert(0, os.path.dirname(__file__))
import egmd_labels as L
D = '/Volumes/maxone/chartgen/instruments/egmd/'
rows = [r for r in csv.DictReader(open(D + 'e-gmd-v1.0.0.csv')) if r['kit_name'] == 'Acoustic Kit']
z = zipfile.ZipFile(D + 'e-gmd-v1.0.0-midi.zip'); out = {}
for r in rows:
    ev = L.load_midi(io.BytesIO(z.read('e-gmd-v1.0.0/' + r['midi_filename'])))
    c = {n: int((ev['fine'] == i).sum()) for i, n in enumerate(L.FINE)}
    out[r['id']] = dict(split=r['split'], dur=float(r['duration']), style=r['style'], beat_type=r['beat_type'], drummer=r['drummer'], n=len(ev['time']), **c)
json.dump(out, open(D + 'seq_stats.json', 'w'))
print(len(out))
