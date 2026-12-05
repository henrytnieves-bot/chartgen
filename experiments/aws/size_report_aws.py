"""Summary of the AWS size sweep from eval_<name>.json (written by size_score_aws.py): per width, mean over seeds, and a paired comparison against 1x
on the 31 val songs (song-level bootstrap of the micro-F1 difference, counts pooled over seeds).   .venv/bin/python experiments/aws/size_report_aws.py <dir>"""
import sys, json, glob, os
import numpy as np
D = sys.argv[1]; E = {}
for p in sorted(glob.glob(f"{D}/eval_*.json")):
    e = json.load(open(p)); E[e["name"]] = e
def f1(c): tp, ne, nr = c; return 2 * tp / max(ne + nr, 1)
def micro(per): s = per.sum(axis=(0, 1)); return f1(s)
def per_song(name): return np.array(E[name]["val31"]["per_song_counts"], float)          # [songs, classes, 3]
groups = {}
for n, e in E.items():
    key = f"{e['meta']['w']:g}x" + (" adtof-init" if e["meta"].get("adtof") else "")
    groups.setdefault(key, []).append(n)
order = sorted(groups, key=lambda k: (float(k.split("x")[0]), k))
print(f"{'width':<16}{'seeds':<6}{'params':>9}{'val31':>8}{'(each seed)':>18}{'train150':>10}{'gap':>7}{'MDB':>7}{'ENST':>7}{'monitor':>9}{'train_loss':>11}")
rows = {}
for k in order:
    ns = groups[k]; v = [E[n]["val31"]["f1"] for n in ns]; t = [E[n]["tune150_insample"]["f1"] for n in ns]
    m = [E[n]["mdb_sep"]["f1"] for n in ns]; en = [E[n]["enst_sep_c1optional"]["f1"] for n in ns]
    mon = [E[n]["monitor_curve"][-1][1] for n in ns]; tl = [E[n]["final_train_loss_last250"] for n in ns]
    rows[k] = dict(val=np.mean(v), tr=np.mean(t), mdb=np.mean(m), enst=np.mean(en))
    print(f"{k:<16}{len(ns):<6}{E[ns[0]]['meta']['params']:>9}{np.mean(v):>8.4f}{str([round(x, 4) for x in v]):>18}{np.mean(t):>10.4f}{np.mean(t) - np.mean(v):>7.3f}{np.mean(m):>7.3f}{np.mean(en):>7.3f}{np.mean(mon):>9.4f}{np.mean(tl):>11.4f}")
base = groups.get("1x")
if base:
    B = sum(per_song(n) for n in base) / len(base); rng = np.random.default_rng(0); n = len(B)
    print("\npaired vs 1x on the 31 val songs (micro-F1 difference, 2000 song-level bootstrap resamples; counts averaged over seeds):")
    for k in order:
        if k == "1x": continue
        W = sum(per_song(x) for x in groups[k]) / len(groups[k])
        d = micro(W) - micro(B); bs = []
        for _ in range(2000):
            i = rng.integers(0, n, n); bs.append(micro(W[i]) - micro(B[i]))
        wins = int(sum(f1(W[s].sum(0)) > f1(B[s].sum(0)) for s in range(n)))
        print(f"  {k:<16} dF1 {d:+.4f}  95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  better on {wins}/{n} songs")
    names = ["kick", "snare", "y_tom", "y_cym", "tom(b+g)", "cym(b+g)"]; idx = [0, 1, 2, 3, 4, 5]
    print("\nper-class val F1 (toms b+g merged in class 4, cymbals b+g merged in class 5):")
    print(f"{'width':<16}" + "".join(f"{x:>10}" for x in names))
    for k in order:
        W = sum(per_song(x) for x in groups[k]) / len(groups[k]); c = W.sum(0)
        print(f"{k:<16}" + "".join(f"{f1(c[i]):>10.3f}" for i in idx))
    if len(base) > 1:
        a, b = per_song(base[0]), per_song(base[1]); print(f"\nseed-to-seed spread at 1x: {micro(a):.4f} vs {micro(b):.4f}")
