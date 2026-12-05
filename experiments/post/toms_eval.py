"""Evaluate post_toms on a split. usage: toms_eval.py <A|B> <split> [k=v ...]   or import: evaluate(key, split, prm)"""
import sys, json, dataclasses, time
import toms_lib as L
import numpy as np
from chartgen import post_toms as PT

_cache = {}
def items(key, split):
    if (key, split) not in _cache:
        _cache[(key, split)] = [r for m in L.md5s(split) if (r := L.load(key, m)) is not None]
    return _cache[(key, split)]

def stack_share(notes):
    tomn = stk = 0
    by = {}
    for n in notes:
        if int(n.pad) in L.TOMS: by.setdefault(n.tick, []).append(n)
    for v in by.values():
        tomn += len(v); stk += len(v) if len(v) >= 2 else 0
    return tomn, stk

def evaluate(key, split, prm=None, stage=None, per_song=False):
    stage = stage or (lambda n, c: PT.apply(n, c, prm) if prm is not None else n)
    cs = np.zeros((8, 3), np.int64); cm = np.zeros((8, 3), np.int64); tn = sk = 0; ps = []
    for notes, ctx, ref in items(key, split):
        out = stage(list(notes), ctx)
        a, b = L.score(out, ctx, ref); cs += a; cm += b
        t, s = stack_share(out); tn += t; sk += s
        if per_song: ps.append((L.micro_f1(a), L.micro_f1(b)))
    r = L.f1s(cs, cm); r.update(tom_notes=tn, stacked=sk, share=sk / max(tn, 1), notes=int(cs[:, 1].sum()), songs=len(items(key, split)))
    if per_song: r["per_song"] = ps
    return r, cs, cm

if __name__ == "__main__":
    key, split = sys.argv[1], sys.argv[2]
    kw = {}
    for a in sys.argv[3:]:
        k, v = a.split("="); d = getattr(PT.PARAMS, k); kw[k] = v if isinstance(d, str) else float(v)
    prm = dataclasses.replace(PT.PARAMS, **kw)
    base, _, _ = evaluate(key, split); r, _, _ = evaluate(key, split, prm)
    print("base", {k: round(v, 4) for k, v in base.items()}); print("after", {k: round(v, 4) for k, v in r.items()})
